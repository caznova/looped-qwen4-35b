"""2-GPU Pipeline Loader & Batched Hybrid KV+GDN+PLE Cached Generator for `LoopedQwen4Exp`.

Dual-arch: both `Qwen/Qwen3.8-Flash-Next-FP8` (`qwen4_exp`, 48L, FP8) and `OpenUncensored/Qwen4-35B-A3B-Uncensored`
(`qwen4_moe`, 40L, BF16, 128 PLE shards) are loaded through the same code path (`arch.py` resolves the
`transformers` classes; the pipeline split defaults to `num_layers // 2`, i.e. `24` for 48L and `20` for 40L).

Eliminates `vLLM` V1 hybrid-cache incompatibility on `qwen4_exp` while pinning 100% of all 48
decoder layers in VRAM across `2x RTX PRO 6000 Blackwell` (`192 GB`) or `2x H100 NVL` (`188 GB`):
  * `cuda:0`: `embed_tokens` + `layers[0..23]` (`~63.8 GiB` VRAM; `51.2 GiB` L1 PLE FP8 table in host RAM)
  * `cuda:1`: `layers[24..47]` + `hyper_connection_mixer` + `lm_head` (`~68.6 GiB` VRAM)
  * Free VRAM for batched KV+GDN caches: `~32 GiB` on `cuda:0` + `~27 GiB` on `cuda:1`!
    Because `qwen4_exp` has 36 `O(1)`-state GDN layers and only 12 `num_key_value_heads=2` QSA layers,
    total `T=3` KV cache is only `~42 KB/token` (`B=52` concurrent `4k` sequences = `8.7 GiB` total!).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .anchor_store import (
    PLE_SHARD_KEY_RE,
    SelectiveQwen4ExpCausalLM,
    SequentialSafetensorShard,
    ShardedFP8Embedding,
    _detect_fp8_experts,
    _normalize_text_config_dict,
    _text_config_dict,
    select_fp8_shard_filenames,
)
from .arch import _resolve_qwen4_transformers_classes, arch_from_raw_config
from .h200_kernels import (
    FP8RoutedExperts,
    compact_indexer_raw_keys,
    indexer_raw_key_store,
    patched_qwen4_attention_forward,
)
from .loop_math import apply_loop_cd_hidden
from .model import (
    HAS_FLA,
    LoopedQwen4Exp,
    _eager_rmsnorm_gated,
    fla_chunk_gated_delta_rule,
    fla_fused_recurrent_gated_delta_rule,
)


def _cached_gdn_forward_gva_safe(
    gdn: nn.Module,
    hidden_states: torch.Tensor,
    *,
    cache=None,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Cached GDN forward (`prefill` + `S=1` decode) safe for GVA (`H_k != H_v`) under `fla==0.4.0`
    and free of `T: tl.constexpr` / `NB: tl.constexpr` Triton recompilations on variable lengths.
    """
    arch = _resolve_qwen4_transformers_classes(getattr(getattr(gdn, "config", None), "model_type", None))
    apply_mask_to_padding_states = arch.apply_mask_to_padding_states
    causal_conv1d_fn = arch.causal_conv1d_fn
    causal_conv1d_update = arch.causal_conv1d_update
    torch_chunk_gated_delta_rule = arch.chunk_gated_delta_rule
    torch_recurrent_gated_delta_rule = arch.recurrent_gated_delta_rule

    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    batch_size, seq_len, _ = hidden_states.shape

    if cache is not None:
        conv_state = cache.get_conv_state(gdn.layer_idx, state_idx=0)
        recurrent_state = cache.get_recurrent_state(gdn.layer_idx, state_idx=0)
    else:
        conv_state, recurrent_state = None, None

    mixed_qkv = gdn.in_proj_qkv(hidden_states).transpose(1, 2)
    z = gdn.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, gdn.head_v_dim)
    b = gdn.in_proj_b(hidden_states)
    a = gdn.in_proj_a(hidden_states)

    if conv_state is not None and seq_len == 1 and not cache.is_recording_past(gdn.layer_idx):
        w_conv = gdn.conv1d.weight.squeeze(1)  # [D, K]
        k_sz = w_conv.shape[-1]
        state_len = conv_state.shape[-1]
        hidden_new = torch.cat([conv_state, mixed_qkv], dim=-1)
        conv_state.copy_(hidden_new[:, :, -state_len:])
        # `transformers>=5.26` stock decode path bumps the layer's cumulative length after the in-place conv
        # update; mirror it so `cache.get_seq_length(layer_idx)` stays truthful for our manual update as well.
        increase_count = getattr(cache, "increase_count", None)
        if increase_count is not None:
            try:
                increase_count(gdn.layer_idx, 0)
            except TypeError:  # older signature without `state_idx`
                increase_count(gdn.layer_idx)
        out_c = (hidden_new[:, :, -k_sz:].float() * w_conv.float().unsqueeze(0)).sum(dim=-1, keepdim=True)
        if gdn.conv1d.bias is not None:
            out_c = out_c + gdn.conv1d.bias.float().view(1, -1, 1)
        out_c = out_c.to(w_conv.dtype)
        if gdn.activation == "silu":
            out_c = F.silu(out_c)
        elif gdn.activation is not None:
            from transformers.activations import ACT2FN

            out_c = ACT2FN[gdn.activation](out_c)
        mixed_qkv = out_c.to(mixed_qkv.dtype)
    else:
        if cache is not None:
            mixed_qkv = cache.update_conv_state(mixed_qkv, gdn.layer_idx, conv_kernel_size=gdn.conv_kernel_size)
        mixed_qkv = causal_conv1d_fn(
            mixed_qkv,
            gdn.conv1d.weight.squeeze(1),
            gdn.conv1d.bias,
            activation=gdn.activation,
        )
        if cache is not None:
            mixed_qkv = mixed_qkv[:, :, -seq_len:]

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, -1, gdn.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, gdn.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, gdn.head_v_dim)

    beta = b.sigmoid()
    g = -gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias.float())

    qf = query.float()
    kf = key.float()
    q_norm = (qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)).to(query.dtype)
    k_norm = (kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)).to(key.dtype)
    n_rep_gva = gdn.num_v_heads // gdn.num_k_heads
    q_gva = q_norm.repeat_interleave(n_rep_gva, dim=2) if n_rep_gva > 1 else q_norm
    k_gva = k_norm.repeat_interleave(n_rep_gva, dim=2) if n_rep_gva > 1 else k_norm

    if HAS_FLA and query.is_cuda:
        with torch.cuda.device(query.device):
            if recurrent_state is not None and seq_len == 1:
                core_attn_out, last_recurrent_state = fla_fused_recurrent_gated_delta_rule(
                    q_gva,
                    k_gva,
                    value,
                    g=g,
                    beta=beta,
                    initial_state=recurrent_state,
                    output_final_state=cache is not None,
                    use_qk_l2norm_in_kernel=False,
                )
            else:
                core_attn_out, last_recurrent_state = fla_chunk_gated_delta_rule(
                    q_gva,
                    k_gva,
                    value,
                    g=g,
                    beta=beta,
                    initial_state=recurrent_state,
                    output_final_state=cache is not None,
                    use_qk_l2norm_in_kernel=False,
                )
    else:
        if recurrent_state is not None and seq_len == 1:
            core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
                q_gva,
                k_gva,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=False,
            )
        else:
            core_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
                q_gva,
                k_gva,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=False,
            )

    if cache is not None:
        cache.update_recurrent_state(last_recurrent_state, gdn.layer_idx)

    core_attn_out = _eager_rmsnorm_gated(
        gdn.norm, core_attn_out.reshape(-1, gdn.head_v_dim), z.reshape(-1, gdn.head_v_dim)
    )
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
    return gdn.out_proj(core_attn_out)


def _module_device(mod: nn.Module) -> torch.device:
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    return torch.device("cpu")


def load_qwen4_fp8_pipeline_2gpu(
    model_dir: str | Path,
    *,
    split_layer: Optional[int] = None,
    dev0: torch.device | str = "cuda:0",
    dev1: torch.device | str = "cuda:1",
    ple_device: torch.device | str = "cpu",
    compute_dtype: torch.dtype = torch.bfloat16,
) -> SelectiveQwen4ExpCausalLM:
    """Stream all text layers of a Qwen4 checkpoint across `(dev0, dev1)` via `64 MB` `os.pread`
    + `POSIX_FADV_DONTNEED`, keeping the L1 PLE table on `ple_device` (`cpu`):
    `51.2 GiB` FP8 for `Qwen/Qwen3.8-Flash-Next-FP8` (`qwen4_exp`, 48L), BF16 `ngram_embedding` for
    `OpenUncensored/Qwen4-35B-A3B-Uncensored` (`qwen4_moe`, 40L, 128 shards).

    `split_layer=None` (default) auto-splits at `num_layers // 2` (`24` for 48L, `20` for 40L); rotary embeddings
    are re-materialized per arch from the text config on both devices.
    """
    model_path = Path(model_dir)
    d0 = torch.device(dev0)
    d1 = torch.device(dev1)
    ple_d = torch.device(ple_device)

    raw_cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    arch = arch_from_raw_config(raw_cfg)
    tcfg_dict = _normalize_text_config_dict(_text_config_dict(raw_cfg))
    text_cfg = arch.TextConfig.from_dict(tcfg_dict)
    text_cfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        text_model = arch.TextModel(text_cfg)
        lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False, dtype=compute_dtype)

    num_layers = int(text_cfg.num_hidden_layers)
    if split_layer is None:
        split_layer = num_layers // 2

    text_model.rotary_emb = arch.TextRotaryEmbedding(config=text_cfg).to(d0)
    text_model.rotary_emb_dev1 = (
        text_model.rotary_emb if d0 == d1 else arch.TextRotaryEmbedding(config=text_cfg).to(d1)
    )

    E = int(text_cfg.num_experts)
    I = int(text_cfg.moe_intermediate_size)
    H = int(text_cfg.hidden_size)

    idx_file = model_path / "model.safetensors.index.json"
    if idx_file.exists():
        weight_map: Dict[str, str] = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = "model.safetensors"
        hdr_only = SequentialSafetensorShard(model_path / single, load_data=False)
        weight_map = {k: single for k in hdr_only.keys()}

    has_fp8_experts = _detect_fp8_experts(raw_cfg, weight_map)
    exp_dtype = torch.float8_e4m3fn if has_fp8_experts else compute_dtype

    def _layer_dev(lid: int) -> torch.device:
        return d0 if lid < int(split_layer) else d1

    for lid in range(num_layers):
        layer = text_model.layers[lid]
        ldev = _layer_dev(lid)
        gu_w = torch.empty((E, 2 * I, H), dtype=exp_dtype, device=ldev)
        dn_w = torch.empty((E, H, I), dtype=exp_dtype, device=ldev)
        if has_fp8_experts:
            gu_s = torch.ones((E, (2 * I + 127) // 128, (H + 127) // 128), dtype=torch.float32, device=ldev)
            dn_s = torch.ones((E, (H + 127) // 128, (I + 127) // 128), dtype=torch.float32, device=ldev)
        else:
            gu_s, dn_s = None, None
        layer.mlp.experts = FP8RoutedExperts(gu_w, dn_w, gu_s, dn_s, act_name=text_cfg.hidden_act)

        if layer.ple is not None:
            ng = layer.ple.ple_embedding
            old_emb = ng.ngram_embedding
            ng.layer_multipliers = nn.Buffer(
                arch.build_layer_multipliers(ng.unigram_vocab_size, ng.ngram_size, ng.ple_layer_index, ng.seed).to(ldev)
            )
            ng.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(ng.head_vocab_sizes, dtype=torch.long, device=ldev))
            ng.ngram_heads_offsets = nn.Buffer(torch.tensor(ng.head_offsets, dtype=torch.long, device=ldev))
            if has_fp8_experts:
                ng.ngram_embedding = ShardedFP8Embedding(
                    old_emb.num_embeddings, old_emb.embedding_dim, out_dtype=compute_dtype, device=ple_d
                )
            else:
                ng.ngram_embedding = nn.Embedding(
                    old_emb.num_embeddings, old_emb.embedding_dim, dtype=compute_dtype, device=ple_d
                )
                ng.ngram_embedding.weight.requires_grad_(False)

    needed_shards = select_fp8_shard_filenames(weight_map, mode="full_text", core_start=num_layers // 3)

    ple_shard_re = PLE_SHARD_KEY_RE
    ple_shard_rows: Dict[Tuple[int, int], Tuple[str, str, int]] = {}
    shards_with_ple: Dict[str, List[Tuple[int, int, str]]] = {}
    for k, sfile in weight_map.items():
        if sfile not in needed_shards:
            continue
        m = ple_shard_re.match(k)
        if m:
            shards_with_ple.setdefault(sfile, []).append((int(m.group(1)), int(m.group(2)), k))

    for sfile, items in shards_with_ple.items():
        hdr_sf = SequentialSafetensorShard(model_path / sfile, load_data=False)
        for lid, sidx, k in items:
            ple_shard_rows[(lid, sidx)] = (sfile, k, int(hdr_sf.shape_of(k)[0]))

    ple_offsets: Dict[Tuple[int, int], int] = {}
    by_ple_layer: Dict[int, List[Tuple[int, int]]] = {}
    for (lid, sidx), (_, _, rows) in ple_shard_rows.items():
        by_ple_layer.setdefault(lid, []).append((sidx, rows))
    for lid, lst in by_ple_layer.items():
        lst.sort(key=lambda x: x[0])
        cur = 0
        for sidx, rows in lst:
            ple_offsets[(lid, sidx)] = cur
            cur += rows

    exp_re = re.compile(
        r"^layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
    )
    fused_exp_re = re.compile(r"^layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)(?:_(scale_inv))?$")
    ple_sub_re = re.compile(
        r"^layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.(?:shard_(\d+)\.weight|(weight_scale)|weight)$"
    )
    layer_num_re = re.compile(r"^layers\.(\d+)\.")

    def _assign_module_attr(root_mod: nn.Module, dotted: str, tensor: torch.Tensor, target_dev: torch.device) -> None:
        parts = dotted.split(".")
        mod = root_mod
        for p in parts[:-1]:
            mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
        leaf = parts[-1]
        if not tensor.is_floating_point():
            t_dev = tensor.to(device=target_dev)
        elif leaf in ("A_log", "dt_bias"):
            t_dev = tensor.to(device=target_dev, dtype=torch.float32)
        else:
            t_dev = tensor.to(device=target_dev, dtype=compute_dtype)
        existing = getattr(mod, leaf, None)
        if isinstance(existing, nn.Parameter):
            setattr(mod, leaf, nn.Parameter(t_dev, requires_grad=False))
        else:
            mod.register_buffer(leaf, t_dev, persistent=True)

    shards_to_keys: Dict[str, List[str]] = {}
    for k, sfile in weight_map.items():
        if sfile in needed_shards and not k.startswith(("model.visual.", "mtp.")):
            shards_to_keys.setdefault(sfile, []).append(k)

    for idx_s, sfile in enumerate(needed_shards, 1):
        keys = shards_to_keys.get(sfile, [])
        if not keys:
            continue
        sf = SequentialSafetensorShard(model_path / sfile, load_data=True)
        try:
            for k in keys:
                if k == "lm_head.weight":
                    lm_head.weight = nn.Parameter(
                        sf.get_tensor(k).to(device=d1, dtype=compute_dtype), requires_grad=False
                    )
                    continue

                sub = k.removeprefix("model.language_model.").removeprefix("model.")
                m_lay = layer_num_re.match(sub)
                if m_lay:
                    tdev = _layer_dev(int(m_lay.group(1)))
                elif sub.startswith("embed_tokens."):
                    tdev = d0
                else:
                    tdev = d1  # `hyper_connection_mixer.*` lives with final layer + `lm_head` on `d1`

                m_exp = exp_re.match(sub)
                if m_exp:
                    lid, eid, proj_name, kind = (
                        int(m_exp.group(1)),
                        int(m_exp.group(2)),
                        m_exp.group(3),
                        m_exp.group(4),
                    )
                    experts_mod: FP8RoutedExperts = text_model.layers[lid].mlp.experts
                    t = sf.get_tensor(k)
                    if kind == "weight":
                        if proj_name == "gate_proj":
                            experts_mod.gate_up_proj[eid, :I].copy_(t)
                        elif proj_name == "up_proj":
                            experts_mod.gate_up_proj[eid, I:].copy_(t)
                        else:
                            experts_mod.down_proj[eid].copy_(t)
                    else:
                        s_i = I // 128
                        if proj_name == "gate_proj":
                            experts_mod.gate_up_scale_inv[eid, :s_i].copy_(t.float())
                        elif proj_name == "up_proj":
                            experts_mod.gate_up_scale_inv[eid, s_i:].copy_(t.float())
                        else:
                            experts_mod.down_scale_inv[eid].copy_(t.float())
                    continue

                m_fexp = fused_exp_re.match(sub)
                if m_fexp:
                    lid, pname, is_scale = int(m_fexp.group(1)), m_fexp.group(2), m_fexp.group(3)
                    experts_mod = text_model.layers[lid].mlp.experts
                    t = sf.get_tensor(k)
                    if is_scale:
                        (experts_mod.gate_up_scale_inv if pname == "gate_up_proj" else experts_mod.down_scale_inv).copy_(
                            t.float()
                        )
                    else:
                        (experts_mod.gate_up_proj if pname == "gate_up_proj" else experts_mod.down_proj).copy_(t)
                    continue

                m_ple = ple_sub_re.match(sub)
                if m_ple:
                    lid = int(m_ple.group(1))
                    sidx_str, wscale_str = m_ple.group(2), m_ple.group(3)
                    emb_mod = text_model.layers[lid].ple.ple_embedding.ngram_embedding
                    t = sf.get_tensor(k)
                    if sidx_str is not None:
                        off = ple_offsets[(lid, int(sidx_str))]
                        emb_mod.weight[off : off + t.shape[0]].copy_(t)
                    elif wscale_str is not None:
                        emb_mod.weight_scale.copy_(t.float().reshape(-1)[:1])
                    else:
                        emb_mod.weight.copy_(t)
                    continue

                _assign_module_attr(text_model, sub, sf.get_tensor(k), tdev)
        finally:
            sf.close()
        if idx_s % 25 == 0 or idx_s == len(needed_shards):
            print(f"[pipe-load] {idx_s}/{len(needed_shards)} shards streamed ({d0} | {d1})", flush=True)

    wrapper = SelectiveQwen4ExpCausalLM(text_model=text_model, lm_head=lm_head, config=text_cfg)
    wrapper.split_layer = int(split_layer)
    wrapper.dev0 = d0
    wrapper.dev1 = d1

    # Tied-embedding checkpoints store no `lm_head.weight` -> share `embed_tokens` (copied onto `d1`)
    if (
        lm_head is not None
        and getattr(text_cfg, "tie_word_embeddings", False)
        and lm_head.weight.device.type == "meta"
        and text_model.embed_tokens is not None
        and text_model.embed_tokens.weight.device.type != "meta"
    ):
        lm_head.weight = nn.Parameter(
            text_model.embed_tokens.weight.to(device=d1, dtype=compute_dtype), requires_grad=False
        )

    meta_names = [
        name
        for name, t in list(wrapper.named_parameters()) + list(wrapper.named_buffers())
        if t is not None and t.device.type == "meta"
    ]
    if meta_names:
        raise RuntimeError(f"2-GPU pipeline loader left {len(meta_names)} meta tensors: {meta_names[:10]}")
    wrapper.arch = arch  # type: ignore[attr-defined]
    wrapper.has_fp8_experts = bool(has_fp8_experts)  # type: ignore[attr-defined]
    return wrapper


#: Architecture-agnostic alias of `load_qwen4_fp8_pipeline_2gpu` (auto-splits at `num_layers // 2`).
load_qwen4_pipeline_2gpu = load_qwen4_fp8_pipeline_2gpu


def bind_loop_pipeline_devices(loop_model: LoopedQwen4Exp) -> LoopedQwen4Exp:
    """Place `workspace_entry` & `cross_pass_mixers` onto the exact GPU of their target decoder layer."""
    core_start_dev = _module_device(loop_model.text_model.layers[loop_model.loop_cfg.core_start])
    loop_model.workspace_entry.to(core_start_dev)
    for lid_str, mod in loop_model.cross_pass_mixers.items():
        ldev = _module_device(loop_model.text_model.layers[int(lid_str)])
        mod.to(ldev)
    return loop_model


@torch.no_grad()
def produce_boundary_anchor_pipeline(loop_model: LoopedQwen4Exp, input_ids: torch.Tensor) -> torch.Tensor:
    """Compute `[B, S, 4 * D]` Boundary-`core_start` anchor across pipeline devices."""
    tm = loop_model.text_model
    edev = _module_device(tm.embed_tokens)
    ids_e = input_ids.to(edev)
    embeds = tm.embed_tokens(ids_e)
    p3 = torch.arange(ids_e.shape[1], device=edev, dtype=torch.long).view(1, 1, -1).expand(3, ids_e.shape[0], -1)
    pos_e = tm.rotary_emb(embeds, p3)
    h = embeds.repeat(1, 1, loop_model.config.hc_count)
    for lid in range(loop_model.loop_cfg.core_start):
        layer = tm.layers[lid]
        ldev = _module_device(layer)
        if h.device != ldev:
            h = h.to(ldev)
        pe = pos_e if ldev == edev else tuple(x.to(ldev) for x in pos_e)
        h = loop_model._run_single_layer(layer, h, pe, ple_input_ids=ids_e.to(ldev))
    return h.detach()


def _move_layer_preserving_ple_table(layer: nn.Module, target_dev: torch.device) -> None:
    """Move a `Qwen4Exp` decoder layer to `target_dev` without touching the `51.2 GiB` CPU PLE embedding table."""
    if layer is None:
        return
    saved_ngram = None
    if getattr(layer, "ple", None) is not None and getattr(layer.ple, "ple_embedding", None) is not None:
        saved_ngram = layer.ple.ple_embedding.ngram_embedding
        layer.ple.ple_embedding.ngram_embedding = None
    try:
        layer.to(target_dev)
    finally:
        if saved_ngram is not None:
            layer.ple.ple_embedding.ngram_embedding = saved_ngram


def stash_prelude_for_2gpu_sft(
    loop_model: LoopedQwen4Exp,
    *,
    sft_split_layer: int = 30,
    dev0: torch.device | str = "cuda:0",
    dev1: torch.device | str = "cuda:1",
) -> Dict[str, object]:
    """Temporarily offload `embed_tokens + L0..core_start-1` (`~24 GiB`) to CPU RAM and rebalance `L16..47`
    across `(dev0, dev1)` so 2-GPU packed `24k` SFT runs 100% in HBM with `35-50 GiB` free VRAM per GPU.
    """
    import gc

    d0 = torch.device(dev0)
    d1 = torch.device(dev1)
    cpu = torch.device("cpu")
    tm = loop_model.text_model
    orig_layer_devs = {lid: _module_device(tm.layers[lid]) for lid in range(int(loop_model.config.num_hidden_layers))}
    orig_embed_dev = _module_device(tm.embed_tokens) if tm.embed_tokens is not None else cpu

    if tm.embed_tokens is not None:
        tm.embed_tokens.to(cpu)
    for lid in range(loop_model.loop_cfg.core_start):
        _move_layer_preserving_ple_table(tm.layers[lid], cpu)

    for lid in range(loop_model.loop_cfg.core_start, int(loop_model.config.num_hidden_layers)):
        tdev = d0 if lid < int(sft_split_layer) else d1
        if _module_device(tm.layers[lid]) != tdev:
            _move_layer_preserving_ple_table(tm.layers[lid], tdev)

    bind_loop_pipeline_devices(loop_model)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"orig_layer_devs": orig_layer_devs, "orig_embed_dev": orig_embed_dev}


def restore_prelude_for_2gpu_infer(loop_model: LoopedQwen4Exp, stash_meta: Dict[str, object]) -> None:
    """Restore `embed_tokens + L0..47` onto their original inference pipeline devices in `< 3s` (zero disk IO)."""
    import gc

    tm = loop_model.text_model
    orig_layer_devs: Dict[int, torch.device] = stash_meta["orig_layer_devs"]  # type: ignore[assignment]
    orig_embed_dev: torch.device = stash_meta["orig_embed_dev"]  # type: ignore[assignment]

    for lid in range(loop_model.loop_cfg.core_start, int(loop_model.config.num_hidden_layers)):
        tdev = orig_layer_devs[lid]
        if _module_device(tm.layers[lid]) != tdev:
            _move_layer_preserving_ple_table(tm.layers[lid], tdev)

    if tm.embed_tokens is not None:
        tm.embed_tokens.to(orig_embed_dev)
    for lid in range(loop_model.loop_cfg.core_start):
        _move_layer_preserving_ple_table(tm.layers[lid], orig_layer_devs[lid])

    bind_loop_pipeline_devices(loop_model)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def forward_from_anchor_pipeline(
    loop_model: LoopedQwen4Exp,
    anchor_h: torch.Tensor,
    *,
    position_ids: Optional[torch.Tensor] = None,
    num_passes: int = 3,
    doc_ids: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    conv_mask: Optional[torch.Tensor] = None,
    zero_gates: bool = False,
    anchor_only: bool = False,
    return_teacher_coda: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Differentiable (`grad_checkpoint`) multi-pass forward from Boundary-16 `anchor_h` across `(dev0, dev1)`
    supporting both packed multi-doc SFT (`cu_seqlens`, `doc_ids`, `position_ids`) and Stage 2 RLVR.
    """
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    bind_loop_pipeline_devices(loop_model)
    tm = loop_model.text_model
    lcfg = loop_model.loop_cfg
    T = int(num_passes)
    n_layers = int(loop_model.config.num_hidden_layers)
    mixer_set = set(lcfg.mixer_layers)
    use_ckpt = bool(loop_model.training and lcfg.grad_checkpoint)

    bsz, seq_len = anchor_h.shape[:2]
    distinct_devs = set()
    layer_devs: Dict[int, torch.device] = {}
    for lid in range(lcfg.core_start, n_layers):
        ld = _module_device(tm.layers[lid])
        layer_devs[lid] = ld
        distinct_devs.add(ld)

    pos_by_dev: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
    doc_by_dev: Dict[torch.device, Optional[torch.Tensor]] = {}
    cu_by_dev: Dict[torch.device, Optional[torch.Tensor]] = {}
    cm_by_dev: Dict[torch.device, Optional[torch.Tensor]] = {}

    for dev in distinct_devs:
        rot = (
            tm.rotary_emb
            if dev == _module_device(tm.rotary_emb)
            else (
                tm.rotary_emb_dev1
                if hasattr(tm, "rotary_emb_dev1") and dev == _module_device(tm.rotary_emb_dev1)
                else tm.rotary_emb.to(dev)
            )
        )
        if position_ids is None:
            p3 = torch.arange(seq_len, device=dev, dtype=torch.long).view(1, 1, seq_len).expand(3, bsz, seq_len)
        elif position_ids.ndim == 2:
            p3 = position_ids.to(dev).unsqueeze(0).expand(3, bsz, seq_len)
        else:
            p3 = position_ids.to(dev)
        dummy = torch.empty((bsz, seq_len, 1), dtype=anchor_h.dtype, device=dev)
        pos_by_dev[dev] = rot(dummy, p3)
        doc_by_dev[dev] = doc_ids.to(dev) if doc_ids is not None else None
        cu_by_dev[dev] = cu_seqlens.to(dev) if cu_seqlens is not None else None
        cm_by_dev[dev] = conv_mask.to(dev) if conv_mask is not None else None

    mixer_dev = _module_device(tm.hyper_connection_mixer)

        # Pass 0 + optional stock T=1 teacher (detached)
    is_core_exit = lcfg.mixer_source == "core_exit"
    prev_mixer_taps: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        loop_model._set_core_lora_state(False)
        loop_model._set_coda_lora_state(False)
        h = anchor_h.detach()
        for lid in range(lcfg.core_start, lcfg.core_end):
            ldev = layer_devs[lid]
            h = h.to(ldev)
            if not is_core_exit and lid in mixer_set and T > 1:
                prev_mixer_taps[lid] = h.detach()
            h = loop_model._run_single_layer(
                tm.layers[lid],
                h,
                pos_by_dev[ldev],
                doc_ids=doc_by_dev[ldev],
                cu_seqlens=cu_by_dev[ldev],
                conv_mask=cm_by_dev[ldev],
            )
        s_0 = h.detach()

        teacher_h = None
        if return_teacher_coda or T == 1:
            ht = s_0
            for lid in range(lcfg.core_end, n_layers):
                ldev = layer_devs[lid]
                ht = loop_model._run_single_layer(
                    tm.layers[lid],
                    ht.to(ldev),
                    pos_by_dev[ldev],
                    doc_ids=doc_by_dev[ldev],
                    cu_seqlens=cu_by_dev[ldev],
                    conv_mask=cm_by_dev[ldev],
                )
            coda_t1 = tm.hyper_connection_mixer(ht.to(mixer_dev)).detach()
            if return_teacher_coda:
                teacher_h = coda_t1
            if T == 1:
                return coda_t1, teacher_h

    entry_dev = _module_device(loop_model.workspace_entry)
    s_prev = s_0

    for p in range(1, T):
        p_eff, r_eff = lcfg.pass_indices(p, T)
        anc_d = anchor_h.detach().to(entry_dev)
        sp_d = s_prev.to(entry_dev)
        we_has_grad = anc_d.requires_grad or sp_d.requires_grad or any(
            prm.requires_grad for prm in loop_model.workspace_entry.parameters()
        )
        if use_ckpt and we_has_grad:
            x_p = grad_checkpoint(
                lambda a_in, s_in, _pe=p_eff, _re=r_eff: loop_model.workspace_entry(
                    a_in, s_in, _pe, _re, zero_gates=zero_gates, anchor_only=anchor_only
                ),
                anc_d,
                sp_d,
                use_reentrant=False,
            )
        else:
            x_p = loop_model.workspace_entry(
                anc_d, sp_d, p_eff, r_eff, zero_gates=zero_gates, anchor_only=anchor_only
            )

        next_taps: Dict[int, torch.Tensor] = {}
        h_cur = x_p
        for lid in range(lcfg.core_start, lcfg.core_end):
            ldev = layer_devs[lid]
            if h_cur.device != ldev:
                h_cur = h_cur.to(ldev)
            if lid in mixer_set:
                mp = s_prev.to(ldev) if is_core_exit else prev_mixer_taps[lid].to(ldev)
                if not is_core_exit and p < T - 1:
                    next_taps[lid] = h_cur
                mix_mod = loop_model.cross_pass_mixers[str(lid)]
                mix_has_grad = h_cur.requires_grad or mp.requires_grad or any(
                    prm.requires_grad for prm in mix_mod.parameters()
                )
                if use_ckpt and mix_has_grad:
                    h_cur = grad_checkpoint(
                        lambda xi, mi, _mm=mix_mod, _pe=p_eff, _re=r_eff: _mm(
                            xi, mi, _pe, _re, zero_gates=zero_gates, anchor_only=anchor_only
                        ),
                        h_cur,
                        mp,
                        use_reentrant=False,
                    )
                else:
                    h_cur = mix_mod(h_cur, mp, p_eff, r_eff, zero_gates=zero_gates, anchor_only=anchor_only)
            h_cur = loop_model._run_layer_maybe_ckpt(
                lid,
                h_cur,
                pos_by_dev[ldev],
                p_eff=p_eff,
                r_eff=r_eff,
                is_core_extra=True,
                use_ckpt=use_ckpt,
                doc_ids=doc_by_dev[ldev],
                cu_seqlens=cu_by_dev[ldev],
                conv_mask=cm_by_dev[ldev],
            )
        prev_mixer_taps = next_taps
        s_prev = h_cur

    loop_model._set_core_lora_state(False)
    coda_active = not zero_gates
    loop_model._set_coda_lora_state(coda_active)
    h_coda = s_prev
    for lid in range(lcfg.core_end, n_layers):
        ldev = layer_devs[lid]
        if h_coda.device != ldev:
            h_coda = h_coda.to(ldev)
        h_coda = loop_model._run_layer_maybe_ckpt(
            lid,
            h_coda,
            pos_by_dev[ldev],
            p_eff=None,
            r_eff=None,
            is_core_extra=False,
            use_ckpt=use_ckpt and coda_active,
            doc_ids=doc_by_dev[ldev],
            cu_seqlens=cu_by_dev[ldev],
            conv_mask=cm_by_dev[ldev],
        )
    loop_model._set_coda_lora_state(False)
    last_h = tm.hyper_connection_mixer(h_coda.to(mixer_dev))
    return last_h, teacher_h


@dataclass
class GeneratedSample:
    token_ids: List[int]
    finish_reason: str  # "stop" | "length"


def _compact_hybrid_cache(cache, keep_idx_cpu: torch.Tensor) -> None:
    """Slice active batch rows `keep_idx_cpu` in-place across initialized QSA, GDN, and PLE cache layers
    (plus the per-layer raw QSA indexer key side-store on `transformers>=5.26`)."""
    for layer in cache.layers:
        if hasattr(layer, "is_conv_states_initialized"):
            layer.reorder_cache(keep_idx_cpu)
        elif getattr(layer, "is_initialized", False) and getattr(layer, "keys", None) is not None and layer.keys.numel() > 0:
            layer.reorder_cache(keep_idx_cpu)
    compact_indexer_raw_keys(cache, keep_idx_cpu)


class BatchedLoopedKVGenerator:
    """Exact Hybrid KV + GDN + PLE Cached Generator for `LoopedQwen4Exp` (1-GPU or 2-GPU pipeline)."""

    def __init__(self, loop_model: LoopedQwen4Exp) -> None:
        self.model = loop_model
        self.text_model = self.model.text_model
        self.config = self.model.config
        self.n_layers = int(self.config.num_hidden_layers)
        self.rotary_by_dev: Dict[torch.device, nn.Module] = {}
        self.refresh_devices()

    def refresh_devices(self) -> None:
        """Re-query per-layer devices (e.g. after SFT/infer pipeline rebalance or adapter re-wrap)."""
        bind_loop_pipeline_devices(self.model)
        self.layer_devs = [_module_device(self.text_model.layers[i]) for i in range(self.n_layers)]
        self.embed_dev = _module_device(self.text_model.embed_tokens)
        self.head_dev = _module_device(self.model.lm_head)
        self.mixer_dev = _module_device(self.text_model.hyper_connection_mixer)

        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRotaryEmbedding

        self.rotary_by_dev = {}
        for dev in set(self.layer_devs + [self.embed_dev, self.head_dev]):
            if dev == _module_device(self.text_model.rotary_emb):
                self.rotary_by_dev[dev] = self.text_model.rotary_emb
            elif hasattr(self.text_model, "rotary_emb_dev1") and dev == _module_device(self.text_model.rotary_emb_dev1):
                self.rotary_by_dev[dev] = self.text_model.rotary_emb_dev1
            else:
                self.rotary_by_dev[dev] = Qwen4ExpTextRotaryEmbedding(config=self.config).to(dev)

    def _run_cached_layer(
        self,
        lid: int,
        stream_h: torch.Tensor,
        pos_by_dev: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]],
        cache,
        *,
        conv_mask: Optional[torch.Tensor] = None,
        ple_input_ids: Optional[torch.Tensor] = None,
        pad_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        layer = self.text_model.layers[lid]
        ldev = self.layer_devs[lid]
        if stream_h.device != ldev:
            stream_h = stream_h.to(ldev)
        import contextlib

        ctx_dev = torch.cuda.device(ldev) if ldev.type == "cuda" else contextlib.nullcontext()
        with ctx_dev:
            if layer.ple is not None:
                pids = ple_input_ids.to(ldev)
                cm = conv_mask.to(ldev) if conv_mask is not None else None
                stream_h = stream_h + layer.ple(stream_h, pids, cache, conv_mask=cm)

            mixed_attn, hyper_in, inj_attn = layer.attn_hyper_connection(stream_h)
            if layer.layer_type == "linear_attention":
                cm = conv_mask.to(ldev) if conv_mask is not None else None
                attn_out = _cached_gdn_forward_gva_safe(layer.linear_attn, mixed_attn, cache=cache, attention_mask=cm)
            else:
                attn_out, _ = patched_qwen4_attention_forward(
                    layer.self_attn, mixed_attn, pos_by_dev[ldev], cache=cache, pad_lens=pad_lens
                )
            stream_h = hyper_in + (attn_out.unsqueeze(-2) * inj_attn.unsqueeze(-1)).flatten(-2)

            mixed_mlp, hyper_in2, inj_mlp = layer.mlp_hyper_connection(stream_h)
            mlp_out = layer.mlp(mixed_mlp)
            stream_h = hyper_in2 + (mlp_out.unsqueeze(-2) * inj_mlp.unsqueeze(-1)).flatten(-2)
            return stream_h

    @torch.no_grad()
    def step_cached(
        self,
        input_ids: torch.Tensor,  # [B, S]
        pos_ids_step: torch.Tensor,  # [B, S] int64
        base_cache,
        extra_caches: Sequence,
        cos_sin_history: Dict[torch.device, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]],
        *,
        num_passes: int = 3,
        conv_mask: Optional[torch.Tensor] = None,
        pad_lens: Optional[torch.Tensor] = None,
        zero_gates: bool = False,
        anchor_only: bool = False,
        control_t1: bool = False,
        apply_loop_cd: bool = False,
        loop_cd_omega: float = 0.0,
        loop_cd_ref: Optional[str] = None,
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        """Advance hybrid KV + GDN + PLE caches by `S` tokens (`S >= 1` prefill or `S == 1` decode)."""
        self.model.eval()
        lcfg = self.model.loop_cfg
        T = 1 if control_t1 else int(num_passes)
        mixer_set = set(lcfg.mixer_layers)

        ids_e = input_ids.to(self.embed_dev)
        embeds = self.text_model.embed_tokens(ids_e)  # [B, S, D]

        # Incrementally extend cached RoPE `(cos, sin)` in O(S) work per step on each pipeline GPU
        pos_by_dev: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
        for dev, rot_mod in self.rotary_by_dev.items():
            p3 = pos_ids_step.to(dev).unsqueeze(0).expand(3, input_ids.shape[0], input_ids.shape[1])
            dummy = torch.empty((input_ids.shape[0], input_ids.shape[1], 1), dtype=embeds.dtype, device=dev)
            c_new, s_new = rot_mod(dummy, p3)
            c_prev, s_prev_buf = cos_sin_history.get(dev, (None, None))
            c_full = c_new if c_prev is None else torch.cat([c_prev, c_new], dim=1)
            s_full = s_new if s_prev_buf is None else torch.cat([s_prev_buf, s_new], dim=1)
            cos_sin_history[dev] = (c_full, s_full)
            pos_by_dev[dev] = (c_full, s_full)

        ple_ids = ids_e
        if conv_mask is not None and self.config.ple_layer_ids:
            eos = self.config.eos_token_id[0] if isinstance(self.config.eos_token_id, list) else self.config.eos_token_id
            ple_ids = torch.where(conv_mask.to(self.embed_dev), ids_e, eos)

        # 1. Prelude `0 .. core_start - 1`
        stream_h = embeds.repeat(1, 1, self.config.hc_count)
        for lid in range(lcfg.core_start):
            stream_h = self._run_cached_layer(
                lid, stream_h, pos_by_dev, base_cache, conv_mask=conv_mask, ple_input_ids=ple_ids, pad_lens=pad_lens
            )
        anchor_h = stream_h

        # 2. Control T=1 arm (`control_t1=True`)
        if control_t1:
            self.model._set_core_lora_state(True, 0, 0)
            self.model._set_coda_lora_state(True)
            h_c = anchor_h
            for lid in range(lcfg.core_start, self.n_layers):
                if lid == lcfg.core_end:
                    self.model._set_core_lora_state(False)
                h_c = self._run_cached_layer(lid, h_c, pos_by_dev, base_cache, conv_mask=conv_mask, pad_lens=pad_lens)
            self.model._set_coda_lora_state(False)
            h_tail = h_c if return_all_logits else h_c[:, -1:, :]
            mixed = self.text_model.hyper_connection_mixer(h_tail.to(self.mixer_dev))
            return self.model.lm_head(mixed.to(self.head_dev))

        # 3. Pass 0 (`core_lora` OFF, `coda_lora` OFF)
        self.model._set_core_lora_state(False)
        self.model._set_coda_lora_state(False)
        is_core_exit = lcfg.mixer_source == "core_exit"
        prev_mixer_taps: Dict[int, torch.Tensor] = {}
        h = anchor_h
        for lid in range(lcfg.core_start, lcfg.core_end):
            if not is_core_exit and lid in mixer_set and T > 1:
                prev_mixer_taps[lid] = h
            h = self._run_cached_layer(lid, h, pos_by_dev, base_cache, conv_mask=conv_mask, pad_lens=pad_lens)
        s_0 = h

        if T == 1:
            for lid in range(lcfg.core_end, self.n_layers):
                h = self._run_cached_layer(lid, h, pos_by_dev, base_cache, conv_mask=conv_mask, pad_lens=pad_lens)
            h_tail = h if return_all_logits else h[:, -1:, :]
            mixed = self.text_model.hyper_connection_mixer(h_tail.to(self.mixer_dev))
            return self.model.lm_head(mixed.to(self.head_dev))

        # 4. Extra Recurrent Passes `p = 1 .. T - 1` (each using its own `extra_caches[p - 1]`)
        s_prev = s_0
        s_penultimate: Optional[torch.Tensor] = None
        entry_dev = _module_device(self.model.workspace_entry)

        for p in range(1, T):
            if p == T - 1:
                s_penultimate = s_prev
            p_eff, r_eff = lcfg.pass_indices(p, T)
            x_p = self.model.workspace_entry(
                anchor_h.to(entry_dev),
                s_prev.to(entry_dev),
                p_eff,
                r_eff,
                zero_gates=zero_gates,
                anchor_only=anchor_only,
            )
            self.model._set_core_lora_state(True, p_eff, r_eff)
            next_mixer_taps: Dict[int, torch.Tensor] = {}
            h_cur = x_p
            p_cache = extra_caches[p - 1]

            for lid in range(lcfg.core_start, lcfg.core_end):
                if lid in mixer_set:
                    mix_mod = self.model.cross_pass_mixers[str(lid)]
                    mdev = _module_device(mix_mod)
                    h_m = h_cur.to(mdev)
                    m_in = s_prev.to(mdev) if is_core_exit else prev_mixer_taps[lid].to(mdev)
                    if not is_core_exit and p < T - 1:
                        next_mixer_taps[lid] = h_m
                    h_cur = mix_mod(
                        h_m,
                        m_in,
                        p_eff,
                        r_eff,
                        zero_gates=zero_gates,
                        anchor_only=anchor_only,
                    )
                h_cur = self._run_cached_layer(
                    lid, h_cur, pos_by_dev, p_cache, conv_mask=conv_mask, pad_lens=pad_lens
                )
            prev_mixer_taps = next_mixer_taps
            s_prev = h_cur

        self.model._set_core_lora_state(False)

        # 5. Optional LoopCD-Hidden right before Coda `L32`
        coda_in = s_prev
        omega = float(loop_cd_omega)
        eff_cd_ref = lcfg.loop_cd_ref if loop_cd_ref is None else str(loop_cd_ref)
        if apply_loop_cd and not zero_gates and omega != 0.0 and T >= 2:
            ref_s = s_0 if eff_cd_ref == "first" else (s_penultimate if s_penultimate is not None else s_0)
            coda_in = apply_loop_cd_hidden(
                s_prev,
                ref_s.to(s_prev.device),
                omega,
                hc_count=lcfg.hc_count,
                rms_match_streams=lcfg.loop_cd_rms_match,
                rms_mode=lcfg.loop_cd_rms_mode,
            )

        # 6. Coda `core_end .. num_layers - 1`
        self.model._set_coda_lora_state(not zero_gates)
        h_coda = coda_in
        for lid in range(lcfg.core_end, self.n_layers):
            h_coda = self._run_cached_layer(
                lid, h_coda, pos_by_dev, base_cache, conv_mask=conv_mask, pad_lens=pad_lens
            )
        self.model._set_coda_lora_state(False)

        h_tail = h_coda if return_all_logits else h_coda[:, -1:, :]
        mixed = self.text_model.hyper_connection_mixer(h_tail.to(self.mixer_dev))
        return self.model.lm_head(mixed.to(self.head_dev))

    @torch.no_grad()
    def generate_batch(
        self,
        prompt_token_ids: Sequence[Sequence[int]],
        *,
        num_passes: int = 3,
        loop_cd_omega: float = 0.0,
        loop_cd_ref: Optional[str] = None,
        zero_gates: bool = False,
        anchor_only: bool = False,
        control_t1: bool = False,
        max_new_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        stop_token_ids: Sequence[int] = (248046, 248044),
        pad_token_id: Optional[int] = None,
        seed: int = 42,
        log_every: int = 256,
        compact_finished: bool = True,
        prefill_chunk_size: int = 128,
    ) -> List[GeneratedSample]:
        """Left-padded batched autoregressive generation with exact per-row RoPE, GDN, PLE, QSA masking,
        chunked prefill (`< 1.5 GiB` activation VRAM at `B=52`), and lossless active-row KV+GDN cache compaction.
        """
        import time
        from transformers.cache_utils import DynamicCache

        bsz = len(prompt_token_ids)
        if bsz == 0:
            return []
        if pad_token_id is None:
            eos_cfg = self.config.eos_token_id
            pad_token_id = int(eos_cfg[0] if isinstance(eos_cfg, list) else (eos_cfg if eos_cfg is not None else 0))

        lens = [len(p) for p in prompt_token_ids]
        max_p = max(lens)
        pad_lens = torch.tensor([max_p - ln for ln in lens], dtype=torch.long)

        prefill_ids = torch.full((bsz, max_p), int(pad_token_id), dtype=torch.long)
        conv_mask = torch.zeros((bsz, max_p), dtype=torch.bool)
        for i, p in enumerate(prompt_token_ids):
            pl = max_p - len(p)
            prefill_ids[i, pl:] = torch.tensor(p, dtype=torch.long)
            conv_mask[i, pl:] = True

        pos_prefill = (conv_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        has_pad = bool((pad_lens > 0).any().item())

        T = 1 if control_t1 else int(num_passes)
        base_cache = DynamicCache(config=self.config)
        extra_caches = [DynamicCache(config=self.config) for _ in range(max(0, T - 1))]
        cos_sin_hist: Dict[torch.device, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = {}

        t0 = time.perf_counter()
        step_chunk = int(prefill_chunk_size) if (prefill_chunk_size is not None and int(prefill_chunk_size) > 0) else max_p
        logits = None
        for c0 in range(0, max_p, step_chunk):
            c1 = min(max_p, c0 + step_chunk)
            logits = self.step_cached(
                prefill_ids[:, c0:c1],
                pos_prefill[:, c0:c1],
                base_cache,
                extra_caches,
                cos_sin_hist,
                num_passes=T,
                conv_mask=conv_mask[:, c0:c1] if has_pad else None,
                pad_lens=pad_lens if has_pad else None,
                zero_gates=zero_gates,
                anchor_only=anchor_only,
                control_t1=control_t1,
                apply_loop_cd=(loop_cd_omega != 0.0),
                loop_cd_omega=loop_cd_omega,
                loop_cd_ref=loop_cd_ref,
                return_all_logits=False,
            )[:, -1, :]  # [B, V]
        assert logits is not None

        gen_rng = torch.Generator(device=logits.device)
        gen_rng.manual_seed(int(seed))

        stop_set = set(int(x) for x in stop_token_ids)
        active_orig_idx: List[int] = list(range(bsz))
        finished_cpu: List[bool] = [False] * bsz
        finished_dev = torch.zeros(bsz, dtype=torch.bool, device=logits.device)
        out_tokens: List[List[int]] = [[] for _ in range(bsz)]
        finish_reasons = ["length"] * bsz
        cur_real_lens = torch.tensor(lens, dtype=torch.long)

        def _sample_next(step_logits: torch.Tensor) -> torch.Tensor:
            if temperature <= 1e-6:
                return step_logits.argmax(dim=-1)
            scaled = step_logits.float() / float(temperature)
            if top_k is not None and 0 < int(top_k) < scaled.shape[-1]:
                k = int(top_k)
                topk_vals, _ = torch.topk(scaled, k, dim=-1)
                scaled = scaled.masked_fill(scaled < topk_vals[:, -1:], float("-inf"))
            if top_p is not None and 0.0 < float(top_p) < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs - F.softmax(sorted_logits, dim=-1) > float(top_p)
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
            probs = F.softmax(scaled, dim=-1)
            return torch.multinomial(probs, num_samples=1, generator=gen_rng).squeeze(-1)

        for step_idx in range(int(max_new_tokens)):
            next_tok = _sample_next(logits)
            if not compact_finished and any(finished_cpu):
                next_tok = torch.where(finished_dev, torch.full_like(next_tok, int(pad_token_id)), next_tok)
            # Single tiny D2H transfer (`<= 52` int64s) for the entire decode iteration!
            tok_cpu_t = next_tok.cpu()
            tok_cpu = tok_cpu_t.tolist()

            newly_finished = False
            for loc_i, orig_i in enumerate(active_orig_idx):
                if not finished_cpu[loc_i]:
                    t_val = int(tok_cpu[loc_i])
                    if t_val in stop_set:
                        finish_reasons[orig_i] = "stop"
                        finished_cpu[loc_i] = True
                        newly_finished = True
                    else:
                        out_tokens[orig_i].append(t_val)

            if all(finished_cpu) or step_idx + 1 >= int(max_new_tokens):
                break

            if newly_finished:
                if compact_finished:
                    keep_list = [j for j, f in enumerate(finished_cpu) if not f]
                    keep_cpu = torch.tensor(keep_list, dtype=torch.long)
                    active_orig_idx = [active_orig_idx[j] for j in keep_list]
                    tok_cpu_t = tok_cpu_t.index_select(0, keep_cpu)
                    finished_cpu = [False] * len(keep_list)
                    finished_dev = torch.zeros(len(keep_list), dtype=torch.bool, device=logits.device)
                    cur_real_lens = cur_real_lens.index_select(0, keep_cpu)
                    pad_lens = pad_lens.index_select(0, keep_cpu)
                    has_pad = bool((pad_lens > 0).any().item())
                    _compact_hybrid_cache(base_cache, keep_cpu)
                    for ec in extra_caches:
                        _compact_hybrid_cache(ec, keep_cpu)
                    for dev, (c_prev, s_prev_buf) in list(cos_sin_hist.items()):
                        kd = keep_cpu.to(dev)
                        cos_sin_hist[dev] = (
                            None if c_prev is None else c_prev.index_select(0, kd),
                            None if s_prev_buf is None else s_prev_buf.index_select(0, kd),
                        )
                else:
                    finished_dev = torch.tensor(finished_cpu, dtype=torch.bool, device=logits.device)

            pos_step = cur_real_lens.unsqueeze(1)  # [B_alive, 1]
            cur_real_lens = cur_real_lens + 1
            logits = self.step_cached(
                tok_cpu_t.unsqueeze(1),
                pos_step,
                base_cache,
                extra_caches,
                cos_sin_hist,
                num_passes=T,
                conv_mask=None,
                pad_lens=pad_lens if has_pad else None,
                zero_gates=zero_gates,
                anchor_only=anchor_only,
                control_t1=control_t1,
                apply_loop_cd=(loop_cd_omega != 0.0),
                loop_cd_omega=loop_cd_omega,
                loop_cd_ref=loop_cd_ref,
                return_all_logits=False,
            )[:, -1, :]

            if log_every > 0 and (step_idx + 1) % log_every == 0:
                alive = sum(1 for f in finished_cpu if not f)
                dt = time.perf_counter() - t0
                tot_gen = sum(len(x) for x in out_tokens)
                print(
                    f"[gen] step={step_idx + 1}/{max_new_tokens} alive={alive}/{bsz} "
                    f"gen_tok={tot_gen} ({tot_gen / max(dt, 1e-3):.1f} tok/s)",
                    flush=True,
                )

        return [GeneratedSample(token_ids=out_tokens[i], finish_reason=finish_reasons[i]) for i in range(bsz)]
