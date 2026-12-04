"""Native `qwen4_moe` support for `looped_qwen_next` (`transformers==5.26.0`, CPU, reference PyTorch kernels).

`OpenUncensored/Qwen4-35B-A3B-Uncensored` (`model_type="qwen4_moe"`, 40L, D=2048, `hc_count=4`, 256 experts top-8,
BF16, PLE at L1 with 128 shards) is proxied here by a tiny 12L `Qwen4MoeForCausalLM` (D=64, 8 experts top-2,
`ple_layer_ids=[2]`, 4 PLE shards) written to disk in the exact `Qwen4MoeForConditionalGeneration` checkpoint
layout (`model.language_model.*` keys, BF16 fused 3D / per-expert experts, sharded PLE ngram table, int64 PLE buffers,
`model.visual.*` + `mtp.*` keys that must be skipped).

Coverage:
  (a) `LoopNextConfig.for_qwen4_35b_a3b` preset invariants + `_resolve_qwen4_transformers_classes` arch resolver
  (b) BF16 `qwen4_moe` selective loader parity vs the stock model in `prelude` / `suffix` / `full_text` modes
  (c) `LoopedQwen4Exp` wrapping with `delta_rms_match=True`: step-0 bit-exact `T=1 == T=2 == T=3`, BPTT gradients
      (vs central finite differences) on workspace-entry / mixers / Core LoRA / router-gate LoRA, ZERO grad on the
      frozen base model (incl. Coda), optimizer groups
  (d) checkpoint round trips: native v1 (with and without `.json` meta) + `alesha` v3 (export / convert / infer)
  (e) `BatchedLoopedKVGenerator`: cached prefill + decode parity and left-padded batch vs standalone generation
"""

from __future__ import annotations

import copy
import inspect
import json
import re
from pathlib import Path
from typing import Dict, Tuple

import pytest
import safetensors.torch as st_torch
import torch
import torch.nn.functional as F

from looped_qwen_next.anchor_store import (
    SelectiveQwen4ExpCausalLM,
    load_qwen4_causal_lm_selective,
    load_qwen4_fp8_causal_lm_selective,
    select_fp8_shard_filenames,
)
from looped_qwen_next.arch import (
    QWEN4_MOE_MODEL_TYPES,
    Qwen4Arch,
    _resolve_qwen4_transformers_classes,
    arch_from_config,
    arch_from_model_dir,
    arch_from_raw_config,
    canonical_qwen4_model_type,
)
from looped_qwen_next.h200_kernels import FP8RoutedExperts, qsa_block_topk
from looped_qwen_next.loop_math import LoopNextConfig, QWEN4_35B_A3B_PRESET
from looped_qwen_next.model import (
    LoopedQwen4Exp,
    convert_alesha_v3_state_dict,
    export_alesha_v3_state_dict,
    infer_loop_config_from_ckpt,
    is_alesha_v3_state_dict,
)
from transformers.models.qwen4_exp import modeling_qwen4_exp as exp_mod
from transformers.models.qwen4_moe import modeling_qwen4_moe as moe_mod
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

NUM_LAYERS = 12
CORE_START, CORE_END = 4, 8  # scaled-down analogue of the 35B preset's Core `[12, 28)`
PLE_LAYER_IDX = 1  # `ple_layer_ids=[2]` -> PLE lives on decoder layer index 1
NUM_PLE_SHARDS = 4

def make_tiny_qwen4_moe(
    num_layers: int = NUM_LAYERS,
    dtype: torch.dtype = torch.float32,
    seed: int = 17,
    num_experts: int = 8,
    top_k: int = 2,
) -> Tuple[Qwen4MoeTextConfig, Qwen4MoeForCausalLM]:
    """Build a 12-layer (`3` macro-blocks of `3 GDN + 1 QSA`) `Qwen4MoeForCausalLM` on CPU."""
    torch.manual_seed(seed)
    layer_types = ["indexed_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)]
    cfg = Qwen4MoeTextConfig(
        vocab_size=96,
        hidden_size=64,
        num_hidden_layers=num_layers,
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hc_count=4,
        hc_lowrank=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=512,
        split_ngram_parts=NUM_PLE_SHARDS,
        seed=1234,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,  # 2 blocks of 4 tokens -> exercises sparse top-k selection for S > 8
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        output_gate_type="sigmoid",
        partial_rotary_factor=0.25,
        rope_parameters={
            "rope_theta": 10000.0,
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
        norm_topk_prob=True,
    )
    model = Qwen4MoeForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("mlp.gate.weight"):
                p.normal_(0, 0.8)  # distinct router logits to prevent top-k tie noise
            elif p.dim() >= 2:
                p.normal_(0, 0.06)
            elif n.endswith("A_log"):
                p.uniform_(-2.0, 0.2)
            elif n.endswith("dt_bias"):
                p.normal_(0, 0.3)
            elif "norm" in n:
                p.normal_(0, 0.15)
            else:
                p.normal_(0, 0.15)
    return cfg, model.to(dtype)

def make_tiny_loop_cfg_35b(**overrides) -> LoopNextConfig:
    """`for_qwen4_35b_a3b` preset scaled down to the 12L / D=64 proxy (same structure, 2 trained passes)."""
    tiny = dict(
        hidden_size=64,
        core_start=CORE_START,
        core_end=CORE_END,
        mixer_layers=(5, 7),  # macro-block boundaries inside Core `[4, 8)` (analogue of L15/19/23/27)
        entry_rank=8,
        mixer_rank=8,
        lora_rank=4,
        lora_alpha=8.0,
        coda_lora_rank=4,
        coda_lora_layers=2,
        gate_lora_rank=2,
        grad_checkpoint=False,
    )
    tiny.update(overrides)
    return LoopNextConfig.for_qwen4_35b_a3b(**tiny)

def write_moe_ckpt(
    model: Qwen4MoeForCausalLM,
    out_dir: Path,
    *,
    experts: str = "fused",  # "fused" (3D BF16 `gate_up_proj`/`down_proj`) | "per_expert" (HF `save_pretrained` layout)
    nested_text_config: bool = True,  # `Qwen4MoeForConditionalGeneration`-style `config.json`
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Write a BF16 multi-shard `Qwen4MoeForConditionalGeneration`-style checkpoint (`prelude` / `ple` / `suffix`)."""
    cfg = model.config
    out_dir.mkdir(parents=True, exist_ok=True)
    pre: Dict[str, torch.Tensor] = {}
    ple: Dict[str, torch.Tensor] = {}
    suf: Dict[str, torch.Tensor] = {}
    lm_pfx = "model.language_model."

    for k, v in model.state_dict().items():
        v = v.detach().to(dtype).contiguous()
        sub = k.removeprefix("model.")
        if k == "lm_head.weight":
            suf[k] = v
            continue
        assert k.startswith("model.")
        if ".mlp.experts." in sub:
            lid = int(sub.split(".")[1])
            exp = model.model.layers[lid].mlp.experts
            gu = exp.gate_up_proj.detach().to(dtype)
            dn = exp.down_proj.detach().to(dtype)
            dst = pre if lid < CORE_START else suf
            if experts == "fused":
                dst[f"{lm_pfx}layers.{lid}.mlp.experts.gate_up_proj"] = gu.contiguous()
                dst[f"{lm_pfx}layers.{lid}.mlp.experts.down_proj"] = dn.contiguous()
            else:
                n_exp, two_i, _ = gu.shape
                for e in range(n_exp):
                    pfx = f"{lm_pfx}layers.{lid}.mlp.experts.{e}"
                    dst[f"{pfx}.gate_proj.weight"] = gu[e, : two_i // 2].contiguous()
                    dst[f"{pfx}.up_proj.weight"] = gu[e, two_i // 2 :].contiguous()
                    dst[f"{pfx}.down_proj.weight"] = dn[e].contiguous()
            continue
        if ".ple.ple_embedding." in sub:
            assert sub.startswith(f"layers.{PLE_LAYER_IDX}.")
            leaf = sub.split(".ple.ple_embedding.")[1]
            p_pfx = f"{lm_pfx}layers.{PLE_LAYER_IDX}.ple.ple_embedding"
            if leaf == "ngram_embedding.weight":
                for s_i, ch in enumerate(torch.chunk(v, NUM_PLE_SHARDS, dim=0)):
                    ple[f"{p_pfx}.ngram_embedding.shard_{s_i}.weight"] = ch.contiguous()
            else:
                ple[f"{p_pfx}{leaf}"] = v  # `layer_multipliers` / `ngram_heads_offsets` / `ngram_heads_vocab_sizes`
            continue
        lid_m = re.match(r"layers\.(\d+)\.", sub)
        dst = pre if (lid_m and int(lid_m.group(1)) < CORE_START) or sub.startswith("embed_tokens.") else suf
        dst[f"{lm_pfx}{sub}"] = v

    # Non-text keys that MUST be skipped by the loader
    pre["model.visual.patch_embed.proj.weight"] = torch.zeros(64, 3, 2, 2, dtype=dtype)
    pre["model.visual.blocks.0.attn.qkv.weight"] = torch.zeros(64, 64, dtype=dtype)
    suf["mtp.0.fc.weight"] = torch.zeros(64, 64, dtype=dtype)
    suf["mtp.0.norm.weight"] = torch.zeros(64, dtype=dtype)

    st_torch.save_file(pre, str(out_dir / "prelude.safetensors"))
    st_torch.save_file(ple, str(out_dir / "ple.safetensors"))
    st_torch.save_file(suf, str(out_dir / "suffix.safetensors"))
    wmap = {}
    for name, shard in (("prelude.safetensors", pre), ("ple.safetensors", ple), ("suffix.safetensors", suf)):
        for k in shard:
            wmap[k] = name
    (out_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
    text_cfg = cfg.to_dict()
    if nested_text_config:
        (out_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen4_moe",
                    "architectures": ["Qwen4MoeForConditionalGeneration"],
                    "text_config": text_cfg,
                    "transformers_version": "5.26.0",
                }
            )
        )
    else:
        (out_dir / "config.json").write_text(json.dumps({**text_cfg, "model_type": "qwen4_moe_text"}))
    return out_dir

def _bf16_rounded_fp32_reference(model: Qwen4MoeForCausalLM) -> Qwen4MoeForCausalLM:
    """Stock model with BF16-rounded *parameters* but FP32 compute (exact reference for the FP32-compute loader:
    non-persistent buffers such as `rotary_emb.inv_freq` stay FP32 in both, as they are recomputed at init)."""
    ref = copy.deepcopy(model).to(torch.float32)
    with torch.no_grad():
        for p in ref.parameters():
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
    return ref.eval()

def _randomize_loop_gates(loop_model: LoopedQwen4Exp, scale: float = 0.15, seed: int = 203) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in loop_model.trainable_named_parameters():
            if any(
                k in name
                for k in ("lora_b", "g_state", "g_mix", "gamma", "dkappa", "pass_delta", "rem_delta", "entry_b", "mix_b")
            ):
                p.normal_(0, scale)
    loop_model.eval()

# ---------------------------------------------------------------------------------------------
# (a) Preset + arch resolver
# ---------------------------------------------------------------------------------------------

def test_qwen4_35b_a3b_preset_invariants_and_arch_resolver():
    preset = LoopNextConfig.for_qwen4_35b_a3b()
    assert preset.core_start == 12 and preset.core_end == 28
    assert preset.num_passes == 2 and preset.max_passes == 8 and preset.max_trained_passes == 4
    assert preset.hc_count == 4 and preset.hidden_size == 2048
    assert preset.stream_dim == 4 * 2048
    assert preset.entry_rank == 128 and preset.mixer_rank == 128
    assert preset.mixer_layers == (15, 19, 23, 27)  # macro-block QSA boundaries inside Core `[12, 28)`
    assert all(12 <= lid < 28 for lid in preset.mixer_layers)
    assert preset.lora_rank == 16 and preset.lora_alpha == 32.0
    assert preset.coda_lora_rank == 16 and preset.coda_lora_layers == 4
    assert preset.gate_lora_rank == 8 and preset.coda_gate_lora_rank == 0
    assert preset.delta_rms_match is True
    assert preset.anchor_dropout == 0.25
    assert preset.loop_cd_ref == "first" and preset.loop_cd_rms_mode == "per_stream"
    # Field-by-field against the declared preset dict
    for k, v in QWEN4_35B_A3B_PRESET.items():
        assert getattr(preset, k) == v, k
    # Overrides only touch what they name
    custom = LoopNextConfig.for_qwen4_35b_a3b(num_passes=3, mixer_layers=(15, 27))
    assert custom.num_passes == 3 and custom.mixer_layers == (15, 27)
    assert custom.hidden_size == 2048 and custom.core_start == 12 and custom.delta_rms_match is True
    # Backwards compatibility: the dataclass defaults remain the Flash-Next (`qwen4_exp`) preset
    legacy = LoopNextConfig()
    assert (legacy.hidden_size, legacy.core_start, legacy.core_end) == (2560, 16, 32)
    assert legacy.num_passes == 3 and legacy.delta_rms_match is False
    assert LoopNextConfig.for_qwen3_8_flash_next().to_dict() == legacy.to_dict()

    # Arch resolver
    moe = _resolve_qwen4_transformers_classes("qwen4_moe")
    assert isinstance(moe, Qwen4Arch) and moe.is_moe and moe.model_type == "qwen4_moe"
    assert moe.TextConfig is Qwen4MoeTextConfig
    assert moe.TextModel is moe_mod.Qwen4MoeTextModel
    assert moe.TextRotaryEmbedding is moe_mod.Qwen4MoeTextRotaryEmbedding
    assert moe.TextAttention is moe_mod.Qwen4MoeTextAttention
    assert moe.TextQSAIndexer is moe_mod.Qwen4MoeTextQSAIndexer
    assert moe.TextGatedDeltaNet is moe_mod.Qwen4MoeTextGatedDeltaNet
    assert moe.TextNGramEmbedding is moe_mod.Qwen4MoeTextNGramEmbedding
    assert moe.build_layer_multipliers is moe_mod._build_layer_multipliers
    assert moe.chunk_gated_delta_rule is moe_mod.torch_chunk_gated_delta_rule
    assert moe.recurrent_gated_delta_rule is moe_mod.torch_recurrent_gated_delta_rule
    assert _resolve_qwen4_transformers_classes("qwen4_moe_text") is moe  # cached, same canonical family

    exp = _resolve_qwen4_transformers_classes("qwen4_exp")
    assert not exp.is_moe and exp.TextModel is exp_mod.Qwen4ExpTextModel
    assert exp.chunk_gated_delta_rule is exp_mod.torch_chunk_gated_delta_rule
    for mt in (None, "qwen4_exp_text", "something_else", ""):
        assert _resolve_qwen4_transformers_classes(mt) is exp
    assert canonical_qwen4_model_type("qwen4_moe_text") == "qwen4_moe"
    assert canonical_qwen4_model_type("Qwen4_Moe") == "qwen4_moe"
    assert canonical_qwen4_model_type("qwen4_exp") == "qwen4_exp"
    assert "qwen4_moe" in QWEN4_MOE_MODEL_TYPES

    # Raw / on-disk config resolution (multimodal nests the text `model_type` under `text_config`)
    assert arch_from_raw_config({"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}) is moe
    assert arch_from_raw_config({"model_type": "qwen4_moe"}) is moe
    assert arch_from_raw_config({"model_type": "qwen4_moe_text"}) is moe
    assert arch_from_raw_config({"model_type": "qwen4_exp"}) is exp
    assert arch_from_raw_config({"model_type": "qwen4_exp_text"}) is exp
    assert arch_from_raw_config({}) is exp

    cfg, _ = make_tiny_qwen4_moe()
    assert cfg.model_type == "qwen4_moe_text"
    assert arch_from_config(cfg) is moe
    assert arch_from_config(cfg).class_prefix == "Qwen4Moe"

    # The two `transformers` implementations are structurally identical -> class swap is safe
    def _norm_src(fn):
        src = inspect.getsource(fn)
        return re.sub(r"Qwen4(Exp|Moe)", "Qwen4X", src)

    assert _norm_src(moe.TextGatedDeltaNet.forward) == _norm_src(exp.TextGatedDeltaNet.forward)
    assert _norm_src(moe.TextDecoderLayer.forward) == _norm_src(exp.TextDecoderLayer.forward)
    assert _norm_src(moe.TextNGramEmbedding.forward) == _norm_src(exp.TextNGramEmbedding.forward)
    assert _norm_src(moe.TextExperts.forward) == _norm_src(exp.TextExperts.forward)

    # `transformers>=5.26` compatibility: `block_topk` is now `token_budget // compress_ratio`
    _, lm = make_tiny_qwen4_moe()
    indexer = lm.model.layers[3].self_attn.indexer
    assert not hasattr(indexer, "block_topk")
    assert qsa_block_topk(indexer) == indexer.token_budget // indexer.compress_ratio == 2

    class _Legacy:
        block_topk = 7
        token_budget = 2048
        compress_ratio = 4

    assert qsa_block_topk(_Legacy()) == 7
    del _Legacy.block_topk
    assert qsa_block_topk(_Legacy()) == 512

# ---------------------------------------------------------------------------------------------
# (b) Selective BF16 loader parity (prelude / suffix / full_text)
# ---------------------------------------------------------------------------------------------

def test_bf16_qwen4_moe_selective_loader_parity_all_modes(tmp_path: Path):
    cfg, base_lm = make_tiny_qwen4_moe(dtype=torch.float32, seed=1234)
    ref_lm = _bf16_rounded_fp32_reference(base_lm)
    ids_short = torch.randint(3, 90, (2, 8), dtype=torch.long)  # `S=8 <= budget` -> no QSA top-k ties
    ids = torch.randint(3, 90, (1, 10), dtype=torch.long)
    with torch.no_grad():
        ref_short = ref_lm(ids_short).logits
        ref_logits = ref_lm(ids).logits

    # Boundary anchor reference: output of decoder layer `core_start - 1` in the stock model
    hook_out = {}
    h = ref_lm.model.layers[CORE_START - 1].register_forward_hook(lambda m, i, o: hook_out.__setitem__("h", o[0]))
    with torch.no_grad():
        ref_lm(ids)
    h.remove()
    anchor_ref = hook_out["h"].clone()

    ckpt_dir = write_moe_ckpt(base_lm, tmp_path / "moe_bf16", experts="fused")
    assert load_qwen4_causal_lm_selective is load_qwen4_fp8_causal_lm_selective  # alias
    assert arch_from_model_dir(ckpt_dir).is_moe

    # Shard selection understands the `model.language_model.` layout and skips visual / mtp keys
    wmap = json.loads((ckpt_dir / "model.safetensors.index.json").read_text())["weight_map"]
    assert select_fp8_shard_filenames(wmap, mode="prelude", core_start=CORE_START) == ["ple.safetensors", "prelude.safetensors"]
    assert select_fp8_shard_filenames(wmap, mode="suffix", core_start=CORE_START) == ["suffix.safetensors"]
    assert select_fp8_shard_filenames(wmap, mode="full_text") == ["ple.safetensors", "prelude.safetensors", "suffix.safetensors"]

    # ---- full_text: BF16 checkpoint -> no FP8 scales, fused 3D experts, 4 PLE shards concatenated -----------
    full = load_qwen4_causal_lm_selective(ckpt_dir, mode="full_text", compute_dtype=torch.float32, device="cpu")
    assert isinstance(full, SelectiveQwen4ExpCausalLM)
    assert full.has_fp8_experts is False and full.arch.is_moe
    assert full.config.model_type == "qwen4_moe_text" and full.config.num_hidden_layers == NUM_LAYERS
    assert type(full.model) is moe_mod.Qwen4MoeTextModel
    for lid in range(NUM_LAYERS):
        exp = full.model.layers[lid].mlp.experts
        ref_exp = ref_lm.model.layers[lid].mlp.experts
        assert isinstance(exp, FP8RoutedExperts)
        assert exp.gate_up_scale_inv is None and exp.down_scale_inv is None
        assert exp.gate_up_proj.dtype == torch.float32
        assert exp.gate_up_proj.shape == (8, 128, 64) and exp.down_proj.shape == (8, 64, 64)
        assert torch.equal(exp.gate_up_proj, ref_exp.gate_up_proj) and torch.equal(exp.down_proj, ref_exp.down_proj)
    ple_layer = full.model.layers[PLE_LAYER_IDX].ple.ple_embedding
    ref_ple = ref_lm.model.layers[PLE_LAYER_IDX].ple.ple_embedding
    assert not hasattr(ple_layer.ngram_embedding, "weight_scale")  # plain BF16->FP32 `nn.Embedding`, not `ShardedFP8Embedding`
    assert ple_layer.ngram_embedding.weight.shape == (512, 16)
    assert torch.equal(ple_layer.ngram_embedding.weight, ref_ple.ngram_embedding.weight)
    assert torch.equal(ple_layer.layer_multipliers, ref_ple.layer_multipliers)
    assert torch.equal(ple_layer.ngram_heads_offsets, ref_ple.ngram_heads_offsets)
    assert torch.equal(ple_layer.ngram_heads_vocab_sizes, ref_ple.ngram_heads_vocab_sizes)
    assert ple_layer.layer_multipliers.dtype == torch.long
    assert torch.equal(full.model.rotary_emb.inv_freq, ref_lm.model.rotary_emb.inv_freq)
    assert not hasattr(full, "visual")
    with torch.no_grad():
        full_logits = full.model(ids).last_hidden_state
        full_out = full.lm_head(full_logits)
    assert torch.allclose(full_out, ref_logits, atol=1e-5, rtol=1e-5), (full_out - ref_logits).abs().max().item()
    with torch.no_grad():
        assert torch.allclose(full(ids_short).logits, ref_short, atol=1e-5, rtol=1e-5)

    # ---- prelude -> anchor -> suffix: exact stock logits through the two half-loaders -----------------
    pre_lm = load_qwen4_causal_lm_selective(ckpt_dir, mode="prelude", core_start=CORE_START, compute_dtype=torch.float32, device="cpu")
    assert pre_lm.lm_head is None and pre_lm.model.hyper_connection_mixer is None
    assert pre_lm.config.num_hidden_layers == CORE_START and pre_lm.config.ple_layer_ids == [2]
    assert pre_lm.model.layers[PLE_LAYER_IDX].ple is not None
    assert len(pre_lm.model.layers) == CORE_START
    pre_loop = LoopedQwen4Exp(
        pre_lm, LoopNextConfig(hidden_size=64, core_start=CORE_START, core_end=CORE_START, mixer_layers=(), coda_lora_layers=0, coda_lora_rank=0)
    )

    suf_lm = load_qwen4_causal_lm_selective(
        ckpt_dir, mode="suffix", core_start=CORE_START, compute_dtype=torch.float32, device="cpu", pin_layers=f"{CORE_START}-{CORE_START + 1}"
    )
    assert suf_lm.model.embed_tokens is None and all(suf_lm.model.layers[l] is None for l in range(CORE_START))
    suf_loop = LoopedQwen4Exp(
        suf_lm,
        make_tiny_loop_cfg_35b(coda_lora_layers=0, coda_lora_rank=0),
    )
    suf_loop.unload_prelude_and_ple()
    with torch.no_grad():
        anchor = pre_loop.produce_boundary_anchor(ids)
        assert anchor.shape == (1, 10, 4 * 64)
        assert torch.allclose(anchor, anchor_ref, atol=1e-5, rtol=1e-5), (anchor - anchor_ref).abs().max().item()
        suf_out = suf_loop.lm_head(suf_loop.forward_from_anchor(anchor, num_passes=1).last_hidden_state)
        suf_out_t2 = suf_loop.lm_head(suf_loop.forward_from_anchor(anchor, num_passes=2).last_hidden_state)
    assert torch.allclose(suf_out, ref_logits, atol=1e-5, rtol=1e-5), (suf_out - ref_logits).abs().max().item()
    assert torch.equal(suf_out, suf_out_t2)  # step-0 identity (zero gates / zero `lora_b`)

    # ---- HuggingFace `save_pretrained` layout: per-expert keys, `model.` prefix, text-only `config.json` ----
    hf_dir = tmp_path / "moe_hf"
    _bf16_rounded_fp32_reference(base_lm).to(torch.bfloat16).save_pretrained(hf_dir, max_shard_size="32kB")
    wm = json.loads((hf_dir / "model.safetensors.index.json").read_text())["weight_map"]
    assert any(re.match(r"^model\.layers\.1\.mlp\.experts\.\d+\.gate_proj\.weight$", k) for k in wm)
    assert sum(1 for k in wm if re.match(r"^model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$", k)) == NUM_PLE_SHARDS
    assert arch_from_model_dir(hf_dir).is_moe
    hf = load_qwen4_causal_lm_selective(hf_dir, mode="full_text", compute_dtype=torch.float32, device="cpu")
    assert hf.has_fp8_experts is False
    for lid in range(NUM_LAYERS):
        assert torch.equal(hf.model.layers[lid].mlp.experts.gate_up_proj, ref_lm.model.layers[lid].mlp.experts.gate_up_proj)
        assert torch.equal(hf.model.layers[lid].mlp.experts.down_proj, ref_lm.model.layers[lid].mlp.experts.down_proj)
    with torch.no_grad():
        hf_out = hf(ids).logits
    assert torch.allclose(hf_out, ref_logits, atol=1e-5, rtol=1e-5), (hf_out - ref_logits).abs().max().item()

    # ---- The 2-GPU pipeline loader shares the same code path (`split_layer=None` -> `num_layers // 2`) -------
    from looped_qwen_next.infer_cache import load_qwen4_fp8_pipeline_2gpu, load_qwen4_pipeline_2gpu

    assert load_qwen4_pipeline_2gpu is load_qwen4_fp8_pipeline_2gpu  # alias
    pipe = load_qwen4_pipeline_2gpu(ckpt_dir, dev0="cpu", dev1="cpu", ple_device="cpu", compute_dtype=torch.float32)
    assert pipe.split_layer == NUM_LAYERS // 2  # auto-split (24 for 48L, 20 for 40L, 6 here)
    assert pipe.has_fp8_experts is False
    with torch.no_grad():
        pipe_out = pipe(ids).logits
    assert torch.allclose(pipe_out, ref_logits, atol=1e-5, rtol=1e-5)
    pipe24 = load_qwen4_pipeline_2gpu(ckpt_dir, split_layer=9, dev0="cpu", dev1="cpu", ple_device="cpu", compute_dtype=torch.float32)
    assert pipe24.split_layer == 9

    # ---- BF16 compute path also works (loose tolerance) -----------------------------------------------
    bf16_lm = load_qwen4_causal_lm_selective(ckpt_dir, mode="full_text", compute_dtype=torch.bfloat16, device="cpu")
    stock_bf16 = copy.deepcopy(base_lm).to(torch.bfloat16)
    with torch.no_grad():
        assert torch.allclose(bf16_lm(ids_short).logits.float(), stock_bf16(ids_short).logits.float(), atol=2e-2, rtol=2e-2)

# ---------------------------------------------------------------------------------------------
# (c) LoopedQwen4Exp wrapping: step-0 identity, BPTT grads, frozen Coda
# ---------------------------------------------------------------------------------------------

def test_looped_qwen4_moe_step0_identity_bptt_grads_and_frozen_coda():
    cfg, base_lm = make_tiny_qwen4_moe(dtype=torch.float32, seed=777)
    base_param_ids = {id(p) for _, p in base_lm.named_parameters()}  # stock weights (adapters are grafted in-place later)
    lcfg = make_tiny_loop_cfg_35b()
    assert lcfg.delta_rms_match is True and lcfg.num_passes == 2 and lcfg.gate_lora_rank == 2
    loop_model = LoopedQwen4Exp(base_lm, lcfg)
    assert loop_model.text_model.config.model_type == "qwen4_moe_text"
    for lid in range(NUM_LAYERS):
        assert isinstance(loop_model.text_model.layers[lid].mlp.experts, FP8RoutedExperts)
    assert set(loop_model.cross_pass_mixers.keys()) == {"5", "7"}
    base_params = {n: p for n, p in base_lm.named_parameters() if id(p) in base_param_ids}
    # the only stock params not carried over by identity are the 12 fused expert tables (now `FP8RoutedExperts` buffers)
    assert len(base_params) == len(base_param_ids) - 2 * NUM_LAYERS > 0
    assert all(p.requires_grad is False for p in base_params.values())
    # `delta_rms_match=True` -> `entry_b` / `mix_b` are initialised at `1 / sqrt(rank)` (not the `1e-3` cold start)
    assert abs(loop_model.workspace_entry.entry_b.std().item() - 8 ** -0.5) < 0.08
    assert abs(loop_model.cross_pass_mixers["5"].mix_b.std().item() - 8 ** -0.5) < 0.08
    trainables = dict(loop_model.trainable_named_parameters())
    assert any(k.startswith("workspace_entry.") for k in trainables)
    assert any(k.startswith("cross_pass_mixers.5.") for k in trainables)
    assert any(k.startswith("layers.4.") and k.endswith(".lora_b") for k in trainables)  # Core LoRA
    assert any(k.startswith("layers.4.mlp.gate.lora_proj") for k in trainables)  # router gate LoRA
    assert any(k.startswith("layers.8.") and k.endswith(".lora_b") for k in trainables)  # Coda LoRA (L8, L9)
    assert not any(k.startswith("layers.10.") for k in trainables)  # L10, L11 frozen (coda_lora_layers=2)
    assert not any(k.startswith("layers.12.") or k.startswith("layers.0.") for k in trainables)

    ids_short = torch.randint(3, 90, (2, 8), dtype=torch.long)
    ids = torch.randint(3, 90, (2, 14), dtype=torch.long)

    # 1. Stock T=1 parity and exact step-0 bit identity across T (eval AND train mode)
    loop_model.eval()
    with torch.no_grad():
        stock_logits = base_lm(ids_short).logits
        l_t1 = loop_model(ids_short, num_passes=1)
        assert torch.allclose(l_t1, stock_logits, atol=1e-5, rtol=1e-5), (l_t1 - stock_logits).abs().max().item()
        outs = [loop_model(ids, num_passes=t) for t in (1, 2, 3, 5)]
        outs_cd = [loop_model(ids, num_passes=t, apply_loop_cd=True, loop_cd_omega=0.15) for t in (1, 2, 3)]
        anc = loop_model.produce_boundary_anchor(ids)
        from_anchor = loop_model.lm_head(loop_model.forward_from_anchor(anc, num_passes=3).last_hidden_state)
    for o in outs[1:]:
        assert torch.equal(outs[0], o)
    for o in outs_cd[1:]:
        assert torch.equal(outs_cd[0], o)
    assert torch.equal(outs[0], from_anchor)
    loop_model.train()
    with torch.no_grad():
        tr = [loop_model(ids_short, num_passes=t) for t in (1, 2, 3)]
    assert torch.equal(tr[0], tr[1]) and torch.equal(tr[0], tr[2])
    loop_model.eval()

    # 2. Live gates -> BPTT gradients at T=3 (pass 0 under no_grad, passes 1..2 differentiable)
    _randomize_loop_gates(loop_model, scale=0.15)
    loop_model.train()
    with torch.no_grad():
        assert torch.equal(loop_model(ids_short, num_passes=1), loop_model(ids_short, num_passes=1))  # deterministic
    logits = loop_model(ids, num_passes=3)
    assert not torch.equal(logits, loop_model(ids, num_passes=1))  # loop path is live
    targets = torch.randint(3, 90, ids.shape)
    loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
    loss.backward()

    def _grad(name_prefix: str, suffix: str = ""):
        for k, p in loop_model.trainable_named_parameters():
            if k.startswith(name_prefix) and k.endswith(suffix):
                assert p.grad is not None, k
                return k, p.grad
        raise KeyError(name_prefix)

    for prefix, suffix in (
        ("workspace_entry.g_state_base", ""),
        ("workspace_entry.g_mix_base", ""),
        ("workspace_entry.entry_b", ""),
        ("workspace_entry.entry_a", ""),
        ("workspace_entry.norm_s.weight", ""),
        ("cross_pass_mixers.5.gamma", ""),
        ("cross_pass_mixers.5.delta_kappa", ""),
        ("cross_pass_mixers.5.mix_b", ""),
        ("cross_pass_mixers.7.gamma", ""),
        ("layers.4.linear_attn.in_proj_qkv.lora_b", ""),  # Core LoRA (L4 = GDN)
        ("layers.7.self_attn.q_proj.lora_b", ""),  # Core LoRA (L7 = QSA)
        ("layers.4.mlp.shared_expert.gate_proj.lora_b", ""),
        ("layers.4.mlp.gate.lora_proj.lora_b", ""),  # router gate LoRA
        ("layers.5.mlp.gate.lora_proj.lora_b", ""),
        ("layers.8.linear_attn.in_proj_qkv.lora_b", ""),  # Coda LoRA
    ):
        k, g = _grad(prefix, suffix)
        assert torch.isfinite(g).all() and g.abs().max().item() > 0.0, f"zero/non-finite grad on {k}"
    # Horizon conditioning slots receive gradients too (BPTT through passes 1 and 2)
    _, g_pass = _grad("workspace_entry.g_state_pass", "")
    _, g_rem = _grad("workspace_entry.g_state_rem", "")
    assert g_pass[0].abs().max() > 0 and g_pass[1].abs().max() > 0 and g_rem[0].abs().max() > 0

    # 3. ZERO grad on the frozen base model, including the Coda layers L8..L11 ("frozen Coda")
    for name, p in base_params.items():
        assert p.requires_grad is False, name
        assert p.grad is None, name
    coda_base = [p for n, p in base_params.items() if any(n.startswith(f"model.layers.{lid}.") for lid in range(CORE_END, NUM_LAYERS))]
    assert len(coda_base) > 0 and all(p.grad is None for p in coda_base)
    # Core base weights (LoRA targets) equally frozen
    for n, p in base_params.items():
        if any(n.startswith(f"model.layers.{lid}.") for lid in range(CORE_START, CORE_END)):
            assert p.grad is None, n

    # 4. Central finite differences on one workspace gate == autograd BPTT gradient
    loop_model.zero_grad(set_to_none=True)
    p_gate = loop_model.workspace_entry.g_state_base
    idx = (0, 0)

    def _loss_at(delta: float) -> float:
        with torch.no_grad():
            p_gate[idx] += delta
        out = loop_model(ids, num_passes=3)
        val = F.cross_entropy(out.float().flatten(0, 1), targets.flatten())
        with torch.no_grad():
            p_gate[idx] -= delta
        return float(val.detach())

    autograd_val = _loss_at(0.0)
    out = loop_model(ids, num_passes=3)
    F.cross_entropy(out.float().flatten(0, 1), targets.flatten()).backward()
    g_auto = p_gate.grad[idx].item()
    eps = 1e-3
    g_fd = (_loss_at(+eps) - _loss_at(-eps)) / (2 * eps)
    assert abs(g_fd - g_auto) <= 1e-3 + 0.05 * abs(g_auto), (g_fd, g_auto, autograd_val)

    # 5. Step-0 gradient structure: `T=1` is the exact frozen stock path (no grad at all). At `T=2` the zero-init
    #    `lora_b` projections (Core, Coda, router gate) and the workspace / mixer *gates* receive gradients while
    #    `lora_a` / `pass_delta` / `rem_delta` stay exactly 0 (`B = 0` => no gradient through `A` or the gates), and
    #    so do `entry_a/b` / `mix_a/b` (their deltas are multiplied by `tanh(0) = 0` gates).
    cfg0, base0 = make_tiny_qwen4_moe(dtype=torch.float32, seed=778)
    loop0 = LoopedQwen4Exp(base0, make_tiny_loop_cfg_35b()).train()
    with torch.no_grad():
        stock0 = base0(ids_short).logits
    out1 = loop0(ids_short, num_passes=1)
    assert not out1.requires_grad and torch.allclose(out1, stock0, atol=1e-5, rtol=1e-5)
    out2 = loop0(ids_short, num_passes=2)
    F.cross_entropy(out2.float().flatten(0, 1), ids_short.flatten()).backward()
    grads0 = {k: p.grad for k, p in loop0.trainable_named_parameters()}
    lora_b = {k: g for k, g in grads0.items() if k.endswith(".lora_b")}
    assert lora_b and all(g is not None and g.abs().max().item() > 0 for g in lora_b.values())  # Core + Coda + router gate
    for k, g in grads0.items():
        if k.endswith((".lora_a", ".pass_delta", ".rem_delta", ".entry_a", ".entry_b", ".mix_a", ".mix_b")):
            assert g is not None and g.abs().max().item() == 0.0, k
    for k, g in grads0.items():
        if k.startswith(("workspace_entry.", "cross_pass_mixers.")):
            assert g is not None and torch.isfinite(g).all(), k
    assert grads0["workspace_entry.g_state_base"].abs().max() > 0
    assert grads0["workspace_entry.g_mix_base"].abs().max() > 0
    assert grads0["cross_pass_mixers.5.gamma"].abs().max() > 0
    assert grads0["cross_pass_mixers.7.delta_kappa"].abs().max() > 0
    assert grads0["workspace_entry.g_state_pass"].abs().max() > 0  # horizon slot 0 is live on pass 1

    # 6. Optimizer groups keep the historical `"gates"` group name alongside the v4 pacing groups
    groups, gate_params, lora_params = loop_model.parameter_groups(base_lr=1e-4, lora_lr=2.5e-5)
    gnames = [g["group_name"] for g in groups]
    assert "gates" in gnames and "entry_mixers" in gnames and "gates_gmix" in gnames and "gates_gamma" in gnames
    assert any(x.startswith("lora_x") for x in gnames)
    assert all(g["weight_decay"] == 0.0 for g in groups if g["group_name"].startswith("gates") or g["group_name"] == "entry_norms")

# ---------------------------------------------------------------------------------------------
# (d) Checkpoint round trips (native v1 + alesha v3), shape-driven inference
# ---------------------------------------------------------------------------------------------

def test_qwen4_moe_checkpoint_roundtrip_native_v1_and_alesha_v3(tmp_path: Path):
    cfg, base_lm = make_tiny_qwen4_moe(dtype=torch.float32, seed=404)
    lcfg = make_tiny_loop_cfg_35b()
    loop_model = LoopedQwen4Exp(copy.deepcopy(base_lm), lcfg)  # keep `base_lm` pristine for the re-loads below
    _randomize_loop_gates(loop_model, scale=0.12)
    ids = torch.randint(3, 90, (1, 12), dtype=torch.long)
    with torch.no_grad():
        ref = {t: loop_model(ids, num_passes=t) for t in (1, 2, 3)}
        ref_cd = loop_model(ids, num_passes=3, apply_loop_cd=True, loop_cd_omega=0.15)
        assert not torch.equal(ref[1], ref[3])

    # ---- native v1 with meta --------------------------------------------------------------------
    p_v1 = loop_model.save_loop_checkpoint(tmp_path / "v1" / "ckpt_final.safetensors")
    meta = json.loads(p_v1.with_suffix(".json").read_text())
    assert meta["format"] == "looped-qwen4-exp-v1" and meta["loop_config"]["hidden_size"] == 64
    reloaded = LoopedQwen4Exp.from_checkpoint(copy.deepcopy(base_lm), p_v1).eval()
    assert reloaded.loop_cfg == lcfg
    with torch.no_grad():
        for t in (1, 2, 3):
            assert torch.equal(reloaded(ids, num_passes=t), ref[t])
        assert torch.equal(reloaded(ids, num_passes=3, apply_loop_cd=True, loop_cd_omega=0.15), ref_cd)
    # `is_alesha_v3_state_dict` only flags the v3 key layout
    assert not is_alesha_v3_state_dict(st_torch.load_file(str(p_v1)))

    # ---- native v1 WITHOUT `.json`: full topology inferred from shapes --------------------------
    inferred = infer_loop_config_from_ckpt({}, st_torch.load_file(str(p_v1)), default_hc_count=4, default_hidden_size=64)
    assert inferred.hidden_size == 64 and inferred.hc_count == 4
    assert inferred.core_start == CORE_START and inferred.core_end == CORE_END
    assert inferred.mixer_layers == (5, 7)
    assert inferred.entry_rank == 8 and inferred.mixer_rank == 8
    assert inferred.lora_rank == 4 and inferred.coda_lora_rank == 4 and inferred.coda_lora_layers == 2
    assert inferred.gate_lora_rank == 2 and inferred.coda_gate_lora_rank == 0
    assert inferred.max_passes == 8 and inferred.delta_rms_match is False  # non-shape flags fall back to defaults without .json
    # ... and even with the Flash-Net defaults (2560 / 16..32) the shapes win
    inferred2 = infer_loop_config_from_ckpt({}, st_torch.load_file(str(p_v1)))
    assert (inferred2.hidden_size, inferred2.core_start, inferred2.core_end) == (64, CORE_START, CORE_END)
    bare = tmp_path / "bare_v1.safetensors"
    st_torch.save_file(st_torch.load_file(str(p_v1)), str(bare))
    bare_model = LoopedQwen4Exp.from_checkpoint(
        copy.deepcopy(base_lm), bare, lora_alpha=8.0, delta_rms_match=True
    ).eval()  # `lora_alpha` and `delta_rms_match` are not recoverable from shapes -> explicit
    assert bare_model.loop_cfg.hidden_size == 64 and bare_model.loop_cfg.core_start == CORE_START
    assert bare_model.loop_cfg.mixer_layers == (5, 7) and bare_model.loop_cfg.coda_lora_layers == 2
    with torch.no_grad():
        assert torch.equal(bare_model(ids, num_passes=3), ref[3])

    # ---- alesha v3 with meta (native semantics are recorded in the meta) --------------------------
    p_v3 = loop_model.save_alesha_v3_checkpoint(tmp_path / "v3" / "ckpt_final.safetensors", step=7)
    meta3 = json.loads(p_v3.with_suffix(".json").read_text())
    assert meta3["version"] == 3 and meta3["arch"] == "qwen4_moe_text"
    lc3 = meta3["loop_config"]
    assert lc3["core_start"] == CORE_START and lc3["core_end"] == CORE_END and lc3["hidden_size"] == 64
    assert lc3["mixer_layers"] == [5, 7] and lc3["mixer_source"] == "layer_tap" and lc3["s_hat_mode"] == "rms_match"
    assert lc3["loop_cd_rms_mode"] == "per_stream" and lc3["delta_rms_match"] is True
    raw3 = st_torch.load_file(str(p_v3))
    assert is_alesha_v3_state_dict(raw3)
    assert {k for k in raw3 if k.startswith("core_steps.") and ".mixer." in k and k.endswith(".gamma")} == {
        "core_steps.1.mixer.gamma",
        "core_steps.3.mixer.gamma",
    }  # L5, L7 -> relative steps 1, 3
    assert raw3["workspace_entry.norm_s.weight"].shape == (256,)  # flat `[hc * hd]`
    reloaded3 = LoopedQwen4Exp.from_checkpoint(copy.deepcopy(base_lm), p_v3).eval()
    assert reloaded3.loop_cfg.mixer_layers == (5, 7)
    assert reloaded3.loop_cfg.mixer_source == "layer_tap" and reloaded3.loop_cfg.s_hat_mode == "rms_match"
    assert reloaded3.loop_cfg.loop_cd_rms_mode == "per_stream" and reloaded3.loop_cfg.delta_rms_match is True
    with torch.no_grad():
        for t in (1, 2, 3):
            assert torch.equal(reloaded3(ids, num_passes=t), ref[t])
        assert torch.equal(reloaded3(ids, num_passes=3, apply_loop_cd=True, loop_cd_omega=0.15), ref_cd)

    # ---- export / convert helpers infer `core_start` / `core_end` / `hc` / `D` from shapes --------------
    canonical = loop_model.loop_state_dict()
    auto_export = export_alesha_v3_state_dict(canonical)  # no explicit span -> inferred `[4, 8)`
    assert auto_export.keys() == raw3.keys()
    assert all(torch.equal(auto_export[k], raw3[k]) for k in raw3 if raw3[k].is_floating_point())
    back, bridges = convert_alesha_v3_state_dict(auto_export, core_start=CORE_START)  # `core_end`, `hc`, `D` inferred
    assert back.keys() == canonical.keys()
    for k in canonical:
        assert torch.equal(back[k], canonical[k]), k
    # `core_start` is relative in v3 and not recoverable from shapes -> defaults to 16 (Flash-Next) unless given
    shifted = convert_alesha_v3_state_dict(auto_export)[0]
    assert "layers.16.linear_attn.in_proj_qkv.lora_a" in shifted and "layers.4.linear_attn.in_proj_qkv.lora_a" not in shifted
    assert torch.equal(shifted["layers.16.linear_attn.in_proj_qkv.lora_a"], canonical["layers.4.linear_attn.in_proj_qkv.lora_a"])
    # v3 WITHOUT `.json`: topology from shapes (`core_start` must be supplied, the rest follows)
    inferred3 = infer_loop_config_from_ckpt({"version": 3}, raw3, core_start=CORE_START)
    assert inferred3.hidden_size == 64 and inferred3.hc_count == 4
    assert inferred3.core_start == CORE_START and inferred3.core_end == CORE_END
    assert inferred3.mixer_layers == (5, 7) and inferred3.coda_lora_layers == 2
    assert inferred3.lora_rank == 4 and inferred3.gate_lora_rank == 2 and inferred3.coda_gate_lora_rank == 0
    bare3 = tmp_path / "bare_v3.safetensors"
    st_torch.save_file(raw3, str(bare3))
    bare3_model = LoopedQwen4Exp.from_checkpoint(
        copy.deepcopy(base_lm),
        bare3,
        core_start=CORE_START,
        lora_alpha=8.0,
        mixer_source="layer_tap",
        s_hat_mode="rms_match",
        loop_cd_rms_mode="per_stream",
        loop_cd_ref="first",
        delta_rms_match=True,
    ).eval()
    with torch.no_grad():
        assert torch.equal(bare3_model(ids, num_passes=3), ref[3])
        assert torch.equal(bare3_model(ids, num_passes=3, apply_loop_cd=True, loop_cd_omega=0.15), ref_cd)

# ---------------------------------------------------------------------------------------------
# (e) BatchedLoopedKVGenerator: cached prefill/decode parity + left padding
# ---------------------------------------------------------------------------------------------

def test_qwen4_moe_batched_kv_generator_prefill_decode_parity():
    from transformers.cache_utils import DynamicCache

    from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator

    cfg, base_lm = make_tiny_qwen4_moe(dtype=torch.float32, seed=202)
    loop_model = LoopedQwen4Exp(base_lm, make_tiny_loop_cfg_35b(num_passes=3))
    _randomize_loop_gates(loop_model, scale=0.12)
    assert loop_model.config.model_type == "qwen4_moe_text"
    gen = BatchedLoopedKVGenerator(loop_model)

    # 1. Exact prefill (len 9) + 5 cached 1-token decode steps == full 14-token uncached forward at T=3 + LoopCD
    seq_full = torch.randint(3, 90, (1, 14), dtype=torch.long)
    with torch.no_grad():
        ref_logits = loop_model(seq_full, num_passes=3, apply_loop_cd=True, loop_cd_omega=0.15)
        b_cache = DynamicCache(config=loop_model.config)
        e_caches = [DynamicCache(config=loop_model.config) for _ in range(2)]
        cs_hist = {}
        pref_logits = gen.step_cached(
            seq_full[:, :9],
            torch.arange(9).unsqueeze(0),
            b_cache,
            e_caches,
            cs_hist,
            num_passes=3,
            apply_loop_cd=True,
            loop_cd_omega=0.15,
            return_all_logits=True,
        )
        dec_steps = [pref_logits]
        for t in range(9, 14):
            dec_steps.append(
                gen.step_cached(
                    seq_full[:, t : t + 1],
                    torch.tensor([[t]], dtype=torch.long),
                    b_cache,
                    e_caches,
                    cs_hist,
                    num_passes=3,
                    apply_loop_cd=True,
                    loop_cd_omega=0.15,
                    return_all_logits=False,
                )
            )
        cached_logits = torch.cat(dec_steps, dim=1)
    assert cached_logits.shape == ref_logits.shape
    assert torch.allclose(ref_logits, cached_logits, atol=1e-4, rtol=1e-4), (ref_logits - cached_logits).abs().max().item()

    # 2. Left-padded variable-length batch (`len=7` and `len=13`, crossing 4-token QSA block grids) must match
    #    standalone greedy generation token-for-token (raw QSA indexer side-store compaction included)
    p_short = torch.randint(3, 90, (7,), dtype=torch.long).tolist()
    p_long = torch.randint(3, 90, (13,), dtype=torch.long).tolist()
    out_solo_0 = gen.generate_batch([p_short], num_passes=3, loop_cd_omega=0.15, max_new_tokens=6, temperature=0.0, stop_token_ids=())
    out_solo_1 = gen.generate_batch([p_long], num_passes=3, loop_cd_omega=0.15, max_new_tokens=6, temperature=0.0, stop_token_ids=())
    out_batched = gen.generate_batch([p_short, p_long], num_passes=3, loop_cd_omega=0.15, max_new_tokens=6, temperature=0.0, stop_token_ids=())
    assert out_batched[0].token_ids == out_solo_0[0].token_ids, (out_batched[0].token_ids, out_solo_0[0].token_ids)
    assert out_batched[1].token_ids == out_solo_1[0].token_ids, (out_batched[1].token_ids, out_solo_1[0].token_ids)
    assert len(out_batched[0].token_ids) == 6 and len(out_batched[1].token_ids) == 6
