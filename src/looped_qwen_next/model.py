"""Differentiable `LoopedQwen4Exp` wrapper around Hugging Face `Qwen4ExpForCausalLM`.

Supports:
  * Bit-exact stock `T=1` forward (`num_passes=1`) and step-0 `T=1 == T=2 == T=3` identity
  * Boundary-16 `[B, S, 4 * hidden_size]` BF16 anchor production & Prelude+PLE unloading (`87.9 GiB` H200 suffix mode)
  * Packed multi-document isolation (`cu_seqlens` for GDN `conv1d` + SSM scan, `doc_ids` for `4`-token-aligned QSA)
  * Free online `s_0` (`T=1`) teacher hidden states through frozen Coda (`return_teacher_coda=True`)
  * Matched `T=1` `--control` mode (`control_t1=True`: activates `core_lora(p=0, r=0)` + `coda_lora` in single pass)
  * `anchor_only` & `zero_gates` diagnostic ablations + top-K MoE expert Jaccard tracking across passes
  * Pre-mixer `[B, S, 10240]` stream capture for `Qwen4Mtp` speculative drafter calibration
"""

from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import safetensors.torch as st_torch
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .arch import _resolve_qwen4_transformers_classes, arch_from_config
from .h200_kernels import FP8RoutedExperts, patched_qwen4_attention_forward
from .loop_math import (
    FourStreamWorkspaceEntry,
    GroupedCrossPassMixer,
    HorizonLoRALinear,
    LoopNextConfig,
    apply_loop_cd_hidden,
)

try:
    import os as _os

    if _os.environ.get("LOOPED_DISABLE_FLA", "0") == "1":
        raise ImportError("Disabled via LOOPED_DISABLE_FLA=1")
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule as fla_fused_recurrent_gated_delta_rule,
    )

    HAS_FLA = True
except Exception:
    fla_chunk_gated_delta_rule = None
    fla_fused_recurrent_gated_delta_rule = None
    HAS_FLA = False


def _eager_rmsnorm_gated(norm_mod: nn.Module, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Exact eager `Qwen4ExpTextRMSNormGated` forward avoiding `fla` `NB: tl.constexpr` recompilations."""
    from transformers.activations import ACT2FN

    input_dtype = hidden_states.dtype
    hs = hidden_states.to(torch.float32)
    eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
    hs = hs * torch.rsqrt(hs.pow(2).mean(-1, keepdim=True) + eps)
    hs = norm_mod.weight * hs.to(input_dtype)
    act_name = getattr(norm_mod, "activation", "silu")
    hs = hs * ACT2FN[act_name](gate.to(torch.float32))
    return hs.to(input_dtype)


GDN_LORA_SITES = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
QSA_LORA_SITES = ("q_proj", "k_proj", "v_proj", "o_proj")
SHARED_MLP_LORA_SITES = ("gate_proj", "up_proj", "down_proj")


@dataclass
class LoopedForwardOutput:
    last_hidden_state: torch.Tensor  # [B, S, hidden_size] post-hyper_connection_mixer
    teacher_hidden_state: Optional[torch.Tensor] = None  # [B, S, hidden_size] stock T=1 from s_0
    pre_mixer_stream: Optional[torch.Tensor] = None  # [B, S, 4 * hidden_size] for Qwen4Mtp
    pass_hidden_states: Optional[List[torch.Tensor]] = None  # Intermediate coda readouts if deep_supervision
    expert_jaccard: Optional[float] = None


class LoRARouterWrapper(nn.Module):
    """Optional zero-init low-rank adapter around `Qwen4ExpTextTopKRouter` (`mlp.gate`)."""

    def __init__(
        self,
        base_router: nn.Module,
        rank: int,
        alpha: float,
        max_extra_passes: int,
        per_pass_conditioning: bool,
        fp32_eval: bool,
    ) -> None:
        super().__init__()
        self.base_router = base_router
        lin = nn.Linear(base_router.hidden_dim, base_router.num_experts, bias=False, device=base_router.weight.device, dtype=base_router.weight.dtype)
        lin.weight = base_router.weight
        self.lora_proj = HorizonLoRALinear(
            lin,
            rank=rank,
            alpha=alpha,
            max_extra_passes=max_extra_passes,
            per_pass_conditioning=per_pass_conditioning,
            fp32_eval=fp32_eval,
        )

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = hidden_states.reshape(-1, self.base_router.hidden_dim)
        router_logits = self.lora_proj(hidden_states)
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.base_router.top_k, dim=-1)
        if self.base_router.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        router_scores = router_top_value.to(router_logits.dtype)
        return router_logits, router_scores, router_indices


def _gdn_forward_varlen_safe(
    gdn: nn.Module,
    hidden_states: torch.Tensor,  # [B, S, D]
    *,
    cu_seqlens: Optional[torch.Tensor] = None,
    conv_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """GDN forward supporting exact document boundary resets (`cu_seqlens`) for packed sequences.

    Kernels (`causal_conv1d_fn`, `torch_chunk_gated_delta_rule`, ...) are resolved per architecture from the layer's
    own config so `qwen4_exp` and `qwen4_moe` both use their native `transformers` module.
    """
    arch = _resolve_qwen4_transformers_classes(getattr(getattr(gdn, "config", None), "model_type", None))
    apply_mask_to_padding_states = arch.apply_mask_to_padding_states
    causal_conv1d_fn = arch.causal_conv1d_fn
    torch_chunk_gated_delta_rule = arch.chunk_gated_delta_rule

    if conv_mask is not None:
        hidden_states = apply_mask_to_padding_states(hidden_states, conv_mask)

    bsz, seq_len, _ = hidden_states.shape
    has_multi_segments = cu_seqlens is not None and cu_seqlens.numel() > 2 and bsz == 1

    mixed_qkv = gdn.in_proj_qkv(hidden_states)  # [B, S, conv_dim]
    z = gdn.in_proj_z(hidden_states).reshape(bsz, seq_len, -1, gdn.head_v_dim)
    b = gdn.in_proj_b(hidden_states)
    a = gdn.in_proj_a(hidden_states)

    w_conv = gdn.conv1d.weight.squeeze(1)
    if not has_multi_segments:
        conv_out = causal_conv1d_fn(
            mixed_qkv.transpose(1, 2),
            w_conv,
            gdn.conv1d.bias,
            activation=gdn.activation,
        ).transpose(1, 2)
    else:
        # Exact per-segment causal conv1d so packed documents never leak across the 4-tap conv kernel
        bounds = cu_seqlens.tolist()
        parts = []
        for s0, s1 in zip(bounds[:-1], bounds[1:]):
            if s1 <= s0:
                continue
            seg = mixed_qkv[:, s0:s1, :].transpose(1, 2)
            seg_out = causal_conv1d_fn(seg, w_conv, gdn.conv1d.bias, activation=gdn.activation).transpose(1, 2)
            parts.append(seg_out)
        conv_out = torch.cat(parts, dim=1)

    query, key, value = torch.split(conv_out, [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
    query = query.reshape(bsz, seq_len, -1, gdn.head_k_dim)
    key = key.reshape(bsz, seq_len, -1, gdn.head_k_dim)
    value = value.reshape(bsz, seq_len, -1, gdn.head_v_dim)

    beta = b.sigmoid()
    g = -gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias.float())

    if HAS_FLA and query.is_cuda:
        # Normalize Q/K in eager FP32 before GVA repeat (3x fewer heads) and pass `use_qk_l2norm_in_kernel=False`
        # so `fla==0.4.0`'s `l2norm_fwd_kernel` (`T: tl.constexpr`) never recompiles on variable-length sequences!
        # Bind `torch.cuda.device(query.device)` so 2-GPU pipeline launches Triton on `cuda:1` cleanly!
        with torch.cuda.device(query.device):
            qf = query.float()
            kf = key.float()
            q_norm = (qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)).to(query.dtype)
            k_norm = (kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)).to(key.dtype)
            n_rep_gva = gdn.num_v_heads // gdn.num_k_heads
            q_fla = q_norm.repeat_interleave(n_rep_gva, dim=2) if n_rep_gva > 1 else q_norm
            k_fla = k_norm.repeat_interleave(n_rep_gva, dim=2) if n_rep_gva > 1 else k_norm
            core_attn_out, _ = fla_chunk_gated_delta_rule(
                q_fla,
                k_fla,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=False,
                cu_seqlens=cu_seqlens if has_multi_segments else None,
            )
    elif not has_multi_segments:
        core_attn_out, _ = torch_chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
    else:
        bounds = cu_seqlens.tolist()
        out_parts = []
        for s0, s1 in zip(bounds[:-1], bounds[1:]):
            if s1 <= s0:
                continue
            seg_out, _ = torch_chunk_gated_delta_rule(
                query[:, s0:s1],
                key[:, s0:s1],
                value[:, s0:s1],
                g=g[:, s0:s1],
                beta=beta[:, s0:s1],
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
            )
            out_parts.append(seg_out)
        core_attn_out = torch.cat(out_parts, dim=1)

    core_attn_out = _eager_rmsnorm_gated(gdn.norm, core_attn_out.reshape(-1, gdn.head_v_dim), z.reshape(-1, gdn.head_v_dim))
    core_attn_out = core_attn_out.reshape(bsz, seq_len, -1)
    return gdn.out_proj(core_attn_out)


class LoopedQwen4Exp(nn.Module):
    """Recurrent-depth wrapper around a Qwen4 causal LM.

    Natively supports BOTH `Qwen4ExpForCausalLM` (`Qwen/Qwen3.8-Flash-Next-FP8`, `model_type="qwen4_exp"`, 48L,
    D=2560) and `Qwen4MoeForCausalLM` / `Qwen4MoeForConditionalGeneration` (`OpenUncensored/Qwen4-35B-A3B-Uncensored`,
    `model_type="qwen4_moe"`, 40L, D=2048, BF16) - the two `transformers` implementations are structurally
    identical, so the same loop math, LoRA sites, mixers and caches apply to both.
    """

    def __init__(self, base_causal_lm: nn.Module, loop_cfg: LoopNextConfig) -> None:
        super().__init__()
        self.base_causal_lm = base_causal_lm
        self.text_model = (
            base_causal_lm.model.language_model
            if hasattr(base_causal_lm.model, "language_model")
            else base_causal_lm.model
        )
        self.lm_head = base_causal_lm.lm_head
        self.config = self.text_model.config
        self.loop_cfg = loop_cfg

        n_layers = int(self.config.num_hidden_layers)
        if loop_cfg.core_end > n_layers:
            raise ValueError(f"core_end={loop_cfg.core_end} exceeds num_hidden_layers={n_layers}")
        if int(self.config.hc_count) != int(loop_cfg.hc_count) or int(self.config.hidden_size) != int(loop_cfg.hidden_size):
            raise ValueError(
                f"LoopNextConfig (hc={loop_cfg.hc_count}, D={loop_cfg.hidden_size}) != model "
                f"(hc={self.config.hc_count}, D={self.config.hidden_size})"
            )

        # 1. Freeze 100% of base model parameters so stock T=1 is untouchable
        for p in self.base_causal_lm.parameters():
            p.requires_grad_(False)

        # 2. Replace slow Python-loop `Qwen4ExpTextExperts` with sync-free differentiable `FP8RoutedExperts`
        for lid in range(n_layers):
            layer = self.text_model.layers[lid]
            if layer is not None and not isinstance(layer.mlp.experts, FP8RoutedExperts):
                layer.mlp.experts = FP8RoutedExperts.from_hf_experts(layer.mlp.experts)

        dev = (
            self.lm_head.weight.device
            if self.lm_head is not None
            else next(self.text_model.parameters()).device
        )

        # 3. Build 4-stream WorkspaceEntry + macro-block CrossPassMixers
        self.workspace_entry = FourStreamWorkspaceEntry(
            hc_count=loop_cfg.hc_count,
            hidden_size=loop_cfg.hidden_size,
            rank=loop_cfg.entry_rank,
            max_extra_passes=loop_cfg.max_extra_passes,
            per_pass_conditioning=loop_cfg.per_pass_conditioning,
            s_hat_mode=loop_cfg.s_hat_mode,
            delta_rms_match=loop_cfg.delta_rms_match,
        ).to(dev)

        self.cross_pass_mixers = nn.ModuleDict(
            {
                str(lid): GroupedCrossPassMixer(
                    hc_count=loop_cfg.hc_count,
                    hidden_size=loop_cfg.hidden_size,
                    rank=loop_cfg.mixer_rank,
                    max_extra_passes=loop_cfg.max_extra_passes,
                    per_pass_conditioning=loop_cfg.per_pass_conditioning,
                    delta_rms_match=loop_cfg.delta_rms_match,
                ).to(dev)
                for lid in loop_cfg.mixer_layers
            }
        )

        # 4. Attach Stem LoRA adapters strictly to Core (`core_start..core_end`) and Coda (`core_end..coda_end`)
        self._core_loras: List[HorizonLoRALinear] = []
        self._coda_loras: List[HorizonLoRALinear] = []

        for lid in range(loop_cfg.core_start, loop_cfg.core_end):
            self._core_loras.extend(
                self._wrap_layer_linears(
                    self.text_model.layers[lid],
                    rank=loop_cfg.lora_rank,
                    alpha=loop_cfg.lora_alpha,
                    max_extra_passes=loop_cfg.max_extra_passes,
                    gate_rank=loop_cfg.gate_lora_rank,
                )
            )

        coda_end = min(n_layers, loop_cfg.core_end + loop_cfg.coda_lora_layers)
        if loop_cfg.coda_lora_rank > 0 or loop_cfg.coda_gate_lora_rank > 0:
            for lid in range(loop_cfg.core_end, coda_end):
                self._coda_loras.extend(
                    self._wrap_layer_linears(
                        self.text_model.layers[lid],
                        rank=loop_cfg.coda_lora_rank,
                        alpha=loop_cfg.lora_alpha,
                        max_extra_passes=0,
                        gate_rank=loop_cfg.coda_gate_lora_rank,
                    )
                )

        self.prelude_unloaded = False
        self.dflash_bridges: Dict[str, torch.Tensor] = {}

    def unwrap_adapters(self) -> nn.Module:
        """Restore `base_causal_lm` linear & router modules in-place so another `LoopNextConfig` can wrap it cleanly."""
        for layer in self.text_model.layers:
            if layer is None:
                continue
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                for site in GDN_LORA_SITES:
                    mod = getattr(la, site, None)
                    if isinstance(mod, HorizonLoRALinear):
                        setattr(la, site, mod.base)
            else:
                sa = layer.self_attn
                for site in QSA_LORA_SITES:
                    mod = getattr(sa, site, None)
                    if isinstance(mod, HorizonLoRALinear):
                        setattr(sa, site, mod.base)
            sh = layer.mlp.shared_expert
            for site in SHARED_MLP_LORA_SITES:
                mod = getattr(sh, site, None)
                if isinstance(mod, HorizonLoRALinear):
                    setattr(sh, site, mod.base)
            if isinstance(layer.mlp.gate, LoRARouterWrapper):
                layer.mlp.gate = layer.mlp.gate.base_router
        self._core_loras.clear()
        self._coda_loras.clear()
        return self.base_causal_lm

    def _wrap_layer_linears(
        self,
        layer: nn.Module,
        *,
        rank: int,
        alpha: float,
        max_extra_passes: int,
        gate_rank: int,
    ) -> List[HorizonLoRALinear]:
        wrapped: List[HorizonLoRALinear] = []
        per_pass = self.loop_cfg.per_pass_conditioning and max_extra_passes > 0

        def _make(lin: nn.Linear, r: int = rank) -> HorizonLoRALinear:
            w = HorizonLoRALinear(
                lin,
                rank=r,
                alpha=alpha,
                max_extra_passes=max_extra_passes,
                per_pass_conditioning=per_pass,
                fp32_eval=self.loop_cfg.fp32_lora_eval,
            )
            wrapped.append(w)
            return w

        if rank > 0:
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                for site in GDN_LORA_SITES:
                    setattr(la, site, _make(getattr(la, site)))
            else:
                sa = layer.self_attn
                for site in QSA_LORA_SITES:
                    setattr(sa, site, _make(getattr(sa, site)))
                # Note: `sa.indexer.index_qk_proj` feeds hard `topk().indices` with no continuous score
                # multiplier in `qwen4_exp`, so standard CE/KL/RLVR gives it `grad=None`; keep it frozen.

            sh = layer.mlp.shared_expert
            for site in SHARED_MLP_LORA_SITES:
                setattr(sh, site, _make(getattr(sh, site)))

        if gate_rank > 0:
            router_wrap = LoRARouterWrapper(
                layer.mlp.gate,
                rank=gate_rank,
                alpha=alpha,
                max_extra_passes=max_extra_passes,
                per_pass_conditioning=per_pass,
                fp32_eval=self.loop_cfg.fp32_lora_eval,
            )
            layer.mlp.gate = router_wrap
            wrapped.append(router_wrap.lora_proj)

        return wrapped

    def _set_core_lora_state(self, active: bool, p_eff: Optional[int] = None, r_eff: Optional[int] = None) -> None:
        for mod in self._core_loras:
            mod.set_context(active, p_eff, r_eff)

    def _set_coda_lora_state(self, active: bool) -> None:
        for mod in self._coda_loras:
            mod.set_context(active, None, None)

    def unload_prelude_and_ple(self) -> None:
        """Free `embed_tokens` + `layers[0..core_start-1]` (including the `51.2B` PLE table) on `1x H200`."""
        if self.prelude_unloaded:
            return
        self.text_model.embed_tokens = None
        for lid in range(self.loop_cfg.core_start):
            self.text_model.layers[lid] = None
        self.prelude_unloaded = True
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _compute_position_embeddings(
        self, hidden_like: torch.Tensor, position_ids: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = hidden_like.shape[:2]
        if position_ids is None:
            pos = torch.arange(seq_len, device=hidden_like.device, dtype=torch.long)
            pos3 = pos.view(1, 1, seq_len).expand(3, bsz, seq_len)
        elif position_ids.ndim == 2:
            pos3 = position_ids.unsqueeze(0).expand(3, bsz, seq_len)
        elif position_ids.shape[0] == 4:
            pos3 = position_ids[1:]
        else:
            pos3 = position_ids
        return self.text_model.rotary_emb(hidden_like, pos3)

    def _run_single_layer(
        self,
        layer: nn.Module,
        stream_h: torch.Tensor,  # [B, S, 4 * D]
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        *,
        doc_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        conv_mask: Optional[torch.Tensor] = None,
        ple_input_ids: Optional[torch.Tensor] = None,
        record_topk_into: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        import contextlib

        ctx_dev = torch.cuda.device(stream_h.device) if stream_h.is_cuda else contextlib.nullcontext()
        with ctx_dev:
            if layer.ple is not None:
                stream_h = stream_h + layer.ple(stream_h, ple_input_ids, cache=None, conv_mask=conv_mask)

            mixed_attn, hyper_in, inj_attn = layer.attn_hyper_connection(stream_h)
            if layer.layer_type == "linear_attention":
                attn_out = _gdn_forward_varlen_safe(
                    layer.linear_attn, mixed_attn, cu_seqlens=cu_seqlens, conv_mask=conv_mask
                )
            else:
                attn_out, _ = patched_qwen4_attention_forward(
                    layer.self_attn, mixed_attn, position_embeddings, doc_ids=doc_ids
                )
            stream_h = hyper_in + (attn_out.unsqueeze(-2) * inj_attn.unsqueeze(-1)).flatten(-2)

            mixed_mlp, hyper_in2, inj_mlp = layer.mlp_hyper_connection(stream_h)
            if record_topk_into is None:
                mlp_out = layer.mlp(mixed_mlp)
            else:
                bsz, seq_len, hdim = mixed_mlp.shape
                flat_x = mixed_mlp.view(-1, hdim)
                sh_out = layer.mlp.shared_expert(flat_x)
                _, rw, sel_exp = layer.mlp.gate(flat_x)
                record_topk_into.append(sel_exp.detach())
                exp_out = layer.mlp.experts(flat_x, sel_exp, rw)
                sh_out = torch.sigmoid(layer.mlp.shared_expert_gate(flat_x)) * sh_out
                mlp_out = (exp_out + sh_out).reshape(bsz, seq_len, hdim)

            stream_h = hyper_in2 + (mlp_out.unsqueeze(-2) * inj_mlp.unsqueeze(-1)).flatten(-2)
            return stream_h

    @torch.no_grad()
    def produce_boundary_anchor(
        self,
        input_ids: torch.Tensor,  # [B, S]
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run frozen Prelude `0..core_start-1` (`embed + PLE + 4 macro-blocks`) and return `[B, S, 4 * D]` anchor."""
        if self.prelude_unloaded:
            raise RuntimeError("Prelude layers were unloaded; cannot compute live anchor from input_ids.")
        embeds = self.text_model.embed_tokens(input_ids)
        pos_emb = self._compute_position_embeddings(embeds, position_ids)
        conv_mask = attention_mask.bool() if attention_mask is not None else None
        ple_ids = input_ids
        if conv_mask is not None and self.config.ple_layer_ids:
            eos = self.config.eos_token_id[0] if isinstance(self.config.eos_token_id, list) else self.config.eos_token_id
            ple_ids = torch.where(conv_mask, input_ids, eos)

        stream_h = embeds.repeat(1, 1, self.config.hc_count)
        for lid in range(self.loop_cfg.core_start):
            stream_h = self._run_single_layer(
                self.text_model.layers[lid],
                stream_h,
                pos_emb,
                conv_mask=conv_mask,
                ple_input_ids=ple_ids,
            )
        return stream_h.detach()

    def _run_layer_maybe_ckpt(
        self,
        lid: int,
        stream_h: torch.Tensor,
        pos_emb: Tuple[torch.Tensor, torch.Tensor],
        *,
        p_eff: Optional[int],
        r_eff: Optional[int],
        is_core_extra: bool,
        use_ckpt: bool,
        doc_ids: Optional[torch.Tensor],
        cu_seqlens: Optional[torch.Tensor],
        conv_mask: Optional[torch.Tensor],
        record_topk_into: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        layer = self.text_model.layers[lid]
        if not use_ckpt:
            if is_core_extra:
                self._set_core_lora_state(True, p_eff, r_eff)
            return self._run_single_layer(
                layer,
                stream_h,
                pos_emb,
                doc_ids=doc_ids,
                cu_seqlens=cu_seqlens,
                conv_mask=conv_mask,
                record_topk_into=record_topk_into,
            )

        # Under gradient checkpointing, re-bind `(p_eff, r_eff)` inside the checkpointed closure
        # so backward recomputation sees the exact pass context of pass `p`!
        # Guard `len(record_topk_into) == 0` so backward recomputation never double-appends or disables checkpointing!
        def _ckpt_fn(h_in: torch.Tensor) -> torch.Tensor:
            if is_core_extra:
                self._set_core_lora_state(True, p_eff, r_eff)
            else:
                self._set_coda_lora_state(True)
            rec_target = record_topk_into if (record_topk_into is not None and len(record_topk_into) == 0) else None
            return self._run_single_layer(
                layer,
                h_in,
                pos_emb,
                doc_ids=doc_ids,
                cu_seqlens=cu_seqlens,
                conv_mask=conv_mask,
                record_topk_into=rec_target,
            )

        return grad_checkpoint(_ckpt_fn, stream_h, use_reentrant=False)

    def forward_from_anchor(
        self,
        anchor_h: torch.Tensor,  # [B, S, 4 * D]
        position_ids: Optional[torch.Tensor] = None,
        *,
        num_passes: Optional[int] = None,
        doc_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        conv_mask: Optional[torch.Tensor] = None,
        zero_gates: bool = False,
        anchor_only: bool = False,
        force_carry: bool = False,
        control_t1: bool = False,
        return_teacher_coda: bool = False,
        return_pre_mixer: bool = False,
        apply_loop_cd: bool = False,
        loop_cd_omega: Optional[float] = None,
        loop_cd_ref: Optional[str] = None,
        track_expert_jaccard: bool = False,
    ) -> LoopedForwardOutput:
        """Run Core `T` passes + Coda starting from Boundary-16 `anchor_h [B, S, 4 * D]`."""
        T = 1 if control_t1 else int(num_passes if num_passes is not None else self.loop_cfg.num_passes)
        if T < 1:
            raise ValueError(f"num_passes must be >= 1, got {T}")

        # Build dummy `[B, S, 1]` carrier in `anchor_h`'s dtype/device to compute RoPE tables once
        pos_emb = self._compute_position_embeddings(anchor_h[..., :1], position_ids)
        use_ckpt = bool(self.training and self.loop_cfg.grad_checkpoint)
        mixer_set = set(self.loop_cfg.mixer_layers)
        n_layers = int(self.config.num_hidden_layers)

        # --- Matched T=1 Control Arm (`control_t1=True`): 1 pass with active Core + Coda LoRA ---
        if control_t1:
            teacher_h = None
            if return_teacher_coda:
                with torch.no_grad():
                    self._set_core_lora_state(False)
                    self._set_coda_lora_state(False)
                    h_t = anchor_h.detach()
                    for lid in range(self.loop_cfg.core_start, n_layers):
                        h_t = self._run_single_layer(
                            self.text_model.layers[lid], h_t, pos_emb, doc_ids=doc_ids, cu_seqlens=cu_seqlens, conv_mask=conv_mask
                        )
                    teacher_h = self.text_model.hyper_connection_mixer(h_t).detach()

            self._set_core_lora_state(True, 0, 0)
            self._set_coda_lora_state(True)
            h_c = anchor_h
            for lid in range(self.loop_cfg.core_start, self.loop_cfg.core_end):
                h_c = self._run_layer_maybe_ckpt(
                    lid, h_c, pos_emb, p_eff=0, r_eff=0, is_core_extra=True, use_ckpt=use_ckpt,
                    doc_ids=doc_ids, cu_seqlens=cu_seqlens, conv_mask=conv_mask,
                )
            for lid in range(self.loop_cfg.core_end, n_layers):
                h_c = self._run_layer_maybe_ckpt(
                    lid, h_c, pos_emb, p_eff=None, r_eff=None, is_core_extra=False, use_ckpt=use_ckpt,
                    doc_ids=doc_ids, cu_seqlens=cu_seqlens, conv_mask=conv_mask,
                )
            self._set_core_lora_state(False)
            self._set_coda_lora_state(False)
            pre_mix = h_c if return_pre_mixer else None
            last_h = self.text_model.hyper_connection_mixer(h_c)
            return LoopedForwardOutput(
                last_hidden_state=last_h,
                teacher_hidden_state=teacher_h,
                pre_mixer_stream=pre_mix,
            )

        # --- Pass 0 (Frozen Stem: `core_lora` OFF, detached from autograd!) ---
        p0_topk: Optional[List[torch.Tensor]] = [] if (track_expert_jaccard and T > 1) else None
        is_core_exit = self.loop_cfg.mixer_source == "core_exit"
        prev_mixer_taps: Dict[int, torch.Tensor] = {}

        with torch.no_grad():
            self._set_core_lora_state(False)
            self._set_coda_lora_state(False)
            h = anchor_h.detach()
            for lid in range(self.loop_cfg.core_start, self.loop_cfg.core_end):
                if not is_core_exit and lid in mixer_set and T > 1:
                    prev_mixer_taps[lid] = h.detach()
                h = self._run_single_layer(
                    self.text_model.layers[lid],
                    h,
                    pos_emb,
                    doc_ids=doc_ids,
                    cu_seqlens=cu_seqlens,
                    conv_mask=conv_mask,
                    record_topk_into=p0_topk,
                )
            s_0 = h.detach()

            if T == 1:
                for lid in range(self.loop_cfg.core_end, n_layers):
                    h = self._run_single_layer(
                        self.text_model.layers[lid],
                        h,
                        pos_emb,
                        doc_ids=doc_ids,
                        cu_seqlens=cu_seqlens,
                        conv_mask=conv_mask,
                    )
                pre_mix = h if return_pre_mixer else None
                last_h = self.text_model.hyper_connection_mixer(h)
                return LoopedForwardOutput(
                    last_hidden_state=last_h,
                    teacher_hidden_state=last_h if return_teacher_coda else None,
                    pre_mixer_stream=pre_mix,
                )

            # Free Stock `T=1` Teacher from `s_0` through frozen Coda (`coda_lora` OFF)!
            teacher_h = None
            if return_teacher_coda:
                ht = s_0
                for lid in range(self.loop_cfg.core_end, n_layers):
                    ht = self._run_single_layer(
                        self.text_model.layers[lid],
                        ht,
                        pos_emb,
                        doc_ids=doc_ids,
                        cu_seqlens=cu_seqlens,
                        conv_mask=conv_mask,
                    )
                teacher_h = self.text_model.hyper_connection_mixer(ht).detach()

        # --- Extra Recurrent Passes `p = 1 .. T - 1` ---
        s_prev = s_0
        s_penultimate: Optional[torch.Tensor] = None
        last_pass_topk: Optional[List[torch.Tensor]] = None

        for p in range(1, T):
            if p == T - 1:
                s_penultimate = s_prev
                if track_expert_jaccard:
                    last_pass_topk = []

            p_eff, r_eff = self.loop_cfg.pass_indices(p, T)
            anc_det = anchor_h.detach()
            we_has_grad = anc_det.requires_grad or s_prev.requires_grad or any(
                prm.requires_grad for prm in self.workspace_entry.parameters()
            )
            if use_ckpt and we_has_grad:
                x_p = grad_checkpoint(
                    lambda a_in, s_in, _pe=p_eff, _re=r_eff: self.workspace_entry(
                        a_in,
                        s_in,
                        _pe,
                        _re,
                        zero_gates=zero_gates,
                        anchor_only=anchor_only,
                        force_carry=force_carry,
                    ),
                    anc_det,
                    s_prev,
                    use_reentrant=False,
                )
            else:
                x_p = self.workspace_entry(
                    anc_det,
                    s_prev,
                    p_eff,
                    r_eff,
                    zero_gates=zero_gates,
                    anchor_only=anchor_only,
                    force_carry=force_carry,
                )

            next_mixer_taps: Dict[int, torch.Tensor] = {}
            h_cur = x_p
            for lid in range(self.loop_cfg.core_start, self.loop_cfg.core_end):
                if lid in mixer_set:
                    m_prev = s_prev if is_core_exit else prev_mixer_taps[lid]
                    if not is_core_exit and p < T - 1:
                        # Store pre-layer state of pass `p` for pass `p + 1`'s mixer
                        next_mixer_taps[lid] = h_cur
                    mix_mod = self.cross_pass_mixers[str(lid)]
                    mix_has_grad = h_cur.requires_grad or m_prev.requires_grad or any(
                        prm.requires_grad for prm in mix_mod.parameters()
                    )
                    if use_ckpt and mix_has_grad:
                        h_cur = grad_checkpoint(
                            lambda x_in, m_in, _mm=mix_mod, _pe=p_eff, _re=r_eff: _mm(
                                x_in,
                                m_in,
                                _pe,
                                _re,
                                zero_gates=zero_gates,
                                anchor_only=anchor_only,
                            ),
                            h_cur,
                            m_prev,
                            use_reentrant=False,
                        )
                    else:
                        h_cur = mix_mod(
                            h_cur,
                            m_prev,
                            p_eff,
                            r_eff,
                            zero_gates=zero_gates,
                            anchor_only=anchor_only,
                        )
                h_cur = self._run_layer_maybe_ckpt(
                    lid,
                    h_cur,
                    pos_emb,
                    p_eff=p_eff,
                    r_eff=r_eff,
                    is_core_extra=True,
                    use_ckpt=use_ckpt,
                    doc_ids=doc_ids,
                    cu_seqlens=cu_seqlens,
                    conv_mask=conv_mask,
                    record_topk_into=last_pass_topk if p == T - 1 else None,
                )
            prev_mixer_taps = next_mixer_taps
            s_prev = h_cur

        self._set_core_lora_state(False)

        # --- Optional Inference-Time `LoopCD-Hidden` right before Coda `L32` ---
        coda_in = s_prev
        omega = float(self.loop_cfg.loop_cd_omega if loop_cd_omega is None else loop_cd_omega)
        eff_cd_ref = self.loop_cfg.loop_cd_ref if loop_cd_ref is None else str(loop_cd_ref)
        if apply_loop_cd and not zero_gates and omega != 0.0 and T >= 2:
            ref_s = s_0 if eff_cd_ref == "first" else (s_penultimate if s_penultimate is not None else s_0)
            coda_in = apply_loop_cd_hidden(
                s_prev,
                ref_s,
                omega,
                hc_count=self.loop_cfg.hc_count,
                rms_match_streams=self.loop_cfg.loop_cd_rms_match,
                rms_mode=self.loop_cfg.loop_cd_rms_mode,
            )

        # --- Coda `core_end .. num_hidden_layers - 1` (`coda_lora` ON iff `not zero_gates`) ---
        coda_active = not zero_gates
        self._set_coda_lora_state(coda_active)
        h_coda = coda_in
        for lid in range(self.loop_cfg.core_end, n_layers):
            h_coda = self._run_layer_maybe_ckpt(
                lid,
                h_coda,
                pos_emb,
                p_eff=None,
                r_eff=None,
                is_core_extra=False,
                use_ckpt=use_ckpt and coda_active,
                doc_ids=doc_ids,
                cu_seqlens=cu_seqlens,
                conv_mask=conv_mask,
            )
        self._set_coda_lora_state(False)

        pre_mix = h_coda if return_pre_mixer else None
        last_h = self.text_model.hyper_connection_mixer(h_coda)

        jaccard_val: Optional[float] = None
        if p0_topk and last_pass_topk and len(p0_topk) == len(last_pass_topk):
            overlaps = []
            top_k = p0_topk[0].shape[-1]
            for a_idx, b_idx in zip(p0_topk, last_pass_topk):
                # Vectorized set overlap fraction `(a & b) / top_k` (`[N, K, 1] == [N, 1, K]`)
                shared = (a_idx.unsqueeze(-1) == b_idx.unsqueeze(-2)).any(dim=-1).float().mean().item()
                # Convert shared/K to Jaccard `shared / (2K - shared)`:
                inter = shared * top_k
                overlaps.append(inter / max(1e-6, 2.0 * top_k - inter))
            jaccard_val = float(sum(overlaps) / len(overlaps))

        return LoopedForwardOutput(
            last_hidden_state=last_h,
            teacher_hidden_state=teacher_h,
            pre_mixer_stream=pre_mix,
            expert_jaccard=jaccard_val,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        num_passes: Optional[int] = None,
        zero_gates: bool = False,
        anchor_only: bool = False,
        force_carry: bool = False,
        control_t1: bool = False,
        return_logits: bool = True,
        apply_loop_cd: bool = False,
        loop_cd_omega: Optional[float] = None,
        loop_cd_ref: Optional[str] = None,
    ):
        """Full end-to-end forward from `input_ids` (used in tests, live-stem eval, and generation)."""
        T = 1 if control_t1 else int(num_passes if num_passes is not None else self.loop_cfg.num_passes)
        if T == 1 and not control_t1:
            # Bit-exact unmodified stock path when Prelude is loaded!
            if not self.prelude_unloaded:
                self._set_core_lora_state(False)
                self._set_coda_lora_state(False)
                anchor = self.produce_boundary_anchor(input_ids, position_ids=position_ids, attention_mask=attention_mask)
                out = self.forward_from_anchor(
                    anchor,
                    position_ids=position_ids,
                    num_passes=1,
                    conv_mask=attention_mask.bool() if attention_mask is not None else None,
                )
                return self.lm_head(out.last_hidden_state) if return_logits else out

        anchor = self.produce_boundary_anchor(input_ids, position_ids=position_ids, attention_mask=attention_mask)
        out = self.forward_from_anchor(
            anchor,
            position_ids=position_ids,
            num_passes=T,
            conv_mask=attention_mask.bool() if attention_mask is not None else None,
            zero_gates=zero_gates,
            anchor_only=anchor_only,
            control_t1=control_t1,
            apply_loop_cd=apply_loop_cd,
            loop_cd_omega=loop_cd_omega,
            loop_cd_ref=loop_cd_ref,
        )
        return self.lm_head(out.last_hidden_state) if return_logits else out

    # ==========================================================================
    # Parameter Groups & Compact Adapter Serialization (`~168 MB`)
    # ==========================================================================

    def all_loop_named_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        """Return all loop adapter parameters (regardless of `requires_grad`) so partial-freeze continual merges
        still serialize and load complete checkpoints cleanly.
        """
        out: List[Tuple[str, nn.Parameter]] = []
        for n, p in self.workspace_entry.named_parameters():
            out.append((f"workspace_entry.{n}", p))
        for n, p in self.cross_pass_mixers.named_parameters():
            out.append((f"cross_pass_mixers.{n}", p))
        n_layers = int(self.config.num_hidden_layers)
        coda_end = min(n_layers, self.loop_cfg.core_end + self.loop_cfg.coda_lora_layers)
        for lid in range(self.loop_cfg.core_start, coda_end):
            layer = self.text_model.layers[lid]
            if layer is None:
                continue
            for sub_n, p in layer.named_parameters():
                if ".lora_a" in sub_n or ".lora_b" in sub_n or ".pass_delta" in sub_n or ".rem_delta" in sub_n:
                    out.append((f"layers.{lid}.{sub_n}", p))
        return out

    def trainable_named_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        return [(n, p) for n, p in self.all_loop_named_parameters() if p.requires_grad]

    def set_lora_trainable_(self, trainable: bool = True) -> None:
        """Freeze or unfreeze all Core + Coda LoRA weights (for v4 Phase A scaffold-only warmup)."""
        flag = bool(trainable)
        for mod in self._core_loras + self._coda_loras:
            mod.lora_a.requires_grad_(flag)
            mod.lora_b.requires_grad_(flag)
            if mod.has_pass_gates:
                mod.pass_delta.requires_grad_(flag)
                mod.rem_delta.requires_grad_(flag)

    def gate_diagnostics(self) -> Dict[str, float]:
        """Return live inter-pass gate openness (`|tanh(g_state)|`, `|gamma|`) and LoRA RMS."""
        with torch.no_grad():
            gs, gm = self.workspace_entry.effective_gates(0, 0)
            tgs = torch.tanh(gs).abs()
            tgm = torch.tanh(gm).abs() if self.loop_cfg.delta_rms_match else gm.abs()
            gammas = []
            for m in self.cross_pass_mixers.values():
                g, _ = m.effective_gates(0, 0)
                gammas.append((torch.tanh(g).abs() if self.loop_cfg.delta_rms_match else g.abs()).mean())
            g_mean = float((sum(gammas) / len(gammas)).item()) if gammas else 0.0
            lbs = [mod.lora_b.float().pow(2).mean().sqrt() for mod in (self._core_loras + self._coda_loras)]
            lb_rms = float((sum(lbs) / len(lbs)).item()) if lbs else 0.0
            return {
                "mean_abs_tanh_gs": round(float(tgs.mean().item()), 5),
                "max_abs_tanh_gs": round(float(tgs.max().item()), 5),
                "mean_abs_gm": round(float(tgm.mean().item()), 5),
                "mean_abs_gamma": round(g_mean, 5),
                "mean_lora_b_rms": round(lb_rms, 6),
            }

    def freeze_recurrence_scaffold_(self, *, freeze_pass_deltas: bool = True) -> None:
        """Freeze `workspace_entry` + all `cross_pass_mixers` (and optionally per-pass `pass_delta`/`rem_delta`)
        while keeping Core + Coda `(lora_a, lora_b)` trainable for continual adapter merging.
        """
        for p in self.workspace_entry.parameters():
            p.requires_grad_(False)
        for p in self.cross_pass_mixers.parameters():
            p.requires_grad_(False)
        for mod in self._core_loras + self._coda_loras:
            mod.lora_a.requires_grad_(True)
            mod.lora_b.requires_grad_(True)
            if mod.has_pass_gates:
                mod.pass_delta.requires_grad_(not freeze_pass_deltas)
                mod.rem_delta.requires_grad_(not freeze_pass_deltas)

    def parameter_groups(
        self,
        base_lr: float = 1e-4,
        gate_lr_mult: float = 20.0,
        weight_decay: float = 0.01,
        *,
        lora_lr: Optional[float] = None,
        scale_lora_by_out_dim: bool = False,
    ) -> Tuple[List[dict], List[nn.Parameter], List[nn.Parameter]]:
        """Split trainable params into gates (`lr * gate_lr_mult, wd=0`), entry/cross-pass mixers (`base_lr, wd`),
        and LoRA projections (`lora_lr` with optional `sqrt(hidden / out_dim)` spectral balancing on fused QKV/Q+gate).

        Group names: `"gates"` (hot `g_state_base`, `base_lr * gate_lr_mult`), `"gates_gmix"` (`g_mix_base`, `base_lr`),
        `"gates_gamma"` (mixer `gamma`, `base_lr / sqrt(N_mixers)`), `"entry_norms"` (slow `*_pass`/`*_rem`/
        `delta_kappa*`/norm weights, `0.4 * base_lr`), `"entry_mixers"` (`entry_*`/`mix_*`), `"lora_x{mult}"`.
        """
        import math

        eff_lora_lr = float(base_lr if lora_lr is None else lora_lr)
        h_ref = float(max(1, self.loop_cfg.hidden_size))

        gate_params: List[nn.Parameter] = []
        mixer_params: List[nn.Parameter] = []
        lora_all_params: List[nn.Parameter] = []
        lora_by_scale: Dict[float, List[nn.Parameter]] = {}

        # Physically grounded v4 Open-Channel gate learning rates (verified live on H200):
        # 1. ONLY `g_state_base` gets `base_lr * gate_lr_mult` (noise-free L31->L16 state carry `s_hat`).
        # 2. `g_mix_base` gets `base_lr` (co-paced 1:1 with `entry_a/b` as `B @ A` rotates out of random init).
        # 3. `mixer.gamma` gets `base_lr / sqrt(N_mixers)` (prevents additive random-projection shock).
        # 4. `*_pass` / `*_rem` offsets, multiplicative `delta_kappa*`, and `.weight` norms get `0.4 * base_lr`
        #    (eliminates 3x Adam sign-step pile-up and `(1 + tanh(dkappa))^L` residual-norm drift).
        state_gate_params: List[nn.Parameter] = []
        gmix_gate_params: List[nn.Parameter] = []
        gamma_gate_params: List[nn.Parameter] = []
        slow_gate_suffixes = (
            "g_state_pass",
            "g_state_rem",
            "g_mix_pass",
            "g_mix_rem",
            "gamma_pass",
            "gamma_rem",
            "delta_kappa",
            "dkappa_pass",
            "dkappa_rem",
            "pass_delta",
            "rem_delta",
        )
        norm_suffixes = (".weight",)  # GroupedRMSNorm weights inside entry/mixers (wd=0)
        mixer_suffixes = ("entry_a", "entry_b", "mix_a", "mix_b")
        norm_params: List[nn.Parameter] = []
        slow_gate_params: List[nn.Parameter] = []

        for name, param in self.trainable_named_parameters():
            if name.endswith("g_state_base"):
                state_gate_params.append(param)
                gate_params.append(param)
            elif name.endswith("g_mix_base"):
                gmix_gate_params.append(param)
                gate_params.append(param)
            elif name.endswith(".gamma"):
                gamma_gate_params.append(param)
                gate_params.append(param)
            elif name.endswith(slow_gate_suffixes):
                slow_gate_params.append(param)
                gate_params.append(param)
            elif name.endswith(norm_suffixes):
                norm_params.append(param)
                gate_params.append(param)
            elif name.endswith(mixer_suffixes):
                mixer_params.append(param)
                lora_all_params.append(param)
            else:
                lora_all_params.append(param)
                mult = 1.0
                if scale_lora_by_out_dim and name.endswith(".lora_b") and param.ndim == 2:
                    out_dim = float(param.shape[0])
                    if out_dim > h_ref:
                        mult = round(math.sqrt(h_ref / out_dim), 4)
                lora_by_scale.setdefault(mult, []).append(param)

        n_mixers = max(1, len(gamma_gate_params))
        gamma_lr = float(base_lr) / math.sqrt(float(n_mixers))
        slow_lr = float(base_lr) * 0.4
        groups: List[dict] = []
        if state_gate_params:
            groups.append(
                {
                    "params": state_gate_params,
                    "lr": float(base_lr) * float(gate_lr_mult),
                    "base_lr": float(base_lr) * float(gate_lr_mult),
                    "weight_decay": 0.0,
                    "group_name": "gates",
                }
            )
        if gmix_gate_params:
            groups.append(
                {
                    "params": gmix_gate_params,
                    "lr": float(base_lr),
                    "base_lr": float(base_lr),
                    "weight_decay": 0.0,
                    "group_name": "gates_gmix",
                }
            )
        if gamma_gate_params:
            groups.append(
                {
                    "params": gamma_gate_params,
                    "lr": gamma_lr,
                    "base_lr": gamma_lr,
                    "weight_decay": 0.0,
                    "group_name": "gates_gamma",
                }
            )
        if slow_gate_params or norm_params:
            groups.append(
                {
                    "params": slow_gate_params + norm_params,
                    "lr": slow_lr,
                    "base_lr": slow_lr,
                    "weight_decay": 0.0,
                    "group_name": "entry_norms",
                }
            )
        if mixer_params:
            groups.append(
                {
                    "params": mixer_params,
                    "lr": float(base_lr),
                    "base_lr": float(base_lr),
                    "weight_decay": float(weight_decay),
                    "group_name": "entry_mixers",
                }
            )
        for mult in sorted(lora_by_scale.keys(), reverse=True):
            groups.append(
                {
                    "params": lora_by_scale[mult],
                    "lr": eff_lora_lr * mult,
                    "base_lr": eff_lora_lr * mult,
                    "weight_decay": float(weight_decay),
                    "group_name": f"lora_x{mult}",
                }
            )
        return groups, gate_params, lora_all_params

    @staticmethod
    def _canonical_loop_key(name: str) -> str:
        idx = name.find("layers.")
        return name[idx:] if idx >= 0 else name

    def loop_state_dict(self) -> Dict[str, torch.Tensor]:
        """Export all loop adapter parameters under canonical portable keys (`layers.{lid}.*`)."""
        sd: Dict[str, torch.Tensor] = {}
        for name, param in self.all_loop_named_parameters():
            sd[self._canonical_loop_key(name)] = param.detach().cpu().contiguous()
        return sd

    def export_alesha_v3_state_dict(self) -> Dict[str, torch.Tensor]:
        """Export adapter in `alesha-pro/Looped-Qwen3.8-Flash-Next` (`version: 3`) key layout (`core_steps.*`,
        `coda.*`, 1.0-centered RMSNorm weights, and preserved `dflash_bridges.*` tensors) for `Strata` & `vLLM`.
        """
        return export_alesha_v3_state_dict(
            self.loop_state_dict(),
            core_start=self.loop_cfg.core_start,
            core_end=self.loop_cfg.core_end,
            dflash_bridges=self.dflash_bridges,
        )

    def save_alesha_v3_checkpoint(self, path: str | Path, *, step: int = 0, extra_meta: Optional[dict] = None) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        sd_v3 = self.export_alesha_v3_state_dict()
        st_torch.save_file(sd_v3, str(ckpt_path), metadata={"format": "alesha-v3"})
        sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        lcfg = self.loop_cfg
        meta = {
            "version": 3,
            "step": int(step),
            "sha256": sha,
            "T_max": int(lcfg.max_trained_passes),
            "num_tensors": len(sd_v3),
            "num_parameters": int(sum(t.numel() for t in sd_v3.values())),
            "arch": str(getattr(self.config, "model_type", "qwen4_exp_text")),
            "loop_config": {
                "mode": "gated_workspace",
                "core_start": int(lcfg.core_start),
                "core_end": int(lcfg.core_end),
                "num_passes": int(lcfg.num_passes),
                "max_passes": int(lcfg.max_passes),
                "max_trained_passes": int(lcfg.max_trained_passes),
                "hc_count": int(lcfg.hc_count),
                "hidden_size": int(lcfg.hidden_size),
                "entry_rank": int(lcfg.entry_rank),
                "mixer_rank": int(lcfg.mixer_rank),
                # Native-v1 semantics are recorded explicitly so a `from_checkpoint` round trip restores the
                # exact mixer layout / tap source / s_hat math (legacy v3 files fall back to `core_exit` etc.).
                "mixer_layers": [int(x) for x in lcfg.mixer_layers],
                "mixer_source": str(lcfg.mixer_source),
                "s_hat_mode": str(lcfg.s_hat_mode),
                "loop_cd_rms_mode": str(lcfg.loop_cd_rms_mode),
                "loop_cd_rms_match": bool(lcfg.loop_cd_rms_match),
                "lora_rank": int(lcfg.lora_rank),
                "lora_alpha": float(lcfg.lora_alpha),
                "coda_lora_rank": int(lcfg.coda_lora_rank),
                "coda_lora_layers": int(lcfg.coda_lora_layers),
                "lora_moe_router": bool(lcfg.gate_lora_rank > 0 or lcfg.coda_gate_lora_rank > 0),
                "router_lora_rank": int(lcfg.gate_lora_rank),
                "coda_router_lora_rank": int(lcfg.coda_gate_lora_rank),
                "per_pass_conditioning": bool(lcfg.per_pass_conditioning),
                "delta_rms_match": bool(lcfg.delta_rms_match),
                "loop_cd_omega": float(lcfg.loop_cd_omega),
                "loop_cd_ref": str(lcfg.loop_cd_ref),
            },
        }
        if extra_meta:
            meta.update(extra_meta)
        ckpt_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        return ckpt_path

    def save_loop_checkpoint(self, path: str | Path, *, step: int = 0, extra_meta: Optional[dict] = None) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        sd = self.loop_state_dict()
        st_torch.save_file(sd, str(ckpt_path), metadata={"format": "looped-qwen4-exp-v1"})

        sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        meta = {
            "format": "looped-qwen4-exp-v1",
            "version": 1,
            "step": int(step),
            "sha256": sha,
            "num_tensors": len(sd),
            "num_parameters": int(sum(t.numel() for t in sd.values())),
            "loop_config": self.loop_cfg.to_dict(),
        }
        if extra_meta:
            meta.update(extra_meta)
        ckpt_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        return ckpt_path

    def load_loop_checkpoint(
        self,
        path: str | Path,
        *,
        verify_sha256: bool = True,
        strict: bool = True,
        lora_only: bool = False,
    ) -> dict:
        ckpt_path, meta_path = resolve_checkpoint_spec(path)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path and meta_path.exists()) else {}
        if verify_sha256 and "sha256" in meta:
            actual = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            if actual != meta["sha256"]:
                raise ValueError(f"Checkpoint SHA-256 mismatch on {ckpt_path}: expected {meta['sha256']}, got {actual}")

        loaded = st_torch.load_file(str(ckpt_path), device="cpu")
        if is_alesha_v3_state_dict(loaded):
            loaded, bridges = convert_alesha_v3_state_dict(
                loaded,
                core_start=self.loop_cfg.core_start,
                core_end=self.loop_cfg.core_end,
                hc_count=self.loop_cfg.hc_count,
                hidden_size=self.loop_cfg.hidden_size,
            )
            self.dflash_bridges = bridges

        param_map: Dict[str, nn.Parameter] = {
            self._canonical_loop_key(name): param for name, param in self.all_loop_named_parameters()
        }

        if lora_only:
            lora_suffixes = (".lora_a", ".lora_b", ".pass_delta", ".rem_delta")
            copied = 0
            with torch.no_grad():
                for k, p in param_map.items():
                    if k.endswith(lora_suffixes) and k in loaded and tuple(loaded[k].shape) == tuple(p.shape):
                        p.copy_(loaded[k].to(device=p.device, dtype=p.dtype))
                        copied += 1
            meta = dict(meta)
            meta["warmstart_lora_copied_tensors"] = copied
        else:
            missing = set(param_map.keys()) - set(loaded.keys())
            unexpected = set(loaded.keys()) - set(param_map.keys())
            if strict and (missing or unexpected):
                raise KeyError(
                    f"Loop checkpoint key mismatch: missing={sorted(missing)[:5]}, unexpected={sorted(unexpected)[:5]}"
                )
            bad_shape = [
                (k, tuple(loaded[k].shape), tuple(p.shape))
                for k, p in param_map.items()
                if k in loaded and tuple(loaded[k].shape) != tuple(p.shape)
            ]
            if bad_shape:
                raise ValueError(f"Loop checkpoint shape mismatch: {bad_shape[:5]}")
            with torch.no_grad():
                for k, p in param_map.items():
                    if k in loaded:
                        p.copy_(loaded[k].to(device=p.device, dtype=p.dtype))
        self.workspace_entry._eval_zero_cache.clear()
        for m in self.cross_pass_mixers.values():
            m._eval_zero_cache.clear()
        for mod in self._core_loras + self._coda_loras:
            mod._eval_b_is_zero = None
        return meta

    DEFAULT_HF_CKPT = "sliderforthewin/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors"

    @classmethod
    def from_checkpoint(
        cls,
        base_causal_lm: nn.Module,
        ckpt_spec: str | Path = DEFAULT_HF_CKPT,
        *,
        verify_sha256: bool = True,
        **cfg_overrides,
    ) -> "LoopedQwen4Exp":
        """Build `LoopedQwen4Exp` with the exact `LoopNextConfig` of `ckpt_spec` (supports both
        `looped-qwen4-exp-v1` and `alesha-pro/Looped-Qwen3.8-Flash-Next` v3 checkpoints, local or HF Hub).
        """
        ckpt_path, meta_path = resolve_checkpoint_spec(ckpt_spec)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path and meta_path.exists()) else {}
        raw_tensors = st_torch.load_file(str(ckpt_path), device="cpu")
        text_model = (
            base_causal_lm.model.language_model
            if hasattr(base_causal_lm.model, "language_model")
            else base_causal_lm.model
        )
        tcfg = text_model.config
        lcfg = infer_loop_config_from_ckpt(
            meta,
            raw_tensors,
            default_hc_count=int(tcfg.hc_count),
            default_hidden_size=int(tcfg.hidden_size),
            default_core_start=12 if arch_from_config(tcfg).is_moe else 16,
            default_core_end=28 if arch_from_config(tcfg).is_moe else 32,
            **cfg_overrides,
        )
        model = cls(base_causal_lm, lcfg)
        model.load_loop_checkpoint(ckpt_path, verify_sha256=verify_sha256)
        return model


def resolve_checkpoint_spec(ckpt_spec: str | Path) -> Tuple[Path, Optional[Path]]:
    """Resolve a local `.safetensors` path, directory, or HuggingFace Hub spec (`org/repo` or `org/repo:file`)."""
    raw = str(ckpt_spec).strip()
    cand = Path(raw).expanduser()
    if cand.is_file():
        mp = cand.with_suffix(".json")
        return cand.resolve(), (mp.resolve() if mp.is_file() else None)
    if cand.is_dir():
        pref = cand / "ckpt_final.safetensors"
        if pref.is_file():
            mp = pref.with_suffix(".json")
            return pref.resolve(), (mp.resolve() if mp.is_file() else None)
        sfs = sorted(cand.glob("*.safetensors"))
        if len(sfs) == 1:
            mp = sfs[0].with_suffix(".json")
            return sfs[0].resolve(), (mp.resolve() if mp.is_file() else None)

    repo_id: Optional[str] = None
    ckpt_rel: Optional[str] = None
    if ":" in raw and not cand.exists():
        repo_id, ckpt_rel = raw.split(":", 1)
    elif "/" in raw and not raw.endswith(".safetensors") and not cand.exists() and len(raw.split("/")) == 2:
        repo_id, ckpt_rel = raw, "ckpt_final.safetensors"

    if repo_id and ckpt_rel:
        from huggingface_hub import hf_hub_download

        local_ckpt = Path(hf_hub_download(repo_id=repo_id, filename=ckpt_rel))
        meta_path: Optional[Path] = None
        if ckpt_rel.endswith(".safetensors"):
            meta_rel = ckpt_rel[: -len(".safetensors")] + ".json"
            try:
                meta_path = Path(hf_hub_download(repo_id=repo_id, filename=meta_rel))
            except Exception:
                sibling = local_ckpt.with_suffix(".json")
                meta_path = sibling if sibling.is_file() else None
        return local_ckpt, meta_path

    mp = cand.with_suffix(".json")
    return cand, (mp if mp.is_file() else None)


def is_alesha_v3_state_dict(tensors: Dict[str, torch.Tensor]) -> bool:
    """Detect `alesha-pro/Looped-Qwen3.8-Flash-Next` (`version: 3`) safetensor key layout."""
    return any(k.startswith("core_steps.") or k.startswith("coda.") for k in tensors)

# ---------------------------------------------------------------------------------------------
# Shape-driven topology inference. Both checkpoint layouts are supported:
#   * native v1 (`layers.{lid}.*`, `cross_pass_mixers.{lid}.*`, `[hc, hd]` norms, 0-centered norm weights)
#   * alesha v3 (`core_steps.{i}.*`, `coda.{j}.*`, flat `[hc*hd]` norms, 1.0-centered norm weights)
# Priority everywhere: explicit argument / `**overrides`  >  `.json` meta  >  tensor shapes  >  defaults.
# ---------------------------------------------------------------------------------------------

# Tensors whose leading dim (or numel) equals `stream_dim = hc_count * hidden_size`.
_STREAM_TENSOR_NAMES = (
    "workspace_entry.entry_b",  # [stream_dim, rank]
    "workspace_entry.norm_s.weight",  # [hc, hd] (v1) | [hc * hd] (v3)
    "workspace_entry.norm_a.weight",
    "workspace_entry.g_state_base",
    "workspace_entry.g_mix_base",
)
# LoRA `lora_a` sites whose `in_features` equals the model hidden size `D` (never `out_proj`: `[rank, H_v * d_v]`).
_HIDDEN_PROBE_SUFFIXES = (
    "linear_attn.in_proj_z.lora_a",
    "linear_attn.in_proj_qkv.lora_a",
    "linear_attn.in_proj_a.lora_a",
    "linear_attn.in_proj_b.lora_a",
    "self_attn.q_proj.lora_a",
    "self_attn.k_proj.lora_a",
    "self_attn.v_proj.lora_a",
    "mlp.shared_expert.gate_proj.lora_a",
    "mlp.shared_expert.up_proj.lora_a",
    "mlp.shared_expert.down_proj.lora_a",
    "mlp.gate.lora_proj.lora_a",
)

def _first_tensor(tensors: Dict[str, torch.Tensor], *, prefix: str = "", suffix: str = "", exclude: str = ""):
    for k, v in tensors.items():
        if k.startswith(prefix) and k.endswith(suffix) and (not exclude or exclude not in k):
            return k, v
    return None, None

def _infer_stream_geometry(
    tensors: Dict[str, torch.Tensor],
    *,
    default_hc_count: int = 4,
    default_hidden_size: int = 2560,
) -> Tuple[Optional[int], Optional[int]]:
    """Infer `(hc_count, hidden_size)` from checkpoint shapes (`None` = not inferable).

    `workspace_entry.norm_s.weight` is `[hc, hd]` in native v1 checkpoints (direct read-out). In v3 checkpoints it is
    flat `[hc * hd]`, so `hd` is recovered from any LoRA `lora_a` on a hidden-sized input (`in_proj_z`, `q_proj`,
    `mlp.gate`, ... all have `in_features == D`) and `hc = numel // hd`. Works for `D=2560/hc=4` (qwen4_exp)
    and `D=2048/hc=4` (qwen4_moe) alike.
    """
    stream_dim: Optional[int] = None
    for name in _STREAM_TENSOR_NAMES:
        t = tensors.get(name)
        if t is None or t.numel() == 0:
            continue
        stream_dim = int(t.shape[0]) if name.endswith("entry_b") else int(t.numel())
        break

    hd: Optional[int] = None
    for suf in _HIDDEN_PROBE_SUFFIXES:
        _, t = _first_tensor(tensors, suffix=suf)
        if t is not None and t.ndim == 2 and int(t.shape[1]) > 0:
            hd = int(t.shape[1])
            break

    nsw = tensors.get("workspace_entry.norm_s.weight")
    if nsw is not None and nsw.ndim == 2 and int(nsw.shape[0]) > 0 and int(nsw.shape[1]) > 0:
        return int(nsw.shape[0]), int(nsw.shape[1])
    if hd is not None and stream_dim is not None and stream_dim % hd == 0 and stream_dim // hd > 0:
        return stream_dim // hd, hd
    if hd is None and stream_dim is not None and default_hc_count > 0 and stream_dim % default_hc_count == 0:
        return int(default_hc_count), stream_dim // int(default_hc_count)
    return None, hd

def _canonical_layer_ids(tensors: Dict[str, torch.Tensor], prefix: str) -> List[int]:
    return sorted({int(k.split(".")[1]) for k in tensors if k.startswith(prefix) and len(k.split(".")) > 2})

def _infer_core_span_canonical(tensors: Dict[str, torch.Tensor]) -> Tuple[Optional[int], Optional[int], int]:
    """Infer `(core_start, core_end, coda_lora_layers)` from NATIVE v1 keys.

    Core LoRA sites carry `pass_delta` / `rem_delta` (per-pass conditioning) while Coda LoRA sites never do, so the
    core span is `[min, max + 1)` of all layers owning such tensors; Coda LoRA layers are the remaining `layers.*`
    ids (contiguous right after the core). Cross-pass mixers must lie inside the core and extend the span if needed.
    Returns `(None, None, 0)` when no per-pass LoRA tensor exists (nothing better than defaults is known).
    """
    layer_ids = _canonical_layer_ids(tensors, "layers.")
    mixer_ids = _canonical_layer_ids(tensors, "cross_pass_mixers.")
    core_ids = sorted(
        {
            int(k.split(".")[1])
            for k, v in tensors.items()
            if k.startswith("layers.") and (k.endswith(".pass_delta") or k.endswith(".rem_delta")) and v.numel() > 0
        }
    )
    if not core_ids:
        return None, None, 0
    cs, ce = min(core_ids), max(core_ids) + 1
    coda_ids = [lid for lid in layer_ids if lid >= ce]
    if mixer_ids:
        cs = min([cs] + mixer_ids)
        ce = max([ce] + [lid + 1 for lid in mixer_ids])
    return cs, ce, (len(coda_ids) if coda_ids else 0)

def _infer_v3_extents(tensors: Dict[str, torch.Tensor], core_start: int) -> Tuple[int, int, Tuple[int, ...]]:
    """`(#core_steps, coda_lora_layers, mixer_layer_ids)` from `core_steps.{i}.*` / `coda.{j}.*` keys (v3 layout)."""
    step_ids = [int(k.split(".")[1]) for k in tensors if k.startswith("core_steps.")]
    coda_ids = [int(k.split(".")[1]) for k in tensors if k.startswith("coda.")]
    n_core = (max(step_ids) + 1) if step_ids else 0
    n_coda = (max(coda_ids) + 1) if coda_ids else 0
    mixer_ids = tuple(
        sorted(
            {
                int(core_start) + int(k.split(".")[1])
                for k in tensors
                if k.startswith("core_steps.") and len(k.split(".")) > 3 and k.split(".")[2] == "mixer"
            }
        )
    )
    return n_core, n_coda, mixer_ids

def infer_loop_config_from_ckpt(
    meta: dict,
    tensors: Dict[str, torch.Tensor],
    *,
    default_hc_count: int = 4,
    default_hidden_size: int = 2560,
    default_core_start: Optional[int] = None,
    default_core_end: Optional[int] = None,
    **overrides,
) -> LoopNextConfig:
    """Construct `LoopNextConfig` from `.json` metadata or directly from safetensor shapes when `.json` is absent.

    Shape-driven inference (native v1 AND alesha v3 layouts, `qwen4_exp` and `qwen4_moe` alike):
      * `hidden_size` / `hc_count`: `workspace_entry.norm_s.weight` (`[hc, hd]` v1 | `[hc*hd]` v3 + LoRA `lora_a`
        `in_features == D` probe), see `_infer_stream_geometry`.
      * `core_start` / `core_end` (v1): layers owning `pass_delta`/`rem_delta` are Core, the remaining LoRA layers
        are Coda (`_infer_core_span_canonical`); (v3): `core_start + #core_steps`, `coda_lora_layers = #coda`.
      * `mixer_layers`: from `cross_pass_mixers.{lid}` / `core_steps.{i}.mixer.*` keys.
      * `entry_rank` / `mixer_rank` / `max_passes` / `lora_rank` / `coda_lora_rank` / router LoRA ranks: from shapes.
    Priority: `**overrides` > `.json` meta > shapes > (`default_*` / `LoopNextConfig`) defaults.
    """
    eff_meta = dict(meta or {})
    lc_sub = dict(eff_meta["loop_config"]) if isinstance(eff_meta.get("loop_config"), dict) else eff_meta
    hc0 = int(default_hc_count)
    hd0 = int(default_hidden_size)
    cs0 = int(default_core_start) if default_core_start is not None else 16
    ce0 = int(default_core_end) if default_core_end is not None else 32

    hc_g, hd_g = _infer_stream_geometry(tensors, default_hc_count=hc0, default_hidden_size=hd0)
    if hc_g is not None:
        lc_sub.setdefault("hc_count", hc_g)
    if hd_g is not None:
        lc_sub.setdefault("hidden_size", hd_g)

    is_v3 = is_alesha_v3_state_dict(tensors)
    if is_v3:
        eff_meta.setdefault("version", 3)
        lc_sub.setdefault("mode", "gated_workspace")
        cs = int(overrides.get("core_start", lc_sub.get("core_start", cs0)))
        n_core, n_coda, mixer_lids = _infer_v3_extents(tensors, cs)
        ce = int(overrides.get("core_end", lc_sub.get("core_end", cs + (n_core if n_core else ce0 - cs0))))
        lc_sub.setdefault("core_start", cs)
        lc_sub.setdefault("core_end", ce)
        lc_sub.setdefault("coda_lora_layers", n_coda)
        if mixer_lids:
            lc_sub.setdefault("mixer_layers", mixer_lids)
        if "workspace_entry.entry_a" in tensors:
            lc_sub.setdefault("entry_rank", int(tensors["workspace_entry.entry_a"].shape[0]))
        _, mix_a = _first_tensor(tensors, prefix="core_steps.", suffix=".mixer.mix_a")
        if mix_a is not None:
            lc_sub.setdefault("mixer_rank", int(mix_a.shape[0]))
        if "workspace_entry.g_state_pass" in tensors and tensors["workspace_entry.g_state_pass"].numel() > 0:
            lc_sub.setdefault("max_passes", int(tensors["workspace_entry.g_state_pass"].shape[0]) + 1)
        core_lora_a = _first_tensor(tensors, prefix="core_steps.", suffix=".lora_a", exclude=".mlp.gate.")[1]
        if core_lora_a is not None:
            lc_sub.setdefault("lora_rank", int(core_lora_a.shape[0]))
        coda_lora_a = _first_tensor(tensors, prefix="coda.", suffix=".lora_a", exclude=".mlp.gate.")[1]
        lc_sub.setdefault("coda_lora_rank", int(coda_lora_a.shape[0]) if coda_lora_a is not None else 0)
        core_gate_a = _first_tensor(tensors, prefix="core_steps.", suffix=".mlp.gate.lora_a")[1]
        coda_gate_a = _first_tensor(tensors, prefix="coda.", suffix=".mlp.gate.lora_a")[1]
        if core_gate_a is not None:
            lc_sub.setdefault("router_lora_rank", int(core_gate_a.shape[0]))
            lc_sub.setdefault("lora_moe_router", True)
        if coda_gate_a is not None:
            lc_sub.setdefault("coda_router_lora_rank", int(coda_gate_a.shape[0]))
        elif core_gate_a is not None:
            lc_sub.setdefault("coda_router_lora_rank", 0)
    else:
        cs_g, ce_g, n_coda = _infer_core_span_canonical(tensors)
        if cs_g is not None:
            lc_sub.setdefault("core_start", int(overrides.get("core_start", cs_g)))
        if ce_g is not None:
            lc_sub.setdefault("core_end", int(overrides.get("core_end", ce_g)))
        if n_coda:
            lc_sub.setdefault("coda_lora_layers", n_coda)
        mixer_lids = tuple(_canonical_layer_ids(tensors, "cross_pass_mixers."))
        if mixer_lids:
            lc_sub.setdefault("mixer_layers", mixer_lids)
        if "workspace_entry.entry_a" in tensors:
            lc_sub.setdefault("entry_rank", int(tensors["workspace_entry.entry_a"].shape[0]))
        _, mix_a = _first_tensor(tensors, prefix="cross_pass_mixers.", suffix=".mix_a")
        if mix_a is not None:
            lc_sub.setdefault("mixer_rank", int(mix_a.shape[0]))
        if "workspace_entry.g_state_pass" in tensors and tensors["workspace_entry.g_state_pass"].numel() > 0:
            lc_sub.setdefault("max_passes", int(tensors["workspace_entry.g_state_pass"].shape[0]) + 1)

        cs = int(overrides.get("core_start", lc_sub.get("core_start", cs0)))
        ce = int(overrides.get("core_end", lc_sub.get("core_end", ce_g if ce_g is not None else ce0)))

        def _is_core_key(k: str) -> bool:
            if not k.startswith("layers."):
                return False
            lid = int(k.split(".")[1])
            return cs <= lid < ce

        core_lora_a = next(
            (v for k, v in tensors.items() if _is_core_key(k) and k.endswith(".lora_a") and ".mlp.gate." not in k), None
        )
        if core_lora_a is not None:
            lc_sub.setdefault("lora_rank", int(core_lora_a.shape[0]))
        coda_lora_a = next(
            (
                v
                for k, v in tensors.items()
                if k.startswith("layers.") and not _is_core_key(k) and k.endswith(".lora_a") and ".mlp.gate." not in k
            ),
            None,
        )
        lc_sub.setdefault("coda_lora_rank", int(coda_lora_a.shape[0]) if coda_lora_a is not None else 0)
        core_gate_a = next((v for k, v in tensors.items() if _is_core_key(k) and k.endswith(".mlp.gate.lora_proj.lora_a")), None)
        coda_gate_a = next(
            (v for k, v in tensors.items() if k.startswith("layers.") and not _is_core_key(k) and k.endswith(".mlp.gate.lora_proj.lora_a")),
            None,
        )
        if core_gate_a is not None:
            lc_sub.setdefault("gate_lora_rank", int(core_gate_a.shape[0]))
        if coda_gate_a is not None:
            lc_sub.setdefault("coda_gate_lora_rank", int(coda_gate_a.shape[0]))
        elif core_gate_a is not None:
            lc_sub.setdefault("coda_gate_lora_rank", 0)

    lc_sub.setdefault("hc_count", hc0)
    lc_sub.setdefault("hidden_size", hd0)
    lc_sub.setdefault("core_start", cs0)
    lc_sub.setdefault("core_end", ce0)
    if isinstance(eff_meta.get("loop_config"), dict):
        eff_meta["loop_config"] = lc_sub
    return LoopNextConfig.from_dict(eff_meta, **overrides)

def convert_alesha_v3_state_dict(
    raw_tensors: Dict[str, torch.Tensor],
    *,
    core_start: Optional[int] = None,
    core_end: Optional[int] = None,
    hc_count: Optional[int] = None,
    hidden_size: Optional[int] = None,
    router_proj_subkey: str = "mlp.gate.lora_proj",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Convert `alesha-pro` `version: 3` safetensor keys & 1.0-centered RMSNorm weights into canonical
    `LoopedQwen4Exp` state_dict keys, returning `(canonical_tensors, dflash_bridge_tensors)`.

    `hc_count` / `hidden_size` default to shape inference (`_infer_stream_geometry`), `core_end` defaults to
    `core_start + #core_steps`; `core_start` itself is not recoverable from the relative `core_steps.{i}` keys and
    defaults to `16` (qwen4_exp; pass `12` for `Qwen4-35B-A3B`).
    """
    hc_g, hd_g = _infer_stream_geometry(
        raw_tensors, default_hc_count=4 if hc_count is None else int(hc_count), default_hidden_size=2560 if hidden_size is None else int(hidden_size)
    )
    hc = int(hc_count if hc_count is not None else (hc_g if hc_g is not None else 4))
    hd = int(hidden_size if hidden_size is not None else (hd_g if hd_g is not None else 2560))
    cs = int(core_start) if core_start is not None else 16
    if core_end is not None:
        ce = int(core_end)
    else:
        n_core, _, _ = _infer_v3_extents(raw_tensors, cs)
        ce = cs + (n_core if n_core else 32 - 16)

    out: Dict[str, torch.Tensor] = {}
    bridges: Dict[str, torch.Tensor] = {}

    for k, t in raw_tensors.items():
        if k.startswith("dflash_bridges."):
            bridges[k] = t.detach().cpu().contiguous()
            continue

        if k in ("workspace_entry.entry_a", "workspace_entry.entry_b"):
            out[k] = t.float().contiguous()
            continue

        if k in ("workspace_entry.norm_a.weight", "workspace_entry.norm_s.weight"):
            out[k] = (t.float().reshape(hc, hd) - 1.0).contiguous()
            continue

        if k in ("workspace_entry.g_state_base", "workspace_entry.g_mix_base"):
            out[k] = t.float().reshape(hc, hd).contiguous()
            continue

        if k in (
            "workspace_entry.g_state_pass",
            "workspace_entry.g_state_rem",
            "workspace_entry.g_mix_pass",
            "workspace_entry.g_mix_rem",
        ):
            out[k] = t.float().reshape(-1, hc, hd).contiguous()
            continue

        if k.startswith("core_steps."):
            parts = k.split(".")
            step_idx = int(parts[1])
            lid = cs + step_idx
            kind = parts[2]
            rest = ".".join(parts[3:])
            if kind == "mixer":
                pfx = f"cross_pass_mixers.{lid}."
                if rest == "norm.weight":
                    out[pfx + rest] = (t.float().reshape(hc, hd) - 1.0).contiguous()
                elif rest in ("mix_a", "mix_b"):
                    out[pfx + rest] = t.float().contiguous()
                elif rest in ("gamma", "delta_kappa"):
                    out[pfx + rest] = t.float().reshape(hc, hd).contiguous()
                elif rest in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                    out[pfx + rest] = t.float().reshape(-1, hc, hd).contiguous()
                else:
                    out[pfx + rest] = t
            elif kind == "layer":
                if rest.startswith("mlp.gate."):
                    leaf = rest[len("mlp.gate.") :]
                    out[f"layers.{lid}.{router_proj_subkey}.{leaf}"] = t.float().contiguous()
                else:
                    out[f"layers.{lid}.{rest}"] = t.float().contiguous()
            else:
                out[k] = t
            continue

        if k.startswith("coda."):
            parts = k.split(".")
            coda_idx = int(parts[1])
            lid = ce + coda_idx
            rest = ".".join(parts[2:])
            if rest.startswith("mlp.gate."):
                leaf = rest[len("mlp.gate.") :]
                out[f"layers.{lid}.{router_proj_subkey}.{leaf}"] = t.float().contiguous()
            else:
                out[f"layers.{lid}.{rest}"] = t.float().contiguous()
            continue

        out[k] = t

    return out, bridges

def export_alesha_v3_state_dict(
    canonical_tensors: Dict[str, torch.Tensor],
    *,
    core_start: Optional[int] = None,
    core_end: Optional[int] = None,
    router_proj_subkey: str = "mlp.gate.lora_proj",
    dflash_bridges: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """Inverse of `convert_alesha_v3_state_dict`: convert canonical `looped-qwen4-exp-v1` keys & 0-centered
    RMSNorm weights back into `alesha-pro/Looped-Qwen3.8-Flash-Next` (`version: 3`) safetensor key layout.

    `core_start` / `core_end` default to shape inference from the canonical keys (`_infer_core_span_canonical`),
    falling back to `16..32`.
    """
    cs_g, ce_g, _ = _infer_core_span_canonical(canonical_tensors)
    cs = int(core_start) if core_start is not None else (cs_g if cs_g is not None else 16)
    ce = int(core_end) if core_end is not None else (ce_g if ce_g is not None else 32)

    out: Dict[str, torch.Tensor] = {}

    for k, t in canonical_tensors.items():
        tf = t.detach().cpu().float().contiguous()
        if k in ("workspace_entry.entry_a", "workspace_entry.entry_b"):
            out[k] = tf
            continue

        if k in ("workspace_entry.norm_a.weight", "workspace_entry.norm_s.weight"):
            out[k] = (tf.reshape(-1) + 1.0).contiguous()
            continue

        if k in ("workspace_entry.g_state_base", "workspace_entry.g_mix_base"):
            out[k] = tf.reshape(-1).contiguous()
            continue

        if k in (
            "workspace_entry.g_state_pass",
            "workspace_entry.g_state_rem",
            "workspace_entry.g_mix_pass",
            "workspace_entry.g_mix_rem",
        ):
            out[k] = tf.reshape(tf.shape[0], -1).contiguous()
            continue

        if k.startswith("cross_pass_mixers."):
            parts = k.split(".")
            lid = int(parts[1])
            step_idx = lid - cs
            rest = ".".join(parts[2:])
            pfx = f"core_steps.{step_idx}.mixer."
            if rest == "norm.weight":
                out[pfx + rest] = (tf.reshape(-1) + 1.0).contiguous()
            elif rest in ("gamma", "delta_kappa"):
                out[pfx + rest] = tf.reshape(-1).contiguous()
            elif rest in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                out[pfx + rest] = tf.reshape(tf.shape[0], -1).contiguous()
            else:
                out[pfx + rest] = tf
            continue

        if k.startswith("layers."):
            parts = k.split(".")
            lid = int(parts[1])
            rest = ".".join(parts[2:])
            if rest.startswith(f"{router_proj_subkey}."):
                leaf = rest[len(f"{router_proj_subkey}.") :]
                rest_v3 = f"mlp.gate.{leaf}"
            else:
                rest_v3 = rest
            if cs <= lid < ce:
                out[f"core_steps.{lid - cs}.layer.{rest_v3}"] = tf
            else:
                out[f"coda.{lid - ce}.{rest_v3}"] = tf
            continue

        out[k] = tf

    if dflash_bridges:
        for bk, bt in dflash_bridges.items():
            out[bk] = bt.detach().cpu().contiguous()

    return out
