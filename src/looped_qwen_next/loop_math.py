"""4-stream hyper-connection recurrent loop primitives for Qwen3.8-Flash-Next (qwen4_exp).

Synthesizes:
  1. 4-stream hyper-connection WorkspaceEntry & anchor-only ablation from `mlx-stq-trainer/src/exl3_mlx/loop.py`
  2. Horizon `(p_idx, rem_idx)` conditioning, slot clamping, and rank-modulated LoRA from `loopedqwen/looped_qwen38.py`
  3. Adversarial H200 & mechanistic fixes:
     - Per-stream grouped RMSNorm (`group_size=hidden_size`), matching `Qwen4ExpTextRMSNorm`
     - Macro-block-boundary `GroupedCrossPassMixer`s (`L19, 23, 27, 31` by default, 4x lower state HBM)
     - Supervised token compaction + `1,024`-token chunked `lm_head` (`V=248,320`) custom autograd (`55 GiB -> 1.5 GiB`)
     - Token-level Bernoulli stop-hazard matching `KL(Bern(p_stop^{s_0}) || Bern(p_stop^{student}))` against free `s_0`
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

RMS_EPS = 1e-6

#: `Qwen/Qwen3.8-Flash-Next-FP8` (`model_type="qwen4_exp"`, 48L, D=2560, FP8): the historical dataclass defaults.
QWEN38_FLASH_NEXT_PRESET: Dict[str, object] = dict(
    core_start=16, core_end=32, hc_count=4, hidden_size=2560, mixer_layers=(19, 23, 27, 31)
)

#: `OpenUncensored/Qwen4-35B-A3B-Uncensored` (`model_type="qwen4_moe"`, 40L, D=2048, `hc_count=4`, 256 experts
#: top-8, BF16, PLE at L1 with 128 shards). Core = layers `[12, 28)`, mixers on the macro-block boundaries
#: `L15/19/23/27`, `D=2048`-scaled LoRA, RMS-matched entry/mixer deltas, Loop-CD against the first pass.
QWEN4_35B_A3B_PRESET: Dict[str, object] = dict(
    core_start=12,
    core_end=28,
    num_passes=2,
    max_passes=8,
    max_trained_passes=4,
    hc_count=4,
    hidden_size=2048,
    entry_rank=128,
    mixer_rank=128,
    mixer_layers=(15, 19, 23, 27),
    lora_rank=16,
    lora_alpha=32.0,
    coda_lora_rank=16,
    coda_lora_layers=4,
    gate_lora_rank=8,
    coda_gate_lora_rank=0,
    delta_rms_match=True,
    anchor_dropout=0.25,
    loop_cd_ref="first",
    loop_cd_rms_mode="per_stream",
)


def clamp_pass_slot(idx: int, n_slots: int, max_trained_idx: Optional[int] = None) -> int:
    """Clamp `(p_idx, rem_idx)` to trained slot bounds so `T > T_train` extrapolates safely."""
    if n_slots <= 0:
        return 0
    cap = n_slots - 1
    if max_trained_idx is not None:
        cap = min(cap, int(max_trained_idx))
    return max(0, min(int(idx), cap))


def rms_match(src: torch.Tensor, ref: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    """Match RMS of `src` to `ref` along the last axis in FP32."""
    src_rms = torch.sqrt(torch.mean(src * src, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(ref * ref, dim=-1, keepdim=True) + eps)
    return src * (ref_rms / src_rms)


@dataclass
class LoopNextConfig:
    core_start: int = 16
    core_end: int = 32
    num_passes: int = 3
    max_passes: int = 8
    max_trained_passes: int = 4
    hc_count: int = 4
    hidden_size: int = 2560
    entry_rank: int = 128
    mixer_rank: int = 128
    mixer_layers: Tuple[int, ...] = (19, 23, 27, 31)
    lora_rank: int = 16
    lora_alpha: float = 32.0
    coda_lora_rank: int = 16
    coda_lora_layers: int = 16
    gate_lora_rank: int = 0  # Optional LoRA rank on Core BF16 mlp.gate router
    coda_gate_lora_rank: int = 0  # Optional LoRA rank on Coda BF16 mlp.gate router (used in v3 checkpoints)
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    grad_checkpoint: bool = True
    s_hat_mode: str = "rms_match"  # "rms_match" (ours) | "mul_ref_rms" (alesha-pro v3)
    mixer_source: str = "layer_tap"  # "layer_tap" (pre-layer tap) | "core_exit" (pass exit m_{p-1}, alesha-pro v3)
    loop_cd_omega: float = 0.15
    loop_cd_ref: str = "first"  # "first" (s_0) | "prev" (s_{T-2})
    loop_cd_rms_match: bool = True
    loop_cd_rms_mode: str = "per_stream"  # "per_stream" ([..., 4, D]) | "global" ([..., 4*D], alesha-pro v3)
    delta_rms_match: bool = False
    anchor_dropout: float = 0.0

    def __post_init__(self) -> None:
        self.mixer_layers = tuple(int(x) for x in self.mixer_layers)
        if self.core_start <= 0 or self.core_start > self.core_end:
            raise ValueError(f"Require 0 < core_start <= core_end, got {self.core_start}..{self.core_end}")
        if self.num_passes < 1:
            raise ValueError("num_passes must be >= 1")
        if self.max_passes < 2:
            raise ValueError("max_passes must be >= 2")
        if self.loop_cd_ref not in ("prev", "first"):
            raise ValueError(f"loop_cd_ref must be 'prev' or 'first', got {self.loop_cd_ref!r}")
        if self.s_hat_mode not in ("rms_match", "mul_ref_rms"):
            raise ValueError(f"s_hat_mode must be 'rms_match' or 'mul_ref_rms', got {self.s_hat_mode!r}")
        if self.mixer_source not in ("layer_tap", "core_exit"):
            raise ValueError(f"mixer_source must be 'layer_tap' or 'core_exit', got {self.mixer_source!r}")
        if self.loop_cd_rms_mode not in ("per_stream", "global"):
            raise ValueError(f"loop_cd_rms_mode must be 'per_stream' or 'global', got {self.loop_cd_rms_mode!r}")
        for lid in self.mixer_layers:
            if not (self.core_start <= lid < self.core_end):
                raise ValueError(f"mixer layer {lid} outside core [{self.core_start}, {self.core_end})")

    @property
    def max_extra_passes(self) -> int:
        return self.max_passes - 1

    @property
    def max_trained_slot(self) -> int:
        return max(0, self.max_trained_passes - 2)

    @property
    def stream_dim(self) -> int:
        return self.hc_count * self.hidden_size

    def pass_indices(self, pass_idx: int, total_passes: int) -> Tuple[int, int]:
        """Return clamped `(p_eff, rem_eff)` for 1-based extra pass `p in 1..T-1`."""
        if pass_idx < 1 or pass_idx >= total_passes:
            raise ValueError(f"pass_idx={pass_idx} invalid for total_passes={total_passes}")
        p_raw = pass_idx - 1
        r_raw = total_passes - 1 - pass_idx
        return (
            clamp_pass_slot(p_raw, self.max_extra_passes, self.max_trained_slot),
            clamp_pass_slot(r_raw, self.max_extra_passes, self.max_trained_slot),
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mixer_layers"] = list(self.mixer_layers)
        return d

    @classmethod
    def for_qwen4_35b_a3b(cls, **overrides) -> "LoopNextConfig":
        """Preset for `OpenUncensored/Qwen4-35B-A3B-Uncensored` (`qwen4_moe`, 40L, D=2048, BF16): Core `[12, 28)`,
        `num_passes=2` (`max_passes=8`, `max_trained_passes=4`), mixers at `L15/19/23/27`, `lora_rank=16`
        (`alpha=32`), Coda LoRA on `4` layers (`rank=16`), router-gate LoRA `rank=8` (Core only), RMS-matched
        deltas (`delta_rms_match=True`), `anchor_dropout=0.25`, Loop-CD against the first pass (`per_stream` RMS).
        Any field can be overridden, e.g. `for_qwen4_35b_a3b(num_passes=3, grad_checkpoint=False)`.
        """
        return cls(**{**QWEN4_35B_A3B_PRESET, **overrides})

    @classmethod
    def for_qwen3_8_flash_next(cls, **overrides) -> "LoopNextConfig":
        """Preset for `Qwen/Qwen3.8-Flash-Next-FP8` (`qwen4_exp`, 48L, D=2560): Core `[16, 32)`, mixers at
        `L19/23/27/31` (identical to the dataclass defaults)."""
        return cls(**{**QWEN38_FLASH_NEXT_PRESET, **overrides})

    @classmethod
    def from_dict(cls, raw: dict, **overrides) -> "LoopNextConfig":
        has_nested = isinstance(raw, dict) and "loop_config" in raw
        d = dict(raw["loop_config"] if has_nested else (raw or {}))
        top_ver = raw.get("version") if isinstance(raw, dict) else None
        is_v3_schema = bool(
            top_ver == 3
            or d.get("version") == 3
            or "lora_moe_router" in d
            or "router_lora_rank" in d
            or (d.get("mode") == "gated_workspace" and "mixer_layers" not in d)
        )
        if is_v3_schema:
            cs = int(d.get("core_start", 16))
            ce = int(d.get("core_end", 32))
            d.setdefault("mixer_layers", tuple(range(cs, ce)))
            d.setdefault("mixer_source", "core_exit")
            d.setdefault("s_hat_mode", "mul_ref_rms")
            d.setdefault("loop_cd_rms_mode", "global")
            d.setdefault("loop_cd_ref", str(d.get("loop_cd_ref", "prev")))
            d.setdefault("loop_cd_omega", float(d.get("loop_cd_omega", 0.0)))
            d.setdefault("coda_lora_layers", int(d.get("coda_lora_layers", 8)))
            d.setdefault("coda_lora_rank", int(d.get("coda_lora_rank", d.get("lora_rank", 16))))
            d.setdefault("entry_rank", int(d.get("entry_rank", d.get("mixer_rank", 128))))
            if d.get("lora_moe_router") or d.get("router_lora_rank", 0):
                r_gate = int(d.get("router_lora_rank") or d.get("lora_rank", 16))
                d.setdefault("gate_lora_rank", r_gate)
                d.setdefault("coda_gate_lora_rank", int(d.get("coda_router_lora_rank", r_gate)))
            if "max_trained_passes" not in d:
                raw_tmax = raw.get("T_max", d.get("T_max", d.get("t_max")))
                d["max_trained_passes"] = (
                    int(raw_tmax) if raw_tmax is not None else (int(d.get("max_passes", 8)) + 1)
                )
        d.update(overrides)
        if "mixer_layers" in d:
            d["mixer_layers"] = tuple(d["mixer_layers"])
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


class GroupedRMSNorm(nn.Module):
    """Per-stream RMSNorm in FP32 with `(1 + weight)` parameterization matching `qwen4_exp`."""

    def __init__(self, hc_count: int, hidden_size: int, eps: float = RMS_EPS) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))

    def forward(self, x4: torch.Tensor) -> torch.Tensor:
        xf = x4.float()
        inv_rms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps)
        return xf * inv_rms * (1.0 + self.weight)


class FourStreamWorkspaceEntry(nn.Module):
    """4-stream horizon-conditioned recurrent entry gate at `core_start`.

    Input/output shape: `[..., hc_count * hidden_size]` (`[B, S, 10240]`).
    At init (`g_state_* = 0`, `g_mix_* = 0`), `eval()` short-circuits to `anchor` bit-for-bit,
    and `train()` returns `anchor` numerically while keeping `dL/dg_state != 0` and `dL/dg_mix != 0` on step 0.
    """

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        rank: int = 128,
        max_extra_passes: int = 7,
        per_pass_conditioning: bool = True,
        s_hat_mode: str = "rms_match",
        delta_rms_match: bool = False,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), self.stream_dim)
        self.rank = eff_rank
        self.max_extra_passes = int(max_extra_passes)
        self.per_pass = bool(per_pass_conditioning and self.max_extra_passes > 0)
        if s_hat_mode not in ("rms_match", "mul_ref_rms"):
            raise ValueError(f"Unsupported s_hat_mode={s_hat_mode!r}")
        self.s_hat_mode = str(s_hat_mode)
        self.delta_rms_match = bool(delta_rms_match)

        self.norm_s = GroupedRMSNorm(self.hc_count, self.hidden_size)
        self.norm_a = GroupedRMSNorm(self.hc_count, self.hidden_size)

        in_cat = 2 * self.stream_dim
        b_scale = (1.0 / math.sqrt(eff_rank)) if self.delta_rms_match else 1e-3
        self.entry_a = nn.Parameter(torch.randn(eff_rank, in_cat, dtype=torch.float32) / math.sqrt(in_cat))
        self.entry_b = nn.Parameter(torch.randn(self.stream_dim, eff_rank, dtype=torch.float32) * b_scale)

        self.g_state_base = nn.Parameter(torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.g_mix_base = nn.Parameter(torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        if self.per_pass:
            self.g_state_pass = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )
            self.g_state_rem = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )
            self.g_mix_pass = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )
            self.g_mix_rem = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )

        self._eval_zero_cache: Dict[Tuple[Optional[int], Optional[int]], bool] = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self._eval_zero_cache.clear()
        return self

    def effective_gates(
        self, p_eff: Optional[int], r_eff: Optional[int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gs = self.g_state_base
        gm = self.g_mix_base
        if self.per_pass and p_eff is not None and r_eff is not None:
            gs = gs + self.g_state_pass[int(p_eff)] + self.g_state_rem[int(r_eff)]
            gm = gm + self.g_mix_pass[int(p_eff)] + self.g_mix_rem[int(r_eff)]
        return gs, gm

    def is_exact_zero(self, p_eff: Optional[int], r_eff: Optional[int]) -> bool:
        key = (int(p_eff) if p_eff is not None else None, int(r_eff) if r_eff is not None else None)
        if not self.training and key in self._eval_zero_cache:
            return self._eval_zero_cache[key]
        with torch.no_grad():
            gs, gm = self.effective_gates(p_eff, r_eff)
            res = not (bool(torch.any(gs != 0).item()) or bool(torch.any(gm != 0).item()))
        if not self.training:
            self._eval_zero_cache[key] = res
        return res

    def forward(
        self,
        anchor: torch.Tensor,
        s_prev: torch.Tensor,
        p_eff: Optional[int] = None,
        r_eff: Optional[int] = None,
        *,
        zero_gates: bool = False,
        anchor_only: bool = False,
        force_carry: bool = False,
    ) -> torch.Tensor:
        if zero_gates or (
            not self.training and not anchor_only and not force_carry and self.is_exact_zero(p_eff, r_eff)
        ):
            return anchor

        orig_dtype = anchor.dtype
        prefix_shape = anchor.shape[:-1]
        af = anchor.reshape(*prefix_shape, self.hc_count, self.hidden_size).float()
        ref_af = af.detach() if self.delta_rms_match else af
        na = self.norm_a(af)

        gs, gm = self.effective_gates(p_eff, r_eff)
        if anchor_only:
            # Isolate static extra-depth compute from recurrent state carry: discard s_prev completely.
            if self.delta_rms_match:
                # rms_match() is scale-invariant in delta: zeroing ns cannot shrink the injection, it only re-aims it
                # at full |tanh(g_mix)| * RMS(anchor). A state-free v4 pass therefore starts from the bare anchor.
                return anchor
            zeros_ns = torch.zeros_like(na)
            cat_flat = torch.cat([zeros_ns.flatten(-2), na.flatten(-2)], dim=-1)
            delta = F.linear(F.linear(cat_flat, self.entry_a), self.entry_b).reshape_as(af)
            out = af + gm * delta
            return out.flatten(-2).to(orig_dtype)

        sf = s_prev.reshape(*prefix_shape, self.hc_count, self.hidden_size).float()
        ns = self.norm_s(sf)
        if self.s_hat_mode == "mul_ref_rms":
            s_hat = ns * torch.sqrt(torch.mean(ref_af * ref_af, dim=-1, keepdim=True) + self.norm_s.eps)
        else:
            s_hat = rms_match(ns, ref_af, eps=self.norm_s.eps)
        cat_flat = torch.cat([ns.flatten(-2), na.flatten(-2)], dim=-1)
        delta = F.linear(F.linear(cat_flat, self.entry_a), self.entry_b).reshape_as(af)
        gs_eff = torch.ones_like(gs) if force_carry else torch.tanh(gs)
        if self.delta_rms_match:
            delta_scaled = rms_match(delta, ref_af, eps=self.norm_s.eps)
            out = af + gs_eff * (s_hat - af) + torch.tanh(gm) * delta_scaled
        else:
            out = af + gs_eff * (s_hat - af) + gm * delta
        return out.flatten(-2).to(orig_dtype)


class GroupedCrossPassMixer(nn.Module):
    """Grouped 4-stream cross-pass residual bridge (`m_{p-1} -> x^{(p)}`) at macro-block boundaries."""

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        rank: int = 128,
        max_extra_passes: int = 7,
        per_pass_conditioning: bool = True,
        delta_rms_match: bool = False,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), self.stream_dim)
        self.rank = eff_rank
        self.max_extra_passes = int(max_extra_passes)
        self.per_pass = bool(per_pass_conditioning and self.max_extra_passes > 0)
        self.delta_rms_match = bool(delta_rms_match)

        self.norm = GroupedRMSNorm(self.hc_count, self.hidden_size)
        b_scale = (1.0 / math.sqrt(eff_rank)) if self.delta_rms_match else 1e-3
        self.mix_a = nn.Parameter(
            torch.randn(eff_rank, self.stream_dim, dtype=torch.float32) / math.sqrt(self.stream_dim)
        )
        self.mix_b = nn.Parameter(torch.randn(self.stream_dim, eff_rank, dtype=torch.float32) * b_scale)

        self.gamma = nn.Parameter(torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.delta_kappa = nn.Parameter(torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        if self.per_pass:
            self.gamma_pass = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )
            self.gamma_rem = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )
            self.dkappa_pass = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )
            self.dkappa_rem = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )

        self._eval_zero_cache: Dict[Tuple[Optional[int], Optional[int]], bool] = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self._eval_zero_cache.clear()
        return self

    def effective_gates(
        self, p_eff: Optional[int], r_eff: Optional[int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g = self.gamma
        dk = self.delta_kappa
        if self.per_pass and p_eff is not None and r_eff is not None:
            g = g + self.gamma_pass[int(p_eff)] + self.gamma_rem[int(r_eff)]
            dk = dk + self.dkappa_pass[int(p_eff)] + self.dkappa_rem[int(r_eff)]
        return g, dk

    def is_exact_zero(self, p_eff: Optional[int], r_eff: Optional[int]) -> bool:
        key = (int(p_eff) if p_eff is not None else None, int(r_eff) if r_eff is not None else None)
        if not self.training and key in self._eval_zero_cache:
            return self._eval_zero_cache[key]
        with torch.no_grad():
            g, dk = self.effective_gates(p_eff, r_eff)
            res = not (bool(torch.any(g != 0).item()) or bool(torch.any(dk != 0).item()))
        if not self.training:
            self._eval_zero_cache[key] = res
        return res

    def forward(
        self,
        x: torch.Tensor,
        m_prev: torch.Tensor,
        p_eff: Optional[int] = None,
        r_eff: Optional[int] = None,
        *,
        zero_gates: bool = False,
        anchor_only: bool = False,
    ) -> torch.Tensor:
        if zero_gates or anchor_only or (not self.training and self.is_exact_zero(p_eff, r_eff)):
            return x
        orig_dtype = x.dtype
        prefix_shape = x.shape[:-1]
        m4 = m_prev.reshape(*prefix_shape, self.hc_count, self.hidden_size)
        u_flat = self.norm(m4).flatten(-2)
        delta4 = F.linear(F.linear(u_flat, self.mix_a), self.mix_b).reshape_as(m4)
        x4 = x.reshape(*prefix_shape, self.hc_count, self.hidden_size).float()
        g, dk = self.effective_gates(p_eff, r_eff)
        if self.delta_rms_match:
            delta_scaled = rms_match(delta4, x4.detach(), eps=self.norm.eps)
            out4 = x4 + torch.tanh(dk) * x4 + torch.tanh(g) * delta_scaled
        else:
            out4 = x4 + dk * x4 + g * delta4
        return out4.flatten(-2).to(orig_dtype)


class HorizonLoRALinear(nn.Module):
    """Frozen BF16 `nn.Linear` + horizon-modulated low-rank adapter (`B=0` init).

    In `Qwen/Qwen3.8-Flash-Next-FP8`, 100% of stem/attention/GDN/shared-expert/router
    linear targets are native BF16 (`modules_to_not_convert`), so folding `A, B` into
    BF16 weights for inference or `vLLM` is exact with zero quantization error.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float = 32.0,
        max_extra_passes: int = 0,
        per_pass_conditioning: bool = True,
        fp32_eval: bool = False,
    ) -> None:
        super().__init__()
        self.base = base
        in_features = int(base.in_features)
        out_features = int(base.out_features)
        eff_rank = min(int(rank), in_features, out_features) if rank > 0 else 0
        self.in_features = in_features
        self.out_features = out_features
        self.rank = eff_rank
        self.scale = (alpha / float(eff_rank)) if (eff_rank > 0 and alpha > 0.0) else (1.0 if eff_rank > 0 else 0.0)
        self.fp32_eval = bool(fp32_eval)
        dev = base.weight.device

        self.lora_a = nn.Parameter(
            torch.randn(eff_rank, in_features, dtype=torch.float32, device=dev) / math.sqrt(in_features)
        )
        self.lora_b = nn.Parameter(torch.zeros(out_features, eff_rank, dtype=torch.float32, device=dev))

        self.has_pass_gates = bool(per_pass_conditioning and max_extra_passes > 0 and eff_rank > 0)
        if self.has_pass_gates:
            self.pass_delta = nn.Parameter(torch.zeros(max_extra_passes, eff_rank, dtype=torch.float32, device=dev))
            self.rem_delta = nn.Parameter(torch.zeros(max_extra_passes, eff_rank, dtype=torch.float32, device=dev))

        self._active: bool = False
        self._p_eff: Optional[int] = None
        self._r_eff: Optional[int] = None
        self._eval_b_is_zero: Optional[bool] = True

    def train(self, mode: bool = True):
        super().train(mode)
        self._eval_b_is_zero = None
        return self

    def set_context(
        self, active: bool, p_eff: Optional[int] = None, r_eff: Optional[int] = None
    ) -> None:
        self._active = bool(active)
        self._p_eff = int(p_eff) if p_eff is not None else None
        self._r_eff = int(r_eff) if r_eff is not None else None

    @torch.no_grad()
    def folded_ab(
        self, p_eff: Optional[int] = None, r_eff: Optional[int] = None, dtype: torch.dtype = torch.bfloat16
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(A [r, in], B_eff [out, r])` pre-folded with `scale * (1 + pass_delta + rem_delta)`."""
        gate = torch.ones(self.rank, dtype=torch.float32, device=self.lora_a.device)
        if self.has_pass_gates and p_eff is not None and r_eff is not None:
            gate = gate + self.pass_delta[int(p_eff)] + self.rem_delta[int(r_eff)]
        b_eff = self.lora_b * (gate.unsqueeze(0) * self.scale)
        return self.lora_a.to(dtype), b_eff.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self._active or self.rank <= 0:
            return y
        if not self.training:
            if self._eval_b_is_zero is None:
                self._eval_b_is_zero = not bool(torch.any(self.lora_b != 0).item())
            if self._eval_b_is_zero:
                return y

        if self.training or self.fp32_eval:
            h = F.linear(x.float(), self.lora_a)
            if self.has_pass_gates and self._p_eff is not None and self._r_eff is not None:
                gate = 1.0 + self.pass_delta[self._p_eff] + self.rem_delta[self._r_eff]
                h = h * gate
            delta = F.linear(h, self.lora_b)
            if self.scale != 1.0:
                delta = delta * self.scale
            return y + delta.to(y.dtype)

        dt = x.dtype
        h = F.linear(x, self.lora_a.to(dt))
        if self.has_pass_gates and self._p_eff is not None and self._r_eff is not None:
            gate = (1.0 + self.pass_delta[self._p_eff] + self.rem_delta[self._r_eff]).to(dt)
            h = h * gate
        b_scaled = (self.lora_b * self.scale).to(dt)
        return y + F.linear(h, b_scaled)


def apply_loop_cd_hidden(
    final_stream: torch.Tensor,
    ref_stream: torch.Tensor,
    omega: float,
    *,
    hc_count: int = 4,
    rms_match_streams: bool = True,
    rms_mode: str = "per_stream",
) -> torch.Tensor:
    """LoopCD-Hidden extrapolation right before Coda `L32` (`per_stream` or `global` RMS match)."""
    if float(omega) == 0.0:
        return final_stream
    orig_dtype = final_stream.dtype
    if rms_mode == "global":
        mf_flat = final_stream.float()
        rf_flat = ref_stream.float()
        extrap_flat = mf_flat + float(omega) * (mf_flat - rf_flat)
        if rms_match_streams:
            extrap_flat = rms_match(extrap_flat, mf_flat)
        return extrap_flat.to(orig_dtype)
    hidden = final_stream.shape[-1] // hc_count
    mf = final_stream.reshape(*final_stream.shape[:-1], hc_count, hidden).float()
    rf = ref_stream.reshape(*ref_stream.shape[:-1], hc_count, hidden).float()
    extrap = mf + float(omega) * (mf - rf)
    if rms_match_streams:
        extrap = rms_match(extrap, mf)
    return extrap.flatten(-2).to(orig_dtype)


class ChunkedHeadCEKLStop(torch.autograd.Function):
    """Memory-frugal chunked `lm_head` (`V=248,320`) Cross-Entropy + Sparse Top-K Teacher KL
    + Token-Level Bernoulli Stop-Hazard Matching (`55 GiB -> ~1.5 GiB` peak HBM).

    Operates on already-compacted supervised positions `[N_valid, D]`.
    `lm_head_weight` `[V, D]` is frozen (`requires_grad=False`).
    """

    @staticmethod
    def forward(
        ctx,
        h_student: torch.Tensor,  # [N, D]
        h_teacher: Optional[torch.Tensor],  # [N, D] or None
        lm_head_weight: torch.Tensor,  # [V, D], frozen
        targets: torch.Tensor,  # [N], int64 in [0, V)
        ce_weights: torch.Tensor,  # [N], float32 per-token CE weights (e.g. retention=0, sup=1)
        kl_weights: torch.Tensor,  # [N], float32 per-token KL weights
        stop_weights: torch.Tensor,  # [N], float32 per-token Bernoulli stop-hazard weights (inside <think>)
        stop_token_ids: Tuple[int, ...],
        kl_topk: int,
        chunk_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = h_student.device
        orig_dtype = h_student.dtype
        n_tok, hidden_dim = h_student.shape
        vocab_size = lm_head_weight.shape[0]
        topk = min(int(kl_topk), vocab_size)
        chunk = max(1, int(chunk_tokens))

        ce_denom = torch.clamp(ce_weights.sum(), min=1.0)
        kl_denom = torch.clamp(kl_weights.sum(), min=1.0)
        stop_denom = torch.clamp(stop_weights.sum(), min=1.0)

        has_ce = bool((ce_weights > 0).any().item())
        has_kl = h_teacher is not None and bool((kl_weights > 0).any().item())
        has_stop = h_teacher is not None and len(stop_token_ids) > 0 and bool((stop_weights > 0).any().item())
        stop_idx = torch.tensor(stop_token_ids, dtype=torch.long, device=device) if len(stop_token_ids) > 0 else None

        grad_h = torch.zeros((n_tok, hidden_dim), dtype=torch.float32, device=device)
        ce_sum = torch.zeros((), dtype=torch.float32, device=device)
        kl_sum = torch.zeros((), dtype=torch.float32, device=device)
        stop_sum = torch.zeros((), dtype=torch.float32, device=device)

        w_head = lm_head_weight.detach()

        for c0 in range(0, n_tok, chunk):
            c1 = min(c0 + chunk, n_tok)
            hs_c = h_student[c0:c1].detach()
            logits_s = F.linear(hs_c.to(w_head.dtype), w_head).float()  # [C, V]
            log_z_s = torch.logsumexp(logits_s, dim=-1, keepdim=True)
            logp_s = logits_s - log_z_s
            p_s = torch.exp(logp_s)

            d_logits = torch.zeros_like(logits_s)

            if has_ce:
                cw = ce_weights[c0:c1].float()  # [C]
                tgt = targets[c0:c1].long()  # [C]
                tgt_logp = logp_s.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                ce_sum = ce_sum - torch.sum(cw * tgt_logp)
                scale_ce = (cw / ce_denom).unsqueeze(-1)  # [C, 1]
                d_logits.add_(p_s * scale_ce)
                d_logits.scatter_add_(
                    -1,
                    tgt.unsqueeze(-1),
                    -scale_ce,
                )

            if has_kl or has_stop:
                ht_c = h_teacher[c0:c1].detach()
                logits_t = F.linear(ht_c.to(w_head.dtype), w_head).float()
                log_z_t = torch.logsumexp(logits_t, dim=-1, keepdim=True)
                logp_t = logits_t - log_z_t

                if has_kl:
                    kw = kl_weights[c0:c1].float()
                    top_logp_t, top_idx = torch.topk(logp_t, k=topk, dim=-1)  # [C, K]
                    top_p_t = torch.exp(top_logp_t)
                    rem_p_t = torch.clamp(1.0 - top_p_t.sum(dim=-1, keepdim=True), min=0.0)

                    top_logp_s = logp_s.gather(-1, top_idx)
                    top_p_s = p_s.gather(-1, top_idx)
                    rem_p_s = torch.clamp(1.0 - top_p_s.sum(dim=-1, keepdim=True), min=1e-12)

                    kl_tok = torch.sum(top_p_t * (top_logp_t - top_logp_s), dim=-1, keepdim=True)
                    rem_term = torch.where(
                        rem_p_t > 1e-12,
                        rem_p_t * (torch.log(torch.clamp(rem_p_t, min=1e-12)) - torch.log(rem_p_s)),
                        torch.zeros_like(rem_p_t),
                    )
                    kl_tok = (kl_tok + rem_term).squeeze(-1)
                    kl_sum = kl_sum + torch.sum(kw * kl_tok)

                    # Exact gradient of sparse top-K + tail-bucket KL wrt logits_s:
                    # For i in topK: p_s[i] * ((1 - rem_p_t) + rem_p_t / rem_p_s ... wait:
                    # L_kl = -sum_{i in K} p_t[i] log p_s[i] - rem_p_t log(1 - sum_{j in K} p_s[j]) + const
                    # Let alpha = rem_p_t / rem_p_s.
                    # d(-log p_s[i])/d z_m = p_s[m] - 1_{m=i} -> summed over i in K with weights p_t[i]:
                    #   (1 - rem_p_t) * p_s[m] - p_t[m] (for m in K)
                    # d(-log rem_p_s)/d z_m:
                    #   rem_p_s = sum_{r not in K} p_s[r] = exp(logsumexp_{not K} z) / Z
                    #   -log rem_p_s = log Z - logsumexp_{not K} z
                    #   d(-log rem_p_s)/d z_m = p_s[m] - (0 if m in K else p_s[m] / rem_p_s)
                    # Summing both terms (times rem_p_t for the second):
                    #   For m not in K: (1 - rem_p_t)*p_s[m] + rem_p_t*p_s[m] - rem_p_t*(p_s[m]/rem_p_s)
                    #                 = p_s[m] * (1 - rem_p_t / rem_p_s)
                    #   For m in K:     (1 - rem_p_t)*p_s[m] - p_t[m] + rem_p_t*p_s[m]
                    #                 = p_s[m] - p_t[m]!
                    scale_kl = (kw / kl_denom).unsqueeze(-1)
                    ratio_rem = rem_p_t / rem_p_s  # [C, 1]
                    kl_grad = p_s * (1.0 - ratio_rem)
                    # Overwrite top-K positions with exact (p_s[m] - p_t[m]):
                    kl_grad.scatter_(-1, top_idx, top_p_s - top_p_t)
                    d_logits.add_(kl_grad * scale_kl)

                if has_stop:
                    sw = stop_weights[c0:c1].float()
                    q_stop_t = torch.clamp(torch.exp(logp_t[:, stop_idx]).sum(dim=-1, keepdim=True), 1e-7, 1.0 - 1e-7)
                    p_stop_s = torch.clamp(p_s[:, stop_idx].sum(dim=-1, keepdim=True), 1e-7, 1.0 - 1e-7)
                    bern_kl = (
                        q_stop_t * (torch.log(q_stop_t) - torch.log(p_stop_s))
                        + (1.0 - q_stop_t) * (torch.log1p(-q_stop_t) - torch.log1p(-p_stop_s))
                    ).squeeze(-1)
                    stop_sum = stop_sum + torch.sum(sw * bern_kl)

                    # Exact gradient of KL(Bern(q) || Bern(p_stop_s)) wrt logits_s:
                    # p_stop_s = sum_{s in S} p_s[s].
                    # Let c_stop = (p_stop_s - q_stop_t) / (1 - p_stop_s), or simpler:
                    # L_bern = -q log(sum_{s in S} e^{z_s}) - (1-q) log(sum_{u not in S} e^{z_u}) + log Z + const
                    # dL_bern / d z_m:
                    #   m in S:     p_s[m] - q * (p_s[m] / p_stop_s)     = p_s[m] * (1 - q / p_stop_s)
                    #   m not in S: p_s[m] - (1-q) * (p_s[m] / (1-p_stop_s)) = p_s[m] * (1 - (1-q)/(1-p_stop_s))
                    scale_stop = (sw / stop_denom).unsqueeze(-1)
                    non_stop_mult = 1.0 - (1.0 - q_stop_t) / torch.clamp(1.0 - p_stop_s, min=1e-7)
                    stop_mult = 1.0 - q_stop_t / p_stop_s
                    stop_grad = p_s * non_stop_mult
                    stop_grad[:, stop_idx] = p_s[:, stop_idx] * stop_mult
                    d_logits.add_(stop_grad * scale_stop)

            # Project d_logits [C, V] -> d_h [C, D] immediately in BF16/FP32 and free [C, V]
            grad_h[c0:c1] = F.linear(d_logits.to(w_head.dtype), w_head.t()).float()

        ce_loss = ce_sum / ce_denom if has_ce else ce_sum
        kl_loss = kl_sum / kl_denom if has_kl else kl_sum
        stop_loss = stop_sum / stop_denom if has_stop else stop_sum
        total_loss = ce_loss + kl_loss + stop_loss

        ctx.save_for_backward(grad_h)
        ctx.orig_dtype = orig_dtype
        return total_loss, ce_loss.detach(), kl_loss.detach(), stop_loss.detach()

    @staticmethod
    def backward(ctx, d_total, _d_ce, _d_kl, _d_stop):
        (grad_h,) = ctx.saved_tensors
        dh = (grad_h * d_total.float()).to(ctx.orig_dtype)
        return dh, None, None, None, None, None, None, None, None, None


def chunked_head_ce_kl_stop(
    h_student: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    h_teacher: Optional[torch.Tensor] = None,
    ce_mask: Optional[torch.Tensor] = None,
    lam_kl: float = 0.0,
    kl_mask: Optional[torch.Tensor] = None,
    lam_stop: float = 0.0,
    stop_mask: Optional[torch.Tensor] = None,
    stop_token_ids: Sequence[int] = (),
    kl_topk: int = 128,
    chunk_tokens: int = 2048,
) -> Dict[str, torch.Tensor]:
    """Flatten & compact valid (`targets != -100`) positions BEFORE `lm_head`, then run chunked loss."""
    flat_targets = targets.reshape(-1)
    valid = flat_targets != -100
    if not bool(valid.any().item()):
        z = h_student.sum() * 0.0
        return {"loss": z, "ce": z.detach(), "kl": z.detach(), "stop": z.detach(), "n_valid": torch.tensor(0)}

    hs = h_student.reshape(-1, h_student.shape[-1])[valid]
    ht = h_teacher.reshape(-1, h_teacher.shape[-1])[valid].detach() if h_teacher is not None else None
    tgt = flat_targets[valid]
    n_val = hs.shape[0]
    dev = hs.device

    cw = ce_mask.reshape(-1)[valid].float() if ce_mask is not None else torch.ones(n_val, dtype=torch.float32, device=dev)
    if ht is not None and lam_kl > 0.0:
        km = kl_mask.reshape(-1)[valid].float() if kl_mask is not None else torch.ones(n_val, dtype=torch.float32, device=dev)
        kw = km * float(lam_kl)
    else:
        kw = torch.zeros(n_val, dtype=torch.float32, device=dev)

    if ht is not None and lam_stop > 0.0 and len(stop_token_ids) > 0:
        sm = stop_mask.reshape(-1)[valid].float() if stop_mask is not None else torch.ones(n_val, dtype=torch.float32, device=dev)
        sw = sm * float(lam_stop)
    else:
        sw = torch.zeros(n_val, dtype=torch.float32, device=dev)

    # Note: we scale kw/sw denominators inside ChunkedHeadCEKLStop by raw mask sum; to weight KL by lam_kl
    # and stop by lam_stop independent of mask count, pass unscaled masks and multiply here via wrapper:
    # Actually ChunkedHeadCEKLStop normalizes by sum(kw), which would cancel a constant multiplier!
    # So pass binary/relative weights into ChunkedHeadCEKLStop per term, or weight grad_h directly:
    loss_ce_kl_stop = _run_weighted_chunked_head(
        hs, ht, lm_head_weight, tgt, cw, kw > 0, float(lam_kl), sw > 0, float(lam_stop),
        tuple(int(x) for x in stop_token_ids), int(kl_topk), int(chunk_tokens),
    )
    loss_ce_kl_stop["n_valid"] = torch.tensor(n_val, device=dev)
    return loss_ce_kl_stop


class _WeightedChunkedHeadFn(torch.autograd.Function):
    """Exact weighted combination `lam_ce * CE + lam_kl * KL + lam_stop * BernStopKL` in one chunked pass."""

    @staticmethod
    def forward(
        ctx,
        hs: torch.Tensor,
        ht: Optional[torch.Tensor],
        w_head: torch.Tensor,
        tgt: torch.Tensor,
        ce_mask: torch.Tensor,
        kl_mask: torch.Tensor,
        lam_kl: float,
        stop_mask: torch.Tensor,
        lam_stop: float,
        stop_token_ids: Tuple[int, ...],
        kl_topk: int,
        chunk_tokens: int,
    ):
        device = hs.device
        orig_dtype = hs.dtype
        n_tok, hidden_dim = hs.shape
        vocab_size = w_head.shape[0]
        topk = min(int(kl_topk), vocab_size)
        chunk = max(1, int(chunk_tokens))

        ce_w = ce_mask.float()
        kl_w = kl_mask.float()
        st_w = stop_mask.float()

        ce_denom = torch.clamp(ce_w.sum(), min=1.0)
        kl_denom = torch.clamp(kl_w.sum(), min=1.0)
        st_denom = torch.clamp(st_w.sum(), min=1.0)

        has_ce = bool((ce_w > 0).any().item())
        has_kl = ht is not None and lam_kl > 0.0 and bool((kl_w > 0).any().item())
        has_stop = ht is not None and lam_stop > 0.0 and len(stop_token_ids) > 0 and bool((st_w > 0).any().item())
        stop_idx = torch.tensor(stop_token_ids, dtype=torch.long, device=device) if len(stop_token_ids) > 0 else None

        grad_h = torch.zeros((n_tok, hidden_dim), dtype=torch.float32, device=device)
        ce_sum = torch.zeros((), dtype=torch.float32, device=device)
        kl_sum = torch.zeros((), dtype=torch.float32, device=device)
        stop_sum = torch.zeros((), dtype=torch.float32, device=device)

        w_detached = w_head.detach()

        for c0 in range(0, n_tok, chunk):
            c1 = min(c0 + chunk, n_tok)
            logits_s = F.linear(hs[c0:c1].detach().to(w_detached.dtype), w_detached).float()
            logp_s = logits_s - torch.logsumexp(logits_s, dim=-1, keepdim=True)
            p_s = torch.exp(logp_s)
            d_logits = torch.zeros_like(logits_s)

            if has_ce:
                cw = ce_w[c0:c1]
                tc = tgt[c0:c1].long()
                ce_sum = ce_sum - torch.sum(cw * logp_s.gather(-1, tc.unsqueeze(-1)).squeeze(-1))
                sc = (cw / ce_denom).unsqueeze(-1)
                d_logits.add_(p_s * sc)
                d_logits.scatter_add_(-1, tc.unsqueeze(-1), -sc)

            if has_kl or has_stop:
                logits_t = F.linear(ht[c0:c1].detach().to(w_detached.dtype), w_detached).float()
                logp_t = logits_t - torch.logsumexp(logits_t, dim=-1, keepdim=True)

                if has_kl:
                    kw = kl_w[c0:c1]
                    top_logp_t, top_idx = torch.topk(logp_t, k=topk, dim=-1)
                    top_p_t = torch.exp(top_logp_t)
                    rem_p_t = torch.clamp(1.0 - top_p_t.sum(dim=-1, keepdim=True), min=0.0)

                    top_logp_s = logp_s.gather(-1, top_idx)
                    top_p_s = p_s.gather(-1, top_idx)
                    rem_p_s = torch.clamp(1.0 - top_p_s.sum(dim=-1, keepdim=True), min=1e-12)

                    kl_tok = torch.sum(top_p_t * (top_logp_t - top_logp_s), dim=-1, keepdim=True)
                    rem_term = torch.where(
                        rem_p_t > 1e-12,
                        rem_p_t * (torch.log(torch.clamp(rem_p_t, min=1e-12)) - torch.log(rem_p_s)),
                        torch.zeros_like(rem_p_t),
                    )
                    kl_sum = kl_sum + torch.sum(kw * (kl_tok + rem_term).squeeze(-1))

                    sc_kl = (kw * (float(lam_kl) / kl_denom)).unsqueeze(-1)
                    kl_grad = p_s * (1.0 - rem_p_t / rem_p_s)
                    kl_grad.scatter_(-1, top_idx, top_p_s - top_p_t)
                    d_logits.add_(kl_grad * sc_kl)

                if has_stop:
                    sw = st_w[c0:c1]
                    q_stop = torch.clamp(torch.exp(logp_t[:, stop_idx]).sum(dim=-1, keepdim=True), 1e-7, 1.0 - 1e-7)
                    p_stop = torch.clamp(p_s[:, stop_idx].sum(dim=-1, keepdim=True), 1e-7, 1.0 - 1e-7)
                    bern_kl = (
                        q_stop * (torch.log(q_stop) - torch.log(p_stop))
                        + (1.0 - q_stop) * (torch.log1p(-q_stop) - torch.log1p(-p_stop))
                    ).squeeze(-1)
                    stop_sum = stop_sum + torch.sum(sw * bern_kl)

                    sc_st = (sw * (float(lam_stop) / st_denom)).unsqueeze(-1)
                    non_stop_mult = 1.0 - (1.0 - q_stop) / torch.clamp(1.0 - p_stop, min=1e-7)
                    stop_mult = 1.0 - q_stop / p_stop
                    stop_grad = p_s * non_stop_mult
                    stop_grad[:, stop_idx] = p_s[:, stop_idx] * stop_mult
                    d_logits.add_(stop_grad * sc_st)

            grad_h[c0:c1] = F.linear(d_logits.to(w_detached.dtype), w_detached.t()).float()

        ce_val = ce_sum / ce_denom if has_ce else ce_sum
        kl_val = kl_sum / kl_denom if has_kl else kl_sum
        st_val = stop_sum / st_denom if has_stop else stop_sum
        total = ce_val + float(lam_kl) * kl_val + float(lam_stop) * st_val

        ctx.save_for_backward(grad_h)
        ctx.orig_dtype = orig_dtype
        return total, ce_val.detach(), kl_val.detach(), st_val.detach()

    @staticmethod
    def backward(ctx, d_total, _dce, _dkl, _dst):
        (grad_h,) = ctx.saved_tensors
        return (grad_h * d_total.float()).to(ctx.orig_dtype), None, None, None, None, None, None, None, None, None, None, None


def _run_weighted_chunked_head(
    hs, ht, w_head, tgt, ce_w, kl_m, lam_kl, st_m, lam_stop, stop_ids, kl_topk, chunk_tokens
) -> Dict[str, torch.Tensor]:
    total, ce_v, kl_v, st_v = _WeightedChunkedHeadFn.apply(
        hs, ht, w_head, tgt, ce_w, kl_m, lam_kl, st_m, lam_stop, stop_ids, kl_topk, chunk_tokens
    )
    return {"loss": total, "ce": ce_v, "kl": kl_v, "stop": st_v}
