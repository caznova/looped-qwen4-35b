"""vLLM V1 Hybrid (GDN + QSA + 4-Stream HC + 512-Expert FP8 MoE) model for Looped `qwen4_exp` & `qwen4_moe`.

Key capabilities for H200 Stage 2 RLVR & Phase 5 Evaluation:
  1. **Zero Base-Weight Duplication (`0 GB` extra VRAM):** Extra core passes `p = 1..T-1` share
     the exact frozen `120.6 GiB` FP8 `experts`, `shared_expert`, `hc`, and base projections of
     pass-0 layers `core_start..core_end-1` by reference, while allocating distinct
     `{prefix}.loop_pass_{p}.layers.{lid}` V1 Hybrid (GDN + QSA) cache entries per pass!
  2. **Co-Resident `<5 ms` In-Place Adapter Updates (`reload_loop_adapter_inplace`):**
     Updates all `PreFoldedFourStreamEntry`, `PreFoldedGroupedCrossPassMixer`, and `SlicedLoRALinear`
     buffers via `.copy_()` in-place — preserving `2x H200` `TP=2` HBM residency and captured CUDA Graphs!
  3. **Bit-Exact `T=1` Stock & `T=3 + LoopCD-Hidden` (`omega=0.15, ref="prev"`) Modes:**
     Controlled via `VLLM_LOOPED_NUM_PASSES`, `VLLM_LOOPED_CD_OMEGA`, and `VLLM_LOOPED_CKPT`.

Two base families are generated lazily from the SAME portable `LoopedQwen4ExpController`:
  * `qwen4_exp` (`Qwen/Qwen3.8-Flash-Next`, 48L, `D=2560`, Core `L16..31`) -> `LoopedQwen4ExpFor{CausalLM,ConditionalGeneration}`
  * `qwen4_moe` (`OpenUncensored/Qwen4-35B-A3B-Uncensored`, 40L, `D=2048`, Core `L12..27`) -> `LoopedQwen4MoeFor{CausalLM,ConditionalGeneration}`

All geometry (`hidden_size`, `hc_count`, `core_start`, `core_end`, `mixer_layers`, `coda_lora_layers`, ...) is read from the
served model config and/or the loop checkpoint metadata — nothing is hard-coded to the 48L / 2560-d Flash-Next topology.
Importing this module never requires `vLLM` (looped classes stay `None` on macOS / CPU-only boxes).
"""

from __future__ import annotations

import gc
import importlib
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import safetensors.torch as st_torch
import torch
from torch import nn

from .layers import (
    PreFoldedFourStreamEntry,
    PreFoldedGroupedCrossPassMixer,
    SlicedLoRALinear,
    SlicedTopKRouter,
    fold_lora_pair_tp,
    rms_match_fp32,
)

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------
# Model-family registry
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LoopedModelFamilySpec:
    """Static description of a vLLM base family that the portable controller can wrap."""

    family: str  # "qwen4_exp" | "qwen4_moe"
    class_prefix: str  # "Qwen4Exp" | "Qwen4Moe"
    looped_prefix: str  # "LoopedQwen4Exp" | "LoopedQwen4Moe"
    vllm_modules: Tuple[str, ...]  # candidate base modules, checked in order (platform-specific sub-modules are probed first)
    decoder_layer_names: Tuple[str, ...]
    ignore_missing_attr: str
    default_q_out_mult: int  # config-formula fallback only; actual TP-local dims are read from the constructed modules

    @property
    def causal_arch(self) -> str:
        return f"{self.class_prefix}ForCausalLM"

    @property
    def cond_arch(self) -> str:
        return f"{self.class_prefix}ForConditionalGeneration"

    @property
    def looped_causal_arch(self) -> str:
        return f"{self.looped_prefix}ForCausalLM"

    @property
    def looped_cond_arch(self) -> str:
        return f"{self.looped_prefix}ForConditionalGeneration"

    @property
    def base_archs(self) -> Tuple[str, str]:
        return (self.causal_arch, self.cond_arch)

    @property
    def looped_archs(self) -> Tuple[str, str]:
        return (self.looped_causal_arch, self.looped_cond_arch)


FAMILY_SPECS: Dict[str, LoopedModelFamilySpec] = {
    "qwen4_exp": LoopedModelFamilySpec(
        family="qwen4_exp",
        class_prefix="Qwen4Exp",
        looped_prefix="LoopedQwen4Exp",
        vllm_modules=(
            "vllm.models.qwen4_exp",
            "vllm.model_executor.models.qwen4_exp",
        ),
        decoder_layer_names=("Qwen4ExpDecoderLayer", "Qwen4ExpTextDecoderLayer"),
        ignore_missing_attr="_QWEN4_EXP_IGNORED_MISSING_SUFFIXES",
        default_q_out_mult=2,  # gated-attention `q_proj` emits `2 * H * head_dim` (q || gate)
    ),
    "qwen4_moe": LoopedModelFamilySpec(
        family="qwen4_moe",
        class_prefix="Qwen4Moe",
        looped_prefix="LoopedQwen4Moe",
        vllm_modules=(
            "vllm.models.qwen4_moe",
            "vllm.model_executor.models.qwen4_moe",
            "vllm.models.qwen4_exp",
            "vllm.model_executor.models.qwen4_exp",
        ),
        decoder_layer_names=(
            "Qwen4MoeDecoderLayer",
            "Qwen4MoeTextDecoderLayer",
            "Qwen4ExpDecoderLayer",
            "Qwen4ExpTextDecoderLayer",
        ),
        ignore_missing_attr="_QWEN4_MOE_IGNORED_MISSING_SUFFIXES",
        default_q_out_mult=2,  # Qwen4-35B-A3B uses the same gated-attention hybrid; module shapes win anyway
    ),
}
MODEL_FAMILIES: Tuple[str, ...] = tuple(FAMILY_SPECS)

# Default checkpoint per family when neither `VLLM_LOOPED_CKPT` nor `looped_qwen_next.ckpt_path` is set.
DEFAULT_VLLM_HF_CKPT = "sliderforthewin/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors"
DEFAULT_VLLM_HF_CKPT_BY_FAMILY: Dict[str, Optional[str]] = {
    "qwen4_exp": DEFAULT_VLLM_HF_CKPT,
    "qwen4_moe": None,  # stock `T=1` until a published loop adapter exists; set `VLLM_LOOPED_CKPT` explicitly.
}

# Core bounds by decoder depth: Flash-Next 48L -> Core L16..31 (Boundary-16), Qwen4-35B-A3B 40L -> Core L12..27 (Boundary-12).
LEGACY_CORE_BOUNDS: Tuple[int, int] = (16, 32)
LEGACY_MIXER_LAYERS: Tuple[int, ...] = (19, 23, 27, 31)
CORE_BOUNDS_BY_DEPTH: Dict[int, Tuple[int, int]] = {
    48: (16, 32),
    40: (12, 28),
}

def _to_int(v: Any) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return int(v)
    s = str(v).strip()
    if not s or s.lower() in ("auto", "none", "null"):
        return None
    try:
        return int(float(s)) if any(ch in s for ch in ".eE") else int(s)
    except ValueError:
        return None

def _env_str(name: str) -> str:
    return os.environ.get(name, "").strip()

def _env_bool(name: str) -> Optional[bool]:
    raw = _env_str(name)
    if not raw:
        return None
    return raw.lower() in ("1", "true", "yes", "on")

def _env_int_tuple(name: str) -> Optional[Tuple[int, ...]]:
    raw = _env_str(name)
    if not raw:
        return None
    vals = tuple(_to_int(x) for x in raw.replace(";", ",").split(",") if x.strip())
    return tuple(int(x) for x in vals if x is not None) if vals else None

def default_core_bounds(num_hidden_layers: Optional[int]) -> Tuple[int, int]:
    """Default `(core_start, core_end)` for a decoder depth (48L -> (16, 32), 40L -> (12, 28))."""
    n = _to_int(num_hidden_layers) or 48
    if n in CORE_BOUNDS_BY_DEPTH:
        return CORE_BOUNDS_BY_DEPTH[n]
    cs = max(1, n // 3)
    ce = min(max(cs + 1, n - 1), max(cs + 1, (2 * n) // 3))
    return (cs, ce)

def default_mixer_layers(core_start: int, core_end: int) -> Tuple[int, ...]:
    """Macro-block cross-pass mixers every 4 layers starting at `core_start + 3` ((19,23,27,31) / (15,19,23,27))."""
    cs, ce = int(core_start), int(core_end)
    return tuple(lid for lid in range(cs + 3, ce, 4))

def detect_model_family(hf_cfg: Any) -> str:
    """Infer `qwen4_exp` vs `qwen4_moe` from `architectures` / `model_type` (defaults to `qwen4_exp`)."""
    text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
    archs = [str(a).lower().replace("-", "").replace("_", "") for a in (getattr(hf_cfg, "architectures", None) or [])]
    mts = {
        str(getattr(hf_cfg, "model_type", "") or "").lower().replace("-", "").replace("_", ""),
        str(getattr(text_cfg, "model_type", "") or "").lower().replace("-", "").replace("_", ""),
    }
    if any("qwen4moe" in a for a in archs) or any("qwen4moe" in mt for mt in mts):
        return "qwen4_moe"
    return "qwen4_exp"

@dataclass
class VllmLoopNextRuntimeConfig:
    ckpt_path: Optional[str] = None
    num_passes: int = 3
    max_trained_passes: int = 4
    core_start: int = 16
    core_end: int = 32
    hc_count: int = 4
    hidden_size: int = 2560
    entry_rank: int = 128
    mixer_rank: int = 128
    mixer_layers: Tuple[int, ...] = (19, 23, 27, 31)
    mixer_source: str = "layer_tap"  # "layer_tap" | "core_exit"
    s_hat_mode: str = "rms_match"  # "rms_match" | "mul_ref_rms"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    coda_lora_rank: int = 16
    coda_lora_layers: int = 16
    gate_lora_rank: int = 0
    coda_gate_lora_rank: int = 0
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    loop_cd_omega: float = 0.15
    loop_cd_ref: str = "first"
    loop_cd_rms_match: bool = True
    loop_cd_rms_mode: str = "per_stream"  # "per_stream" | "global"
    delta_rms_match: bool = False
    control_t1: bool = False
    num_hidden_layers: Optional[int] = None  # read from the served model config (None = unknown)
    model_family: str = "qwen4_exp"  # "qwen4_exp" | "qwen4_moe"

    @property
    def max_trained_slot(self) -> int:
        return max(0, self.max_trained_passes - 2)

    @property
    def geometry(self) -> Dict[str, Any]:
        """Fixed construction-time geometry (cannot change on hot-reload)."""
        return {
            "hidden_size": int(self.hidden_size),
            "hc_count": int(self.hc_count),
            "core_start": int(self.core_start),
            "core_end": int(self.core_end),
            "mixer_layers": tuple(int(x) for x in self.mixer_layers),
            "num_hidden_layers": self.num_hidden_layers,
            "model_family": self.model_family,
        }

def resolve_vllm_ckpt_spec(ckpt_spec: Optional[str]) -> Tuple[Optional[str], Optional[Path]]:
    """Resolve local file/dir or HuggingFace Hub spec (`org/repo:file.safetensors` or `org/repo`)."""
    raw = (ckpt_spec or "").strip()
    if not raw or raw.lower() in ("none", "zero", "off", "false", "0", "stock", "t1"):
        return None, None
    cand = Path(raw).expanduser()
    if cand.is_file():
        mp = cand.with_suffix(".json")
        return str(cand.resolve()), (mp.resolve() if mp.is_file() else None)
    if cand.is_dir():
        pref = cand / "ckpt_final.safetensors"
        if pref.is_file():
            mp = pref.with_suffix(".json")
            return str(pref.resolve()), (mp.resolve() if mp.is_file() else None)
        sfs = sorted(cand.glob("*.safetensors"))
        if len(sfs) == 1:
            mp = sfs[0].with_suffix(".json")
            return str(sfs[0].resolve()), (mp.resolve() if mp.is_file() else None)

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
                sib = local_ckpt.with_suffix(".json")
                meta_path = sib if sib.is_file() else None
        return str(local_ckpt), meta_path

    mp = cand.with_suffix(".json")
    return raw, (mp if mp.is_file() else None)

def _normalize_vllm_ckpt_tensors(
    raw_tensors: Dict[str, torch.Tensor], rcfg: VllmLoopNextRuntimeConfig
) -> Dict[str, torch.Tensor]:
    """Accept both `looped-qwen4-exp-v1` and `alesha-pro` `version: 3` (`core_steps.*` / `coda.*`) state dicts."""
    if not any(k.startswith("core_steps.") or k.startswith("coda.") for k in raw_tensors):
        return raw_tensors

    out: Dict[str, torch.Tensor] = {}
    hc = int(rcfg.hc_count)
    hd = int(rcfg.hidden_size)
    cs = int(rcfg.core_start)
    ce = int(rcfg.core_end)

    for k, t in raw_tensors.items():
        if k.startswith("dflash_bridges."):
            continue
        if k in ("workspace_entry.entry_a", "workspace_entry.entry_b"):
            out[k] = t.float().contiguous()
        elif k in ("workspace_entry.norm_a.weight", "workspace_entry.norm_s.weight"):
            out[k] = (t.float().reshape(hc, hd) - 1.0).contiguous()
        elif k in ("workspace_entry.g_state_base", "workspace_entry.g_mix_base"):
            out[k] = t.float().reshape(hc, hd).contiguous()
        elif k in (
            "workspace_entry.g_state_pass",
            "workspace_entry.g_state_rem",
            "workspace_entry.g_mix_pass",
            "workspace_entry.g_mix_rem",
        ):
            out[k] = t.float().reshape(-1, hc, hd).contiguous()
        elif k.startswith("core_steps."):
            parts = k.split(".")
            lid = cs + int(parts[1])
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
                    out[f"layers.{lid}.mlp.gate.lora_proj.{leaf}"] = t.float().contiguous()
                else:
                    out[f"layers.{lid}.{rest}"] = t.float().contiguous()
        elif k.startswith("coda."):
            parts = k.split(".")
            lid = ce + int(parts[1])
            rest = ".".join(parts[2:])
            if rest.startswith("mlp.gate."):
                leaf = rest[len("mlp.gate.") :]
                out[f"layers.{lid}.mlp.gate.lora_proj.{leaf}"] = t.float().contiguous()
            else:
                out[f"layers.{lid}.{rest}"] = t.float().contiguous()
        else:
            out[k] = t
    return out

def resolve_vllm_loop_config(hf_cfg: Any, *, model_family: Optional[str] = None) -> VllmLoopNextRuntimeConfig:
    """Resolve the loop runtime config for a served vLLM model.

    Precedence (highest first): explicit `VLLM_LOOPED_*` env > HF-config override (`looped_qwen_next` / `looped_qwen`) >
    loop checkpoint metadata (`.json` sidecar) > served model config (`hidden_size`, `hc_count`, `num_hidden_layers`) >
    legacy Flash-Next defaults. Nothing depends on a hard-coded 48L / 2560-d topology.
    """
    text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
    family = model_family or detect_model_family(hf_cfg)
    raw = (
        getattr(hf_cfg, "looped_qwen_next", None)
        or getattr(text_cfg, "looped_qwen_next", None)
        or getattr(hf_cfg, "looped_qwen", None)
        or getattr(text_cfg, "looped_qwen", None)
        or {}
    )
    if not isinstance(raw, dict):
        raw = dict(raw)

    env_ckpt = _env_str("VLLM_LOOPED_CKPT")
    if env_ckpt:
        raw_ckpt = env_ckpt
    elif raw.get("ckpt_path") is not None:
        raw_ckpt = str(raw["ckpt_path"]).strip()
    else:
        raw_ckpt = DEFAULT_VLLM_HF_CKPT_BY_FAMILY.get(family, DEFAULT_VLLM_HF_CKPT) or "none"
    ckpt_path, meta_path = resolve_vllm_ckpt_spec(raw_ckpt)
    meta: dict = {}
    if meta_path and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    has_nested = "loop_config" in meta
    lc: Dict[str, Any] = dict(meta["loop_config"] if has_nested else meta)

    n_layers = _to_int(getattr(text_cfg, "num_hidden_layers", None)) or _to_int(getattr(hf_cfg, "num_hidden_layers", None))
    def_cs, def_ce = default_core_bounds(n_layers)

    is_v3_schema = bool(
        meta.get("version") == 3
        or lc.get("version") == 3
        or "lora_moe_router" in lc
        or "router_lora_rank" in lc
        or (lc.get("mode") == "gated_workspace" and "mixer_layers" not in lc)
    )
    if is_v3_schema:
        cs_v3 = int(lc.get("core_start", def_cs))
        ce_v3 = int(lc.get("core_end", def_ce))
        lc.setdefault("mixer_layers", tuple(range(cs_v3, ce_v3)))
        lc.setdefault("mixer_source", "core_exit")
        lc.setdefault("s_hat_mode", "mul_ref_rms")
        lc.setdefault("loop_cd_rms_mode", "global")
        lc.setdefault("loop_cd_ref", str(lc.get("loop_cd_ref", "prev")))
        lc.setdefault("loop_cd_omega", float(lc.get("loop_cd_omega", 0.0)))
        lc.setdefault("coda_lora_layers", int(lc.get("coda_lora_layers", 8)))
        lc.setdefault("coda_lora_rank", int(lc.get("coda_lora_rank", lc.get("lora_rank", 16))))
        lc.setdefault("entry_rank", int(lc.get("entry_rank", lc.get("mixer_rank", 128))))
        if lc.get("lora_moe_router") or lc.get("router_lora_rank", 0):
            rg = int(lc.get("router_lora_rank") or lc.get("lora_rank", 16))
            lc.setdefault("gate_lora_rank", rg)
            lc.setdefault("coda_gate_lora_rank", int(lc.get("coda_router_lora_rank", rg)))
        if "max_trained_passes" not in lc:
            raw_tmax = meta.get("T_max", lc.get("T_max", lc.get("t_max")))
            lc["max_trained_passes"] = (
                int(raw_tmax) if raw_tmax is not None else (int(lc.get("max_passes", 8)) + 1)
            )

    # HF-config overrides win over checkpoint metadata (but never over explicit env vars).
    lc.update({k: v for k, v in raw.items() if k != "ckpt_path"})

    def _pick_int(key: str, env: Optional[str], default: Any) -> int:
        v = _to_int(_env_str(env)) if env else None
        if v is None:
            v = _to_int(lc.get(key))
        return int(default if v is None else v)

    env_ctrl = _env_str("VLLM_LOOPED_CONTROL_T1")
    control_t1 = (
        (env_ctrl.lower() in ("1", "true", "yes", "on"))
        if env_ctrl
        else bool(raw.get("control_t1", lc.get("control_t1", False)))
    )
    env_drms = _env_str("VLLM_LOOPED_DELTA_RMS_MATCH")
    delta_rms_match = (
        (env_drms.lower() not in ("0", "false", "no", "off"))
        if env_drms
        else bool(lc.get("delta_rms_match", False))
    )
    env_t = _env_str("VLLM_LOOPED_NUM_PASSES")
    num_passes = 1 if control_t1 else (int(env_t) if env_t else int(lc.get("num_passes", 3)))

    core_start = _pick_int("core_start", "VLLM_LOOPED_CORE_START", def_cs)
    core_end = _pick_int("core_end", "VLLM_LOOPED_CORE_END", max(def_ce, core_start + 1))
    if n_layers:
        core_end = min(core_end, int(n_layers))
    if core_end <= core_start:
        core_end = core_start + 1

    env_ml = _env_int_tuple("VLLM_LOOPED_MIXER_LAYERS")
    if env_ml is not None:
        mixer_layers = env_ml
    elif lc.get("mixer_layers") is not None:
        ml_raw = lc["mixer_layers"]
        ml_items = ml_raw if isinstance(ml_raw, (list, tuple)) else str(ml_raw).split(",")
        mixer_layers = tuple(int(x) for x in (_to_int(v) for v in ml_items) if x is not None)
    else:
        mixer_layers = default_mixer_layers(core_start, core_end)
    mixer_layers = tuple(int(lid) for lid in mixer_layers if core_start <= int(lid) < core_end)

    coda_default = min(16, max(0, (n_layers or 48) - core_end))
    coda_lora_layers = _pick_int("coda_lora_layers", "VLLM_LOOPED_CODA_LORA_LAYERS", coda_default)
    if n_layers:
        coda_lora_layers = max(0, min(coda_lora_layers, int(n_layers) - core_end))

    # Physical model facts (`hidden_size`, `hc_count`) come from the served config; ckpt metadata may not contradict them.
    cfg_hidden = _to_int(getattr(text_cfg, "hidden_size", None)) or _to_int(getattr(hf_cfg, "hidden_size", None))
    cfg_hc = _to_int(getattr(text_cfg, "hc_count", None)) or _to_int(getattr(hf_cfg, "hc_count", None))
    hidden_size = int(_to_int(_env_str("VLLM_LOOPED_HIDDEN_SIZE")) or cfg_hidden or _to_int(lc.get("hidden_size")) or 2560)
    hc_count = int(_to_int(_env_str("VLLM_LOOPED_HC_COUNT")) or cfg_hc or _to_int(lc.get("hc_count")) or 4)

    if ckpt_path is None and not env_t and not control_t1 and num_passes > 1 and not _env_bool("VLLM_LOOPED_ALLOW_UNTRAINED"):
        # No loop adapter is available for this family (e.g. stock Qwen4-35B-A3B): fall back to the exact stock `T=1` path.
        num_passes = 1

    env_omega = _env_str("VLLM_LOOPED_CD_OMEGA")
    if env_omega:
        cd_omega = float(env_omega)
    elif "loop_cd_omega" in lc:
        cd_omega = float(lc["loop_cd_omega"])
    else:
        cd_omega = 0.15 if num_passes >= 3 else 0.0

    cd_ref = _env_str("VLLM_LOOPED_CD_REF") or str(lc.get("loop_cd_ref", "first"))

    return VllmLoopNextRuntimeConfig(
        ckpt_path=ckpt_path,
        num_passes=num_passes,
        max_trained_passes=_pick_int("max_trained_passes", None, 4),
        core_start=core_start,
        core_end=core_end,
        hc_count=hc_count,
        hidden_size=hidden_size,
        entry_rank=_pick_int("entry_rank", None, 128),
        mixer_rank=_pick_int("mixer_rank", None, 128),
        mixer_layers=mixer_layers,
        mixer_source=str(lc.get("mixer_source", "layer_tap")),
        s_hat_mode=str(lc.get("s_hat_mode", "rms_match")),
        lora_rank=_pick_int("lora_rank", "VLLM_LOOPED_LORA_RANK", 16),
        lora_alpha=float(lc.get("lora_alpha", 32.0)),
        coda_lora_rank=_pick_int("coda_lora_rank", "VLLM_LOOPED_CODA_LORA_RANK", 16),
        coda_lora_layers=coda_lora_layers,
        gate_lora_rank=_pick_int("gate_lora_rank", None, 0),
        coda_gate_lora_rank=_pick_int("coda_gate_lora_rank", None, 0),
        per_pass_conditioning=bool(lc.get("per_pass_conditioning", True)),
        fp32_lora_eval=bool(lc.get("fp32_lora_eval", False)),
        loop_cd_omega=cd_omega,
        loop_cd_ref=cd_ref,
        loop_cd_rms_match=bool(lc.get("loop_cd_rms_match", True)),
        loop_cd_rms_mode=str(lc.get("loop_cd_rms_mode", "per_stream")),
        delta_rms_match=delta_rms_match,
        control_t1=control_t1,
        num_hidden_layers=n_layers,
        model_family=family,
    )

def share_qwen4_decoder_layer_weights(dst_layer: nn.Module, src_layer: nn.Module) -> None:
    """Share every frozen weight-bearing submodule of `src_layer` into `dst_layer` by reference (`0 GB` extra VRAM),
    while keeping `dst_layer`'s V1 Hybrid cache objects (`Attention`, `QwenGatedDeltaNet`, `QSAIndexer`) distinct!
    """
    if hasattr(src_layer, "attn_hyper_connection"):
        dst_layer.attn_hyper_connection = src_layer.attn_hyper_connection
    if hasattr(src_layer, "mlp_hyper_connection"):
        dst_layer.mlp_hyper_connection = src_layer.mlp_hyper_connection
    if hasattr(src_layer, "ple"):
        dst_layer.ple = src_layer.ple

    src_mlp = getattr(src_layer, "mlp", None)
    dst_mlp = getattr(dst_layer, "mlp", None)
    if src_mlp is None or dst_mlp is None:
        return

    # Share routed FP8 experts (`2.51 GiB/layer`), router, and shared_expert_gate by reference;
    # keep `dst_layer.mlp.shared_expert` container distinct so pass-specific LoRAs attach cleanly!
    if hasattr(src_mlp, "experts"):
        dst_exp = getattr(dst_mlp, "experts", None)
        src_exp = src_mlp.experts
        already_shared_routed = (
            dst_exp is not None
            and dst_exp is not src_exp
            and getattr(dst_exp, "routed_experts", None) is getattr(src_exp, "routed_experts", object())
        )
        if not already_shared_routed:
            dst_mlp.experts = src_exp
    if hasattr(src_mlp, "gate"):
        dst_mlp.gate = src_mlp.gate
        dst_exp = getattr(dst_mlp, "experts", None)
        if dst_exp is not None and dst_exp is not getattr(src_mlp, "experts", None) and hasattr(dst_exp, "gate"):
            dst_exp.gate = dst_mlp.gate
    if hasattr(src_mlp, "shared_expert_gate"):
        dst_mlp.shared_expert_gate = src_mlp.shared_expert_gate
        dst_exp = getattr(dst_mlp, "experts", None)
        if (
            dst_exp is not None
            and dst_exp is not getattr(src_mlp, "experts", None)
            and getattr(dst_exp, "shared_expert_gate", None) is not None
        ):
            dst_exp.shared_expert_gate = dst_mlp.shared_expert_gate
    if hasattr(src_mlp, "shared_expert") and hasattr(dst_mlp, "shared_expert"):
        for attr in ("gate_up_proj", "gate_proj", "up_proj", "down_proj", "expert_gate"):
            if hasattr(src_mlp.shared_expert, attr):
                setattr(dst_mlp.shared_expert, attr, getattr(src_mlp.shared_expert, attr))

    if getattr(src_layer, "layer_type", None) == "linear_attention" or hasattr(src_layer, "linear_attn"):
        dst_la, src_la = dst_layer.linear_attn, src_layer.linear_attn
        for attr in ("in_proj_qkvz", "in_proj_qkv", "in_proj_z", "in_proj_ba", "in_proj_a", "in_proj_b", "out_proj", "conv1d", "A_log", "dt_bias", "norm"):
            if hasattr(src_la, attr):
                setattr(dst_la, attr, getattr(src_la, attr))
    else:
        dst_sa, src_sa = dst_layer.self_attn, src_layer.self_attn
        for attr in ("qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "rotary_emb"):
            if hasattr(src_sa, attr):
                setattr(dst_sa, attr, getattr(src_sa, attr))
        if hasattr(src_sa, "indexer") and src_sa.indexer is not None and hasattr(dst_sa, "indexer") and dst_sa.indexer is not None:
            for iattr in ("index_qk_proj", "q_layernorm", "k_layernorm", "rotary_emb"):
                if hasattr(src_sa.indexer, iattr):
                    setattr(dst_sa.indexer, iattr, getattr(src_sa.indexer, iattr))

_KV_SCALE_ATTRS = (
    "_k_scale",
    "_v_scale",
    "_q_scale",
    "k_scale",
    "v_scale",
    "_k_scale_float",
    "_v_scale_float",
)


def propagate_loop_pass_kv_scales(
    base_layers: Sequence[nn.Module],
    extra_pass_layers: Sequence[Sequence[nn.Module]],
    core_start: int,
    core_end: int,
) -> int:
    """Copy calibrated FP8 KV/Q scales from pass-0 attention/QSA modules onto extra-pass shells."""
    copied = 0
    for pass_layers in extra_pass_layers:
        for offset, dst_layer in enumerate(pass_layers):
            lid = core_start + offset
            if lid >= core_end or lid >= len(base_layers):
                continue
            src_layer = base_layers[lid]
            src_mods = dict(src_layer.named_modules())
            for name, dst_mod in dst_layer.named_modules():
                src_mod = src_mods.get(name)
                if src_mod is None:
                    continue
                for attr in _KV_SCALE_ATTRS:
                    if not hasattr(src_mod, attr):
                        continue
                    src_val = getattr(src_mod, attr)
                    if src_val is None:
                        continue
                    if isinstance(src_val, torch.Tensor):
                        dst_val = getattr(dst_mod, attr, None)
                        if isinstance(dst_val, torch.Tensor) and dst_val.shape == src_val.shape:
                            with torch.no_grad():
                                dst_val.copy_(src_val.to(device=dst_val.device, dtype=dst_val.dtype))
                        else:
                            setattr(dst_mod, attr, src_val.detach().clone())
                    else:
                        setattr(dst_mod, attr, src_val)
                    copied += 1
    return copied


def _module_out_rows(mod: Optional[nn.Module]) -> int:
    """Rows (output features) of a linear's logical weight (`0` when unavailable). Quantized linears keep a logical `weight`."""
    w = getattr(mod, "weight", None)
    if w is not None and getattr(w, "ndim", 0) == 2:
        return int(w.shape[0])
    return 0

def _tp_local_attn_dims(layer: nn.Module, text_cfg: Any, tp_size: int, q_out_mult: int) -> Tuple[int, int]:
    """Return `(q_local, kv_local)` output columns of the TP-local `q` (or fused `qkv`) and `k`/`v` projections.

    Actual constructed module shapes win (handles gated-attention `q || gate` fusion, TP sharding, and any head layout);
    the config formula is only a fallback.
    """
    sa = getattr(layer, "self_attn", None)
    hd = _to_int(getattr(text_cfg, "head_dim", None)) or 0
    n_kv = _to_int(getattr(text_cfg, "num_key_value_heads", None)) or 0
    n_h = _to_int(getattr(text_cfg, "num_attention_heads", None)) or 0
    tp = max(1, int(tp_size))
    kv_cfg = (max(1, n_kv // tp) * hd) if (hd and n_kv) else 0
    q_cfg = ((n_h * hd * int(q_out_mult)) // tp) if (hd and n_h) else 0

    def _rows(name: str) -> int:
        return _module_out_rows(getattr(sa, name, None)) if sa is not None else 0

    if sa is not None and hasattr(sa, "qkv_proj"):
        total = _rows("qkv_proj")
        idx_fused = (
            int(getattr(sa, "index_qk_size", 0) or 0)
            if getattr(sa, "fuse_indexer_projection", False)
            else 0
        )
        if total and kv_cfg and total - idx_fused - 2 * kv_cfg > 0:
            return total - idx_fused - 2 * kv_cfg, kv_cfg
        return q_cfg, kv_cfg
    q_rows, k_rows = _rows("q_proj"), _rows("k_proj")
    return (q_rows or q_cfg), (k_rows or kv_cfg)

def _tp_local_gdn_dims(text_cfg: Any, tp_size: int) -> Tuple[int, int, int]:
    """Return `(key_dim, val_dim, nv_local)` for `QwenGatedDeltaNet` projections."""
    tp = max(1, int(tp_size))
    key_dim = (int(text_cfg.linear_num_key_heads) * int(text_cfg.linear_key_head_dim)) // tp
    val_dim = (int(text_cfg.linear_num_value_heads) * int(text_cfg.linear_value_head_dim)) // tp
    nv_local = int(text_cfg.linear_num_value_heads) // tp
    return key_dim, val_dim, nv_local

def attach_or_update_qwen4_layer_loras(
    layer: nn.Module,
    tensors: Dict[str, torch.Tensor],
    *,
    layer_idx: int,
    rcfg: VllmLoopNextRuntimeConfig,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    tp_rank: int,
    tp_size: int,
    dtype: torch.dtype,
    device: torch.device,
    text_cfg,
) -> int:
    """Attach or in-place update pre-folded `SlicedLoRALinear`s on either fused vLLM or split projections."""
    attached = 0
    pfx = f"layers.{layer_idx}"
    is_row_tp = tp_size > 1

    def _fold(
        subkey: str,
        shard_mode: str,
        *,
        col_blocks: Optional[Sequence[int]] = None,
        num_heads: Optional[int] = None,
    ):
        pair = fold_lora_pair_tp(
            tensors,
            f"{pfx}.{subkey}",
            lora_alpha=rcfg.lora_alpha,
            p_idx=p_idx,
            rem_idx=rem_idx,
            per_pass=rcfg.per_pass_conditioning and p_idx is not None,
            max_trained_slot=rcfg.max_trained_slot,
            tp_rank=tp_rank,
            tp_size=tp_size,
            shard_mode=shard_mode,
            dtype=dtype,
            col_blocks=col_blocks,
            num_heads=num_heads,
        )
        return (pair[0].to(device), pair[1].to(device)) if pair is not None else None

    def _install(parent: nn.Module, attr: str, slices, row_allreduce: bool = False):
        nonlocal attached
        if not slices:
            return
        cur = getattr(parent, attr)
        if isinstance(cur, SlicedLoRALinear):
            cur.update_slices_(slices, allow_partial=True)
        else:
            setattr(
                parent,
                attr,
                SlicedLoRALinear(
                    cur,
                    slices,
                    fp32_eval=rcfg.fp32_lora_eval,
                    all_reduce_rank_hidden=row_allreduce,
                ),
            )
        attached += len(slices)

    # 1. Attention / GDN projections (supports both vLLM fused `in_proj_qkvz`/`qkv_proj` and split linears!)
    if hasattr(layer, "linear_attn"):
        la = layer.linear_attn
        key_dim, val_dim, nv_local = _tp_local_gdn_dims(text_cfg, tp_size)
        qkv_local = 2 * key_dim + val_dim

        k_all = int(text_cfg.linear_num_key_heads) * int(text_cfg.linear_key_head_dim)
        v_all = int(text_cfg.linear_num_value_heads) * int(text_cfg.linear_value_head_dim)
        p_qkv = _fold("linear_attn.in_proj_qkv", "col", col_blocks=(k_all, k_all, v_all))
        p_z = _fold("linear_attn.in_proj_z", "col")
        if hasattr(la, "in_proj_qkvz"):
            sl = []
            if p_qkv is not None:
                sl.append((0, qkv_local, p_qkv[0], p_qkv[1]))
            if p_z is not None:
                sl.append((qkv_local, qkv_local + val_dim, p_z[0], p_z[1]))
            _install(la, "in_proj_qkvz", sl)
        else:
            if p_qkv is not None:
                _install(la, "in_proj_qkv", [(0, qkv_local, p_qkv[0], p_qkv[1])])
            if p_z is not None:
                _install(la, "in_proj_z", [(0, val_dim, p_z[0], p_z[1])])

        p_b = _fold("linear_attn.in_proj_b", "col")
        p_a = _fold("linear_attn.in_proj_a", "col")
        if hasattr(la, "in_proj_ba"):
            sl_ba = []
            if p_b is not None:
                sl_ba.append((0, nv_local, p_b[0], p_b[1]))
            if p_a is not None:
                sl_ba.append((nv_local, 2 * nv_local, p_a[0], p_a[1]))
            _install(la, "in_proj_ba", sl_ba)
        else:
            if p_b is not None:
                _install(la, "in_proj_b", [(0, nv_local, p_b[0], p_b[1])])
            if p_a is not None:
                _install(la, "in_proj_a", [(0, nv_local, p_a[0], p_a[1])])

        p_out = _fold("linear_attn.out_proj", "row")
        if p_out is not None:
            out_rows = _module_out_rows(getattr(la, "out_proj", None)) or rcfg.hidden_size
            _install(la, "out_proj", [(0, out_rows, p_out[0], p_out[1])], row_allreduce=is_row_tp)
    else:
        sa = layer.self_attn
        q_out_mult = _to_int(_env_str("VLLM_LOOPED_Q_OUT_MULT")) or FAMILY_SPECS.get(rcfg.model_family, FAMILY_SPECS["qwen4_exp"]).default_q_out_mult
        q_local, kv_local = _tp_local_attn_dims(layer, text_cfg, tp_size, q_out_mult)

        n_kv_heads = _to_int(getattr(text_cfg, "num_key_value_heads", None))
        pq = _fold("self_attn.q_proj", "col")
        pk = _fold("self_attn.k_proj", "col", num_heads=n_kv_heads)
        pv = _fold("self_attn.v_proj", "col", num_heads=n_kv_heads)
        pi = _fold("self_attn.indexer.index_qk_proj", "none") if getattr(sa, "indexer", None) is not None else None
        fused_idx = bool(getattr(sa, "fuse_indexer_projection", False))
        idx_fused_sz = int(getattr(sa, "index_qk_size", 0) or 0) if fused_idx else 0
        if hasattr(sa, "qkv_proj"):
            sl_qkv = []
            if pq is not None:
                sl_qkv.append((0, q_local, pq[0], pq[1]))
            if pk is not None:
                sl_qkv.append((q_local, q_local + kv_local, pk[0], pk[1]))
            if pv is not None:
                sl_qkv.append((q_local + kv_local, q_local + 2 * kv_local, pv[0], pv[1]))
            if fused_idx and pi is not None and idx_fused_sz > 0:
                sl_qkv.append((q_local + 2 * kv_local, q_local + 2 * kv_local + idx_fused_sz, pi[0], pi[1]))
            _install(sa, "qkv_proj", sl_qkv)
        else:
            if pq is not None:
                _install(sa, "q_proj", [(0, q_local, pq[0], pq[1])])
            if pk is not None:
                _install(sa, "k_proj", [(0, kv_local, pk[0], pk[1])])
            if pv is not None:
                _install(sa, "v_proj", [(0, kv_local, pv[0], pv[1])])

        po = _fold("self_attn.o_proj", "row")
        if po is not None:
            o_rows = _module_out_rows(getattr(sa, "o_proj", None)) or rcfg.hidden_size
            _install(sa, "o_proj", [(0, o_rows, po[0], po[1])], row_allreduce=is_row_tp)

        if not fused_idx and getattr(sa, "indexer", None) is not None and pi is not None and hasattr(sa.indexer, "index_qk_proj"):
            idx_cfg = (
                ((_to_int(getattr(text_cfg, "indexer_n_heads", None)) or 0) + (_to_int(getattr(text_cfg, "indexer_kv_heads", None)) or 0))
                * (_to_int(getattr(text_cfg, "indexer_head_dim", None)) or 0)
            )
            idx_out = _module_out_rows(getattr(sa.indexer, "index_qk_proj", None)) or idx_cfg
            _install(sa.indexer, "index_qk_proj", [(0, idx_out, pi[0], pi[1])])

    # 2. Shared Expert MLP (`gate_up_proj` fused in vLLM OR split `gate_proj`, `up_proj`); optional for pure-MoE families.
    sh = getattr(layer.mlp, "shared_expert", None)
    if sh is not None:
        sh_inter_cfg = _to_int(getattr(text_cfg, "shared_expert_intermediate_size", None)) or 0
        sh_inter_local = 0
        if hasattr(sh, "gate_up_proj"):
            rows = _module_out_rows(getattr(sh, "gate_up_proj", None))
            sh_inter_local = (rows // 2) if rows else (sh_inter_cfg // max(1, tp_size))
        else:
            sh_inter_local = _module_out_rows(getattr(sh, "gate_proj", None)) or (sh_inter_cfg // max(1, tp_size))
        pg = _fold("mlp.shared_expert.gate_proj", "col")
        pu = _fold("mlp.shared_expert.up_proj", "col")
        pd = _fold("mlp.shared_expert.down_proj", "row")
        if hasattr(sh, "gate_up_proj"):
            sl_gu = []
            if pg is not None:
                sl_gu.append((0, sh_inter_local, pg[0], pg[1]))
            if pu is not None:
                sl_gu.append((sh_inter_local, 2 * sh_inter_local, pu[0], pu[1]))
            _install(sh, "gate_up_proj", sl_gu)
        else:
            if pg is not None:
                _install(sh, "gate_proj", [(0, sh_inter_local, pg[0], pg[1])])
            if pu is not None:
                _install(sh, "up_proj", [(0, sh_inter_local, pu[0], pu[1])])
        if pd is not None:
            dn_rows = _module_out_rows(getattr(sh, "down_proj", None)) or rcfg.hidden_size
            _install(sh, "down_proj", [(0, dn_rows, pd[0], pd[1])], row_allreduce=is_row_tp)

    # 3. MoE Router LoRA (`mlp.gate.lora_proj` in v1 or `mlp.gate` in v3; replicated across TP)
    pr = _fold("mlp.gate.lora_proj", "none")
    if pr is None:
        pr = _fold("mlp.gate", "none")
    if pr is not None and hasattr(layer.mlp, "gate"):
        cur_gate = layer.mlp.gate
        n_exp = _module_out_rows(cur_gate) or _to_int(getattr(text_cfg, "num_experts", None)) or _module_out_rows(
            getattr(cur_gate, "lora_linear", None)
        ) or _to_int(getattr(cur_gate, "num_experts", None)) or int(pr[1].shape[-1])
        r_slices = [(0, int(n_exp), pr[0], pr[1])]
        if isinstance(cur_gate, SlicedTopKRouter):
            cur_gate.lora_linear.update_slices_(r_slices, allow_partial=True)
            attached += 1
        elif hasattr(cur_gate, "top_k") and hasattr(cur_gate, "norm_topk_prob"):
            lin = nn.Linear(
                int(cur_gate.hidden_dim),
                int(cur_gate.num_experts),
                bias=False,
                device=cur_gate.weight.device,
                dtype=cur_gate.weight.dtype,
            )
            lin.weight = cur_gate.weight
            layer.mlp.gate = SlicedTopKRouter(
                cur_gate,
                SlicedLoRALinear(lin, r_slices, fp32_eval=rcfg.fp32_lora_eval),
            )
            attached += 1
        else:
            _install(layer.mlp, "gate", r_slices)
            exp = getattr(layer.mlp, "experts", None)
            if exp is not None and hasattr(exp, "gate"):
                exp.gate = layer.mlp.gate
                if hasattr(exp, "_fse_fuse_gate"):
                    exp._fse_fuse_gate = False
                if hasattr(exp, "_combined_gate_weight"):
                    exp._combined_gate_weight = None

    return attached

class LoopedQwen4ExpController(nn.Module):
    """Portable recurrent controller wrapping any vLLM or PyTorch `qwen4_exp` / `qwen4_moe` backbone's decoder layers.

    Works identically with:
      * Upstream `vllm.models.qwen4_exp` / `vllm.models.qwen4_moe` (on H200 / 3090 Docker)
      * Standalone PyTorch `Qwen4ExpTextModel` (for CPU/3090 parity tests without requiring full vLLM runtime)

    All geometry (`hidden_size`, `hc_count`, `core_start`, `core_end`, `mixer_layers`, ...) is taken from `rcfg`, which
    `resolve_vllm_loop_config` / `from_model_config` derive from the served model config + loop checkpoint metadata.
    """

    def __init__(
        self,
        *,
        base_layers: nn.ModuleList,
        extra_pass_layers: List[nn.ModuleList],  # len = max_passes - 1, each len = (core_end - core_start)
        final_mixer: Optional[nn.Module],
        rcfg: VllmLoopNextRuntimeConfig,
        text_cfg,
        tp_rank: int = 0,
        tp_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = torch.device("cpu"),
        defer_ckpt_load: bool = False,
    ) -> None:
        super().__init__()
        self.base_layers = base_layers
        self.extra_pass_layers = nn.ModuleList(extra_pass_layers)
        self.final_mixer = final_mixer if final_mixer is not None else nn.Identity()
        self.rcfg = rcfg
        self.text_cfg = text_cfg
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.dtype = dtype
        self.device = device

        n_layers = len(self.base_layers)
        self.n_layers = n_layers
        if rcfg.num_hidden_layers is None:
            rcfg.num_hidden_layers = n_layers
        if not (0 < int(rcfg.core_start) < int(rcfg.core_end) <= n_layers):
            raise ValueError(
                f"Invalid loop geometry for {n_layers}-layer trunk: require 0 < core_start < core_end <= {n_layers} "
                f"(got core=[{rcfg.core_start}, {rcfg.core_end})); set VLLM_LOOPED_CORE_START/VLLM_LOOPED_CORE_END or pass --preset."
            )
        for lid in rcfg.mixer_layers:
            if not (int(rcfg.core_start) <= int(lid) < int(rcfg.core_end)):
                raise ValueError(f"mixer layer {lid} outside core [{rcfg.core_start}, {rcfg.core_end})")
        if n_layers:
            gate_in = getattr(getattr(getattr(self.base_layers[0], "mlp", None), "gate", None), "hidden_dim", None)
            if gate_in is not None and int(gate_in) != int(rcfg.hidden_size):
                raise ValueError(
                    f"LoopNextRuntimeConfig hidden_size={rcfg.hidden_size} != model router input dim={int(gate_in)} "
                    f"({n_layers}-layer {rcfg.model_family} trunk)."
                )

        n_extra = len(self.extra_pass_layers)
        self.entries = nn.ModuleList(
            [
                PreFoldedFourStreamEntry(
                    rcfg.hc_count,
                    rcfg.hidden_size,
                    rcfg.entry_rank,
                    s_hat_mode=rcfg.s_hat_mode,
                ).to(device)
                for _ in range(n_extra)
            ]
        )
        self.mixers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        str(lid): PreFoldedGroupedCrossPassMixer(rcfg.hc_count, rcfg.hidden_size, rcfg.mixer_rank).to(device)
                        for lid in rcfg.mixer_layers
                    }
                )
                for _ in range(n_extra)
            ]
        )

        for p_idx, pass_layers in enumerate(self.extra_pass_layers):
            for offset, dst_layer in enumerate(pass_layers):
                src_layer = self.base_layers[rcfg.core_start + offset]
                share_qwen4_decoder_layer_weights(dst_layer, src_layer)

        if rcfg.ckpt_path and not defer_ckpt_load:
            self.reload_loop_adapter_inplace(rcfg.ckpt_path, num_passes=rcfg.num_passes, cd_omega=rcfg.loop_cd_omega)

    @classmethod
    def from_model_config(
        cls,
        hf_cfg: Any,
        *,
        base_layers: nn.ModuleList,
        extra_pass_layers: List[nn.ModuleList],
        final_mixer: Optional[nn.Module],
        text_cfg: Any,
        model_family: Optional[str] = None,
        tp_rank: int = 0,
        tp_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = torch.device("cpu"),
        defer_ckpt_load: bool = False,
        **rcfg_overrides: Any,
    ) -> "LoopedQwen4ExpController":
        """Build a controller whose `VllmLoopNextRuntimeConfig` is resolved from the served model config / checkpoint metadata."""
        rcfg = resolve_vllm_loop_config(hf_cfg, model_family=model_family)
        for k, v in rcfg_overrides.items():
            if v is not None and hasattr(rcfg, k):
                setattr(rcfg, k, v)
        return cls(
            base_layers=base_layers,
            extra_pass_layers=extra_pass_layers,
            final_mixer=final_mixer,
            rcfg=rcfg,
            text_cfg=text_cfg,
            tp_rank=tp_rank,
            tp_size=tp_size,
            dtype=dtype,
            device=device,
            defer_ckpt_load=defer_ckpt_load,
        )

    @property
    def geometry(self) -> Dict[str, Any]:
        return self.rcfg.geometry

    def _absorb_ckpt_geometry(self, lc_d: Dict[str, Any]) -> None:
        """Validate fixed geometry against checkpoint metadata and refresh scalar knobs that are safe to hot-swap."""
        ck_hd = _to_int(lc_d.get("hidden_size"))
        ck_hc = _to_int(lc_d.get("hc_count"))
        if ck_hd is not None and ck_hd != int(self.rcfg.hidden_size):
            raise ValueError(
                f"Loop checkpoint hidden_size={ck_hd} != served model hidden_size={self.rcfg.hidden_size}; "
                "refusing to load a mismatched adapter."
            )
        if ck_hc is not None and ck_hc != int(self.rcfg.hc_count):
            raise ValueError(f"Loop checkpoint hc_count={ck_hc} != served model hc_count={self.rcfg.hc_count}; refusing to load.")
        cs, ce = _to_int(lc_d.get("core_start")), _to_int(lc_d.get("core_end"))
        if cs is not None and ce is not None and (cs, ce) != (int(self.rcfg.core_start), int(self.rcfg.core_end)):
            msg = (
                f"Loop checkpoint core=[{cs}, {ce}) != controller core=[{self.rcfg.core_start}, {self.rcfg.core_end}); "
                "extra-pass layer stacks were built for the served geometry."
            )
            if _env_str("VLLM_LOOPED_STRICT_GEOMETRY").lower() not in ("0", "false", "no", "off"):
                raise ValueError(msg + " (set VLLM_LOOPED_STRICT_GEOMETRY=0 to ignore)")
            print(f"[vllm_looped_qwen4_exp: WARN] {msg}", flush=True)
        ml = lc_d.get("mixer_layers")
        if ml is not None and not isinstance(ml, str):
            ml_t = tuple(int(x) for x in ml)
            if set(ml_t) != set(int(x) for x in self.rcfg.mixer_layers):
                print(
                    f"[vllm_looped_qwen4_exp: WARN] ckpt mixer_layers={ml_t} != controller mixer_layers={tuple(self.rcfg.mixer_layers)}; "
                    "only the intersection will be loaded.",
                    flush=True,
                )
        for key in ("coda_lora_layers", "coda_lora_rank", "coda_gate_lora_rank", "gate_lora_rank"):
            v = _to_int(lc_d.get(key))
            if v is not None:
                setattr(self.rcfg, key, v)
        if lc_d.get("lora_alpha") is not None:
            self.rcfg.lora_alpha = float(lc_d["lora_alpha"])

    @torch.no_grad()
    def reload_loop_adapter_inplace(
        self,
        ckpt_or_tensors: str | Path | Dict[str, torch.Tensor],
        *,
        num_passes: Optional[int] = None,
        cd_omega: Optional[float] = None,
    ) -> int:
        """Hot-swap or RLVR-sync the loop adapter in `<5 ms` via fixed-address `.copy_()`."""
        if num_passes is not None:
            self.rcfg.num_passes = int(num_passes)
        if cd_omega is not None:
            self.rcfg.loop_cd_omega = float(cd_omega)

        if isinstance(ckpt_or_tensors, (str, Path)):
            resolved_p, meta_p = resolve_vllm_ckpt_spec(str(ckpt_or_tensors))
            if meta_p and meta_p.is_file():
                meta_d = json.loads(meta_p.read_text(encoding="utf-8"))
                lc_d = meta_d.get("loop_config", meta_d)
                self._absorb_ckpt_geometry(lc_d)
                env_drms = _env_str("VLLM_LOOPED_DELTA_RMS_MATCH")
                if not env_drms:
                    self.rcfg.delta_rms_match = bool(lc_d.get("delta_rms_match", False))
            raw_tensors = st_torch.load_file(str(resolved_p or ckpt_or_tensors), device="cpu")
        else:
            raw_tensors = ckpt_or_tensors
        tensors = _normalize_vllm_ckpt_tensors(raw_tensors, self.rcfg)
        T = 1 if self.rcfg.control_t1 else self.rcfg.num_passes
        total_attached = 0

        for layer_list in (self.base_layers, *self.extra_pass_layers):
            for layer in layer_list:
                for mod in layer.modules():
                    if isinstance(mod, SlicedLoRALinear):
                        mod.zero_slices_()

        if self.rcfg.control_t1:
            # Single-pass LoRA control (`n_layers` layers total): attach Core LoRAs (p_idx=0, rem_idx=0)
            # directly onto base_layers[core_start..core_end-1] with zero inter-pass state mixing!
            for lid in range(self.rcfg.core_start, self.rcfg.core_end):
                total_attached += attach_or_update_qwen4_layer_loras(
                    self.base_layers[lid],
                    tensors,
                    layer_idx=lid,
                    rcfg=self.rcfg,
                    p_idx=0,
                    rem_idx=0,
                    tp_rank=self.tp_rank,
                    tp_size=self.tp_size,
                    dtype=self.dtype,
                    device=self.device,
                    text_cfg=self.text_cfg,
                )
        else:
            for p in range(1, min(T, len(self.extra_pass_layers) + 1)):
                p_idx = p - 1
                rem_idx = T - 1 - p
                self.entries[p_idx].load_from_ckpt(
                    tensors,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    per_pass=self.rcfg.per_pass_conditioning,
                    max_trained_slot=self.rcfg.max_trained_slot,
                    delta_rms_match=self.rcfg.delta_rms_match,
                )
                for lid in self.rcfg.mixer_layers:
                    if f"cross_pass_mixers.{lid}.norm.weight" not in tensors:
                        print(f"[vllm_looped_qwen4_exp: WARN] ckpt lacks cross_pass_mixers.{lid}.*; skipping mixer", flush=True)
                        continue
                    self.mixers[p_idx][str(lid)].load_from_ckpt(
                        tensors,
                        layer_idx=lid,
                        p_idx=p_idx,
                        rem_idx=rem_idx,
                        per_pass=self.rcfg.per_pass_conditioning,
                        max_trained_slot=self.rcfg.max_trained_slot,
                        delta_rms_match=self.rcfg.delta_rms_match,
                    )
                for offset, layer in enumerate(self.extra_pass_layers[p_idx]):
                    lid = self.rcfg.core_start + offset
                    total_attached += attach_or_update_qwen4_layer_loras(
                        layer,
                        tensors,
                        layer_idx=lid,
                        rcfg=self.rcfg,
                        p_idx=p_idx,
                        rem_idx=rem_idx,
                        tp_rank=self.tp_rank,
                        tp_size=self.tp_size,
                        dtype=self.dtype,
                        device=self.device,
                        text_cfg=self.text_cfg,
                    )

        coda_end = min(self.n_layers, self.rcfg.core_end + self.rcfg.coda_lora_layers)
        if (T > 1 or self.rcfg.control_t1) and (self.rcfg.coda_lora_rank > 0 or self.rcfg.coda_gate_lora_rank > 0):
            for lid in range(self.rcfg.core_end, coda_end):
                total_attached += attach_or_update_qwen4_layer_loras(
                    self.base_layers[lid],
                    tensors,
                    layer_idx=lid,
                    rcfg=self.rcfg,
                    p_idx=None,
                    rem_idx=None,
                    tp_rank=self.tp_rank,
                    tp_size=self.tp_size,
                    dtype=self.dtype,
                    device=self.device,
                    text_cfg=self.text_cfg,
                )

        return total_attached

    def run_recurrent_trunk(
        self,
        stream_h: torch.Tensor,  # [N, 4 * D] or [B, S, 4 * D] post-embed repeat
        layer_runner,  # Callable[(layer: nn.Module, stream_h: torch.Tensor, layer_idx: int) -> torch.Tensor]
        *,
        apply_loop_cd: bool = True,
    ) -> torch.Tensor:
        T = self.rcfg.num_passes
        n_layers = len(self.base_layers)
        mixer_set = set(self.rcfg.mixer_layers)
        is_core_exit = self.rcfg.mixer_source == "core_exit"

        # Prelude `0 .. core_start - 1`
        for lid in range(self.rcfg.core_start):
            stream_h = layer_runner(self.base_layers[lid], stream_h, lid)

        anchor_h = stream_h
        prev_taps: Dict[int, torch.Tensor] = {}

        # Core Pass 0 (`core_start .. core_end - 1`, unmodified base layers!)
        for lid in range(self.rcfg.core_start, self.rcfg.core_end):
            if not is_core_exit and T > 1 and lid in mixer_set:
                prev_taps[lid] = stream_h
            stream_h = layer_runner(self.base_layers[lid], stream_h, lid)

        if T == 1:
            for lid in range(self.rcfg.core_end, n_layers):
                stream_h = layer_runner(self.base_layers[lid], stream_h, lid)
            return self.final_mixer(stream_h)

        s_0 = stream_h
        s_prev = s_0
        s_penultimate = s_0

        # Extra Core Passes `p = 1 .. T - 1`
        for p in range(1, T):
            p_idx = p - 1
            if p == T - 1:
                s_penultimate = s_prev
            h_cur = self.entries[p_idx](anchor_h, s_prev)
            next_taps: Dict[int, torch.Tensor] = {}
            pass_layers = self.extra_pass_layers[p_idx]

            for offset in range(self.rcfg.core_end - self.rcfg.core_start):
                lid = self.rcfg.core_start + offset
                if lid in mixer_set:
                    m_in = s_prev if is_core_exit else prev_taps[lid]
                    if not is_core_exit and p < T - 1:
                        next_taps[lid] = h_cur
                    h_cur = self.mixers[p_idx][str(lid)](h_cur, m_in)
                h_cur = layer_runner(pass_layers[offset], h_cur, lid)

            prev_taps = next_taps
            s_prev = h_cur

        coda_in = s_prev
        omega = self.rcfg.loop_cd_omega
        if apply_loop_cd and omega != 0.0 and T >= 2:
            ref_s = s_0 if self.rcfg.loop_cd_ref == "first" else s_penultimate
            orig_dt = coda_in.dtype
            if self.rcfg.loop_cd_rms_mode == "global":
                mf_flat = coda_in.float()
                rf_flat = ref_s.float()
                ext_flat = mf_flat + float(omega) * (mf_flat - rf_flat)
                if self.rcfg.loop_cd_rms_match:
                    ext_flat = rms_match_fp32(ext_flat, mf_flat)
                coda_in = ext_flat.to(orig_dt)
            else:
                mf = coda_in.reshape(*coda_in.shape[:-1], self.rcfg.hc_count, self.rcfg.hidden_size).float()
                rf = ref_s.reshape(*ref_s.shape[:-1], self.rcfg.hc_count, self.rcfg.hidden_size).float()
                ext = mf + float(omega) * (mf - rf)
                if self.rcfg.loop_cd_rms_match:
                    ext = rms_match_fp32(ext, mf)
                coda_in = ext.flatten(-2).to(orig_dt)

        # Coda `core_end .. n_layers - 1`
        stream_h = coda_in
        for lid in range(self.rcfg.core_end, n_layers):
            stream_h = layer_runner(self.base_layers[lid], stream_h, lid)
        return self.final_mixer(stream_h)

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------
# Lazy vLLM base-module import & Looped class generation (never crashes without vLLM)
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------

def _is_rocm() -> bool:
    try:
        from vllm.platforms import current_platform

        return bool(current_platform.is_rocm())
    except Exception:
        return False

def _import_vllm_family_module(family: str):
    """Import the vLLM base implementation for `family` (platform-specific `vllm.models.<f>.{nvidia,amd}.model` first,
    then `vllm.models.<f>.model`, then the legacy `vllm.model_executor.models.<f>`)."""
    spec = FAMILY_SPECS[family]
    sub = "amd" if _is_rocm() else "nvidia"
    other = "nvidia" if sub == "amd" else "amd"
    ordered: List[str] = []
    for modname in spec.vllm_modules:
        if modname.startswith("vllm.models."):
            ordered.append(f"{modname}.{sub}.model")
            ordered.append(f"{modname}.{other}.model")
            ordered.append(f"{modname}.model")
        else:
            ordered.append(modname)
    last_exc: Optional[BaseException] = None
    for modname in ordered:
        try:
            return importlib.import_module(modname)
        except Exception as exc:  # pragma: no cover - depends on the installed vLLM build
            last_exc = exc
    raise ImportError(f"Could not import any vLLM module for {family}: {ordered}") from last_exc

def _import_vllm_qwen4_exp_module():
    """Import real `vLLM 0.34+` `vllm.models.qwen4_exp.{nvidia,amd}.model` or fallback `vllm.model_executor.models.qwen4_exp`."""
    try:
        return _import_vllm_family_module("qwen4_exp")
    except Exception:
        from vllm.model_executor.models import qwen4_exp as vllm_q4  # type: ignore

        return vllm_q4

def _import_vllm_qwen4_moe_module():
    """Import vLLM `vllm.models.qwen4_moe.{nvidia,amd}.model` or fallback `vllm.model_executor.models.qwen4_moe`."""
    try:
        return _import_vllm_family_module("qwen4_moe")
    except Exception:
        from vllm.model_executor.models import qwen4_moe as vllm_q4m  # type: ignore

        return vllm_q4m

def _find_decoder_layer_cls(vllm_mod: Any, names: Sequence[str]) -> Optional[type]:
    for n in names:
        cls = getattr(vllm_mod, n, None)
        if isinstance(cls, type):
            return cls
    cands = []
    for n in dir(vllm_mod):
        obj = getattr(vllm_mod, n, None)
        if isinstance(obj, type) and n.endswith("DecoderLayer"):
            try:
                if "prefix" in inspect.signature(obj.__init__).parameters:
                    cands.append(obj)
            except (TypeError, ValueError):
                pass
    if len(cands) == 1:
        return cands[0]
    text_cands = [c for c in cands if "Text" in c.__name__]
    return text_cands[0] if len(text_cands) == 1 else None

def _define_looped_classes(family: str):
    """Generate `(Looped{P}ForCausalLM, Looped{P}ForConditionalGeneration)` for `family` or `(None, None)` without vLLM."""
    spec = FAMILY_SPECS[family]
    try:
        from vllm.config import VllmConfig  # noqa: F401
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper

        vllm_mod = _import_vllm_family_module(family)
    except Exception as exc:  # vLLM not installed (macOS / CPU CI) or family unsupported by this vLLM build
        if _env_str("VLLM_LOOPED_VERBOSE"):
            print(f"[vllm_looped_qwen4_exp:{family}] vLLM base unavailable ({exc!r}); looped classes stay None", flush=True)
        return None, None

    BaseCausalLM = (
        getattr(vllm_mod, f"{spec.class_prefix}ForCausalLM", None)
        or getattr(vllm_mod, f"{spec.class_prefix}ForCausalLMBase", None)
        or getattr(vllm_mod, "Qwen4ExpForCausalLM", None)
    )
    BaseCondGen = (
        getattr(vllm_mod, f"{spec.class_prefix}ForConditionalGeneration", None)
        or getattr(vllm_mod, "Qwen4ExpForConditionalGeneration", None)
    )
    DecoderLayerCls = _find_decoder_layer_cls(vllm_mod, spec.decoder_layer_names)
    ignored_missing_suffixes = (
        getattr(vllm_mod, spec.ignore_missing_attr, None)
        or getattr(vllm_mod, "_QWEN4_EXP_IGNORED_MISSING_SUFFIXES", None)
    )
    if BaseCausalLM is None or DecoderLayerCls is None:
        return None, None

    def _attach_controller_to_trunk(owner: nn.Module, trunk: nn.Module, vllm_config: VllmConfig, prefix: str) -> None:
        hf_cfg = vllm_config.model_config.hf_config
        text_cfg = vllm_config.model_config.hf_text_config
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        # Geometry (`hidden_size`, `hc_count`, `core_start`, `core_end`, `mixer_layers`, ...) comes from the served model
        # config + loop checkpoint metadata — 48L/2560-d Flash-Next and 40L/2048-d Qwen4-35B-A3B both work unchanged.
        rcfg = resolve_vllm_loop_config(hf_cfg, model_family=family)
        n_layers = len(trunk.layers)
        cfg_hidden = _to_int(getattr(text_cfg, "hidden_size", None))
        if cfg_hidden is not None and cfg_hidden != int(rcfg.hidden_size):
            raise ValueError(
                f"VllmLoopNextRuntimeConfig hidden_size={rcfg.hidden_size} != served model hidden_size={cfg_hidden}; "
                "check VLLM_LOOPED_HIDDEN_SIZE / checkpoint metadata."
            )
        if not (0 < rcfg.core_start < rcfg.core_end <= n_layers):
            raise ValueError(
                f"Loop geometry core=[{rcfg.core_start}, {rcfg.core_end}) invalid for {n_layers}-layer {spec.class_prefix} trunk "
                f"(set VLLM_LOOPED_CORE_START / VLLM_LOOPED_CORE_END, e.g. 12/28 for the 40L Qwen4-35B-A3B)."
            )
        rcfg.num_hidden_layers = n_layers

        layer_sig = inspect.signature(DecoderLayerCls.__init__)
        try:
            from vllm.model_executor.models import qwen3_next as _qwen3_next_mod
        except Exception:
            _qwen3_next_mod = None

        n_extra = max(1, rcfg.num_passes - 1) if rcfg.num_passes > 1 else 0
        extra_lists: List[nn.ModuleList] = []
        for p in range(1, n_extra + 1):
            pass_tag = chr(ord("a") + p)
            pass_layers = nn.ModuleList()
            for lid in range(rcfg.core_start, rcfg.core_end):
                extra_prefix = f"{prefix}.loop_pass_{pass_tag}.layers.{lid}"
                lkw: Dict[str, Any] = {"prefix": extra_prefix}
                if "vllm_config" in layer_sig.parameters:
                    lkw["vllm_config"] = vllm_config
                if "config" in layer_sig.parameters:
                    lkw["config"] = getattr(trunk, "config", text_cfg)
                if "layer_idx" in layer_sig.parameters:
                    lkw["layer_idx"] = lid
                if "layer_type" in layer_sig.parameters:
                    ltypes = getattr(text_cfg, "layer_types", None)
                    src_ltype = getattr(trunk.layers[lid], "layer_type", None)
                    if ltypes is not None:
                        lkw["layer_type"] = ltypes[lid]
                    elif src_ltype is not None:
                        lkw["layer_type"] = src_ltype
                if "topk_indices_buffer" in layer_sig.parameters:
                    lkw["topk_indices_buffer"] = getattr(trunk, "topk_indices_buffer", None)

                src_experts = getattr(getattr(trunk.layers[lid], "mlp", None), "experts", None)
                reuse_runner = (
                    _qwen3_next_mod is not None
                    and hasattr(_qwen3_next_mod, "FusedMoEFactory")
                    and src_experts is not None
                    and hasattr(src_experts, "routed_experts")
                    and hasattr(src_experts, "router")
                    and hasattr(src_experts, "moe_config")
                )
                if reuse_runner:
                    orig_factory = _qwen3_next_mod.FusedMoEFactory

                    def _shared_moe_factory(*_a, _se=src_experts, **f_kw):
                        return type(_se)(
                            layer_name=f_kw["prefix"],
                            moe_config=_se.moe_config,
                            router=_se.router,
                            routed_experts=_se.routed_experts,
                            enable_dbo=_se.enable_dbo,
                            gate=f_kw.get("gate"),
                            shared_experts=f_kw.get("shared_experts"),
                            shared_expert_gate=f_kw.get("shared_expert_gate"),
                            routed_input_transform=_se.routed_input_transform,
                            routed_output_transform=_se.routed_output_transform,
                            routed_scaling_factor=_se.routed_scaling_factor,
                        )

                    _qwen3_next_mod.FusedMoEFactory = _shared_moe_factory
                    try:
                        dst_layer = DecoderLayerCls(**lkw)
                    finally:
                        _qwen3_next_mod.FusedMoEFactory = orig_factory
                else:
                    dst_layer = DecoderLayerCls(**lkw)

                # Share multi-GiB expert buffers immediately one layer at a time so 1x H200 never spikes +40 GiB!
                share_qwen4_decoder_layer_weights(dst_layer, trunk.layers[lid])
                pass_layers.append(dst_layer)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            extra_lists.append(pass_layers)

        dev = next(trunk.parameters()).device
        dt = vllm_config.model_config.dtype
        final_mixer = getattr(trunk, "hyper_connection_mixer", None)
        # Defer ckpt attachment until AFTER load_weights() so base parameter qualnames stay intact during loading!
        ctrl = LoopedQwen4ExpController(
            base_layers=trunk.layers,
            extra_pass_layers=extra_lists,
            final_mixer=final_mixer,
            rcfg=rcfg,
            text_cfg=text_cfg,
            tp_rank=tp_rank,
            tp_size=tp_size,
            dtype=dt,
            device=dev,
            defer_ckpt_load=True,
        )
        owner.loop_controller = ctrl
        owner._loop_weights_bound = False

        orig_trunk_forward = trunk.forward
        layer_fwd_params = set(inspect.signature(trunk.layers[0].forward).parameters)
        uses_deferred_hc = "prev_block_output" in layer_fwd_params and "prev_injection" in layer_fwd_params
        has_ple_prefetch = hasattr(trunk, "_start_layer_ple_prefetch")
        has_final_mixer = final_mixer is not None

        def _call_layer_deferred(layer_mod: nn.Module, h: torch.Tensor, bo, inj, positions: torch.Tensor, ple_toks, qsl, ng_ctx):
            if uses_deferred_hc:
                return layer_mod(
                    hidden_states=h,
                    prev_block_output=bo,
                    prev_injection=inj,
                    positions=positions,
                    input_ids=ple_toks,
                    query_start_loc=qsl,
                    ngram_context=ng_ctx,
                )
            kw: Dict[str, Any] = {"positions": positions, "hidden_states": h}
            if "ple_input_ids" in layer_fwd_params:
                kw["ple_input_ids"] = ple_toks
            elif "input_ids" in layer_fwd_params:
                kw["input_ids"] = ple_toks
            out = layer_mod(**kw)
            if isinstance(out, tuple):
                if len(out) == 2 and out[1] is not None and isinstance(out[1], torch.Tensor):
                    return out[0] + out[1], None, None
                return out[0], None, None
            return out, None, None

        def _mat_hc(layer_mod: nn.Module, h: torch.Tensor, bo, inj) -> torch.Tensor:
            if bo is None or not hasattr(layer_mod, "mlp_hyper_connection"):
                return h
            return layer_mod.mlp_hyper_connection.combine(h, bo, inj)

        def patched_trunk_forward(
            input_ids: Optional[torch.Tensor],
            positions: torch.Tensor,
            intermediate_tensors=None,
            inputs_embeds: Optional[torch.Tensor] = None,
            ple_input_ids: Optional[torch.Tensor] = None,
            query_start_loc: Optional[torch.Tensor] = None,
            ngram_context: Optional[torch.Tensor] = None,
            **kwargs,
        ):
            T = ctrl.rcfg.num_passes
            if T <= 1:
                sup_params = inspect.signature(orig_trunk_forward).parameters
                fkw: Dict[str, Any] = {}
                if ple_input_ids is not None and "ple_input_ids" in sup_params:
                    fkw["ple_input_ids"] = ple_input_ids
                if "query_start_loc" in sup_params:
                    fkw["query_start_loc"] = query_start_loc
                if "ngram_context" in sup_params:
                    fkw["ngram_context"] = ngram_context
                for k, v in kwargs.items():
                    if k in sup_params:
                        fkw[k] = v
                return orig_trunk_forward(input_ids, positions, intermediate_tensors, inputs_embeds, **fkw)

            ple_toks = ple_input_ids if ple_input_ids is not None else input_ids
            if ple_toks is None and inputs_embeds is not None and hasattr(trunk, "reverse_embedding"):
                ple_toks = trunk.reverse_embedding(inputs_embeds)

            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            elif hasattr(trunk, "embed_input_ids"):
                hidden_states = trunk.embed_input_ids(input_ids)
            else:
                hidden_states = trunk.embed_tokens(input_ids)

            if hidden_states.shape[-1] == ctrl.rcfg.hidden_size and ctrl.rcfg.hc_count != 1:
                hidden_states = hidden_states.repeat(*([1] * (hidden_states.ndim - 1)), ctrl.rcfg.hc_count)

            cs, ce = ctrl.rcfg.core_start, ctrl.rcfg.core_end
            mixer_set = set(ctrl.rcfg.mixer_layers)
            is_core_exit = ctrl.rcfg.mixer_source == "core_exit"

            # 1. Prelude (`0 .. core_start - 1`) with PLE prefetch & deferred HC
            bo = None
            inj = None
            if has_ple_prefetch and cs > 0:
                trunk._start_layer_ple_prefetch(ctrl.base_layers[0], ple_toks, query_start_loc, ngram_context)
            for lid in range(cs):
                if has_ple_prefetch and lid + 1 < cs:
                    trunk._start_layer_ple_prefetch(ctrl.base_layers[lid + 1], ple_toks, query_start_loc, ngram_context)
                hidden_states, bo, inj = _call_layer_deferred(
                    ctrl.base_layers[lid], hidden_states, bo, inj, positions, ple_toks, query_start_loc, ngram_context
                )
            if cs > 0:
                hidden_states = _mat_hc(ctrl.base_layers[cs - 1], hidden_states, bo, inj)
            anchor_h = hidden_states

            # 2. Core Pass 0 (`core_start .. core_end - 1`)
            prev_taps: Dict[int, torch.Tensor] = {}
            bo = None
            inj = None
            for lid in range(cs, ce):
                if not is_core_exit and lid in mixer_set:
                    hidden_states = _mat_hc(ctrl.base_layers[lid - 1], hidden_states, bo, inj) if bo is not None else hidden_states
                    bo, inj = None, None
                    prev_taps[lid] = hidden_states
                hidden_states, bo, inj = _call_layer_deferred(
                    ctrl.base_layers[lid], hidden_states, bo, inj, positions, None, None, None
                )
            if ce > cs:
                hidden_states = _mat_hc(ctrl.base_layers[ce - 1], hidden_states, bo, inj)

            s_0 = hidden_states
            s_prev = s_0
            s_penultimate = s_0

            # 3. Extra Core Passes (`p = 1 .. T - 1`)
            for p in range(1, T):
                p_idx = p - 1
                if p == T - 1:
                    s_penultimate = s_prev
                h_cur = ctrl.entries[p_idx](anchor_h, s_prev)
                next_taps: Dict[int, torch.Tensor] = {}
                pass_layers = ctrl.extra_pass_layers[p_idx]
                bo_p = None
                inj_p = None
                for offset in range(ce - cs):
                    lid = cs + offset
                    if lid in mixer_set:
                        if bo_p is not None and offset > 0:
                            h_cur = _mat_hc(pass_layers[offset - 1], h_cur, bo_p, inj_p)
                            bo_p, inj_p = None, None
                        m_in = s_prev if is_core_exit else prev_taps[lid]
                        if not is_core_exit and p < T - 1:
                            next_taps[lid] = h_cur
                        h_cur = ctrl.mixers[p_idx][str(lid)](h_cur, m_in)
                    h_cur, bo_p, inj_p = _call_layer_deferred(
                        pass_layers[offset], h_cur, bo_p, inj_p, positions, None, None, None
                    )
                if ce > cs and bo_p is not None:
                    h_cur = _mat_hc(pass_layers[ce - cs - 1], h_cur, bo_p, inj_p)
                prev_taps = next_taps
                s_prev = h_cur

            # 4. Optional `LoopCD-Hidden`
            coda_in = s_prev
            omega = ctrl.rcfg.loop_cd_omega
            if omega != 0.0 and T >= 2:
                ref_s = s_0 if ctrl.rcfg.loop_cd_ref == "first" else s_penultimate
                orig_dt = coda_in.dtype
                if ctrl.rcfg.loop_cd_rms_mode == "global":
                    mf_flat, rf_flat = coda_in.float(), ref_s.float()
                    ext_flat = mf_flat + float(omega) * (mf_flat - rf_flat)
                    if ctrl.rcfg.loop_cd_rms_match:
                        ext_flat = rms_match_fp32(ext_flat, mf_flat)
                    coda_in = ext_flat.to(orig_dt)
                else:
                    mf = coda_in.reshape(*coda_in.shape[:-1], ctrl.rcfg.hc_count, ctrl.rcfg.hidden_size).float()
                    rf = ref_s.reshape(*ref_s.shape[:-1], ctrl.rcfg.hc_count, ctrl.rcfg.hidden_size).float()
                    ext = mf + float(omega) * (mf - rf)
                    if ctrl.rcfg.loop_cd_rms_match:
                        ext = rms_match_fp32(ext, mf)
                    coda_in = ext.flatten(-2).to(orig_dt)

            # 5. Coda (`core_end .. n_layers - 1`) + final mixer
            hidden_states = coda_in
            bo = None
            inj = None
            for lid in range(ce, len(ctrl.base_layers)):
                hidden_states, bo, inj = _call_layer_deferred(
                    ctrl.base_layers[lid], hidden_states, bo, inj, positions, None, None, None
                )
            if not has_final_mixer:
                return hidden_states
            if uses_deferred_hc and hasattr(ctrl.final_mixer, "combine_and_mix"):
                if bo is not None:
                    _, sample_h, _ = ctrl.final_mixer.combine_and_mix(hidden_states, bo, inj)
                else:
                    _, sample_h, _ = ctrl.final_mixer.mix(hidden_states)
                return sample_h
            return ctrl.final_mixer(hidden_states)

        trunk.forward = patched_trunk_forward

    def _finalize_loop_weights(owner: nn.Module, loaded: set) -> set:
        ctrl: LoopedQwen4ExpController = owner.loop_controller
        for p_idx, pass_layers in enumerate(ctrl.extra_pass_layers):
            for offset, dst_layer in enumerate(pass_layers):
                src_layer = ctrl.base_layers[ctrl.rcfg.core_start + offset]
                share_qwen4_decoder_layer_weights(dst_layer, src_layer)
        propagate_loop_pass_kv_scales(
            ctrl.base_layers,
            ctrl.extra_pass_layers,
            ctrl.rcfg.core_start,
            ctrl.rcfg.core_end,
        )
        n_attached = 0
        if ctrl.rcfg.ckpt_path and not getattr(owner, "_loop_weights_bound", False):
            n_attached = ctrl.reload_loop_adapter_inplace(
                ctrl.rcfg.ckpt_path,
                num_passes=ctrl.rcfg.num_passes,
                cd_omega=ctrl.rcfg.loop_cd_omega,
            )
            owner._loop_weights_bound = True
        # Zero-init and mark synthetic CuBLAS alignment padding shards (`input_mix_weight_down_block_inject.weight.2`)
        # created when `(hc_lowrank + hc_count) % 16 != 0` (e.g. Qwen4-35B-A3B `hc_lowrank=64, hc_count=4 -> pad_size=12`).
        for mod_name, mod in owner.named_modules():
            pad_sz = int(getattr(mod, "pad_size", 0) or 0)
            proj = getattr(mod, "input_mix_weight_down_block_inject", None)
            if pad_sz > 0 and proj is not None and hasattr(proj, "weight"):
                with torch.no_grad():
                    proj.weight.data[-pad_sz:].zero_()
                pfx = f"{mod_name}.input_mix_weight_down_block_inject.weight" if mod_name else "input_mix_weight_down_block_inject.weight"
                loaded.add(f"{pfx}.2")
        for name, _ in owner.named_parameters():
            if name not in loaded:
                cand = (
                    name.replace(".base_router.", ".")
                    .replace(".lora_linear.base.", ".")
                    .replace(".base.", ".")
                )
                if cand in loaded or name.startswith("loop_controller.") or ".loop_controller." in name:
                    loaded.add(name)
        print(
            f"[vllm_looped_qwen4_exp:{family}] bound weights on tp_rank={ctrl.tp_rank}/{ctrl.tp_size} "
            f"device={ctrl.device} (T={ctrl.rcfg.num_passes} cd_omega={ctrl.rcfg.loop_cd_omega:.3f} "
            f"cd_ref={ctrl.rcfg.loop_cd_ref} attached_loras={n_attached} geometry={ctrl.geometry})]",
            flush=True,
        )
        return loaded

    def _causal_init(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        BaseCausalLM.__init__(self, vllm_config=vllm_config, prefix=prefix)
        trunk = self.model.language_model if hasattr(self.model, "language_model") else self.model
        _attach_controller_to_trunk(self, trunk, vllm_config, prefix or "model")

    def _causal_load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set:
        if hasattr(BaseCausalLM, "load_weights"):
            try:
                loaded = set(BaseCausalLM.load_weights(self, weights))
                return _finalize_loop_weights(self, loaded)
            except Exception:
                pass
        loader_kw: Dict[str, Any] = {}
        if ignored_missing_suffixes is not None:
            loader_kw["ignore_unexpected_suffixes"] = ignored_missing_suffixes.copy()
        loader = AutoWeightsLoader(self, **loader_kw)
        loaded = set(loader.load_weights(weights, mapper=self.hf_to_vllm_mapper))
        return _finalize_loop_weights(self, loaded)

    def _reload(self, ckpt_or_tensors, *, num_passes=None, cd_omega=None) -> int:
        return self.loop_controller.reload_loop_adapter_inplace(ckpt_or_tensors, num_passes=num_passes, cd_omega=cd_omega)

    base_mapper = getattr(BaseCausalLM, "hf_to_vllm_mapper", None)
    if family in ("qwen4_exp", "qwen4_moe") or base_mapper is None:
        causal_mapper = WeightsMapper(
            orig_to_new_prefix={
                "model.language_model.": "model.",
                "model.visual.": None,
                "visual.": None,
                "mtp.": None,
            }
        )
    else:
        causal_mapper = base_mapper

    LoopedCausalLM = type(
        f"{spec.looped_prefix}ForCausalLM",
        (BaseCausalLM,),
        {
            "__module__": __name__,
            "__doc__": f"Looped `{spec.causal_arch}` (`{family}`) with recurrent core `[core_start, core_end)` + pre-folded adapters.",
            "model_family": family,
            "hf_to_vllm_mapper": causal_mapper,
            "__init__": _causal_init,
            "load_weights": _causal_load_weights,
            "reload_loop_adapter_inplace": _reload,
        },
    )

    LoopedCondGen = LoopedCausalLM
    if BaseCondGen is not None:
        def _cond_init(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            BaseCondGen.__init__(self, vllm_config=vllm_config, prefix=prefix)
            lm = getattr(self, "language_model", self)
            trunk = lm.model if hasattr(lm, "model") else lm
            _attach_controller_to_trunk(self, trunk, vllm_config, f"{prefix}.language_model" if prefix else "language_model")

        def _cond_load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set:
            loaded = set(BaseCondGen.load_weights(self, weights))
            return _finalize_loop_weights(self, loaded)

        LoopedCondGen = type(
            f"{spec.looped_prefix}ForConditionalGeneration",
            (BaseCondGen,),
            {
                "__module__": __name__,
                "__doc__": f"Looped `{spec.cond_arch}` (`{family}`) with recurrent core + pre-folded adapters.",
                "model_family": family,
                "__init__": _cond_init,
                "load_weights": _cond_load_weights,
                "reload_loop_adapter_inplace": _reload,
            },
        )
    return LoopedCausalLM, LoopedCondGen

def define_looped_classes(family: str):
    """Public wrapper: returns `(Looped{P}ForCausalLM, Looped{P}ForConditionalGeneration)`; `(None, None)` when vLLM is absent."""
    if family not in FAMILY_SPECS:
        raise ValueError(f"Unknown model family {family!r}; choose from {sorted(FAMILY_SPECS)}")
    return _define_looped_classes(family)

def get_looped_class(architecture: str) -> Optional[type]:
    """Resolve a looped architecture name to its (lazily generated) class, or `None` when unavailable."""
    for spec in FAMILY_SPECS.values():
        if architecture == spec.looped_causal_arch:
            return globals()[spec.looped_causal_arch]
        if architecture == spec.looped_cond_arch:
            return globals()[spec.looped_cond_arch]
    return None

LOOPED_ARCHITECTURES: Tuple[str, ...] = tuple(a for spec in FAMILY_SPECS.values() for a in spec.looped_archs)
BASE_ARCHITECTURES: Tuple[str, ...] = tuple(a for spec in FAMILY_SPECS.values() for a in spec.base_archs)
BASE_TO_LOOPED_ARCH: Dict[str, str] = {
    base: looped for spec in FAMILY_SPECS.values() for base, looped in zip(spec.base_archs, spec.looped_archs)
}

# Lazy generation so importing `vllm_looped_qwen4_exp` in unit tests works even on macOS without vLLM!
LoopedQwen4ExpForCausalLM, LoopedQwen4ExpForConditionalGeneration = _define_looped_classes("qwen4_exp")
LoopedQwen4MoeForCausalLM, LoopedQwen4MoeForConditionalGeneration = _define_looped_classes("qwen4_moe")
