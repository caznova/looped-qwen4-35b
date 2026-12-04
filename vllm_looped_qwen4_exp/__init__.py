"""vLLM out-of-tree general plugin for Looped `Qwen3.8-Flash-Next` (`qwen4_exp`) **and** `Qwen4-35B-A3B` (`qwen4_moe`).

Install editable (`pip install -e .`) and invoke via `VLLM_LOOPED_CKPT=/path/to/ckpt.safetensors`.
Registers `LoopedQwen4ExpFor{CausalLM,ConditionalGeneration}` and `LoopedQwen4MoeFor{CausalLM,ConditionalGeneration}` in
vLLM's `ModelRegistry`, architecture config maps (`MODELS_CONFIG_MAP`) and the V1 hybrid-cache PLE mapping (`_NGRAM_LAYER_FIELDS`).
Uses lazy attribute imports so `vLLM` coordinator & Ray processes never initialize CUDA early and so the package imports
cleanly on macOS without vLLM installed.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional, Tuple

__all__ = [
    "PreFoldedFourStreamEntry",
    "PreFoldedGroupedCrossPassMixer",
    "SlicedLoRALinear",
    "fold_lora_pair_tp",
    "register",
    "register_vllm_looped_qwen4_exp",
    "LoopedQwen4ExpForCausalLM",
    "LoopedQwen4ExpForConditionalGeneration",
    "LoopedQwen4MoeForCausalLM",
    "LoopedQwen4MoeForConditionalGeneration",
    "LOOPED_ARCHITECTURES",
    "BASE_ARCHITECTURES",
    "BASE_TO_LOOPED_ARCH",
    "get_looped_class",
]

_MODELING_ATTRS = (
    "LoopedQwen4ExpForCausalLM",
    "LoopedQwen4ExpForConditionalGeneration",
    "LoopedQwen4MoeForCausalLM",
    "LoopedQwen4MoeForConditionalGeneration",
    "LOOPED_ARCHITECTURES",
    "BASE_ARCHITECTURES",
    "BASE_TO_LOOPED_ARCH",
    "get_looped_class",
    "resolve_vllm_loop_config",
    "resolve_vllm_ckpt_spec",
    "VllmLoopNextRuntimeConfig",
    "LoopedQwen4ExpController",
)

def __getattr__(name: str) -> Any:
    if name in (
        "PreFoldedFourStreamEntry",
        "PreFoldedGroupedCrossPassMixer",
        "SlicedLoRALinear",
        "fold_lora_pair_tp",
    ):
        from . import layers

        return getattr(layers, name)
    if name in _MODELING_ATTRS:
        from . import modeling_looped_qwen4_exp

        return getattr(modeling_looped_qwen4_exp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def _truthy_env(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")

def _looped_class_ref(arch_name: str) -> Optional[str]:
    """Return `"pkg.mod:Class` if the lazily generated class exists in this environment (vLLM installed / family supported)."""
    try:
        from . import modeling_looped_qwen4_exp

        if getattr(modeling_looped_qwen4_exp, arch_name, None) is None:
            return None
        return f"vllm_looped_qwen4_exp.modeling_looped_qwen4_exp:{arch_name}"
    except Exception:
        return None

def _alias_architecture_collections(base: str, looped: str) -> None:
    """Best-effort: mirror every vLLM architecture config entry (`MODELS_CONFIG_MAP`, `_NGRAM_LAYER_FIELDS`, arch sets/lists)
    from the stock `base` architecture onto its `looped` twin so hybrid-cache / PLE / text-gen detection stays identical."""
    for modname in (
        "vllm.model_executor.models.config",
        "vllm.config.engram",
        "vllm.config.speculative",
        "vllm.config.vllm",
        "vllm.config",
    ):
        try:
            import importlib

            mod = importlib.import_module(modname)
        except Exception:
            continue
        for name, val in list(vars(mod).items()):
            if not name.isupper():
                continue
            try:
                if isinstance(val, dict) and base in val and looped not in val:
                    val[looped] = val[base]
                elif isinstance(val, (set, frozenset)) and base in val and looped not in val:
                    setattr(mod, name, type(val)(set(val) | {looped}))
                elif isinstance(val, list) and base in val and looped not in val:
                    val.append(looped)
                elif isinstance(val, tuple) and base in val and looped not in val:
                    setattr(mod, name, val + (looped,))
            except Exception:
                continue

def register_vllm_looped_qwen4_exp() -> None:
    """Register the Looped `qwen4_exp` and `qwen4_moe` architectures in vLLM (idempotent per process)."""
    from vllm import ModelRegistry

    from . import modeling_looped_qwen4_exp as _modeling

    # Isolate vLLM AOT/Inductor compile cache per `(num_passes, control_t1)` topology
    # so 48L (`VLLM_LOOPED_CONTROL_T1=1`), 64L (`T=2`), and 80L (`T=3`) never collide on cached AOT graphs.
    ctrl = os.environ.get("VLLM_LOOPED_CONTROL_T1", "0").strip().lower() in ("1", "true", "yes")
    num_p = "1" if ctrl else os.environ.get("VLLM_LOOPED_NUM_PASSES", "auto").strip()
    topo_tag = f"loop_T{num_p}_ctrl{int(ctrl)}"
    base_cache = os.path.expanduser(os.environ.get("VLLM_CACHE_ROOT", "~/.cache/vllm"))
    if topo_tag not in base_cache:
        os.environ["VLLM_CACHE_ROOT"] = os.path.join(base_cache, topo_tag)

    specs = list(_modeling.FAMILY_SPECS.values())
    registered: List[Tuple[str, str, str, str]] = []  # (looped_causal, looped_cond, base_causal, base_cond)
    for spec in specs:
        causal_ref = _looped_class_ref(spec.looped_causal_arch)
        if causal_ref is None:
            print(
                f"[vllm_looped_qwen4_exp] {spec.looped_causal_arch} unavailable in this environment "
                f"(vLLM `{spec.family}` base module missing or vLLM not installed); skipping family.",
                flush=True,
            )
            continue
        ModelRegistry.register_model(spec.looped_causal_arch, causal_ref)
        cond_ref = _looped_class_ref(spec.looped_cond_arch)
        if cond_ref is not None:
            ModelRegistry.register_model(spec.looped_cond_arch, cond_ref)
        registered.append((spec.looped_causal_arch, spec.looped_cond_arch, spec.causal_arch, spec.cond_arch))

    for looped_causal, looped_cond, base_causal, base_cond in registered:
        # Register vLLM V1 hybrid-cache & PLE CPU-offload mappings for the Looped twins of each base family.
        # In vLLM 0.34.x, native config maps only know `Qwen4ExpFor*`, so mirror from `Qwen4ExpFor*` as fallback too.
        _alias_architecture_collections(base_causal, looped_causal)
        _alias_architecture_collections("Qwen4ExpForCausalLM", looped_causal)
        _alias_architecture_collections("Qwen4ExpForCausalLM", base_causal)
        _alias_architecture_collections(base_cond, looped_cond)
        _alias_architecture_collections("Qwen4ExpForConditionalGeneration", looped_cond)
        _alias_architecture_collections("Qwen4ExpForCausalLM", base_cond)

    # In vLLM 0.34.x, `Qwen4MoeFor{CausalLM,ConditionalGeneration}` has no native built-in entry (and vLLM's
    # Transformers multimodal fallback crashes on `Qwen4VLProcessor`). Always map `Qwen4MoeFor*` onto text-only
    # `LoopedQwen4MoeForCausalLM` (which runs bit-exact stock `T=1` when `VLLM_LOOPED_CKPT` is unset, and full
    # Looped `T=1/2/3` when `VLLM_LOOPED_CKPT` is set) unless native `Qwen4MoeForCausalLM` is built into vLLM.
    try:
        from vllm.model_executor.models.registry import _VLLM_MODELS

        has_native_qwen4_moe = "Qwen4MoeForCausalLM" in _VLLM_MODELS
    except Exception:
        has_native_qwen4_moe = True
    if not has_native_qwen4_moe and _looped_class_ref("LoopedQwen4MoeForCausalLM"):
        moe_causal_ref = "vllm_looped_qwen4_exp.modeling_looped_qwen4_exp:LoopedQwen4MoeForCausalLM"
        ModelRegistry.register_model("Qwen4MoeForCausalLM", moe_causal_ref)
        ModelRegistry.register_model("Qwen4MoeForConditionalGeneration", moe_causal_ref)

    # When VLLM_LOOPED_CKPT is active, optionally alias the STOCK Qwen4Exp / Qwen4Moe architectures so
    # `vllm serve Qwen/Qwen3.8-Flash-Next-FP8` / `vllm serve OpenUncensored/Qwen4-35B-A3B-Uncensored` work directly
    # without `--hf-overrides`. Restrict with `VLLM_LOOPED_OVERRIDE_ARCH=Qwen4MoeForCausalLM,...` if desired.
    if os.environ.get("VLLM_LOOPED_CKPT", "").strip() and _truthy_env("VLLM_LOOPED_OVERRIDE_DEFAULT_ARCH"):
        allow = {a.strip() for a in os.environ.get("VLLM_LOOPED_OVERRIDE_ARCH", "").strip().split(",") if a.strip()}
        for looped_causal, looped_cond, base_causal, base_cond in registered:
            if (not allow or base_causal in allow) and _looped_class_ref(looped_causal):
                ModelRegistry.register_model(base_causal, f"vllm_looped_qwen4_exp.modeling_looped_qwen4_exp:{looped_causal}")
            if (not allow or base_cond in allow) and _looped_class_ref(looped_cond):
                # Keep `Qwen4MoeForConditionalGeneration` routed to text-only `LoopedQwen4MoeForCausalLM` when vLLM lacks native Qwen4Moe VL
                target_cond = looped_causal if (base_cond == "Qwen4MoeForConditionalGeneration" and not has_native_qwen4_moe) else looped_cond
                ModelRegistry.register_model(base_cond, f"vllm_looped_qwen4_exp.modeling_looped_qwen4_exp:{target_cond}")

def register() -> None:
    """Entry point for `vllm.general_plugins`."""
    register_vllm_looped_qwen4_exp()
