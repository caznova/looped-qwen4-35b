"""Dynamic per-architecture resolution of the `transformers` Qwen4 classes used by this package.

Two checkpoint families are supported natively and share identical math in `transformers`
(`qwen4_moe/modeling_qwen4_moe.py` is a line-for-line port of `qwen4_exp/modeling_qwen4_exp.py`):

* ``qwen4_exp``  -> `Qwen/Qwen3.8-Flash-Next` (`model_type="qwen4_exp"` / `"qwen4_exp_text"`, 48L, D=2560, FP8)
* ``qwen4_moe``  -> `OpenUncensored/Qwen4-35B-A3B-Uncensored` (`model_type="qwen4_moe"` / `"qwen4_moe_text"`,
                   40L, D=2048, `hc_count=4`, 256 experts top-8, BF16, PLE at L1 with 128 shards)

`transformers` class names, module paths and helper functions (`_build_layer_multipliers`,
`torch_chunk_gated_delta_rule`, ...) are resolved ONCE per architecture through
`_resolve_qwen4_transformers_classes` so that `anchor_store.py`, `model.py` and `infer_cache.py`
never hard-code `qwen4_exp` imports again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Optional, Union

QWEN4_EXP_MODEL_TYPES = ("qwen4_exp", "qwen4_exp_text")
QWEN4_MOE_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")
QWEN4_SUPPORTED_MODEL_TYPES = QWEN4_EXP_MODEL_TYPES + QWEN4_MOE_MODEL_TYPES


@dataclass(frozen=True)
class Qwen4Arch:
    """Bundle of `transformers` classes/functions for one Qwen4 checkpoint family."""

    model_type: str  # canonical family: "qwen4_exp" | "qwen4_moe"
    text_model_type: str  # "qwen4_exp_text" | "qwen4_moe_text"
    config_module: ModuleType
    modeling_module: ModuleType
    TextConfig: type
    TextModel: type
    TextRotaryEmbedding: type
    TextAttention: type
    TextQSAIndexer: type
    TextGatedDeltaNet: type
    TextNGramEmbedding: type
    TextDecoderLayer: type
    TextExperts: type
    build_layer_multipliers: Callable[..., Any]
    chunk_gated_delta_rule: Callable[..., Any]
    recurrent_gated_delta_rule: Callable[..., Any]
    causal_conv1d_fn: Callable[..., Any]
    causal_conv1d_update: Callable[..., Any]
    apply_mask_to_padding_states: Callable[..., Any]
    eager_attention_forward: Callable[..., Any]

    @property
    def is_moe(self) -> bool:
        return self.model_type == "qwen4_moe"

    @property
    def class_prefix(self) -> str:
        return "Qwen4Moe" if self.is_moe else "Qwen4Exp"


_ARCH_CACHE: Dict[str, Qwen4Arch] = {}


def canonical_qwen4_model_type(model_type: Optional[Union[str, Any]]) -> str:
    """Map any accepted `model_type` spelling (`"qwen4_moe"`, `"qwen4_moe_text"`, a `PreTrainedConfig`, ...) to the
    canonical family (`"qwen4_exp"` | `"qwen4_moe"`). Anything unknown falls back to `qwen4_exp` for BC."""
    if model_type is None:
        return "qwen4_exp"
    if hasattr(model_type, "model_type") and not isinstance(model_type, str):
        model_type = getattr(model_type, "model_type", None)
    mt = str(model_type).strip().lower()
    if mt in QWEN4_MOE_MODEL_TYPES:
        return "qwen4_moe"
    return "qwen4_exp"


def _build_arch(family: str) -> Qwen4Arch:
    import importlib

    if family == "qwen4_moe":
        prefix, mod_name = "Qwen4Moe", "qwen4_moe"
    elif family == "qwen4_exp":
        prefix, mod_name = "Qwen4Exp", "qwen4_exp"
    else:
        raise ValueError(f"Unsupported Qwen4 family {family!r} (expected one of {('qwen4_exp', 'qwen4_moe')})")

    cfg_mod = importlib.import_module(f"transformers.models.{mod_name}.configuration_{mod_name}")
    mdl_mod = importlib.import_module(f"transformers.models.{mod_name}.modeling_{mod_name}")

    def _cls(name: str) -> type:
        return getattr(mdl_mod, f"{prefix}{name}")

    return Qwen4Arch(
        model_type=family,
        text_model_type=f"{mod_name}_text",
        config_module=cfg_mod,
        modeling_module=mdl_mod,
        TextConfig=getattr(cfg_mod, f"{prefix}TextConfig"),
        TextModel=_cls("TextModel"),
        TextRotaryEmbedding=_cls("TextRotaryEmbedding"),
        TextAttention=_cls("TextAttention"),
        TextQSAIndexer=_cls("TextQSAIndexer"),
        TextGatedDeltaNet=_cls("TextGatedDeltaNet"),
        TextNGramEmbedding=_cls("TextNGramEmbedding"),
        TextDecoderLayer=_cls("TextDecoderLayer"),
        TextExperts=_cls("TextExperts"),
        build_layer_multipliers=getattr(mdl_mod, "_build_layer_multipliers"),
        chunk_gated_delta_rule=getattr(mdl_mod, "torch_chunk_gated_delta_rule"),
        recurrent_gated_delta_rule=getattr(mdl_mod, "torch_recurrent_gated_delta_rule"),
        causal_conv1d_fn=getattr(mdl_mod, "causal_conv1d_fn"),
        causal_conv1d_update=getattr(mdl_mod, "causal_conv1d_update"),
        apply_mask_to_padding_states=getattr(mdl_mod, "apply_mask_to_padding_states"),
        eager_attention_forward=getattr(mdl_mod, "eager_attention_forward"),
    )


def _resolve_qwen4_transformers_classes(model_type: Optional[Union[str, Any]] = None) -> Qwen4Arch:
    """Return the `transformers` class bundle for `model_type` (`"qwen4_moe"`/`"qwen4_moe_text"` -> `qwen4_moe`,
    anything else -> `qwen4_exp`). Results are cached per canonical family."""
    family = canonical_qwen4_model_type(model_type)
    arch = _ARCH_CACHE.get(family)
    if arch is None:
        arch = _build_arch(family)
        _ARCH_CACHE[family] = arch
    return arch


def arch_from_config(cfg: Any) -> Qwen4Arch:
    """Resolve from a `PreTrainedConfig` (top-level multimodal or nested `text_config`)."""
    text_cfg = cfg
    try:
        get_text = getattr(cfg, "get_text_config", None)
        if callable(get_text):
            text_cfg = get_text(decoder=True)
    except Exception:  # pragma: no cover - exotic configs
        text_cfg = getattr(cfg, "text_config", cfg)
    return _resolve_qwen4_transformers_classes(getattr(text_cfg, "model_type", None) or getattr(cfg, "model_type", None))


def arch_from_model_dir(model_dir: Union[str, Path]) -> Qwen4Arch:
    """Resolve from a checkpoint directory's `config.json` (`model_type` at top-level or inside `text_config`)."""
    raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    return arch_from_raw_config(raw)


def arch_from_raw_config(raw_cfg: dict) -> Qwen4Arch:
    """Resolve from a parsed `config.json` dict. Multimodal (`qwen4_moe`) checkpoints carry the text `model_type`
    inside `text_config`; text-only checkpoints carry it at the top level."""
    mt = None
    if isinstance(raw_cfg, dict):
        tc = raw_cfg.get("text_config")
        if isinstance(tc, dict) and tc.get("model_type"):
            mt = tc.get("model_type")
        mt = mt or raw_cfg.get("model_type")
    return _resolve_qwen4_transformers_classes(mt)


__all__ = [
    "QWEN4_EXP_MODEL_TYPES",
    "QWEN4_MOE_MODEL_TYPES",
    "QWEN4_SUPPORTED_MODEL_TYPES",
    "Qwen4Arch",
    "_resolve_qwen4_transformers_classes",
    "arch_from_config",
    "arch_from_model_dir",
    "arch_from_raw_config",
    "canonical_qwen4_model_type",
]
