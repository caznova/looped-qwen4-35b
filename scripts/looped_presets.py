#!/usr/bin/env python3
"""Shared model presets for the Looped training / export / serving scripts (torch-free, macOS-safe).

Two presets are supported:

* ``qwen4-exp``      — ``Qwen/Qwen3.8-Flash-Next`` (``qwen4_exp`` hybrid GDN + QSA + 512-expert FP8 MoE, 48L, ``D=2560``,
                       Core ``L16..31``). All legacy script defaults are preserved exactly for this preset.
* ``qwen4-35b-a3b``  — ``OpenUncensored/Qwen4-35B-A3B-Uncensored`` (``qwen4_moe``, 40L, ``D=2048``, BF16, Core ``L12..27``,
                       mixers ``15,19,23,27``, ``coda_lora_layers=4`` leaving ``L32..39`` frozen) and its MLX twin
                       ``Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit``.

The scripts use :func:`add_preset_argument` + :func:`apply_preset` so that any explicitly passed CLI flag keeps winning over
the preset (preset-governed argparse options default to ``None`` / ``"auto"`` and are filled in post-parse).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

PRESET_QWEN4_EXP = "qwen4-exp"
PRESET_QWEN4_35B = "qwen4-35b-a3b"
PRESET_NAMES: Tuple[str, ...] = (PRESET_QWEN4_EXP, PRESET_QWEN4_35B)

QWEN4_EXP_BASE_MODEL = "Qwen/Qwen3.8-Flash-Next"
QWEN4_EXP_FP8_MODEL = "Qwen/Qwen3.8-Flash-Next-FP8"
QWEN4_35B_BASE_MODEL = "OpenUncensored/Qwen4-35B-A3B-Uncensored"
QWEN4_35B_MLX_MODEL = "Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit"

# Shared Qwen4 chat-control special tokens (`<think>` / `</think>`) + `<|im_end|>` for both families.
THINK_START_ID = 248068
THINK_END_ID = 248069
IM_END_ID = 248046

@dataclass(frozen=True)
class LoopedPreset:
    """Static per-model facts + recommended loop geometry. ``hidden_size`` / ``hc_count`` are *hints*: the scripts always
    re-read them from the loaded base model config (``base_lm.config``) before building ``LoopNextConfig``."""

    name: str
    model_family: str  # "qwen4_exp" | "qwen4_moe" (matches vllm_looped_qwen4_exp.MODEL_FAMILIES)
    base_model: str
    num_hidden_layers: int
    hidden_size: int
    hc_count: int
    core_start: int
    core_end: int
    mixer_layers: Tuple[int, ...]
    coda_lora_layers: int
    gate_lora_rank: int
    delta_rms_match: bool
    anchor_dropout: float
    pack_len: int
    max_seq_len: int
    # "layer_tap" preserves legacy Flash-Next BC; "core_exit" (pass exit m_{p-1}) is faster with zero tap memory
    # and is 100% compatible with beamivalice/sushi + Hibana (alesha-pro v3 export path).
    mixer_source: str = "layer_tap"
    think_start_id: int = THINK_START_ID
    think_end_id: int = THINK_END_ID
    stop_token_ids: Tuple[int, ...] = (THINK_END_ID, IM_END_ID)
    fp8_model: Optional[str] = None
    mlx_model: Optional[str] = None  # None -> keep the script's legacy RAM-tier auto-resolution
    mlx_adapter_default: Optional[str] = None  # None + mlx_model set -> stock T=1 unless --checkpoint is given
    vllm_default_ckpt: Optional[str] = None
    description: str = ""
    tags: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def coda_frozen_layers(self) -> str:
        return f"L{self.core_end + self.coda_lora_layers}..{self.num_hidden_layers - 1}"

    @property
    def pipeline_split_layer(self) -> int:
        """2-GPU pipeline split (half the decoder) — 48L -> 24, 40L -> 20."""
        return self.num_hidden_layers // 2

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["mixer_layers"] = list(self.mixer_layers)
        d["stop_token_ids"] = list(self.stop_token_ids)
        d["tags"] = list(self.tags)
        return d

PRESETS: Dict[str, LoopedPreset] = {
    PRESET_QWEN4_EXP: LoopedPreset(
        name=PRESET_QWEN4_EXP,
        model_family="qwen4_exp",
        base_model=QWEN4_EXP_BASE_MODEL,
        fp8_model=QWEN4_EXP_FP8_MODEL,
        num_hidden_layers=48,
        hidden_size=2560,
        hc_count=4,
        core_start=16,
        core_end=32,
        mixer_layers=(19, 23, 27, 31),
        coda_lora_layers=8,
        gate_lora_rank=8,
        delta_rms_match=False,
        anchor_dropout=0.0,
        pack_len=24576,
        max_seq_len=24576,
        mixer_source="layer_tap",  # legacy Flash-Next BC
        vllm_default_ckpt="sliderforthewin/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors",
        description="Qwen3.8-Flash-Next (qwen4_exp, 48L, D=2560): legacy defaults (Boundary-16 core L16..31, Coda LoRA L32..39).",
    ),
    PRESET_QWEN4_35B: LoopedPreset(
        name=PRESET_QWEN4_35B,
        model_family="qwen4_moe",
        base_model=QWEN4_35B_BASE_MODEL,
        num_hidden_layers=40,
        hidden_size=2048,
        hc_count=4,
        core_start=12,
        core_end=28,
        mixer_layers=(15, 19, 23, 27),
        coda_lora_layers=4,
        gate_lora_rank=8,
        delta_rms_match=True,
        anchor_dropout=0.25,
        pack_len=16384,
        max_seq_len=16384,
        mixer_source="core_exit",  # faster cross-pass mixers: zero tap memory, Hibana / sushi compatible
        mlx_model=QWEN4_35B_MLX_MODEL,
        mlx_adapter_default=None,  # stock T=1 unless a loop checkpoint is published / passed explicitly
        vllm_default_ckpt=None,  # stock T=1 fallback in vLLM until an adapter exists
        description=(
            "Qwen4-35B-A3B-Uncensored (qwen4_moe, 40L, D=2048, BF16): Boundary-12 core L12..27, "
            "mixers L15/19/23/27, Coda LoRA L28..31, L32..39 frozen."
        ),
        tags=("moe", "35b", "a3b", "bf16"),
    ),
}

def normalize_preset_name(name: Optional[str]) -> str:
    """Accept ``qwen4-exp`` / ``qwen4_exp`` / ``flash-next`` and ``qwen4-35b-a3b`` / ``qwen4_moe`` / ``35b`` aliases."""
    raw = (name or "").strip().lower().replace("_", "-")
    if not raw:
        return PRESET_QWEN4_EXP
    aliases = {
        PRESET_QWEN4_EXP: (PRESET_QWEN4_EXP, "qwen4exp", "flash-next", "qwen38", "qwen3.8", "exp", "default"),
        PRESET_QWEN4_35B: (
            PRESET_QWEN4_35B,
            "qwen4-35b",
            "qwen4-35b-a3b-uncensored",
            "qwen4moe",
            "qwen4-moe",
            "35b",
            "a3b",
            "moe",
        ),
    }
    for canon, al in aliases.items():
        if raw in al:
            return canon
    raise ValueError(f"Unknown preset {name!r}; choose from {sorted(PRESETS)}")

def get_preset(name: Optional[str]) -> LoopedPreset:
    return PRESETS[normalize_preset_name(name)]

def detect_preset_from_model(model_path_or_repo: Optional[str]) -> str:
    """Best-effort preset detection from a model path / repo id (falls back to ``qwen4-exp``)."""
    raw = (model_path_or_repo or "").lower()
    if any(k in raw for k in ("qwen4-35b", "qwen4_35b", "35b-a3b", "35b_a3b", "qwen4_moe", "qwen4-moe")):
        return PRESET_QWEN4_35B
    return PRESET_QWEN4_EXP

def preset_for_model_family(family: str) -> LoopedPreset:
    for p in PRESETS.values():
        if p.model_family == family:
            return p
    raise ValueError(f"No preset for model family {family!r}")

def add_preset_argument(ap: argparse.ArgumentParser, *, default: Optional[str] = None, help_suffix: str = "") -> None:
    ap.add_argument(
        "--preset",
        type=str,
        default=default,
        metavar="{qwen4-exp,qwen4-35b-a3b}",
        help=(
            "Model preset filling unset loop-geometry defaults "
            "(qwen4-exp: Flash-Next 48L core 16..32; qwen4-35b-a3b: Qwen4-35B-A3B 40L core 12..28)" + help_suffix
        ),
    )

def _unset(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in ("", "auto"))

def apply_preset(args: argparse.Namespace, preset: LoopedPreset, *, mapping: Dict[str, str]) -> argparse.Namespace:
    """Fill every unset attribute on ``args`` named in ``mapping`` (``args_attr -> preset_field``). Explicit CLI values win."""
    for attr, pfield in mapping.items():
        if not hasattr(args, attr) or not _unset(getattr(args, attr)):
            continue
        setattr(args, attr, getattr(preset, pfield))
    return args

def resolve_mlx_serving_args(
    ap: argparse.ArgumentParser,
    args: argparse.Namespace,
    *,
    default_model_for_legacy: Optional[str] = None,
) -> Tuple[LoopedPreset, bool]:
    """Resolve ``--preset`` for ``serve_mlx.py`` / ``run_mlx.py``.

    Returns ``(preset, stock_t1)``. ``stock_t1`` is True when no loop adapter should be attached (``--checkpoint none`` or
    the preset has no MLX adapter default) — in that case the stock ``mlx_lm`` model is served at ``T=1``.
    """
    preset = get_preset(getattr(args, "preset", None))
    args.preset = preset.name

    ckpt = getattr(args, "checkpoint", None)
    if ckpt is not None and str(ckpt).strip().lower() in ("none", "stock", "t1", "off", "false", "0"):
        args.checkpoint = "none"
    stock_t1 = getattr(args, "checkpoint", None) == "none"

    if _unset(getattr(args, "model", None)):
        if preset.mlx_model:
            args.model = preset.mlx_model
        elif default_model_for_legacy:
            args.model = default_model_for_legacy

    if not stock_t1 and preset.mlx_adapter_default is None and getattr(args, "checkpoint", None) is None:
        # No published loop adapter for this preset -> exact stock T=1 unless the user passes one explicitly.
        args.checkpoint = "none"
        stock_t1 = True
    return preset, stock_t1

def format_mixer_layers(layers: Union[str, Sequence[int]]) -> str:
    if isinstance(layers, str):
        layers = parse_mixer_layers(layers)
    return ",".join(str(int(x)) for x in layers)

def parse_mixer_layers(raw: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in str(raw).replace(";", ",").split(",") if x.strip())

def preset_summary_json(preset: LoopedPreset, **extra: Any) -> str:
    d = preset.to_dict()
    d.update(extra)
    return json.dumps(d, indent=2, sort_keys=True)
