"""Looped Qwen4 training, kernel, and evaluation package.

Natively supports two checkpoint families through one code path (`arch.py` resolves the `transformers` classes):
  * `Qwen/Qwen3.8-Flash-Next-FP8` (`model_type="qwen4_exp"`, 48L, D=2560, FP8) -> `LoopNextConfig()` defaults
  * `OpenUncensored/Qwen4-35B-A3B-Uncensored` (`model_type="qwen4_moe"`, 40L, D=2048, BF16) -> `LoopNextConfig.for_qwen4_35b_a3b()`
"""

from .arch import (
    QWEN4_EXP_MODEL_TYPES,
    QWEN4_MOE_MODEL_TYPES,
    Qwen4Arch,
    _resolve_qwen4_transformers_classes,
    arch_from_config,
    arch_from_model_dir,
    arch_from_raw_config,
    canonical_qwen4_model_type,
)
from .mlx_sidecar import MlxLoopedQwen4Adapter

__all__ = [
    "MlxLoopedQwen4Adapter",
    "QWEN4_EXP_MODEL_TYPES",
    "QWEN4_MOE_MODEL_TYPES",
    "Qwen4Arch",
    "_resolve_qwen4_transformers_classes",
    "arch_from_config",
    "arch_from_model_dir",
    "arch_from_raw_config",
    "canonical_qwen4_model_type",
]

try:
    from .anchor_store import (
        load_qwen4_causal_lm_selective,
        load_qwen4_fp8_causal_lm_selective,
        select_fp8_shard_filenames,
    )
    from .infer_cache import load_qwen4_fp8_pipeline_2gpu, load_qwen4_pipeline_2gpu
    from .loop_math import (
        ChunkedHeadCEKLStop,
        FourStreamWorkspaceEntry,
        GroupedCrossPassMixer,
        GroupedRMSNorm,
        HorizonLoRALinear,
        LoopNextConfig,
        apply_loop_cd_hidden,
        chunked_head_ce_kl_stop,
        clamp_pass_slot,
        rms_match,
    )
    from .model import (
        LoopedQwen4Exp,
        convert_alesha_v3_state_dict,
        export_alesha_v3_state_dict,
        infer_loop_config_from_ckpt,
        is_alesha_v3_state_dict,
        resolve_checkpoint_spec,
    )

    __all__.extend(
        [
            "ChunkedHeadCEKLStop",
            "FourStreamWorkspaceEntry",
            "GroupedCrossPassMixer",
            "GroupedRMSNorm",
            "HorizonLoRALinear",
            "LoopNextConfig",
            "LoopedQwen4Exp",
            "apply_loop_cd_hidden",
            "chunked_head_ce_kl_stop",
            "clamp_pass_slot",
            "convert_alesha_v3_state_dict",
            "export_alesha_v3_state_dict",
            "infer_loop_config_from_ckpt",
            "is_alesha_v3_state_dict",
            "load_qwen4_causal_lm_selective",
            "load_qwen4_fp8_causal_lm_selective",
            "load_qwen4_fp8_pipeline_2gpu",
            "load_qwen4_pipeline_2gpu",
            "resolve_checkpoint_spec",
            "rms_match",
            "select_fp8_shard_filenames",
        ]
    )
except ImportError:
    # Pure-MLX Apple Silicon environments do not require PyTorch.
    pass
