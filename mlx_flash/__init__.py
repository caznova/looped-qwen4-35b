"""Self-contained Apple Silicon (`MLX`) runtime for Looped Qwen4-family models:
`Qwen3.8-Flash-Next` (`qwen4_exp`) and `Qwen4-35B-A3B` (`qwen4_moe`)."""

from .pack_resolver import (
    ADAPTER_VARIANTS,
    DEFAULT_HF_ADAPTER_REPO,
    DEFAULT_QWEN4_35B_REPO,
    HF_TIERS_BY_BITS,
    QWEN4_35B_TIERS,
    QWEN4_MODEL_TYPES,
    default_hf_repo_for_ram,
    default_qwen4_35b_repo,
    detect_mac_ram_gb,
    find_local_qwen_next_base,
    has_embedded_ple_shards,
    is_valid_mlx_qwen4_dir,
    is_valid_mlx_qwen_next_dir,
    resolve_adapter_checkpoint,
    select_bits_for_ram,
)

__all__ = [
    "ADAPTER_VARIANTS",
    "DEFAULT_HF_ADAPTER_REPO",
    "DEFAULT_QWEN4_35B_REPO",
    "HF_TIERS_BY_BITS",
    "QWEN4_35B_TIERS",
    "QWEN4_MODEL_TYPES",
    "default_hf_repo_for_ram",
    "default_qwen4_35b_repo",
    "detect_mac_ram_gb",
    "find_local_qwen_next_base",
    "has_embedded_ple_shards",
    "is_valid_mlx_qwen4_dir",
    "is_valid_mlx_qwen_next_dir",
    "resolve_adapter_checkpoint",
    "select_bits_for_ram",
]

try:
    from .looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash
    from .qwen4_exp_mlx import (
        Model,
        ModelArgs,
        NGramTable,
        Qwen4ExpMTP,
        TextArgs,
        is_qwen4_model_type,
        load_qwen4_exp_model,
        load_qwen4_model,
        resolve_ngram_sidecar,
    )
    from .speculative_flash import (
        MTP_DRAFTER_SUBDIRS,
        SpecDecodeStats,
        attach_mtp,
        clone_cache,
        mtp_speculative_generate,
        mtp_speculative_stream,
        resolve_mtp_files,
    )

    __all__.extend(
        [
            "FlashLoopConfig",
            "LoopedQwen38Flash",
            "MTP_DRAFTER_SUBDIRS",
            "Model",
            "ModelArgs",
            "NGramTable",
            "Qwen4ExpMTP",
            "SpecDecodeStats",
            "TextArgs",
            "attach_mtp",
            "clone_cache",
            "is_qwen4_model_type",
            "load_qwen4_exp_model",
            "load_qwen4_model",
            "mtp_speculative_generate",
            "mtp_speculative_stream",
            "resolve_mtp_files",
            "resolve_ngram_sidecar",
        ]
    )
except ImportError:
    # Allows `pack_resolver` CLI to run under system python3 before `mlx` is installed.
    pass
