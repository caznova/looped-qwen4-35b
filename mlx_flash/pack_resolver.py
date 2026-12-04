"""Apple Silicon RAM detection, local MLX pack auto-discovery, and adapter resolution."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_HF_ADAPTER_REPO = "sliderforthewin/Looped-Qwen3.8-Flash-Next"

ADAPTER_VARIANTS: Dict[str, Tuple[str, str, str]] = {
    "merged": (DEFAULT_HF_ADAPTER_REPO, "ckpt_final.safetensors", "ckpt_final.json"),
    "default": (DEFAULT_HF_ADAPTER_REPO, "ckpt_final.safetensors", "ckpt_final.json"),
    "v3.1": (DEFAULT_HF_ADAPTER_REPO, "ckpt_final.safetensors", "ckpt_final.json"),
    "sft_v21_direct": (
        DEFAULT_HF_ADAPTER_REPO,
        "sft_v21_direct/ckpt_0024.safetensors",
        "sft_v21_direct/ckpt_0024.json",
    ),
    "alesha_v3": (
        "alesha-pro/Looped-Qwen3.8-Flash-Next",
        "ckpt_final.safetensors",
        "ckpt_final.json",
    ),
}

# Verified HF packs with SSD-mmapped `ngram_table.bin` (0 GB RAM for the 51.2B PLE table!)
HF_TIERS_BY_BITS: Dict[str, Dict[str, object]] = {
    "3": {
        "repo": "ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-3.3bpw",
        "active_ram_gb": 54,
        "disk_gb": 87,
        "label": "3.3-bpw iQ-MLX + SSD-mmapped PLE (~54 GB RAM, ~87 GB disk)",
    },
    "4": {
        "repo": "ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw",
        "active_ram_gb": 75,
        "disk_gb": 108,
        "label": "4.7-bpw iQ-MLX + SSD-mmapped PLE (~75 GB RAM, ~108 GB disk)",
    },
    "6": {
        "repo": "mlx-community/Qwen3.8-Flash-Next-oQ6e-mtp",
        "active_ram_gb": 151,
        "disk_gb": 151,
        "label": "6-bit oQ6e MLX (~151 GB RAM/disk)",
    },
    "8": {
        "repo": "ddalcu/Qwen3.8-Flash-Next-MLX-Serve-8bit",
        "active_ram_gb": 138,
        "disk_gb": 195,
        "label": "8-bit MLX + SSD-mmapped PLE (~138 GB RAM, ~195 GB disk)",
    },
}

# Every architecture tag accepted by the MLX runtime (Flash-Next + Qwen4-35B-A3B).
QWEN4_MODEL_TYPES: Tuple[str, ...] = ("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text")

DEFAULT_QWEN4_35B_REPO = "Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit"

# ``Qwen4-35B-A3B`` (``qwen4_moe``, 40L, hidden 2048, 256 experts / top-8) MLX packs.
# The 6-bit pack embeds its PLE n-gram table as 128 quantized shards inside the
# trunk safetensors (no external ``ngram_table.bin`` required).
QWEN4_35B_TIERS: Dict[str, Dict[str, object]] = {
    "6": {
        "repo": DEFAULT_QWEN4_35B_REPO,
        "model_type": "qwen4_moe",
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "disk_gb": 46,
        "active_ram_gb": 50,
        "active_ram_gb_with_sidecar": 33,
        "embedded_ple_shards": 128,
        "mtp_subdir": "mtp-drafter",
        "label": (
            "6-bit affine MLX (gs=64, 8-bit routers) + embedded quantized PLE shards "
            "(~46 GB disk, ~50 GB RAM in-memory or ~33 GB RAM with extracted PLE sidecar)"
        ),
    },
}


def default_qwen4_35b_repo(bits: Optional[str] = None) -> str:
    """Return the default HF repo for ``Qwen4-35B-A3B`` (only a 6-bit pack is published)."""
    key = str(bits).strip().lower().replace("bit", "") if bits else "6"
    tier = QWEN4_35B_TIERS.get(key, QWEN4_35B_TIERS["6"])
    return str(tier["repo"])


_EMBEDDED_PLE_MARKERS = ("ngram_embedding.shards.", "ngram_embedding.shard_", "ngram_embedding.weight")

_EXCLUDED_DIR_SUBSTRINGS = (
    "mtp-drafter",
    "dflash",
    "sushi",
    "stq",
    "gguf",
    "-fp8",
    "nvfp4",
    "mxfp4",
    "mxfp8",
    "gptq",
    "awq",
)


def detect_mac_ram_gb() -> int:
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return int(out) // (1024**3)
    except Exception:
        return 64


def select_bits_for_ram(ram_gb: int, explicit_bits: Optional[str] = None) -> str:
    if explicit_bits:
        b = str(explicit_bits).strip().lower().replace("bit", "").replace("bpw", "")
        if b in ("2", "3", "3.3"):
            return "3"
        if b in ("4", "4.7", "5"):
            return "4"
        if b == "6":
            return "6"
        if b == "8":
            return "8"
        raise ValueError(f"Unsupported --bits choice {explicit_bits!r} (choose 3, 4, 6, or 8)")
    if ram_gb < 96:
        return "3"
    if ram_gb < 192:
        return "4"
    return "8"


def default_hf_repo_for_ram(ram_gb: Optional[int] = None, explicit_bits: Optional[str] = None) -> str:
    eff_ram = detect_mac_ram_gb() if ram_gb is None else int(ram_gb)
    bits = select_bits_for_ram(eff_ram, explicit_bits)
    return str(HF_TIERS_BY_BITS[bits]["repo"])


def _sidecar_candidates(cfg: dict) -> List[str]:
    out: List[str] = []
    nt = cfg.get("ngram_table")
    if isinstance(nt, dict) and nt.get("file"):
        out.append(str(nt["file"]))
    extra = cfg.get("mlx_lm_extra_tensors")
    if isinstance(extra, dict) and extra.get("ngram_file"):
        out.append(str(extra["ngram_file"]))
    return out


def is_valid_mlx_qwen_next_dir(
    path: Path,
    *,
    require_quantized: bool = True,
) -> Tuple[bool, int, float]:
    """Return `(is_valid, approx_bits, active_ram_gb)` for a local `qwen4_exp` MLX pack."""
    if not path.is_dir():
        return False, 0, 0.0
    low_name = str(path).lower()
    if any(ex in low_name for ex in _EXCLUDED_DIR_SUBSTRINGS):
        return False, 0, 0.0
    cfg_path = path / "config.json"
    if not cfg_path.is_file():
        return False, 0, 0.0
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return False, 0, 0.0

    mt = cfg.get("model_type") or (cfg.get("text_config") or {}).get("model_type")
    if mt not in QWEN4_MODEL_TYPES:
        return False, 0, 0.0

    # Reject CUDA FP8 / ModelOpt NVFP4 checkpoints when auto-probing MLX packs
    if cfg.get("quantization_config") and not cfg.get("quantization"):
        return False, 0, 0.0
    qcfg = cfg.get("quantization")
    if require_quantized and not isinstance(qcfg, dict):
        return False, 0, 0.0

    # Verify required weight shards are actually present (skip incomplete HF cache snapshots)
    skip_shards = {
        "mtp.safetensors",
        "model-mtp.safetensors",
        "model-mtp-00001-of-00001.safetensors",
        "model-vision.safetensors",
        "optiq/optiq_vision.safetensors",
        "ngram-table.safetensors",
        "ngram_table.bin",
        "loop_adapter.safetensors",
    }
    idx_path = path / "model.safetensors.index.json"
    active_bytes = 0
    has_embedded_ple = False
    if idx_path.is_file():
        try:
            wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        except Exception:
            return False, 0, 0.0
        has_embedded_ple = any(m in k for k in wm for m in _EMBEDDED_PLE_MARKERS)
        shards = sorted(
            {
                fn
                for fn in wm.values()
                if fn not in skip_shards and "vision" not in fn.lower()
            }
        )
        if not shards:
            return False, 0, 0.0
        for fn in shards:
            sp = path / fn
            if not sp.is_file():
                return False, 0, 0.0
            try:
                active_bytes += sp.stat().st_size
            except OSError:
                return False, 0, 0.0
    else:
        sfs = [
            p
            for p in path.glob("*.safetensors")
            if p.name not in skip_shards and "vision" not in p.name.lower()
        ]
        if not sfs:
            return False, 0, 0.0
        for sp in sfs:
            active_bytes += sp.stat().st_size

    # If pack expects an external ngram sidecar, ensure the sidecar file is present too
    # (packs that embed PLE shards in the trunk index, e.g. Qwen4-35B-A3B MLX-6bit, need none)
    expected_sidecars = _sidecar_candidates(cfg)
    if (
        expected_sidecars
        and not has_embedded_ple
        and not any((path / rel).is_file() for rel in expected_sidecars)
    ):
        return False, 0, 0.0

    bits = int((qcfg or {}).get("bits", 16))
    if "3.3bpw" in low_name or "2bit" in low_name or "oq2" in low_name or "oq3" in low_name:
        bits = 3
    elif "4.7bpw" in low_name or "4bit" in low_name or "oq4" in low_name:
        bits = 4
    elif "6bit" in low_name or "oq6" in low_name:
        bits = 6
    elif "8bit" in low_name or "oq8" in low_name:
        bits = 8

    return True, bits, active_bytes / 1e9


# Architecture-neutral alias
is_valid_mlx_qwen4_dir = is_valid_mlx_qwen_next_dir


def has_embedded_ple_shards(path: Path) -> bool:
    """True if the pack's index maps embedded (possibly quantized) PLE n-gram shards."""
    idx_path = Path(path) / "model.safetensors.index.json"
    if not idx_path.is_file():
        return False
    try:
        wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
    except Exception:
        return False
    return any(m in k for k in wm for m in _EMBEDDED_PLE_MARKERS)


def find_local_qwen_next_base(
    *,
    ram_gb: Optional[int] = None,
    explicit_bits: Optional[str] = None,
) -> Optional[Path]:
    """Scan env vars, `~/.mlx-serve/models`, and HF caches for an existing `Qwen3.8-Flash-Next` MLX pack."""
    eff_ram = detect_mac_ram_gb() if ram_gb is None else int(ram_gb)
    want_bits = int(select_bits_for_ram(eff_ram, explicit_bits)) if explicit_bits else None

    env_dir = os.environ.get("QWEN_NEXT_MODEL_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser()
        ok, _, _ = is_valid_mlx_qwen_next_dir(p, require_quantized=False)
        if ok:
            return p.resolve()

    candidate_dirs: List[Path] = []
    home = Path.home()

    mlx_serve_dir = home / ".mlx-serve" / "models"
    if mlx_serve_dir.is_dir():
        for sub in sorted(mlx_serve_dir.rglob("config.json")):
            if "flash-next" in str(sub.parent).lower() or "qwen3.8-flash" in str(sub.parent).lower():
                candidate_dirs.append(sub.parent)

    hf_hubs = [home / ".cache" / "huggingface" / "hub"]
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        hf_hubs.insert(0, Path(hf_home).expanduser() / "hub")
    hf_hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip()
    if hf_hub_cache:
        hf_hubs.insert(0, Path(hf_hub_cache).expanduser())

    seen_hubs = set()
    for hub in hf_hubs:
        if not hub.is_dir() or hub in seen_hubs:
            continue
        seen_hubs.add(hub)
        for repo_dir in sorted(hub.glob("models--*Flash-Next*")):
            snaps = repo_dir / "snapshots"
            if snaps.is_dir():
                for snap in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                    candidate_dirs.append(snap)

    # Filter to packs that fit comfortably in unified RAM (leaving ~8 GB for macOS + KV cache)
    max_ram_budget = max(56.0, float(eff_ram) - 8.0)
    scored: List[Tuple[Tuple[int, float], Path]] = []
    for cand in candidate_dirs:
        ok, bits, active_gb = is_valid_mlx_qwen_next_dir(cand, require_quantized=True)
        if not ok:
            continue
        if want_bits is not None and bits != want_bits:
            continue
        if want_bits is None and active_gb > max_ram_budget:
            continue
        # Prefer highest precision that fits within unified RAM budget, preferring SSD-sidecar packs
        has_sidecar = int((cand / "ngram_table.bin").is_file() or (cand / "ngram-table.safetensors").is_file())
        scored.append(((bits * 10 + has_sidecar, -active_gb), cand.resolve()))

    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def resolve_adapter_checkpoint(
    checkpoint: Optional[str] = None,
    *,
    variant: str = "merged",
    repo_id: Optional[str] = None,
    cache_dir: Optional[str | Path] = None,
) -> Tuple[Path, Optional[Path]]:
    """Resolve local `.safetensors` path or download from Hugging Face Hub."""
    if checkpoint:
        cand = Path(checkpoint).expanduser()
        if cand.is_file():
            mp = cand.with_suffix(".json")
            return cand.resolve(), (mp.resolve() if mp.is_file() else None)
        if cand.is_dir():
            for name in ("ckpt_final.safetensors", "ckpt_0024.safetensors"):
                f = cand / name
                if f.is_file():
                    mp = f.with_suffix(".json")
                    return f.resolve(), (mp.resolve() if mp.is_file() else None)
        if ":" in checkpoint and not cand.exists():
            r_id, rel = checkpoint.split(":", 1)
            from huggingface_hub import hf_hub_download

            kw = {"cache_dir": str(cache_dir)} if cache_dir else {}
            ck = Path(hf_hub_download(repo_id=r_id, filename=rel, **kw)).resolve()
            js = None
            if rel.endswith(".safetensors"):
                try:
                    js = Path(
                        hf_hub_download(repo_id=r_id, filename=rel[: -len(".safetensors")] + ".json", **kw)
                    ).resolve()
                except Exception:
                    js = None
            return ck, js

    if variant not in ADAPTER_VARIANTS:
        raise ValueError(f"Unknown adapter variant {variant!r}; choose from {sorted(ADAPTER_VARIANTS)}")
    def_repo, ckpt_rel, meta_rel = ADAPTER_VARIANTS[variant]
    eff_repo = repo_id or def_repo
    from huggingface_hub import hf_hub_download

    kw = {"cache_dir": str(cache_dir)} if cache_dir else {}
    local_ckpt = Path(hf_hub_download(repo_id=eff_repo, filename=ckpt_rel, **kw)).resolve()
    local_meta = Path(hf_hub_download(repo_id=eff_repo, filename=meta_rel, **kw)).resolve()
    return local_ckpt, local_meta


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Probe local Qwen3.8-Flash-Next MLX packs and RAM tier")
    ap.add_argument("--probe-local", action="store_true")
    ap.add_argument("--default-repo", action="store_true")
    ap.add_argument("--tier-info", action="store_true")
    ap.add_argument("--ram-gb", type=int, default=None)
    ap.add_argument("--bits", default=None)
    args = ap.parse_args()

    ram = args.ram_gb if args.ram_gb is not None else detect_mac_ram_gb()
    if args.probe_local:
        found = find_local_qwen_next_base(ram_gb=ram, explicit_bits=args.bits)
        if found is not None:
            print(str(found))
        return
    if args.default_repo:
        print(default_hf_repo_for_ram(ram_gb=ram, explicit_bits=args.bits))
        return
    if args.tier_info:
        bits = select_bits_for_ram(ram, args.bits)
        info = dict(HF_TIERS_BY_BITS[bits])
        info["bits"] = bits
        info["ram_gb"] = ram
        found = find_local_qwen_next_base(ram_gb=ram, explicit_bits=args.bits)
        info["local_pack"] = str(found) if found is not None else None
        print(json.dumps(info))


if __name__ == "__main__":
    _cli()
