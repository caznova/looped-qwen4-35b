#!/usr/bin/env python3
"""Fuse one or more Hugging Face PEFT LoRA adapters directly into an MLX quantized Qwen4 pack.

Key properties:
- Zero SVD rank truncation: computes exact sum ΔW = Σ w_i * (alpha_i / r_i) * (B_i @ A_i) in FP32.
- Zero-copy symlinks for all untouched shards (e.g., 26/33 shards = ~29 GB of MoE experts & PLE).
- Supports lossless-grade 8-bit re-quantization of fused projections (via per-layer `config.json`
  `quantization` overrides) while keeping sibling row-joined GDN/QKV projections matched so
  mlx-serve preserves all fused row-joined projection groups.
- Processes one shard at a time (~3-4 GB peak RAM on Apple Silicon).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np


PREFIXES = (
    "base_model.model.model.language_model.",
    "base_model.model.language_model.model.",
    "base_model.model.model.",
    "base_model.model.",
)


def strip_peft_prefix(module_name: str) -> str:
    for pfx in PREFIXES:
        if module_name.startswith(pfx):
            return module_name[len(pfx) :]
    return module_name


def parse_adapter_spec(spec: str) -> tuple[str, Path, float]:
    """Parse `name=path:weight` or `path:weight`."""
    if "=" in spec:
        name, rest = spec.split("=", 1)
    else:
        name, rest = "", spec
    if ":" in rest:
        path_s, w_s = rest.rsplit(":", 1)
        weight = float(w_s)
    else:
        path_s, weight = rest, 1.0
    p = Path(path_s).expanduser().resolve()
    if not name:
        name = p.name
    return name, p, weight


def load_adapter_pairs(adapter_dir: Path) -> tuple[float, dict[str, tuple[mx.array, mx.array]], dict]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    peft_scale = alpha / float(r)
    raw = mx.load(str(adapter_dir / "adapter_model.safetensors"))
    a_map: dict[str, mx.array] = {}
    b_map: dict[str, mx.array] = {}
    for k, v in raw.items():
        if ".lora_A." in k:
            m = strip_peft_prefix(k.split(".lora_A.")[0])
            a_map[m] = v
        elif ".lora_B." in k:
            m = strip_peft_prefix(k.split(".lora_B.")[0])
            b_map[m] = v
    pairs = {}
    for m in sorted(set(a_map) & set(b_map)):
        pairs[m] = (a_map[m], b_map[m])
    return peft_scale, pairs, {"r": r, "lora_alpha": alpha, "peft_scale": peft_scale, "num_pairs": len(pairs)}


def resolve_base_key(mod: str, weight_map: dict[str, str]) -> str:
    cands = ["language_model.lm_head", "lm_head"] if mod == "lm_head" else [f"language_model.model.{mod}", f"model.{mod}"]
    for c in cands:
        if f"{c}.weight" in weight_map:
            return c
    raise KeyError(f"Could not resolve base weight for module {mod!r}")


def sibling_group_keys(base_key: str, weight_map: dict[str, str]) -> list[str]:
    """Return sibling keys in the same row-joined projection group (GDN-in or Attn-QKV)."""
    gdn_suffixes = (
        ".linear_attn.in_proj_qkv",
        ".linear_attn.in_proj_z",
        ".linear_attn.in_proj_a",
        ".linear_attn.in_proj_b",
    )
    attn_suffixes = (
        ".self_attn.q_proj",
        ".self_attn.k_proj",
        ".self_attn.v_proj",
    )
    for group in (gdn_suffixes, attn_suffixes):
        for sfx in group:
            if base_key.endswith(sfx):
                pfx = base_key[: -len(sfx)]
                return [f"{pfx}{s}" for s in group if f"{pfx}{s}.weight" in weight_map]
    return [base_key]


def infer_bits_gs(w: mx.array, s: mx.array, default_bits: int, default_gs: int) -> tuple[int, int]:
    # MLX affine packed layout: w.shape = [out, in * bits // 32], s.shape = [out, in // gs]
    # => bits * gs = 32 * w.shape[1] // s.shape[1]
    ratio = (32 * int(w.shape[1])) // int(s.shape[1])
    for gs in (default_gs, 64, 32, 128):
        if ratio % gs == 0 and (ratio // gs) in (2, 3, 4, 5, 6, 8):
            return ratio // gs, gs
    return default_bits, default_gs


def main() -> None:
    ap = argparse.ArgumentParser(description="Fuse HF PEFT LoRAs directly into an MLX quantized Qwen4 pack.")
    ap.add_argument("--base", required=True, help="Source MLX model directory")
    ap.add_argument("--out", required=True, help="Output MLX model directory")
    ap.add_argument("--adapter", action="append", required=True, help="Adapter spec: name=/path/to/peft:weight")
    ap.add_argument("--requant-bits", type=int, default=8, choices=[5, 6, 8], help="Bits for fused projections (default: 8 to avoid 5-bit double-quant loss)")
    ap.add_argument("--group-size", type=int, default=64, help="Group size for re-quantized projections (default: 64)")
    ap.add_argument("--keep-joined-siblings", action="store_true", default=True, help="Promote sibling QKV/GDN-in projections to same bits so mlx-serve keeps row-joined groups")
    args = ap.parse_args()

    t0 = time.perf_counter()
    base_dir = Path(args.base).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = cfg.setdefault("quantization", {"bits": 5, "group_size": 64, "mode": "affine"})
    default_bits = int(qcfg.get("bits", 5))
    default_gs = int(qcfg.get("group_size", 64))
    qmode = str(qcfg.get("mode", "affine"))

    index_path = base_dir / "model.safetensors.index.json"
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]

    # Load all adapters and group terms by resolved base module key
    adapter_meta = []
    delta_terms: dict[str, list[tuple[str, float, mx.array, mx.array]]] = {}
    for spec in args.adapter:
        name, adir, weight = parse_adapter_spec(spec)
        peft_scale, pairs, info = load_adapter_pairs(adir)
        eff_scale = weight * peft_scale
        info.update({"name": name, "dir": str(adir), "weight": weight, "effective_scale": eff_scale})
        adapter_meta.append(info)
        for mod, (a_arr, b_arr) in pairs.items():
            bkey = resolve_base_key(mod, weight_map)
            delta_terms.setdefault(bkey, []).append((name, eff_scale, a_arr, b_arr))
        print(f"[load] {name}: r={info['r']} alpha={info['lora_alpha']} w={weight} eff={eff_scale:.4f} modules={len(pairs)}")

    # Expand sibling row-joined keys if promoting bits (so mlx-serve keeps all 30 joined projection groups!)
    promote_only: set[str] = set()
    if args.requant_bits != default_bits and args.keep_joined_siblings:
        for bkey in list(delta_terms.keys()):
            for sib in sibling_group_keys(bkey, weight_map):
                if sib not in delta_terms:
                    promote_only.add(sib)

    all_targets = set(delta_terms.keys()) | promote_only
    shards_to_rewrite: dict[str, list[str]] = {}
    for bkey in sorted(all_targets):
        sh = weight_map[f"{bkey}.weight"]
        shards_to_rewrite.setdefault(sh, []).append(bkey)

    all_shards = sorted(set(weight_map.values()))
    print(f"[plan] {len(delta_terms)} fused modules + {len(promote_only)} joined-group siblings = {len(all_targets)} tensors across {len(shards_to_rewrite)}/{len(all_shards)} shards")
    print(f"[plan] requant_bits={args.requant_bits}, group_size={args.group_size}, mode={qmode}")

    # Symlink all untouched files (configs except config.json, tokenizers, untouched shards, mtp-drafter, etc.)
    for item in base_dir.iterdir():
        bn = item.name
        if bn == "config.json" or bn in shards_to_rewrite or bn == "fused_loras.json":
            continue
        dst = out_dir / bn
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(item, dst)

    rel_deltas = []
    requant_rmses = []
    fused_count = 0
    promoted_count = 0

    for sh_idx, (shard_name, keys_in_shard) in enumerate(sorted(shards_to_rewrite.items()), 1):
        st = time.perf_counter()
        print(f"[shard {sh_idx}/{len(shards_to_rewrite)}] loading {shard_name} ({len(keys_in_shard)} targets)...", flush=True)
        tensors = mx.load(str(base_dir / shard_name))
        for bkey in keys_in_shard:
            wk, sk, bk = f"{bkey}.weight", f"{bkey}.scales", f"{bkey}.biases"
            is_quant = sk in tensors
            if is_quant:
                in_bits, in_gs = infer_bits_gs(tensors[wk], tensors[sk], default_bits, default_gs)
                s_dtype = tensors[sk].dtype
                w_fp32 = mx.dequantize(
                    tensors[wk], tensors[sk], tensors.get(bk),
                    group_size=in_gs, bits=in_bits, mode=qmode,
                ).astype(mx.float32)
            else:
                s_dtype = tensors[wk].dtype
                w_fp32 = tensors[wk].astype(mx.float32)

            if bkey in delta_terms:
                w_norm = float(mx.sqrt(mx.sum(w_fp32 * w_fp32)).item())
                delta_sum = None
                for _name, eff_scale, a_arr, b_arr in delta_terms[bkey]:
                    # PEFT convention: A is [r, in], B is [out, r] -> ΔW = eff_scale * (B @ A) [out, in]
                    d_i = mx.matmul(b_arr.astype(mx.float32), a_arr.astype(mx.float32)) * eff_scale
                    delta_sum = d_i if delta_sum is None else (delta_sum + d_i)
                d_norm = float(mx.sqrt(mx.sum(delta_sum * delta_sum)).item())
                rel_deltas.append(d_norm / max(1e-12, w_norm))
                w_new = w_fp32 + delta_sum
                fused_count += 1
            else:
                w_new = w_fp32
                promoted_count += 1

            if is_quant:
                target_bits = args.requant_bits
                target_gs = args.group_size
                qw, qs, qb = mx.quantize(
                    w_new.astype(s_dtype), group_size=target_gs, bits=target_bits, mode=qmode
                )
                # Measure requantization RMSE on fused tensors
                if bkey in delta_terms:
                    w_rec = mx.dequantize(qw, qs, qb, group_size=target_gs, bits=target_bits, mode=qmode).astype(mx.float32)
                    err = float(mx.sqrt(mx.mean((w_new - w_rec) ** 2)).item())
                    rms = float(mx.sqrt(mx.mean(w_new ** 2)).item())
                    requant_rmses.append(err / max(1e-12, rms))
                tensors[wk] = qw
                tensors[sk] = qs
                if bk in tensors or qb is not None:
                    tensors[bk] = qb
                mx.eval(tensors[wk], tensors[sk], tensors[bk])
                if target_bits != default_bits or target_gs != default_gs:
                    qcfg[bkey] = {"bits": target_bits, "group_size": target_gs, "mode": qmode}
            else:
                tensors[wk] = w_new.astype(s_dtype)
                mx.eval(tensors[wk])

        out_shard = out_dir / shard_name
        if out_shard.is_symlink():
            out_shard.unlink()
        mx.save_safetensors(str(out_shard), tensors)
        del tensors
        gc.collect()
        mx.clear_cache()
        print(f"  saved {shard_name} ({out_shard.stat().st_size / (1024**3):.2f} GB) in {time.perf_counter() - st:.1f}s", flush=True)

    # Write updated config.json (with per-layer 8-bit quantization entries if requant_bits != default_bits)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "format": "mlx_fused_hf_loras_v1",
        "base_model": str(base_dir),
        "out_dir": str(out_dir),
        "default_bits": default_bits,
        "requant_bits": args.requant_bits,
        "group_size": args.group_size,
        "mode": qmode,
        "fused_projections": fused_count,
        "promoted_sibling_projections": promoted_count,
        "rewritten_shards": sorted(shards_to_rewrite.keys()),
        "untouched_symlinked_shards": len(all_shards) - len(shards_to_rewrite),
        "mean_rel_delta": round(float(np.mean(rel_deltas)), 6) if rel_deltas else 0.0,
        "max_rel_delta": round(float(np.max(rel_deltas)), 6) if rel_deltas else 0.0,
        "mean_requant_rel_rmse": round(float(np.mean(requant_rmses)), 6) if requant_rmses else 0.0,
        "max_requant_rel_rmse": round(float(np.max(requant_rmses)), 6) if requant_rmses else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "adapters": adapter_meta,
    }
    (out_dir / "fused_loras.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("\n=== FUSE COMPLETE ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
