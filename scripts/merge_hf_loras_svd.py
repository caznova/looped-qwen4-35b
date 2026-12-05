#!/usr/bin/env python3
"""Exact QR+SVD multi-LoRA merger for `looped_qwen4_moe` (`qwen4_moe` / `qwen4_exp`).

Merges arbitrary PEFT LoRA adapters (targeting attention, GatedDeltaNet, MoE router,
shared_expert, and `lm_head`) into ONE compact pre-transposed BF16 sidecar
(`extra_svd_lora.safetensors` + `extra_svd_lora.json`) for zero-extra-dispatch
loading via `Linear.lora_refs` in `liblooped_qwen4_moe.dylib`.

Because core layers `core_start..core_end-1` execute `T` times per token in
`Looped-Qwen4-35B-A3B`, applies an optional recurrent dampening factor (`core_damp`,
default `1 / sqrt(T)`) to trunk LoRAs inside the recurrent core so non-looped HF
adapters don't over-amplify across `T=3` passes, while keeping `lm_head`, prelude,
and coda at full configured weight.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import numpy as np

PREFIXES = (
    "base_model.model.language_model.model.",
    "base_model.model.model.language_model.",
    "base_model.model.language_model.",
    "base_model.model.model.",
    "base_model.model.",
    "language_model.model.",
    "model.language_model.",
    "model.",
)

LAYER_RE = re.compile(r"^layers\.(\d+)\.")


def canonical_key(raw_key: str) -> Tuple[str, str]:
    k = raw_key
    for p in PREFIXES:
        if k.startswith(p):
            k = k[len(p) :]
            break
    k = k.replace(".default.", ".")
    for suf in (".lora_A.weight", ".lora_B.weight", ".lora_A", ".lora_B"):
        if k.endswith(suf):
            return k[: -len(suf)], ("A" if "lora_A" in suf else "B")
    return k, "?"


def qr_svd_merge(
    terms: List[Tuple[np.ndarray, np.ndarray, float]],
    max_rank: int,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Exact thin-QR + core-SVD decomposition of sum_i scale_i * (B_i @ A_i).

    Inputs:
        terms: list of (A_i [r_i, in], B_i [out, r_i], eff_scale_i) in float32.
        max_rank: upper rank cap (0 = exact full stacked rank).

    Returns:
        a_t: [in, r_out] float32
        b_eff_t: [r_out, out] float32
        energy_retained: fraction of Frobenius^2 energy retained in [0, 1]
        r_out: effective output rank
    """
    if len(terms) == 1:
        A, B, sc = terms[0]
        r_in = A.shape[0]
        if max_rank <= 0 or r_in <= max_rank:
            # Fast lossless path: split |scale| symmetrically into A^T and B^T
            sgn = 1.0 if sc >= 0.0 else -1.0
            mag = math.sqrt(abs(sc))
            a_t = (A.T * mag).astype(np.float32)
            b_eff_t = (B.T * (sgn * mag)).astype(np.float32)
            return a_t, b_eff_t, 1.0, r_in

    B_cat = np.concatenate([B * sc for (_, B, sc) in terms], axis=1).astype(np.float64)  # [out, R]
    A_cat = np.concatenate([A for (A, _, _) in terms], axis=0).astype(np.float64)  # [R, in]

    # Thin QR: B_cat = Qb @ Rb ([out, k] @ [k, R]), A_cat^T = Qa @ Ra ([in, k] @ [k, R])
    Qb, Rb = np.linalg.qr(B_cat, mode="reduced")
    Qa, Ra = np.linalg.qr(A_cat.T, mode="reduced")

    # Core matrix M = Rb @ Ra^T ([kb, ka]), exact SVD of B_cat @ A_cat = Qb @ U @ diag(S) @ V^T @ Qa^T
    M = Rb @ Ra.T
    U, S, Vt = np.linalg.svd(M, full_matrices=False)

    total_e = float(np.sum(S * S))
    if total_e <= 1e-24:
        r_out = 1
        return (
            np.zeros((A_cat.shape[1], r_out), dtype=np.float32),
            np.zeros((r_out, B_cat.shape[0]), dtype=np.float32),
            1.0,
            r_out,
        )

    # Drop numerical zeros (< 1e-6 * s0)
    nz = int(np.sum(S > S[0] * 1e-6))
    r_out = max(1, nz)
    if max_rank > 0:
        r_out = min(r_out, max_rank)

    S_k = S[:r_out]
    kept_e = float(np.sum(S_k * S_k))
    energy = kept_e / total_e

    sqrt_s = np.sqrt(S_k)
    # delta(x) = x @ a_t @ b_eff_t == x @ (Qa @ V_k @ diag(sqrt_s)) @ (diag(sqrt_s) @ U_k^T @ Qb^T)
    a_t = ((Qa @ Vt[:r_out, :].T) * sqrt_s[None, :]).astype(np.float32)  # [in, r_out]
    b_eff_t = (sqrt_s[:, None] * (Qb @ U[:, :r_out]).T).astype(np.float32)  # [r_out, out]
    return a_t, b_eff_t, energy, r_out


def main() -> None:
    ap = argparse.ArgumentParser(description="QR+SVD merge multiple PEFT LoRAs for looped_qwen4_moe")
    ap.add_argument(
        "--adapter",
        action="append",
        required=True,
        help="Spec as name=dir:weight (repeatable)",
    )
    ap.add_argument("--out-dir", required=True, help="Output directory for extra_svd_lora.{safetensors,json}")
    ap.add_argument("--max-rank", type=int, default=32, help="SVD rank cap for merged multi-adapter projections (0=exact)")
    ap.add_argument("--core-start", type=int, default=12)
    ap.add_argument("--core-end", type=int, default=28)
    ap.add_argument("--core-damp", type=float, default=1.0 / math.sqrt(3.0), help="Scale factor inside recurrent core layers")
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    args = ap.parse_args()

    out_dt = mx.bfloat16 if args.dtype == "bfloat16" else mx.float16
    grouped: Dict[str, List[Tuple[str, np.ndarray, np.ndarray, float]]] = {}
    adapter_summary: List[Dict[str, Any]] = []

    for spec in args.adapter:
        name, rest = spec.split("=", 1)
        dir_str, w_str = rest.rsplit(":", 1)
        weight = float(w_str)
        adir = Path(dir_str)
        cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
        r = int(cfg["r"])
        alpha = float(cfg["lora_alpha"])
        peft_scale = alpha / float(r) if r > 0 else 1.0
        raw = mx.load(str(adir / "adapter_model.safetensors"))

        pairs: Dict[str, Dict[str, np.ndarray]] = {}
        for k, v in raw.items():
            if "visual" in k or "vision" in k:
                continue
            ck, role = canonical_key(k)
            if role in ("A", "B"):
                pairs.setdefault(ck, {})[role] = np.asarray(v.astype(mx.float32))

        n_used = 0
        for ck, ab in pairs.items():
            if "A" not in ab or "B" not in ab:
                continue
            eff_scale = weight * peft_scale
            m = LAYER_RE.match(ck)
            if m:
                lid = int(m.group(1))
                if args.core_start <= lid < args.core_end:
                    eff_scale *= float(args.core_damp)
            grouped.setdefault(ck, []).append((name, ab["A"], ab["B"], eff_scale))
            n_used += 1

        adapter_summary.append(
            {
                "name": name,
                "dir": str(adir),
                "weight": weight,
                "r": r,
                "lora_alpha": alpha,
                "peft_scale": peft_scale,
                "num_pairs": n_used,
            }
        )
        print(f"[load] {name:20s} r={r:2d} alpha={alpha:4.1f} w={weight:.3f} pairs={n_used}", flush=True)

    exported: Dict[str, mx.array] = {}
    energies: List[float] = []
    merged_multi = 0
    single_only = 0
    max_r_seen = 0

    for ck in sorted(grouped.keys()):
        entries = grouped[ck]
        terms = [(a, b, sc) for (_, a, b, sc) in entries]
        a_t, b_eff_t, energy, r_out = qr_svd_merge(terms, max_rank=args.max_rank)
        energies.append(energy)
        max_r_seen = max(max_r_seen, r_out)
        if len(terms) > 1:
            merged_multi += 1
        else:
            single_only += 1
        exported[f"extra.{ck}.a_t"] = mx.array(a_t).astype(out_dt)
        exported[f"extra.{ck}.b_eff_t"] = mx.array(b_eff_t).astype(out_dt)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_st = out_dir / "extra_svd_lora.safetensors"
    mx.save_safetensors(str(out_st), exported)
    sha = hashlib.sha256(out_st.read_bytes()).hexdigest()

    meta = {
        "format": "mlx_serve_looped_qwen4_extra_svd_v1",
        "sha256": sha,
        "dtype": args.dtype,
        "max_rank": args.max_rank,
        "max_rank_actual": max_r_seen,
        "core_start": args.core_start,
        "core_end": args.core_end,
        "core_damp": round(float(args.core_damp), 6),
        "total_projections": len(grouped),
        "merged_multi_projections": merged_multi,
        "single_projections": single_only,
        "tensor_count": len(exported),
        "size_mb": round(out_st.stat().st_size / (1024 * 1024), 2),
        "min_energy_retained": round(min(energies) if energies else 1.0, 6),
        "mean_energy_retained": round(sum(energies) / max(1, len(energies)), 6),
        "adapters": adapter_summary,
    }
    (out_dir / "extra_svd_lora.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
