#!/usr/bin/env python3
"""Export a trained `LoopedQwen4Exp` `.safetensors` checkpoint into pre-folded `mlx-serve`
sidecar format (`loop_adapter_mlx.safetensors` + `loop_adapter_mlx.json`) for zero-overhead
Apple Silicon (`M5 Max` / `MacStudio`) recurrent-depth inference on `qwen4_exp`.

Pre-folds `(p_eff, rem_eff)` horizon scales into `B_eff^{(p)}` and `tanh(g_state^{(p)})`
for a target `num_passes = T` (default `T = 3`, `loop_cd_omega = 0.15`), so `mlx-serve`
executes pure BF16 low-rank matmuls + 4-stream workspace entry without runtime gate algebra.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

import safetensors.torch as st_torch
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from looped_qwen_next.loop_math import LoopNextConfig  # noqa: E402
from looped_qwen_next.model import (  # noqa: E402
    convert_alesha_v3_state_dict,
    infer_loop_config_from_ckpt,
    is_alesha_v3_state_dict,
    resolve_checkpoint_spec,
)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Pre-fold LoopedQwen4Exp checkpoint for mlx-serve qwen4_exp runtime")
    ap.add_argument(
        "--ckpt",
        default="sliderforthewin/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors",
        help="Input .safetensors path or HF spec (defaults to sliderforthewin/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors)",
    )
    ap.add_argument("--out-dir", required=True, help="Output directory for mlx-serve sidecar bundle")
    ap.add_argument("--num-passes", type=int, default=None, help="Target pass count T (defaults to checkpoint num_passes)")
    ap.add_argument("--cd-omega", type=float, default=None, help="LoopCD omega override (defaults to checkpoint config)")
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    args = ap.parse_args(argv)

    ckpt_path, meta_path = resolve_checkpoint_spec(str(args.ckpt))
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path and meta_path.exists()) else {}
    raw_loaded = st_torch.load_file(str(ckpt_path), device="cpu")
    was_alesha_v3 = is_alesha_v3_state_dict(raw_loaded)
    lcfg = infer_loop_config_from_ckpt(meta, raw_loaded)
    cd_omega = float(lcfg.loop_cd_omega if args.cd_omega is None else args.cd_omega)
    out_dt = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    if was_alesha_v3:
        raw, bridges = convert_alesha_v3_state_dict(
            raw_loaded,
            core_start=lcfg.core_start,
            core_end=lcfg.core_end,
            hc_count=lcfg.hc_count,
            hidden_size=lcfg.hidden_size,
        )
    else:
        raw = raw_loaded
        bridges = {}
    T = int(lcfg.num_passes if args.num_passes is None else args.num_passes)
    drm = bool(getattr(lcfg, "delta_rms_match", False))
    exported: Dict[str, torch.Tensor] = {}

    # 1. Pre-fold `FourStreamWorkspaceEntry` per extra pass `p = 1 .. T - 1`
    exported["workspace_entry.norm_s.weight"] = raw["workspace_entry.norm_s.weight"].float()
    exported["workspace_entry.norm_a.weight"] = raw["workspace_entry.norm_a.weight"].float()
    exported["workspace_entry.entry_a_t"] = raw["workspace_entry.entry_a"].to(out_dt).t().contiguous()
    exported["workspace_entry.entry_b_t"] = raw["workspace_entry.entry_b"].to(out_dt).t().contiguous()

    for p in range(1, T):
        p_eff, r_eff = lcfg.pass_indices(p, T)
        gs = raw["workspace_entry.g_state_base"].float()
        gm = raw["workspace_entry.g_mix_base"].float()
        if "workspace_entry.g_state_pass" in raw:
            gs = gs + raw["workspace_entry.g_state_pass"][p_eff].float() + raw["workspace_entry.g_state_rem"][r_eff].float()
            gm = gm + raw["workspace_entry.g_mix_pass"][p_eff].float() + raw["workspace_entry.g_mix_rem"][r_eff].float()
        exported[f"pass.{p}.workspace_entry.gs_tanh"] = torch.tanh(gs).contiguous()
        # v4 (`delta_rms_match`): runtime uses `tanh(gm) * rms_match(delta, af)`; legacy uses `gm * delta`.
        exported[f"pass.{p}.workspace_entry.gm"] = (torch.tanh(gm) if drm else gm).contiguous()

    # 2. Pre-fold `GroupedCrossPassMixer` per macro-block boundary & pass `p = 1 .. T - 1`
    for lid in lcfg.mixer_layers:
        pfx = f"cross_pass_mixers.{lid}"
        exported[f"mixer.{lid}.norm.weight"] = raw[f"{pfx}.norm.weight"].float()
        exported[f"mixer.{lid}.mix_a_t"] = raw[f"{pfx}.mix_a"].to(out_dt).t().contiguous()
        exported[f"mixer.{lid}.mix_b_t"] = raw[f"{pfx}.mix_b"].to(out_dt).t().contiguous()
        for p in range(1, T):
            p_eff, r_eff = lcfg.pass_indices(p, T)
            g = raw[f"{pfx}.gamma"].float()
            dk = raw[f"{pfx}.delta_kappa"].float()
            if f"{pfx}.gamma_pass" in raw:
                g = g + raw[f"{pfx}.gamma_pass"][p_eff].float() + raw[f"{pfx}.gamma_rem"][r_eff].float()
                dk = dk + raw[f"{pfx}.dkappa_pass"][p_eff].float() + raw[f"{pfx}.dkappa_rem"][r_eff].float()
            # v4: `x + tanh(dk) * x + tanh(g) * rms_match(delta, x)`; legacy: `x + dk * x + g * delta`.
            exported[f"pass.{p}.mixer.{lid}.gamma"] = (torch.tanh(g) if drm else g).contiguous()
            exported[f"pass.{p}.mixer.{lid}.one_plus_dkappa"] = (1.0 + (torch.tanh(dk) if drm else dk)).contiguous()

    # 3. Pre-fold Core (`p = 1..T-1`) and Coda Stem LoRA pairs `(A.T, B_eff.T)`
    lora_bases = sorted({k[: -len(".lora_a")] for k in raw if k.endswith(".lora_a")})
    for base_k in lora_bases:
        a = raw[f"{base_k}.lora_a"].float()
        b = raw[f"{base_k}.lora_b"].float()
        r = a.shape[0]
        scale = lcfg.lora_alpha / float(max(1, r))
        lid = int(base_k.split(".")[1])
        if lid < lcfg.core_end:
            for p in range(1, T):
                p_eff, r_eff = lcfg.pass_indices(p, T)
                gate = torch.ones(r, dtype=torch.float32)
                if f"{base_k}.pass_delta" in raw:
                    gate = gate + raw[f"{base_k}.pass_delta"][p_eff].float() + raw[f"{base_k}.rem_delta"][r_eff].float()
                b_eff = (b * (gate.unsqueeze(0) * scale)).to(out_dt)
                exported[f"pass.{p}.{base_k}.a_t"] = a.to(out_dt).t().contiguous()
                exported[f"pass.{p}.{base_k}.b_eff_t"] = b_eff.t().contiguous()
        else:
            b_eff = (b * scale).to(out_dt)
            exported[f"coda.{base_k}.a_t"] = a.to(out_dt).t().contiguous()
            exported[f"coda.{base_k}.b_eff_t"] = b_eff.t().contiguous()

    for bk, bt in bridges.items():
        exported[bk] = bt.to(out_dt).contiguous() if bt.ndim >= 2 else bt.float().contiguous()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_st = out_dir / "loop_adapter_mlx.safetensors"
    st_torch.save_file(exported, str(out_st))
    sha = hashlib.sha256(out_st.read_bytes()).hexdigest()

    sidecar = {
        "format": "mlx_serve_looped_qwen4_exp_v1",
        "model_family": "qwen4_moe" if int(lcfg.hidden_size) == 2048 else "qwen4_exp",
        "delta_rms_match": drm,
        "gates_prefolded_tanh": drm,
        "source_ckpt": ckpt_path.name,
        "source_schema": "alesha_v3" if was_alesha_v3 else "looped_qwen4_exp_v1",
        "sha256": sha,
        "num_passes": T,
        "core_start": lcfg.core_start,
        "core_end": lcfg.core_end,
        "hc_count": lcfg.hc_count,
        "hidden_size": lcfg.hidden_size,
        "mixer_layers": list(lcfg.mixer_layers),
        "mixer_source": lcfg.mixer_source,
        "s_hat_mode": lcfg.s_hat_mode,
        "coda_lora_layers": lcfg.coda_lora_layers,
        "gate_lora_rank": lcfg.gate_lora_rank,
        "coda_gate_lora_rank": lcfg.coda_gate_lora_rank,
        "loop_cd_omega": cd_omega,
        "loop_cd_ref": lcfg.loop_cd_ref,
        "loop_cd_rms_mode": lcfg.loop_cd_rms_mode,
        "has_dflash_bridges": bool(bridges),
        "dtype": args.dtype,
        "tensor_count": len(exported),
    }
    (out_dir / "loop_adapter_mlx.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(sidecar, indent=2))


if __name__ == "__main__":
    main()
