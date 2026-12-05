#!/usr/bin/env python3
"""Phase 1A: Fast HBM Boundary-16 Anchor Producer (`embed + L0..15 + 51.2 GiB FP8 PLE` -> `20 KB/tok` NVMe).

On `1x H200 (141 GiB)`, `embed_tokens + L0..15 + 51.2 GiB FP8 PLE` totals `~95.7 GiB`, fitting
100% inside HBM3e (`4.8 TB/s`) with `~45 GiB` free. Every document is encoded individually
(preventing cross-document PLE dilated-conv or GDN state bleed) and written with SHA-256 receipts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from looped_presets import add_preset_argument, apply_preset, get_preset, preset_summary_json  # noqa: E402
from looped_qwen_next.anchor_store import BoundaryAnchorStore  # noqa: E402
from looped_qwen_next.loop_math import LoopNextConfig  # noqa: E402
from looped_qwen_next.model import LoopedQwen4Exp  # noqa: E402


def compute_think_token_mask(input_ids: torch.Tensor, think_start_id: int, think_end_id: int, prompt_len: int) -> torch.Tensor:
    """Mark tokens strictly inside assistant `<think> ... </think>` spans (`next-token` prediction positions)."""
    ids = input_ids.tolist()
    n = len(ids)
    mask = [False] * n
    in_think = False
    for pos in range(max(0, prompt_len - 2), n):
        tok = ids[pos]
        if tok == think_start_id:
            in_think = True
        if in_think and pos >= max(0, prompt_len - 1):
            mask[pos] = True
        if tok == think_end_id:
            in_think = False
    return torch.tensor(mask, dtype=torch.bool)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Produce SHA-256 verified Boundary-16 FP8 anchors")
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--rows-jsonl", type=str, required=True, help="Verified tokenized rows JSONL")
    ap.add_argument("--anchor-store", type=str, required=True)
    add_preset_argument(ap)
    # Preset-governed options default to None so an explicit CLI value always wins over the preset
    # (qwen4-exp -> core_start 16; qwen4-35b-a3b -> core_start 12).
    ap.add_argument("--core-start", type=int, default=None, help="Boundary layer (default: preset, 16 for Flash-Next / 12 for Qwen4-35B-A3B)")
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--think-start-id", type=int, default=None)
    ap.add_argument("--think-end-id", type=int, default=None)
    args = ap.parse_args(argv)
    preset = get_preset(args.preset)
    apply_preset(
        args,
        preset,
        mapping={"core_start": "core_start", "max_seq_len": "max_seq_len", "think_start_id": "think_start_id", "think_end_id": "think_end_id"},
    )
    return args


def main() -> None:
    args = parse_args()
    preset = get_preset(getattr(args, "preset", None))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from looped_qwen_next.anchor_store import load_qwen4_fp8_causal_lm_selective

    # Auto-detect VRAM per model depth: 40L Qwen4-35B-A3B carries only a ~20.5 GiB PLE (+10.5 GiB L0..11 stem), so on
    # any >=65 GiB GPU (80 GB H100 NVL, 141 GB H200) the PLE stays 100% in HBM (major Prelude speedup on H100!); the
    # 48L Flash-Next with its 51.2 GiB PLE still needs >=115 GB (H200/B200). Smaller GPUs park the PLE in host RAM.
    n_layers_cfg = preset.num_hidden_layers
    try:
        raw_cfg = json.loads((Path(args.model_path) / "config.json").read_text(encoding="utf-8"))
        n_layers_cfg = int(raw_cfg.get("text_config", raw_cfg).get("num_hidden_layers", n_layers_cfg))
    except (OSError, ValueError, TypeError):
        pass  # remote HF repo id or unreadable config.json: fall back to the preset depth
    ple_hbm_floor = 65.0 if n_layers_cfg <= 40 else 115.0
    vram_gib = (torch.cuda.get_device_properties(device).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    ple_dev = device if (device.type != "cuda" or vram_gib >= ple_hbm_floor) else torch.device("cpu")
    print(f"[anchor-init] device={device} vram_gib={vram_gib:.1f} layers={n_layers_cfg} ple_hbm_floor={ple_hbm_floor:.1f} ple_device={ple_dev}", flush=True)
    print(f"[anchor-init] preset={preset.name} core_start={args.core_start} "
          f"(model {preset.base_model}, {preset.num_hidden_layers}L, D={preset.hidden_size})", flush=True)

    base_lm = load_qwen4_fp8_causal_lm_selective(
        args.model_path,
        mode="prelude",
        core_start=args.core_start,
        compute_dtype=torch.bfloat16,
        device=device,
        ple_device=ple_dev,
    )
    # Geometry (hidden_size, hc_count) is read from the loaded base model config so Flash-Next (D=2560) and
    # Qwen4-35B-A3B (D=2048) both satisfy LoopedQwen4Exp's strict config check; never hard-code 2560.
    model_hidden = int(getattr(base_lm.config, "hidden_size", preset.hidden_size))
    model_hc = int(getattr(base_lm.config, "hc_count", preset.hc_count))
    model_layers = int(getattr(base_lm.config, "num_hidden_layers", preset.num_hidden_layers))
    if model_layers != preset.num_hidden_layers:
        print(
            f"[anchor-init] WARN: preset {preset.name} expects {preset.num_hidden_layers}L but model has {model_layers}L "
            f"(core_start={args.core_start})",
            flush=True,
        )
    loop_cfg = LoopNextConfig(
        core_start=args.core_start,
        core_end=args.core_start,
        mixer_layers=(),
        coda_lora_layers=0,
        coda_lora_rank=0,
        hidden_size=model_hidden,
        hc_count=model_hc,
    )
    model = LoopedQwen4Exp(base_lm, loop_cfg)
    model.eval()

    store = BoundaryAnchorStore(args.anchor_store)
    existing = {m.row_id for m in store.entries()}
    meta_path = Path(args.anchor_store) / "producer_config.json"
    try:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            preset_summary_json(
                preset,
                model_path=str(args.model_path),
                core_start=args.core_start,
                hidden_size=model_hidden,
                hc_count=model_hc,
                num_hidden_layers=model_layers,
                think_start_id=args.think_start_id,
                think_end_id=args.think_end_id,
                max_seq_len=args.max_seq_len,
            )
            + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass

    t0 = time.perf_counter()
    total_tok = 0
    written = 0

    with torch.no_grad():
        for line in Path(args.rows_jsonl).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row["row_id"])
            if row_id in existing:
                continue

            ids_list = row["input_ids"][: args.max_seq_len]
            prompt_len = min(int(row["prompt_len"]), len(ids_list))
            input_ids = torch.tensor(ids_list, dtype=torch.long, device=device).unsqueeze(0)

            stream_h = model.produce_boundary_anchor(input_ids)

            think_mask = compute_think_token_mask(
                input_ids.squeeze(0).cpu(), args.think_start_id, args.think_end_id, prompt_len
            )
            store.write_entry(
                row_id=row_id,
                anchor_h=stream_h.squeeze(0),
                input_ids=input_ids.squeeze(0),
                prompt_len=prompt_len,
                think_mask=think_mask,
                effort=row.get("effort", "xhigh"),
                bucket=row.get("bucket", "sup"),
            )
            total_tok += len(ids_list)
            written += 1
            if written % 20 == 0 or written == 1:
                dt = time.perf_counter() - t0
                print(
                    json.dumps(
                        {"written": written, "total_tokens": total_tok, "tok_per_s": round(total_tok / max(dt, 1e-6), 1)}
                    ),
                    flush=True,
                )

    dt = time.perf_counter() - t0
    print(
        json.dumps(
            {"status": "done", "written": written, "total_tokens": total_tok, "tok_per_s": round(total_tok / max(dt, 1e-6), 1)}
        )
    )


if __name__ == "__main__":
    main()
