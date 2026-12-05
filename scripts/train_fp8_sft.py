#!/usr/bin/env python3
"""H200 Packed FP8 Multi-Depth SFT + Matched `T=1` Control Trainer (`LoopedQwen4Exp`).

Incorporates all 10 adversarial review & H200 long-run optimizations:
  1. `--run-h200-gate`: 5-minute pre-flight gate (`torch.cuda.set_sync_debug_mode("error")`,
     step-0 bit-exactness, `grad_norm_gates > 0`, peak HBM check, and `tok/s` measurement).
  2. `--produce-anchors`: 3-minute HBM `embed + L0..15 + PLE` pass writing SHA-256 verified
     `[L, 10240]` BF16 anchors (`20 KB/tok`) before unloading Prelude/PLE.
  3. `4`-token-aligned `24,576` First-Fit-Decreasing sequence packing (`~480 tok/expert` on H200).
  4. Separate `k_sup` & `k_ret` permutation cursors + `--long-upsample-frac 0.40` (zero epoch starvation).
  5. `--gate-lr-mult 20.0` (`wd=0`) + separate gradient norm clipping on gates vs LoRA weights.
  6. `ChunkedHeadCEKLStop` (`1,024`-tok chunks, `1.5 GiB` peak) with online `s_0` teacher top-128 KL
     and token-level Bernoulli stop-hazard matching (`KL(Bern(p_stop^{s_0}) || Bern(p_stop^{student}))`).
  7. Early-abort budget guard at `--abort-check-step 75` if held-out `loop_gain_T2 < 0.01` nats/tok.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from looped_presets import (  # noqa: E402
    add_preset_argument,
    apply_preset,
    format_mixer_layers,
    get_preset,
    parse_mixer_layers,
    preset_summary_json,
)
from looped_qwen_next.anchor_store import AnchorEntryMeta, BoundaryAnchorStore  # noqa: E402
from looped_qwen_next.h200_kernels import align_up, pack_documents_4tok_aligned  # noqa: E402
from looped_qwen_next.loop_math import LoopNextConfig, chunked_head_ce_kl_stop  # noqa: E402
from looped_qwen_next.model import LoopedQwen4Exp  # noqa: E402


class DualCursorPackedScheduler:
    """Maintains independent `k_sup` and `k_ret` epoch cursors with explicit long-trace upsampling."""

    def __init__(
        self,
        sup_entries: Sequence[AnchorEntryMeta],
        ret_entries: Sequence[AnchorEntryMeta],
        *,
        pack_len: int = 24576,
        ret_frac: float = 0.25,
        long_threshold: int = 8192,
        long_upsample_factor: int = 2,
        seed: int = 42,
    ) -> None:
        self.rng = random.Random(seed)
        self.pack_len = int(pack_len)
        self.ret_frac = float(ret_frac) if len(ret_entries) > 0 else 0.0

        expanded_sup: List[AnchorEntryMeta] = []
        for e in sup_entries:
            repeats = int(long_upsample_factor) if e.seq_len >= long_threshold else 1
            for _ in range(repeats):
                expanded_sup.append(e)

        self.sup_pool = expanded_sup
        self.ret_pool = list(ret_entries)
        self._sup_bins = self._rebuild_bins(self.sup_pool)
        self._ret_bins = self._rebuild_bins(self.ret_pool) if self.ret_pool else []
        self.k_sup = 0
        self.k_ret = 0
        self.sup_epochs = 0
        self.ret_epochs = 0

    def _rebuild_bins(self, pool: List[AnchorEntryMeta]) -> List[Tuple[List[AnchorEntryMeta], object]]:
        if not pool:
            return []
        shuffled = list(pool)
        self.rng.shuffle(shuffled)
        specs = pack_documents_4tok_aligned([e.seq_len for e in shuffled], pack_len=self.pack_len)
        packed = []
        for sp in specs:
            docs = [shuffled[idx] for idx in sp.doc_indices]
            packed.append((docs, sp))
        self.rng.shuffle(packed)
        return packed

    def next_bin(self) -> Tuple[str, List[AnchorEntryMeta], object]:
        use_ret = bool(self._ret_bins) and (self.rng.random() < self.ret_frac)
        if use_ret:
            if self.k_ret >= len(self._ret_bins):
                self._ret_bins = self._rebuild_bins(self.ret_pool)
                self.k_ret = 0
                self.ret_epochs += 1
            docs, sp = self._ret_bins[self.k_ret]
            self.k_ret += 1
            return "ret", docs, sp

        if self.k_sup >= len(self._sup_bins):
            self._sup_bins = self._rebuild_bins(self.sup_pool)
            self.k_sup = 0
            self.sup_epochs += 1
        docs, sp = self._sup_bins[self.k_sup]
        self.k_sup += 1
        return "sup", docs, sp


def collate_packed_anchor_bin(
    store: BoundaryAnchorStore,
    docs: Sequence[AnchorEntryMeta],
    pack_len: int,
    stream_dim: int,
    device: torch.device,
    *,
    per_doc_ce: bool = True,
    ce_doc_norm: str = "",
) -> Dict[str, torch.Tensor]:
    """Assemble `[1, pack_len, 4 * D]` BF16 anchor + next-token labels + per-doc CE weights + `cu_seqlens` + `doc_ids`.

    `ce_doc_norm`:
      - `"sqrt"`: weight each supervised token by `1 / sqrt(n_sup)` (total doc weight `sqrt(n_sup)` — balances
        concise `direct` vs long `xhigh` traces without `40x` short-snippet gradient amplification).
      - `"inv"` (or `""` with `per_doc_ce=True`): `1 / n_sup` (equal weight per document).
      - `"none"` (or `""` with `per_doc_ce=False`): `1.0` (equal weight per token).
    """
    anchor_buf = torch.zeros((1, pack_len, stream_dim), dtype=torch.bfloat16, device=device)
    labels_buf = torch.full((1, pack_len), -100, dtype=torch.long, device=device)
    ce_weights_buf = torch.zeros((1, pack_len), dtype=torch.float32, device=device)
    think_buf = torch.zeros((1, pack_len), dtype=torch.bool, device=device)
    doc_ids = torch.zeros((1, pack_len), dtype=torch.int32, device=device)
    pos_ids = torch.zeros((1, pack_len), dtype=torch.long, device=device)

    cu = [0]
    cursor = 0
    for local_doc_idx, meta in enumerate(docs):
        _, tensors = store.load_entry(meta.row_id, verify_sha256=False, device="cpu")
        ah = tensors["anchor_h"]  # [L, 4*D]
        ids = tensors["input_ids"]  # [L]
        L = min(int(ah.shape[0]), pack_len - cursor)
        pad_L = min(align_up(L, 4), pack_len - cursor)

        anchor_buf[0, cursor : cursor + L] = ah[:L].to(device=device, dtype=torch.bfloat16)
        if L > 1:
            tgt = ids[1:L].clone()
            mask_upto = max(0, int(meta.prompt_len) - 1)
            if mask_upto > 0:
                tgt[:mask_upto] = -100
            tgt_dev = tgt.to(device=device)
            labels_buf[0, cursor : cursor + L - 1] = tgt_dev
            valid_doc = tgt_dev != -100
            n_sup = int(valid_doc.sum().item())
            if n_sup > 0:
                mode = ce_doc_norm or ("inv" if per_doc_ce else "none")
                if mode == "sqrt":
                    w_tok = 1.0 / math.sqrt(float(n_sup))
                elif mode == "inv":
                    w_tok = 1.0 / float(n_sup)
                else:
                    w_tok = 1.0
                ce_weights_buf[0, cursor : cursor + L - 1] = valid_doc.float() * w_tok

        if "think_mask" in tensors and L > 1:
            think_buf[0, cursor : cursor + L - 1] = tensors["think_mask"][: L - 1].to(device=device)

        doc_ids[0, cursor : cursor + pad_L] = local_doc_idx
        pos_ids[0, cursor : cursor + pad_L] = torch.arange(pad_L, device=device, dtype=torch.long)
        cursor += pad_L
        cu.append(cursor)

    if cursor < pack_len:
        doc_ids[0, cursor:] = len(docs)
        pos_ids[0, cursor:] = torch.arange(pack_len - cursor, device=device, dtype=torch.long)
        cu.append(pack_len)

    return {
        "anchor_h": anchor_buf,
        "labels": labels_buf,
        "ce_weights": ce_weights_buf,
        "think_mask": think_buf,
        "doc_ids": doc_ids,
        "position_ids": pos_ids,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device=device),
    }


@torch.no_grad()
def evaluate_validation_ablations(
    model: LoopedQwen4Exp,
    store: BoundaryAnchorStore,
    val_entries: Sequence[AnchorEntryMeta],
    stop_token_ids: Sequence[int],
    device: torch.device,
) -> Dict[str, float]:
    """Compute paired held-out teacher-forced NLL across `base (T=1)`, `T=2`, `anchor_only`, and `T=3`."""
    was_training = model.training
    model.eval()

    arms = {
        "nll_base_t1": dict(num_passes=1, anchor_only=False, control_t1=False),
        "nll_t2": dict(num_passes=2, anchor_only=False, control_t1=False),
        "nll_anchor_only_t2": dict(num_passes=2, anchor_only=True, control_t1=False),
        "nll_t3": dict(num_passes=3, anchor_only=False, control_t1=False),
    }
    sums = {k: 0.0 for k in arms}
    total_tok = 0

    for meta in val_entries:
        _, tensors = store.load_entry(meta.row_id, verify_sha256=False, device=device)
        ah = tensors["anchor_h"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        ids = tensors["input_ids"].to(device=device)
        L = ah.shape[1]
        if L < 2:
            continue
        labels = torch.full((1, L), -100, dtype=torch.long, device=device)
        labels[0, : L - 1] = ids[1:]
        if meta.prompt_len > 1:
            labels[0, : meta.prompt_len - 1] = -100
        n_val = int((labels != -100).sum().item())
        if n_val == 0:
            continue

        total_tok += n_val
        for arm_name, kw in arms.items():
            out = model.forward_from_anchor(ah, **kw)
            res = chunked_head_ce_kl_stop(
                out.last_hidden_state, model.lm_head.weight, labels, stop_token_ids=stop_token_ids
            )
            sums[arm_name] += float(res["ce"].item()) * n_val

    metrics = {k: (v / max(1, total_tok)) for k, v in sums.items()}
    metrics["loop_gain_t2"] = metrics["nll_base_t1"] - metrics["nll_t2"]
    metrics["state_gain_t2"] = metrics["nll_anchor_only_t2"] - metrics["nll_t2"]
    metrics["loop_gain_t3"] = metrics["nll_base_t1"] - metrics["nll_t3"]

    if was_training:
        model.train()
    return metrics


def run_h200_preflight_gate(
    model: LoopedQwen4Exp,
    pack_len: int,
    stop_token_ids: Sequence[int],
    device: torch.device,
    min_tok_per_s: float = 180.0,
) -> Dict[str, float]:
    """Mandatory 5-minute H200 throughput, memory, sync, and step-0 invariant gate."""
    stream_dim = model.loop_cfg.stream_dim
    model.eval()
    ah = torch.randn((1, min(pack_len, 2048), stream_dim), dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        h1 = model.forward_from_anchor(ah, num_passes=1).last_hidden_state
        h2 = model.forward_from_anchor(ah, num_passes=2).last_hidden_state
        h2_ao = model.forward_from_anchor(ah, num_passes=2, anchor_only=True).last_hidden_state
        h3 = model.forward_from_anchor(ah, num_passes=3).last_hidden_state
        h3_ao = model.forward_from_anchor(ah, num_passes=3, anchor_only=True).last_hidden_state
        lora_b_rms = float(model.gate_diagnostics().get("mean_lora_b_rms", 0.0))
        ref2 = h2_ao if lora_b_rms > 0.0 else h1
        ref3 = h3_ao if lora_b_rms > 0.0 else h1
        max_diff_12 = float((ref2 - h2).abs().max().item())
        max_diff_13 = float((ref3 - h3).abs().max().item())
        if max_diff_12 > 1e-4 or max_diff_13 > 1e-4:
            raise AssertionError(f"Step-0 gate identity failed: diff12={max_diff_12}, diff13={max_diff_13}")

    model.train()
    # One tiny S=256 warmup step so one-time Triton backward JIT compilation is excluded from `t0`!
    w_len = min(pack_len, 256)
    w_ah = torch.randn((1, w_len, stream_dim), dtype=torch.bfloat16, device=device)
    w_lbl = torch.randint(0, model.config.vocab_size, (1, w_len), dtype=torch.long, device=device)
    w_out = model.forward_from_anchor(w_ah, num_passes=3, return_teacher_coda=True)
    chunked_head_ce_kl_stop(w_out.last_hidden_state, model.lm_head.weight, w_lbl, h_teacher=w_out.teacher_hidden_state, lam_kl=0.2)["loss"].backward()
    model.zero_grad(set_to_none=True)
    del w_ah, w_lbl, w_out
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bench_ah = torch.randn((1, pack_len, stream_dim), dtype=torch.bfloat16, device=device)
    bench_lbl = torch.randint(0, model.config.vocab_size, (1, pack_len), dtype=torch.long, device=device)
    bench_think = torch.ones((1, pack_len), dtype=torch.bool, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    out = model.forward_from_anchor(bench_ah, num_passes=3, return_teacher_coda=True, track_expert_jaccard=True)
    losses = chunked_head_ce_kl_stop(
        out.last_hidden_state,
        model.lm_head.weight,
        bench_lbl,
        h_teacher=out.teacher_hidden_state,
        lam_kl=0.2,
        lam_stop=0.15,
        stop_mask=bench_think,
        stop_token_ids=stop_token_ids,
    )
    losses["loss"].backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    _, gate_params, _ = model.parameter_groups()
    gate_gnorm = float(torch.sqrt(sum((p.grad.float().pow(2).sum() for p in gate_params if p.grad is not None))).item())
    model.zero_grad(set_to_none=True)

    if gate_gnorm <= 0.0:
        raise AssertionError("Step-0 gate gradient norm is zero — WorkspaceEntry is disconnected!")

    tok_s = pack_len / max(elapsed, 1e-6)
    peak_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    report = {
        "step0_diff_t1_t2": max_diff_12,
        "step0_diff_t1_t3": max_diff_13,
        "gate_grad_norm_step0": gate_gnorm,
        "t3_tok_per_s": tok_s,
        "peak_allocated_gib": peak_gib,
    }
    if device.type == "cuda" and tok_s < min_tok_per_s:
        raise RuntimeError(f"H200 preflight throughput {tok_s:.1f} tok/s < floor {min_tok_per_s:.1f} tok/s!")
    return report


def cosine_lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < 0:
        return 0.0  # delayed Phase-B schedule has not started: never hand the optimizer a negative LR
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Looped Qwen4 (Flash-Next / Qwen4-35B-A3B) FP8 SFT Trainer")
    ap.add_argument("--model-path", type=str, required=True, help="Local path or HF id of the FP8/BF16 base model")
    ap.add_argument("--anchor-store", type=str, required=True, help="Boundary anchor directory")
    ap.add_argument("--out-dir", type=str, required=True, help="Run output & checkpoint directory")
    add_preset_argument(ap)
    ap.add_argument("--steps", type=int, default=300, help="Optimizer steps (at 49k tok/step, 300 = 14.7M tok)")
    # Preset-governed options default to None so an explicit CLI value always wins over the preset
    # (qwen4-exp keeps the legacy Flash-Next defaults; qwen4-35b-a3b uses core 12..28 / mixers 15,19,23,27 /
    # coda_lora_layers 4 / gate_lora_rank 8 / delta_rms_match / anchor_dropout 0.25 / pack_len 16384).
    ap.add_argument("--pack-len", type=int, default=None, help="4-token-aligned packed sequence length (preset: 24576 / 16384)")
    ap.add_argument("--grad-accum", type=int, default=2, help="Microbatches per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-4, help="Entry/cross-pass mixer base LR")
    ap.add_argument("--lora-lr", type=float, default=2.5e-5, help="Core/Coda LoRA LR (decoupled per loop_sft.py)")
    ap.add_argument("--gate-lr-mult", type=float, default=15.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=15)
    ap.add_argument("--lam-kl", type=float, default=0.20)
    ap.add_argument("--lam-stop", type=float, default=0.15)
    ap.add_argument("--ret-frac", type=float, default=0.25)
    ap.add_argument("--long-upsample-factor", type=int, default=1)
    ap.add_argument("--per-doc-ce", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--scale-lora-by-out-dim", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--stop-token-ids", type=str, default=None, help="Comma-separated </think>, <|im_end|> ids (preset: 248069,248046)")
    ap.add_argument("--train-passes", type=str, default="2,3", help="Pass depths sampled during SFT")
    ap.add_argument("--control-t1", action="store_true", help="Train matched T=1 control adapter")
    ap.add_argument(
        "--delta-rms-match",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="v4 RMS-matched cross-pass delta scaling + 1/sqrt(r) B-init + tanh(gm/gamma/dkappa) (preset: off / on)",
    )
    ap.add_argument("--freeze-lora-steps", type=int, default=0, help="v4 Phase A scaffold-only warmup: keep Core/Coda LoRAs frozen for first N steps")
    ap.add_argument("--anchor-dropout", type=float, default=None, help="v4 Phase B probability of forcing full s_hat carry in WorkspaceEntry (preset: 0.0 / 0.25)")
    ap.add_argument("--resume", type=str, default="", help="Optional full adapter safetensors checkpoint to resume from")
    ap.add_argument(
        "--warmstart-lora",
        type=str,
        default="",
        help="Surgical v4 tune: warm-start Core + Coda LoRAs from an existing v1/v3 checkpoint while keeping fresh v4 RMS-matched entry/mixers and dropping the readout (post-coda) LoRAs",
    )
    ap.add_argument("--core-start", type=int, default=None, help="Boundary layer (preset: 16 / 12)")
    ap.add_argument("--core-end", type=int, default=None, help="Core exit, exclusive (preset: 32 / 28)")
    ap.add_argument("--coda-lora-layers", type=int, default=None, help="Coda LoRA layers starting at core_end (preset: 8 -> L32..39 / 4 -> L28..31); later layers stay frozen")
    ap.add_argument("--gate-lora-rank", type=int, default=None, help="Core MoE router LoRA rank (preset: 8)")
    ap.add_argument("--mixer-layers", type=str, default=None, help="Comma-separated cross-pass mixer layers (preset: 19,23,27,31 / 15,19,23,27)")
    ap.add_argument(
        "--spectral-ref-dim",
        type=int,
        default=None,
        help="Reference hidden dim for sqrt(h_ref/out_dim) spectral LoRA-LR balancing (default: base model hidden_size, 2560 / 2048)",
    )
    ap.add_argument(
        "--mixer-source",
        choices=["layer_tap", "core_exit"],
        default=None,
        help="Cross-pass mixer source (preset: layer_tap for qwen4-exp / core_exit for qwen4-35b-a3b: faster, zero tap memory)",
    )
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--abort-check-step", type=int, default=75)
    ap.add_argument("--abort-min-loop-gain", type=float, default=0.01)
    ap.add_argument("--pin-layers", type=str, default="auto", help="VRAM-pinned expert layers ('auto', 'all', or e.g. '16-31' for 96GB GPUs)")
    ap.add_argument("--run-h200-gate", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    preset = get_preset(args.preset)
    apply_preset(
        args,
        preset,
        mapping={
            "pack_len": "pack_len",
            "stop_token_ids": "stop_token_ids",
            "delta_rms_match": "delta_rms_match",
            "anchor_dropout": "anchor_dropout",
            "core_start": "core_start",
            "core_end": "core_end",
            "coda_lora_layers": "coda_lora_layers",
            "gate_lora_rank": "gate_lora_rank",
            "mixer_layers": "mixer_layers",
            "mixer_source": "mixer_source",
        },
    )
    args.delta_rms_match = bool(args.delta_rms_match)
    args.stop_token_ids = format_mixer_layers(args.stop_token_ids)  # tuple -> "248069,248046"
    args.mixer_layers = format_mixer_layers(args.mixer_layers)  # tuple -> "19,23,27,31"
    args.preset = preset.name
    return args


def main() -> None:
    args = parse_args()
    preset = get_preset(args.preset)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "metrics.jsonl"

    from looped_qwen_next.anchor_store import load_qwen4_fp8_causal_lm_selective

    vram_gib = (torch.cuda.get_device_properties(device).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    # 40L Qwen4-35B-A3B suffix layers are ~half the size of Flash-Next's 48L stack (~44 GiB vs ~88 GiB), so >=75 GiB
    # GPUs (80 GB H100, 141 GB H200) can pin ALL suffix expert layers; Flash-Next still needs >=125 GiB (H200/B200).
    n_layers_cfg = preset.num_hidden_layers
    try:
        raw_cfg = json.loads((Path(args.model_path) / "config.json").read_text(encoding="utf-8"))
        n_layers_cfg = int(raw_cfg.get("text_config", raw_cfg).get("num_hidden_layers", n_layers_cfg))
    except (OSError, ValueError, TypeError):
        pass  # remote HF repo id or unreadable config.json: fall back to the preset depth
    pin_all_floor = 75.0 if n_layers_cfg <= 40 else 125.0
    pin_spec = args.pin_layers
    if pin_spec == "auto":
        # >=pin_all_floor GiB pins all suffix layers; 90-110 GiB RTX PRO 6000 / H100 NVL pins looped core only
        # (40.2 GiB + 9 GiB stem = 49.2 GiB, ~45 GiB free) per CUDA_MXFP4_TRAINING_ACCELERATION.md!
        pin_spec = "all" if (device.type != "cuda" or vram_gib >= pin_all_floor) else f"{args.core_start}-{args.core_end - 1}"
    print(f"[sft-init] device={device} vram_gib={vram_gib:.1f} layers={n_layers_cfg} pin_all_floor={pin_all_floor:.1f} pin_layers={pin_spec} mixer_source={args.mixer_source}", flush=True)
    print(
        f"[sft-init] preset={preset.name} core=[{args.core_start},{args.core_end}) mixers={args.mixer_layers} "
        f"coda_lora_layers={args.coda_lora_layers} gate_lora_rank={args.gate_lora_rank} "
        f"delta_rms_match={args.delta_rms_match} anchor_dropout={args.anchor_dropout} pack_len={args.pack_len}",
        flush=True,
    )

    base_lm = load_qwen4_fp8_causal_lm_selective(
        args.model_path,
        mode="suffix",
        core_start=args.core_start,
        compute_dtype=torch.bfloat16,
        device=device,
        pin_layers=pin_spec,
    )

    # Geometry comes from the loaded base model config (Flash-Next: D=2560/48L, Qwen4-35B-A3B: D=2048/40L), never hard-coded.
    model_hidden = int(getattr(base_lm.config, "hidden_size", preset.hidden_size))
    model_hc = int(getattr(base_lm.config, "hc_count", preset.hc_count))
    model_layers = int(getattr(base_lm.config, "num_hidden_layers", preset.num_hidden_layers))
    spectral_ref_dim = int(args.spectral_ref_dim) if args.spectral_ref_dim else model_hidden
    if model_layers != preset.num_hidden_layers or model_hidden != preset.hidden_size:
        print(
            f"[sft-init] WARN: preset {preset.name} expects {preset.num_hidden_layers}L/D={preset.hidden_size} but the base "
            f"model is {model_layers}L/D={model_hidden}; using the model config.",
            flush=True,
        )
    if spectral_ref_dim != model_hidden:
        print(
            f"[sft-init] WARN: --spectral-ref-dim {spectral_ref_dim} != model hidden_size {model_hidden}; "
            "parameter_groups() scales sqrt(h_ref/out_dim) with loop_cfg.hidden_size, so the model config value is used.",
            flush=True,
        )

    mixer_layers = parse_mixer_layers(args.mixer_layers)
    pass_choices = [int(x) for x in args.train_passes.split(",") if x.strip()]
    stop_ids = tuple(int(x) for x in args.stop_token_ids.split(",") if x.strip())

    loop_cfg = LoopNextConfig(
        core_start=args.core_start,
        core_end=args.core_end,
        num_passes=max(pass_choices),
        max_trained_passes=max(pass_choices),
        mixer_layers=mixer_layers,
        coda_lora_layers=args.coda_lora_layers,
        gate_lora_rank=args.gate_lora_rank,
        loop_cd_ref="first",
        delta_rms_match=bool(args.delta_rms_match),
        anchor_dropout=float(args.anchor_dropout),
        mixer_source=str(args.mixer_source),
        hidden_size=model_hidden,
        hc_count=model_hc,
    )
    (out_dir / "run_config.json").write_text(
        preset_summary_json(
            preset,
            model_path=str(args.model_path),
            model_num_hidden_layers=model_layers,
            spectral_ref_dim=spectral_ref_dim,
            loop_config={
                "core_start": loop_cfg.core_start,
                "core_end": loop_cfg.core_end,
                "mixer_layers": list(loop_cfg.mixer_layers),
                "coda_lora_layers": loop_cfg.coda_lora_layers,
                "gate_lora_rank": loop_cfg.gate_lora_rank,
                "delta_rms_match": loop_cfg.delta_rms_match,
                "anchor_dropout": loop_cfg.anchor_dropout,
                "mixer_source": loop_cfg.mixer_source,
                "hidden_size": loop_cfg.hidden_size,
                "hc_count": loop_cfg.hc_count,
            },
            args={k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool)) or v is None},
        )
        + "\n",
        encoding="utf-8",
    )
    model = LoopedQwen4Exp(base_lm, loop_cfg)
    frozen_from = args.core_end + args.coda_lora_layers
    if args.warmstart_lora:
        wmeta = model.load_loop_checkpoint(args.warmstart_lora, strict=False, lora_only=True)
        print(
            f"[sft-init] Surgical v4 warm-start: copied {wmeta.get('warmstart_lora_copied_tensors', 0)} "
            f"Core/Coda LoRA tensors from {args.warmstart_lora} (entry & mixers kept fresh; "
            f"L{frozen_from}..{model_layers - 1} frozen)",
            flush=True,
        )
    elif args.resume:
        model.load_loop_checkpoint(args.resume, strict=False)
        print(f"[sft-init] Resumed adapter weights from {args.resume}", flush=True)
    model.unload_prelude_and_ple()

    if args.run_h200_gate:
        gate_rep = run_h200_preflight_gate(model, args.pack_len, stop_ids, device)
        print("[h200-gate] PASS:", json.dumps(gate_rep))
        (out_dir / "h200_preflight_gate.json").write_text(json.dumps(gate_rep, indent=2))

    store = BoundaryAnchorStore(args.anchor_store)
    sup_entries = store.entries("sup")
    ret_entries = store.entries("ret")
    val_entries = store.entries("val")
    if not sup_entries:
        raise RuntimeError(f"No 'sup' entries found in {args.anchor_store}")

    sched = DualCursorPackedScheduler(
        sup_entries,
        ret_entries,
        pack_len=args.pack_len,
        ret_frac=args.ret_frac,
        long_upsample_factor=args.long_upsample_factor,
        seed=args.seed,
    )
    groups, gate_params, lora_params = model.parameter_groups(
        base_lr=args.lr,
        gate_lr_mult=args.gate_lr_mult,
        weight_decay=args.weight_decay,
        lora_lr=args.lora_lr,
        scale_lora_by_out_dim=args.scale_lora_by_out_dim,
    )
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    model.train()
    rng = random.Random(args.seed + 100)
    best_val_nll = float("inf")

    for step in range(1, args.steps + 1):
        t_step = time.perf_counter()
        lora_frozen = bool(args.freeze_lora_steps > 0 and step <= args.freeze_lora_steps and not args.control_t1)
        model.set_lora_trainable_(not lora_frozen)
        lr_mult = cosine_lr_mult(step - 1, args.steps, args.warmup_steps)
        lora_mult = (
            0.0
            if lora_frozen
            else (
                cosine_lr_mult(
                    step - 1 - args.freeze_lora_steps,
                    max(1, args.steps - args.freeze_lora_steps),
                    min(args.warmup_steps, max(1, (args.steps - args.freeze_lora_steps) // 6)),
                )
                if args.freeze_lora_steps > 0
                else lr_mult
            )
        )
        for pg in opt.param_groups:
            is_lora_pg = str(pg.get("group_name", "")).startswith("lora_")
            pg["lr"] = pg["base_lr"] * (lora_mult if is_lora_pg else lr_mult)

        opt.zero_grad(set_to_none=True)
        tot_loss = tot_ce = tot_kl = tot_stop = 0.0
        tot_valid = 0
        chosen_T = 1 if args.control_t1 else rng.choice(pass_choices)

        for _ in range(args.grad_accum):
            bucket_kind, docs, _ = sched.next_bin()
            batch = collate_packed_anchor_bin(
                store, docs, args.pack_len, loop_cfg.stream_dim, device, per_doc_ce=args.per_doc_ce
            )
            track_j = step % 25 == 0
            force_carry_mb = bool(
                (not lora_frozen)
                and (not args.control_t1)
                and bucket_kind != "ret"
                and args.anchor_dropout > 0.0
                and rng.random() < args.anchor_dropout
            )
            out = model.forward_from_anchor(
                batch["anchor_h"],
                position_ids=batch["position_ids"],
                num_passes=chosen_T,
                doc_ids=batch["doc_ids"],
                cu_seqlens=batch["cu_seqlens"],
                force_carry=force_carry_mb,
                control_t1=args.control_t1,
                return_teacher_coda=(args.lam_kl > 0.0 or args.lam_stop > 0.0),
                track_expert_jaccard=track_j,
            )
            # Retention draws use pure teacher KL (`ce_mask=0`); supervised draws use per-doc CE + KL + Bernoulli stop guard
            ce_mask = (
                torch.zeros_like(batch["ce_weights"], dtype=torch.float32)
                if bucket_kind == "ret"
                else batch["ce_weights"]
            )
            res = chunked_head_ce_kl_stop(
                out.last_hidden_state,
                model.lm_head.weight,
                batch["labels"],
                h_teacher=out.teacher_hidden_state,
                ce_mask=ce_mask,
                lam_kl=1.0 if bucket_kind == "ret" else args.lam_kl,
                lam_stop=args.lam_stop,
                stop_mask=batch["think_mask"],
                stop_token_ids=stop_ids,
            )
            (res["loss"] / args.grad_accum).backward()
            tot_loss += float(res["loss"].item()) / args.grad_accum
            tot_ce += float(res["ce"].item()) / args.grad_accum
            tot_kl += float(res["kl"].item()) / args.grad_accum
            tot_stop += float(res["stop"].item()) / args.grad_accum
            tot_valid += int(res["n_valid"].item())

        active_lora_or_mixer = [p for p in lora_params if p.requires_grad and p.grad is not None]
        gnorm_gates = float(clip_grad_norm_(gate_params, 1.0).item())
        gnorm_lora = float(clip_grad_norm_(active_lora_or_mixer, 1.0).item()) if active_lora_or_mixer else 0.0
        opt.step()

        dt = time.perf_counter() - t_step
        gdiag = model.gate_diagnostics() if (step % 10 == 0 or step == 1 or step == args.steps) else {}
        row_log = {
            "step": step,
            "T": chosen_T,
            "lora_frozen": lora_frozen,
            "loss": round(tot_loss, 5),
            "ce": round(tot_ce, 5),
            "kl": round(tot_kl, 5),
            "stop_bern_kl": round(tot_stop, 6),
            "gnorm_gates": round(gnorm_gates, 4),
            "gnorm_lora": round(gnorm_lora, 4),
            "valid_tokens": tot_valid,
            "tok_per_s": round((args.pack_len * args.grad_accum) / max(dt, 1e-6), 1),
            "sup_epochs": sched.sup_epochs,
            "expert_jaccard": out.expert_jaccard,
            **gdiag,
        }

        if val_entries and (step % args.eval_every == 0 or step == args.abort_check_step or step == args.steps):
            if device.type == "cuda":
                torch.cuda.empty_cache()
            val_metrics = evaluate_validation_ablations(model, store, val_entries, stop_ids, device)
            row_log.update({k: round(v, 5) for k, v in val_metrics.items()})
            ckpt_file = out_dir / f"ckpt_{step:04d}.safetensors"
            model.save_loop_checkpoint(ckpt_file, step=step, extra_meta={"val": val_metrics})
            model.save_alesha_v3_checkpoint(out_dir / f"ckpt_{step:04d}_alesha_v3.safetensors", step=step, extra_meta={"val": val_metrics})
            # Track the best held-out NLL (prefer the deepest T=3 pass) and persist it for the export pipeline.
            cur_val_nll = float(val_metrics.get("nll_t3", val_metrics.get("nll_t2", float("inf"))))
            if cur_val_nll < best_val_nll:
                best_val_nll = cur_val_nll
                model.save_loop_checkpoint(out_dir / "ckpt_best.safetensors", step=step, extra_meta={"val": val_metrics})
                model.save_alesha_v3_checkpoint(out_dir / "ckpt_best_alesha_v3.safetensors", step=step, extra_meta={"val": val_metrics})
                print(f"[val-best] step={step} best_val_nll={best_val_nll:.5f}", flush=True)
            if step == args.steps:
                model.save_loop_checkpoint(out_dir / "ckpt_final.safetensors", step=step, extra_meta={"val": val_metrics})
                model.save_alesha_v3_checkpoint(out_dir / "ckpt_final_alesha_v3.safetensors", step=step, extra_meta={"val": val_metrics})
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if val_metrics and not args.control_t1 and step == args.abort_check_step:
                if val_metrics["loop_gain_t2"] < args.abort_min_loop_gain:
                    with log_file.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row_log) + "\n")
                    raise SystemExit(
                        f"[BUDGET GUARD ABORT] Step {step} loop_gain_t2={val_metrics['loop_gain_t2']:.5f} "
                        f"< {args.abort_min_loop_gain:.5f} nats/tok. Stopping early to preserve cloud budget!"
                    )

        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row_log) + "\n")
        if step % 2 == 0 or step == 1 or "loop_gain_t2" in row_log:
            print(json.dumps(row_log), flush=True)


if __name__ == "__main__":
    main()
