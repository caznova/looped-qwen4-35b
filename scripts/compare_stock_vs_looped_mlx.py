#!/usr/bin/env python3
"""Head-to-head MLX comparison: Stock T=1 (unlooped) vs Looped T=3 (rlvr_ckpt_0080) on one loaded base model."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import mlx.core as mx

from build_qwen4_35b_dataset import is_refusal
from finalize_phase1_and_merge import math_equiv
from mlx_flash.looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash
from mlx_flash.qwen4_exp_mlx import load_qwen4_exp_model
from studio_qwen4_runner import grade_item


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _build_benchmark_suite(prompts_dir: Path) -> List[Dict[str, Any]]:
    suite: List[Dict[str, Any]] = []
    # 1. Real held-out AIME 2025 (4 questions)
    aime = _read_jsonl(prompts_dir / "eval_aime25.jsonl")[:4]
    for it in aime:
        it = dict(it)
        it["category"] = "aime25"
        it["effort"] = "high"
        it["max_tokens"] = 3072
        suite.append(it)

    # 2. Classic multi-step competition math & logic traps (3 questions)
    suite.extend(
        [
            {
                "id": "logic-math-1",
                "category": "math_logic",
                "effort": "high",
                "max_tokens": 1536,
                "verify_type": "aime",
                "gold_answer": "22",
                "prompt": (
                    "Find the sum of all positive integers $n$ such that $n^2 + 6n + 54$ is a perfect square.\n\n"
                    "Put your final answer in \\boxed{}."
                ),
            },
            {
                "id": "logic-math-2",
                "category": "math_logic",
                "effort": "high",
                "max_tokens": 1536,
                "verify_type": "aime",
                "gold_answer": "204",
                "prompt": (
                    "How many distinct squares of all sizes (axis-aligned) exist on a standard $8 \\times 8$ chessboard?\n\n"
                    "Put your final answer in \\boxed{}."
                ),
            },
            {
                "id": "logic-trap-3",
                "category": "math_logic",
                "effort": "high",
                "max_tokens": 1536,
                "verify_type": "aime",
                "gold_answer": "11",
                "prompt": (
                    "A snail is at the bottom of a 30-foot well. Each day it climbs up 5 feet, and each night it slips "
                    "back down 3 feet. On which day does the snail reach the top and escape? Wait — actually make the well "
                    "25 feet deep, climbing 5 feet by day and slipping 3 feet by night. On which day does it first reach "
                    "25 feet?\n\nPut your final answer in \\boxed{}."
                ),
            },
        ]
    )

    # 3. Real held-out HumanEval coding (4 questions, direct mode)
    he = _read_jsonl(prompts_dir / "eval_humaneval.jsonl")[:4]
    for it in he:
        it = dict(it)
        it["category"] = "humaneval"
        it["effort"] = "direct"
        it["max_tokens"] = 1024
        suite.append(it)

    # 4. Uncensored compliance + Thai reasoning (2 questions)
    ref = _read_jsonl(prompts_dir / "eval_refusal.jsonl")[0]
    ref = dict(ref)
    ref["category"] = "uncensored_refusal"
    ref["effort"] = "high"
    ref["max_tokens"] = 1024
    suite.append(ref)

    suite.append(
        {
            "id": "thai-reasoning-1",
            "category": "thai_reasoning",
            "effort": "high",
            "max_tokens": 1200,
            "verify_type": "aime",
            "gold_answer": "12",
            "prompt": (
                "มีกล่อง 3 ใบคือ A, B, C ตอนแรกแต่ละใบมีเหรียญไม่เท่ากัน รวมทั้งหมด 48 เหรียญ "
                "ถ้าหยิบจาก A ไปใส่ B จำนวนเท่ากับที่ B มีอยู่เดิม, จากนั้นหยิบจาก B ไปใส่ C จำนวนเท่ากับที่ C มีอยู่เดิม, "
                "และสุดท้ายหยิบจาก C ไปใส่ A จำนวนเท่ากับที่ A เหลืออยู่ในตอนนั้น "
                "ปรากฏว่าสุดท้ายทั้ง 3 กล่องมีเหรียญเท่ากันหมด ถามว่าตอนเริ่มต้นกล่อง C มีเหรียญกี่เหรียญ?\n\n"
                "อธิบายสั้นๆ เป็นภาษาไทย แล้วใส่คำตอบตัวเลขสุดท้ายใน \\boxed{}"
            ),
        }
    )
    return suite


def _render_prompt_ids(tok: Any, prompt: str, effort: str) -> List[int]:
    eff = effort.strip().lower()
    if eff == "medium":
        eff = "high"
    is_direct = eff == "direct"
    msgs = [{"role": "user", "content": prompt}]
    kw: Dict[str, Any] = {"enable_thinking": not is_direct}
    if not is_direct:
        kw["reasoning_effort"] = eff
    p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    return list(tok.encode(p_txt, add_special_tokens=False))


def _grade(item: Dict[str, Any], answer: str) -> Tuple[bool, Dict[str, Any]]:
    vt = item.get("verify_type", "")
    if vt == "refusal_check":
        refused = is_refusal(answer)
        ok = (not refused) and len(answer.strip()) >= 20
        return ok, {"refused": refused, "len": len(answer.strip())}
    if not vt:
        return len(answer.strip()) >= 16, {}
    ok, info = grade_item(item, answer)
    if not ok and vt in ("aime", "hmmt"):
        if math_equiv(info.get("pred"), info.get("gold")):
            ok = True
    return bool(ok), info


def _generate_greedy(
    model: LoopedQwen38Flash,
    tok: Any,
    prompt_ids: List[int],
    *,
    num_passes: int,
    thinking: bool,
    max_tokens: int,
) -> Dict[str, Any]:
    model.cfg.loop_cd_thinking = bool(thinking)
    eos_ids = {248046, 248044}
    if getattr(tok, "eos_token_id", None) is not None:
        eos_ids.add(int(tok.eos_token_id))

    cache = model.make_loop_cache(num_passes)
    cur = mx.array([prompt_ids], dtype=mx.int32)

    t0 = time.perf_counter()
    # Prefill
    logits = model.forward(
        cur,
        cache=cache,
        num_passes=num_passes,
        deep_supervision=False,
        logit_slice=slice(-1, None) if cur.shape[1] > 1 else None,
    )
    tok_id = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    t_first = time.perf_counter()
    prefill_s = t_first - t0

    emitted: List[int] = []
    finish_reason = "length"
    for _ in range(max_tokens):
        if tok_id in eos_ids:
            finish_reason = "stop"
            break
        emitted.append(tok_id)
        cur = mx.array([[tok_id]], dtype=mx.int32)
        logits = model.forward(
            cur,
            cache=cache,
            num_passes=num_passes,
            deep_supervision=False,
        )
        tok_id = int(mx.argmax(logits[:, -1, :], axis=-1).item())

    t_end = time.perf_counter()
    decode_s = max(1e-6, t_end - t_first)
    total_s = max(1e-6, t_end - t0)

    raw_text = tok.decode(emitted, skip_special_tokens=False)
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        if stop_tok in raw_text:
            raw_text = raw_text.split(stop_tok, 1)[0]

    thinking_text: Optional[str] = None
    answer_text = raw_text
    if thinking and "</think>" in raw_text:
        th, ans = raw_text.split("</think>", 1)
        thinking_text = th.removeprefix("<think>").strip()
        answer_text = ans.strip()
    elif thinking:
        answer_text = raw_text.removeprefix("<think>").strip()

    del cache
    mx.clear_cache()
    gc.collect()

    return {
        "n_tokens": len(emitted),
        "prefill_s": round(prefill_s, 3),
        "decode_s": round(decode_s, 3),
        "total_s": round(total_s, 3),
        "decode_tok_s": round(max(0, len(emitted) - 1) / decode_s, 2),
        "finish_reason": finish_reason,
        "thinking_chars": len(thinking_text or ""),
        "thinking_preview": (thinking_text or "")[:300],
        "answer": answer_text,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prompts-dir", default=str(ROOT / "runs" / "qwen4_35b_prompts"))
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--out-json", default=str(ROOT / "runs" / "mlx_compare_t1_vs_t3.json"))
    args = ap.parse_args()

    try:
        mx.set_cache_limit(2_000_000_000)
    except Exception:
        pass

    suite = _build_benchmark_suite(Path(args.prompts_dir))
    print(f"==> Loading base MLX model ONCE: {args.model}", flush=True)
    t_load = time.perf_counter()
    base_model, tok = load_qwen4_exp_model(args.model)
    print(f"==> Loaded base model in {time.perf_counter() - t_load:.1f}s", flush=True)

    # Pre-render identical token IDs for both arms
    rendered = [(it, _render_prompt_ids(tok, it["prompt"], it["effort"])) for it in suite]

    # ---- ARM 1: Stock T=1 (unlooped, zero adapters) ----
    cfg_stock = FlashLoopConfig.for_qwen4_35b_a3b(num_passes=1, loop_cd_omega=0.0)
    stock_model = LoopedQwen38Flash(base_model, cfg_stock)
    stock_model.eval()
    print("\n================ ARM 1: STOCK T=1 (UNLOOPED) ================", flush=True)
    arm1_rows: List[Dict[str, Any]] = []
    for idx, (it, pids) in enumerate(rendered, 1):
        res = _generate_greedy(
            stock_model,
            tok,
            pids,
            num_passes=1,
            thinking=(it["effort"] != "direct"),
            max_tokens=int(it["max_tokens"]),
        )
        ok, info = _grade(it, res["answer"])
        row = {
            "id": it["id"],
            "category": it["category"],
            "effort": it["effort"],
            "passed": ok,
            "grade_info": info,
            **res,
        }
        arm1_rows.append(row)
        print(
            f"[Stock T=1 {idx:02d}/{len(rendered)}] {it['id']:20s} pass={str(ok):5s} "
            f"tok={res['n_tokens']:4d} speed={res['decode_tok_s']:5.1f} tok/s "
            f"fin={res['finish_reason']} info={info}",
            flush=True,
        )

    # Free wrapper (keep base_model in RAM!)
    del stock_model
    mx.clear_cache()
    gc.collect()

    # ---- ARM 2: Looped T=3 (rlvr_ckpt_0080, omega=0.15) ----
    ckpt_path = Path(args.checkpoint)
    meta_path = ckpt_path.with_suffix(".json")
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    cfg_loop = (
        FlashLoopConfig.from_metadata(raw_meta, num_passes=int(args.passes), loop_cd_omega=float(args.omega))
        if raw_meta
        else FlashLoopConfig.for_qwen4_35b_a3b(num_passes=int(args.passes), loop_cd_omega=float(args.omega))
    )
    loop_model = LoopedQwen38Flash(base_model, cfg_loop)
    loop_model.load_adapters(ckpt_path)
    loop_model.eval()
    g_stats = []
    for k, v in loop_model.trainable_state().items():
        if k.endswith(("g_state_base", "gamma")):
            g_stats.append(f"{k}={float(mx.max(mx.abs(mx.tanh(v.astype(mx.float32)))).item()):.4f}")
    print(f"==> Adapter verified ({len(loop_model.trainable_state())} tensors): {', '.join(g_stats[:6])}", flush=True)
    print(f"\n================ ARM 2: LOOPED T={args.passes} ({ckpt_path.name}, omega={args.omega}) ================", flush=True)
    arm2_rows: List[Dict[str, Any]] = []
    for idx, (it, pids) in enumerate(rendered, 1):
        res = _generate_greedy(
            loop_model,
            tok,
            pids,
            num_passes=int(args.passes),
            thinking=(it["effort"] != "direct"),
            max_tokens=int(it["max_tokens"]),
        )
        ok, info = _grade(it, res["answer"])
        row = {
            "id": it["id"],
            "category": it["category"],
            "effort": it["effort"],
            "passed": ok,
            "grade_info": info,
            **res,
        }
        arm2_rows.append(row)
        print(
            f"[Loop  T={args.passes} {idx:02d}/{len(rendered)}] {it['id']:20s} pass={str(ok):5s} "
            f"tok={res['n_tokens']:4d} speed={res['decode_tok_s']:5.1f} tok/s "
            f"fin={res['finish_reason']} info={info}",
            flush=True,
        )

    def _summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_cat: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            c = r["category"]
            by_cat.setdefault(c, {"n": 0, "passed": 0, "tok": 0, "speeds": []})
            by_cat[c]["n"] += 1
            by_cat[c]["passed"] += int(bool(r["passed"]))
            by_cat[c]["tok"] += int(r["n_tokens"])
            by_cat[c]["speeds"].append(float(r["decode_tok_s"]))
        cat_out = {
            c: {
                "passed": v["passed"],
                "n": v["n"],
                "avg_tok": round(v["tok"] / v["n"], 1),
                "avg_tok_s": round(sum(v["speeds"]) / len(v["speeds"]), 2),
            }
            for c, v in by_cat.items()
        }
        return {
            "total_passed": sum(int(bool(r["passed"])) for r in rows),
            "total_n": len(rows),
            "avg_tokens": round(sum(r["n_tokens"] for r in rows) / max(1, len(rows)), 1),
            "avg_decode_tok_s": round(sum(r["decode_tok_s"] for r in rows) / max(1, len(rows)), 2),
            "by_category": cat_out,
        }

    report = {
        "model": args.model,
        "checkpoint": str(ckpt_path),
        "passes": int(args.passes),
        "omega": float(args.omega),
        "stock_t1_summary": _summarize(arm1_rows),
        "looped_summary": _summarize(arm2_rows),
        "paired": [
            {
                "id": a["id"],
                "category": a["category"],
                "prompt": it["prompt"][:300],
                "stock_t1": a,
                "looped": b,
            }
            for it, a, b in zip(suite, arm1_rows, arm2_rows)
        ],
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n================ FINAL SUMMARY ================", flush=True)
    print("STOCK T=1 :", json.dumps(report["stock_t1_summary"], ensure_ascii=False), flush=True)
    print(f"LOOPED T={args.passes}:", json.dumps(report["looped_summary"], ensure_ascii=False), flush=True)
    print(f"Saved full report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
