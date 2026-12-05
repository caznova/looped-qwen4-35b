#!/usr/bin/env python3
"""Run 100-problem Thai (50) + Code (50) benchmark on Studio2 MLX: Stock T=1 vs Looped T=3.

Outputs:
  - <out-dir>/thai_code_100_arm_t1.jsonl      (incremental Stock T=1 results)
  - <out-dir>/thai_code_100_arm_t3.jsonl      (incremental Looped T=3 results)
  - <out-dir>/thai_code_100_blind_answers.json (answer-only blind X/Y packet for Antigravity grading)
  - <out-dir>/thai_code_100_blind_key.json     (unblinding map X/Y -> stock_t1 / looped_t3)
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import mlx.core as mx

from mlx_flash.looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash
from mlx_flash.qwen4_exp_mlx import load_qwen4_exp_model
from studio_qwen4_runner import grade_item


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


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


def _strip_thinking(raw_text: str, thinking: bool) -> Tuple[str, int, bool]:
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        if stop_tok in raw_text:
            raw_text = raw_text.split(stop_tok, 1)[0]
    if thinking and "</think>" in raw_text:
        th, ans = raw_text.split("</think>", 1)
        th_clean = th.removeprefix("<think>").strip()
        return ans.strip(), len(th_clean), True
    if thinking:
        # Truncated before </think> — keep raw text stripped of tag and mark unclosed
        return raw_text.removeprefix("<think>").strip(), len(raw_text), False
    return raw_text.strip(), 0, True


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
    raw_text = tok.decode(emitted, skip_special_tokens=False)
    final_answer, thinking_chars, closed_think = _strip_thinking(raw_text, thinking)

    del cache
    mx.clear_cache()
    gc.collect()

    return {
        "n_tokens": len(emitted),
        "prefill_s": round(prefill_s, 3),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(max(0, len(emitted) - 1) / decode_s, 2),
        "finish_reason": finish_reason,
        "thinking_chars": thinking_chars,
        "closed_think": closed_think,
        "final_answer": final_answer,
    }


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return "\n\n".join(b.strip() for b in blocks if b.strip())
    return text.strip()


def _exec_code_test(item: Dict[str, Any], answer_text: str) -> Dict[str, Any]:
    """Run hidden unit tests on final Python answer for coding tasks."""
    kind = item.get("test_kind", "")
    code = _extract_python_code(answer_text)
    if not code:
        return {"exec_pass": False, "error": "empty_code"}

    if kind == "humaneval_plus":
        ok, info = grade_item(item, answer_text)
        return {"exec_pass": bool(ok), "detail": info}

    if kind == "unittest":
        prefix = item.get("code_prefix", "")
        entry = item.get("entry_point", "task_func")
        # If model returned only body (indented) without def, prepend prefix
        if f"def {entry}" not in code:
            full_code = prefix.rstrip() + "\n" + code + "\n"
        else:
            # Keep prefix imports if model omitted them
            imp_lines = [ln for ln in prefix.splitlines() if ln.startswith(("import ", "from "))]
            full_code = "\n".join(imp_lines) + "\n\n" + code + "\n"
        script = full_code + "\n\n" + item["test_code"] + "\n\nif __name__ == '__main__':\n    unittest.main(verbosity=0)\n"
        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "run_test.py"
            tf.write_text(script, encoding="utf-8")
            try:
                proc = subprocess.run([sys.executable, str(tf)], cwd=td, capture_output=True, text=True, timeout=8)
                return {
                    "exec_pass": proc.returncode == 0,
                    "error": "" if proc.returncode == 0 else (proc.stderr or proc.stdout)[-400:],
                }
            except subprocess.TimeoutExpired:
                return {"exec_pass": False, "error": "timeout"}
            except Exception as e:
                return {"exec_pass": False, "error": str(e)[:300]}

    if kind == "mbpp":
        script = code + "\n\n" + item["test_code"] + "\n"
        try:
            proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=8)
            return {
                "exec_pass": proc.returncode == 0,
                "error": "" if proc.returncode == 0 else (proc.stderr or proc.stdout)[-400:],
            }
        except subprocess.TimeoutExpired:
            return {"exec_pass": False, "error": "timeout"}
        except Exception as e:
            return {"exec_pass": False, "error": str(e)[:300]}

    return {"exec_pass": None, "error": "non_code"}


def _run_arm(
    arm_name: str,
    model: LoopedQwen38Flash,
    tok: Any,
    items: List[Dict[str, Any]],
    rendered: List[List[int]],
    *,
    num_passes: int,
    out_jsonl: Path,
) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {r["id"]: r for r in _read_jsonl(out_jsonl)}
    if done:
        print(f"[{arm_name}] Resuming with {len(done)}/{len(items)} already completed", flush=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    for idx, (it, pids) in enumerate(zip(items, rendered), 1):
        if it["id"] in done:
            continue
        thinking = it["effort"] != "direct"
        max_tok = int(it.get("max_tokens", 768))
        # Give slightly more headroom so answers never clip mid-line
        if it["domain"] == "thai":
            max_tok = max(max_tok, 1024)
        elif it["category"] == "code_bigcodebench_hard":
            max_tok = max(max_tok, 1024)

        res = _generate_greedy(
            model,
            tok,
            pids,
            num_passes=num_passes,
            thinking=thinking,
            max_tokens=max_tok,
        )
        row = {
            "id": it["id"],
            "arm": arm_name,
            "domain": it["domain"],
            "category": it["category"],
            "effort": it["effort"],
            **res,
        }
        if it["domain"] == "code":
            row["code_exec"] = _exec_code_test(it, res["final_answer"])

        with open(out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        done[it["id"]] = row

        extra = ""
        if it["domain"] == "code":
            extra = f" exec_pass={row['code_exec'].get('exec_pass')}"
        else:
            tail = res["final_answer"].splitlines()[-1][:50] if res["final_answer"] else "<empty>"
            extra = f" tail={tail!r}"
        print(
            f"[{arm_name} {idx:03d}/{len(items)}] {it['id']:26s} tok={res['n_tokens']:4d} "
            f"spd={res['decode_tok_s']:5.1f} t/s fin={res['finish_reason']:6s}{extra}",
            flush=True,
        )
    return done


def _build_blind_packet(
    items: List[Dict[str, Any]],
    t1_map: Dict[str, Dict[str, Any]],
    t3_map: Dict[str, Dict[str, Any]],
    out_dir: Path,
    seed: int = 20261205,
) -> None:
    rng = random.Random(seed)
    blind_rows: List[Dict[str, Any]] = []
    key_map: Dict[str, Dict[str, str]] = {}

    for it in items:
        r1 = t1_map[it["id"]]
        r3 = t3_map[it["id"]]
        flip = rng.random() < 0.5
        if flip:
            x_row, y_row = r3, r1
            key_map[it["id"]] = {"X": "looped_t3", "Y": "stock_t1"}
        else:
            x_row, y_row = r1, r3
            key_map[it["id"]] = {"X": "stock_t1", "Y": "looped_t3"}

        entry: Dict[str, Any] = {
            "id": it["id"],
            "domain": it["domain"],
            "category": it["category"],
            "source": it.get("source", ""),
            "prompt": it["prompt"],
            "answer_X": x_row["final_answer"],
            "answer_Y": y_row["final_answer"],
            "meta_X": {
                "n_tokens": x_row["n_tokens"],
                "finish_reason": x_row["finish_reason"],
                "closed_think": x_row["closed_think"],
            },
            "meta_Y": {
                "n_tokens": y_row["n_tokens"],
                "finish_reason": y_row["finish_reason"],
                "closed_think": y_row["closed_think"],
            },
        }
        if it["domain"] == "thai":
            entry["gold_answer"] = it["gold_answer"]
            entry["gold_text"] = it.get("gold_text", "")
        else:
            entry["exec_X"] = x_row.get("code_exec")
            entry["exec_Y"] = y_row.get("code_exec")
        blind_rows.append(entry)

    (out_dir / "thai_code_100_blind_answers.json").write_text(
        json.dumps(blind_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "thai_code_100_blind_key.json").write_text(
        json.dumps(key_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Print quick speed/token summary (keep accuracy blind until Antigravity grades!)
    def _spd_stats(m: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        vals = list(m.values())
        return {
            "n": len(vals),
            "avg_tokens": round(sum(v["n_tokens"] for v in vals) / max(1, len(vals)), 1),
            "avg_decode_tok_s": round(sum(v["decode_tok_s"] for v in vals) / max(1, len(vals)), 2),
            "total_decode_s": round(sum(v["decode_s"] for v in vals), 1),
        }

    print("\n================ GENERATION COMPLETE (READY FOR BLIND GRADING) ================", flush=True)
    print("STOCK T=1  stats:", json.dumps(_spd_stats(t1_map)), flush=True)
    print("LOOPED T=3 stats:", json.dumps(_spd_stats(t3_map)), flush=True)
    print(f"Blind answer packet: {out_dir / 'thai_code_100_blind_answers.json'}", flush=True)
    print(f"Blind key map      : {out_dir / 'thai_code_100_blind_key.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "runs" / "bench_thai_code_100.jsonl"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "thai_code_100"))
    args = ap.parse_args()

    try:
        mx.set_cache_limit(2_000_000_000)
    except Exception:
        pass

    items = _read_jsonl(Path(args.dataset))
    print(f"==> Loaded {len(items)} benchmark items from {args.dataset}", flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"==> Loading base MLX model ONCE: {args.model}", flush=True)
    base_model, tok = load_qwen4_exp_model(args.model)
    print(f"==> Base model loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    rendered = [_render_prompt_ids(tok, it["prompt"], it["effort"]) for it in items]

    # ---- ARM 1: Stock T=1 ----
    cfg_stock = FlashLoopConfig.for_qwen4_35b_a3b(num_passes=1, loop_cd_omega=0.0)
    stock_model = LoopedQwen38Flash(base_model, cfg_stock)
    stock_model.eval()
    print("\n================ ARM 1: STOCK T=1 (100 PROBLEMS) ================", flush=True)
    t1_map = _run_arm(
        "Stock-T1",
        stock_model,
        tok,
        items,
        rendered,
        num_passes=1,
        out_jsonl=out_dir / "thai_code_100_arm_t1.jsonl",
    )

    del stock_model
    mx.clear_cache()
    gc.collect()

    # ---- ARM 2: Looped T=3 ----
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
    print(f"\n================ ARM 2: LOOPED T={args.passes} ({ckpt_path.name}, omega={args.omega}) ================", flush=True)
    t3_map = _run_arm(
        f"Loop-T{args.passes}",
        loop_model,
        tok,
        items,
        rendered,
        num_passes=int(args.passes),
        out_jsonl=out_dir / "thai_code_100_arm_t3.jsonl",
    )

    _build_blind_packet(items, t1_map, t3_map, out_dir)


if __name__ == "__main__":
    main()
