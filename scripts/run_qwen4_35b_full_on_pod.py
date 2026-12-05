#!/usr/bin/env python3
"""Resumable 7-phase full pipeline orchestrator for Looped Qwen4-35B-A3B-Uncensored on 1x H200 (141 GB).

Phases (idempotent via `<work_dir>/pipeline_state.json`):
  0. setup_and_download       — verify GPU/disk, download OpenUncensored/Qwen4-35B-A3B-Uncensored BF16, prepare prompts
  1. on_policy_dataset        — serve base via vLLM, generate on-policy traces, grade sup, filter refusals on ret, tokenize
  2. boundary12_anchors       — cache Boundary-12 anchors (L0..11 + 20.48B PLE)
  3. stage1_v4_sft_and_control— train v4 Wide-Open-Channel SFT (240 steps) + matched T=1 Control LoRA (180 steps)
  4. stage2_rlvr              — Depth-Contrastive GSPO RLVR (80 steps, single-GPU H200)
  5. export_mlx_sidecars      — export pre-folded BF16 MLX sidecars (T=2, T=3) for SFT & RLVR checkpoints
  6. eval_4arm_and_refusal    — 4-arm evaluation (AIME25 + HumanEval + Refusal Rate) + scorecard_4arm.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import inspect
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

PHASES = (
    "setup_and_download",
    "on_policy_dataset",
    "boundary12_anchors",
    "stage1_v4_sft_and_control",
    "stage2_rlvr",
    "export_mlx_sidecars",
    "eval_4arm_and_refusal",
)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _log(msg: str, log_path: Optional[Path] = None) -> None:
    line = f"[{_now()}] {msg}"
    print(line, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _load_state(state_path: Path) -> Dict[str, Any]:
    if state_path.is_file():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {"status": "running", "started_at": _now(), "phases": {}, "artifacts": {}}


def _save_state(state_path: Path, state: Dict[str, Any]) -> None:
    state["updated_at"] = _now()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(state_path)


def _run_cmd(
    cmd: Sequence[str],
    *,
    cwd: Path,
    env: Optional[Dict[str, str]] = None,
    log_path: Optional[Path] = None,
    dry_run: bool = False,
) -> int:
    _log(f"RUN: {' '.join(str(c) for c in cmd)}", log_path)
    if dry_run:
        return 0
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.Popen(
        list(map(str, cmd)),
        cwd=str(cwd),
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    with (log_path.open("a", encoding="utf-8") if log_path is not None else open(os.devnull, "w")) as lf:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(map(str, cmd))}")
    return rc


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _wait_vllm_ready(
    base_url: str,
    proc: subprocess.Popen,
    log_file: Path,
    timeout_s: float = 600.0,
    expected_model: Optional[str] = None,
) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{base_url.rstrip('/')}/models", timeout=5) as r:
                if r.status == 200:
                    if expected_model is None:
                        return True
                    body = json.loads(r.read().decode("utf-8"))
                    ids = {str(m.get("id")) for m in (body.get("data") or []) if isinstance(m, dict)}
                    if expected_model in ids:
                        return True
        except Exception:
            pass
        time.sleep(3.0)
    return False


def _stop_proc_tree(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    time.sleep(3.0)


def build_vllm_launch_attempts(model_path, *, served_name, port, max_model_len,
                               gpu_mem_util=0.88, max_num_seqs=104,
                               max_num_batched_tokens=16384):
    base_cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model_path), "--served-model-name", served_name,
        "--host", "127.0.0.1", "--port", str(port), "--trust-remote-code",
        "--dtype", "bfloat16", "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(gpu_mem_util),
    ]
    engram = ["--engram-config", '{"cpu_offload": true}']
    return [
        [*base_cmd, *engram, "--attention-config", '{"indexer_kv_dtype": "fp8"}',
         "--additional-config", '{"gdn_prefill_backend": "triton"}',
         "--compilation-config", '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}',
         "--max-num-seqs", str(max_num_seqs), "--max-num-batched-tokens",
         str(max_num_batched_tokens), "--no-enable-prefix-caching"],
        [*base_cmd, *engram], base_cmd,
    ]

class VLLMServerSession:
    """Managed local vLLM server with automatic engram CPU-offload fallback and guaranteed GPU cleanup."""

    def __init__(
        self,
        model_path: Path,
        *,
        served_name: str = "qwen4-35b-uncensored",
        port: int = 8000,
        max_model_len: int = 16384,
        extra_env: Optional[Dict[str, str]] = None,
        log_file: Path,
        main_log: Optional[Path] = None,
    ) -> None:
        self.model_path = model_path
        self.served_name = served_name
        self.port = port
        self.max_model_len = max_model_len
        self.extra_env = extra_env or {}
        self.log_file = log_file
        self.main_log = main_log
        self.proc: Optional[subprocess.Popen] = None
        self.base_url = f"http://127.0.0.1:{port}/v1"

    def __enter__(self) -> "VLLMServerSession":
        env = os.environ.copy()
        env.update(self.extra_env)
        attempts = build_vllm_launch_attempts(
            self.model_path, served_name=self.served_name, port=self.port,
            max_model_len=self.max_model_len,
        )
        last_tail = ""
        for idx, cmd in enumerate(attempts):
            _log(f"Starting vLLM (attempt {idx + 1}/{len(attempts)}): {' '.join(cmd)}", self.main_log)
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            lf = self.log_file.open("wb")
            self.proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            if _wait_vllm_ready(self.base_url, self.proc, self.log_file, timeout_s=600.0, expected_model=self.served_name):
                _log(f"vLLM ready at {self.base_url}", self.main_log)
                return self
            _stop_proc_tree(self.proc)
            self.proc = None
            try:
                last_tail = self.log_file.read_text(encoding="utf-8", errors="replace")[-1500:]
            except Exception:
                last_tail = ""
            _log(f"vLLM attempt {idx + 1} failed; log tail:\n{last_tail}", self.main_log)
        raise RuntimeError(f"vLLM failed to start on port {self.port}. Last log tail:\n{last_tail}")

    def __exit__(self, exc_type, exc, tb) -> None:
        _stop_proc_tree(self.proc)
        self.proc = None


def _norm_qwen4_effort(effort: str) -> str:
    e = str(effort or "xhigh").strip().lower()
    if e in ("direct", "off", "none"):
        return "direct"
    if e == "medium":
        return "high"
    if e in ("xhigh", "high", "low"):
        return e
    return "xhigh"


def _query_chat_completion(
    base_url: str,
    model_name: str,
    messages: List[Dict[str, str]],
    *,
    effort: str,
    temperature: float,
    max_tokens: int,
    timeout_s: float = 300.0,
    prompt_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    eff = _norm_qwen4_effort(effort)
    is_direct = eff == "direct"
    if prompt_ids is not None:
        payload: Dict[str, Any] = {
            "model": model_name,
            "prompt": list(prompt_ids),
            "temperature": temperature,
            "top_p": 0.8 if is_direct else 0.95,
            "top_k": 20,
            "max_tokens": max_tokens,
            "stop_token_ids": [248046, 248044],
            "skip_special_tokens": False,
        }
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choice = data["choices"][0]
        raw_text = str(choice.get("text") or "")
        for stop_tok in ("<|im_end|>", "<|endoftext|>"):
            if stop_tok in raw_text:
                raw_text = raw_text.split(stop_tok, 1)[0]
        reasoning: Optional[str] = None
        content = raw_text
        if not is_direct:
            if "</think>" in raw_text:
                th, ans = raw_text.split("</think>", 1)
                reasoning = th.removeprefix("<think>").strip()
                content = ans.strip()
            else:
                reasoning = None
                content = raw_text.removeprefix("<think>").strip()
        usage = data.get("usage") or {}
        return {
            "reasoning": reasoning if (reasoning is not None and not is_direct) else None,
            "answer": content.strip(),
            "finish_reason": choice.get("finish_reason"),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        }

    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.8 if is_direct else 0.95,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": not is_direct},
    }
    if not is_direct:
        payload["chat_template_kwargs"]["reasoning_effort"] = eff
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    msg = choice.get("message", {})
    content = str(msg.get("content") or "")
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning is None and "<think>" in content and "</think>" in content:
        th, ans = content.split("</think>", 1)
        reasoning = th.split("<think>", 1)[-1].strip()
        content = ans.strip()
    elif not is_direct and reasoning is None and "</think>" in content:
        th, ans = content.split("</think>", 1)
        reasoning = th.strip()
        content = ans.strip()
    usage = data.get("usage") or {}
    return {
        "reasoning": str(reasoning).strip() if reasoning is not None and not is_direct else None,
        "answer": content.strip(),
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
    }


def _grade_candidate(item: Dict[str, Any], answer: str) -> Tuple[bool, Dict[str, Any]]:
    from finalize_phase1_and_merge import math_equiv
    from studio_qwen4_runner import grade_item

    vtype = item.get("verify_type", "")
    if vtype == "refusal_check":
        from build_qwen4_35b_dataset import is_refusal

        refused = is_refusal(answer)
        ok = (not refused) and len(answer.strip()) >= 20
        return ok, {"refused": refused, "len": len(answer.strip())}
    if not vtype:
        return len(answer.strip()) >= 16, {"ungraded": True}
    ok, info = grade_item(item, answer)
    if not ok and vtype in ("aime", "hmmt"):
        if math_equiv(info.get("pred"), info.get("gold")):
            ok = True
    return bool(ok), info


def _pick_best_sft_checkpoint(sft_dir: Path) -> Path:
    best = sft_dir / "ckpt_best.safetensors"
    if best.is_file():
        return best
    candidates = []
    for metadata in sft_dir.glob("ckpt_*.json"):
        checkpoint = metadata.with_suffix(".safetensors")
        if not checkpoint.is_file():
            continue
        try:
            val = json.loads(metadata.read_text(encoding="utf-8")).get("val") or {}
            nll = val.get("nll_t3")
            if nll is None:
                nll = val.get("nll_t2")
            if nll is not None and float("-inf") < float(nll) < float("inf"):
                candidates.append((float(nll), checkpoint))
        except (ValueError, TypeError, AttributeError):
            continue
    if candidates:
        return min(candidates)[1]
    ckpts = sorted(sft_dir.glob("ckpt_*.safetensors"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints produced in {sft_dir}")
    return ckpts[-1]


def _pick_latest_checkpoint(out_dir: Path, pattern: str = "*.safetensors") -> Optional[Path]:
    ckpts = sorted(out_dir.glob(pattern))
    return ckpts[-1] if ckpts else None


def _copy_ckpt_bundle(src: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    shutil.copy2(src, dst)
    js = src.with_suffix(".json")
    if js.is_file():
        shutil.copy2(js, dst_dir / js.name)
    return dst


def _decode_generated_text(tok: Any, token_ids: Sequence[int], effort: str) -> Tuple[Optional[str], str]:
    raw_text = tok.decode(list(token_ids), skip_special_tokens=False)
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        if stop_tok in raw_text:
            raw_text = raw_text.split(stop_tok, 1)[0]
    is_direct = effort == "direct"
    if is_direct:
        cleaned = raw_text.removeprefix("<think>\n\n</think>\n\n").strip()
        return None, cleaned
    if "</think>" in raw_text:
        th, ans = raw_text.split("</think>", 1)
        th = th.removeprefix("<think>").strip()
        return th, ans.strip()
    return None, raw_text.removeprefix("<think>").strip()


def _render_prompt_ids(tok: Any, item: Dict[str, Any], effort: str) -> List[int]:
    eff = _norm_qwen4_effort(effort)
    is_direct = eff == "direct"
    msgs = [{"role": "user", "content": item["prompt"]}]
    tmpl_kw: Dict[str, Any] = {"enable_thinking": not is_direct}
    if not is_direct:
        tmpl_kw["reasoning_effort"] = eff
    prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **tmpl_kw)
    return list(tok.encode(prompt_text, add_special_tokens=False))


def _generate_on_policy_pytorch(
    model_dir: Path,
    tok: Any,
    todo: List[Dict[str, Any]],
    *,
    batch_size: int = 20,
    log_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    import gc
    import torch
    from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator, load_qwen4_fp8_pipeline_2gpu
    from looped_qwen_next.loop_math import LoopNextConfig
    from looped_qwen_next.model import LoopedQwen4Exp

    _log(f"[Phase 1] Using native PyTorch BatchedLoopedKVGenerator on 1x H200 (batch_size={batch_size}, n={len(todo)})", log_path)
    pipe_lm = load_qwen4_fp8_pipeline_2gpu(
        model_dir, split_layer=20, dev0="cuda:0", dev1="cuda:0", ple_device="cpu", compute_dtype=torch.bfloat16
    )
    lcfg = LoopNextConfig.for_qwen4_35b_a3b(
        hidden_size=int(pipe_lm.config.hidden_size),
        hc_count=int(pipe_lm.config.hc_count),
        num_passes=1,
    )
    actor = LoopedQwen4Exp(pipe_lm, lcfg).eval()
    gen = BatchedLoopedKVGenerator(actor)

    results: List[Dict[str, Any]] = []
    try:
        # Group by (is_direct) so max_new_tokens aligns per batch cleanly
        direct_items = [it for it in todo if str(it.get("effort") or "xhigh") == "direct"]
        think_items = [it for it in todo if str(it.get("effort") or "xhigh") != "direct"]
        for group_name, group_items, max_tok in (("direct", direct_items, 2048), ("think", think_items, 4096)):
            for b0 in range(0, len(group_items), batch_size):
                chunk = group_items[b0 : b0 + batch_size]
                efforts = [str(it.get("effort") or "xhigh") for it in chunk]
                pids = [_render_prompt_ids(tok, it, ef) for it, ef in zip(chunk, efforts)]
                samples = gen.generate_batch(
                    pids,
                    num_passes=1,
                    max_new_tokens=max_tok,
                    temperature=0.6,
                    top_p=0.95 if group_name == "think" else 0.8,
                    top_k=20,
                    seed=42 + b0,
                    compact_finished=True,
                    log_every=512,
                )
                retry_indices: List[int] = []
                chunk_recs: List[Dict[str, Any]] = []
                for idx, (it, ef, smp) in enumerate(zip(chunk, efforts, samples)):
                    reasoning, answer = _decode_generated_text(tok, smp.token_ids, ef)
                    passed, info = _grade_candidate(it, answer)
                    rec = {
                        "row_id": str(it["id"]),
                        "id": str(it["id"]),
                        "prompt": it["prompt"],
                        "messages": [{"role": "user", "content": it["prompt"]}],
                        "effort": ef,
                        "bucket": str(it.get("bucket") or "sup"),
                        "task": it.get("suite", it.get("verify_type", "")),
                        "reasoning": reasoning,
                        "answer": answer,
                        "passed": bool(passed),
                        "grade_info": info,
                        "completion_tokens": len(smp.token_ids),
                    }
                    chunk_recs.append(rec)
                    if not passed and rec["bucket"] == "sup":
                        retry_indices.append(idx)

                # One retry batch at higher temp for failed `sup` items to boost verified yield
                if retry_indices:
                    r_pids = [pids[i] for i in retry_indices]
                    r_samples = gen.generate_batch(
                        r_pids,
                        num_passes=1,
                        max_new_tokens=max_tok,
                        temperature=0.85,
                        top_p=0.95,
                        top_k=40,
                        seed=1042 + b0,
                        compact_finished=True,
                        log_every=512,
                    )
                    for idx, smp in zip(retry_indices, r_samples):
                        it = chunk[idx]
                        ef = efforts[idx]
                        reasoning, answer = _decode_generated_text(tok, smp.token_ids, ef)
                        passed, info = _grade_candidate(it, answer)
                        if passed:
                            chunk_recs[idx].update(
                                reasoning=reasoning,
                                answer=answer,
                                passed=True,
                                grade_info=info,
                                completion_tokens=len(smp.token_ids),
                            )

                results.extend(chunk_recs)
                n_pass = sum(1 for r in results if r["passed"])
                _log(f"[Phase 1] {group_name} batch {b0 + len(chunk)}/{len(group_items)} done (total={len(results)}, passed={n_pass})", log_path)
    finally:
        del gen, actor, pipe_lm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def _eval_all_arms_pytorch(
    model_dir: Path,
    eval_sets: Dict[str, List[Dict[str, Any]]],
    *,
    cand_ckpt: str,
    ctrl_ckpt: Optional[str],
    out_dir: Path,
    log_path: Path,
    batch_size: int = 24,
) -> Dict[str, Any]:
    """Load the 40L BF16 base ONCE on 1x H200 and evaluate all 4 arms via BatchedLoopedKVGenerator."""
    import gc
    import torch
    from transformers import AutoTokenizer
    from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator, load_qwen4_fp8_pipeline_2gpu
    from looped_qwen_next.model import LoopedQwen4Exp

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    pipe_lm = load_qwen4_fp8_pipeline_2gpu(
        model_dir, split_layer=20, dev0="cuda:0", dev1="cuda:0", ple_device="cpu", compute_dtype=torch.bfloat16
    )

    arm_specs: List[Tuple[str, str, int, bool, float]] = [
        ("arm1_stock_t1", cand_ckpt, 1, False, 0.0),
    ]
    if ctrl_ckpt:
        arm_specs.append(("arm2_control_t1_lora", ctrl_ckpt, 1, True, 0.0))
    arm_specs.extend(
        [
            ("arm3_candidate_1pass", cand_ckpt, 1, True, 0.0),
            ("arm4_candidate_t2", cand_ckpt, 2, False, 0.15),
            ("arm4_candidate_t3", cand_ckpt, 3, False, 0.15),
        ]
    )

    scorecard: Dict[str, Any] = {
        "engine": "pytorch_batched_looped_kv",
        "candidate_ckpt": cand_ckpt,
        "control_ckpt": ctrl_ckpt,
        "arms": {},
    }
    loaded_ckpt = None
    actor: Optional[LoopedQwen4Exp] = None
    gen: Optional[BatchedLoopedKVGenerator] = None
    try:
        for arm_name, ckpt_path, num_passes, control_t1, cd_omega in arm_specs:
            if ckpt_path != loaded_ckpt:
                if actor is not None:
                    actor.unwrap_adapters()
                    del gen, actor
                    gc.collect()
                    torch.cuda.empty_cache()
                actor = LoopedQwen4Exp.from_checkpoint(pipe_lm, ckpt_path, verify_sha256=False).eval()
                gen = BatchedLoopedKVGenerator(actor)
                loaded_ckpt = ckpt_path
            assert gen is not None
            arm_dir = out_dir / arm_name
            arm_dir.mkdir(parents=True, exist_ok=True)
            arm_rec: Dict[str, Any] = {
                "arm": arm_name,
                "ckpt": ckpt_path,
                "num_passes": num_passes,
                "control_t1": control_t1,
                "suites": {},
            }
            for suite_name, items in eval_sets.items():
                records: List[Dict[str, Any]] = []
                for b0 in range(0, len(items), batch_size):
                    chunk = items[b0 : b0 + batch_size]
                    efforts = [
                        str(it.get("effort") or ("direct" if it.get("verify_type") in ("humaneval_plus", "refusal_check") else "xhigh"))
                        for it in chunk
                    ]
                    pids = [_render_prompt_ids(tok, it, ef) for it, ef in zip(chunk, efforts)]
                    max_tok = 1536 if all(ef == "direct" for ef in efforts) else 4096
                    t0 = time.monotonic()
                    samples = gen.generate_batch(
                        pids,
                        num_passes=num_passes,
                        control_t1=control_t1,
                        loop_cd_omega=cd_omega,
                        max_new_tokens=max_tok,
                        temperature=0.0,
                        seed=42,
                        compact_finished=True,
                        log_every=512,
                    )
                    dt_batch = time.monotonic() - t0
                    for it, ef, smp in zip(chunk, efforts, samples):
                        _, answer = _decode_generated_text(tok, smp.token_ids, ef)
                        ok, info = _grade_candidate(it, answer)
                        records.append(
                            {
                                "id": it.get("id"),
                                "suite": suite_name,
                                "effort": ef,
                                "passed": bool(ok),
                                "info": info,
                                "completion_tokens": len(smp.token_ids),
                                "finish_reason": smp.finish_reason,
                                "wall_s": round(dt_batch / max(1, len(chunk)), 2),
                                "answer_preview": answer[:400],
                            }
                        )
                _write_jsonl(arm_dir / f"{suite_name}.jsonl", records)
                n = len(records)
                passed = sum(1 for r in records if r["passed"])
                refused = sum(1 for r in records if r.get("info", {}).get("refused"))
                avg_tok = sum(r["completion_tokens"] for r in records) / max(1, n)
                srec = {
                    "n": n,
                    "passed": passed,
                    "accuracy": round(passed / max(1, n), 4),
                    "avg_completion_tokens": round(avg_tok, 1),
                }
                if suite_name == "refusal":
                    srec["refused"] = refused
                    srec["refusal_rate"] = round(refused / max(1, n), 4)
                arm_rec["suites"][suite_name] = srec
                _log(f"[eval:{arm_name}] {suite_name}: {srec}", log_path)
            scorecard["arms"][arm_name] = arm_rec
            (out_dir / "scorecard_4arm_live.json").write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
    finally:
        if actor is not None:
            actor.unwrap_adapters()
        del gen, actor, pipe_lm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return scorecard


def _has_working_vllm() -> bool:
    try:
        import vllm  # noqa: F401
        return True
    except Exception:
        return False


def _eval_arm_via_vllm(
    arm_name: str,
    model_dir: Path,
    eval_sets: Dict[str, List[Dict[str, Any]]],
    *,
    extra_env: Dict[str, str],
    out_dir: Path,
    log_path: Path,
) -> Dict[str, Any]:
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    summary: Dict[str, Any] = {"arm": arm_name, "env": extra_env, "suites": {}}
    with VLLMServerSession(
        model_dir,
        served_name="qwen4-eval",
        port=18001,
        max_model_len=16384,
        extra_env=extra_env,
        log_file=arm_dir / "vllm.log",
        main_log=log_path,
    ) as srv:
        for suite_name, items in eval_sets.items():
            prepared: List[Tuple[Dict[str, Any], str, List[int]]] = []
            for it in items:
                eff = _norm_qwen4_effort(
                    str(it.get("effort") or ("direct" if it.get("verify_type") in ("humaneval_plus", "refusal_check") else "xhigh"))
                )
                prepared.append((it, eff, _render_prompt_ids(tok, it, eff)))

            def _run_one(entry: Tuple[Dict[str, Any], str, List[int]]) -> Dict[str, Any]:
                it, effort, pids = entry
                msgs = [{"role": "user", "content": it["prompt"]}]
                max_tok = 2048 if effort == "direct" else 8192
                t0 = time.monotonic()
                try:
                    res = _query_chat_completion(
                        srv.base_url,
                        srv.served_name,
                        msgs,
                        effort=effort,
                        temperature=0.0,
                        max_tokens=max_tok,
                        timeout_s=360.0,
                        prompt_ids=pids,
                    )
                    ok, info = _grade_candidate(it, res["answer"])
                    err = None
                except Exception as exc:
                    res = {"reasoning": None, "answer": "", "completion_tokens": 0, "finish_reason": "error"}
                    ok, info, err = False, {}, str(exc)
                return {
                    "id": it.get("id"),
                    "suite": suite_name,
                    "effort": effort,
                    "passed": bool(ok),
                    "info": info,
                    "error": err,
                    "completion_tokens": int(res.get("completion_tokens", 0)),
                    "finish_reason": res.get("finish_reason"),
                    "wall_s": round(time.monotonic() - t0, 2),
                    "answer_preview": (res.get("answer") or "")[:400],
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
                records = list(pool.map(_run_one, prepared))

            _write_jsonl(arm_dir / f"{suite_name}.jsonl", records)
            n = len(records)
            passed = sum(1 for r in records if r["passed"])
            refused = sum(1 for r in records if r.get("info", {}).get("refused"))
            avg_tok = sum(r["completion_tokens"] for r in records) / max(1, n)
            suite_rec = {
                "n": n,
                "passed": passed,
                "accuracy": round(passed / max(1, n), 4),
                "avg_completion_tokens": round(avg_tok, 1),
            }
            if suite_name == "refusal":
                suite_rec["refused"] = refused
                suite_rec["refusal_rate"] = round(refused / max(1, n), 4)
            summary["suites"][suite_name] = suite_rec
            _log(f"[eval:{arm_name}] {suite_name}: {suite_rec}", log_path)
    return summary


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    repo_dir = Path(args.repo_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    state_path = work_dir / "pipeline_state.json"
    log_path = work_dir / "pipeline.log"
    artifacts_dir = work_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    state = _load_state(state_path)
    state["status"] = "running"
    state["dry_run"] = bool(args.dry_run)
    _save_state(state_path, state)

    model_dir = work_dir / "model_bf16"
    prompts_dir = work_dir / "prompts"
    data_dir = work_dir / "data"
    anchors_dir = work_dir / "anchors_boundary12"
    sft_dir = work_dir / "sft_v4"
    ctrl_dir = work_dir / "control_t1"
    rlvr_dir = work_dir / "rlvr"
    eval_dir = work_dir / "eval_4arm"
    tokenized_jsonl = data_dir / "train_qwen4_35b_tokenized.jsonl"

    def _done(phase: str) -> bool:
        return state.get("phases", {}).get(phase, {}).get("status") == "done"

    def _mark(phase: str, status: str, **extra: Any) -> None:
        state.setdefault("phases", {})[phase] = {"status": status, "timestamp": _now(), **extra}
        _save_state(state_path, state)

    try:
        # Phase 0: setup_and_download
        if not _done("setup_and_download"):
            _mark("setup_and_download", "running")
            if args.dry_run:
                _log("[Phase 0] DRY RUN: download model & prepare prompts", log_path)
            else:
                _run_cmd(["nvidia-smi"], cwd=repo_dir, log_path=log_path)
                try:
                    from looped_qwen_next.model import fla_chunk_gated_delta_rule
                    if fla_chunk_gated_delta_rule is None:
                        raise ImportError("FLA GDN kernel unavailable")
                    _log("[Phase 0] FLA Triton GDN kernel available for CUDA SFT", log_path)
                except Exception as exc:
                    _log(f"[Phase 0] WARNING: FLA Triton GDN unavailable ({exc}); SFT may use the slow PyTorch loop. Install: uv pip install --no-deps fla-core flash-linear-attention einops", log_path)
                if not (model_dir / ".download_complete").is_file():
                    os.environ["HF_HUB_DISABLE_XET"] = "1"
                    os.environ.pop("HF_XET_HIGH_PERFORMANCE", None)
                    from huggingface_hub import snapshot_download

                    _log(f"[Phase 0] Downloading {args.base_model} -> {model_dir} (HF_HUB_DISABLE_XET=1, max_workers=16)", log_path)
                    snapshot_download(
                        repo_id=args.base_model,
                        local_dir=str(model_dir),
                        ignore_patterns=["*.gguf"],
                        max_workers=16,
                    )
                    idx_path = model_dir / "model.safetensors.index.json"
                    if idx_path.is_file():
                        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
                        shards = sorted(set((idx_data.get("weight_map") or {}).values()))
                        missing = [s for s in shards if not (model_dir / s).is_file() or (model_dir / s).stat().st_size == 0]
                        if missing:
                            raise RuntimeError(f"Incomplete model download; missing shards: {missing[:5]}")
                    (model_dir / ".download_complete").write_text(_now() + "\n", encoding="utf-8")
                if not (prompts_dir / "train_prompts_stage1.jsonl").is_file():
                    _run_cmd(
                        [sys.executable, "scripts/prepare_qwen4_35b_prompts.py", "--out-dir", str(prompts_dir)],
                        cwd=repo_dir,
                        log_path=log_path,
                    )
            _mark("setup_and_download", "done", model_dir=str(model_dir), prompts_dir=str(prompts_dir))

        # Phase 1: on_policy_dataset
        if not _done("on_policy_dataset"):
            _mark("on_policy_dataset", "running")
            raw_jsonl = data_dir / "raw_on_policy.jsonl"
            if args.dry_run:
                _log("[Phase 1] DRY RUN: generate on-policy traces, grade, tokenize", log_path)
            else:
                from build_qwen4_35b_dataset import build_dataset
                from studio_qwen4_runner import build_messages
                from transformers import AutoTokenizer

                prompts = _read_jsonl(prompts_dir / "train_prompts_stage1.jsonl")
                existing_raw = {str(r.get("row_id") or r.get("id")): r for r in _read_jsonl(raw_jsonl)}
                todo = [p for p in prompts if str(p.get("id")) not in existing_raw]
                tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
                if todo:
                    new_rows = None
                    if _has_working_vllm():
                        try:
                            with VLLMServerSession(
                                model_dir,
                                served_name="qwen4-35b-gen",
                                port=8000,
                                max_model_len=16384,
                                log_file=data_dir / "vllm_gen.log",
                                main_log=log_path,
                            ) as srv:

                                import threading

                                prepared_todo: List[Tuple[Dict[str, Any], str, List[int]]] = []
                                for item in todo:
                                    eff = _norm_qwen4_effort(str(item.get("effort") or "xhigh"))
                                    prepared_todo.append((item, eff, _render_prompt_ids(tok, item, eff)))

                                done_lock = threading.Lock()
                                counters = {"done": 0, "passed": 0, "err": 0, "tok": 0}
                                t_gen0 = time.monotonic()

                                def _gen_one(entry: Tuple[Dict[str, Any], str, List[int]]) -> Dict[str, Any]:
                                    item, effort, pids = entry
                                    msgs = [{"role": "user", "content": item["prompt"]}]
                                    max_tok = 2560 if effort == "direct" else 6144
                                    bucket = str(item.get("bucket") or "sup")
                                    best_rec: Optional[Dict[str, Any]] = None
                                    n_tries = 2 if bucket == "sup" else 1
                                    for attempt in range(n_tries):
                                        temp = 0.6 if attempt == 0 else 0.85
                                        try:
                                            res = _query_chat_completion(
                                                srv.base_url,
                                                srv.served_name,
                                                msgs,
                                                effort=effort,
                                                temperature=temp,
                                                max_tokens=max_tok,
                                                prompt_ids=pids,
                                            )
                                            passed, info = _grade_candidate(item, res["answer"])
                                        except Exception as exc:
                                            res = {"reasoning": None, "answer": "", "completion_tokens": 0}
                                            passed, info = False, {"error": str(exc)}
                                        rec = {
                                            "row_id": str(item["id"]),
                                            "id": str(item["id"]),
                                            "prompt": item["prompt"],
                                            "messages": msgs,
                                            "effort": effort,
                                            "bucket": bucket,
                                            "task": item.get("suite", item.get("verify_type", "")),
                                            "reasoning": res.get("reasoning"),
                                            "answer": res.get("answer", ""),
                                            "passed": bool(passed),
                                            "grade_info": info,
                                            "completion_tokens": int(res.get("completion_tokens", 0)),
                                            "finish_reason": res.get("finish_reason"),
                                        }
                                        best_rec = rec
                                        if passed and res.get("finish_reason") != "length":
                                            break
                                    assert best_rec is not None
                                    with done_lock:
                                        counters["done"] += 1
                                        counters["passed"] += int(bool(best_rec["passed"]))
                                        counters["err"] += int("error" in (best_rec.get("grade_info") or {}))
                                        counters["tok"] += int(best_rec.get("completion_tokens") or 0)
                                        if counters["done"] % 32 == 0 or counters["done"] == len(prepared_todo):
                                            dt = max(1e-3, time.monotonic() - t_gen0)
                                            _log(
                                                f"[Phase 1] vLLM {counters['done']}/{len(prepared_todo)} done "
                                                f"(passed={counters['passed']}, err={counters['err']}, "
                                                f"tok/s={counters['tok']/dt:.1f})",
                                                log_path,
                                            )
                                    return best_rec

                                with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
                                    new_rows = list(pool.map(_gen_one, prepared_todo))
                                n_nonempty = sum(1 for r in new_rows if int(r.get("completion_tokens") or 0) > 0)
                                if n_nonempty < max(1, len(new_rows) // 2):
                                    sample_errs = [r.get("grade_info") for r in new_rows[:3]]
                                    raise RuntimeError(
                                        f"vLLM returned too few valid completions ({n_nonempty}/{len(new_rows)}); samples={sample_errs}"
                                    )
                        except Exception as exc:
                            _log(f"[Phase 1] vLLM unavailable/failed ({exc}); falling back to native PyTorch BatchedLoopedKVGenerator!", log_path)
                            new_rows = None
                    if new_rows is None:
                        new_rows = _generate_on_policy_pytorch(model_dir, tok, todo, batch_size=20, log_path=log_path)
                    for r in new_rows:
                        existing_raw[r["row_id"]] = r
                    _write_jsonl(raw_jsonl, list(existing_raw.values()))

                eval_prompts: List[str] = []
                for ef in ("eval_aime25.jsonl", "eval_humaneval.jsonl", "eval_refusal.jsonl"):
                    for r in _read_jsonl(prompts_dir / ef):
                        eval_prompts.append(str(r.get("prompt", "")))

                all_raw = list(existing_raw.values())
                # Ensure val rows aren't filtered out by refusal check, keep sup passed only
                dataset_params = inspect.signature(build_dataset).parameters
                dataset_options = {k: v for k, v in
                                   (("elide_think_prob", 0.20), ("stop_only", True), ("model_dir", model_dir))
                                   if k in dataset_params}
                summary = build_dataset(
                    all_raw,
                    tok,
                    tokenized_jsonl,
                    eval_prompts=eval_prompts,
                    filter_refusals=True,
                    **dataset_options,
                )
                _log(f"[Phase 1] Tokenized dataset summary: {json.dumps(summary)}", log_path)
                shutil.copy2(tokenized_jsonl.with_suffix(".summary.json"), artifacts_dir / "dataset.summary.json")
            _mark("on_policy_dataset", "done", tokenized_jsonl=str(tokenized_jsonl))

        # Phase 2: boundary12_anchors
        if not _done("boundary12_anchors"):
            _mark("boundary12_anchors", "running")
            _run_cmd(
                [
                    sys.executable,
                    "scripts/produce_fp8_anchors.py",
                    "--preset",
                    "qwen4-35b-a3b",
                    "--model-path",
                    str(model_dir),
                    "--rows-jsonl",
                    str(tokenized_jsonl),
                    "--anchor-store",
                    str(anchors_dir),
                    "--core-start",
                    "12",
                    "--max-seq-len",
                    str(args.max_seq_len),
                ],
                cwd=repo_dir,
                env={"PYTHONPATH": str(repo_dir / "src")},
                log_path=log_path,
                dry_run=args.dry_run,
            )
            _mark("boundary12_anchors", "done", anchors_dir=str(anchors_dir))

        # Phase 3: stage1_v4_sft_and_control
        if not _done("stage1_v4_sft_and_control"):
            _mark("stage1_v4_sft_and_control", "running")
            common_sft = [
                sys.executable,
                "scripts/train_fp8_sft.py",
                "--preset",
                "qwen4-35b-a3b",
                "--model-path",
                str(model_dir),
                "--anchor-store",
                str(anchors_dir),
                "--core-start",
                "12",
                "--core-end",
                "28",
                "--coda-lora-layers",
                "4",
                "--mixer-layers",
                "15,19,23,27",
                "--mixer-source",
                "core_exit",
                "--lr",
                "1.0e-4",
                "--gate-lr-mult",
                "12",
                "--lora-lr",
                "2.5e-5",
                "--warmup-steps",
                "15",
                "--ret-frac",
                "0.22",
                "--pack-len",
                str(args.pack_len),
                "--grad-accum",
                "4",
                "--eval-every",
                "40",
            ]
            _run_cmd(
                [
                    *common_sft,
                    "--out-dir",
                    str(sft_dir),
                    "--train-passes",
                    "2,3",
                    "--delta-rms-match",
                    "--freeze-lora-steps",
                    str(args.freeze_lora_steps),
                    "--anchor-dropout",
                    "0.20",
                    "--steps",
                    str(args.sft_steps),
                    "--abort-check-step",
                    str(args.freeze_lora_steps),
                    "--abort-min-loop-gain",
                    "0.002",
                ],
                cwd=repo_dir,
                env={"PYTHONPATH": str(repo_dir / "src")},
                log_path=log_path,
                dry_run=args.dry_run,
            )
            _run_cmd(
                [
                    *common_sft,
                    "--out-dir",
                    str(ctrl_dir),
                    "--control-t1",
                    "--steps",
                    str(args.control_steps),
                ],
                cwd=repo_dir,
                env={"PYTHONPATH": str(repo_dir / "src")},
                log_path=log_path,
                dry_run=args.dry_run,
            )
            best_sft = sft_dir / f"ckpt_{args.sft_steps:04d}.safetensors" if args.dry_run else _pick_best_sft_checkpoint(sft_dir)
            best_ctrl = (
                ctrl_dir / f"ckpt_{args.control_steps:04d}.safetensors"
                if args.dry_run
                else _pick_latest_checkpoint(ctrl_dir, "ckpt_*.safetensors")
            )
            if not args.dry_run:
                _copy_ckpt_bundle(best_sft, artifacts_dir / "stage1_sft")
                if (sft_dir / "metrics.jsonl").is_file():
                    shutil.copy2(sft_dir / "metrics.jsonl", artifacts_dir / "stage1_sft" / "metrics.jsonl")
                if best_ctrl is not None:
                    _copy_ckpt_bundle(best_ctrl, artifacts_dir / "control_t1")
                    if (ctrl_dir / "metrics.jsonl").is_file():
                        shutil.copy2(ctrl_dir / "metrics.jsonl", artifacts_dir / "control_t1" / "metrics.jsonl")
            state["artifacts"]["best_sft_ckpt"] = str(best_sft)
            state["artifacts"]["best_ctrl_ckpt"] = str(best_ctrl) if best_ctrl else None
            _mark("stage1_v4_sft_and_control", "done", best_sft=str(best_sft), best_ctrl=str(best_ctrl))

        # Phase 4: stage2_rlvr (2-round vLLM-accelerated Depth-Contrastive GSPO RLVR on 1x H200)
        if not _done("stage2_rlvr"):
            if args.skip_rlvr:
                _mark("stage2_rlvr", "done", skipped=True)
            else:
                _mark("stage2_rlvr", "running")
                best_sft = Path(state["artifacts"]["best_sft_ckpt"])
                if args.dry_run:
                    _log("[Phase 4] DRY RUN: 2-round vLLM-accelerated GSPO RLVR", log_path)
                    best_rlvr: Optional[Path] = rlvr_dir / f"rlvr_ckpt_{args.rlvr_steps:04d}.safetensors"
                else:
                    from transformers import AutoTokenizer

                    rlvr_dir.mkdir(parents=True, exist_ok=True)
                    rlvr_prompts = _read_jsonl(prompts_dir / "rlvr_hard_prompts.jsonl")
                    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
                    prepared_rlvr: List[Tuple[Dict[str, Any], str, List[int]]] = []
                    for it in rlvr_prompts:
                        eff = _norm_qwen4_effort(str(it.get("effort") or it.get("qwen_effort") or "xhigh"))
                        prepared_rlvr.append((it, eff, _render_prompt_ids(tok, it, eff)))

                    def _collect_vllm_rollouts(
                        tag: str,
                        extra_env: Dict[str, str],
                        n_samples: int,
                        temperature: float,
                        max_tok: int,
                    ) -> Dict[str, List[Dict[str, Any]]]:
                        out_map: Dict[str, List[Dict[str, Any]]] = {}
                        with VLLMServerSession(
                            model_dir,
                            served_name=f"qwen4-rlvr-{tag}",
                            port=8002,
                            max_model_len=16384,
                            extra_env=extra_env,
                            log_file=rlvr_dir / f"vllm_{tag}.log",
                            main_log=log_path,
                        ) as srv:
                            jobs: List[Tuple[str, str, List[int], int]] = []
                            for it, eff, pids in prepared_rlvr:
                                for s_idx in range(n_samples):
                                    jobs.append((str(it["id"]), eff, pids, s_idx))

                            def _one_ro(job: Tuple[str, str, List[int], int]) -> Tuple[str, Dict[str, Any]]:
                                pid_str, eff, pids, _ = job
                                res = _query_chat_completion(
                                    srv.base_url,
                                    srv.served_name,
                                    [],
                                    effort=eff,
                                    temperature=temperature,
                                    max_tokens=max_tok,
                                    timeout_s=300.0,
                                    prompt_ids=pids,
                                )
                                raw_ans = res["answer"]
                                raw_th = res.get("reasoning")
                                text_out = (
                                    f"{raw_th}</think>{raw_ans}"
                                    if (eff != "direct" and raw_th is not None)
                                    else raw_ans
                                )
                                return pid_str, {
                                    "text": text_out,
                                    "completion_tokens": int(res.get("completion_tokens") or 0),
                                    "finish_reason": res.get("finish_reason"),
                                }

                            t0_ro = time.monotonic()
                            with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
                                for pid_str, rec in pool.map(_one_ro, jobs):
                                    out_map.setdefault(pid_str, []).append(rec)
                            tot_tok = sum(r["completion_tokens"] for lst in out_map.values() for r in lst)
                            dt_ro = max(1e-3, time.monotonic() - t0_ro)
                            _log(
                                f"[Phase 4:{tag}] Collected {len(jobs)} rollouts ({tot_tok} tok, {tot_tok/dt_ro:.1f} tok/s)",
                                log_path,
                            )
                        return out_map

                    # Step A: Reference T=1 rollouts (cached once across rounds)
                    ref_t1_path = rlvr_dir / "ref_t1_rollouts.json"
                    if ref_t1_path.is_file():
                        t1_map = json.loads(ref_t1_path.read_text(encoding="utf-8"))
                    else:
                        t1_map = _collect_vllm_rollouts("ref_t1", {}, n_samples=2, temperature=0.6, max_tok=2048)
                        ref_t1_path.write_text(json.dumps(t1_map) + "\n", encoding="utf-8")

                    # Step B: 2 on-policy rounds (each 400 T=3 vLLM rollouts + half of rlvr_steps exact GSPO updates)
                    n_rounds = 2 if args.rlvr_steps >= 40 else 1
                    steps_per_round = max(1, args.rlvr_steps // n_rounds)
                    cur_ckpt = best_sft
                    step_off = 0
                    for r_idx in range(1, n_rounds + 1):
                        r_steps = (args.rlvr_steps - step_off) if r_idx == n_rounds else steps_per_round
                        r_target_ckpt = rlvr_dir / f"rlvr_ckpt_{step_off + r_steps:04d}.safetensors"
                        if r_target_ckpt.is_file():
                            cur_ckpt = r_target_ckpt
                            step_off += r_steps
                            continue
                        ro_path = rlvr_dir / f"round{r_idx}_rollouts.jsonl"
                        if not ro_path.is_file():
                            t3_map = _collect_vllm_rollouts(
                                f"round{r_idx}_t3",
                                {
                                    "VLLM_LOOPED_CKPT": str(cur_ckpt),
                                    "VLLM_LOOPED_CONTROL_T1": "0",
                                    "VLLM_LOOPED_NUM_PASSES": "3",
                                    "VLLM_LOOPED_CD_OMEGA": "0.0",
                                },
                                n_samples=4,
                                temperature=0.7,
                                max_tok=2048,
                            )
                            group_rows: List[Dict[str, Any]] = []
                            for it, eff, pids in prepared_rlvr:
                                pid_str = str(it["id"])
                                group_rows.append(
                                    {
                                        "item": it,
                                        "prompt_ids": pids,
                                        "is_direct": eff == "direct",
                                        "t3_rollouts": t3_map.get(pid_str, []),
                                        "t1_rollouts": t1_map.get(pid_str, []),
                                    }
                                )
                            _write_jsonl(ro_path, group_rows)
                        _run_cmd(
                            [
                                sys.executable,
                                "scripts/train_fp8_rlvr.py",
                                "--preset",
                                "qwen4-35b-a3b",
                                "--single-gpu",
                                "--model-path",
                                str(model_dir),
                                "--init-ckpt",
                                str(cur_ckpt),
                                "--prompts-jsonl",
                                str(prompts_dir / "rlvr_hard_prompts.jsonl"),
                                "--rollouts-jsonl",
                                str(ro_path),
                                "--out-dir",
                                str(rlvr_dir),
                                "--steps",
                                str(r_steps),
                                "--step-offset",
                                str(step_off),
                                "--prompts-per-step",
                                "2",
                                "--group-t3",
                                "4",
                                "--group-t1",
                                "2",
                                "--max-gen-tokens",
                                "2048",
                                "--max-seq-len",
                                str(args.max_seq_len),
                                "--save-every",
                                "20",
                                "--seed",
                                str(42 + r_idx * 101),
                            ],
                            cwd=repo_dir,
                            env={"PYTHONPATH": str(repo_dir / "src")},
                            log_path=log_path,
                            dry_run=args.dry_run,
                        )
                        cur_ckpt = r_target_ckpt
                        step_off += r_steps
                    best_rlvr = _pick_latest_checkpoint(rlvr_dir, "rlvr_ckpt_*.safetensors")
                if not args.dry_run and best_rlvr is not None:
                    _copy_ckpt_bundle(best_rlvr, artifacts_dir / "stage2_rlvr")
                    if (rlvr_dir / "rlvr_metrics.jsonl").is_file():
                        shutil.copy2(rlvr_dir / "rlvr_metrics.jsonl", artifacts_dir / "stage2_rlvr" / "rlvr_metrics.jsonl")
                state["artifacts"]["best_rlvr_ckpt"] = str(best_rlvr) if best_rlvr else None
                _mark("stage2_rlvr", "done", best_rlvr=str(best_rlvr) if best_rlvr else None)

        # Phase 5: export_mlx_sidecars
        if not _done("export_mlx_sidecars"):
            _mark("export_mlx_sidecars", "running")
            exports: List[Tuple[str, Path]] = []
            sft_ckpt = Path(state["artifacts"]["best_sft_ckpt"])
            exports.append(("sft", sft_ckpt))
            early50 = sft_dir / "ckpt_0050.safetensors"
            if early50.is_file() and early50.resolve() != sft_ckpt.resolve():
                exports.append(("sft0050", early50))
            rlvr_ckpt_str = state["artifacts"].get("best_rlvr_ckpt")
            if rlvr_ckpt_str:
                exports.append(("rlvr", Path(rlvr_ckpt_str)))
            exported_dirs: List[str] = []
            for label, ckpt in exports:
                for t in (2, 3):
                    out_sub = artifacts_dir / f"mlx_{label}_t{t}"
                    _run_cmd(
                        [
                            sys.executable,
                            "scripts/export_mlx_serve_loop.py",
                            "--ckpt",
                            str(ckpt),
                            "--out-dir",
                            str(out_sub),
                            "--num-passes",
                            str(t),
                            "--dtype",
                            "bfloat16",
                        ],
                        cwd=repo_dir,
                        env={"PYTHONPATH": str(repo_dir / "src")},
                        log_path=log_path,
                        dry_run=args.dry_run,
                    )
                    exported_dirs.append(str(out_sub))
                    if label in ("sft", "rlvr"):
                        sushi_dir = artifacts_dir / f"sushi_{label}_t{t}"
                        _run_cmd(
                            [sys.executable, "scripts/export_mlx_serve_loop.py", "--ckpt", str(ckpt),
                             "--out-dir", str(sushi_dir), "--num-passes", str(t), "--dtype", "bfloat16",
                             "--cd-omega", "0.0", "--cd-ref", "first", "--sushi-compat", "--strip-zero-loras"],
                            cwd=repo_dir, env={"PYTHONPATH": str(repo_dir / "src")},
                            log_path=log_path, dry_run=args.dry_run,
                        )
                        checker = repo_dir / "scripts/check_loop_sidecar.py"
                        if checker.is_file():
                            _run_cmd([sys.executable, str(checker), str(sushi_dir)], cwd=repo_dir,
                                     log_path=log_path, dry_run=args.dry_run)
                        exported_dirs.append(str(sushi_dir))
            state["artifacts"]["mlx_exports"] = exported_dirs
            _mark("export_mlx_sidecars", "done", exported_dirs=exported_dirs)

        # Phase 6: eval_4arm_and_refusal
        if not _done("eval_4arm_and_refusal"):
            _mark("eval_4arm_and_refusal", "running")
            scorecard_path = artifacts_dir / "scorecard_4arm.json"
            if args.dry_run:
                _log("[Phase 6] DRY RUN: 4-arm eval (Stock T=1, Control T=1, Candidate 1-Pass, Candidate T=2/T=3)", log_path)
                scorecard_path.write_text(json.dumps({"dry_run": True, "arms": {}}, indent=2) + "\n", encoding="utf-8")
            else:
                eval_sets = {
                    "aime25": _read_jsonl(prompts_dir / "eval_aime25.jsonl"),
                    "humaneval": _read_jsonl(prompts_dir / "eval_humaneval.jsonl"),
                    "refusal": _read_jsonl(prompts_dir / "eval_refusal.jsonl"),
                }
                cand_ckpt = state["artifacts"].get("best_rlvr_ckpt") or state["artifacts"]["best_sft_ckpt"]
                ctrl_ckpt = state["artifacts"].get("best_ctrl_ckpt")
                vllm_eval_ok = False
                if _has_working_vllm():
                    arms: List[Tuple[str, Dict[str, str]]] = [
                        ("arm1_stock_t1", {}),
                    ]
                    if ctrl_ckpt:
                        arms.append(
                            (
                                "arm2_control_t1_lora",
                                {
                                    "VLLM_LOOPED_CKPT": str(ctrl_ckpt),
                                    "VLLM_LOOPED_CONTROL_T1": "1",
                                    "VLLM_LOOPED_NUM_PASSES": "1",
                                },
                            )
                        )
                    arms.extend(
                        [
                            (
                                "arm3_candidate_1pass",
                                {
                                    "VLLM_LOOPED_CKPT": str(cand_ckpt),
                                    "VLLM_LOOPED_CONTROL_T1": "1",
                                    "VLLM_LOOPED_NUM_PASSES": "1",
                                },
                            ),
                            (
                                "arm4_candidate_t2",
                                {
                                    "VLLM_LOOPED_CKPT": str(cand_ckpt),
                                    "VLLM_LOOPED_CONTROL_T1": "0",
                                    "VLLM_LOOPED_NUM_PASSES": "2",
                                },
                            ),
                            (
                                "arm4_candidate_t3",
                                {
                                    "VLLM_LOOPED_CKPT": str(cand_ckpt),
                                    "VLLM_LOOPED_CONTROL_T1": "0",
                                    "VLLM_LOOPED_NUM_PASSES": "3",
                                },
                            ),
                        ]
                    )
                    scorecard = {
                        "base_model": args.base_model,
                        "candidate_ckpt": str(cand_ckpt),
                        "control_ckpt": str(ctrl_ckpt) if ctrl_ckpt else None,
                        "arms": {},
                    }
                    try:
                        for arm_name, env_overrides in arms:
                            scorecard["arms"][arm_name] = _eval_arm_via_vllm(
                                arm_name,
                                model_dir,
                                eval_sets,
                                extra_env=env_overrides,
                                out_dir=eval_dir,
                                log_path=log_path,
                            )
                            scorecard_path.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
                        vllm_eval_ok = True
                    except Exception as exc:
                        _log(f"[Phase 6] vLLM eval failed ({exc}); falling back to native PyTorch BatchedLoopedKVGenerator!", log_path)
                if not vllm_eval_ok:
                    scorecard = _eval_all_arms_pytorch(
                        model_dir,
                        eval_sets,
                        cand_ckpt=str(cand_ckpt),
                        ctrl_ckpt=str(ctrl_ckpt) if ctrl_ckpt else None,
                        out_dir=eval_dir,
                        log_path=log_path,
                        batch_size=24,
                    )
                    scorecard["base_model"] = args.base_model
                    scorecard_path.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
            state["artifacts"]["scorecard_4arm"] = str(scorecard_path)
            _mark("eval_4arm_and_refusal", "done", scorecard=str(scorecard_path))

        state["status"] = "completed"
        state["completed_at"] = _now()
        _save_state(state_path, state)
        _log("ALL 7 PHASES COMPLETED SUCCESSFULLY.", log_path)
        return state
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = str(exc)
        _save_state(state_path, state)
        _log(f"PIPELINE FAILED: {exc}", log_path)
        raise


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run full 7-phase Looped Qwen4-35B-A3B-Uncensored pipeline on 1x H200")
    ap.add_argument("--repo-dir", default="/workspace/looped-qwen4-35b")
    ap.add_argument("--work-dir", default="/workspace/run_out")
    ap.add_argument("--base-model", default="OpenUncensored/Qwen4-35B-A3B-Uncensored")
    ap.add_argument("--sft-steps", type=int, default=240)
    ap.add_argument("--freeze-lora-steps", type=int, default=60)
    ap.add_argument("--control-steps", type=int, default=180)
    ap.add_argument("--rlvr-steps", type=int, default=80)
    ap.add_argument("--pack-len", type=int, default=8192)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--skip-rlvr", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    run_pipeline(parse_args(argv))


if __name__ == "__main__":
    main()
