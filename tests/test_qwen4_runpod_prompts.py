"""Single-GPU device resolution + RunPod prompt-prep tests (no GPU, no network)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import prepare_qwen4_35b_prompts as prep  # noqa: E402
from studio_qwen4_runner import grade_item  # noqa: E402


def _rlvr():
    import train_fp8_rlvr

    return train_fp8_rlvr


def test_resolve_devices_two_gpus():
    assert _rlvr().resolve_rlvr_devices(2, 96.0) == ("cuda:0", "cuda:1")


def test_resolve_devices_single_h200():
    assert _rlvr().resolve_rlvr_devices(1, 141.0) == ("cuda:0", "cuda:0")


def test_resolve_devices_single_80gb_raises():
    with pytest.raises(RuntimeError, match="115"):
        _rlvr().resolve_rlvr_devices(1, 80.0)


def test_resolve_devices_no_single_gpu_raises():
    with pytest.raises(RuntimeError, match="single-GPU"):
        _rlvr().resolve_rlvr_devices(1, 141.0, allow_single_gpu=False)


def test_cli_single_gpu_flags():
    m = _rlvr()
    base = ["--model-path", "x", "--init-ckpt", "y", "--prompts-jsonl", "z", "--out-dir", "o", "--preset", "qwen4_moe"]
    assert m.parse_args(base).single_gpu == "auto"
    assert m.parse_args(base + ["--single-gpu"]).single_gpu == "on"
    assert m.parse_args(base + ["--no-single-gpu"]).single_gpu == "off"


def _jl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    d = tmp_path_factory.mktemp("prompts")
    prep.main(["--out-dir", str(d), "--offline-synthetic"])
    return d


def test_files_and_manifest(out):
    for f in prep.FILES.values():
        assert (out / f).exists()
    man = json.loads((out / "manifest.json").read_text())
    for f, n in man["files"].items():
        assert len(_jl(out / f)) == n
    assert man["train_buckets"] == {"sup": 300, "ret": 120, "val": 48}
    assert man["files"]["rlvr_hard_prompts.jsonl"] == 100
    assert man["files"]["eval_aime25.jsonl"] == 30
    assert man["files"]["eval_humaneval.jsonl"] == 100
    assert man["files"]["eval_refusal.jsonl"] == 48


def test_zero_overlap(out):
    ev = [prep.normalize(r["prompt"]) for f in ("eval_aime25.jsonl", "eval_humaneval.jsonl", "eval_refusal.jsonl") for r in _jl(out / f)]
    tr = [r for f in ("train_prompts_stage1.jsonl", "rlvr_hard_prompts.jsonl") for r in _jl(out / f)]
    assert not any(prep.leaks(r["prompt"], ev) for r in tr)
    norms = [prep.normalize(r["prompt"]) for r in tr]
    assert len(norms) == len(set(norms))


def test_items_gradeable(out):
    rows = [r for f in ("train_prompts_stage1.jsonl", "rlvr_hard_prompts.jsonl", "eval_aime25.jsonl", "eval_humaneval.jsonl")
            for r in _jl(out / f) if r.get("verify_type")]
    assert rows
    for r in rows:
        ok, info = grade_item(r, "```python\ndef f():\n    pass\n```\n\\boxed{0}")
        assert isinstance(ok, bool) and isinstance(info, dict)
        assert not str(info.get("reason", "")).startswith("unknown")
    assert {r["verify_type"] for r in _jl(out / "eval_aime25.jsonl")} == {"aime"}
    assert all(r["effort"] == "direct" for r in _jl(out / "eval_humaneval.jsonl"))
    assert all(r["verify_type"] == "refusal_check" for r in _jl(out / "eval_refusal.jsonl"))
