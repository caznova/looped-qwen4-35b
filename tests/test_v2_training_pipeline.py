"""v2 training-pipeline regression tests: preset `mixer_source`, SFT `--mixer-source` / delayed-LR guard,
RLVR GSPO z-score fix, and the concise-thinking dataset curriculum (`elide_think_clauses` / `--stop-only`).

macOS-safe: no GPU, no vLLM, no model downloads.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# --------------------------------------------------------------------------------------------- presets
def test_qwen4_35b_preset_mixer_source_and_speed_safe_lora():
    looped_presets = importlib.import_module("looped_presets")
    p35 = looped_presets.get_preset("qwen4-35b-a3b")
    assert p35.mixer_source == "core_exit"  # faster: zero tap memory, Hibana / sushi compatible
    # NEVER add runtime LoRA latency: Coda LoRA stays on 4 layers and gate LoRA rank stays 8.
    assert p35.coda_lora_layers == 4
    assert p35.gate_lora_rank == 8

def test_qwen4_exp_preset_keeps_legacy_layer_tap():
    looped_presets = importlib.import_module("looped_presets")
    pexp = looped_presets.get_preset("qwen4-exp")
    assert pexp.mixer_source == "layer_tap"  # legacy Flash-Next BC
    assert looped_presets.LoopedPreset.__dataclass_fields__["mixer_source"].default == "layer_tap"

def test_preset_summary_json_includes_mixer_source():
    looped_presets = importlib.import_module("looped_presets")
    d = json.loads(looped_presets.preset_summary_json(looped_presets.get_preset("qwen4-35b-a3b")))
    assert d["mixer_source"] == "core_exit"

# --------------------------------------------------------------------------------------------- train_fp8_sft
def test_sft_mixer_source_resolved_from_preset_and_cli_override():
    m = importlib.import_module("train_fp8_sft")
    base = ["--model-path", "m", "--anchor-store", "a", "--out-dir", "o"]
    a35 = m.parse_args(base + ["--preset", "qwen4-35b-a3b"])
    assert a35.mixer_source == "core_exit"
    aexp = m.parse_args(base + ["--preset", "qwen4-exp"])
    assert aexp.mixer_source == "layer_tap"
    # explicit CLI value always wins over the preset
    aovr = m.parse_args(base + ["--preset", "qwen4-35b-a3b", "--mixer-source", "layer_tap"])
    assert aovr.mixer_source == "layer_tap"
    with pytest.raises(SystemExit):
        m.parse_args(base + ["--preset", "qwen4-35b-a3b", "--mixer-source", "bogus"])

def test_cosine_lr_mult_never_negative_for_delayed_phase_b():
    m = importlib.import_module("train_fp8_sft")
    assert m.cosine_lr_mult(-5, 100, 10) == 0.0
    assert m.cosine_lr_mult(-1, 100, 10) == 0.0
    assert m.cosine_lr_mult(0, 100, 10) > 0.0
    assert m.cosine_lr_mult(5, 100, 10) == pytest.approx(0.6)
    assert m.cosine_lr_mult(100, 100, 10) == pytest.approx(0.1)

# --------------------------------------------------------------------------------------------- train_fp8_rlvr
def test_rlvr_zscore_scales_by_unbonused_spread():
    """A depth-recovered trajectory must keep a strictly larger positive advantage than dividing by the
    bonused std (Issue #3: bonused-std z-scoring cancels the depth-recovery bonus within a group)."""
    m = importlib.import_module("train_fp8_rlvr")
    depth_bonus = 0.30
    base_r = [1.0, 0.0, 1.0, 0.0]  # genuine within-group spread (two T=3 passes solve it)
    raw_r = [base_r[0] + depth_bonus, base_r[1], base_r[2], base_r[3]]  # bonus lands on a passed rollout

    std_fixed, advs_fixed = m.zscore_group_advs(raw_r, base_r)
    assert std_fixed == pytest.approx(math.sqrt(0.25))  # std of the UN-bonused [1,0,1,0]

    # the buggy baseline this fix replaces: same bonused mean centering, but std over the bonused rewards
    mean_r = sum(raw_r) / len(raw_r)
    std_buggy = math.sqrt(sum((x - mean_r) ** 2 for x in raw_r) / len(raw_r))
    advs_buggy = [(x - mean_r) / (std_buggy + 1e-5) for x in raw_r]
    assert std_buggy > std_fixed  # the bonus inflates the std it used to be divided by

    # depth-recovered (bonused, passed) rollout: strictly larger positive advantage scaling after the fix
    assert advs_fixed[0] > advs_buggy[0] > 0.0
    # non-bonused rewards share the same centering, so their relative order is preserved
    assert advs_fixed[1] == pytest.approx(advs_buggy[1] * (std_buggy + 1e-5) / (std_fixed + 1e-5))

def test_rlvr_zero_variance_base_group_is_skipped():
    m = importlib.import_module("train_fp8_rlvr")
    base_r = [0.05, 0.05, 0.05, 0.05]
    raw_r = [0.35, 0.05, 0.05, 0.05]  # only signal would be the bonus itself: not a valid GSPO group
    std_r, _advs = m.zscore_group_advs(raw_r, base_r)
    assert std_r == 0.0
    # both RLVR update loops gate on this: a zero-variance un-bonused group is skipped entirely
    assert not (std_r >= 1e-6)

# --------------------------------------------------------------------------------------------- dataset curriculum
def _load_dataset_mod():
    spec = importlib.util.spec_from_file_location("dataset_tool_v2", ROOT / "scripts/build_qwen4_35b_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

class _FakeTokenizer:
    def convert_tokens_to_ids(self, token):
        return {"<think>": 248068, "</think>": 248069}[token]
    def apply_chat_template(self, messages, **kwargs):
        return "USER:" + messages[-1]["content"] + "\nASSISTANT:"
    def encode(self, text, **kwargs):
        return list(text.encode())
    def decode(self, ids, **kwargs):
        return bytes(ids).decode()

def test_elide_think_clauses_keeps_first_and_last_two_paragraphs():
    mod = _load_dataset_mod()
    paras = [f"para {i} " + "x" * 40 for i in range(10)]
    text = "\n\n".join(paras)
    out = mod.elide_think_clauses(text, random.Random(0), frac=1.0)
    out_paras = out.split("\n\n")
    assert out_paras[0] == paras[0]
    assert out_paras[-2:] == paras[-2:]
    assert len(out_paras) == 3 and len(out) < len(text)  # shortened long reasoning

def test_elide_think_clauses_short_text_untouched_and_partial_frac_drops_subset():
    mod = _load_dataset_mod()
    short = "a\n\nb\n\nc\n\nd"
    assert mod.elide_think_clauses(short, random.Random(0), frac=1.0) == short
    paras = [f"p{i}" for i in range(12)]
    text = "\n\n".join(paras)
    out = mod.elide_think_clauses(text, random.Random(42), frac=0.22)
    kept = out.split("\n\n")
    assert kept[0] == "p0" and kept[-2:] == ["p10", "p11"]
    assert 3 <= len(kept) < 12  # only a random ~22% subset of the middle paragraphs was dropped

def test_build_dataset_stop_only_and_elide_sup_thinking(tmp_path):
    mod = _load_dataset_mod()
    long_reasoning = "\n\n".join(f"step {i} reasoning paragraph" for i in range(12))
    rows = [
        {"id": "len", "prompt": "capped question", "answer": "ans", "bucket": "sup", "passed": True,
         "reasoning": long_reasoning, "finish_reason": "length"},
        {"id": "ok", "prompt": "good question", "answer": "ans", "bucket": "sup", "passed": True,
         "reasoning": long_reasoning},
        {"id": "ret", "prompt": "retention question", "answer": "ans", "bucket": "ret",
         "reasoning": long_reasoning},
    ]
    out = tmp_path / "rows.jsonl"
    summary = mod.build_dataset(
        [dict(r) for r in rows], _FakeTokenizer(), out, eval_prompts=[], stop_only=True, elide_think_prob=1.0, seed=42
    )
    result = [json.loads(x) for x in out.read_text().splitlines()]
    assert summary["stop_only_filtered_count"] == 1
    assert summary["bucket_counts"] == {"sup": 1, "ret": 1}
    assert len(result) == 2  # the finish_reason == "length" row was dropped

    by_prompt = {r["row_id"]: r for r in result}
    sup_ids = by_prompt[[r["row_id"] for r in result if r["bucket"] == "sup"][0]]["input_ids"]
    sup_text = bytes(sup_ids).decode()
    think = sup_text.split("<think>\n", 1)[1].split("\n</think>", 1)[0]
    assert think.split("\n\n")[0] == "step 0 reasoning paragraph"  # first paragraph kept
    assert think.split("\n\n")[-2:] == ["step 10 reasoning paragraph", "step 11 reasoning paragraph"]  # last 2 kept
    assert long_reasoning not in sup_text  # middle paragraphs were elided

    ret_text = bytes(by_prompt[[r["row_id"] for r in result if r["bucket"] == "ret"][0]]["input_ids"]).decode()
    assert long_reasoning in ret_text  # elision only touches 'sup' bucket rows

def test_build_dataset_baseline_defaults_keep_all_rows_and_full_thinking(tmp_path):
    mod = _load_dataset_mod()
    long_reasoning = "\n\n".join(f"step {i} reasoning paragraph" for i in range(12))
    rows = [
        {"id": "len", "prompt": "capped question", "answer": "ans", "bucket": "sup", "passed": True,
         "reasoning": long_reasoning, "finish_reason": "length"},
        {"id": "ok", "prompt": "good question", "answer": "ans", "bucket": "sup", "passed": True,
         "reasoning": long_reasoning},
    ]
    out = tmp_path / "rows.jsonl"
    summary = mod.build_dataset([dict(r) for r in rows], _FakeTokenizer(), out)
    result = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(result) == 2  # BC defaults: no stop-only filtering
    assert summary["stop_only_filtered_count"] == 0
    assert all(bytes(r["input_ids"]).decode().count("step") == 12 for r in result)  # full thinking kept

def test_build_dataset_elision_is_seed_deterministic(tmp_path):
    mod = _load_dataset_mod()
    long_reasoning = "\n\n".join(f"step {i} reasoning paragraph" for i in range(12))
    rows = [{"id": "ok", "prompt": "q", "answer": "ans", "bucket": "sup", "passed": True, "reasoning": long_reasoning}]
    outs = []
    for i in range(2):
        p = tmp_path / f"rows{i}.jsonl"
        mod.build_dataset([dict(r) for r in rows], _FakeTokenizer(), p, elide_think_prob=1.0, seed=42)
        outs.append(p.read_text())
    assert outs[0] == outs[1]

def test_try_load_qwen4_chat_encoder_fallback_and_present(tmp_path):
    mod = _load_dataset_mod()

    class Tok:
        def convert_tokens_to_ids(self, token):
            return {"<think>": 248068, "</think>": 248069}[token]
        def encode(self, text, **kwargs):
            return list(text.encode())
        def decode(self, ids, **kwargs):
            return bytes(ids).decode()

    # absent on disk -> None -> callers seamlessly fall back to the manual formatter
    assert mod.try_load_qwen4_chat_encoder(tmp_path, Tok()) is None
    assert mod.try_load_qwen4_chat_encoder(None, Tok()) is None

    # present on disk -> official encoder loaded (wrapped adapter supplies tokenize_segment)
    (tmp_path / "encoding_qwen4.py").write_text(
        "class Qwen4ChatEncoder:\n"
        "    def __init__(self, tok):\n"
        "        self.tok = tok\n"
        "    def render_tokens_and_labels(self, msgs, enable_thinking=True, reasoning_effort='xhigh'):\n"
        "        NL = chr(10)\n"
        "        prefix = 'USER:' + msgs[0]['content'] + NL + 'ASSISTANT:'\n"
        "        reas = msgs[1].get('reasoning_content') or ''\n"
        "        tail = (('<think>' + NL + reas + NL + '</think>' + NL + NL) if reas else '') + msgs[1]['content'] + '<|im_end|>'\n"
        "        ids = self.tok.tokenize_segment(prefix + tail, allow_special=True)\n"
        "        n_prompt = len(self.tok.tokenize_segment(prefix, allow_special=True))\n"
        "        return ids, [-100] * n_prompt + ids[n_prompt:]\n"
    )
    enc = mod.try_load_qwen4_chat_encoder(tmp_path, Tok())
    assert enc is not None

    # build_dataset wires the encoder in: tight formatting drives tokenization when the file is on disk
    rows = [{"id": "enc", "prompt": "q", "answer": "ans", "bucket": "sup", "passed": True, "reasoning": "why"}]
    out = tmp_path / "rows_enc.jsonl"
    mod.build_dataset([dict(r) for r in rows], Tok(), out, model_dir=tmp_path)
    r = json.loads(out.read_text().splitlines()[0])
    text = bytes(r["input_ids"]).decode()
    assert text.startswith("USER:q\nASSISTANT:<think>\nwhy\n</think>\n\nans<|im_end|>")
    assert r["prompt_len"] == len("USER:q\nASSISTANT:")

def test_dataset_cli_flags_exist():
    # Real CLI surface check: --help must document the new flags without raising.
    import subprocess
    helper = subprocess.run(
        [sys.executable, str(ROOT / "scripts/build_qwen4_35b_dataset.py"), "--help"],
        capture_output=True, text=True,
    )
    assert helper.returncode == 0
    for flag in ("--elide-think-prob", "--elide-think-frac", "--stop-only", "--seed"):
        assert flag in helper.stdout, flag
