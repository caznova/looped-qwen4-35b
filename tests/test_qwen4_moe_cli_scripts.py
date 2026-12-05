"""CLI / preset / exporter tests for the ``qwen4_moe`` (Qwen4-35B-A3B) port (macOS-safe, no vLLM, no GPUs)."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import types
from pathlib import Path

import pytest
import safetensors.torch as st_torch
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from looped_presets import PRESET_QWEN4_35B, PRESET_QWEN4_EXP, QWEN4_35B_MLX_MODEL  # noqa: E402


def _load(name: str):
    return importlib.import_module(name)


# --------------------------------------------------------------------------------------------- vLLM plugin
def test_vllm_plugin_imports_and_registers_moe_aliases(monkeypatch):
    pkg = _load("vllm_looped_qwen4_exp")
    assert callable(pkg.register) and callable(pkg.register_vllm_looped_qwen4_exp)

    registered = {}

    class FakeRegistry:
        @staticmethod
        def register_model(name, ref):
            registered[name] = ref

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.ModelRegistry = FakeRegistry
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setattr(pkg, "_looped_class_ref", lambda arch: f"vllm_looped_qwen4_exp.modeling_looped_qwen4_exp:{arch}")
    monkeypatch.setenv("VLLM_LOOPED_CKPT", "/tmp/fake.safetensors")
    monkeypatch.setenv("VLLM_LOOPED_OVERRIDE_DEFAULT_ARCH", "1")
    monkeypatch.delenv("VLLM_LOOPED_OVERRIDE_ARCH", raising=False)
    monkeypatch.setenv("VLLM_CACHE_ROOT", "/tmp/vllm_cache_test")

    pkg.register()
    for arch in (
        "LoopedQwen4MoeForCausalLM",
        "LoopedQwen4MoeForConditionalGeneration",
        "LoopedQwen4ExpForCausalLM",
        "Qwen4MoeForCausalLM",
        "Qwen4MoeForConditionalGeneration",
    ):
        assert arch in registered, arch
    assert registered["Qwen4MoeForCausalLM"].endswith(":LoopedQwen4MoeForCausalLM")
    assert registered["Qwen4MoeForConditionalGeneration"].endswith(":LoopedQwen4MoeForConditionalGeneration")


# --------------------------------------------------------------------------------------------- arg parsing
@pytest.mark.parametrize(
    "preset,core_start", [(PRESET_QWEN4_35B, 12), (PRESET_QWEN4_EXP, 16)]
)
def test_produce_fp8_anchors_args(preset, core_start):
    m = _load("produce_fp8_anchors")
    a = m.parse_args(["--model-path", "m", "--rows-jsonl", "r", "--anchor-store", "a", "--preset", preset])
    assert a.core_start == core_start


@pytest.mark.parametrize(
    "preset,cs,ce,mixers,coda,drm",
    [
        (PRESET_QWEN4_35B, 12, 28, "15,19,23,27", 4, True),
        (PRESET_QWEN4_EXP, 16, 32, "19,23,27,31", 8, False),
    ],
)
def test_train_fp8_sft_args(preset, cs, ce, mixers, coda, drm):
    m = _load("train_fp8_sft")
    a = m.parse_args(["--model-path", "m", "--anchor-store", "a", "--out-dir", "o", "--preset", preset])
    assert (a.core_start, a.core_end, a.mixer_layers, a.coda_lora_layers, a.delta_rms_match) == (cs, ce, mixers, coda, drm)


@pytest.mark.parametrize("preset,split", [(PRESET_QWEN4_35B, 20), (PRESET_QWEN4_EXP, 24)])
def test_train_fp8_rlvr_args(preset, split):
    m = _load("train_fp8_rlvr")
    base = ["--model-path", "m", "--init-ckpt", "c", "--prompts-jsonl", "p", "--out-dir", "o"]
    a = m.parse_args(base + ["--preset", preset])
    assert a.preset == preset and a.split_layer == split
    assert a.core_start is None and a.mixer_layers is None  # derived from ckpt metadata / preset later
    a2 = m.parse_args(
        base + ["--preset", preset, "--split-layer", "7", "--core-start", "3", "--core-end", "9",
                "--mixer-layers", "5,8", "--coda-lora-layers", "2"]
    )
    assert (a2.split_layer, a2.core_start, a2.core_end, a2.mixer_layers, a2.coda_lora_layers) == (7, 3, 9, "5,8", 2)
    # preset auto-detected from model path
    a3 = m.parse_args(["--model-path", "OpenUncensored/Qwen4-35B-A3B-Uncensored"] + base[2:])
    assert a3.preset == PRESET_QWEN4_35B and a3.split_layer == 20


def test_train_fp8_rlvr_build_loop_config_from_ckpt(tmp_path):
    m = _load("train_fp8_rlvr")
    ckpt = _write_synthetic_ckpt(tmp_path / "init.safetensors")
    args = m.parse_args(
        ["--model-path", "m", "--init-ckpt", str(ckpt), "--prompts-jsonl", "p", "--out-dir", "o", "--preset", PRESET_QWEN4_35B]
    )
    pipe = types.SimpleNamespace(config=types.SimpleNamespace(hidden_size=64, hc_count=4))
    cfg = m.build_loop_config(args, pipe)
    assert (cfg.hidden_size, cfg.hc_count, cfg.core_start, cfg.core_end) == (64, 4, 4, 8)
    assert tuple(cfg.mixer_layers) == (5, 7) and cfg.coda_lora_layers == 2
    assert cfg.num_passes == 3


@pytest.mark.parametrize("modname", ["serve_mlx", "run_mlx"])
def test_mlx_cli_preset_resolution(modname):
    m = _load(modname)
    # 35B, nothing else: default MLX model + stock T=1
    _, a, preset, stock = m.parse_cli(["--preset", PRESET_QWEN4_35B])
    assert preset.name == PRESET_QWEN4_35B and stock is True
    assert a.model == QWEN4_35B_MLX_MODEL and a.checkpoint == "none"
    # explicit 'auto' model + --checkpoint none
    _, a, _, stock = m.parse_cli(["--preset", PRESET_QWEN4_35B, "--model", "auto", "--checkpoint", "none"])
    assert stock and a.model == QWEN4_35B_MLX_MODEL
    # explicit checkpoint -> loop adapter, never stock; T passes through
    _, a, _, stock = m.parse_cli(["--preset", PRESET_QWEN4_35B, "--checkpoint", "/tmp/fake.safetensors", "--passes", "3"])
    assert stock is False and a.checkpoint == "/tmp/fake.safetensors" and a.passes == 3
    assert a.model == QWEN4_35B_MLX_MODEL
    # explicit --model wins
    _, a, _, _ = m.parse_cli(["--preset", PRESET_QWEN4_35B, "--model", "/some/dir"])
    assert a.model == "/some/dir"
    # legacy: default preset, Flash-Next adapter download path (checkpoint stays None), model stays auto
    _, a, preset, stock = m.parse_cli([])
    assert preset.name == PRESET_QWEN4_EXP and stock is False and a.checkpoint is None and a.model == "auto"
    _, a, preset, stock = m.parse_cli(["--preset", "qwen4-exp", "--checkpoint", "/tmp/fake.safetensors"])
    assert preset.name == PRESET_QWEN4_EXP and stock is False and a.checkpoint == "/tmp/fake.safetensors"
    _, a, preset, stock = m.parse_cli(["--preset", "qwen4-exp", "--checkpoint", "none"])
    assert stock is True


# --------------------------------------------------------------------------------------------- exporter
D, HC, R = 64, 4, 8
CORE = range(4, 8)
CODA = (8, 9)
MIXERS = (5, 7)
SLOTS = 7


def _write_synthetic_ckpt(path: Path, *, drm: bool = True) -> Path:
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g) * 0.1  # noqa: E731
    S = HC * D
    t = {
        "workspace_entry.norm_s.weight": r(HC, D),
        "workspace_entry.norm_a.weight": r(HC, D),
        "workspace_entry.entry_a": r(R, 2 * S),
        "workspace_entry.entry_b": r(S, R),
        "workspace_entry.g_state_base": r(HC, D),
        "workspace_entry.g_mix_base": r(HC, D),
        "workspace_entry.g_state_pass": r(SLOTS, HC, D),
        "workspace_entry.g_state_rem": r(SLOTS, HC, D),
        "workspace_entry.g_mix_pass": r(SLOTS, HC, D),
        "workspace_entry.g_mix_rem": r(SLOTS, HC, D),
    }
    for lid in MIXERS:
        p = f"cross_pass_mixers.{lid}"
        t[f"{p}.norm.weight"] = r(HC, D)
        t[f"{p}.mix_a"] = r(R, S)
        t[f"{p}.mix_b"] = r(S, R)
        t[f"{p}.gamma"] = r(HC, D)
        t[f"{p}.delta_kappa"] = r(HC, D)
        for n in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
            t[f"{p}.{n}"] = r(SLOTS, HC, D)
    for lid in list(CORE) + list(CODA):
        p = f"layers.{lid}.self_attn.q_proj"
        t[f"{p}.lora_a"] = r(R, D)
        t[f"{p}.lora_b"] = r(D, R)
        if lid in CORE:
            t[f"{p}.pass_delta"] = r(SLOTS, R)
            t[f"{p}.rem_delta"] = r(SLOTS, R)
    path.parent.mkdir(parents=True, exist_ok=True)
    st_torch.save_file(t, str(path))
    meta = {
        "format": "looped-qwen4-moe-v1",
        "loop_config": {
            "hidden_size": D, "hc_count": HC, "core_start": 4, "core_end": 8, "mixer_layers": list(MIXERS),
            "coda_lora_layers": 2, "delta_rms_match": drm, "num_passes": 3, "max_passes": SLOTS + 1,
            "max_trained_passes": 4, "lora_alpha": 16.0, "loop_cd_omega": 0.15, "loop_cd_ref": "first",
            "loop_cd_rms_mode": "per_stream",
        },
    }
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return path


@pytest.mark.parametrize("drm", [True, False])
def test_export_mlx_serve_loop_synthetic_qwen4_moe(tmp_path, drm):
    exp = _load("export_mlx_serve_loop")
    ckpt = _write_synthetic_ckpt(tmp_path / "in" / "ckpt.safetensors", drm=drm)
    out = tmp_path / "out"
    exp.main(["--ckpt", str(ckpt), "--out-dir", str(out), "--num-passes", "3"])

    st_path, js_path = out / "loop_adapter_mlx.safetensors", out / "loop_adapter_mlx.json"
    assert st_path.is_file() and js_path.is_file()
    meta = json.loads(js_path.read_text())
    assert meta["hidden_size"] == D and meta["hc_count"] == HC
    assert meta["core_start"] == 4 and meta["core_end"] == 8
    assert tuple(meta["mixer_layers"]) == MIXERS and meta["coda_lora_layers"] == 2
    assert meta["delta_rms_match"] is drm and meta["num_passes"] == 3
    for k in ("loop_cd_omega", "loop_cd_ref", "loop_cd_rms_mode", "s_hat_mode", "mixer_source"):
        assert k in meta, k
    assert meta["loop_cd_omega"] == pytest.approx(0.15) and meta["loop_cd_ref"] == "first"
    assert meta["sha256"] == hashlib.sha256(st_path.read_bytes()).hexdigest()

    w = st_torch.load_file(str(st_path))
    raw = st_torch.load_file(str(ckpt))
    we, mx_ = "workspace_entry", "cross_pass_mixers.5"
    # pass 1 of T=3 -> p_eff=0, rem_eff=1 ; pass 2 -> p_eff=1, rem_eff=0
    for p, (pe, re_) in {1: (0, 1), 2: (1, 0)}.items():
        gm = raw[f"{we}.g_mix_base"] + raw[f"{we}.g_mix_pass"][pe] + raw[f"{we}.g_mix_rem"][re_]
        gs = raw[f"{we}.g_state_base"] + raw[f"{we}.g_state_pass"][pe] + raw[f"{we}.g_state_rem"][re_]
        torch.testing.assert_close(w[f"pass.{p}.{we}.gs_tanh"], torch.tanh(gs))
        torch.testing.assert_close(w[f"pass.{p}.{we}.gm"], gm)
        g = raw[f"{mx_}.gamma"] + raw[f"{mx_}.gamma_pass"][pe] + raw[f"{mx_}.gamma_rem"][re_]
        dk = raw[f"{mx_}.delta_kappa"] + raw[f"{mx_}.dkappa_pass"][pe] + raw[f"{mx_}.dkappa_rem"][re_]
        torch.testing.assert_close(w[f"pass.{p}.mixer.5.gamma"], g)
        torch.testing.assert_close(w[f"pass.{p}.mixer.5.one_plus_dkappa"], 1.0 + dk)
        if drm:
            torch.testing.assert_close(w[f"pass.{p}.{we}.gm_tanh"], torch.tanh(gm))
            torch.testing.assert_close(w[f"pass.{p}.mixer.5.gamma_tanh"], torch.tanh(g))
            torch.testing.assert_close(w[f"pass.{p}.mixer.5.one_plus_dkappa_tanh"], 1.0 + torch.tanh(dk))
        else:
            assert f"pass.{p}.{we}.gm_tanh" not in w
            assert f"pass.{p}.mixer.5.gamma_tanh" not in w
            assert f"pass.{p}.mixer.5.one_plus_dkappa_tanh" not in w
    assert "pass.1.layers.4.self_attn.q_proj.a_t" in w
    assert "coda.layers.8.self_attn.q_proj.b_eff_t" in w

    if drm:
        out_sushi = tmp_path / "out_sushi"
        exp.main(["--ckpt", str(ckpt), "--out-dir", str(out_sushi), "--num-passes", "3", "--sushi-compat"])
        meta_s = json.loads((out_sushi / "loop_adapter_mlx.json").read_text())
        assert meta_s["sushi_compat"] is True
        ws = st_torch.load_file(str(out_sushi / "loop_adapter_mlx.safetensors"))
        for p, (pe, re_) in {1: (0, 1), 2: (1, 0)}.items():
            gm = raw[f"{we}.g_mix_base"] + raw[f"{we}.g_mix_pass"][pe] + raw[f"{we}.g_mix_rem"][re_]
            g = raw[f"{mx_}.gamma"] + raw[f"{mx_}.gamma_pass"][pe] + raw[f"{mx_}.gamma_rem"][re_]
            dk = raw[f"{mx_}.delta_kappa"] + raw[f"{mx_}.dkappa_pass"][pe] + raw[f"{mx_}.dkappa_rem"][re_]
            torch.testing.assert_close(ws[f"pass.{p}.{we}.gm"], torch.tanh(gm))
            torch.testing.assert_close(ws[f"pass.{p}.mixer.5.gamma"], torch.tanh(g))
            torch.testing.assert_close(ws[f"pass.{p}.mixer.5.one_plus_dkappa"], 1.0 + torch.tanh(dk))
            assert f"pass.{p}.{we}.gm_tanh" not in ws
            assert f"pass.{p}.mixer.5.gamma_tanh" not in ws
            assert f"pass.{p}.mixer.5.one_plus_dkappa_tanh" not in ws
