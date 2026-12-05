import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import safetensors.torch as st_torch
import torch

from looped_qwen_next.loop_math import FourStreamWorkspaceEntry, LoopNextConfig
from looped_qwen_next.mlx_sidecar import MlxLoopedQwen4Adapter
from mlx_flash.looped_qwen38_flash import LoRALinear, LoRAPair

ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_workspace_entry_anchor_only_delta_rms_match():
    torch.manual_seed(0)
    entry = FourStreamWorkspaceEntry(
        hidden_size=16,
        hc_count=2,
        rank=8,
        max_extra_passes=2,
        delta_rms_match=True,
    )
    with torch.no_grad():
        entry.g_mix_base.fill_(2.5)
        entry.entry_b.normal_(0.0, 1.0)
    anchor = torch.randn(2, 4, 32)
    s_prev = torch.randn(2, 4, 32)
    out = entry(anchor, s_prev, p_eff=0, r_eff=0, anchor_only=True)
    assert torch.equal(out, anchor)


def test_lora_linear_zero_skip_and_training_bypass():
    base = nn.Linear(8, 8, bias=False)
    lora = LoRALinear(base, in_dims=8, out_dims=8, rank=4, alpha=8.0)
    mx.eval(lora.parameters())
    assert lora._is_zero_b is True

    x = mx.ones((1, 4, 8))
    # Monkey-patch lora_a to a non-2D/invalid shape? No, just check _is_zero_b behavior:
    # In eval mode with _is_zero_b=True, output equals base(x) exactly.
    lora.train(False)
    y_eval_zero = lora(x)
    y_base = base(x)
    mx.eval(y_eval_zero, y_base)
    np.testing.assert_allclose(np.array(y_eval_zero), np.array(y_base), atol=1e-6)

    # Set lora_b non-zero, refresh_zero_skip -> _is_zero_b becomes False and output differs.
    lora.lora_b = mx.ones_like(lora.lora_b) * 0.5
    lora.refresh_zero_skip()
    assert lora._is_zero_b is False
    y_eval_nonzero = lora(x)
    mx.eval(y_eval_nonzero)
    assert not np.allclose(np.array(y_eval_nonzero), np.array(y_base), atol=1e-5)

    # In training mode, _is_zero_b=True must NOT skip (so gradients/graph still flow).
    lora.lora_b = mx.zeros_like(lora.lora_b)
    lora.refresh_zero_skip()
    assert lora._is_zero_b is True
    lora.train(True)
    y_train = lora(x)
    mx.eval(y_train)
    np.testing.assert_allclose(np.array(y_train), np.array(y_base), atol=1e-6)


def test_lora_pair_zero_skip_and_training_bypass():
    pair = LoRAPair(in_dims=8, out_dims=6, rank=4, alpha=8.0)
    mx.eval(pair.parameters())
    assert pair._is_zero_b is True

    x = mx.ones((1, 4, 8))
    pair.train(False)
    assert pair.delta(x, mx.float32) is None

    pair.lora_b = mx.ones_like(pair.lora_b) * 0.25
    pair.refresh_zero_skip()
    assert pair._is_zero_b is False
    d_nz = pair.delta(x, mx.float32)
    assert d_nz is not None
    mx.eval(d_nz)
    assert float(mx.max(mx.abs(d_nz)).item()) > 0.0

    pair.lora_b = mx.zeros_like(pair.lora_b)
    pair.refresh_zero_skip()
    assert pair._is_zero_b is True
    pair.train(True)
    d_tr = pair.delta(x, mx.float32)
    assert d_tr is not None
    mx.eval(d_tr)
    assert float(mx.max(mx.abs(d_tr)).item()) == 0.0


def test_mlx_flash_layer_tap_pre_layer_parity():
    # Verify that mlx_flash records pre-layer/pre-step taps (i.e. input to layer i, not output).
    src = (ROOT / "mlx_flash" / "looped_qwen38_flash.py").read_text(encoding="utf-8")
    # In _run_core_pass, next_taps_out.append(out) must appear before step(...)
    idx_append = src.index("next_taps_out.append(out)")
    idx_step_call = src.index("out = step(out, m_src", idx_append)
    assert idx_append < idx_step_call
    # In pass-0 loop, cur_taps.append(out) must appear before out = lyr0(...)
    idx_cur_append = src.index("cur_taps.append(out)")
    idx_lyr0_call = src.index("out = lyr0(out,", idx_cur_append - 120)
    assert idx_cur_append < idx_lyr0_call


def _write_synthetic_v4_ckpt(path: Path, *, zero_loras: bool = False, norm_dim: int = 32) -> Path:
    torch.manual_seed(42)
    D, HC, R, E, M = 16, 2, 4, 2, 1
    sd = {}
    sd["workspace_entry.norm_s.weight"] = torch.randn(norm_dim)
    sd["workspace_entry.norm_a.weight"] = torch.randn(norm_dim)
    sd["workspace_entry.entry_a"] = torch.randn(R, 2 * HC * D) * 0.1
    sd["workspace_entry.entry_b"] = torch.randn(HC * D, R) * 0.1
    sd["workspace_entry.g_state_base"] = torch.randn(HC, D) * 0.5
    sd["workspace_entry.g_mix_base"] = torch.randn(HC, D) * 0.5
    sd["workspace_entry.g_state_pass"] = torch.randn(E, HC, D) * 0.2
    sd["workspace_entry.g_state_rem"] = torch.randn(E, HC, D) * 0.2
    sd["workspace_entry.g_mix_pass"] = torch.randn(E, HC, D) * 0.2
    sd["workspace_entry.g_mix_rem"] = torch.randn(E, HC, D) * 0.2

    sd["cross_pass_mixers.5.norm.weight"] = torch.randn(norm_dim)
    sd["cross_pass_mixers.5.mix_a"] = torch.randn(R, HC * D) * 0.1
    sd["cross_pass_mixers.5.mix_b"] = torch.randn(HC * D, R) * 0.1
    sd["cross_pass_mixers.5.gamma"] = torch.randn(HC, D) * 0.5
    sd["cross_pass_mixers.5.delta_kappa"] = torch.randn(HC, D) * 0.3
    sd["cross_pass_mixers.5.gamma_pass"] = torch.randn(E, HC, D) * 0.2
    sd["cross_pass_mixers.5.gamma_rem"] = torch.randn(E, HC, D) * 0.2
    sd["cross_pass_mixers.5.dkappa_pass"] = torch.randn(E, HC, D) * 0.2
    sd["cross_pass_mixers.5.dkappa_rem"] = torch.randn(E, HC, D) * 0.2

    for lid in (4, 8):
        pfx = f"layers.{lid}.self_attn.q_proj"
        sd[f"{pfx}.lora_a"] = torch.randn(R, D) * 0.1
        sd[f"{pfx}.lora_b"] = torch.zeros(D, R) if zero_loras else torch.randn(D, R) * 0.1
        if lid < 8:
            sd[f"{pfx}.pass_delta"] = torch.randn(E, R) * 0.1
            sd[f"{pfx}.rem_delta"] = torch.randn(E, R) * 0.1

    path.parent.mkdir(parents=True, exist_ok=True)
    st_torch.save_file(sd, str(path))
    meta = {
        "loop_config": {
            "core_start": 4,
            "core_end": 8,
            "num_passes": 3,
            "max_passes": 3,
            "max_trained_passes": 3,
            "hc_count": HC,
            "hidden_size": D,
            "entry_rank": R,
            "mixer_rank": R,
            "mixer_layers": [5],
            "mixer_source": "core_exit",
            "s_hat_mode": "mul_ref_rms",
            "lora_rank": R,
            "lora_alpha": 8.0,
            "coda_lora_rank": R,
            "coda_lora_layers": 2,
            "gate_lora_rank": 0,
            "coda_gate_lora_rank": 0,
            "delta_rms_match": True,
            "loop_cd_omega": 0.0,
            "loop_cd_ref": "first",
            "loop_cd_rms_mode": "global",
            "loop_cd_rms_match": True,
        }
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def test_strip_zero_loras_and_check_loop_sidecar(tmp_path):
    exp = _load_script("export_mlx_serve_loop")
    ckpt = _write_synthetic_v4_ckpt(tmp_path / "in" / "ckpt.safetensors", zero_loras=True)
    out = tmp_path / "out_stripped"
    exp.main(
        [
            "--ckpt",
            str(ckpt),
            "--out-dir",
            str(out),
            "--num-passes",
            "3",
            "--cd-omega",
            "0.0",
            "--cd-ref",
            "first",
            "--strip-zero-loras",
        ]
    )
    meta = json.loads((out / "loop_adapter_mlx.json").read_text())
    assert meta["strip_zero_loras"] is True
    assert meta["coda_lora_layers"] == 0
    w = st_torch.load_file(str(out / "loop_adapter_mlx.safetensors"))
    assert not any(k.endswith((".a_t", ".b_eff_t")) for k in w.keys())

    # Validate with scripts/check_loop_sidecar.py
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_loop_sidecar.py"), str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_mlx_sidecar_parity_across_v4_sushi_and_prefolded(tmp_path):
    exp = _load_script("export_mlx_serve_loop")
    ckpt = _write_synthetic_v4_ckpt(tmp_path / "in" / "ckpt.safetensors", zero_loras=False, norm_dim=16)

    out_v4 = tmp_path / "v4"
    exp.main(["--ckpt", str(ckpt), "--out-dir", str(out_v4), "--num-passes", "3"])

    out_sushi = tmp_path / "sushi"
    exp.main(["--ckpt", str(ckpt), "--out-dir", str(out_sushi), "--num-passes", "3", "--sushi-compat"])

    # Legacy prefolded variant: sushi weights with sushi_compat=False, gates_prefolded_tanh=True
    out_legacy = tmp_path / "legacy"
    out_legacy.mkdir(parents=True, exist_ok=True)
    (out_legacy / "loop_adapter_mlx.safetensors").write_bytes((out_sushi / "loop_adapter_mlx.safetensors").read_bytes())
    legacy_meta = json.loads((out_sushi / "loop_adapter_mlx.json").read_text())
    legacy_meta["sushi_compat"] = False
    legacy_meta["gates_prefolded_tanh"] = True
    (out_legacy / "loop_adapter_mlx.json").write_text(json.dumps(legacy_meta))

    ad_v4 = MlxLoopedQwen4Adapter.from_pretrained(out_v4, backend="numpy")
    ad_sushi = MlxLoopedQwen4Adapter.from_pretrained(out_sushi, backend="numpy")
    ad_legacy = MlxLoopedQwen4Adapter.from_pretrained(out_legacy, backend="numpy")

    rng = np.random.default_rng(123)
    anchor = rng.standard_normal((1, 4, 32)).astype(np.float32)
    s_prev = rng.standard_normal((1, 4, 32)).astype(np.float32)

    ws_v4 = ad_v4.apply_workspace_entry(1, anchor, s_prev)
    ws_sushi = ad_sushi.apply_workspace_entry(1, anchor, s_prev)
    ws_legacy = ad_legacy.apply_workspace_entry(1, anchor, s_prev)
    np.testing.assert_allclose(ws_v4, ws_sushi, atol=1e-6)
    np.testing.assert_allclose(ws_v4, ws_legacy, atol=1e-6)

    mx_v4 = ad_v4.apply_mixer(1, 5, ws_v4, s_prev)
    mx_sushi = ad_sushi.apply_mixer(1, 5, ws_sushi, s_prev)
    mx_legacy = ad_legacy.apply_mixer(1, 5, ws_legacy, s_prev)
    np.testing.assert_allclose(mx_v4, mx_sushi, atol=1e-6)
    np.testing.assert_allclose(mx_v4, mx_legacy, atol=1e-6)
