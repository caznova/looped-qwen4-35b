"""Native ``qwen4_moe`` (``Qwen4-35B-A3B``) MLX-6bit support in ``mlx_flash``.

Builds a tiny synthetic checkpoint on disk that mimics the exact on-disk layout of
``Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit``:
  * ``model_type: qwen4_moe`` / ``text_config.model_type: qwen4_moe_text``
  * affine 6-bit ``group_size=64`` weights with 8-bit ``mlp.gate`` /
    ``mlp.shared_expert_gate`` per-module overrides in ``quantization``
  * PLE n-gram table stored as quantized shards
    ``language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.{i}.{weight,scales,biases}``
  * ``ple.conv1d.weight`` (renamed to ``ple.conv_weight`` by ``sanitize``)
  * native MTP drafter weights in ``mtp-drafter/``
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx.utils import tree_flatten  # noqa: E402

from mlx_flash.looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash  # noqa: E402
from mlx_flash.pack_resolver import (  # noqa: E402
    HF_TIERS_BY_BITS,
    QWEN4_35B_TIERS,
    default_qwen4_35b_repo,
    has_embedded_ple_shards,
    is_valid_mlx_qwen4_dir,
    is_valid_mlx_qwen_next_dir,
)
from mlx_flash.qwen4_exp_mlx import (  # noqa: E402
    Model,
    ModelArgs,
    NGramTable,
    Qwen4ExpMTP,
    TextArgs,
    _MmapSidecarTable,
    load_qwen4_exp_model,
    load_qwen4_model,
    resolve_ngram_sidecar,
)
from mlx_flash.speculative_flash import attach_mtp, resolve_mtp_files  # noqa: E402

N_LAYERS = 12
N_SHARDS = 4
PLE_PREFIX = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"


def _tiny_text_cfg(num_layers: int = N_LAYERS) -> dict:
    return {
        "model_type": "qwen4_moe_text",
        "hidden_size": 128,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "vocab_size": 256,
        "max_position_embeddings": 1024,
        "full_attention_interval": 4,
        "linear_num_value_heads": 2,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "linear_conv_kernel_dim": 4,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "hc_count": 4,
        "hc_lowrank": 64,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 64,
        "indexer_budget": 16,
        "indexer_compress_ratio": 4,
        "ple_layer_ids": [2],
        "ple_embed_dim": 512,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 4,  # ngram_heads = 8 -> head_dim = 512 // 8 = 64
        "ngram_vocab_size_base": 64,
        "make_ngram_vocab_size_divisible_by": 512,
        "split_ngram_parts": N_SHARDS,
        "eos_token_id": 2,
        "mtp_num_experts": 4,
        "mtp_num_experts_per_tok": 2,
    }


def _quant_cfg(num_layers: int) -> dict:
    q: Dict[str, object] = {"bits": 6, "group_size": 64, "mode": "affine"}
    for i in range(num_layers):
        for sub in ("mlp.gate", "mlp.shared_expert_gate"):
            q[f"language_model.model.layers.{i}.{sub}"] = {
                "bits": 8,
                "group_size": 64,
                "mode": "affine",
            }
    return q


def _tiny_cfg(num_layers: int = N_LAYERS, quantized: bool = True) -> dict:
    cfg = {"model_type": "qwen4_moe", "text_config": _tiny_text_cfg(num_layers)}
    if quantized:
        cfg["quantization"] = _quant_cfg(num_layers)
    return cfg


def _quant_predicate(path: str, mod) -> object:
    if isinstance(mod, NGramTable) or not hasattr(mod, "to_quantized"):
        return False
    w = getattr(mod, "weight", None)
    if w is None or w.ndim < 2 or int(w.shape[-1]) % 64:
        return False
    if path.endswith(("mlp.gate", "mlp.shared_expert_gate")):
        return {"bits": 8, "group_size": 64, "mode": "affine"}
    return {"bits": 6, "group_size": 64, "mode": "affine"}


def _build_checkpoint(root: Path) -> Tuple[Path, Model, Dict[str, mx.array]]:
    """Write a synthetic ``qwen4_moe`` MLX-6bit pack; return ``(dir, ref_model, ple_tensors)``."""
    mx.random.seed(0)
    pack = root / "Qwen4-35B-A3B-Uncensored-MLX-6bit"
    pack.mkdir(parents=True)
    cfg = _tiny_cfg()

    src = Model(ModelArgs.from_dict(copy.deepcopy(cfg)))
    ple = src.language_model.model.layers[1].ple
    ple.conv_weight = mx.random.normal(ple.conv_weight.shape) * 0.1
    src.set_dtype(mx.bfloat16)
    nn.quantize(src, class_predicate=_quant_predicate)
    mx.eval(src.parameters())

    table_mod = ple.ple_embedding.ngram_embedding
    total = int(mx.sum(ple.ple_embedding.ngram_heads_vocab_sizes).item())
    assert total < table_mod.rows  # ensures the padding path is exercised
    dense = (mx.random.normal((total, table_mod.head_dim)) * 0.5).astype(mx.bfloat16)
    qw, qs, qb = mx.quantize(dense, group_size=64, bits=6, mode="affine")
    mx.eval(qw, qs, qb)

    weights = {
        k: v
        for k, v in tree_flatten(src.parameters())
        if ".ngram_embedding." not in k
    }
    # Real MLX packs store the PLE conv as ``ple.conv1d.weight``
    conv = weights.pop("language_model.model.layers.1.ple.conv_weight")
    weights["language_model.model.layers.1.ple.conv1d.weight"] = conv
    for name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        weights[f"language_model.model.layers.1.ple.ple_embedding.{name}"] = getattr(
            ple.ple_embedding, name
        )
    bounds = np.linspace(0, total, N_SHARDS + 1).astype(int)
    for i in range(N_SHARDS):
        lo, hi = int(bounds[i]), int(bounds[i + 1])
        weights[f"{PLE_PREFIX}.shards.{i}.weight"] = qw[lo:hi]
        weights[f"{PLE_PREFIX}.shards.{i}.scales"] = qs[lo:hi]
        weights[f"{PLE_PREFIX}.shards.{i}.biases"] = qb[lo:hi]

    keys = sorted(weights)
    half = len(keys) // 2
    shard_names = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
    weight_map = {}
    for fn, ks in zip(shard_names, (keys[:half], keys[half:])):
        mx.save_safetensors(str(pack / fn), {k: weights[k] for k in ks})
        weight_map.update({k: fn for k in ks})
    (pack / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    (pack / "config.json").write_text(json.dumps(cfg))

    # Reference: same quantized trunk with the padded quantized table installed
    table_mod.to_quantized(group_size=64, bits=6, mode="affine")
    pad = table_mod.rows - total
    table_mod.weight = mx.concatenate([qw, mx.zeros((pad, qw.shape[1]), dtype=qw.dtype)])
    table_mod.scales = mx.concatenate([qs, mx.zeros((pad, qs.shape[1]), dtype=qs.dtype)])
    table_mod.biases = mx.concatenate([qb, mx.zeros((pad, qb.shape[1]), dtype=qb.dtype)])
    mx.eval(src.parameters())
    return pack, src, {"weight": qw, "scales": qs, "biases": qb}


@pytest.fixture(scope="module")
def moe_pack(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen4moe")
    return _build_checkpoint(root)


@pytest.fixture(scope="module")
def loaded_model(moe_pack):
    pack, _, _ = moe_pack
    return load_qwen4_exp_model(pack, load_tokenizer=False)


# ---------------------------------------------------------------------------
# (a) pack resolver
# ---------------------------------------------------------------------------
def test_pack_resolver_accepts_qwen4_moe_pack(moe_pack) -> None:
    pack, _, _ = moe_pack
    ok, bits, active_gb = is_valid_mlx_qwen_next_dir(pack)
    assert ok and bits == 6 and active_gb > 0
    assert is_valid_mlx_qwen4_dir(pack)[0]
    assert has_embedded_ple_shards(pack)


def test_pack_resolver_embedded_ple_needs_no_sidecar(moe_pack, tmp_path: Path) -> None:
    pack, _, _ = moe_pack
    clone = tmp_path / "Qwen4-35B-A3B-clone-MLX-6bit"
    clone.mkdir()
    for p in pack.iterdir():
        if p.is_file():
            (clone / p.name).symlink_to(p)
    cfg = json.loads((pack / "config.json").read_text())
    cfg["mlx_lm_extra_tensors"] = {"ngram_file": "ngram_table.bin"}
    (clone / "config.json").unlink()
    (clone / "config.json").write_text(json.dumps(cfg))
    # Embedded quantized PLE shards in the index -> no external ngram_table.bin required
    assert is_valid_mlx_qwen_next_dir(clone)[0]

    for mt in ("qwen4_moe_text", "qwen4_exp_text"):
        cfg2 = dict(cfg, model_type=mt)
        (clone / "config.json").write_text(json.dumps(cfg2))
        assert is_valid_mlx_qwen_next_dir(clone)[0]
    (clone / "config.json").write_text(json.dumps(dict(cfg, model_type="qwen3_next")))
    assert not is_valid_mlx_qwen_next_dir(clone)[0]


def test_qwen4_35b_tier_metadata() -> None:
    tier = QWEN4_35B_TIERS["6"]
    assert tier["repo"] == "Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit"
    assert tier["disk_gb"] == 46
    assert tier["active_ram_gb"] == 50
    assert tier["active_ram_gb_with_sidecar"] == 33
    assert default_qwen4_35b_repo() == "Chungulus/Qwen4-35B-A3B-Uncensored-MLX-6bit"
    # Existing Flash-Next tiers untouched
    assert set(HF_TIERS_BY_BITS) == {"3", "4", "6", "8"}
    assert "Chungulus" not in json.dumps(HF_TIERS_BY_BITS)


# ---------------------------------------------------------------------------
# (b) loading keeps quantized PLE packed
# ---------------------------------------------------------------------------
def test_args_accept_all_qwen4_model_types() -> None:
    for outer, inner in (
        ("qwen4_exp", "qwen4_exp_text"),
        ("qwen4_moe", "qwen4_moe_text"),
    ):
        a = ModelArgs.from_dict({"model_type": outer, "text_config": {"model_type": inner}})
        assert a.model_type == outer
        assert TextArgs.from_dict(a.text_config).model_type == inner
    flat = ModelArgs.from_dict({"model_type": "qwen4_moe_text", "hidden_size": 64})
    assert flat.model_type == "qwen4_moe"
    assert flat.text_config["model_type"] == "qwen4_moe_text"
    with pytest.raises(ValueError):
        ModelArgs.from_dict({"model_type": "llama", "text_config": {}})
    assert load_qwen4_model is load_qwen4_exp_model


def test_load_keeps_ngram_table_quantized(moe_pack, loaded_model) -> None:
    _, _, ple_ref = moe_pack
    model = loaded_model
    assert model.model_type == "qwen4_moe"
    assert model.language_model.args.model_type == "qwen4_moe_text"
    assert len(model.layers) == N_LAYERS

    table = model.language_model.model.layers[1].ple.ple_embedding.ngram_embedding
    assert isinstance(table, NGramTable)
    assert table.is_quantized
    assert table.weight.dtype == mx.uint32
    assert table.scales.dtype == mx.bfloat16 and table.biases.dtype == mx.bfloat16
    assert (table.bits, table.group_size, table.mode) == (6, 64, "affine")
    assert table.weight.shape == (table.rows, table.head_dim * 6 // 32)
    assert table.scales.shape == (table.rows, table.head_dim // 64)
    total = int(ple_ref["weight"].shape[0])
    # Shards concatenated in index order + zero-padded (dtype preserved)
    for name in ("weight", "scales", "biases"):
        got = getattr(table, name)
        assert mx.array_equal(got[:total], ple_ref[name]).item()
        assert float(mx.abs(got[total:].astype(mx.float32)).max().item()) == 0.0
    # No bf16 / f32 dense copy of the table anywhere in the parameter tree
    for k, v in tree_flatten(model.parameters()):
        if ".ngram_embedding." in k:
            assert k.rsplit(".", 1)[1] in ("weight", "scales", "biases")
            if k.endswith(".weight"):
                assert v.dtype == mx.uint32

    # Per-module bit overrides honoured (8-bit routers, 6-bit everything else)
    mlp = model.layers[0].mlp
    assert isinstance(mlp.gate, nn.QuantizedLinear) and mlp.gate.bits == 8
    assert isinstance(mlp.shared_expert_gate, nn.QuantizedLinear) and mlp.shared_expert_gate.bits == 8
    assert mlp.shared_expert.down_proj.bits == 6 and mlp.shared_expert.down_proj.group_size == 64
    assert model.layers[0].linear_attn.in_proj_qkv.bits == 6
    assert model.layers[1].ple.key_proj.bits == 6


def test_loaded_model_matches_reference_forward(moe_pack, loaded_model) -> None:
    _, ref, _ = moe_pack
    toks = mx.array([[5, 11, 23, 41, 7, 19, 2, 31, 3, 77]], dtype=mx.int32)
    lg_ref = ref(toks)
    lg = loaded_model(toks)
    mx.eval(lg_ref, lg)
    assert lg.shape == (1, 10, 256)
    assert bool(mx.all(mx.isfinite(lg.astype(mx.float32))).item())
    assert mx.array_equal(lg, lg_ref).item()

    # PLE quantized gather == dequantize-then-gather on the same rows
    table = loaded_model.language_model.model.layers[1].ple.ple_embedding.ngram_embedding
    ids = mx.array([[0, 3, 100]], dtype=mx.int64)
    deq_all = mx.dequantize(table.weight[:128], table.scales[:128], table.biases[:128], group_size=64, bits=6)
    assert mx.array_equal(table(ids), deq_all[ids]).item()


def test_norms_not_shifted_for_mlx_layout(moe_pack, loaded_model) -> None:
    """``language_model.model.*`` MLX packs keep 1-centered norms (no false ``+1`` shift)."""
    lyr = loaded_model.layers[0]
    for w in (
        lyr.attn_hyper_connection.hc_norm.weight,
        loaded_model.layers[3].self_attn.q_norm.weight,
        loaded_model.layers[1].ple.norm_key.weight,
    ):
        assert float(mx.abs(w.astype(mx.float32) - 1.0).max().item()) == 0.0
    # Whereas raw-HF ``model.language_model.*`` zero-centered norms are shifted exactly once
    m = Model(ModelArgs.from_dict(_tiny_cfg(quantized=False)))
    raw = {"model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": mx.zeros((512,))}
    out = m.sanitize(raw)
    assert float(out["language_model.model.layers.0.attn_hyper_connection.hc_norm.weight"].min().item()) == 1.0


def test_sanitize_supports_bf16_shard_layout() -> None:
    m = Model(ModelArgs.from_dict(_tiny_cfg(quantized=False)))
    table = m.language_model.model.layers[1].ple.ple_embedding.ngram_embedding
    parts = [mx.ones((5, table.head_dim), dtype=mx.bfloat16) * (i + 1) for i in range(3)]
    raw = {f"{PLE_PREFIX}.shard_{i}.weight": p for i, p in enumerate(parts)}
    out = m.sanitize(raw)
    merged = out[f"{PLE_PREFIX}.weight"]
    assert merged.shape == (table.rows, table.head_dim) and merged.dtype == mx.bfloat16
    assert float(merged[5, 0].item()) == 2.0 and float(merged[14, 0].item()) == 3.0
    assert float(mx.abs(merged[15:]).max().item()) == 0.0
    with pytest.raises(ValueError):
        m.sanitize({f"{PLE_PREFIX}.shards.0.weight": parts[0], f"{PLE_PREFIX}.shards.2.weight": parts[1]})


def test_quantized_sidecar_discovery_and_read(moe_pack, tmp_path: Path) -> None:
    _, _, ple_ref = moe_pack
    pack = tmp_path / "Qwen4-35B-A3B-sidecar-MLX-6bit"
    pack.mkdir()
    mx.save_safetensors(
        str(pack / "ngram-table.safetensors"),
        {"ngram.0.weight": ple_ref["weight"], "ngram.0.scales": ple_ref["scales"], "ngram.0.biases": ple_ref["biases"]},
    )
    found = resolve_ngram_sidecar(pack, {})
    assert found == pack / "ngram-table.safetensors"
    side = _MmapSidecarTable(found, ple_index=0, head_dim=64)
    assert (side.bits, side.group_size) == (6, 64)
    ids = mx.array([[1, 7], [9, 33]], dtype=mx.int64)
    deq = mx.dequantize(ple_ref["weight"], ple_ref["scales"], ple_ref["biases"], group_size=64, bits=6)
    assert mx.array_equal(side(ids), deq[ids]).item()

    # Name-qualified sidecar extracted next to the model dir
    other = tmp_path / "packB"
    other.mkdir()
    (pack / "ngram-table.safetensors").rename(tmp_path / "packB-ngram-table.safetensors")
    assert resolve_ngram_sidecar(other, {}) == tmp_path / "packB-ngram-table.safetensors"
    assert resolve_ngram_sidecar(pack, {}) is None


def test_load_with_sidecar_skips_embedded_table(moe_pack, tmp_path: Path) -> None:
    pack, ref, ple_ref = moe_pack
    side_pack = tmp_path / "side"
    side_pack.mkdir()
    for p in pack.iterdir():
        if p.is_file():
            (side_pack / p.name).symlink_to(p)
    total = int(ple_ref["weight"].shape[0])
    rows = ref.language_model.model.layers[1].ple.ple_embedding.ngram_embedding.rows
    pad = rows - total
    padded = {
        f"ngram.0.{n}": mx.concatenate([v, mx.zeros((pad, v.shape[1]), dtype=v.dtype)])
        for n, v in ple_ref.items()
    }
    mx.save_safetensors(str(side_pack / "ngram-table.safetensors"), padded, metadata={"bits": "6", "group_size": "64"})
    model = load_qwen4_exp_model(side_pack, load_tokenizer=False)
    table = model.language_model.model.layers[1].ple.ple_embedding.ngram_embedding
    assert table._sidecar is not None and "weight" not in table
    toks = mx.array([[5, 11, 23, 41, 7, 19, 2, 31]], dtype=mx.int32)
    assert mx.array_equal(model(toks), ref(toks)).item()


# ---------------------------------------------------------------------------
# (c) LoopedQwen38Flash on the quantized qwen4_moe trunk
# ---------------------------------------------------------------------------
def _tiny_loop_cfg(**kw) -> FlashLoopConfig:
    base = dict(
        core_start=4,
        core_end=8,
        num_passes=2,
        max_passes=4,
        t_max=3,
        entry_rank=16,
        mixer_rank=16,
        mixer_layers=(7,),
        lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=4,
        router_lora_rank=4,
        delta_rms_match=True,
        loop_cd_ref="first",
        loop_cd_rms_mode="per_stream",
    )
    base.update(kw)
    return FlashLoopConfig(**base)


def test_looped_step0_parity_and_v4_delta(moe_pack) -> None:
    pack, _, _ = moe_pack
    base = load_qwen4_exp_model(pack, load_tokenizer=False)
    looped = LoopedQwen38Flash(base, _tiny_loop_cfg())
    looped.eval()
    mx.eval(looped.parameters())

    # Router LoRA wraps the 8-bit quantized mlp.gate cleanly
    gate = looped.core_layers[0].mlp.gate
    assert gate.base.bits == 8 and gate.lora_a.shape == (4, 128)
    assert gate.lora_b.shape == (8, 4)
    assert [s.mixer is not None for s in looped.core_steps] == [False, False, False, True]

    toks = mx.array([[5, 11, 23, 41, 7, 19, 31, 3]], dtype=mx.int32)
    lg1 = looped.forward(toks, num_passes=1, deep_supervision=False)
    lg2 = looped.forward(toks, num_passes=2, deep_supervision=False)
    lg3 = looped.forward(toks, num_passes=3, deep_supervision=False)
    mx.eval(lg1, lg2, lg3)
    assert mx.array_equal(lg1, lg2).item()
    assert mx.array_equal(lg1, lg3).item()
    # Matches the plain trunk exactly at step 0
    assert mx.array_equal(lg1, base(toks)).item()

    # Perturb v4 gates: tanh(g_mix) * rms-matched delta must be non-zero
    we = looped.workspace_entry
    assert we.delta_rms_match
    we.g_mix_base = mx.ones_like(we.g_mix_base) * 0.5
    looped.core_steps[-1].mixer.gamma = mx.ones_like(looped.core_steps[-1].mixer.gamma) * 0.5
    looped._mark_adapters_dirty()
    mx.eval(looped.parameters())

    hc_in = looped._embed_and_tile(tokens=toks)
    anchor = looped._run_group(hc_in, looped.prelude, [None] * len(looped.prelude), input_ids=toks)
    s0 = looped._run_group(anchor, looped.core_layers, [None] * len(looped.core_layers))
    entry = we(anchor, s0, 0, 0)
    mx.eval(entry, anchor)
    delta = (entry.astype(mx.float32) - anchor.astype(mx.float32))
    assert float(mx.abs(delta).max().item()) > 1e-3
    assert bool(mx.all(mx.isfinite(delta)).item())

    lg1b = looped.forward(toks, num_passes=1, deep_supervision=False)
    lg2b = looped.forward(toks, num_passes=2, deep_supervision=False)
    mx.eval(lg1b, lg2b)
    assert mx.array_equal(lg1b, lg1).item()  # T=1 never touches adapters
    assert float(mx.abs(lg2b.astype(mx.float32) - lg1b.astype(mx.float32)).max().item()) > 0.0

    # Cached incremental decode == full forward under perturbed adapters
    full = looped.forward(toks, num_passes=2, deep_supervision=False)
    cache = looped.make_loop_cache(2)
    _ = looped.forward(toks[:, :5], cache=cache, num_passes=2, deep_supervision=False)
    step = looped.forward(toks[:, 5:], cache=cache, num_passes=2, deep_supervision=False)
    mx.eval(full, step)
    diff = float(mx.abs(full[:, 5:].astype(mx.float32) - step.astype(mx.float32)).max().item())
    assert diff < 0.1


def test_adapter_save_load_roundtrip_qwen4_moe(moe_pack, tmp_path: Path) -> None:
    pack, _, _ = moe_pack
    base = load_qwen4_exp_model(pack, load_tokenizer=False)
    looped = LoopedQwen38Flash(base, _tiny_loop_cfg())
    looped.workspace_entry.g_state_base = mx.ones_like(looped.workspace_entry.g_state_base) * 0.3
    out = tmp_path / "ad" / "ckpt.safetensors"
    looped.save_adapters(out)
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["arch"] == "qwen4_moe"
    assert meta["num_hidden_layers"] == N_LAYERS and meta["hidden_size"] == 128
    cfg2 = FlashLoopConfig.from_metadata(meta)
    assert cfg2 == looped.cfg

    base2 = load_qwen4_exp_model(pack, load_tokenizer=False)
    looped2 = LoopedQwen38Flash(base2, cfg2)
    looped2.load_adapters(out, strict=True)
    assert mx.array_equal(looped2.workspace_entry.g_state_base, looped.workspace_entry.g_state_base).item()


# ---------------------------------------------------------------------------
# (d) FlashLoopConfig.for_qwen4_35b_a3b on a 40-layer qwen4_moe trunk
# ---------------------------------------------------------------------------
def test_for_qwen4_35b_a3b_preset_validates_40L() -> None:
    cfg = FlashLoopConfig.for_qwen4_35b_a3b()
    assert (cfg.core_start, cfg.core_end, cfg.num_passes, cfg.max_passes) == (12, 28, 2, 8)
    assert cfg.t_max == 4 and cfg.max_trained_passes == 4
    assert (cfg.entry_rank, cfg.mixer_rank) == (128, 128)
    assert cfg.mixer_layers == (15, 19, 23, 27)
    assert (cfg.lora_rank, cfg.lora_alpha, cfg.coda_lora_rank, cfg.coda_lora_layers) == (16, 32.0, 16, 4)
    assert cfg.gate_lora_rank == 8 and cfg.router_lora_rank == 8 and cfg.lora_moe_router
    assert cfg.delta_rms_match and cfg.loop_cd_ref == "first" and cfg.loop_cd_rms_mode == "per_stream"
    cfg.validate_for_model(40, full_attention_interval=4, ple_layer_ids=[2])
    with pytest.raises(ValueError):
        cfg.validate_for_model(24, full_attention_interval=4, ple_layer_ids=[2])

    ov = FlashLoopConfig.for_qwen4_35b_a3b(num_passes=3, max_trained_passes=6, gate_lora_rank=0)
    assert ov.num_passes == 3 and ov.t_max == 6 and ov.gate_lora_rank == 0

    # Real 40-layer qwen4_moe geometry (narrow widths so the test stays fast)
    tc = _tiny_text_cfg(num_layers=40)
    tc.update(hidden_size=64, hc_lowrank=16, ple_embed_dim=64, heads_per_ngram=2, head_dim=32,
              linear_key_head_dim=16, linear_value_head_dim=16, moe_intermediate_size=32,
              shared_expert_intermediate_size=32, indexer_head_dim=16,
              make_ngram_vocab_size_divisible_by=16)
    base = Model(ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": tc}))
    mx.eval(base.parameters())
    looped = LoopedQwen38Flash(base, FlashLoopConfig.for_qwen4_35b_a3b(entry_rank=16, mixer_rank=16))
    looped.eval()
    assert (len(looped.prelude), len(looped.core_layers), len(looped.coda)) == (12, 16, 12)
    mixer_lids = [12 + i for i, s in enumerate(looped.core_steps) if s.mixer is not None]
    assert mixer_lids == [15, 19, 23, 27]
    assert looped._coda_lora_count == 4
    assert looped.workspace_entry.entry_b.shape[0] == 4 * 64
    assert looped.coda[0].mlp.gate.rank == 8 and looped.core_layers[0].mlp.gate.rank == 8
    assert looped.cache_slots(2) == 12 + 2 * 16 + 12
    toks = mx.array([[5, 11, 23, 41]], dtype=mx.int32)
    lg1 = looped.forward(toks, num_passes=1, deep_supervision=False)
    lg2 = looped.forward(toks, num_passes=2, deep_supervision=False)
    mx.eval(lg1, lg2)
    assert mx.array_equal(lg1, lg2).item()


# ---------------------------------------------------------------------------
# (e) native MTP drafter in ``mtp-drafter/``
# ---------------------------------------------------------------------------
def test_mtp_drafter_subdir_discovery_and_load(moe_pack, tmp_path: Path) -> None:
    pack, _, _ = moe_pack
    mpack = tmp_path / "Qwen4-35B-A3B-mtp-MLX-6bit"
    mpack.mkdir()
    for p in pack.iterdir():
        if p.is_file():
            (mpack / p.name).symlink_to(p)
    assert resolve_mtp_files(mpack) == []

    text_args = TextArgs.from_dict(_tiny_text_cfg())
    mx.random.seed(1)
    drafter = Qwen4ExpMTP(text_args)
    drafter.set_dtype(mx.bfloat16)
    nn.quantize(drafter, class_predicate=_quant_predicate)
    mx.eval(drafter.parameters())
    ref = dict(tree_flatten(drafter.parameters()))
    ddir = mpack / "mtp-drafter"
    ddir.mkdir()
    mx.save_safetensors(str(ddir / "model.safetensors"), {f"mtp.{k}": v for k, v in ref.items()})
    (ddir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe_mtp", "quantization": {"bits": 6, "group_size": 64, "mode": "affine"}}))

    found = resolve_mtp_files(mpack)
    assert found == [ddir / "model.safetensors"]
    assert resolve_mtp_files(None, ddir) == found  # explicit drafter dir

    # Trunk loader must not ingest drafter weights
    base = load_qwen4_exp_model(mpack, load_tokenizer=False)
    assert not any("mtp" in k for k, _ in tree_flatten(base.parameters()))
    looped = LoopedQwen38Flash(base, _tiny_loop_cfg())
    looped.eval()
    mtp = attach_mtp(looped, freeze_pretrained=True)
    assert isinstance(mtp, Qwen4ExpMTP)
    got = dict(tree_flatten(mtp.parameters()))
    assert set(got) == set(ref)
    for k, v in ref.items():
        assert got[k].dtype == v.dtype, k
        assert mx.array_equal(got[k], v).item(), k
    assert mtp.fc_hidden.bits == 6
    assert mtp.layers[0].mlp.gate.bits == 8
    assert mtp.layers[0].mlp.switch_mlp.gate_proj.weight.shape[0] == 4

    # Unprefixed ``model.``-style drafter layout also maps onto canonical names
    mx.save_safetensors(str(ddir / "model.safetensors"), {f"model.{k}": v for k, v in ref.items()})
    mtp2 = attach_mtp(looped, freeze_pretrained=True)
    got2 = dict(tree_flatten(mtp2.parameters()))
    assert all(mx.array_equal(got2[k], v).item() for k, v in ref.items())

    toks = mx.array([[5, 11, 23, 41, 7]], dtype=mx.int32)
    lg, hid = looped.forward(toks, num_passes=2, deep_supervision=False, return_hidden=True)
    m_lg = looped.mtp_forward(hid, toks)
    mx.eval(m_lg)
    assert m_lg.shape == (1, 5, 256)
    assert bool(mx.all(mx.isfinite(m_lg.astype(mx.float32))).item())


def test_unfolded_mlx_zero_centered_norm_shift_with_outliers() -> None:
    """Unfolded MLX packs with large channel outliers and drifted final hc_norm
    must shift all trunk zero-centered norms by +1 without double-shifting folded packs."""
    from mlx_flash.qwen4_exp_mlx import (
        Model,
        ModelArgs,
        needs_zero_centered_norm_shift,
    )

    model = Model(ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": _tiny_text_cfg()}))
    # Delta (zero-centered) trunk with extreme outliers (max=13.0) and positively drifted final norm (mean=2.37)
    hc0 = mx.array([-0.4] * 15 + [13.0], dtype=mx.bfloat16)
    kn3 = mx.array([0.2] * 15 + [2.0], dtype=mx.bfloat16)
    final_hc = mx.array([2.37] * 16, dtype=mx.bfloat16)
    gdn_norm = mx.array([0.95] * 16, dtype=mx.bfloat16)

    assert needs_zero_centered_norm_shift("language_model.model.layers.0.attn_hyper_connection.hc_norm.weight", hc0)
    assert needs_zero_centered_norm_shift("language_model.model.layers.3.self_attn.k_norm.weight", kn3)
    assert not needs_zero_centered_norm_shift("language_model.model.layers.0.linear_attn.norm.weight", gdn_norm)

    delta_weights = {
        "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight": hc0,
        "language_model.model.layers.0.mlp_hyper_connection.hc_norm.weight": mx.full((16,), -0.2, dtype=mx.bfloat16),
        "language_model.model.layers.3.self_attn.k_norm.weight": kn3,
        "language_model.model.hyper_connection_mixer.hc_norm.weight": final_hc,
        "language_model.model.layers.0.linear_attn.norm.weight": gdn_norm,
    }
    san_delta = model.sanitize(delta_weights)
    assert float(san_delta["language_model.model.layers.0.attn_hyper_connection.hc_norm.weight"][0].item()) > 0.5
    assert float(san_delta["language_model.model.layers.3.self_attn.k_norm.weight"][0].item()) > 1.1
    assert float(san_delta["language_model.model.hyper_connection_mixer.hc_norm.weight"][0].item()) > 3.3
    assert abs(float(san_delta["language_model.model.layers.0.linear_attn.norm.weight"][0].item()) - 0.95) < 0.02

    # Folded (1-centered) trunk must NOT be shifted again
    folded_weights = {
        "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight": (hc0.astype(mx.float32) + 1.0).astype(mx.bfloat16),
        "language_model.model.layers.0.mlp_hyper_connection.hc_norm.weight": mx.full((16,), 0.8, dtype=mx.bfloat16),
        "language_model.model.layers.3.self_attn.k_norm.weight": (kn3.astype(mx.float32) + 1.0).astype(mx.bfloat16),
        "language_model.model.hyper_connection_mixer.hc_norm.weight": (final_hc.astype(mx.float32) + 1.0).astype(mx.bfloat16),
        "language_model.model.layers.0.linear_attn.norm.weight": gdn_norm,
    }
    san_folded = model.sanitize(folded_weights)
    assert abs(float(san_folded["language_model.model.layers.0.attn_hyper_connection.hc_norm.weight"][0].item()) - 0.6) < 0.02
    assert abs(float(san_folded["language_model.model.hyper_connection_mixer.hc_norm.weight"][0].item()) - 3.37) < 0.05
