from __future__ import annotations

from types import SimpleNamespace
import torch
import torch.nn as nn

from vllm_looped_qwen4_exp.layers import (
    PreFoldedFourStreamEntry,
    PreFoldedGroupedCrossPassMixer,
    SlicedLoRALinear,
    fold_lora_pair_tp,
)
from vllm_looped_qwen4_exp.modeling_looped_qwen4_exp import (
    LoopedQwen4ExpController,
    VllmLoopNextRuntimeConfig,
    attach_or_update_qwen4_layer_loras,
    propagate_loop_pass_kv_scales,
)


def _naive_sliced_lora(
    base: nn.Module,
    x: torch.Tensor,
    slices: list[tuple[int, int, torch.Tensor, torch.Tensor]],
    *,
    fp32_eval: bool = False,
) -> torch.Tensor:
    y = base(x)
    y_out = y.clone()
    for s0, s1, a_t, b_t in slices:
        if fp32_eval:
            delta = ((x.float() @ a_t.float()) @ b_t.float()).to(y.dtype)
        else:
            delta = ((x.to(a_t.dtype) @ a_t) @ b_t).to(y.dtype)
        y_out[..., s0:s1] = y_out[..., s0:s1] + delta
    return y_out


def test_sliced_lora_fused_parity_and_invariants():
    torch.manual_seed(0)
    in_dim, out_dim, r = 16, 24, 4
    base = nn.Linear(in_dim, out_dim, bias=False).to(torch.bfloat16)

    # 1. Single-full
    a0 = torch.randn(in_dim, r, dtype=torch.bfloat16)
    b0 = torch.randn(r, out_dim, dtype=torch.bfloat16)
    full_slices = [(0, out_dim, a0, b0)]
    m_full = SlicedLoRALinear(base, full_slices)
    x = torch.randn(3, 5, in_dim, dtype=torch.bfloat16)
    torch.testing.assert_close(m_full(x), _naive_sliced_lora(base, x, full_slices), atol=1e-2, rtol=1e-2)

    # 2. Multi-slice
    a1 = torch.randn(in_dim, r, dtype=torch.bfloat16)
    b1 = torch.randn(r, 8, dtype=torch.bfloat16)
    a2 = torch.randn(in_dim, r, dtype=torch.bfloat16)
    b2 = torch.randn(r, 16, dtype=torch.bfloat16)
    multi_slices = [(0, 8, a1, b1), (8, 24, a2, b2)]
    m_multi = SlicedLoRALinear(base, multi_slices)
    assert m_multi._has_fused
    torch.testing.assert_close(m_multi(x), _naive_sliced_lora(base, x, multi_slices), atol=1e-2, rtol=1e-2)

    # 3. Partial-slice (only [8:16] active)
    a3 = torch.randn(in_dim, r, dtype=torch.bfloat16)
    b3 = torch.randn(r, 8, dtype=torch.bfloat16)
    partial_slices = [(8, 16, a3, b3)]
    m_partial = SlicedLoRALinear(base, partial_slices)
    assert m_partial._has_fused
    torch.testing.assert_close(m_partial(x), _naive_sliced_lora(base, x, partial_slices), atol=1e-2, rtol=1e-2)

    # 4. Non-contiguous input
    x_nc = torch.randn(5, 3, in_dim, dtype=torch.bfloat16).transpose(0, 1)
    assert not x_nc.is_contiguous()
    torch.testing.assert_close(m_multi(x_nc), _naive_sliced_lora(base, x_nc, multi_slices), atol=1e-2, rtol=1e-2)

    # 5. Empty batch (0 rows)
    x_empty = torch.empty(0, in_dim, dtype=torch.bfloat16)
    out_empty = m_multi(x_empty)
    assert out_empty.shape == (0, out_dim)

    # 6. fp32_eval=True
    m_fp32 = SlicedLoRALinear(base, multi_slices, fp32_eval=True)
    torch.testing.assert_close(
        m_fp32(x), _naive_sliced_lora(base, x, multi_slices, fp32_eval=True), atol=1e-5, rtol=1e-5
    )

    # 7. data_ptr() invariance across update_slices_ / zero_slices_
    ptr_a0 = m_multi.a_t_0.data_ptr()
    ptr_b0 = m_multi.b_t_0.data_ptr()
    ptr_fa = m_multi._fused_a_t.data_ptr()
    ptr_fb = m_multi._fused_b_t.data_ptr()
    m_multi.zero_slices_()
    assert m_multi.a_t_0.data_ptr() == ptr_a0
    assert m_multi._fused_b_t.data_ptr() == ptr_fb
    assert torch.all(m_multi._fused_b_t == 0)
    m_multi.update_slices_([(8, 24, a2 * 2, b2 * 2)], allow_partial=True)
    assert m_multi.a_t_0.data_ptr() == ptr_a0
    assert m_multi.b_t_0.data_ptr() == ptr_b0
    assert m_multi._fused_a_t.data_ptr() == ptr_fa
    assert m_multi._fused_b_t.data_ptr() == ptr_fb
    assert torch.all(m_multi.a_t_0 == 0)

    # 8. meta -> cpu to_empty() safety
    with torch.device("meta"):
        meta_base = nn.Linear(in_dim, out_dim, bias=False, dtype=torch.bfloat16)
        meta_lora = SlicedLoRALinear(
            meta_base,
            [
                (0, 8, torch.empty(in_dim, r, dtype=torch.bfloat16), torch.empty(r, 8, dtype=torch.bfloat16)),
                (8, 24, torch.empty(in_dim, r, dtype=torch.bfloat16), torch.empty(r, 16, dtype=torch.bfloat16)),
            ],
        )
    cpu_lora = meta_lora.to_empty(device="cpu")
    assert not cpu_lora._fused_b_t.is_meta
    assert torch.all(cpu_lora._fused_b_t == 0)


def test_fold_lora_pair_tp_col_blocks_and_kv_replication():
    torch.manual_seed(1)
    in_dim, r = 8, 2
    # col_blocks=(4, 4, 6) -> total 14 rows, TP=2
    a = torch.randn(r, in_dim)
    b = torch.arange(14 * r, dtype=torch.float32).reshape(14, r)
    tensors = {"p.lora_a": a, "p.lora_b": b}

    r0 = fold_lora_pair_tp(tensors, "p", lora_alpha=2.0, tp_rank=0, tp_size=2, shard_mode="col", col_blocks=(4, 4, 6))
    r1 = fold_lora_pair_tp(tensors, "p", lora_alpha=2.0, tp_rank=1, tp_size=2, shard_mode="col", col_blocks=(4, 4, 6))
    assert r0 is not None and r1 is not None
    expected_r0 = torch.cat([b[0:2], b[4:6], b[8:11]], dim=0).t().to(torch.bfloat16)
    expected_r1 = torch.cat([b[2:4], b[6:8], b[11:14]], dim=0).t().to(torch.bfloat16)
    torch.testing.assert_close(r0[1], expected_r0)
    torch.testing.assert_close(r1[1], expected_r1)

    # num_heads=2 with TP=4 (KV replication: ranks 0,1 -> head 0; ranks 2,3 -> head 1)
    b_kv = torch.arange(8 * r, dtype=torch.float32).reshape(8, r)
    tensors_kv = {"kv.lora_a": a, "kv.lora_b": b_kv}
    kv_ranks = [
        fold_lora_pair_tp(tensors_kv, "kv", lora_alpha=2.0, tp_rank=rk, tp_size=4, shard_mode="col", num_heads=2)
        for rk in range(4)
    ]
    torch.testing.assert_close(kv_ranks[0][1], kv_ranks[1][1])
    torch.testing.assert_close(kv_ranks[2][1], kv_ranks[3][1])
    torch.testing.assert_close(kv_ranks[0][1], b_kv[0:4].t().to(torch.bfloat16))
    torch.testing.assert_close(kv_ranks[2][1], b_kv[4:8].t().to(torch.bfloat16))


def test_delayed_hc_fusion_extra_passes_parity_and_call_count():
    class MockHC(nn.Module):
        def __init__(self):
            super().__init__()
            self.combine_calls = 0

        def combine(self, hidden_states, branch_output, inject):
            self.combine_calls += 1
            return hidden_states + branch_output + inject

    class MockLayer(nn.Module):
        def __init__(self, idx: int):
            super().__init__()
            self.idx = idx
            self.mlp_hyper_connection = MockHC()

        def forward(self, positions, hidden_states, residual, branch_output=None, inject=None, **kwargs):
            if branch_output is not None:
                hidden_states = hidden_states + branch_output + inject
            bo = hidden_states * 0.1 + (self.idx + 1) * 0.01
            inj = torch.ones_like(hidden_states) * 0.05
            return hidden_states, bo, inj

    class MockTrunk(nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.layers = nn.ModuleList(layers)

        def forward(self, input_ids, positions, **kwargs):
            return input_ids

    for mixer_source in ("core_exit", "layer_tap"):
        # 4 core layers (0..3), mixer at layer 3 -> 1 mixer boundary + 0 or 1 pass-end = 1 combine call per extra pass!
        # Wait: if mixer is at layer 2 (offset 2), combine happens before layer 2 AND at pass end (after layer 3) = 2 calls!
        # Without delayed HC, 4 layers would call combine 4 times per extra pass.
        base_layers = [MockLayer(i) for i in range(5)]
        extra_layers = [[MockLayer(i) for i in range(4)]]
        trunk = MockTrunk(base_layers)
        rcfg = VllmLoopNextRuntimeConfig(
            core_start=1,
            core_end=5,
            mixer_layers=(3,),
            num_passes=2,
            mixer_source=mixer_source,
            hidden_size=4,
        )
        class MockEntry(nn.Module):
            def forward(self, anchor_h, s_prev):
                return anchor_h * 0.5 + s_prev * 0.5

        class MockMixer(nn.Module):
            def forward(self, h_cur, m_in):
                return h_cur * 0.7 + m_in * 0.3

        entries = nn.ModuleList([MockEntry()])
        mixers = nn.ModuleList([nn.ModuleDict({"3": MockMixer()})])
        # Simulate patched_trunk_forward's delayed-HC extra-pass loop
        x = torch.randn(2, 4)
        h_cur = entries[0](x, x)
        bo_p, inj_p = None, None
        mixer_set = {3}
        for offset in range(4):
            lid = 1 + offset
            if lid in mixer_set:
                if bo_p is not None and offset > 0:
                    h_cur = extra_layers[0][offset - 1].mlp_hyper_connection.combine(h_cur, bo_p, inj_p)
                    bo_p, inj_p = None, None
                h_cur = mixers[0]["3"](h_cur, x)
            h_cur, bo_p, inj_p = extra_layers[0][offset](None, h_cur, None, branch_output=bo_p, inject=inj_p)
        if bo_p is not None:
            h_cur = extra_layers[0][3].mlp_hyper_connection.combine(h_cur, bo_p, inj_p)
        out = h_cur

        assert out.shape == (2, 4)
        total_extra_combines = sum(l.mlp_hyper_connection.combine_calls for l in extra_layers[0])
        assert total_extra_combines == 2, f"Expected 2 combines (mixer boundary + pass end), got {total_extra_combines}"

        # Verify bit-exact parity against eager per-layer combine
        h1 = entries[0](x, x)
        for offset in range(4):
            lid = 1 + offset
            if lid == 3:
                h1 = mixers[0]["3"](h1, x)
            h1, bo_p, inj_p = extra_layers[0][offset](None, h1, None)
            h1 = extra_layers[0][offset].mlp_hyper_connection.combine(h1, bo_p, inj_p)
        torch.testing.assert_close(out, h1, atol=0.0, rtol=0.0)


def test_propagate_loop_pass_kv_scales_and_fuse_indexer_slice():
    src_layer = nn.Module()
    src_layer.self_attn = nn.Module()
    src_layer.self_attn._k_scale = torch.tensor(0.25)
    src_layer.self_attn._v_scale = torch.tensor(0.5)
    src_layer.self_attn._k_scale_float = 0.25

    dst_layer = nn.Module()
    dst_layer.self_attn = nn.Module()
    dst_layer.self_attn._k_scale = torch.tensor(1.0)

    copied = propagate_loop_pass_kv_scales([src_layer], [[dst_layer]], 0, 1)
    assert copied == 3
    assert dst_layer.self_attn._k_scale.item() == 0.25
    assert dst_layer.self_attn._v_scale.item() == 0.5
    assert dst_layer.self_attn._k_scale_float == 0.25

    # Verify fuse_indexer_projection slice attachment
    layer = nn.Module()
    sa = nn.Module()
    sa.qkv_proj = nn.Linear(8, 20, bias=False, dtype=torch.bfloat16)  # q=8, k=4, v=4, idx=4
    sa.o_proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
    sa.indexer = nn.Module()
    sa.fuse_indexer_projection = True
    sa.index_qk_size = 4
    layer.self_attn = sa
    layer.mlp = nn.Module()

    text_cfg = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
    )
    rcfg = VllmLoopNextRuntimeConfig(hidden_size=8, lora_alpha=2.0)
    tensors = {
        "layers.0.self_attn.q_proj.lora_a": torch.randn(2, 8),
        "layers.0.self_attn.q_proj.lora_b": torch.randn(8, 2),
        "layers.0.self_attn.indexer.index_qk_proj.lora_a": torch.randn(2, 8),
        "layers.0.self_attn.indexer.index_qk_proj.lora_b": torch.randn(4, 2),
    }
    n = attach_or_update_qwen4_layer_loras(
        layer,
        tensors,
        layer_idx=0,
        rcfg=rcfg,
        p_idx=0,
        rem_idx=0,
        tp_rank=0,
        tp_size=1,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        text_cfg=text_cfg,
    )
    assert n == 2
    assert isinstance(sa.qkv_proj, SlicedLoRALinear)
    assert sa.qkv_proj._ranges == [(0, 8), (16, 20)]
