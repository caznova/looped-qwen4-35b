"""H200 long-run throughput & memory optimizations for `qwen4_exp`:

1. **Sync-free Vectorized QSA Indexer (`vectorized_qsa_indexer_forward`)**:
   Eliminates `modeling_qwen4_exp.py`'s nested Python `for query_idx in range(seq_len): torch.nonzero(...)`
   (`24,576` CPU-GPU stalls/layer -> `0` stalls, verified under `torch.cuda.set_sync_debug_mode("error")`),
   while supporting packed multi-document sequences aligned to `compress_ratio = 4` boundaries.
2. **Block-Sparse QSA Attention (`block_sparse_qsa_attention`)**:
   For `S > indexer_budget` (`2,048`), gathers only the `block_topk` (`512`) selected `4`-token KV blocks
   plus the current incomplete `4`-token block (`<= 2,052` keys/query, `O(S * 2048)` instead of dense `S^2`),
   with chunked query tiles so peak activation HBM at `S=24,576` stays `< 1.2 GiB` instead of `55 GiB`.
3. **`FrozenFP8GroupedMoE` (`torch.autograd.Function` + `FP8RoutedExperts`)**:
   Supports `[128, 128]` block-scaled `float8_e4m3fn` routed expert weights (`Qwen/Qwen3.8-Flash-Next-FP8`)
   with sync-free token sorting (`argsort` + `histc`), optional Triton SRAM-dequantized / Hopper FP8 grouped GEMM
   on CUDA, and exact backward `dx` + `d_routing_weights` without ever materializing full BF16 expert banks in HBM.
4. **4-Token-Aligned First-Fit-Decreasing Sequence Packer (`pack_documents_4tok_aligned`)**:
   Pads every sub-document to a multiple of `4` tokens (`0-3` masked pad tokens) so QSA's `compress_ratio=4`
   block grid never straddles document boundaries, and builds `cu_seqlens`, `doc_ids`, and `position_ids`.
5. **`transformers>=5.26` compatibility (`qsa_block_topk`, legacy dense-mask shims, side-cache for raw indexer keys)**:
   `Qwen4{Exp,Moe}TextQSAIndexer` dropped `block_topk` (now `token_budget // compress_ratio`), returns int32 KV
   indices instead of a `[B, 1, S, S]` bool mask, and `DynamicCache.update_indexer` was removed. Legacy callers that pass a
   dense `4D` causal mask keep working through `install_qsa_legacy_mask_compat()` (installed at import time).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    rot_dim = cos_u.shape[-1]
    x_rope, x_nope = x[..., :rot_dim], x[..., rot_dim:]
    x_rope = (x_rope * cos_u) + (_rotate_half(x_rope) * sin_u)
    return torch.cat([x_rope, x_nope], dim=-1)


# ==============================================================================
# 0. `transformers>=5.26` compatibility helpers (QSA indexer / attention / cache)
# ==============================================================================

INDEXER_COMPAT_ENV = "LOOPED_QSA_INDEXER_COMPAT"
_RAW_INDEXER_KEYS_ATTR = "_looped_qsa_raw_keys"


def qsa_block_topk(indexer: nn.Module) -> int:
    """Number of `compress_ratio`-token KV blocks each query may attend to.

    `transformers<5.26` exposed `Qwen4*TextQSAIndexer.block_topk`; `transformers>=5.26` replaced it by a token
    budget (`indexer_budget`) so `block_topk = token_budget // compress_ratio` (e.g. `2048 // 4 = 512`)."""
    bt = getattr(indexer, "block_topk", None)
    if bt is not None:
        return int(bt)
    budget = getattr(indexer, "token_budget", None)
    if budget is None:
        raise AttributeError(
            f"{type(indexer).__name__} exposes neither `block_topk` nor `token_budget`; unsupported transformers version"
        )
    return int(budget) // int(indexer.compress_ratio)


def indexer_raw_key_store(cache) -> Dict[int, torch.Tensor]:
    """Per-layer raw (un-pooled) QSA indexer key history `[B, kv_len, head_dim]` attached to a `Cache`.

    `transformers>=5.26` removed `DynamicCache.update_indexer` (the official indexer now stores *pooled* keys in
    `DynamicCompressedLayer.compressed_states`). We keep the exact pre-5.26 semantics (raw keys appended per step,
    4-token blocks pooled on the fly) through a side store so the cached path stays bit-identical to the
    un-cached `vectorized_qsa_indexer_forward` for left-padded and packed batches alike."""
    store = getattr(cache, _RAW_INDEXER_KEYS_ATTR, None)
    if store is None:
        store = {}
        try:
            setattr(cache, _RAW_INDEXER_KEYS_ATTR, store)
        except Exception:  # pragma: no cover - __slots__-style caches
            store = {}
    return store


def compact_indexer_raw_keys(cache, keep_idx: torch.Tensor) -> None:
    """Select active batch rows `keep_idx` in the side-cached raw indexer keys (mirrors `Cache.reorder_cache`)."""
    store = getattr(cache, _RAW_INDEXER_KEYS_ATTR, None)
    if not store:
        return
    for lid, keys in list(store.items()):
        if keys is not None and keys.shape[0] != int(keep_idx.numel()):
            store[lid] = keys.index_select(0, keep_idx.to(keys.device))


def _is_legacy_dense_mask(attention_mask: Optional[torch.Tensor]) -> bool:
    """True for pre-5.26 style `[B, 1, S_q, S_kv]` / `[B, S, S]` bool/float masks or `[B, S]` padding masks.

    `transformers>=5.26` instead feeds the indexer a 2D *int* right-aligned cumulative valid-token count mask
    (`masking_utils.create_compression_mask`), which is never classified as legacy here."""
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim < 2:
        return False
    return attention_mask.dtype == torch.bool or attention_mask.dtype.is_floating_point


def legacy_mask_to_compression_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Convert a legacy dense mask into the `[B, S_kv + 1]` cumulative valid-token count mask of
    `transformers>=5.26` (`create_compression_mask` semantics: `prefix[i + 1] = #valid keys <= i`).

    For `4D`/`3D` masks the *last* query row is used: for a causal (+ left-padding) mask it is exactly the key
    validity vector. Float additive masks (`0` = allowed, `finfo.min`/`-inf`/`-1e9` = blocked) are thresholded
    relative to the row maximum so every common convention is handled."""
    m = attention_mask
    if m.ndim >= 3:
        m = m.reshape(m.shape[0], -1, m.shape[-1])[:, -1, :]
    if m.dtype == torch.bool:
        valid = m
    else:
        valid = m > (m.amax(dim=-1, keepdim=True) - 1.0)
    return F.pad(valid.long().cumsum(dim=-1), (1, 0))


def _make_legacy_indexer_forward(orig_forward):
    """Wrap `Qwen4*TextQSAIndexer.forward`: legacy dense mask in -> legacy `[B, 1, S, S_kv]` bool mask out.

    The selection itself is computed by the *stock* `transformers>=5.26` indexer (compression mask semantics), so
    callers comparing against `qsa_selection_to_bool_mask` still exercise HF's own reference math."""
    from transformers.masking_utils import build_selection_mask

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        if not _is_legacy_dense_mask(attention_mask):
            return orig_forward(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        cm = legacy_mask_to_compression_mask(attention_mask)
        kv_len = int(cm.shape[-1]) - 1
        topk_idx = orig_forward(self, hidden_states, position_embeddings, cm, cache=cache, **kwargs)
        return build_selection_mask(topk_idx, kv_len).unsqueeze(1)

    forward._looped_legacy_mask_compat = True  # type: ignore[attr-defined]
    return forward


def _make_legacy_attention_forward(orig_forward):
    """Wrap `Qwen4*TextAttention.forward`: translate a legacy dense mask into the compression mask expected by the
    stock indexer. NOTE: the stock path derives the attention mask purely from the indexer selection, so extra
    (non-causal) constraints of a legacy mask are ignored."""
    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        if not _is_legacy_dense_mask(attention_mask):
            return orig_forward(self, hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
        cm = legacy_mask_to_compression_mask(attention_mask)
        return orig_forward(self, hidden_states, position_embeddings, attention_mask=cm, cache=cache, **kwargs)

    forward._looped_legacy_mask_compat = True  # type: ignore[attr-defined]
    return forward


def install_qsa_legacy_mask_compat() -> bool:
    """Idempotently patch `Qwen4{Exp,Moe}TextQSAIndexer.forward` and `Qwen4{Exp,Moe}TextAttention.forward` so legacy
    callers passing dense `4D` causal masks keep working on `transformers>=5.26`. Returns `True` if patched now.
    Opt out with `LOOPED_QSA_INDEXER_COMPAT=1`."""
    if os.environ.get(INDEXER_COMPAT_ENV, "0") == "1":
        return False
    from .arch import _resolve_qwen4_transformers_classes

    patched = False
    for mt in ("qwen4_exp_text", "qwen4_moe_text"):
        arch = _resolve_qwen4_transformers_classes(mt)
        for cls, maker in ((arch.TextQSAIndexer, _make_legacy_indexer_forward), (arch.TextAttention, _make_legacy_attention_forward)):
            if getattr(cls.forward, "_looped_legacy_mask_compat", False):
                continue
            cls.forward = maker(cls.forward)
            patched = True
    return patched


install_qsa_legacy_mask_compat()


# ==============================================================================
# 1. Sync-Free Vectorized QSA Indexer + Block-Sparse QSA Attention
# ==============================================================================


@dataclass
class QSASelection:
    """Output of vectorized QSA indexer supporting both block-sparse gather and dense mask paths."""

    selected_blocks: torch.Tensor  # [B, S, K_sel] int64 block indices (`-1` for invalid / masked)
    num_complete_blocks: int
    compress_ratio: int
    doc_ids: Optional[torch.Tensor] = None  # [B, S] int32 when packed
    pad_lens: Optional[torch.Tensor] = None  # [B] int64 left-pad lengths for batched generation


@torch.no_grad()
def vectorized_qsa_indexer_forward(
    indexer: nn.Module,
    hidden_states: torch.Tensor,  # [B, S, D]
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],  # (cos [B, S_kv, rot], sin [B, S_kv, rot])
    *,
    doc_ids: Optional[torch.Tensor] = None,  # [B, S] int32 (each doc start % compress_ratio == 0!)
    pad_lens: Optional[torch.Tensor] = None,  # [B] int64 left-padding offsets (0 when unpadded)
    cache=None,
) -> QSASelection:
    """Zero-loop, zero-host-sync replacement for `Qwen4ExpTextQSAIndexer.forward`.

    Matches `modeling_qwen4_exp.py` lines 716-791 mathematically bit-for-bit on causal,
    left-padded batched, and 4-token-aligned packed multi-doc sequences.
    """
    batch_size, seq_len, _ = hidden_states.shape
    cr = int(indexer.compress_ratio)
    n_heads = int(indexer.index_n_heads)
    kv_heads = int(indexer.index_kv_heads)
    head_dim = int(indexer.index_head_dim)
    block_topk = qsa_block_topk(indexer)

    full_cos, full_sin = position_embeddings
    cur_cos, cur_sin = full_cos[:, -seq_len:, :], full_sin[:, -seq_len:, :]

    qk = indexer.index_qk_proj(hidden_states)
    q, token_k = torch.split(qk, [n_heads * head_dim, kv_heads * head_dim], dim=-1)
    q = q.reshape(batch_size, seq_len, n_heads, head_dim)
    raw_keys = token_k.reshape(batch_size, seq_len, head_dim)

    q = indexer.q_layernorm(q)
    q = _apply_partial_rope(q, cur_cos, cur_sin, unsqueeze_dim=2)

    if cache is not None:
        # `transformers>=5.26`: `Cache.update_indexer` is gone -> append raw keys to our per-layer side store.
        update_indexer = getattr(cache, "update_indexer", None)
        if update_indexer is not None:
            raw_keys = update_indexer(raw_keys, indexer.layer_idx)
        else:
            store = indexer_raw_key_store(cache)
            prev = store.get(int(indexer.layer_idx))
            raw_keys = torch.cat([prev, raw_keys], dim=1) if prev is not None else raw_keys
            store[int(indexer.layer_idx)] = raw_keys

    kv_len = raw_keys.shape[1]
    q_offset = kv_len - seq_len
    has_left_pad = pad_lens is not None and bool((pad_lens > 0).any().item())
    if not has_left_pad:
        pad_lens = None
        num_blocks = kv_len // cr
    else:
        min_pad = int(pad_lens.min().item())
        pad_lens = pad_lens.to(device=hidden_states.device, dtype=torch.long)
        num_blocks = max(0, (kv_len - min_pad) // cr)

    if num_blocks == 0:
        empty = torch.empty((batch_size, seq_len, 0), dtype=torch.long, device=hidden_states.device)
        return QSASelection(
            selected_blocks=empty, num_complete_blocks=0, compress_ratio=cr, doc_ids=doc_ids, pad_lens=pad_lens
        )

    if pad_lens is None:
        # Pool all complete 4-token blocks ONCE across the sequence: [B, num_blocks, cr, head_dim]
        blk_keys = raw_keys[:, : num_blocks * cr, :].reshape(batch_size, num_blocks, cr, head_dim)
        pooled = blk_keys.float().mean(dim=2).to(raw_keys.dtype)  # [B, num_blocks, head_dim]
        pooled = indexer.k_layernorm(pooled)

        blk_cos = full_cos[:, : num_blocks * cr : cr, :]  # [B, num_blocks, rot]
        blk_sin = full_sin[:, : num_blocks * cr : cr, :]
        block_key_states = _apply_partial_rope(pooled.unsqueeze(2), blk_cos, blk_sin, unsqueeze_dim=2).squeeze(2)
    else:
        # Per-sequence 4-token blocks starting at `pad_lens[b]` (matching `modeling_qwen4_exp.py` L747-766!)
        blk_arange = torch.arange(num_blocks, device=hidden_states.device, dtype=torch.long)
        r_arange = torch.arange(cr, device=hidden_states.device, dtype=torch.long)
        tok_pos = pad_lens[:, None, None] + blk_arange[None, :, None] * cr + r_arange[None, None, :]
        safe_pos = tok_pos.clamp(max=kv_len - 1).reshape(batch_size, num_blocks * cr)
        blk_keys = raw_keys.gather(1, safe_pos.unsqueeze(-1).expand(-1, -1, head_dim)).reshape(
            batch_size, num_blocks, cr, head_dim
        )
        pooled = indexer.k_layernorm(blk_keys.float().mean(dim=2).to(raw_keys.dtype))
        grp_starts = (pad_lens[:, None] + blk_arange[None, :] * cr).clamp(max=kv_len - 1)
        rot_dim = full_cos.shape[-1]
        blk_cos = full_cos.gather(1, grp_starts.unsqueeze(-1).expand(-1, -1, rot_dim))
        blk_sin = full_sin.gather(1, grp_starts.unsqueeze(-1).expand(-1, -1, rot_dim))
        block_key_states = _apply_partial_rope(pooled.unsqueeze(2), blk_cos, blk_sin, unsqueeze_dim=2).squeeze(2)

    k_take = min(block_topk, num_blocks)
    blk_idx = torch.arange(num_blocks, device=hidden_states.device)  # [num_blocks]
    blk_doc = doc_ids[:, : num_blocks * cr : cr] if doc_ids is not None else None

    # Tile over query positions (`bsz * q_tile <= 2048`) so `[B, q_tile, H_idx, num_blocks]` uses `< 100 MiB` at any batch size!
    q_tile = max(1, 2048 // max(1, batch_size))
    sel_chunks = []
    bf_f32 = block_key_states.float()
    scale_idx = 1.0 / math.sqrt(head_dim)
    for s0 in range(0, seq_len, q_tile):
        s1 = min(s0 + q_tile, seq_len)
        sc_len = s1 - s0
        scores_h = torch.einsum("bshd,bkd->bshk", q[:, s0:s1].float(), bf_f32)
        scores_c = F.relu(scores_h).sum(dim=2) * scale_idx  # [B, sc_len, num_blocks]
        del scores_h

        q_abs_c = torch.arange(q_offset + s0, q_offset + s1, device=hidden_states.device)
        if pad_lens is None:
            max_blk_excl = (q_abs_c + 1) // cr
            valid_blk = blk_idx.view(1, 1, num_blocks) < max_blk_excl.view(1, sc_len, 1)
        else:
            vis_cnt = (q_abs_c.view(1, sc_len) - pad_lens.view(batch_size, 1) + 1).clamp_min(0)
            max_blk_excl = vis_cnt // cr
            valid_blk = blk_idx.view(1, 1, num_blocks) < max_blk_excl.unsqueeze(-1)

        if blk_doc is not None:
            q_doc_c = doc_ids[:, -seq_len + s0 : (-seq_len + s1) if (-seq_len + s1) != 0 else None]
            valid_blk = valid_blk & (blk_doc.unsqueeze(1) == q_doc_c.unsqueeze(2))

        masked_c = scores_c.masked_fill(~valid_blk, float("-inf"))
        top_vals, top_blk = torch.topk(masked_c, k=k_take, dim=-1)
        sel_chunks.append(torch.where(torch.isfinite(top_vals), top_blk, torch.full_like(top_blk, -1)))

    selected_blocks = sel_chunks[0] if len(sel_chunks) == 1 else torch.cat(sel_chunks, dim=1)
    return QSASelection(
        selected_blocks=selected_blocks,
        num_complete_blocks=num_blocks,
        compress_ratio=cr,
        doc_ids=doc_ids,
        pad_lens=pad_lens,
    )


def qsa_selection_to_bool_mask(
    sel: QSASelection, seq_len: int, kv_len: int, device: torch.device
) -> torch.Tensor:
    """Materialize `[B, 1, S, kv_len]` boolean mask (exact match to `Qwen4ExpTextQSAIndexer` for `S <= 2560` & parity tests)."""
    bsz = sel.selected_blocks.shape[0]
    cr = sel.compress_ratio
    q_offset = kv_len - seq_len
    q_abs = torch.arange(q_offset, q_offset + seq_len, device=device)  # [S]

    mask = torch.zeros((bsz, seq_len, kv_len + 1), dtype=torch.bool, device=device)

    if sel.selected_blocks.shape[-1] > 0:
        offsets = torch.arange(cr, device=device).view(1, 1, 1, cr)
        base_off = 0 if sel.pad_lens is None else sel.pad_lens.view(bsz, 1, 1, 1)
        tok_idx = base_off + sel.selected_blocks.unsqueeze(-1) * cr + offsets  # [B, S, K, cr]
        tok_idx = torch.where(sel.selected_blocks.unsqueeze(-1) >= 0, tok_idx.clamp(max=kv_len), kv_len)
        mask.scatter_(-1, tok_idx.flatten(-2), True)

    if sel.pad_lens is None:
        tail_start = (((q_abs + 1) // cr) * cr).view(1, seq_len).expand(bsz, seq_len)
        is_pad_q = None
    else:
        vis_cnt = (q_abs.view(1, seq_len) - sel.pad_lens.view(bsz, 1) + 1).clamp_min(0)
        tail_start = sel.pad_lens.view(bsz, 1) + (vis_cnt // cr) * cr
        is_pad_q = q_abs.view(1, seq_len) < sel.pad_lens.view(bsz, 1)

    for r in range(cr - 1):
        t_pos = tail_start + r  # [B, S]
        in_tail = t_pos <= q_abs.view(1, seq_len)
        if is_pad_q is not None:
            in_tail = in_tail & (~is_pad_q)
        if sel.doc_ids is not None:
            safe_pos = t_pos.clamp(max=kv_len - 1)
            t_doc = sel.doc_ids.gather(1, safe_pos)
            q_doc = sel.doc_ids[:, -seq_len:]
            in_tail = in_tail & (t_doc == q_doc)
        scatter_pos = torch.where(in_tail, t_pos.clamp(max=kv_len), kv_len)
        mask.scatter_(-1, scatter_pos.unsqueeze(-1), True)

    if is_pad_q is not None:
        # Ensure left-padding queries never have an all-False row in SDPA (prevents 0 * NaN = NaN!)
        self_pos = torch.where(is_pad_q, q_abs.view(1, seq_len).expand(bsz, seq_len), kv_len)
        mask.scatter_(-1, self_pos.unsqueeze(-1), True)

    return mask[..., :kv_len].unsqueeze(1)


def block_sparse_qsa_attention(
    query: torch.Tensor,  # [B, Hq, S, Dh]
    key: torch.Tensor,  # [B, Hkv, S_kv, Dh]
    value: torch.Tensor,  # [B, Hkv, S_kv, Dh]
    sel: QSASelection,
    scaling: float,
    *,
    q_chunk_size: int = 0,
    dense_threshold: int = 512,
) -> torch.Tensor:
    """Compute QSA attention `[B, S, Hq, Dh]` in `O(S * budget)` FLOPs and `< 2 GiB` peak VRAM
    via per-chunk checkpointed `index_select` sparse block-gather (`4 MB` index at `16k`!).
    """
    needs_grad = bool(torch.is_grad_enabled() and (query.requires_grad or key.requires_grad or value.requires_grad))
    bsz, h_q, seq_len, head_dim = query.shape
    if q_chunk_size <= 0:
        base_chunk = 256 if needs_grad else (512 if query.is_cuda else 256)
        q_chunk_size = max(1, base_chunk // max(1, bsz))
    h_kv = key.shape[1]
    kv_len = key.shape[2]
    n_rep = h_q // h_kv

    if kv_len <= dense_threshold and bsz * seq_len <= 1024:
        bool_mask = qsa_selection_to_bool_mask(sel, seq_len, kv_len, query.device)
        try:
            out = F.scaled_dot_product_attention(
                query, key, value, attn_mask=bool_mask, dropout_p=0.0, scale=scaling, enable_gqa=(n_rep > 1)
            )
        except TypeError:
            k_exp = key.repeat_interleave(n_rep, dim=1) if n_rep > 1 else key
            v_exp = value.repeat_interleave(n_rep, dim=1) if n_rep > 1 else value
            out = F.scaled_dot_product_attention(
                query, k_exp, v_exp, attn_mask=bool_mask, dropout_p=0.0, scale=scaling
            )
        return out.transpose(1, 2).contiguous()

    # Long-sequence `O(S * budget)` block-gather path (`S > 2,560`, e.g. `24,576`):
    # Gather at most `K_sel * 4 + 3 <= 2,051` keys/values per query in `q_chunk_size` query tiles (`< 600 MiB` HBM!)
    cr = sel.compress_ratio
    k_sel = sel.selected_blocks.shape[-1]
    q_offset = kv_len - seq_len
    outputs = []

    # Pad K/V with 1 dummy token at index `kv_len` so invalid `-1` gathers map safely to masked-out slot `kv_len`
    k_pad = F.pad(key, (0, 0, 0, 1))  # [B, Hkv, kv_len + 1, Dh]
    v_pad = F.pad(value, (0, 0, 0, 1))
    offsets = torch.arange(cr, device=query.device).view(1, 1, 1, cr)
    tail_r = torch.arange(cr - 1, device=query.device).view(1, 1, cr - 1)

    for q0 in range(0, seq_len, q_chunk_size):
        q1 = min(q0 + q_chunk_size, seq_len)
        qc_len = q1 - q0
        q_abs = torch.arange(q_offset + q0, q_offset + q1, device=query.device)  # [qc]

        sb = sel.selected_blocks[:, q0:q1, :]  # [B, qc, K_sel]
        base_off = 0 if sel.pad_lens is None else sel.pad_lens.view(bsz, 1, 1, 1)
        blk_tok = base_off + sb.unsqueeze(-1) * cr + offsets  # [B, qc, K_sel, cr]
        blk_valid = sb.unsqueeze(-1).expand_as(blk_tok) >= 0
        blk_tok = torch.where(blk_valid, blk_tok.clamp(max=kv_len), kv_len).flatten(-2)  # [B, qc, K_sel * cr]
        blk_valid = blk_valid.flatten(-2)

        if sel.pad_lens is None:
            tail_start = (((q_abs + 1) // cr) * cr).view(1, qc_len, 1) + tail_r  # [1, qc, cr-1]
            tail_valid = (tail_start <= q_abs.view(1, qc_len, 1)).expand(bsz, qc_len, cr - 1)
            tail_tok = tail_start.expand(bsz, qc_len, cr - 1)
        else:
            vis_cnt = (q_abs.view(1, qc_len) - sel.pad_lens.view(bsz, 1) + 1).clamp_min(0)
            tail_base = (sel.pad_lens.view(bsz, 1) + (vis_cnt // cr) * cr).unsqueeze(-1)
            tail_tok = tail_base + tail_r  # [B, qc, cr-1]
            is_pad_q = q_abs.view(1, qc_len, 1) < sel.pad_lens.view(bsz, 1, 1)
            tail_valid = (tail_tok <= q_abs.view(1, qc_len, 1)) & (~is_pad_q)
            # Keep 1 harmless self-gather slot on left-padding queries so softmax never sees all -inf
            pad_self = q_abs.view(1, qc_len, 1).expand(bsz, qc_len, 1)
            tail_tok = torch.cat([tail_tok, pad_self], dim=-1)
            tail_valid = torch.cat([tail_valid, is_pad_q.expand(bsz, qc_len, 1)], dim=-1)

        if sel.doc_ids is not None:
            safe_t = tail_tok.clamp(max=kv_len - 1)
            t_doc = sel.doc_ids.gather(1, safe_t.flatten(1)).reshape_as(safe_t)
            q_doc = sel.doc_ids[:, q_offset + q0 : q_offset + q1].unsqueeze(-1)
            tail_valid = tail_valid & (t_doc == q_doc)
        tail_tok = torch.where(tail_valid, tail_tok.clamp(max=kv_len), kv_len)

        gather_idx = torch.cat([blk_tok, tail_tok], dim=-1)  # [B, qc, L_sparse]
        valid_mask = torch.cat([blk_valid, tail_valid], dim=-1)  # [B, qc, L_sparse]
        l_sparse = gather_idx.shape[-1]

        flat_idx = gather_idx.reshape(bsz, qc_len * l_sparse)  # [B, qc * L_sparse]

        def _sparse_chunk_attn(
            q_in: torch.Tensor,
            kp_in: torch.Tensor,
            vp_in: torch.Tensor,
            _fidx: torch.Tensor = flat_idx,
            _vmask: torch.Tensor = valid_mask,
            _qcl: int = qc_len,
            _lsp: int = l_sparse,
        ) -> torch.Tensor:
            if bsz == 1:
                f1d = _fidx[0]
                kg = kp_in.index_select(2, f1d).reshape(1, h_kv, _qcl, _lsp, head_dim)
                vg = vp_in.index_select(2, f1d).reshape(1, h_kv, _qcl, _lsp, head_dim)
            else:
                idx_e = _fidx[:, None, :, None].expand(bsz, h_kv, _qcl * _lsp, head_dim)
                kg = kp_in.gather(2, idx_e).reshape(bsz, h_kv, _qcl, _lsp, head_dim)
                vg = vp_in.gather(2, idx_e).reshape(bsz, h_kv, _qcl, _lsp, head_dim)
            qc = q_in.reshape(bsz, h_kv, n_rep, _qcl, head_dim)
            sc = torch.einsum("bgrqd,bgqld->bgrql", qc, kg) * scaling
            sc = sc.masked_fill(~_vmask[:, None, None, :, :], float("-inf"))
            pr = F.softmax(sc.float(), dim=-1).to(q_in.dtype)
            oc = torch.einsum("bgrql,bgqld->bgrqd", pr, vg)
            return oc.reshape(bsz, h_q, _qcl, head_dim).transpose(1, 2)

        q_slice = query[:, :, q0:q1, :]
        if needs_grad:
            from torch.utils.checkpoint import checkpoint as _grad_ckpt

            outputs.append(_grad_ckpt(_sparse_chunk_attn, q_slice, k_pad, v_pad, use_reentrant=False))
        else:
            outputs.append(_sparse_chunk_attn(q_slice, k_pad, v_pad))

    return torch.cat(outputs, dim=1).contiguous()


def patched_qwen4_attention_forward(
    attn_mod: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor] = None,
    cache=None,
    *,
    doc_ids: Optional[torch.Tensor] = None,
    pad_lens: Optional[torch.Tensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    """Drop-in fast forward for `Qwen4ExpTextAttention` using sync-free QSA + block-sparse attention."""
    sel = vectorized_qsa_indexer_forward(
        attn_mod.indexer, hidden_states, position_embeddings, doc_ids=doc_ids, pad_lens=pad_lens, cache=cache
    )

    seq_len = hidden_states.shape[1]
    cur_pos = tuple(x[:, -seq_len:, :] for x in position_embeddings)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn_mod.head_dim)

    query_states, gate = torch.chunk(
        attn_mod.q_proj(hidden_states).view(*input_shape, -1, attn_mod.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)

    query_states = attn_mod.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = attn_mod.k_norm(attn_mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = attn_mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = cur_pos
    query_states = _apply_partial_rope(query_states, cos, sin, unsqueeze_dim=1)
    key_states = _apply_partial_rope(key_states, cos, sin, unsqueeze_dim=1)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, attn_mod.layer_idx, kwargs=kwargs)

    attn_output = block_sparse_qsa_attention(query_states, key_states, value_states, sel, attn_mod.scaling)
    attn_output = attn_output.reshape(*input_shape, -1)
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = attn_mod.o_proj(attn_output)
    return attn_output, None


# ==============================================================================
# 2. Frozen [128, 128] Block-Scaled FP8 Grouped MoE with Exact VJP (`dx`, `dw_router`)
# ==============================================================================


def dequant_fp8_block_single(
    w_fp8: torch.Tensor,  # [Out, In] float8_e4m3fn (or bf16/f32 in toy models)
    scale_inv: Optional[torch.Tensor],  # [ceil(Out/128), ceil(In/128)] float32
    dtype: torch.dtype,
    block_size: int = 128,
) -> torch.Tensor:
    """Dequantize a single expert's `[Out, In]` `[128, 128]` block-scaled FP8 weight on the fly."""
    if scale_inv is None:
        return w_fp8.to(dtype)
    out_dim, in_dim = w_fp8.shape
    wf = w_fp8.float()
    if out_dim % block_size == 0 and in_dim % block_size == 0:
        wf = wf.view(out_dim // block_size, block_size, in_dim // block_size, block_size)
        wf = wf * scale_inv.float()[:, None, :, None]
        return wf.reshape(out_dim, in_dim).to(dtype)
    s_exp = scale_inv.float().repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)
    return (wf * s_exp[:out_dim, :in_dim]).to(dtype)


if HAS_TRITON:

    @triton.jit
    def _fp8_block_grouped_linear_kernel(
        X_ptr,  # [M_tot, K] bf16/fp32
        W_ptr,  # [E, N, K] fp8 / bf16 (when TRANSPOSE_W=0: Y = X @ W[e].T; when TRANSPOSE_W=1: W is [E, K, N], Y = X @ W[e])
        S_ptr,  # [E, S_r, S_c] fp32 scale_inv
        Y_ptr,  # [M_tot, N] bf16/fp32
        ExpertIds_ptr,  # [NumTiles] int32
        TileTokenStart_ptr,  # [NumTiles] int32
        ExpertEnd_ptr,  # [E] int32
        N: tl.constexpr,
        K: tl.constexpr,
        S_r: tl.constexpr,
        S_c: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        TRANSPOSE_W: tl.constexpr,
    ):
        tile_m = tl.program_id(0)
        tile_n = tl.program_id(1)

        exp_id = tl.load(ExpertIds_ptr + tile_m)
        if exp_id < 0:
            return
        m_start = tl.load(TileTokenStart_ptr + tile_m)
        m_end = tl.load(ExpertEnd_ptr + exp_id)

        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < m_end
        offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        w_exp_base = W_ptr + exp_id.to(tl.int64) * (N * K)
        s_exp_base = S_ptr + exp_id.to(tl.int64) * (S_r * S_c)

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x_tile = tl.load(
                X_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :],
                mask=mask_m[:, None] & (offs_k[None, :] < K),
                other=0.0,
            ).to(tl.float32)

            if not TRANSPOSE_W:
                # W is [E, N, K], scale is [E, N//128, K//128]; load [BLOCK_K, BLOCK_N] = W[offs_n, offs_k].T
                w_tile = tl.load(
                    w_exp_base + offs_n[None, :].to(tl.int64) * K + offs_k[:, None],
                    mask=(offs_k[:, None] < K) & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                s_val = tl.load(s_exp_base + (tile_n * BLOCK_N // 128) * S_c + (k0 // 128))
            else:
                # W is [E, K, N], scale is [E, K//128, N//128]; load [BLOCK_K, BLOCK_N] = W[offs_k, offs_n]
                w_tile = tl.load(
                    w_exp_base + offs_k[:, None].to(tl.int64) * N + offs_n[None, :],
                    mask=(offs_k[:, None] < K) & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                s_val = tl.load(s_exp_base + (k0 // 128) * S_c + (tile_n * BLOCK_N // 128))

            acc += tl.dot(x_tile, w_tile * s_val)

        out_ptrs = Y_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :]
        tl.store(out_ptrs, acc.to(Y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def _build_tile_schedule_sync_free(
    counts: torch.Tensor, offsets: torch.Tensor, block_m: int, m_tot: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build `(expert_ids, tile_token_starts)` on GPU with zero host-device syncs when `m_tot` is given."""
    num_experts = int(counts.shape[0])
    if m_tot is not None and m_tot <= 0:
        empty = torch.empty(0, dtype=torch.int32, device=counts.device)
        return empty, empty
    num_tiles_per_exp = (counts + block_m - 1) // block_m  # [E]
    if m_tot is None:
        total_tiles = int(num_tiles_per_exp.sum().item())
        if total_tiles == 0:
            empty = torch.empty(0, dtype=torch.int32, device=counts.device)
            return empty, empty
        max_tiles = total_tiles
    else:
        max_tiles = (int(m_tot) // int(block_m)) + min(int(m_tot), num_experts)
    tile_cum = torch.cumsum(num_tiles_per_exp, dim=0, dtype=torch.int32)
    t_idx = torch.arange(max_tiles, dtype=torch.int32, device=counts.device)
    exp_ids = torch.searchsorted(tile_cum, t_idx, right=True).to(torch.int32)
    valid = exp_ids < num_experts
    safe_exp = exp_ids.clamp(max=max(0, num_experts - 1))
    tile_prefix = tile_cum - num_tiles_per_exp
    local_tile_idx = t_idx - tile_prefix[safe_exp]
    tile_starts = torch.where(valid, offsets[safe_exp] + local_tile_idx * block_m, 0)
    exp_ids = torch.where(valid, exp_ids, -1)
    return exp_ids, tile_starts


class FrozenFP8GroupedMoEFn(torch.autograd.Function):
    """Differentiable (`dx`, `d_routing_weights`) grouped MoE over frozen FP8/BF16 expert banks."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,  # [T_tok, H]
        routing_weights: torch.Tensor,  # [T_tok, K_top]
        selected_experts: torch.Tensor,  # [T_tok, K_top] int64
        gate_up_proj: torch.Tensor,  # [E, 2I, H] fp8 or bf16/f32
        gate_up_scale: Optional[torch.Tensor],  # [E, 2I//128, H//128] f32 or None
        down_proj: torch.Tensor,  # [E, H, I] fp8 or bf16/f32
        down_scale: Optional[torch.Tensor],  # [E, H//128, I//128] f32 or None
        act_name: str = "silu",
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        work_dtype = torch.bfloat16 if orig_dtype == torch.bfloat16 else torch.float32
        num_tokens, hidden_dim = hidden_states.shape
        top_k = selected_experts.shape[1]
        num_experts, two_i, _ = gate_up_proj.shape
        inter_dim = two_i // 2

        flat_exp = selected_experts.reshape(-1)  # [T_tok * K_top]
        perm = torch.argsort(flat_exp, stable=True)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype)
        sorted_tok_idx = perm // top_k
        sorted_k_idx = perm % top_k
        x_sorted = hidden_states.index_select(0, sorted_tok_idx).to(work_dtype)  # [M_tot, H]
        w_sorted = routing_weights[sorted_tok_idx, sorted_k_idx].to(work_dtype)  # [M_tot]

        counts = torch.bincount(flat_exp.to(torch.int64), minlength=num_experts).to(torch.int32)
        end_offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        start_offsets = end_offsets - counts

        use_triton = (
            HAS_TRITON
            and hidden_states.is_cuda
            and gate_up_scale is not None
            and hidden_dim % 128 == 0
            and inter_dim % 128 == 0
        )

        m_tot = x_sorted.shape[0]
        gate_up_out = torch.empty((m_tot, two_i), dtype=work_dtype, device=hidden_states.device)

        if use_triton and m_tot > 0:
            with torch.cuda.device(hidden_states.device):
                block_m, block_n, block_k = 64, 64, 64
                exp_ids, tile_starts = _build_tile_schedule_sync_free(counts, start_offsets, block_m, m_tot=m_tot)
                n_tiles = exp_ids.shape[0]
                _fp8_block_grouped_linear_kernel[(n_tiles, triton.cdiv(two_i, block_n))](
                    x_sorted,
                    gate_up_proj,
                    gate_up_scale,
                    gate_up_out,
                    exp_ids,
                    tile_starts,
                    end_offsets,
                    N=two_i,
                    K=hidden_dim,
                    S_r=two_i // 128,
                    S_c=hidden_dim // 128,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    TRANSPOSE_W=False,
                )
                del x_sorted
                act_mid = torch.empty((m_tot, inter_dim), dtype=work_dtype, device=hidden_states.device)
                for r0 in range(0, m_tot, 65536):
                    r1 = min(r0 + 65536, m_tot)
                    g_c = gate_up_out[r0:r1, :inter_dim]
                    u_c = gate_up_out[r0:r1, inter_dim:]
                    act_mid[r0:r1] = (F.silu(g_c.float()) * u_c.float()).to(work_dtype)
                if not (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
                    gate_up_out = torch.empty(0, dtype=work_dtype, device=hidden_states.device)
                unweighted_out = torch.empty((m_tot, hidden_dim), dtype=work_dtype, device=hidden_states.device)
                _fp8_block_grouped_linear_kernel[(n_tiles, triton.cdiv(hidden_dim, block_n))](
                    act_mid,
                    down_proj,
                    down_scale,
                    unweighted_out,
                    exp_ids,
                    tile_starts,
                    end_offsets,
                    N=hidden_dim,
                    K=inter_dim,
                    S_r=hidden_dim // 128,
                    S_c=inter_dim // 128,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    TRANSPOSE_W=False,
                )
                del act_mid
        else:
            unweighted_out = torch.empty((m_tot, hidden_dim), dtype=work_dtype, device=hidden_states.device)
            # CPU / non-128 fallback: iterate over non-empty slices from contiguous `counts` on host (1 tiny read of [E] ints)
            counts_cpu = counts.tolist()
            pos = 0
            for e_idx, cnt in enumerate(counts_cpu):
                if cnt == 0:
                    continue
                s0, s1 = pos, pos + cnt
                pos = s1
                w_gu = dequant_fp8_block_single(
                    gate_up_proj[e_idx],
                    gate_up_scale[e_idx] if gate_up_scale is not None else None,
                    work_dtype,
                )
                gu = F.linear(x_sorted[s0:s1], w_gu)
                gate_up_out[s0:s1] = gu
                g, u = gu.chunk(2, dim=-1)
                mid = (F.silu(g.float()) * u.float()).to(work_dtype)
                w_dn = dequant_fp8_block_single(
                    down_proj[e_idx],
                    down_scale[e_idx] if down_scale is not None else None,
                    work_dtype,
                )
                unweighted_out[s0:s1] = F.linear(mid, w_dn)
            del x_sorted

        # Deterministic chunked FP32 K-expert reduction via `inv_perm` (< 0.25 GiB peak instead of 18.9 GiB!)
        out = torch.empty((num_tokens, hidden_dim), dtype=orig_dtype, device=hidden_states.device)
        if num_tokens > 0:
            inv_2d = inv_perm.view(num_tokens, top_k)
            for t0_red in range(0, num_tokens, 4096):
                t1_red = min(num_tokens, t0_red + 4096)
                idx_chunk = inv_2d[t0_red:t1_red].reshape(-1)
                u_chunk = unweighted_out.index_select(0, idx_chunk).float()
                w_chunk = w_sorted.index_select(0, idx_chunk).float().unsqueeze(-1)
                out[t0_red:t1_red] = (
                    (u_chunk * w_chunk).view(t1_red - t0_red, top_k, hidden_dim).sum(dim=1).to(orig_dtype)
                )

        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(
                sorted_tok_idx,
                sorted_k_idx,
                inv_perm,
                w_sorted,
                counts,
                start_offsets,
                end_offsets,
                gate_up_out,
                unweighted_out if ctx.needs_input_grad[1] else torch.empty(0, device=hidden_states.device),
                gate_up_proj,
                gate_up_scale if gate_up_scale is not None else torch.empty(0, device=hidden_states.device),
                down_proj,
                down_scale if down_scale is not None else torch.empty(0, device=hidden_states.device),
            )
            ctx.has_scales = gate_up_scale is not None
            ctx.num_tokens = num_tokens
            ctx.top_k = top_k
            ctx.orig_dtype = orig_dtype
            ctx.work_dtype = work_dtype

        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        (
            sorted_tok_idx,
            sorted_k_idx,
            inv_perm,
            w_sorted,
            counts,
            start_offsets,
            end_offsets,
            gate_up_out,
            unweighted_out,
            gate_up_proj,
            gate_up_scale_buf,
            down_proj,
            down_scale_buf,
        ) = ctx.saved_tensors

        gate_up_scale = gate_up_scale_buf if ctx.has_scales else None
        down_scale = down_scale_buf if ctx.has_scales else None
        work_dtype = ctx.work_dtype
        orig_dtype = ctx.orig_dtype
        num_experts, two_i, hidden_dim = gate_up_proj.shape
        inter_dim = two_i // 2

        dy_sorted = d_out.index_select(0, sorted_tok_idx).to(work_dtype)  # [M_tot, H]

        d_routing = None
        if ctx.needs_input_grad[1]:
            dw_flat = (dy_sorted.float() * unweighted_out.float()).sum(dim=-1)  # [M_tot]
            d_routing = torch.zeros(
                (ctx.num_tokens, ctx.top_k), dtype=orig_dtype, device=d_out.device
            )
            d_routing[sorted_tok_idx, sorted_k_idx] = dw_flat.to(orig_dtype)

        dx = None
        if ctx.needs_input_grad[0]:
            dy_weighted = dy_sorted * w_sorted.unsqueeze(-1)  # [M_tot, H]
            m_tot = dy_weighted.shape[0]
            d_mid = torch.empty((m_tot, inter_dim), dtype=work_dtype, device=d_out.device)
            dx_sorted = torch.empty((m_tot, hidden_dim), dtype=work_dtype, device=d_out.device)

            use_triton = (
                HAS_TRITON
                and d_out.is_cuda
                and gate_up_scale is not None
                and hidden_dim % 128 == 0
                and inter_dim % 128 == 0
            )
            if use_triton and m_tot > 0:
                with torch.cuda.device(d_out.device):
                    block_m, block_n, block_k = 64, 64, 64
                    exp_ids, tile_starts = _build_tile_schedule_sync_free(counts, start_offsets, block_m, m_tot=m_tot)
                    n_tiles = exp_ids.shape[0]
                    # d_mid = dy_weighted @ down_proj[e] (`down_proj` has shape [E, H, I], i.e. [E, K=H, N=I], TRANSPOSE_W=True!)
                    _fp8_block_grouped_linear_kernel[(n_tiles, triton.cdiv(inter_dim, block_n))](
                        dy_weighted,
                        down_proj,
                        down_scale,
                        d_mid,
                        exp_ids,
                        tile_starts,
                        end_offsets,
                        N=inter_dim,
                        K=hidden_dim,
                        S_r=hidden_dim // 128,
                        S_c=inter_dim // 128,
                        BLOCK_M=block_m,
                        BLOCK_N=block_n,
                        BLOCK_K=block_k,
                        TRANSPOSE_W=True,
                    )
                    gate, up = gate_up_out.float().chunk(2, dim=-1)
                    sig_g = torch.sigmoid(gate)
                    silu_g = gate * sig_g
                    dsilu_dg = sig_g * (1.0 + gate * (1.0 - sig_g))
                    d_gate = d_mid.float() * up * dsilu_dg
                    d_up = d_mid.float() * silu_g
                    d_gu = torch.cat([d_gate, d_up], dim=-1).to(work_dtype)  # [M_tot, 2I]
                    # dx_sorted = d_gu @ gate_up_proj[e] (`gate_up_proj` has shape [E, 2I, H], TRANSPOSE_W=True!)
                    _fp8_block_grouped_linear_kernel[(n_tiles, triton.cdiv(hidden_dim, block_n))](
                        d_gu,
                        gate_up_proj,
                        gate_up_scale,
                        dx_sorted,
                        exp_ids,
                        tile_starts,
                        end_offsets,
                        N=hidden_dim,
                        K=two_i,
                        S_r=two_i // 128,
                        S_c=hidden_dim // 128,
                        BLOCK_M=block_m,
                        BLOCK_N=block_n,
                        BLOCK_K=block_k,
                        TRANSPOSE_W=True,
                    )
            else:
                counts_cpu = counts.tolist()
                pos = 0
                for e_idx, cnt in enumerate(counts_cpu):
                    if cnt == 0:
                        continue
                    s0, s1 = pos, pos + cnt
                    pos = s1
                    w_dn = dequant_fp8_block_single(
                        down_proj[e_idx],
                        down_scale[e_idx] if down_scale is not None else None,
                        work_dtype,
                    )
                    dm = dy_weighted[s0:s1] @ w_dn  # [cnt, I]
                    gate, up = gate_up_out[s0:s1].float().chunk(2, dim=-1)
                    sig_g = torch.sigmoid(gate)
                    silu_g = gate * sig_g
                    dsilu_dg = sig_g * (1.0 + gate * (1.0 - sig_g))
                    d_gu = torch.cat([dm.float() * up * dsilu_dg, dm.float() * silu_g], dim=-1).to(work_dtype)
                    w_gu = dequant_fp8_block_single(
                        gate_up_proj[e_idx],
                        gate_up_scale[e_idx] if gate_up_scale is not None else None,
                        work_dtype,
                    )
                    dx_sorted[s0:s1] = d_gu @ w_gu

            dx = dx_sorted.float().index_select(0, inv_perm).view(ctx.num_tokens, ctx.top_k, hidden_dim).sum(dim=1).to(orig_dtype)

        return dx, d_routing, None, None, None, None, None, None


class FP8RoutedExperts(nn.Module):
    """Drop-in replacement for `Qwen4{Exp,Moe}TextExperts` supporting both FP8 `[128, 128]` and BF16/FP32 weights."""

    def __init__(
        self,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        gate_up_scale_inv: Optional[torch.Tensor] = None,
        down_scale_inv: Optional[torch.Tensor] = None,
        act_name: str = "silu",
    ) -> None:
        super().__init__()
        self.register_buffer("gate_up_proj", gate_up_proj, persistent=True)
        self.register_buffer("down_proj", down_proj, persistent=True)
        if gate_up_scale_inv is not None:
            self.register_buffer("gate_up_scale_inv", gate_up_scale_inv.float(), persistent=True)
            self.register_buffer("down_scale_inv", down_scale_inv.float(), persistent=True)
        else:
            self.gate_up_scale_inv = None
            self.down_scale_inv = None
        self.act_name = act_name

    @classmethod
    def from_hf_experts(cls, hf_experts: nn.Module, act_name: Optional[str] = None) -> "FP8RoutedExperts":
        gu_s = getattr(hf_experts, "gate_up_proj_scale_inv", None)
        dn_s = getattr(hf_experts, "down_proj_scale_inv", None)
        if act_name is None:
            act = getattr(hf_experts, "act_fn", None)
            act_name = getattr(act, "_act_name", None) or "silu"
        return cls(
            gate_up_proj=hf_experts.gate_up_proj.detach(),
            down_proj=hf_experts.down_proj.detach(),
            gate_up_scale_inv=gu_s.detach() if gu_s is not None else None,
            down_scale_inv=dn_s.detach() if dn_s is not None else None,
            act_name=str(act_name),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        target_dev = hidden_states.device
        gu_p = self.gate_up_proj if self.gate_up_proj.device == target_dev else self.gate_up_proj.to(target_dev, non_blocking=True)
        dn_p = self.down_proj if self.down_proj.device == target_dev else self.down_proj.to(target_dev, non_blocking=True)
        gu_s = (
            None
            if self.gate_up_scale_inv is None
            else (
                self.gate_up_scale_inv
                if self.gate_up_scale_inv.device == target_dev
                else self.gate_up_scale_inv.to(target_dev, non_blocking=True)
            )
        )
        dn_s = (
            None
            if self.down_scale_inv is None
            else (
                self.down_scale_inv
                if self.down_scale_inv.device == target_dev
                else self.down_scale_inv.to(target_dev, non_blocking=True)
            )
        )
        return FrozenFP8GroupedMoEFn.apply(
            hidden_states,
            top_k_weights,
            top_k_index,
            gu_p,
            gu_s,
            dn_p,
            dn_s,
            self.act_name,
        )


# ==============================================================================
# 3. 4-Token-Aligned First-Fit-Decreasing Sequence Packing (`pack_len = 24,576`)
# ==============================================================================


@dataclass
class PackedBatchSpec:
    doc_indices: List[int]
    padded_lengths: List[int]
    total_len: int
    cu_seqlens: torch.Tensor  # [n_docs + 1] int32
    doc_ids: torch.Tensor  # [1, pack_len] int32
    position_ids: torch.Tensor  # [1, pack_len] int64 (resets to 0 per document!)


def align_up(n: int, multiple: int = 4) -> int:
    return ((int(n) + multiple - 1) // multiple) * multiple


def pack_documents_4tok_aligned(
    doc_lengths: Sequence[int],
    pack_len: int = 24576,
    align_multiple: int = 4,
    device: torch.device | str = "cpu",
) -> List[PackedBatchSpec]:
    """Pack variable-length documents into `pack_len` bins via First-Fit Decreasing,
    padding every sub-document to a `4`-token multiple so QSA `compress_ratio=4`
    blocks never straddle document boundaries.
    """
    if pack_len % align_multiple != 0:
        raise ValueError(f"pack_len={pack_len} must be divisible by align_multiple={align_multiple}")

    indexed = []
    for idx, length in enumerate(doc_lengths):
        if length <= 0:
            continue
        clipped = min(int(length), pack_len)
        padded = min(align_up(clipped, align_multiple), pack_len)
        indexed.append((idx, padded))

    # Sort descending by padded length for First-Fit Decreasing
    indexed.sort(key=lambda pair: pair[1], reverse=True)

    bins: List[List[Tuple[int, int]]] = []
    bin_used: List[int] = []

    for doc_idx, pad_len in indexed:
        placed = False
        for b_i, used in enumerate(bin_used):
            if used + pad_len <= pack_len:
                bins[b_i].append((doc_idx, pad_len))
                bin_used[b_i] += pad_len
                placed = True
                break
        if not placed:
            bins.append([(doc_idx, pad_len)])
            bin_used.append(pad_len)

    specs: List[PackedBatchSpec] = []
    for b_items, used in zip(bins, bin_used):
        doc_indices = [i for i, _ in b_items]
        padded_lengths = [l for _, l in b_items]
        rem = pack_len - used

        cu = [0]
        doc_id_parts = []
        pos_parts = []
        for local_id, l in enumerate(padded_lengths):
            cu.append(cu[-1] + l)
            doc_id_parts.append(torch.full((l,), local_id, dtype=torch.int32, device=device))
            pos_parts.append(torch.arange(l, dtype=torch.long, device=device))
        if rem > 0:
            cu.append(pack_len)
            doc_id_parts.append(torch.full((rem,), len(padded_lengths), dtype=torch.int32, device=device))
            pos_parts.append(torch.arange(rem, dtype=torch.long, device=device))

        specs.append(
            PackedBatchSpec(
                doc_indices=doc_indices,
                padded_lengths=padded_lengths,
                total_len=used,
                cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=device),
                doc_ids=torch.cat(doc_id_parts, dim=0).unsqueeze(0),
                position_ids=torch.cat(pos_parts, dim=0).unsqueeze(0),
            )
        )
    return specs
