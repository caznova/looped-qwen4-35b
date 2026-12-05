"""CUDA-Graph & Tensor-Parallel (`TP=1, 2, 4`) safe pre-folded loop layers for `vLLM` (`qwen4_exp`).

All `(p_eff, r_eff)` pass/horizon gates are pre-folded into persistent fixed-address `register_buffer`
tensors. Calling `load_from_ckpt(...)` or `update_slices_(...)` performs in-place `.copy_()` updates
(`< 5 ms` across `168 MB`), allowing Stage 2 co-resident GSPO RLVR on `2x H200` to update the rollout
policy every step with **zero PCIe sleep/wake offloading and zero CUDA Graph recapture**!
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

RMS_EPS = 1e-6


def clamp_slot(idx: int, n_slots: int, max_trained_slot: Optional[int] = None) -> int:
    if n_slots <= 0:
        return 0
    cap = n_slots - 1
    if max_trained_slot is not None:
        cap = min(cap, int(max_trained_slot))
    env_cap = os.environ.get("VLLM_LOOPED_CLAMP_PASS_IDX", "").strip()
    if env_cap:
        cap = min(cap, int(env_cap))
    return max(0, min(int(idx), cap))


def rms_match_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    src_rms = torch.sqrt(torch.mean(src * src, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(ref * ref, dim=-1, keepdim=True) + eps)
    return src * (ref_rms / src_rms)


class GroupedOnePlusRMSNorm(nn.Module):
    """Exact match for `loop_math.GroupedRMSNorm` (`x * rsqrt(mean(x^2)+eps) * (1 + w)` per stream)."""

    def __init__(self, hc_count: int, hidden_size: int, eps: float = RMS_EPS) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.register_buffer("one_plus_w", torch.ones(self.hc_count, self.hidden_size, dtype=torch.float32))

    @torch.no_grad()
    def load_weight_(self, zero_centered_w: torch.Tensor) -> None:
        self.one_plus_w.copy_(1.0 + zero_centered_w.float())

    def forward(self, x4: torch.Tensor) -> torch.Tensor:
        xf = x4.float()
        inv_rms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps)
        return xf * inv_rms * self.one_plus_w


class PreFoldedFourStreamEntry(nn.Module):
    """Pre-folded 4-stream `WorkspaceEntry` for a fixed `(pass p, T)` slot — 100% CUDA-Graph safe."""

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        rank: int,
        *,
        s_hat_mode: str = "rms_match",
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), self.stream_dim)
        if s_hat_mode not in ("rms_match", "mul_ref_rms"):
            raise ValueError(f"Unsupported s_hat_mode={s_hat_mode!r}")
        self.s_hat_mode = str(s_hat_mode)
        self.norm_s = GroupedOnePlusRMSNorm(self.hc_count, self.hidden_size)
        self.norm_a = GroupedOnePlusRMSNorm(self.hc_count, self.hidden_size)
        self.register_buffer("entry_a_t", torch.zeros(2 * self.stream_dim, eff_rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(eff_rank, self.stream_dim, dtype=torch.float32))
        self.register_buffer("gs_tanh", torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("gm_eff", torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("rms_flag", torch.zeros(1, dtype=torch.float32))

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool = True,
        max_trained_slot: Optional[int] = None,
        delta_rms_match: bool = False,
    ) -> None:
        self.norm_s.load_weight_(tensors["workspace_entry.norm_s.weight"])
        self.norm_a.load_weight_(tensors["workspace_entry.norm_a.weight"])
        self.entry_a_t.copy_(tensors["workspace_entry.entry_a"].float().t().contiguous())
        self.entry_b_t.copy_(tensors["workspace_entry.entry_b"].float().t().contiguous())

        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass and "workspace_entry.g_state_pass" in tensors:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi = clamp_slot(p_idx, ns, max_trained_slot)
            ri = clamp_slot(rem_idx, ns, max_trained_slot)
            gs = gs + tensors["workspace_entry.g_state_pass"][pi].float() + tensors["workspace_entry.g_state_rem"][ri].float()
            gm = gm + tensors["workspace_entry.g_mix_pass"][pi].float() + tensors["workspace_entry.g_mix_rem"][ri].float()
        self.gs_tanh.copy_(torch.tanh(gs))
        self.gm_eff.copy_(torch.tanh(gm) if delta_rms_match else gm)
        self.rms_flag.fill_(1.0 if delta_rms_match else 0.0)

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = anchor.dtype
        prefix = anchor.shape[:-1]
        af = anchor.reshape(*prefix, self.hc_count, self.hidden_size).float()
        sf = s_prev.reshape(*prefix, self.hc_count, self.hidden_size).float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        if self.s_hat_mode == "mul_ref_rms":
            s_hat = ns * torch.sqrt(torch.mean(af * af, dim=-1, keepdim=True) + self.norm_s.eps)
        else:
            s_hat = rms_match_fp32(ns, af, eps=self.norm_s.eps)
        cat_flat = torch.cat([ns.flatten(-2), na.flatten(-2)], dim=-1)
        delta4 = ((cat_flat @ self.entry_a_t) @ self.entry_b_t).reshape_as(af)
        delta_matched = rms_match_fp32(delta4, af, eps=self.norm_s.eps)
        delta_eff = delta4 + self.rms_flag * (delta_matched - delta4)
        out4 = af + self.gs_tanh * (s_hat - af) + self.gm_eff * delta_eff
        return out4.flatten(-2).to(orig_dtype)


class PreFoldedGroupedCrossPassMixer(nn.Module):
    """Pre-folded 4-stream `GroupedCrossPassMixer` for `(pass p, layer lid)`."""

    def __init__(self, hc_count: int, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), self.stream_dim)
        self.norm = GroupedOnePlusRMSNorm(self.hc_count, self.hidden_size)
        self.register_buffer("mix_a_t", torch.zeros(self.stream_dim, eff_rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(eff_rank, self.stream_dim, dtype=torch.float32))
        self.register_buffer("g_eff", torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("dk_eff", torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("rms_flag", torch.zeros(1, dtype=torch.float32))

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        layer_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool = True,
        max_trained_slot: Optional[int] = None,
        delta_rms_match: bool = False,
    ) -> None:
        pfx = f"cross_pass_mixers.{layer_idx}."
        self.norm.load_weight_(tensors[f"{pfx}norm.weight"])
        self.mix_a_t.copy_(tensors[f"{pfx}mix_a"].float().t().contiguous())
        self.mix_b_t.copy_(tensors[f"{pfx}mix_b"].float().t().contiguous())

        g = tensors[f"{pfx}gamma"].float().clone()
        dk = tensors[f"{pfx}delta_kappa"].float().clone()
        if per_pass and f"{pfx}gamma_pass" in tensors:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi = clamp_slot(p_idx, ns, max_trained_slot)
            ri = clamp_slot(rem_idx, ns, max_trained_slot)
            g = g + tensors[f"{pfx}gamma_pass"][pi].float() + tensors[f"{pfx}gamma_rem"][ri].float()
            dk = dk + tensors[f"{pfx}dkappa_pass"][pi].float() + tensors[f"{pfx}dkappa_rem"][ri].float()
        self.g_eff.copy_(torch.tanh(g) if delta_rms_match else g)
        self.dk_eff.copy_(torch.tanh(dk) if delta_rms_match else dk)
        self.rms_flag.fill_(1.0 if delta_rms_match else 0.0)

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        prefix = x.shape[:-1]
        m4 = m_prev.reshape(*prefix, self.hc_count, self.hidden_size)
        u_flat = self.norm(m4).flatten(-2)
        delta4 = ((u_flat @ self.mix_a_t) @ self.mix_b_t).reshape_as(m4)
        x4 = x.reshape(*prefix, self.hc_count, self.hidden_size).float()
        delta_matched = rms_match_fp32(delta4, x4, eps=self.norm.eps)
        delta_eff = delta4 + self.rms_flag * (delta_matched - delta4)
        out4 = x4 + self.dk_eff * x4 + self.g_eff * delta_eff
        return out4.flatten(-2).to(orig_dtype)


@torch.no_grad()
def fold_lora_pair_tp(
    tensors: Dict[str, torch.Tensor],
    key_prefix: str,
    *,
    lora_alpha: float = 32.0,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    per_pass: bool = True,
    max_trained_slot: Optional[int] = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    shard_mode: str = "none",  # "none" | "col" (split out_dim) | "row" (split in_dim; divide B by tp_size? No: RowParallel all-reduces sum over ranks, so split A along in_dim and keep full B -> sum_r (x_r @ A_r^T) @ B^T == (x @ A^T) @ B^T!)
    dtype: torch.dtype = torch.bfloat16,
    col_blocks: Optional[Sequence[int]] = None,
    num_heads: Optional[int] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fold `(lora_a, lora_b, pass_delta, rem_delta)` into `(a_t [in_local, r], b_eff_t [r, out_local])`.

    Exact Tensor-Parallel math:
      * `shard_mode="col"` (`ColumnParallelLinear`): input `x` is replicated, output `y` is sharded
        along `out_dim` -> keep full `A`, slice `B` `[out_start:out_end, :]`!
      * `shard_mode="row"` (`RowParallelLinear` with `reduce_results=True`): input `x_r` is sharded
        along `in_dim`, and `self.base(x_r)` already runs `tensor_model_parallel_all_reduce`!
        Wait: if `SlicedLoRALinear` adds `(x_r @ A_r^T) @ B^T` *after* `self.base(x_r)`'s all-reduce,
        each rank only holds `x_r`, so adding `(x_r @ A_r^T) @ B^T` without an all-reduce would NOT sum across ranks!
        Therefore for `shard_mode="row"` with `tp_size > 1`, `SlicedLoRALinear` all-reduces the tiny `[N, r]`
        intermediate `h_r = x_r @ A_r^T` (`2 * N * 16` bytes!) BEFORE multiplying by full `B^T`!
    """
    ka = f"{key_prefix}.lora_a"
    kb = f"{key_prefix}.lora_b"
    if ka not in tensors or kb not in tensors:
        return None

    a = tensors[ka].float()  # [r, in_dim]
    b = tensors[kb].float()  # [out_dim, r]
    rank = a.shape[0]
    scale = (float(lora_alpha) / float(rank)) if (rank > 0 and lora_alpha > 0.0) else 1.0
    gate = torch.ones(rank, dtype=torch.float32)

    kp = f"{key_prefix}.pass_delta"
    kr = f"{key_prefix}.rem_delta"
    if per_pass and p_idx is not None and rem_idx is not None and kp in tensors and kr in tensors:
        ns = tensors[kp].shape[0]
        pi = clamp_slot(p_idx, ns, max_trained_slot)
        ri = clamp_slot(rem_idx, ns, max_trained_slot)
        gate = gate + tensors[kp][pi].float() + tensors[kr][ri].float()

    b_eff = b * (gate.unsqueeze(0) * scale)

    if tp_size > 1:
        if shard_mode == "col":
            if num_heads is not None and int(num_heads) < tp_size:
                nh = int(num_heads)
                if tp_size % nh != 0 or b_eff.shape[0] % nh != 0:
                    raise ValueError(
                        f"{key_prefix}: cannot replicate {nh} KV heads across tp_size={tp_size} (rows={b_eff.shape[0]})"
                    )
                head_dim = b_eff.shape[0] // nh
                replicas = tp_size // nh
                kv_idx = tp_rank // replicas
                b_eff = b_eff[kv_idx * head_dim : (kv_idx + 1) * head_dim, :]
            else:
                # A fused projection ([Q | K | V]) is sharded per sub-projection, never as one flat block: rank r
                # owns [Q_r | K_r | V_r]. Slice each block of B separately and re-concatenate in the same order.
                blocks = tuple(int(n) for n in col_blocks) if col_blocks else (int(b_eff.shape[0]),)
                if sum(blocks) != int(b_eff.shape[0]):
                    raise ValueError(f"{key_prefix}: col_blocks={blocks} do not sum to {b_eff.shape[0]} LoRA-B rows")
                parts, off = [], 0
                for n in blocks:
                    if n % tp_size != 0:
                        raise ValueError(f"{key_prefix}: block size {n} not divisible by tp_size={tp_size}")
                    per = n // tp_size
                    parts.append(b_eff[off + tp_rank * per : off + (tp_rank + 1) * per, :])
                    off += n
                b_eff = torch.cat(parts, dim=0)
        elif shard_mode == "row":
            if a.shape[1] % tp_size != 0:
                raise ValueError(f"{key_prefix}: in_dim={a.shape[1]} not divisible by tp_size={tp_size}")
            per = a.shape[1] // tp_size
            a = a[:, tp_rank * per : (tp_rank + 1) * per]

    a_t = a.t().contiguous()
    b_t = b_eff.t().contiguous()
    if dtype != torch.float32:
        a_t = a_t.to(dtype)
        b_t = b_t.to(dtype)
    return a_t, b_t


def _infer_linear_dims(base: nn.Module) -> Tuple[Optional[int], Optional[int]]:
    """Infer rank-local `(in_features, out_features)` seen by `base.forward(x)`."""
    in_dim: Optional[int] = None
    input_is_parallel = bool(getattr(base, "input_is_parallel", True))
    in_attrs = (
        ("in_features", "input_size_per_partition", "input_size")
        if input_is_parallel
        else ("in_features", "input_size", "input_size_per_partition")
    )
    for attr in in_attrs:
        val = getattr(base, attr, None)
        if isinstance(val, int) and val > 0:
            in_dim = int(val)
            break

    out_dim: Optional[int] = None
    gather_output = bool(getattr(base, "gather_output", False))
    if gather_output:
        for attr in ("out_features", "output_size"):
            val = getattr(base, attr, None)
            if isinstance(val, int) and val > 0:
                out_dim = int(val)
                break
        if out_dim is None:
            out_sizes = getattr(base, "output_sizes", None)
            if out_sizes is not None:
                total = sum(int(x) for x in out_sizes)
                if total > 0:
                    out_dim = total
    else:
        for attr in ("out_features", "output_size_per_partition"):
            val = getattr(base, attr, None)
            if isinstance(val, int) and val > 0:
                out_dim = int(val)
                break
        if out_dim is None:
            part_sizes = getattr(base, "output_partition_sizes", None)
            if part_sizes is not None:
                total = sum(int(x) for x in part_sizes)
                if total > 0:
                    out_dim = total
        if out_dim is None:
            val = getattr(base, "output_size", None)
            if isinstance(val, int) and val > 0:
                out_dim = int(val)
        if out_dim is None:
            out_sizes = getattr(base, "output_sizes", None)
            if out_sizes is not None:
                total = sum(int(x) for x in out_sizes)
                if total > 0:
                    out_dim = total

    if (in_dim is None or out_dim is None) and getattr(base, "quant_method", None) is None:
        weight = getattr(base, "weight", None)
        fp8_dtypes = tuple(
            dt
            for dt in (
                getattr(torch, "float8_e4m3fn", None),
                getattr(torch, "float8_e4m3fnuz", None),
                getattr(torch, "float8_e5m2", None),
                getattr(torch, "float8_e5m2fnuz", None),
            )
            if dt is not None
        )
        if (
            isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.is_floating_point()
            and weight.dtype not in fp8_dtypes
        ):
            if out_dim is None and weight.shape[0] > 0:
                out_dim = int(weight.shape[0])
            if in_dim is None and weight.shape[1] > 0:
                in_dim = int(weight.shape[1])
    return in_dim, out_dim


_MAX_FUSED_ZERO_PAD_BYTES = 4 * 1024 * 1024


def _lora_mm_addmm(
    out: torch.Tensor,
    x: torch.Tensor,
    a_t: torch.Tensor,
    b_t: torch.Tensor,
    *,
    all_reduce_rank_hidden: bool = False,
) -> torch.Tensor:
    """2-kernel Tensor-Core `out + (x @ a_t) @ b_t` with zero `.clone()` and zero casts."""
    if out.numel() == 0 or a_t.shape[1] == 0:
        return out
    x_in = x if x.dtype == a_t.dtype else x.to(a_t.dtype)
    x_2d = x_in.reshape(-1, a_t.shape[0])
    if not (
        x_2d.is_contiguous()
        or (x_2d.stride(-1) == 1 and (x_2d.shape[0] <= 1 or x_2d.stride(0) >= x_2d.shape[1]))
    ):
        x_2d = x_2d.contiguous()
    mid = torch.mm(x_2d, a_t)
    if all_reduce_rank_hidden:
        from vllm.distributed import tensor_model_parallel_all_reduce

        mid = tensor_model_parallel_all_reduce(mid)
    out_dim = b_t.shape[1]
    if out.device.type != "cpu" and out.dtype == a_t.dtype and out.is_contiguous():
        return torch.addmm(out.view(-1, out_dim), mid, b_t).view(out.shape)
    delta = torch.mm(mid, b_t).view(out.shape)
    if delta.dtype == out.dtype:
        return out + delta
    return (out.to(torch.float32) + delta.to(torch.float32)).to(out.dtype)


class SlicedLoRALinear(nn.Module):
    """Wraps a frozen `vLLM` linear (`ColumnParallel`, `MergedColumnParallel`, `QKVParallel`, `RowParallel`)
    and adds pre-folded BF16 low-rank deltas onto exact output column slices `[start:end]`.

    Multi-slice and partial-slice projections (`in_proj_qkvz`, `in_proj_qkv`, `in_proj_ba`, `qkv_proj`,
    `gate_up_proj`) are pre-packed into fixed-address rank-concatenated / block-diagonal
    `(_fused_a_t, _fused_b_t)` buffers so `forward` executes in 2 Tensor-Core GEMMs
    (`torch.mm` + `torch.addmm`) with zero `.clone()` copies, while preserving `a_t_*`/`b_t_*`
    `data_ptr()` invariance across hot-reloads and supporting `TP > 1` rank-`r` all-reduce.
    """

    @staticmethod
    def validate_base_slices(
        base: nn.Module,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> None:
        in_dim, out_dim = _infer_linear_dims(base)
        parsed_ranges: List[Tuple[int, int]] = []
        seen: set[Tuple[int, int]] = set()
        for start, end, a_t, b_t in slices:
            s_i, e_i = int(start), int(end)
            if s_i < 0 or s_i >= e_i:
                raise ValueError(f"Invalid slice range ({s_i}, {e_i}); expected 0 <= start < end")
            rng = (s_i, e_i)
            if rng in seen:
                raise ValueError(f"Duplicate slice range {rng} in SlicedLoRALinear")
            seen.add(rng)
            parsed_ranges.append(rng)
            if a_t.ndim != 2 or b_t.ndim != 2:
                raise ValueError(
                    f"LoRA slice tensors for {rng} must be 2D, got {tuple(a_t.shape)} and {tuple(b_t.shape)}"
                )
            if a_t.shape[1] != b_t.shape[0]:
                raise ValueError(
                    f"LoRA rank mismatch for {rng}: a_t={tuple(a_t.shape)} vs b_t={tuple(b_t.shape)}"
                )
            width = e_i - s_i
            if b_t.shape[1] != width:
                raise ValueError(
                    f"Slice output width mismatch for {rng}: expected {width}, got b_t={tuple(b_t.shape)}"
                )
            if in_dim is not None and a_t.shape[0] != in_dim:
                raise ValueError(
                    f"Slice input feature mismatch for {rng}: expected {in_dim}, got a_t={tuple(a_t.shape)}"
                )
            if out_dim is not None and e_i > out_dim:
                raise ValueError(f"Slice range {rng} exceeds base output dimension {out_dim}")
        parsed_ranges.sort()
        for prev_rng, cur_rng in zip(parsed_ranges, parsed_ranges[1:]):
            if prev_rng[1] > cur_rng[0]:
                raise ValueError(f"Overlapping slice ranges {prev_rng} and {cur_rng}")

    def __init__(
        self,
        base: nn.Module,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        fp32_eval: bool = False,
        all_reduce_rank_hidden: bool = False,
    ) -> None:
        super().__init__()
        self.validate_base_slices(base, slices)
        self.base = base
        self.fp32_eval = bool(fp32_eval)
        self.all_reduce_rank_hidden = bool(all_reduce_rank_hidden)
        self.requires_unquantized_input = True
        self._ranges: List[Tuple[int, int]] = []
        self._rank_offsets: List[Tuple[int, int]] = []
        r_cursor = 0
        for idx, (start, end, a_t, b_t) in enumerate(slices):
            self._ranges.append((int(start), int(end)))
            r_i = int(a_t.shape[1])
            self._rank_offsets.append((r_cursor, r_cursor + r_i))
            r_cursor += r_i
            self.register_buffer(f"a_t_{idx}", a_t.contiguous())
            self.register_buffer(f"b_t_{idx}", b_t.contiguous())
        self._n_slices = len(self._ranges)
        self._total_rank = r_cursor
        self._has_fused = False

        if self._n_slices > 0 and r_cursor > 0:
            _in_dim, inferred_out_dim = _infer_linear_dims(base)
            sorted_ranges = sorted(self._ranges)
            if (
                inferred_out_dim is None
                and self._n_slices >= 2
                and sorted_ranges[0][0] == 0
                and all(a[1] == b[0] for a, b in zip(sorted_ranges, sorted_ranges[1:]))
            ):
                inferred_out_dim = sorted_ranges[-1][1]
            is_single_full = (
                self._n_slices == 1
                and inferred_out_dim is not None
                and self._ranges[0] == (0, inferred_out_dim)
            )
            if not is_single_full and inferred_out_dim is not None:
                a0 = getattr(self, "a_t_0")
                b0 = getattr(self, "b_t_0")
                in0, dt0, dev0 = int(a0.shape[0]), a0.dtype, a0.device
                max_end = max(e for _, e in self._ranges)
                active_elems = sum(
                    (e - s) * (r1 - r0)
                    for (s, e), (r0, r1) in zip(self._ranges, self._rank_offsets)
                )
                zero_bytes = max(0, r_cursor * inferred_out_dim - active_elems) * a0.element_size()
                uniform = (
                    max_end <= inferred_out_dim
                    and zero_bytes <= _MAX_FUSED_ZERO_PAD_BYTES
                    and all(
                        getattr(self, f"a_t_{i}").shape[0] == in0
                        and getattr(self, f"a_t_{i}").dtype == dt0
                        and getattr(self, f"b_t_{i}").dtype == dt0
                        and getattr(self, f"a_t_{i}").device == dev0
                        and getattr(self, f"b_t_{i}").device == dev0
                        for i in range(self._n_slices)
                    )
                )
                if uniform and b0.dtype == dt0 and b0.device == dev0:
                    self.register_buffer(
                        "_fused_a_t",
                        torch.empty((in0, r_cursor), dtype=dt0, device=dev0),
                        persistent=False,
                    )
                    self.register_buffer(
                        "_fused_b_t",
                        torch.zeros((r_cursor, inferred_out_dim), dtype=dt0, device=dev0),
                        persistent=False,
                    )
                    self._has_fused = True
                    if not self._fused_b_t.is_meta:
                        self._sync_fused_buffers_()
                    self.register_load_state_dict_post_hook(
                        lambda mod, _incompat: mod._sync_fused_buffers_()
                    )

    def _apply(self, fn, recurse: bool = True):
        was_meta = bool(getattr(self, "_has_fused", False) and self._fused_b_t.is_meta)
        ret = super()._apply(fn, recurse=recurse)
        if getattr(self, "_has_fused", False) and not self._fused_b_t.is_meta:
            if was_meta:
                for idx in range(self._n_slices):
                    getattr(self, f"a_t_{idx}").zero_()
                    getattr(self, f"b_t_{idx}").zero_()
            self._sync_fused_buffers_()
        return ret

    @torch.no_grad()
    def _sync_fused_buffers_(self) -> None:
        if not self._has_fused or self._fused_b_t.is_meta:
            return
        self._fused_b_t.zero_()
        for idx, ((s0, s1), (r0, r1)) in enumerate(zip(self._ranges, self._rank_offsets)):
            self._fused_a_t[:, r0:r1].copy_(getattr(self, f"a_t_{idx}"))
            self._fused_b_t[r0:r1, s0:s1].copy_(getattr(self, f"b_t_{idx}"))

    @torch.no_grad()
    def zero_slices_(self) -> None:
        for idx in range(self._n_slices):
            getattr(self, f"a_t_{idx}").zero_()
            getattr(self, f"b_t_{idx}").zero_()
        if self._has_fused:
            self._fused_a_t.zero_()
            self._fused_b_t.zero_()

    def validate_slices(
        self,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        allow_partial: bool = False,
    ) -> None:
        if not allow_partial and len(slices) != self._n_slices:
            raise ValueError(f"Slice count changed ({len(slices)} != {self._n_slices}); rebuild module instead.")
        range_to_idx = {rng: idx for idx, rng in enumerate(self._ranges)}
        seen: set[Tuple[int, int]] = set()
        for start, end, a_t, b_t in slices:
            rng = (int(start), int(end))
            if rng in seen:
                raise ValueError(f"Duplicate slice range {rng} in update_slices_")
            seen.add(rng)
            if rng not in range_to_idx:
                raise ValueError(f"Slice range {rng} not in pre-allocated topology {self._ranges}")
            idx = range_to_idx[rng]
            buf_a = getattr(self, f"a_t_{idx}")
            buf_b = getattr(self, f"b_t_{idx}")
            if tuple(buf_a.shape) != tuple(a_t.shape) or tuple(buf_b.shape) != tuple(b_t.shape):
                raise ValueError(
                    f"Slice shape mismatch for {rng}: expected ({tuple(buf_a.shape)}, {tuple(buf_b.shape)}), "
                    f"got ({tuple(a_t.shape)}, {tuple(b_t.shape)})"
                )

    @torch.no_grad()
    def update_slices_(
        self,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        allow_partial: bool = False,
    ) -> None:
        self.validate_slices(slices, allow_partial=allow_partial)
        range_to_idx = {rng: idx for idx, rng in enumerate(self._ranges)}
        if allow_partial:
            self.zero_slices_()
        for start, end, a_t, b_t in slices:
            idx = range_to_idx[(int(start), int(end))]
            buf_a = getattr(self, f"a_t_{idx}")
            buf_b = getattr(self, f"b_t_{idx}")
            buf_a.copy_(a_t.to(device=buf_a.device, dtype=buf_a.dtype))
            buf_b.copy_(b_t.to(device=buf_b.device, dtype=buf_b.dtype))
        self._sync_fused_buffers_()

    def forward(self, x: torch.Tensor):
        base_ret = self.base(x)
        if isinstance(base_ret, tuple):
            y, bias = base_ret
            is_tuple = True
        else:
            y, bias = base_ret, None
            is_tuple = False

        if self._n_slices == 0 or self._total_rank == 0 or y.numel() == 0:
            return (y, bias) if is_tuple else y

        if not self.fp32_eval:
            if self._n_slices == 1 and self._ranges[0] == (0, y.shape[-1]):
                y_out = _lora_mm_addmm(
                    y,
                    x,
                    getattr(self, "a_t_0"),
                    getattr(self, "b_t_0"),
                    all_reduce_rank_hidden=self.all_reduce_rank_hidden,
                )
                return (y_out, bias) if is_tuple else y_out
            if self._has_fused and y.shape[-1] == self._fused_b_t.shape[1]:
                y_out = _lora_mm_addmm(
                    y,
                    x,
                    self._fused_a_t,
                    self._fused_b_t,
                    all_reduce_rank_hidden=self.all_reduce_rank_hidden,
                )
                return (y_out, bias) if is_tuple else y_out

        # Fallback path (`fp32_eval=True` or dynamic mock base with unknown output width)
        y_out = y.clone() if self._n_slices > 1 or self._ranges[0] != (0, y.shape[-1]) else y

        for idx, (s0, s1) in enumerate(self._ranges):
            a_t = getattr(self, f"a_t_{idx}")
            b_t = getattr(self, f"b_t_{idx}")
            x_in = x.float() if self.fp32_eval else x.to(a_t.dtype)
            h = x_in @ a_t.float() if self.fp32_eval else x_in @ a_t
            if self.all_reduce_rank_hidden:
                from vllm.distributed import tensor_model_parallel_all_reduce

                h = tensor_model_parallel_all_reduce(h)
            delta = (h @ (b_t.float() if self.fp32_eval else b_t)).to(y.dtype)
            if s0 == 0 and s1 == y.shape[-1] and self._n_slices == 1:
                y_out = y + delta
            else:
                y_out[..., s0:s1] = y_out[..., s0:s1] + delta

        return (y_out, bias) if is_tuple else y_out

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "quant_method":
                raise AttributeError(name)
            return getattr(self.base, name)


class SlicedTopKRouter(nn.Module):
    """Pre-folded LoRA wrapper around HuggingFace `Qwen4ExpTextTopKRouter` (`mlp.gate`)."""

    def __init__(self, base_router: nn.Module, lora_linear: SlicedLoRALinear) -> None:
        super().__init__()
        self.base_router = base_router
        self.lora_linear = lora_linear

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = hidden_states.reshape(-1, self.base_router.hidden_dim)
        router_logits = self.lora_linear(hidden_states)
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.base_router.top_k, dim=-1)
        if self.base_router.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        router_scores = router_top_value.to(router_logits.dtype)
        return router_logits, router_scores, router_indices
