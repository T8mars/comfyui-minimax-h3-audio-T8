"""
Fused Triton kernels for VSA compress (block mean) and topk mask/index construction.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _fused_block_mean_kernel(
    X_ptr,
    Out_ptr,
    VBS_ptr,
    stride_x_bh,
    stride_x_seq,
    stride_o_bh,
    stride_o_blk,
    num_blocks,
    BLOCK_ELEMENTS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    OUTPUT_DTYPE: tl.constexpr,
):
    block_idx = tl.program_id(0).to(tl.int64)
    bh_idx = tl.program_id(1).to(tl.int64)

    if block_idx >= num_blocks:
        return

    vbs = tl.load(VBS_ptr + block_idx).to(tl.float32)
    x_base = X_ptr + bh_idx * stride_x_bh + block_idx * BLOCK_ELEMENTS * stride_x_seq

    row_offsets = tl.arange(0, BLOCK_ELEMENTS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    offsets = row_offsets[:, None] * stride_x_seq + dim_offsets[None, :]
    block_data = tl.load(x_base + offsets).to(tl.float32)
    acc = tl.sum(block_data, axis=0) / vbs

    out_base = Out_ptr + bh_idx * stride_o_bh + block_idx * stride_o_blk + dim_offsets
    tl.store(out_base, acc.to(OUTPUT_DTYPE))


_TORCH_TO_TRITON_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


def fused_block_mean(
    x: torch.Tensor,
    variable_block_sizes: torch.Tensor,
    block_elements: int,
) -> torch.Tensor:
    B, H, seq_len, D = x.shape
    num_blocks = seq_len // block_elements
    assert seq_len % block_elements == 0

    x = x.contiguous()
    out = torch.empty(B, H, num_blocks, D, dtype=x.dtype, device=x.device)

    x_flat = x.view(B * H, seq_len, D)
    out_flat = out.view(B * H, num_blocks, D)

    grid = (num_blocks, B * H)
    _fused_block_mean_kernel[grid](
        x_flat,
        out_flat,
        variable_block_sizes,
        x_flat.stride(0),
        x_flat.stride(1),
        out_flat.stride(0),
        out_flat.stride(1),
        num_blocks,
        BLOCK_ELEMENTS=block_elements,
        HEAD_DIM=D,
        OUTPUT_DTYPE=_TORCH_TO_TRITON_DTYPE[x.dtype],
    )
    return out


@triton.jit
def _topk_bf16_compact_kernel(
    SCORES,
    VBS,
    OUT_IDX,
    s_bh,
    s_q,
    o_bh,
    o_q,
    kv_blocks,
    topk,
    PACK_VBS: tl.constexpr,
    KV_BLOCK_SIZE: tl.constexpr,
):
    """Exact 16-bit ordered-integer radix bisection for BF16 scores.

    Emits compact [B*H, Q, topk] ascending int32 indices (or (kv_idx << 8) | vbs
    when PACK_VBS=True), saving 10x index VRAM at 90% sparsity and halving
    bisection iterations compared to 32-step FP32 search.
    """
    q_idx = tl.program_id(0).to(tl.int64)
    bh_idx = tl.program_id(1).to(tl.int64)

    cols = tl.arange(0, KV_BLOCK_SIZE)
    valid = cols < kv_blocks
    raw = tl.load(
        SCORES + bh_idx * s_bh + q_idx * s_q + cols,
        mask=valid,
        other=-float("inf"),
    )
    bits = raw.to(tl.uint16, bitcast=True).to(tl.int32)
    ordered = tl.where((bits & 0x8000) != 0, (~bits) & 0xFFFF, bits ^ 0x8000)
    ordered = tl.where(valid, ordered, -1)

    tau = 0
    for bit in tl.static_range(15, -1, -1):
        cand = tau | (1 << bit)
        cnt = tl.sum((ordered >= cand).to(tl.int32), axis=0)
        tau = tl.where(cnt >= topk, cand, tau)

    above = ordered > tau
    at_eq = ordered == tau
    n_above = tl.sum(above.to(tl.int32), axis=0)
    need_eq = topk - n_above
    eq_rank = tl.cumsum(at_eq.to(tl.int32), axis=0)
    keep = valid & (above | (at_eq & (eq_rank <= need_eq)))

    rank = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    if PACK_VBS:
        vbs = tl.load(VBS + cols, mask=valid, other=64).to(tl.int32)
        val = (cols << 8) | vbs
    else:
        val = cols
    tl.store(OUT_IDX + bh_idx * o_bh + q_idx * o_q + rank, val, mask=keep)


@triton.jit
def _fused_topk_mask_kernel(
    Scores_ptr,
    Mask_ptr,
    Counts_ptr,
    stride_s_bh,
    stride_s_q,
    stride_s_kv,
    stride_m_bh,
    stride_m_q,
    stride_m_kv,
    kv_blocks,
    topk,
    EMIT_INDICES: tl.constexpr,
    KV_BLOCK_SIZE: tl.constexpr,
):
    q_idx = tl.program_id(0).to(tl.int64)
    bh_idx = tl.program_id(1).to(tl.int64)

    kv_offsets = tl.arange(0, KV_BLOCK_SIZE)
    score_base = Scores_ptr + bh_idx * stride_s_bh + q_idx * stride_s_q
    mask_base = Mask_ptr + bh_idx * stride_m_bh + q_idx * stride_m_q

    valid_mask = kv_offsets < kv_blocks
    scores = tl.load(score_base + kv_offsets * stride_s_kv, mask=valid_mask, other=-float("inf"))
    scores_f32 = scores.to(tl.float32)

    finite_mask = valid_mask & (scores_f32 > float("-inf"))
    lo = tl.min(tl.where(finite_mask, scores_f32, float("inf")), axis=0)
    hi = tl.max(tl.where(valid_mask, scores_f32, float("-inf")), axis=0)
    lo = tl.minimum(lo, hi)

    for _i in range(32):
        mid = (lo + hi) * 0.5
        count_ge = tl.sum(((scores_f32 >= mid) & valid_mask).to(tl.int32), axis=0)
        lo = tl.where(count_ge >= topk, mid, lo)
        hi = tl.where(count_ge >= topk, hi, mid)

    threshold = lo
    above_threshold = scores_f32 > threshold
    at_threshold = scores_f32 == threshold
    n_above = tl.sum(above_threshold.to(tl.int32), axis=0)
    n_needed_at_thresh = topk - n_above

    at_thresh_cumsum = tl.cumsum(at_threshold.to(tl.int32), axis=0)
    at_thresh_selected = at_threshold & (at_thresh_cumsum <= n_needed_at_thresh)

    final_mask = above_threshold | at_thresh_selected

    if EMIT_INDICES:
        selected = (final_mask & valid_mask).to(tl.int32)
        rank = tl.cumsum(selected, 0)
        tl.store(mask_base + rank - 1, kv_offsets, valid_mask & final_mask)
        tl.store(Counts_ptr + bh_idx * tl.num_programs(0) + q_idx, topk)
    else:
        tl.store(mask_base + kv_offsets * stride_m_kv, final_mask, mask=valid_mask)


MAX_KV_BLOCK_SIZE = 4096


def _pytorch_topk_mask_fallback(
    scores: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    topk_idx = torch.topk(scores, topk, dim=-1).indices
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, topk_idx, True)


def fused_topk_mask(
    scores: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    B, H, q_blocks, kv_blocks = scores.shape
    topk = min(topk, kv_blocks)

    KV_BLOCK_SIZE = triton.next_power_of_2(kv_blocks)
    if KV_BLOCK_SIZE > MAX_KV_BLOCK_SIZE:
        logger.debug(
            "fused_topk_mask: kv_blocks=%d exceeds Triton limit %d, falling back to PyTorch topk",
            kv_blocks,
            MAX_KV_BLOCK_SIZE,
        )
        return _pytorch_topk_mask_fallback(scores, topk)

    mask = torch.zeros(B, H, q_blocks, kv_blocks, dtype=torch.bool, device=scores.device)
    scores_flat = scores.contiguous().view(B * H, q_blocks, kv_blocks)
    mask_flat = mask.view(B * H, q_blocks, kv_blocks)

    _fused_topk_mask_kernel[(q_blocks, B * H)](
        scores_flat,
        mask_flat,
        mask_flat,
        scores_flat.stride(0),
        scores_flat.stride(1),
        scores_flat.stride(2),
        mask_flat.stride(0),
        mask_flat.stride(1),
        mask_flat.stride(2),
        kv_blocks=kv_blocks,
        topk=topk,
        EMIT_INDICES=False,
        KV_BLOCK_SIZE=KV_BLOCK_SIZE,
    )
    return mask


def sparse_block_indices(scores, topk, *, vbs=None):
    """Return compact [B, H, Q, topk] selected ascending indices (and optional packed vbs)."""
    from .index import map_to_index

    b, h, q, width = scores.shape
    topk = min(topk, width)
    kv_bs = triton.next_power_of_2(width)
    if kv_bs <= MAX_KV_BLOCK_SIZE and scores.dtype == torch.bfloat16:
        rows = scores.contiguous().view(b * h, q, width)
        pack_vbs = vbs is not None and width < (1 << 23)
        indices = torch.empty((b, h, q, topk), dtype=torch.int32, device=scores.device)
        idx_flat = indices.view(b * h, q, topk)
        num_warps = 8 if kv_bs >= 2048 else 4
        _topk_bf16_compact_kernel[(q, b * h)](
            rows,
            vbs if pack_vbs else indices,
            idx_flat,
            rows.stride(0),
            rows.stride(1),
            idx_flat.stride(0),
            idx_flat.stride(1),
            width,
            topk,
            PACK_VBS=pack_vbs,
            KV_BLOCK_SIZE=kv_bs,
            num_warps=num_warps,
        )
        return indices, topk, pack_vbs

    if kv_bs > MAX_KV_BLOCK_SIZE:
        idx_full, counts = map_to_index(fused_topk_mask(scores, topk))
        indices = idx_full[..., :topk].contiguous()
        if vbs is not None and width < (1 << 23):
            return (indices << 8) | vbs[indices], topk, True
        return indices, counts, False

    rows = scores.contiguous().view(b * h, q, width)
    indices = torch.empty((b, h, q, topk), dtype=torch.int32, device=scores.device)
    idx_flat = indices.view(b * h, q, topk)
    counts = torch.empty((b, h, q), dtype=torch.int32, device=scores.device)
    _fused_topk_mask_kernel[(q, b * h)](
        rows,
        idx_flat,
        counts,
        *rows.stride(),
        *idx_flat.stride(),
        kv_blocks=width,
        topk=topk,
        EMIT_INDICES=True,
        KV_BLOCK_SIZE=kv_bs,
    )
    return indices, counts, False
