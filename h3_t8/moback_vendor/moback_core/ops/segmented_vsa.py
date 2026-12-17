"""Segment-aware packing around native FastVideo VSA (4x4x4 tiles) with exact pure-PyTorch fallback.

Q/K have already received the model's original RoPE before entering this module.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import torch
import torch.nn.functional as F

from ._triton import use_triton


@dataclass(frozen=True)
class VSALayout:
    order: torch.Tensor
    padded_positions: torch.Tensor
    restore: torch.Tensor
    block_sizes: torch.Tensor
    source: torch.Tensor
    segment_shapes: tuple = ()


@lru_cache(maxsize=8)
def build_vsa_layout(segment_shapes, device):
    """Each shape is an independent (T,H,W) grid, including each ref image."""
    order, positions, sizes = [], [], []
    offset = 0
    # Build integer metadata on CPU; transfer only the completed arrays.
    for time, height, width in segment_shapes:
        if min(time, height, width) <= 0:
            raise ValueError("VSA segments must be nonempty grids")
        grid = torch.arange(time * height * width).reshape(time, height, width) + offset
        for t in range(0, time, 4):
            for h in range(0, height, 4):
                for w in range(0, width, 4):
                    block = grid[t : t + 4, h : h + 4, w : w + 4].flatten()
                    positions.append(torch.arange(block.numel()) + len(sizes) * 64)
                    order.append(block)
                    sizes.append(block.numel())
        offset += time * height * width
    order = torch.cat(order).to(device)
    positions = torch.cat(positions).to(device)
    source = torch.full((len(sizes) * 64,), -1, dtype=torch.int32, device=device)
    source[positions] = order.to(torch.int32)
    return VSALayout(
        order,
        positions,
        positions[torch.argsort(order)],
        torch.tensor(sizes, dtype=torch.int32, device=device),
        source,
        tuple(segment_shapes),
    )


def head_limit(batch, head_dim, layout):
    # All packed layout and sparse attention kernels use 64-bit pointer offsets.
    return 1 << 20


def segmented_vsa(q, k, v, gate, layout, sparsity):
    """Validated fused default; input [batch, sequence, local_heads, head_dim]."""
    return segmented_vsa_fused(q, k, v, gate, layout, sparsity)


def segmented_vsa_fused(q, k, v, gate, layout, sparsity):
    """Same native VSA, with fused layout transforms and output merge."""
    if not 0 <= sparsity < 1:
        raise ValueError("VSA sparsity must be in [0, 1)")
    if q.shape[1] != layout.order.numel():
        raise ValueError("VSA layout does not match sequence length")
    if use_triton(q):
        if q.shape[-1] not in (64, 128):
            raise ValueError("Native Triton VSA requires head dim 64/128")
        if any(x.dtype != torch.bfloat16 for x in (q, k, v, gate)):
            raise ValueError("Native Triton VSA requires BF16 inputs")
    from .vsa_layout import merge, pack_mean

    packed, means = zip(*(pack_mean(x, layout) for x in (q, k, v)))
    fine, coarse = attend_packed(packed, means, layout, sparsity)
    return merge(fine, coarse, gate, layout.source, layout.restore)


def _attend_packed_pytorch(packed, means, layout, sparsity):
    """Exact pure-PyTorch block-sparse VSA fallback (Windows / non-Triton / CPU compatible).

    Preserves the exact 4x4x4 top-k block selection, variable block size padding mask,
    and coarse branch semantics of the FastVideo Triton kernel with bounded VRAM usage.
    """
    pq, pk, pv = packed
    b, h, p, d = pq.shape
    num_blocks = layout.block_sizes.numel()

    scores = torch.matmul(means[0], means[1].transpose(-2, -1))
    scores.mul_(d**-0.5)
    topk = max(1, min(math.ceil((1 - sparsity) * num_blocks), num_blocks))
    topk_idx = torch.topk(scores, topk, dim=-1, largest=True, sorted=False).indices
    topk_idx, _ = torch.sort(topk_idx, dim=-1)
    probs = scores.softmax(dim=-1)
    del scores
    coarse = torch.matmul(probs, means[2])
    del probs

    pq_blk = pq.view(b, h, num_blocks, 64, d)
    pk_blk = pk.view(b, h, num_blocks, 64, d)
    pv_blk = pv.view(b, h, num_blocks, 64, d)
    block_sizes = layout.block_sizes.to(device=pq.device)
    kv_valid = torch.arange(64, device=pq.device)[None, :] < block_sizes[:, None]

    fine_blk = torch.empty_like(pq_blk)
    kv_tokens = topk * 64
    # Bound gathered KV working set (~64 MB in BF16 at D=128) while keeping SDPA well-batched.
    q_chunk = max(1, min(num_blocks, 131072 // max(1, kv_tokens)))

    for bi in range(b):
        for hi in range(h):
            q_h = pq_blk[bi, hi]
            k_h = pk_blk[bi, hi]
            v_h = pv_blk[bi, hi]
            idx_h = topk_idx[bi, hi]
            for qs in range(0, num_blocks, q_chunk):
                qe = min(qs + q_chunk, num_blocks)
                cq = qe - qs
                idx_c = idx_h[qs:qe]
                q_c = q_h[qs:qe].unsqueeze(1)
                k_c = k_h[idx_c].reshape(cq, 1, kv_tokens, d)
                v_c = v_h[idx_c].reshape(cq, 1, kv_tokens, d)
                m_c = kv_valid[idx_c].reshape(cq, 1, 1, kv_tokens)
                out_c = F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=m_c)
                fine_blk[bi, hi, qs:qe] = out_c.squeeze(1)

    return fine_blk.view(b, h, p, d), coarse


def attend_packed(packed, means, layout, sparsity):
    if (
        not use_triton(packed[0])
        or packed[0].shape[-1] not in (64, 128)
        or packed[0].dtype != torch.bfloat16
    ):
        return _attend_packed_pytorch(packed, means, layout, sparsity)

    from .fastvideo.block_sparse_attn import triton_block_sparse_attn_forward
    from .fastvideo.fused_compress_topk import sparse_block_indices

    scores = torch.matmul(means[0], means[1].transpose(-2, -1))
    scores.mul_(packed[0].shape[-1] ** -0.5)
    blocks = layout.block_sizes.numel()
    topk = max(1, min(math.ceil((1 - sparsity) * blocks), blocks))
    indices, counts, packed_vbs = sparse_block_indices(scores, topk, vbs=layout.block_sizes)
    probs = scores.softmax(-1)
    del scores
    coarse = torch.matmul(probs, means[2])
    del probs
    fine, _ = triton_block_sparse_attn_forward(
        *packed, indices, counts, layout.block_sizes, packed_vbs=packed_vbs, return_lse=False
    )
    del indices, counts
    return fine, coarse
