"""
Fused Block-Sparse Forward Attention (Triton + Blackwell/Hopper TMA).

Adapted from FastVideo / FlashAttention-2 with:
- Host-side TensorDescriptor (hardware TMA) on SM90+/SM120 with num_stages=1
  (3x SM occupancy on SM120 vs 88 KB SMEM at num_stages=5)
- Compact [B, H, Q, topk] index layout with packed (kv_idx << 8) | block_size
- Zero backward logsumexp (M) allocation/store during inference
- Full 64-bit indexing across large sequences
"""

import inspect
import math
import torch
import triton
import triton.language as tl

_AUTOTUNE_KW = {"cache_results": True} if "cache_results" in inspect.signature(triton.autotune).parameters else {}

try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
except ImportError:
    _TensorDescriptor = None

# Include num_stages=1 so SM120/Blackwell (100 KB SMEM/SM) can achieve 3 CTAs/SM occupancy.
_tma_configs = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_stages=s, num_warps=w)
    for s in [1, 2, 3]
    for w in [4]
]

_bp_configs = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_stages=s, num_warps=w)
    for s in [1, 2, 3, 4, 5]
    for w in [4, 8]
]


@triton.autotune(_tma_configs, key=["HEAD_DIM"], **_AUTOTUNE_KW)
@triton.jit
def _attn_fwd_sparse_tma_packed(
    q_desc,
    k_desc,
    v_desc,
    o_desc,
    PACKED_IDX,
    sm_scale,
    q_tiles,
    N_CTX_Q,
    N_CTX_KV,
    TOPK,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    q_blk = tl.program_id(0)
    off_hz = tl.program_id(1)
    meta_base = off_hz.to(tl.int64) * q_tiles + q_blk
    kv_ptr = PACKED_IDX + meta_base * TOPK

    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504

    q_row = off_hz * N_CTX_Q + q_blk * BLOCK_M
    kv_base = off_hz * N_CTX_KV
    q = q_desc.load([q_row, 0])
    offs_n = tl.arange(0, BLOCK_N)

    for i in range(0, TOPK):
        entry = tl.load(kv_ptr + i)
        kv_idx = entry >> 8
        block_size = entry & 0xFF

        k = k_desc.load([kv_base + kv_idx * BLOCK_N, 0])
        qk = tl.dot(q, tl.trans(k))
        qk = tl.where(offs_n[None, :] < block_size, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        p = tl.math.exp2(qk * qk_scale - m_ij[:, None])
        l_ij = tl.sum(p, 1)

        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        v = v_desc.load([kv_base + kv_idx * BLOCK_N, 0])
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij

    acc = acc / l_i[:, None]
    o_desc.store([q_row, 0], acc.to(tl.bfloat16))


@triton.autotune(_bp_configs, key=["HEAD_DIM"], **_AUTOTUNE_KW)
@triton.jit
def _attn_fwd_sparse(
    Q,
    K,
    V,
    sm_scale,
    q2k_index,
    q2k_num,
    max_kv_blks,
    variable_block_sizes,
    M,
    Out,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qk,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kk,
    stride_vz,
    stride_vh,
    stride_vk,
    stride_vn,
    stride_oz,
    stride_oh,
    stride_om,
    stride_on,
    Z,
    H,
    N_CTX_Q,
    N_CTX_KV,
    TOPK_SCALAR,
    PACKED_VBS: tl.constexpr,
    WRITE_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    q_blk = tl.program_id(0).to(tl.int64)
    off_hz = tl.program_id(1).to(tl.int64)
    b = off_hz // H
    h = off_hz % H
    q_tiles = N_CTX_Q // BLOCK_M
    meta_base = (b * H + h) * q_tiles + q_blk

    kv_blocks = TOPK_SCALAR if TOPK_SCALAR > 0 else tl.load(q2k_num + meta_base)
    kv_ptr = q2k_index + meta_base * max_kv_blks

    q_off = b * stride_qz + h * stride_qh
    k_off = b * stride_kz + h * stride_kh
    v_off = b * stride_vz + h * stride_vh
    o_off = b * stride_oz + h * stride_oh

    Q_ptr = tl.make_block_ptr(
        base=Q + q_off,
        shape=(N_CTX_Q, HEAD_DIM),
        strides=(stride_qm, stride_qk),
        offsets=((q_blk * BLOCK_M).to(tl.int32), 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )
    K_base = tl.make_block_ptr(
        base=K + k_off,
        shape=(HEAD_DIM, N_CTX_KV),
        strides=(stride_kk, stride_kn),
        offsets=(0, 0),
        block_shape=(HEAD_DIM, BLOCK_N),
        order=(0, 1),
    )
    V_base = tl.make_block_ptr(
        base=V + v_off,
        shape=(N_CTX_KV, HEAD_DIM),
        strides=(stride_vk, stride_vn),
        offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(1, 0),
    )
    O_ptr = tl.make_block_ptr(
        base=Out + o_off,
        shape=(N_CTX_Q, HEAD_DIM),
        strides=(stride_om, stride_on),
        offsets=((q_blk * BLOCK_M).to(tl.int32), 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )

    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504
    q = tl.load(Q_ptr)
    offs_n = tl.arange(0, BLOCK_N)

    for i in range(0, kv_blocks):
        if PACKED_VBS:
            entry = tl.load(kv_ptr + i).to(tl.int32)
            kv_idx = entry >> 8
            block_size = entry & 0xFF
        else:
            kv_idx = tl.load(kv_ptr + i).to(tl.int32)
            block_size = tl.load(variable_block_sizes + kv_idx)

        k = tl.load(tl.advance(K_base, (0, kv_idx * BLOCK_N)))
        qk = tl.dot(q, k)
        qk = tl.where(offs_n[None, :] < block_size, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        p = tl.math.exp2(qk * qk_scale - m_ij[:, None])
        l_ij = tl.sum(p, 1)

        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        v = tl.load(tl.advance(V_base, (kv_idx * BLOCK_N, 0)))
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_ij

    acc = acc / l_i[:, None]
    if WRITE_M:
        offs_m = q_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        m_i += tl.math.log2(l_i)
        tl.store(M + off_hz * N_CTX_Q + offs_m, m_i)
    tl.store(O_ptr, acc.to(Out.type.element_ty))


def _can_use_tma(q, k, v):
    if _TensorDescriptor is None or not q.is_cuda:
        return False
    major, _ = torch.cuda.get_device_capability(q.device)
    if major < 9:
        return False
    # 2D TMA row coordinate is int32: total rows B * H * T must fit in int32.
    total_rows = q.shape[0] * q.shape[1] * max(q.shape[2], k.shape[2])
    return (
        q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and total_rows < (1 << 31) - 64
    )


def triton_block_sparse_attn_forward(
    q,
    k,
    v,
    q2k_index,
    q2k_num,
    variable_block_sizes,
    *,
    packed_vbs=False,
    return_lse=False,
):
    B, H, Tq, D = q.shape
    Tkv = k.shape[2]
    sm_scale = 1.0 / math.sqrt(D)
    max_kv_blks = q2k_index.shape[-1]
    q_tiles = Tq // 64
    assert Tq % 64 == 0 and Tkv % 64 == 0

    o = torch.empty_like(q)
    topk_scalar = int(q2k_num) if isinstance(q2k_num, int) else 0

    if packed_vbs and topk_scalar > 0 and not return_lse and _can_use_tma(q, k, v):
        q2 = q.view(B * H * Tq, D)
        k2 = k.view(B * H * Tkv, D)
        v2 = v.view(B * H * Tkv, D)
        o2 = o.view(B * H * Tq, D)
        qd = _TensorDescriptor.from_tensor(q2, [64, D])
        kd = _TensorDescriptor.from_tensor(k2, [64, D])
        vd = _TensorDescriptor.from_tensor(v2, [64, D])
        od = _TensorDescriptor.from_tensor(o2, [64, D])
        _attn_fwd_sparse_tma_packed[(q_tiles, B * H)](
            qd,
            kd,
            vd,
            od,
            q2k_index,
            sm_scale,
            q_tiles,
            Tq,
            Tkv,
            topk_scalar,
            HEAD_DIM=D,
        )
        return o, None

    M = torch.empty((B, H, Tq), dtype=torch.float32, device=q.device) if return_lse else o
    q2k_num_arg = variable_block_sizes if topk_scalar > 0 else q2k_num
    _attn_fwd_sparse[(q_tiles, B * H, 1)](
        q,
        k,
        v,
        sm_scale,
        q2k_index,
        q2k_num_arg,
        max_kv_blks,
        variable_block_sizes,
        M,
        o,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        o.stride(3),
        B,
        H,
        Tq,
        Tkv,
        topk_scalar,
        PACKED_VBS=packed_vbs,
        WRITE_M=return_lse,
        HEAD_DIM=D,
    )
    return o, (M if return_lse else None)
