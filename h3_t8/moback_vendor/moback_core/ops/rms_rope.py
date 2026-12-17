"""Single-pass RMSNorm, FP32 RoPE, and fused RMSNorm + RoPE + VSA pack/mean kernels with PyTorch fallbacks."""

import torch

from ._triton import HAS_TRITON, tl, triton, use_triton

if HAS_TRITON:

    @triton.jit
    def _inv_rms_kernel(X, INV, D, EPS, BLOCK_D: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK_D)
        mask = col < D
        x = tl.load(X + row * D + col, mask, 0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / D
        tl.store(INV + row, tl.rsqrt(mean_sq + EPS))

    @triton.jit
    def _weighted_rms_kernel(X, W, Y, D, EPS, BLOCK_D: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK_D)
        mask = col < D
        off = row * D + col
        x = tl.load(X + off, mask, 0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
        w = tl.load(W + col, mask, 0.0).to(tl.float32)
        norm = (x * inv).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + off, (norm * w).to(tl.bfloat16), mask)

    @triton.jit
    def _rms_rope_pack_mean_kernel(
        X,
        W,
        INV,
        ROPE,
        MAP,
        SIZES,
        PACKED,
        MEANS,
        L,
        P,
        H,
        S0,
        S1,
        S2,
        R0,
        R1,
        D_HEAD: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        tile = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        batch = tl.program_id(2).to(tl.int64)

        r = tl.arange(0, 64)
        c = tl.arange(0, D_HEAD)
        token = tl.load(MAP + tile * 64 + r).to(tl.int64)
        valid = token >= 0
        tok_safe = tl.where(valid, token, 0)

        x_ptr = X + batch * S0 + tok_safe[:, None] * S1 + head * S2 + c[None, :]
        x = tl.load(x_ptr, mask=valid[:, None], other=0.0).to(tl.float32)

        inv = tl.load(INV + batch * L + tok_safe, mask=valid, other=0.0)
        w = tl.load(W + head * D_HEAD + c).to(tl.float32)
        x = ((x * inv[:, None]).to(tl.bfloat16).to(tl.float32) * w[None, :]).to(tl.bfloat16).to(tl.float32)

        even, odd = tl.split(tl.reshape(x, (64, HALF_D, 2)))

        rope_ptr = ROPE + batch * R0 + tok_safe[:, None] * R1 + c[None, :]
        rf = tl.load(rope_ptr, mask=valid[:, None], other=0.0).to(tl.float32)
        cos, sin = tl.split(tl.reshape(rf, (64, HALF_D, 2)))

        rot_even = (even * cos - odd * sin).to(tl.bfloat16)
        rot_odd = (even * sin + odd * cos).to(tl.bfloat16)
        rot = tl.reshape(tl.join(rot_even, rot_odd), (64, D_HEAD))
        rot = tl.where(valid[:, None], rot, 0.0).to(tl.bfloat16)

        bh = batch * H + head
        out_base = (bh * P + tile * 64) * D_HEAD
        tl.store(PACKED + out_base + r[:, None] * D_HEAD + c[None, :], rot)

        count = tl.load(SIZES + tile).to(tl.float32)
        mean = tl.sum(rot.to(tl.float32), axis=0) / count
        tl.store(MEANS + (bh * (P // 64) + tile) * D_HEAD + c, mean.to(tl.bfloat16))

    @triton.jit
    def _weighted_rotate_vec(
        X, W, Y, row_off, head_off, inv, cos, sin, D_HEAD: tl.constexpr, HALF_D: tl.constexpr
    ):
        c = tl.arange(0, D_HEAD)
        x = tl.load(X + row_off + head_off + c).to(tl.float32)
        w = tl.load(W + head_off + c).to(tl.float32)
        x = ((x * inv).to(tl.bfloat16).to(tl.float32) * w).to(tl.bfloat16).to(tl.float32)
        even, odd = tl.split(tl.reshape(x, (HALF_D, 2)))
        rot_even = (even * cos - odd * sin).to(tl.bfloat16)
        rot_odd = (even * sin + odd * cos).to(tl.bfloat16)
        rot = tl.reshape(tl.join(rot_even, rot_odd), (D_HEAD,))
        tl.store(Y + row_off + head_off + c, rot)

    @triton.jit
    def _norm_rotate_kernel(
        Q, K, WQ, WK, IQ, IK, F, OQ, OK, WIDTH, D_HEAD: tl.constexpr, HALF_D: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        c = tl.arange(0, D_HEAD)
        rf = tl.load(F + row * D_HEAD + c).to(tl.float32)
        cos, sin = tl.split(tl.reshape(rf, (HALF_D, 2)))
        row_off = row * WIDTH
        head_off = head * D_HEAD
        _weighted_rotate_vec(Q, WQ, OQ, row_off, head_off, tl.load(IQ + row), cos, sin, D_HEAD, HALF_D)
        _weighted_rotate_vec(K, WK, OK, row_off, head_off, tl.load(IK + row), cos, sin, D_HEAD, HALF_D)


def _apply_rope_interleaved(x4, rope):
    """Apply FP32 interleaved (cos, sin) or complex RoPE to [B, L, H, D]."""
    d_head = x4.shape[-1]
    rope_real = (
        torch.view_as_real(rope).reshape(rope.shape[0], rope.shape[1], d_head)
        if rope.is_complex()
        else rope
    )
    xf = x4.float().unflatten(-1, (-1, 2))
    even, odd = xf[..., 0], xf[..., 1]
    rf = rope_real.float().unsqueeze(2).unflatten(-1, (-1, 2))
    cos, sin = rf[..., 0], rf[..., 1]
    rot_even = (even * cos - odd * sin).to(x4.dtype)
    rot_odd = (even * sin + odd * cos).to(x4.dtype)
    return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)


def inverse_rms(x, eps):
    d = x.shape[-1]
    rows = x.numel() // d
    if use_triton(x) and x.is_contiguous():
        block_d = triton.next_power_of_2(d)
        if block_d <= 8192:
            inv = torch.empty(x.shape[:-1], device=x.device, dtype=torch.float32)
            num_warps = 8 if block_d >= 4096 else 4
            _inv_rms_kernel[(rows,)](x, inv, d, float(eps), BLOCK_D=block_d, num_warps=num_warps)
            return inv
    xf = x.float()
    return torch.rsqrt(xf.pow(2).mean(-1) + eps)


def weighted_rms(x, weight, eps, *, inplace=False):
    d = x.shape[-1]
    if use_triton(x) and x.is_contiguous() and x.dtype == torch.bfloat16:
        block_d = triton.next_power_of_2(d)
        if block_d <= 8192:
            out = x if inplace else torch.empty_like(x)
            num_warps = 8 if block_d >= 4096 else 4
            _weighted_rms_kernel[(x.numel() // d,)](
                x, weight, out, d, float(eps), BLOCK_D=block_d, num_warps=num_warps, enable_fp_fusion=False
            )
            return out
    xf = x.float()
    norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).type_as(x)
    res = (norm.float() * weight.float()).type_as(x)
    if inplace:
        x.copy_(res)
        return x
    return res


def rms_rope_pack_mean(x, norm, rope_real, layout, heads):
    """Fused RMSNorm + FP32 RoPE + VSA 4x4x4 pack & block mean.

    Args:
        x: [B, L, H*D] contiguous BF16 linear projection output.
        norm: WanRMSNorm module.
        rope_real: [B, L, D] contiguous FP32 interleaved (cos, sin) table.
        layout: VSALayout.
        heads: number of attention heads.
    """
    b, l, width = x.shape
    d_head = width // heads
    if not use_triton(x):
        from .vsa_layout import pack_mean

        normed = weighted_rms(x, norm.weight, norm.eps).view(b, l, heads, d_head)
        rotated = _apply_rope_interleaved(normed, rope_real)
        return pack_mean(rotated, layout)
    inv = inverse_rms(x, norm.eps)
    x4 = x.view(b, l, heads, d_head)
    p = layout.source.numel()
    packed = torch.empty((b, heads, p, d_head), device=x.device, dtype=x.dtype)
    means = torch.empty((b, heads, p // 64, d_head), device=x.device, dtype=x.dtype)
    _rms_rope_pack_mean_kernel[(p // 64, heads, b)](
        x4,
        norm.weight,
        inv,
        rope_real,
        layout.source,
        layout.block_sizes,
        packed,
        means,
        l,
        p,
        heads,
        x4.stride(0),
        x4.stride(1),
        x4.stride(2),
        rope_real.stride(0),
        rope_real.stride(1),
        D_HEAD=d_head,
        HALF_D=d_head // 2,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return packed, means


def normalize_and_rotate(q, k, norm_q, norm_k, rope, heads, *, inplace=False):
    width = q.shape[-1]
    dim = width // heads
    shape = (*q.shape[:-1], heads, dim)
    if not use_triton(q):
        q4 = _apply_rope_interleaved(weighted_rms(q, norm_q.weight, norm_q.eps).view(shape), rope)
        k4 = _apply_rope_interleaved(weighted_rms(k, norm_k.weight, norm_k.eps).view(shape), rope)
        if inplace:
            q.view(shape).copy_(q4)
            k.view(shape).copy_(k4)
            return q.view(shape), k.view(shape)
        return q4, k4
    inv_q = inverse_rms(q, norm_q.eps)
    inv_k = inverse_rms(k, norm_k.eps)
    oq, ok = (q, k) if inplace else (torch.empty_like(q), torch.empty_like(k))
    rope_real = (
        torch.view_as_real(rope).reshape(rope.shape[0], rope.shape[1], dim).contiguous()
        if rope.is_complex()
        else rope
    )
    _norm_rotate_kernel[(q.numel() // width, heads)](
        q,
        k,
        norm_q.weight,
        norm_k.weight,
        inv_q,
        inv_k,
        rope_real,
        oq,
        ok,
        width,
        D_HEAD=dim,
        HALF_D=dim // 2,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return oq.view(shape), ok.view(shape)
