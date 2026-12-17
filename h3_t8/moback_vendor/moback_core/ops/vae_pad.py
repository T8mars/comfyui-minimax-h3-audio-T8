"""Fused Triton kernels for Wan 3D Causal VAE with pure-PyTorch fallbacks."""

import torch
import torch.nn.functional as F

from ._triton import HAS_TRITON, tl, triton, use_triton

if HAS_TRITON:

    @triton.jit
    def _vae_rmsnorm_silu_cl_kernel(
        X,
        GAMMA,
        BIAS,
        Y,
        N_PIX,
        C,
        SCALE,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused L2-RMSNorm (+ optional SiLU) for channels-last (NHWC / NDHWC) tensors."""
        pid = tl.program_id(0).to(tl.int64)
        p = pid * BLOCK_P + tl.arange(0, BLOCK_P)
        c = tl.arange(0, BLOCK_C)
        mask_p = p < N_PIX
        mask_c = c < C
        mask = mask_p[:, None] & mask_c[None, :]
        off = p[:, None] * C + c[None, :]

        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        norm = tl.sqrt(tl.sum(x * x, axis=1))
        inv = 1.0 / tl.maximum(norm, 1e-12)
        g = tl.load(GAMMA + c, mask=mask_c, other=0.0).to(tl.float32)
        out = x * (inv * SCALE)[:, None] * g[None, :]
        if HAS_BIAS:
            b = tl.load(BIAS + c, mask=mask_c, other=0.0).to(tl.float32)
            out = out + b[None, :]
        if APPLY_SILU:
            out = out * tl.sigmoid(out)
        tl.store(Y + off, out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _pad_history_2d(
        X,
        CACHE,
        Y,
        C,
        T,
        K,
        H,
        W,
        PT,
        PH,
        PW,
        SX0,
        SX1,
        SX2,
        SX3,
        SX4,
        SK0,
        SK1,
        SK2,
        SK3,
        SK4,
        BLOCK: tl.constexpr,
    ):
        """Runtime-shape 2D-grid temporal+spatial history pad (zero shape constexpr JIT storms)."""
        hw_out = (H + 2 * PH) * (W + 2 * PW)
        plane = tl.program_id(1).to(tl.int64)
        t_out = T + PT
        t = plane % t_out - PT
        bc = plane // t_out
        c = bc % C
        b = bc // C

        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        in_plane = idx < hw_out
        w_out = W + 2 * PW
        w = idx % w_out - PW
        h = idx // w_out - PH
        valid = in_plane & (h >= 0) & (h < H) & (w >= 0) & (w < W)
        out_ptr = Y + plane * hw_out + idx

        if t >= 0:
            pos = b * SX0 + c * SX1 + t * SX2 + h * SX3 + w * SX4
            val = tl.load(X + pos, mask=valid, other=0.0)
            tl.store(out_ptr, val.to(tl.bfloat16), mask=in_plane)
        elif t >= -K:
            pos = b * SK0 + c * SK1 + (t + K) * SK2 + h * SK3 + w * SK4
            val = tl.load(CACHE + pos, mask=valid, other=0.0)
            tl.store(out_ptr, val.to(tl.bfloat16), mask=in_plane)
        else:
            tl.store(out_ptr, tl.zeros([BLOCK], dtype=tl.bfloat16), mask=in_plane)


def fused_vae_rmsnorm_silu(x, gamma, bias, scale, *, apply_silu=True):
    """Run fused RMS_norm (+ optional SiLU) on 4D NHWC or 5D NDHWC BF16 CUDA tensors."""
    if not use_triton(x):
        return None
    c = x.shape[1]
    block_c = triton.next_power_of_2(c)
    is_cl = (
        x.dtype == torch.bfloat16
        and gamma.dtype == torch.bfloat16
        and x.stride(1) == 1
        and block_c <= 1024
        and (
            (x.ndim == 5 and x.is_contiguous(memory_format=torch.channels_last_3d))
            or (x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last))
        )
    )
    if not is_cl:
        return None

    n_pix = x.numel() // c
    y = torch.empty_like(x)
    has_bias = isinstance(bias, torch.Tensor)
    block_p = 32 if block_c <= 256 else (16 if block_c <= 512 else 8)
    grid = (triton.cdiv(n_pix, block_p),)
    _vae_rmsnorm_silu_cl_kernel[grid](
        x,
        gamma.reshape(-1),
        bias.reshape(-1) if has_bias else gamma.reshape(-1),
        y,
        n_pix,
        c,
        float(scale),
        HAS_BIAS=has_bias,
        APPLY_SILU=apply_silu,
        BLOCK_P=block_p,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return y


def pad_history(x, cache, padding):
    pw, _, ph, _, pt, _ = padding
    if not use_triton(x):
        t_pad = pt
        out = x
        if cache is not None:
            src = cache.to(device=x.device, dtype=x.dtype, non_blocking=True)
            out = torch.cat([src, out], dim=2)
            t_pad -= src.shape[2]
        return F.pad(out, (pw, pw, ph, ph, max(0, t_pad), 0))
    b, c, t, h, w = x.shape
    y = torch.empty(
        (b, c, t + pt, h + 2 * ph, w + 2 * pw),
        device=x.device,
        dtype=torch.bfloat16,
    )
    hw_out = (h + 2 * ph) * (w + 2 * pw)
    block = 512
    grid = (triton.cdiv(hw_out, block), b * c * (t + pt))
    _pad_history_2d[grid](
        x,
        cache,
        y,
        c,
        t,
        cache.shape[2],
        h,
        w,
        pt,
        ph,
        pw,
        *x.stride(),
        *cache.stride(),
        BLOCK=block,
        num_warps=4,
    )
    return y


def pad_temporal_cl3d(x, cache_x, t_pad):
    """Assemble [zero_pad, cache_x, x] along temporal dim 2 in channels_last_3d.

    Because spatial padding is handled natively by cuDNN Conv3d, each temporal
    frame in channels_last_3d is a contiguous (H, W, C) memory block, making
    temporal assembly a few pure contiguous memcpys/zero-fills.
    """
    b, c, t, h, w = x.shape
    k = 0 if cache_x is None else cache_x.shape[2]
    z = max(0, t_pad - k)
    y = torch.empty(
        (b, c, z + k + t, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d
    )
    if z > 0:
        y[:, :, :z].zero_()
    if k > 0:
        src = cache_x.to(device=x.device, dtype=x.dtype, non_blocking=True)
        y[:, :, z : z + k].copy_(src)
    y[:, :, z + k :].copy_(x)
    return y
