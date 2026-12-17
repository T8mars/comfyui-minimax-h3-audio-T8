"""BF16 Wan modulation and fused AdaLN / residual-norm kernels with pure-PyTorch fallbacks."""

import torch
import torch.nn.functional as F

from ._triton import HAS_TRITON, tl, triton, use_triton

if HAS_TRITON:

    @triton.jit
    def _scale_shift_2d(
        X,
        S,
        T,
        Y,
        L,
        D,
        BS,
        TILE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * TILE + tl.arange(0, TILE)
        mask = col < D
        b = row // L
        off = row * D + col
        mod = b * BS + col
        x = tl.load(X + off, mask, 0.0).to(tl.float32)
        s = tl.load(S + mod, mask, 0.0).to(tl.float32)
        t = tl.load(T + mod, mask, 0.0).to(tl.float32)
        scale = (s + 1.0).to(tl.bfloat16).to(tl.float32)
        result = (x * scale).to(tl.bfloat16).to(tl.float32) + t
        tl.store(Y + off, result.to(tl.bfloat16), mask)

    @triton.jit
    def _gated_residual_2d(
        X,
        Y,
        G,
        OUT,
        L,
        D,
        GS,
        TILE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * TILE + tl.arange(0, TILE)
        mask = col < D
        b = row // L
        off = row * D + col
        g_off = b * GS + col
        x = tl.load(X + off, mask, 0.0).to(tl.float32)
        y = tl.load(Y + off, mask, 0.0).to(tl.float32)
        gate = tl.load(G + g_off, mask, 0.0).to(tl.float32)
        product = (y * gate).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT + off, (x + product).to(tl.bfloat16), mask)

    @triton.jit
    def _fused_adaln_kernel(
        X,
        S,
        T,
        Y,
        L,
        D,
        BS,
        EPS,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK_D)
        mask = col < D
        b = row // L
        off = row * D + col
        mod = b * BS + col

        x = tl.load(X + off, mask, 0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / D
        rstd = tl.rsqrt(var + EPS)
        norm = (diff * rstd).to(tl.bfloat16).to(tl.float32)

        s = tl.load(S + mod, mask, 0.0).to(tl.float32)
        t = tl.load(T + mod, mask, 0.0).to(tl.float32)
        scale = (s + 1.0).to(tl.bfloat16).to(tl.float32)
        out = (norm * scale).to(tl.bfloat16).to(tl.float32) + t
        tl.store(Y + off, out.to(tl.bfloat16), mask)

    @triton.jit
    def _fused_gated_res_ln_kernel(
        X,
        UPD,
        G,
        W,
        B_BIAS,
        OUT_LN,
        L,
        D,
        GS,
        EPS,
        HAS_AFFINE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK_D)
        mask = col < D
        b = row // L
        off = row * D + col
        g_off = b * GS + col

        x = tl.load(X + off, mask, 0.0).to(tl.float32)
        upd = tl.load(UPD + off, mask, 0.0).to(tl.float32)
        gate = tl.load(G + g_off, mask, 0.0).to(tl.float32)
        prod = (upd * gate).to(tl.bfloat16).to(tl.float32)
        x_new_bf16 = (x + prod).to(tl.bfloat16)
        tl.store(X + off, x_new_bf16, mask)

        if HAS_AFFINE:
            xn = x_new_bf16.to(tl.float32)
            mean = tl.sum(xn, axis=0) / D
            diff = tl.where(mask, xn - mean, 0.0)
            var = tl.sum(diff * diff, axis=0) / D
            rstd = tl.rsqrt(var + EPS)
            w = tl.load(W + col, mask, 0.0).to(tl.float32)
            bias = tl.load(B_BIAS + col, mask, 0.0).to(tl.float32)
            ln_out = (diff * rstd) * w + bias
            tl.store(OUT_LN + off, ln_out.to(tl.bfloat16), mask)

    @triton.jit
    def _fused_res_adaln_kernel(
        X,
        UPD,
        S,
        T,
        OUT_MOD,
        L,
        D,
        BS,
        EPS,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK_D)
        mask = col < D
        b = row // L
        off = row * D + col
        mod = b * BS + col

        x = tl.load(X + off, mask, 0.0).to(tl.float32)
        upd = tl.load(UPD + off, mask, 0.0).to(tl.float32)
        x_new_bf16 = (x + upd).to(tl.bfloat16)
        tl.store(X + off, x_new_bf16, mask)

        xn = x_new_bf16.to(tl.float32)
        mean = tl.sum(xn, axis=0) / D
        diff = tl.where(mask, xn - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / D
        rstd = tl.rsqrt(var + EPS)
        norm = (diff * rstd).to(tl.bfloat16).to(tl.float32)

        s = tl.load(S + mod, mask, 0.0).to(tl.float32)
        t = tl.load(T + mod, mask, 0.0).to(tl.float32)
        scale = (s + 1.0).to(tl.bfloat16).to(tl.float32)
        out = (norm * scale).to(tl.bfloat16).to(tl.float32) + t
        tl.store(OUT_MOD + off, out.to(tl.bfloat16), mask)


def modulate(x, scale, shift, *, inplace=False):
    if not (
        use_triton(x)
        and torch.is_inference_mode_enabled()
        and x.is_contiguous()
        and x.ndim == 3
        and scale.ndim == 3
        and shift.ndim == 3
        and scale.shape[1] == 1
        and shift.shape[1] == 1
        and x.dtype == scale.dtype == shift.dtype == torch.bfloat16
        and scale.stride(-1) == shift.stride(-1) == 1
        and scale.stride(0) == shift.stride(0)
    ):
        res = x * (1 + scale) + shift
        if inplace:
            x.copy_(res)
            return x
        return res
    y = x if inplace else torch.empty_like(x)
    b, l, d = x.shape
    tile = 1024
    _scale_shift_2d[(b * l, triton.cdiv(d, tile))](
        x,
        scale,
        shift,
        y,
        l,
        d,
        scale.stride(0),
        tile,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y


def gated_residual(x, y, gate, *, inplace=False):
    if not (
        use_triton(x)
        and torch.is_inference_mode_enabled()
        and x.is_contiguous()
        and y.is_contiguous()
        and x.ndim == 3
        and gate.ndim == 3
        and gate.shape[1] == 1
        and gate.stride(-1) == 1
        and x.dtype == y.dtype == gate.dtype == torch.bfloat16
    ):
        if inplace:
            x.add_((y * gate).to(x.dtype))
            return x
        return x + y * gate
    out = x if inplace else torch.empty_like(x)
    b, l, d = x.shape
    tile = 1024
    _gated_residual_2d[(b * l, triton.cdiv(d, tile))](
        x,
        y,
        gate,
        out,
        l,
        d,
        gate.stride(0),
        tile,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def fused_adaln(x, scale, shift, eps, *, out=None):
    b, l, d = x.shape
    if not use_triton(x):
        norm = F.layer_norm(x.float(), (d,), eps=float(eps)).to(x.dtype)
        s = (scale.float() + 1.0).to(x.dtype)
        res = ((norm.float() * s.float()).to(x.dtype).float() + shift.float()).to(x.dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res
    block_d = triton.next_power_of_2(d)
    if out is None:
        out = torch.empty_like(x)
    num_warps = 8 if block_d >= 4096 else 4
    _fused_adaln_kernel[(b * l,)](
        x,
        scale,
        shift,
        out,
        l,
        d,
        scale.stride(0),
        float(eps),
        BLOCK_D=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return out


def fused_gated_res_ln(x, upd, gate, norm_module, *, reuse_upd=False):
    """Update x += (upd * gate)_bf16 in-place and compute norm3(x) in one pass."""
    b, l, d = x.shape
    has_affine = isinstance(norm_module, torch.nn.LayerNorm) and norm_module.weight is not None
    if not has_affine:
        gated_residual(x, upd, gate, inplace=True)
        return x
    if not use_triton(x):
        gated_residual(x, upd, gate, inplace=True)
        ln_out = F.layer_norm(
            x.float(),
            (d,),
            norm_module.weight.float(),
            norm_module.bias.float() if norm_module.bias is not None else None,
            float(norm_module.eps),
        ).to(x.dtype)
        if reuse_upd:
            upd.copy_(ln_out)
            return upd
        return ln_out
    block_d = triton.next_power_of_2(d)
    out_ln = upd if reuse_upd else torch.empty_like(x)
    num_warps = 8 if block_d >= 4096 else 4
    _fused_gated_res_ln_kernel[(b * l,)](
        x,
        upd,
        gate,
        norm_module.weight,
        norm_module.bias,
        out_ln,
        l,
        d,
        gate.stride(0),
        float(norm_module.eps),
        HAS_AFFINE=True,
        BLOCK_D=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return out_ln


def fused_res_adaln(x, upd, scale, shift, eps, *, out=None, reuse_upd=False):
    """Update x += upd in-place and compute modulate(norm2(x), scale, shift) in one pass."""
    b, l, d = x.shape
    if not use_triton(x):
        x.add_(upd)
        target = out if out is not None else (upd if reuse_upd else None)
        return fused_adaln(x, scale, shift, eps, out=target)
    block_d = triton.next_power_of_2(d)
    if out is None:
        out = upd if reuse_upd else torch.empty_like(x)
    num_warps = 8 if block_d >= 4096 else 4
    _fused_res_adaln_kernel[(b * l,)](
        x,
        upd,
        scale,
        shift,
        out,
        l,
        d,
        scale.stride(0),
        float(eps),
        BLOCK_D=block_d,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return out
