# Modified from https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.

from functools import lru_cache
import math

import torch
from torch import nn

from ..ops.modulate import (
    fused_adaln,
    fused_gated_res_ln,
    fused_res_adaln,
    gated_residual,
    modulate,
)
from ..ops.rms_rope import normalize_and_rotate, rms_rope_pack_mean, weighted_rms
from ..ops.segmented_vsa import attend_packed, build_vsa_layout, head_limit, segmented_vsa
from ..ops.vsa_layout import merge, pack_mean

from .lora import run_offloaded_block, run_offloaded_blocks


def sinusoidal_embedding_1d(dim, position):
    """
    Generate 1D sinusoidal positional embeddings.

    Args:
        dim: Embedding dimension (must be even)
        position: Position indices tensor

    Returns:
        Sinusoidal embedding tensor with shape (len(position), dim)
    """
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@torch.amp.autocast("cuda", enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    """
    Compute RoPE frequency parameters for a given sequence length in FP64,
    returned as complex64 (FP32 cos/sin) for fast BF16 rotary embeddings.
    """
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim)),
    )
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs.to(torch.complex64)


@torch.amp.autocast("cuda", enabled=False)
@torch.compiler.disable()
def precompute_rope_with_position_ids(position_ids, freqs):
    """Precompute explicit RoPE multipliers once for all Transformer blocks."""
    if position_ids.ndim != 3 or position_ids.shape[-1] != 3:
        raise ValueError("position_ids must have shape [B, L, 3]")
    coords = position_ids.to(device=freqs.device, dtype=torch.long)
    complex_dim = freqs.shape[1]
    temporal_dim = complex_dim - 2 * (complex_dim // 3)
    height_dim = complex_dim // 3
    width_dim = complex_dim // 3
    temporal_freqs, height_freqs, width_freqs = freqs.split(
        [temporal_dim, height_dim, width_dim], dim=1
    )
    return torch.cat(
        [
            temporal_freqs[coords[..., 0]],
            height_freqs[coords[..., 1]],
            width_freqs[coords[..., 2]],
        ],
        dim=-1,
    ).unsqueeze(2)


def rope_apply_qk_with_precomputed_freqs(q, k, rope_freqs_cis):
    def apply(tensor):
        tensor_complex = torch.view_as_complex(
            tensor.to(torch.float32).reshape(*tensor.shape[:-1], -1, 2)
        )
        return torch.view_as_real(tensor_complex * rope_freqs_cis).flatten(-2).to(tensor.dtype)

    return apply(q), apply(k)


class WanRMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, *, inplace=False):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        if (
            torch.is_inference_mode_enabled()
            and x.is_cuda
            and x.is_contiguous()
            and x.dtype == self.weight.dtype == torch.bfloat16
        ):
            return weighted_rms(x, self.weight, self.eps, inplace=inplace)
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        """Compute RMS normalization."""
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):
    """Layer Normalization with dtype preservation."""

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x).type_as(x)

    def _norm(self, x):
        """Compute Layer Normalization with dtype handling."""
        if self.weight is not None:
            x = super().forward(x.to(self.weight.dtype))
            return x
        else:
            return super().forward(x)


class WanSelfAttention(nn.Module):
    """Wan self-attention mechanism with RoPE and optional windowed attention."""

    def __init__(self, dim, num_heads, window_size=(-1, -1), qk_norm=True, eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # Layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.vsa_sparsity = None

    def enable_vsa(self, sparsity):
        if not 0 <= sparsity < 1:
            raise ValueError("VSA sparsity must be in [0, 1)")
        if self.head_dim not in (64, 128):
            raise ValueError("Native VSA requires head_dim 64 or 128")
        if tuple(self.window_size) != (-1, -1):
            raise ValueError("Native VSA uses global coarse attention, not a local window")
        if self.vsa_sparsity is None:
            self.gate_compress = nn.Linear(
                self.dim, self.dim, device=self.q.weight.device, dtype=self.q.weight.dtype
            )
            # Sparse adaptation starts with a zero contribution from the new branch.
            nn.init.zeros_(self.gate_compress.weight)
            nn.init.zeros_(self.gate_compress.bias)
        self.vsa_sparsity = float(sparsity)

    def _packed_attention(self, x, rope_real, layout, shape):
        # Project Q, K, V sequentially and fuse RMSNorm + RoPE + pack_mean so unpacked
        # Q and K never coexist in VRAM and are never written/re-read unpacked.
        q = self.q(x)
        pq, mq = rms_rope_pack_mean(q, self.norm_q, rope_real, layout, self.num_heads)
        del q
        k = self.k(x)
        pk, mk = rms_rope_pack_mean(k, self.norm_k, rope_real, layout, self.num_heads)
        del k
        v = self.v(x).view(shape)
        pv, mv = pack_mean(v, layout)
        del v
        return attend_packed((pq, pk, pv), (mq, mk, mv), layout, self.vsa_sparsity)

    def forward(self, x, rope, layout):
        shape = (*x.shape[:2], self.num_heads, self.head_dim)
        if (
            torch.is_inference_mode_enabled()
            and x.is_cuda
            and x.dtype == self.q.weight.dtype == torch.bfloat16
            and (
                not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") == torch.bfloat16
            )
            and isinstance(self.norm_q, WanRMSNorm)
            and self.norm_q.weight.dtype == torch.bfloat16
            and (rope.dtype in (torch.float32, torch.complex64, torch.complex128))
            and self.num_heads <= head_limit(x.shape[0], self.head_dim, layout)
            and x.shape[1] == layout.order.numel()
            and self.vsa_sparsity is not None
        ):
            rope_real = (
                torch.view_as_real(rope).reshape(rope.shape[0], rope.shape[1], self.head_dim).contiguous()
                if rope.is_complex()
                else rope
            )
            fine, coarse = self._packed_attention(x, rope_real, layout, shape)
            gate = self.gate_compress(x).view(shape)
            # In-place merge overwrites private gate buffer, saving a full [B, L, D] allocation.
            attention = merge(fine, coarse, gate, layout.source, layout.restore, inplace=True)
            del fine, coarse
            return self.o(attention.flatten(2))
        q, k = self.q(x), self.k(x)
        if (
            torch.is_inference_mode_enabled()
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and isinstance(self.norm_q, WanRMSNorm)
            and self.norm_q.weight.dtype == torch.bfloat16
            and rope.dtype in (torch.float32, torch.complex64, torch.complex128)
        ):
            q, k = normalize_and_rotate(
                q, k, self.norm_q, self.norm_k, rope, self.num_heads, inplace=True
            )
        else:
            q, k = self.norm_q(q).view(shape), self.norm_k(k).view(shape)
            q, k = rope_apply_qk_with_precomputed_freqs(q, k, rope)
        v = self.v(x).view(shape)
        if self.vsa_sparsity is None:
            attn = nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            )
            del q, k, v
            return self.o(attn.transpose(1, 2).contiguous().flatten(2))
        gate = self.gate_compress(x).view(shape)
        return self.o(segmented_vsa(q, k, v, gate, layout, self.vsa_sparsity).flatten(2))


class WanCrossAttention(WanSelfAttention):
    def _project_kv(self, context):
        shape = (context.shape[0], -1, self.num_heads, self.head_dim)
        k_proj = self.k(context)
        if isinstance(self.norm_k, WanRMSNorm):
            k_proj = self.norm_k(k_proj, inplace=True)
        else:
            k_proj = self.norm_k(k_proj)
        k = k_proj.view(shape).transpose(1, 2)
        v = self.v(context).view(shape).transpose(1, 2)
        return k, v

    def _attend_chunk(self, x_chunk, k, v):
        shape = (x_chunk.shape[0], -1, self.num_heads, self.head_dim)
        q_proj = self.q(x_chunk)
        if isinstance(self.norm_q, WanRMSNorm):
            q_proj = self.norm_q(q_proj, inplace=True)
        else:
            q_proj = self.norm_q(q_proj)
        q = q_proj.view(shape).transpose(1, 2)
        result = nn.functional.scaled_dot_product_attention(q, k, v)
        del q, q_proj
        flat = result.transpose(1, 2).contiguous().flatten(2)
        del result
        return self.o(flat)

    def forward(self, x, context):
        k, v = self._project_kv(context)
        return self._attend_chunk(x, k, v)


class FFNGELU(nn.GELU):
    """Reuse the private first FFN projection output during inference."""

    def forward(self, x):
        if torch.is_inference_mode_enabled():
            return torch.ops.aten.gelu_(x, approximate=self.approximate)
        return super().forward(x)


_CHUNK_THRESHOLD = 50000
_CHUNK_TOKENS = 24576


class WanAttentionBlock(nn.Module):
    """Wan transformer block with self-attention, cross-attention, and FFN."""

    def __init__(
        self,
        dim,
        ffn_dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=False,
        eps=1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # Layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm, eps)
        self.norm3 = (
            WanLayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        )
        self.cross_attn = WanCrossAttention(dim, num_heads, (-1, -1), qk_norm, eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), FFNGELU(approximate="tanh"), nn.Linear(ffn_dim, dim)
        )

        # Modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def _can_use_fused_inference(self, x, shift1):
        return (
            torch.is_inference_mode_enabled()
            and x.is_cuda
            and x.is_contiguous()
            and x.ndim == 3
            and x.dtype == shift1.dtype == torch.bfloat16
            and shift1.ndim == 3
            and shift1.shape[1] == 1
            and shift1.stride(-1) == 1
            and x.shape[-1] <= 8192
            and (
                not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") == torch.bfloat16
            )
        )

    def forward(self, x, e, context, rope, layout, prune_slice=None):
        shift1, scale1, gate1, shift2, scale2, gate2 = (self.modulation + e).chunk(6, dim=1)
        if not self._can_use_fused_inference(x, shift1):
            hidden = modulate(self.norm1(x), scale1, shift1).to(x.dtype)
            attn_out = self.self_attn(hidden, rope, layout)
            del hidden
            if prune_slice is not None:
                first, end = prune_slice
                x = x[:, first:end].contiguous()
                attn_out = attn_out[:, first:end].contiguous()
            x = gated_residual(x, attn_out, gate1)
            del attn_out
            x = x + self.cross_attn(self.norm3(x).to(x.dtype), context)
            hidden = modulate(self.norm2(x), scale2, shift2).to(x.dtype)
            return gated_residual(x, self.ffn(hidden), gate2)

        # 1. Fused AdaLN (LayerNorm + modulate) -> Self-Attention
        hidden = fused_adaln(x, scale1, shift1, self.norm1.eps)
        attn_out = self.self_attn(hidden, rope, layout)
        del hidden

        # Last-block pruning: discard reference/source tokens before token-wise cross-attn & FFN.
        if prune_slice is not None:
            first, end = prune_slice
            x = x[:, first:end].contiguous()
            attn_out = attn_out[:, first:end].contiguous()

        # 2. Fused gated residual (in-place on x) + norm3 (reusing attn_out buffer!)
        norm3_x = fused_gated_res_ln(x, attn_out, gate1, self.norm3, reuse_upd=True)
        del attn_out

        # 3. Token-wise Cross-Attention + Fused Res-AdaLN + FFN + In-place Gated Residual
        # Chunking along L when B==1 keeps FFN intermediate peak < 0.7 GiB even at 1080p
        # while keeping every GEMM fully compute-bound on Blackwell/Hopper SMs.
        k_ctx, v_ctx = self.cross_attn._project_kv(context)
        seq_len = x.shape[1]
        if x.shape[0] == 1 and seq_len > _CHUNK_THRESHOLD:
            for start in range(0, seq_len, _CHUNK_TOKENS):
                stop = min(start + _CHUNK_TOKENS, seq_len)
                x_chunk = x[:, start:stop]
                ca_chunk = self.cross_attn._attend_chunk(norm3_x[:, start:stop], k_ctx, v_ctx)
                hidden_chunk = fused_res_adaln(
                    x_chunk, ca_chunk, scale2, shift2, self.norm2.eps, reuse_upd=True
                )
                del ca_chunk
                ffn_mid = self.ffn[0](hidden_chunk)
                del hidden_chunk
                ffn_mid = self.ffn[1](ffn_mid)
                ffn_out = self.ffn[2](ffn_mid)
                del ffn_mid
                gated_residual(x_chunk, ffn_out, gate2, inplace=True)
                del ffn_out
            del norm3_x, k_ctx, v_ctx
            return x

        ca_out = self.cross_attn._attend_chunk(norm3_x, k_ctx, v_ctx)
        del norm3_x, k_ctx, v_ctx
        hidden = fused_res_adaln(x, ca_out, scale2, shift2, self.norm2.eps, reuse_upd=True)
        del ca_out
        ffn_mid = self.ffn[0](hidden)
        del hidden
        ffn_mid = self.ffn[1](ffn_mid)
        ffn_out = self.ffn[2](ffn_mid)
        del ffn_mid
        return gated_residual(x, ffn_out, gate2, inplace=True)


class Head(nn.Module):
    """Output head for reconstructing video from transformer features."""

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # Layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # Modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        if e.dim() > 2:
            e = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
            e = [item.squeeze(2) for item in e]
            return self.head((self.norm(x) * (1 + e[1]) + e[0]).to(x.dtype))

        shift, scale = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        if (
            torch.is_inference_mode_enabled()
            and x.is_cuda
            and x.is_contiguous()
            and x.dtype == scale.dtype == torch.bfloat16
            and x.shape[-1] <= 8192
        ):
            return self.head(fused_adaln(x, scale, shift, self.norm.eps))
        return self.head((self.norm(x) * (1 + scale) + shift).to(x.dtype))


REFERENCE_KIND_BACKGROUND = 0
REFERENCE_KIND_EDITED_FRAME = 1
MAX_REFERENCE_FRAMES = 3


def pixel_frame_to_vae_anchor(frame_index, temporal_compression_ratio=4):
    """Map a pixel-frame index to Wan's causal VAE time and subframe id.

    Subframe id 0 is reserved for pixel frame 0.  Later pixel frames use
    ids 1..4 inside each four-frame VAE group.
    """
    frame_index = int(frame_index)
    temporal_compression_ratio = int(temporal_compression_ratio)
    if frame_index < 0:
        raise ValueError(f"frame_index must be non-negative, got {frame_index}")
    if temporal_compression_ratio <= 0:
        raise ValueError("temporal_compression_ratio must be positive")
    if temporal_compression_ratio != 4:
        raise ValueError("The baseline subframe embedding is defined for Wan's 4x temporal VAE")
    if frame_index == 0:
        return 0, 0
    latent_index = 1 + (frame_index - 1) // temporal_compression_ratio
    subframe_id = 1 + (frame_index - 1) % temporal_compression_ratio
    return latent_index, subframe_id


def build_incontext_position_ids(
    anchor_latent_indices,
    reference_frames,
    target_frames,
    source_frames,
    height,
    width,
    device,
):
    """Build explicit ``(t, h, w)`` coordinates for the three segments."""
    anchor_latent_indices = torch.as_tensor(anchor_latent_indices, device=device, dtype=torch.long)
    if anchor_latent_indices.ndim == 1 and reference_frames == 1:
        anchor_latent_indices = anchor_latent_indices.unsqueeze(1)
    if anchor_latent_indices.ndim != 2:
        raise ValueError("anchor_latent_indices must have shape [B, R]")
    if not 0 <= reference_frames <= MAX_REFERENCE_FRAMES:
        raise ValueError(
            f"Reference latent frames must lie inside [0, {MAX_REFERENCE_FRAMES}], "
            f"got {reference_frames}"
        )
    if anchor_latent_indices.shape[1] != reference_frames:
        raise ValueError(
            "anchor_latent_indices reference dimension must match reference_frames, "
            f"got {tuple(anchor_latent_indices.shape)} and {reference_frames}"
        )
    if target_frames != source_frames:
        raise ValueError(
            "Source and target latent lengths must match for aligned RoPE, got "
            f"target={target_frames}, source={source_frames}."
        )
    if torch.any(anchor_latent_indices < 0) or torch.any(anchor_latent_indices >= target_frames):
        raise ValueError(
            "anchor_latent_indices must point inside the target latent video: "
            f"values={anchor_latent_indices.tolist()}, target_frames={target_frames}"
        )

    spatial_h, spatial_w = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    spatial_h = spatial_h.reshape(-1)
    spatial_w = spatial_w.reshape(-1)

    all_positions = []
    for sample_anchor_times in anchor_latent_indices:
        temporal_ids = torch.cat(
            [
                sample_anchor_times,
                torch.arange(target_frames, device=device),
                torch.arange(source_frames, device=device),
            ]
        )
        token_times = temporal_ids.repeat_interleave(height * width)
        token_heights = spatial_h.repeat(reference_frames + target_frames + source_frames)
        token_widths = spatial_w.repeat(reference_frames + target_frames + source_frames)
        all_positions.append(torch.stack([token_times, token_heights, token_widths], dim=-1))
    return torch.stack(all_positions, dim=0)


@lru_cache(maxsize=8)
def _cached_rope_real(
    anchors_key,
    reference_frames,
    target_frames,
    source_frames,
    height,
    width,
    head_dim,
    device,
):
    freqs = torch.cat(
        [
            rope_params(1024, width_d)
            for width_d in (head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6), 2 * (head_dim // 6))
        ],
        dim=1,
    ).to(device)
    anchor_tensor = torch.tensor(anchors_key, device=device, dtype=torch.long)
    pos_ids = build_incontext_position_ids(
        anchor_latent_indices=anchor_tensor,
        reference_frames=reference_frames,
        target_frames=target_frames,
        source_frames=source_frames,
        height=height,
        width=width,
        device=device,
    )
    cis = precompute_rope_with_position_ids(pos_ids, freqs)
    return torch.view_as_real(cis).reshape(cis.shape[0], cis.shape[1], head_dim).contiguous()


class MoBackTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config["model_type"] != "t2v" or config.get("vsa_sparsity") is None:
            raise ValueError("Expected a Wan T2V expert with learned VSA gates")
        self.patch_size = tuple(config["patch_size"])
        self.dim = dim = config["dim"]
        self.freq_dim = config["freq_dim"]
        self.out_dim = config["out_dim"]
        self.text_len = config["text_len"]
        self.head_dim = dim // config["num_heads"]
        self.patch_embedding = nn.Conv3d(
            config["in_dim"], dim, self.patch_size, stride=self.patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(config["text_dim"], dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(self.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.block_adapters = None
        self.offload_blocks = None
        self.offload_scales = None
        self.blocks = nn.ModuleList(
            [
                WanAttentionBlock(
                    dim,
                    config["ffn_dim"],
                    config["num_heads"],
                    config["window_size"],
                    config["qk_norm"],
                    config["cross_attn_norm"],
                    config["eps"],
                )
                for _ in range(config["num_layers"])
            ]
        )
        for block in self.blocks:
            block.self_attn.enable_vsa(config["vsa_sparsity"])
        self.head = Head(dim, self.out_dim, self.patch_size, config["eps"])
        self.segment_role_embedding = nn.Embedding(3, dim)
        self.reference_kind_embedding = nn.Embedding(2, dim)
        self.anchor_subframe_embedding = nn.Embedding(5, dim)
        d = self.head_dim
        self.freqs = torch.cat(
            [rope_params(1024, width) for width in (d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6))],
            dim=1,
        )

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.
        """
        c = self.out_dim
        sizes = grid_sizes.tolist() if isinstance(grid_sizes, torch.Tensor) else grid_sizes
        out = []
        for u, v in zip(x, sizes):
            u = u[: math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum("fhwpqrc->cfphqwr", u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    @staticmethod
    def _validate_visual_inputs(x, source_latents, reference_latents):
        if not all(
            isinstance(item, torch.Tensor) and item.ndim == 5
            for item in (x, source_latents, reference_latents)
        ):
            raise ValueError(
                "x, source_latents, and reference_latents must be [B, C, F, H, W] tensors"
            )
        if x.shape[0] != source_latents.shape[0] or x.shape[0] != reference_latents.shape[0]:
            raise ValueError("Reference, target, and source batch sizes must match")
        if x.shape[1] != source_latents.shape[1] or x.shape[1] != reference_latents.shape[1]:
            raise ValueError("Reference, target, and source latent channels must match")
        if (
            x.shape[-2:] != source_latents.shape[-2:]
            or x.shape[-2:] != reference_latents.shape[-2:]
        ):
            raise ValueError("Reference, target, and source latent spatial sizes must match")
        if x.shape[2] != source_latents.shape[2]:
            raise ValueError("Source and target latent frame counts must match")
        if not 0 <= reference_latents.shape[2] <= MAX_REFERENCE_FRAMES:
            raise ValueError(
                "The baseline expects between 0 and "
                f"{MAX_REFERENCE_FRAMES} independently encoded reference images"
            )

    def forward(
        self,
        x,
        t,
        context,
        source_latents,
        reference_latents,
        anchor_latent_indices,
        reference_kind_ids,
        anchor_subframe_ids,
    ):
        self._validate_visual_inputs(x, source_latents, reference_latents)
        device, dtype = x.device, x.dtype
        batch_size = x.shape[0]
        reference_frames = reference_latents.shape[2]
        target_frames = x.shape[2]
        source_frames = source_latents.shape[2]

        # Validate index tensors on CPU when possible to avoid GPU-CPU syncs.
        def _normalize_indices(value, name, upper_bound):
            if isinstance(value, torch.Tensor):
                cpu_vals = value.detach().cpu().tolist()
                tensor = value.to(device=device, dtype=torch.long)
            else:
                tensor = torch.as_tensor(value, device=device, dtype=torch.long)
                cpu_vals = value
            if tensor.ndim == 1 and reference_frames == 1:
                tensor = tensor.unsqueeze(1)
                cpu_vals = [[v] for v in cpu_vals]
            expected_shape = (batch_size, reference_frames)
            if tensor.shape != expected_shape:
                raise ValueError(
                    f"{name} must have shape [B, R]={expected_shape}, got {tuple(tensor.shape)}"
                )
            for row in cpu_vals:
                for item in row:
                    if item < 0 or item >= upper_bound:
                        raise ValueError(f"{name} contains an out-of-range value: {cpu_vals}")
            return tensor, tuple(tuple(int(v) for v in row) for row in cpu_vals)

        anchor_latent_indices, anchors_key = _normalize_indices(
            anchor_latent_indices, "anchor_latent_indices", target_frames
        )
        reference_kind_ids, _ = _normalize_indices(reference_kind_ids, "reference_kind_ids", 2)
        anchor_subframe_ids, _ = _normalize_indices(anchor_subframe_ids, "anchor_subframe_ids", 5)

        visual_latents = torch.cat([reference_latents, x, source_latents], dim=2)
        features = self.patch_embedding(visual_latents)
        _, _, total_frames, patch_height, patch_width = features.shape
        if total_frames != reference_frames + target_frames + source_frames:
            raise RuntimeError("Patch embedding unexpectedly changed the temporal segment lengths")

        segment_shapes = ((1, patch_height, patch_width),) * reference_frames + (
            (target_frames, patch_height, patch_width),
            (source_frames, patch_height, patch_width),
        )
        vsa_layout = build_vsa_layout(segment_shapes, features.device)

        role = self.segment_role_embedding(torch.arange(3, device=device, dtype=torch.long)).to(
            features.dtype
        )
        features[:, :, :reference_frames] += role[0].view(1, -1, 1, 1, 1)
        features[:, :, reference_frames : reference_frames + target_frames] += role[1].view(
            1, -1, 1, 1, 1
        )
        features[:, :, reference_frames + target_frames :] += role[2].view(1, -1, 1, 1, 1)
        if reference_frames > 0:
            ref_condition = (
                self.reference_kind_embedding(reference_kind_ids)
                + self.anchor_subframe_embedding(anchor_subframe_ids)
            ).to(features.dtype)
            ref_condition = ref_condition.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)
            features[:, :, :reference_frames] += ref_condition

        hidden_states = features.flatten(2).transpose(1, 2).contiguous()
        del features, visual_latents

        if torch.is_inference_mode_enabled() and device.type == "cuda":
            rope_freqs = _cached_rope_real(
                anchors_key,
                reference_frames,
                target_frames,
                source_frames,
                patch_height,
                patch_width,
                self.head_dim,
                device,
            )
        else:
            self.freqs = self.freqs.to(device)
            rope_position_ids = build_incontext_position_ids(
                anchor_latent_indices=anchor_latent_indices,
                reference_frames=reference_frames,
                target_frames=target_frames,
                source_frames=source_frames,
                height=patch_height,
                width=patch_width,
                device=device,
            )
            rope_freqs = precompute_rope_with_position_ids(rope_position_ids, self.freqs)

        time_input_dtype = self.time_embedding[0].weight.dtype
        time_input = sinusoidal_embedding_1d(self.freq_dim, t).to(
            device=device, dtype=time_input_dtype
        )
        time_embed = self.time_embedding(time_input).to(dtype)
        modulation = self.time_projection(time_embed).unflatten(1, (6, self.dim))

        if any(item.shape[0] > self.text_len for item in context):
            raise ValueError("Query context exceeds the expert context length")
        context = self.text_embedding(
            torch.stack(
                [
                    nn.functional.pad(item, (0, 0, 0, self.text_len - item.shape[0]))
                    for item in context
                ]
            )
        )

        first = reference_frames * patch_height * patch_width
        end = first + target_frames * patch_height * patch_width
        last_index = len(self.blocks) - 1

        if self.offload_blocks is not None:
            hidden_states = run_offloaded_blocks(
                self.blocks,
                self.offload_blocks,
                self.block_adapters,
                hidden_states,
                modulation,
                context,
                rope_freqs,
                vsa_layout,
                (first, end),
                offload_scales=self.offload_scales,
            )
        else:
            for index, block in enumerate(self.blocks):
                prune_slice = (first, end) if index == last_index else None
                inputs = (hidden_states, modulation, context, rope_freqs, vsa_layout, prune_slice)
                if self.block_adapters is None and self.offload_scales is None:
                    hidden_states = block(*inputs)
                else:
                    hidden_states = run_offloaded_block(
                        block,
                        self.block_adapters[index] if self.block_adapters is not None else None,
                        inputs,
                        block_scales=self.offload_scales[index] if self.offload_scales is not None else None,
                    )
                del inputs

        target_tokens = self.head(hidden_states, time_embed)
        target_grid_sizes = [[target_frames, patch_height, patch_width]] * batch_size
        return torch.stack(self.unpatchify(target_tokens, target_grid_sizes))


def build_t2v_position_ids(batch_size, frames, height, width, device):
    """Build standard 3D Wan (t, h, w) coordinates for dense T2V tokens."""
    t_idx = torch.arange(frames, device=device)
    h_idx = torch.arange(height, device=device)
    w_idx = torch.arange(width, device=device)
    grid_t, grid_h, grid_w = torch.meshgrid(t_idx, h_idx, w_idx, indexing="ij")
    coords = torch.stack([grid_t.reshape(-1), grid_h.reshape(-1), grid_w.reshape(-1)], dim=-1)
    return coords.unsqueeze(0).expand(batch_size, -1, -1).contiguous()


@lru_cache(maxsize=8)
def _cached_t2v_rope_real(batch_size, frames, height, width, head_dim, device):
    freqs = torch.cat(
        [
            rope_params(1024, width_d)
            for width_d in (head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6), 2 * (head_dim // 6))
        ],
        dim=1,
    ).to(device)
    pos_ids = build_t2v_position_ids(1, frames, height, width, device)
    cis = precompute_rope_with_position_ids(pos_ids, freqs)
    real = torch.view_as_real(cis).reshape(1, cis.shape[1], head_dim)
    return real.expand(batch_size, -1, -1).contiguous()


class WanT2VTransformer(nn.Module):
    """Native Wan2.2-T2V-A14B expert (dense self-attention) for Stage-1 aligned T2V inference."""

    def __init__(self, config):
        super().__init__()
        if config.get("model_type", "t2v") != "t2v":
            raise ValueError(f"Expected a Wan T2V expert config, got {config.get('model_type')!r}")
        self.patch_size = tuple(config.get("patch_size", (1, 2, 2)))
        self.dim = dim = int(config["dim"])
        self.freq_dim = int(config.get("freq_dim", 256))
        self.in_dim = int(config.get("in_dim", 16))
        self.out_dim = int(config.get("out_dim", 16))
        self.text_len = int(config.get("text_len", 512))
        self.text_dim = int(config.get("text_dim", 4096))
        self.num_heads = int(config["num_heads"])
        self.head_dim = dim // self.num_heads
        eps = float(config.get("eps", 1e-6))
        window_size = tuple(config.get("window_size", (-1, -1)))
        qk_norm = bool(config.get("qk_norm", True))
        cross_attn_norm = bool(config.get("cross_attn_norm", True))

        self.patch_embedding = nn.Conv3d(
            self.in_dim, dim, self.patch_size, stride=self.patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(self.text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(self.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.block_adapters = None
        self.offload_blocks = None
        self.offload_scales = None
        self.blocks = nn.ModuleList(
            [
                WanAttentionBlock(
                    dim,
                    int(config["ffn_dim"]),
                    self.num_heads,
                    window_size,
                    qk_norm,
                    cross_attn_norm,
                    eps,
                )
                for _ in range(int(config["num_layers"]))
            ]
        )
        self.head = Head(dim, self.out_dim, self.patch_size, eps)
        d = self.head_dim
        self.freqs = torch.cat(
            [rope_params(1024, width) for width in (d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6))],
            dim=1,
        )

    def unpatchify(self, x, grid_sizes):
        c = self.out_dim
        sizes = grid_sizes.tolist() if isinstance(grid_sizes, torch.Tensor) else grid_sizes
        out = []
        for u, v in zip(x, sizes):
            u = u[: math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum("fhwpqrc->cfphqwr", u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def forward(self, x, t, context):
        if not isinstance(x, torch.Tensor) or x.ndim != 5:
            raise ValueError("x must be a [B, C, F, H, W] latent tensor")
        device, dtype = x.device, x.dtype
        batch_size = x.shape[0]
        features = self.patch_embedding(x)
        _, _, frames, patch_height, patch_width = features.shape
        hidden_states = features.flatten(2).transpose(1, 2).contiguous()
        del features

        if torch.is_inference_mode_enabled() and device.type == "cuda":
            rope_freqs = _cached_t2v_rope_real(
                batch_size, frames, patch_height, patch_width, self.head_dim, device
            )
        else:
            self.freqs = self.freqs.to(device)
            pos_ids = build_t2v_position_ids(batch_size, frames, patch_height, patch_width, device)
            rope_freqs = precompute_rope_with_position_ids(pos_ids, self.freqs)

        time_input_dtype = self.time_embedding[0].weight.dtype
        time_input = sinusoidal_embedding_1d(self.freq_dim, t).to(
            device=device, dtype=time_input_dtype
        )
        time_embed = self.time_embedding(time_input).to(dtype)
        modulation = self.time_projection(time_embed).unflatten(1, (6, self.dim))

        if isinstance(context, torch.Tensor):
            if context.shape[1] > self.text_len:
                raise ValueError("Query context exceeds the expert context length")
            if context.shape[1] < self.text_len:
                context = nn.functional.pad(context, (0, 0, 0, self.text_len - context.shape[1]))
            context = self.text_embedding(context)
        else:
            if any(item.shape[0] > self.text_len for item in context):
                raise ValueError("Query context exceeds the expert context length")
            context = self.text_embedding(
                torch.stack(
                    [
                        nn.functional.pad(item, (0, 0, 0, self.text_len - item.shape[0]))
                        for item in context
                    ]
                )
            )

        if self.offload_blocks is not None:
            hidden_states = run_offloaded_blocks(
                self.blocks,
                self.offload_blocks,
                self.block_adapters,
                hidden_states,
                modulation,
                context,
                rope_freqs,
                None,
                None,
            )
        else:
            for index, block in enumerate(self.blocks):
                inputs = (hidden_states, modulation, context, rope_freqs, None, None)
                if self.block_adapters is None:
                    hidden_states = block(*inputs)
                else:
                    hidden_states = run_offloaded_block(block, self.block_adapters[index], inputs)
                del inputs

        tokens = self.head(hidden_states, time_embed)
        grid_sizes = [[frames, patch_height, patch_width]] * batch_size
        return torch.stack(self.unpatchify(tokens, grid_sizes))
