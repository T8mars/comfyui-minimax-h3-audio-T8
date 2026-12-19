"""In-process native ComfyUI execution engine for MoBack-Turbo.

Integrates directly with ComfyUI's model_management, ProgressBar, and interrupt handling,
supporting both sharded BF16 bundles and single-file BF16/FP8/scaled-FP8 checkpoints
on Linux and Windows without subprocess cold starts.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import logging
from pathlib import Path
from types import SimpleNamespace

import torch

from .moback_core.media import (
    compute_output_size,
    compute_pixel_alignment,
    symmetric_padding,
    transform_comfy_images,
)
from .moback_core.models.loading import (
    load_expert,
    load_query,
    load_vae,
    read_expert_config,
)
from .moback_core.models.transformer import _cached_rope_real, _cached_t2v_rope_real, pixel_frame_to_vae_anchor
from .moback_core.models.vae import encode_vae_reference_images, encode_vae_video
from .moback_core.ops._triton import scoped_attention_backend as _scoped_attention_backend
from .moback_core.ops.segmented_vsa import build_vsa_layout
from .moback_core.sampler import LightX2VFourStep

logger = logging.getLogger("ComfyUI-MoBack")


@dataclass(frozen=True)
class MoBackModelSpec:
    high_path: Path
    low_path: Path
    high_lora: Path | None
    low_lora: Path | None
    query_dir: Path
    qwen_path: Path
    vae_path: Path
    cache_models: bool = True


class _ModelCache:
    """Optional CPU-RAM cache so repeated prompt/seed runs skip disk I/O."""

    def __init__(self):
        self.vae_key = None
        self.vae = None
        self.expert_keys = {}
        self.experts = {}

    def clear(self):
        self.vae_key = None
        self.vae = None
        self.expert_keys.clear()
        self.experts.clear()
        # T8: device tensors in these LRUs also survive deletion of the experts.
        _cached_rope_real.cache_clear()
        _cached_t2v_rope_real.cache_clear()
        build_vsa_layout.cache_clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_vae(self, vae_path: Path, device: torch.device, offload_vae_cache: bool, *, use_cache: bool):
        key = str(vae_path)
        if use_cache and self.vae_key == key and self.vae is not None:
            vae = self.vae
            vae.model.offload_cache = offload_vae_cache
            vae.to(device, torch.bfloat16)
            if device.type == "cuda":
                vae.model.enable_channels_last_3d()
            return vae
        args = SimpleNamespace(vae=vae_path, offload_vae_cache=offload_vae_cache)
        vae = load_vae(args, device)
        if use_cache:
            self.vae_key = key
            self.vae = vae
        return vae

    def park_vae_cpu(self, vae, *, use_cache: bool):
        if use_cache and vae is self.vae:
            vae.to("cpu")
        else:
            del vae

    def get_expert(
        self,
        branch: str,
        expert_path: Path,
        lora_path: Path | None,
        device: torch.device,
        *,
        offload: bool,
        use_cache: bool,
    ):
        # Only cache CPU-offloaded experts in host RAM to avoid pinning GPU VRAM between runs.
        key = (str(expert_path), str(lora_path) if lora_path else None, offload)
        if use_cache and offload and self.expert_keys.get(branch) == key and branch in self.experts:
            model = self.experts[branch]
            for name, module in model.named_children():
                if name != "blocks":
                    module.to(device)
            return model
        if branch in self.experts and self.expert_keys.get(branch) != key:
            del self.experts[branch]
            self.expert_keys.pop(branch, None)
            gc.collect()
        model = load_expert(expert_path, lora_path, device, offload=offload)
        if use_cache and offload:
            self.expert_keys[branch] = key
            self.experts[branch] = model
        return model

    def park_expert(self, branch: str, model, *, use_cache: bool, offload: bool):
        if use_cache and offload and self.experts.get(branch) is model:
            for name, module in model.named_children():
                if name != "blocks":
                    module.to("cpu")
        else:
            del model


MODEL_CACHE = _ModelCache()


def resolve_memory_plan(memory_mode: str, offload_vae_cache: bool, device: torch.device) -> tuple[bool, bool, bool]:
    """Return (offload_dit, low_vram, effective_offload_vae_cache)."""
    if memory_mode == "auto":
        vram_gib = (
            torch.cuda.get_device_properties(device).total_memory / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        if vram_gib >= 78.0:
            offload_dit, low_vram, vae_offload = False, False, offload_vae_cache
        elif vram_gib >= 46.0:
            offload_dit, low_vram, vae_offload = True, False, offload_vae_cache
        elif vram_gib >= 23.0:
            offload_dit, low_vram, vae_offload = True, True, offload_vae_cache
        else:
            offload_dit, low_vram, vae_offload = True, True, True
        logger.info(
            "[MoBack] Auto memory mode on %.1f GiB GPU -> offload_dit=%s, low_vram=%s, offload_vae_cache=%s",
            vram_gib,
            offload_dit,
            low_vram,
            vae_offload,
        )
        return offload_dit, low_vram, vae_offload

    if memory_mode == "resident":
        return False, False, offload_vae_cache
    if memory_mode == "offload_dit":
        return True, False, offload_vae_cache
    if memory_mode == "low_vram":
        return True, True, offload_vae_cache
    if memory_mode == "ultra_low_vram":
        return True, True, True
    raise ValueError(f"Unknown memory_mode: {memory_mode!r}")


def _comfy_helpers():
    try:
        from comfy import model_management as mm
        from comfy.utils import ProgressBar

        return mm, ProgressBar
    except ImportError:
        class _DummyMM:
            @staticmethod
            def throw_exception_if_processing_interrupted():
                pass

            @staticmethod
            def free_memory(*_args, **_kwargs):
                pass

            @staticmethod
            def soft_empty_cache():
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        class _DummyPB:
            def __init__(self, total):
                self.total = total

            def update_absolute(self, value):
                pass

        return _DummyMM, _DummyPB


@torch.inference_mode()
def run_moback_edit(
    spec: MoBackModelSpec,
    *,
    source_frames: torch.Tensor,
    fps: float,
    task: str,
    prompt: str,
    seed: int,
    reference_frames: torch.Tensor | None,
    anchor_local_indices: list[int],
    resolution_mode: str,
    max_side: int,
    width: int,
    height: int,
    memory_mode: str,
    offload_vae_cache: bool,
    attention_backend: str,
    device: torch.device,
) -> torch.Tensor:
    """Run MoBack-Turbo end-to-end in-process and return ComfyUI IMAGE [F, H, W, 3] in [0, 1]."""
    mm, ProgressBar = _comfy_helpers()
    progress = ProgressBar(8)

    if device.type != "cuda":
        raise RuntimeError("MoBack-Turbo requires a CUDA GPU with BF16 support.")

    mm.throw_exception_if_processing_interrupted()
    mm.free_memory(float("inf"), device)
    mm.soft_empty_cache()

    offload_dit, low_vram, eff_vae_offload = resolve_memory_plan(memory_mode, offload_vae_cache, device)
    config = read_expert_config(spec.low_path)

    # T8: restoring CPU and selected-device RNG also covers random module
    # initialization during model loading, including interrupted requests.
    with (
        _scoped_attention_backend(attention_backend),
        torch.cuda.device(device),
        torch.random.fork_rng(devices=[device]),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        # Phase 1: VAE encode source clip + optional references
        mm.throw_exception_if_processing_interrupted()
        vae = MODEL_CACHE.get_vae(spec.vae_path, device, eff_vae_offload, use_cache=spec.cache_models)
        alignment = compute_pixel_alignment(vae.config.spatial_compression_ratio, config["patch_size"])

        orig_h, orig_w = int(source_frames.shape[1]), int(source_frames.shape[2])
        out_size = compute_output_size(
            orig_h,
            orig_w,
            resolution_mode,
            alignment,
            max_side=max_side,
            fixed_height=height,
            fixed_width=width,
        )
        padding = symmetric_padding((orig_h, orig_w), out_size) if resolution_mode == "original" else None

        src_norm = transform_comfy_images(source_frames, out_size, padding)
        pixels = src_norm.unsqueeze(0)  # [1, F, 3, H, W]
        if reference_frames is not None and reference_frames.shape[0] > 0:
            if tuple(reference_frames.shape[1:3]) != (orig_h, orig_w):
                raise ValueError(
                    f"Reference image resolution {tuple(reference_frames.shape[1:3])} must match "
                    f"source video resolution {(orig_h, orig_w)}."
                )
            ref_norm = transform_comfy_images(reference_frames, out_size, padding).unsqueeze(0)
        else:
            ref_norm = src_norm.new_empty((1, 0, 3, *out_size))

        # torch.manual_seed would also reseed every other GPU.
        torch.cuda.manual_seed(seed)
        clean = encode_vae_video(vae, pixels.to(device), 1).bfloat16()
        reference = encode_vae_reference_images(
            vae, ref_norm.to(device), 1, empty_latent_template=clean
        ).bfloat16()

        mapped = [pixel_frame_to_vae_anchor(i) for i in anchor_local_indices]
        anchor_tensor = torch.tensor([anchor_local_indices], dtype=torch.long)
        kinds = torch.full_like(anchor_tensor, 0 if task == "B" else 1)
        visual_cpu = dict(
            source_latents=clean.cpu(),
            reference_latents=reference.cpu(),
            reference_kind_ids=kinds,
            anchor_latent_indices=torch.tensor([[i[0] for i in mapped]], dtype=torch.long),
            anchor_subframe_ids=torch.tensor([[i[1] for i in mapped]], dtype=torch.long),
        )
        latent = torch.randn(
            clean.shape,
            device=device,
            dtype=torch.float32,
            generator=torch.Generator(device=device).manual_seed(seed),
        ).cpu()
        del clean, reference
        MODEL_CACHE.park_vae_cpu(vae, use_cache=spec.cache_models)
        del vae  # T8: drop caller's reference before loading the next stage
        gc.collect()
        mm.soft_empty_cache()
        progress.update_absolute(1)

        # Phase 2: Qwen3-VL multimodal query conditioning
        mm.throw_exception_if_processing_interrupted()
        q_args = SimpleNamespace(model=spec.query_dir, qwen=spec.qwen_path, low_vram=low_vram)
        query = load_query(q_args, device)
        context_cpu = (
            query(
                [prompt],
                task="video",
                source_videos=pixels,
                video_fps=[fps],
                reference_images=ref_norm,
                anchor_pixel_indices=anchor_tensor,
                reference_kind_ids=kinds,
                drop_reference_images=False,
            )[0]
            .bfloat16()
            .cpu()
        )
        del query, pixels, ref_norm, src_norm
        gc.collect()
        mm.soft_empty_cache()
        progress.update_absolute(2)

        # Phase 3 & 4: High-noise (steps 0, 1) and Low-noise (steps 2, 3) DiT experts
        scheduler = LightX2VFourStep(device, shift=5)
        expert_specs = (
            ("high", (0, 1), spec.high_path, spec.high_lora),
            ("low", (2, 3), spec.low_path, spec.low_lora),
        )
        step_progress = 2
        for branch, steps, expert_path, expert_lora in expert_specs:
            mm.throw_exception_if_processing_interrupted()
            gc.collect()
            mm.soft_empty_cache()
            model = MODEL_CACHE.get_expert(
                branch,
                expert_path,
                expert_lora,
                device,
                offload=offload_dit,
                use_cache=spec.cache_models,
            )
            latent_gpu = latent.to(device)
            context_gpu = context_cpu.to(device)
            visual_gpu = {k: v.to(device) for k, v in visual_cpu.items()}
            for idx in steps:
                mm.throw_exception_if_processing_interrupted()
                t = scheduler.timesteps[idx]
                velocity = model(latent_gpu.bfloat16(), t.expand(1), [context_gpu], **visual_gpu).float()
                latent_gpu = scheduler.step(velocity, t, latent_gpu)[0]
                if not torch.isfinite(latent_gpu).all():
                    raise FloatingPointError(f"Non-finite latents at step {idx + 1}")
                step_progress += 1
                progress.update_absolute(step_progress)
            latent = latent_gpu.cpu()
            del latent_gpu, context_gpu, visual_gpu, velocity
            MODEL_CACHE.park_expert(branch, model, use_cache=spec.cache_models, offload=offload_dit)
            del model  # T8: do not retain both experts when running uncached
            gc.collect()
            mm.soft_empty_cache()

        del visual_cpu, context_cpu

        # Phase 5: VAE decode -> ComfyUI IMAGE [F, H, W, 3] in [0, 1]
        mm.throw_exception_if_processing_interrupted()
        vae = MODEL_CACHE.get_vae(spec.vae_path, device, eff_vae_offload, use_cache=spec.cache_models)
        video = vae.decode(latent.to(device).bfloat16()).sample[0].permute(1, 0, 2, 3).float()
        del latent
        MODEL_CACHE.park_vae_cpu(vae, use_cache=spec.cache_models)
        del vae  # T8: drop caller's reference before loading the next stage
        gc.collect()
        mm.soft_empty_cache()

        if padding:
            left, _, top, _ = padding
            video = video[..., top : top + orig_h, left : left + orig_w]

        # [-1, 1] [F, 3, H, W] -> [0, 1] [F, H, W, 3] CPU float32
        out_images = video.clamp_(-1.0, 1.0).add_(1.0).mul_(0.5).permute(0, 2, 3, 1).contiguous().cpu()
        del video
        progress.update_absolute(8)
        return out_images
