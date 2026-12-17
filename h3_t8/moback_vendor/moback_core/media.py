"""Media alignment, tensor preparation, and PyAV/imageio I/O for ComfyUI-MoBack."""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF


def compute_pixel_alignment(vae_spatial_compression_ratio: int, dit_patch_size) -> tuple[int, int]:
    compression = int(vae_spatial_compression_ratio)
    patch_size = tuple(int(v) for v in dit_patch_size)
    return compression * patch_size[1], compression * patch_size[2]


def compute_output_size(
    height: int,
    width: int,
    resolution_mode: str,
    spatial_alignment: tuple[int, int],
    *,
    max_side: int = 720,
    fixed_height: int = 480,
    fixed_width: int = 832,
) -> tuple[int, int]:
    ah, aw = map(int, spatial_alignment)
    if resolution_mode == "original":
        out_h = ((int(height) + ah - 1) // ah) * ah
        out_w = ((int(width) + aw - 1) // aw) * aw
        return out_h, out_w
    if resolution_mode == "fixed":
        out_h, out_w = int(fixed_height), int(fixed_width)
        if out_h % ah or out_w % aw:
            raise ValueError(
                f"Fixed resolution ({out_h}x{out_w}) must be divisible by spatial alignment {(ah, aw)}."
            )
        return out_h, out_w
    if resolution_mode == "max_side":
        ms = int(max_side)
        if ms < max(ah, aw):
            raise ValueError(f"max_side ({ms}) must be at least {max(ah, aw)}.")
        scale = min(1.0, ms / max(int(height), int(width)))
        sh = max(1, round(int(height) * scale))
        sw = max(1, round(int(width) * scale))
        out_h = max(ah, round(sh / ah) * ah)
        out_w = max(aw, round(sw / aw) * aw)
        if out_h > ms or out_w > ms:
            red = min(ms / out_h, ms / out_w)
            out_h = max(ah, math.floor(out_h * red / ah) * ah)
            out_w = max(aw, math.floor(out_w * red / aw) * aw)
        return out_h, out_w
    raise ValueError(f"Unknown resolution_mode: {resolution_mode!r}")


def symmetric_padding(input_size: tuple[int, int], output_size: tuple[int, int]) -> tuple[int, int, int, int]:
    ih, iw = map(int, input_size)
    oh, ow = map(int, output_size)
    dh = oh - ih
    dw = ow - iw
    top = dh // 2
    bottom = dh - top
    left = dw // 2
    right = dw - left
    return left, right, top, bottom


def transform_comfy_images(
    images: torch.Tensor,
    output_size: tuple[int, int],
    padding: tuple[int, int, int, int] | None = None,
) -> torch.Tensor:
    """Convert ComfyUI IMAGE [N, H, W, C] in [0, 1] -> [N, 3, H_out, W_out] in [-1, 1]."""
    tensor = images[..., :3].detach().to(device="cpu", dtype=torch.float32).permute(0, 3, 1, 2).clamp(0.0, 1.0)
    if padding is None:
        tensor = TF.resize(tensor, list(output_size), antialias=True)
    elif any(padding):
        left, right, top, bottom = padding
        tensor = F.pad(tensor, (left, right, top, bottom), mode="replicate")
    return tensor.mul_(2.0).sub_(1.0)


def read_video_frames_from_path(
    path: str | Path,
    indices: list[int],
) -> tuple[torch.Tensor, float]:
    """Decode exact RGB frames at `indices` from a video file using PyAV -> [N, H, W, 3] float32 in [0, 1]."""
    import av

    needed = set(indices)
    max_idx = max(needed)
    decoded: dict[int, np.ndarray] = {}
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {path}")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = stream.average_rate or stream.guessed_rate
        fps = float(rate) if rate else 24.0
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in needed:
                decoded[idx] = frame.to_ndarray(format="rgb24")
                if len(decoded) == len(needed):
                    break
            if idx >= max_idx:
                break
    missing = needed - set(decoded)
    if missing:
        raise ValueError(
            f"Requested frame index {min(missing)} exceeds available frames in {path}."
        )
    stacked = np.stack([decoded[i] for i in indices], axis=0)
    return torch.from_numpy(stacked).to(dtype=torch.float32).div_(255.0), fps


def extract_comfy_video_frames(
    video=None,
    images: torch.Tensor | None = None,
    *,
    indices: list[int],
    fallback_fps: float = 24.0,
) -> tuple[torch.Tensor, float]:
    """Extract exact frame indices from either a ComfyUI VIDEO or IMAGE batch."""
    if video is None and images is None:
        raise ValueError("Connect either a 'video' (VIDEO) or 'images' (IMAGE) input.")

    if images is not None:
        total = int(images.shape[0])
        if max(indices) >= total or min(indices) < 0:
            raise ValueError(
                f"Requested frame indices [{min(indices)}..{max(indices)}] are out of range "
                f"for IMAGE batch of length {total}."
            )
        idx_t = torch.tensor(indices, dtype=torch.long, device=images.device)
        selected = images.index_select(0, idx_t)[..., :3].detach().to(device="cpu", dtype=torch.float32)
        return selected, float(fallback_fps)

    # ComfyUI native VIDEO object
    try:
        from comfy_api.latest import InputImpl

        if isinstance(video, InputImpl.VideoFromFile) and video.get_active_trim_window() == (0, 0):
            src = video.get_stream_source()
            if isinstance(src, (str, Path)):
                return read_video_frames_from_path(src, indices)
    except Exception:
        pass

    components = video.get_components()
    comp_images = components.images
    total = int(comp_images.shape[0])
    if max(indices) >= total or min(indices) < 0:
        raise ValueError(
            f"Requested frame indices [{min(indices)}..{max(indices)}] exceed input VIDEO length ({total})."
        )
    idx_t = torch.tensor(indices, dtype=torch.long, device=comp_images.device)
    selected = comp_images.index_select(0, idx_t)[..., :3].detach().to(device="cpu", dtype=torch.float32)
    fps = float(Fraction(components.frame_rate).limit_denominator(1_000_000))
    return selected, fps


def write_mp4_from_comfy_images(path: Path, images: torch.Tensor, fps: float) -> Path:
    """Encode ComfyUI IMAGE [F, H, W, 3] float32 [0, 1] into an H.264 MP4 file."""
    frames = (
        images[..., :3]
        .detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    pix_fmt = "yuv444p" if any(n % 2 for n in frames.shape[1:3]) else "yuv420p"
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import imageio.v2 as imageio

        with TemporaryDirectory(dir=path.parent) as scratch:
            staged = Path(scratch) / path.name
            with imageio.get_writer(
                staged,
                fps=float(fps),
                codec="libx264",
                quality=8,
                macro_block_size=1,
                pixelformat=pix_fmt,
                ffmpeg_params=["-threads", "2", "-movflags", "+faststart"],
            ) as writer:
                for frame in frames:
                    writer.append_data(frame)
            staged.replace(path)
        return path
    except ImportError:
        import av

        rate = Fraction(float(fps)).limit_denominator(10000)
        with av.open(str(path), mode="w") as container:
            stream = container.add_stream("libx264", rate=rate)
            stream.height, stream.width = int(frames.shape[1]), int(frames.shape[2])
            stream.pix_fmt = pix_fmt
            for frame_np in frames:
                frame = av.VideoFrame.from_ndarray(frame_np, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        return path
