"""File-bound RGB8/PCM decode without the general VIDEO color conversion path."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from .frame_grid import FPS


def _at_tick(frame, start):
    return (frame.pts is not None and frame.time_base is not None
            and abs(frame.pts * frame.time_base - start) <= frame.time_base)


def _float_pcm(frame, channels):
    values = frame.to_ndarray()
    if frame.format.is_planar:
        values = values.T
    else:
        values = values.reshape(-1, channels)
    if values.dtype.kind == "f":
        pcm = values.astype(np.float32)
        if values.dtype.itemsize > 4 and not np.array_equal(pcm.astype(values.dtype), values):
            raise ValueError("Source has float PCM values not representable in the lossless float32 master")
    elif values.dtype.kind == "i":
        scale = 1 << (8 * values.dtype.itemsize - 1)
        pcm = (values.astype(np.float64) / scale).astype(np.float32)
        if values.dtype.itemsize > 2 and not np.array_equal(pcm.astype(np.float64) * scale, values):
            raise ValueError("Source has integer PCM samples not representable in the lossless float32 master")
    elif values.dtype == np.uint8:
        pcm = (values.astype(np.float32) - 128.) / 128.
    else:
        raise ValueError("Unsupported exact PCM format; supply a separately verified float32 source track")
    if not np.isfinite(pcm).all():
        raise ValueError("Source PCM must be finite")
    return np.ascontiguousarray(pcm)


def decode_reframe_file(path):
    """Decode the staged, zero-origin file at its real display-order timestamps."""
    import av

    rgb = []
    shape = None
    path = Path(path).resolve(strict=True)
    with av.open(str(path), mode="r") as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) > 1:
            raise ValueError("Exact ReFrame input needs one video stream and at most one selected audio stream")
        video = container.streams.video[0]
        has_audio = bool(container.streams.audio)
        if video.average_rate != FPS:
            raise ValueError("Exact ReFrame input must already be constant 24fps")
        if video.metadata.get("rotate", "0") not in ("", "0"):
            raise ValueError("Apply orientation to the staged ReFrame clip upstream")
        for number, frame in enumerate(container.decode(video)):
            if not _at_tick(frame, Fraction(number, FPS)):
                raise ValueError(f"ReFrame source frame {number} is not on the zero-origin 24fps timeline")
            local = frame.to_ndarray(format="rgb24")
            if shape is not None and local.shape != shape:
                raise ValueError(f"ReFrame source changes raster at frame {number}")
            shape = local.shape
            rgb.append(local)
    if not rgb:
        raise ValueError("No ReFrame source frames decoded")
    images = torch.from_numpy(np.stack(rgb)).to(dtype=torch.float32).mul_(1.0 / 255.0)
    audio = None
    if has_audio:
        blocks, offset = [], 0
        with av.open(str(path), mode="r") as container:
            stream = container.streams.audio[0]
            for frame in container.decode(stream):
                if (not _at_tick(frame, Fraction(offset, stream.sample_rate))
                        or frame.sample_rate != stream.sample_rate or frame.layout.nb_channels != stream.channels):
                    raise ValueError("Source PCM changes format or has a nonzero start/gap on the staged timeline")
                blocks.append(_float_pcm(frame, stream.channels))
                offset += frame.samples
        if not blocks:
            raise ValueError("Source audio track has no decodable PCM")
        waveform = np.ascontiguousarray(np.concatenate(blocks, axis=0).T)
        audio = {"waveform": torch.from_numpy(waveform)[None], "sample_rate": stream.sample_rate}
    return images, audio, float(FPS)
