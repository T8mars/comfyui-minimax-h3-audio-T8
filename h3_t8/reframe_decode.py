"""File-bound RGB8/PCM decode without the general VIDEO color conversion path."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from .frame_grid import FPS


def _at_tick(frame, start):
    return (frame.pts is not None and frame.time_base is not None
            and frame.time_base > 0
            and abs(frame.pts * frame.time_base - start) <= frame.time_base / 2)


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
        stream = container.streams.audio[0] if container.streams.audio else None
        rate = stream.sample_rate if stream is not None else None
        channels = stream.channels if stream is not None else None
        if stream is not None and (not rate or rate <= 0 or not channels or channels <= 0):
            raise ValueError("Invalid ReFrame source PCM rate or channel count")
        if video.average_rate != FPS:
            raise ValueError("Exact ReFrame input must already be constant 24fps")
        if video.metadata.get("rotate", "0") not in ("", "0"):
            raise ValueError("Apply orientation to the staged ReFrame clip upstream")
        # Read both tracks through one handle so replacing a staged path cannot mix two clips.
        blocks, offset = [], 0
        previous = None
        tracks = [video] if stream is None else [video, stream]
        for packet in container.demux(*tracks):
            for frame in packet.decode():
                if packet.stream.index == video.index:
                    if getattr(frame, "rotation", 0) % 360:
                        raise ValueError("Apply orientation to the staged ReFrame clip upstream")
                    number = len(rgb)
                    if (not _at_tick(frame, Fraction(number, FPS))
                            or (previous is not None and frame.pts * frame.time_base <= previous)):
                        raise ValueError(f"ReFrame source frame {number} is not on the zero-origin 24fps timeline")
                    previous = frame.pts * frame.time_base
                    local = frame.to_ndarray(format="rgb24")
                    if shape is not None and local.shape != shape:
                        raise ValueError(f"ReFrame source changes raster at frame {number}")
                    shape = local.shape
                    rgb.append(local)
                else:
                    if (not _at_tick(frame, Fraction(offset, rate))
                            or frame.sample_rate != rate or frame.layout.nb_channels != channels):
                        raise ValueError("Source PCM changes format or has a nonzero start/gap on the staged timeline")
                    blocks.append(_float_pcm(frame, channels))
                    offset += frame.samples
    if not rgb:
        raise ValueError("No ReFrame source frames decoded")
    images = torch.from_numpy(np.stack(rgb)).to(dtype=torch.float32).mul_(1.0 / 255.0)
    audio = None
    if stream is not None:
        if not blocks:
            raise ValueError("Source audio track has no decodable PCM")
        waveform = np.ascontiguousarray(np.concatenate(blocks, axis=0).T)
        audio = {"waveform": torch.from_numpy(waveform)[None], "sample_rate": rate}
    return images, audio, float(FPS)
