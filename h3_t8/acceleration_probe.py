"""Host and signal evidence for isolated experiments; no sampler or model policy."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import time


def commit_headroom():
    """Windows system commit is not process RSS or available physical RAM."""
    if os.name != "nt":
        return None
    import ctypes as ct

    class Performance(ct.Structure):
        _fields_ = [("cb", ct.c_uint32)] + [
            (name, ct.c_size_t) for name in "total limit peak physical free cache kernel paged nonpaged page".split()
        ] + [(name, ct.c_uint32) for name in ("handles", "processes", "threads")]

    info = Performance()
    info.cb = ct.sizeof(info)
    if not ct.windll.psapi.GetPerformanceInfo(ct.byref(info), info.cb) or not info.page:
        return None
    return max(0, info.limit - info.total) * info.page


def delivery_snapshot(directory, *, width, height, frames, inflight=1):
    """Possible buffers, not a sum, allocation promise, or rejection criterion."""
    import psutil
    import torch

    if any(type(n) is not int or n <= 0 for n in (width, height, frames, inflight)):
        raise ValueError("Positive integer geometry and frame counts required")
    mem = psutil.Process().memory_info()
    pinned = None
    fn = getattr(torch.cuda.memory, "host_memory_stats", None)
    if callable(fn) and torch.cuda.is_initialized():
        try:
            pinned = fn().get("allocated_bytes.all.current")
        except (RuntimeError, NotImplementedError, AttributeError):
            pass
    size = width * height * 3
    return dict(available_ram_bytes=psutil.virtual_memory().available,
                commit_available_bytes=commit_headroom(), process_rss_bytes=mem.rss,
                process_private_bytes=getattr(mem, "private", None),
                torch_pinned_bytes=pinned, output_free_bytes=shutil.disk_usage(Path(directory)).free,
                projected_rgb8_bytes=size * frames, projected_rgb32f_bytes=size * frames * 4,
                projected_inflight_rgb8_bytes=size * min(frames, inflight), frames=frames)


@contextmanager
def timed_method(obj, attr, spans, label, sync):
    """Scope one method on a worker-owned instance; keep the bound original callable."""
    old = vars(obj)
    present = attr in old
    previous = old.get(attr)
    fn = getattr(obj, attr)

    def observed(*args, **kwargs):
        sync()
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        sync()
        spans.append({"name": label, "seconds": time.perf_counter() - start})
        return result

    setattr(obj, attr, observed)
    try:
        yield
    finally:
        if present:
            setattr(obj, attr, previous)
        else:
            delattr(obj, attr)


def audio_observation(waveform, sample_rate):
    """Bounded windows, no normalization. Low-band energy alone cannot prove an artifact."""
    import torch
    if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3 or min(waveform.shape) < 1:
        raise ValueError("Expected nonempty [batch, channels, samples]")
    if type(sample_rate) is not int or sample_rate < 1:
        raise ValueError("Invalid sample rate")
    power, total, low, peak, tail, clipped = 0., 0., 0., 0., 0., 0
    window = max(8, sample_rate // 4)
    for part in waveform.detach().split(window, dim=-1):
        x = part.cpu().double()
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite decoded audio")
        peak = max(peak, float(x.abs().max()))
        clipped += int((x.abs() >= 1).sum())
        power += float(x.square().sum())
        tail = float(x.square().mean().sqrt())
        if x.size(-1) >= 8:
            bins = torch.fft.rfftfreq(x.size(-1), 1 / sample_rate)
            spec = torch.fft.rfft((x - x.mean(-1, keepdim=True)) * torch.hann_window(x.size(-1))).abs().square()
            total += float(spec.sum())
            low += float(spec[..., (bins >= 40) & (bins <= 130)].sum())
    return dict(sample_rate=sample_rate, samples=waveform.size(-1), peak=peak, at_full_scale=clipped,
                rms=(power / waveform.numel()) ** .5, last_window_rms=tail,
                energy_fraction_40_130_hz=low / total if total else None, quality_accepted=False)


def value_range_probe(chunks, spans):
    """Test a *single* current layout. No persistent peak across grids, windows, or requests."""
    import torch
    position = 0
    stats = {name: {"peak": 0., "rows": 0} for name, _, _ in spans}
    if len(stats) != len(spans) or any(not 0 <= start < end for _, start, end in spans):
        raise ValueError("Invalid row spans")
    first = None
    for v in chunks:
        if not v.numel() or not torch.isfinite(v).all():
            raise ValueError("Nonfinite or empty V chunk")
        if first is None:
            first = float(v.abs().max())
        for name, start, end in spans:
            a, b = max(position, start), min(position + len(v), end)
            if a < b:
                st = stats[name]
                st["peak"] = max(st["peak"], float(v[a-position:b-position].abs().max()))
                st["rows"] += b-a
        position += len(v)
    if first is None or any(stats[name]["rows"] != end-start for name, start, end in spans):
        raise ValueError("Incomplete V rows")
    return {"first_chunk_peak": first, "segments": stats,
            "out_of_first_range": [k for k, s in stats.items() if s["peak"] > first]}


@contextmanager
def capture_steps(guider, directory, indices, records):
    """Record unmodified inputs and selected callback states, never substitute a second noise draw."""
    from safetensors.torch import save_file
    import comfy.utils
    original = guider.sample
    previous = vars(guider).get("sample")
    present = "sample" in vars(guider)

    def sample(noise, latent_image, *args, **kw):
        callback = kw.get("callback")
        shapes = [x.shape for x in latent_image.unbind()]

        def save(name, packed):
            pair = packed.unbind() if getattr(packed, "is_nested", False) else comfy.utils.unpack_latents(packed, shapes)
            if len(pair) != 2 or [v.shape for v in pair] != shapes:
                raise ValueError("Unrecognized A/V callback state")
            data = {k: x.detach().cpu().contiguous().clone() for k, x in zip(("video", "audio"), pair)}
            file = Path(directory) / (name + ".safetensors")
            save_file(data, str(file))
            records.append(name)

        def observe(index, x0, x, steps, *a, **k):
            if index in indices or index == steps - 1:
                save(f"step{index+1:03d}_state", x)
                if x0 is not None:
                    save(f"step{index+1:03d}_denoised", x0)
            if callback is not None:
                return callback(index, x0, x, steps, *a, **k)

        save("input_noise", noise)
        kw["callback"] = observe
        return original(noise, latent_image, *args, **kw)

    guider.sample = sample
    try:
        yield
    finally:
        if present:
            guider.sample = previous
        else:
            del guider.sample
