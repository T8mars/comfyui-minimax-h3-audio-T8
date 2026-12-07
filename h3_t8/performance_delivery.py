"""Deliver the assembled timelines with verifiable RGB and original PCM."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import uuid

import numpy as np
import torch

from . import long_video_delivery as media
from .performance_transfer import assemble_performance
from .reframe_delivery import _encode_master_and_proxy, _original_pcm


def deliver_performance(plan, takes, root, prefix):
    images, track, info = assemble_performance(plan, takes)
    return write_verified_rgb_master(images, track, info, root, prefix,
        source=plan.source, alpha=plan.alpha, schema="t8.h3.performance-delivery/v1", operation="Performance transfer")


def write_verified_rgb_master(images, track, info, root, prefix, *, source=None, alpha=None,
                              schema, operation):
    info = dict(info)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(prefix))[:32].strip("_-") or "performance"
    result = root / (name + "-" + uuid.uuid4().hex[:16])
    with tempfile.TemporaryDirectory(prefix=".performance-", dir=root) as temp:
        work = Path(temp)
        staged = work / "export"
        staged.mkdir()
        master, proxy = staged / "master.mkv", staged / "review.mp4"
        pcm_path, audio = _original_pcm(track, work)
        full = hashlib.sha256()
        fixed = hashlib.sha256()
        protected_count = 0

        def chunks():
            nonlocal full, fixed, protected_count
            full, fixed, protected_count = hashlib.sha256(), hashlib.sha256(), 0
            for index, frame in enumerate(images):
                pixels = (frame * 255).round().to(torch.uint8).contiguous().numpy()
                if alpha is not None:
                    owner = alpha[index].numpy() == 0
                    preserved = pixels[owner]
                    original = (source[index] * 255).round().to(torch.uint8).numpy()[owner]
                    if not np.array_equal(preserved, original):
                        raise ValueError(f"Unedited source pixels changed in frame {index}")
                    fixed.update(preserved)
                    protected_count += len(preserved)
                full.update(pixels)
                yield pixels.tobytes()

        _encode_master_and_proxy(media.resolve_ffmpeg(), work, master, proxy,
            geometry=(len(images), *info["native_raster"]), pcm_path=pcm_path,
            audio=audio, chunks=chunks, digest=lambda: full.hexdigest(), label=operation)
        info.update(schema=schema, protected_pixels=protected_count,
                    protected_rgb_sha256=fixed.hexdigest() if alpha is not None else None,
                    master=dict(sha256=media._sha256_file(master), decoded_rgb_sha256=full.hexdigest(), decoded_pcm=audio),
                    preview=dict(sha256=media._sha256_file(proxy), lossy=True))
        (staged / "delivery.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if result.exists():
            raise FileExistsError(f"Performance transfer delivery destination already exists: {result}")
        os.rename(staged, result)
    return result, info
