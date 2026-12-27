"""Compare the live AV manifest auditor with the unchanged formal mirror.

The mirror is loaded only as test code, with the live dependency modules, so
the original mask change can be tested separately from newer digest code.
"""
from __future__ import annotations

import hashlib
import importlib
from functools import lru_cache
import subprocess
from pathlib import Path
import sys
import types

import comfy.nested_tensor
import pytest
import torch

from h3_audio_t8_pkg.native_latent_timeline_advanced import (
    audit_native_h3_av_latent_resume_manifest as current_audit,
)
from test_native_latent_checkpoint_advanced import _latent


ROOT = Path(__file__).resolve().parents[1]
FORMAL_MIRROR = ROOT / "native_latent_timeline_advanced.py"
LIVE_RUNTIME = ROOT / "h3_t8/native_latent_timeline_advanced.py"
FORMAL_SHA256 = "084bf105c01df1768c1baecc9da2770113bdd88312fb50a24d626d3d9f3c6958"


@lru_cache(maxsize=2)
def _pinned_source(revision):
    return subprocess.check_output(
        ["git", "show", revision + ":h3_t8/native_latent_timeline_advanced.py"], cwd=ROOT,
    )


def _formal_source():
    # Packaging retired the root mirror; its byte-identical v1.78.1
    # replacement is the oracle, not the current implementation.
    data = (FORMAL_MIRROR.read_bytes() if FORMAL_MIRROR.is_file()
            else _pinned_source("c91776b5790b3c1fa719c63000aa688c3713ce8a"))
    assert hashlib.sha256(data).hexdigest() == FORMAL_SHA256
    return data


def _formal_audit(monkeypatch):
    alias = "_t8_formal_mask_legacy_parity"
    package = types.ModuleType(alias)
    package.__path__ = [str(ROOT)]
    monkeypatch.setitem(sys.modules, alias, package)
    for dependency in ("core", "long_video"):
        monkeypatch.setitem(
            sys.modules, f"{alias}.{dependency}",
            importlib.import_module(f"h3_audio_t8_pkg.{dependency}"),
        )
    name = f"{alias}.native_latent_timeline_advanced"
    module = types.ModuleType(name)
    module.__file__ = str(FORMAL_MIRROR)
    module.__package__ = alias
    monkeypatch.setitem(sys.modules, name, module)
    exec(compile(_formal_source(), module.__file__, "exec"), module.__dict__)
    return module.audit_native_h3_av_latent_resume_manifest


def test_historical_mask_patch_is_exact_and_live_runtime_preserves_both_checks():
    old = _formal_source().decode("utf8")
    before_mask_parts = """    if len(parts) != 2 or parts[0].ndim != 5 or parts[1].ndim != 4:
"""
    after_mask_parts = """    if len(parts) != 2 or parts[0].ndim not in (4, 5) or parts[1].ndim != 4:
"""
    before = """    masks = _mask_parts(av_latent)
    if masks is not None:
        if masks[0].shape != video.shape or masks[1].shape != audio.shape:
"""
    after = """    masks = _mask_parts(av_latent)
    if masks is not None:
        # Preserve both the latent-time one-channel mask and Core's native
        # SetLatentNoiseMask [F,1,H,W] form. Core interpolates its frame and
        # spatial dimensions for sampling; the LATENT retains source shape.
        broadcast_video_shape = (video.shape[0], 1, *video.shape[2:])
        native_pixel_mask = (masks[0].ndim == 4 and masks[0].shape[1] == 1
                             and all(size > 0 for size in masks[0].shape))
        if ((masks[0].shape not in (video.shape, broadcast_video_shape)
                and not native_pixel_mask)
                or masks[1].shape != audio.shape):
"""
    assert old.count(before_mask_parts) == 1
    assert old.count(before) == 1
    patched = _pinned_source("a98fcd1228d58ec63a412fc08e840773059dc34f").decode("utf8")
    assert patched == old.replace(before_mask_parts, after_mask_parts).replace(before, after)
    # Hashing and finite checks have changed independently since this patch.
    live = LIVE_RUNTIME.read_text(encoding="utf-8")
    assert live.count(after_mask_parts) == 1 and live.count(after) == 1


@pytest.mark.parametrize("frames,masked", ((22, False), (22, True),
                                            (124, False), (124, True)))
def test_legacy_no_mask_and_full_mask_manifest_are_byte_identical(
    monkeypatch, frames, masked,
):
    formal_audit = _formal_audit(monkeypatch)
    latent = _latent(frames=frames, mask=masked)
    arguments = {"checkpoint_id": f"old_{frames}_{masked}", "hash_chunk_megabytes": 1}
    formal = formal_audit(latent, **arguments)
    current = current_audit(latent, **arguments)
    assert current == formal
    assert current[3].encode("utf-8") == formal[3].encode("utf-8")
    assert current_audit(latent, expected_manifest_json=formal[3], **arguments) == (
        formal_audit(latent, expected_manifest_json=formal[3], **arguments))


def test_one_channel_mask_is_additive_not_a_legacy_reinterpretation(monkeypatch):
    formal_audit = _formal_audit(monkeypatch)
    latent = _latent(frames=22, mask=True)
    video_mask, audio_mask = latent["noise_mask"].unbind()
    compact = video_mask[:, :1].clone()
    latent["noise_mask"] = comfy.nested_tensor.NestedTensor((compact, audio_mask))
    with pytest.raises(ValueError, match="noise_mask shapes"):
        formal_audit(latent, checkpoint_id="new_broadcast")
    status, verified, digest, manifest = current_audit(
        latent, checkpoint_id="new_broadcast")
    assert status == "BASELINE_CREATED" and verified is False and len(digest) == 64
    assert current_audit(latent, checkpoint_id="new_broadcast",
                         expected_manifest_json=manifest)[0] == "MATCH"
    widened = _latent(frames=22, mask=True)
    widened["noise_mask"] = comfy.nested_tensor.NestedTensor((
        compact.expand_as(video_mask).clone(), audio_mask))
    assert current_audit(widened, checkpoint_id="new_broadcast")[2] != digest
    assert torch.equal(latent["samples"].unbind()[1], widened["samples"].unbind()[1])


def test_pixel_frame_mask_is_additive_and_kept_distinct_from_latent_time(monkeypatch):
    formal_audit = _formal_audit(monkeypatch)
    latent = _latent(frames=22, mask=True)
    video_mask, audio_mask = latent["noise_mask"].unbind()
    pixel_mask = torch.linspace(0, 1, 11 * 13).reshape(1, 1, 11, 13)
    latent["noise_mask"] = comfy.nested_tensor.NestedTensor((pixel_mask, audio_mask))
    with pytest.raises(ValueError, match="invalid nested AV noise_mask"):
        formal_audit(latent, checkpoint_id="native_pixel_mask")
    status, verified, digest, manifest = current_audit(
        latent, checkpoint_id="native_pixel_mask")
    assert status == "BASELINE_CREATED" and verified is False and len(digest) == 64
    assert current_audit(latent, checkpoint_id="native_pixel_mask",
                         expected_manifest_json=manifest)[0] == "MATCH"
    latent_time = _latent(frames=22, mask=True)
    latent_time["noise_mask"] = comfy.nested_tensor.NestedTensor((
        video_mask[:, :1].clone(), audio_mask))
    assert current_audit(latent_time, checkpoint_id="native_pixel_mask")[2] != digest
