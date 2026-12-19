"""Regression tests for native AV save, reload and in-flight reuse."""
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch

from h3_audio_t8_pkg import native_latent_checkpoint_advanced as checkpoint
from h3_audio_t8_pkg import nodes_native_latent_checkpoint_advanced as node
from h3_audio_t8_pkg.modular_sampling.legacy_pass_through_nodes import (
    MiniMaxH3NativeLatentCheckpointPassThroughSaveEXPT8 as Writer,
)
from test_native_latent_checkpoint_advanced import _latent


def _save(latent, root, **settings):
    return checkpoint.save_native_h3_av_checkpoint(latent, root, confirm_save=True, **settings)


@pytest.mark.parametrize("value", [torch.tensor(7), torch.tensor(.25), torch.tensor(3., dtype=torch.bfloat16),
                                   torch.tensor([1., 3.])[::2], torch.tensor(-1., dtype=torch.float16)])
def test_tensor_metadata_survives_scalar_and_singleton_stride(tmp_path, value):
    latent = _latent()
    latent["source_metadata"]["counter"] = value
    _, status, path, digest, manifest, _ = _save(latent, tmp_path)
    assert status == "SAVED_VERIFIED"
    loaded = checkpoint.load_native_h3_av_checkpoint(tmp_path, path, manifest, digest)
    actual = loaded[0]["source_metadata"]["counter"]
    assert actual.dtype == value.dtype and actual.shape == value.shape
    assert torch.equal(actual, value) and loaded[1] == "MATCH_EXTERNAL"


@pytest.mark.parametrize("key,stream", [("samples", 0), ("samples", 1), ("noise_mask", 0), ("noise_mask", 1)])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_bad_data_never_becomes_a_verified_checkpoint(tmp_path, key, stream, bad):
    latent = _latent()
    latent[key].unbind()[stream].view(-1)[-1] = bad
    with pytest.raises(ValueError, match="NaN|Inf|finite"):
        _save(latent, tmp_path)
    assert not list(tmp_path.rglob("*.safetensors"))


@pytest.mark.parametrize("axis", [3, 4])
def test_empty_spatial_latent_cannot_be_published(tmp_path, axis):
    latent = _latent(mask=False)
    video, audio = latent["samples"].unbind()
    latent["samples"] = type(latent["samples"])((video.narrow(axis, 0, 0), audio))
    with pytest.raises(ValueError, match="empty|positive"):
        _save(latent, tmp_path, verify_after_write=False)
    assert not list(tmp_path.rglob("*.safetensors"))


def test_pass_through_does_not_pin_first_latent_in_execution_list(tmp_path, monkeypatch):
    monkeypatch.setattr(node.folder_paths, "get_output_directory", lambda: str(tmp_path))
    execution = SimpleNamespace()
    monkeypatch.setattr(Writer, "hidden", SimpleNamespace(execution_list=execution, unique_id="17"), raising=False)
    latent = _latent()
    tracked = [weakref.ref(t) for k in ("samples", "noise_mask") for t in latent[k].unbind()]
    result = Writer.execute(av_latent=latent, confirm_save=True).result
    assert result[0] is latent
    receipt = result[1:5]
    del latent, result
    gc.collect()
    assert all(ref() is None for ref in tracked)
    again = _latent()
    second = Writer.execute(av_latent=again, confirm_save=True).result
    assert second[0] is again and second[1:5] == receipt
    assert json.loads(second[5])["reused_within_execution"] is True
    assert len(list(tmp_path.rglob("*.safetensors"))) == 1


def test_load_does_not_pair_a_new_latent_with_a_previous_file_digest(tmp_path, monkeypatch):
    first = _save(_latent(), tmp_path)
    second = _save(_latent(frames=39), tmp_path)
    read = checkpoint._read_checkpoint_file

    def changed(path):
        (tmp_path / second[2]).replace(path)
        return read(path)

    monkeypatch.setattr(checkpoint, "_read_checkpoint_file", changed)
    with pytest.raises(ValueError, match="changed|mismatch"):
        checkpoint.load_native_h3_av_checkpoint(tmp_path, first[2], expected_file_sha256=first[3])


def test_late_destination_does_not_get_overwritten(tmp_path, monkeypatch):
    # Another writer publishes between the existence check and placement.
    target = tmp_path / ("same" + checkpoint.CHECKPOINT_EXTENSION)
    monkeypatch.setattr(checkpoint, "_new_checkpoint_path", lambda *_: (target, target.name))
    exists = Path.exists
    raced = False

    def publish_after_probe(path):
        nonlocal raced
        found = exists(path)
        if path == target and not found and not raced:
            raced = True
            target.write_bytes(b"other completed writer")
        return found

    with monkeypatch.context() as patch:
        patch.setattr(Path, "exists", publish_after_probe)
        with pytest.raises(FileExistsError):
            _save(_latent(), tmp_path)
    assert raced and target.read_bytes() == b"other completed writer"
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_linkless_mount_still_requires_exclusive_rename(tmp_path, monkeypatch, platform):
    import ctypes
    import errno
    import os
    import sys

    src, dst = tmp_path / "private.tmp", tmp_path / "存档"
    src.write_bytes(b"new")

    def unsupported(*args):
        raise OSError(errno.EPERM, "no hardlinks")

    def rename(*args):
        paths = (os.fsencode(src), os.fsencode(dst))
        expected = (-100, paths[0], -100, paths[1], 1) if platform == "linux" else (*paths, 4)
        assert args == expected
        if dst.exists():
            return -1
        src.rename(dst)
        return 0

    fake = SimpleNamespace(renameat2=rename, renamex_np=rename)
    with monkeypatch.context() as patch:
        patch.setattr(os, "link", unsupported)
        patch.setattr(sys, "platform", platform)
        patch.setattr(ctypes, "CDLL", lambda *args, **kw: fake)
        patch.setattr(ctypes, "get_errno", lambda: errno.EEXIST)
        checkpoint._publish_posix(src, dst)
        src.write_bytes(b"later")
        with pytest.raises(FileExistsError):
            checkpoint._publish_posix(src, dst)
    assert dst.read_bytes() == b"new" and src.read_bytes() == b"later"
