"""Regression cases for staged writes and checked LOW -> HIGH restoration."""
import json
from pathlib import Path

import pytest
import torch
from comfy_extras.nodes_custom_sampler import BasicGuider, RandomNoise
from safetensors import safe_open

from h3_audio_t8_pkg.modular_sampling import storage
from h3_audio_t8_pkg.modular_sampling.fast_h3_v2 import build_stage
from h3_audio_t8_pkg.modular_sampling.results import sample_stage
from test_fast_h3_v2_core_sampler import model
from test_modular_results import inputs
from test_progressive_sampling_runtime import conditioning


@pytest.fixture(scope="module")
def low():
    return sample_stage(*inputs())[2]


@pytest.mark.parametrize("fault", ["missing_hash", "invalid_hash", "context", "not_object", "extra"])
def test_preflight_rejects_bad_manifest_before_loading_tensors(tmp_path, low, monkeypatch, fault):
    relative, _, raw = storage.save_stage(low, tmp_path)
    manifest = json.loads(raw)
    if fault == "missing_hash":
        del manifest["receipt_sha256"]
    elif fault == "invalid_hash":
        manifest["state_sha256"] = "not-a-digest"
    elif fault == "context":
        manifest["stage_context"].pop("audio_shape")
    elif fault == "not_object":
        manifest = []
    else:
        manifest["future"] = True
    path = tmp_path / relative
    path.write_text(json.dumps(manifest), encoding="utf-8")
    sha = storage.file_sha(path)
    monkeypatch.setattr(storage, "safe_open", lambda *a, **kw: pytest.fail("preflight opened tensors"))
    for read in (storage.probe_completed_stage, storage.load_stage):
        with pytest.raises(ValueError):
            read(tmp_path, relative, sha, "low_0_4")


@pytest.mark.parametrize("layer", ["payload", "receipt"])
def test_duplicate_embedded_keys_are_not_a_completed_stage(tmp_path, low, layer):
    relative, _, raw = storage.save_stage(low, tmp_path)
    path = tmp_path / relative
    manifest = json.loads(raw)
    state = path.parent / manifest["state_file"]
    with safe_open(str(state), framework="pt", device="cpu") as handle:
        tensors = {key: handle.get_tensor(key).clone() for key in handle.keys()}
        encoded = handle.metadata()["stage_json"]
    if layer == "payload":
        encoded = '{"schema":"discarded",' + encoded[1:]
    else:
        payload = json.loads(encoded)
        payload["receipt_json"] = '{"schema":"discarded",' + payload["receipt_json"][1:]
        encoded = json.dumps(payload)
    storage.save_file(tensors, str(state), metadata={"stage_json": encoded})
    manifest.update(state_sha256=storage.file_sha(state), state_bytes=state.stat().st_size)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)duplicate"):
        storage.load_stage(tmp_path, relative, storage.file_sha(path), "low_0_4")


@pytest.mark.parametrize("fault", ["truncated", "changed", "interrupted", "commit"])
def test_bad_write_never_publishes_or_keeps_orphan_data(tmp_path, low, monkeypatch, fault):
    prior, digest, _ = storage.save_stage(low, tmp_path)
    original = storage.save_file
    replace = storage.os.replace

    def bad_write(tensors, filename, **kwargs):
        original(tensors, filename, **kwargs)
        if fault == "interrupted":
            raise OSError("interrupted")
        with open(filename, "r+b") as handle:
            handle.seek(-1, 2)
            if fault == "truncated":
                handle.truncate()
            elif fault == "changed":
                value = handle.read(1)[0] ^ 1
                handle.seek(-1, 2)
                handle.write(bytes([value]))

    def fail_commit(src, dest):
        if Path(dest).name == "manifest.json":
            raise OSError("interrupted commit")
        return replace(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "save_file", bad_write)
        if fault == "commit":
            patch.setattr(storage.os, "replace", fail_commit)
        with pytest.raises((ValueError, OSError)):
            storage.save_stage(low, tmp_path)

    assert list(tmp_path.rglob("manifest.json")) == [tmp_path / prior]
    assert list(tmp_path.rglob("state.safetensors")) == [(tmp_path / prior).with_name("state.safetensors")]
    assert not list(tmp_path.rglob("*.partial"))
    assert storage.load_stage(tmp_path, prior, digest, "low_0_4")[3].verify() == low.verify()


@pytest.mark.parametrize("stream, fault", [(0, float("nan")), (1, float("inf"))])
def test_invalid_av_not_committed(tmp_path, stream, fault):
    value = sample_stage(*inputs())[2]
    value.denoised_output["samples"].unbind()[stream].fill_(fault)
    with pytest.raises(ValueError, match="nonfinite"):
        storage.save_stage(value, tmp_path)
    assert not list(tmp_path.rglob("manifest.json"))


def test_retry_after_commit_failure_can_resume_only_high(tmp_path, low, monkeypatch):
    replace = storage.os.replace

    def fail_once(src, dest):
        if Path(dest).name == "manifest.json":
            raise OSError("no space")
        return replace(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(storage.os, "replace", fail_once)
        with pytest.raises(OSError, match="no space"):
            storage.save_stage(low, tmp_path)
    relative, digest, _ = storage.save_stage(low, tmp_path)
    storage.probe_completed_stage(tmp_path, relative, digest, "low_0_4")
    restored = storage.load_stage(tmp_path, relative, digest, "low_0_4")[1]

    def high(source):
        prepared, sampler, sigmas, context, _ = build_stage(model(), source, "high_4_8", "dense_compat_exp")
        guider = BasicGuider.execute(prepared, conditioning()).result[0]
        return sample_stage(RandomNoise.execute(17).result[0], guider, sampler, sigmas, source, context)[2].verify()

    resumed = high(restored)
    assert resumed["execution"]["denoiser_evaluations"] == 4
    assert resumed["outputs"] == high(low.denoised_output)["outputs"]
    assert not torch.cuda.is_initialized()
