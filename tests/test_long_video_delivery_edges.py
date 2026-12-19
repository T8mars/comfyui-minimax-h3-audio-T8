"""Regression checks for real candidate publication and accepted-window boundaries."""
import json
from pathlib import Path

import pytest
import torch

from h3_audio_t8_pkg import long_video_delivery as d
from h3_audio_t8_pkg.prompt_relay_long_video_advanced import project_prompt_relay_plan_to_long_video_window
from helpers import make_audio
from test_long_video_delivery import _candidate
from test_prompt_relay_long_video_advanced import _global_plan


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(d.folder_paths, "get_output_directory", lambda: str(tmp_path))


def test_projected_coordinates_cannot_be_shifted_twice():
    project = project_prompt_relay_plan_to_long_video_window
    plan = _global_plan()
    window, _, _ = project(plan, 1, 124, 22, 124/24, 226/24)
    with pytest.raises(ValueError, match="global Plan"):
        project(window, 1, 124, 22, 22/24, 124/24)


@pytest.mark.parametrize("stream", ["video", "audio"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_av_never_becomes_a_review_candidate(stream, bad):
    frames = torch.zeros(5, 128, 128, 3)
    audio = make_audio(5/24, sample_rate=32000, channels=2)
    (frames if stream == "video" else audio["waveform"]).flatten()[0] = bad
    with pytest.raises(ValueError, match="finite"):
        d.save_long_video_candidate(frames, audio, {}, "bad-av", 0, 0, False, candidate_id="test")
    assert not list(d.long_video_chain_root("bad-av").rglob("candidate.*"))


def test_two_writers_cannot_share_one_candidate_and_failed_writer_can_retry(monkeypatch):
    original = d._write_mp4_atomic
    seen = []

    def overlap(*args, **kwargs):
        if not seen:
            seen.append(1)
            with pytest.raises(FileExistsError):
                _candidate("overlap", 0, 0, "same", final=True)
            raise InterruptedError("first writer cancelled")
        return original(*args, **kwargs)

    monkeypatch.setattr(d, "_write_mp4_atomic", overlap)
    with pytest.raises(InterruptedError):
        _candidate("overlap", 0, 0, "same", final=True)
    candidate, _, _ = _candidate("overlap", 0, 0, "same", final=True)
    assert d.accept_long_video_candidate(candidate, True)[1]


@pytest.mark.parametrize("asset", ["candidate.mp4", "candidate.context.safetensors"])
def test_mutation_after_review_cannot_publish_different_bytes(monkeypatch, asset):
    candidate, _, _ = _candidate("reviewed", 0, 0, "same")
    original = d.shutil.copyfile

    def swapped(source, target):
        if source.name == asset:
            source.write_bytes(b"unreviewed data")
        return original(source, target)

    monkeypatch.setattr(d.shutil, "copyfile", swapped)
    with pytest.raises(OSError, match="checksum"):
        d.accept_long_video_candidate(candidate, True)
    root = d.long_video_chain_root("reviewed")
    assert not (root / d.MANIFEST_NAME).exists()
    assert not any(f.read_bytes() == b"unreviewed data" for f in (root / "accepted").iterdir())


@pytest.mark.parametrize("fault", ["same_length_shift", "null_start", "fractional_index", "duplicate_key"])
def test_bad_manifest_falls_back_without_overwriting_backup(fault):
    candidate, _, _ = _candidate("restore", 0, 0, "a", final=True)
    d.accept_long_video_candidate(candidate, True)
    path = d.long_video_chain_root("restore") / d.MANIFEST_NAME
    backup = path.with_name(d.MANIFEST_BACKUP_NAME)
    data = path.read_bytes()
    backup.write_bytes(data)
    obj = json.loads(data)
    segment = obj["segments"][0]
    if fault == "null_start":
        segment["timeline_start_frame"] = None
    elif fault == "fractional_index":
        segment["index"] = 0.75
    elif fault == "same_length_shift":
        segment["audio_end_sample"] += 1
        segment["audio_samples"] += 1
    serialized = json.dumps(obj)
    if fault == "duplicate_key":
        serialized = '{"revision":999,' + serialized[1:]
    path.write_text(serialized, encoding="utf8")
    restored, source = d.load_delivery_manifest("restore")
    assert source == "backup" and restored == json.loads(data)
    d._atomic_write_json(path, restored, keep_backup=True)
    assert backup.read_bytes() == data


def test_equal_pixel_count_wrong_dimensions_cannot_reshape_movie():
    candidate, _, _ = _candidate("dim", 0, 0, "a", final=True)
    d.accept_long_video_candidate(candidate, True)
    path = d.long_video_chain_root("dim") / d.MANIFEST_NAME
    obj = json.loads(path.read_bytes())
    obj["segments"][0].update(width=256, height=64)
    path.write_text(json.dumps(obj), encoding="utf8")
    with pytest.raises(ValueError, match="dimensions"):
        d.compose_accepted_long_video("dim")


def test_descriptor_missing_accept_fields_rejected_before_copy():
    candidate, _, _ = _candidate("descriptor", 0, 0, "a", final=True)
    path = Path(candidate)
    obj = json.loads(path.read_bytes())
    del obj["seed"]
    path.write_text(json.dumps(obj), encoding="utf8")
    with pytest.raises(ValueError, match="seed"):
        d.load_long_video_candidate_descriptor(candidate)
