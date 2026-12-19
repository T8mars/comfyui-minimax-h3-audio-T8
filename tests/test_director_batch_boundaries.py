"""Offline Director batch boundaries: real AV clocks, frozen seeds and safe retries."""
import json

import av
import numpy as np
import pytest

from h3_audio_t8_pkg import director_batch as db
from h3_audio_t8_pkg.director_project import atomic_json, file_sha, sha
from test_director_batch import _create, _receipt, _setup


MAX_SEED = 2**64 - 1


def test_last_valid_sequential_seed_but_not_rollover(tmp_path):
    store, batch_id, project, _ = _setup(tmp_path)
    _create(store, batch_id, project, MAX_SEED - 1)
    assert [i["seed"] for i in db.load_batch(store, batch_id)["items"]] == [MAX_SEED - 1, MAX_SEED]
    with pytest.raises(ValueError, match="种子"):
        db.batch_selection(project, MAX_SEED)


def test_explicit_seeds_do_not_consume_unused_base_range(tmp_path):
    store, batch_id, project, _ = _setup(tmp_path)
    ids = [s["id"] for s in project["doc"]["shots"]]
    selected = {ids[0]: MAX_SEED, ids[1]: 0}
    plans = [{"prompt": {}, "seed": v} for v in selected.values()]
    db.create_batch(store, batch_id, project, MAX_SEED, plans, {}, seed_map=selected)
    assert db.load_batch(store, batch_id)["selection"]["seed_map"] == selected


@pytest.mark.parametrize("damage", ["list", "doc", "shot", "item", "moved-seeds"])
def test_damaged_frozen_snapshot_is_not_a_new_configuration(tmp_path, damage):
    store, batch_id, project, _ = _setup(tmp_path)
    batch = _create(store, batch_id, project, 12)
    if damage == "list":
        batch = []
    elif damage == "doc":
        batch["project"]["doc"] = None
    elif damage == "shot":
        batch["project"]["doc"]["shots"][0] = None
    elif damage == "item":
        batch["items"][0] = None
    else:
        # A legacy batch has no independent base_seed field.
        batch["base_seed"] = 12
        for item in batch["items"]:
            item["seed"] += 1
    path = store.root / "batches" / f"{batch_id}.json"
    atomic_json(path, batch)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="批次"):
        db.load_batch(store, batch_id)
    assert path.read_bytes() == before


@pytest.mark.parametrize("bad", [None, {}, {"state": "reconnecting"}, {"state": None},
                                 {"state": "error", "outputs": []}, {"state": "unknown", "prompt_id": "other"}])
def test_non_authoritative_status_cannot_offer_retry(tmp_path, bad):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 12)
    path, record = _receipt(store, batch, 0)
    atomic_json(path, {**record, "core_epoch": "old"})
    before = path.read_bytes()
    row = db.batch_status(store, batch_id, lambda _: bad, output, core_epoch="new")["items"][0]
    assert row["state"] == "needs_review"
    assert row["retry_available"] is False
    assert path.read_bytes() == before


@pytest.mark.parametrize("damage", ["wrong-attempt", "malformed-epoch"])
def test_stale_history_requires_a_real_matching_receipt(tmp_path, damage):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 12)
    path, receipt = _receipt(store, batch, 0)
    receipt["core_epoch"] = "older" if damage == "wrong-attempt" else {"invalid": 1}
    if damage == "wrong-attempt":
        receipt["fingerprint"] = "not this request"
    atomic_json(path, receipt)
    row = db.batch_status(store, batch_id, lambda _: {"state": "unknown"}, output, core_epoch="current")["items"][0]
    assert row["retry_available"] is False


def _mp4(path, rate=24, ticks=(0, 1, 2), audio_delay=0):
    with av.open(str(path), "w") as container:
        video = container.add_stream("mpeg4", rate=rate)
        video.width = video.height = 32
        video.pix_fmt = "yuv420p"
        audio = container.add_stream("aac", rate=48000)
        audio.layout = "mono"
        for pts in ticks:
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), 70, dtype=np.uint8), format="rgb24")
            frame.pts = pts
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
        sound = av.AudioFrame.from_ndarray(np.zeros((1, 6144), np.float32), format="fltp", layout="mono")
        sound.sample_rate = 48000
        sound.pts = audio_delay
        for packet in audio.encode(sound):
            container.mux(packet)
        for packet in audio.encode():
            container.mux(packet)


@pytest.mark.parametrize("settings", [{"rate": 12}, {"ticks": (0, 1, 4)}, {"audio_delay": 24000}])
def test_frame_and_sample_counts_alone_cannot_complete_a_shot(tmp_path, settings):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 12)
    path, _ = _receipt(store, batch, 0)
    _mp4(output / "clip.mp4", **settings)
    done = {"state": "success", "outputs": {"save": {"videos": [{"filename": "clip.mp4"}]}}}
    result = db.batch_status(store, batch_id, lambda _: done, output)
    assert result["items"][0]["state"] == "needs_review"
    assert result["next_index"] == 0
    assert "terminal" not in json.loads(path.read_bytes())


@pytest.mark.parametrize("fps", [12, 24])
def test_pre_clock_receipts_are_decoded_once_before_advancing(tmp_path, monkeypatch, fps):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 12)
    video = output / "clip.mp4"
    _mp4(video, rate=fps)
    done = {"state": "success", "outputs": {"save": {"videos": [{"filename": video.name}]}}}
    path, record = _receipt(store, batch, 0, terminal=done)
    evidence = [{"file": video.name, "sha256": file_sha(video), "frames": 3, "width": 32, "height": 32,
                 "audio_stream": True, "audio_frames": 6, "audio_samples": 6144, "audio_sample_rate": 48000}]
    atomic_json(path, {**record, "media_evidence": evidence, "media_evidence_digest": sha(evidence)})
    before = path.read_bytes()
    status = db.batch_status(store, batch_id, lambda _: {"state": "unknown"}, output)
    if fps == 12:
        assert status["next_index"] == 0 and status["items"][0]["state"] == "needs_review"
        assert path.read_bytes() == before
    else:
        assert status["next_index"] == 1 and path.read_bytes() != before
        monkeypatch.setattr(db, "_media_evidence", lambda *_: pytest.fail("repeat decode"))
        assert db.batch_status(store, batch_id, lambda _: None, output)["next_index"] == 1
