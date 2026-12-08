from __future__ import annotations

import hashlib
import json
import uuid

import av
import numpy as np
import pytest

from h3_audio_t8_pkg.director_batch import (
    batch_status, capture_resources, create_batch, load_batch, retry_batch_item,
    verify_resources,
)
from h3_audio_t8_pkg.director_project import ProjectStore, atomic_json, sha


def _setup(tmp_path):
    store = ProjectStore(tmp_path / "user", tmp_path / "input")
    batch_id = str(uuid.uuid4())
    shot_ids = [str(uuid.uuid4()) for _ in range(2)]
    project = {
        "id": str(uuid.uuid4()), "revision": 5, "title": "frozen",
        "current": shot_ids[0], "assets": [],
        "doc": {"shots": [{"id": shot_ids[0], "simplePrompt": "first"},
                           {"id": shot_ids[1], "simplePrompt": "second"}]},
    }
    output = tmp_path / "output"
    output.mkdir()
    return store, batch_id, project, output


def _create(store, batch_id, project, seed, *, delivery=None):
    delivery = delivery or {"frames": 3, "width": 32, "height": 32, "seconds": 0.125}
    plans = [{"prompt": {"1": {"class_type": "Test", "inputs": {"seed": seed + i}}},
              "recipe": "test", "seed": seed + i, "report": {"ready": True},
              "sampling": {"mode": "single"}, "turbo_lora": None,
              "shot": {"time": {"delivery_trim_frames": delivery["frames"],
                                "requested_seconds": delivery["seconds"]},
                       "canvas": {"width": delivery["width"], "height": delivery["height"]}}}
             for i, _ in enumerate(project["doc"]["shots"])]
    return create_batch(store, batch_id, project, seed, plans, {"models": {}, "assets": {}})


def _write_video(path, value=25, *, audio_samples=6144, width=32, height=32):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        sound = container.add_stream("aac", rate=48000)
        sound.layout = "mono"
        for index in range(3):
            frame = av.VideoFrame.from_ndarray(np.full((height, width, 3), value + index, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        samples = av.AudioFrame.from_ndarray(
            np.zeros((1, audio_samples), dtype=np.float32), format="fltp", layout="mono")
        samples.sample_rate = 48000
        for packet in sound.encode(samples):
            container.mux(packet)
        for packet in sound.encode():
            container.mux(packet)


def _write_av(path):
    _write_video(path, 40)


def _receipt(store, batch, index, state="queued", terminal=None):
    item = batch["items"][index]
    project = {**batch["project"], "current": item["shot_id"]}
    record = {
        "state": state,
        "fingerprint": sha({"project": project, "shot_id": item["shot_id"], "seed": item["seed"]}),
        "prompt_id": str(uuid.uuid4()),
        "project_id": project["id"], "shot_id": item["shot_id"],
        "result": {"recipe": "director"},
    }
    if terminal is not None:
        record["terminal"] = terminal
    path = store.root / "requests" / f"{item['request_id']}.json"
    atomic_json(path, record)
    return path, record


def test_batch_freezes_order_seeds_and_project_and_rejects_id_reuse(tmp_path):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 45)
    assert [item["seed"] for item in batch["items"]] == [45, 46]
    assert _create(store, batch_id, project, 45) == batch
    project["doc"]["shots"][0]["simplePrompt"] = "edited afterwards"
    assert load_batch(store, batch_id)["project"]["doc"]["shots"][0]["simplePrompt"] == "first"
    with pytest.raises(ValueError, match="不同"):
        _create(store, batch_id, project, 45)
    status = batch_status(store, batch_id, lambda _id: None, output)
    assert status["next_index"] == 0
    assert [row["state"] for row in status["items"]] == ["not_submitted"] * 2


def test_exact_attempt_roundtrip_three_selected_shots(tmp_path, monkeypatch):
    """HTTP contract + on-disk receipts and decoded 0.458752 MP media; no GPU mock-up claim."""
    import asyncio
    import sys
    from types import SimpleNamespace
    import folder_paths
    from h3_audio_t8_pkg import director_routes as routes
    from h3_audio_t8_pkg.director_project import new_project

    handlers, core, queued, cancellations = {}, {}, {}, []

    class Router:
        def post(self, path):
            def register(function):
                handlers[path] = function
                return function
            return register
        get = post

    class Request:
        def __init__(self, body, prompt_id=None):
            self.body = body
            self.match_info = {"batch_id": batch_id, "prompt_id": prompt_id}

        async def json(self):
            return self.body

    store, batch_id, _, output = _setup(tmp_path)
    project = new_project()
    base = project["doc"]["shots"][0]
    base["simplePrompt"] = "First"
    for name in ("Unselected", "Middle", "End"):
        project["doc"]["shots"].append({**base, "id": str(uuid.uuid4()), "simplePrompt": name})
    first, skipped, middle, end = [row["id"] for row in project["doc"]["shots"]]
    prompt_base = f"T8_Director/{project['id'][:8]}"
    plans = [{"seed": seed, "recipe": "director", "report": {}, "sampling": {"mode": "single"},
              "turbo_lora": None, "shot": {"time": {"delivery_trim_frames": 3, "requested_seconds": .125},
                                          "canvas": {"width": 896, "height": 512}},
              "prompt": {"1": {"class_type": "MiniMaxH3SafeAVSaveT8Advanced", "inputs": {
                  "filename_prefix": f"{prompt_base}/{shot[:8]}"}}}}
             for shot, seed in ((first, 0), (middle, 11), (end, 22))]
    batch = create_batch(store, batch_id, project, 1, plans, {"models": {}, "assets": {}},
                         shot_ids=[end, middle, first], seed_map={first: 0, middle: 11, end: 22})
    project["doc"]["shots"].reverse()  # Active draft not used to target a frozen attempt.
    project["doc"]["shots"][0]["simplePrompt"] = "Edited"
    monkeypatch.setitem(sys.modules, "server", SimpleNamespace(PromptServer=SimpleNamespace(
        instance=SimpleNamespace(routes=Router()))))
    monkeypatch.setattr(routes, "_REGISTERED", False)
    monkeypatch.setattr(routes, "_GENERATE_LOCK", asyncio.Lock())
    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(output))

    def observe(pid):
        return core.get(pid, {"prompt_id": pid, "state": "unknown"})

    async def queue(graph, client_id, *, prompt_id):
        assert prompt_id not in queued
        queued[prompt_id] = graph
        core[prompt_id] = {"prompt_id": prompt_id, "state": "queued"}
        return prompt_id

    def cancel(pid):
        cancellations.append(pid)
        state = core[pid]["state"]
        if state == "queued":
            del core[pid]
        return {"prompt_id": pid, "deleted_from_queue": state == "queued", "interrupted": state == "running"}

    monkeypatch.setattr(routes, "queue_director_prompt", queue)
    monkeypatch.setattr(routes, "director_job_status", observe)
    monkeypatch.setattr(routes, "cancel_director_prompt", cancel)
    assert routes.register_director_routes()

    async def dispatch(path, body=None, *, prompt_id=None, http=200):
        result = await handlers[routes.PREFIX + path](Request(body, prompt_id))
        assert result.status == http, result.text
        return json.loads(result.text)

    async def state():
        return await dispatch("/batches/{batch_id}")

    async def submit(cursor, http=202):
        return await dispatch("/batches/{batch_id}/continue", {"client_id": "test", "expected_cursor": cursor}, http=http)

    async def retry(cursor, http=200):
        return await dispatch("/batches/{batch_id}/retry", {"expected_cursor": cursor, "confirm_abandoned": True}, http=http)

    async def stop(prompt_id, http=200):
        return await dispatch("/jobs/{prompt_id}/cancel", prompt_id=prompt_id, http=http)

    def finish(pid, value):
        prefix = queued[pid]["1"]["inputs"]["filename_prefix"]
        path = output / (prefix + "_00001_.mp4")
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_video(path, value, width=896, height=512)
        core[pid] = {"prompt_id": pid, "state": "success", "outputs": {"save": {"images": [
            {"type": "output", "filename": path.name, "subfolder": path.parent.relative_to(output).as_posix()}
        ]}}}
        return path

    async def scenario():
        saved = await state()
        assert saved["attempt_protocol"] == 1 and [r["shot_id"] for r in saved["items"]] == [first, middle, end]
        assert not queued  # Opening or refreshing does not start work.
        a0 = saved["next_cursor"]
        assert (a0["index"], a0["shot_id"], a0["attempt"]) == (0, first, 0)
        await submit({**a0, "attempt": False}, 409)
        await stop(str(uuid.uuid4()), 409)
        assert not cancellations and not queued
        first_old = (await submit(a0))["prompt_id"]
        deleted = await stop(first_old)
        assert deleted["receipt_recorded"] and deleted["deleted_from_queue"]
        assert (await state())["items"][0]["state"] == "cancelled"
        a1 = (await retry(a0))["cursor"]
        await submit(a0, 409)
        await retry(a0, 409)
        ready = await state()
        assert ready["next_cursor"] == a1
        assert ready["items"][0]["previous_attempts"] == [{"attempt": 0, "request_id": a0["request_id"],
            "shot_id": first, "prompt_id": first_old, "state": "cancelled", "superseded": True}]
        response = await submit(a1)
        assert response["cursor"] == a1 and response["shot_id"] == first and response["seed"] == 0
        first_pid = response["prompt_id"]
        assert a1["request_id"] in queued[first_pid]["1"]["inputs"]["filename_prefix"]
        assert batch["items"][0]["built"]["prompt"] == plans[0]["prompt"]
        # The wrong prompt's late 100% message does not authorise advancing.
        core[first_pid] = {"prompt_id": first_old, "state": "success", "progress": {"fraction": 1}}
        result = await state()
        assert result["next_cursor"] == a1 and result["items"][0]["state"] == "needs_review"
        assert result["items"][0]["retry_available"] is False
        first_path = finish(first_pid, 20)
        b0 = (await state())["next_cursor"]
        assert b0["shot_id"] == middle
        await submit(a1, 409)  # Reconnect can't queue the middle shot with the first response's identity.
        middle_old = (await submit(b0))["prompt_id"]
        core[middle_old] = {"prompt_id": middle_old, "state": "running", "progress": {"fraction": 1}}
        interrupted = await stop(middle_old)
        assert interrupted["interrupted"] and not interrupted["deleted_from_queue"]
        await retry(b0, 409)  # Cancellation request isn't terminal.
        core[middle_old] = {"prompt_id": middle_old, "state": "cancelled", "outputs": {}}
        b1 = (await retry(b0))["cursor"]
        core.clear()  # Model a restart: durable success/cancellation remains independently recoverable.
        resumed = await state()
        assert resumed["next_cursor"] == b1 and resumed["items"][1]["previous_attempts"][0]["state"] == "cancelled"
        assert (await dispatch("/jobs/{prompt_id}", prompt_id=middle_old))["state"] == "cancelled"
        middle_pid = (await submit(b1))["prompt_id"]
        core[middle_pid] = {"prompt_id": middle_pid, "state": "success", "outputs": {"save": {"images": [
            {"type": "output", "filename": first_path.name,
             "subfolder": first_path.parent.relative_to(output).as_posix()}
        ]}}}
        wrong_media = await state()
        assert wrong_media["items"][1]["state"] == "needs_review" and wrong_media["next_cursor"] == b1
        assert (await dispatch("/jobs/{prompt_id}", prompt_id=middle_pid))["state"] == "needs_review"
        rows = routes.director_project_results(store, project["id"], observe, output_root=output)["results"]
        wrong = next(row for row in rows if row["prompt_id"] == middle_pid)
        assert wrong["state"] == "needs_review" and not wrong["outputs"]
        finish(middle_pid, 100)
        c0 = (await state())["next_cursor"]
        assert c0["shot_id"] == end
        end_pid = (await submit(c0))["prompt_id"]
        end_path = finish(end_pid, 170)
        final = await state()
        assert final["complete"] and final["next_cursor"] is None and len(queued) == 5
        assert cancellations == [first_old, middle_old]
        for row in final["items"]:
            assert row["media"][0]["width"] * row["media"][0]["height"] >= 400_000
        assert first_path.is_file() and end_path.is_file() and skipped not in [row["shot_id"] for row in final["items"]]

    asyncio.run(scenario())


def test_batch_resumes_only_after_verified_media_and_detects_tampering(tmp_path):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 123)
    path, receipt = _receipt(store, batch, 0)
    video = output / "complete.mp4"
    _write_video(video)
    done = {"state": "success", "outputs": {"save": {"images": [
        {"type": "output", "filename": video.name, "subfolder": ""}
    ]}}}
    status = batch_status(store, batch_id, lambda _id: done, output)
    assert [row["state"] for row in status["items"]] == ["success", "not_submitted"]
    assert status["next_index"] == 1
    assert json.loads(path.read_text(encoding="utf-8"))["terminal"]["state"] == "success"
    assert batch_status(store, batch_id, lambda _id: {"state": "unknown"}, output)["next_index"] == 1
    _write_video(video, 100)
    status = batch_status(store, batch_id, lambda _id: {"state": "unknown"}, output)
    assert status["items"][0]["state"] == "needs_review"
    assert status["next_index"] == 0


@pytest.mark.parametrize("field,value", [
    ("file", "wrong.mp4"), ("frames", 0), ("width", -1),
    ("audio_stream", False), ("audio_frames", 0),
])
@pytest.mark.parametrize("keep_digest", [False, True])
def test_batch_rejects_corrupt_cached_media_fields_after_core_restart(tmp_path, field, value, keep_digest):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 123)
    path, _ = _receipt(store, batch, 0)
    video = output / "complete.mp4"
    _write_av(video)
    done = {"state": "success", "outputs": {"save": {"videos": [
        {"type": "output", "filename": video.name, "subfolder": ""}
    ]}}}
    assert batch_status(store, batch_id, lambda _id: done, output)["items"][0]["state"] == "success"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    receipt["media_evidence"][0][field] = value
    if not keep_digest:
        receipt.pop("media_evidence_digest")
    atomic_json(path, receipt)
    state = batch_status(store, batch_id, lambda _id: {"state": "unknown"}, output,
                         core_epoch="restarted-core")
    assert state["items"][0]["state"] == "needs_review"
    assert state["next_index"] == 0


def test_batch_verifies_mp4_with_video_and_audio_track(tmp_path):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 123)
    _receipt(store, batch, 0)
    video = output / "with-audio.mp4"
    _write_av(video)
    done = {"state": "success", "outputs": {"save": {"videos": [
        {"type": "output", "filename": video.name, "subfolder": ""}
    ]}}}
    status = batch_status(store, batch_id, lambda _id: done, output)
    assert status["items"][0]["state"] == "success"
    assert status["items"][0]["media"][0]["audio_stream"] is True
    assert status["items"][0]["media"][0]["audio_frames"] > 0


@pytest.mark.parametrize("field,value", [
    ("frames", 4), ("width", 64), ("height", 64), ("seconds", 1.0),
])
def test_batch_rejects_decodable_av_that_disagrees_with_frozen_shot(tmp_path, field, value):
    store, batch_id, project, output = _setup(tmp_path)
    delivery = {"frames": 3, "width": 32, "height": 32, "seconds": 0.125}
    delivery[field] = value
    batch = _create(store, batch_id, project, 123, delivery=delivery)
    _receipt(store, batch, 0)
    video = output / "wrong-delivery.mp4"
    _write_av(video)
    done = {"state": "success", "outputs": {"save": {"videos": [
        {"type": "output", "filename": video.name, "subfolder": ""}
    ]}}}
    status = batch_status(store, batch_id, lambda _id: done, output)
    assert status["items"][0]["state"] == "needs_review"
    assert status["next_index"] == 0


def test_batch_rejects_short_but_decodable_audio_for_short_scene(tmp_path):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 123)
    _receipt(store, batch, 0)
    video = output / "short-audio.mp4"
    _write_video(video, audio_samples=1024)
    done = {"state": "success", "outputs": {"save": {"videos": [
        {"type": "output", "filename": video.name, "subfolder": ""}
    ]}}}
    status = batch_status(store, batch_id, lambda _id: done, output)
    assert status["items"][0]["state"] == "needs_review"


@pytest.mark.parametrize("field,value", [
    ("frames", 4), ("width", 64), ("height", 64), ("audio_samples", 48000),
])
def test_batch_rejects_forged_positive_cached_delivery_after_restart(tmp_path, field, value):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 123)
    receipt_path, _ = _receipt(store, batch, 0)
    video = output / "complete.mp4"
    _write_av(video)
    done = {"state": "success", "outputs": {"save": {"videos": [
        {"type": "output", "filename": video.name, "subfolder": ""}
    ]}}}
    assert batch_status(store, batch_id, lambda _id: done, output)["items"][0]["state"] == "success"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["media_evidence"][0][field] = value
    receipt["media_evidence_digest"] = sha(receipt["media_evidence"])
    atomic_json(receipt_path, receipt)
    status = batch_status(store, batch_id, lambda _id: {"state": "unknown"}, output,
                          core_epoch="restarted-core")
    assert status["items"][0]["state"] == "needs_review"
    assert status["next_index"] == 0


def test_batch_upgrades_old_cached_media_receipt_after_full_redecode(tmp_path):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 123)
    receipt_path, _ = _receipt(store, batch, 0)
    video = output / "complete.mp4"
    _write_av(video)
    done = {"state": "success", "outputs": {"save": {"videos": [
        {"type": "output", "filename": video.name, "subfolder": ""}
    ]}}}
    assert batch_status(store, batch_id, lambda _id: done, output)["items"][0]["state"] == "success"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    old_evidence = receipt["media_evidence"][0]
    old_evidence.pop("audio_samples")
    old_evidence.pop("audio_sample_rate")
    receipt["media_evidence_digest"] = sha(receipt["media_evidence"])
    atomic_json(receipt_path, receipt)
    restored = batch_status(store, batch_id, lambda _id: {"state": "unknown"}, output,
                            core_epoch="restarted-core")
    assert restored["items"][0]["state"] == "success"
    upgraded = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert upgraded["media_evidence"][0]["audio_samples"] > 0
    assert upgraded["media_evidence"][0]["audio_sample_rate"] == 48000


def test_batch_does_not_mark_video_without_director_audio_as_complete(tmp_path):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 123)
    _receipt(store, batch, 0)
    path = output / "silent.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), dtype=np.uint8), format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    done = {"state": "success", "outputs": {"save": {"videos": [
        {"type": "output", "filename": path.name, "subfolder": ""}
    ]}}}
    status = batch_status(store, batch_id, lambda _id: done, output)
    assert status["items"][0]["state"] == "needs_review"
    assert status["next_index"] == 0


@pytest.mark.parametrize("broken", ["not-json", "[]"])
@pytest.mark.parametrize("index", [0, 1])
def test_unreadable_receipt_requires_review_without_retry_or_cross_shot_leak(tmp_path, broken, index):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 123)
    if index == 1:
        _receipt(store, batch, 0, terminal={"state": "error", "outputs": {}})
    path, _ = _receipt(store, batch, index)
    path.write_text(broken, encoding="utf-8")
    status = batch_status(store, batch_id, lambda _id: {"state": "unknown"}, output,
                          core_epoch="new-owned-core")
    assert status["items"][index]["state"] == "needs_review"
    assert status["items"][index]["retry_available"] is False


@pytest.mark.parametrize("state", ["submitting", "queued"])
def test_batch_lost_core_history_does_not_become_unsubmitted(tmp_path, state):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 77)
    _receipt(store, batch, 0, state=state)
    status = batch_status(store, batch_id, lambda _id: {"state": "unknown"}, output)
    assert status["items"][0]["state"] == "unknown"
    assert status["next_index"] == 0


def test_confirmed_queue_deletion_is_durable_and_allows_explicit_retry_same_core(tmp_path):
    from h3_audio_t8_pkg.director_routes import _record_deleted_queue_receipt

    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 77)
    path, receipt = _receipt(store, batch, 0)
    assert _record_deleted_queue_receipt(store, receipt["prompt_id"]) is True
    assert json.loads(path.read_text(encoding="utf-8"))["terminal"]["state"] == "cancelled"
    status = batch_status(store, batch_id, lambda _id: {"state": "unknown"}, output,
                          core_epoch="same-core")
    assert status["items"][0]["state"] == "cancelled"
    assert status["items"][0]["retry_available"] is True
    assert status["next_index"] == 0
    retry = retry_batch_item(store, batch_id, 0)
    assert retry["items"][0]["attempt"] == 1
    assert path.is_file(), "the cancelled attempt remains auditable"


def test_batch_bad_receipt_and_escape_media_require_review(tmp_path):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 77)
    path, receipt = _receipt(store, batch, 0)
    receipt["fingerprint"] = "wrong"
    atomic_json(path, receipt)
    status = batch_status(store, batch_id, lambda _id: {"state": "success"}, output)
    assert status["items"][0]["state"] == "needs_review"
    receipt["fingerprint"] = sha({"project": {**batch["project"], "current": batch["items"][0]["shot_id"]}, "seed": 77, "shot_id": batch["items"][0]["shot_id"]})
    atomic_json(path, receipt)
    dangerous = {"state": "success", "outputs": {"save": {"videos": [
        {"type": "output", "filename": "../../other.mp4", "subfolder": ""}
    ]}}}
    assert batch_status(store, batch_id, lambda _id: dangerous, output)["items"][0]["state"] == "needs_review"


def test_batch_corrupt_request_identity_cannot_resubmit_finished_shot(tmp_path):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 77)
    file = store.root / "batches" / f"{batch_id}.json"
    batch["items"][0]["request_id"] = str(uuid.uuid4())
    atomic_json(file, batch)
    with pytest.raises(ValueError, match="请求身份"):
        load_batch(store, batch_id)


def test_unknown_from_old_core_can_explicitly_retry_only_first_incomplete_item(tmp_path):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 77)
    path, receipt = _receipt(store, batch, 0)
    receipt["core_epoch"] = "previous-owned-core"
    atomic_json(path, receipt)
    same = batch_status(store, batch_id, lambda _id: {"state": "unknown"}, output,
                        core_epoch="previous-owned-core")
    assert same["items"][0]["retry_available"] is False
    restarted = batch_status(store, batch_id, lambda _id: {"state": "unknown"}, output,
                             core_epoch="new-owned-core")
    assert restarted["items"][0]["retry_available"] is True
    revised = retry_batch_item(store, batch_id, restarted["next_index"])
    assert revised["items"][0]["attempt"] == 1
    assert revised["items"][0]["previous_request_ids"] == [batch["items"][0]["request_id"]]
    assert path.is_file(), "old receipt remains available for investigation"
    assert revised["items"][1]["request_id"] == batch["items"][1]["request_id"]
    resumed = batch_status(store, batch_id, lambda _id: {"state": "unknown"}, output)
    assert [item["state"] for item in resumed["items"]] == ["not_submitted", "not_submitted"]


@pytest.mark.parametrize("bad", ["broken", {"state": "success", "outputs": []}])
def test_corrupt_terminal_record_needs_review_instead_of_breaking_batch(tmp_path, bad):
    store, batch_id, project, output = _setup(tmp_path)
    batch = _create(store, batch_id, project, 77)
    _receipt(store, batch, 0, terminal=bad)
    status = batch_status(store, batch_id, lambda _id: {"state": "unknown"}, output)
    assert status["items"][0]["state"] == "needs_review"
    assert status["items"][0]["retry_available"] is False


def test_batch_freezes_compiled_graph_and_model_bytes(tmp_path):
    store, batch_id, project, output = _setup(tmp_path)
    project["doc"]["sharedRefs"] = []
    for shot in project["doc"]["shots"]:
        shot.update(tray=[], refs=[], first=None, last=None, audio=None, selected=None)
    weight = tmp_path / "model.safetensors"
    weight.write_bytes(b"exact-weights")
    plans = [{"prompt": {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "model.safetensors"}}},
              "recipe": "test", "seed": i, "sampling": {}, "report": {}}
             for i in range(2)]
    def resolver(folder, name):
        return weight
    resources = capture_resources(store, project, plans, resolver)
    batch = create_batch(store, batch_id, project, 9, plans, resources)
    assert len(batch["resources"]["models"]) == 1
    verify_resources(store, load_batch(store, batch_id)["resources"], resolver)
    weight.write_bytes(b"changed-model")
    with pytest.raises(ValueError, match="模型已变化"):
        verify_resources(store, batch["resources"], resolver)
    path = store.root / "batches" / f"{batch_id}.json"
    batch["items"][0]["built"]["prompt"]["1"]["inputs"]["unet_name"] = "wrong.safetensors"
    atomic_json(path, batch)
    with pytest.raises(ValueError, match="快照身份"):
        load_batch(store, batch_id)


def test_batch_freezes_dedicated_hyperflow_file_not_generic_lora(tmp_path):
    store, _, project, _ = _setup(tmp_path)
    project["doc"]["sharedRefs"] = []
    for shot in project["doc"]["shots"]:
        shot.update(tray=[], refs=[], first=None, last=None, audio=None, selected=None)
    weight = tmp_path / "hyperflow.safetensors"
    weight.write_bytes(b"original-hf-artifact")
    plans = [{"prompt": {"2": {"class_type": "MiniMaxH3HyperFlowLoaderT8Advanced",
                               "inputs": {"hyperflow_file": "hyperflow/hyperflow.safetensors", "model": ["1", 0]}}}}
             for _ in project["doc"]["shots"]]
    def resolver(folder, name):
        assert (folder, name) == ("hyperflow_selection", "hyperflow/hyperflow.safetensors")
        return weight
    resources = capture_resources(store, project, plans, resolver)
    assert len(resources["models"]) == 1
    frozen = resources["models"]["hyperflow_selection:hyperflow/hyperflow.safetensors"]
    assert frozen["sha256"] == hashlib.sha256(b"original-hf-artifact").hexdigest()
    assert frozen["size"] == len(b"original-hf-artifact")
    batch = create_batch(store, str(uuid.uuid4()), project, 9, plans, resources)
    assert load_batch(store, batch["id"])["resources"]["models"] == resources["models"]
    verify_resources(store, resources, resolver)
    weight.write_bytes(b"replaced-hf-artifact")
    with pytest.raises(ValueError, match="模型已变化"):
        verify_resources(store, resources, resolver)

def test_scoped_success_survives_partial_copy_reconnect_and_core_restart(tmp_path):
    """Never invent a second queue item when the identified job already rendered."""
    from h3_audio_t8_pkg.director_project import ProjectStore
    store,batch_id,project,output=_setup(tmp_path)
    batch=_create(store,batch_id,project,77)
    receipt_path, receipt=_receipt(store,batch,0)
    item=batch['items'][0]
    owner=project['id']
    shot=item['shot_id']
    rid=item['request_id']
    prefix=f'T8_Director/{owner[:8]}/attempts/{rid}/{shot[:8]}'
    receipt['snapshot']={'project':project,'shot_id':shot,'prompt':{'77':{
        'class_type':'MiniMaxH3SafeAVSaveT8Advanced','inputs':{'filename_prefix':prefix}}}}
    receipt['snapshot_sha256']=sha(receipt['snapshot'])
    receipt['core_epoch']='before-restart'
    atomic_json(receipt_path,receipt)
    local=output/(prefix+'_00001_.mp4')
    local.parent.mkdir(parents=True)
    done={'prompt_id':receipt['prompt_id'],'state':'success','outputs':{'save':{'videos':[
        {'filename':local.name,'subfolder':str(local.parent.relative_to(output)).replace('\\','/'),'type':'output'}]}}}
    missing=batch_status(store,batch_id,lambda pid:done,output,core_epoch='before-restart')
    assert missing['items'][0]['state']=='needs_review' and not missing['items'][0]['retry_available']
    assert missing['items'][0]['delivery_pending'] is True
    # A fresh controller receives no history. An incomplete file must not pass.
    local.write_bytes(b'interrupted copy')
    restarted=ProjectStore(store.root.parent,store.input_root)
    lookup=lambda _id:{'state':'unknown'}
    waiting=batch_status(restarted,batch_id,lookup,output,core_epoch='fresh-core')
    assert waiting['items'][0]['delivery_pending'] is True and not waiting['items'][0]['retry_available']
    _write_av(local)
    final=batch_status(restarted,batch_id,lookup,output,core_epoch='fresh-core')
    assert final['items'][0]['state']=='success' and final['items'][0]['request_id']==rid and final['next_index']==1
    sealed=json.loads(receipt_path.read_text(encoding='utf-8'))
    assert sealed['terminal']['state']=='success' and 'pending_delivery' not in sealed
    # The now-sealed path accepting a different same-name file is forbidden.
    _write_video(local,value=170)
    changed=batch_status(restarted,batch_id,lookup,output,core_epoch='fresh-core')
    assert changed['items'][0]['state']=='needs_review' and not changed['items'][0]['retry_available']
