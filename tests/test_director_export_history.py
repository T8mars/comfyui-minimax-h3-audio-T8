"""Director compile-only and historical review operations must reflect the chosen shot."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace
import uuid

import pytest

from h3_audio_t8_pkg import director_routes as routes
from h3_audio_t8_pkg.director_project import atomic_json, new_project, sha
from test_h24_director_result_observation import job_route, receipt_job


@pytest.mark.parametrize("endpoint", ["compile", "editable-split-workflow"])
def test_compile_only_routes_use_exact_shot_seed(tmp_path, monkeypatch, endpoint):
    store, *_ = receipt_job(tmp_path)
    handlers = job_route(monkeypatch, store, SimpleNamespace(), all_routes=True)
    handler = handlers[routes.PREFIX + "/d3/" + endpoint]
    calls = []

    def build(project, shot_id, store, *, seed):
        calls.append(seed)
        return {"seed": seed, "recipe": "test", "prompt": {}, "report": {}}

    monkeypatch.setattr(routes, "build_director_generation_prompt", build)
    monkeypatch.setattr(routes, "export_director_split_workflow", build)
    project = new_project()
    project["doc"]["shots"][0]["seed"] = 0

    async def send(**values):
        async def body():
            return {"project": project, "shot_id": project["current"], **values}
        return await handler(SimpleNamespace(json=body))

    for bad in (True, 3.7, -1, 2**64, float(2**53)):
        response = asyncio.run(send(seed=bad))
        assert response.status == 400 and "种子" in json.loads(response.text)["error"]
    assert not calls
    for values, expected in (({}, 0), ({"seed": "18446744073709551615"}, 2**64 - 1)):
        response = asyncio.run(send(**values))
        assert response.status == 200 and json.loads(response.text)["seed"] == expected
    assert calls == [0, 2**64 - 1]


@pytest.mark.parametrize("corrupt", ["project", "shot", "seed", "prompt", "shape"])
def test_conflicting_snapshot_cannot_be_copied_as_a_new_project(tmp_path, corrupt):
    store, owner, path, receipt = receipt_job(tmp_path)
    project = new_project()
    shot = project["doc"]["shots"][0]
    shot["id"] = project["current"] = receipt["shot_id"]
    project["id"] = owner
    snapshot = {"project": project, "shot_id": shot["id"], "seed": 19}
    receipt.update(snapshot=snapshot, snapshot_sha256=sha(snapshot))
    other = str(uuid.uuid4())
    if corrupt == "project":
        receipt["result"]["report"] = {"project_id": other}
    elif corrupt == "shot":
        receipt["result"]["report"] = {"selection": {"shot_id": other}}
    elif corrupt == "seed":
        receipt["result"]["seed"] = 7
    elif corrupt == "prompt":
        receipt["result"]["prompt_id"] = other
    else:
        snapshot["project"] = []
        receipt["snapshot_sha256"] = sha(snapshot)
    atomic_json(path, receipt)
    original = path.read_bytes()
    with pytest.raises(ValueError):
        routes.director_result_snapshot(store, owner, path.stem)
    with pytest.raises(ValueError):
        routes.copy_version_project(store, owner, path.stem, other)
    assert not store.list() and path.read_bytes() == original


@pytest.mark.parametrize("timestamp", ["yesterday", 10**400, {"seconds": 14}])
def test_unreadable_submission_time_does_not_break_results(tmp_path, timestamp):
    store, owner, path, receipt = receipt_job(tmp_path)
    receipt["terminal"] = {"state": "success", "outputs": {}}
    atomic_json(path, receipt)
    damaged = dict(receipt, submitted_at=timestamp, prompt_id=str(uuid.uuid4()))
    bad_path = path.with_name(str(uuid.uuid4()) + ".json")
    atomic_json(bad_path, damaged)
    before = bad_path.read_bytes()
    results = routes.director_project_results(store, owner)["results"]
    assert len(results) == 2
    assert {r["prompt_id"]: r["submitted_at"] for r in results} == {
        receipt["prompt_id"]: 100., damaged["prompt_id"]: bad_path.stat().st_mtime,
    }
    assert bad_path.read_bytes() == before


def test_results_normalize_legacy_paths_and_do_not_guess_a_shared_prefix(tmp_path):
    store, owner, path, receipt = receipt_job(tmp_path)
    shot = receipt["shot_id"]
    root = tmp_path / "output"
    folder = "T8_Director/" + owner[:8]
    media = root / folder
    media.mkdir(parents=True)
    known = shot[:8] + "_00001_.mp4"
    extra = shot[:8] + "_00002_.mp4"
    (media / known).write_bytes(b"known output")
    (media / extra).write_bytes(b"legacy output")
    (media / (shot[:8] + "_empty.mp4")).touch()
    (media / (shot[:8] + "_folder.mp4")).mkdir()
    receipt["terminal"] = {"state": "success", "outputs": {"9": {"images": [
        {"subfolder": folder, "filename": known, "type": "output"}]}}}
    atomic_json(path, receipt)

    def recover(*ids):
        return routes.director_project_results(store, owner, shot_ids=ids, output_root=root)["results"]

    records = recover(shot, shot)
    assert len(records) == 2
    assert [r["outputs"]["legacy"]["images"][0]["filename"] for r in records
            if r.get("recovered_by")] == [extra]
    second = shot[:8] + str(uuid.uuid4())[8:]
    records = recover(shot, second)
    assert [r["prompt_id"] for r in records] == [receipt["prompt_id"]]


def test_mixed_invalid_snapshot_and_valid_terminal_does_not_create_fresh_success(tmp_path):
    store, project, path, receipt = receipt_job(tmp_path)
    receipt["terminal"] = {"state": "success", "outputs": {"9": {"images": []}}}
    receipt["snapshot"] = {"project": {"id": project}, "shot_id": receipt["shot_id"], "seed": 10}
    receipt["snapshot_sha256"] = sha(receipt["snapshot"])
    atomic_json(path, receipt)
    before = deepcopy(receipt)
    row, = routes.director_project_results(store, project)["results"]
    assert row["state"] == "needs_review" and not row["snapshot_available"] and not row["outputs"]
    assert json.loads(path.read_bytes()) == before


def test_retry_never_returns_another_versions_prompt_or_submits_again(tmp_path, monkeypatch):
    store, _, _, _ = receipt_job(tmp_path)
    project = new_project()
    shot, request = project["current"], str(uuid.uuid4())
    jobs = []

    async def queue(prompt, client, prompt_id):
        jobs.append(prompt_id)
        return prompt_id

    monkeypatch.setattr(routes, "queue_director_prompt", queue)
    built = {"seed": 3, "recipe": "probe", "prompt": {}, "sampling": {}, "turbo_lora": None, "report": {}}

    def submit():
        return asyncio.run(routes._submit_director_request_locked(store, project, shot, 3, request, built=built))

    assert submit()[1] == 202
    path = store.root / "requests" / (request + ".json")
    receipt = json.loads(path.read_bytes())
    receipt["result"]["prompt_id"] = str(uuid.uuid4())
    atomic_json(path, receipt)
    with pytest.raises(ValueError, match="身份"):
        submit()
    assert jobs == [receipt["prompt_id"]] and json.loads(path.read_bytes()) == receipt
