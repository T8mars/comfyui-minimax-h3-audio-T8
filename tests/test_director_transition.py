"""Adopted adjacent trims, real decoded endpoint PNGs and ordinary FL2VA compile."""
import asyncio
from copy import deepcopy
from uuid import uuid4

from aiohttp.test_utils import TestClient, TestServer
import av
from PIL import Image
import pytest

from h3_audio_t8_pkg import director_routes, director_generation
from h3_audio_t8_pkg.director_film import film_media
from h3_audio_t8_pkg.director_project import compile_project, contained, file_sha, new_project, sha, validate_project
from h3_audio_t8_pkg.director_transition import FIELD, prepare_transition
from test_director_caption_routes import routes_for
from test_director_editorial import fixture


PROMPT = "A yellow object moves smoothly from left to right. Quiet background with no dialogue."


def insert(project, prepared):
    result = deepcopy(project)
    shot = new_project()["doc"]["shots"][0]
    a, b = prepared["assets"]
    shot.update(name="双端点过渡", mode="ends", first=a["id"], last=b["id"],
                tray=[a["id"], b["id"]], simplePrompt=PROMPT, autoDuration=False, manualDuration=2.,
                duration=2., **{FIELD: prepared["binding"]})
    result["doc"]["shots"].insert(1, shot)
    result["current"] = shot["id"]
    result["assets"] += [a, b]
    result["doc"]["generation"]["resolution_mp"] = 0.45
    return result, shot


def pixels(path, number):
    with av.open(str(path)) as video:
        return next(frame.to_ndarray(format="rgb24").tobytes()
                    for i, frame in enumerate(video.decode(video=0)) if i == number)


def verify_endpoints(store, project, output, pair):
    originals = sorted(output.glob("*.mov"))
    originals_before = [file_sha(path) for path in originals]
    assert [row["frame"] for row in pair["binding"]["sources"]] == [24, 9]
    for i, (source, asset) in enumerate(zip(pair["binding"]["sources"], pair["assets"], strict=True)):
        assert file_sha(originals[i]) == source["media_sha256"]
        frozen = film_media(store, project["id"], pair["binding"]["film_id"], i)
        assert frozen.read_bytes() == originals[i].read_bytes()
        png = contained(store.input_root, asset["server_path"])
        with Image.open(png) as bitmap:
            assert bitmap.size == (896, 512)
            assert bitmap.convert("RGB").tobytes() == pixels(originals[i], source["frame"])
        assert source["asset_sha256"] == file_sha(png)
    assert [file_sha(path) for path in originals] == originals_before


def test_cpu_endpoint_album_and_native_fl2va_graph(tmp_path, monkeypatch):
    store, output, initial, records, _ = fixture(tmp_path)
    left, right = deepcopy(initial["doc"]["shots"])
    # A third draft with no result must not make this pair unavailable.
    initial["doc"]["shots"].append(new_project()["doc"]["shots"][0])
    before = deepcopy(initial)
    prepared = prepare_transition(store, initial, left["id"], records, output)
    verify_endpoints(store, initial, output, prepared)
    assert initial == before and len(store.load(initial["id"])["doc"]["shots"]) == 2
    project, shot = insert(initial, prepared)
    assert project["doc"]["shots"][0] == left and project["doc"]["shots"][2] == right
    saved = store.save(project, project["revision"])
    assert saved["doc"]["shots"][1][FIELD] == prepared["binding"]
    report = compile_project(project, store, shot_id=shot["id"])
    assert report["ready"], report["errors"]
    out, = report["shots"]
    assert out["transition_binding"] == prepared["binding"]
    assert out["task_type"] == "fl2va" and out["prompt"] == PROMPT
    assert out["canvas"]["width"] * out["canvas"]["height"] >= 400000
    assert [row["role"] for row in out["media_map"]] == ["first_frame", "last_frame"]
    monkeypatch.setattr(director_generation, "_pick", lambda _folder, names, _label: names[0])
    monkeypatch.setattr(director_generation, "_optional_turbo_lora", lambda: None)
    getter = director_generation.folder_paths.get_full_path
    monkeypatch.setattr(director_generation.folder_paths, "get_full_path",
                        lambda folder, name: getter(folder, name) if folder != "diffusion_models" else None)
    prepared_graph = director_generation.build_director_generation_prompt(project, shot["id"], store)
    assert prepared_graph["recipe"] == "director_fl2va_native"
    graph = prepared_graph["prompt"]
    assert not any("PromptRelay" in row["class_type"] for row in graph.values())
    endpoint = next(row["inputs"] for row in graph.values() if row["inputs"].get("task_type") == "FL2VA")
    assert endpoint["prompt"] == PROMPT and endpoint["first_frame"] != endpoint["last_frame"]
    assert [file_sha(path) for path in sorted(output.glob("*.mov"))] == [x["media_sha256"] for x in prepared["binding"]["sources"]]


@pytest.mark.parametrize("edit,reason", [
    ("trim", "采用范围"), ("version", "采用版本"), ("adjacency", "排序"), ("manual", "手动"), ("cache", "缺失"),
])
def test_stale_bindings_fail_compile_but_remain_saveable(tmp_path, edit, reason):
    store, output, initial, records, _ = fixture(tmp_path)
    pair = prepare_transition(store, initial, initial["current"], records, output)
    project, shot = insert(initial, pair)
    before = [row["media_sha256"] for row in pair["binding"]["sources"]]
    if edit == "trim":
        project["doc"]["shots"][0]["filmTrim"]["out_frame"] -= 1
    elif edit == "version":
        project["doc"]["shots"][2]["adoptedResultId"] = "different-result"
    elif edit == "adjacency":
        project["doc"]["shots"].insert(2, {**deepcopy(project["doc"]["shots"][2]), "id": str(uuid4())})
    elif edit == "manual":
        shot["first"], shot["last"] = shot["last"], shot["first"]
    elif edit == "cache":
        film_media(store, project["id"], pair["binding"]["film_id"], 1).unlink()
    saved = store.save(project, project["revision"])
    report = compile_project(saved, store, shot_id=shot["id"])
    assert not report["ready"]
    assert any(e["field"] == FIELD and reason in e["message"] for e in report["errors"]), report
    assert [file_sha(path) for path in sorted(output.glob("*.mov"))] == before
    next(s for s in saved["doc"]["shots"] if s["id"] == shot["id"]).pop(FIELD)
    assert compile_project(saved, store, shot_id=shot["id"])["ready"]


def test_untrusted_media_hash_cannot_become_a_new_frozen_identity(tmp_path):
    store, output, initial, records, _ = fixture(tmp_path)
    pair = prepare_transition(store, initial, initial["current"], records, output)
    project, shot = insert(initial, pair)
    pair["binding"]["sources"][0]["media_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="校验不一致"):
        validate_project(project)
    payload = {k: v for k, v in pair["binding"].items() if k != "sha256"}
    pair["binding"]["sha256"] = sha(payload)
    report = compile_project(project, store, shot_id=shot["id"])
    assert not report["ready"] and any(e["field"] == FIELD and "字节或帧号" in e["message"] for e in report["errors"])


def test_http_prepare_and_compile_use_only_adjacent_adopted_versions(tmp_path, monkeypatch):
    store, output, original, records, _ = fixture(tmp_path)
    app = routes_for(monkeypatch, store)
    monkeypatch.setattr(director_routes, "director_project_results", lambda *args, **kwargs: {"results":records})
    monkeypatch.setattr(director_generation.folder_paths, "get_output_directory", lambda: str(output))
    base = director_routes.PREFIX
    before = store.load(original["id"])

    async def check():
        async with TestClient(TestServer(app)) as client:
            missing = deepcopy(original)
            missing["doc"]["shots"][1].pop("adoptedResultId")
            refused = await client.post(base + "/transitions/prepare", json={"project":missing, "active_id":original["current"]})
            assert refused.status == 400 and "分别采用" in (await refused.json())["error"]
            res = await client.post(base + "/transitions/prepare", json={"project":original, "active_id":original["current"]})
            assert res.ok, await res.text()
            pair = await res.json()
            draft, shot = insert(original, pair)
            compiled = await client.post(base + "/compile", json={"project":draft,"shot_id":shot["id"]})
            assert compiled.ok
            data = await compiled.json()
            assert data["ready"] and data["shots"][0]["transition_binding"] == pair["binding"]
            assert store.load(original["id"]) == before
            return pair

    verify_endpoints(store, original, output, asyncio.run(asyncio.wait_for(check(), timeout=50)))
