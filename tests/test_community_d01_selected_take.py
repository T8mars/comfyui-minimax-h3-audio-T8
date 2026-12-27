"""D01 selects the named artifact, not the current cache index."""
from copy import deepcopy
import json

import pytest
from comfy_extras.nodes_custom_sampler import RandomNoise

from h3_audio_t8_pkg import director_routes as routes
from h3_audio_t8_pkg.director_project import atomic_json, new_project, sha
from h3_audio_t8_pkg.director_stage_reuse import apply_take_operation, is_low_preview
from h3_audio_t8_pkg.modular_sampling import automatic_reuse as auto, results, storage
from test_director_generation import _patch_director_models, _store
from test_h24_director_result_observation import receipt_job
from test_modular_native_explicit import inputs


def test_selected_old_artifact_does_not_use_new_index_or_resample(tmp_path, monkeypatch):
    _, _, args = inputs()
    a = auto.sample(*args, tmp_path, mode="refresh")
    old = json.loads(a[3])
    later = json.loads(auto.sample(*args, tmp_path, mode="refresh")[3])
    assert old["artifact_path"] != later["artifact_path"]
    monkeypatch.setattr(results, "sample_stage", lambda *a: pytest.fail("selected LOW must not sample"))
    pinned = dict(mode="reuse_completed", selected_artifact=old["artifact_path"], selected_sha256=old["artifact_sha256"])
    b = auto.sample(*args, tmp_path, **pinned)
    hit = json.loads(b[3])
    assert hit["artifact_path"] == old["artifact_path"]
    assert hit["artifact_sha256"] == old["artifact_sha256"]
    assert hit["status"] == "verified_hit" and hit["current_denoiser_evaluations"] == 0
    assert results._input_identity(a[1]) == results._input_identity(b[1])
    with pytest.raises(ValueError, match="LOW"):
        auto.sample(RandomNoise.execute(32).result[0], *args[1:], tmp_path, **pinned)
    storage._path(tmp_path, old["artifact_path"]).unlink()
    with pytest.raises((FileNotFoundError, ValueError), match="Frozen|artifact"):
        auto.sample(*args, tmp_path, **pinned)


def build(tmp_path, monkeypatch):
    _patch_director_models(monkeypatch)
    from h3_audio_t8_pkg.director_generation import build_director_generation_prompt
    project = new_project()
    project["doc"]["sampling"] = {"mode": "two_pass"}
    shot = project["doc"]["shots"][0]
    shot["simplePrompt"] = "A yellow ball rolls to the side."
    return build_director_generation_prompt(project, shot["id"], _store(tmp_path))


def reaches(graph, node):
    visited = set()
    def walk(key):
        if key in visited:
            return
        visited.add(key)
        for value in graph[key]["inputs"].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and value[0] in graph:
                walk(value[0])
    walk(node)
    return visited


def test_preview_only_drives_low_then_promote_reconnects_original_high(tmp_path, monkeypatch):
    base = build(tmp_path, monkeypatch)
    assert base["sampling"]["mode"] == "two_pass"
    high = base["sampling"]["high_output_node"]
    preview = apply_take_operation(deepcopy(base), "low_preview")
    assert is_low_preview(preview["recipe"])
    g = preview["prompt"]
    assert g["9"]["inputs"]["mode"] == "refresh" and g["9"]["inputs"]["stage_role"] == "native_low"
    assert high not in reaches(g, "12") and "9" in reaches(g, "12")
    assert g["12"]["inputs"]["filename_prefix"].startswith("T8_DirectorPreviews/")
    assert not any("Upscale" in g[n]["class_type"] for n in reaches(g, "12"))
    parent = dict(artifact_path="older/manifest.json", artifact_sha256="a" * 64, request_id="old")
    promoted = apply_take_operation(deepcopy(base), "promote_preview", parent)
    assert high in reaches(promoted["prompt"], "12")
    assert promoted["prompt"]["10"] == base["prompt"]["10"]
    assert promoted["prompt"][high] == base["prompt"][high]
    assert promoted["prompt"]["9"]["inputs"]["selected_artifact"] == parent["artifact_path"]


def test_parent_must_be_immutable_and_belong_to_this_shot(tmp_path, monkeypatch):
    store, project, path, receipt = receipt_job(tmp_path)
    shot = receipt["shot_id"]
    snap = {"project": {"id": project}, "shot_id": shot, "seed": 34, "recipe": "director_two_pass_low_preview"}
    row = {"artifact_path": "saved/manifest.json", "artifact_sha256": "A"*64, "status": "refreshed"}
    receipt.update(snapshot=snap, snapshot_sha256=sha(snap))
    receipt["result"]["seed"] = snap["seed"]
    receipt["terminal"] = {"state": "success", "outputs": {"9":{"t8_stage_reuse":[row]}}}
    atomic_json(path, receipt)
    monkeypatch.setattr(routes, "director_job_status", lambda p: pytest.fail("restart uses durable receipt"))
    parent = routes._low_take_parent(store, project, shot, path.stem)
    assert (parent["request_id"], parent["seed"], parent["artifact_path"]) == (path.stem, 34, row["artifact_path"])
    with pytest.raises(ValueError, match="项目和镜头"):
        routes._low_take_parent(store, project, path.stem, path.stem)
    receipt["terminal"]["outputs"]["9"]["t8_stage_reuse"] = [row,row]
    atomic_json(path, receipt)
    with pytest.raises(ValueError, match="没有已验证"):
        routes._low_take_parent(store, project, shot, path.stem)

def test_preview_cannot_be_included_in_final_film(tmp_path):
    from test_director_film import setup
    from h3_audio_t8_pkg.director_film import prepare_film
    store, output, project, records = setup(tmp_path)
    records[0]["recipe"] = "director_t2va_native_two_pass_4plus4_low_preview"
    manifest = prepare_film(store, project, records, output)
    assert not manifest["ready"] and manifest["errors"][0]["shot_id"] == records[0]["shot_id"]


def test_hot_native_selector_ignores_only_exact_replaced_sampler_buffers():
    """Core Dynamic binds backups to the live replacement, not the dormant view."""
    from h3_audio_t8_pkg.patch_stack_policy import UnverifiedModelStack
    _, _, dry = inputs()
    noise, guider, sampler, sigmas, latent = dry
    from h3_audio_t8_pkg.modular_sampling import native_explicit, reuse
    bound, _, _, context, _ = native_explicit.bind_stage(guider.model_patcher, sampler, sigmas, latent)
    guider.model_patcher = bound
    before = reuse.request_identity(noise, guider, sampler, sigmas, latent, context)
    net = bound.model
    previous, active = net.model_sampling, bound.object_patches["model_sampling"]
    assert previous is not active
    backup = {f"model_sampling.{name}": (active, value)
              for name, value in active.named_buffers(recurse=False)}
    assert backup
    try:
        bound.backup_buffers = dict(backup)
        bound.object_patches_backup["model_sampling"] = previous
        net.model_sampling = active
        assert reuse.request_identity(noise, guider, sampler, sigmas, latent, context) == before
        assert bound.backup_buffers == backup and net.model_sampling is active
        key = next(iter(backup))
        bound.backup_buffers[key] = (object(), backup[key][1])
        with pytest.raises((ValueError, UnverifiedModelStack)):
            reuse.request_identity(noise, guider, sampler, sigmas, latent, context)
    finally:
        net.model_sampling = previous
        bound.object_patches_backup.pop("model_sampling", None)
        bound.backup_buffers.clear()
