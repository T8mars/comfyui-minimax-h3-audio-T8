"""Reference package regression: real safetensors, no model downloads."""
from contextlib import nullcontext

import folder_paths
import pytest

from h3_audio_t8_pkg import reference_package as rp
from h3_audio_t8_pkg.nodes_reference_package import (
    MiniMaxH3ReferenceLoadEXPT8 as Load,
    MiniMaxH3ReferenceSaveEXPT8 as Save,
    MiniMaxH3ReferenceRouteEXPT8 as Route,
)
from h3_audio_t8_pkg.reference_runtime import ReferenceSet, capture_set
from test_reference_package import fixture


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    models, extra = tmp_path / "models", tmp_path / "extra"
    extra.mkdir()
    monkeypatch.setattr(folder_paths, "models_dir", str(models))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {"refmods": ([str(extra)], {".safetensors"})})
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})
    if hasattr(folder_paths, "cache_helper"):
        monkeypatch.setattr(folder_paths, "cache_helper", type(folder_paths.cache_helper)())
    return models / "refmods", extra


def test_save_never_reports_a_name_bound_to_a_different_role(dirs):
    local, extra = dirs
    old = rp.capture_package(*fixture("A"))
    receipt = rp.save_package(old, extra / "role.safetensors", confirmed=True)
    new = rp.capture_package(*fixture("B"))
    with pytest.raises(FileExistsError, match="role.safetensors"):
        Save.execute(new, "role.safetensors", True)
    assert not (local / "role.safetensors").exists()
    loaded = Load.execute("role.safetensors", receipt["sha256"]).result[0]
    assert loaded.manifest_json == old.manifest_json


def test_save_then_load_in_same_file_list_cache_scope(dirs):
    package = rp.capture_package(*fixture())
    helper = getattr(folder_paths, "cache_helper", None)
    with helper if helper is not None else nullcontext():
        assert rp.installed_package_names() == []
        unrelated = (["keep"], {}, 0)
        folder_paths.filename_list_cache["unrelated"] = unrelated
        if helper is not None:
            helper.set("unrelated", unrelated)
        result = Save.execute(package, "role_A.safetensors", True).result
        assert result[1] in rp.installed_package_names()
        assert Load.execute(result[1], result[2]).result[0].manifest_json == package.manifest_json
        assert folder_paths.filename_list_cache["unrelated"] is unrelated
        if helper is not None:
            assert helper.get("unrelated") is unrelated


@pytest.mark.parametrize("fault", ["short", "same_size", "wrong_role"])
def test_bad_reference_write_is_not_published_and_filename_is_reusable(tmp_path, monkeypatch, fault):
    from pathlib import Path
    package = rp.capture_package(*fixture("A"))
    other = rp.capture_package(*fixture("B"))
    writer = rp.save_file
    destination = tmp_path / "actor.safetensors"

    def broken(data, name, metadata):
        if fault == "wrong_role":
            return writer(other.tensors, name, metadata={rp.META_KEY: other.manifest_json})
        writer(data, name, metadata=metadata)
        raw = bytearray(Path(name).read_bytes())
        raw[-1] ^= 1
        Path(name).write_bytes(raw[:-4] if fault == "short" else raw)

    with monkeypatch.context() as patch:
        patch.setattr(rp, "save_file", broken)
        with pytest.raises(ValueError):
            rp.save_package(package, destination, confirmed=True)
    assert not destination.exists() and not list(tmp_path.glob(".t8-ref-*"))
    receipt = rp.save_package(package, destination, confirmed=True)
    assert rp.load_package(destination, expected_sha256=receipt["sha256"]).manifest_json == package.manifest_json


@pytest.mark.parametrize("field", ["role_id", "voice", "visual"])
def test_role_fields_cannot_silently_overwrite_user_choice(field):
    package = rp.capture_package(*fixture("A"))
    value = '"B"' if field == "role_id" else "false"
    ambiguous = '[{"' + field + '":' + value + ',"role_id":"A","visual":true,"voice":true}]'
    with pytest.raises(ValueError, match="Duplicate"):
        Route.execute({"package_0": package}, ambiguous)
    with pytest.raises(ValueError, match="Duplicate"):
        ReferenceSet((package,), ambiguous).routed()
    _, report = capture_set([package], '[{"role_id":"A","visual":false,"voice":true}]')
    assert [m["kind"] for m in report["mapping"]] == ["audio"]
