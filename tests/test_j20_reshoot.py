import copy
from pathlib import Path
import json
import os

import pytest
from h3_audio_t8_pkg.director_reshoot import plan
from h3_audio_t8_pkg.director_batch import capture_resources, verify_resources, record_model_digests
from h3_audio_t8_pkg.director_project import file_sha
from test_director_batch import _setup


def test_scheduled_stack_is_in_manifest_once_but_never_deduplicated_in_graph(tmp_path):
    store, _, project, _ = _setup(tmp_path)
    project["doc"]["sharedRefs"] = []
    for shot in project["doc"]["shots"]:
        shot.update(tray=[], refs=[], first=None, last=None, audio=None, selected=None)
    weight = tmp_path/"window"
    weight.write_bytes(b"abc")
    stat = weight.stat()
    rows = [{"name":"x","strength":s} for s in (1., -1.)]+[{"enabled":False}]
    built = {"prompt":{"9":{"class_type":"MiniMaxH3AttachLoRAWindowsT8",
                            "inputs":{"windows_json":json.dumps(rows)}}},"report":{}}
    resources = capture_resources(store, project, [built], lambda *_: weight)
    assert list(resources["models"]) == ["loras:x"]
    record_model_digests(built, resources)
    assert built["report"]["selected_weight_sha256"] == {"loras:x":file_sha(weight)}
    assert json.loads(built["prompt"]["9"]["inputs"]["windows_json"]) == rows
    weight.write_bytes(b"def")
    os.utime(weight,ns=(stat.st_atime_ns,stat.st_mtime_ns))
    with pytest.raises(ValueError,match="模型已变化"):
        verify_resources(store,resources,lambda *_: weight)


def test_rebuild_only_actual_consumers_not_neighbors_or_old_versions(tmp_path):
    raw = [{"id":k,"adoptedResultId":k+"p"} for k in "ABCD"]
    p = {"id":"project","doc":{"shots":raw},"assets":[]}
    models = tmp_path/"base"
    models.write_bytes(b"old")
    records, reports, frozen = [], {}, {}
    for k in "ABCD":
        media = tmp_path/(k+".mp4")
        media.write_bytes(k.encode())
        records.append({"shot_id":k,"request_id":k,"prompt_id":k+"p","snapshot_available":True,
            "state":"success","outputs":{"12":{"images":[{"filename":media.name}]}}})
        p["assets"].append({"id":k,"source_frame":{"media_sha256":file_sha(media),"frame":12,"fps":24}})
        refs = [{"asset_id":chr(ord(k)-1),"role":"first_frame"}] if k in "BC" else []
        shot = {"id":k,"media_map":refs}
        prompt = {"1":{"class_type":"UNETLoader","inputs":{"unet_name":"base"}},
                  "2":{"class_type":"prompt","inputs":{"prompt":k}}}
        reports[k] = {"shot":shot,"seed":3,"prompt":prompt}
        frozen[k] = {"project_id":"project","complete":True,"prompt_id":k+"p","request_id":k,
            "snapshot":{"shot_id":k,"project":{"id":"project"},"prompt":copy.deepcopy(prompt),"seed":3,
            "report":{"shots":[copy.deepcopy(shot)],"selected_weight_sha256":{"diffusion_models:base":file_sha(models)}}}}
    def check(verify=True):
        return {r["shot_id"]:r for r in plan(p,records,tmp_path,reports.get,frozen.get,lambda *_:models,verify)["rows"]}
    assert all(r["state"]=="keep" for r in check().values())
    reports["B"]["prompt"]["2"]["inputs"]["prompt"]="revised"
    before = copy.deepcopy((p,records,frozen,reports))
    rows = check()
    assert rows["B"]["ready"] and rows["B"]["state"]=="rebuild"
    assert rows["C"]["state"]=="rebuild" and not rows["C"]["ready"]
    assert rows["A"]["state"]==rows["D"]["state"]=="keep"
    assert (p,records,frozen,reports)==before
    p["doc"]["shots"].reverse()
    assert check()["C"]["state"]=="rebuild"
    reports["B"]["prompt"]["2"]["inputs"]["prompt"]="B"
    frozen["B"]["project_id"]="another-project"
    assert check()["C"]["state"]=="unknown"
    frozen["B"]["project_id"]="project"
    models.write_bytes(b"new")
    assert check()["A"]["weight_check"]=="different"
    assert not check()["B"]["ready"]
    assert check(False)["D"]["weight_check"]=="not_verified"
    assert check(False)["D"]["state"]=="keep"
    del frozen["A"]["snapshot"]["report"]["selected_weight_sha256"]
    assert check()["A"]["state"]=="unknown"
    raw[0].pop("adoptedResultId")
    assert check()["D"]["state"]=="unknown"
    records.pop()
    assert check()["D"]["state"]=="missing" and check()["D"]["ready"]
