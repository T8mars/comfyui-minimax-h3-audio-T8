"""External conversion routes with real decoded media, plus old take fallback."""
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import uuid

import av
import numpy as np
import pytest

from h3_audio_t8_pkg import director_external, director_routes
from h3_audio_t8_pkg.director_project import ProjectStore, file_sha, new_project
from test_director_external_routes import external_route as _external_route, register
from test_director_radar_routes import radar_routes as _radar_routes, dispatch

radar_routes = _radar_routes
external_route = _external_route
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                                reason="requires real FFmpeg and ffprobe")


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *map(str, args)],
                   check=True, capture_output=True, timeout=45)


def test_cfr_conversion_uses_byte_copy_and_persists_only_derived_identity(external_route):
    store, output, source, body, handlers = external_route
    settings, p = _settings(body, handlers)
    before = file_sha(source)
    code, result = register({**body, "conversion": settings}, handlers)
    assert code == 200, result
    record = result["record"]
    assert record["conversion"]["byte_copy"] and record["media_sha256"] == before
    assert record["conversion"]["source_sha256"] == before and not record["can_resample"]
    mapping = director_external.conversion_map_file(store, body["project"]["id"], body["take_id"], output)
    rows = _rows(mapping)
    assert len(rows) == 12 and rows[-1]["output_time"] == rows[-1]["source_time"]
    assert p["frames"] == 12
    assert store.load(body["project"]["id"]) == body["project"]
    assert register({**body, "conversion": settings}, handlers)[1]["already_registered"]
    assert file_sha(source) == before


def _settings(body, handlers, *, track=-1, rotation="apply", fps=24):
    code, p = dispatch(handlers[director_routes.PREFIX + "/external-takes/conversion-preview"],
                       {"project_id": body["project"]["id"], "asset_id": body["asset_id"]})
    assert code == 200, p
    track = p["audio_tracks"][track]["index"] if track is not None and p["audio_tracks"] else None
    return {"source_sha256": p["source_sha256"], "preview_sha256": p["preview_sha256"],
            "fps": fps, "rotation": rotation, "audio_index": track}, p


def _rows(mapping):
    return [json.loads(l) for l in mapping.read_text(encoding="utf-8").splitlines()[1:]]


def _camera(source, *, tracks):
    raw = source.with_name("camera-original-clock.mp4")
    args = ["-f","lavfi","-i","testsrc2=size=512x320:rate=30:duration=2.5"]
    audio = []
    if tracks:
        args += ["-f","lavfi","-i","sine=frequency=257:sample_rate=48000:duration=2.5",
                 "-f","lavfi","-i","sine=frequency=919:sample_rate=48000:duration=2.5"]
        audio = ["-map","1:a","-map","2:a","-af","asetpts=PTS+1/TB","-c:a","aac"]
    _ffmpeg(*args,"-map","0:v",*audio,"-vf","select='not(eq(mod(n,7),0))',setpts=PTS+30,setsar=4/3",
             "-fps_mode","passthrough","-c:v","libx264","-bf","0","-threads","1",raw)
    _ffmpeg("-copyts","-display_rotation:v:0","90","-i",raw,"-map","0","-c","copy",source)


def _camera_project(external_route, tracks):
    store, output, _, old, handlers = external_route
    asset_id = str(uuid.uuid4())
    source = store.input_root / "t8_director" / asset_id / "phone.mp4"
    source.parent.mkdir(parents=True)
    _camera(source, tracks=tracks)
    asset = store.register_asset(source, asset_id, "有方向的手机原片.mp4")
    project = new_project()
    project["assets"] = [asset]
    project["doc"]["shots"][0].update(tray=[asset_id], selected=asset_id)
    project = store.save(project, 0)
    return store, output, source, {**old,"project":project,"shot_id":project["current"],
                                   "asset_id":asset_id,"take_id":str(uuid.uuid4())}, handlers


def _receipt_output(output, body):
    return output / "T8_Director_External" / body["project"]["id"] / (body["take_id"] + ".mp4")


@pytest.mark.parametrize("tracks,rotation,fps", [(False,"apply",24),(True,"apply",24),(True,"ignore",48)])
def test_actual_vfr_matrix_anamorphic_and_selected_audio(external_route, tracks, rotation, fps):
    store, output, source, body, handlers = _camera_project(external_route, tracks)
    before = file_sha(source)
    settings, p = _settings(body, handlers, track=-1 if tracks else None, rotation=rotation, fps=fps)
    assert p["variable_rate"] and p["rotation_degrees"] == 90 and p["display_matrix"]
    assert p["first_time"]["num"] != 0 and p["sar"] == {"num":4,"den":3}
    assert len(p["audio_tracks"]) == (2 if tracks else 0)
    old_code, old = register({**body,"take_id":str(uuid.uuid4())},handlers)
    assert old_code == 400 and old["registration_state"] == "not_registered"
    code, got = register({**body,"conversion":settings},handlers)
    assert code == 200, got
    stored = got["record"]
    assert not stored["conversion"]["byte_copy"] and stored["conversion"]["source_sha256"] == before
    assert stored["media_sha256"] != before and file_sha(source) == before
    assert (stored["media"]["width"],stored["media"]["height"]) == ((320,682) if rotation=="apply" else (682,320))
    assert stored["decoded_clock"]["video"]["first_time"] == {"num":0,"den":1}
    assert stored["decoded_clock"]["video"]["fps"] == {"num":fps,"den":1}
    if tracks:
        assert stored["conversion"]["audio_decoder_padding"] in range(1024)
        assert stored["conversion"]["audio_logical_samples"] == round(Fraction(stored["media"]["frames"]*48000,fps))
        with av.open(str(_receipt_output(output,body))) as c:
            samples = np.concatenate([f.to_ndarray().reshape(-1) for f in c.decode(audio=0)])
        freq = (np.argmax(abs(np.fft.rfft(samples[2048:50048]))) * 48000 / len(samples[2048:50048]))
        assert abs(919 - freq) < 3  # not the first soundtrack and not mixed
    else:
        assert stored["decoded_clock"]["audio"] is None
    mp = director_external.conversion_map_file(store,body["project"]["id"],body["take_id"],output)
    rows = _rows(mp)
    assert len(rows) == stored["media"]["frames"]
    assert rows[0]["source_time"]["num"] != 0
    assert all(Fraction(x["output_time"]["num"],x["output_time"]["den"]) == Fraction(i,fps) for i,x in enumerate(rows))
    fresh = ProjectStore(store.root.parent,store.input_root)
    assert director_external.external_results(fresh,body["project"]["id"],output) == [stored]
    assert fresh.load(body["project"]["id"]) == body["project"]


def test_wrong_preview_and_unselected_track_not_published(external_route):
    store,output,source,body,handlers = external_route
    options,_ = _settings(body,handlers)
    for changed in ({**options,"preview_sha256":"9"*64},{**options,"audio_index":744}):
        code,got=register({**body,"conversion":changed},handlers)
        assert code == 400 and got["registration_state"] == "not_registered"
    assert not list(output.rglob("*.mp4")) and not list(output.rglob("*.jsonl"))
    assert source.is_file() and store.load(body["project"]["id"]) == body["project"]


def test_withdraw_conversion_is_idempotent_and_never_deletes_source_or_frozen_files(external_route):
    store, output, source, body, handlers = external_route
    opts,_ = _settings(body, handlers)
    code, result = register({**body,"conversion":opts},handlers)
    assert code == 200, result
    record = result["record"]
    ids = {"project_id":body["project"]["id"],"take_id":body["take_id"]}
    route = handlers[director_routes.PREFIX+"/external-takes/{project_id}/{take_id}/withdraw"]
    request = {"receipt_sha256":record["receipt_sha256"]}
    new = deepcopy(body["project"])
    new["doc"]["shots"][0]["adoptedResultId"] = "external:" + body["take_id"]
    new = store.save(new,new["revision"])
    assert dispatch(route,request,match_info=ids)[0] == 400
    new["doc"]["shots"][0].pop("adoptedResultId")
    saved = store.save(new,new["revision"])
    map_file = director_external.conversion_map_file(store,ids["project_id"],ids["take_id"],output)
    target = _receipt_output(output,body)
    names = (source, map_file, target)
    hashes = list(map(file_sha,names))
    for _ in range(2):
        assert dispatch(route,request,match_info=ids) == (200, {"take_id":ids["take_id"],"withdrawn":True,"files_deleted":False})
    assert not director_external.external_results(store,ids["project_id"],output)
    assert register({**body,"conversion":opts},handlers)[1]["withdrawn"]
    assert list(map(file_sha,names)) == hashes and store.load(ids["project_id"]) == saved


def test_modified_or_missing_frame_map_is_an_explicit_error(external_route):
    store,output,source,body,handlers = external_route
    opts,_=_settings(body,handlers)
    code,value=register({**body,"conversion":opts},handlers)
    assert code==200,value
    mapping=director_external.conversion_map_file(store,body["project"]["id"],body["take_id"],output)
    mapping.write_bytes(mapping.read_bytes()+b"\n")
    with pytest.raises(ValueError,match="映射"):
        director_external.conversion_map_file(store,body["project"]["id"],body["take_id"],output)
    results=director_external.external_results(store,body["project"]["id"],output)
    assert len(results)==1 and results[0]["state"]=="error" and not results[0]["outputs"] and source.exists()
