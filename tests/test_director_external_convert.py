"""External conversion routes with real decoded media, plus old take fallback."""
from copy import deepcopy
from fractions import Fraction
import json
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
    return [json.loads(line) for line in mapping.read_text(encoding="utf-8").splitlines()[1:]]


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


@pytest.mark.parametrize("audio_duration", ["0.25", "0.75"])
def test_conversion_aligns_short_or_long_audio_even_when_video_matches(tmp_path, audio_duration):
    from h3_audio_t8_pkg import director_external_convert as codec
    source = tmp_path / "clock.mp4"
    target = tmp_path / "result.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=64x32:rate=24:duration=0.5",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={audio_duration}",
            "-c:v", "libx264", "-threads", "1", "-c:a", "aac", source)
    before = file_sha(source)
    preview = codec.preview(source, before)
    settings = {"source_sha256": before, "preview_sha256": preview["preview_sha256"],
                "fps": 24, "rotation": "apply", "audio_index": preview["audio_tracks"][0]["index"]}
    conversion, evidence = codec.convert(source, target, tmp_path / "map.jsonl", settings)
    audio = evidence["decoded_clock"]["audio"]
    assert audio["samples"] in range(24000, 25024)
    assert not conversion["byte_copy"] and conversion["audio_logical_samples"] == 24000
    assert evidence["media"]["frames"] == 12 and file_sha(source) == before
    with av.open(str(target)) as media:
        samples = np.concatenate([frame.to_ndarray().reshape(-1) for frame in media.decode(audio=0)])
    assert np.max(abs(samples[:10000])) > 0.05
    assert (np.max(abs(samples[16000:23000])) < 0.01) == (audio_duration == "0.25")


def test_conversion_preserves_primary_video_not_attached_cover(tmp_path):
    from h3_audio_t8_pkg import director_external_convert as codec
    from PIL import Image
    poster, source = tmp_path / "cover.jpg", tmp_path / "clip.mp4"
    Image.new("RGB", (32, 32), "blue").save(poster)
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=64x32:rate=24:duration=0.5",
            "-i", poster, "-map", "0:v", "-map", "1:v", "-c:v:0", "libx264",
            "-threads", "1", "-c:v:1", "copy", "-disposition:v:1", "attached_pic", source)
    with av.open(str(source)) as media:
        assert len(media.streams.video) == 2
    before = file_sha(source)
    preview = codec.preview(source, before)
    settings = {"source_sha256": before, "preview_sha256": preview["preview_sha256"],
                "fps": 24, "rotation": "apply", "audio_index": None}
    conversion, evidence = codec.convert(source, tmp_path / "delivery.mp4", tmp_path / "map.jsonl", settings)
    assert not conversion["byte_copy"] and evidence["media"]["frames"] == 12
    assert len(evidence["source_timing"]["streams"]) == 1 and file_sha(source) == before


def test_conversion_contradictory_preview_not_offered_for_adoption(external_route):
    from h3_audio_t8_pkg.director_project import sha
    store, output, source, body, handlers = external_route
    settings, _ = _settings(body, handlers)
    code, result = register({**body, "conversion": settings}, handlers)
    assert code == 200, result
    project_id = body["project"]["id"]
    path = director_external._receipt_path(store, project_id, body["take_id"])
    receipt = json.loads(path.read_text(encoding="utf8"))
    receipt["conversion"]["source"]["frames"] += 10
    receipt.pop("sha256")
    receipt["sha256"] = sha(receipt)
    path.write_text(json.dumps(receipt), encoding="utf8")
    record, = director_external.external_results(store, project_id, output)
    assert record["state"] == "error" and not record["outputs"]
    assert source.exists() and store.load(project_id) == body["project"]


@pytest.mark.parametrize("failure", ["receipt_write", "oversize_metadata"])
def test_failed_conversion_does_not_publish_unreadable_take(external_route, monkeypatch, failure):
    from h3_audio_t8_pkg import director_external_convert as codec
    store, output, source, body, handlers = external_route
    before = file_sha(source)
    with monkeypatch.context() as patch:
        if failure == "receipt_write":
            def fail_write(*args):
                raise OSError("receipt write failed")

            patch.setattr(director_external, "atomic_json", fail_write)
        else:
            original = codec._source

            def long_title(path):
                meta, pts, streams = original(path)
                meta["audio_tracks"][0]["title"] = "声" * 24000
                return meta, pts, streams

            patch.setattr(codec, "_source", long_title)
        settings, _ = _settings(body, handlers)
        code, result = register({**body, "conversion": settings}, handlers)
    assert code == 400 and result["registration_state"] == "not_registered", result
    assert ("64KiB" if failure == "oversize_metadata" else "receipt write failed") in result["error"]
    assert not any(path.is_file() for path in output.rglob("*"))
    assert not director_external.external_results(store, body["project"]["id"], output)
    assert file_sha(source) == before and store.load(body["project"]["id"]) == body["project"]


def test_dual_video_surround_selection_is_bound_to_preview(tmp_path):
    from h3_audio_t8_pkg import director_external_convert as codec
    source = tmp_path / "双机位.mp4"
    _ffmpeg("-f","lavfi","-i","color=red:s=96x64:r=24:d=2",
            "-f","lavfi","-i","color=blue:s=128x64:r=24:d=2",
            "-f","lavfi","-i","sine=frequency=431:sample_rate=48000:duration=2",
            "-f","lavfi","-i","aevalsrc=0|0|0.35*sin(2*PI*953*t)|0|0|0:channel_layout=5.1:s=48000:d=2",
            "-map","0:v","-map","1:v","-map","2:a","-map","3:a",
            "-c:v","libx264","-c:a","aac","-b:a","384k",source)
    digest = file_sha(source)
    from h3_audio_t8_pkg.director_media import metadata
    assert metadata(source)["stream_notice"] is True
    p = codec.preview(source,digest)
    assert [v["index"] for v in p["video_tracks"]] == [0,1]
    assert [v["index"] for v in p["audio_tracks"]] == [2,3]
    assert p["width"] == 96
    settings = dict(source_sha256=digest,preview_sha256=p["preview_sha256"],
                    fps=24,rotation="apply",audio_index=3,mix_stereo=True)
    out, mapping = tmp_path/"out.mp4", tmp_path/"map.jsonl"
    with pytest.raises(ValueError,match="多条画轨"):
        codec.convert(source,out,mapping,settings)
    with pytest.raises(ValueError,match="身份不一致"):
        codec.convert(source,out,mapping,dict(settings,video_index=1))
    with pytest.raises(ValueError,match="画轨"):
        codec.preview(source,digest,3)
    chosen = codec.preview(source,digest,1)
    assert chosen["video_stream"]==1 and chosen["width"]==128
    settings.update(video_index=1,preview_sha256=chosen["preview_sha256"])
    receipt, evidence = codec.convert(source,out,mapping,settings)
    assert receipt["audio_policy"].startswith("stereo_downmix")
    assert receipt["settings"] == settings and receipt["input_layout"] == "5.1"
    assert evidence["media"]["frames"]==48 and receipt["audio_logical_samples"]==96000
    assert file_sha(source)==digest
    with av.open(str(out)) as f:
        first = next(f.decode(video=0)).to_ndarray(format="rgb24")
        assert first.shape==(64,128,3) and first[...,2].mean()>230 and first[...,0].mean()<20
    with av.open(str(out)) as f:
        a = np.concatenate([fr.to_ndarray() for fr in f.decode(audio=0)],axis=1)
    assert a.shape[0]==2 and .01 < np.max(np.abs(a)) < 1
    for channel in a:
        assert np.argmax(abs(np.fft.rfft(channel[24000:72000]))) == 953


def test_downmix_rejects_guessing_or_changing_a_label():
    from h3_audio_t8_pkg.director_external_convert import _fold, options
    track = {"channels":6,"layout":None}
    choice = dict(mix_stereo=True)
    with pytest.raises(ValueError,match="布局未知"):
        _fold(track, choice)
    assert "stereo" in _fold(track, dict(choice,input_layout="5.1"))
    with pytest.raises(ValueError,match="不一致"):
        _fold(dict(track,layout="5.1(side)"), dict(choice,input_layout="5.1"))
    for opts in ({"video_index":False},{"mix_stereo":"yes"},{"mix_stereo":True,"input_layout":"bad"}):
        with pytest.raises(ValueError):
            options(dict(source_sha256="3"*64,preview_sha256="4"*64,rotation="apply",
                         fps=24,audio_index=1,**opts))


def test_explicit_reference_copy_real_audio_and_idempotent_reopen(external_route):
    camera = _camera_project(external_route, True)
    store, output, source, body, handlers = camera
    settings, preview = _settings(body, handlers, track=1)
    data = {"project_id":body["project"]["id"], "asset_id":body["asset_id"], "conversion":settings}
    route = handlers[director_routes.PREFIX + "/external-takes/conversion-reference"]
    code, asset = dispatch(route, data)
    assert code == 200, asset
    assert asset["id"] != body["asset_id"] and asset["has_audio"]
    assert dispatch(route, data) == (200,asset)
    verified = store.asset(asset["id"],verify=True)
    assert verified == asset
    with av.open(str(store.input_root/asset['server_path'])) as f:
        assert len(f.streams.audio) == len(f.streams.video) == 1
        mono = np.concatenate([frame.to_ndarray()[0] for frame in f.decode(audio=0)])
        assert abs(np.argmax(np.abs(np.fft.rfft(mono[:48000]))) - 919) <= 1
    assert not list(output.rglob("*.mp4"))
    assert file_sha(source)==preview["source_sha256"]
    assert store.load(body['project']['id']) == body['project']
    assert dispatch(route,{**data,"project_id":str(uuid.uuid4())})[0]!=200


@pytest.mark.parametrize("duration,logical,copy", [("15.000", 720000, True), ("15.010", 720480, False)])
def test_15_second_aac_counts_timeline_not_padded_decoder_output(tmp_path, duration, logical, copy):
    from h3_audio_t8_pkg import director_external_convert as codec
    source = tmp_path / "十五秒长镜头_立体声校时.mp4"
    _ffmpeg("-f", "lavfi", "-i", "color=c=navy:size=896x512:rate=24:duration=15",
            "-f", "lavfi", "-i", f"sine=frequency=779:sample_rate=48000:duration={duration}",
            "-c:v", "libx264", "-preset", "ultrafast", "-threads", "2", "-c:a", "aac", "-ac", "2", source)
    before = file_sha(source)
    preview = codec.preview(source, before)
    track = preview["audio_tracks"][0]
    assert track["presentation_samples"] == logical
    opts = {"source_sha256": before, "preview_sha256": preview["preview_sha256"],
            "fps": 24, "rotation": "apply", "audio_index": track["index"]}
    result, evidence = codec.convert(source, tmp_path/"result.mp4", tmp_path/"frame.jsonl", opts)
    assert result["byte_copy"] is copy
    assert result["audio_logical_samples"] == 720000
    assert result["audio_decoder_padding"] == evidence["decoded_clock"]["audio"]["samples"] - 720000
    assert 0 <= result["audio_decoder_padding"] < 1024
    assert file_sha(source) == before
