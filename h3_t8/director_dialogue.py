"""Reversible ADR on one frozen shot. Original takes and continuation stay untouched."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import threading

from .director_film import film_media, load_film
from .director_media import run_media
from .director_project import atomic_json, contained, file_sha, identity, sha
from .ffmpeg_utils import resolve_ffmpeg
from .source_audio_plan import dialogue_selection, make_dialogue_plan, repair_dialogue


_LOCK = threading.RLock()
PLAN_SCHEMA = "t8.director.dialogue_plan.v1"
TAKE_SCHEMA = "t8.director.dialogue_take.v1"


def _fraction(wire):
    return Fraction(wire["num"],wire["den"])


def _location(store, owner, film_id, plan_id):
    return contained(store.root, f"film_dialogue/{identity(owner)}/{identity(film_id)}/{identity(plan_id)}")


def _json_file(path, schema):
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("schema") != schema or record.get("sha256")
            != sha({key: value for key, value in record.items() if key != "sha256"})):
        raise ValueError("对白记录的版本或内容摘要不一致")
    return record


def _seal(path, record):
    record = {**record, "sha256": sha(record)}
    atomic_json(path, record)
    return record


def _pcm(path, scratch):
    import numpy as np
    import torch

    info = run_media("dialogue_audio", path, output_npy=scratch)
    with scratch.open("rb") as handle:
        data = np.load(handle,allow_pickle=False)
    if (data.dtype != np.float32 or data.shape != (info["channels"],info["samples"])
            or hashlib.sha256(memoryview(np.ascontiguousarray(data)).cast("B")).hexdigest() != info["pcm_sha256"]):
        raise ValueError("源音轨完整 PCM 和解码回执不一致")
    return {"waveform": torch.from_numpy(data)[None,...], "sample_rate": info["sample_rate"]}, info


def _binding(film, index):
    if type(index) is not int or not 0 <= index < len(film["entries"]):
        raise ValueError("请选择冻结整片中的单个镜头")
    entry = film["entries"][index]
    return {key:entry[key] for key in ("shot_id","version_id","media_sha256","in_frame","out_frame")}


def _source_frame(frame, picture, pcm):
    if type(frame) is not int:
        raise ValueError("使用实际源片整数帧标记台词，不使用字符串或浮点秒")
    at = _fraction(picture["first_time"]) + frame/_fraction(picture["fps"])
    return round((at-_fraction(pcm["first_time"]))*pcm["sample_rate"])


def prepare(store, owner, film_id, plan_id, value):
    film = load_film(store, owner, film_id)
    if (not isinstance(value,dict) or set(value)!={"film_sha256","index","cues","voices","confirmed_speaker_labels"}
            or value["film_sha256"] != film["sha256"] or value["confirmed_speaker_labels"] is not True):
        raise ValueError("请确认当前固定成片和说话人标注，不自动推断人物")
    location = _location(store,owner,film_id,plan_id)
    index = value["index"]
    binding = _binding(film,index)
    if not isinstance(value["cues"],list) or not value["cues"]:
        raise ValueError("请在所选镜头标注至少一条对白的起止帧、说话人和原文")
    fingerprint = sha(value)
    with _LOCK:
        path = location/"plan.json"
        if path.exists():
            old = load_plan(store,owner,film_id,plan_id)
            if old["fingerprint"] != fingerprint:
                raise ValueError("原对白计划没有被覆盖；更改标注请按新计划保存")
            return old
        source = film_media(store,owner,film_id,index)
        with tempfile.TemporaryDirectory(prefix='t8-dialogue-plan-') as tmp:
            picture = run_media("dialogue_picture",source)
            audio, timeline = _pcm(source,Path(tmp)/"master.npy")
        cues = []
        for line in value["cues"]:
            if (not isinstance(line,dict) or set(line)!={"id","role_id","start_frame","end_frame","text"}
                    or type(line["start_frame"]) is not int or type(line["end_frame"]) is not int
                    or not binding["in_frame"] <= line["start_frame"] < line["end_frame"] <= binding["out_frame"]):
                raise ValueError("每条对白必须在当前采用帧范围内，采用结束帧不包含在区间内")
            cues.append({"id":line["id"], "role_id":line["role_id"], "text":line["text"],
                         "start_sample":_source_frame(line["start_frame"],picture,timeline),
                         "end_sample":_source_frame(line["end_frame"],picture,timeline),
                         "guard_before_samples":0, "guard_after_samples":0})
        plan = make_dialogue_plan(audio,cues,value["voices"])
        if file_sha(source) != binding["media_sha256"]:
            raise ValueError("核对过程中原成片改变，未记录对白计划")
        row = {"schema":PLAN_SCHEMA, "id":plan_id, "project_id":owner, "film_id":film_id,
               "film_sha256":film["sha256"], "fingerprint":fingerprint, "index":index, "source":binding,
               "source_picture":picture, "source_audio":timeline, "cues_frames":value["cues"],
               "cues_samples":cues, "voices":value["voices"], "pcm_plan_sha256":json.loads(plan.json)["sha256"],
               "speaker_provenance":"explicit_user_assigned_not_acoustic_diarization"}
        return _seal(path,row)


def load_plan(store,owner,film_id,plan_id):
    film = load_film(store,owner,film_id)
    plan = _json_file(_location(store,owner,film_id,plan_id)/"plan.json",PLAN_SCHEMA)
    if ((plan["id"],plan["project_id"],plan["film_id"],plan["film_sha256"]) != (plan_id,owner,film_id,film["sha256"])
            or plan["source"] != _binding(film,plan["index"])):
        raise ValueError("对白稿不属于此冻结版本，不会套用于其它镜头")
    return plan


def _selection(plan, original, audio_plan, selection):
    if not isinstance(selection,dict) or set(selection)!={"cue_id","role_id","start_frame","end_frame"}:
        raise ValueError("请选择一条对白、说话人与准确起止帧")
    start = _source_frame(selection["start_frame"],plan["source_picture"],plan["source_audio"])
    end = _source_frame(selection["end_frame"],plan["source_picture"],plan["source_audio"])
    return dialogue_selection(audio_plan,original,selection["cue_id"],selection["role_id"],start,end)


def _remux(source, patched, timeline, temp, output):
    raw = temp/"edited-pcm.raw"
    patched["waveform"][0].numpy().T.astype("<f4",copy=False).tofile(raw)
    args = [resolve_ffmpeg(),"-hide_banner","-nostdin","-loglevel","error","-copyts",
            "-i",str(source),"-itsoffset",f"{float(_fraction(timeline['first_time'])):.15f}",
            "-f","f32le","-ar",str(timeline["sample_rate"]),"-ac",str(timeline["channels"]),"-i",str(raw),
            "-map","0:v:0","-map","1:a:0","-map_metadata","0","-c:v","copy","-c:a","aac","-b:a","192k",
            "-avoid_negative_ts","disabled","-movflags","+faststart","-n",str(output)]
    result = subprocess.run(args,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,
                            timeout=900,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),check=False)
    if result.returncode:
        raise ValueError("对白重新封装失败；原片不变："+result.stderr.decode("utf-8",errors="replace")[-1200:])


def perform(store,owner,film_id,plan_id,take_id,value):
    identity(take_id)
    allowed = {"plan_sha256","selection","mode","replacement","replacement_role","replacement_text","fade_ms"}
    if not isinstance(value,dict) or set(value)-allowed or value.get("mode") not in {"original","redo"}:
        raise ValueError("对白操作必须明确原声或重做，不会自动切换")
    location = _location(store,owner,film_id,plan_id)
    request_sha = sha(value)
    with _LOCK:
        path = location/f"{take_id}.json"
        if path.exists():
            old = take(store,owner,film_id,plan_id,take_id)
            if old["request_sha256"] != request_sha:
                raise ValueError("重做请求 ID 已用于其它参数，原候选保留")
            return old
        plan = load_plan(store,owner,film_id,plan_id)
        if plan["sha256"] != value.get("plan_sha256"):
            raise ValueError("对白计划已切换，未切换原声或生成候选")
        source = film_media(store,owner,film_id,plan["index"])
        row = {"schema":TAKE_SCHEMA, "id":take_id, "project_id":owner, "film_id":film_id, "plan_id":plan_id,
               "plan_sha256":plan["sha256"], "source":plan["source"], "index":plan["index"],
               "audio_first_time":plan["source_audio"]["first_time"],
               "request_sha256":request_sha, "mode":value["mode"], "adopted":False}
        with tempfile.TemporaryDirectory(dir=location,prefix="pending-") as scratch:
            tmp = Path(scratch)
            original, source_info = _pcm(source, tmp/"original.npy")
            if source_info != plan["source_audio"]:
                raise ValueError("音轨样本或 PTS 与原计划不一致")
            audio_plan = make_dialogue_plan(original,plan["cues_samples"],plan["voices"])
            if json.loads(audio_plan.json)["sha256"] != plan["pcm_plan_sha256"]:
                raise ValueError("执行时音轨编辑计划和原始绑定不一致")
            selected = _selection(plan,original,audio_plan,value.get("selection"))
            opts = {k:selected[k] for k in ("cue_id","role_id","start_sample","end_sample")}
            if value["mode"] == "original":
                _, receipt = repair_dialogue(audio_plan,original,**opts)
                if file_sha(source) != plan["source"]["media_sha256"]:
                    raise ValueError("媒体在处理期间变化，未登记原声对照")
                return _seal(path,{**row,"audio_repair":receipt,"media_sha256":plan["source"]["media_sha256"]})

            replacement = value.get("replacement")
            if not isinstance(replacement,dict) or not {"asset_id","sha256"}<=set(replacement)<={
                    "asset_id","sha256","first_sample"}:
                raise ValueError("请选一条实际录制或生成的重做音轨")
            if value.get("replacement_role") != selected["role_id"]:
                raise ValueError("重做音轨绑定的说话人与所选台词不同")
            asset = store.asset(identity(replacement["asset_id"]),verify=True)
            if asset.get("kind") != "audio" or asset.get("sha256") != replacement["sha256"]:
                raise ValueError("重做素材的类型或字节不一致")
            redone_asset = contained(store.input_root,asset["server_path"])
            redone, redo_clock = _pcm(redone_asset,tmp/"redone.npy")
            offset = replacement.get("first_sample")
            if offset is not None:
                upto = offset + selected["end_sample"] - selected["start_sample"] if type(offset) is int else -1
                if type(offset) is not int or not 0 <= offset < upto <= redo_clock["samples"]:
                    raise ValueError("明确选用的重做样本范围超出实际音轨")
                redone["waveform"] = redone["waveform"][...,offset:upto].contiguous()
            fade = value.get("fade_ms",0)
            if type(fade) is not int or not 0<=fade<=1000:
                raise ValueError("淡接使用0至1000毫秒的整数设置，且只能在选区内")
            candidate, receipt = repair_dialogue(audio_plan,original,**opts,mode="redo",replacement=redone,
                replacement_role=value["replacement_role"],replacement_text=value.get("replacement_text",""),
                fade_samples=round(Fraction(fade*selected["sample_rate"],1000)))
            pending = tmp/"candidate.mp4"
            _remux(source,candidate,source_info,tmp,pending)
            picture = run_media("dialogue_picture",pending)
            if picture != plan["source_picture"]:
                raise ValueError("封装后解码画面或帧 PTS 改变，候选未登记")
            rendered, rendered_clock = _pcm(pending,tmp/"candidate.npy")
            rate = source_info["sample_rate"]
            delta = rendered_clock["samples"]-source_info["samples"]
            if (not -1<=delta<=1023 or rendered["sample_rate"]!=rate or rendered_clock["channels"]!=source_info["channels"]
                    or abs(_fraction(rendered_clock["first_time"])-_fraction(source_info["first_time"]))>Fraction(1,rate)):
                raise ValueError("候选音频起点、采样率或声道与原轨不一致，未登记")
            if file_sha(source) != row["source"]["media_sha256"] or file_sha(redone_asset) != replacement["sha256"]:
                raise ValueError("媒体在处理期间变化；候选未登记")
            target=location/f"{take_id}.mp4"
            digest=file_sha(pending)
            pending.replace(target)
            try:
                return _seal(path,{**row,"audio_repair":receipt,"replacement_asset":asset["id"],"replacement_sha256":asset["sha256"],
                    "replacement_first_sample":offset,"media_sha256":digest,"picture":picture,
                    "output_audio":rendered_clock,"audio_encoding":"aac","audio_tail_padding_samples":delta,
                    "all_video_frames_preserved":True,"lip_motion_resynthesized":False})
            except BaseException:
                target.unlink(missing_ok=True)
                raise


def _verified_take(store,owner,film_id,plan_id,take_id):
    plan = load_plan(store,owner,film_id,plan_id)
    job = _json_file(_location(store,owner,film_id,plan_id)/f"{identity(take_id)}.json",TAKE_SCHEMA)
    if ((job["id"],job["project_id"],job["film_id"],job["plan_id"],job["plan_sha256"])
            != (take_id,owner,film_id,plan_id,plan["sha256"]) or job["source"]!=plan["source"]):
        raise ValueError("对白版本不属于当前冻结原片")
    # GET and idempotent POST must not report a candidate whose bytes
    # disappeared or changed after registration.
    if job["mode"] == "original":
        file = film_media(store,owner,film_id,job["index"])
        if job["media_sha256"] != plan["source"]["media_sha256"]:
            raise ValueError("对白版本与原声摘要不一致")
    else:
        file = _location(store,owner,film_id,plan_id)/f"{take_id}.mp4"
        if not file.is_file() or file_sha(file)!=job["media_sha256"]:
            raise ValueError("对白版本媒体缺失或已变化，不替换为别的版本")
    return job, file


def take(store,owner,film_id,plan_id,take_id):
    return _verified_take(store,owner,film_id,plan_id,take_id)[0]


def media_file(store,owner,film_id,plan_id,take_id):
    return _verified_take(store,owner,film_id,plan_id,take_id)[1]
