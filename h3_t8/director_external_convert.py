"""Opt-in external take conversion, with a measured frame map and source identity.

The old byte-for-byte external take path never calls this module.
"""
from __future__ import annotations

from fractions import Fraction
import json
from math import lcm
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading

from .director_project import file_sha, sha
from .director_media import run_media
from .ffmpeg_utils import resolve_ffmpeg

SCHEMA = "t8.director.external_conversion.v1"
_FORMAT = {".mp4": "mov", ".mov": "mov", ".mkv": "matroska", ".webm": "matroska"}
_FRAME_RATES = (24, 48, 72)
_WORKERS = threading.BoundedSemaphore(2)


def rational(value):
    return {"num": value.numerator, "den": value.denominator}


def _run(executable, args):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with _WORKERS:
        result = subprocess.run([str(executable), *map(str, args)], stdin=subprocess.DEVNULL,
                                capture_output=True, creationflags=flags, timeout=900)
    if result.returncode or result.stderr:
        message = result.stderr.decode("utf-8", "replace").strip()[-2400:]
        raise ValueError(f"实拍转换检查未完成（退出 {result.returncode}）：{message}")
    return result.stdout


def _tools():
    ffmpeg = Path(resolve_ffmpeg())
    adjacent = ffmpeg.with_name("ffprobe" + ffmpeg.suffix)
    ffprobe = adjacent if adjacent.is_file() else shutil.which("ffprobe")
    if not ffprobe:
        raise ValueError("实拍转换需要 FFmpeg 与 FFprobe（包括逐帧映射支持）。")
    return ffmpeg, ffprobe


def _input(path):
    path = Path(path).resolve(strict=True)
    if path.suffix.lower() not in _FORMAT or not path.is_file():
        raise ValueError("只接受已经上传的 MP4、MOV、MKV 或 WebM 视频。")
    # No playlists or network media inputs; file paths are bound by the caller.
    return ["-protocol_whitelist", "file", "-f", _FORMAT[path.suffix.lower()], "-i", path]


def _probe(ffprobe, args, path):
    return json.loads(_run(ffprobe, ["-v", "error", "-threads", "1", *args, "-of", "json", *_input(path)]))


def _depth(stream):
    pixel_format = stream.get("pix_fmt", "")
    if (not re.fullmatch(r"(?:yuvj?(?:420|422|444)p(?:(?:9|10|12|14|16)(?:le|be))?|nv12|p010le)", pixel_format)
            or pixel_format.startswith("yuva")):
        raise ValueError(f"当前转换不能无说明地改变像素格式 {pixel_format!r}，请先另存标准视频。")
    defined = stream.get("bits_per_raw_sample")
    if defined not in (None, "N/A", "0"):
        depth = int(defined)
    else:
        parsed = re.search(r"(9|10|12|14|16)(?:le|be)$", pixel_format)
        depth = 10 if pixel_format == "p010le" else int(parsed[1]) if parsed else 8
    if depth not in (8, 10):
        raise ValueError(f"当前 H.264 路径不能无损保留 {depth} 位精度；不静默降位。")
    return depth


def _display(video):
    matrices = [s for s in video.get("side_data_list", []) if s.get("side_data_type") == "Display Matrix"]
    if len(matrices) > 1 or any("DOVI" in s.get("side_data_type", "") for s in video.get("side_data_list", [])):
        raise ValueError("显示矩阵或动态 HDR 配置无法保持；请先另存明确标准的版本。")
    matrix = matrices[0].get("displaymatrix") if matrices else None
    angle = matrices[0].get("rotation", 0) if matrices else video.get("tags", {}).get("rotate", 0)
    angle = Fraction(str(angle)) % 360
    if angle not in (0, 90, 180, 270):
        raise ValueError("当前只支持 0/90/180/270° 的实拍显示方向。")
    if matrix is not None:
        values = [int(v) for line in matrix.splitlines() if ":" in line
                  for v in line.split(":", 1)[1].split()]
        unit = 1 << 16
        # A reflection or scale/shear must not be mistaken for pure rotation.
        if (len(values) != 9 or sorted(map(abs, [values[0], values[1], values[3], values[4]])) != [0, 0, unit, unit]
                or values[0]*values[4]-values[1]*values[3] != unit*unit
                or any(values[i] for i in (2, 5, 6, 7)) or values[8] != 1 << 30):
            raise ValueError("检测到出平面变换、翻转、剪切或缩放显示矩阵；不当作普通旋转处理。")
    return int(angle), matrix


def _source(path, video_index=None):
    _, ffprobe = _tools()
    streams = _probe(ffprobe, ["-show_streams"], path)["streams"]
    usable = [s for s in streams if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic", 0)]
    if not usable:
        raise ValueError("原片没有可用的主画轨（封面不能作为主画面）。")
    if video_index is not None and type(video_index) is not int:
        raise ValueError("画轨索引必须是整数。")
    video = usable[0] if video_index is None else next(
        (s for s in usable if s["index"] == video_index), None)
    if video is None:
        raise ValueError("画轨不在当前原片中或是封面。")
    rotation, matrix = _display(video)
    sar_raw = video.get("sample_aspect_ratio")
    sar = Fraction(1) if sar_raw in (None, "N/A", "0:1") else Fraction(sar_raw.replace(":", "/"))
    if sar <= 0:
        raise ValueError("原片像素比例无效。")
    vw, vh = video["width"], video["height"]
    base = Fraction(video["time_base"])
    data = _probe(ffprobe, ["-select_streams", str(video["index"]), "-show_frames", "-show_entries",
                           "frame=best_effort_timestamp,duration,width,height"], path)["frames"]
    pts = []
    for row in data:
        if row.get("best_effort_timestamp") is None or (row.get("width"), row.get("height")) != (vw, vh):
            raise ValueError("源帧缺少实际 PTS，或视频中途改变画幅。")
        value = Fraction(int(row["best_effort_timestamp"])) * base
        if pts and value <= pts[-1]:
            raise ValueError("源帧 PTS 倒退或重复，不能猜测顺序。")
        pts.append(value)
    if not pts:
        raise ValueError("原片无可解码的视频帧。")
    avg = Fraction(video.get("avg_frame_rate", "0/1")) if video.get("avg_frame_rate") != "0/0" else Fraction(0)
    # Source duration beyond the final decoded frame is known only when the
    # last packet or stream reports a positive duration, not a display FPS guess.
    last_span = int(data[-1].get("duration") or 0) * base
    if last_span <= 0:
        limit = video.get("duration_ts")
        if limit not in (None, "N/A") and video.get("start_pts") is not None:
            last_span = (int(video["start_pts"]) + int(limit)) * base - pts[-1]
    if last_span <= 0:
        raise ValueError("无法测得源末帧的实际播放时长，未进行转换。")
    tracks = []
    for row in streams:
        if row["codec_type"] == "audio":
            duration = row.get("duration_ts")
            logical = None
            if duration not in (None, "N/A") and row.get("time_base") and row.get("sample_rate"):
                samples = int(duration) * Fraction(row["time_base"]) * int(row["sample_rate"])
                if samples >= 0 and samples.denominator == 1:
                    logical = int(samples)
            tracks.append({"presentation_samples": logical, "index": row["index"], "codec": row.get("codec_name"), "channels": row.get("channels"),
                           "layout": row.get("channel_layout"), "sample_rate": int(row.get("sample_rate") or 0),
                           "language": row.get("tags", {}).get("language"), "title": row.get("tags", {}).get("title"),
                           "reported_first_pts": row.get("start_pts"), "time_base": row.get("time_base")})
    colour = {key: video[key] for key in ("color_range", "color_space", "color_transfer", "color_primaries")
              if video.get(key) not in (None, "unknown", "reserved")}
    detail = {"video_stream": video["index"], "first_time": rational(pts[0]),
              "last_time": rational(pts[-1]), "end_time": rational(pts[-1] + last_span),
              "nominal_average_rate": rational(avg), "time_base": rational(base), "frames": len(pts),
              "frame_pts_sha256": sha([rational(x) for x in pts]),
              "variable_rate": not avg or any(abs(t - pts[0] - i/avg) > base/2 for i,t in enumerate(pts)),
              "width": vw, "height": vh, "sar": rational(sar), "rotation_degrees": rotation,
              "display_matrix": matrix, "pixel_format": video.get("pix_fmt"),
              "bit_depth": _depth(video), "colour": colour, "audio_tracks": tracks}
    # Preserve the old preview identity for ordinary single-stream assets.
    if len(usable) > 1:
        detail["video_tracks"] = [
            {"index": s["index"], "width": s.get("width"), "height": s.get("height"),
             "codec": s.get("codec_name"), "title": s.get("tags", {}).get("title")}
            for s in usable]
    return detail, pts, streams


def _preview_data(meta, source_sha):
    return {**meta, "source_sha256": source_sha, "cfr_targets": list(_FRAME_RATES)}


def _audio_matches(source, streams, track, frames, fps):
    # A zero start alone can hide an early cut or an audio tail past the
    # picture. Use the stream's presentation duration, not decoded AAC padding.
    if track is None:
        return True
    row = next(s for s in streams if s["index"] == track["index"])
    duration = row.get("duration_ts")
    if track["reported_first_pts"] != 0 or duration in (None, "N/A") or not track["time_base"]:
        return False
    samples = int(duration) * Fraction(track["time_base"]) * track["sample_rate"]
    excess = samples - round(Fraction(frames * track["sample_rate"], fps))
    if not excess:
        return True
    # Legacy PyAV MP4s can include a single untrimmed AAC priming packet
    # starting at PTS 0. Do not apply this exception to a mux that has
    # already removed priming via negative PTS or an explicit skip.
    if track["codec"] != "aac" or excess != 1024:
        return False
    _, ffprobe = _tools()
    packets = _probe(ffprobe, ["-select_streams", str(track["index"]), "-show_packets",
                               "-read_intervals", "%+#1"], source).get("packets", [])
    return (len(packets) == 1 and packets[0].get("pts") == 0
            and packets[0].get("duration") == 1024 and track["time_base"] == f"1/{track['sample_rate']}"
            and not any(s.get("skip_samples") for s in packets[0].get("side_data_list", [])))


def preview(path, expected_sha, video_index=None):
    if file_sha(path) != expected_sha:
        raise ValueError("原片身份已改变，请重新预览。")
    meta, _, _ = _source(path) if video_index is None else _source(path, video_index)
    if file_sha(path) != expected_sha:
        raise ValueError("原片在预览期间改变，没有保存转换件。")
    data = _preview_data(meta, expected_sha)
    data["preview_sha256"] = sha(data)
    return data


def options(value):
    if (not isinstance(value, dict) or set(value) - {"video_index", "mix_stereo", "input_layout"}
            != {"source_sha256", "preview_sha256", "fps", "rotation", "audio_index"}):
        raise ValueError("请先预览，再明确帧率、旋转与音轨。")
    if any(not isinstance(value[k], str) or not re.fullmatch("[0-9a-f]{64}", value[k])
           for k in ("source_sha256", "preview_sha256")):
        raise ValueError("转换需要保留预览和原片的完整 SHA。")
    if (type(value["fps"]) is not int or value["fps"] not in _FRAME_RATES or
            value["rotation"] not in ("apply", "ignore") or
            (value["audio_index"] is not None and
             (type(value["audio_index"]) is not int or value["audio_index"] < 0))):
        raise ValueError("转换只使用明确选择的帧率、显示方向和音轨（或静音）。")
    if "video_index" in value and (type(value["video_index"]) is not int or value["video_index"] < 0):
        raise ValueError("请选择有效画轨。")
    if type(value.get("mix_stereo", False)) is not bool:
        raise ValueError("请明确是否下混为立体声。")
    if "input_layout" in value and (not value.get("mix_stereo") or not isinstance(value["input_layout"], str)
                                    or value["input_layout"] not in _LAYOUTS):
        raise ValueError("请核对声道布局。")
    return dict(value)


_LAYOUTS = {"3.0": 3, "4.0": 4, "quad": 4, "5.0": 5, "5.0(side)": 5,
            "5.1": 6, "5.1(side)": 6, "7.0": 7, "7.1": 8}


def _fold(track, selection):
    if not selection.get("mix_stereo"):
        return ""
    if not track or track.get("channels", 0) not in _LAYOUTS.values():
        raise ValueError("请选择多声道音轨后再下混。")
    layout = track.get("layout")
    declared = selection.get("input_layout")
    if declared and layout not in (None, "", "unknown", declared):
        raise ValueError("手选布局与源音轨标签不一致。")
    layout = declared or layout
    if _LAYOUTS.get(layout) != track["channels"]:
        raise ValueError("声道布局未知；请按原片标注指定布局，不会猜测中置位置。")
    # Set the layout before conversion, while the channel ordering is known.
    # swresample normalizes the matrix including centre and surround channels.
    # aformat alone can implicitly rematrix unlabelled input before the user
    # supplied its layout. Bind each source channel by index instead.
    indices = "|".join(map(str, range(track["channels"])))
    return (f"channelmap=map={indices}:channel_layout={layout},"
            "aresample=out_chlayout=stereo:rematrix_maxval=1,")


def _exact(pair):
    return Fraction(pair["num"], pair["den"])


def _map(path, pts, fps):
    actual = set(pts)
    used = set()
    rows = []
    for i, line in enumerate(path.read_text(encoding="ascii").splitlines()):
        _, from_pts, from_base, to_pts, to_base = line.split()
        source_t = int(from_pts) * Fraction(from_base)
        destination_t = int(to_pts) * Fraction(to_base)
        if (source_t not in actual or destination_t != Fraction(i, fps)
                or rows and source_t < _exact(rows[-1]["source_time"])):
            raise ValueError("FFmpeg未报告可核对的逐帧输入/输出PTS；未登记。")
        used.add(source_t)
        rows.append({"output_frame": i, "output_time": rational(destination_t), "source_time": rational(source_t)})
    if not rows:
        raise ValueError("转换没有生成有效帧映射。")
    return rows, used


def _pixels(w, h, sar, orientation):
    """Square pixels, preserving visible orientation/aspect to the nearest even pixel."""
    w = max(2, round(w * sar / 2) * 2)
    h = max(2, round(Fraction(h, 2)) * 2)
    return (h, w) if orientation in (90, 270) else (w, h)


def convert(source, target, mapping, selected):
    """Write only caller-owned scratch outputs; final registration is separate."""
    selected = options(selected)
    expected = selected["source_sha256"]
    if file_sha(source) != expected:
        raise ValueError("源素材已改变，请重新预览。")
    meta, pts, streams = (_source(source, selected["video_index"])
                          if "video_index" in selected else _source(source))
    if "video_tracks" in meta and "video_index" not in selected:
        raise ValueError("原片含多条画轨，请先明确选择主画轨。")
    prior = _preview_data(meta, expected)
    if sha(prior) != selected["preview_sha256"]:
        raise ValueError("当前轨道/时钟与预览身份不一致。")
    track = next((r for r in meta["audio_tracks"] if r["index"] == selected["audio_index"]), None)
    if selected["audio_index"] is not None and (track is None or track["sample_rate"] <= 0):
        raise ValueError("明确选择的音轨不在原片中。")
    fold = _fold(track, selected)
    fps, begin = selected["fps"], pts[0]
    orientation = meta["rotation_degrees"] if selected["rotation"] == "apply" else 0
    sar = _exact(meta["sar"])
    width, height = _pixels(meta["width"], meta["height"], sar, orientation)
    # A strict lossless byte path for already matching ordinary CFR files.
    plain = (not fold and not meta["variable_rate"] and _exact(meta["nominal_average_rate"]) == fps
             and begin == 0 and sar == 1 and not meta["rotation_degrees"] and
             meta["display_matrix"] is None and (width, height) == (meta["width"], meta["height"])
             and len(meta["audio_tracks"]) == (1 if track else 0)
             and sum(s["codec_type"] == "video" for s in streams) == 1  # no attached cover
             and _audio_matches(source, streams, track, len(pts), fps)
             and Path(source).suffix.lower() == ".mp4")
    ffmpeg, ffprobe = _tools()
    colour = meta["colour"]
    pix_fmt = ("yuv444p" if "444" in meta["pixel_format"] else "yuv422p" if "422" in meta["pixel_format"] else "yuv420p")
    pix_fmt += "10le" if meta["bit_depth"] == 10 else ""
    audio_expected = None
    if plain:
        shutil.copyfile(source, target)
        rows = [{"output_frame": i, "output_time": rational(t), "source_time": rational(t)} for i,t in enumerate(pts)]
        used = set(pts)
    else:
        with tempfile.TemporaryDirectory(prefix="normalize-", dir=Path(target).parent) as scratch:
            scratch = Path(scratch)
            video, stats = scratch/"picture.mp4", scratch/"frame-map.tsv"
            filters = ["setpts=PTS-STARTPTS"]
            filters += {0:[],90:["transpose=cclock"],180:["hflip","vflip"],270:["transpose=clock"]}[orientation]
            filters += [f"scale={width}:{height}:flags=lanczos", "setsar=1",
                        f"fps=fps={fps}:start_time=0:round=near"]
            tag = {"color_range": "-color_range", "color_space": "-colorspace",
                   "color_transfer": "-color_trc", "color_primaries": "-color_primaries"}
            _run(ffmpeg, ["-v", "error", "-nostdin", "-n", "-copyts",
                           "-threads", "1", "-noautorotate", f"-display_rotation:{meta['video_stream']}", "0", *_input(source),
                           "-map", f"0:{meta['video_stream']}", "-an", "-map_metadata", "-1",
                           "-vf", ",".join(filters), "-fps_mode", "passthrough", "-c:v", "libx264",
                           "-crf", "16", "-bf", "0", "-pix_fmt", pix_fmt, "-threads:v", "2",
                           *(v for k, val in colour.items() for v in (tag[k], val)),
                           "-stats_mux_pre:v", stats, "-stats_mux_pre_fmt:v", "{ni} {ptsi} {tbi} {pts} {tb}",
                           "-movflags", "+faststart+write_colr", "-f", "mp4", video])
            rows, used = _map(stats, pts, fps)
            if track is None:
                shutil.copyfile(video, target)
            else:
                rate = track["sample_rate"]
                audio_expected = round(Fraction(len(rows)*rate, fps))
                # Public policy: align selected audio to the first displayed
                # video PTS, pad only absent samples and truncate at the
                # normalized picture endpoint, then account for AAC padding.
                audio_filter = (f"{fold}asetpts=PTS-({begin.numerator}/{begin.denominator})/TB,"
                                f"aresample={rate}:async=1:first_pts=0,"
                                f"apad=whole_len={audio_expected},atrim=end_sample={audio_expected}")
                _run(ffmpeg, ["-v", "error", "-nostdin", "-n", "-copyts",
                               "-protocol_whitelist", "file", "-f", "mov", "-i", video, *_input(source),
                               "-map", "0:v:0", "-map", f"1:{track['index']}", "-c:v", "copy",
                               "-af", audio_filter, "-c:a", "aac", "-b:a", "320k",
                               "-movie_timescale", str(lcm(rate, fps)),
                               "-movflags", "+faststart", "-f", "mp4", target])
    evidence = run_media("external", Path(target).resolve())
    read = evidence["decoded_clock"]
    actual = _probe(ffprobe, ["-show_streams"], Path(target))["streams"]
    vout = next(row for row in actual if row["codec_type"] == "video")
    if (_exact(read["video"]["fps"]) != fps or _exact(read["video"]["first_time"]) != 0
            or read["video"]["frames"] != len(rows)
            or (evidence["media"]["width"], evidence["media"]["height"]) != (width,height)
            or (read["audio"] is not None) != (track is not None)
            or _depth(vout) != meta["bit_depth"] or any(vout.get(k) != v for k,v in colour.items())):
        raise ValueError("成片实际帧率、起点、画幅、精度、颜色或音轨与已选设置不符。")
    padding = None
    if track:
        audio = read["audio"]
        if _exact(audio["first_time"]) != 0 or audio["channels"] != (2 if fold else track["channels"]) or audio["sample_rate"] != track["sample_rate"]:
            raise ValueError("转换后的音频起点、采样率或声道不符；未登记。")
        if plain:
            # This is the MP4 presentation clock. A copied legacy file may still
            # contain an untrimmed priming packet; don't attribute it to tail pad.
            audio_expected = track["presentation_samples"]
            if (audio_expected == round(Fraction(len(rows)*track["sample_rate"],fps))
                    and track["codec"] == "aac" and 0 <= audio["samples"] - audio_expected < 1024):
                padding = audio["samples"] - audio_expected
        elif audio_expected is not None:
            padding = audio["samples"] - audio_expected
            aout = next(row for row in actual if row["codec_type"] == "audio")
            tick = Fraction(aout["time_base"])
            duration_pts = aout.get("duration_ts")
            if (not 0 <= padding < 1024 or duration_pts is None
                    or abs(int(duration_pts)*tick - Fraction(audio_expected, track["sample_rate"])) > tick):
                raise ValueError("AAC 样本/封装时轴超出可说明的编码尾端 padding；未登记。")
    if file_sha(source) != expected:
        raise ValueError("源素材在转换期间已改变，结果未登记。")
    with Path(mapping).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"schema": SCHEMA + ".frame_map", "source_sha256": expected,
                                 "source_frame_pts_sha256": meta["frame_pts_sha256"]}) + "\n")
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")
    receipt = {"schema": SCHEMA, "source": meta, "settings": selected, "source_sha256": expected,
               "converted_sha256": file_sha(target), "map_sha256": file_sha(mapping),
               "source_frames_used": len(used), "duplicated_frames": len(rows)-len(used),
               "dropped_source_frames": len(pts)-len(used), "byte_copy": plain,
               "output_depth": _depth(vout), "output_colour": colour,
               "audio_policy": "unchanged" if plain else "aligned_to_picture_aac" if track else "explicit_silence",
               "audio_logical_samples": audio_expected, "audio_decoder_padding": padding}
    if fold:
        receipt["audio_policy"] = "stereo_downmix_aligned_to_picture_aac"
        receipt["input_layout"] = selected.get("input_layout") or track["layout"]
    return receipt, evidence
