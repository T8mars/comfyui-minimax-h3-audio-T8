"""Lossless picture-stream delivery, separate from H3 latent and A/V sampling."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

import numpy as np


def _hash(path):
    with Path(path).open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def _run(argv):
    result=subprocess.run([str(p) for p in argv],capture_output=True)
    if result.returncode:
        detail=result.stderr.decode("utf-8",errors="replace").strip()
        raise RuntimeError(f"{Path(argv[0]).name} exited {result.returncode}: {detail}")
    return result.stdout


def _probe(ffprobe, file, stream, packets=False):
    args=[ffprobe,"-v","error","-select_streams",stream,"-show_streams","-of","json"]
    if packets:
        args+=["-show_packets","-show_data_hash","sha256"]
    result=json.loads(_run([*args,file]))
    streams=result.get("streams",[])
    if len(streams)!=1:
        raise ValueError(f"The {stream} track could not be identified in {file.name}")
    return streams[0],result.get("packets",[])


def _picture(meta, packets):
    clock=Fraction(meta["time_base"])
    desc=tuple(meta.get(k) for k in ("codec_name","profile","level","width","height","pix_fmt",
       "sample_aspect_ratio","color_range","color_space","color_transfer","color_primaries","extradata_hash","side_data_list"))
    rows=[]
    for packet in packets:
        try:
            stamp=tuple(int(packet[k])*clock for k in ("pts","dts","duration"))
            size=int(packet["size"]); check=packet["data_hash"]
            if stamp[2]<=0 or not check.startswith("SHA256:"): raise ValueError(stamp)
        except (KeyError,ValueError) as exc:
            raise ValueError("Picture stream contains missing or invalid packet timestamps, duration or digest") from exc
        rows.append((*stamp,size,packet["flags"],check))
    if not rows:
        raise ValueError("The original contains no verifiable video packets")
    start=min(row[0] for row in rows)
    stop=max(row[0]+row[2] for row in rows)
    if stop<=start:
        raise ValueError("The original picture interval is empty")
    return {"meta":desc,"rows":rows,"start":start,"end":stop}


def _rows_hash(rows):
    return hashlib.sha256(json.dumps(rows,default=str,separators=(",",":")).encode()).hexdigest()


def _audio_samples(waveform, sample_rate, count):
    # The Comfy model owns the tensor; never alter it while fitting estimates.
    if hasattr(waveform,"detach"):
        waveform=waveform.detach().cpu().float().numpy()
    pcm=np.asarray(waveform)
    if pcm.ndim!=3 or pcm.shape[0]!=1 or pcm.shape[1] not in (1,2):
        raise ValueError("Expected one PCM batch with one or two channels [1,C,S]")
    if pcm.shape[2]<count:
        raise ValueError(f"Replacement audio has {pcm.shape[2]} samples; locked picture requires {count} at {sample_rate} Hz")
    if not np.isfinite(pcm).all():
        raise ValueError("Replacement audio contains NaN or infinite PCM values")
    cut=np.ascontiguousarray(pcm[0,:,:count].T,dtype="<f4")
    return cut,pcm.shape[2]


def mux_locked_picture(source, waveform, sample_rate, output, bitrate_kbps=96):
    """Save a new MP4 after proving every original h264/compatible picture packet and PTS survived."""
    ffmpeg=shutil.which("ffmpeg")
    ffprobe=shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("Locked-picture output needs FFmpeg and FFprobe on PATH")
    source=Path(source).resolve(strict=True)
    output=Path(output).absolute()
    if not source.is_file() or output.suffix.lower()!=".mp4":
        raise ValueError("Locked-picture output needs a source file and a destination ending in .mp4")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if type(sample_rate) is not int or sample_rate<=0 or type(bitrate_kbps) is not int or bitrate_kbps<=0:
        raise ValueError("Sample rate and AAC bitrate must be positive integers")
    src_hash=_hash(source)
    vm, vp=_probe(ffprobe,source,"v:0",True)
    identity=_picture(vm,vp)
    length=identity["end"]-identity["start"]
    ticks=round(length*sample_rate)
    if ticks<1:
        raise ValueError("The picture is shorter than one replacement-audio sample")
    pcm,provided=_audio_samples(waveform,sample_rate,ticks)
    channels=pcm.shape[1]
    vts=Fraction(vm["time_base"]).denominator
    timeline=math.lcm(sample_rate,vts)
    # ISO BMFF muxer options use a signed integer time-scale. Fallback to the
    # audio clock and prove picture packet timing independently via its track.
    if timeline > (2**31-1):timeline=sample_rate
    audio_start=round(identity["start"]*sample_rate)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".t8-picture-lock-",dir=output.parent) as folder:
        folder=Path(folder)
        src_pcm, staged=folder/"audio.f32",folder/"verified.mp4"
        with src_pcm.open("wb") as fh:
            fh.write(memoryview(pcm).cast("B"))
        command=[ffmpeg,"-hide_banner","-v","error","-nostdin","-copyts","-i",source,
          "-f","f32le","-ar",sample_rate,"-ac",channels,"-i",src_pcm,
          "-map","0:v:0","-map","1:a:0","-map_metadata","0","-c:v","copy","-copytb","1",
          "-c:a","aac","-b:a",f"{bitrate_kbps}k","-avoid_negative_ts","disabled",
          "-video_track_timescale",vts,"-movie_timescale",timeline,"-movflags","+faststart"]
        if audio_start:
            command.extend(["-af",f"asetpts=PTS{audio_start:+d}"])
        _run([*command,staged])
        aout,_=_probe(ffprobe,staged,"a:0")
        got,_packets=_probe(ffprobe,staged,"v:0",True)
        if _picture(got,_packets)!=identity:
            raise ValueError("Output was not published: a video packet, codec descriptor or presentation timestamp changed")
        ar=Fraction(aout["time_base"])
        if (int(aout["sample_rate"])!=sample_rate or int(aout["channels"])!=channels
            or int(aout["duration_ts"])*ar!=Fraction(ticks,sample_rate)
            or int(aout["start_pts"])*ar!=Fraction(audio_start,sample_rate)):
            raise ValueError("Output was not published: encoded audio format or time range does not match delivery clock")
        if _hash(source)!=src_hash:
            raise RuntimeError("Source picture changed while replacing its audio; no result was published")
        report={
            "picture_packet_copy_verified":True,"picture_packets":len(identity["rows"]),
            "picture_packets_pts_hash":_rows_hash(identity["rows"]),"width":int(vm["width"]),"height":int(vm["height"]),
            "picture_first_pts":str(identity["start"]),"picture_last_end":str(identity["end"]),
            "source_sha256":src_hash,"output_sha256":_hash(staged),"video_codec":str(vm["codec_name"]),
            "output_audio_supplied_by_replacement_only":True,"audio_sample_rate":sample_rate,"audio_channels":channels,
            "audio_supplied_samples":provided,"audio_written_samples":ticks,"audio_trimmed_tail_samples":provided-ticks,
            "source_file_unchanged":True,"audio_mode":"AAC encoded, picture not re-encoded",
            "duration_note":"Timestamp uses exact original picture interval rounded to nearest PCM sample. AAC decode may include codec padding."}
        # The output path is independent from the source and owns no previous
        # data. Link is exclusive even if another node chose the same name.
        os.link(staged,output)
    return report
