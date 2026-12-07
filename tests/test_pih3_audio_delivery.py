"""Regression checks for exact audio-first and packet-locked picture delivery."""
import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from comfy.nested_tensor import NestedTensor
from h3_audio_t8_pkg.core import empty_av_latent, nested_av_parts
from h3_audio_t8_pkg.nodes_pih3_locked_picture import MiniMaxH3PiH3FreezeAudioFinalizeEXPT8
from h3_audio_t8_pkg.pih3_locked_picture import mux_locked_picture
from h3_audio_t8_pkg.source_av import prepare_source_av_latent


def test_frozen_audio_restoration_keeps_raw_sample_and_video():
    small,_=empty_av_latent(128,64,124)
    target,_=empty_av_latent(64,32,124)
    sv,sa=nested_av_parts(small)
    tv,ta=nested_av_parts(target)
    clean=torch.linspace(-.6,.6,sa.numel()).reshape(sa.shape)
    source={"samples":NestedTensor((sv,clean))}
    locked,*_=prepare_source_av_latent(target,source,"regenerate",1.,"lock",1.,"strict","strict")
    final_v=torch.ones_like(tv)
    rounded=clean+1e-7
    sampled={"samples":NestedTensor((final_v,rounded)),"noise_mask":locked["noise_mask"],"custom_tag":"retained"}
    fixed,original,report=MiniMaxH3PiH3FreezeAudioFinalizeEXPT8.execute(source,locked,sampled).result
    v,a=nested_av_parts(fixed)
    assert v is final_v and torch.equal(a,clean)
    assert original is sampled and nested_av_parts(sampled)[1] is rounded
    assert "noise_mask" not in fixed and "noise_mask" in sampled and fixed["custom_tag"]=="retained"
    assert not json.loads(report)["raw_sampler_audio_was_bit_exact"]
    with pytest.raises(ValueError,match="beyond"):
        bad={"samples":NestedTensor((final_v,clean+1e-2))}
        MiniMaxH3PiH3FreezeAudioFinalizeEXPT8.execute(source,locked,bad)


def test_no_short_mismatched_or_nonfinite_audio_can_publish(tmp_path):
    d=tmp_path/"input.mp4"
    d.write_bytes(b"not media")
    existing=tmp_path/"existing.mp4"
    existing.write_bytes(b"previous valid output custody")
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        with pytest.raises(FileExistsError):
            mux_locked_picture(d,np.zeros((1,2,1)),32000,existing)
    else:
        with pytest.raises(RuntimeError,match="FFmpeg"):
            mux_locked_picture(d,np.zeros((1,2,1)),32000,tmp_path/"never.mp4")
    assert existing.read_bytes()==b"previous valid output custody"


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),reason="Requires native delivery tools")
def test_real_mp4_original_bytes_untouched_and_pts_verified(tmp_path):
    src=tmp_path/"original.mp4"
    cmd=[shutil.which("ffmpeg"),"-v","error","-nostdin","-f","lavfi",
         "-i","testsrc2=size=896x512:rate=24","-frames:v","5","-c:v","libx264",
         "-video_track_timescale","12288",str(src)]
    subprocess.run(cmd,capture_output=True,check=True)
    source=src.read_bytes()
    waveform=np.sin(np.arange(7000)*.01).astype(np.float32)[None,None,:]
    dest=tmp_path/"locked.mp4"
    r=mux_locked_picture(src,waveform,32000,dest)
    assert r["picture_packet_copy_verified"] and r["picture_packets"]==5
    assert r["picture_first_pts"]=="0" and r["picture_last_end"]=="5/24"
    assert r["audio_written_samples"]==6667 and r["audio_channels"]==1
    assert dest.exists() and src.read_bytes()==source
    short=tmp_path/"short.mp4"
    with pytest.raises(ValueError,match="requires"):
        mux_locked_picture(src,waveform[:,:,:10],32000,short)
    assert not short.exists()
    bad=waveform.copy()
    bad[0,0,1]=np.nan
    with pytest.raises(ValueError,match="NaN"):
        mux_locked_picture(src,bad,32000,short)
    assert not short.exists()
