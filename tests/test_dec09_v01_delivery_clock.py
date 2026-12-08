"""V01: real three-segment native delivery; absolute markers expose hidden priming."""
from fractions import Fraction
import json
import os
from pathlib import Path

import av
import numpy as np
import pytest
import torch

from h3_audio_t8_pkg import long_video_delivery as delivery
from h3_audio_t8_pkg.core import empty_av_latent
from h3_audio_t8_pkg.h3_av_delivery import save_h3_av_safe
from h3_audio_t8_pkg.director_media import run_media

RATE=48000
SAMPLES_PER_FRAME=2000
LENS=(11,13,11)
MARKS=(320,3700)


def segment(n, index):
    color=.16+index*.25
    images=torch.full((n,64,64,3),color)
    images[0]=.94
    images[2]=.04
    pcm=torch.zeros(1,2,n*SAMPLES_PER_FRAME)
    # Intentional channel/sign contrast also detects downmix. The first
    # transient falls well inside 1024 samples and must not be cropped.
    m=np.arange(127)-63
    pulse=torch.from_numpy((.8*np.exp(-((m/22)**2))*np.cos(m*.32)).astype('float32'))
    for track,mark in enumerate(MARKS):
        pcm[0,track,mark-63:mark+64]=pulse * (1 if index%2==0 else -1)
    return images,pcm


def verify(path, *, samples, frames, tolerance=3, strict_movie=True):
    evidence=run_media("external",Path(path).resolve())
    video,sound=evidence["decoded_clock"]["video"],evidence["decoded_clock"]["audio"]
    assert video["first_time"]==sound["first_time"]=={"num":0,"den":1}
    assert video["frames"]==frames and video["end_time"]=={"num":Fraction(frames,24).numerator,"den":Fraction(frames,24).denominator}
    assert sound["sample_rate"]==RATE and sound["channels"]==2
    assert -2<=sound["samples"]-samples<1024+1024 # some legacy paths append an explicit codec guard
    with av.open(str(path)) as c:
        picture=[f.to_ndarray(format='rgb24') for f in c.decode(video=0)]
    with av.open(str(path)) as c:
        a=c.streams.audio[0]
        if strict_movie:
            assert abs(Fraction(a.duration)*Fraction(a.time_base)-Fraction(samples,RATE))<=Fraction(1,RATE)
        pcm=np.concatenate([f.to_ndarray() for f in c.decode(audio=0)],axis=1)
    pos=0
    for i,n in enumerate(LENS):
        assert picture[pos].mean()>220 and picture[pos+2].mean()<40
        for ch,m in enumerate(MARKS):
            peak=pos*SAMPLES_PER_FRAME+m
            area=pcm[ch, max(0,peak-36):peak+37]
            assert abs(int(np.argmax(abs(area)))-36)<=tolerance
            assert abs(area).max()>.28
            cross=pcm[1-ch,max(0,peak-36):peak+37]
            assert abs(cross).max()<.16
        pos+=n


def test_standard_safe_h264_aac_exact_end_and_no_missing_head(tmp_path):
    parts=[segment(n,i) for i,n in enumerate(LENS)]
    src=torch.cat([x[0] for x in parts]); pcm=torch.cat([x[1] for x in parts],dim=-1)
    out=tmp_path/"standard.mp4"
    proof=save_h3_av_safe(src,{"sample_rate":RATE,"waveform":pcm},out)
    assert proof["delivery_verification"]["logical_audio_samples"]==pcm.shape[-1]
    verify(out,samples=pcm.shape[-1],frames=len(src))


@pytest.mark.skipif(os.name!="nt",reason="legacy isolated exporter uses Windows Job Object")
def test_legacy_isolated_native_mux_exact_end_and_stereo_markers(tmp_path):
    from h3_audio_t8_pkg.modular_sampling.video_ffmpeg import save_isolated
    from comfy_api.latest import InputImpl,Types
    parts=[segment(n,i) for i,n in enumerate(LENS)]
    src=torch.cat([x[0] for x in parts]); pcm=torch.cat([x[1] for x in parts],dim=-1)
    parts=Types.VideoComponents(images=src,frame_rate=Fraction(24),audio={"waveform":pcm,"sample_rate":RATE})
    out,proof=save_isolated(InputImpl.VideoFromComponents(parts),tmp_path,"v01")
    assert proof["strict_decode_verified"] and proof["isolation"]["active_after_cleanup"]==0
    verify(out,samples=pcm.shape[-1],frames=len(src))


def test_two_native_append_boundaries_no_drift(tmp_path,monkeypatch):
    monkeypatch.setattr(delivery.folder_paths,"get_output_directory",lambda:str(tmp_path))
    chain="phase-a-v01-clock"
    parent,revision,pos="",0,0
    baseline=[]
    for i,n in enumerate(LENS):
        frames,pcm=segment(n,i)
        latent,_=empty_av_latent(128,128,124)
        candidate,path,save=delivery.save_long_video_candidate(frames,{"sample_rate":RATE,"waveform":pcm},latent,
             chain,i,pos/24,i+1<len(LENS),parent,revision,f"v01-seg{i}","v01-test-model","frozen-4-step",
             f"native-segment-{i}",20261209+i,24,8,18)
        _,_,_,result=delivery.accept_long_video_candidate(candidate,True)
        accepted=json.loads(result)
        revision=accepted["manifest_revision"]
        parent=f"v01-seg{i}"
        pos+=n
        file=Path(path)
        baseline.append((file,delivery._sha256_file(file)))
    native,raw=delivery.compose_accepted_long_video(chain,"clock-test",True,"none",0.0,18)
    report=json.loads(raw)
    assert report["segment_count"]==3 and report["frame_count"]==sum(LENS) and report["audio_samples"]==sum(LENS)*2000
    assert all(delivery._sha256_file(file)==digest for file,digest in baseline)
    # The explicit guard is older than this test, an implementation safeguard
    # not evidence of real source audio. Check actual PTS and transient timing.
    verify(native,samples=sum(LENS)*2000,frames=sum(LENS),tolerance=12,strict_movie=False)
