"""V06: compare actual decoded pixels, timeline and format, not just MP4 tags."""
from fractions import Fraction
import hashlib
import json
import shutil
import subprocess

import numpy as np
import pytest
import torch

from h3_audio_t8_pkg.director_media import delivery_readback
from h3_audio_t8_pkg.h3_av_delivery import save_h3_av_safe
from h3_audio_t8_pkg import h3_av_delivery

requires_ffmpeg = pytest.mark.skipif(not shutil.which('ffmpeg'), reason='FFmpeg required')


def _cmd(*args):
    command = [str(x) for x in args]
    result = subprocess.run(command, check=True, capture_output=True)
    assert not result.stderr, result.stderr.decode('utf-8', errors='replace')
    return result.stdout


def _input():
    palette = torch.tensor([[1,0,0],[0,1,0],[0,0,1],[0.5,0.5,0.5],[0,0,0],[1,1,1]])
    # Even but not macroblock-aligned; portrait is not a rotated landscape.
    h,w = 70,54
    image = torch.ones(4,h,w,4)
    for i, value in enumerate(palette):
        row,col=divmod(i,3)
        image[:,row*h//2:(row+1)*h//2,col*w//3:(col+1)*w//3,:3]=value
    image[...,3] = .2
    image[-1,h//2:,:,:3] = torch.tensor([.8,.3,.12])
    t=torch.arange(5299)/32000
    audio={'sample_rate':32000, 'waveform':torch.stack((torch.sin(800*t), .5*torch.sin(1500*t))).unsqueeze(0)*.2}
    return image,audio


def _samples(path, h=70, w=54):
    raw = _cmd('ffmpeg','-nostdin','-v','error','-xerror','-i',path,'-map','0:v:0','-pix_fmt','yuv420p',
               '-threads:v',1,'-c:v','rawvideo','-f','rawvideo','-')
    first=np.frombuffer(raw,np.uint8)[:h*w].reshape(h,w)
    return [int(np.median(first[y-2:y+2,x-2:x+2])) for y in (h//6,5*h//6) for x in (w//6,w//2,5*w//6)]


def _mailbox(path):
    return _cmd('ffmpeg','-nostdin','-v','error','-xerror','-i',path,'-map','0:a:0','-f','f32le','-')


def _digest(value):
    return hashlib.sha256(value).hexdigest()


@requires_ffmpeg
def test_legacy_export_reports_actual_square_portrait_clock_rgba_loss_and_pcm(tmp_path):
    images,audio=_input()
    p=tmp_path/'default.mp4'
    receipt=save_h3_av_safe(images,audio,p,preserve_audio_length=True)
    encoder=receipt['source_to_encoder']
    av=receipt['delivery_verification']
    v=av['actual_format']['video']
    a=av['actual_format']['audio']
    assert receipt['output_mode']=='legacy'
    assert encoder['source_size']==[54,70] and encoder['alpha_discarded'] is True
    assert encoder['resized'] is encoder['cropped'] is encoder['hdr_conversion'] is False
    assert v['visible_size']==[54,70] and v['sample_aspect_ratio']==dict(num=1,den=1)
    assert not v['display_rotation_degrees'] and v['pixel_format']=='yuv420p' and v['bit_depth']==8
    assert v['last_time']==dict(num=1,den=8) and v['end_time']==dict(num=1,den=6)
    assert v['last_rgb24_sha256']!=v['first_rgb24_sha256']
    assert a['channels']==['FL','FR'] and a['sample_rate']==32000 and a['first_time']==dict(num=0,den=1)
    assert a['decoded_samples']==5299+av['aac_decode_padding_samples']
    assert a['decoded_pcm_sha256']==_digest(_mailbox(p))
    assert av['logical_audio_samples']==5299 and av['quality_reviewed'] is False
    assert Fraction(**{'numerator':a['decoded_end_time']['num'], 'denominator':a['decoded_end_time']['den']})==Fraction(a['decoded_samples'],32000)


@requires_ffmpeg
def test_bt709_luma_matches_analytic_colour_not_remuxed_tags(tmp_path):
    if not shutil.which('ffprobe'):
        pytest.skip('independent ffprobe required')
    images,audio=_input()
    paths=[tmp_path/(name+'.mp4') for name in ('legacy','actual','tags_only')]
    old=save_h3_av_safe(images,audio,paths[0],crf=12)
    new=save_h3_av_safe(images,audio,paths[1],crf=12,output_mode='bt709_sdr')
    tags='h264_metadata=video_full_range_flag=0:colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1'
    _cmd('ffmpeg','-nostdin','-v','error','-n','-i',paths[0],'-map','0','-c','copy','-bsf:v',tags,paths[2])
    dec=delivery_readback(paths[2])['video']
    assert dec['colour_codes']==new['delivery_verification']['actual_format']['video']['colour_codes']
    assert dec['colour_codes']==dict(matrix=1,primaries=1,transfer=1,range=1)
    legacy,actual,fake=map(_samples,paths)
    assert fake==legacy
    palette=np.array([[1,0,0],[0,1,0],[0,0,1],[128/255]*3,[0,0,0],[1,1,1]])
    linear=np.where(palette<=.04045,palette/12.92,((palette+.055)/1.055)**2.4)
    e=np.where(linear<.018,4.5*linear,1.099*linear**.45-.099)
    want=np.rint(16+219*(e@np.array([.2126,.7152,.0722])))
    assert np.max(np.abs(np.array(actual)-want))<=2
    assert np.max(np.abs(np.array(fake)-want))>=15
    assert old['source_rgb8_sha256']==new['source_rgb8_sha256']
    assert old['source_to_encoder']['encoder_rgb24_sha256']!=new['source_to_encoder']['encoder_rgb24_sha256']
    assert old['source_pcm_f32_sha256']==new['source_pcm_f32_sha256']
    assert _mailbox(paths[0])==_mailbox(paths[1])


@requires_ffmpeg
def test_replayed_input_factory_receipt_is_bound_to_successful_attempt(tmp_path, monkeypatch):
    images,audio=_input()
    original=h3_av_delivery.delivery._encode_rgb_frames_isolated
    def replay(path, chunks_factory, **kw):
        assert next(chunks_factory())
        original(path, chunks_factory, **kw)
    monkeypatch.setattr(h3_av_delivery.delivery,'_encode_rgb_frames_isolated',replay)
    report=save_h3_av_safe(images,audio,tmp_path/'after-replay.mp4')
    rgb8=(images[...,:3]*255).round().byte().contiguous().numpy().tobytes()
    assert report['source_rgb8_sha256']==_digest(rgb8)


@requires_ffmpeg
def test_rotated_remux_can_play_but_fails_native_delivery_gate(tmp_path):
    images,audio=_input()
    p=tmp_path/'media.mp4'
    rotated=tmp_path/'wrong-orientation.mp4'
    report=save_h3_av_safe(images,audio,p)
    _cmd('ffmpeg','-nostdin','-v','error','-n','-display_rotation','90','-i',p,'-map','0','-c','copy',rotated)
    assert delivery_readback(rotated)['video']['display_rotation_degrees'] in (90,-90,270,-270)
    with pytest.raises(ValueError,match='orientation'):
        h3_av_delivery._verify_delivery(rotated,count=4,width=54,height=70,fps=24,rate=32000,
                                        samples=report['delivery_verification']['logical_audio_samples'])


def test_unsupported_mode_fails_without_publishing(tmp_path):
    images,audio=_input()
    target=tmp_path/'not-produced.mp4'
    with pytest.raises(ValueError,match='unknown AV output_mode'):
        save_h3_av_safe(images,audio,target,output_mode='hdr')
    assert not target.exists()
