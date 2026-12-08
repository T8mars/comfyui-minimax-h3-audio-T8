"""D01 camera-derived cuts, real two-clip mux, color and integer time."""
from copy import deepcopy
from fractions import Fraction
import json
import uuid

import av
import numpy as np

from test_director_external_convert import (_ffmpeg, _settings, _receipt_output, _rows,
                                             external_route, radar_routes, register)
from h3_audio_t8_pkg.director_external import conversion_map_file, external_results
from h3_audio_t8_pkg.director_film import prepare_film, film_media, result_key
from h3_audio_t8_pkg.director_film_export import POLICY, reserve_export, run_export, export_file
from h3_audio_t8_pkg.director_project import ProjectStore, file_sha, new_project


def make_phone(external_route, *, ten_bit=False):
    store, output, _, old, handlers = external_route
    aid = str(uuid.uuid4())
    src = store.input_root / 't8_director' / aid / 'source.mp4'
    src.parent.mkdir(parents=True)
    unrotated = src.with_name('phone-plain.mp4')
    _ffmpeg('-f','lavfi','-i','testsrc2=size=768x512:rate=30:duration=2.4',
            '-f','lavfi','-i','aevalsrc=exprs=0.22*sin(2*PI*(305*t+41*t*t))|0.19*sin(2*PI*(832*t-29*t*t)):s=48000:d=2.4:c=stereo',
            '-f','lavfi','-i','sine=frequency=167:sample_rate=48000:duration=2.4',
            '-map','0:v','-map','1:a','-map','2:a',
            '-vf',"select='not(eq(mod(n,7),0))',setpts=PTS+30,setsar=4/3",
            '-af','asetpts=PTS+1/TB','-fps_mode','passthrough','-c:v','libx264','-threads','1','-bf','0',
            '-pix_fmt','yuv420p10le' if ten_bit else 'yuv420p',
            '-color_range','tv','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
            '-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709',
            '-movflags','+write_colr','-c:a','aac','-movie_timescale','48000',unrotated)
    _ffmpeg('-copyts','-display_rotation:v:0','90','-i',unrotated,'-map','0','-c','copy',src)
    asset = store.register_asset(src,aid,'Phone.mov.mp4')
    project=new_project()
    project['assets']=[asset]
    shot=project['doc']['shots'][0]
    shot.update(tray=[aid],selected=aid)
    if not ten_bit:
        project['doc']['shots'].append({**deepcopy(shot),'id':str(uuid.uuid4()),'name':'Tail'})
    saved=store.save(project,0)
    return store,output,src,{**old,'project':saved,'shot_id':saved['current'],'asset_id':aid,
                          'take_id':str(uuid.uuid4()),'label':'Camera A'},handlers


def _rgb(path):
    with av.open(str(path)) as c:
        s=c.streams.video[0]
        frames=[(Fraction(frame.pts)*s.time_base,frame.to_ndarray(format='rgb24')) for frame in c.decode(s)]
        clock=(Fraction(s.start_time)*s.time_base,Fraction(s.duration)*s.time_base)
    return frames,clock


def _pcm(path):
    with av.open(str(path)) as c:
        s=c.streams.audio[0]
        logical=Fraction(s.duration)*s.time_base*s.rate
        prime=Fraction(s.start_time)*s.time_base
        pcm=np.concatenate([frame.to_ndarray() for frame in c.decode(s)],axis=1)
        return pcm,logical,prime


def test_same_vfr_conversion_two_cuts_include_tail_actual_export(external_route):
    store,output,src,body,handlers=make_phone(external_route)
    before=file_sha(src)
    options,preview=_settings(body,handlers,track=0)
    assert preview['variable_rate'] and preview['rotation_degrees']==90 and preview['audio_tracks'][0]['channels']==2
    code,a=register({**body,'conversion':options},handlers)
    assert code==200,a
    project=deepcopy(body['project'])
    alt={**body,'shot_id':project['doc']['shots'][1]['id'],'take_id':str(uuid.uuid4()),'label':'Tail cut'}
    code,b=register({**alt,'conversion':options},handlers)
    assert code==200,b
    a,b=a['record'],b['record']
    path=_receipt_output(output,body)
    assert file_sha(path)==file_sha(_receipt_output(output,alt))==a['media_sha256']==b['media_sha256']
    assert a['conversion']['map_sha256']==b['conversion']['map_sha256']
    mp=conversion_map_file(store,project['id'],body['take_id'],output)
    mapped=_rows(mp)
    n=a['media']['frames']
    assert len(mapped)==n and mapped[-1]['output_frame']==n-1
    ranges=[(2,13),(n-9,n)]
    for s,row,(lo,hi) in zip(project['doc']['shots'],(a,b),ranges):
        s.update(adoptedResultId=result_key(row),filmTrim={'in_frame':lo,'out_frame':hi})
    saved=store.save(project,project['revision'])
    fresh=ProjectStore(store.root.parent,store.input_root)
    project=fresh.load(saved['id'])
    records=external_results(fresh,project['id'],output)
    film=prepare_film(fresh,project,records,output)
    assert film['ready'],film
    assert film_media(fresh,project['id'],film['id'],0)==film_media(fresh,project['id'],film['id'],1)
    width,height=a['media']['width'],a['media']['height']
    assert width==512 and height==1024
    job=str(uuid.uuid4())
    reserve_export(fresh,project['id'],film['id'],job,
                   {'policy':POLICY,'confirm_encoding':True,'width':width,'height':height})
    done=run_export(fresh,project['id'],film['id'],job)
    assert done['state']=='success',done
    deliver=export_file(fresh,project['id'],film['id'],job)
    source_frames,_=_rgb(path)
    frames,clock=_rgb(deliver)
    expect_frames=[source_frames[i][1] for a,b in ranges for i in range(a,b)]
    assert len(frames)==len(expect_frames)==20 and clock==(0,Fraction(20,24))
    for i,((tick,observed),expected) in enumerate(zip(frames,expect_frames)):
        assert tick==Fraction(i,24)
        assert np.abs(observed.astype('int16')-expected).mean() < 2.5
    actual,logical,first=_pcm(deliver)
    pcm,_,_=_pcm(path)
    expected=np.concatenate([pcm[:,lo*2000:hi*2000] for lo,hi in ranges],axis=1)
    assert first==0 and abs(logical-40000)<=1 and 0<=actual.shape[1]-40000<=1023
    assert expected.shape==(2,40000)
    # Inspect both ends of both cuts. Look for a channel swap or an early
    # FFmpeg cut even if duration has been padded to the nominal value.
    for lo,hi in [(150,1850),(20150,21850),(22150,23850),(38150,39850)]:
        for ch in range(2):
            assert np.corrcoef(actual[ch,lo:hi],expected[ch,lo:hi])[0,1] > .98
            assert abs(np.corrcoef(actual[ch,lo:hi],expected[1-ch,lo:hi])[0,1]) < .25
    assert file_sha(src)==before and file_sha(path)==a['media_sha256']


def test_real_ten_bit_rotated_vfr_conversion_keeps_color_sample_contract(external_route):
    store,output,src,body,handlers=make_phone(external_route,ten_bit=True)
    options,preview=_settings(body,handlers,track=0)
    assert preview['bit_depth']==10 and preview['colour']=={
        'color_range':'tv','color_space':'bt709','color_transfer':'bt709','color_primaries':'bt709'}
    before=file_sha(src)
    code,result=register({**body,'conversion':options},handlers)
    assert code==200,result
    record=result['record']['conversion']
    assert record['output_depth']==10 and record['output_colour']==preview['colour']
    with av.open(str(_receipt_output(output,body))) as c:
        stream=c.streams.video[0]
        frame=next(c.decode(stream))
        assert frame.format.name=='yuv420p10le' and (frame.width,frame.height)==(512,1024)
        assert frame.pts==0
    assert file_sha(src)==before
