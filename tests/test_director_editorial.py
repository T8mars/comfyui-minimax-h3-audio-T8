"""Real, native 896×512 cut handles, frozen copies, exact audio and HTTP delivery."""
import asyncio
from copy import deepcopy
import json
import subprocess
from uuid import uuid4
import wave
from zipfile import ZipFile

from aiohttp.test_utils import TestClient, TestServer
import av
import numpy as np
import pytest

from h3_audio_t8_pkg import director_routes
from h3_audio_t8_pkg.director_editorial import POLICY, plan, timecode, write_edl
from h3_audio_t8_pkg.director_film import film_media, prepare_film
from h3_audio_t8_pkg.director_film_export import export_file, reserve_export, run_export
from h3_audio_t8_pkg.director_project import ProjectStore, file_sha, new_project
from h3_audio_t8_pkg.ffmpeg_utils import resolve_ffmpeg
from test_director_caption_routes import routes_for
from test_director_film import video


OPTIONS = {'policy': POLICY, 'confirm_encoding': True, 'allow_silent': False}
RANGES = ((5,25),(9,35))


def source(path, frames, *, rate=48000, fps=24, shortened=False, base=60, timecode_tag=None):
    sample_count = rate*frames//fps
    if shortened:
        sample_count = rate*14//fps
    phase = np.arange(sample_count, dtype=np.int64)
    left = ((phase*11) % 10001 - 5000 + base*45).astype('<i2')
    right = ((phase*37) % 8011 - 4000 - base*30).astype('<i2')
    pcm = np.stack((left,right),axis=-1)
    with av.open(str(path),'w') as out:
        if timecode_tag:
            out.metadata['timecode'] = timecode_tag
        picture = out.add_stream('libx264',rate=fps)
        picture.width, picture.height, picture.pix_fmt = 896, 512, 'yuv420p'
        picture.options = {'threads':'1','bf':'0','preset':'ultrafast'}
        sound = out.add_stream('pcm_s16le', rate=rate)
        sound.layout = 'stereo'
        for i in range(frames):
            pixels = np.full((512,896,3),base+i,np.uint8)
            pixels[30:230,50+(i%12)*42:82+(i%12)*42] = (231,209,32)
            for packet in picture.encode(av.VideoFrame.from_ndarray(pixels,format='rgb24')):
                out.mux(packet)
        for packet in picture.encode():
            out.mux(packet)
        for off in range(0,len(pcm),2048):
            frame = av.AudioFrame.from_ndarray(pcm[off:off+2048].reshape(1,-1),format='s16',layout='stereo')
            frame.sample_rate = rate
            for packet in sound.encode(frame):
                out.mux(packet)
        for packet in sound.encode():
            out.mux(packet)
    return pcm


def fixture(root, *, browser=False, fps=24, shortened=False, silent=False, timecode_tag=None):
    store = ProjectStore(root/'user',root/'input')
    output = root/'output'
    output.mkdir()
    project, pcm = new_project(), []
    first = project['doc']['shots'][0]
    project['doc']['shots'] = [first,{**deepcopy(first),'id':str(uuid4())}]
    records = []
    for i, (shot,(start,end)) in enumerate(zip(project['doc']['shots'],RANGES,strict=True)):
        filename = f'源镜 {i+1}.mp4' if browser or (silent and i==1) else f'源镜 {i+1}.mov'
        if filename.endswith('.mp4'):
            video(output/filename,70+i*70,width=896,height=512,frames=42,audio=not silent,tone=420+i*230)
            pcm.append(None)
        else:
            pcm.append(source(output/filename,42,rate=44100 if i else 48000,fps=fps if i else 24,
                              base=65+i*75,shortened=shortened and i==1,timecode_tag=timecode_tag if i else None))
        shot.update(name=f'镜头 {i+1}',adoptedResultId=f'cut-{i+1}',filmTrim={'in_frame':start,'out_frame':end})
        records.append({'shot_id':shot['id'],'prompt_id':shot['adoptedResultId'],'state':'success',
                        'outputs':{'save':{'images':[{'filename':filename,'type':'output'}]}}})
    return store,output,store.save(project,0),records,pcm


def verify_zip(path, film):
    with ZipFile(path) as pack:
        assert pack.namelist()[:3]==['timeline.edl','relink.json','timeline.wav']
        relink = json.loads(pack.read('relink.json'))
        assert relink['fps']==24 and relink['film_sha256']==film['sha256']
        assert relink['pcm']['samples']==92000
        assert [x['source_frames'] for x in relink['events']]==[[5,25],[9,35]]
        assert [x['record_frames'] for x in relink['events']]==[[0,20],[20,46]]
        assert [x['record_samples'] for x in relink['events']]==[[0,40000],[40000,92000]]
        with wave.open(pack.open('timeline.wav'),'rb') as audio:
            assert (audio.getframerate(),audio.getsampwidth(),audio.getnchannels(),audio.getnframes())==(48000,2,2,92000)
            pcm = np.frombuffer(audio.readframes(92001),dtype='<i2').reshape(-1,2)
    return relink,pcm


def test_native_editorial_http_archive_holds_handles_and_pcm_on_exact_grid(tmp_path, monkeypatch):
    store,output,project,records,native = fixture(tmp_path)
    film = prepare_film(store,project,records,output)
    assert film['ready'],film
    assert all(row['media']['width']*row['media']['height']>=400000 for row in film['entries'])
    frozen = [film_media(store,project['id'],film['id'],i) for i in (0,1)]
    before = [file_sha(path) for path in frozen]
    original_path = output/'源镜 1.mov'
    original_path.write_bytes(b'simulated later writer, outside frozen media')
    app = routes_for(monkeypatch,store)
    job_id = str(uuid4())
    url = director_routes.PREFIX+f"/films/{project['id']}/{film['id']}/exports/{job_id}"

    async def scenario():
        async with TestClient(TestServer(app)) as client:
            invalid = await client.post(url,json={**OPTIONS,'transition':'dissolve'})
            assert invalid.status==400 and '叠化' in (await invalid.json())['error']
            started = await client.post(url,json=OPTIONS)
            assert started.ok,await started.text()
            job = await started.json()
            assert job['state']=='queued'
            while job['state'] in ('queued','running'):
                await asyncio.sleep(.05)
                job = await (await client.get(url)).json()
            assert job['state']=='success',job
            assert job['media']=={'fps':24,'frames':46,'events':2,'audio_channels':2,'audio_rate':48000,'audio_samples':92000}
            assert (await client.post(url,json=OPTIONS)).ok  # idempotent, same job and frozen digest.
            assert (await client.post(url,json={**OPTIONS,'allow_silent':True})).status==400
            response = await client.get(url+'/file')
            assert response.ok and 'director-editorial.zip' in response.headers['Content-Disposition']
            return (await response.read(),job)

    data,job = asyncio.run(asyncio.wait_for(scenario(),timeout=75))
    target = tmp_path/'download.zip'
    target.write_bytes(data)
    assert file_sha(target)==job['output_sha256']
    relink,pcm = verify_zip(target,film)
    assert [file_sha(path) for path in frozen]==before
    assert original_path.read_bytes()==b'simulated later writer, outside frozen media'
    with ZipFile(target) as pack:
        assert all(pack.read(row['path'])==frozen[i].read_bytes() for i,row in enumerate(relink['sources']))
        assert all(row['video_clock']['frames']==42 for row in relink['sources'])
        assert b'00:00:00:05 00:00:01:01 00:00:00:00 00:00:00:20' in pack.read('timeline.edl')
        assert b'00:00:00:09 00:00:01:11 00:00:00:20 00:00:01:22' in pack.read('timeline.edl')
    assert np.array_equal(pcm[:40000],native[0][10000:50000])
    # Decode the whole second media to 48 kHz independently, with no trim filter.
    audio = subprocess.check_output([resolve_ffmpeg(),'-v','error','-i',str(frozen[1]),'-map','0:a:0',
                                      '-ar','48000','-ac','2','-f','s16le','-'])
    native_second = np.frombuffer(audio,dtype='<i2').reshape(-1,2)
    assert np.array_equal(pcm[40000:],native_second[18000:70000])
    assert all(x['audio_source']['silence_samples']==0 for x in relink['events'])
    assert export_file(store,project['id'],film['id'],job_id).read_bytes()==data
    export_file(store,project['id'],film['id'],job_id).write_bytes(b'invalid changed package')
    with pytest.raises(ValueError,match='缺失或变化'):
        export_file(store,project['id'],film['id'],job_id)


def test_non24_refusal_and_deterministic_reel_aliases(tmp_path):
    store,output,project,records,_ = fixture(tmp_path, fps=25)
    film = prepare_film(store,project,records,output)
    assert film['ready'] and film['entries'][1]['media']['fps']==25
    with pytest.raises(ValueError,match='不是原生 24fps'):
        reserve_export(store,project['id'],film['id'],str(uuid4()),OPTIONS)
    fake = {**film,'entries':[film['entries'][0],deepcopy(film['entries'][0])]}
    events,sources = plan(fake,OPTIONS)
    assert len(sources)==1 and events[0]['reel']==events[1]['reel']
    assert events[1]['record_frames']==[20,40]
    assert write_edl(events).count('* FROM FILE: media/T8000001.mov')==2
    assert timecode(24*3600+24*60+42)=='01:01:01:18'
    with pytest.raises(ValueError,match='24 小时'):
        timecode(24*86400)


def test_embedded_timecode_offsets_only_the_edl_source_column(tmp_path):
    store,output,project,records,_ = fixture(tmp_path,timecode_tag='01:02:03:04')
    film = prepare_film(store,project,records,output)
    assert film['ready']
    args = (store,project['id'],film['id'],str(uuid4()))
    reserve_export(*args,OPTIONS)
    result = run_export(*args)
    assert result['state']=='success',result
    target = export_file(*args)
    relink,_ = verify_zip(target,film)
    origin = (3600+2*60+3)*24+4
    assert relink['sources'][1]['source_timecode_start_frame']==origin
    assert relink['events'][1]['source_timecode_frames']==[origin+9,origin+35]
    with ZipFile(target) as pack:
        assert b'01:02:03:13 01:02:04:15 00:00:00:20 00:00:01:22' in pack.read('timeline.edl')


@pytest.mark.parametrize('without_track',[False,True])
def test_silent_and_short_audio_requires_consent(tmp_path,without_track):
    store,output,project,records,_ = fixture(tmp_path,shortened=True,silent=without_track)
    film = prepare_film(store,project,records,output)
    assert film['ready']
    args = (store,project['id'],film['id'])
    first = str(uuid4())
    if without_track:
        with pytest.raises(ValueError,match='没有音轨'):
            reserve_export(*args,first,OPTIONS)
    else:
        reserve_export(*args,first,OPTIONS)
        bad = run_export(*args,first)
        assert bad['state']=='error' and '音轨短于采用范围' in bad['error']
    second = str(uuid4())
    reserve_export(*args,second,{**OPTIONS,'allow_silent':True})
    result = run_export(*args,second)
    assert result['state']=='success',result
    relink,pcm = verify_zip(export_file(*args,second),film)
    n = 52000 if without_track else 42000
    assert relink['events'][1]['audio_source']['silence_samples']==n
    assert np.all(pcm[-n:]==0) and pcm[-n-1].any()
