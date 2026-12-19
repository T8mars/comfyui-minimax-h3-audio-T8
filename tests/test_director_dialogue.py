"""ADR qualification with real 896 x 512 stereo container and explicit voices."""
import asyncio
from fractions import Fraction
import hashlib
import sys
import types
from uuid import uuid4
import wave

import av
import numpy as np
import pytest

from h3_audio_t8_pkg.director_film import film_media, prepare_film
from h3_audio_t8_pkg.director_media import run_media
from h3_audio_t8_pkg.director_project import ProjectStore, file_sha, new_project


def fixture(tmp_path):
    project = new_project()
    store = ProjectStore(tmp_path/'user',tmp_path/'input')
    output = tmp_path/'output'
    output.mkdir()
    shot = project['doc']['shots'][0]
    shot.update(name='双人对白', adoptedResultId='voice-source', filmTrim={'in_frame':4,'out_frame':92})
    source = output/'two-lines.mp4'
    rate, samples = 48000, 192000
    master = np.zeros((2,samples),dtype=np.float32)
    def tone(freq,duration,pan):
        t = np.arange(duration)/rate
        return np.asarray(pan)[:,None]*(.22*np.sin(2*np.pi*freq*t)*(np.sin(np.pi*np.arange(duration)/duration)**2))
    master[:,24_000:64_000] = tone(237,40_000,[1,.65])
    master[:,108_000:148_000] = tone(390,40_000,[.5,1])
    with av.open(str(source),'w') as dst:
        v = dst.add_stream('libx264',rate=24)
        v.width,v.height,v.pix_fmt = 896,512,'yuv420p'
        v.options = {'bf':'0','threads':'1','preset':'ultrafast'}
        a = dst.add_stream('aac',rate=rate)
        a.layout = 'stereo'
        for index in range(96):
            image = np.full((512,896,3), (31,41,53),dtype=np.uint8)
            if 12<=index<32:
                image[130:345,140:340] = (63+index,151,192)
            if 54<=index<74:
                image[130:345,550:750] = (168,86+index,121)
            packet = av.VideoFrame.from_ndarray(image,format='rgb24')
            for item in v.encode(packet):
                dst.mux(item)
        for item in v.encode():
            dst.mux(item)
        for first in range(0,samples,1024):
            frame = av.AudioFrame.from_ndarray(master[:,first:first+1024].copy(),format='fltp',layout='stereo')
            frame.sample_rate, frame.pts, frame.time_base = rate,first,Fraction(1,rate)
            for item in a.encode(frame):
                dst.mux(item)
        for item in a.encode():
            dst.mux(item)
    asset_id = str(uuid4())
    target = store.input_root/'t8_director'/asset_id/'replacement.wav'
    target.parent.mkdir(parents=True)
    with wave.open(str(target),'wb') as handle:
        handle.setparams((2,2,rate,0,'NONE','not compressed'))
        handle.writeframes((tone(662,48_000,[.5,1]).T*32767).astype('<i2').tobytes())
    asset = store.register_asset(target,asset_id,target.name)
    records = [{'shot_id':shot['id'],'prompt_id':'voice-source','state':'success',
                'outputs':{'save':{'images':[{'filename':source.name,'type':'output'}]}}}]
    return store,output,project,records,source,asset


def inputs(film):
    return {
        'film_sha256':film['sha256'],'index':0,'confirmed_speaker_labels':True,
        'voices':[{'role_id':'A','reference_ordinal':1},{'role_id':'B','reference_ordinal':2}],
        'cues':[{'id':'first','role_id':'A','start_frame':10,'end_frame':34,'text':'第一句保留。'},
                {'id':'second','role_id':'B','start_frame':52,'end_frame':76,'text':'第二句原声。'}],
    }


def test_dialogue_real_http_picture_pcm_pts_and_wrong_speaker(tmp_path,monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    import folder_paths
    from h3_audio_t8_pkg import director_routes

    store,output,project,records,source,asset = fixture(tmp_path)
    source_sha = file_sha(source)
    routes = web.RouteTableDef()
    server = types.SimpleNamespace(routes=routes)
    monkeypatch.setitem(sys.modules,'server',types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=server)))
    monkeypatch.setattr(director_routes,'_REGISTERED',False)
    monkeypatch.setattr(director_routes,'get_store',lambda:store)
    monkeypatch.setattr(director_routes,'director_project_results',lambda *_a,**_kw:{'results':records})
    monkeypatch.setattr(folder_paths,'get_output_directory',lambda:str(output))
    director_routes.register_director_routes()

    async def scenario():
        app = web.Application()
        app.add_routes(routes)
        async with TestClient(TestServer(app)) as client:
            response = await client.post(director_routes.PREFIX+'/films/prepare',json={'project':project})
            assert response.status==200,await response.text()
            film = await response.json()
            assert film['ready'],film
            plan_id = str(uuid4())
            base = director_routes.PREFIX+f"/films/{project['id']}/{film['id']}/dialogue/{plan_id}"
            response = await client.post(base,json=inputs(film))
            assert response.status==201,await response.text()
            plan = await response.json()
            assert plan['source_picture']['width']*plan['source_picture']['height']>=400_000
            assert plan['cues_samples'][1]['start_sample']==104_000 and plan['cues_samples'][1]['end_sample']==152_000
            assert await (await client.get(base)).json()==plan
            response = await client.post(base,json={**inputs(film),'confirmed_speaker_labels':False})
            assert response.status==400
            selection = {'cue_id':'second','role_id':'B','start_frame':52,'end_frame':76}
            original_request = {'plan_sha256':plan['sha256'],'mode':'original','selection':selection}
            original_url = base+'/'+str(uuid4())
            response = await client.post(original_url,json=original_request)
            assert response.status==201,await response.text()
            original = await response.json()
            assert original['media_sha256']==source_sha and original['audio_repair']['status']=='original_bypassed'
            response = await client.get(original_url+'/media',headers={'Range':'bytes=0-63'})
            assert response.status==206 and await response.read()==source.read_bytes()[:64]

            redo = {**original_request,'mode':'redo','replacement':{'asset_id':asset['id'],'sha256':asset['sha256']},
                    'replacement_role':'B','replacement_text':'这是修改后的第二句。','fade_ms':12}
            redo_url = base+'/'+str(uuid4())
            response = await client.post(redo_url,json={**redo,'replacement_role':'A'})
            assert response.status==400 and '说话人' in (await response.json())['error']
            response = await client.post(redo_url,json=redo)
            assert response.status==201,await response.text()
            candidate = await response.json()
            assert candidate==await (await client.get(redo_url)).json()
            assert candidate==await (await client.post(redo_url,json=redo)).json()
            assert candidate['audio_repair']['outside_pcm_preserved'] and not candidate['audio_repair']['source_continuation_changed']
            assert candidate['audio_repair']['fade_samples_inside_only']==576
            assert candidate['output_audio']['channels']==2 and candidate['output_audio']['sample_rate']==48000
            assert candidate['output_audio']['first_time']==plan['source_audio']['first_time']
            assert candidate['picture']==plan['source_picture'] and not candidate['adopted']
            response = await client.get(redo_url+'/media')
            assert response.status==200 and response.content_type=='video/mp4'
            data = await response.read()
            from h3_audio_t8_pkg.director_dialogue import media_file
            target = media_file(store, project['id'], film['id'], plan_id, candidate['id'])
            target.write_bytes(b'changed')
            assert (await client.get(redo_url)).status == 400
            target.unlink()
            assert (await client.post(redo_url, json=redo)).status == 400
            assert not target.exists()
            assert original['audio_first_time'] == plan['source_audio']['first_time']
            return film, candidate, data

    film,candidate,bytes_out = asyncio.run(scenario())
    frozen = film_media(store,project['id'],film['id'],0)
    assert file_sha(frozen)==file_sha(source)==source_sha
    assert hashlib.sha256(bytes_out).hexdigest()==candidate['media_sha256']!=source_sha
    result = tmp_path/'candidate.mp4'
    result.write_bytes(bytes_out)
    assert run_media('dialogue_picture',result)==run_media('dialogue_picture',frozen)
    def decode(path,name):
        out = tmp_path/name
        run_media('dialogue_audio',path,output_npy=out)
        return np.load(out,allow_pickle=False)
    original,alternate = decode(frozen,'original.npy'),decode(result,'candidate.npy')
    assert float(np.corrcoef(original[0,24000:64000],alternate[0,24000:64000])[0,1])>.995
    assert abs(float(np.corrcoef(original[1,108000:148000],alternate[1,108000:148000])[0,1]))<.05
    assert shot_active_window(project)==(4,92,'voice-source')


def shot_active_window(project):
    shot = project['doc']['shots'][0]
    return shot['filmTrim']['in_frame'],shot['filmTrim']['out_frame'],shot['adoptedResultId']


def test_original_changed_during_decode_is_not_registered(tmp_path, monkeypatch):
    from h3_audio_t8_pkg import director_dialogue as dialogue

    store, output, project, records, _, _ = fixture(tmp_path)
    film = prepare_film(store, project, records, output)
    key = (store, project['id'], film['id'], str(uuid4()))
    plan = dialogue.prepare(*key, inputs(film))
    pcm = dialogue._pcm

    def modified_source(source, scratch):
        decoded = pcm(source, scratch)
        source.write_bytes(b"changed during decode")
        return decoded

    monkeypatch.setattr(dialogue, '_pcm', modified_source)
    take_id = str(uuid4())
    selection = dict(cue_id='second', role_id='B', start_frame=52, end_frame=76)
    with pytest.raises(ValueError, match="变化"):
        dialogue.perform(*key, take_id, dict(plan_sha256=plan['sha256'], mode='original', selection=selection))
    assert not list(store.root.rglob(take_id+'.json'))
