"""Real WAV/MP4 source binding, HTTP edits, save/reopen and portable cut drafts."""
import asyncio
from copy import deepcopy
import shutil
from uuid import uuid4

from aiohttp.test_utils import TestClient, TestServer
import pytest

from h3_audio_t8_pkg import director_routes
from h3_audio_t8_pkg.director_bundle import build_bundle, import_bundle, inspect_bundle, prepare_bundle
from h3_audio_t8_pkg.director_film import prepare_film
from h3_audio_t8_pkg.director_project import ProjectStore, file_sha, new_project
from h3_audio_t8_pkg.director_rhythm_film import FIELD, _stamp, operate
from test_director_bundle import upload
from test_director_caption_routes import routes_for
from test_director_film import video
from test_director_rhythm import audio_fixture


def fixture(tmp_path):
    store=ProjectStore(tmp_path/'user',tmp_path/'input')
    output=tmp_path/'output'
    output.mkdir()
    music,dialogue,_,_=audio_fixture(tmp_path)
    refs=[]
    for name,path in [('混合节奏鼓轨.wav',music),('独立对白测试.wav',dialogue)]:
        uid=str(uuid4())
        destination=store.input_root/'t8_director'/uid/'source.wav'
        destination.parent.mkdir(parents=True)
        shutil.copyfile(path,destination)
        refs.append(store.register_asset(destination,uid,name))
    project=new_project()
    base=project['doc']['shots'][0]
    shots=[base]+[{**deepcopy(base),'id':str(uuid4())} for _ in range(2)]
    records=[]
    for i,(shot,count) in enumerate(zip(shots,[60,82,98])):
        filename=f'cut-{i+1}.mp4'
        video(output/filename,35+i*40,frames=count,audio=False,width=896,height=512)
        shot.update(name=f'镜头{i+1}',adoptedResultId='take-'+str(i+1),simplePrompt=f'作者稿{i+1}',
                    simpleInitialized=True,advancedInitialized=True)
        records.append({'shot_id':shot['id'],'prompt_id':shot['adoptedResultId'],'state':'success',
                        'outputs':{'save':{'images':[{'filename':filename,'type':'output'}]}}})
    project['doc']['shots']=shots
    project['assets']=refs
    return store,output,store.save(project,0),records


def api_input(project,film,action,value):
    return {'project':project,'film_sha256':film['sha256'],'action':action,'value':value}


def analysis_input(project):
    return {'music':{'asset_id':project['assets'][0]['id'],'offset_frames':7},
            'dialogue':{'asset_id':project['assets'][1]['id'],'offset_frames':-10},'manual':[]}


def test_native_film_rhythm_api_bindings_bundle_and_stale_picture(tmp_path,monkeypatch):
    from h3_audio_t8_pkg.director_bundle import imported_results
    store,output,original,records=fixture(tmp_path)
    film=prepare_film(store,original,records,output)
    assert film['ready'] and all(row['media']['width']*row['media']['height']>=400_000 for row in film['entries'])
    files={file.name:file_sha(file) for file in output.glob('*.mp4')}
    app=routes_for(monkeypatch,store)
    base=f"{director_routes.PREFIX}/films/{original['id']}/{film['id']}/rhythm"

    async def scenario():
        async with TestClient(TestServer(app)) as client:
            async def send(action,value,status=200):
                response=await client.post(base,json=api_input(original,film,action,value))
                body=await response.json()
                assert response.status==status,body
                if status==200:
                    assert not body['queued'] and not body['saved'] and not body['timing_changed']
                return body
            measured=(await send('analyze',analysis_input(original)))['draft']
            assert measured['cut']['positions']==[0,60,142,240]
            assert measured['exact_boundaries'][2]=={'num':71,'den':12}
            assert measured['tracks']['music']['decoded']['sample_rate']==44100
            assert measured['tracks']['music']['decoded']['channels']==2
            assert [m['frame'] for m in measured['cut']['markers'] if m['kind']=='pause']==[94]
            assert measured['beats'][0]['kind']=='beat' and measured['beats'][1]['kind']=='accent'
            assert (await send('edit',{'draft':measured,'command':{'op':'bars','anchors':[
                {'sample':measured['beats'][1]['sample'],'beats_per_bar':4}]}}))['draft']['bars'][0]['beats_per_bar']==4
            manual=(await send('analyze',{'music':None,'dialogue':None,'manual':[24,58,144]}))['draft']
            snapped=(await send('edit',{'draft':manual,'command':{'op':'move','index':2,'frame':143}}))['draft']
            assert snapped['cut']['positions'][2]==144
            free=(await send('edit',{'draft':snapped,'command':{'op':'snap','enabled':False}}))['draft']
            owned=(await send('edit',{'draft':free,'command':{'op':'move','index':2,'frame':143}}))['draft']
            assert owned['cut']['positions'][2]==143
            snapped=(await send('edit',{'draft':owned,'command':{'op':'lock','shot_index':1,'locked':True}}))['draft']
            error=await send('edit',{'draft':snapped,'command':{'op':'move','index':2,'frame':147}},400)
            assert '已锁定' in error['error']
            assert store.load(original['id'])==original
            updated=deepcopy(original)
            updated['doc'][FIELD]=measured
            response=await client.post(director_routes.PREFIX+'/projects/'+original['id'],json={
                'project':updated,'expected_revision':original['revision']})
            assert response.status==200,await response.text()
            return measured

    draft=asyncio.run(scenario())
    stored=store.load(original['id'])
    assert stored['doc']['shots']==original['doc']['shots']
    assert files=={file.name:file_sha(file) for file in output.glob('*.mp4')}
    fresh=prepare_film(store,stored,records,output)
    assert fresh['id']!=film['id']
    assert operate(store,stored['id'],fresh['id'],api_input(stored,fresh,'restore',None))['draft']==draft

    changed=deepcopy(stored)
    changed['doc']['shots'][1]['filmTrim']={'in_frame':1,'out_frame':82}
    alternate=prepare_film(store,changed,records,output)
    assert operate(store,changed['id'],alternate['id'],api_input(changed,alternate,'restore',None))['status']=='stale'
    with pytest.raises(ValueError,match='采用版本或范围'):
        operate(store,changed['id'],film['id'],api_input(changed,film,'restore',None))

    plan=prepare_bundle(store,stored,records,output)
    assert plan['ready'],plan
    archive=build_bundle(store,stored['id'],plan['id'])
    target=ProjectStore(tmp_path/'second-user',tmp_path/'second-input')
    imported_output=tmp_path/'second-output'
    imported_output.mkdir()
    upload_id=upload(target,archive)
    assert inspect_bundle(target,upload_id)['ready']
    new_id=str(uuid4())
    import_bundle(target,imported_output,upload_id,new_id)
    copied=target.load(new_id)
    clip=prepare_film(target,copied,imported_results(target,new_id),imported_output)
    assert clip['ready'],clip
    copy=operate(target,new_id,clip['id'],api_input(copied,clip,'restore',None))
    assert copy['status']=='current'
    assert copy['draft']['cut']==draft['cut']
    assert copy['draft']['exact_boundaries']==draft['exact_boundaries']
    assert copy['draft']['tracks']['music']['asset_id']!=draft['tracks']['music']['asset_id']
    assert copy['draft']['tracks']['music']['decoded']==draft['tracks']['music']['decoded']
    assert [row['media_sha256'] for row in copy['draft']['basis']]==[row['media_sha256'] for row in draft['basis']]


def test_rewrapped_music_cannot_double_as_independent_dialogue(tmp_path):
    store, output, project, records = fixture(tmp_path)
    music, = (store.input_root/'t8_director'/project['assets'][0]['id']).glob('*.wav')
    # A different valid WAV container, but exactly the same source samples.
    uid = str(uuid4())
    duplicate = music.parents[1]/uid/'source.wav'
    duplicate.parent.mkdir()
    raw = music.read_bytes()
    raw = raw[:12] + b'JUNK\x04\x00\x00\x00test' + raw[12:]
    duplicate.write_bytes(raw[:4] + (len(raw)-8).to_bytes(4, 'little') + raw[8:])
    assert file_sha(duplicate) != file_sha(music)
    project['assets'].append(store.register_asset(duplicate, uid, 'dialogue.wav'))
    film = prepare_film(store, project, records, output)
    request = analysis_input(project)
    request['dialogue']['asset_id'] = uid
    with pytest.raises(ValueError, match='同一音轨'):
        operate(store, project['id'], film['id'], api_input(project, film, 'analyze', request))


def test_saved_manual_beats_must_still_fit_the_original_cut(tmp_path):
    store, output, project, records = fixture(tmp_path)
    film = prepare_film(store, project, records, output)
    request = {'music': None, 'dialogue': None, 'manual': [0, 120, 240]}
    draft = operate(store, project['id'], film['id'], api_input(project, film, 'analyze', request))['draft']
    draft['beats'].append({'sample': 241, 'kind': 'beat', 'source': 'manual_frame'})
    project['doc'][FIELD] = _stamp(draft)
    with pytest.raises(ValueError, match='手标拍点'):
        store.save(project, project['revision'])
    assert FIELD not in store.load(project['id'])['doc']
