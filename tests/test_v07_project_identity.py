"""V07: stable input intent without loosening actual asset, Stage or project identity."""
from copy import deepcopy
import asyncio
import json

import folder_paths
import pytest

from h3_audio_t8_pkg import director_routes as routes
from h3_audio_t8_pkg.director_batch import batch_selection
from h3_audio_t8_pkg.director_bundle import portable_project
from h3_audio_t8_pkg.director_project import atomic_json, exact_generation_seed, new_project, sha, validate_project
from h3_audio_t8_pkg.modular_sampling import automatic_reuse, storage
from test_h24_director_result_observation import receipt_job
from test_modular_native_explicit import inputs


@pytest.mark.parametrize('value,expected', [(0,0), (' 24 ',24), (24.0,24), (2**64-1,2**64-1), (str(2**64-1),2**64-1)])
def test_exact_seed_supports_existing_legal_input(value,expected):
    assert exact_generation_seed(value)==expected


@pytest.mark.parametrize('value', [True, False, -1, 2**64, 24.75, float('nan'), float('inf'), 9007199254740992.0, ' 24.1 '])
def test_invalid_seed_fails_without_implicit_truncation(value):
    with pytest.raises(ValueError,match='种子'):
        exact_generation_seed(value)
    with pytest.raises(ValueError,match='种子'):
        batch_selection(new_project(),value)


@pytest.mark.parametrize('legacy', [False,True])
def test_same_clock_retry_preserves_exact_original_receipt_and_unknown_field_identity(tmp_path,monkeypatch,legacy):
    store,_,path,_=receipt_job(tmp_path)
    calls=[]
    async def queue(_prompt,_client_id,prompt_id=None):
        calls.append(prompt_id)
        return prompt_id
    monkeypatch.setattr(routes,'queue_director_prompt',queue)
    p=new_project()
    s=p['doc']['shots'][0]
    s.update(duration=24,manualDuration=24,autoDuration=False)
    s['extensionFlag']=False
    sid=s['id']
    graph={'prompt':{'1':{'class_type':'Fixture','inputs':{}}},'seed':24,'recipe':'fixture','turbo_lora':None,'sampling':{},'report':{}}
    request_id=p['id']
    result,new=asyncio.run(routes._submit_director_request_locked(store,p,sid,'24',request_id,built=graph))
    assert new==202 and len(calls)==1
    path=store.root/'requests'/f'{request_id}.json'
    if legacy:
        data=json.loads(path.read_text('utf8'))
        data.pop('semantic_fingerprint')
        atomic_json(path,data)
    original=path.read_bytes()
    wire=deepcopy(p)
    wire['doc']['shots'][0].update(duration=24.0,manualDuration=24.0)
    again,status=asyncio.run(routes._submit_director_request_locked(store,wire,sid,24.0,request_id,built=graph))
    assert status==200 and again==result and len(calls)==1 and original==path.read_bytes()
    wire['doc']['shots'][0]['extensionFlag']=0
    with pytest.raises(ValueError,match='不同配置'):
        asyncio.run(routes._submit_director_request_locked(store,wire,sid,24,request_id,built=graph))
    bad,status=asyncio.run(routes._submit_director_request_locked(store,p,sid,True,sid,built=graph))
    assert status==400 and bad['submission_state']=='not_submitted'
    assert not (store.root/'requests'/f'{sid}.json').exists()
    other=new_project()
    with pytest.raises(ValueError,match='不同配置'):
        asyncio.run(routes._submit_director_request_locked(store,other,other['current'],24,request_id,built=graph))
    assert len(calls)==1 and original==path.read_bytes()


@pytest.mark.parametrize('version',[0,1,2])
def test_portability_preserves_legacy_seed_zero_bool_and_extension_boundary(version):
    p=new_project()
    p['version']=version
    if version!=2:
        p['doc'].pop('sampling',None)
    shot=p['doc']['shots'][0]
    shot.update(autoDuration=False, seed=0, duration=24.0,manualDuration=24)
    shot['extensionFlag']=False
    frozen=sha(p)
    assert validate_project(p)['doc']['shots'][0]['extensionFlag'] is False
    out=portable_project(p)
    assert out['version']==2 and out['doc']['shots'][0]['autoDuration'] is False
    assert type(out['doc']['shots'][0]['seed']) is int and out['doc']['shots'][0]['seed']==0
    assert 'extensionFlag' not in out['doc']['shots'][0] and sha(p)==frozen


def test_stage_report_presence_is_not_a_completed_stage_file(tmp_path,monkeypatch):
    store,owner,path,receipt=receipt_job(tmp_path)
    shot=receipt['shot_id']
    snapshot={'project':{'id':owner},'shot_id':shot,'seed':31,'recipe':'director_t2va_two_pass_low_preview'}
    receipt.update(snapshot=snapshot,snapshot_sha256=sha(snapshot))
    receipt['terminal']={'state':'success','outputs':{}}
    atomic_json(path,receipt)
    with pytest.raises(ValueError,match='种子与配置快照不一致'):
        routes._low_take_parent(store,owner,shot,path.stem)
    receipt['result']['seed']=snapshot['seed']
    atomic_json(path,receipt)
    with pytest.raises(ValueError,match='未返回 LOW 阶段报告'):
        routes._low_take_parent(store,owner,shot,path.stem)
    monkeypatch.setattr(folder_paths,'get_output_directory',lambda:str(tmp_path/'video-output'))
    root=tmp_path/'video-output'/'MiniMaxH3'/'stage_artifacts'
    _,_,args=inputs()
    old=json.loads(automatic_reuse.sample(*args,root,mode='refresh')[3])
    later=json.loads(automatic_reuse.sample(*args,root,mode='refresh')[3])
    assert old['artifact_path']!=later['artifact_path']
    receipt['terminal']['outputs']={'9':{'t8_stage_reuse':[old]}}
    atomic_json(path,receipt)
    parent=routes._low_take_parent(store,owner,shot,path.stem)
    assert parent['artifact_path']==old['artifact_path']
    routes._preflight_low_artifact(parent)
    manifest_dir=storage._path(root,old['artifact_path']).parent
    tensors=manifest_dir/'state.safetensors'
    tensors.unlink()
    with pytest.raises(ValueError,match='阶段文件已缺失'):
        routes._preflight_low_artifact(parent)
    assert storage._path(root,later['artifact_path']).is_file()
