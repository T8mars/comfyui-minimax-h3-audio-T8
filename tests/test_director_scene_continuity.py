import asyncio
from copy import deepcopy
from uuid import uuid4

import pytest
from aiohttp.test_utils import TestClient, TestServer

from h3_audio_t8_pkg.director_project import ProjectStore, new_project, sha, validate_project
from h3_audio_t8_pkg.director_scene_continuity import FIELD, confirm, empty, inspect, remap_shots
from test_director_bundle import upload
from test_director_caption_routes import routes_for


def fixture():
    project = new_project()
    doc = project['doc']
    original = doc['shots'][0]
    rows = [original]+[{**deepcopy(original),'id':str(uuid4())} for _ in range(3)]
    for i,row in enumerate(rows):
        row['simplePrompt'] = f'镜头 {i+1} 保留原句，不读场记'
    a,b,c,d = [row['id'] for row in rows]
    doc['shots'] = rows
    room,street = str(uuid4()),str(uuid4())
    def shot(moves=None, watch=None, beats=None, roles=None):
        return {'role_overrides':roles or {},'moves':moves or {},'watch':watch or [],'beats':beats or [],'reviewed':{}}
    doc[FIELD] = {**empty(),'roles':{'A':'原始角色A','B':'原始角色B'},
        'props':{'key':{'name':'房门钥匙','holder':'A'},'note':{'name':'字条','holder':'A'}},
        'scenes':[
            {'id':room,'name':'室内','shots':[a,b,c],'role_overrides':{'A':'穿大衣的 A'},'prop_start':{'note':'B'},
             'beats':{'handover':'递出钥匙（舞台说明）','door':'开门','return':'归还钥匙'}},
            {'id':street,'name':'街上','shots':[d],'role_overrides':{},'prop_start':{},'beats':{}}],
        'shots':{a:shot(moves={'key':{'from':'A','to':'B'}},beats=['handover'],roles={'A':'本镜摘下帽子'}),
                 b:shot(watch=['key','note'],beats=['door']),c:shot(watch=['note']),d:shot(watch=['key','note'])}}
    return project


def rows(report):
    return {row['shot_id']:row for scene in report['scenes'] for row in scene['shots']}


def check(project,key,prop):
    item=rows(inspect(project))[key]['props'][prop]
    project['doc'][FIELD]=confirm(project,key,prop,item['input_sha256'])


def test_scene_handover_provenance_beat_coverage_and_only_relevant_checks_stale(tmp_path):
    project=fixture()
    original=deepcopy(project['doc']['shots'])
    a,b,c,d=[row['id'] for row in original]
    value=inspect(validate_project(project))
    room,street=value['scenes']
    assert value['declared'] and not value['modifies_prompts'] and not value['blocks_generation']
    assert rows(value)[a]['roles']['A']['level']=='shot'
    assert rows(value)[b]['roles']['A']['level']=='scene'
    assert rows(value)[d]['roles']['A']['level']=='project'
    assert rows(value)[a]['props']['key']['start']['holder']=='A'
    assert rows(value)[a]['props']['key']['end']['holder']=='B'
    assert rows(value)[b]['props']['key']['start']['holder']=='B'
    assert rows(value)[b]['props']['key']['source_shots']==[a]
    assert rows(value)[b]['props']['note']['start']['level']=='scene'
    assert rows(value)[d]['props']['key']['start']['holder']=='A' and rows(value)[d]['props']['key']['source_shots']==[]
    assert [item['state'] for item in room['coverage']]==['covered','covered','uncovered']
    assert street['coverage']==[]
    assert project['doc']['shots']==original
    assert all('舞台说明' not in row['simplePrompt'] for row in project['doc']['shots'])
    for key,prop in [(a,'key'),(b,'key'),(b,'note'),(c,'note'),(d,'key'),(d,'note')]:
        check(project,key,prop)
    store=ProjectStore(tmp_path/'user',tmp_path/'input')
    saved=store.save(project,0)
    assert inspect(ProjectStore(store.root.parent,store.input_root).load(saved['id']))==inspect(project)
    edited=deepcopy(project)
    edited['doc']['shots'][0]['simplePrompt']+='；手部特写'
    result=rows(inspect(edited))
    assert result[a]['props']['key']['review']==result[b]['props']['key']['review']=='stale'
    assert result[b]['props']['note']['review']==result[c]['props']['note']['review']=='reviewed'
    assert result[d]['props']['key']['review']==result[d]['props']['note']['review']=='reviewed'
    relabeled=deepcopy(project)
    relabeled['doc'][FIELD]['shots'][a]['role_overrides']['A']='开始戴回帽子'
    from_override=rows(inspect(relabeled))
    assert from_override[b]['props']['key']['review']=='stale'
    assert from_override[b]['props']['note']['review']=='reviewed'
    stale=rows(inspect(project))[b]['props']['key']['input_sha256']
    with pytest.raises(ValueError,match='依赖已变化'):
        confirm(edited,b,'key',stale)


def test_input_conflict_advisory_and_no_hidden_reassignment():
    project=fixture()
    first,second=[row['id'] for row in project['doc']['shots'][:2]]
    declared={'from':'B','to':'A'}
    project['doc'][FIELD]['shots'][first]['moves']['key']=declared
    outcome=inspect(validate_project(project))
    bad=rows(outcome)[first]['props']['key']
    assert bad['review']=='conflict' and bad['start']==bad['end'] and not outcome['blocks_generation']
    assert rows(outcome)[second]['props']['key']['start']['holder']=='A'
    assert bad['proposed_move']==project['doc'][FIELD]['shots'][first]['moves']['key']==declared
    with pytest.raises(ValueError,match='有冲突'):
        confirm(project,first,'key',bad['input_sha256'])


def test_remapped_ids_keep_declarations_but_do_not_inherit_attestation():
    project=fixture()
    a,b,c,d=[row['id'] for row in project['doc']['shots']]
    check(project,b,'key')
    ids={key:str(uuid4()) for key in (a,b,c,d)}
    for shot in project['doc']['shots']:
        shot['id']=ids[shot['id']]
    project['current']=ids[a]
    remap_shots(project,ids)
    output=rows(inspect(validate_project(project)))
    assert output[ids[b]]['props']['key']['source_shots']==[ids[a]]
    assert output[ids[b]]['props']['key']['review']=='stale'
    assert output[ids[d]]['props']['key']['start']['holder']=='A'


def test_scene_ledger_through_existing_radar_route_stays_draft_until_saved(tmp_path,monkeypatch):
    store=ProjectStore(tmp_path/'user',tmp_path/'input')
    authored=fixture()
    ledger=authored['doc'].pop(FIELD)
    # The general edit operation cannot silently turn input into a passed check.
    ledger['shots'][authored['current']]['reviewed']['key']='f'*64
    original=store.save(authored,0)
    app=routes_for(monkeypatch,store)
    base='/minimax_h3_t8/director'
    async def scenario():
        async with TestClient(TestServer(app)) as client:
            async def operation(project,op,value):
                req={'project':project,'base_sha256':sha(project),'shot_id':project['current'],'operation':op,'value':value}
                response=await client.post(base+'/radar/operate',json=req)
                assert response.status==200,await response.text()
                return await response.json()
            result=await operation(original,'continuity_update',ledger)
            assert not result['saved'] and not result['queued']
            assert result['project']['doc']['shots']==original['doc']['shots']
            assert result['project']['doc'][FIELD]['shots'][original['current']]['reviewed']=={}
            assert store.load(original['id'])==original
            watched=rows(result['scene_continuity'])[original['current']]['props']['key']
            updated=await operation(result['project'],'continuity_review',{
                'review_shot_id':original['current'],'prop':'key','input_sha256':watched['input_sha256']})
            assert rows(updated['scene_continuity'])[original['current']]['props']['key']['review']=='reviewed'
            assert not updated['saved'] and not updated['queued'] and store.load(original['id'])==original
            response=await client.post(base+'/projects/'+original['id'],json={'project':updated['project'],'expected_revision':original['revision']})
            assert response.status==200,await response.text()
            assert store.load(original['id'])['doc']==updated['project']['doc']
    asyncio.run(scenario())


@pytest.mark.parametrize('include_radar',[False,True])
def test_scene_declaration_survives_actual_portable_bundle_remap(tmp_path,include_radar):
    from h3_audio_t8_pkg.director_bundle import build_bundle, import_bundle, inspect_bundle, prepare_bundle

    store=ProjectStore(tmp_path/'user',tmp_path/'input')
    project=fixture()
    first,watch=[shot['id'] for shot in project['doc']['shots'][:2]]
    check(project,watch,'key')
    saved=store.save(project,0)
    output=tmp_path/'output'
    output.mkdir()
    plan=prepare_bundle(store,saved,[],output,include_results=False,include_radar=include_radar)
    assert plan['ready'],plan
    archive=build_bundle(store,saved['id'],plan['id'])
    fresh=ProjectStore(tmp_path/'fresh-user',tmp_path/'fresh-input')
    fresh_output=tmp_path/'fresh-output'
    fresh_output.mkdir()
    owner=str(uuid4())
    upload_id=upload(fresh,archive)
    assert inspect_bundle(fresh,upload_id)['ready']
    import_bundle(fresh,fresh_output,upload_id,owner)
    restored=fresh.load(owner)
    new_first,new_watch=[shot['id'] for shot in restored['doc']['shots'][:2]]
    assert (first,watch)!=(new_first,new_watch)
    assert restored['doc'][FIELD]['scenes'][0]['shots'][:2]==[new_first,new_watch]
    result=rows(inspect(restored))
    watched=result[new_watch]['props']['key']
    assert watched['start']['holder']=='B' and watched['source_shots']==[new_first]
    assert watched['review']==('stale' if include_radar else 'unchecked')


def _compiled_input(project):
    from h3_audio_t8_pkg.director_project import compile_project

    report = compile_project(project, shot_id=project['current'])
    assert report['ready'], report['errors']
    return report['shots'][0]


def _assert_changed_handover(project):
    a, b, _, d = [shot['id'] for shot in project['doc']['shots']]
    after = rows(inspect(validate_project(project)))
    assert after[a]['props']['key']['review'] == after[b]['props']['key']['review'] == 'stale'
    assert after[b]['props']['note']['review'] == after[d]['props']['key']['review'] == 'reviewed'
    old = project['doc'][FIELD]['shots'][a]['reviewed']['key']
    with pytest.raises(ValueError, match='依赖已变化'):
        confirm(project, a, 'key', old)


def _confirm_handover(project):
    a, b, _, d = [shot['id'] for shot in project['doc']['shots']]
    for uid, prop in [(a, 'key'), (b, 'key'), (b, 'note'), (d, 'key')]:
        check(project, uid, prop)


@pytest.mark.parametrize('change', ['manual', 'record', 'voice'])
def test_handover_tracks_execution_clock_and_selected_audio_not_display_duration(change):
    project = fixture()
    shot = project['doc']['shots'][0]
    if change != 'manual':
        audio = {'id': str(uuid4()), 'kind': 'audio', 'duration': 12, 'sha256': 'a'*64}
        project['assets'] = [audio]
        shot.update(audio=audio['id'], sound=change, start=1, end=5)
    _confirm_handover(project)
    original = _compiled_input(project)
    if change == 'manual':
        shot.update(manualDuration=5)
        assert _compiled_input(project)['time']['requested_seconds'] == 5 != original['time']['requested_seconds']
    else:
        shot.update(start=2, end=6)
        assert _compiled_input(project)['audio_selection'] != original['audio_selection']
    _assert_changed_handover(project)


def test_inactive_timing_fields_do_not_invalidate_a_check():
    project = fixture()
    shot = project['doc']['shots'][0]
    _confirm_handover(project)
    original = _compiled_input(project)
    shot.update(duration=5, start=1, end=3)
    assert _compiled_input(project)['time'] == original['time']
    assert rows(inspect(project))[shot['id']]['props']['key']['review'] == 'reviewed'


def test_unfinished_audio_range_is_inspectable_without_masking_the_compile_error():
    from h3_audio_t8_pkg.director_project import compile_project

    project = fixture()
    shot = project['doc']['shots'][0]
    audio = {'id': str(uuid4()), 'kind': 'audio', 'duration': 12, 'sha256': 'a'*64}
    project['assets'] = [audio]
    shot.update(audio=audio['id'], sound='record', start=1, end=5)
    _confirm_handover(project)
    shot['end'] = shot['start']
    _assert_changed_handover(project)
    result = compile_project(project, shot_id=shot['id'])
    assert not result['ready'] and any(item.get('field') == 'timing' for item in result['errors'])


@pytest.mark.parametrize('change', ['position', 'bytes', 'disable', 'endpoint'])
def test_handover_tracks_temporal_picture_roles_and_active_middle_keyframes(tmp_path, change):
    from test_director_d1 import asset
    from test_director_keyframes import draft, entry

    project = fixture()
    store = ProjectStore(tmp_path/'user', tmp_path/'input')
    project['assets'] = [asset(store, rgb=(i, 10, 20)) for i in (40, 80, 120)]
    first, middle, last = [a['id'] for a in project['assets']]
    shot = project['doc']['shots'][0]
    shot.update(mode='ends', first=first, last=last, middleKeyframes=draft([entry(middle)]))
    if change == 'endpoint':
        project['doc']['sharedRefs'] = [first, last]
    _confirm_handover(project)
    original = _compiled_input(project)
    item = shot['middleKeyframes']['items'][0]
    if change == 'position':
        item['position'] = 75
    elif change == 'bytes':
        project['assets'][1]['sha256'] = 'b'*64
    elif change == 'disable':
        item['enabled'] = False
    else:
        shot.update(first=last, last=first)
    edited = _compiled_input(project)
    assert (edited['middle_keyframes'], edited['media_map']) != (original['middle_keyframes'], original['media_map'])
    _assert_changed_handover(project)
    if change == 'disable':
        _confirm_handover(project)
        item['position'] = 30
        assert rows(inspect(project))[shot['id']]['props']['key']['review'] == 'reviewed'


def test_handover_tracks_only_adopted_candidate_and_keeps_authored_text():
    from h3_audio_t8_pkg.director_radar import apply_operation
    from test_director_radar import accept

    project = fixture()
    sid = project['current']
    original = _compiled_input(project)['local_prompt']
    _confirm_handover(project)
    project = apply_operation(project, sid, 'intent_update', {'text': '改递出信封', 'reason': '修订道具', 'dependencies': []})
    pending = apply_operation(project, sid, 'candidate_create', {})
    assert rows(inspect(pending))[sid]['props']['key']['review'] == 'reviewed'
    adopted = accept(pending, sid)
    assert _compiled_input(adopted)['local_prompt'] != original
    _assert_changed_handover(adopted)
    reverted = apply_operation(adopted, sid, 'candidate_revert', {})
    assert _compiled_input(reverted)['local_prompt'] == original
    assert rows(inspect(reverted))[sid]['props']['key']['review'] == 'reviewed'
