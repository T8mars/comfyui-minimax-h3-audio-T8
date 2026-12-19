"""Advisory scene scopes for the Director's existing continuity ledger.

The document extension does not create evidence or patch dialogue, and checks
are tied to an explicit prop and the actual shot drafts it consumes.
"""
from copy import deepcopy
import re

from .director_keyframes import FIELD as KEYFRAMES, portable_keyframes, shot_clock
from .director_project import canonical, identity, sha


FIELD = 'sceneContinuity'
_KEY = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$')
_SHA = re.compile(r'^[0-9a-f]{64}$')


def empty():
    return {'version':1,'roles':{},'props':{},'scenes':[],'shots':{}}


def _text(value):
    return isinstance(value,str) and 0<len(value.strip())<=4096 and len(value)<=4096 and '\x00' not in value


def _mapping(value, limit, key=_KEY):
    if not isinstance(value,dict) or len(value)>limit or any(not isinstance(name,str) or not key.fullmatch(name) for name in value):
        raise ValueError('连续性 ID 不能为空、重复或超出登记范围')
    return value


def _keys(value, keys):
    if not isinstance(value,dict) or set(value)!=set(keys.split()):
        raise ValueError('场次连续性缺少声明字段或包含未声明字段')


def _ids(value, limit=1000):
    if not isinstance(value,list) or len(value)>limit:
        raise ValueError('场次镜头选择必须为显式列表')
    distinct = {identity(row) for row in value}
    if len(distinct)!=len(value):
        raise ValueError('场次镜头不能重复')
    return distinct


def validate_ledger(ledger):
    _keys(ledger,'version roles props scenes shots')
    if type(ledger['version']) is not int or ledger['version']!=1 or len(canonical(ledger).encode('utf-8'))>1024**2:
        raise ValueError('未知场次连续性版本或文档超过 1 MiB')
    roles = _mapping(ledger['roles'],200)
    props = _mapping(ledger['props'],250)
    if any(not _text(val) for val in roles.values()):
        raise ValueError('角色名称必须为文字')
    def holder(value):
        return value is None or (isinstance(value,str) and value in roles)
    for prop in props.values():
        _keys(prop,'name holder')
        if not _text(prop['name']) or not holder(prop['holder']):
            raise ValueError('道具名称或持有人没有明确登记')
    scenes = ledger['scenes']
    if not isinstance(scenes,list) or len(scenes)>200:
        raise ValueError('场次列表无效')
    scene_ids,assigned = set(),{}
    for scene in scenes:
        _keys(scene,'id name shots role_overrides prop_start beats')
        key = identity(scene['id'])
        if key in scene_ids or not _text(scene['name']):
            raise ValueError('场次名称或 ID 无效')
        scene_ids.add(key)
        members = _ids(scene['shots'])
        if members.intersection(assigned):
            raise ValueError('同一镜头只能属于一个场次')
        for uid in members:
            assigned[uid] = scene
        for tag,value in _mapping(scene['role_overrides'],200).items():
            if tag not in roles or not _text(value):
                raise ValueError('场次只能覆盖已登记角色')
        for tag,value in _mapping(scene['prop_start'],250).items():
            if tag not in props or not holder(value):
                raise ValueError('场次起始道具使用未知道具或角色')
        if any(not _text(value) for value in _mapping(scene['beats'],250).values()):
            raise ValueError('动作节拍必须为可见动作文字，不是对白')
    if not isinstance(ledger['shots'],dict) or len(ledger['shots'])>1000:
        raise ValueError('本镜连续性声明超出登记范围')
    for uid,row in ledger['shots'].items():
        identity(uid)
        _keys(row,'role_overrides moves watch beats reviewed')
        for tag,value in _mapping(row['role_overrides'],200).items():
            if tag not in roles or not _text(value):
                raise ValueError('本镜只能覆盖已登记角色')
        for key,move in _mapping(row['moves'],250).items():
            _keys(move,'from to')
            if key not in props or not holder(move['from']) or not holder(move['to']) or move['from']==move['to']:
                raise ValueError('道具转移必须指定不同的原、新持有人；空值表示未绑定持有人')
        for field,valid in (('watch',props),('beats',assigned.get(uid,{}).get('beats',{}))):
            values = row[field]
            if (not isinstance(values,list) or any(not isinstance(item,str) or item not in valid for item in values)
                    or len(set(values))!=len(values)):
                raise ValueError('本镜引用了未登记、重复或其它场次的道具/节拍')
        if any(key not in props or not isinstance(value,str) or not _SHA.fullmatch(value)
               for key,value in _mapping(row['reviewed'],250).items()):
            raise ValueError('核对记录必须绑定到本工程实际道具和输入摘要')
    return ledger


def _draft_key(doc,shot,assets):
    is_advanced = shot['writingMode']=='advanced'
    # Match the active author text and exact shot evidence/adoption identity;
    # a title, revision counter or an inactive draft doesn't certify a change.
    first = shot.get('first') if shot['mode'] in ('first','ends') else None
    last = shot.get('last') if shot['mode']=='ends' else None
    audio = shot.get('audio') if shot['sound']!='native' else None
    refs = [*doc['sharedRefs'], *(shot['refs'] if shot['mode']!='text' else []), first, last, audio]
    try:
        duration = shot_clock(shot)['requested_seconds']
    except (ValueError, OverflowError):
        # Unfinished or invalid timing must remain inspectable. The compiler
        # reports the concrete timing error, not this advisory ledger.
        duration = {'invalid': True, 'auto': shot['autoDuration'], 'manual': shot['manualDuration']}
    decision = shot.get('sourceEvidence',{})
    inputs = {'id':shot['id'],'global':doc['global'],'mode':shot['mode'],'sound':shot['sound'],
        'active_text':shot['prompt' if is_advanced else 'simplePrompt'],
        'events':shot['events'] if is_advanced else [],
        'duration':duration,'trim':shot.get('filmTrim'),'take':shot.get('adoptedResultId'),
        'evidence':decision.get('packet',{}).get('sha256'), 'review':decision.get('review')}
    candidate = shot.get('promptCandidate')
    if candidate and candidate['active']:
        inputs['adopted_text'] = candidate['text_sha256']
    if audio:
        inputs['audio_selection'] = [audio, shot['start'], shot['end']]
    # A shared reference can double as an endpoint. A de-duplicated list of
    # hashes alone cannot tell which image starts or ends the shot.
    if first or last:
        inputs['endpoints'] = [first, last]
    keyframes = shot.get(KEYFRAMES)
    if keyframes:
        active = [item for item in keyframes['items'] if item.get('enabled', True)]
        if active:
            inputs[KEYFRAMES] = portable_keyframes({**keyframes, 'items': active})
            refs.extend(item.get('asset_id') for item in active)
    inputs['assets'] = [[ref, assets.get(ref)] for ref in dict.fromkeys(refs) if ref is not None]
    return sha(inputs)


def inspect(project, ledger=None):
    doc = project['doc']
    ledger = validate_ledger(doc.get(FIELD,empty()) if ledger is None else ledger)
    active = {shot['id']:shot for shot in doc['shots']}
    assets = {row['id']:row.get('sha256') for row in project['assets']}
    enrolled = {uid for scene in ledger['scenes'] for uid in scene['shots']}
    result = {'declared':True,'modifies_prompts':False,'blocks_generation':False,'scenes':[],'unassigned':[],'orphan_shots':sorted((enrolled|ledger['shots'].keys())-active.keys())}
    defaults = {'role_overrides':{},'moves':{},'watch':[],'beats':[],'reviewed':{}}
    for scene in ledger['scenes']:
        uid = scene['id']
        roles = {key:{'value':val,'level':'project'} for key,val in ledger['roles'].items()}
        roles.update({key:{'value':val,'level':'scene','scene_id':uid} for key,val in scene['role_overrides'].items()})
        props = {key:{'name':data['name'],'holder':data['holder'],'level':'project'} for key,data in ledger['props'].items()}
        for key,holder in scene['prop_start'].items():
            props[key].update(holder=holder,level='scene',scene_id=uid)
        members = set(scene['shots'])
        traces = {key:[] for key in props}
        covered = {key:[] for key in scene['beats']}
        shots = []
        for shot in doc['shots']:
            sid = shot['id']
            if sid not in members:
                continue
            row = ledger['shots'].get(sid,defaults)
            scope_roles = {**roles,**{key:{'value':val,'level':'shot','shot_id':sid} for key,val in row['role_overrides'].items()}}
            for beat in row['beats']:
                covered[beat].append(sid)
            uses = dict.fromkeys([*row['watch'],*row['moves']])
            draft = _draft_key(doc,shot,assets) if uses else None
            watched = {}
            for key in uses:
                beginning = deepcopy(props[key])
                requested = deepcopy(row['moves'].get(key))
                before = deepcopy(traces[key])
                conflict = requested is not None and requested['from']!=beginning['holder']
                participants = {beginning['holder'],*(requested.values() if requested else ())}
                context = {key:scope_roles[key] for key in participants if key is not None}
                fingerprint = sha({'scene':uid,'prop':key,'start':beginning,'draft':draft,'requested':requested,'trace':before,'participants':context})
                if requested is not None:
                    traces[key].append({'shot_id':sid,'input_sha256':fingerprint,'conflict':conflict})
                    if not conflict:
                        props[key] = {'name':beginning['name'],'holder':requested['to'],'level':'shot','shot_id':sid}
                confirmation = row['reviewed'].get(key)
                state = 'conflict' if conflict else 'unchecked' if confirmation is None else 'reviewed' if confirmation==fingerprint else 'stale'
                watched[key] = {'start':beginning,'end':deepcopy(props[key]),'review':state,
                    'input_sha256':fingerprint,'source_shots':[edge['shot_id'] for edge in before],'proposed_move':requested}
            shots.append({'shot_id':sid,'roles':scope_roles,'props':watched,'declared_beats':list(row['beats'])})
        result['scenes'].append({'id':uid,'name':scene['name'],'roles':roles,'shots':shots,'end_props':props,
            'coverage':[{'id':key,'text':text,'shot_ids':covered[key],'state':'covered' if covered[key] else 'uncovered'}
                        for key,text in sorted(scene['beats'].items())]})
    result['unassigned'] = [sid for sid in active if sid not in enrolled]
    return result


def confirm(project, shot_id, prop, fingerprint):
    ledger = deepcopy(project['doc'].get(FIELD,empty()))
    report = inspect(project,ledger)
    match = next((row['props'].get(prop) for scene in report['scenes'] for row in scene['shots'] if row['shot_id']==shot_id),None)
    if not match or match['input_sha256']!=fingerprint or match['review']=='conflict':
        raise ValueError('本镜依赖已变化、未登记或有冲突，请重新核对；不代替用户选择')
    ledger['shots'][shot_id]['reviewed'][prop] = fingerprint
    return ledger


def remap_shots(project, shot_map):
    ledger = project['doc'].get(FIELD)
    if ledger is None:
        return
    for scene in ledger['scenes']:
        scene['shots'] = [shot_map.get(uid,uid) for uid in scene['shots']]
    ledger['shots'] = {shot_map.get(uid,uid):row for uid,row in ledger['shots'].items()}
