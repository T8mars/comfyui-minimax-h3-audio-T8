"""Verified film/source binding for independent rhythm cut drafts."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .director_dialogue import _pcm
from .director_film import film_media, load_film
from .director_project import canonical, contained, file_sha, identity, sha, validate_project
from .director_rhythm import change_cut, make_cut_draft, music_bars, music_beats, speech_pauses, to_frames


FIELD = 'rhythmCutDraft'
SCHEMA = 't8.director.rhythm_cut_draft.v1'
EDIT_FPS = 24
_HEX = re.compile(r'^[0-9a-f]{64}$')
_CLOCK_FIELDS = {'sample_rate','channels','samples','first_time','end_time','pcm_sha256'}
_CUT_KEYS = {'fps','positions','source_positions','markers','locked','snap'}


def _keys(item, expected):
    if not isinstance(item,dict) or set(item)!=set(expected):
        raise ValueError('节奏草稿字段不完整或包含未声明字段')


def _fraction(item, *, signed=False):
    _keys(item,('num','den'))
    n,d=item['num'],item['den']
    if (type(n) is not int or type(d) is not int or not (-(2**53-1) if signed else 0)<=n<=2**53-1
            or not 1<=d<=2**31):
        raise ValueError('时钟分数无效')
    return Fraction(n,d)


def _wire(number):
    return {'num':number.numerator,'den':number.denominator}


def _digest(value):
    if not isinstance(value,str) or not _HEX.fullmatch(value):
        raise ValueError('节奏草稿的源文件摘要无效')


def _stamp(draft):
    copy = {key:value for key,value in draft.items() if key!='sha256'}
    return {**copy,'sha256':sha(copy)}


def _basis(film):
    rows=[]
    for part in film['entries']:
        rate = Fraction(str(part['media']['fps'])).limit_denominator(100_000)
        rows.append({key:part[key] for key in ('shot_id','version_id','media_sha256','in_frame','out_frame')}|{'fps':_wire(rate)})
    return rows


def _bounds(rows):
    if not isinstance(rows,list) or not rows:
        raise ValueError('需要至少一个采用镜头的整片')
    taken=set()
    elapsed=Fraction(0)
    edges=[0]
    times=[_wire(elapsed)]
    for row in rows:
        _keys(row,('shot_id','version_id','media_sha256','in_frame','out_frame','fps'))
        sid=identity(row['shot_id'])
        low,high=row['in_frame'],row['out_frame']
        fps=_fraction(row['fps'])
        if (sid in taken or not isinstance(row['version_id'],str) or not row['version_id']
                or type(low) is not int or type(high) is not int or not 0<=low<high<=2**53-1 or fps<=0):
            raise ValueError('采用镜头重复、范围无效或缺少帧率')
        _digest(row['media_sha256'])
        taken.add(sid)
        elapsed+=(high-low)/fps
        times.append(_wire(elapsed))
        edges.append(round(elapsed*EDIT_FPS))
    if any(a>=b for a,b in zip(edges,edges[1:])):
        raise ValueError('采用范围在 24fps 草稿刻度上重叠；原片不作修改')
    return edges,times


def _clock(reference):
    _keys(reference,('asset_id','asset_sha256','offset_frames','decoded'))
    identity(reference['asset_id'])
    _digest(reference['asset_sha256'])
    offset=reference['offset_frames']
    if type(offset) is not int or not -24*86400<=offset<=24*86400:
        raise ValueError('音轨起点偏移须为 ±24 小时内的整数帧')
    decoded=reference['decoded']
    _keys(decoded,_CLOCK_FIELDS)
    rate=decoded['sample_rate']
    if (type(rate) is not int or not 8000<=rate<=192000 or type(decoded['channels']) is not int
            or not 1<=decoded['channels']<=8 or type(decoded['samples']) is not int or decoded['samples']<1
            or _fraction(decoded['end_time'],signed=True)<=_fraction(decoded['first_time'],signed=True)):
        raise ValueError('已解码音轨的声道、采样数或 PTS 无效')
    _digest(decoded['pcm_sha256'])
    return rate,offset


def _beat_list(markers,track):
    if not isinstance(markers,list) or len(markers)>20_000:
        raise ValueError('拍点建议超过文档容量，请分段分析')
    for beat in markers:
        expected={'sample','kind','source'} if track is None else {'sample','kind','source','strength_ppm'}
        _keys(beat,expected)
        if type(beat['sample']) is not int or beat['sample']<0:
            raise ValueError('拍点样本坐标无效')
        if track is None:
            if beat['kind']!='beat' or beat['source']!='manual_frame':
                raise ValueError('手标拍点不冒充采样检测结果')
        elif (beat['sample']>=track['decoded']['samples'] or beat['kind'] not in ('beat','accent')
                or beat['source']!='detected_transient' or type(beat['strength_ppm']) is not int or not 0<=beat['strength_ppm']<=1_000_000):
            raise ValueError('实测拍点超出源音轨或强度无效')
    positions=[row['sample'] for row in markers]
    if positions!=sorted(set(positions)):
        raise ValueError('拍点须严格递增，不能重复')


def _pause_list(markers,track):
    if not isinstance(markers,list) or len(markers)>20_000 or (markers and track is None):
        raise ValueError('对白停顿须绑定真实且独立的对白音轨')
    end=0
    for item in markers:
        _keys(item,('sample','start_sample','end_sample','kind','source'))
        sample,a,b=(item[k] for k in ('sample','start_sample','end_sample'))
        if (any(type(t) is not int for t in (sample,a,b)) or not end<=a<sample<b<=track['decoded']['samples']
                or sample!=(a+b)//2 or item['kind']!='pause' or item['source']!='dialogue_track_quiet_interval'):
            raise ValueError('对白停顿在源采样时钟上无效')
        end=b


def _marks(draft,last):
    music,speech=draft['tracks']['music'],draft['tracks']['dialogue']
    rate,off=_clock(music) if music is not None else (EDIT_FPS,0)
    candidates=to_frames([*draft['beats'],*music_bars(draft['beats'],draft['bars'])],rate,offset_frames=off)
    if speech is not None:
        rate,off=_clock(speech)
        candidates.extend(to_frames(draft['pauses'],rate,offset_frames=off))
    return sorted((row for row in candidates if 0<=row['frame']<=last),key=lambda row:(row['frame'],row['kind'],row['sample']))


def validate_draft(draft):
    _keys(draft,('schema','basis','exact_boundaries','tracks','beats','pauses','bars','cut','sha256'))
    if draft['schema']!=SCHEMA or len(canonical(draft).encode('utf-8'))>1024**2:
        raise ValueError('节奏草稿版本不明或超过 1 MiB')
    _digest(draft['sha256'])
    if _stamp(draft)['sha256']!=draft['sha256']:
        raise ValueError('节奏草稿摘要与内容不一致，请重新核对')
    edges,exact=_bounds(draft['basis'])
    if draft['exact_boundaries']!=exact:
        raise ValueError('整片原始时间分数不可更改')
    tracks=draft['tracks']
    _keys(tracks,('music','dialogue'))
    for ref in tracks.values():
        if ref is not None:
            _clock(ref)
    _beat_list(draft['beats'],tracks['music'])
    if tracks['music'] is None and any(row['sample'] > edges[-1] for row in draft['beats']):
        raise ValueError('手标拍点须位于原整片剪辑帧范围内')
    _pause_list(draft['pauses'],tracks['dialogue'])
    cut=draft['cut']
    _keys(cut,_CUT_KEYS)
    if (type(cut['fps']) is not int or cut['fps']!=EDIT_FPS or cut['source_positions']!=edges
            or cut['markers']!=_marks(draft,edges[-1]) or type(cut['snap']) is not bool
            or not isinstance(cut['locked'],list) or len(cut['locked'])!=len(edges)-1
            or any(type(value) is not bool for value in cut['locked'])):
        raise ValueError('草稿轨道或锁定设置与源时间线不一致')
    positions=cut['positions']
    if (not isinstance(positions,list) or len(positions)!=len(edges) or any(type(value) is not int for value in positions)
            or positions[0]!=0 or positions[-1]!=edges[-1] or any(a>=b for a,b in zip(positions,positions[1:]))):
        raise ValueError('草稿切点不得跨越相邻镜头或改动整片首尾')
    return draft


def _check_assets(store,project,draft):
    music, dialogue = draft['tracks']['music'], draft['tracks']['dialogue']
    if music is not None and dialogue is not None:
        # Container tags, start PTS and chosen offsets can differ for the
        # same recording. Check on analysis, restore and subsequent edits.
        fields = ('sample_rate', 'channels', 'samples', 'pcm_sha256')
        if (music['asset_sha256'] == dialogue['asset_sha256']
                or all(music['decoded'][k] == dialogue['decoded'][k] for k in fields)):
            raise ValueError('音乐与对白为同一音轨；不能把音乐停顿当作独立对白停顿')
    assets={row['id']:row for row in project['assets']}
    for binding in draft['tracks'].values():
        if binding is not None:
            reg=store.asset(binding['asset_id'],verify=True)
            if (binding['asset_sha256']!=reg['sha256'] or assets.get(reg['id'],{}).get('sha256')!=reg['sha256']
                    or reg['kind'] not in ('audio','video') or not reg.get('has_audio')):
                raise ValueError('草稿绑定的音轨已经变化或不是当前项目音轨')


def _track(store,project,value,path,role):
    if value is None:
        return None,[]
    _keys(value,('asset_id','offset_frames'))
    uid=identity(value['asset_id'])
    declared=next((row for row in project['assets'] if row['id']==uid),None)
    reg=store.asset(uid,verify=True)
    if declared is None or declared.get('sha256')!=reg['sha256'] or reg['kind'] not in ('audio','video') or not reg.get('has_audio'):
        raise ValueError('请选择已登记且字节核对通过的项目音轨')
    source=contained(store.input_root,reg['server_path'])
    pcm,meta=_pcm(source,path)
    if file_sha(source)!=reg['sha256']:
        raise ValueError('分析期间音轨发生变化，没有登记节奏切点')
    reference={**value,'asset_sha256':reg['sha256'],'decoded':{k:meta[k] for k in _CLOCK_FIELDS}}
    rate,_=_clock(reference)
    array=pcm['waveform'][0].numpy()
    return reference,(music_beats(array,rate) if role=='music' else speech_pauses(array,rate))


def _analyze(store,project,basis,value):
    _keys(value,('music','dialogue','manual'))
    positions,exact=_bounds(basis)
    manual=value['manual']
    if (not isinstance(manual,list) or any(type(i) is not int or not 0<=i<=positions[-1] for i in manual)
            or manual!=sorted(set(manual)) or (manual and value['music'] is not None)):
        raise ValueError('请选音乐轨或按顺序手标拍点，不能混用两种节奏源')
    if not manual and value['music'] is None and value['dialogue'] is None:
        raise ValueError('请选择音乐／对白轨，或提供手标拍点')
    with TemporaryDirectory(prefix='director-rhythm-') as raw:
        root=Path(raw)
        music,beats=_track(store,project,value['music'],root/'music.npy','music')
        dialogue,pauses=_track(store,project,value['dialogue'],root/'dialogue.npy','dialogue')
    if manual:
        beats=[{'sample':i,'kind':'beat','source':'manual_frame'} for i in manual]
    draft={'schema':SCHEMA,'basis':basis,'exact_boundaries':exact,'tracks':{'music':music,'dialogue':dialogue},
           'beats':beats,'pauses':pauses,'bars':[]}
    draft['cut']=make_cut_draft(positions,_marks(draft,positions[-1]))
    return validate_draft(_stamp(draft))


def _edit(draft,command):
    if not isinstance(command,dict) or not isinstance(command.get('op'),str):
        raise ValueError('未知节奏调整')
    result=deepcopy(draft)
    cut=result['cut']
    op=command['op']
    if op=='move':
        _keys(command,('op','index','frame'))
        result['cut']=change_cut(cut,command['index'],command['frame'])
    elif op=='lock':
        _keys(command,('op','shot_index','locked'))
        index=command['shot_index']
        if type(index) is not int or not 0<=index<len(cut['locked']) or type(command['locked']) is not bool:
            raise ValueError('请选择要锁定的镜头')
        cut['locked'][index]=command['locked']
    elif op=='snap':
        _keys(command,('op','enabled'))
        if type(command['enabled']) is not bool:
            raise ValueError('吸附开关无效')
        cut['snap']=command['enabled']
    elif op=='bars':
        _keys(command,('op','anchors'))
        result['bars']=deepcopy(command['anchors'])
        cut['markers']=_marks(result,cut['source_positions'][-1])
    else:
        raise ValueError('未知节奏调整')
    return validate_draft(_stamp(result))


def operate(store,owner,film_id,body):
    _keys(body,('project','film_sha256','action','value'))
    project=validate_project(body['project'])
    film=load_film(store,owner,film_id)
    if project['id']!=owner or film['sha256']!=body['film_sha256']:
        raise ValueError('固定画面或工程已变化，没有变更节奏草稿')
    basis=_basis(film)
    current=project['doc']['shots']
    if len(current)!=len(basis) or any(shot['id']!=entry['shot_id']
            or shot.get('adoptedResultId')!=entry['version_id']
            or (shot.get('filmTrim') or {'in_frame':0,'out_frame':raw['media']['frames']})
                != {k:entry[k] for k in ('in_frame','out_frame')}
            for shot,entry,raw in zip(current,basis,film['entries'])):
        raise ValueError('当前镜头顺序、采用版本或范围与固定画面不同')
    action,value=body['action'],body['value']
    if action in ('analyze','restore'):
        for index in range(len(basis)):
            film_media(store,owner,film_id,index)
    if action=='analyze':
        draft=_analyze(store,project,basis,value)
    elif action=='restore':
        if value is not None:
            raise ValueError('重开节奏草稿只读当前工程')
        draft=project['doc'].get(FIELD)
        if draft is not None and draft['basis']!=basis:
            return {'draft':draft,'status':'stale','saved':False,'queued':False,'timing_changed':False}
    elif action=='edit':
        _keys(value,('draft','command'))
        previous=validate_draft(value['draft'])
        if previous['basis']!=basis:
            raise ValueError('原草稿对应另一套采用画面，不能套用到当前整片')
        draft=_edit(previous,value['command'])
    else:
        raise ValueError('未知节奏操作')
    if draft is not None:
        _check_assets(store,project,draft)
    return {'draft':draft,'status':'current' if draft is not None else 'empty','saved':False,'queued':False,'timing_changed':False}


def remap_draft(project,asset_map,shot_map,result_rows):
    draft=project['doc'].get(FIELD)
    if draft is None:
        return
    by_shot={row['shot_id']:row for row in result_rows}
    current={shot['id']:shot for shot in project['doc']['shots']}
    for entry in draft['basis']:
        previous=entry['shot_id']
        entry['shot_id']=shot_map.get(previous,previous)
        imported=by_shot.get(previous)
        if imported is not None and imported['sha256']==entry['media_sha256'] and imported['version_id']==entry['version_id']:
            entry['version_id']=current[entry['shot_id']]['adoptedResultId']
    for reference in draft['tracks'].values():
        if reference is not None:
            old=reference['asset_id']
            reference['asset_id']=asset_map.get(old,old)
    project['doc'][FIELD]=validate_draft(_stamp(draft))
