"""Frozen audio source and render receipts for Director waveform editing."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading

import numpy as np

from .director_film import film_media, load_film
from .director_media import run_media
from .director_mix_pcm import FPS, HOP, RATE, ROLES, defaults, fields, peaks, render_wav
from .director_project import atomic_json, contained, file_sha, identity, sha, validate_project
from .ffmpeg_utils import resolve_ffmpeg


ANALYSIS_SCHEMA = 't8.director.mix_analysis.v1'
RENDER_SCHEMA = 't8.director.mix_render.v1'
PCM_POLICY = 'continuous_decoded_samples_stereo_48k_s16le_v3'
_HEX = re.compile(r'^[0-9a-f]{64}$')
_CACHE_LOCK = threading.RLock()
_PCM_BYTES = 4


def _sealed(value):
    body = {key:data for key,data in value.items() if key!='sha256'}
    return {**body, 'sha256':sha(body)}


def _load(path):
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict) or not isinstance(value.get('sha256'),str) or value['sha256']!=_sealed(value)['sha256']:
        raise ValueError('混音回执与 SHA 不一致')
    return value


def _cache(store,key,suffix):
    if not isinstance(key,str) or not _HEX.fullmatch(key):
        raise ValueError('固定 PCM 缺少完整缓存摘要')
    return contained(store.root,f'mix_sources/{key}.{suffix}')


def _wave_info(path):
    with _mapped(path) as pcm:
        return {'samples':len(pcm),'waveform':peaks(pcm)}


@contextmanager
def _mapped(path):
    samples, leftover = divmod(path.stat().st_size,_PCM_BYTES)
    if leftover or samples < 1:
        raise ValueError('已解码音源没有完整的 PCM 样本')
    pcm = np.memmap(path,dtype='<i2',mode='r',shape=(samples,2))
    try:
        yield pcm
    finally:
        pcm._mmap.close()


def _verified_pcm(store, receipt):
    path = _cache(store,receipt['key'],'s16')
    if not path.is_file() or path.stat().st_size!=receipt['samples']*_PCM_BYTES or file_sha(path)!=receipt['pcm_sha256']:
        raise ValueError('固定混音音源缺失或已改变；没有重新解码或替换')
    return path


def _publish_audio(staged, target, index, row, digest):
    """Called under _CACHE_LOCK. A failed receipt must not block every retry."""
    before = staged.stat()
    if target.exists() or index.exists():
        raise FileExistsError('固定音源或试听已存在，不覆盖')
    staged.replace(target)
    try:
        atomic_json(index,row)
    except OSError:
        # Only undo our own uncommitted bytes, never a changed or sealed file.
        if (not index.exists() and target.is_file()
                and os.path.samestat(before,target.stat()) and file_sha(target)==digest):
            target.unlink()
        raise


def _pcm_cache(store, key, provenance, build):
    index, target = (_cache(store,key,ext) for ext in ('json','s16'))
    with _CACHE_LOCK:
        if index.is_file():
            record = _load(index)
            if record['key']!=key or record['provenance']!=provenance:
                raise ValueError('固定音源与缓存身份不一致')
            _verified_pcm(store,record)
            return record
        if target.exists():
            raise ValueError('检测到中断的固定音源；保留原文件，不覆盖')
        target.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='pcm-',dir=target.parent) as raw:
            work = Path(raw)
            candidate = work/'source.s16'
            clock = build(candidate,work/'decode.log')
            record = _sealed({'schema':'t8.director.mix_source.v1','key':key,'provenance':provenance,
                              **_wave_info(candidate),'rate':RATE,'channels':2,'clock':clock,
                              'pcm_sha256':file_sha(candidate)})
            _publish_audio(candidate,target,index,record,record['pcm_sha256'])
        return record


def _decode_source(store, path, digest, executable):
    from .director_film_export import _run

    provenance = {'source_sha256':digest, 'policy':PCM_POLICY}

    def build(candidate, log):
        audio = run_media('mix_pcm_clock',path)
        _run([executable,'-hide_banner','-loglevel','error','-nostdin','-n','-threads','1','-i',str(path),
              '-map','0:a:0','-filter_threads','1','-ar',str(RATE),'-ac','2','-c:a','pcm_s16le','-f','s16le',str(candidate)],log)
        if file_sha(path)!=digest:
            raise ValueError('音源在解码时改变，没有登记固定 PCM')
        actual,rem=divmod(candidate.stat().st_size,_PCM_BYTES)
        expected=Fraction(audio['samples']*RATE,audio['sample_rate'])
        if rem or abs(actual-expected)>1 or (audio['sample_rate']==RATE and actual!=audio['samples']):
            raise ValueError('统一试听格式后音轨的样本数无法核对，未暗中改时钟')
        return audio

    record = _pcm_cache(store,sha(provenance),provenance,build)
    if file_sha(path)!=digest:
        raise ValueError('选定音源已变化，没有采用其它文件')
    return record


def _zeros(stream,samples):
    block = bytes(RATE*_PCM_BYTES)
    while samples:
        count = min(RATE,samples)
        stream.write(block[:count*_PCM_BYTES])
        samples -= count


def _original(store, manifest, executable):
    images = manifest['entries']
    basis = [{key:row[key] for key in ('media_sha256','in_frame','out_frame')} for row in images]
    paths = [film_media(store,manifest['project_id'],manifest['id'],i) for i in range(len(images))]
    provenance = {'policy':'original_adopted_pcm_windows_24fps_v1','decode_policy':PCM_POLICY,'cuts':basis}

    def build(candidate, _log):
        clock = []
        with candidate.open('xb') as out:
            for path,entry in zip(paths,images,strict=True):
                proof = run_media('external',path)
                actual = proof['decoded_clock']
                if (actual['video']['fps']!={'num':FPS,'den':1} or not actual['zero_origin_film_compatible']
                        or proof['media']!=entry['media'] or file_sha(path)!=entry['media_sha256']):
                    raise ValueError('实际采用成片不是零起点的 24fps 恒定帧率音画，未暗中修改时钟')
                start,end = entry['in_frame']*HOP,entry['out_frame']*HOP
                written = 0
                receipt = None
                if actual['audio'] is not None:
                    receipt = _decode_source(store,path,entry['media_sha256'],executable)
                    pcm = _verified_pcm(store,receipt)
                    available = max(0,min(end,receipt['samples'])-start)
                    with pcm.open('rb') as source:
                        source.seek(start*_PCM_BYTES)
                        while written < available:
                            count = min(RATE,available-written)
                            chunk = source.read(count*_PCM_BYTES)
                            if len(chunk)!=count*_PCM_BYTES:
                                raise ValueError('读取冻结 PCM 时文件长度改变')
                            out.write(chunk)
                            written += count
                    if file_sha(pcm)!=receipt['pcm_sha256']:
                        raise ValueError('冻结原声窗口读入期间发生变化')
                _zeros(out,end-start-written)
                clock.append({'source_frames':[entry['in_frame'],entry['out_frame']],
                              'source_sha256':entry['media_sha256'],'source_pcm_sha256':receipt['pcm_sha256'] if receipt else None,
                              'samples':written,'silent_samples':end-start-written})
        return clock

    return _pcm_cache(store,sha(provenance),provenance,build)


def _analysis_path(store, owner, operation_id):
    return contained(store.root,f'mix_analyses/{identity(owner)}/{identity(operation_id)}.json')


def _render_paths(store, owner, analysis_id, render_id):
    prefix = f'mix_renders/{identity(owner)}/{identity(analysis_id)}/{identity(render_id)}'
    return (contained(store.root,prefix+'.json'),contained(store.root,prefix+'.wav'))


def analysis(store, owner, film_id, analysis_id):
    row = _load(_analysis_path(store,owner,analysis_id))
    movie = load_film(store,owner,film_id)
    if (row.get('schema')!=ANALYSIS_SCHEMA or row.get('id')!=analysis_id or row.get('owner')!=owner
            or row['film_sha256']!=movie['sha256'] or row['film_id']!=film_id):
        raise ValueError('波形对应不同工程或采用范围；重新准备当前冻结整片')
    return row


def prepare(store,owner,film_id,analysis_id,value):
    fields(value,('project','film_sha256','dialogue_asset','music_asset'))
    manifest = load_film(store,owner,film_id)
    project = validate_project(value['project'])
    if (project['id']!=owner or manifest['sha256']!=value['film_sha256'] or len(project['doc']['shots'])!=len(manifest['entries'])
            or any(shot['id']!=entry['shot_id'] or shot.get('adoptedResultId')!=entry['version_id']
                   or (shot.get('filmTrim') or {'in_frame':0,'out_frame':entry['media']['frames']})
                      != {key:entry[key] for key in ('in_frame','out_frame')}
                   for shot,entry in zip(project['doc']['shots'],manifest['entries']))):
        raise ValueError('工程、采用版本或取用范围已变化，请重新准备整片')
    if any(row['media']['fps']!=FPS for row in manifest['entries']):
        raise ValueError('音轨编辑使用精确 24fps 冻结时间线，不会擅自改变其它成片帧率')
    cursor = 0
    cuts = [0]
    for row in manifest['entries']:
        cursor += row['out_frame']-row['in_frame']
        cuts.append(cursor)
    # A single fixed WAV has a format limit, independent of input media sizes.
    if not 1<=cursor*HOP<=(0xFFFFFFFF-36)//_PCM_BYTES:
        raise ValueError('整片 PCM 超出标准 WAV 容量，请按段混音')
    declared = {row['id']:row for row in project['assets']}
    bound = {}
    for role in ('dialogue','music'):
        uid = value[role+'_asset']
        if uid is None:
            continue
        uid = identity(uid)
        registered = store.asset(uid,verify=True)
        if not registered['has_audio'] or declared.get(uid,{}).get('sha256')!=registered['sha256']:
            raise ValueError('仅能选择当前工程已登记并校验字节的音轨')
        bound[role] = registered
    if len(bound)==2 and bound['dialogue']['sha256']==bound['music']['sha256']:
        raise ValueError('对白与音乐选择了同一条音轨，不能作为独立避让输入')
    source_bindings = {r:{k:v[k] for k in ('id','sha256','name')} for r,v in bound.items()}
    request_sha = sha({'film':manifest['sha256'],'assets':source_bindings})
    index = _analysis_path(store,owner,analysis_id)
    with _CACHE_LOCK:
        if index.exists():
            row = analysis(store,owner,film_id,analysis_id)
            if row['request_sha256']!=request_sha:
                raise ValueError('此波形识别号已与另一组音源绑定')
            for receipt in row['tracks'].values():
                _verified_pcm(store,receipt)
            return row
        # Reading an existing verified analysis allocates no new PCM or WAV.
        if shutil.disk_usage(store.root).free < 2*cursor*HOP*_PCM_BYTES+64*1024**2:
            raise ValueError('可用空间不足以保存固定 PCM 与试听文件')
        executable = resolve_ffmpeg()
        tracks = {'original':_original(store,manifest,executable)}
        for role, registered in bound.items():
            path = contained(store.input_root,registered['server_path'])
            tracks[role] = _decode_source(store,path,registered['sha256'],executable)
        row = _sealed({'schema':ANALYSIS_SCHEMA,'id':analysis_id,'owner':owner,'film_id':film_id,
                       'film_sha256':manifest['sha256'],'request_sha256':request_sha,'frames':cursor,'cuts':cuts,
                       'tracks':tracks,'sources':source_bindings,
                       'defaults':defaults({role:record['samples'] for role,record in tracks.items()},cursor)})
        atomic_json(index,row)
        return row


def _render_receipt(store, owner, film_id, analysis_id, render_id):
    source = analysis(store,owner,film_id,analysis_id)
    path, media = _render_paths(store,owner,analysis_id,render_id)
    row = _load(path)
    if (row['schema']!=RENDER_SCHEMA or row['id']!=render_id or row['analysis_sha256']!=source['sha256']
            or row['film_sha256']!=source['film_sha256'] or not media.is_file() or row['wav_sha256']!=file_sha(media)):
        raise ValueError('试听与固定成片关联不符，或 WAV 已缺失／变化')
    return row, media


def render(store, owner, film_id, analysis_id, render_id, value):
    fields(value,('analysis_sha256','recipe','solo'))
    source = analysis(store,owner,film_id,analysis_id)
    if value['analysis_sha256']!=source['sha256'] or (value['solo'] is not None and value['solo'] not in ROLES):
        raise ValueError('波形版本或独奏轨身份无效')
    request_sha = sha(value)
    index, audio = _render_paths(store,owner,analysis_id,render_id)
    with _CACHE_LOCK:
        if index.exists():
            row, _ = _render_receipt(store,owner,film_id,analysis_id,render_id)
            if row['request_sha256']!=request_sha:
                raise ValueError('此试听身份已用于不同混音设置或独奏请求')
            return row
        if audio.exists():
            raise ValueError('检测到中断的试听文件；不覆盖')
        audio.parent.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(audio.parent).free < source['frames']*HOP*_PCM_BYTES+8*1024**2:
            raise ValueError('可用空间不足以保存试听 WAV')
        with tempfile.TemporaryDirectory(prefix='audition-',dir=audio.parent) as raw, ExitStack() as opened:
            paths = {role:_verified_pcm(store,record) for role,record in source['tracks'].items()}
            pcm = {role:opened.enter_context(_mapped(path)) for role,path in paths.items()}
            scratch = Path(raw)/'audition.wav'
            signal = render_wav(pcm,value['recipe'],source['frames'],scratch,solo=value['solo'])
            if any(file_sha(path)!=source['tracks'][role]['pcm_sha256'] for role,path in paths.items()):
                raise ValueError('混音计算期间固定音源字节改变')
            row = _sealed({'schema':RENDER_SCHEMA,'id':render_id,'analysis_id':analysis_id,
                           'analysis_sha256':source['sha256'],'film_sha256':source['film_sha256'],
                           'request_sha256':request_sha,'recipe':value['recipe'],'wav_sha256':file_sha(scratch),**signal})
            _publish_audio(scratch,audio,index,row,row['wav_sha256'])
        return row


def rendered_file(store,owner,film_id,analysis_id,render_id):
    return _render_receipt(store,owner,film_id,analysis_id,render_id)


def export_audio(store,owner,film_id,value):
    fields(value,('analysis_id','render_id','render_sha256'))
    row, path = rendered_file(store,owner,film_id,identity(value['analysis_id']),identity(value['render_id']))
    if row['solo'] is not None or row['sha256']!=value['render_sha256']:
        raise ValueError('最终导出须选择本清单下同一设置的全轨 WAV；独奏不会写入成片')
    return row,path
