"""Versioned Director mask suggestions; authored strokes and source media stay unchanged."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import zipfile

from PIL import Image

from .director_mask_author import _LOCK, _source, _source_rgb24_sha, load_author, render_authored
from .director_project import atomic_json, contained, file_sha, identity, sha

SCHEMA = 't8.director.mask_propagation.v1'
WORKER = Path(__file__).with_name('director_mask_tracking_worker.py')
_WORK = threading.BoundedSemaphore(1)
MAX_WINDOW_FRAMES = 720


def available_models():
    import folder_paths
    return {'models':folder_paths.get_filename_list('optical_flow'), 'architectures':['raft_small','raft_large']}


def _dir(store, author_id):
    return contained(store.root, f'mask_propagation/{identity(author_id)}')


def _receipt(store, saved, run_id):
    root = _dir(store,saved['id'])
    uid = identity(run_id)
    data = json.loads((root/f'{uid}.json').read_text(encoding='utf-8'))
    if (data.get('schema')!=SCHEMA or data.get('id')!=uid or data.get('author_id')!=saved['id']
            or data.get('project_id')!=saved['project_id'] or data.get('film_id')!=saved['film_id']
            or data.get('source')!=saved['source'] or data.get('sha256')!=sha({k:v for k,v in data.items() if k!='sha256'})):
        raise ValueError('传播建议与遮罩来源或内容不一致')
    path = root/f'{uid}.zip'
    if not path.is_file() or file_sha(path)!=data['output_sha256']:
        raise ValueError('传播遮罩包缺失或字节变化，未替换成其它版本')
    return data,path


def _options(body, source):
    keys = {'author_sha256','start','end','model_name','model_type','scene_cut_threshold','minimum_confidence'}
    if not isinstance(body,dict) or set(body)!=keys:
        raise ValueError('请明确选择传播范围、光流模型和判定阈值')
    lo, hi = body['start'],body['end']
    if (type(lo) is not int or type(hi) is not int
            or not source['in_frame']<=lo<hi<source['out_frame']):
        raise ValueError('传播必须在本镜采用帧范围内，至少包含两帧')
    if hi-lo+1>MAX_WINDOW_FRAMES:
        raise ValueError(f'单次 CPU 传播的内存窗口为 {MAX_WINDOW_FRAMES} 帧；可按相邻范围分段补画')
    if (not isinstance(body['model_name'],str) or not body['model_name'].strip()
            or body['model_type'] not in ('raft_small','raft_large')):
        raise ValueError('请选择光流模型文件和实际 RAFT 架构')
    for fld in ('scene_cut_threshold','minimum_confidence'):
        if type(body[fld]) not in (int,float) or not .01 <= body[fld] <= 1:
            raise ValueError('切镜和最低置信的阈值须在 0.01 至 1 之间')
    return lo,hi


def _read_rows(result, lo, hi):
    rows = result['frames']
    if (not isinstance(rows,list) or len(rows)!=hi-lo+1 or result.get('backend')!='torchvision_raft_cpu_bidirectional'
            or type(result.get('model_executed')) is not bool):
        raise ValueError('传播进程没有完整帧回执')
    for frame,row in zip(range(lo,hi+1),rows):
        if (row.get('frame')!=frame or row.get('state') not in ('manual','propagated','low_confidence','cut_no_anchor')
                or type(row.get('cut_before')) is not bool or not 0<=row.get('score',-1)<=1):
            raise ValueError('传播进程的帧号或置信值不一致')
    if result['scene_cuts']!=[row['frame'] for row in rows if row['cut_before']]:
        raise ValueError('切镜和逐帧回执不一致')
    return {row['frame']:row for row in rows}


def _encode(mask):
    buffer = io.BytesIO()
    mask.save(buffer,format='PNG')
    return buffer.getvalue()


def propagate(store, project_id, film_id, index, author_id, run_id, body):
    import folder_paths

    identity(run_id)
    saved = load_author(store,project_id,film_id,index,author_id)
    lo,hi = _options(body,saved['source'])
    if saved.get('sha256')!=body['author_sha256'] or saved['revision']==0:
        raise ValueError('请先保存最新人工遮罩稿，再传播')
    anchors = sorted(int(frame) for frame in saved['strokes'] if lo<=int(frame)<=hi)
    if not anchors:
        raise ValueError('选区内未画人工遮罩；请至少画一帧，明确清空的帧也可作为边界')
    root = _dir(store,author_id)
    root.mkdir(parents=True,exist_ok=True)
    request_sha = sha(body)
    if not _WORK.acquire(blocking=False):
        raise ValueError('已有一条遮罩传播正在计算；原稿保留，请完成后再发起')
    try:
        manifest_file = root/f'{run_id}.json'
        if manifest_file.exists():
            stored,_ = _receipt(store,saved,run_id)
            if stored['request_sha256']!=request_sha:
                raise ValueError('传播请求 ID 已绑定另一选区；不会覆盖旧候选')
            return stored
        model = Path(folder_paths.get_full_path_or_raise('optical_flow',body['model_name'])).resolve(strict=True)
        model_sha = file_sha(model)
        source = _source(store,project_id,film_id,index)[2]
        w,h = saved['source']['width'],saved['source']['height']
        with tempfile.TemporaryDirectory(dir=root,prefix='pending-') as temporary:
            scratch = Path(temporary)
            for frame in anchors:
                render_authored(store,saved,frame).save(scratch/f'anchor-{frame}.png',format='PNG')
            job = {**body,'scratch':str(scratch),'source':str(source),'model_path':str(model),'width':w,'height':h,'anchors':anchors}
            request_file,result_file = scratch/'request.json',scratch/'result.json'
            atomic_json(request_file,job)
            try:
                result = subprocess.run([sys.executable,'-I',str(WORKER),str(request_file),str(result_file)],
                    stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=1800,check=False,
                    env={**os.environ, 'CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'2'},
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            except subprocess.TimeoutExpired as error:
                raise ValueError('CPU 光流在 30 分钟内未完成；原稿保留，请缩短选区') from error
            if result.returncode:
                message = result.stderr.decode('utf-8',errors='replace').strip().splitlines()
                raise ValueError('光流传播未完成；原稿未改：'+(message[-1][:400] if message else f'退出 {result.returncode}'))
            tracking = json.loads(result_file.read_text(encoding='utf-8'))
            rows = _read_rows(tracking,lo,hi)
            empty = _encode(Image.new('L',(w,h)))
            candidate = scratch/'candidate.zip'
            frame_map = []
            with zipfile.ZipFile(candidate,'x',compression=zipfile.ZIP_DEFLATED) as archive:
                for frame in range(saved['source']['frames']):
                    row = rows.get(frame)
                    if str(frame) in saved['strokes']:
                        raw = (_encode(render_authored(store,saved,frame)) if frame not in anchors
                               else (scratch/f'anchor-{frame}.png').read_bytes())
                        if row and row['state']!='manual':
                            raise ValueError('人工关键帧优先，传播回执不能覆盖手稿')
                    elif row and row['state']=='propagated':
                        raw = (scratch/f'track-{frame}.png').read_bytes()
                    else:
                        raw = empty
                    name = f'frames/{frame:06d}.png'
                    digest = hashlib.sha256(raw).hexdigest()
                    frame_map.append({'source_frame':frame,'file':name,'sha256':digest})
                    if row: row['png_sha256']=digest
                    archive.writestr(name,raw)
                archive.writestr('manifest.json',json.dumps({'schema':'t8.authored_mask_sequence.v1','source':saved['source'],
                    'author_sha256':saved['sha256'],'source_rgb24_sha256':_source_rgb24_sha(source,saved['source']),
                    'frame_map':frame_map,'unpainted_frames':'low_confidence_and_unanchored_are_zero',
                    'source_audio':'unchanged_not_included','automatic_tracking':True,'propagation_run':run_id},ensure_ascii=False))
            data = {'schema':SCHEMA,'id':run_id,'author_id':author_id,'author_sha256':saved['sha256'],
                    'project_id':project_id,'film_id':film_id,'source':saved['source'],'request_sha256':request_sha,
                    'options':body,'anchors':anchors,'model_sha256':model_sha,'output_sha256':file_sha(candidate),**tracking}
            data['sha256']=sha(data)
            with _LOCK:
                if (file_sha(source)!=saved['source']['media_sha256'] or file_sha(model)!=model_sha
                        or load_author(store,project_id,film_id,index,author_id)['sha256']!=saved['sha256']):
                    raise ValueError('原片、模型或手稿在运算期间变化；没有发布旧建议')
                target = root/f'{run_id}.zip'
                candidate.replace(target)
                try:
                    atomic_json(manifest_file,data)
                except BaseException:
                    target.unlink(missing_ok=True)
                    raise
                atomic_json(root/'latest.json',{'id':run_id})
            return data
    finally:
        _WORK.release()


def latest(store, project_id, film_id, index, author_id):
    saved = load_author(store,project_id,film_id,index,author_id)
    pointer = _dir(store,author_id)/'latest.json'
    if not pointer.is_file():
        return {'run':None,'current':False}
    run,_ = _receipt(store,saved,json.loads(pointer.read_text(encoding='utf-8'))['id'])
    return {'run':run,'current':run['author_sha256']==saved.get('sha256')}


def suggest_png(store, saved, run_id, frame, digest=None):
    if type(frame) is not int or not saved['source']['in_frame']<=frame<saved['source']['out_frame']:
        raise ValueError('建议帧超出冻结范围')
    run,path = _receipt(store,saved,run_id)
    row = next((r for r in run['frames'] if r['frame']==frame and r['state']=='propagated'),None)
    if row is None or (digest is not None and row['png_sha256']!=digest):
        raise ValueError('该帧没有可采用的传播建议')
    with zipfile.ZipFile(path) as archive:
        raw = archive.read(f'frames/{frame:06d}.png')
    if hashlib.sha256(raw).hexdigest()!=row['png_sha256']:
        raise ValueError('建议遮罩的帧摘要变化')
    return raw


def suggestion(store, project_id, film_id, index, author_id, run_id, frame):
    saved = load_author(store,project_id,film_id,index,author_id)
    return {'frame':frame,'run_id':run_id,'mask_url':'data:image/png;base64,'+base64.b64encode(
        suggest_png(store,saved,run_id,frame)).decode('ascii')}


def download(store, project_id, film_id, index, author_id, run_id):
    saved = load_author(store,project_id,film_id,index,author_id)
    return _receipt(store,saved,run_id)[1]
