"""Explicit CPU deliverable encoding. Independent from H3 sampling/long-video chains."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from .director_film import film_media, inspect_media, load_film
from . import director_editorial, director_film_lut as film_lut
from .director_project import atomic_json, contained, file_sha, identity, sha
from .ffmpeg_utils import resolve_ffmpeg


POLICY = 'h264_24fps_aac48k_stereo_contain_v1'


def _path(store, job_id):
    return contained(store.root, f'film_exports/{identity(job_id)}.json')


def _size(width, height):
    if any(type(value) is not int or value % 2 or not 32 <= value <= 4096 for value in (width, height)):
        raise ValueError('导出宽高必须是 32–4096 内的偶数')
    return width, height


def _grade_plan(store, manifest, options, normalized_file=None):
    owner, film_id = manifest['project_id'], manifest['id']
    table = film_lut.load_cube(store, owner, options, normalized_file)
    inputs = [film_lut.color_input(film_media(store, owner, film_id, i), options['untagged_range'])
              for i in range(len(manifest['entries']))]
    return {'table':table, 'inputs':inputs}


def reserve_export(store, project_id, film_id, job_id, options):
    manifest = load_film(store, project_id, film_id)
    if not isinstance(options, dict):
        raise ValueError('导出规格必须为对象')
    mix = options.get('mix')
    if mix is not None:
        from .director_mix_film import export_audio
        export_audio(store, project_id, film_id, mix)
    replacement = {'mix': mix} if mix is not None else {}
    lut = options.get('lut')
    if options.get('policy') == director_editorial.POLICY:
        if lut is not None:
            raise ValueError('EDL 剪辑包保留源媒体，不烘焙 LUT；调色成片请选择 MP4')
        director_editorial.plan(manifest, {key:value for key,value in options.items() if key!='mix'}, mixed=mix is not None)
        return _reserve(store, manifest, job_id, {'policy': director_editorial.POLICY,
                                          'allow_silent': options.get('allow_silent') is True, **replacement})
    if options.get('policy') != POLICY or options.get('confirm_encoding') is not True:
        raise ValueError('请确认导出规格：24fps H.264、48kHz双声道AAC、等比留边，无转场或音量处理')
    width, height = _size(options.get('width'), options.get('height'))
    if any(abs(entry['media']['fps']-24) > 0.00001 for entry in manifest['entries']):
        raise ValueError('当前导出只接受24fps成片，不会偷偷改变其它帧率')
    if any(entry.get('origin') == 'external' and entry.get('decoded_clock', {}).get('zero_origin_film_compatible') is not True
           for entry in manifest['entries']):
        raise ValueError('外片有非零视频/音频起点；请显式转换并登记新take，不会静默改写PTS或声音偏移')
    silent = options.get('allow_silent') is True
    if mix is None and not silent and any(not entry['media']['has_audio'] for entry in manifest['entries']):
        raise ValueError('有镜头没有音轨；请明确允许为无音轨镜头补静音')
    specification = {'width': width, 'height': height, 'policy': POLICY, 'allow_silent': silent, **replacement}
    if lut is not None:
        specification['lut'] = film_lut.lut_options(lut)
        specification['color_grade'] = _grade_plan(store, manifest, specification['lut'])
    return _reserve(store, manifest, job_id, specification)


def _reserve(store, manifest, job_id, specification):
    project_id, film_id = manifest['project_id'], manifest['id']
    fingerprint = sha({'manifest_sha256': manifest['sha256'], 'options': specification})
    path = _path(store, job_id)
    if path.exists():
        existing = export_status(store, project_id, film_id, job_id)
        if existing['fingerprint'] != fingerprint:
            raise ValueError('导出请求身份已用于其他规格')
        return existing, False
    job = {'schema': 't8.director.film_export.v1', 'id': identity(job_id), 'project_id': project_id,
           'film_id': film_id, 'manifest_sha256': manifest['sha256'], 'options': specification,
           'fingerprint': fingerprint, 'state': 'queued', 'done': 0, 'total': len(manifest['entries']),
           'created_at': time.time()}
    atomic_json(path, job)
    return job, True


def export_status(store, project_id, film_id, job_id):
    job = _read_status(_path(store, job_id))
    if (job.get('schema') != 't8.director.film_export.v1' or job.get('id') != job_id
            or job.get('project_id') != identity(project_id) or job.get('film_id') != identity(film_id)):
        raise ValueError('导出任务身份不一致')
    expected = sha({'manifest_sha256': job['manifest_sha256'], 'options': job['options']})
    if job.get('fingerprint') != expected:
        raise ValueError('导出规格快照已损坏')
    if job['state'] == 'success' and job.get('result_sha256') != sha({'media': job.get('media'), 'output_sha256': job.get('output_sha256')}):
        raise ValueError('导出成片回执已损坏')
    return job


def _read_status(path):
    # Close races with os.replace on Windows while the export updates its own
    # receipt. Only retry transient sharing errors; never synthesize a status.
    for wait in (.01,.02,.04,.08,.1,None):
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except PermissionError as error:
            code = getattr(error,'winerror',None)
            sharing = code in (5,32,33) or (code is None and os.name=='nt' and error.errno==13)
            if wait is None or not sharing:
                raise
            time.sleep(wait)


def export_file(store, project_id, film_id, job_id):
    job = export_status(store, project_id, film_id, job_id)
    if job['state'] != 'success':
        raise ValueError('导出尚未成功')
    path = _output_path(store, job)
    if not path.is_file() or file_sha(path) != job.get('output_sha256'):
        raise ValueError('导出成片已缺失或变化')
    return path


def _output_path(store, job):
    suffix = 'zip' if job['options']['policy'] == director_editorial.POLICY else 'mp4'
    return contained(store.root, f"film_exports/{identity(job['id'])}.{suffix}")


def _run(args, log, *, cwd=None):
    with log.open('ab') as stream:
        start = stream.tell()
        result = subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), timeout=3600, check=False)
    if result.returncode:
        # Multiple clips share this log. Never report a previous clip's
        # message when the current process exits without printing anything.
        with log.open('rb') as stream:
            stream.seek(max(start, log.stat().st_size - 8192))
            detail = stream.read(8192).decode('utf-8', errors='replace').strip()[-1800:]
        code = str(result.returncode)
        if os.name == 'nt' and result.returncode & 0x80000000:
            code += f' / 0x{result.returncode & 0xffffffff:08X}'
        raise ValueError(f'FFmpeg 导出失败（退出码 {code}）：{detail or "进程没有输出错误信息"}')


def lut_preview(store, project_id, film_id, options):
    """One adopted frame only; the original player and soundtrack are untouched."""
    if not isinstance(options, dict) or set(options) != {'index','frame','width','height','lut'}:
        raise ValueError('LUT 预览输入需要镜头、源帧、画布与 LUT 配置')
    width, height = _size(options['width'],options['height'])
    manifest = load_film(store, project_id, film_id)
    index, frame = options['index'], options['frame']
    if type(index) is not int or not 0 <= index < len(manifest['entries']):
        raise ValueError('请选择固定清单中的镜头')
    entry = manifest['entries'][index]
    if type(frame) is not int or not entry['in_frame'] <= frame < entry['out_frame']:
        raise ValueError('预览帧必须在已采用的帧范围内')
    if abs(entry['media']['fps']-24) > .00001:
        raise ValueError('此 MP4 调色预览只支持固定 24fps 清单')
    source = film_media(store, project_id, film_id, index)
    work_root = contained(store.root,'film_export_work')
    work_root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='lut-preview-',dir=work_root) as temporary:
        work = Path(temporary)
        lut, color, table = options['lut'], None, None
        if lut is not None:
            lut = film_lut.lut_options(lut)
            table = film_lut.load_cube(store, project_id, lut, work/'t8-grade.cube')
            color = film_lut.color_input(source,lut['untagged_range'])
        vf = film_lut.video_filter(frame, frame+1, width, height, color, table)
        if color is not None:
            # Recover display RGB from the same range and matrix as the MP4,
            # without the export's final H.264 lossy compression.
            vf += ',scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24'
        png = work/'preview.png'
        _run([resolve_ffmpeg(), '-hide_banner','-loglevel','error','-nostdin','-y','-threads','1',
              '-i',str(source),'-vf',vf,'-filter_threads','1','-an','-frames:v','1',
              '-c:v','png','-threads','1','-pix_fmt','rgb24',str(png)],work/'preview.log',cwd=work)
        if file_sha(source) != entry['media_sha256']:
            raise ValueError('预览期间冻结媒体发生变化')
        return png.read_bytes()


def run_export(store, project_id, film_id, job_id):
    job = export_status(store, project_id, film_id, job_id)
    if job['state'] != 'queued':
        return job
    path = _path(store, job_id)
    try:
        manifest = load_film(store, project_id, film_id)
        if manifest['sha256'] != job['manifest_sha256']:
            raise ValueError('导出对应的整片清单已变化')
        executable = resolve_ffmpeg()
        if job['options']['policy'] == director_editorial.POLICY:
            return _run_editorial(store, manifest, job, executable)
        mix = _mix_audio(store,job)
        width, height = job['options']['width'], job['options']['height']
        job['state'] = 'running'
        atomic_json(path, job)
        log = contained(store.root, f'film_exports/{identity(job_id)}.log')
        work_root = contained(store.root, 'film_export_work')
        work_root.mkdir(parents=True, exist_ok=True)
        # Only the newly allocated, export-owned temporary directory is removed.
        # FFmpeg may need this as its cwd for LUTs. A full UUID prefix can
        # push even a valid Windows project past the CreateProcess cwd limit.
        with tempfile.TemporaryDirectory(prefix='film-', dir=work_root) as temporary:
            work = Path(temporary)
            grade = job['options'].get('color_grade')
            if grade is not None and _grade_plan(store, manifest, job['options']['lut'], work/'t8-grade.cube') != grade:
                raise ValueError('LUT 或源色彩快照已改变，请重新预览与导出')
            names = []
            frames_total = 0
            for index, entry in enumerate(manifest['entries']):
                source = film_media(store, project_id, film_id, index)
                frames = entry['out_frame']-entry['in_frame']
                frames_total += frames
                seconds = frames/24
                name = f'clip-{index:04}.mov'
                names.append(name)
                args = [executable, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-threads', '1', '-i', str(source)]
                audio_input = '0:a:0'
                if mix is None and not entry['media']['has_audio']:
                    args += ['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo']
                    audio_input = '1:a:0'
                vf = film_lut.video_filter(entry['in_frame'],entry['out_frame'],width,height,
                                           grade['inputs'][index] if grade else None, grade['table'] if grade else None)
                start = entry['in_frame']/24 if entry['media']['has_audio'] else 0
                af = f'atrim=start={start:.12f}:duration={seconds:.12f},asetpts=PTS-STARTPTS,aresample=48000,apad,atrim=duration={seconds:.12f}'
                audio_args = ['-map', audio_input, '-af', af, '-c:a', 'pcm_s16le', '-ar', '48000', '-ac', '2'] if mix is None else ['-an']
                args += ['-map', '0:v:0', '-vf', vf, *audio_args,
                         '-c:v', 'libx264', '-threads', '1', '-filter_threads', '1', '-preset', 'medium', '-crf', '18',
                         '-pix_fmt', 'yuv420p', '-bf', '0', '-refs', '1', '-r', '24', '-video_track_timescale', '24000',
                         *(film_lut.VIDEO_TAGS if grade else ()),
                         '-t', f'{seconds:.12f}', str(work/name)]
                if grade:
                    _run(args, log, cwd=work)
                else:
                    _run(args, log)
                evidence = inspect_media(work/name)
                if evidence['frames'] != frames or (evidence['width'], evidence['height']) != (width, height):
                    raise ValueError('中间交付片帧数或尺寸不一致')
                if file_sha(source) != entry['media_sha256']:
                    raise ValueError('编码期间冻结媒体发生变化')
                job['done'] = index+1
                atomic_json(path, job)
            concat = work/'clips.txt'
            concat.write_text(''.join(f"file '{name}'\n" for name in names), encoding='utf-8')
            final = work/'film.mp4'
            audio_file = [] if mix is None else ['-i', str(mix[1])]
            # Concat resolves relative clip names as URLs: '#' in the parent
            # path would truncate the base. Keep it out of the playlist URL.
            _run([executable, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-f', 'concat', '-safe', '1',
                  '-i', concat.relative_to(work_root).as_posix(), *audio_file, '-map', '0:v:0', '-map', '0:a:0' if mix is None else '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
                  '-ar', '48000', '-ac', '2', '-threads', '1', '-video_track_timescale', '24000',
                  # The MP4 movie/edit-list clock must represent both 24fps
                  # frames and 48k samples. Its 1000-tick default rounds a
                  # 41-frame soundtrack to 81984 rather than 82000 samples.
                  '-movie_timescale', '48000', '-movflags', '+faststart', str(final)], log, cwd=work_root)
            evidence = inspect_media(final)
            if evidence['frames'] != frames_total or (evidence['width'], evidence['height']) != (width, height):
                raise ValueError('最终整片帧数或尺寸不一致')
            if not evidence['has_audio'] or abs(evidence['audio_samples']/evidence['audio_rate']-frames_total/24) > 2048/48000:
                raise ValueError('最终整片音频时长不一致')
            if mix is not None:
                row, source = mix
                if file_sha(source)!=row['wav_sha256'] or row['samples']!=frames_total*2000:
                    raise ValueError('混音 WAV 在实际导出时改变或时钟不符')
                evidence['mix_input'] = {k:row[k] for k in ('pcm_sha256','wav_sha256','samples')}
            if grade is not None:
                evidence['color_grade'] = {**grade, 'decoded_output':film_lut.verify_graded_output(final)}
            destination = contained(store.root, f'film_exports/{identity(job_id)}.mp4')
            if destination.exists():
                raise ValueError('导出目标已经存在，拒绝覆盖')
            final.replace(destination)
            job.update(state='success', media=evidence, output_sha256=file_sha(destination), finished_at=time.time())
            job['result_sha256'] = sha({'media': evidence, 'output_sha256': job['output_sha256']})
    except Exception as error:
        job.update(state='error', error=str(error), finished_at=time.time())
    atomic_json(path, job)
    return job


def _run_editorial(store, manifest, job, executable):
    job_id = job['id']
    path = _path(store, job_id)
    job['state'] = 'running'
    atomic_json(path, job)
    log = contained(store.root, f'film_exports/{job_id}.log')
    work_root = contained(store.root, 'film_export_work')
    work_root.mkdir(parents=True, exist_ok=True)

    def progress(done):
        job['done'] = done
        atomic_json(path, job)

    with tempfile.TemporaryDirectory(prefix=job_id+'-edl-', dir=work_root) as work:
        options = {**{key:value for key,value in job['options'].items() if key!='mix'}, 'confirm_encoding': True}
        final, evidence = director_editorial.build(manifest, options, Path(work),
            source_for=lambda i: film_media(store, job['project_id'], job['film_id'], i),
            executable=executable, run=_run, log=log, progress=progress, mix=_mix_audio(store,job))
        destination = _output_path(store, job)
        if destination.exists():
            raise ValueError('剪辑包导出目标已经存在，拒绝覆盖')
        digest = file_sha(final)
        final.replace(destination)
        job.update(state='success', media=evidence, output_sha256=digest, finished_at=time.time())
        job['result_sha256'] = sha({'media': evidence, 'output_sha256': digest})
    atomic_json(path, job)
    return job


def _mix_audio(store,job):
    if 'mix' in job['options']:
        from .director_mix_film import export_audio
        return export_audio(store,job['project_id'],job['film_id'],job['options']['mix'])
    return None
