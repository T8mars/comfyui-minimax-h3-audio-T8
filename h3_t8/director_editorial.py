"""Portable 24 fps CMX3600 picture EDL and sample-exact PCM from an adopted film."""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import shutil
import wave
from zipfile import ZIP_STORED, ZipFile

from .director_film import EXTENSIONS
from .director_media import run_media
from .director_project import canonical, file_sha


POLICY = 'cmx3600_24fps_pcm48k_stereo_cut_v1'
FPS, RATE, CHANNELS, SAMPLE_BYTES = 24, 48000, 2, 2
SAMPLES_PER_FRAME = RATE // FPS
_DAY = FPS * 86400
_BLOCK_ALIGN = CHANNELS * SAMPLE_BYTES
_RIFF_DATA_MAX = 0xFFFFFFFF - 36


def timecode(frame):
    if type(frame) is not int or not 0 <= frame < _DAY:
        raise ValueError('CMX3600 的 24fps 时码不能跨过 24 小时')
    seconds, subframe = divmod(frame, FPS)
    minutes, second = divmod(seconds, 60)
    hour, minute = divmod(minutes, 60)
    return f'{hour:02d}:{minute:02d}:{second:02d}:{subframe:02d}'


def plan(manifest, options, *, mixed=False):
    if set(options) - {'policy', 'confirm_encoding', 'allow_silent'} or options.get('policy') != POLICY or options.get('confirm_encoding') is not True:
        raise ValueError('请确认剪辑包只导出 24fps 直切；不支持变速、叠化或其它剪辑规格')
    if 'allow_silent' in options and type(options['allow_silent']) is not bool:
        raise ValueError('补静音选项必须明确为是或否')
    entries = manifest['entries']
    if not 1 <= len(entries) <= 999:
        raise ValueError('单个 CMX3600 文件须有 1–999 个事件，请按段导出')
    record_in, events, sources = 0, [], {}
    for index, entry in enumerate(entries):
        media = entry['media']
        if media['fps'] != FPS:
            raise ValueError(f'第 {index+1} 镜不是原生 24fps；不改变素材帧率')
        if entry.get('origin') == 'external' and entry['decoded_clock'].get('zero_origin_film_compatible') is not True:
            raise ValueError(f'第 {index+1} 镜的源音画有非零起点，不能静默重设时钟')
        if not mixed and not media['has_audio'] and not options.get('allow_silent'):
            raise ValueError(f'第 {index+1} 镜没有音轨；如需继续，请明确允许补静音')
        start, end = entry['in_frame'], entry['out_frame']
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= media['frames']:
            raise ValueError(f'第 {index+1} 镜的固定采用范围无效')
        record_out = record_in + end - start
        for point in (start, end, record_in, record_out):
            timecode(point)
        if record_out * SAMPLES_PER_FRAME * _BLOCK_ALIGN > _RIFF_DATA_MAX:
            raise ValueError('整轨 PCM 超出标准 RIFF WAV 容量，请按段导出')
        digest = entry['media_sha256']
        suffix = '.' + entry['media_file'].rsplit('.', 1)[-1]
        if suffix not in EXTENSIONS:
            raise ValueError(f'第 {index+1} 镜的冻结媒体类型不支持')
        key = (digest, suffix)
        if key not in sources:
            reel = f'T8{len(sources)+1:06d}'
            sources[key] = {'reel': reel, 'path': f'media/{reel}{suffix}', 'sha256': digest,
                            'index': index, 'bytes': entry['bytes'], 'source_file': entry['source_file']}
        source = sources[key]
        events.append({'number': index+1, 'reel': source['reel'], 'path': source['path'], 'media_sha256': digest,
                       'shot_id': entry['shot_id'], 'version_id': entry['version_id'], 'name': entry['name'],
                       'source_frames': [start, end], 'record_frames': [record_in, record_out],
                       'record_samples': [record_in*SAMPLES_PER_FRAME, record_out*SAMPLES_PER_FRAME],
                       'transition': 'C'})
        record_in = record_out
    return events, list(sources.values())


def write_edl(events):
    lines = ['TITLE: T8 DIRECTOR 24FPS', 'FCM: NON-DROP FRAME', '']
    for event in events:
        times = ' '.join(timecode(i) for i in [*event.get('source_timecode_frames',event['source_frames']), *event['record_frames']])
        lines.extend([f"{event['number']:03d}  {event['reel']} V     C        {times}",
                      f"* FROM CLIP NAME: {event['path'].split('/')[-1]}",
                      f"* FROM FILE: {event['path']}", ''])
    return '\r\n'.join(lines) + '\r\n'


def _silence(wav, samples):
    zeros = bytes(8192*_BLOCK_ALIGN)
    while samples:
        batch = min(samples, 8192)
        wav.writeframesraw(zeros[:batch*_BLOCK_ALIGN])
        samples -= batch


def _append_audio(wav, raw, source, decoded, event, executable, run, log, allow_silent):
    low, high = event['source_frames']
    total = (high-low)*SAMPLES_PER_FRAME
    actual = 0
    if decoded is not None and decoded['samples']*RATE > low*SAMPLES_PER_FRAME*decoded['sample_rate']:
        # Resample on the source clock before cutting to avoid a filter start-up
        # transient at each in-point. Count integer output samples, not seconds.
        audio = (f'aresample={RATE},aformat=channel_layouts=stereo,'
                 f'atrim=start_sample={low*SAMPLES_PER_FRAME}:end_sample={high*SAMPLES_PER_FRAME},asetpts=N/SR/TB')
        run([executable, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n', '-threads', '1',
             '-i', str(source), '-map', '0:a:0', '-af', audio, '-filter_threads', '1',
             '-ar', str(RATE), '-ac', str(CHANNELS), '-c:a', 'pcm_s16le', '-f', 's16le', str(raw)], log)
        actual, remainder = divmod(raw.stat().st_size, _BLOCK_ALIGN)
        if remainder or actual > total:
            raise ValueError('导出的 PCM 没有对齐整数样本')
    if actual < total and not allow_silent:
        raise ValueError(f"第 {event['number']} 镜音轨短于采用范围；未擅自补静音")
    if actual:
        with raw.open('rb') as read:
            while chunk := read.read(1024*1024):
                wav.writeframesraw(chunk)
    raw.unlink(missing_ok=True)
    _silence(wav, total-actual)
    return actual


def _archive_copy(package, member, source, expected):
    digest = hashlib.sha256()
    with package.open(member, 'w', force_zip64=True) as out, source.open('rb') as src:
        while chunk := src.read(1024*1024):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError('剪辑包写入期间冻结媒体或 PCM 发生变化')


def build(manifest, options, work, *, source_for, executable, run, log, progress, mix=None):
    events, sources = plan(manifest, options, mixed=mix is not None)
    total_samples = events[-1]['record_samples'][1]
    wave_bytes = total_samples * _BLOCK_ALIGN
    max_segment = max((x['record_samples'][1]-x['record_samples'][0])*_BLOCK_ALIGN for x in events)
    if shutil.disk_usage(work).free < sum(x['bytes'] for x in sources)+2*wave_bytes+max_segment+64*1024**2:
        raise ValueError('磁盘空间不足以生成含冻结源文件的剪辑包')
    wav_path, raw = (work/'timeline.wav' if mix is None else mix[1]), work/'segment.pcm'
    clocks, timecodes, locations = {}, {}, {}
    with (wave.open(str(wav_path), 'wb') if mix is None else nullcontext()) as wav:
        if wav is not None:
            wav.setparams((CHANNELS, SAMPLE_BYTES, RATE, 0, 'NONE', 'not compressed'))
        for entry, event in zip(manifest['entries'], events, strict=True):
            index = event['number']-1
            source = source_for(index)
            reel = event['reel']
            if reel not in clocks:
                timing = run_media('editorial_clock', source)
                measured = timing['evidence']
                if (not measured['decoded_clock']['zero_origin_film_compatible']
                        or measured['decoded_clock']['video']['fps'] != {'num': FPS, 'den': 1}
                        or measured['media'] != entry['media']):
                    raise ValueError(f'第 {index+1} 镜实际解码的 24fps、音画起点或帧数不符')
                clocks[reel] = measured['decoded_clock']
                timecodes[reel] = timing['source_timecode_start_frame']
                locations[reel] = source
            event['source_timecode_frames'] = [i+timecodes[reel] for i in event['source_frames']]
            for frame in event['source_timecode_frames']:
                timecode(frame)
            clock = clocks[reel]['audio']
            if wav is not None:
                actual = _append_audio(wav, raw, source, clock, event, executable, run, log, options['allow_silent'])
                event['audio_source'] = {'native_clock': clock, 'copied_resampled_samples': actual,
                                         'silence_samples': (event['record_frames'][1]-event['record_frames'][0])*SAMPLES_PER_FRAME-actual}
            else:
                event['audio_source'] = {'mix_render_sha256':mix[0]['sha256'],'record_samples':event['record_samples']}
            if file_sha(source) != event['media_sha256']:
                raise ValueError('剪辑音轨解码期间冻结源文件发生变化')
            progress(index+1)
    with wave.open(str(wav_path), 'rb') as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (RATE, CHANNELS, SAMPLE_BYTES, total_samples):
            raise ValueError('剪辑包 WAV 长度或格式与冻结时间线不符')
    audio_hash = file_sha(wav_path)
    if mix is not None and (audio_hash!=mix[0]['wav_sha256'] or total_samples!=mix[0]['samples']):
        raise ValueError('剪辑包选中的混音 WAV 摘要或样本时钟不符')
    edl = write_edl(events).encode('ascii')
    relink = {'schema': 't8.director.editorial.v1', 'film_sha256': manifest['sha256'], 'title': manifest['title'],
              'fps': FPS, 'record_start': '00:00:00:00', 'frame_ranges': 'zero-based half-open',
              'picture_edl': {'path': 'timeline.edl', 'sha256': hashlib.sha256(edl).hexdigest()},
              'pcm': {'path': 'timeline.wav', 'sha256': audio_hash, 'channels': CHANNELS, 'sample_rate': RATE,
                      'sample_width': SAMPLE_BYTES, 'samples': total_samples, 'record_start_sample': 0},
              'sources': [{k:v for k,v in row.items() if k != 'index'} | {'video_clock': clocks[row['reel']]['video'],
                           'source_timecode_start_frame': timecodes[row['reel']]}
                          for row in sources], 'events': events}
    zip_path = work/'editorial.zip'
    with ZipFile(zip_path, 'x', compression=ZIP_STORED) as package:
        package.writestr('timeline.edl', edl)
        package.writestr('relink.json', canonical(relink).encode('utf-8')+b'\n')
        _archive_copy(package, 'timeline.wav', wav_path, audio_hash)
        for row in sources:
            _archive_copy(package, row['path'], locations[row['reel']], row['sha256'])
    with ZipFile(zip_path, 'r') as reopened:
        if reopened.testzip() is not None:
            raise ValueError('剪辑包回读校验失败')
    media = {'frames': events[-1]['record_frames'][1], 'fps': FPS, 'audio_samples': total_samples,
             'audio_rate': RATE, 'audio_channels': CHANNELS, 'events': len(events)}
    if mix is not None:
        media['mix_input'] = {k:mix[0][k] for k in ('pcm_sha256','wav_sha256','samples')}
    return zip_path, media
