"""One-request CPU media worker; standalone entrypoint, never import the project.

Run by absolute file path with ``python -I -X faulthandler``. Native decoder
failure is intentionally not retried or converted into a successful result.
"""
from __future__ import annotations

import json
import hashlib
from fractions import Fraction
import math
from pathlib import Path
import sys

MAX_REQUEST_BYTES = 64 * 1024


def _input_path(value):
    if not isinstance(value, str) or not value or '\x00' in value or '://' in value:
        raise ValueError('媒体路径必须是本地绝对文件路径，不接受 URI')
    path = Path(value)
    if not path.is_absolute() or not path.is_file():
        raise ValueError('媒体路径必须是已存在的绝对文件路径')
    return path.resolve(strict=True)


def _output_path(value):
    if not isinstance(value, str) or not value or '\x00' in value or '://' in value:
        raise ValueError('PNG 输出必须是绝对文件路径')
    path = Path(value)
    if not path.is_absolute() or path.suffix.lower() != '.png' or not path.parent.is_dir():
        raise ValueError('PNG 输出必须位于已存在目录内，使用绝对 .png 文件路径')
    if path.exists() or path.is_symlink():
        raise ValueError('PNG 输出已存在，拒绝覆盖')
    return path.parent.resolve(strict=True) / path.name


def _new_array_path(value):
    path = Path(value)
    if (not path.is_absolute() or path.suffix.lower() != '.npy' or not path.parent.is_dir()
            or path.exists() or path.is_symlink()):
        raise ValueError('PCM 输出必须是独立的新绝对 NPY 路径')
    return path


def _rational(value):
    return {'num': value.numerator, 'den': value.denominator}


def _pcm_end(frame, first, offset, rate, message):
    # Check every packet against the accumulated sample grid, not against
    # the previous rounded timestamp. For example 1024 samples at 48 kHz
    # alternate between 21 and 22 ms ticks in Matroska.
    expected = first + Fraction(offset, rate)
    if frame.samples <= 0 or abs(frame.pts * frame.time_base - expected) > frame.time_base / 2:
        raise ValueError(message)
    return expected + Fraction(frame.samples, rate)


def dialogue_audio(path, target):
    """Decode one complete track to planar float32 without rate/channel conversion."""
    import av
    import numpy as np

    with av.open(str(path)) as src:
        if len(src.streams.audio) != 1:
            raise ValueError('对白需要唯一确定的音轨，不自动猜选')
        stream = src.streams.audio[0]
        stream.codec_context.thread_count = 1
        rate, channels = stream.codec_context.sample_rate, stream.codec_context.channels
        if not 8000 <= rate <= 192000 or channels not in (1,2):
            raise ValueError('对白编辑保留原声道和采样率，需单/双声道 8–192 kHz')
        converter = av.AudioResampler(format='fltp', layout=stream.codec_context.layout, rate=rate)
        first = last = None
        decoded_count = 0
        arrays = []
        for frame in src.decode(stream):
            if (frame.pts is None or not frame.time_base or frame.time_base <= 0
                    or frame.sample_rate != rate or len(frame.layout.channels) != channels):
                raise ValueError('原音轨缺少连续 PTS 或中途更改声道/采样率')
            at = Fraction(frame.pts) * frame.time_base
            if first is None:
                first = at
            last = _pcm_end(frame, first, decoded_count, rate, '音轨存在 PTS 间隙，未移位或暗中补静音')
            decoded_count += frame.samples
            if decoded_count * channels * 4 > 256*1024**2:
                raise ValueError('PCM 超出源音频编辑缓冲区；原轨未改动')
            for result in converter.resample(frame):
                arrays.append(result.to_ndarray())
        for result in converter.resample(None):
            arrays.append(result.to_ndarray())
    if first is None or not arrays:
        raise ValueError('音轨没有解码样本')
    pcm = np.concatenate(arrays, axis=-1)
    if pcm.shape != (channels,decoded_count) or pcm.dtype != np.float32 or not np.isfinite(pcm).all():
        raise ValueError('PCM 格式转换没有保持原音轨样本数量或格式')
    with target.open('xb') as out:
        np.save(out, pcm, allow_pickle=False)
    return {'sample_rate': rate, 'channels': channels, 'samples': decoded_count,
            'first_time': _rational(first), 'end_time': _rational(last),
            'pcm_sha256': hashlib.sha256(memoryview(np.ascontiguousarray(pcm)).cast('B')).hexdigest()}


def dialogue_picture(path):
    """Hash every decoded picture plus an independent rational timestamp digest."""
    import av

    with av.open(str(path)) as source:
        if len(source.streams.video) != 1 or not source.streams.video[0].average_rate:
            raise ValueError('对白需要有可核对帧率的唯一画面轨')
        video = source.streams.video[0]
        video.codec_context.thread_count = 1
        fps = Fraction(video.average_rate)
        previous = first = None
        frames = 0
        picture, timing = hashlib.sha256(), hashlib.sha256()
        geometry = None
        for frame in source.decode(video):
            if frame.pts is None or not frame.time_base or frame.time_base <= 0:
                raise ValueError('画面缺少可核对的逐帧时间')
            at = Fraction(frame.pts) * frame.time_base
            if first is None:
                first = at
            if (previous is not None and at <= previous) or abs(at-first-frames/fps) > frame.time_base/2:
                raise ValueError('画面不是稳定的实测帧网格；没有擅自补帧或改变时钟')
            if geometry is None:
                geometry = (frame.width,frame.height)
            if geometry != (frame.width,frame.height):
                raise ValueError('画幅中途改变，无法生成确定的画面保护回执')
            previous = at
            frames += 1
            picture.update(frame.to_ndarray(format='rgb24').tobytes())
            timing.update(f'{at.numerator}/{at.denominator}\n'.encode('ascii'))
        if not frames:
            raise ValueError('视频没有解码画面')
    return {'fps': _rational(fps), 'frames': frames, 'first_time': _rational(first),
            'end_time': _rational(previous + 1/fps), 'width': geometry[0], 'height': geometry[1],
            'pixel_sha256': picture.hexdigest(), 'pts_sha256': timing.hexdigest()}


def _delivery_colour(frame):
    """Read decoded pixel metadata, not defaults guessed from raster size."""
    return {key: int(value) if value is not None else None for key, value in (
        ('matrix', getattr(frame, 'colorspace', None)),
        ('primaries', getattr(frame, 'color_primaries', None)),
        ('transfer', getattr(frame, 'color_trc', None)),
        ('range', getattr(frame, 'color_range', None)))}


def video_colour_probe(path):
    """Separate container/context defaults from the actual decoded first picture."""
    import av

    with av.open(str(path)) as source:
        video = next(iter(source.streams.video), None)
        if video is None:
            raise ValueError('colour probe requires a video track')
        video.codec_context.thread_count = 1
        header = _delivery_colour(video.codec_context)
        first = next(source.decode(video), None)
        if first is None:
            raise ValueError('colour probe could not decode the first picture')
        return {'stream': header, 'decoded': _delivery_colour(first),
                'pixel_format': first.format.name, 'bit_depth': max(c.bits for c in first.format.components)}


def inspect(path, *, delivery_format=False):
    """Keep the existing compact inspect contract; add a native delivery receipt on request."""
    import av

    with av.open(str(path)) as container:
        video = next(iter(container.streams.video), None)
        if video is None or not video.average_rate:
            raise ValueError('缺少可读取的视频帧率')
        fps = float(video.average_rate)
        if not math.isfinite(fps) or not 1 <= fps <= 240:
            raise ValueError('视频帧率无效')
        video.codec_context.thread_count = 1
        count, first_time, last_time = 0, None, None
        width, height = video.width, video.height
        if delivery_format:
            fps_exact = Fraction(video.average_rate)
            pts = hashlib.sha256()
            first_rgb = last_frame = signature = None
            sar = Fraction(video.sample_aspect_ratio or 1)
        for frame in container.decode(video):
            if frame.width != width or frame.height != height:
                raise ValueError('视频中途改变画幅')
            if frame.time is not None:
                if last_time is not None and frame.time <= last_time:
                    raise ValueError('视频时间戳不递增')
                if first_time is None:
                    first_time = frame.time
                last_time = frame.time
            if delivery_format:
                if frame.pts is None or not frame.time_base or frame.time_base <= 0:
                    raise ValueError('AV delivery missing decoded video PTS')
                at = frame.pts * Fraction(frame.time_base)
                if abs(at - Fraction(count, 1) / fps_exact) > Fraction(frame.time_base) / 2:
                    raise ValueError('AV delivery decoded video is not on the zero-origin CFR grid')
                pts.update(f'{at.numerator}/{at.denominator}\n'.encode('ascii'))
                rotation = getattr(frame, 'rotation', None)
                crop = [getattr(frame, f'crop_{side}', None) for side in ('left','top','right','bottom')]
                current = (frame.format.name, _delivery_colour(frame), rotation, crop)
                if signature is None:
                    signature = current
                    first_rgb = hashlib.sha256(frame.to_ndarray(format='rgb24').tobytes()).hexdigest()
                    first_pts = at
                if current != signature:
                    raise ValueError('AV delivery changes display or colour format midstream')
                last_frame, last_pts = frame, at
            count += 1
        if count < 1 or width < 1 or height < 1:
            raise ValueError('视频没有完整可解码画面')
        duration = count / fps
        measured = last_time - first_time + 1 / fps if last_time is not None else duration
        if abs(measured - duration) > 1 / fps + 0.002:
            raise ValueError('暂不支持变帧率成片；请先转换为恒定帧率')
        evidence = {'width': width, 'height': height, 'frames': count, 'fps': fps,
                    'duration': duration, 'video_codec': video.codec_context.name}
        if delivery_format:
            fmt, colour, rotation, crop = signature
            codec = video.codec_context
            video_details = {
                'pixel_format': fmt, 'bit_depth': max(c.bits for c in last_frame.format.components),
                'coded_size': [codec.coded_width or width, codec.coded_height or height],
                'visible_size': [width, height],
                'crop_offsets_ltrb': crop if all(x is not None for x in crop) else None,
                'sample_aspect_ratio': _rational(sar), 'sample_aspect_ratio_explicit': bool(video.sample_aspect_ratio),
                'stream_rotate_tag': int(float(video.metadata.get('rotate', 0))),
                'display_rotation_degrees': rotation, 'colour_codes': colour,
                'frame_rate': _rational(fps_exact), 'container_time_base': _rational(Fraction(video.time_base)),
                'first_time': _rational(first_pts), 'last_time': _rational(last_pts),
                'end_time': _rational(last_pts + 1 / fps_exact), 'pts_sha256': pts.hexdigest(),
                'first_rgb24_sha256': first_rgb,
                'last_rgb24_sha256': hashlib.sha256(last_frame.to_ndarray(format='rgb24').tobytes()).hexdigest(),
            }
    with av.open(str(path)) as container:
        audio = next(iter(container.streams.audio), None)
        samples = 0
        if audio is not None:
            audio.codec_context.thread_count = 1
            if delivery_format:
                import numpy as np
                first = end = sample_format = None
                pcm, pts = hashlib.sha256(), hashlib.sha256()
                channel_labels = [row.name for row in audio.layout.channels]
                for frame in container.decode(audio):
                    if (frame.pts is None or not frame.time_base or frame.time_base <= 0 or
                            frame.sample_rate != audio.rate or
                            [row.name for row in frame.layout.channels] != channel_labels):
                        raise ValueError('AV delivery missing decoded audio PTS or changes audio layout')
                    at = frame.pts * Fraction(frame.time_base)
                    if (first is None and at != 0) or (end is not None and at != end):
                        raise ValueError('AV delivery decoded PCM is not continuous from zero')
                    if first is None:
                        first, sample_format = at, frame.format.name
                    if frame.format.name != sample_format:
                        raise ValueError('AV delivery changes decoded PCM sample format')
                    end = at + Fraction(frame.samples, audio.rate)
                    array = frame.to_ndarray()
                    if not np.isfinite(array).all():
                        raise ValueError('AV delivery nonfinite decoded PCM')
                    # Canonical sample order within a fixed layout; no resample.
                    pcm.update((array.T.copy() if frame.format.is_planar else array).tobytes())
                    pts.update(f'{at.numerator}/{at.denominator}:{frame.samples}\n'.encode('ascii'))
                    samples += frame.samples
                if first is not None:
                    audio_details = {'codec': audio.codec_context.name, 'decoded_sample_format': sample_format,
                                     'channels': channel_labels, 'decoded_samples': samples, 'sample_rate': audio.rate,
                                     'first_time': _rational(first), 'decoded_end_time': _rational(end),
                                     'container_time_base': _rational(Fraction(audio.time_base)),
                                     'pts_sha256': pts.hexdigest(), 'decoded_pcm_sha256': pcm.hexdigest()}
            else:
                samples = sum(frame.samples for frame in container.decode(audio))
            if samples <= 0 or not audio.rate:
                raise ValueError('音频轨道无法完整解码')
        evidence.update(has_audio=audio is not None, audio_samples=samples,
                        audio_rate=audio.rate if audio else None,
                        audio_channels=len(audio.layout.channels) if audio else 0)
    if delivery_format:
        return {'media': evidence, 'video': video_details, 'audio': audio_details if audio is not None else None}
    return evidence


def batch(path):
    """Decode mandatory AV; file SHA and delivery comparison stay in parent."""
    import av

    with av.open(str(path)) as container:
        video = next((stream for stream in container.streams if stream.type == 'video'), None)
        if video is None:
            raise ValueError('没有视频轨道')
        width, height = video.width, video.height
        # The Director save graph writes 24 fps. Count alone cannot
        # distinguish a healthy shot from one with stretched or skipped PTS.
        frames = 0
        video_start = previous = None
        for frame in container.decode(video):
            if (frame.pts is None or not frame.time_base or frame.time_base <= 0
                    or (frame.width, frame.height) != (width, height)):
                raise ValueError("批次画面缺少时间戳或画幅中途改变")
            at = frame.pts * frame.time_base
            if video_start is None:
                video_start = at
            if ((previous is not None and at <= previous)
                    or abs(at - video_start - Fraction(frames, 24)) > frame.time_base):
                raise ValueError("批次画面时间轴不符合导演台 24 fps 交付时钟")
            previous = at
            frames += 1
        if frames == 0 or width <= 0 or height <= 0:
            raise ValueError('没有完整的可解码视频帧')
    with av.open(str(path)) as container:
        audio = next((stream for stream in container.streams if stream.type == 'audio'), None)
        if audio is None:
            raise ValueError('导演台成片缺少音频轨道')
        audio_frames = 0
        audio_samples = 0
        audio_start = None
        for frame in container.decode(audio):
            if (frame.pts is None or not frame.time_base or frame.time_base <= 0
                    or not audio.rate or audio.rate <= 0 or frame.sample_rate != audio.rate):
                raise ValueError("批次音频缺少有效的采样时钟")
            at = frame.pts * frame.time_base
            if audio_start is None:
                audio_start = at
                # Allow encoder priming and one coarse container tick.
                if abs(at - video_start) > Fraction(2048, audio.rate) + frame.time_base:
                    raise ValueError("批次音频与视频起点不一致")
            if abs(at - audio_start - Fraction(audio_samples, audio.rate)) > max(frame.time_base, Fraction(1, audio.rate)):
                raise ValueError("批次音频时间轴不连续")
            audio_frames += 1
            audio_samples += frame.samples
        if audio_frames == 0:
            raise ValueError('音频轨道无法解码')
        audio_sample_rate = audio.rate
    return {'frames': frames, 'width': width, 'height': height,
            'audio_frames': audio_frames, 'audio_samples': audio_samples,
            'audio_sample_rate': audio_sample_rate}


def metadata(path):
    """Original AV fallback from asset registration, without decoding policy changes."""
    import av

    asset = {'width': 0, 'height': 0}
    with av.open(str(path)) as media:
        streams = list(media.streams.video)
        video = [track for track in streams if not int(getattr(track, "disposition", 0)) & 1024]
        audio = list(media.streams.audio)
        if (len(video) > 1 or len(audio) > 1 or (video and len(video) != len(streams))
                or any((track.channels or 0) > 2 for track in audio)):
            asset['stream_notice'] = True
        if not video and not audio:
            raise ValueError('素材不是可读取的图片、视频或音频')
        asset['kind'] = 'video' if video else 'audio'
        asset['has_audio'] = bool(audio)
        if video:
            asset.update(width=video[0].width, height=video[0].height)
        stream = (video or audio)[0]
        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration
            else float(media.duration or 0) / av.time_base
        )
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('素材时长不可读取，请转为标准 MP4/WAV 后上传')
        asset['duration'] = duration
    return asset


def source_timing(path):
    """Header PTS/timebases only; not a decoded-frame or factual-quality proof."""
    import av

    rows = []
    with av.open(str(path)) as container:
        for stream in container.streams:
            if stream.type not in ('video', 'audio'):
                continue
            if len(rows) >= 64 or not stream.time_base or stream.time_base <= 0:
                raise ValueError('源媒体轨道过量或缺少有效 timebase')
            start = stream.start_time
            duration = stream.duration
            rows.append({'index': stream.index, 'kind': stream.type,
                         'timebase': {'num': stream.time_base.numerator, 'den': stream.time_base.denominator},
                         'start_pts': start, 'duration_pts': duration,
                         'end_pts': start + duration if start is not None and duration is not None else None,
                         'frames': stream.frames, 'width': stream.width if stream.type == 'video' else 0,
                         'height': stream.height if stream.type == 'video' else 0,
                         'sample_rate': stream.rate if stream.type == 'audio' else None})
    if not rows:
        raise ValueError('没有可用的源视频/音频轨道')
    return {'streams': rows, 'fully_decoded': False}


def validate(path, kind):
    """Original bundle validation: decode every audio/video stream, not only first."""
    import av

    with av.open(str(path)) as container:
        video_streams, audio_streams = list(container.streams.video), list(container.streams.audio)
        if (kind == 'audio' and (video_streams or not audio_streams)) or (kind == 'video' and not video_streams):
            raise ValueError('素材真实种类不符')
        streams = video_streams + audio_streams
        for stream in streams:
            stream.codec_context.thread_count = 1
        counts = [0] * len(streams)
        stream_ids = {stream.index: i for i, stream in enumerate(streams)}
        for packet in container.demux(streams):
            counts[stream_ids[packet.stream.index]] += len(packet.decode())
        if not all(counts):
            raise ValueError('素材轨道没有完整可解码内容')
    return {'valid': True}


def frame(path, frame_number, output_png):
    """Original decoded frame selection; write only the new parent-owned PNG."""
    import av

    image = None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        if stream.sample_aspect_ratio and float(stream.sample_aspect_ratio) != 1:
            raise ValueError('非方形像素视频请先转换，不能静默改变画面比例')
        if float(stream.metadata.get('rotate', 0)) % 360:
            raise ValueError('带旋转元数据的视频请先转换后取帧')
        for number, decoded in enumerate(container.decode(stream)):
            if getattr(decoded, 'rotation', 0) % 360:
                raise ValueError('带旋转矩阵的视频请先转换后取帧')
            if number == frame_number:
                image = decoded.to_image()
                break
    if image is None:
        raise ValueError('目标帧无法完整解码或尺寸不一致')
    try:
        with output_png.open('xb') as output:
            image.save(output, format='PNG')
        return {'width': image.width, 'height': image.height}
    finally:
        image.close()


def external(path):
    import av

    def rational(value):
        value = Fraction(value)
        if abs(value.numerator) > 2**53 - 1 or value.denominator > 2**53 - 1:
            raise ValueError('实测时间坐标超出页面可精确表示的整数范围')
        return {'num': value.numerator, 'den': value.denominator}

    headers = source_timing(path)
    videos = [row for row in headers['streams'] if row['kind'] == 'video']
    audios = [row for row in headers['streams'] if row['kind'] == 'audio']
    if len(videos) != 1 or len(audios) > 1:
        raise ValueError('外部take须唯一视频、最多一音轨；请先明确选择轨道并另存，不自动猜轨')
    # Old inspect math/defaults remain untouched. It fully decodes AV; this
    # extra operation verifies every decoded timestamp rather than using only
    # first/last duration as a variable-frame-rate certificate.
    media = inspect(path)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        rate = Fraction(stream.average_rate)
        if not 1 <= float(rate) <= 240 or not math.isfinite(float(rate)):
            raise ValueError('外部take实测帧率无效')
        if stream.sample_aspect_ratio and Fraction(stream.sample_aspect_ratio) != 1:
            raise ValueError('外部take非方形像素，需显式另存转换版，原片保留')
        if float(stream.metadata.get('rotate', 0)) % 360:
            raise ValueError('外部take有旋转元数据，需显式另存转换版，原片保留')
        first = last = tolerance = None
        count, pts_digest = 0, hashlib.sha256()
        for decoded in container.decode(stream):
            if (decoded.pts is None or not decoded.time_base or decoded.time_base <= 0
                    or getattr(decoded, 'rotation', 0) % 360):
                raise ValueError('外部take缺少实测逐帧PTS或带旋转矩阵，不能猜坐标')
            current = decoded.pts * Fraction(decoded.time_base)
            if first is None:
                first = current
                tolerance = Fraction(decoded.time_base) / 2
            if (last is not None and current <= last
                    or abs(current - first - count / rate) > tolerance):
                raise ValueError('逐帧PTS不是实测CFR网格；请显式转换新素材，不静默补帧')
            if (decoded.width, decoded.height) != (media['width'], media['height']):
                raise ValueError('外部take中途改变画幅')
            # A bounded digest, not an unbounded million-frame JSON list.
            pts_digest.update(f'{current.numerator}/{current.denominator}\n'.encode('ascii'))
            last, count = current, count + 1
            if count > 5_000_000:
                raise ValueError('外部take超过五百万帧，请拆分登记')
        if count != media['frames'] or first is None:
            raise ValueError('两次完整解码的帧数不一致，未记录成功')
        video_clock = {'stream_index': stream.index, 'frames': count,
                       'fps': rational(rate), 'first_time': rational(first),
                       'last_time': rational(last), 'end_time': rational(last + 1 / rate),
                       'grid_tolerance_seconds': rational(tolerance),
                       'frame_pts_sha256': pts_digest.hexdigest()}
    audio_clock = None
    if audios:
        with av.open(str(path)) as container:
            stream = container.streams.audio[0]
            stream.codec_context.thread_count = 1
            first = end = None
            samples, pts_digest = 0, hashlib.sha256()
            for decoded in container.decode(stream):
                if (decoded.pts is None or not decoded.time_base or decoded.time_base <= 0
                        or decoded.sample_rate != media['audio_rate']
                        or len(decoded.layout.channels) != media['audio_channels']):
                    raise ValueError('外部take音频缺PTS或中途改变采样格式')
                current = decoded.pts * Fraction(decoded.time_base)
                if first is None:
                    first = current
                end = _pcm_end(decoded, first, samples, decoded.sample_rate,
                               '音频PTS不连续，需显式另存处理，不自动补静音或对齐')
                samples += decoded.samples
                pts_digest.update(f'{current.numerator}/{current.denominator}:{decoded.samples}\n'.encode('ascii'))
            if samples != media['audio_samples'] or first is None:
                raise ValueError('两次完整解码的音频样本数不一致')
            audio_clock = {'stream_index': stream.index, 'samples': samples,
                           'sample_rate': media['audio_rate'], 'channels': media['audio_channels'],
                           'first_time': rational(first), 'end_time': rational(end),
                           'audio_pts_sha256': pts_digest.hexdigest()}
    return {'media': media, 'source_timing': headers,
            'decoded_clock': {'fully_decoded': True, 'video': video_clock, 'audio': audio_clock,
                'normalization_performed': False,
                'zero_origin_film_compatible': video_clock['first_time']['num'] == 0
                    and (audio_clock is None or audio_clock['first_time']['num'] == 0)}}


def external_tail(path, start, end, include_audio, output):
    """One bounded integer RGB/PCM window from the completely verified movie."""
    import av
    import numpy as np

    def digest(file):
        value = hashlib.sha256()
        with file.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024**2), b''):
                value.update(chunk)
        return value.hexdigest()

    original_sha = digest(path)
    evidence = external(path)
    media, clock = evidence['media'], evidence['decoded_clock']
    count = end - start
    if (clock['video']['fps'] != {'num': 24, 'den': 1} or not clock['zero_origin_film_compatible']
            or not 0 <= start < end <= media['frames'] or count not in (5, 22, 39)):
        raise ValueError('续拍尾部须为零起点24fps CFR的精确5/22/39帧窗口')
    if count * media['width'] * media['height'] * 3 > 512 * 1024**2:
        raise ValueError('续拍RGB尾部超过512MiB，请显式处理新素材，未自动缩放')
    pixels = []
    with av.open(str(path)) as container:
        container.streams.video[0].codec_context.thread_count = 1
        for index, decoded in enumerate(container.decode(video=0)):
            if start <= index < end:
                pixels.append(decoded.to_ndarray(format='rgb24'))
            if index + 1 == end:
                break
    if len(pixels) != count:
        raise ValueError('未解出完整续拍RGB尾部')
    frames = np.stack(pixels)
    audio = np.empty((0, 0), dtype=np.float32)
    interval = None
    if include_audio:
        audio_clock = clock['audio']
        if not audio_clock or audio_clock['channels'] != 2:
            raise ValueError('续拍音频须实际双声道，未自动复制或混音')
        rate = audio_clock['sample_rate']
        if start * rate % 24 or end * rate % 24:
            raise ValueError('音频窗不是整数原始样本边界，不舍入')
        first, last = start * rate // 24, end * rate // 24
        if last > audio_clock['samples'] or (last-first)*2*4 > 64*1024**2:
            raise ValueError('音频尾部不完整或超过64MiB')
        chunks, offset = [], 0
        with av.open(str(path)) as container:
            stream = container.streams.audio[0]
            stream.codec_context.thread_count = 1
            converter = av.AudioResampler(format='fltp', layout=stream.layout, rate=rate)
            for decoded in container.decode(stream):
                for converted in converter.resample(decoded):
                    samples = converted.to_ndarray()
                    if samples.dtype != np.float32 or samples.shape != (2, converted.samples):
                        raise ValueError('音频PCM解码布局异常')
                    left, right = max(first-offset, 0), min(last-offset, converted.samples)
                    if left < right:
                        chunks.append(samples[:, left:right].copy())
                    offset += converted.samples
                if offset >= last:
                    break
        audio = np.concatenate(chunks, axis=1) if chunks else audio
        if audio.shape != (2, last-first) or not np.isfinite(audio).all():
            raise ValueError('实际PCM尾部样本数或有限值无效')
        interval = [first, last]
    if digest(path) != original_sha:
        raise ValueError('外片在尾部解码时改变，未交付')
    # Server-created new output only; no object/pickle data and no overwrite.
    with output.open('xb') as handle:
        np.savez(handle, frames=frames, audio=audio)
    return {'evidence': evidence, 'media_sha256': original_sha,
            'frame_interval': [start, end], 'sample_interval': interval,
            'frames_shape': list(frames.shape), 'audio_shape': list(audio.shape),
            'output_sha256': digest(output),
            'audio_format': 'float32_planar_no_rate_or_channel_change' if include_audio else None}


def editorial_clock(path):
    """Keep embedded source timecode separate from the media's decoded PTS."""
    import av
    import re

    evidence = external(path)
    with av.open(str(path)) as container:
        tags = {value for metadata in [container.metadata, *(s.metadata for s in container.streams if s.type in ('video','data'))]
                for key,value in metadata.items() if key.casefold()=='timecode'}
    if len(tags)>1:
        raise ValueError('源文件内嵌时码冲突，不能确定 EDL 源入出点')
    origin = 0
    if tags:
        match = re.fullmatch(r'(\d{2}):(\d{2}):(\d{2}):(\d{2})', tags.pop(), flags=re.ASCII)
        if match is None:
            raise ValueError('源文件内嵌时码不是明确的非丢帧时码')
        h,m,s,f = map(int, match.groups())
        if h>=24 or m>=60 or s>=60 or f>=24:
            raise ValueError('24fps 源文件的内嵌时码超出范围')
        origin = ((h*60+m)*60+s)*24+f
    return {'evidence': evidence, 'source_timecode_start_frame': origin}


def mix_pcm_clock(path):
    """Stream-verify the actual sample clock before aligning an imported stem."""
    import av

    with av.open(str(path)) as src:
        if len(src.streams.audio)!=1:
            raise ValueError('混音素材需要唯一可选择的音轨，不自动猜测多音轨来源')
        stream=src.streams.audio[0]
        stream.codec_context.thread_count=1
        rate,channels=stream.codec_context.sample_rate,stream.codec_context.channels
        if not rate or not channels:
            raise ValueError('混音音轨缺少采样率或声道')
        first=last=None
        total=0
        points=hashlib.sha256()
        for frame in src.decode(stream):
            if (frame.pts is None or not frame.time_base or frame.time_base<=0
                    or frame.sample_rate!=rate or len(frame.layout.channels)!=channels or frame.samples<=0):
                raise ValueError('混音音轨缺少连续 PTS 或中途改变采样率、声道')
            at=Fraction(frame.pts)*frame.time_base
            if first is None:
                first=at
            last = _pcm_end(frame, first, total, rate, '独立音轨有 PTS 间隙或重叠；请先另存校准版本，不暗中跳样本')
            total+=frame.samples
            points.update(f'{at.numerator}/{at.denominator}:{frame.samples}\n'.encode('ascii'))
        if first is None:
            raise ValueError('混音音轨没有可读样本')
        return {'sample_rate':rate,'channels':channels,'samples':total,'first_time':_rational(first),
                'end_time':_rational(last),'pts_sha256':points.hexdigest()}


_KEYS = {
    'inspect': {'op', 'path'}, 'batch': {'op', 'path'}, 'metadata': {'op', 'path'},
    'source_timing': {'op', 'path'},
    'external': {'op', 'path'},
    'editorial_clock': {'op', 'path'},
    'mix_pcm_clock': {'op', 'path'},
    'external_tail': {'op', 'path', 'start_frame', 'end_frame', 'include_audio', 'output_npz'},
    'delivery_readback': {'op', 'path'},
    'video_colour_probe': {'op', 'path'},
    'validate': {'op', 'path', 'kind'},
    'frame': {'op', 'path', 'frame_number', 'output_png'},
    'dialogue_audio': {'op', 'path', 'output_npy'},
    'dialogue_picture': {'op', 'path'},
}


def dispatch(request):
    if not isinstance(request, dict):
        raise ValueError('媒体请求必须是 JSON 对象')
    op = request.get('op')
    if not isinstance(op, str) or op not in _KEYS or set(request) != _KEYS[op]:
        raise ValueError('媒体请求操作或字段无效')
    path = _input_path(request['path'])
    if op == 'delivery_readback':
        return inspect(path, delivery_format=True)
    if op == 'video_colour_probe':
        return video_colour_probe(path)
    if op == 'dialogue_audio':
        return dialogue_audio(path, _new_array_path(request['output_npy']))
    if op == 'dialogue_picture':
        return dialogue_picture(path)
    if op == 'editorial_clock':
        return editorial_clock(path)
    if op == 'mix_pcm_clock':
        return mix_pcm_clock(path)
    if op == 'external_tail':
        start, end, include = (request[key] for key in ('start_frame', 'end_frame', 'include_audio'))
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= 5_000_000
                or end-start not in (5, 22, 39) or type(include) is not bool):
            raise ValueError('外片尾部请求须精确整数帧窗口和显式音频政策')
        output = Path(request['output_npz'])
        if (not output.is_absolute() or output.suffix.lower() != '.npz' or not output.parent.is_dir()
                or output.exists() or output.is_symlink()):
            raise ValueError('尾部输出须已存在目录内的新绝对NPZ路径')
        return external_tail(path, start, end, include, output.parent.resolve(strict=True)/output.name)
    if op == 'validate':
        if request['kind'] not in ('audio', 'video'):
            raise ValueError('素材种类无效')
        return validate(path, request['kind'])
    if op == 'frame':
        number = request['frame_number']
        if type(number) is not int or number < 0 or number > 2**53-1:
            raise ValueError('请选择有效非负整数帧号')
        return frame(path, number, _output_path(request['output_png']))
    return {'inspect': inspect, 'batch': batch, 'metadata': metadata, 'source_timing': source_timing, 'external': external}[op](path)


def main():
    try:
        raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError('媒体请求超过 64 KiB')
        request = json.loads(raw.decode('utf-8'))
        result = dispatch(request)
        encoded = json.dumps({'ok': True, 'result': result}, ensure_ascii=False, allow_nan=False)
        code = 0
    except Exception as error:
        encoded = json.dumps({'ok': False, 'error': str(error)}, ensure_ascii=False, allow_nan=False)
        code = 1
    sys.stdout.buffer.write(encoded.encode('utf-8') + b'\n')
    sys.stdout.buffer.flush()
    return code


if __name__ == '__main__':
    raise SystemExit(main())
