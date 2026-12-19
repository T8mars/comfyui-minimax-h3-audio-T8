"""Director post-production mixer: one deterministic PCM path for all outputs."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
import wave

import numpy as np

from .audio_duck import duck_parameters


RATE, FPS, CHANNELS, SAMPLE_BYTES = 48000, 24, 2, 2
HOP = RATE // FPS
ROLES = ('original', 'dialogue', 'music')
_MAX_SAMPLES = (0xFFFFFFFF-36)//(CHANNELS*SAMPLE_BYTES)


def fields(row, expected):
    if not isinstance(row, dict) or set(row) != set(expected):
        raise ValueError('波形混音操作的字段不完整或有未声明字段')


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def validate_recipe(config, source_sizes, frames):
    if not _integer(frames, 1, _MAX_SAMPLES//HOP):
        raise ValueError('混音时长超出 48kHz 标准 WAV 容量，请分段制作')
    fields(config, ('tracks','duck'))
    if not isinstance(config['tracks'],dict) or set(config['tracks']) != set(source_sizes) or not set(source_sizes) <= set(ROLES):
        raise ValueError('混音设置不对应已固定的音轨')
    for key,track in config['tracks'].items():
        fields(track, ('in_frame','out_frame','place_frame','fade_in','fade_out','muted','points'))
        start,end,place = (track[k] for k in ('in_frame','out_frame','place_frame'))
        measured_frames = (source_sizes[key]+HOP-1)//HOP
        if (not _integer(start,0,measured_frames-1) or not _integer(end,start+1,measured_frames)
                or not _integer(place,0,frames-(end-start))):
            raise ValueError('音轨裁切必须落在实际源范围及固定的整片帧数内')
        length = end-start
        if (not _integer(track['fade_in'],0,length) or not _integer(track['fade_out'],0,length-track['fade_in'])
                or type(track['muted']) is not bool):
            raise ValueError('淡入和淡出须位于裁切窗口内，且不能重叠')
        points = track['points']
        if not isinstance(points,list) or not 1 <= len(points) <= 512:
            raise ValueError('每轨须保留 1–512 个增益关键点')
        before = place-1
        for point in points:
            fields(point, ('frame','gain_db10'))
            if not _integer(point['frame'],before+1,place+length) or not _integer(point['gain_db10'],-600,120):
                raise ValueError('增益点须按整片帧严格递增、位于裁切范围内，音量为 -60 至 +12 dB')
            before = point['frame']
    duck = config['duck']
    fields(duck, ('enabled','amount','from'))
    if type(duck['enabled']) is not bool or not _integer(duck['amount'],0,100) or duck['from'] not in ('original','dialogue'):
        raise ValueError('避让须明确开关、深度 0–100% 及对白来源')
    if duck['enabled'] and ('music' not in source_sizes or duck['from'] not in source_sizes):
        raise ValueError('避让需要音乐轨和选定的独立对白或明确使用的原声轨')
    return config


def defaults(source_sizes, frames):
    return {'tracks':{role:{'in_frame':0,'out_frame':min(frames,(size+HOP-1)//HOP),'place_frame':0,
                            'fade_in':0,'fade_out':0,'muted':role=='original' and 'dialogue' in source_sizes,
                            'points':[{'frame':0,'gain_db10':-60 if role=='music' else 0}]}
                      for role,size in source_sizes.items()},
            'duck':{'enabled':False,'amount':50,'from':'dialogue' if 'dialogue' in source_sizes else 'original'}}


def _track_block(source, track, first, end, solo=False):
    result = np.zeros((end-first,CHANNELS),dtype=np.float64)
    if track['muted'] and not solo:
        return result
    start = track['place_frame'] * HOP
    source_start = track['in_frame']*HOP
    intended = (track['out_frame']-track['in_frame'])*HOP
    lo,hi = max(first,start),min(end,start+intended,start+len(source)-source_start)
    if hi <= lo:
        return result
    ticks = np.arange(lo,hi,dtype=np.int64)
    gain_db = np.interp(ticks,[p['frame']*HOP for p in track['points']], [p['gain_db10'] for p in track['points']])
    envelope = np.power(10.0,gain_db/200.0)
    audible = min(intended,len(source)-source_start)
    attack, release = track['fade_in']*HOP, track['fade_out']*HOP
    if 1 < audible <= attack+release:
        # A last frame may contain fewer than HOP samples. Fit the ramps
        # to actual sample intervals and share one full-gain sample.
        attack = round((audible-1)*attack/(attack+release))
        release = audible-1-attack
    if attack:
        envelope *= np.minimum(1,(ticks-start)/attack)
    if release:
        envelope *= np.clip((start+audible-1-ticks)/release,0,1)
    sl = slice(source_start+lo-start,source_start+hi-start)
    result[lo-first:hi-first] = (source[sl].astype(np.float64)*envelope[:,None])/32768
    return result


def _duck_block(source, track, first, end, amount):
    window, threshold = duck_parameters(RATE)
    pad = window//2
    voice = _track_block(source,track,first-pad,end+window-pad-1)
    smoothed = np.cumsum(np.r_[0,np.mean(np.abs(voice),axis=1)],dtype=np.float64)
    activity = np.clip((smoothed[window:]-smoothed[:-window])/(window*threshold),0,1)
    return 1-(amount/100)*activity


def peaks(source, columns=144):
    """Compact min/max waveform overview; values remain in signed PCM16 units."""
    if not len(source):
        return []
    cut = np.linspace(0,len(source),min(columns,len(source))+1,dtype=np.int64)
    return [[int(source[a:b].min()),int(source[a:b].max())] for a,b in zip(cut[:-1],cut[1:])]


@contextmanager
def _new_wav_target(target):
    """An interrupted mix must not leave a playable but incomplete WAV."""
    output = target.open('xb')
    created = None
    try:
        with output:
            created = os.fstat(output.fileno())
            with wave.open(output, 'wb') as wav:
                yield wav
    except BaseException:
        # Never unlink an existing file or a replacement supplied by another writer.
        try:
            if created is not None and os.path.samestat(created, target.lstat()):
                target.unlink()
        except OSError:
            pass
        raise


def render_wav(sources, config, frames, target, *, solo=None, block=48000):
    """Write fixed-rate, sample-accurate stereo WAV. No limiter or model calls."""
    if type(block) is not int or block < 1:
        raise ValueError('混音块大小必须是正整数样本数')
    if not sources:
        raise ValueError('混音至少需要一条音轨')
    if any(not isinstance(source, np.ndarray) or source.dtype != np.dtype('<i2')
           or source.ndim!=2 or source.shape[1]!=CHANNELS or not len(source)
           for source in sources.values()):
        raise ValueError('波形必须为已校验的 48kHz 双声道 PCM16')
    validate_recipe(config,{role:len(source) for role,source in sources.items()},frames)
    if solo is not None and solo not in sources:
        raise ValueError('独奏音轨不存在')
    tracks,duck = config['tracks'],config['duck']
    digest = hashlib.sha256()
    peak = 0
    with _new_wav_target(target) as wav:
        wav.setparams((CHANNELS,SAMPLE_BYTES,RATE,0,'NONE','not compressed'))
        for start in range(0,frames*HOP,block):
            end = min(frames*HOP,start+block)
            mixed = np.zeros((end-start,CHANNELS),dtype=np.float64)
            for role in ROLES:
                if role not in sources or (solo is not None and solo!=role):
                    continue
                signal = _track_block(sources[role],tracks[role],start,end,solo=solo is not None)
                # Solo permits hearing a muted stem, by itself and without sidechain.
                if role=='music' and solo is None and duck['enabled'] and duck['amount']:
                    signal *= _duck_block(sources[duck['from']],tracks[duck['from']],start,end,duck['amount'])[:,None]
                mixed += signal
            min_value, max_value = float(mixed.min()),float(mixed.max())
            # PCM16 has -32768 but no +32768. Do not silently clip the
            # positive endpoint or allow it to wrap on the signed cast.
            if min_value < -1-1e-12 or np.rint(max_value*32768) > 32767:
                raise ValueError('混音超出 0 dBFS；请降低相关轨道增益，没有自动压缩或归一化')
            peak = max(peak,abs(min_value),abs(max_value))
            raw = np.rint(mixed*32768).astype('<i2').tobytes()
            digest.update(raw)
            wav.writeframesraw(raw)
    return {'rate':RATE,'channels':CHANNELS,'samples':frames*HOP,'pcm_sha256':digest.hexdigest(),
            'peak_ppm':round(peak*1_000_000),'solo':solo}
