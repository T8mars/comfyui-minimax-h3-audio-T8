"""Independent cut-draft clocks; no mutation of media or model input timing."""
from copy import deepcopy
from fractions import Fraction

import numpy as np


def _pcm(block, rate):
    raw = np.asarray(block)
    if (type(rate) is not int or not 8000 <= rate <= 192000 or raw.ndim != 2
            or not 1 <= raw.shape[0] <= 8 or raw.shape[1] < rate//10
            or raw.dtype.kind != 'f' or not np.isfinite(raw).all()):
        raise ValueError('需要 PCM 浮点声道、真实采样率及至少 0.1 秒音频')
    return raw


def _envelope(pcm, rate):
    hop = max(1, rate//200)  # 5ms resolution, timestamps are integer samples.
    frames = pcm.shape[-1]//hop
    if frames == 0:
        raise ValueError('音频太短，无法建立节奏时钟')
    power = np.mean(np.square(pcm[:,:frames*hop].reshape(pcm.shape[0],frames,hop),dtype=np.float64),axis=(0,2))
    # Include the last short block at its actual length, without padding the PCM.
    tail = pcm[:, frames*hop:]
    if tail.size:
        power = np.append(power, np.mean(np.square(tail, dtype=np.float64)))
    return hop, np.sqrt(power)


def music_beats(pcm, rate):
    """Local transients, not a global-tempo or guessed time-signature claim."""
    pcm = _pcm(pcm,rate)
    hop, envelope = _envelope(pcm,rate)
    floor = float(np.median(envelope))
    peak = float(np.max(envelope))
    if peak < 1e-5:
        return []
    # Rise against the preceding local energy, excluding loudness plateaus.
    old = np.maximum.reduce([np.pad(envelope[:-rise],(rise,0)) for rise in (1,2,3,4)])
    novelty = np.maximum(0,envelope-old)
    baseline = float(np.median(novelty))
    mad = float(np.median(np.abs(novelty-baseline)))
    active = novelty[novelty>max(.0004,peak*.018)]
    if not len(active):
        return []
    threshold = max(.0004, baseline+8*mad, float(np.quantile(active,.75))*.105, floor*.035)
    accent = float(np.quantile(active,.80))
    separation = max(1, round(Fraction(rate,7*hop)))
    starts = []
    for i in np.flatnonzero(novelty>=threshold):
        i=int(i)
        if starts and i-starts[-1][0]<separation:
            if novelty[i]>starts[-1][1]*1.5:
                starts[-1]=(i,novelty[i])
            continue
        starts.append((i,novelty[i]))
    candidates = []
    for i,rise in starts:
        sample = i*hop
        low = max(0,sample-hop)
        high = min(pcm.shape[-1],sample+hop)
        actual = np.max(np.abs(pcm[:,low:high]),axis=0)
        crossing = np.flatnonzero(actual>=max(.0004,float(rise)*.16))
        if len(crossing):
            sample=low+int(crossing[0])
        candidate = 'accent' if rise>=accent*.87 else 'beat'
        # Keep the six-decimal strength as fixed-point integer on the JSON wire.
        # A browser round trip would otherwise serialize saturated 1.0 as 1.
        candidates.append({'sample':sample,'kind':candidate,'strength_ppm':round(1_000_000*min(1.0,float(rise)/max(accent,1e-6))),
                           'source':'detected_transient'})
    return candidates


def speech_pauses(pcm, rate, *, quiet_db=-35, minimum_ms=450):
    """Only use a separately selected dialogue track, never infer speech from music."""
    pcm = _pcm(pcm,rate)
    if type(quiet_db) not in (int,float) or not -90<=quiet_db<=-6 or type(minimum_ms) is not int or not 80<=minimum_ms<=15000:
        raise ValueError('对白停顿阈值或最短时长无效')
    hop, values = _envelope(pcm,rate)
    threshold = 10**(quiet_db/20)
    silent = values<=threshold
    minimum = Fraction(rate*minimum_ms, 1000)

    def active_samples(block):
        power = np.mean(np.square(block, dtype=np.float64), axis=0)
        return np.flatnonzero(power > threshold**2)

    edges = np.flatnonzero(np.diff(np.r_[False,silent,False]))
    result = []
    for first,last in zip(edges[::2],edges[1::2]):
        start,stop = int(first)*hop,int(last)*hop
        # Leading/trailing silence is not a pause between two utterances.
        if start==0 or last==len(values) or stop-start+2*hop < minimum:
            continue
        # The two straddling blocks can each hide up to one hop of real
        # silence. Refine only these edges before comparing sample counts.
        before = active_samples(pcm[:, start-hop:start])
        after = active_samples(pcm[:, stop:stop+hop])
        if before.size:
            start = start-hop+int(before[-1])+1
        if after.size:
            stop += int(after[0])
        if stop-start < minimum:
            continue
        result.append({'sample':(start+stop)//2,'start_sample':start,'end_sample':stop,
                       'kind':'pause','source':'dialogue_track_quiet_interval'})
    return result


def music_bars(beats, anchors):
    """Count from explicit beat/downbeat anchors; local tempo may vary."""
    if not isinstance(beats,list) or any(not isinstance(row,dict) or type(row.get('sample')) is not int or row['sample']<0 for row in beats):
        raise ValueError('拍点需要实际非负采样位置')
    positions = [row['sample'] for row in beats]
    if positions!=sorted(set(positions)):
        raise ValueError('拍点必须严格递增；不会重排或合并')
    if not isinstance(anchors,list) or any(not isinstance(row,dict) or set(row)!={'sample','beats_per_bar'} or type(row['sample']) is not int
            or row['sample'] not in positions or type(row['beats_per_bar']) is not int or not 1<=row['beats_per_bar']<=16 for row in anchors):
        raise ValueError('小节必须明确映射到实际拍点，并填写该段拍号')
    indices = [positions.index(row['sample']) for row in anchors]
    if indices!=sorted(set(indices)):
        raise ValueError('小节起拍须按源轨时间顺序且不重复')
    result = []
    for i,(at,anchor) in enumerate(zip(indices,anchors)):
        end = indices[i+1] if i+1<len(indices) else len(beats)
        for j in range(at,end,anchor['beats_per_bar']):
            result.append({'sample':positions[j],'kind':'bar','source':'anchored_beat_count','anchor_sample':anchor['sample']})
    return result


def to_frames(markers, sample_rate, *, offset_frames=0, fps=24):
    if any(type(value) is not int for value in (sample_rate,offset_frames,fps)) or sample_rate<=0 or fps<=0:
        raise ValueError('切点时钟需采样率、整数帧偏移和明确帧率')
    result=[]
    for marker in markers:
        if type(marker.get('sample')) is not int or marker['sample']<0:
            raise ValueError('标记未绑定到源轨真实采样位置')
        at=Fraction(marker['sample']*fps,sample_rate)+offset_frames
        result.append({**marker,'frame':round(at),'frame_time':{'num':at.numerator,'den':at.denominator}})
    return result


def make_cut_draft(positions, markers, fps=24):
    if (type(fps) is not int or fps<=0 or not isinstance(positions,list) or len(positions)<2
            or any(type(frame) is not int for frame in positions) or positions[0]!=0 or positions!=sorted(set(positions))):
        raise ValueError('请以整片明确、严格递增的整数帧剪辑边界建立切点草稿')
    if (not isinstance(markers,list) or any(not isinstance(row,dict) or type(row.get('frame')) is not int or not 0<=row['frame']<=positions[-1] for row in markers)):
        raise ValueError('吸附标记须位于当前整片的实际帧范围')
    return {'fps':fps,'positions':list(positions),'source_positions':list(positions),'markers':deepcopy(markers),
            'locked':[False]*(len(positions)-1),'snap':True}


def change_cut(draft,index,frame,*,snap_radius=3):
    edges,locked=draft['positions'],draft['locked']
    if (type(index) is not int or not 0<index<len(edges)-1 or type(frame) is not int
            or not edges[index-1]<frame<edges[index+1] or type(snap_radius) is not int or not 0<=snap_radius<=draft['fps']):
        raise ValueError('拖动切点必须保持镜头顺序和正长度')
    if locked[index-1] or locked[index]:
        raise ValueError('相邻镜头时长已锁定，切点不移动')
    if draft['snap']:
        priority={'bar':0,'accent':1,'pause':2,'beat':3}
        candidates=[row for row in draft['markers'] if edges[index-1]<row['frame']<edges[index+1]
                    and abs(frame-row['frame'])<=snap_radius]
        if candidates:
            frame=min(candidates,key=lambda row:(abs(frame-row['frame']),priority.get(row['kind'],9),row['frame']))['frame']
    changed=deepcopy(draft)
    changed['positions'][index]=frame
    return changed
