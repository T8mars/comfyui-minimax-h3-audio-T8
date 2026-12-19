from copy import deepcopy
from fractions import Fraction
import json
import wave

import numpy as np
import pytest

from h3_audio_t8_pkg.director_dialogue import _pcm
from h3_audio_t8_pkg.director_rhythm import change_cut, make_cut_draft, music_bars, music_beats, speech_pauses, to_frames


def record(path, pcm, rate):
    with wave.open(str(path),'wb') as wav:
        wav.setnchannels(pcm.shape[0])
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(np.round(np.clip(pcm,-1,1).T*32767).astype('<i2').tobytes())


def audio_fixture(tmp_path):
    rate=44100
    pcm=np.zeros((2,rate*10))
    expected=[Fraction(value,100) for value in (16,71,126,181,236,291,328,365,402,439,476,513,550,587)]
    for i,at in enumerate(expected):
        sample=round(at*rate)
        x=np.arange(rate//33)/rate
        shape=np.exp(-x*65)*np.cos(x*np.pi*(250 if i%3 else 145))
        # The stereo lanes are intentionally inverted: signed mono averaging would erase them.
        amp=.22 if i==0 else (.72 if i in [1,5,9,13] else .37)
        pcm[:,sample:sample+len(shape)]=np.stack([shape,-shape])*amp
    speech=np.zeros((1,rate*10))
    for start,stop in [(Fraction(9,10),Fraction(31,10)),(Fraction(56,10),Fraction(77,10))]:
        lo,hi=round(start*rate),round(stop*rate)
        x=np.arange(hi-lo)/rate
        speech[0,lo:hi]=.27*np.sin(x*np.pi*380)*(0.8+.2*np.cos(x*np.pi*4))
    music,dialogue=tmp_path/'pickup-tempo.wav',tmp_path/'dialogue-pause.wav'
    record(music,pcm,rate)
    record(dialogue,speech,rate)
    return music,dialogue,expected,rate


def test_decoded_stereo_weak_pickup_variable_tempo_and_spoken_pause(tmp_path):
    music,dialogue,expected,rate=audio_fixture(tmp_path)
    audio,meta=_pcm(music,tmp_path/'music.npy')
    assert meta['channels']==2 and meta['sample_rate']==rate and meta['first_time']=={'num':0,'den':1}
    beats=music_beats(audio['waveform'][0].numpy(),rate)
    assert len(beats)==len(expected)
    observed=[Fraction(row['sample'],rate) for row in beats]
    assert all(abs(a-b)<Fraction(1,100) for a,b in zip(observed,expected))
    assert beats[0]['kind']=='beat' and beats[1]['kind']=='accent'
    assert observed[2]-observed[1]==pytest.approx(.55,abs=.012)
    assert observed[7]-observed[6]==pytest.approx(.37,abs=.012)
    bars=music_bars(beats,[{'sample':beats[1]['sample'],'beats_per_bar':4},
                           {'sample':beats[9]['sample'],'beats_per_bar':3}])
    assert [row['sample'] for row in bars]==[beats[i]['sample'] for i in (1,5,9,12)]
    assert bars[0]['sample']!=beats[0]['sample']   # pickup is not asserted to be beat one
    assert music_bars(beats,[])==[]
    speech,voice=_pcm(dialogue,tmp_path/'voice.npy')
    assert voice['channels']==1
    pauses=speech_pauses(speech['waveform'][0].numpy(),rate)
    assert len(pauses)==1
    pause=pauses[0]
    assert abs(Fraction(pause['start_sample'],rate)-Fraction(31,10))<=Fraction(1,100)
    assert abs(Fraction(pause['end_sample'],rate)-Fraction(56,10))<=Fraction(1,100)
    assert to_frames(pauses,rate)[0]['frame']==104
    assert to_frames([{'sample':6615}],rate,offset_frames=9,fps=24)[0]['frame_time']=={'num':63,'den':5}


def test_locked_lengths_and_optional_snapping_do_not_change_original_cut_positions():
    cue={'sample':264600,'kind':'accent','frame':144}
    start=[0,60,142,240]
    created=make_cut_draft(start,[cue])
    before=deepcopy(created)
    snapped=change_cut(created,2,143)
    assert snapped['positions']==[0,60,144,240]
    assert created==before and start==[0,60,142,240]
    free=change_cut({**created,'snap':False},2,143)
    assert free['positions']==[0,60,143,240] and free['source_positions']==start
    exported=json.loads(json.dumps(snapped))
    assert exported==snapped
    assert change_cut(exported,2,143)==snapped
    with pytest.raises(ValueError,match='时长已锁定'):
        change_cut({**exported,'locked':[False,False,True]},2,143)
    with pytest.raises(ValueError,match='正长度'):
        change_cut(exported,2,60)


def test_transient_inside_final_partial_hop_survives():
    audio = np.zeros((2, 48000 + 73), dtype=np.float32)
    audio[:, 48020:] = [[.6], [-.6]]
    assert [mark['sample'] for mark in music_beats(audio, 48000)] == [48020]
    assert music_beats(audio[:, :48000], 48000) == []


def test_dialogue_minimum_uses_samples_not_rounded_analysis_windows():
    rate = 44100
    start = 4410
    stop = start + 19845  # exactly 450 ms; neither edge is on a 220-sample hop
    audio = np.full((1, rate), .4, dtype=np.float32)
    audio[:, start:stop] = 0
    pauses = speech_pauses(audio, rate)
    assert [(p['start_sample'], p['end_sample']) for p in pauses] == [(start, stop)]
    audio[:, stop-1] = .4
    assert speech_pauses(audio, rate) == []
    audio[:, start:] = 0
    assert speech_pauses(audio, rate) == []
