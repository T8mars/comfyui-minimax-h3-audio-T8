"""Editable word intervals, manual speakers, and separate translations."""
from __future__ import annotations

from copy import deepcopy


SCHEMA = 't8.director.caption_words.v1'


def _fields(row, expected):
    if not isinstance(row,dict) or set(row)!=set(expected):
        raise ValueError('逐词校订字段缺失或包含未声明内容')


def _integer(value, low, high):
    return type(value) is int and low<=value<=high


def _plain(value, *, limit, multiline=True):
    if not isinstance(value,str) or len(value)>limit or '\x00' in value or (not multiline and any(c in value for c in '\n\r')):
        raise ValueError('逐词字幕文字须为有界、无 NUL 的纯文字；说话人只允许一行')


def new_review(words, samples):
    return {'schema':SCHEMA,'mode':'cue_draft','samples':samples,'words':words,'translations':[]}


def source_snapshot(review):
    return {'samples':review['samples'],'words':[{'id':word['id'],'source':word['source']}
                                                for word in review['words'] if word['source'] is not None]}


def validate_review(review, track):
    _fields(review,('schema','mode','samples','words','translations'))
    if (review['schema']!=SCHEMA or review['mode'] not in ('cue_draft','word_review')
            or not _integer(review['samples'],1,2**53-1) or track['source']['kind']!='recognized_audio'
            or track['clock']!={'unit':'samples','rate':16000}):
        raise ValueError('逐词校订必须绑定实际识别回执和 16kHz 源时间轴')
    words=review['words']
    if not isinstance(words,list) or len(words)>30000:
        raise ValueError('逐词校订词表超出可编辑范围，请按镜头分段识别')
    previous=-1
    ids=set()
    for word in words:
        _fields(word,('id','source','start','end','text','speaker'))
        raw,wid=word['source'],word['id']
        if (not _integer(wid,-(2**53-1),2**53-1) or wid in ids or not _integer(word['start'],0,review['samples']-1)
                or not _integer(word['end'],word['start']+1,review['samples'])):
            raise ValueError('逐词入点／出点必须落在实测音轨内；原始身份和边界不可重写')
        if raw is None:
            if wid>=0:
                raise ValueError('补录词必须有独立标记，不冒充原始识别词')
        else:
            _fields(raw,('start','end','text','group','join_left'))
            if (wid<=previous or not _integer(raw['start'],0,review['samples']-1)
                    or not _integer(raw['end'],raw['start']+1,2**53-1) or not _integer(raw['group'],0,2**53-1)
                    or type(raw['join_left']) is not bool):
                raise ValueError('原始词记录不完整或顺序失真')
            _plain(raw['text'],limit=1024)
            previous=wid
        _plain(word['text'],limit=1024)
        _plain(word['speaker'],limit=48,multiline=False)
        ids.add(wid)
    translations=review['translations']
    if not isinstance(translations,list) or len(translations)>4096:
        raise ValueError('译文区间须为列表且不超过 4096 条')
    indices={word['id']:i for i,word in enumerate(words)}
    seen=set()
    for translation in translations:
        _fields(translation,('first','last','text'))
        a,b=translation['first'],translation['last']
        if (type(a) is not int or type(b) is not int or a not in indices or b not in indices
                or indices[a]>indices[b] or (a,b) in seen):
            raise ValueError('每条译文须绑定同镜一段有序源词；相同词区间不可重复')
        _plain(translation['text'],limit=4000)
        if not translation['text'].strip():
            raise ValueError('译文不能为空；请删除不需要的译文区间')
        seen.add((a,b))
    return indices


def _numbered_cue(words, text, speaker=None):
    tag=speaker.strip() if speaker else ''
    return {'start':min(word['start'] for word in words),'end':max(word['end'] for word in words),
            'text':f'{tag}: {text}' if tag else text,
            'word_span':{'first':words[0]['id'],'last':words[-1]['id']},'manual_speaker':tag or None}


def _source_cues(words):
    groups=[]
    for word in words:
        identity=(word['source']['group'] if word['source'] is not None else word['id'],word['speaker'].strip())
        if not groups or groups[-1][0]!=identity:
            groups.append((identity,[]))
        groups[-1][1].append(word)
    out=[]
    for (_,name),group in groups:
        text=''
        visible=[]
        for word in group:
            value=word['text'].strip()
            if value:
                visible.append(word)
                text+=(' ' if text and not (word['source'] or {}).get('join_left') else '')+value
        if text:
            out.append(_numbered_cue(visible,text,name))
    return out


def render_tracks(payload):
    """Project one review onto legacy raw source cues and an independent track."""
    normal={**payload,'tracks':[]}
    translated={**payload,'tracks':[]}
    for track in payload['tracks']:
        if not isinstance(track,dict) or 'word_review' not in track:
            normal['tracks'].append(track)
            continue
        review=track['word_review']
        indices=validate_review(review,track)
        words=review['words']
        original={key:value for key,value in track.items() if key!='word_review'}
        if review['mode']=='word_review':
            original['cues']=_source_cues(words)
        normal['tracks'].append(original)
        lines=[]
        for row in review['translations']:
            refs=words[indices[row['first']]:indices[row['last']]+1]
            names={ref['speaker'].strip() for ref in refs}
            speaker=next(iter(names)) if len(names)==1 else None
            lines.append(_numbered_cue(refs,row['text'],speaker))
        if lines:
            translated['tracks'].append({**deepcopy(original),'cues':lines})
    return normal,translated
