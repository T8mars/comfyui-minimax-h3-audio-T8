"""Native 896×512 frozen media; overlapped manual speakers, words and sidecars."""
import asyncio
from copy import deepcopy
from fractions import Fraction
from uuid import uuid4

from aiohttp.test_utils import TestClient, TestServer

from h3_audio_t8_pkg import director_caption_asr as asr
from h3_audio_t8_pkg import director_captions as captions
from h3_audio_t8_pkg import director_routes, speech_verification as speech
from h3_audio_t8_pkg.director_film import prepare_film
from h3_audio_t8_pkg.director_project import file_sha
from test_director_caption_routes import routes_for
from test_director_captions import payload, rational
from test_director_editorial import fixture as editorial_fixture


def fixture(tmp_path, monkeypatch):
    store,output,project,records,_=editorial_fixture(tmp_path,browser=True)
    model=tmp_path/'fixture-not-used-by-transcriber';model.mkdir()
    (model/'model.bin').write_bytes(b'not a model, deterministic engine override');(model/'config.json').write_text('{}')
    monkeypatch.setattr(speech,'resolve_asr_model_directory',lambda _:model)
    def transcribe(audio,*_,cancel_check):
        assert audio['sample_rate']==16000 and audio['waveform'].shape[-1]>=26000
        cancel_check()
        return {'text':'Hello camera. Ready.', 'language':'en',
                'words':[{'word':'Hello','start':.22,'end':.46},
                         {'word':' camera.','start':.43,'end':.62},
                         {'word':' Ready.','start':.93,'end':1.01}],
                'untimed_words':[{'word':'untimed','start':None,'end':None}]}
    monkeypatch.setattr(speech,'transcribe_audio',transcribe)
    return store,output,project,records,model


def test_word_review_bilingual_sidecars_edit_and_reopen_exact_intervals(tmp_path,monkeypatch):
    store,output,project,records,model=fixture(tmp_path,monkeypatch)
    film=prepare_film(store,project,records,output)
    later=prepare_film(store,project,records,output)
    changed=deepcopy(project);changed['doc']['shots'][0]['filmTrim']['out_frame']=24
    mismatch=prepare_film(store,changed,records,output)
    assert film['ready'] and later['id']!=film['id'] and all(x['media']['width']*x['media']['height']>=400000 for x in film['entries'])
    owner=project['id'];jid=str(uuid4());shot=film['entries'][0]
    asr.reserve_asr(store,owner,film['id'],jid,{'film_sha256':film['sha256'],'shot_id':shot['shot_id'],
                    'model_directory':str(model),'language':'English','cpu_threads':2})
    assert asr.run_asr(store,owner,film['id'],jid)['state']=='success'
    track=asr.recognized_track(store,owner,film['id'],jid)['track']
    backup=asr._path(store,jid).read_bytes()
    hashes={path:file_sha(path) for path in output.iterdir()}
    review=track['word_review'];review['mode']='word_review'
    first,second,third=review['words']
    assert (first['source']['start'],first['source']['end'])==(3520,7360)
    first.update(text='Hello!',speaker='A',end=7500)
    second.update(speaker='B',start=6490)
    third.update(speaker='A')
    review['translations']=[{'first':0,'last':0,'text':'你好！'},{'first':1,'last':1,'text':'相机。'}]
    body=payload(film,[track]);app=routes_for(monkeypatch,store)
    root=director_routes.PREFIX+f'/films/{owner}'

    async def scenario():
        async with TestClient(TestServer(app)) as api:
            async def save(value,movie=film):
                url=root+f"/{movie['id']}/captions/{uuid4()}"
                res=await api.post(url,json=value)
                assert res.status==201,await res.text()
                return url,await res.json()
            url,before=await save(body)
            assert before['input']['tracks'][0]['word_review']==review
            assert before['media_modified'] is False and 'not_speaker' in before['text_status']
            assert len(before['cues'])==3 and [row['manual_speaker'] for row in before['cues']]==['A','B','A']
            assert rational(before['cues'][1]['start'])==Fraction(6490,16000)-Fraction(5,24)
            assert rational(before['cues'][1]['start'])<rational(before['cues'][0]['end'])<rational(before['cues'][2]['start'])
            assert any(row['reason']=='overlapping_cues_retained' for row in before['notices'])
            assert [row['word_span'] for row in before['translation_cues']]==[{'first':0,'last':0},{'first':1,'last':1}]
            original=await (await api.get(url+'/file/srt')).read()
            translated=await (await api.get(url+'/file/translation-vtt')).read()
            assert b'A: Hello!' in original and '你好！'.encode() not in original
            assert translated.startswith(b'WEBVTT') and 'B: 相机。'.encode() in translated
            revision=deepcopy(body);revision['tracks'][0]['word_review']['translations'][1]['text']='带相机。'
            next_url,after=await save(revision)
            assert (await (await api.get(next_url+'/file/srt')).read())==original
            assert after['cues']==before['cues'] and after['input']['tracks'][0]['word_review']['words']==review['words']
            assert '带相机。'.encode() in await (await api.get(next_url+'/file/translation-srt')).read()
            assert await (await api.get(next_url)).json()==after
            attach={'source_film_id':film['id'],'caption_id':after['id'],'film_sha256':later['sha256']}
            res=await api.post(root+f"/{later['id']}/captions/reopen",json=attach)
            assert res.ok,await res.text()
            reopened=(await res.json())['draft']
            assert reopened['tracks'][0]['word_review']==after['input']['tracks'][0]['word_review']
            _,same=await save(reopened,later)
            assert same['formats']==after['formats']
            assert (await api.post(root+f"/{mismatch['id']}/captions/reopen",json={**attach,'film_sha256':mismatch['sha256']})).status==400
            edited=deepcopy(body);edited['tracks'][0]['word_review']['words'][0]['source']['start']+=1
            assert (await api.post(root+f"/{film['id']}/captions/{uuid4()}",json=edited)).status==400
            edited=deepcopy(body);edited['tracks'][0]['word_review']['translations'][0]['last']=400
            assert (await api.post(root+f"/{film['id']}/captions/{uuid4()}",json=edited)).status==400
            supplemental=deepcopy(body);manual=supplemental['tracks'][0]['word_review']
            manual['words'].insert(2,{'id':-1,'source':None,'start':10600,'end':12500,'text':'Tripod.','speaker':'B'})
            manual['translations'].append({'first':-1,'last':-1,'text':'三脚架。'})
            _,added=await save(supplemental)
            assert any(row['text']=='B: Tripod.' and row['word_span']=={'first':-1,'last':-1} for row in added['cues'])
            assert any(row['text']=='B: 三脚架。' for row in added['translation_cues'])
            stolen=deepcopy(body);stolen['tracks'][0]['word_review']['words'][2].update(id=-1,source=None)
            assert (await api.post(root+f"/{film['id']}/captions/{uuid4()}",json=stolen)).status==400
            captions.caption_file(store,owner,film['id'],after['id'],'translation-vtt').write_text('bad bytes')
            assert (await api.get(next_url+'/file/srt')).status==400

    asyncio.run(asyncio.wait_for(scenario(),60))
    assert asr._path(store,jid).read_bytes()==backup
    assert {path:file_sha(path) for path in output.iterdir()}==hashes and store.load(owner)==project
