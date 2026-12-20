"""D02 integration: one draft, exact 3-window scope, actual Core media loaders."""
from copy import deepcopy
import json
import uuid

import pytest
import torch

from test_h24_director_audio_bindings import sources, _consume, _load_media, _tone, _video
from h3_audio_t8_pkg.director_batch import compile_batch_selection
from h3_audio_t8_pkg.director_generation import build_director_generation_prompt
from h3_audio_t8_pkg.director_project import ProjectStore, compile_project, new_project, validate_project
from h3_audio_t8_pkg.director_reference_scope import interval_state
from h3_audio_t8_pkg.nodes import MiniMaxH3OutputTrimT8
from comfy_extras.nodes_audio import LoadAudio


def _three(m, *, scopes=True):
    p = new_project()
    p['assets'] = list(m.values())
    cid = lambda key: m[key]['id']
    p['doc']['sharedRefs'] = [cid(x) for x in ('a', 'b', 'v', 'd')]
    s = p['doc']['shots'][0]
    s.update(mode='ends', first=cid('first'), last=cid('last'), sound='record', audio=cid('drive'),
             start=.25, end=2.25, duration=2, manualDuration=2, autoDuration=False,
             simplePrompt='A=@video1 and <Audio 1>; B=<Video 2> and <Audio 2>; '
                          'Drive=@audio3; VoiceA=@audio1; VoiceB=<Audio 5>; Keep visual framing.')
    if not m['b']['has_audio']:
        s['simplePrompt'] = s['simplePrompt'].replace('<Video 2> and <Audio 2>', '<Video 2>').replace('<Audio 5>', '<Audio 4>')
    p['doc']['shots'].extend({**deepcopy(s), 'id': str(uuid.uuid4()), 'name': name} for name in ('Middle','Last'))
    ids = [s['id'] for s in p['doc']['shots']]
    if scopes:
        p['doc']['referenceScope'] = [
            {'asset_id': cid('a'), 'ranges': [[0,48], [96,144]]},
            {'asset_id': cid('v'), 'shot_ids': [ids[0],ids[2]]},
        ]
    return p, ids


def test_scoped_reference_inputs_are_real_in_windows_1_3_and_absent_in_2(sources):
    store, m = sources
    m = {**m, 'drive': _tone(store, 1531), 'b': _video(store,'blue',True,577)}
    p, ids = _three(m)
    saved = store.save(p, 0)
    reopened = ProjectStore(store.root.parent, store.input_root).load(saved['id'])
    frozen = deepcopy(reopened)
    full = compile_project(reopened, store)
    assert full['ready'], full['errors']
    assert [row['frames'] for row in full['reference_windows']] == [[0,48],[48,96],[96,144]]
    subset = compile_batch_selection(reopened,store,[ids[2],ids[0]])
    assert subset['ready'], subset['errors']
    assert [row['reference_scope']['window'] for row in subset['shots']] == [[0,48],[96,144]]
    assert subset['shots'][1]['reference_submission'] == full['shots'][2]['reference_submission']

    graphs = []
    for i, sid in enumerate(ids):
        b = build_director_generation_prompt(reopened, sid, store)
        graphs.append(b)
        row = b['shot']
        assert row['reference_scope']['window'] == [48*i,48*(i+1)]
        assert row['reference_submission'] == full['shots'][i]['reference_submission']
        actual_files = [node['inputs']['file'] for node in b['prompt'].values() if node['class_type']=='LoadVideo']
        active = i != 1
        assert actual_files == [m[k]['server_path'] for k in (('a','b') if active else ('b',))]
        read = _load_media(b['prompt'])
        (positive, latent, final, prompt, mapping, _), inputs, encoder = _consume(b['prompt'],read)
        match = json.loads(mapping)
        assert match['source_audio_ordinal'] == (3 if active else 2)
        assert f'Drive=<Audio {3 if active else 2}>' in prompt
        assert ('A=<Video 1> and <Audio 1>' in prompt) is active
        assert f'B=<Video {2 if active else 1}> and <Audio {2 if active else 1}>' in prompt
        assert f'VoiceB=<Audio {5 if active else 3}>' in prompt
        assert ('VoiceA=<Audio 4>' in prompt) is active
        refs = [r for r in positive[0][1]['minimax_refs'] if r['kind'] == 'video_audio']
        # Actual fake-encoder tensor length still depends on full 48 decoded
        # frames. The graph contains no ContextWindows or source-trim node.
        assert len(refs) == (2 if active else 1)
        assert all(v.shape[0] == 48 for v in inputs['ref_videos'].values())
        assert all(r['latent_t']==refs[0]['latent_t'] for r in refs)
        assert not any(n['class_type'] in ('MiniMaxH3ContextWindows','TrimVideo') for n in b['prompt'].values())
        assert list(inputs['ref_audios']) == (['ref_audio_0','ref_audio_1'] if active else ['ref_audio_0'])
        expected_pcm = [*inputs['ref_video_audios'].values(), inputs['drive_audio'], *inputs['ref_audios'].values()]
        assert len(encoder.encode_calls)==len(expected_pcm)
        assert all(torch.equal(value,audio['waveform'].movedim(1,-1))
                   for value,audio in zip(encoder.encode_calls,expected_pcm))
        assert final is inputs['drive_audio'] is inputs['final_audio']
        trim = b['prompt']['11']['inputs']
        _, delivered, _ = MiniMaxH3OutputTrimT8.execute(
            torch.zeros(inputs['length'],32,32,3), read(trim['start_seconds']), trim['duration_seconds'],24,final).result
        source = LoadAudio.execute(m['drive']['server_path']).result[0]
        assert torch.equal(delivered['waveform'],source['waveform'][...,8000:72000])
    assert reopened == frozen


def test_interior_scope_blocks_without_rewriting_or_rounding(sources):
    store, m = sources
    p, ids = _three({**m,'drive': _tone(store,1721)})
    p['doc']['referenceScope'][0]['ranges'] = [[0,47], [96,144]]
    result = compile_project(p, store, shot_id=ids[0])
    assert not result['ready']
    assert any(e['field']=='referenceScope' and '只覆盖' in e['message'] for e in result['errors'])
    with pytest.raises(ValueError, match='只覆盖'):
        build_director_generation_prompt(p, ids[0],store)
    # A selected third shot retains its original clock and is not rejected.
    assert compile_batch_selection(p,store,[ids[2]])['ready']


def test_scope_switches_actual_task_without_switching_model_or_default_recipe(sources, monkeypatch):
    store,m = sources
    from h3_audio_t8_pkg import director_generation
    monkeypatch.setattr(director_generation, '_optional_turbo_lora',lambda:'would-switch.safetensors')
    p, ids = _three({**m,'drive': _tone(store,1821)},scopes=False)
    p['doc']['sharedRefs'] = [m['a']['id']]
    for s in p['doc']['shots']:
        s.update(mode='refs', sound='native', audio=None, simplePrompt='Keep the motion.')
    baseline = build_director_generation_prompt(p, ids[1],store)
    p['doc']['referenceScope'] = [{'asset_id': m['a']['id'], 'shot_ids': [ids[0],ids[2]]}]
    scoped = build_director_generation_prompt(p, ids[1],store)
    assert scoped['shot']['task_type']=='t2va'
    assert scoped['shot']['reference_scope']['model_route_task']=='ref2va'
    assert scoped['prompt']['1']==baseline['prompt']['1']
    assert scoped['prompt']['6']==baseline['prompt']['6'] and scoped['turbo_lora']==baseline['turbo_lora']


def test_unknown_previous_clock_blocks_only_affected_global_frame_scope(sources):
    store,m=sources
    p,ids=_three({**m,'drive':_tone(store,1271)})
    p['doc']['shots'][0].update(autoDuration=True,end=.25)
    blocked=compile_project(p,store,shot_id=ids[2])
    assert not blocked['ready'] and any('交付时长' in e['message'] for e in blocked['errors'])
    p['doc']['referenceScope'][0]={'asset_id':m['a']['id'],'shot_ids':[ids[2]]}
    assert compile_project(p,store,shot_id=ids[2])['ready']


@pytest.mark.parametrize('spans,state',[
    ([[0,48],[96,144]],'outside'), ([[48,72],[72,96]],'active'),
    ([[0,66],[67,96]],'partial'), ([[0,120],[24,47]],'active'),
    ([[0,48],[96,200]],'outside'), ([[95,100]],'partial'),
])
def test_half_open_union(spans,state):
    assert interval_state(spans,48,96)==state


@pytest.mark.parametrize('bad', [[[0,0]], [[0,True]], [[-1,96]], [[0,2**53]], [[2.5,48]], [[48]], []])
def test_invalid_frame_selectors(bad):
    p=new_project()
    p['doc']['referenceScope']=[{'asset_id':str(uuid.uuid4()),'ranges':bad}]
    with pytest.raises(ValueError, match='参考范围|全片帧区间'):
        validate_project(p)


def test_video_mute_keeps_picture_other_pair_and_delivery_track(sources):
    store, m = sources
    m = {**m, 'drive': _tone(store, 1531), 'b': _video(store,'blue',True,577)}
    p, ids = _three(m, scopes=False)
    p['doc']['referenceScope'] = [{'asset_id':m['a']['id'],'mute_audio_shots':[ids[1]]}]
    saved = store.save(p, 0)
    project = store.load(saved['id'])
    for index,sid in enumerate(ids):
        muted = index == 1
        graph = build_director_generation_prompt(project, sid, store)['prompt']
        assert sum(v['class_type']=='LoadVideo' for v in graph.values()) == 2
        raw = graph['5']['inputs']
        assert ('ref_video_audios.ref_video_audio_0' not in raw) == muted
        assert 'ref_video_audios.ref_video_audio_1' in raw
        (_, _, final, text, mapping, _), inputs, _ = _consume(graph, _load_media(graph))
        assert json.loads(mapping)['source_audio_ordinal'] == (2 if muted else 3)
        assert 'A=<Video 1>' in text
        assert f'B=<Video 2> and <Audio {1 if muted else 2}>' in text
        assert f'VoiceB=<Audio {4 if muted else 5}>' in text
        assert final is inputs['drive_audio'] is inputs['final_audio']
    assert project['doc']['shots'][1]['simplePrompt'] == p['doc']['shots'][1]['simplePrompt']
    for bad in [[], [ids[1], ids[1]], [None], '1']:
        project['doc']['referenceScope'][0]['mute_audio_shots'] = bad
        with pytest.raises(ValueError):
            validate_project(project)


def test_cast_off_camera_voice_keeps_reference_numbers_and_anchor(sources):
    store, m = sources
    p = new_project()
    p["assets"] = list(m.values())
    p["doc"]["sharedRefs"] = [m["first"]["id"]]
    shot = p["doc"]["shots"][0]
    shot.update(mode="first",first=m["last"]["id"], simplePrompt="A @image1 B @image2 voice @audio1",
        castBindings=[{"name":"A","appearance":"voice_only","face":m["first"]["id"],"wardrobe":None,
                       "prop":None,"voice":m["v"]["id"]},
                      {"name":"B","appearance":"on_camera","face":m["last"]["id"],"wardrobe":None,
                       "prop":None,"voice":None}])
    frozen = deepcopy(p)
    report = compile_project(p,store)
    assert report["ready"],report["errors"]
    row = report["shots"][0]
    assert row["cast"]["cards"][0]["slots"]["face"]["state"]=="voice_only"
    assert row["cast"]["cards"][0]["slots"]["voice"]["native"]==["<Audio 1>"]
    assert row["cast"]["cards"][1]["slots"]["face"]["native"]==["<Picture 1>"]
    assert row["cast"]["anchors"][0]["role"]=="first_frame"
    assert report["extensions"]["cast_v1"]==1
    result = build_director_generation_prompt(p,shot["id"],store)
    assert row["reference_submission"] == result["shot"]["reference_submission"]
    assert m["first"]["id"] not in [item["asset_id"] for item in row["media_map"]]
    assert "<Picture 2>" not in row["prompt"]
    assert p==frozen
    shot["castBindings"][0]["appearance"]="on_camera"
    assert compile_project(p, store)["shots"][0]["cast"]["cards"][0]["slots"]["face"]["native"]==["<Picture 2>"]
    shot["castBindings"][1]["appearance"]="voice_only"
    assert not compile_project(p,store)["ready"]
