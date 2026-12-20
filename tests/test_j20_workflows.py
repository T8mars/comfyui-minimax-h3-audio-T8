"""Read the distributed graphs, not a second hard-coded API prompt."""
import asyncio
import json
from pathlib import Path

import h3_audio_t8_pkg as t8


ROOT = Path(__file__).resolve().parents[1] / 'examples' / 'workflows' / '111-j20'


def read_graph(number):
    workflow, = ROOT.glob(f'{number:02}_*.json')
    data = json.loads(workflow.read_text(encoding='utf8'))
    ns = {n['id']: n for n in data['nodes']}
    assert len(ns) == len(data['nodes']) and max(ns) == data['last_node_id']
    links = {}
    for uid, src, out, dest, slot, kind in data['links']:
        assert uid not in links
        first = ns[src]['outputs'][out]
        last = ns[dest]['inputs'][slot]
        assert uid in first['links'] and last['link'] == uid
        assert first['type'] == last['type'] == kind
        links[uid] = [str(src), out]
    return ns, links


def test_reopen_j20_workflows_with_registered_t8_sockets():
    classes = asyncio.run(t8.comfy_entrypoint().get_node_list())
    active = {cls.define_schema().node_id: cls for cls in classes}
    for number in (1, 2):
        ns, links = read_graph(number)
        for n in ns.values():
            named = n.get('widgets_values_named')
            if named:
                assert list(named.values()) == n['widgets_values']
            if not n['type'].startswith('MiniMax'):
                continue
            info = active[n['type']].GET_NODE_INFO_V1()
            actual = {**info['input']['required'], **info['input'].get('optional', {})}
            assert list(info['output']) == [r['type'] for r in n['outputs']]
            for port in n['inputs']:
                if port['link'] is not None:
                    assert port['link'] in links and actual[port['name']][0] == port['type']
    audio, links = read_graph(1)
    assert [links[p['link']] for p in audio[18]['inputs'] if p.get('widget')] == [['12', 2], ['12', 3]]
    assert audio[9]['widgets_values'][1:5] == [896, 512, 124, 'T2VA']
    assert audio[17]['widgets_values'][-1] == 120
    video, links = read_graph(2)
    assert video[3]['inputs'][-1]['name'] == 'ref_image_3'
    assert links[video[3]['inputs'][-1]['link']] == ['13', 0]
    assert video[5]['widgets_values'][-1] == 'preserve_source'
