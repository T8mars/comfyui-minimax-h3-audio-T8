"""Compare saved V2 graphs with reviewed optional tails and Core's chroma insertion.

Historical graphs are never rewritten. Only the named, type-exact current
schema defaults at the reviewed positions are projected.
All other graph data (including original widgets and named edges) stays exact.
Execution-default equivalence is tested separately against the actual ports.
"""
from copy import deepcopy


REVIEWED_OPTIONAL_TAILS = {
    'MiniMaxH3LongVideoComposeAcceptedT8': (6, 'delivery_mode', 'stream_reencode'),
    'MiniMaxH3FastH3V2AcceptedWindowEXPT8': (1, 'render_policy', 'compact_remainder'),
    'MiniMaxH3FastH3V2AcceptedDeliveryWindowEXPT8': (1, 'render_policy', 'compact_remainder'),
    'MiniMaxH3FastH3V2AcceptedRelayProjectEXPT8': (1, 'accepted_end_frame', 0),
    'MiniMaxH3FastH3V2CurrentRecipeEXPT8': (7, 'continuation_render_frames', 90),
}



# Pre-1.116 examples can omit exactly these appended, default-neutral
# positional controls. Never change a present value or mutate a saved graph.
_KNOWN_TAILS = {
    "MiniMaxH3OutputTrimT8": (3, (
        ("frame_count", 0), ("source_time_origin_seconds", 0.0),
        ("audio_boundary_policy", "legacy_duration"),
    )),
    "MiniMaxH3LoRACompatibilityLoaderT8Advanced": (2, (
        ("file_alpha_policy", "legacy_tensor_only"), ("prefix_policy", "legacy"),
    )),
    "MiniMaxH3SafeAVSaveT8Advanced": (2, (
        ("preserve_audio_length", False), ("output_mode", "legacy"),
    )),
}


def expand_reviewed_defaults(saved, info):
    """Return a copy for exact schema-order comparisons, never an export."""
    result = deepcopy(saved)
    for node in result["nodes"]:
        kind = node["type"]
        values = node.get("widgets_values")
        if not isinstance(values, list):
            continue
        if kind == "CreateVideo" and len(values) == 4 and values[-1] == "none":
            optional = info[kind]["input"]["optional"]
            if "chroma_subsampling" in optional:
                assert list(optional)[-4:] == ["bit_depth", "color_space", "chroma_subsampling", "codec"]
                assert optional["chroma_subsampling"][1]["default"] == "auto"
                assert optional["codec"][1]["default"] == "none"
                values.insert(3, "auto")
        if kind not in _KNOWN_TAILS:
            continue
        count, tail = _KNOWN_TAILS[kind]
        if len(values) >= count + len(tail):
            continue
        assert len(values) >= count, kind
        optional = info[kind]["input"]["optional"]
        assert list(optional)[-len(tail):] == [name for name, _ in tail]
        for name, expected in tail[len(values) - count:]:
            current = optional[name][1]["default"]
            assert type(current) is type(expected) and current == expected, (kind, name)
            values.append(current)
    return result


def assert_legacy_v2_frontend(saved, current, info):
    old, new = deepcopy(saved), deepcopy(current)
    # Existing builders generate a new workflow UUID; no other field is ignored.
    old.pop('id', None)
    new.pop('id', None)
    old_nodes = {node['id']: node for node in old['nodes']}
    assert len(old_nodes) == len(old['nodes'])
    assert len({node['id'] for node in new['nodes']}) == len(new['nodes'])
    for node in new['nodes']:
        previous = old_nodes.get(node['id'])
        if previous is not None and node['type'] == 'CreateVideo':
            before, after = previous.get('widgets_values'), node.get('widgets_values')
            if type(before) is list and len(before) == 4 and type(after) is list and len(after) == 5:
                assert previous['type'] == 'CreateVideo'
                optional = info['CreateVideo']['input']['optional']
                assert list(optional)[-4:] == ['bit_depth', 'color_space', 'chroma_subsampling', 'codec']
                assert optional['chroma_subsampling'][1]['default'] == after[3] == 'auto'
                assert optional['codec'][1]['default'] == before[3] == after[4] == 'none'
                node['widgets_values'] = after[:3] + after[4:]
        if previous is not None and node["type"] in _KNOWN_TAILS:
            assert previous["type"] == node["type"]
            before, after = previous.get("widgets_values"), node.get("widgets_values")
            if type(before) is list and type(after) is list and len(before) < len(after):
                exact = expand_reviewed_defaults({"nodes": [previous]}, info)["nodes"][0]["widgets_values"]
                assert len(after) == len(exact)
                assert all(type(a) is type(b) and a == b for a, b in zip(after, exact, strict=True))
                node["widgets_values"] = before
        reviewed = REVIEWED_OPTIONAL_TAILS.get(node['type'])
        if previous is None or reviewed is None:
            continue
        assert previous['type'] == node['type']
        count, field, default = reviewed
        optional = info[node['type']]['input']['optional']
        assert list(optional) == [field]
        actual_default = optional[field][1]['default']
        assert type(actual_default) is type(default) and actual_default == default
        before, after = previous.get('widgets_values'), node.get('widgets_values')
        if type(before) is list and len(before) == count:
            assert type(after) is list and len(after) == count + 1
            assert type(after[-1]) is type(default) and after[-1] == default
            node['widgets_values'] = after[:-1]
    assert old == new
