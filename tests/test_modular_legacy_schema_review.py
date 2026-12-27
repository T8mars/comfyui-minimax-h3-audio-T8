"""Reviewed scalar pairs and real file-backed menu additions only."""
from copy import deepcopy

import pytest

from legacy_schema_review import ABSENT, SCALAR_REVIEWS, assert_reviewed_legacy_schemas, parent


def scalar_case(node_id):
    old = {'description': '', 'input': {'required': {
        'chunk_tokens': ['INT', {'default': 256, 'min': 1, 'max': 65536}],
        'model_name': ['COMBO', {'options': ['old.safetensors']}],
        'alpha': ['FLOAT', {'default': .1}],
    }}}
    new = deepcopy(old)
    for path, before, after in SCALAR_REVIEWS[node_id]:
        if before is ABSENT:
            parent(old, path).pop(path[-1], None)
        else:
            parent(old, path)[path[-1]] = before
        parent(new, path)[path[-1]] = after
    return [{'id': node_id, 'info': old}], {node_id: new}


@pytest.mark.parametrize('node_id', SCALAR_REVIEWS)
def test_only_exact_reviewed_scalar_pairs_pass_without_changing_snapshot_or_live(node_id, tmp_path):
    entries, info = scalar_case(node_id)
    before = deepcopy((entries, info))
    assert len(assert_reviewed_legacy_schemas(entries, info, tmp_path)) == len(SCALAR_REVIEWS[node_id])
    assert (entries, info) == before


@pytest.mark.parametrize('node_id', SCALAR_REVIEWS)
@pytest.mark.parametrize('side', ['old', 'new'])
def test_close_but_unreviewed_description_is_rejected(node_id, side, tmp_path):
    entries, info = scalar_case(node_id)
    target = entries[0]['info'] if side == 'old' else info[node_id]
    target['description'] += ' unreviewed'
    with pytest.raises(AssertionError):
        assert_reviewed_legacy_schemas(entries, info, tmp_path)


@pytest.mark.parametrize('change', ['alpha_default', 'chunk_default', 'min_below_zero',
                                   'float_min', 'unreviewed_tooltip', 'socket', 'extra', 'missing_node'])
def test_defaults_or_other_unreviewed_schema_changes_are_not_projected(change, tmp_path):
    node_id = 'MiniMaxH3SemanticBridgeConfigT8'
    entries, info = scalar_case(node_id)
    fields = info[node_id]['input']['required']
    if change == 'alpha_default':
        fields['alpha'][1]['default'] = 1.
    elif change == 'chunk_default':
        fields['chunk_tokens'][1]['default'] = 0
    elif change == 'min_below_zero':
        fields['chunk_tokens'][1]['min'] = -1
    elif change == 'float_min':
        fields['chunk_tokens'][1]['min'] = 0.
    elif change == 'unreviewed_tooltip':
        fields['chunk_tokens'][1]['tooltip'] += 'changed'
    elif change == 'socket':
        fields['chunk_tokens'][0] = 'FLOAT'
    elif change == 'extra':
        info[node_id]['hidden_changed'] = True
    else:
        del info[node_id]
    with pytest.raises(AssertionError):
        assert_reviewed_legacy_schemas(entries, info, tmp_path)


@pytest.mark.parametrize('change', ['valid', 'missing_file', 'removed', 'reordered', 'duplicate',
                                   'escape', 'generic_model_name', 'new_default'])
def test_only_ordered_physical_assets_of_the_exact_declared_menu_owner_are_reviewed(change, tmp_path):
    node_id = 'MiniMaxH3SemanticBridgeConfigT8'
    entries, info = scalar_case(node_id)
    old_options = ['old.safetensors', 'second.safetensors']
    entries[0]['info']['input']['required']['model_name'][1]['options'] = old_options
    options = ['old.safetensors', 'new.safetensors', 'second.safetensors']
    root = tmp_path / 'semantic_bridge'
    root.mkdir()
    (root / 'new.safetensors').write_bytes(b'tiny menu-presence fixture, not a model')
    if change == 'missing_file':
        options[1] = 'absent.safetensors'
    elif change == 'removed':
        options = ['new.safetensors', 'second.safetensors']
    elif change == 'reordered':
        options = ['second.safetensors', 'old.safetensors', 'new.safetensors']
    elif change == 'duplicate':
        options.append('new.safetensors')
    elif change == 'escape':
        (tmp_path / 'outside.safetensors').write_bytes(b'outside')
        options[1] = '../outside.safetensors'
    elif change == 'generic_model_name':
        entries[0]['id'] = 'ForeignModelLoader'
        info = {'ForeignModelLoader': deepcopy(entries[0]['info'])}
        node_id = 'ForeignModelLoader'
    elif change == 'new_default':
        info[node_id]['input']['required']['model_name'][1]['default'] = 'new.safetensors'
    info[node_id]['input']['required']['model_name'][1]['options'] = options
    if change == 'valid':
        changes = assert_reviewed_legacy_schemas(entries, info, tmp_path)
        assert changes[-1]['category'] == 'semantic_bridge' and changes[-1]['added'] == ['new.safetensors']
    else:
        with pytest.raises((AssertionError, ValueError)):
            assert_reviewed_legacy_schemas(entries, info, tmp_path)


def _m3_review(node_id, old, new):
    return assert_reviewed_legacy_schemas([{'id': node_id, 'info': old}], {node_id: new},
                                          review_missing_files=True, review_installed=True)


@pytest.mark.parametrize('defect', ['wrong_type', 'default', 'enum', 'omitted', 'order', 'extra', 'old_input'])
def test_m3_checks_complete_typed_tail_without_accepting_positional_drift(defect):
    from modular_schema_successor import OPTIONAL_SUFFIX
    node_id = 'MiniMaxH3OutputTrimT8'
    old = {'input': {'optional': {'audio': ['AUDIO', {}]}}, 'input_order': {'optional': ['audio']}}
    current = deepcopy(old)
    fields = current['input']['optional']
    fields.update(deepcopy(OPTIONAL_SUFFIX[node_id]))
    current['input_order']['optional'] = list(fields)
    assert _m3_review(node_id, old, current)[0]['review'] == 'exact_optional_suffix'
    if defect == 'wrong_type':
        fields['frame_count'][1]['default'] = False
    elif defect == 'default':
        fields['frame_count'][1]['default'] = 1
    elif defect == 'enum':
        fields['audio_boundary_policy'][1]['options'].reverse()
    elif defect == 'omitted':
        del fields['source_time_origin_seconds']
    elif defect == 'order':
        current['input_order']['optional'].reverse()
    elif defect == 'extra':
        fields['undocumented'] = ['INT', {}]
    else:
        fields['audio'] = ['IMAGE', {}]
    with pytest.raises(AssertionError):
        _m3_review(node_id, old, current)


def test_m3_accepts_real_provider_additions_not_removals_reorders_or_foreign_owners(monkeypatch):
    from h3_audio_t8_pkg import sampling
    node_id = 'MiniMaxH3DualClockSamplerT8'

    def info(options):
        return {'input': {'optional': {'sampler_name': ['COMBO', {'options': options, 'default': 'a'}]}}}

    before, after = info(['a', 'b']), info(['a', 'new', 'b'])
    monkeypatch.setattr(sampling, 'SAMPLER_OPTIONS', ['a', 'new', 'b'])
    assert _m3_review(node_id, before, after)[0]['added'] == ['new']
    with pytest.raises(AssertionError):
        _m3_review('AnotherNode', before, after)
    with pytest.raises(AssertionError):
        _m3_review(node_id, before, info(['a', 'bogus', 'b']))
    for items in (['b', 'a'], ['a'], ['a', 'a', 'b']):
        monkeypatch.setattr(sampling, 'SAMPLER_OPTIONS', items)
        with pytest.raises(AssertionError):
            _m3_review(node_id, before, info(items))


def test_m3_empty_file_or_invented_entry_is_not_a_broken_menu_link(tmp_path, monkeypatch):
    import folder_paths
    monkeypatch.setattr(folder_paths, 'models_dir', str(tmp_path))
    monkeypatch.setattr(folder_paths, 'get_folder_paths', lambda name: [])
    monkeypatch.setattr(folder_paths, 'get_filename_list', lambda name: ['missing.safetensors'])
    monkeypatch.setattr(folder_paths, 'get_full_path', lambda *args: None)
    old = {'input': {'required': {'lora_name': ['COMBO', {'options': []}]}}}
    new = deepcopy(old)
    new['input']['required']['lora_name'][1]['options'] = ['missing.safetensors']
    with pytest.raises(AssertionError):
        _m3_review('Example', old, new)
    (tmp_path / 'loras').mkdir()
    (tmp_path / 'loras' / 'missing.safetensors').touch()
    with pytest.raises(AssertionError):
        _m3_review('Example', old, new)
