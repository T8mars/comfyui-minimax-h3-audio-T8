"""Local MODEL isolation and CPU contract tests, not a GPU or video claim."""
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace

import pytest
import torch

from h3_audio_t8_pkg.h3_t8 import nodes_sage_long_guard as guard
from h3_audio_t8_pkg.long_video_dual_identity import stage_model_identity
from test_relay_kj_backend import kj  # noqa: F401
from test_relay_kj_memory import memory_nodes, patched_source, small_model  # noqa: F401

PATH = 'diffusion_model.blocks.0.attn.forward'


def _kernel(qkv, dtype):
    q, k, v = qkv
    qkv.clear()
    if _cuda_archs[0] in ('sm120', 'sm121'):  # noqa: F821
        per_warp_int8_cuda(q, k, km=k.mean(1, keepdim=True), tensor_layout='NHD')  # noqa: F821
    return per_channel_fp8(v, tensor_layout='NHD', smooth_v=False)[0].transpose(1, 3)  # noqa: F821


def minimax_sageattn_forward(self, x):
    return _sageattn_int8_fp8_nhd([x, x, x], x.dtype)  # noqa: F821


def quant(v, **kw):
    return v.transpose(1, 3).contiguous(), v.amax(1), None


def per_warp(q, k, km=None, **kw):
    centered = k if km is None else k - km
    return q * 2, q.sum(3).transpose(1, 2), centered * 3, centered.sum(3).transpose(1, 2)


def make_kernel(arch='sm89', v=quant, qk=per_warp):
    return FunctionType(_kernel.__code__, dict(_cuda_archs=[arch], per_channel_fp8=v, per_warp_int8_cuda=qk))


def fixture(arch='sm89', v=quant, qk=per_warp):
    model = small_model()
    fn = FunctionType(minimax_sageattn_forward.__code__,
                      {'_sageattn_int8_fp8_nhd': make_kernel(arch, v, qk)})
    for i, block in enumerate(model.model.diffusion_model.blocks):
        model.add_object_patch(f'diffusion_model.blocks.{i}.attn.forward', MethodType(fn, block.attn))
    return model


def tiled(monkeypatch):
    monkeypatch.setattr(guard, '_LIMIT', 2000)
    monkeypatch.setattr(guard, '_TILE_BYTES', 1200)
    data = torch.arange(1 * 17 * 3 * 7 * 8, dtype=torch.float32).reshape(1, 17, 3, 7, 8)
    return data.unbind(2)


@pytest.mark.parametrize('length,expected', [(199729, False), (199730, True), (201013, True)])
def test_unsigned_element_boundary_no_allocation(length, expected):
    src = torch.empty((1, length, 3, 56, 128), dtype=torch.bfloat16, device='meta')
    for view in src.unbind(2):
        assert guard._risk(view) is expected
        assert guard._risk(view[:, :, :1]) is expected
        assert not guard._risk(view.contiguous())


def test_inclusive_limit_and_storage_offset_not_added_twice(monkeypatch):
    monkeypatch.setattr(guard, '_LIMIT', 32)
    data = torch.empty(100)
    assert not guard._risk(data[64:96])
    assert guard._risk(data[64:97])
    assert not guard._risk(data[:0])
    assert not guard._risk(data[:1].expand(1, 90, 8, 4))


@pytest.mark.parametrize('arch', ['sm89', 'sm90', 'sm120', 'sm121'])
def test_model_scope_repeated_node_disable_and_original_branch(monkeypatch, arch):
    got = []
    def observed(v, **kw):
        got.append((v.is_contiguous(), v.size(2)))
        return quant(v, **kw)
    original = fixture(arch, v=observed)
    untouched = dict(original.object_patches)
    sentinel = object()
    original.model_options['transformer_options']['custom_user'] = sentinel
    new, report = guard.MiniMaxH3SageLongGuardT8.execute(original, True).result
    assert json.loads(report)['attached'] == 2 and new is not original
    assert new.model_options['transformer_options']['custom_user'] is sentinel
    for key, old in untouched.items():
        assert original.object_patches[key] is old
        assert old.__self__ is new.object_patches[key].__self__
        assert old.__func__.__globals__['_sageattn_int8_fp8_nhd'].__globals__['per_channel_fp8'] is observed
    assert guard.protect_model(new)[0] is new
    assert guard.protect_model(new)[1]['status'] == 'already_armed'
    assert guard.protect_model(original, False)[0] is original
    _, _, val = tiled(monkeypatch)
    assert torch.equal(new.object_patches[PATH](val), val)
    assert got == [(True, 2), (True, 2), (True, 2), (True, 1)]
    assert torch.equal(original.object_patches[PATH](val), val)
    assert got[-1] == (False, 7)
    assert torch.equal(new.object_patches[PATH](val[:, :3]), val[:, :3])
    assert got[-1] == (False, 7)  # short view not copied


@pytest.mark.parametrize('center', [False, True])
def test_warp_preserves_global_mean_and_scale_rows(monkeypatch, center):
    q, k, _ = tiled(monkeypatch)
    km = k.mean(1, keepdim=True) if center else None
    fn = guard._local_quantizer(per_warp, qk=True)
    args = dict(km=km, tensor_layout='NHD', BLKQ=128, WARPQ=32, BLKK=64)
    assert all(torch.equal(a, b) for a, b in zip(fn(q, k, **args), per_warp(q, k, **args)))
    assert all(torch.equal(a, b) for a, b in zip(fn(q.contiguous(), k, **args), per_warp(q, k, **args)))


def test_short_path_identity_and_real_error(monkeypatch):
    x = torch.zeros(1, 5, 3, 8)
    check = guard._local_quantizer(lambda val, **kw: val, qk=False)
    assert check(x) is x
    def fail(*args, **kwargs):
        raise RuntimeError('CUDA kernel failed')
    with pytest.raises(RuntimeError, match='CUDA kernel failed'):
        guard._local_quantizer(fail, qk=False)(tiled(monkeypatch)[2], tensor_layout='NHD')


def test_unknown_and_untouched_backend_handles():
    model = small_model()
    assert guard.protect_model(model)[0] is model
    def foreign(x):
        return x
    model.add_object_patch(PATH, foreign)
    same, report = guard.protect_model(model)
    assert same is model and report['status'] == 'passthrough'
    assert model.object_patches[PATH] is foreign
    for arch in ('sm80', 'sm86', 'different'):
        model = fixture(arch)
        same, report = guard.protect_model(model)
        assert same is model and report['skipped'] == {'no_targeted_branch': 2}
    mixed = fixture()
    mixed.add_object_patch(PATH, foreign)
    local, report = guard.protect_model(mixed)
    assert local.object_patches[PATH] is foreign
    assert report['status'] == 'partial' and report['attached'] == 1


def test_missing_symbol_and_installed_external_fix_are_not_silently_claimed():
    for val, reason in ((None, 'unrecognized_quantizer'),
                        (FunctionType(quant.__code__, {'_fused': SimpleNamespace(
                            transpose_pad_permute_cuda=SimpleNamespace(_t8_h3_sage_fix=True))}),
                         'external_process_patch')):
        model = fixture(v=val)
        same, report = guard.protect_model(model)
        assert same is model and report['skipped'] == {reason: 2}


def test_training_shape_mismatch_is_not_broadcast_silently(monkeypatch):
    x = tiled(monkeypatch)[2]
    def bad(y, **kw):
        if y.shape[2] < 2:
            return quant(y[..., :1])
        return quant(y)
    with pytest.raises(RuntimeError, match='head layout'):
        guard._local_quantizer(bad, qk=False)(x, tensor_layout='NHD')


def test_real_kj_forward_core_clone_and_no_false_cache_certificate(request):
    memory_fixture = request.getfixturevalue('memory_nodes')
    source = patched_source(memory_fixture, 'sage_lowmem_ffn', 2)
    raw = dict(source.object_patches)
    # Real installed KJ Python forward; CPU quantizer doubles only.
    memory_fixture[1]._sageattn_int8_fp8_nhd = make_kernel()
    local, report = guard.protect_model(source)
    assert report['attached'] == 2
    assert local.model_options['transformer_options']['minimax_head_chunks'] == 2
    for key in raw:
        assert source.object_patches[key] is raw[key]
        if not key.endswith('.attn.forward'):
            assert local.object_patches[key] is raw[key]
    assert stage_model_identity(local)['portable_cache_reuse'] is False
    block = local.model.diffusion_model.blocks[0]
    x = torch.randn(32, 24)
    expected = source.object_patches[PATH](x, transformer_options={'minimax_head_chunks': 2})
    local.patch_model(load_weights=False)
    try:
        result = block.attn(x, transformer_options={'minimax_head_chunks': 2})
        torch.testing.assert_close(result, expected)
    finally:
        local.unpatch_model(unpatch_weights=False)
    assert source.object_patches[PATH] is raw[PATH]


def test_example_links_and_both_passes():
    root = Path(__file__).resolve().parents[1] / 'examples/workflows/113-sage-long'
    graphs = sorted(root.glob('*.json'))
    assert len(graphs) == 4
    for i, path in enumerate(graphs):
        graph = json.loads(path.read_bytes())
        nodes = {n['id']: n for n in graph['nodes']}
        guards = [n for n in nodes.values() if n['type'] == guard.NODE_ID]
        assert len(guards) == (2 if i == 2 else 1)
        for link, src, slot, dst, pin, kind in graph['links']:
            assert link in nodes[src]['outputs'][slot]['links']
            assert nodes[dst]['inputs'][pin]['link'] == link
            if nodes[dst]['type'] == guard.NODE_ID:
                assert nodes[src]['type'] == 'MiniMaxH3MemoryEfficientSageAttentionPatch'
            if kind == 'MODEL' and nodes[dst]['type'] in ('BasicGuider', 'MiniMaxH3DualModelLongVideoEXPT8'):
                assert nodes[src]['type'] == guard.NODE_ID
        if i != 2:
            assert nodes[6]['widgets_values'] == [2]
            # Graph 04 is a high-resolution 6+2 stress variant, not four passes.
            shared = i in (1, 3)
            assert len(guards[0]['outputs'][0]['links']) == (2 if shared else 1)
            assert sum(n['type'] == 'BasicGuider' for n in nodes.values()) == (2 if shared else 1)
            assert any(n['type'] == 'MiniMaxH3EverWorldRefineT8' for n in nodes.values()) == shared
        else:
            assert nodes[8]['widgets_values'][3:5] == [4, 4]
            assert all(len(node['outputs'][0]['links']) == 1 for node in guards)


def test_main_package_workflow_templates_have_a_single_provider():
    root = Path(__file__).resolve().parents[1]
    directory = root / 'examples' / 'workflows' / '113-sage-long'
    templates = root / 'example_workflows'
    graphs = sorted(directory.glob('*.json'))
    registered = set(json.loads((root / 'features.json').read_bytes())['nodes'])
    assert len({json.loads(item.read_bytes())['id'] for item in graphs}) == 4
    for i, file in enumerate(graphs):
        # Only the three regular graphs belong in the one-click template menu.
        exposed = templates / file.name
        if i == 3:
            assert not exposed.exists()
        else:
            assert exposed.read_bytes() == file.read_bytes()
        nodes = json.loads(file.read_bytes())['nodes']
        for n in nodes:
            if n['type'] in registered:
                assert n['properties']['cnr_id'] == 'minimax-h3-audio-t8'
            if n['type'] == guard.NODE_ID:
                assert n['widgets_values'] == [True]
                assert n['properties']['ver'] == '1.119.0'


def test_main_extension_appends_exactly_one_guard():
    import asyncio
    import h3_audio_t8_pkg as package

    original = asyncio.run(package._EverWorldExtension().get_node_list())
    extended = asyncio.run(package.comfy_entrypoint().get_node_list())
    actual = next(cls for cls in extended if cls.define_schema().node_id == guard.NODE_ID)
    assert extended[:860] == [*original, actual]
    assert actual is guard.MiniMaxH3SageLongGuardT8
    assert actual.__module__ == package.__name__ + '.h3_t8.nodes_sage_long_guard'
