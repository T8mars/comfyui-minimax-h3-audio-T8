from types import SimpleNamespace

import pytest
import torch
from comfy.ldm.minimax.model import MiniMaxH3Model
from comfy.ldm.modules import attention
from comfy.model_patcher import ModelPatcher

from h3_audio_t8_pkg import vdn_h3_advanced as vdn
from h3_audio_t8_pkg.vdn_attention_compat import prepare_vdn_attention_model
from test_prompt_relay_core_compat import sparse


def model_fixture():
    diffusion = MiniMaxH3Model.__new__(MiniMaxH3Model)
    torch.nn.Module.__init__(diffusion)
    diffusion.blocks = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for block in diffusion.blocks:
        block.attn = torch.nn.Identity()
    model = torch.nn.Module()
    model.diffusion_model = diffusion
    model.model_sampling = SimpleNamespace(percent_to_sigma=lambda p: 1 - p)
    return ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))


def test_sparse_before_vdn_is_retained_with_backend_and_user_callbacks_preserved():
    pytest.importorskip("comfy_extras.nodes_sparse_attention")
    model = model_fixture()
    model.set_model_optimized_attention(attention.attention_pytorch)
    incoming = sparse(model)
    incoming.add_callback_with_key("test", "user", lambda *_: None)
    original_hook = incoming.model_options["transformer_options"]["optimized_attention_override"]
    adapted, removed = prepare_vdn_attention_model(incoming)
    assert removed == 0
    assert adapted is incoming
    assert 'existing DiT block replacement' in vdn._attention_conflicts(adapted)
    assert incoming.model_options["transformer_options"]["optimized_attention_override"] is original_hook
    assert adapted.callbacks["test"]["user"] == incoming.callbacks["test"]["user"]
    assert any(values for groups in incoming.callbacks.values() for key, values in groups.items() if key == "block_sparse_attention")
    assert any(values for groups in adapted.callbacks.values() for key, values in groups.items() if key == "block_sparse_attention")


def test_sparse_after_vdn_restores_real_hook_identity_on_each_prepare():
    model = model_fixture()
    hooks = (lambda *args: None, lambda *args: None)
    model.model_options["transformer_options"][vdn.OWNER_HOOKS_KEY] = hooks
    for index, hook in enumerate(hooks):
        model.set_model_patch_replace(hook, "dit", "double_block", index)
    patched = sparse(model)
    options = patched.model_options["transformer_options"]
    for _ in range(2):
        patched.prepare_state(torch.tensor(0.5), patched.model_options)
        vdn.validate_vdn_runtime_options(options)
        assert "optimized_attention_override" in options
        assert all(callable(options["patches_replace"]["dit"][("double_block", i)]) for i in range(len(hooks)))


def test_unknown_replacement_is_not_erased_alongside_known_sparse_node():
    model = model_fixture()
    hooks = (lambda *args: None, lambda *args: None)
    model.model_options["transformer_options"][vdn.OWNER_HOOKS_KEY] = hooks
    patched = sparse(model)
    def alien(*args):
        return None
    patched.set_model_patch_replace(alien, "dit", "double_block", 1)
    options = patched.model_options["transformer_options"]
    vdn.validate_vdn_runtime_options(options)
    assert options["patches_replace"]["dit"][("double_block", 1)] is alien


def test_actual_extension_loader_alias_is_recognized(monkeypatch):
    import importlib.util
    import sys
    core = pytest.importorskip("comfy_extras.nodes_sparse_attention")
    spec = importlib.util.spec_from_file_location("nodes_sparse_attention", core.__file__)
    alias = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, alias)
    spec.loader.exec_module(alias)
    model = model_fixture()
    patched = sparse(model, core=alias)
    adapted, removed = prepare_vdn_attention_model(patched)
    assert removed == 0
    assert adapted is patched
    assert 'existing DiT block replacement' in vdn._attention_conflicts(adapted)
    monkeypatch.setattr(alias, "__file__", str(__file__))
    unchanged, removed = prepare_vdn_attention_model(patched)
    assert removed == 0
    assert unchanged is patched
