"""Exercise registered bypasses in the real CPU Patcher and PyTorch forward."""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

from comfy.model_patcher import ModelPatcher
import pytest
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from h3_audio_t8_pkg import hyperflow_flash_bridge as bridge
from h3_audio_t8_pkg import hyperflow_flash_lora as flash
from h3_audio_t8_pkg.hyperflow_flash_layout import ATTACHMENT, checkpoint_layout, explicit_layout
from h3_audio_t8_pkg.nodes_hyperflow_flash_lora import MiniMaxH3FlashCreativeLoRAT8


class Factor(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(2, 1, bias=False)
        self.up = nn.Linear(1, 2, bias=False)

    def forward(self, x):
        return self.up(self.down(x))


class Triple(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj = Factor(), Factor(), Factor()

    def forward(self, x):
        return torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)


def base(count):
    model = nn.Module()
    model.model_config = SimpleNamespace(unet_config={})
    model.diffusion_model = nn.Module()
    model.diffusion_model.hyperflow_sigmas = torch.tensor([1., .5, 0.])
    model.diffusion_model.blocks = nn.ModuleList()
    for _ in range(count):
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.attn = nn.Module()
        layer.mlp.fc2 = Factor()
        layer.mlp.fc1 = nn.Linear(2, 4, bias=False)
        layer.attn.qkv_proj = Triple()
        model.diffusion_model.blocks.append(layer)
    return ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))


def flash_fixture(path, variant, dropped, *, wrong_header=False):
    size = 50 - len(dropped)
    data = {f"blocks.{i}.mlp.fc2.down.weight": torch.ones((1, 2))
            for i in range(size - int(wrong_header))}
    data["hyperflow_sigmas"] = torch.tensor([1., .5, 0.])
    save_file(data, str(path), metadata={"hyperflow": json.dumps({
        "format": 1, "variant": variant, "blocks": size, "dropped_blocks": dropped,
        "source_revision": "fixture",
    })})


def pair(state, key, a, b, alpha=None):
    state[key + ".lora_A.weight"] = torch.tensor(a, dtype=torch.float32)
    state[key + ".lora_B.weight"] = torch.tensor(b, dtype=torch.float32)
    if alpha is not None:
        state[key + ".alpha"] = torch.tensor(alpha)


@pytest.mark.parametrize(("variant", "drops", "source_live", "dropped_source"),
                         [("fl2va", [6, 21, 22], 6, 6), ("ref2va", [9], 7, 9)])
def test_header_bound_mapping_and_independent_per_stage_stacks(tmp_path, monkeypatch, variant, drops,
                                                               source_live, dropped_source):
    checkpoint = tmp_path / "a-file-name-with-no-model-hint.safetensors"
    flash_fixture(checkpoint, variant, drops)
    model = base(50 - len(drops))
    layout = checkpoint_layout(checkpoint)
    assert layout.variant == variant and layout.source_indices[source_live] == 7

    class ForeignLoader:
        def load(self, unet_name, weights_in):
            return model,

    monkeypatch.setitem(bridge.core_nodes.NODE_CLASS_MAPPINGS, "HyperFlowLoader", ForeignLoader)
    monkeypatch.setattr(bridge.folder_paths, "get_full_path", lambda *_: str(checkpoint))
    result, report = bridge.load_flash(checkpoint.name)
    assert result is model
    assert json.loads(report)["creative_lora_block_layout"]["source_to_live"]["7"] == source_live
    assert model.get_attachment(ATTACHMENT) == layout

    state, second = {}, {}
    pair(state, "diffusion_model.blocks.7.mlp.fc2", [[2., -1.]], [[1.], [3.]], 2.)
    pair(state, f"blocks.{dropped_source}.mlp.fc2", [[900., -1.]], [[1.], [3.]])
    pair(second, "lora_unet_blocks_7_mlp_fc2", [[-1., 1.]], [[4.], [0.]])
    file_a, file_b = tmp_path / "creative-a.safetensors", tmp_path / "creative-b.safetensors"
    save_file(state, str(file_a))
    save_file(second, str(file_b))
    low, low_a = flash.load_creative_lora(model, file_a, .5)
    low, low_b = flash.load_creative_lora(low, file_b, -.25)
    high, high_b = flash.load_creative_lora(model, file_b, .75)
    a, b, h = map(json.loads, (low_a, low_b, high_b))
    assert a["pruned_tensors"] == sorted(k for k in state if f"blocks.{dropped_source}." in k)
    assert a["bypass_targets"][0]["representation"] == "factored_linear"
    assert a["bypass_targets"][0]["source_block"] == 7
    assert len(a["bypass_targets"][0]["consumed_keys"]) == 3
    assert b["injection_order"] == 2 and h["injection_order"] == 1
    assert all(not report["unaccounted_tensors"] for report in (a, b, h))

    target = model.model.diffusion_model.blocks[source_live].mlp.fc2
    untouched = model.model.diffusion_model.blocks[0].mlp.fc2
    foreign = target.register_forward_hook(lambda module, args, value: value + 2)
    before = deepcopy(model.model.state_dict())
    x = torch.tensor([[1.5, 2.]])
    raw, untouched_raw = target(x), untouched(x)
    da = F.linear(F.linear(x, state["diffusion_model.blocks.7.mlp.fc2.lora_A.weight"]),
                  state["diffusion_model.blocks.7.mlp.fc2.lora_B.weight"])
    db = F.linear(F.linear(x, second["lora_unet_blocks_7_mlp_fc2.lora_A.weight"]),
                  second["lora_unet_blocks_7_mlp_fc2.lora_B.weight"])
    low.inject_model()
    torch.testing.assert_close(target(x), raw + da - .25*db)
    torch.testing.assert_close(untouched(x), untouched_raw)
    assert target.comfy_force_forward
    low.eject_model()
    torch.testing.assert_close(target(x), raw)
    assert not hasattr(target, "comfy_force_forward")
    high.inject_model()
    torch.testing.assert_close(target(x), raw + .75*db)
    high.eject_model()
    torch.testing.assert_close(target(x), raw)
    foreign.remove()
    assert all(torch.equal(matrix, model.model.state_dict()[key]) for key, matrix in before.items())


def test_split_peft_qkv_with_per_projection_alpha_executes_at_real_split_boundary(tmp_path):
    model = base(47)
    model.set_attachments(ATTACHMENT, explicit_layout(model, "6,21,22"))
    state, expected = {}, []
    x = torch.tensor([[2., -1.]])
    for i, name in enumerate("qkv", 1):
        key = f"transformer_blocks.7.attn.to_{name}"
        a = torch.tensor([[i, -1.]], dtype=torch.float32)
        b = torch.tensor([[2.], [i]], dtype=torch.float32)
        state[key + ".lora_A.default.weight"] = a
        state[key + ".lora_B.default.weight"] = b
        state[key + ".alpha"] = torch.tensor(i, dtype=torch.float32)
        expected.append(F.linear(F.linear(x, a), b) * i * .25)
    path = tmp_path / "split-creative.safetensors"
    save_file(state, str(path))
    patched, report = flash.load_creative_lora(model, path, .25)
    row = json.loads(report)["bypass_targets"][0]
    assert row["target"] == "diffusion_model.blocks.6.attn.qkv_proj"
    assert row["representation"] == "split_qkv"
    layer = model.model.diffusion_model.blocks[6].attn.qkv_proj
    before = layer(x)
    patched.inject_model()
    torch.testing.assert_close(layer(x)-before, torch.cat(expected, dim=-1), atol=1e-6, rtol=1e-6)
    patched.eject_model()
    torch.testing.assert_close(layer(x), before)


def test_zero_unverified_layout_and_unrelated_models_never_guess_or_open_file(tmp_path, monkeypatch):
    model = base(47)
    def no_file(*args, **kwargs):
        pytest.fail("Bypass and unproven block map must not load a file")
    monkeypatch.setattr(flash.comfy.utils, "load_torch_file", no_file)
    assert flash.load_creative_lora(model, "missing", 0)[0] is model
    assert MiniMaxH3FlashCreativeLoRAT8.execute(model, "missing", 0).result[0] is model
    unchanged, report = flash.load_creative_lora(model, "missing", 1)
    assert unchanged is model and json.loads(report)["status"] == "unmapped_preserved"
    bad = tmp_path / "not-a-valid-layout.safetensors"
    flash_fixture(bad, "fl2va", [6,21,22], wrong_header=True)
    assert checkpoint_layout(bad) is None
    del model.model.diffusion_model.hyperflow_sigmas
    calls = []
    def normal(m, name, strength, **kwargs):
        calls.append((m, name, strength))
        return m, '{"status":"ordinary"}'
    monkeypatch.setattr(flash, "load_minimax_h3_lora_model", normal)
    _, report = flash.load_creative_lora(model, "selected", -.5)
    assert calls == [(model, "selected", -.5)] and json.loads(report)["status"] == "delegated_normal_h3"


def test_real_projection_dimension_failure_is_not_a_source_name_gate(tmp_path):
    model = base(49)
    model.set_attachments(ATTACHMENT, explicit_layout(model, "9"))
    state = {}
    pair(state, "blocks.12.mlp.fc2", [[1.,1.,1.]], [[1.],[1.]])
    path = tmp_path/"valid_file_wrong_projection.safetensors"
    save_file(state, str(path))
    with pytest.raises(ValueError, match="Flash LoRA dimensions"):
        flash.load_creative_lora(model, path, .1)


@pytest.mark.parametrize(("env", "variant", "drops"), [
    ("T8_FLASH_FL2VA", "fl2va", (6,21,22)), ("T8_FLASH_REF2VA", "ref2va", (9,)),
])
def test_local_checkpoint_header_evidence_when_available(env,variant,drops):
    path = os.environ.get(env)
    if not path or not Path(path).is_file():
        pytest.skip("Optional installed checkpoint is not present")
    layout = checkpoint_layout(path)
    assert layout.variant == variant and layout.dropped == drops
