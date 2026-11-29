"""Real Core patch-stack tests. No pretrained files required for this suite."""

import json
import pytest
import torch
from torch import nn
from comfy.model_patcher import ModelPatcher, LowVramPatch
from h3_audio_t8_pkg import qnorm_motion as qm
from h3_audio_t8_pkg.nodes_motion_qnorm import MiniMaxH3MotionQNormT8 as Node


class Trunk(nn.Module):
    def __init__(self, n, head):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Module() for _ in range(n)])
        for b in self.blocks:
            b.attn = nn.Module()
            b.attn.head_dim = 4
            b.attn.q_norm = nn.RMSNorm(4)
            b.attn.k_norm = nn.RMSNorm(4)
            if head:
                b.adaln_proj = nn.Linear(3, 4)
        self.token_refiner = nn.Linear(2, 3)


def patcher(n=50, head=True):
    owner = nn.Module()
    owner.diffusion_model = Trunk(n, head)
    return ModelPatcher(owner, torch.device("cpu"), torch.device("cpu"))


def go(*a, **kw):
    m, r = qm.apply_motion(*a, **kw)
    return m, json.loads(r)


def key(i):
    return f"diffusion_model.blocks.{i}.attn.q_norm.weight"


@pytest.mark.parametrize("head", [True, False])
def test_real_core_preserves_adaln_and_bypass_and_only_q(head):
    m = patcher(head=head)
    state = {k: v.clone() for k, v in m.model.state_dict().items()}
    out, r = go(m, 1)
    assert len(r["layers"]) == len(out.patches) == 20 and not m.patches
    assert set(out.patches) == {key(i) for i in range(30, 50)}
    assert go(m, 0)[0] is m
    for i, r in enumerate(qm.RATIOS, 30):
        w = out.patch_weight_to_device(
            key(i), device_to=torch.device("cpu"), return_weight=True
        )
        torch.testing.assert_close(w, torch.full_like(w, r))
    for k, v in m.model.state_dict().items():
        assert torch.equal(v, state[k])
    assert Node.execute(out, 0).result[0] is out


def test_prior_q_patch_order_and_repeated_clone():
    m = patcher()
    up = m.clone()
    up.add_patches({key(48): (torch.ones(4) * 0.25,)})
    a, _ = go(up, 1)
    b, rep = go(a, 1)
    assert b is a and rep["status"] == "bypass_already_applied"
    b, rep = go(a, 1, allow_stack=True)
    assert len(a.patches[key(48)]) == 2 and len(b.patches[key(48)]) == 3
    w = b.patch_weight_to_device(
        key(48), device_to=torch.device("cpu"), return_weight=True
    )
    torch.testing.assert_close(w, torch.full_like(w, 1.25 * qm.RATIOS[18] ** 2))
    assert len(up.patches[key(48)]) == 1
    assert abs(rep["cumulative_node_gains"]["48"] - qm.RATIOS[18] ** 2) < 1e-10


@pytest.mark.parametrize("mapping", ["27-46:30-49", "27:30,28-46:31-49"])
def test_manual_mapping_without_guess(mapping):
    m = patcher(47)
    assert go(m, 0.5)[0] is m
    m, r = go(m, 0.5, block_map=mapping)
    assert [x["source"] for x in r["layers"]] == list(range(30, 50))
    assert r["layers"][0]["physical"] == 27 and r["layers"][-1]["physical"] == 46


@pytest.mark.parametrize(
    "mapping", ["27:49,28:49", "27:48,27:49", "0-3:30-31", "500:32", "x:40"]
)
def test_invalid_overlaps_and_ranges(mapping):
    with pytest.raises(ValueError):
        go(patcher(), 1, block_map=mapping)


def test_soft_peaks_isolated():
    m = patcher()
    _, a = go(m, 1)
    _, b = go(m, 1, "soft_peaks_experimental")
    for x, y in zip(a["layers"], b["layers"]):
        assert y["gain"] == (
            1 + (x["gain"] - 1) * 0.5 if x["source"] in (46, 47, 48) else x["gain"]
        )


def test_missing_shape_and_nonfinite():
    m = patcher()
    del m.model.diffusion_model.blocks[48].attn.q_norm
    _, r = go(m, 0.5)
    assert len(r["layers"]) == 19 and "48" in r["warnings"][0]
    m.model.diffusion_model.blocks[30].attn.head_dim = 8
    with pytest.raises(ValueError, match="shape"):
        go(m, 0.5)
    with pytest.raises(ValueError, match="finite"):
        go(m, float("nan"))


@pytest.mark.parametrize("dynamic", [True, False])
def test_deferred_lifecycle_materializes_owner_once_and_restores_pristine(dynamic):
    m = patcher()
    out, _ = go(m, 1)
    k = key(48)
    norm = out.model.diffusion_model.blocks[48].attn.q_norm
    owner = LowVramPatch(k, out.patches)

    def foreign(x):
        return x

    norm.weight_function = [foreign] if dynamic else [owner, foreign]
    if dynamic:
        norm.weight_lowvram_function = owner
    for _ in range(2):
        qm._materialize_deferred(out)
    torch.testing.assert_close(norm.weight, torch.full_like(norm.weight, qm.RATIOS[18]))
    assert norm.weight_function == [foreign]
    out.unpatch_model()
    torch.testing.assert_close(norm.weight, torch.ones_like(norm.weight))


def test_schema():
    c = Node.define_schema()
    assert [i.id for i in c.inputs] == [
        "model",
        "strength",
        "profile",
        "block_map",
        "allow_stack",
    ]
    assert len(c.outputs) == 2
