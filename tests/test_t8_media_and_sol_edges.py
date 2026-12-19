"""CPU tests for model output boundaries and Sol state isolation; no weight files."""
import gc
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch
from comfy.ldm.minimax import model as core

from h3_audio_t8_pkg import moback as mb, sol_attn_minimax_v2 as sol
from h3_audio_t8_pkg.nodes_moback import MiniMaxH3MoBackEditT8 as Edit
from test_sol_morton import Network, InlineNetwork, inputs


@pytest.mark.parametrize("bad", [float("inf"), -float("inf"), float("nan")])
@pytest.mark.parametrize("batch", [1, 2])
def test_decode_cannot_conceal_numeric_overflow(bad, batch):
    pytest.importorskip("diffusers")
    from h3_audio_t8_pkg.moback_vendor.moback_core.models.vae import AutoencoderKLWan
    vae = SimpleNamespace(model=SimpleNamespace(decode=lambda x, scale: x.clone()), scale=None)
    raw = torch.tensor([[[[[2., -3., .5]]]]], dtype=torch.float32).repeat(batch, 1, 1, 1, 1)
    assert torch.equal(AutoencoderKLWan._decode(vae, raw).sample, raw.clamp(-1., 1.))
    raw[-1, 0, 0, 0, -1] = bad
    with pytest.raises(FloatingPointError, match="MoBack"):
        AutoencoderKLWan._decode(vae, raw)


@pytest.mark.parametrize("shape,mode", [
    ((5, 32, 48, 1), "original"), ((5, 31, 48, 3), "original"),
    ((5, 32, 48, 3), "fixed"), ((5, 32, 48), "original"),
    ((5, 0, 48, 3), "max_side"), ((5, 64, 80, 3), "max_side"),
])
def test_output_must_match_video_contract(monkeypatch, shape, mode):
    spec = SimpleNamespace(high_path=Path("h"), low_path=Path("l"))
    monkeypatch.setattr(mb, "infer", lambda *a, **kw: torch.zeros(shape))
    with pytest.raises(RuntimeError, match="MoBack"):
        Edit.execute(spec, mb.MODES[0], "scene", images=torch.zeros((5, 32, 48, 3)),
                     resolution=mode, width=64, height=64, max_side=48)


def test_legacy_layout_lifetime_and_failed_forward_restore(monkeypatch):
    import sys
    module = sys.modules[InlineNetwork.__module__]
    monkeypatch.setattr(module, "PackedLayout", core.PackedLayout, raising=False)
    monkeypatch.setattr(core.PackedLayout, "__init__", core.PackedLayout.__init__)
    monkeypatch.setattr(sol, "_PATCHED_LAYOUTS", set(sol._PATCHED_LAYOUTS))
    monkeypatch.setattr(sol, "_SPANS", {})
    net = InlineNetwork()
    sol.install_h3_morton(net)
    x, ctx, options = inputs()
    original = {"sol_h3_video_span": (1, 2), "sol_h3_audio_span": None}
    options.update(original)
    lookup = id(ctx[0].position_ids)
    ref = weakref.ref(ctx[0])
    assert lookup in sol._SPANS

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")

    with monkeypatch.context() as m:
        m.setattr(net.blocks[1], "forward", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            net._forward(x, None, ctx, options)
    assert all(key in options and options[key] == value for key, value in original.items())
    assert getattr(net, "_sol_morton_state", None) is None
    del x, ctx, options
    gc.collect()
    assert ref() is None and lookup not in sol._SPANS


@pytest.mark.parametrize("text", ["0=NaN", "-1=inf", "0-2=-inf", "1=1e400"])
def test_nonfinite_profile_is_rejected(text):
    with pytest.raises(ValueError, match="tau"):
        sol.parse_tau_profile(text, 3)
    assert sol.parse_tau_profile("0-1=0; -1=1.3", 3) == {0: 0., 1: 0., 2: 1.3}


def test_invalid_profile_does_not_leave_hooks_on_original():
    net = Network()
    source = SimpleNamespace(get_model_object=lambda key: net)
    installed = getattr(net, "_run_blocks", None)
    with pytest.raises(ValueError, match="tau"):
        sol._apply_patch(source, tau=1., start_percent=.2, end_percent=.9, min_tokens=3,
                         sink_conditioning="off", morton=True, morton_curve="3d",
                         dense_blocks="", verbose=False, tau_profile="1=bad")
    assert getattr(net, "_run_blocks", None) == installed
    assert not any(b._forward_pre_hooks or b._forward_hooks for b in net.blocks)


def test_explicit_all_dense_does_not_reorder():
    net = Network()
    source = SimpleNamespace(
        get_model_object=lambda key: net if key == "diffusion_model"
        else SimpleNamespace(percent_to_sigma=lambda p: 1.-p),
        clone=lambda: SimpleNamespace(model_options={"transformer_options": {}}, object_patches={}))
    result = sol._apply_patch(source, tau=1., start_percent=.2, end_percent=.9, min_tokens=3,
                              sink_conditioning="off", morton=True, morton_curve="3d",
                              dense_blocks="0-2", verbose=False, tau_profile="").result[0]
    assert not result.model_options["transformer_options"].get("sol_morton")
