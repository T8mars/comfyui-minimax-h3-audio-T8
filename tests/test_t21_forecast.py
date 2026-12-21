from types import SimpleNamespace

import pytest
import torch

from h3_audio_t8_pkg.acceleration_forecast import Session, forecast, screen, weights


@pytest.mark.parametrize("stages,sampler,cfg,conflict,expected", [
    ((8,), "euler", 1, [], "short_schedule"), ((9,), "euler", 1, [], "short_schedule"),
    ((10,), "euler", 1, [], "outside_test_grid"), ((20,), "lcm", 1, [], "not_deterministic_euler"),
    ((25,), "res_2s", 1, [], "not_deterministic_euler"), ((4,4), "euler", 1, [], "multiple_stages"),
    ((6,3), "euler", 1, [], "multiple_stages"), ((12,13), "euler", 1, [], "multiple_stages"),
    ((20,), "euler", 3, [], "multiple_guidance_paths"),
    ((25,), "dual_clock_euler", 1, ["SLG", "spectral"], "preserve:SLG,spectral"),
    ((20,), "euler", 1, ["reference_refresh"], "preserve:reference_refresh"),
    ((20,), "euler", 1, [], None), ((25,), "dual_clock_euler", 1, [], None)
])
def test_gate_is_not_a_model_selection_filter(stages, sampler, cfg, conflict, expected):
    assert screen(stages=stages, sampler=sampler, cfg=cfg, conflicts=conflict) == expected


def test_fit_rejects_degenerate_and_discontinuous_features():
    assert weights([torch.ones(3)]*5) is None
    assert weights([torch.ones(3)*i for i in (0,1,2,3,200)]) is None
    row = weights([torch.ones(3)*i for i in range(5)])
    assert sum(row) == pytest.approx(1.)
    assert sum(x*i for i,x in enumerate(row)) == pytest.approx(4, abs=.05)


@pytest.mark.parametrize("variant", ["clean", "cfg", "mask", "owner", "condition", "stage", "extra_eval"])
def test_stage_history_keeps_current_input_and_does_not_leak(variant):
    grid = torch.linspace(1, 0, 21)
    session = Session(grid)
    layout = SimpleNamespace(signature=(1, 2), segments=[(0, 1, "audio"), (1, 2, "video")])
    def project(x):
        return [x]*6
    network = SimpleNamespace(blocks=[SimpleNamespace(adaln_proj=project)])
    def original(h, *_):
        return h.add_(2.)
    for i in range(20):
        opts = dict(sigmas=grid[i:i+1], sample_sigmas=grid, uuids=["shot"])
        segments = [(0,1,0), (1,2,1)]
        if i == 4:
            if variant == "cfg":
                opts['cond_or_uncond'] = [1]
            elif variant == "mask":
                segments[-1] = (1,2,torch.tensor([0]))
            elif variant == "owner":
                opts["patches_replace"] = {"dit": {"plugin":True}}
            elif variant == "condition":
                opts["uuids"] = ["other"]
            elif variant == "stage":
                layout.signature = (2, 2)
            elif variant == "extra_eval":
                opts['sigmas'] = grid[i-1:i]
        h = torch.ones(2, 8) * (i ** 2)
        actual = session.forward(original, network, h, torch.full((2, 8), float(i)), segments, layout, opts)
        torch.testing.assert_close(actual, torch.full_like(actual, i**2 + 2))
    report = session.report()
    assert report["evaluations"] == 20 and report["full_stack"] + report["predicted"] == 20
    if variant == "clean":
        assert report["predicted"] == 7 and report["history_read_bytes"]
    else:
        assert report["predicted"] == 0 and report["bypass"]
    assert not session.history


def test_unknown_existing_owner_retains_model():
    model = SimpleNamespace(model_options={}, get_model_object=lambda _: object(), object_patches={})
    with forecast(model, [[1, {}]], torch.linspace(1, 0, 21), sampler="euler") as (result, session):
        assert model is result and session.reason == "preserve:existing_model_owner"
