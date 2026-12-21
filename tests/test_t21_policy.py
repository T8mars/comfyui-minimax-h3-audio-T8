from types import SimpleNamespace
import copy

import pytest
import torch

from h3_audio_t8_pkg.acceleration_campaign import make_schedule, observed_routes
from h3_audio_t8_pkg.speed_advanced import build_speed_plan
from h3_audio_t8_pkg.speed_policy import DetailProbe, move_boundary, packed_cost


def test_arms_are_isolated_and_rotated():
    arms = make_schedule("native,r2048,h2,r2048h2", 3)
    assert len(arms) == 16
    assert [arm for arm,state,_ in arms if state == "cold"] == ["native", "r2048", "h2", "r2048h2"]
    assert [arms[i][0] for i in range(0,16,4)] == ["native","r2048","h2","r2048h2"]
    assert arms[3][-1]["heads"] == 2 and arms[3][-1]["rows"] == 2048
    assert arms[0][-1]["attention"] == "core-default"
    with pytest.raises(ValueError):
        make_schedule("duplicate,duplicate")
    with pytest.raises(ValueError):
        make_schedule("unknown")


def test_routes_are_not_inferred_from_settings():
    info = observed_routes({"rows":1024, "heads":4})
    assert info["forward_count"] is None and info["int8_chunks"] == 0
    info = observed_routes({"python_returns":{"qkv.0":8,"qkv.1":8,"dit":8,"attention.xformers":32},
                            "int8":{"delegated":["blocks.0:owned","blocks.2:owned"]}})
    assert info["projections_per_layer_histogram"] == {8:2}
    assert info["delegated"] == {"owned":2}


def test_delaying_boundary_preserves_nfe_and_does_not_change_source():
    plan,_ = build_speed_plan(width=896,height=512,steps=8,scales=".5,1",transition_mode="manual_sigmas",
                             manual_transition_sigmas=".95",delta=.01,shift_video=12.,transform="dct",
                             profile_policy="require_validated_profile",fallback_policy="error")
    before = copy.deepcopy(plan)
    low, high, change = move_boundary(*plan["segments"],plan["transitions"][0],plan["full_sigmas"])
    assert low["nfe"] + high["nfe"] == 8
    assert low["nfe"] == plan["segments"][0]["nfe"]+1
    assert low["sigmas"][-1] == change["sigma"]
    assert high["sigmas"][0] == change["aligned_sigma"] and high["sigmas"][-1] == 0
    assert plan == before and all(len(s["sigmas"]) == s["nfe"]+1 for s in (low,high))


def test_only_video_controls_delay():
    v = torch.ones(1,24,2,8,8)
    probe = DetailProbe(v,.5)
    audio = torch.randn(500)*1000
    assert not probe.delay()
    probe.callback(1, torch.cat([v.flatten(),audio]), None,2)
    assert probe.delay()
    v[..., 1::2] = -1
    probe.callback(1, torch.cat([v.flatten(),audio]), None,2)
    assert not probe.delay()
    stage = SimpleNamespace(positive=[[torch.ones(1,7,3),{}]])
    cost = packed_cost(stage, v, torch.ones(1,32,2,5), 3)
    assert cost["rows_times_nfe"] == cost["rows_per_step"]*3
    assert cost["segments"]["video"] == 32
