"""Do not turn two equally incomplete diagnostic runs into a speed claim."""
import json

import pytest
import torch
from safetensors.torch import save_file
from test_acceleration_measurement import measured
from h3_audio_t8_pkg.acceleration_campaign import (
    campaign_receipts, decision, make_schedule, read_campaign, snapshot_keys,
)


def create(root):
    (root / "campaign.json").write_text(json.dumps(dict(series="native,h2", repeats=3)))
    data = {"audio":torch.zeros(1), "video":torch.ones(2)}
    for index, (name, state, settings) in enumerate(make_schedule("native,h2", 3)):
        heads = settings["heads"]
        path = root / f"{index:02d}-{state}-{name}"
        path.mkdir()
        record = measured(9 if heads == 2 else 10)
        record.update(cache_state=state)
        settings["requested_attention"] = settings.pop("attention")
        record["experiment"] = dict(
            **settings, arm=name,
            python_returns={"dit":8, "qkv.1":8, "attention.torch":8*heads,
                            "ffn.fc1.1":16//heads, "lora.weights":12//heads},
            residency={"placements":[{"placement_sha256":"same"}]},
            snapshots=["input_noise", "step001_state", "step001_denoised", "step005_state",
                       "step005_denoised", "step008_state", "step008_denoised"])
        for key in snapshot_keys(record):
            save_file(data, str(path / (key + ".safetensors")))
        (path / "receipt.json").write_text(json.dumps(record))
        (path / "arbitrary_recovery.h3latent.safetensors").write_bytes(b"not a probe")


def test_read_campaign_reports_the_entire_path_not_just_head_grouping(tmp_path):
    create(tmp_path)
    result = read_campaign(tmp_path)["warm"]
    assert not result["native"]["eligibility"]["eligible_as_exact_time_candidate"]
    assert result["h2"]["eligibility"]["eligible_as_exact_time_candidate"]
    change = result["h2"]["attribution"]
    assert change["bundled_effect"] and not change["single_kernel_speedup"]
    assert change["changed_counters"] == ["attention_calls", "ffn_projections", "weight_patch_calls"]


def test_equal_truncation_and_interrupted_repetitions_cannot_qualify(tmp_path):
    create(tmp_path)
    rows = list(campaign_receipts(tmp_path))
    for path, report in rows:
        report["experiment"]["snapshots"].pop()
        (path / "receipt.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="coverage"):
        read_campaign(tmp_path)
    (tmp_path / "campaign.json").write_text(json.dumps(dict(series="native,h2", repeats=4)))
    with pytest.raises(ValueError, match="Incomplete campaign"):
        read_campaign(tmp_path)


def test_wrong_arm_cannot_be_pooled(tmp_path):
    create(tmp_path)
    path, report = next(campaign_receipts(tmp_path))
    report["experiment"]["heads"] = 2
    (path / "receipt.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Mismatched heads"):
        read_campaign(tmp_path)


def test_head_and_ffn_subgroup_controls():
    rows = make_schedule("native,h1,h1f2,h2,h2f2",3)
    assert rows[1][2]["memory_forward"] and rows[1][2]["heads"] == 1
    assert rows[2][2]["ffn"] == rows[4][2]["ffn"] == 2
    calls = {"dit":8, "qkv.1":8, "attention.fake":16, "ffn.fc1.1":8}
    run = dict(experiment=dict(rows[4][2], python_returns=calls, residency={"placements":[{"placement_sha256":"a"}]}))
    def check():
        return decision([(run,None)], [(run,None)], [{"input_noise.safetensors":{"numeric_pass":True}}],
                        dict(meets_time_target=True))["reasons"]
    assert check() == ["ffn_split_unproven"]
    calls["ffn.fc1.1"] = 16
    assert check() == []
    del calls["qkv.1"]
    assert check() == ["ffn_split_unproven", "head_split_unproven"]
