from copy import deepcopy

import pytest

from tools.check_pass2_equal_budget import PLAN, SAMPLER, compare, match_graphs, measure_arm


def arm(name):
    g = {"1": {"class_type": PLAN, "inputs": {
        "temporal_strategy": "guarded_overlap_exp" if name == "temporal" else "full_clip_safe",
        "spatial_strategy": "full_frame_safe" if name == "temporal" else "independent_tiles_exp",
        "tile_width": 896 if name == "temporal" else 544,
    }}, "2": {"class_type": SAMPLER, "inputs": {"plan": ["1", 0], "noise": ["3", 0]}},
        "3": {"class_type": "RandomNoise", "inputs": {"noise_seed": 5}}}
    starts, spans, aud = (
        ([0], [56], [(0, 0, 15, 85), (10, 57, 22, 122)])
        if name == "temporal" else ([0, 22], [34, 34], [(0, 0, 22, 122)]))
    trace = dict(status="completed", audio_preserved_by_identity=True, source_frame_count=73,
                 refine_nfe=3, global_noise=dict(generate_noise_calls=1, seed=5,
                    target_video_noise_shape=[1, 24, 22, 32, 56]),
                 segments=[dict(index=i, video_tokens=[a, b], audio_tokens_read_only=[c, d])
                           for i, (a, c, b, d) in enumerate(aud)],
                 tiles=[dict(segment_index=i, rows=[0], row_sizes=[32], cols=starts, col_sizes=spans)
                        for i in range(len(aud))], segment_count=len(aud))
    v = dict(execution=trace, delivery=dict(native_raster=[896, 512], native_frames=73, fps=24,
             master=dict(decoded_pcm=dict(sha256="input"))), source_sha="original", source_latent_sha="low",
             checkpoint_sha="file", model="model", lora="lora", upscaler="3D", scale=2, seed=5,
             sigma_values=[.28, .18, .10, 0.], prompt="same")
    e = [dict(epoch_ms=(k + 1) * 100, event=dict(type="progress", data=dict(value=p, max=3, prompt_id=name, node="2")))
         for k, p in enumerate([1, 2, 3, 1, 2, 3])]
    return v, g, e


def both(a=None, b=None, **options):
    a = a or arm("temporal")
    b = b or arm("spatial")
    return compare(a[0], b[0], a[1], b[1], a[2], b[2], before_node="2", after_node="2",
                   before_id="temporal", after_id="spatial", **options)


def test_measured_tile_and_window_overlaps_count_toward_budget():
    e = both()
    assert e["passed"] and not e["exact_flops_or_equal_seconds_claim"]
    assert e["baseline"]["euler_callbacks"] == e["variant"]["euler_callbacks"] == 6
    assert e["baseline"]["video_latent_position_steps"] == 3 * 27 * 32 * 56
    assert e["variant"]["video_latent_position_steps"] == 3 * 22 * 32 * 68
    assert e["baseline"]["audio_position_steps"] == 450
    assert e["variant"]["audio_position_steps"] == 732
    assert e["baseline"]["learned_upscale_window_count"] == 2 and e["variant"]["learned_upscale_window_count"] == 1
    assert e["video_budget_fraction_delta"] == pytest.approx(.01058201058)


def test_declared_nfe_does_not_replace_actual_callbacks():
    a = arm("temporal")
    b = arm("spatial")
    b[2].pop()
    with pytest.raises(ValueError, match="Observed refine callbacks"):
        both(a, b)


@pytest.mark.parametrize("key", ["source_sha", "source_latent_sha", "seed", "sigma_values", "prompt", "model", "lora", "upscaler"])
def test_rejects_unmatched_input_and_recipe(key):
    b = arm("spatial")
    b[0][key] = "unmatched"
    with pytest.raises(ValueError, match="Source, verified LOW"):
        both(b=b)


def test_rejects_implicit_edit_or_unbound_mixer():
    a, b = arm("temporal"), arm("spatial")
    u = deepcopy(b[1])
    u["3"]["inputs"]["noise_seed"] = 9
    with pytest.raises(ValueError, match="3.noise_seed"):
        match_graphs(a[1], u)
    b[0]["delivery"]["master"]["decoded_pcm"]["sha256"] = "other"
    with pytest.raises(ValueError, match="original decoded PCM"):
        both(a, b)


def test_no_matching_claim_if_receipt_has_gaps_or_budget_exceeds_tolerance():
    b = arm("spatial")
    b[0]["execution"]["tiles"][0].update(cols=[0, 36], col_sizes=[34, 20])
    with pytest.raises(ValueError, match="Tile axis has a hole"):
        measure_arm(b[0], b[2], "2", "spatial")
    with pytest.raises(ValueError, match="budget differs"):
        both(max_drift=.01)
