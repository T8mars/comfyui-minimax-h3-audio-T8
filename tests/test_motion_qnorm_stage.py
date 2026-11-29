"""An unqualified cache identity must not stop a real H3 stage from running."""

import json
import pytest
import torch
from comfy_extras.nodes_custom_sampler import BasicGuider, RandomNoise
from h3_audio_t8_pkg.modular_sampling import native_explicit
from h3_audio_t8_pkg.modular_sampling.results import (
    sample_stage,
    selected_model_identity,
)
from h3_audio_t8_pkg.modular_sampling.storage import load_stage, save_stage
from h3_audio_t8_pkg.qnorm_motion import apply_motion
from h3_audio_t8_pkg.sampling import setup_dual_clock_sampling
from test_fast_h3_v2_core_sampler import model
from test_progressive_sampling_runtime import conditioning, latent


def test_real_core_stage_runs_but_does_not_attribute_portable_cache(tmp_path):
    bare = model()
    selected, report = apply_motion(bare, 1, block_map="0:48")
    assert json.loads(report)["status"] == "applied"
    source = latent()
    p, s, sig = setup_dual_clock_sampling(selected, source, 2, 12.0, 3.0)
    p, s, sig, ctx, _ = native_explicit.bind_stage(p, s, sig, source)
    assert selected_model_identity(p)["portable_cache_reuse"] is False
    g = BasicGuider.execute(p, conditioning()).result[0]
    no = RandomNoise.execute(261130).result[0]
    out, _, stage, report = sample_stage(no, g, s, sig, source, ctx)
    assert all(torch.isfinite(t).all() for t in out["samples"].unbind())
    assert stage.verify()["portable_identity"] is False
    path, digest, _ = save_stage(stage, tmp_path, "qnorm")
    with pytest.raises(
        ValueError, match="portable|identity|reuse|unverified|unaudited"
    ):
        load_stage(tmp_path, path, digest, ctx.stage)
