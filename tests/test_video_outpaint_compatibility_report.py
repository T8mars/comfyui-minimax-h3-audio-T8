from h3_audio_t8_pkg.video_outpaint_compatibility_report import (
    OUTPAINT_COMBINATION_POLICY,
    outpaint_model_compatibility_report,
)
from test_video_outpaint_execution import _model


def test_policy_names_every_requested_acceleration_and_postprocess_boundary():
    assert OUTPAINT_COMBINATION_POLICY["native_stock_20_steps"] == "supported"
    assert "supported_memory" in OUTPAINT_COMBINATION_POLICY["pinned_kj_low_vram_attention"]
    assert OUTPAINT_COMBINATION_POLICY["dlss_nr_after_completed_compose"].startswith("supported")
    assert OUTPAINT_COMBINATION_POLICY["vdn"].startswith("unsupported_different_model_architecture")
    for name in ("turbo_lora", "speed", "sla_attention", "fast_h3", "prompt_relay", "unknown_lora_or_wrapper"):
        assert OUTPAINT_COMBINATION_POLICY[name].startswith("allowed_user_risk_")


def test_unknown_weight_patch_is_kept_but_cannot_reuse_a_portable_identity():
    model = _model()
    assert outpaint_model_compatibility_report(model)["ready"] is True
    model.patches["diffusion_model.fake.weight"] = object()
    report = outpaint_model_compatibility_report(model)
    assert report["ready"] is True
    assert report["status"] == "user_stack_unverified_nonportable_identity"
    assert report["identity"]["portable_cache_reuse"] is False
    assert report["quality_or_vram_acceptance_implied"] is False
    assert "diffusion_model.fake.weight" in model.patches
    assert report["model_filename_used_as_evidence"] is False
