"""Native Core CPU sampling and cache/fallback identity, not GPU/quality claims."""
from copy import deepcopy

import pytest
import torch
from comfy.ldm.minimax import model as native

from h3_audio_t8_pkg import reference_isolation as engine
from h3_audio_t8_pkg import reference_isolation_runtime as runtime
from h3_audio_t8_pkg.nodes_reference_isolation import MiniMaxH3ReferenceIsolationEXPT8
from test_h21_reference_step_cache import equal, sample, two_layers, positive


@pytest.fixture(autouse=True)
def cpu():
    with torch.no_grad():
        yield
    assert not torch.cuda.is_initialized()


def model():
    selected = two_layers()
    selected.model.eval()
    return selected


def test_off_keeps_model_and_no_node_keeps_exact_same_sampler():
    bare = model()
    pos = positive()
    selected, _ = MiniMaxH3ReferenceIsolationEXPT8.execute(bare).result
    assert selected is bare
    assert equal(sample(bare, pos), sample(selected, pos))
    assert not bare.wrappers and not bare.object_patches


def test_real_core_same_topology_exact_hits_request_cleanup_and_new_reference():
    bare, pos = model(), positive()
    control, _ = runtime.configure(bare, "isolate")
    cached, _ = runtime.configure(bare, "isolate_host_kv")
    baseline = sample(bare, pos)
    a, b = sample(control, pos), sample(cached, pos)
    assert not equal(a, baseline)
    assert equal(a, b)
    report = runtime.audit(cached)
    assert report["status"] == "completed" and report["isolation_applied"] == 4
    assert [e["cache_reused"] for e in report["evaluations"]] == [False, True, True, True]
    assert report["peak_host_kv_bytes"] > 0 and report["cached_host_kv_bytes_after_request"] == 0
    assert report["evaluations"][0]["reason"] == "cold"
    changed = deepcopy(pos)
    changed[0][1]["minimax_refs"][1]["latent"].mul_(2)
    a2, b2 = sample(control, changed), sample(cached, changed)
    assert not equal(a, a2) and equal(a2, b2)
    assert runtime.audit(cached)["evaluations"][0]["reason"] == "cold"
    assert runtime.audit(cached)["kv_hits"] == 3
    assert not bare.wrappers and not bare.object_patches


@pytest.mark.parametrize("host_limit", [False, True])
def test_budget_or_host_shortage_keeps_requested_isolation_only(monkeypatch, host_limit):
    bare, pos = model(), positive()
    if host_limit:
        monkeypatch.setattr(engine, "host_available", lambda: 0)
    isolated, _ = runtime.configure(bare, "isolate")
    cached, _ = runtime.configure(bare, "isolate_host_kv", 8 if host_limit else 0)
    assert equal(sample(isolated, pos), sample(cached, pos))
    audit = runtime.audit(cached)
    assert audit["isolation_applied"] == 4 and audit["kv_hits"] == 0 and audit["peak_host_kv_bytes"] == 0
    why = "system_host_memory_available" if host_limit else "user_host_cache_budget"
    assert {e["reason"] for e in audit["evaluations"]} == {why}


def test_preserves_renamed_core_model_with_inherited_runner_and_foreign_attention():
    bare, pos = model(), positive()
    net = bare.model.diffusion_model
    net.__class__ = type("CustomUserModel", (type(net),), {})
    patched, info = runtime.configure(bare, "isolate")
    assert info["status"] == "prepared_not_sampled" and patched is not bare
    prior = net.blocks[0].attn.forward
    observed = []
    def hook(*a, **kw):
        observed.append(True)
        return prior(*a, **kw)
    with_hook = bare.clone()
    with_hook.add_object_patch("diffusion_model.blocks.0.attn.forward", hook)
    # Patch assigned after opt-in: existing owner must be invoked without bypass.
    late = patched.clone()
    late.add_object_patch("diffusion_model.blocks.0.attn.forward", hook)
    assert equal(sample(with_hook, pos), sample(late, pos))
    assert len(observed) == 8
    report = runtime.audit(late)
    assert report["isolation_applied"] == 0
    assert {e["reason"] for e in report["evaluations"]} == {"existing_attention_forward"}


def test_preserves_existing_step_cache_model_wrapper():
    bare, pos = model(), positive()
    from h3_audio_t8_pkg.reference_step_cache_advanced import configure_reference_step_cache
    old, paired, _ = configure_reference_step_cache(bare, pos, "approximate", 2)
    assert equal(sample(old, paired), sample(runtime.configure(old, "isolate")[0], paired))
    selected, info = runtime.configure(old, "isolate_host_kv")
    assert selected is old and info["reason"] == "existing_model_function_wrapper"


def test_no_visual_reference_delegates_and_runtime_error_not_swallowed():
    bare, pos = model(), positive()
    pos[0][1]["minimax_refs"] = [r for r in pos[0][1]["minimax_refs"] if r["kind"] == "audio"]
    selected, _ = runtime.configure(bare, "isolate_host_kv")
    assert equal(sample(bare, pos), sample(selected, pos))
    assert {e["reason"] for e in runtime.audit(selected)["evaluations"]} == {"no_visual_reference_or_live_rows"}
    with pytest.raises(ValueError, match="finite nonnegative"):
        runtime.configure(bare, "isolate_host_kv", float("nan"))


def test_invalidation_of_each_exact_identity_and_reference_position():
    x = torch.randn(2, 4)
    p = torch.zeros(2, 3)
    ident = ("model1", 1., 0, .999)
    entry = engine.Entry(ident, x.clone(), p.clone())
    assert engine.reusable(entry, ident, x, p)[0]
    for m in (("model2", 1., 0, .999), ("model1", 2., 0, .999), ("model1", 1., 1, .999), ("model1", 1., 0, .91)):
        assert not engine.reusable(entry, m, x, p)[0]
    assert engine.reusable(entry, ident, x+1, p)[1] == "reference_embeddings_changed"
    assert engine.reusable(entry, ident, x, p+1)[1] == "reference_positions_changed"
