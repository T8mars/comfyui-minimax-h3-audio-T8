"""CPU probes for MoBack request isolation; no weights, downloads, or CUDA."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import logging
import os
from types import SimpleNamespace
import weakref

import pytest
import torch

from h3_audio_t8_pkg.moback_vendor.moback_core.ops import _triton


@pytest.fixture(scope="module")
def runtime():
    # The rest of T8 must remain usable without optional MoBack dependencies.
    pytest.importorskip("accelerate")
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    from h3_audio_t8_pkg.moback_vendor import runtime
    return runtime


def test_moback_releases_device_layout_and_rope(runtime):
    from h3_audio_t8_pkg.moback_vendor.moback_core.models import transformer
    from h3_audio_t8_pkg.moback_vendor.moback_core.ops.segmented_vsa import build_vsa_layout

    device = torch.device("cpu")
    refs = (
        weakref.ref(transformer._cached_rope_real(((),), 0, 2, 2, 4, 4, 128, device)),
        weakref.ref(transformer._cached_t2v_rope_real(1, 2, 4, 4, 128, device)),
        weakref.ref(build_vsa_layout(((2, 4, 4), (2, 4, 4)), device).source),
    )
    assert all(ref() is not None for ref in refs)
    runtime.MODEL_CACHE.clear()
    assert all(ref() is None for ref in refs)


def test_moback_attention_scope_does_not_affect_other_threads(runtime, monkeypatch):
    monkeypatch.delenv("MOBACK_DISABLE_TRITON", raising=False)
    monkeypatch.setattr(_triton, "HAS_TRITON", True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="interrupted"):
            with runtime._scoped_attention_backend("pytorch"):
                assert not _triton.use_triton()
                assert pool.submit(_triton.use_triton).result()
                assert "MOBACK_DISABLE_TRITON" not in os.environ
                with runtime._scoped_attention_backend("triton"):
                    assert _triton.use_triton()
                assert not _triton.use_triton()
                raise RuntimeError("interrupted")
        assert _triton.use_triton()


def test_moback_explicit_triton_fallback_is_visible(runtime, monkeypatch, caplog):
    monkeypatch.setattr(_triton, "HAS_TRITON", False)
    with caplog.at_level(logging.WARNING), runtime._scoped_attention_backend("triton"):
        assert not _triton.use_triton()
    assert "triton" in caplog.text.lower() and "pytorch" in caplog.text.lower()


def test_moback_triton_auto_respects_environment(runtime, monkeypatch):
    monkeypatch.setattr(_triton, "HAS_TRITON", True)
    monkeypatch.setenv("MOBACK_DISABLE_TRITON", "yes")
    with runtime._scoped_attention_backend("auto"):
        assert not _triton.use_triton()
        with runtime._scoped_attention_backend("triton"):
            assert _triton.use_triton()
            assert os.environ["MOBACK_DISABLE_TRITON"] == "yes"
        assert not _triton.use_triton()


def test_moback_interrupt_restores_cpu_and_only_seeds_selected_gpu(runtime, monkeypatch):
    class Interrupted(Exception):
        pass

    # Stop before the first GPU allocation. Trigger the same CPU randomness
    # that loading an nn.Module consumes before its checkpoint is assigned.
    def fake_vae(*args, **kwargs):
        torch.rand(1)
        return SimpleNamespace(config=SimpleNamespace(spatial_compression_ratio=8))

    events = []
    gpu = torch.device("cuda:1")

    def seed(kind, value):
        events.append((kind, value))
        raise Interrupted

    old = torch.get_rng_state()
    mm = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None,
                         soft_empty_cache=lambda: None, free_memory=lambda *a: None)
    monkeypatch.setattr(runtime, "_comfy_helpers", lambda: (mm, lambda total: None))
    monkeypatch.setattr(runtime.MODEL_CACHE, "get_vae", fake_vae)
    monkeypatch.setattr(runtime, "read_expert_config", lambda _: {"patch_size": (1, 2, 2)})
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda dev: events.append(("save", dev)))
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, dev: events.append(("restore", dev)))
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda value: seed("all", value))
    monkeypatch.setattr(torch.cuda, "manual_seed", lambda value: seed("selected", value))
    try:
        with pytest.raises(Interrupted):
            runtime.run_moback_edit(
                SimpleNamespace(vae_path=None, low_path=None, cache_models=False),
                source_frames=torch.ones(1, 16, 16, 3), fps=25, task="A", prompt="test",
                seed=42, reference_frames=None, anchor_local_indices=[], resolution_mode="original",
                max_side=16, width=16, height=16, memory_mode="low_vram", offload_vae_cache=False,
                attention_backend="auto", device=gpu,
            )
        assert events == [("save", gpu), ("selected", 42), ("restore", gpu)]
        assert torch.equal(torch.get_rng_state(), old)
    finally:
        torch.set_rng_state(old)
