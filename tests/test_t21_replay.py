import pytest
import torch

from h3_audio_t8_pkg.conditioning_replay import load_positive, save_positive


def test_explicit_cache_isolated_and_complete(tmp_path):
    store = tmp_path / "test.safetensors"
    ctx = torch.randn(1, 2, 6).bfloat16()
    positive = [[ctx, {"minimax_refs": [{"kind":"image", "latent":ctx[..., ::2]}], "tags":(None, 2)}]]
    save_positive(store, positive, identity="a"*64)
    result = load_positive(store, identity="a"*64)
    assert torch.equal(result[0][0], ctx)
    assert result[0][1]["tags"] == (None, 2)
    assert torch.equal(result[0][1]["minimax_refs"][0]["latent"], ctx[..., ::2])
    with pytest.raises(ValueError, match="mismatch"):
        load_positive(store, identity="b"*64)
    data = bytearray(store.read_bytes())
    data[-1] ^= 1
    store.write_bytes(data)
    with pytest.raises(ValueError):
        load_positive(store, identity="a"*64)


def test_unsupported_payloads_do_not_replace_published_cache(tmp_path):
    store = tmp_path / "test.safetensors"
    store.write_bytes(b"keep")
    for value in (object(), lambda: None, torch.tensor([float("nan")]), {1: False}):
        with pytest.raises(ValueError):
            save_positive(store, [[torch.ones(1), {"bad":value}]], identity="a"*64)
        assert store.read_bytes() == b"keep"
