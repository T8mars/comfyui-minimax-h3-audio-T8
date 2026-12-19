"""#33: exercise real H3 layout, rotary table, prefetch and block-loop code without weights."""
import pytest
import torch
from comfy.ldm.minimax import model as core

from h3_audio_t8_pkg import sol_attn_minimax_v2 as sol


class Block(torch.nn.Module):
    def forward(self, h, t_emb, segments, rope, transformer_options):
        self.order = h[:, 0].clone()
        self.bounds = (transformer_options.get("sol_h3_video_span"),
                       transformer_options.get("sol_h3_audio_span"))
        rows = torch.cat([v if torch.is_tensor(v) else torch.full((b - a,), v, device=h.device)
                          for a, b, v in segments])
        x = h[:, 1:] + rows[:, None] * .01 + rope[0, :, 0, :, 0, 0]
        # Dense attention is permutation-equivariant when the rows stay paired.
        y = (x @ x.T / x.shape[-1]).softmax(-1) @ x
        return torch.cat([h[:, :1], x + .1 * y], dim=1)


class Network(torch.nn.Module):
    _run_blocks = getattr(core.MiniMaxH3Model, "_run_blocks", None)

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block(), Block(), Block()])

    def rope_freqs(self, position_ids, device):
        return position_ids.to(device).repeat(1, 2)

    def _forward(self, x, timestep, context, transformer_options):
        layout, mods = context
        return self._run_blocks(x, timestep, mods, layout, transformer_options)


class InlineNetwork(Network):
    _run_blocks = None

    def _forward(self, x, timestep, context, transformer_options):
        layout, mods = context
        rope = core.rope_rotation_table(self.rope_freqs(layout.position_ids, x.device), x.dtype)
        for block in self.blocks:
            x = block(x, timestep, mods, rope, transformer_options=transformer_options)
        return x


def inputs(device="cpu", per_token=True):
    layout = core.PackedLayout(7, 3, 10, 14, 2)
    h = torch.arange(layout.seq_len, device=device, dtype=torch.float64)[:, None]
    x = torch.cat([h, torch.sin(h.expand(-1, 3))], dim=1)
    mods = [(a, b, torch.arange(b - a, device=device) if per_token and kind in ("audio", "video") else 7)
            for a, b, kind in layout.segments]
    opts = dict(sol_morton=True, sigmas=[.5], minimax_h3_layout=layout,
                sol_compose={"min_tokens": 1, "sigma_start": .9, "sigma_end": .1})
    return x, (layout, mods), opts


native = pytest.mark.skipif(Network._run_blocks is None, reason="Core uses the inline block loop")


@native
@pytest.mark.parametrize("curve", ["2d_frame", "3d"])
@pytest.mark.parametrize("per_token", [True, False])
def test_stack_equivalence(curve, per_token, device="cpu"):
    net = Network()
    before = core.PackedLayout.__init__
    x, ctx, opts = inputs(device, per_token)
    src = x.clone()
    pos = ctx[0].position_ids.clone()
    mods = ctx[1][-1][2]
    baseline = net._forward(x, None, ctx, {})
    sol.install_h3_morton(net)
    wrapper = net._run_blocks
    sol.install_h3_morton(net)
    assert net._run_blocks is wrapper and core.PackedLayout.__init__ is before
    assert all(not (b._forward_hooks or b._forward_pre_hooks) for b in net.blocks)
    opts["sol_morton_curve"] = curve
    actual = net._forward(x, None, ctx, opts)
    assert "sol_h3_video_span" not in opts and "sol_h3_audio_span" not in opts
    assert opts["minimax_h3_layout"] is ctx[0]
    assert torch.equal(src, x) and torch.equal(pos, ctx[0].position_ids)
    if per_token:
        assert torch.equal(mods, torch.arange(mods.numel(), device=device))
    a, b, _ = ctx[0].segments[-1]
    for block in net.blocks:
        assert block.bounds == ((a, b), ctx[0].segments[-2][:2])
        assert torch.equal(block.order[:a], x[:a, 0])
        assert not torch.equal(block.order[a:b], x[a:b, 0])
    torch.testing.assert_close(actual, baseline, rtol=1e-12, atol=1e-12)
    assert all(t.device.type == "cpu" for pair in sol._DEVICE_CACHE.values() for t in pair)


@native
@pytest.mark.parametrize("reason", ["early", "late", "small", "disabled", "mismatch", "split"])
def test_inactive_does_not_shuffle_or_drop_sink(reason):
    net = Network()
    sol.install_h3_morton(net)
    x, ctx, opts = inputs()
    if reason == "early":
        opts["sigmas"] = [1.]
    elif reason == "late":
        opts["sigmas"] = [0.]
    elif reason == "small":
        opts["sol_compose"]["min_tokens"] = 12288
    elif reason == "disabled":
        opts.pop("sol_morton")
    elif reason == "mismatch":
        ctx[0].signature = (7, 3, 12, 14, 2)
    elif reason == "split":
        a, b, row = ctx[1].pop()
        ctx[1].extend([(a, a + 1, row[:1]), (a + 1, b, row[1:])])
    net._forward(x, None, ctx, opts)
    assert torch.equal(net.blocks[0].order, x[:, 0])
    assert net.blocks[0].bounds[0] == ctx[0].segments[-1][:2]


@native
def test_stack_exception_restores_layout_options_and_input():
    x, ctx, opts = inputs()
    before = x.clone()
    net = Network()
    opts["sol_h3_audio_span"] = None
    opts["sol_h3_video_span"] = (0, 1)

    def fail(*args):
        assert opts["minimax_h3_layout"] is not ctx[0]
        raise RuntimeError("block failed")

    net._run_blocks = fail
    sol.install_h3_morton(net)
    with pytest.raises(RuntimeError, match="block failed"):
        net._forward(x, None, ctx, opts)
    assert torch.equal(before, x)
    assert opts["sol_h3_video_span"] == (0, 1) and opts["sol_h3_audio_span"] is None
    assert opts["minimax_h3_layout"] is ctx[0]


def test_legacy_inline_moves_modulation_at_every_block(monkeypatch):
    # Provide the module-owned PackedLayout expected by pre-_run_blocks Core.
    import sys
    monkeypatch.setattr(sys.modules[__name__], "PackedLayout", core.PackedLayout, raising=False)
    monkeypatch.setattr(core.PackedLayout, "__init__", core.PackedLayout.__init__)
    monkeypatch.setattr(sol, "_PATCHED_LAYOUTS", set(sol._PATCHED_LAYOUTS))
    monkeypatch.setattr(sol, "_SPANS", dict(sol._SPANS))
    net = InlineNetwork()
    sol.install_h3_morton(net)
    x, ctx, opts = inputs()
    base = net._forward(x, None, ctx, {})
    actual = net._forward(x, None, ctx, opts)
    assert not torch.equal(net.blocks[0].order, x[:, 0])
    torch.testing.assert_close(actual, base, rtol=1e-12, atol=1e-12)
