"""T8 isolated gate-trajectory experiment. Disabled by default; not a new sampler.

Forecast a block stack's delta, never the noisy input, denoiser output or
audio clock. This is an independent approximation with three probe layers,
not a port of another engine or a claim of numerical equivalence.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import math

import torch


def screen(*, stages, sampler, cfg, conflicts=()):
    """Only the fixed 20/25-step experiment is admitted, never sum two stages."""
    if len(stages) != 1:
        return "multiple_stages"
    if stages[0] < 10:
        return "short_schedule"
    if stages[0] not in (20, 25):
        return "outside_test_grid"
    if sampler not in ("dual_clock_euler", "euler"):
        return "not_deterministic_euler"
    if cfg != 1.0:
        return "multiple_guidance_paths"
    if conflicts:
        return "preserve:" + ",".join(sorted(conflicts))
    return None


def weights(features):
    """Three free weights in a truncated gate basis, anchored at the latest full step.

    Project a ridge fit onto a bounded box. The last coefficient is the
    complement, preserving constant residuals exactly. Abstain off trajectory.
    """
    if len(features) != 5:
        raise ValueError("Expected four complete gate vectors and the current one")
    values = torch.stack(features).detach().cpu().double().flatten(1)
    if not torch.isfinite(values).all() or not values.numel():
        return None
    centered = values[[0, 1, 2, 4]] - values[3]
    gram = centered @ centered.T
    scale = float(gram.diagonal().max())
    if scale <= 1e-20:
        return None
    gram /= scale
    eig, vec = torch.linalg.eigh(gram)
    reduced = vec[:, -3:] * eig[-3:].clamp_min(0).sqrt()
    a = reduced[:3]
    target = reduced[3]
    matrix = a @ a.T + .005 * torch.eye(3, dtype=torch.float64)
    rhs = a @ target
    solution = torch.zeros_like(rhs)
    # Cyclic coordinate descent on a strictly convex quadratic.
    for _ in range(24):
        for i in range(3):
            u = solution[i] + (rhs[i] - matrix[i] @ solution) / matrix[i, i]
            solution[i] = u.clamp(-.65, .65)
    last = 1. - float(solution.sum())
    if not .2 <= last <= 1.85:
        return None
    score = float((solution @ a - target).norm() / target.norm().clamp_min(1e-9))
    if not math.isfinite(score) or score > .55:
        return None
    return [*solution.tolist(), last]


def _gates(network, embeddings, segments, layout):
    rows = {(a, b): row for a, b, row in segments if type(row) is int}
    indices = [rows.get((a, b)) for a, b, kind in layout.segments if kind in ("video", "audio")]
    if len(indices) != 2 or None in indices:
        return None
    probes = []
    for i in sorted({0, len(network.blocks) // 2, len(network.blocks) - 1}):
        values = network.blocks[i].adaln_proj(embeddings)
        for gate in (values[2], values[5]):
            probes.append(gate[indices].reshape(-1))
    return torch.cat(probes).detach().float().cpu()


class Session:
    """One worker-owned request. No global cache and no writes to the input MODEL."""
    def __init__(self, sigmas, reason=None):
        self.grid = tuple(map(float, sigmas))
        self.reason = reason
        self.history = deque(maxlen=4)
        self.binding = None
        self.evaluations = self.full = self.predictions = 0
        self.read_bytes = self.write_bytes = self.peak_bytes = 0
        self.events = []

    def disable(self, reason):
        if self.reason is None:
            self.reason = reason
        self.history.clear()

    def report(self):
        return dict(method="t8_three_probe_gate_forecast", scheduled=len(self.grid)-1,
                    evaluations=self.evaluations, full_stack=self.full, predicted=self.predictions,
                    history_read_bytes=self.read_bytes, history_write_bytes=self.write_bytes,
                    peak_history_bytes=self.peak_bytes, trace=self.events, bypass=self.reason,
                    quality_accepted=False)

    def forward(self, original, network, h, t_emb, mod_segments, layout, transformer_options):
        from .reference_step_cache import logical_step

        index = self.evaluations
        self.evaluations += 1
        args = (h, t_emb, mod_segments, layout, transformer_options)

        def exact():
            self.full += 1
            return original(*args)

        if self.reason:
            return exact()
        try:
            current = logical_step(transformer_options)
        except (ValueError, TypeError):
            current = None
        if not current or current != (self.grid, index):
            self.disable("schedule_changed_or_extra_evaluation")
            return exact()
        if (any(transformer_options.get(k) for k in
                ("patches_replace", "patches", "optimized_attention_override", "control"))
                or transformer_options.get("cond_or_uncond", [0]) != [0]
                or any(type(row) is not int for _, _, row in mod_segments)):
            self.disable("external_patch_or_mixed_modulation")
            return exact()
        signature = (tuple(layout.signature), tuple(layout.segments), tuple(h.shape), h.dtype, h.device,
                     tuple(transformer_options.get("uuids", ())))
        if self.binding is not None and self.binding != signature:
            self.disable("layout_or_condition_changed")
            return exact()
        self.binding = signature
        if index >= len(self.grid)-3:
            self.history.clear()
            return exact()
        feature = _gates(network, t_emb, mod_segments, layout)
        if feature is None:
            self.disable("nonuniform_modulation")
            return exact()
        entry = dict(step=index+1, action="evaluate")
        self.events.append(entry)
        if len(self.history) == 4 and index % 2 == 0:
            coeff = weights([s for s, _ in self.history] + [feature])
            if coeff is not None:
                # Keep the running sum in FP32 and transfer only one residual at a time.
                prediction = h.to(torch.float32, copy=True)
                for (_, delta), gain in zip(self.history, coeff):
                    prediction.add_(delta.to(h.device), alpha=gain)
                    self.read_bytes += delta.nbytes
                prediction = prediction.to(h.dtype)
                if bool(torch.isfinite(prediction).all()):
                    entry.update(action="predict", coefficients=coeff)
                    self.predictions += 1
                    return prediction
                self.disable("nonfinite_prediction")
                return exact()
            entry["reason"] = "outside_gate_fit"
        # Core's block loop modifies its packed input in place.
        before = h.detach().clone()
        result = exact()
        delta = torch.sub(result, before).detach().to("cpu", copy=True)
        if not torch.isfinite(delta).all():
            self.disable("nonfinite_history")
            return result
        self.history.append((feature, delta))
        self.write_bytes += delta.nbytes
        self.peak_bytes = max(self.peak_bytes, sum(x.nbytes + y.nbytes for x, y in self.history))
        return result


@contextmanager
def forecast(model, positive, sigmas, *, sampler, cfg=1., conflicts=(), stages=None):
    """Adapter for a single fixed positive, single guider call in the benchmark."""
    from comfy.ldm.minimax.model import MiniMaxH3Model

    bypass = list(conflicts)
    if len(positive) != 1:
        bypass.append("scheduled_conditioning")
    else:
        meta = positive[0][1]
        if any(k in meta for k in ("control", "mask", "minimax_keyframes", "start_percent",
                                    "end_percent", "hooks", "model_conds", "gligen")):
            bypass.append("conditional_control")
    network = model.get_model_object("diffusion_model")
    key = "diffusion_model._run_blocks"
    original = getattr(network, "_run_blocks", None)
    if (model.model_options.get("model_function_wrapper") or key in model.object_patches
            or getattr(original, "__func__", None) is not getattr(MiniMaxH3Model, "_run_blocks", None)
            or not callable(original) or not getattr(network, "blocks", None)):
        bypass.append("existing_model_owner")
    reason = screen(stages=stages if stages is not None else (len(sigmas)-1,),
                    sampler=sampler, cfg=cfg, conflicts=bypass)
    session = Session(sigmas, reason)
    try:
        if reason:
            yield model, session
        else:
            clone = model.clone()

            def run(h, t_emb, mod_segments, layout, transformer_options):
                return session.forward(original, network, h, t_emb, mod_segments, layout, transformer_options)

            clone.add_object_patch(key, run)
            yield clone, session
    finally:
        session.history.clear()
        if not reason and session.evaluations != len(session.grid)-1:
            session.disable("incomplete_or_unobserved")
