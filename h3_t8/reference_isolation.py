"""Request-local, unquantized reference KV for an explicitly changed topology."""
from dataclasses import dataclass, field
import math
import time

import torch
from comfy import model_management, model_prefetch, quant_ops
from comfy.ldm.minimax import model as core
from comfy.ldm.modules.attention import AttentionTensorContainer

GIB = 1024**3
CPU = torch.device("cpu")


def host_available():
    return model_management.get_free_memory(CPU)


@dataclass
class Entry:
    identity: tuple
    reference: torch.Tensor
    positions: torch.Tensor
    kv: list = field(default_factory=list)
    output: torch.Tensor | None = None
    bytes: int = 0


@dataclass
class Session:
    mode: str
    cap_bytes: int
    current: Entry | None = None
    events: list = field(default_factory=list)
    peak_bytes: int = 0

    def clear(self):
        self.current = None


def positions(layout):
    n = layout.seq_len
    flags = torch.zeros(n, dtype=torch.bool)
    off = 0
    for start, stop, kind in layout.segments:
        if start != off or not start <= stop <= n:
            raise ValueError("Packed H3 segment offsets do not cover the supplied sequence")
        if kind == "ref_img":
            flags[start:stop] = True
        off = stop
    if off != n or layout.position_ids.shape != (n, 3):
        raise ValueError("Packed H3 positions have the wrong shape")
    return flags.nonzero().flatten(), (~flags).nonzero().flatten()


def select_modulation(segments, idx, total):
    out = []
    off = dest = 0
    for start, end, value in segments:
        if start != off or not start < end <= total:
            raise ValueError("Invalid native H3 AdaLN spans")
        selected = idx[(idx >= start) & (idx < end)] - start
        off = end
        if selected.numel():
            if isinstance(value, torch.Tensor):
                value = value.index_select(0, selected.to(value.device))
            out.append((dest, dest + selected.numel(), value))
            dest += selected.numel()
    if off != total or dest != idx.numel():
        raise ValueError("Unmatched rows for native H3 AdaLN")
    return out


def project(attn, x, rope):
    rows = x.shape[0]
    h, d = attn.heads, attn.head_dim
    q, k, v = attn.qkv_proj(x).split(h*d, dim=-1)
    q, k = q.view(1, rows, h, d), k.view(1, rows, h, d)
    if rope is not None:
        qw = model_management.cast_to(attn.q_norm.weight, device=x.device)
        kw = model_management.cast_to(attn.k_norm.weight, device=x.device)
        quant_ops.ck.rms_rope_split_half_(q, k, rope, qw, kw, epsilon=attn.q_norm.eps,
                                         rot_dim=rope.shape[-3]*2)
    else:
        q, k = attn.q_norm(q), attn.k_norm(k)
    return q[0], k[0], v.view(rows, h, d)


def attend(attn, q, k, v, opts):
    def cont(x):
        return AttentionTensorContainer(x.transpose(0, 1).unsqueeze(0))
    result = core.optimized_attention(
        cont(q), cont(k), cont(v), attn.heads, preferred_attention=attn.comfy_attention,
        mask=None, skip_reshape=True, transformer_options=opts)
    return attn.out_proj(result.squeeze(0))


def restore_order(dynamic, reference, ref, dyn):
    i = int(ref[0])
    if int(ref[-1]) - i + 1 == ref.numel():
        return torch.cat((dynamic[:i], reference, dynamic[i:]), dim=0)
    target = dynamic.new_empty((len(ref)+len(dyn), *dynamic.shape[1:]))
    target.index_copy_(0, ref.to(dynamic.device), reference)
    target.index_copy_(0, dyn.to(dynamic.device), dynamic)
    return target


def reusable(entry, identity, reference, pos):
    if entry is None:
        return False, "cold"
    if identity != entry.identity:
        return False, "model_cfg_or_reference_clock_changed"
    if not torch.equal(pos, entry.positions):
        return False, "reference_positions_changed"
    if not torch.equal(reference, entry.reference):
        return False, "reference_embeddings_changed"
    return True, "request_local_kv_hit"


def execute(network, h, t_emb, mod, layout, options, session, baseline, *, clock, static_key,
            cache_disabled_reason=None):
    ref, dyn = positions(layout)
    if not ref.numel() or not dyn.numel():
        session.clear()
        session.events.append({"status": "delegated", "reason": "no_visual_reference_or_live_rows"})
        return baseline(h, t_emb, mod, layout, options)
    start = time.perf_counter()
    dtype, device = h.dtype, h.device
    idx_r, idx_d = ref.to(device), dyn.to(device)
    pos_r = layout.position_ids.index_select(0, ref.to(layout.position_ids.device))
    pos_d = layout.position_ids.index_select(0, dyn.to(layout.position_ids.device))
    x, r = h.index_select(0, idx_d), h.index_select(0, idx_r)
    clock = float(clock)
    if not math.isfinite(clock) or not 0 <= clock <= 1:
        raise ValueError("H3 visual reference clock must be in [0, 1]")

    identity = (static_key, id(network), tuple(id(b) for b in network.blocks), str(device), str(dtype), clock,
                tuple(options.get("cond_or_uncond", ())))
    hit = False
    reason = "isolation_without_cache"
    entry = None
    cached_this_step = 0
    if session.mode == "isolate_host_kv" and cache_disabled_reason is None:
        hit, reason = reusable(session.current, identity, r, pos_r)
        if hit:
            entry = session.current
        else:
            session.clear()
            estimate = len(ref) * h.element_size() * 2 * sum(b.attn.heads*b.attn.head_dim for b in network.blocks)
            if estimate > session.cap_bytes:
                reason = "user_host_cache_budget"
            elif estimate > host_available():
                reason = "system_host_memory_available"
            else:
                entry = Entry(identity, r.detach().clone(), pos_r.detach().clone())
    else:
        session.clear()
        if cache_disabled_reason is not None:
            reason = cache_disabled_reason

    mod_d = select_modulation(mod, dyn, len(h))
    rope_d = core.rope_rotation_table(network.rope_freqs(pos_d, device), dtype)
    if not hit:
        mod_r = [(0, len(ref), core.SEG_TAG["ref_img"])]
        t_r = network._time_embedding([clock], device, dtype)
        rope_r = core.rope_rotation_table(network.rope_freqs(pos_r, device), dtype)
    prefetch = model_prefetch.make_prefetch_queue(list(network.blocks), device, options)
    try:
        for i, block in enumerate(network.blocks):
            model_prefetch.prefetch_queue_pop(prefetch, device, block, malloc_scope="block")
            options["block_index"] = i
            if hit:
                kr, vr = (z.to(device=device) for z in entry.kv[i])
            else:
                captured = []

                def frozen(z, rope_freqs=None, transformer_options=None):
                    qr, kr_, vr_ = project(block.attn, z, rope_freqs)
                    captured.extend((kr_, vr_))
                    return attend(block.attn, qr, kr_, vr_, transformer_options or {})

                r = block(r, t_r, mod_r, rope_r, transformer_options=options, attention=frozen)
                kr, vr = captured
                if entry is not None:
                    need = sum(z.numel()*z.element_size() for z in (kr, vr))
                    if entry.bytes + need > session.cap_bytes:
                        reason, entry = "user_host_cache_budget", None
                    elif need > host_available():
                        reason, entry = "system_host_memory_available", None
                    else:
                        entry.kv.append(tuple(z.detach().contiguous().to(device=CPU, copy=True) for z in (kr, vr)))
                        entry.bytes += need
                        cached_this_step += need
                        session.peak_bytes = max(entry.bytes, session.peak_bytes)

            def live(z, rope_freqs=None, transformer_options=None):
                q, k, v = project(block.attn, z, rope_freqs)
                return attend(block.attn, q, restore_order(k, kr, ref, dyn),
                              restore_order(v, vr, ref, dyn), transformer_options or {})

            x = block(x, t_emb, mod_d, rope_d, transformer_options=options, attention=live)
            del kr, vr, live
            if not hit:
                del captured, frozen
    finally:
        model_prefetch.prefetch_queue_pop(prefetch, device, None, malloc_scope="block")
    if hit:
        r = entry.output
    elif entry is not None:
        entry.output = r.detach().clone()
        session.current = entry
    out = torch.empty_like(h)
    out.index_copy_(0, idx_d, x)
    out.index_copy_(0, idx_r, r)
    session.events.append({
        "status": "isolated", "reason": reason, "cache_reused": hit,
        "reference_rows": len(ref), "live_rows": len(dyn), "reference_clock": clock,
        "host_copy_bytes": cached_this_step,
        "host_resident_bytes": entry.bytes if entry is not None else 0,
        "unsynchronized_wall_seconds": time.perf_counter()-start,
    })
    return out
