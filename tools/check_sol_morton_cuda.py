"""Opt-in #33 regression: real Core + CUDA allocator, lightweight in-place blocks.

Run as a standalone process with the ComfyUI Python environment, not in a server.
This checks row alignment and memory-graph lifetimes, NOT image quality or speed.
"""
import argparse
import importlib.util
from pathlib import Path
import sys
import threading


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True, help="ComfyUI root")
    args = parser.parse_args()
    sys.path.insert(0, str(args.core.resolve(strict=True)))
    sys.argv[:] = [sys.argv[0], "--enable-dynamic-vram", "--cuda-malloc"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import cuda_malloc  # noqa: F401 -- configure cudaMallocAsync before importing torch
    import comfy_aimdo.control as aim
    aim.init()
    import torch
    from comfy import model_prefetch as pf, memory_management as mem
    from comfy.ldm.minimax import model as core
    # A checkout of Core can have another Sol file at its root. Never test it.
    source = Path(__file__).resolve().parents[1] / "sol_attn_minimax_v2.py"
    spec = importlib.util.spec_from_file_location("t8_sol_cuda_probe", source)
    sol = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sol
    spec.loader.exec_module(sol)
    print("Sol:", source)

    device = torch.device("cuda:0")
    if torch.cuda.get_allocator_backend() != "cudaMallocAsync" or not aim.init_devices([(0, 0)]):
        raise RuntimeError("Need an active aimdo CUDA allocator for this probe")
    mem.aimdo_enabled = True
    if not pf.malloc_graph_enabled(device):
        raise RuntimeError("Core allocator tracing disabled")
    print(torch.cuda.get_device_name(device), torch.__version__, torch.cuda.get_allocator_backend())

    class Block(torch.nn.Module):
        def forward(self, h, t_emb, mod_segments, rope, transformer_options):
            # Core's _mod_gate updates the residual in-place. Returning fresh
            # per-block storage here breaks replay even in the dense control.
            a, b, row = mod_segments[-1]
            h.add_(rope[0, :, 0, :, 0, 0])
            h[a:b].add_(row[:, None])
            return h

    class Network(torch.nn.Module):
        _run_blocks = core.MiniMaxH3Model._run_blocks

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block() for _ in range(4)])

        def rope_freqs(self, positions, device):
            return positions.to(device).repeat(1, 2)

        def _forward(self, x, timestep, context, transformer_options):
            return self._run_blocks(x, timestep, *context, transformer_options)

    with torch.inference_mode():
        net = Network()
        sol.install_h3_morton(net)
        for size, t, height, width in [(60528, 25, 80, 120), (168598, 28, 120, 200)]:
            layout = core.PackedLayout(size - t * height * width // 4 - 4, t, height, width, 2)
            if layout.seq_len != size:
                raise RuntimeError("Unexpected Core packed sequence length")
            mods = [(a, b, torch.arange(b - a, device=device) % 13 if k == "video" else 2)
                    for a, b, k in layout.segments]
            x = (torch.arange(size, device=device)[:, None] % 59).expand(-1, 3).contiguous().double()
            context = mods, layout
            expected = net._forward(x.clone(), None, context, {})
            out = torch.empty_like(x)
            for curve in ("2d_frame", "3d"):
                opts = dict(sol_compose=dict(min_tokens=12288, sigma_start=.9, sigma_end=.1),
                            sol_morton=True, sol_morton_curve=curve, minimax_h3_layout=layout)
                try:
                    for sigma in (1., .9, .5, .1, 0.):
                        opts["sigmas"] = [sigma]
                        with pf.malloc_graph_scope(device):
                            out.copy_(net._forward(x.clone(), None, context, opts))
                        torch.cuda.synchronize(device)
                        graph = pf.MALLOC_GRAPHS[threading.get_ident()]
                        error = (expected - out).abs().max().item()
                        print(size, curve, sigma, "max_abs", error, "rogues", graph.rogue_count, "peak", graph.peak_used)
                        if error != 0 or graph.rogue_count or not graph.peak_used:
                            raise RuntimeError("Numerical mismatch or invalid allocation graph")
                        del graph
                finally:
                    pf.cleanup_malloc_graph()
        if any(t.device.type != "cpu" for pair in sol._DEVICE_CACHE.values() for t in pair):
            raise RuntimeError("Morton cache retained device allocations")


if __name__ == "__main__":
    main()
