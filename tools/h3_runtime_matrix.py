"""Opt-in H3 AV runtime matrix in two private processes (no shared Core changes)."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

from h3_cold_warm_baseline import DEFAULT_CORE, ROOT, digest, json_sha, package, write_new


MODELS = {
    "unet": ("diffusion_models", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
    "clip": ("text_encoders", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
    "video_vae": ("vae", "minimax_h3_video_vae_fp16.safetensors"),
    "audio_vae": ("vae", "minimax_h3_audio_vae_fp32.safetensors"),
}
RECIPE = {
    "width": 896, "height": 512, "frames": 56, "fps": 24, "steps": 4, "seed": 2026120521,
    "shift_video": 12., "shift_audio": 3., "reserve_vram_gib": 6.,
    "text": ("A stationary medium shot of a glass paperweight and a sage-green notebook on a desk, "
             "with sunlight gradually brightening across the tabletop. Quiet room tone, no speech."),
}
POLICIES = ("retain_when_core_allows", "evict_before_run")


def _snapshot(path):
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _freeze(path):
    first = _snapshot(path)
    value = digest(path)
    if _snapshot(path) != first:
        raise RuntimeError(f"File changed during identity verification: {path}")
    return {"path": str(path.resolve()), "sha256": value, **first}


def _receipt_paths(core, weight_names):
    found = {}
    for name, (kind, default) in MODELS.items():
        supplied = Path(weight_names.get(name) or default)
        path = supplied if supplied.is_absolute() else core / "models" / kind / supplied
        found[name] = _freeze(path)
    return found


def _request(core, names):
    files = _receipt_paths(core, names)
    sources = {
        path.as_posix(): _freeze(path) for path in (
            Path(__file__), ROOT / "h3_t8/acceleration_measurement.py",
            ROOT / "h3_t8/acceleration_diagnostics.py", ROOT / "h3_t8/sampling.py",
            ROOT / "h3_t8/h3_av_delivery.py", core / "comfy/model_management.py",
            core / "comfy/ldm/minimax/model.py", core / "comfy/ldm/modules/attention.py",
            core / "comfy/samplers.py", core / "comfy/model_patcher.py",
        )
    }
    return {"schema": "t8.h3.private_runtime_matrix_request.v1", "core": str(core),
            "files": files, "sources": sources, "recipe": dict(RECIPE),
            "exclusive_worker": True}


def _validate_frozen(request, *, content=False):
    for value in (*request["files"].values(), *request["sources"].values()):
        path = Path(value["path"])
        if _snapshot(path) != {k: value[k] for k in ("bytes", "mtime_ns")}:
            raise RuntimeError(f"Recorded inputs changed: {path}")
        if content and digest(path) != value["sha256"]:
            raise RuntimeError(f"Recorded content digest changed: {path}")


def _counter_for_attention(core_attention, ops):
    """Scope to actual H3 dispatches; never infer a CUDA kernel from a setting."""
    dispatch, sdpa = core_attention.optimized_attention, ops.scaled_dot_product_attention
    route, calls = Counter(), Counter()

    def counted_sdpa(*args, **kwargs):
        result = sdpa(*args, **kwargs)
        calls["sdpa"] += 1
        return result

    def counted_dispatch(*args, **kwargs):
        before = calls["sdpa"]
        override = (kwargs.get("transformer_options") or {}).get("optimized_attention_override")
        preferred = getattr(kwargs.get("preferred_attention"), "function", None)
        selected = override if override is not None else (preferred if preferred is not None else dispatch)
        result = dispatch(*args, **kwargs)
        route[getattr(selected, "__name__", type(selected).__name__)] += 1
        calls["dispatch"] += 1
        calls["dense"] += int(calls["sdpa"] > before)
        return result

    @contextmanager
    def track():
        core_attention.optimized_attention = counted_dispatch
        ops.scaled_dot_product_attention = counted_sdpa
        try:
            yield route, calls
        finally:
            core_attention.optimized_attention = dispatch
            ops.scaled_dot_product_attention = sdpa

    return track()


def _worker(request_path):
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if (request.get("schema") != "t8.h3.private_runtime_matrix_request.v1"
            or request.get("exclusive_worker") is not True or request.get("policy") not in POLICIES):
        raise ValueError("Use the explicit isolated matrix controller")
    _validate_frozen(request)
    policy, recipe = request["policy"], request["recipe"]
    core = Path(request["core"])
    sys.path.insert(0, str(core))
    from comfy.cli_args import args
    args.reserve_vram = recipe["reserve_vram_gib"]
    args.use_pytorch_cross_attention = True
    args.disable_comfy_compiler = True
    import av
    import torch
    import comfy.ldm.minimax.model as h3_attention
    import comfy.model_management as mm
    import comfy.ops as ops
    import nodes
    import folder_paths
    from comfy_extras import nodes_custom_sampler as custom
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo

    from importlib import import_module
    pkg = package()
    meter_module = import_module(pkg + ".acceleration_measurement")
    public = import_module(pkg + ".nodes")
    delivery = import_module(pkg + ".nodes_h3_av_delivery")
    sources = request["sources"].values()
    hashes = request["files"]
    torch.set_num_threads(2)
    props = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0).strip()
    runtime = dict(gpu_uuid=str(props.uuid), gpu_name=props.name, torch_version=str(torch.__version__),
                   cuda_version=torch.version.cuda, driver_version=driver,
                   attention_backend="attention_pytorch", pinning_requested="Core default")
    workload = dict(model_sha256=hashes["unet"]["sha256"],
                    conditioning_sha256=json_sha([hashes["clip"]["sha256"], recipe["text"]]),
                    video_vae_sha256=hashes["video_vae"]["sha256"], audio_vae_sha256=hashes["audio_vae"]["sha256"],
                    width=recipe["width"], height=recipe["height"], frames=recipe["frames"],
                    fps_num=recipe["fps"], fps_den=1, seed=recipe["seed"], nfe=recipe["steps"], cfg=1.,
                    recipe_sha256=json_sha(recipe), core_revision=json_sha([s["sha256"] for s in sources]))
    dest = request_path.parent / "output"
    dest.mkdir(exist_ok=False)
    folder_paths.set_output_directory(str(dest))
    for name, row in hashes.items():
        folder_paths.add_model_folder_path(MODELS[name][0], str(Path(row["path"]).parent), is_default=True)

    def filename(name):
        return Path(hashes[name]["path"]).name

    # RSS is a single sample from this Python process, not a host-wide or peak reading.
    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        process = None

    def ram(meter):
        if process is not None:
            meter.record_diagnostic("process_rss_bytes", int(process.memory_info().rss), source="psutil.Process.memory_info().rss")

    loaded = None
    cached = None
    try:
        for label, cache_state, cache_enabled in (
            ("cold", "cold", True), ("warm-cache-off", "warm", False), ("warm-cache-on", "warm", True)
        ):
            meter = meter_module.SynchronizedCudaMeasurement(
                workload, cache_state=cache_state, runtime_identity=runtime, exclusive_process=True)
            meter.attach_diagnostics(dict(attention_backend="attention_pytorch", residency_policy=policy,
                conditioning_cache="reuse_exact_conditioning" if cache_enabled else "recompute_conditioning"))
            try:
                with torch.inference_mode():
                    with meter.stage("residency_prepare"):
                        if policy == "evict_before_run" and cache_state == "warm":
                            mm.unload_all_models()
                            action = "Core unload_all_models in isolated worker"
                        elif cache_state == "cold":
                            action = "fresh Python worker; OS file cache unchanged"
                        else:
                            action = "no explicit eviction; Core can still offload"
                        meter.record_diagnostic("residency_action", action, source="Owned matrix controller")
                        ram(meter)
                    with meter.stage("model_file_loading_or_loader_object_reuse"):
                        if loaded is None:
                            model = nodes.UNETLoader().load_unet(filename("unet"), "default")[0]
                            clip = nodes.CLIPLoader().load_clip(filename("clip"), "minimax", "default")[0]
                            v = nodes.VAELoader().load_vae(filename("video_vae"))[0]
                            a = nodes.VAELoader().load_vae(filename("audio_vae"))[0]
                            loaded = model, clip, v, a
                        else:
                            model, clip, v, a = loaded
                        ram(meter)
                    with meter.stage("conditioning"):
                        hit = cache_enabled and cached is not None
                        if hit:
                            conditioned = cached
                        else:
                            conditioned = MiniMaxH3ImageToVideo.execute(
                                clip, v, recipe["text"], recipe["width"], recipe["height"], recipe["frames"]).result
                            if cached is None:
                                cached = conditioned
                        meter.record_diagnostic("conditioning_cache_hit", hit, source="Same-worker keyed exact prompt/clip/canvas result")
                        meter.record_diagnostic("conditioning_encoder_calls", int(not hit),
                            source="Actual Core MiniMaxH3ImageToVideo invocation")
                        meter.record_diagnostic("graph_cache_hit", False,
                            source="Direct public node calls: no graph executor or graph output cache")
                        ram(meter)
                    forwards = [0]

                    def count_forward(module, inputs):
                        forwards[0] += 1

                    with meter.stage("sampling"):
                        setup = public.MiniMaxH3DualClockSamplerT8.execute(
                            model, conditioned[1], recipe["steps"], recipe["shift_video"], recipe["shift_audio"]).result
                        meter.record_diagnostic("dit_weight_total_bytes", int(model.model_size()), source="Core ModelPatcher.model_size()")
                        meter.record_diagnostic("dit_resident_before_bytes", int(model.loaded_size()),
                            source="Core ModelPatcher.loaded_size() before sampler (not DMA bytes)")
                        handle = model.model.diffusion_model.register_forward_pre_hook(count_forward)
                        try:
                            with _counter_for_attention(h3_attention, ops) as (routes, calls):
                                guider = custom.BasicGuider.execute(setup[0], conditioned[0]).result[0]
                                noise = custom.RandomNoise.execute(recipe["seed"]).result[0]
                                sampled = custom.SamplerCustomAdvanced.execute(
                                    noise, guider, setup[1], setup[2], conditioned[1]).result[0]
                        finally:
                            handle.remove()
                        meter.record_diagnostic("actual_forwards", forwards[0], source="H3 DiT forward hook")
                        meter.record_diagnostic("dit_resident_after_bytes", int(model.loaded_size()),
                            source="Core ModelPatcher.loaded_size() after sampler (not DMA bytes)")
                        meter.record_diagnostic("dit_transfer_bytes", None, status="unsupported",
                            source="Core loaded_size snapshot", reason="Counters are residency snapshots, not DMA byte telemetry")
                        if routes:
                            meter.record_diagnostic("attention_dispatch", next(iter(routes)) if len(routes) == 1 else str(dict(routes)),
                                source="Successful H3 dispatcher calls; PyTorch kernel selection is not exposed here")
                        meter.record_diagnostic("dense_attention_calls", calls["dense"],
                            source="H3 dispatcher calls that completed comfy.ops.scaled_dot_product_attention")
                        if calls["dispatch"] and calls["dense"] == calls["dispatch"]:
                            meter.record_diagnostic("sparse_attention_calls", 0,
                                source="Every observed native H3 dispatcher call completed dense SDPA; unpatched fixture")
                        meter.record_diagnostic("fallback_calls", None, status="not_measured",
                            source="Core/PyTorch dispatcher trace", reason="Low-level kernel fallback not recorded by this trace")
                        assert forwards[0] == recipe["steps"] and calls["dispatch"] > 0
                        ram(meter)

                    class DecodeProxy:
                        def __init__(self, vae, phase, metric):
                            self.vae, self.phase, self.metric = vae, phase, metric

                        def __getattr__(self, name):
                            return getattr(self.vae, name)

                        def decode(self, tensor):
                            with meter.stage(self.phase):
                                output = self.vae.decode(tensor)
                                if output.device.type == "cpu":
                                    meter.record_diagnostic(self.metric, output.numel() * output.element_size(),
                                        source="Returned CPU tensor; excludes copies/workspace")
                                else:
                                    meter.record_diagnostic(self.metric, None, status="not_applicable",
                                        source="Actual VAE output tensor", reason=f"Result on {output.device}, not CPU")
                                ram(meter)
                                return output

                    frames, audio, *_ = public.MiniMaxH3AVDecodeT8.execute(
                        sampled, DecodeProxy(v, "video_vae", "video_host_buffer_bytes"),
                        DecodeProxy(a, "audio_vae", "audio_host_buffer_bytes")).result
                    with meter.stage("trim_and_delivery"):
                        assert frames.shape[:3] == (recipe["frames"], recipe["height"], recipe["width"])
                        saved = delivery.MiniMaxH3SafeAVSaveT8Advanced.execute(frames, audio, label, 18).result
                        file = Path(saved[1])
                        media = json.loads(saved[2])
                        meter.record_diagnostic("packaging_backend", str(media["encoder_policy"]),
                            source="Actual Safe AV Save receipt (includes its internal validation)")
                        meter.record_diagnostic("packaged_file_bytes", file.stat().st_size, source="Published file stat")
                        ram(meter)
                    with meter.stage("verify_output"):
                        with av.open(str(file)) as container:
                            decoded = [(f.width, f.height) for f in container.decode(video=0)]
                        with av.open(str(file)) as container:
                            assert sum(frame.samples for frame in container.decode(audio=0)) > 0
                        assert decoded == [(recipe["width"], recipe["height"])] * recipe["frames"]
                        assert digest(file) == media["output_sha256"]
                        meter.record_diagnostic("decoded_video_frames", len(decoded), source="Independent PyAV decode")
                        meter.record_diagnostic("verification_result", "native RGB + audio decoded; exact file SHA",
                            source="Independent PyAV + SHA-256 check")
                report = meter.finish()
                report.update(delivery=media, observed_dispatch_counts=dict(routes), policy=policy)
                write_new(request_path.parent / (label + ".json"), report)
                print(json.dumps({"phase": label, "wall_seconds": report["elapsed_seconds"], "output": str(file)}), flush=True)
                del setup, guider, noise, sampled, frames, audio, saved
            except BaseException as error:
                if not meter.closed:
                    meter.failed = True
                    report = meter.finish()
                    report["error"] = f"{type(error).__name__}: {error}"
                    write_new(request_path.parent / (label + "-failed.json"), report)
                raise
    finally:
        mm.unload_all_models()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path)
    p.add_argument("--run", action="store_true", help="Explicitly reserve this GPU for the private benchmark")
    p.add_argument("--core", type=Path, default=DEFAULT_CORE)
    p.add_argument("--output", type=Path)
    for name in MODELS:
        p.add_argument("--" + name.replace("_", "-"), help="Existing filename or absolute model path")
    args = p.parse_args()
    if args.worker:
        _worker(args.worker.resolve())
        return
    if not args.run or args.output is None:
        p.error("--run and a fresh --output directory are required")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    request = _request(args.core.resolve(), vars(args))
    write_new(root / "request.json", request)
    for policy in POLICIES:
        child_path = root / policy
        child_path.mkdir()
        request_path = child_path / "request.json"
        write_new(request_path, {**request, "policy": policy})
        with (child_path / "worker.log").open("x", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [sys.executable, "-X", "utf8", __file__, "--worker", str(request_path)],
                cwd=args.core, env={**os.environ, "OMP_NUM_THREADS": "2"}, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            write_new(child_path / "process.json", dict(pid=proc.pid, request=str(request_path), exclusive_worker=True))
            print(f"{policy} PID {proc.pid}", flush=True)
            try:
                code = proc.wait(timeout=1800)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=30)
            write_new(child_path / "exit.json", dict(pid=proc.pid, exit_code=code))
            if code:
                raise RuntimeError(f"Worker exited {code}: {child_path / 'worker.log'}")
    _validate_frozen(request, content=True)
    write_new(root / "complete.json", dict(request_sha256=digest(root / "request.json"),
        policies=list(POLICIES), case_count=6, files_reopened=True))


if __name__ == "__main__":
    main()
