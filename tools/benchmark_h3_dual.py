"""Exercise the existing T8 two-pass graphs without a server, UI, queue or workflow edit."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def endpoint_nodes(graph):
    """Read LOW/HIGH from sampler edges, not the order Comfy assigned ids."""
    sampler, = [v["inputs"] for v in graph.values()
                if v["class_type"] == "MiniMaxH3PikaTwoPassSamplerEXPT8"]
    keys = {}
    for phase in ("low", "high"):
        key, index = sampler["positive_"+phase]
        if (index != 0 or sampler["av_latent_"+phase] != [key, 1]
                or graph[key]["class_type"] != "MiniMaxH3AudioConditioningT8"):
            raise ValueError("Expected paired native conditioning outputs for "+phase)
        keys[phase] = key
    if keys["low"] == keys["high"]:
        raise ValueError("Ladder control requires separate LOW and HIGH grids")
    return keys


def endpoint_sources(graph):
    """Only the two upstream conditioning subgraphs determine encoder reuse."""
    result = {}
    def collect(key):
        if key in result:
            return
        node = graph[key]
        if node["class_type"] not in {"MiniMaxH3AudioConditioningT8", "CLIPLoader", "VAELoader", "LoadImage"}:
            raise ValueError("Unbound conditioning dependency; run without endpoint replay")
        result[key] = node
        for value in node["inputs"].values():
            if isinstance(value, list):
                collect(value[0])
    for key in endpoint_nodes(graph).values():
        inp = graph[key]["inputs"]
        if inp["task_type"] != "FL2VA" or inp["audio_mode"] != "native":
            raise ValueError("Only the native Pika endpoint control can replay both conditionings")
        collect(key)
    return result


def endpoint_state(graph, folder, identity, cache, *, restore):
    """Pack native zero-start FL2VA conditionings without sharing one grid's data with the other."""
    import torch
    from h3_audio_t8_pkg.core import empty_av_latent
    from h3_audio_t8_pkg.conditioning_replay import save_positive, load_positive
    file = Path(folder)/"endpoints.safetensors"
    data = load_positive(file, identity=identity) if restore else {}
    keys = endpoint_nodes(graph)
    if restore and set(data) != set(keys):
        raise ValueError("Incomplete endpoint cache")
    for phase, key in keys.items():
        inp = graph[key]["inputs"]
        latent, _ = empty_av_latent(inp["width"], inp["height"], inp["length"])
        if restore:
            cache[key] = (data[phase], latent)
        else:
            positive, original = cache[key][:2]
            if (set(original) != {"samples"} or len(original["samples"].unbind()) != 2 or any(
                    a.dtype != b.dtype or not torch.equal(a, b)
                    for a, b in zip(original["samples"].unbind(), latent["samples"].unbind()))):
                raise ValueError("Cannot infer the empty FL2VA latent; use fresh conditioning")
            data[phase] = positive
    if not restore:
        save_positive(file, data, identity=identity)


def configure(workflow, recipe, classes, first, last, prompt, frames):
    from qualify_selflift_interfaces_cpu import api_from_workflow
    for node in workflow["nodes"]:
        if node.get("widgets_values") is None:
            node["widgets_values"] = []
    graph = api_from_workflow(workflow, classes)
    ladder = recipe in ("pika24", "pika42")
    endpoints = endpoint_nodes(graph) if ladder else {}
    pika = recipe.startswith("pika")
    if not first or (pika and not last):
        raise ValueError("Choose a first image and, for Pika, a last image in the Core input folder")
    graph["13" if ladder else "16" if pika else "6"]["inputs"]["image"] = first
    if pika:
        graph["14" if ladder else "17"]["inputs"]["image"] = last
    for key, node in graph.items():
        inputs = node["inputs"]
        kind = node["class_type"]
        if kind == "MiniMaxH3AudioConditioningT8":
            inputs.update(prompt=prompt, length=frames)
            if type(inputs["width"]) is int:
                if ladder and key == endpoints["high"]:
                    inputs.update(width=1120, height=640)
                else:
                    inputs.update(width=896, height=512)
            if pika:
                inputs["task_type"] = "FL2VA"
        elif kind == "MiniMaxH3PikaTwoPassSamplerEXPT8":
            inputs.update(low_evaluations=2 if recipe == "pika24" else 4)
        elif kind == "MiniMaxH3LearnedLatentUpscaleT8Advanced":
            inputs.update(size_mode="target_dimensions", target_width=1120, target_height=640)
        elif kind == "MiniMaxH3OutputTrimT8":
            inputs.update(frame_count=frames, duration_seconds=frames/24.)
        elif kind == "MiniMaxH3SafeAVSaveT8Advanced":
            inputs["filename_prefix"] = recipe+"_"+key
    return graph


def sha(file):
    with Path(file).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def recipe_key(graph, folder_paths, core, torch_version):
    """Bind the complete configured graph, implementation and file contents before any resumed execution."""
    categories = {"UNETLoader":("diffusion_models","unet_name"), "CLIPLoader":("text_encoders","clip_name"),
                  "VAELoader":("vae","vae_name"), "MiniMaxH3LoRACompatibilityLoaderT8Advanced":("loras","lora_name"),
                  "MiniMaxH3LearnedLatentUpscaleT8Advanced":("latent_upscale_models","model_name")}
    sources = {}
    by_path = {}
    for key, node in graph.items():
        kind = node["class_type"]
        if kind in categories:
            category, field = categories[kind]
            path = folder_paths.get_full_path_or_raise(category, node["inputs"][field])
        elif kind == "LoadImage":
            path = folder_paths.get_annotated_filepath(node["inputs"]["image"])
        else:
            continue
        path = Path(path).resolve(strict=True)
        if path not in by_path:
            by_path[path] = sha(path)
        sources[key] = by_path[path]
    code = {p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/"h3_t8").rglob("*.py")}
    code["driver"] = sha(__file__)
    code["entry"] = sha(ROOT/"__init__.py")
    for file in ("comfy_extras/nodes_custom_sampler.py", "comfy/ldm/minimax/model.py", "nodes.py",
                 "comfy/samplers.py", "comfy/ops.py", "comfy/sd.py"):
        code["core/"+file] = sha(core/file)
    payload = dict(api=graph, files=sources, code=code, torch=str(torch_version))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--recipe", choices=("pika63","turbo44","pika24","pika42"), required=True)
    parser.add_argument("--first", required=True)
    parser.add_argument("--spark", action="store_true", help="Core Spark A/B for the six-evaluation Pika ladder")
    parser.add_argument("--last")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--frames", type=int, default=73)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--reserve-gib", type=float, default=10.5)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--save-low", action="store_true", help="Retain verified denoised LOW for later HIGH retry")
    resume.add_argument("--resume-low", type=Path, help="Prior dual run directory, not the last video")
    resume.add_argument("--save-endpoints", action="store_true", help="Retain LOW and HIGH Pika FL2VA inputs separately")
    resume.add_argument("--replay-endpoints", type=Path, help="Directory of a matching Pika 2+4 or 4+2 input capture")
    parser.add_argument("--low-sha", help="Digest printed at low_checkpoint in the first run")
    args = parser.parse_args()
    if bool(args.low_sha) != bool(args.resume_low):
        parser.error("Use --resume-low and --low-sha together")
    ladder = args.recipe in ("pika24","pika42")
    if ladder and (args.save_low or args.resume_low):
        parser.error("The six-evaluation ladder carries unfinished noise, not a denoised LOW boundary")
    if (args.save_endpoints or args.replay_endpoints) and not ladder:
        parser.error("Endpoint replay belongs only to the six-evaluation LCM controls")
    if args.spark and not ladder:
        parser.error("--spark belongs to the six-evaluation LCM diagnostic")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    core = args.core.resolve(strict=True)
    sys.path[:0] = [str(core), str(ROOT), str(ROOT / "tools")]
    if args.validate_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.argv = ['dual-worker'] + (['--cpu'] if args.validate_only else [
        '--lowvram','--reserve-vram', str(args.reserve_gib), '--disable-smart-memory',
        '--disable-pinned-memory','--disable-dynamic-vram','--disable-async-offload'])
    import torch
    torch.set_num_threads(4)
    if not args.validate_only:
        free,total = torch.cuda.mem_get_info(0)
        budget = total-int(args.reserve_gib*2**30)
        if not 0 < budget < free:
            raise RuntimeError("Insufficient free VRAM for the requested reserve")
        torch.cuda.set_per_process_memory_fraction(budget/total,0)
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes
    import execution
    import folder_paths
    import comfy.utils
    from comfy import model_management as mm
    folder_paths.set_output_directory(str(out))
    folder_paths.set_temp_directory(str(out/"tmp"))
    spec = importlib.util.spec_from_file_location("h3_audio_t8_pkg", ROOT / "__init__.py",
                                                   submodule_search_locations=[str(ROOT)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pkg
    spec.loader.exec_module(pkg)
    classes = nodes.NODE_CLASS_MAPPINGS

    async def setup():
        if not await nodes.load_custom_node(str(core/'comfy_extras/nodes_custom_sampler.py'),
                                            module_parent="comfy_extras"):
            raise RuntimeError("Core sampler registration failed")
        for cls in await pkg.comfy_entrypoint().get_node_list():
            classes[cls.define_schema().node_id] = cls
    asyncio.run(setup())
    relative = ("95-pika-dual/Pika_普通模型6加3_潜空间放大.json" if args.recipe == "pika63"
                else "98-nov12-reviewed/3D_4plus4_06MP_Control.json")
    if ladder:
        relative = "95-pika-dual/Pika_首尾帧_双采4加2.json"
    path = ROOT / 'examples/workflows' / relative
    graph = configure(json.loads(path.read_bytes()), args.recipe, classes, args.first,
                      args.last, args.prompt, args.frames)
    (out/"graph.json").write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf8")
    check = asyncio.run(execution.validate_prompt("t21-dual", graph, None))
    (out/"validation.json").write_text(json.dumps(check, ensure_ascii=False, indent=2), encoding="utf8")
    if not check[0] or check[3]:
        raise RuntimeError("Graph did not validate, see validation.json")
    import inspect
    def resolve_call(cls):
        if callable(getattr(cls, "execute", None)):
            return cls.execute
        return getattr(cls(), cls.FUNCTION)
    for item in graph.values():
        fn = resolve_call(classes[item["class_type"]])
        inspect.signature(fn).bind(**item["inputs"])
    if args.validate_only:
        if torch.cuda.is_initialized():
            raise RuntimeError("Unexpected CUDA initialization")
        print("CPU validation only", relative, len(graph))
        return

    from h3_audio_t8_pkg.acceleration_evidence import CallEvidence
    from h3_audio_t8_pkg.acceleration_probe import capture_steps, audio_observation
    from h3_audio_t8_pkg.core import nested_av_parts
    from safetensors.torch import save_file
    from contextlib import ExitStack

    from h3_audio_t8_pkg.acceleration_recovery import load_low_for_upscale, save_low_for_upscale

    records = []
    cache = {}
    def event(*values):
        with (out/"events.log").open("a",encoding="utf8") as f:
            print(round(time.monotonic(),3), *values, file=f)

    def progress(step, total, *_a, **kw):
        if total and total < 500:
            event("progress",step,total)
    comfy.utils.set_progress_bar_global_hook(progress)

    identity = None
    if args.save_low or args.resume_low:
        sockets = [v for node in graph.values() for v in node["inputs"].values()
                   if isinstance(v, list) and v[0] == "12"]
        if not sockets or any(s != ["12",1] for s in sockets):
            raise ValueError("The graph does not exclusively consume the LOW denoised output")
        event("fingerprint",args.recipe)
        identity = recipe_key(graph,folder_paths,core,torch.__version__)
    endpoint_key = None
    if args.save_endpoints or args.replay_endpoints:
        event("fingerprint_endpoints", args.recipe)
        endpoint_key = recipe_key(endpoint_sources(graph), folder_paths, core, torch.__version__)
    if args.resume_low:
        restored = load_low_for_upscale(args.resume_low,args.low_sha,identity)
        cache["12"] = (None,restored)
        event("low_restored",args.low_sha)

    def visit(key):
        if key in cache:
            return cache[key]
        node = graph[key]
        name = node["class_type"]
        cls = classes[name]
        kwargs = {}
        for k, arg in node["inputs"].items():
            if isinstance(arg, list):
                kwargs[k] = visit(arg[0])[arg[1]]
            else:
                kwargs[k] = arg
        info = {"id":key,"node":name}
        event("begin",key,name)
        fn = resolve_call(cls)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with ExitStack() as stack:
            if name == "SamplerCustomAdvanced":
                stage = out/("LOW" if key == "12" else "HIGH")
                stage.mkdir()
                info["sigmas"] = kwargs["sigmas"].tolist()
                info["seed"] = kwargs["noise"].seed
                info["snapshots"] = []
                guider = kwargs["guider"]
                stack.enter_context(capture_steps(guider,stage,{0},info["snapshots"]))
                network = guider.model_patcher.get_model_object("diffusion_model")
                trace = CallEvidence()
                trace.watch(network._forward,"evaluations",event="return")
                stack.enter_context(trace.capture())
            if name == "MiniMaxH3PikaTwoPassSamplerEXPT8":
                import benchmark_h3_native
                details = {}
                for phase in ("low", "high"):
                    video, audio = nested_av_parts(kwargs["av_latent_" + phase])
                    frames = kwargs["positive_" + phase][0][1].get("minimax_keyframes", [])
                    grids = [list(v["latent"].shape[-2:]) for v in frames]
                    if any(shape != list(video.shape[-2:]) for shape in grids):
                        raise ValueError(f"{phase} keyframe grid does not match its target")
                    details[phase] = dict(keyframes=grids, video=list(video.shape), audio=list(audio.shape))
                info.update(layout=details, requested_spark=args.spark)
                if args.spark:
                    from comfy_extras.nodes_sparse_attention import BlockSparseAttention
                    for key_model in ("model", "model_high"):
                        if key_model in kwargs:
                            kwargs[key_model] = BlockSparseAttention.execute(
                                kwargs[key_model], dict(selection="spark-attn", keep_percent=20.),
                                0., 1., min_tokens=1024).result[0]
                trace = benchmark_h3_native.trace_model(kwargs["model"], CallEvidence())
                stack.enter_context(trace.capture())
            value = fn(**kwargs)
            outputs = value.result if hasattr(value,"result") else value
        torch.cuda.synchronize()
        info.update(seconds=time.perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated())
        if name == "SamplerCustomAdvanced":
            info["actual_evaluations"] = trace.counts["evaluations"]
            for suffix,latent in zip(("output","denoised"),outputs):
                video,audio = nested_av_parts(latent)
                if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
                    raise ValueError("Nonfinite sampler result")
                save_file(dict(video=video.cpu().contiguous().clone(), audio=audio.cpu().contiguous().clone()),
                          str(stage/(suffix+".safetensors")))
            if key == "12" and args.save_low:
                info["low_descriptor_sha256"] = save_low_for_upscale(outputs[1], out, identity)
                event("low_checkpoint",info["low_descriptor_sha256"])
        elif name == "MiniMaxH3PikaTwoPassSamplerEXPT8":
            report = json.loads(outputs[2])
            info.update(lcm=report, python_returns=dict(trace.counts),
                        sparse_calls=trace.counts["attention.sparse_h3"])
            for label,latent in zip(("final","low_clean_prediction"),outputs):
                v,a = nested_av_parts(latent)
                save_file(dict(video=v.cpu().contiguous().clone(), audio=a.cpu().contiguous().clone()),
                          str(out/(label+".safetensors")))
        elif name == "MiniMaxH3LearnedLatentUpscaleT8Advanced":
            info.update(upscaler=kwargs["model_name"], actual_grid=list(outputs[1:3]))
        elif name == "MiniMaxH3SafeAVSaveT8Advanced":
            info["output"] = str(outputs[1])
            info["digest"] = sha(outputs[1])
            info["audio"] = audio_observation(kwargs["audio"]["waveform"],kwargs["audio"]["sample_rate"])
        records.append(info)
        event("end",key,name,round(info["seconds"],3))
        cache[key] = outputs
        return outputs

    try:
        with torch.inference_mode():
            if args.save_endpoints:
                for endpoint in endpoint_nodes(graph).values():
                    visit(endpoint)
                endpoint_state(graph, out, endpoint_key, cache, restore=False)
                event("endpoints_saved", endpoint_key)
            elif args.replay_endpoints:
                endpoint_state(graph, args.replay_endpoints, endpoint_key, cache, restore=True)
                event("endpoints_restored", endpoint_key)
            visit("12" if ladder else "32" if args.recipe == "pika63" else "21")
        report = dict(recipe=args.recipe, original_sha256=sha(path), actual_graph_sha256=sha(out/"graph.json"),
                      human_accepted=False, records=records, recipe_sha256=identity,
                      restored_low=args.low_sha, low_sampler_calls=sum(row["id"] == "12" for row in records))
        steps = [x["actual_evaluations"] for x in records if x["node"] == "SamplerCustomAdvanced"]
        expected = [6,3] if args.recipe == "pika63" else [4,4]
        if ladder:
            report.update(endpoint_sha256=endpoint_key, replayed_endpoints=bool(args.replay_endpoints))
            row = next(x for x in records if "lcm" in x)
            if row["layout"]["low"]["video"][-2:] != [32,56] or row["layout"]["high"]["video"][-2:] != [40,70]:
                raise ValueError("Unexpected 896x512 to 1120x640 latent transition")
            lcm = row["lcm"]
            steps = [lcm["completed_apply_model_calls"][phase] for phase in ("low","high")]
            expected = [2,4] if args.recipe == "pika24" else [4,2]
            report["low_sampler_calls"] = steps[0]
            if lcm["fresh_noise_draws"] != 5 or row["python_returns"].get("dit") != 6:
                raise ValueError("Invalid six-evaluation LCM draw or forward counts")
        if steps != (expected[1:] if args.resume_low else expected):
            raise ValueError("Unexpected actual forward counts: "+str(steps))
        (out/"dual.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
        print("DELIVERED",args.recipe,steps)
    finally:
        cache.clear()
        mm.unload_all_models()
        mm.soft_empty_cache()


if __name__ == "__main__":
    main()
