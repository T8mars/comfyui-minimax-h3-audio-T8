"""Exclusive-process Ref2VA A/V benchmark. No server, queue, model download or global install."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core', required=True, type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--speed-policy', choices=('full', 'fixed', 'dense', 'online'))
    parser.add_argument('--reference-video', type=Path)
    parser.add_argument('--switch-threshold', type=float, default=.7)
    parser.add_argument('--save-recovery', action='store_true')
    parser.add_argument('--retry-delivery', type=Path)
    parser.add_argument('--descriptor-sha')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--width', type=int, default=896)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--frames', type=int, default=73)
    parser.add_argument('--seed', type=int, default=2608270801)
    parser.add_argument('--heads', type=int, default=1)
    parser.add_argument('--reuse-producer-cast', action='store_true', help='Retain a LoRA-patched QKV weight only for one sparse producer')
    parser.add_argument('--memory-forward', action='store_true', help='Run the T8 block even at one head group')
    parser.add_argument('--residency-cap-mib', type=int, default=0)
    parser.add_argument('--rows', type=int, default=0)
    parser.add_argument('--ffn', type=int, default=1)
    parser.add_argument('--one-cast', action='store_true', help='Avoid a rejected activation cast for plain dynamic INT8 FC2 LoRA')
    parser.add_argument('--reserve-gib', type=float, required=True)
    parser.add_argument('--prompt')
    parser.add_argument('--save-conditioning', action='store_true')
    parser.add_argument('--replay-conditioning', type=Path)
    parser.add_argument('--series', help='Comma-separated arms; includes a separate warm-up per arm')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--forecast', action='store_true')
    parser.add_argument('--snapshots', action='store_true')
    parser.add_argument('--trace', action='store_true', help='Observe selected Python calls on CPython 3.12+')
    parser.add_argument('--attention', choices=('core-default', 'core-spark', 'core-sol', 'core-sla', 'h11'), default='core-default')
    parser.add_argument('--h11-runtime')
    parser.add_argument('--stock-steps', type=int, default=0)
    parser.add_argument('--reference-refresh', type=int, default=0)
    opt = parser.parse_args()
    if opt.series and (opt.heads != 1 or opt.ffn != 1 or opt.rows or opt.memory_forward or opt.one_cast
                       or opt.reuse_producer_cast or opt.attention != 'core-default'
                       or opt.reference_refresh or opt.forecast):
        parser.error("Choose named --series arms or individual route controls, not both")
    if opt.save_conditioning and opt.replay_conditioning:
        parser.error("Choose fresh conditioning or explicit replay, not both")
    return opt


def trace_model(model, trace):
    import inspect
    import comfy.ops
    import comfy.ldm.modules.attention as backend
    from comfy.weight_adapter import lora
    from comfy_extras import nodes_sparse_attention as sparse

    diffusion = model.get_model_object("diffusion_model")
    trace.watch(diffusion._forward, "dit", event="return")
    for i, block in enumerate(diffusion.blocks):
        proj = block.attn.qkv_proj
        trace.watch(proj.forward, f"qkv.{i}", owner=proj, event="return")
        fc1 = block.mlp.fc1
        trace.watch(fc1.forward, f"ffn.fc1.{i}", owner=fc1, event="return")
    for key in ("pytorch", "basic", "split", "sage", "xformers", "comfy_kitchen_int8", "flash"):
        fn = getattr(backend, "attention_" + key, None)
        if fn:
            trace.watch(inspect.unwrap(fn), "attention." + key, event="return")
    trace.watch(getattr(sparse, "h3_eligible", None), "routing.eligible", event="return", explain=True)
    trace.watch(getattr(getattr(sparse, "SparseAttnPatch", None), "dense_reason", None),
                "routing.dense_reason", event="return", explain=True)
    trace.watch(getattr(getattr(sparse, "ck", None), "sol_attn_is_available", None),
                "routing.compiled_kernel", event="return", explain=True)
    trace.watch(getattr(sparse, "h3_sparse_attention", None), "attention.sparse_h3", event="return")
    trace.watch(getattr(comfy.ops, "_try_quantized_linear_input_act", None), "quantized_input", event="return")
    trace.watch(getattr(comfy.ops, "_swiglu_eager", None), "swiglu_eager", event="return")
    trace.watch(lora.LoRAAdapter.h, "lora.bypass", event="return")
    trace.watch(lora.LoRAAdapter.calculate_weight, "lora.weights", event="return")
    return trace


def bench(opt):
    import psutil
    import torch
    from safetensors.torch import save_file

    script_hash = digest(Path(__file__))
    out = opt.output.resolve()
    out.mkdir(exist_ok=False, parents=True)
    core = opt.core.resolve(strict=True)
    if not opt.retry_delivery and not opt.reference:
        raise ValueError('Select the reference image or an explicit delivery restart')
    if opt.speed_policy and (not opt.stock_steps or opt.series or opt.replay_conditioning or opt.forecast
                             or opt.reference_refresh or opt.snapshots or opt.save_conditioning or opt.attention == "h11"):
        raise ValueError('SPEED benchmark: use --stock-steps and fresh conditioning; isolate cache/trace snapshots')
    if opt.reference_video and (not opt.speed_policy or not opt.prompt):
        raise ValueError('Supply a SPEED policy and a prompt referring to the additional video')
    if opt.reuse_producer_cast and (opt.series or opt.speed_policy or opt.attention not in ("core-spark","core-sol")):
        raise ValueError("Use a single Core Spark or Sol experiment, or a named sparse reuse arm")
    ref = opt.reference.resolve(strict=True) if opt.reference else None
    sys.path[:0] = [str(core), str(ROOT)]
    sys.argv = ['h3-native-bench', '--lowvram', '--reserve-vram', str(opt.reserve_gib),
                '--disable-smart-memory', '--disable-pinned-memory', '--disable-async-offload',
                '--disable-dynamic-vram']
    torch.set_num_threads(4)
    free, total = torch.cuda.mem_get_info(0)
    budget = total - int(opt.reserve_gib * 2**30)
    if not 0 < budget < free:
        raise RuntimeError(f"Choose a larger reserve. Selected {budget} bytes, available {free}.")
    torch.cuda.set_per_process_memory_fraction(budget/total, 0)
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.cli_args
    import nodes
    import comfy.utils
    import folder_paths
    import comfy.model_management as mm
    from comfy_extras.nodes_custom_sampler import BasicGuider, RandomNoise, SamplerCustomAdvanced

    spec = importlib.util.spec_from_file_location("h3_audio_t8_pkg", ROOT / "__init__.py",
                                                 submodule_search_locations=[str(ROOT)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pkg
    spec.loader.exec_module(pkg)
    from h3_audio_t8_pkg.core import nested_av_parts, empty_av_latent
    from h3_audio_t8_pkg.conditioning_replay import save_positive, load_positive
    from h3_audio_t8_pkg.acceleration_evidence import CallEvidence
    from h3_audio_t8_pkg.acceleration_probe import (audio_observation, capture_steps, delivery_snapshot, timed_method)
    from h3_audio_t8_pkg.acceleration_measurement import SynchronizedCudaMeasurement
    from h3_audio_t8_pkg.int8_row_chunk import Int8RowPlan
    from h3_audio_t8_pkg.int8_row_chunk_advanced import configure_int8_row_chunks, audit_int8_row_chunks
    from h3_audio_t8_pkg.h3_memory_advanced import configure_low_vram_attention, configure_chunk_feed_forward

    classes = {n.define_schema().node_id: n for n in asyncio.run(pkg.comfy_entrypoint().get_node_list())}
    folder_paths.set_output_directory(str(out))
    folder_paths.set_temp_directory(str(out / 'temp'))
    graph = ROOT / 'examples/workflows/90-h21-reviewed/03-memory/Core_pdd_native8.json'
    graph_nodes = {n['id']: n for n in json.loads(graph.read_bytes())['nodes']}
    def args(i):
        return graph_nodes[i]['widgets_values']

    def execute(i, *a, **kw):
        return classes[graph_nodes[i]['type']].execute(*a, **kw).result

    def stamp(i, category):
        path = folder_paths.get_full_path_or_raise(category, args(i)[0])
        print("fingerprint", path, flush=True)
        return digest(path)

    vv_digest, av_digest = stamp(1, 'vae'), stamp(2, 'vae')
    if opt.retry_delivery:
        from h3_audio_t8_pkg.acceleration_recovery import restore_delivery
        with torch.inference_mode():
            samples, record = restore_delivery(opt.retry_delivery, opt.descriptor_sha,
                                               video_sha=vv_digest, audio_sha=av_digest)
            vv, av = [nodes.VAELoader().load_vae(*args(i))[0] for i in (1, 2)]
            images, sound = execute(10, samples, vv, av)[:2]
            _, path, report = execute(11, images, sound, 'recovered', 18, False)
            record.update(output=str(path), delivery=json.loads(report), quality_accepted=False)
            (out/'recovery.json').write_text(json.dumps(record, indent=2), encoding='utf8')
            print('REDELIVERED', path, 'sampler_calls', record["sampler_calls"])
        return

    cond = args(13)
    if opt.prompt:
        cond[0] = opt.prompt
    cond[1:4] = [opt.width, opt.height, opt.frames]
    if cond[5] != "native":
        raise ValueError("Reference benchmark requires a native audio latent")
    manifest = dict(graph=digest(graph), ref=digest(ref), conditioning=cond,
                    clip=stamp(3, 'text_encoders'), clip_settings=args(3),
                    lora=None if opt.stock_steps else stamp(6, 'loras'),
                    pdd=None if opt.stock_steps else args(6), stock_steps=opt.stock_steps)
    rev = subprocess.check_output(['git', '-C', str(core), 'rev-parse', 'HEAD'], text=True).strip()
    if opt.speed_policy:
        manifest["speed_recipe"] = dict(sampler="SPEED native flow", source_video=(
            digest(opt.reference_video) if opt.reference_video else None))
    cond_id = fingerprint(dict(clip=manifest["clip"], clip_settings=args(3), source=manifest["ref"],
                               args=cond, vae=[vv_digest, av_digest], core=rev, torch=torch.__version__,
                               source_code=[digest(p) for p in (
                                   ROOT / 'h3_t8/conditioning.py', ROOT / 'h3_t8/core.py',
                                   core / 'nodes.py', core / 'comfy/sd.py')]))
    if opt.speed_policy:
        cond_id = fingerprint([cond_id, manifest["speed_recipe"]])
    workload = dict(model_sha256=stamp(4, 'diffusion_models'), conditioning_sha256=cond_id,
                    video_vae_sha256=vv_digest, audio_vae_sha256=av_digest,
                    width=opt.width, height=opt.height, frames=opt.frames, fps_num=24, fps_den=1,
                    seed=opt.seed, nfe=opt.stock_steps or 8, cfg=1.0, recipe_sha256=fingerprint(manifest), core_revision=rev)
    gpu = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                      '--format=csv,noheader'], text=True).splitlines()[0].strip()
    runtime = dict(gpu_uuid=str(gpu.uuid), gpu_name=gpu.name, torch_version=str(torch.__version__),
                   cuda_version=torch.version.cuda, driver_version=driver, attention_backend='core-default',
                   reserve_gib=opt.reserve_gib, residency_cap_mib=opt.residency_cap_mib, monitored=opt.trace, snapshots=opt.snapshots,
                   driver_script=script_hash, save_recovery=opt.save_recovery,
                   input_path="replayed" if opt.replay_conditioning else "online")
    def one(opt, out, cache_state, arm):
        if torch.cuda.mem_get_info(0)[0] < budget - torch.cuda.memory_reserved(0):
            raise RuntimeError('External GPU memory pressure; preserve the other applications')
        folder_paths.set_output_directory(str(out))
        folder_paths.set_temp_directory(str(out / 'temp'))
        run = SynchronizedCudaMeasurement(workload, cache_state=cache_state, runtime_identity=runtime, exclusive_process=True)
        run.attach_diagnostics(dict(attention_backend=opt.attention, residency_policy='isolated-lowvram'))
        process = psutil.Process()
        extra = {"arm": arm, "forecast":opt.forecast, "input": manifest, "rows": opt.rows, "heads": opt.heads, "ffn": opt.ffn, "memory_forward": opt.memory_forward, "one_cast":opt.one_cast,
                 "reuse_producer_cast":opt.reuse_producer_cast}

        def snapshot():
            return delivery_snapshot(out, width=opt.width, height=opt.height, frames=opt.frames)

        spans = []
        extra.update(preflight=snapshot(), snapshots=[], subspans=spans)
        extra.update(requested_attention=opt.attention, reference_refresh=opt.reference_refresh)
        def log(*xs):
            with (out/'events.log').open('a', encoding='utf8') as f:
                print(round(time.monotonic(), 3), *xs, file=f)
        def progress(value, total, preview=None, *a, **kw):
            if total and total < 500:
                log('progress', value, total)

        comfy.utils.set_progress_bar_global_hook(progress)

        @contextmanager
        def phase(name):
            log('start', name)
            with run.stage(name):
                yield
                mem = process.memory_info()
                run.record_diagnostic('process_rss_bytes', mem.rss, source='psutil.memory_info')
                run.observe_resources(dict(rss_bytes=mem.rss, private_bytes=getattr(mem, 'private', mem.vms),
                                           system_available_bytes=psutil.virtual_memory().available))
            log('done', name, run.stages[-1]['seconds'])

        def release():
            mm.unload_all_models()
            gc.collect()
            mm.soft_empty_cache()

        def speed_compute(vv, av):
            from contextlib import nullcontext
            from h3_audio_t8_pkg.speed_advanced import build_speed_plan, build_speed_source, execute_speed_sampling
            with phase('load_qwen'):
                image = nodes.LoadImage().load_image(str(ref))[0]
                clip = nodes.CLIPLoader().load_clip(*args(3))[0]
                videos = None
                if opt.reference_video:
                    import av as pyav
                    with pyav.open(str(opt.reference_video)) as stream:
                        import itertools
                        data = [torch.from_numpy(f.to_ndarray(format="rgb24")) for f in
                                itertools.islice(stream.decode(video=0), opt.frames)]
                    videos = {"ref_video_0":torch.stack(data).float().div_(255)}
                    del data
            with phase("model_and_plan"):
                model = nodes.UNETLoader().load_unet(*args(4))[0]
                if opt.attention in ("core-spark", "core-sol", "core-sla"):
                    from comfy_extras.nodes_sparse_attention import BlockSparseAttention
                    selector = {'core-spark':'spark-attn','core-sol':'sol-attn','core-sla':'sla'}[opt.attention]
                    model = BlockSparseAttention.execute(model, dict(selection=selector, keep_percent=20., tau=1.3),
                                                         0., 1., min_tokens=1024).result[0]
                if opt.rows or opt.ffn != 1 or opt.heads != 1 or opt.memory_forward or opt.one_cast or opt.residency_cap_mib:
                    raise ValueError("Do not mix memory sweeps into the grid-only experiment")
                keys = ("task_type","audio_mode","audio_denoise_strength","add_source_as_reference",
                        "prompt_primary_audio_ordinal","strict_prompt_tags","ref_image_size","reference_video_policy")
                source,_ = build_speed_source(clip=clip, video_vae=vv, audio_vae=av, prompt=cond[0], length=opt.frames,
                                              ref_images={"ref_image_0":image}, ref_videos=videos, **dict(zip(keys, cond[4:12])))
                plan,_ = build_speed_plan(width=opt.width, height=opt.height, steps=opt.stock_steps,
                    scales="1" if opt.speed_policy=="full" else "0.5,1", transition_mode="manual_sigmas",
                    manual_transition_sigmas=".95", delta=.01, shift_video=12., transform="dct",
                    profile_policy="require_validated_profile", fallback_policy="error")
            with phase("conditioning_and_speed"):
                trace = trace_model(model, CallEvidence()) if opt.trace else None
                with (timed_method(vv, 'encode', spans, 'reference_vae', torch.cuda.synchronize),
                      timed_method(clip, 'encode_from_tokens_scheduled', spans, 'qwen_encoding', torch.cuda.synchronize),
                      trace.capture() if trace else nullcontext()):
                    result, _, _, _, report = execute_speed_sampling(model, plan, source, shift_audio=3.,
                        seed=opt.seed, execution_scope="multimodal_research_exp", dct_chunk_size=64,
                        reduce_dense_references=opt.speed_policy=="dense",
                        adaptive_threshold=opt.switch_threshold if opt.speed_policy=="online" else None,
                        measure_stages=True)
                extra.update(speed_policy=opt.speed_policy, speed=json.loads(report))
                if trace:
                    extra["python_returns"] = dict(trace.counts)
            return vv, av, result

        def compute():
            with phase('load_vaes'):
                vv, av = [nodes.VAELoader().load_vae(*args(i))[0] for i in (1, 2)]
            if opt.speed_policy:
                return speed_compute(vv, av)
            if opt.replay_conditioning:
                with phase('replay_conditioning'):
                    positive = load_positive(opt.replay_conditioning, identity=cond_id)
                    latent, _ = empty_av_latent(*cond[1:4])
                    run.record_diagnostic("conditioning_cache_hit", True, source="bound positive tensors")
            else:
                with phase('load_qwen'):
                    image = nodes.LoadImage().load_image(str(ref))[0]
                    clip = nodes.CLIPLoader().load_clip(*args(3))[0]
                with phase('conditioning'):
                    with (timed_method(vv, 'encode', spans, 'reference_vae', torch.cuda.synchronize),
                          timed_method(clip, 'encode_from_tokens_scheduled', spans, 'qwen_encoding', torch.cuda.synchronize)):
                        positive, latent = execute(13, clip, vv, av, *cond[:12], ref_images={'ref_image_0': image},
                                                   allow_above_reference_area=cond[12])[:2]
                    run.record_diagnostic("conditioning_cache_hit", False, source="fresh conditioning")
                    del clip
                    release()
                    if opt.save_conditioning:
                        save_positive(out/'positive.safetensors', positive, identity=cond_id)
            with phase('model_and_lora'):
                model = nodes.UNETLoader().load_unet(*args(4))[0]
                if opt.stock_steps:
                    model, sampler, sigmas = classes["MiniMaxH3DualClockSamplerT8"].execute(
                        model, latent, opt.stock_steps, 12., 3., "dual_clock_euler", "native_flow").result
                    setup = "stock_euler"
                else:
                    model, sampler, sigmas, setup = execute(6, model, latent, *args(6))
                extra.update(sigma=sigmas.tolist(), setup=setup)
                h11 = None
                if opt.attention.startswith('core-') and opt.attention != 'core-default':
                    from comfy_extras.nodes_sparse_attention import BlockSparseAttention
                    selection = dict(selection={'core-spark':'spark-attn','core-sol':'sol-attn','core-sla':'sla'}[opt.attention],
                                     keep_percent=20., tau=1.3)
                    model = BlockSparseAttention.execute(model, selection, 0., 1., min_tokens=1024).result[0]
                elif opt.attention == 'h11':
                    from h3_audio_t8_pkg.spark_runtime import apply_spark
                    model, h11 = apply_spark(model, sigmas, opt.h11_runtime)
                if opt.reference_refresh:
                    from h3_audio_t8_pkg.reference_step_cache_advanced import configure_reference_step_cache
                    model, positive, _ = configure_reference_step_cache(
                        model, positive, mode="approximate", refresh_every=opt.reference_refresh)
                if opt.memory_forward or opt.heads != 1:
                    model = configure_low_vram_attention(model, opt.heads)[0]
                if opt.ffn != 1:
                    model = configure_chunk_feed_forward(model, opt.ffn, 256)[0]
                if opt.rows:
                    model = configure_int8_row_chunks(model, Int8RowPlan(opt.rows))[0]
            with phase('sampling'):
                from contextlib import nullcontext
                from h3_audio_t8_pkg.acceleration_forecast import forecast
                other = [k for k, selected in (("reference_refresh", opt.reference_refresh),
                         ("memory", opt.rows or opt.ffn != 1 or opt.heads != 1 or opt.memory_forward or opt.one_cast),
                         ("attention", opt.attention != 'core-default')) if selected]
                guard = forecast(model, positive, sigmas, sampler="dual_clock_euler" if opt.stock_steps else "pdd",
                                 conflicts=other) if opt.forecast else nullcontext((model, None))
                with guard as (selected, session):
                    guider = BasicGuider.execute(selected, positive).result[0]
                    noise = RandomNoise.execute(opt.seed).result[0]
                    trace = trace_model(selected, CallEvidence()) if opt.trace else None
                    record = capture_steps(guider, out, {0, (len(sigmas)-1)//2}, extra["snapshots"])
                    from h3_audio_t8_pkg.acceleration_residency import observe_placement
                    from h3_audio_t8_pkg.acceleration_one_cast import one_cast_session
                    from h3_audio_t8_pkg.acceleration_producer import sparse_producer_session
                    with (observe_placement(selected, opt.residency_cap_mib) as placement,
                          sparse_producer_session(selected) if opt.reuse_producer_cast else nullcontext() as producer,
                          one_cast_session(selected) if opt.one_cast else nullcontext() as direct,
                          trace.capture() if trace else nullcontext(), record if opt.snapshots else nullcontext()):
                        result = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent).result[0]
                extra["residency"] = placement
                if producer is not None:
                    extra["producer_session"] = dict(producer)
                if direct is not None:
                    extra["one_cast_session"] = direct
                if session:
                    extra["gate_session"] = session.report()
                if trace:
                    extra["python_returns"] = dict(trace.counts)
                    calls = trace.counts
                    if calls["dit"]:
                        run.record_diagnostic("actual_forwards", calls["dit"], source="completed Core _forward")
                    backends = sorted(k for k in calls if k.startswith("attention."))
                    if backends:
                        run.record_diagnostic("attention_dispatch", ",".join(backends), source="Python entry returns")
                    if calls.get("routing.eligible:ineligible"):
                        reasons = {k:v for k,v in calls.items() if k.startswith("routing.dense_reason:")}
                        if calls.get("routing.compiled_kernel:ineligible"):
                            reasons["no_compiled_kernel"] = calls["routing.compiled_kernel:ineligible"]
                        run.record_diagnostic("fallback_calls", calls["routing.eligible:ineligible"], source="Core H3 eligibility")
                        run.record_diagnostic("fallback_reason", json.dumps(reasons) if reasons else "layout, dtype or unclassified reason",
                                              source="Core eligibility / dense_reason")
                    if calls["attention.sparse_h3"]:
                        run.record_diagnostic("sparse_attention_calls", calls["attention.sparse_h3"],
                                              source="Core H3 sparse producer returns")
                if h11:
                    extra["h11"] = h11.report()
                if opt.reference_refresh:
                    from h3_audio_t8_pkg.reference_step_cache_advanced import audit_reference_step_cache
                    extra["reference"] = audit_reference_step_cache(model)
                extra["int8"] = audit_int8_row_chunks(model)
            return vv, av, result

        try:
            with torch.inference_mode():
                vv, av, samples = compute()
                with phase('persist_latent'):
                    v, a = nested_av_parts(samples)
                    if not all(torch.isfinite(z).all() for z in (v, a)):
                        raise ValueError("Non-finite output")
                    save_file({'video':v.cpu().contiguous().clone(),'audio':a.cpu().contiguous().clone()},
                              str(out / 'final.safetensors'))
                    if opt.save_recovery:
                        from h3_audio_t8_pkg.acceleration_recovery import stage_delivery
                        key = stage_delivery(samples, out, video_sha=vv_digest, audio_sha=av_digest,
                                             recipe_sha=workload["recipe_sha256"])
                        extra["descriptor_sha256"] = key
                        log("delivery_checkpoint", key)
                    release()
                extra['before_decode'] = snapshot()
                with phase('av_decode'):
                    with (timed_method(vv, 'decode', spans, 'video_vae', torch.cuda.synchronize),
                          timed_method(av, 'decode', spans, 'audio_vae', torch.cuda.synchronize)):
                        images, sound = execute(10, samples, vv, av)[:2]
                    if images.device.type == "cpu":
                        run.record_diagnostic("video_host_buffer_bytes", images.nbytes, source="CPU IMAGE tensor")
                    if sound["waveform"].device.type == "cpu":
                        run.record_diagnostic("audio_host_buffer_bytes", sound["waveform"].nbytes, source="CPU AUDIO tensor")
                    extra['audio_signal'] = audio_observation(sound['waveform'], sound['sample_rate'])
                    extra['after_decode'] = snapshot()
                with phase('trim_and_delivery'):
                    _, path, _ = execute(11, images, sound, 'h3', 18, False)
                    extra['path'] = str(path)
                    extra['decoded_frames'] = len(images)
                    run.record_diagnostic("packaged_file_bytes", Path(path).stat().st_size, source="stat")
            report = run.finish()
            from h3_audio_t8_pkg.acceleration_campaign import observed_routes
            extra["observed_routes"] = observed_routes(extra)
            report['experiment'] = extra
            (out / 'receipt.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                               encoding='utf8')
            print("DELIVERED", path, report['elapsed_seconds'], flush=True)
        finally:
            release()

    if not opt.series:
        return one(opt, out, 'cold', 'standalone')
    from h3_audio_t8_pkg.acceleration_campaign import make_schedule
    schedule = make_schedule(opt.series, opt.repeats)
    with (out / "campaign.json").open("x", encoding="utf8") as f:
        json.dump(dict(series=opt.series, repeats=opt.repeats), f)
    for index, (arm, state, changed) in enumerate(schedule):
        if (out / 'STOP').exists():
            print('Stopped at run boundary by request')
            break
        current = argparse.Namespace(**{**vars(opt), **changed})
        folder = out / f"{index:02d}-{state}-{arm}"
        folder.mkdir(exist_ok=False)
        with (out / 'series.log').open('a', encoding='utf8') as f:
            print(time.time(), folder.name, file=f)
        one(current, folder, state, arm)
        gc.collect()
        mm.soft_empty_cache()


if __name__ == '__main__':
    bench(options())
