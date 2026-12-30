"""T8 keeps native MODEL and external jobs separate. No engine needed for these tests."""
import asyncio
import base64
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import torch

import h3_audio_t8_pkg as package
from h3_audio_t8_pkg.h3_t8 import tela_local as local
from h3_audio_t8_pkg.h3_t8 import nodes_tela as nodes
from h3_audio_t8_pkg.h3_t8.tela_plan import build, Options, Lora, PIKA_KNOTS, Media


def plan(**kwargs):
    return build(**dict({"prompt": "你好", "model": "custom.safetensors", "width": 896, "height": 512,
                         "frames": 73, "seed": 88}, **kwargs))


def test_append_to_real_node_list():
    new = asyncio.run(package.comfy_entrypoint().get_node_list())
    before = asyncio.run(package._AudioSpansExtension().get_node_list())
    from h3_audio_t8_pkg.h3_t8.nodes_everworld import NODES as omni
    tela = asyncio.run(package._TelaExtension().get_node_list())
    assert tela == [*before, *nodes.NODES]
    from h3_audio_t8_pkg.h3_t8.nodes_sage_long_guard import NODES as guard
    everworld = asyncio.run(package._EverWorldExtension().get_node_list())
    assert everworld == [*tela, *omni]
    assert new == [*everworld, *guard]
    assert len({cls.define_schema().node_id for cls in new}) == len(new)
    for cls in nodes.NODES:
        cls.INPUT_TYPES()


def test_native_bypass(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("unselected provider executed")
    monkeypatch.setattr(nodes, "TelaClient", reject)
    monkeypatch.setattr(nodes, "build", reject)
    monkeypatch.setattr(local, "render", reject)
    obj = object()
    x, report = nodes.MiniMaxH3TelaVideoT8.execute("native", native_video=obj).result
    assert x is obj and json.loads(report)["tela_requested"] is False
    with pytest.raises(ValueError, match="VIDEO"):
        nodes.MiniMaxH3TelaVideoT8.execute("native")
    assert nodes.MiniMaxH3TelaVideoT8.check_lazy_status(
        "native", native_video=None, refs=None, reference_image=None) == ["native_video"]
    assert nodes.MiniMaxH3TelaVideoT8.check_lazy_status(
        "tela_local", native_video=None, refs=None, first_frame=None) == ["first_frame", "refs"]


def test_stacked_inputs():
    image = torch.zeros((2, 9, 15, 3))
    image[1] = 1
    ref = nodes.MiniMaxH3TelaRefsT8.execute(image=image).result[0]
    audio = {"waveform": torch.zeros((1, 2, 400)), "sample_rate": 44100}
    ref = nodes.MiniMaxH3TelaRefsT8.execute(previous=ref, audio=audio).result[0]
    assert [x.extension for x in ref] == ["png", "png", "wav"]
    lora = nodes.MiniMaxH3TelaLoRAT8.execute("新模型.safetensors", -1.2, "branch").result[0]
    lora = nodes.MiniMaxH3TelaLoRAT8.execute("third.safetensors", .5, "fold", lora).result[0]
    r = plan(first_frame=image[:1], last_frame=image[1:], refs=ref, audio="forced",
             negative="negative", loras=lora, options=Options(spark="off", step_cache="liteca"))
    msg = r.http()
    assert msg["options"] == ["lora=新模型.safetensors:-1.2:branch", "lora=third.safetensors:0.5:fold"]
    assert msg["first-frame"] == msg["refs"][0] != msg["refs"][1] == msg["last-frame"]
    assert msg["refs"][2].startswith("data:audio/wav;base64,")
    assert base64.b64decode(msg["refs"][2].split(",")[1]) == ref[2].data
    assert msg["prompt-neg"] == "negative" and msg["step-cache"] == "liteca"
    assert msg["audio"] == "forced" and msg["spark"] == "off"
    summary = json.dumps(r.summary(), ensure_ascii=False)
    assert "你好" not in summary and "data:" not in summary and "negative" not in summary


def test_no_implicit_reset_or_presets():
    msg = plan(model="", cfg=0).http()
    assert msg == dict(prompt="你好", frames=73, seed=88, size="896x512", audio="generate")
    assert plan(options=Options(reset_loras=True)).http()["options"] == ["lora=none"]
    assert plan(seed=0, steps=20).http()["seed"] == 0
    assert plan(options=Options(shift="12/3", knots=PIKA_KNOTS, spark_warmup=0)).http()["spark-warmup"] == 0
    with pytest.raises(ValueError, match="HTTP"):
        plan(options=Options(dit="w4a8")).http()


def test_split_two_pass():
    r = plan(options=Options(upscaler="custom.safetensors", high_size="1120x640",
                             split="4+2", sampler="lcm", knots=PIKA_KNOTS))
    assert r.http()["latent-upscaler"] == "custom.safetensors:4+2:size=1120x640"
    assert r.output_size == (1120, 640) and r.fields["size"] == "896x512"


@pytest.mark.parametrize("args", [
    {"steps": 4, "options": Options(knots=PIKA_KNOTS)}, {"options": Options(knots="xx,1,2")},
    {"frames": 0}, {"width": -1}, {"frames": 1.5}, {"prompt": ""}, {"cfg": float("nan")},
    {"audio": "forced"}, {"options": Options(high_size="x", upscaler="n", split="4+2")},
    {"steps": 8, "options": Options(upscaler="x", high_size="1120x640", split="4+2")},
    {"model": "/x"}, {"model": "D:\\model"}, {"model": "@file"}, {"model": "--other"},
    {"model": "../model"}, {"model": "a\nb"}, {"model": "a:b"},
    {"loras": [Lora("none", 1., "fold")]}, {"loras": [Lora("x", float("nan"), "ref")]},
    {"options": Options(shift="--file")}, {"options": Options(dit="xx")},
    {"refs": [Media("refs", "../x", b"payload")]},
])
def test_reject_actual_invalid_values(args):
    with pytest.raises(ValueError):
        plan(**args)


@pytest.fixture
def operator(tmp_path, monkeypatch):
    exe = tmp_path / "engine with spaces.exe"
    exe.write_bytes(b"")
    monkeypatch.setenv("T8_TELA_EXE", str(exe))
    monkeypatch.setenv("T8_TELA_MODELS", str(tmp_path))
    monkeypatch.setenv("T8_TELA_TEXT_ENCODER", "extra.safetensors")
    monkeypatch.setenv("T8_TELA_VRAM_MB", "8192")
    monkeypatch.setenv("T8_TELA_API_KEY", "secret")
    return tmp_path


def test_local_cmd(operator):
    img = torch.zeros((1, 7, 8, 3))
    r = plan(prompt="@not-a-file", negative="--flag", loras=[Lora("accent.safetensors", -.2, "ref")],
             options=Options(dit="int8", vae="fp16", spark="on", reset_loras=True), reference_image=img)
    cmd = local._command(r, operator)
    assert cmd[1] == "render" and "--offline" in cmd
    assert "--flag" not in cmd and "@not-a-file" not in cmd
    assert (operator/"prompt.txt").read_text() == "@not-a-file"
    assert Path(cmd[cmd.index("--ref")+1]).read_bytes().startswith(b"\x89PNG")
    assert cmd[cmd.index("--vram-budget")+1] == "8192mb"
    assert [cmd[i+1] for i,x in enumerate(cmd) if x == "--lora"] == ["none", "accent.safetensors:-0.2:ref"]
    assert "T8_TELA_API_KEY" not in local._env()
    assert "dit=int8" in cmd and "vae-video-dec=fp16" in cmd
    with pytest.raises(ValueError):
        local._command(plan(model=""), operator)


def test_missing_install(operator, monkeypatch):
    monkeypatch.delenv("T8_TELA_EXE")
    with pytest.raises(local.TelaError, match="T8_TELA_EXE"):
        local.inspect()


@pytest.mark.parametrize("case", ["interrupt", "timeout", "fail", "ok"])
def test_local_process_and_cleanup(operator, monkeypatch, case):
    class Process:
        returncode = None
        terminated = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True

        def wait(self, timeout):
            return -1

    child = Process()
    r = plan()
    monkeypatch.setattr(r, "decode", lambda data: (data, {}))
    monkeypatch.setattr(local, "_run_version", lambda *a, **kw: SimpleNamespace(stdout=b"sfumato tela 0.6.1"))

    def launch(cmd, cwd, **kw):
        assert not kw.get("shell") and "T8_TELA_API_KEY" not in kw["env"]
        child.work = cwd
        if case == "timeout":
            monkeypatch.setattr(local, "time", SimpleNamespace(monotonic=lambda: 1e30))
        if case == "ok":
            Path(cmd[-1]).write_bytes(b"ok")
            child.returncode = 0
        if case == "fail":
            child.returncode = 1
        return child

    monkeypatch.setattr(subprocess, "Popen", launch)

    def check():
        if case == "interrupt" and hasattr(child, "work"):
            raise KeyboardInterrupt

    if case == "ok":
        video, report = local.render(r, timeout=5, interrupt=check, progress=lambda n: None)
        assert video == b"ok" and report["backend"] == "tela_local"
    else:
        with pytest.raises(KeyboardInterrupt if case == "interrupt" else local.TelaError):
            local.render(r, timeout=5, interrupt=check, progress=lambda n: None)
    assert child.terminated == (case in {"timeout", "interrupt"})
    assert not os.path.exists(child.work)


@pytest.mark.parametrize("backend", ["native", "tela_local", "tela_service"])
def test_actual_core_schedules_only_selected_branch(monkeypatch, backend):
    import execution
    import nodes as core
    from comfy_api.latest import io

    visits = []
    output = object()

    class Native(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id=cls.__name__, inputs=[], outputs=[io.Video.Output()])

        @classmethod
        def execute(cls):
            visits.append("native")
            return io.NodeOutput(output)

    class Reference(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id=cls.__name__, inputs=[], outputs=[io.Image.Output()])

        @classmethod
        def execute(cls):
            visits.append("image")
            return io.NodeOutput(torch.zeros(1, 8, 16, 3))

    class Consume(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id=cls.__name__, inputs=[io.Video.Input("video")], outputs=[], is_output_node=True)

        @classmethod
        def execute(cls, video):
            assert video is output
            visits.append("save")
            return io.NodeOutput()

    def worker(recipe, **kwargs):
        assert len(recipe.media) == 1 and recipe.media[0].field == "refs"
        visits.append("cli")
        return output, {"backend": "tela_local"}

    class Http:
        def __init__(self, **kwargs):
            pass

        def render(self, payload, decode, progress):
            assert len(payload["refs"]) == 1 and payload["refs"][0].startswith("data:")
            visits.append("http")
            return output, {}

    monkeypatch.setattr(nodes, "TelaClient", Http)
    monkeypatch.setattr(local, "render", worker)
    graph = {"1": {"class_type": "Native", "inputs": {}}, "2": {"class_type": "Reference", "inputs": {}},
             "3": {"class_type": "MiniMaxH3TelaVideoT8",
                   "inputs": dict(backend=backend, prompt="Test", model="new.safetensors",
                                  width=896, height=512, frames=73, seed=1, steps=6, cfg=1.,
                                  audio="generate", negative="", timeout_s=60,
                                  native_video=["1", 0], reference_image=["2", 0])},
             "4": {"class_type": "Consume", "inputs": {"video": ["3", 0]}}}
    for cls in (*nodes.NODES, Native, Reference, Consume):
        monkeypatch.setitem(core.NODE_CLASS_MAPPINGS, cls.__name__, cls)
    valid = asyncio.run(execution.validate_prompt("tela-lazy", graph, None))
    assert valid[0] and not valid[3], valid
    server = SimpleNamespace(client_id=None, last_node_id=None, sockets_metadata={}, send_sync=lambda *a, **k: None)
    executor = execution.PromptExecutor(server, cache_args={"ram": 0., "ram_inactive": 0.},
                                        asset_manager=SimpleNamespace(enabled=False))
    status = executor.execute(graph, "tela-lazy", execute_outputs=["4"]) or executor
    assert status.success, status.status_messages
    assert visits == {"native": ["native", "save"], "tela_local": ["image", "cli", "save"],
                      "tela_service": ["image", "http", "save"]}[backend]


@pytest.mark.parametrize("frames, expected", [(5, 5), (72, 73), (73, 73), (120, 124)])
def test_h3_alignment(frames, expected):
    r = plan(frames=frames)
    assert r.http()["frames"] == frames
    assert r.output_frames == r.summary()["expected_output_frames"] == expected
    with pytest.raises(ValueError, match="frames=1"):
        plan(frames=1)


def test_expanded_graph_lazy_refs():
    from types import SimpleNamespace
    from comfy_execution.graph import DynamicPrompt
    dyn = DynamicPrompt({})
    dyn.add_ephemeral_node("x", {"inputs": {"loras": ["b", 0], "refs": ["a", 0]}}, "p", "p")
    hidden = SimpleNamespace(prompt={}, dynprompt=dyn, unique_id="x")
    check = nodes.MiniMaxH3TelaVideoT8.check_lazy_status.__func__
    cls = SimpleNamespace(hidden=hidden)
    assert check(cls, "tela_service", refs=None, loras=None) == ["refs", "loras"]
    dyn.override_node("x", {"inputs": {"options": ["s", 0]}})
    assert check(cls, "tela_local", options=None) == ["options"]


def test_real_worker_counters_are_not_requested_switches(tmp_path):
    log = tmp_path / "worker.log"
    log.write_text("attention  Spark fidelity | top-k 20 %\n")
    assert local._observed(log) == {}
    log.write_text("plan spark_skipped=dense rows=10774 min_rows=12288\n"
                   "[tela:perf] attn_gate=ON cuda_graph=OFF(streamed_blocks) other=secret\n"
                   "clip i=1/1 out=private hit=0 sample_ms=29526.26 decode_ms=12.5\n")
    assert local._observed(log) == dict(spark_skipped=True, rows=10774, min_rows=12288,
                                       attn_gate=True, cuda_graph=False, clip_cache_hit=False,
                                       sample_ms=29526.26, decode_ms=12.5)


def test_cold_worker_retries_only_version_with_remaining_budget(operator, monkeypatch):
    calls = []

    def probe(cmd, **kwargs):
        assert cmd[-1] == "--version"
        calls.append(kwargs["timeout"])
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, 30)
        return SimpleNamespace(stdout=b"sfumato tela 0.6.1")

    monkeypatch.setattr(local, "_run_version", probe)
    monkeypatch.setattr(local, "time", SimpleNamespace(monotonic=lambda: 43.5))
    settings = local._render_settings(10, 50, lambda: None)
    assert settings["version_check_retried"] and settings["version"] == "sfumato tela 0.6.1"
    assert calls == [30, 16.5]


@pytest.mark.parametrize("reason", ["expired", "cancelled", "other", "timeout_twice"])
def test_no_render_after_cold_probe_failure(operator, monkeypatch, reason):
    calls = []

    def probe(cmd, **kwargs):
        assert cmd[-1] == "--version"
        calls.append(kwargs["timeout"])
        if reason == "other":
            raise OSError("worker is missing")
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    def interrupt():
        if calls and reason == "cancelled":
            raise InterruptedError("cancelled between probes")

    monkeypatch.setattr(local, "_run_version", probe)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("started rendering"))
    monkeypatch.setattr(local, "time", SimpleNamespace(monotonic=lambda: 400 if calls and reason == "expired" else 10))
    with pytest.raises(InterruptedError if reason == "cancelled" else local.TelaError):
        local.render(plan(), timeout=120, interrupt=interrupt, progress=lambda n: None)
    assert calls == ([30, 60] if reason == "timeout_twice" else [30])


def test_expired_version_check_does_not_launch_render(operator, monkeypatch):
    def timeout(cmd, **kwargs):
        assert cmd[-1] == "--version" and kwargs["timeout"] == 1
        raise subprocess.TimeoutExpired(cmd, 1)
    monkeypatch.setattr(local, "_run_version", timeout)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("started after timeout"))
    with pytest.raises(local.TelaError, match="版本检查超时"):
        local.render(plan(), timeout=1, interrupt=lambda: None, progress=lambda n: None)


def test_single_forced_track():
    wav = Media("refs", "wav", b"audio")
    mp4 = Media("refs", "mp4", b"movie")
    for refs in ((wav, wav), (mp4, mp4)):
        with pytest.raises(ValueError, match="forced"):
            plan(audio="forced", refs=refs)
    assert len(plan(audio="forced", refs=(mp4, mp4, wav)).media) == 3


def dual(**kwargs):
    values = dict(mode="split", upscaler="new unlisted.safetensors", target_width=1120, target_height=640)
    return nodes.MiniMaxH3TelaTwoPassT8.execute(**{**values, **kwargs}).result[0]


@pytest.mark.parametrize(("mode", "steps", "split", "refine_steps", "modifier", "counts"), [
    ("split", 0, "4+2", 3, "4+2", (4, 2)),
    ("split", 8, "4+4", 3, "4+4", (4, 4)),
    ("refine", 0, "4+2", 3, "denoise=0.8:steps=3", (6, 3)),
    ("refine", 0, "4+2", 0, "denoise=0.8", (6, None)),
    ("refine", 12, "", 5, "denoise=0.8:steps=5", (12, 5)),
])
def test_two_pass_identical_cli_and_http(operator, mode, steps, split, refine_steps, modifier, counts):
    base = Options(knots="" if steps else PIKA_KNOTS, sampler="lcm", shift="12/3", step_cache="tea")
    opts = dual(options=base, mode=mode, split=split, refine_steps=refine_steps, stage2_sampler="euler")
    assert not base.two_pass and opts.knots == base.knots
    r = plan(steps=steps, options=opts, loras=[Lora("custom", -.75, "fold"), Lora("extra", .5, "branch")])
    assert r.output_size == (1120, 640)
    cmd = local._command(r, operator)
    msg = r.http()
    expected = f"new unlisted.safetensors:{modifier}:sampler=euler:size=1120x640"
    assert cmd.count("--latent-upscaler") == 1
    assert cmd[cmd.index("--latent-upscaler")+1] == msg["latent-upscaler"] == expected
    assert "denoise" not in msg and "stage2_sampler" not in msg and "--denoise" not in cmd
    assert msg["sampler"] == "lcm" and msg["step-cache"] == "tea" and msg["shift"] == "12/3"
    assert msg["options"] == ["lora=custom:-0.75:fold", "lora=extra:0.5:branch"]
    if not steps:
        assert msg["knots"] == PIKA_KNOTS and "steps" not in msg
    else:
        assert msg["steps"] == steps and "knots" not in msg
    report = r.summary()
    assert "prompt" not in report["requested"] and "requested_two_pass" not in msg
    info = report["requested_two_pass"]
    assert info["mode"] == mode and (info["stage1_steps"], info["stage2_steps"]) == counts
    assert info["target_size"] == "1120x640" and info["input_size"] == "896x512"


def test_two_pass_legacy_and_custom_sigma():
    old = Options(upscaler="name", split="4+2", high_size="1120x640")
    assert plan(options=old).http()["latent-upscaler"] == "name:4+2:size=1120x640"
    assert not Options().two_pass and "requested_two_pass" not in plan().summary()
    assert nodes.NODES[-2:] == [nodes.MiniMaxH3TelaTwoPassT8, nodes.MiniMaxH3TelaResourcesT8]
    for opts in (old, dual(), dual(mode="refine")):
        with pytest.raises(ValueError, match="双采已设置"):
            dual(options=opts)
    request = plan(options=dual(split="2+4", split_sigma=.63, stage2_spark_warmup=0.,
                                target_height=1152, target_width=640, options=Options(knots=PIKA_KNOTS)))
    assert request.http()["latent-upscaler"] == "new unlisted.safetensors:2+4:split=0.63:spark-warmup=0.0:size=640x1152"
    assert request.output_size == (640, 1152)
    assert "spark" not in request.fields


@pytest.mark.parametrize("kwargs", [
    {"mode": "fake"}, {"target_width": True}, {"target_height": 0}, {"target_width": 1119},
    {"target_width": 1120.0}, {"upscaler": "../private"}, {"upscaler": "bad:split=1"},
    {"upscaler": "none"}, {"upscaler": "OFF"}, {"upscaler": ""}, {"stage2_sampler": "bad"},
    {"split": "0+3"}, {"split": "1001+1"}, {"split": "3+4+2"}, {"split": None},
    {"split_sigma": -1}, {"split_sigma": 1}, {"split_sigma": float("nan")},
    {"options": Options(knots=PIKA_KNOTS), "split_sigma": .8},
    {"options": Options(knots=PIKA_KNOTS), "split": "6+3"},
    {"stage2_spark_warmup": -.001}, {"stage2_spark_warmup": 1.1}, {"stage2_spark_warmup": float("inf")},
    {"mode": "refine", "denoise": 0}, {"mode": "refine", "denoise": True},
    {"mode": "refine", "denoise": 1.001}, {"mode": "refine", "denoise": float("nan")},
    {"mode": "refine", "refine_steps": 1001}, {"mode": "refine", "refine_steps": -1},
    {"mode": "refine", "refine_steps": 3.5}, {"mode": "refine", "refine_steps": True},
])
def test_two_pass_reject_invalid_request(kwargs):
    with pytest.raises(ValueError):
        dual(**kwargs)


def test_two_pass_does_not_allow_ambiguous_wire_modes():
    for both in (dict(denoise=.3, split="4+2"), dict(denoise=.4, split_sigma=.25),
                 dict(split="3+3", refine_steps=3)):
        with pytest.raises(ValueError):
            plan(options=Options(upscaler="test", high_size="640x896", **both))
    with pytest.raises(ValueError, match="采样表"):
        plan(steps=9, options=dual(split="4+4"))
    with pytest.raises(ValueError, match="quant"):
        plan(options=dual(options=Options(dit="int8"))).http()


def test_two_pass_counter_only_if_logged(tmp_path):
    log = tmp_path / "worker.log"
    log.write_text("latent_upscaler bad\ntext_encoder prompt_cache=hit-something\n")
    assert local._observed(log) == {}
    log.write_text("cache prompt=miss sheet=miss guide=miss sound=miss\n"
                   "latent_upscaler src=896x512 dst=1120x640 t=22 ms=1859.5\n")
    assert local._observed(log) == dict(upscale_from="896x512", upscale_to="1120x640",
                                        upscale_ms=1859.5, prompt_cache_hit=False)
    log.write_text("text_encoder prompt_cache=hit\n")
    assert local._observed(log) == {"prompt_cache_hit": True}


def test_partial_lora_evidence_is_typed_and_deduplicated(tmp_path):
    log = tmp_path / "worker.log"
    line = "lora private.safetensors: loaded 208 adapter(s); skipped 102 unmatched/incompatible tensor(s) (20.5%)\n"
    log.write_text(line * 2 + "lora private.safetensors: not an engine counter\n")
    assert local._observed(log) == {"partial_lora_loads": [{"loaded_adapters": 208, "skipped_tensors": 102}]}


def test_report_second_sampler_only_if_worker_observed_the_override(tmp_path):
    log = tmp_path / "worker.log"
    log.write_text("latent_upscaler stage2 sampler=euler (stage1 lcm)\n")
    assert local._observed(log) == {"stage1_sampler": "lcm", "stage2_sampler": "euler"}
    log.write_text("latent_upscaler stage2 sampler=local/file (stage1 lcm)\n")
    assert local._observed(log) == {}


def test_long_worker_log_keeps_early_warning_and_final_size(tmp_path):
    log = tmp_path / "worker.log"
    log.write_bytes(b"tela: warning: running 8 steps on private.safetensors with no LoRA can produce "
                    b"under-denoised video and quiet audio; raise --steps\n"
                    + b"x" * 300000 + b"\nlatent_upscaler src=896x512 dst=1120x640 t=5 ms=1324.2\n")
    assert local._observed(log) == dict(base_short_schedule_warning=True, upscale_from="896x512",
                                        upscale_to="1120x640", upscale_ms=1324.2)
    log.write_bytes(b"tela: warning: running 8 steps on private.safetensors\n")
    assert local._observed(log) == {}


def test_only_report_audio_warning_if_worker_warned(tmp_path):
    log = tmp_path / "worker.log"
    log.write_text("tela: warning: video-only LoRA 'private' paired with audio generation at cfg=1.0: "
                   "audio latents are unguided and may degrade\n")
    assert local._observed(log) == {"unguided_audio_warning": True}
    log.write_text("tela: cfg: --cfg > 1.0 requires a non-empty --prompt-neg (negative prompt)\n")
    assert "negative" in local._diagnostics(log, plan())
    assert "CFG > 1" in local._diagnostics(log, plan())
    assert local._observed(log) == {}


@pytest.mark.parametrize("knots", ["1", "1,wrong", "1,0.8,0.6,0.4,0.3,0.2,nan"])
def test_dual_rejects_malformed_knots_before_split_index(knots):
    with pytest.raises(ValueError, match="knots"):
        dual(options=Options(knots=knots), split="4+2", split_sigma=.2)


@pytest.mark.parametrize("shift", ["0/0", "12/0", "0/3", "12", "12/-1", "12/1e999", "1e-60/2", "１２/３"])
def test_invalid_shift_not_submitted(shift):
    with pytest.raises(ValueError, match="shift"):
        plan(options=Options(shift=shift))


@pytest.mark.parametrize("knots", ["1,0.3,0.6,0", "1.01,0.5,0", "1,1,0", "1,0.50000000001,0.5,0",
                                   "1,0.5,1e999", "1,0.5,0,0", "1,0.2,0.2", "1,0,"])
def test_invalid_knots_not_submitted(knots):
    with pytest.raises(ValueError, match="knots"):
        plan(options=Options(knots=knots))


def test_numeric_schedule_keeps_valid_user_precision_and_tail(operator, tmp_path):
    opt = Options(shift=" 1.2e1 / .5 ", knots=" .95, 6e-1, .3, 0.1 ")
    recipe = plan(options=opt)
    cmd = local._command(recipe, tmp_path)
    for key, expected in (("shift", "1.2e1/.5"), ("knots", ".95,6e-1,.3,0.1")):
        assert cmd[cmd.index("--" + key) + 1] == recipe.http()[key] == expected


def test_split_sigma_not_equal_after_engine_rounding():
    with pytest.raises(ValueError, match="split_sigma"):
        plan(options=Options(knots="1,0.5,0.4,0", split="2+1", split_sigma=.49999999999,
                             upscaler="x", high_size="1120x640"))
