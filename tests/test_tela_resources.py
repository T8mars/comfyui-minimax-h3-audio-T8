"""CPU-only resource and speed contract, including a private HTTP server."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from h3_audio_t8_pkg.h3_t8 import tela_resources as tr, tela_local as local
from h3_audio_t8_pkg.h3_t8 import nodes_tela as nodes
from h3_audio_t8_pkg.h3_t8.tela_plan import Options, PIKA_KNOTS, build
from h3_audio_t8_pkg.h3_t8.tela_client import TelaClient, TelaError


@pytest.fixture
def memory(monkeypatch):
    import comfy.model_management as mm
    state = SimpleNamespace(free=14336, ram=32768, clear=0, released=0, device=object(), calls=[], events=[])
    monkeypatch.delenv("TELA_VRAM_BUDGET", raising=False)
    monkeypatch.setattr(tr, "_device", lambda: state.device)
    monkeypatch.setattr(tr, "_sender", lambda: state.events.append)
    monkeypatch.setattr(tr, "snapshot", lambda: dict(vram_free_mb=state.free, vram_total_mb=16384,
                                                     ram_available_mb=state.ram))

    def clear():
        state.calls.append("cache")
        state.free += state.clear
        state.clear = 0

    def release(required, device):
        assert device is state.device and device is not None
        state.calls.append(required)
        state.free += state.released

    monkeypatch.setattr(mm, "free_memory", release)
    monkeypatch.setattr(mm, "soft_empty_cache", clear)
    monkeypatch.setattr(mm, "unload_all_models", lambda: pytest.fail("global unload"))
    return state


def session(**kw):
    return tr.Session(nodes.LOCAL, tr.Policy(**kw))


def test_fast_path_preserves_config_and_throttles_updates(memory):
    s = session()
    assert s.local_budgets(8192) == (8192, 0)
    for _ in range(100):
        s.tick()
    assert len(memory.events) == 1 and memory.calls == []
    s.next_sample = 0
    memory.free = 6144
    s.tick()
    s.finish(True)
    assert [e["phase"] for e in memory.events] == ["starting", "running", "done"]
    assert s.report["device_peak_sample_mb"] == 10240
    assert s.report["cleanup"] == "none"
    assert session(monitor=False).local_budgets() == (4608, 0)
    assert len(memory.events) == 3


def test_cache_first_without_model_eviction(memory):
    memory.free, memory.clear = 7150, 3000
    s = session(vram_mb=8192, ram_mb=20480)
    assert s.local_budgets("4096", "1024") == (8192, 20480)
    assert memory.calls == ["cache"]
    assert s.report["before"]["vram_free_mb"] == 7150
    assert s.report["after_cleanup"]["vram_free_mb"] == 10150


@pytest.mark.parametrize("mode,expected,calls", [
    ("fixed", (8192, 49152), ["cache", 9728 << 20, "cache"]),
    ("auto", (5632, 32768), ["cache", 9728 << 20, "cache"]),
    ("off", (8192, 49152), []),
    ("release", (5632, 32768), [1 << 60, "cache"]),
])
def test_pressure_modes_and_actual_driver_free(memory, mode, expected, calls):
    memory.free, memory.released = 4096, 3072
    s = session(policy=mode, vram_mb=8192, ram_mb=49152)
    assert s.local_budgets() == expected
    assert memory.calls == calls


def test_budget_unchanged_when_recovered_and_force_is_explicit(memory):
    memory.free, memory.released = 6600, 4000
    assert session().local_budgets(8192) == (8192, 0)
    assert memory.calls == ["cache", 9728 << 20, "cache"]
    memory.calls.clear()
    assert session(policy="release").local_budgets(8192) == (8192, 0)
    assert memory.calls == [1 << 60, "cache"]


def test_native_default_and_unknown_telemetry(memory, monkeypatch):
    assert session().local_budgets() == (0, 0)
    memory.free = 7168
    monkeypatch.setenv("TELA_VRAM_BUDGET", "5gb")
    assert session().local_budgets() == (0, 0)
    assert not memory.calls
    monkeypatch.setattr(tr, "snapshot", lambda: {})
    s = session()
    assert s.local_budgets(8192) == (8192, 0)
    assert not memory.calls and s.warnings
    s.send = lambda data: (_ for _ in ()).throw(RuntimeError())
    s.finish(False)
    assert s.send is None


def test_no_cuda_init_and_no_cross_device_unload(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: pytest.fail("CUDA init"))
    monkeypatch.setattr(tr, "_nvml", lambda: (4096 << 20, 8192 << 20))
    assert tr.snapshot()["vram_free_mb"] == 4096
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    import comfy.model_management as mm
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cuda:0"))
    monkeypatch.setattr(tr, "_nvml", lambda: None)
    assert tr._device() is None and "vram_free_mb" not in tr.snapshot()


def test_cleanup_failure_preserves_actual_job_error_and_no_repeat(memory, monkeypatch):
    import comfy.model_management as mm
    memory.free = 7168
    monkeypatch.setattr(mm, "soft_empty_cache", lambda: (_ for _ in ()).throw(RuntimeError("private detail")))
    s = session()
    assert s.local_budgets(8192) == (5632, 0)
    s.finish(False)
    assert "private detail" not in str(s.report)
    assert s.report["cleanup"] == "unavailable" and memory.events[-1]["phase"] == "failed"


@pytest.mark.parametrize("key,value", [
    ("policy", ""), ("vram_mb", True), ("ram_mb", 1.1), ("reserve_mb", -1), ("service_after", "always"),
    ("idle_seconds", 0), ("idle_seconds", 2**31), ("monitor", "true")
])
def test_typed_policy(key, value):
    with pytest.raises(ValueError):
        tr.Policy(**{key: value})


def test_resources_are_not_engine_options(memory):
    opt = Options(knots=PIKA_KNOTS, sampler="lcm")
    def add(base):
        return nodes.MiniMaxH3TelaResourcesT8.execute(options=base, policy="auto", vram_mb=6144,
                                                       service_after="delayed").result[0]
    def dual(base):
        return nodes.MiniMaxH3TelaTwoPassT8.execute("split", "up.safetensors", 1120, 640, options=base).result[0]
    def recipe(base):
        return build(prompt="abc", model="demo", width=896, height=512, frames=73, seed=456, options=base)
    a, b = dual(add(opt)), add(dual(opt))
    assert a == b and a.resources.vram_mb == 6144
    assert recipe(a).http() == recipe(dual(opt)).http()
    assert recipe(a).summary() == recipe(dual(opt)).summary()
    with pytest.raises(ValueError):
        add(a)
    assert not memory.calls
    assert nodes.MiniMaxH3TelaVideoT8.execute("native", native_video="video", options=a).result[0] == "video"
    assert not memory.events


@pytest.fixture
def cli(tmp_path, monkeypatch):
    exe = tmp_path / "tela.exe"
    exe.write_bytes(b"fake")
    monkeypatch.setenv("T8_TELA_EXE", str(exe))
    monkeypatch.setenv("T8_TELA_MODELS", str(tmp_path))
    monkeypatch.setenv("T8_TELA_VRAM_MB", "8192")
    monkeypatch.setenv("T8_TELA_RAM_MB", "24576")
    monkeypatch.setattr(local, "_last_probe", None)
    return exe


def test_direct_budget_flags_no_global_leak(memory, cli):
    r = build(prompt="abc", model="m", width=896, height=512, frames=73, seed=19)
    memory.free = 7168
    cmd = local._command(r, cli.parent, resources=session(ram_mb=16384))
    def pair(cmd):
        assert cmd.count("--vram-budget") == cmd.count("--ram-budget") == 1
        return cmd[cmd.index("--vram-budget")+1], cmd[cmd.index("--ram-budget")+1]
    assert pair(cmd) == ("5632mb", "16384mb")
    assert pair(local._command(r, cli.parent)) == ("8192mb", "24576mb")
    assert cmd[-2] == "-o" and cmd.count("--checkpoint") == 1


def test_local_probe_cache_only_success_refreshes_environment(cli, monkeypatch):
    probes = []
    def run(cmd, **kwargs):
        probes.append(cmd[-1])
        if len(probes) == 1:
            raise OSError()
        return SimpleNamespace(stdout=b"sfumato tela 0.6.1")
    monkeypatch.setattr(local, "_run_version", run)
    def probe():
        return local._render_settings(time.monotonic(), 60, lambda: None)
    with pytest.raises(TelaError):
        probe()
    assert probe()["version"] == "sfumato tela 0.6.1"
    monkeypatch.setenv("T8_TELA_RAM_MB", "32768")
    cached = probe()
    assert cached["version_check_cached"] and cached["ram_mb"] == "32768"
    assert "version_check_cached" not in local.inspect()
    cli.write_bytes(b"replacement")
    assert "version_check_cached" not in probe()
    assert probes == ["--version"] * 4
    monkeypatch.setenv("T8_TELA_RAM_MB", "-1")
    with pytest.raises(TelaError):
        probe()


@pytest.fixture
def service(monkeypatch):
    # Exercise real authenticated requests and actual delayed callbacks, never an installed service.
    view = SimpleNamespace(healthy=dict(ready=True, ok=True, gpu="unit", abi_version=5, version="demo",
                                          renders=0, jobs_in_progress=0, jobs_queued=0, vram_loaded=True,
                                          idle_unload_seconds=240),
                           calls=[], submitted=[], reply=200, removed=True, unloaded=threading.Event())
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle_call(self):
            view.calls.append((self.command, self.path))
            b = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            status = 200
            if self.path == "/health":
                obj = view.healthy
            elif self.headers.get("Authorization") != "Bearer local-test-only":
                status, obj = 403, {}
            elif self.path == "/v1/videos":
                view.submitted.append(json.loads(b))
                if getattr(view, "rejection", None):
                    status, obj = view.rejection, {"error": "request declined"}
                else:
                    view.healthy["renders"] += 1
                    obj = dict(id="vid_12", status="completed")
            elif self.path == "/v1/videos/vid_12/content":
                obj = b"video"
            elif self.path == "/v1/videos/vid_12" and self.command == "DELETE":
                obj = dict(id="vid_12", deleted=view.removed)
            elif self.path == "/free" and self.command == "POST":
                obj, status = dict(ok=True), view.reply
                if status == 200:
                    view.healthy["vram_loaded"] = False
                    view.unloaded.set()
            else:
                obj, status = {}, 404
            raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4" if isinstance(obj, bytes) else "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        do_GET = do_POST = do_DELETE = handle_call

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
        worker = threading.Thread(target=srv.serve_forever, args=(.01,), daemon=True)
        worker.start()
        monkeypatch.setenv("T8_TELA_PORT", str(srv.server_port))
        monkeypatch.setenv("T8_TELA_API_KEY", "local-test-only")
        try:
            yield view
        finally:
            srv.shutdown()
            worker.join(timeout=2)


def job(after="inherit", decode=lambda blob: (blob, {}), **kw):
    res = tr.Session(nodes.SERVICE, tr.Policy(service_after=after, **kw))
    video, report = TelaClient(resources=res, timeout=5).render({"prompt": "a"}, decode)
    assert video == b"video"
    res.finish(True)
    assert "local-test-only" not in json.dumps([report, res.report])
    return res.report


def test_warm_default_no_eviction_no_extra_request(memory, service):
    memory.free = 2200
    report = job(vram_mb=8192, ram_mb=20000)
    assert report["budget_source"] == "service_startup" and report["service_release"] == "inherited"
    assert service.submitted == [{"prompt": "a"}] and report["warnings"]
    assert memory.calls == []
    assert service.calls == [("GET", "/health"), ("POST", "/v1/videos"),
                             ("GET", "/v1/videos/vid_12/content"), ("DELETE", "/v1/videos/vid_12")]


@pytest.mark.parametrize("flag,expected", [
    ("normal", "released"), ("failure", "unconfirmed"), ("delete", "skipped_unconfirmed"),
    ("already", "already_idle"), ("other", "skipped_busy_or_changed"), ("missing", "skipped_busy_or_changed"),
    ("queued", "skipped_busy_or_changed"), ("busy", "skipped_busy_or_changed"),
    ("changed", "skipped_busy_or_changed"),
])
def test_release_only_after_our_completed_removed_job(memory, service, flag, expected):
    def decode(blob):
        if flag == "failure":
            service.reply = 503
        elif flag == "delete":
            service.removed = False
        elif flag == "already":
            service.healthy["vram_loaded"] = False
        elif flag == "other":
            service.healthy["renders"] += 1
        elif flag == "missing":
            del service.healthy["jobs_queued"]
        elif flag in ("queued", "busy"):
            service.healthy["jobs_queued" if flag == "queued" else "jobs_in_progress"] += 1
        elif flag == "changed":
            service.healthy["gpu"] = "different"
        return blob, {}
    report = job("immediate", decode=decode)
    assert report["service_release"] == expected
    assert service.calls.count(("POST", "/free")) == int(flag in ("normal", "failure"))
    assert len(service.submitted) == 1


def test_decode_error_never_unloads_service(memory, service):
    def bad(_):
        raise ValueError("bad video")
    with pytest.raises(ValueError, match="bad video"):
        job("immediate", decode=bad)
    assert service.calls[-1][0] == "DELETE"
    assert ("POST", "/free") not in service.calls


def test_delayed_release_does_not_block_and_next_job_cancels(memory, service):
    assert job("delayed", idle_seconds=1)["service_release"] == "scheduled"
    assert not service.unloaded.is_set()
    job()
    assert not service.unloaded.wait(1.15)
    assert job("delayed", idle_seconds=1)["service_release"] == "scheduled"
    assert service.unloaded.wait(4)
    assert service.calls.count(("POST", "/free")) == 1
    assert len(service.submitted) == 3


def test_delayed_release_rechecks_operator_and_activity(memory, service, monkeypatch):
    assert job("delayed", idle_seconds=1)["service_release"] == "scheduled"
    monkeypatch.setenv("T8_TELA_API_KEY", "different")
    assert not service.unloaded.wait(1.15)
    assert service.calls.count(("POST", "/free")) == 0


def test_low_memory_never_becomes_an_unlimited_budget(memory):
    memory.free = 768
    s = session()
    assert s.local_budgets(8192) == (384, 0)
    assert s.warnings
    assert session().local_budgets(256) == (256, 0)
    memory.free = 0
    s = session()
    assert s.local_budgets(8192) == (8192, 0)
    assert s.warnings


def test_opt_out_is_zero_probe(memory, monkeypatch):
    monkeypatch.setattr(tr, "snapshot", lambda: pytest.fail("probed"))
    ctrl = session(policy="off", monitor=False)
    assert ctrl.local_budgets("8192", "32768") == (8192, 32768)
    ctrl.tick()
    ctrl.finish(True)
    assert memory.calls == [] and memory.events == []


def test_scope_for_live_telemetry(monkeypatch):
    from comfy_execution.utils import CurrentNodeContext
    from server import PromptServer
    send = []
    fake = SimpleNamespace(client_id=None, send_sync=lambda *args: send.append(args))
    # Exercise the actual sender, not the injected event recorder.
    monkeypatch.setattr(PromptServer, "instance", fake, raising=False)
    monkeypatch.setattr(tr, "snapshot", lambda: dict(ram_available_mb=1234))
    with CurrentNodeContext("public-prompt-id", "4"):
        assert tr._sender() is None
        fake.client_id = "initiator"
        ctrl = session(policy="off")
        fake.client_id = "somebody-else"
        ctrl.local_budgets()
        ctrl.finish(True)
    assert len(send) == 2
    assert 0 <= send[0][1]["sequence"] < send[1][1]["sequence"]
    for event, payload, sid in send:
        assert event == "t8.tela.resources" and sid == "initiator"
        assert (payload["prompt_id"], payload["node_id"]) == ("public-prompt-id", "4")
        assert not set(payload).intersection(["prompt", "api_key", "path", "models", "server"])


def test_resource_input_does_not_hide_error_or_send_engine_secrets(memory, monkeypatch):
    def fail(*args, **kwargs):
        kwargs["resources"].local_budgets(8192)
        raise RuntimeError("real engine error")
    monkeypatch.setattr(local, "render", fail)
    with pytest.raises(RuntimeError, match="real engine error"):
        nodes.MiniMaxH3TelaVideoT8.execute("tela_local", prompt="private", model="other.safetensors",
                                          width=896, height=512, frames=73, seed=123)
    assert memory.events[-1]["phase"] == "failed"
    assert "private" not in str(memory.events) and "other.safetensors" not in str(memory.events)


def test_service_budget_is_only_a_startup_hint(memory, service):
    report = job(vram_mb=8192, ram_mb=65536)
    assert report["suggested_startup_args"] == ["--vram-budget", "8192mb", "--ram-budget", "65536mb"]
    assert "effective_vram_mb" not in report
    assert service.submitted == [{"prompt": "a"}]


def test_ambiguous_service_device_cannot_evict_local_models(memory, monkeypatch):
    memory.free = 2560
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(tr, "_nvml", lambda: None)
    s = tr.Session(nodes.SERVICE, tr.Policy(policy="release"))
    s.service_start({"vram_loaded": False})
    assert not memory.calls and s.report["cleanup"] == "no_matching_device"


def test_cancel_during_probe_does_not_unload_or_start_worker(memory, cli, monkeypatch):
    calls = []
    def check():
        if calls:
            raise InterruptedError("stopped while checking")
    def fake(*a, **kwargs):
        calls.append("version")
        return {}
    monkeypatch.setattr(local, "_render_settings", fake)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("worker was launched"))
    with pytest.raises(InterruptedError, match="stopped while checking"):
        local.render(None, timeout=3, interrupt=check, progress=lambda p: None, resources=session(policy="release"))
    assert memory.calls == [] and memory.events[0]["phase"] == "checking"


@pytest.mark.parametrize("counter", ["jobs_in_progress", "jobs_queued"])
def test_busy_service_does_not_evict_local_models_before_our_job(memory, counter):
    memory.free = 128
    s = tr.Session(nodes.SERVICE)
    s.service_start({"vram_loaded": False, counter: 1})
    assert not memory.calls and s.report["service_busy"]
    assert memory.events[-1]["phase"] == "queued"


def test_cancel_during_reference_write_precedes_even_forced_cleanup(memory, cli, monkeypatch):
    # The callback is set only after a real temporary file has been written.
    recipe = SimpleNamespace(fields={"model": "x", "prompt": "test"}, media=(), quant=(), loras=())
    written = []
    original = local.Path.write_bytes

    def write(path, content):
        n = original(path, content)
        if path.name == "prompt.txt":
            written.append(path)
        return n

    def check():
        if written:
            raise InterruptedError("cancel after writing")

    monkeypatch.setattr(local.Path, "write_bytes", write)
    monkeypatch.setattr(local, "_render_settings", lambda *args: {})
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("unexpected render"))
    with pytest.raises(InterruptedError, match="after writing"):
        local.render(recipe, timeout=10, interrupt=check, progress=lambda p: None, resources=session(policy="release"))
    assert memory.calls == []
    assert len(written) == 1 and not written[0].parent.exists()


def test_cold_version_cancellation_reaps_only_the_probe(monkeypatch, tmp_path):
    import sys

    children = []
    popen = subprocess.Popen
    def launch(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    def check():
        if children:
            raise InterruptedError("cancel probe")

    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(InterruptedError, match="cancel probe"):
        local._run_version([sys.executable, "-I", "-S", "-c", "import time; time.sleep(15)"],
                           cwd=tmp_path, timeout=30, interrupt=check)
    assert len(children) == 1 and children[0].poll() is not None and children[0].returncode != 0


@pytest.mark.parametrize("case", ["rejected", "ambiguous", "restart", "other", "busy", "accepted"])
def test_rejected_submission_preserves_only_verified_idle_plan(memory, service, case):
    service.healthy["instance_id"] = "one"
    assert job("delayed", idle_seconds=1)["service_release"] == "scheduled"
    service.rejection = 500 if case == "ambiguous" else 400
    with pytest.raises(TelaError, match=f"HTTP {service.rejection}"):
        job("delayed", idle_seconds=1)
    if case == "restart":
        service.healthy["instance_id"] = "two"
    if case == "other":
        service.healthy["renders"] += 1
    if case == "busy":
        service.healthy["jobs_in_progress"] = 1
    if case == "accepted":
        service.rejection = None
        job()
    assert service.unloaded.wait(4 if case == "rejected" else 1.2) == (case == "rejected")
    assert service.calls.count(("POST", "/free")) == int(case == "rejected")
    assert service.calls.count(("DELETE", "/v1/videos/vid_12")) == 1 + int(case == "accepted")


def test_full_progress_follows_owned_cleanup_and_exact_utf8(memory, service):
    from h3_audio_t8_pkg.h3_t8.tela_client import _payload_bytes
    payload = {"prompt":"切到街景 🎬", "refs":["data:image/png;base64,AAAA"],"negative":"换行\n"}
    assert _payload_bytes(payload) == json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    with pytest.raises(ValueError):
        _payload_bytes({"bad": float("nan")})
    marks = []
    def progress(percent):
        if percent == 100:
            assert ("DELETE", "/v1/videos/vid_12") in service.calls
            assert ("POST", "/free") in service.calls
        marks.append(percent)
    resources = tr.Session(nodes.SERVICE, tr.Policy(service_after="immediate"))
    _, report = TelaClient(resources=resources).render(payload, lambda raw: (raw, {}), progress)
    assert service.submitted == [payload]
    assert marks[-1] == 100 and marks.count(100) == 1
    assert 0 <= report["cleanup_s"] <= report["elapsed_s"]
    phases = [e["phase"] for e in memory.events]
    assert phases[-4:] == ["submitting", "receiving", "verifying", "cleanup"]

def test_decoded_counters_not_untrusted_fields_or_request_counts_in_events(memory):
    job = tr.Session(nodes.LOCAL)
    job.decoded({"width": 1120, "height": 640, "frames": 73, "steps": 9,
                 "prompt": "private prompt", "timing": {"warnings": ["private path"]}})
    job.finish(True)
    last = memory.events[-1]
    assert last["phase"] == "done"
    assert (last["width"], last["height"], last["frames"], last["timing_warning"]) == (1120, 640, 73, True)
    assert "steps" not in last and "private" not in json.dumps(last)
    assert "frames" not in job.report["after"]
    job.finish(False)
    assert "width" not in memory.events[-1] and "timing_warning" not in memory.events[-1]
