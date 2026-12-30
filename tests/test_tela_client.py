"""Exercise the local Tela wire protocol over real ephemeral loopback sockets."""
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import threading
from types import SimpleNamespace

import av
import numpy as np
import pytest

from h3_audio_t8_pkg import tela_client
from h3_audio_t8_pkg.tela_client import TelaClient, TelaError
from h3_audio_t8_pkg.tela_media import decode_mp4

KEY = "unit-only-sample-2594191"
JID = "vid_00000012_a239837d"
JOBS = "/v1/videos"
JOB = JOBS + "/" + JID
CONTENT = JOB + "/content"
HEALTH = {"ok": True, "ready": True, "status": "ok", "version": "0.6.1", "gpu": "test"}
QUEUED = {"id": JID, "status": "queued", "progress": 0, "object": "video"}
DONE = {**QUEUED, "status": "completed", "progress": 100, "frames": 5, "size": "64x48"}
DELETED = {"id": JID, "object": "video.deleted", "deleted": True}
MEDIA = "data:image/png;base64," + "Z" * 120
ERROR = {"error": {"code": "server_error", "message": f"failed {KEY} {MEDIA}"}}


@pytest.fixture
def wire(monkeypatch):
    """Every client call must exactly match the scheduled methods, resources and order."""
    script = deque()
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle_call(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            calls.append((self.command, self.path, self.headers, body))
            if not script:
                self.send_error(404)
                return
            status, data, mime, extra = script.popleft()
            if status is None:  # disconnect after reading the entire request, no status line
                self.close_connection = True
                return
            raw = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(raw) + extra))
            if 300 <= status < 400:
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/unexpected")
            self.end_headers()
            self.wfile.write(raw)

        do_GET = do_POST = do_DELETE = handle_call

    expected = []

    def reply(method, url, data, status=200, mime="application/json", extra=0):
        expected.append((method, url))
        script.append((status, data, mime, extra))

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        monkeypatch.setenv("T8_TELA_PORT", str(server.server_port))
        monkeypatch.setenv("T8_TELA_API_KEY", KEY)
        try:
            yield SimpleNamespace(reply=reply, calls=calls, port=server.server_port)
        finally:
            server.shutdown()
            worker.join()
    assert [(method, url) for method, url, _, _ in calls] == expected
    assert not script
    assert all(path != "/free" for _, path, _, _ in calls)


def _start(wire, job=QUEUED):
    wire.reply("GET", "/health", HEALTH)
    wire.reply("POST", JOBS, job, 202)


def _render(**kwargs):
    return TelaClient(poll=0.001, **kwargs).render({"prompt": "test"}, lambda _: pytest.fail("unexpected decode"))


def _mp4():
    buf = BytesIO()
    with av.open(buf, "w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=24)
        stream.width, stream.height = 64, 48
        for i in range(5):
            pixels = np.full((48, 64, 3), i * 40, dtype=np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        out.mux(stream.encode())
    return buf.getvalue()


def test_real_mp4_progress_headers_and_exact_job_cleanup(wire, monkeypatch):
    # Do not let a proxy configured for other clients see the reference material.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    payload = {"prompt": "镜头 🎬", "refs": [{"data": MEDIA}], "size": "64x48", "frames": 5}
    _start(wire)
    for n in (2, 51, 48, 51, 100):
        wire.reply("GET", JOB, {**QUEUED, "status": "in_progress", "progress": n})
    wire.reply("GET", JOB, {**DONE, **payload, "tela": {"wall_ms": 456}})
    clip = _mp4()
    wire.reply("GET", CONTENT, clip, mime="video/mp4; codecs=avc1")
    wire.reply("DELETE", JOB, DELETED)
    progress = []

    def decode(data):
        assert data == clip and 100 not in progress
        return decode_mp4(data, expected_width=64, expected_height=48, expected_frames=5)

    video, report = TelaClient(poll=.001).render(payload, decode, progress.append)
    assert video.get_dimensions() == (64, 48)
    assert report["result"]["frames"] == 5 and report["job_removed"] is True
    assert (report["job_id"], report["backend"]) == (JID, "tela")
    assert report["server"]["tela"]["wall_ms"] == 456
    assert progress == [0, 2, 51, 99, 100]
    assert all(x not in json.dumps(report, ensure_ascii=False) for x in (KEY, MEDIA, payload["prompt"]))
    for method, path, headers, body in wire.calls:
        assert headers.get("Authorization") == (None if path == "/health" else "Bearer " + KEY)
        assert headers["Accept"] == ("video/mp4" if path == CONTENT else "application/json")
        if method == "POST":
            assert headers["Content-Type"] == "application/json"
            assert int(headers["Content-Length"]) == len(body) > len(body.decode("utf8"))
            assert json.loads(body) == payload and KEY.encode() not in body
        else:
            assert not body


def test_preflight_without_authentication_if_key_is_unset(wire, monkeypatch):
    monkeypatch.delenv("T8_TELA_API_KEY")
    wire.reply("GET", "/health", {**HEALTH, "debug": "not-for-client"})
    model = {"id": "any/custom-model", "capabilities": ["video"], "upscaler": False}
    wire.reply("GET", "/v1/models", {"object": "list", "data": [{**model, "private": 2}]})
    result = TelaClient().inspect()
    assert result["models"] == [model] and "debug" not in result["health"]
    assert result["authenticated_route_checked"] and result["port"] == wire.port
    assert all("Authorization" not in headers for _, _, headers, _ in wire.calls)


def test_loading_does_not_queue_or_enumerate_models(wire):
    for _ in range(2):
        wire.reply("GET", "/health", {**HEALTH, "ready": False})
    assert not TelaClient().inspect()["authenticated_route_checked"]
    with pytest.raises(TelaError):
        _render()


@pytest.mark.parametrize("bad", [{"ready": 1, "ok": True}, {"ok": "yes", "ready": True}, [], b"not json"])
def test_wrong_server_rejected_before_post(wire, bad):
    wire.reply("GET", "/health", bad)
    with pytest.raises(TelaError):
        _render()


@pytest.mark.parametrize("status", [None, 307, 401, 409, 413, 503])
def test_post_not_retried_or_redirected_and_error_is_redacted(wire, status, caplog):
    wire.reply("GET", "/health", HEALTH)
    wire.reply("POST", JOBS, ERROR, status)
    with pytest.raises(TelaError) as err:
        _render()
    message = str(err.value)
    assert ("POST" if status is None else f"HTTP {status}") in message
    assert KEY not in message + caplog.text and "Z" * 24 not in message + caplog.text
    assert len(wire.calls) == 2


@pytest.mark.parametrize("bad", [None, 5, "", "vid_", "../video", "vid_a/b", "vid_foo?bar", "vid_x\n"])
def test_unusable_post_id_does_not_trigger_a_delete(wire, bad):
    _start(wire, {**QUEUED, "id": bad})
    with pytest.raises(TelaError):
        _render()


@pytest.mark.parametrize("response", [
    {**DONE, "id": "vid_somebody_else"}, {"id": JID, "status": "failed", **ERROR},
    {"id": JID, "status": "unknown"}, b"not valid JSON",
])
def test_poll_failure_only_deletes_original_job(wire, response, caplog):
    _start(wire)
    wire.reply("GET", JOB, response)
    wire.reply("DELETE", JOB, DELETED)
    with pytest.raises(TelaError) as err:
        _render()
    assert KEY not in str(err.value) + caplog.text and MEDIA not in str(err.value) + caplog.text


@pytest.mark.parametrize("stage", ["poll", "download"])
def test_disconnection_after_post_does_not_resubmit_job(wire, stage):
    _start(wire, QUEUED if stage == "poll" else DONE)
    wire.reply("GET", JOB if stage == "poll" else CONTENT, None, status=None)
    wire.reply("DELETE", JOB, DELETED)
    with pytest.raises(TelaError, match="GET"):
        _render()


def test_unacknowledged_truncated_post_reply_is_never_retried(wire):
    wire.reply("GET", "/health", HEALTH)
    wire.reply("POST", JOBS, b'{"id":', status=202, extra=20)
    with pytest.raises(TelaError, match="POST"):
        _render()


@pytest.mark.parametrize("mime,raw,extra", [
    ("video/mp4", b"", 0), ("video/mp4", b"partial", 80),
    ("application/json", b"{}", 0), ("text/html", b"error", 0),
])
def test_download_requires_complete_content_and_media_type(wire, mime, raw, extra):
    _start(wire, DONE)
    wire.reply("GET", CONTENT, raw, mime=mime, extra=extra)
    wire.reply("DELETE", JOB, DELETED)
    with pytest.raises(TelaError):
        _render()

@pytest.mark.parametrize("status,response", [(200, {**DELETED, "id": "vid_other"}), (409, ERROR), (None, None)])
def test_cleanup_not_confirmed_is_not_successful_removal(wire, status, response, caplog):
    _start(wire, DONE)
    raw = b"x" * (1024 * 1024 + 1)
    wire.reply("GET", CONTENT, raw, mime="application/octet-stream")
    wire.reply("DELETE", JOB, response, status)
    movie, report = TelaClient().render({"prompt": "ok"}, lambda data: (data, {}))
    assert movie == raw and not report["job_removed"]
    assert JID in caplog.text and KEY not in caplog.text and MEDIA not in caplog.text


def test_bad_decode_is_not_overwritten_by_cleanup_conflict(wire, caplog):
    _start(wire, DONE)
    wire.reply("GET", CONTENT, b"bad mp4", mime="video/mp4")
    wire.reply("DELETE", JOB, ERROR, status=409)
    progress = []

    def fail(_):
        raise ValueError("unusable frames")

    with pytest.raises(ValueError, match="unusable frames"):
        TelaClient().render({}, fail, progress.append)
    assert 100 not in progress and "409" in caplog.text


def test_job_timeout_during_poll_wait_issues_cancel(wire, monkeypatch):
    # Only bypass the poll delay. Both POST and DELETE still use real sockets.
    clock = SimpleNamespace(now=1.0)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda seconds: setattr(clock, "now", clock.now + seconds)
    monkeypatch.setattr(tela_client, "time", clock)
    _start(wire)
    wire.reply("DELETE", JOB, DELETED)
    with pytest.raises(TelaError, match="超时"):
        TelaClient(timeout=2, poll=5).render({}, lambda _: pytest.fail("unexpected decode"))


def test_comfy_interrupt_preserved_even_if_cancel_refused(wire, caplog):
    _start(wire)
    wire.reply("DELETE", JOB, ERROR, 409)

    def interrupt():
        if len(wire.calls) >= 2:
            raise InterruptedError("local interruption")

    with pytest.raises(InterruptedError, match="local interruption"):
        _render(interrupt=interrupt)
    assert "409" in caplog.text and KEY not in caplog.text and MEDIA not in caplog.text


@pytest.mark.parametrize("port", ["", "0", "65536", "-2", "8765/path", "host:81", "8765\n"])
def test_endpoint_is_only_a_local_port(monkeypatch, port):
    monkeypatch.setenv("T8_TELA_PORT", port)
    with pytest.raises(ValueError):
        TelaClient()


def test_invalid_key_never_echoed(monkeypatch):
    monkeypatch.setenv("T8_TELA_API_KEY", KEY + "\r\n")
    with pytest.raises(ValueError) as exc:
        TelaClient()
    assert KEY not in str(exc.value)


@pytest.mark.parametrize("args", [{"timeout": -1}, {"timeout": True}, {"poll": float("nan")}, {"poll": 0}])
def test_timeout_and_poll_must_be_positive_finite_values(args):
    with pytest.raises(ValueError):
        TelaClient(**args)


def test_nested_diagnostics_do_not_echo_key_or_uploaded_reference(wire):
    _start(wire, {**DONE, "tela": {"wall_ms": 3, "diagnostics": f"token={KEY} {MEDIA}"}})
    wire.reply("GET", CONTENT, b"clip", mime="video/mp4")
    wire.reply("DELETE", JOB, DELETED)
    _, result = TelaClient().render({}, lambda data: (data, {}))
    assert KEY not in json.dumps(result) and MEDIA not in json.dumps(result)


def test_inspection_does_not_echo_key_inside_capabilities(wire):
    wire.reply("GET", "/health", HEALTH)
    wire.reply("GET", "/v1/models", {"data": [{"id": "m", "capabilities": {"debug": KEY}}]})
    assert KEY not in json.dumps(TelaClient().inspect())


def test_out_of_range_progress_does_not_abort_a_valid_job(wire):
    _start(wire, {**QUEUED, "progress": 10**350})
    wire.reply("GET", JOB, DONE)
    wire.reply("GET", CONTENT, b"clip", mime="video/mp4")
    wire.reply("DELETE", JOB, DELETED)
    values = []
    TelaClient(poll=.001).render({}, lambda data: (data, {}), values.append)
    assert values[-1] == 100 and all(0 <= p <= 100 for p in values)


@pytest.mark.parametrize("version, warn", [
    ("0.6.1", True), ("v0.6.1", True), ("0.6.1+t8.ref1", False),
    ("0.5.26", False), ("other-build", False), (None, False),
])
def test_stock_serve_warning_is_advisory(wire, version, warn):
    wire.reply("GET", "/health", dict(HEALTH, version=version))
    wire.reply("GET", "/v1/models", {"data": []})
    result = TelaClient().inspect()
    assert result["health"]["version"] == version
    assert ("reference_warning" in result) is warn
    assert result["authenticated_route_checked"]


@pytest.mark.parametrize("async_failure", [True, False])
def test_ledger_failure_keeps_reference_and_does_not_retry(wire, async_failure):
    error = {"error": {"message": "cannot upgrade shared ledger gate " + KEY + " " + MEDIA}}
    wire.reply("GET", "/health", HEALTH)
    if async_failure:
        wire.reply("POST", JOBS, QUEUED, 202)
        wire.reply("GET", JOB, dict(QUEUED, status="failed", **error))
        wire.reply("DELETE", JOB, DELETED)
    else:
        wire.reply("POST", JOBS, error, 500)
    request = {"prompt": "test", "refs": [MEDIA]}
    with pytest.raises(TelaError, match="shared ledger gate") as exc:
        TelaClient(poll=0.001).render(request, lambda _: pytest.fail("unexpected decode"))
    assert json.loads(wire.calls[1][3]) == request
    assert "docs/TELA.md" in str(exc.value) and "tela_local" in str(exc.value)
    assert KEY not in str(exc.value) and MEDIA not in str(exc.value)


@pytest.mark.parametrize("stall", ["headers", "json", "video"])
def test_cancel_during_response_does_not_wait_for_full_read_or_replay_post(monkeypatch, stall):
    # A real socket, held by the test until DELETE arrives. No wall-time
    # assertion: the synchronization events prove that we didn't wait for EOF.
    stalled = threading.Event()
    release = threading.Event()
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def serve(self):
            calls.append((self.command, self.path))
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            hold = self.command == "GET" and self.path == (CONTENT if stall == "video" else JOB)
            if self.command == "DELETE":
                release.set()
                value = DELETED
            elif self.path == "/health":
                value = HEALTH
            elif self.command == "POST":
                value = DONE if stall == "video" else QUEUED
            else:
                value = DONE
            blob = json.dumps(value).encode()
            if hold and stall == "headers":
                stalled.set()
                release.wait(8)
                return
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4" if self.path == CONTENT else "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            if hold:
                self.wfile.write(blob[:1])
                self.wfile.flush()
                stalled.set()
                release.wait(8)
            else:
                self.wfile.write(blob)

        do_GET = do_POST = do_DELETE = serve

    def check():
        if stalled.is_set():
            raise InterruptedError("owned interruption")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        monkeypatch.setenv("T8_TELA_PORT", str(httpd.server_port))
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        thread.start()
        try:
            client = TelaClient(timeout=6, poll=.01, interrupt=check)
            with pytest.raises(InterruptedError, match="owned interruption"):
                client.render({}, lambda _: pytest.fail("cancelled video must not be decoded"))
            assert release.is_set()
            assert calls == [("GET", "/health"), ("POST", JOBS),
                             ("GET", CONTENT if stall == "video" else JOB), ("DELETE", JOB)]
        finally:
            release.set()
            httpd.shutdown()
            thread.join()


def test_http_deadline_covers_successive_short_reads(monkeypatch):
    import socket
    import time

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        with tela_client._ResponseSocket(time.monotonic() + 5., None) as client:
            client.connect(listener.getsockname())
            with listener.accept()[0] as peer:
                peer.sendall(b"ab")
                assert client.recv_into(bytearray(1)) == 1
                client.deadline = time.monotonic() - 1.
                with pytest.raises(TimeoutError):
                    client.recv_into(bytearray(1))


@pytest.mark.parametrize("version, affected", [("0.6.1", True), ("v0.6.1", True), ("0.6.1+t8.ref1", False),
                                                ("0.6.2", False), ("0.6.3", False), ("custom", False)])
def test_server_version_advice_does_not_change_payload_or_block_forks(wire, version, affected):
    wire.reply("GET", "/health", dict(HEALTH, version=version))
    wire.reply("POST", JOBS, DONE, 202)
    wire.reply("GET", CONTENT, b"clip", mime="video/mp4")
    wire.reply("DELETE", JOB, DELETED)
    request = {"prompt": "text", "refs": [MEDIA, MEDIA]}
    _, result = TelaClient().render(request, lambda b: (b, {}))
    assert json.loads(wire.calls[1][3]) == request
    assert result["engine_version"] == version
    assert ("reference_warning" in result) is affected
    if affected:
        assert "#562" in result["reference_warning"] and "0.6.3" in result["reference_warning"]


def test_realistic_ledger_failure_advises_server_restart_without_reupload(wire):
    _start(wire)
    error = {"message": "0.124s cannot upgrade shared ledger gate " + MEDIA}
    wire.reply("GET", JOB, dict(QUEUED, status="failed", error=error))
    wire.reply("DELETE", JOB, DELETED)
    with pytest.raises(TelaError, match="shared ledger gate") as exc:
        TelaClient(poll=.001).render({"refs": [MEDIA]}, lambda _: pytest.fail("unexpected decode"))
    message = str(exc.value)
    assert all(s in message for s in ("#562", "0.6.3", "tela serve", "重启"))
    assert MEDIA not in message and KEY not in message


@pytest.mark.parametrize("key", ["a", "gpu", "version", "ready"])
def test_key_cannot_rename_public_health_fields(wire, monkeypatch, key):
    monkeypatch.setenv("T8_TELA_API_KEY", key)
    wire.reply("GET", "/health", dict(HEALTH, version="0.6.3", gpu="RTX", perf={"private": key}))
    wire.reply("GET", "/v1/models", {"data": []})
    view = TelaClient().inspect()
    assert view["health"]["ready"] is True and view["authenticated_route_checked"]
    assert view["health"]["version"] == "0.6.3"
    assert view["health"]["gpu"] == "RTX"
    assert key not in view["health"]["perf"].values()


def test_cancelled_service_job_is_not_a_generic_parse_failure(wire):
    _start(wire)
    wire.reply("GET", JOB, dict(QUEUED, status="cancelled"))
    wire.reply("DELETE", JOB, DELETED)
    with pytest.raises(TelaError, match="取消"):
        _render()
