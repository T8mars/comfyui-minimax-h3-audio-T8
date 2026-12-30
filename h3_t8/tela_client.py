"""Opt-in local Tela transport. No downloads, launcher, global cleanup or fallback."""
from __future__ import annotations

import http.client
from io import BytesIO
import json
import logging
import math
import os
import re
import socket
import time
import threading
import weakref
from typing import Callable

log = logging.getLogger(__name__)


_REF_UPGRADE = (
    "Tela #562：原版 0.6.1 的 HTTP 服务读取参考图或视频会发生锁冲突。"
    "请使用官方 0.6.3（0.6.2 起已修复），停止旧服务，用新版完整目录重启 tela serve，"
    "检查 health.version；只改 T8_TELA_EXE 不更新服务。也可手动选 tela_local，见 docs/TELA.md。"
)


def _reference_warning(state):
    # A backport may still identify itself as stock. Do not gate the job on version alone.
    if state.get("version") in ("0.6.1", "v0.6.1"):
        return _REF_UPGRADE + "已回移修复的版本可继续使用。"
    return None


class TelaError(RuntimeError):
    """A transport or job error. Never includes request headers or media."""


class _Rejected(TelaError):
    """The video endpoint explicitly rejected the input before admission."""


def _payload_bytes(payload):
    # Emit each JSON token as UTF-8 rather than building a single multi-byte
    # Unicode string containing every ASCII base64 reference. Same wire bytes,
    # even for a runner which expects literal UTF-8 rather than surrogate pairs.
    encoder = json.JSONEncoder(allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    stream = BytesIO()
    for part in encoder.iterencode(payload):
        stream.write(part.encode("utf-8"))
    return stream.getvalue()


def _finite(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _safe(value, secret):
    if isinstance(value, dict):
        return {_safe(k, secret): _safe(v, secret) for k, v in value.items()}
    if isinstance(value, list):
        return [_safe(v, secret) for v in value]
    if isinstance(value, str):
        if secret:
            value = value.replace(secret, "[redacted]")
        return re.sub(r"data:[^\s]+", "[media]", value, flags=re.IGNORECASE)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _message(body, secret):
    details = body.get("error") if isinstance(body, dict) else None
    message = details.get("message") if isinstance(details, dict) else details
    if not isinstance(message, str):
        return "未返回错误详情"
    ledger_failure = "cannot upgrade shared ledger gate" in message.lower()
    if secret:
        message = message.replace(secret, "[redacted]")
    message = re.sub(r"data:[^\s]+|[a-zA-Z0-9+/=]{80,}", "[media]", message, flags=re.IGNORECASE)
    detail = " ".join(message.split())[:400]
    if ledger_failure:
        detail += "；" + _REF_UPGRADE + "未自动重试。"
    return detail


def _parse(raw):
    try:
        d = json.loads(raw)
    except (ValueError, UnicodeError):
        d = None
    if not isinstance(d, dict):
        raise TelaError("服务未返回 Tela JSON 对象；请检查本机端口。")
    return d


def _select(d, names, secret):
    # Only keys in our static schema are trusted. Redacting those keys as well as
    # values used to turn "ready" into e.g. "re[redacted]dy" for a short key.
    return {key: _safe(d[key], secret) for key in names.split() if key in d}


_gate_lock = threading.Lock()
_gates = weakref.WeakValueDictionary()


class _IdleGate:
    """Per loopback endpoint. No timer unless explicitly requested for a completed job."""

    def __init__(self):
        self.lock = threading.Lock()
        self.latest = self.timer = self.pending = None

    @classmethod
    def begin(cls, port):
        with _gate_lock:
            gate = _gates.setdefault(port, cls())
        with gate.lock:
            if gate.timer is not None:
                gate.timer.cancel()
                gate.timer = None
            previous, gate.pending = gate.pending, None
            gate.latest = object()
            return gate, gate.latest, previous

    def _schedule(self, ticket, port, key, initial, seconds):
        def later():
            result = self._free(ticket, port, key, initial)
            log.info("Tela on port %d: delayed release = %s", port, result)

        with self.lock:
            if self.latest is not ticket:
                return "superseded"
            self.pending = (port, key, initial, seconds)
            self.timer = threading.Timer(seconds, later)
            self.timer.daemon = True
            self.timer.start()
            return "scheduled"

    def rejected(self, ticket, previous, owner, state):
        # Only a definite rejection can restore an older, explicitly authorized
        # release. An ambiguous timeout, a newer ticket or a busy service cannot.
        if previous is not None:
            port, key, initial, _ = previous
            if (key and port == owner.port and key == owner._key
                    and _idle(state) and _same_render(initial, state)):
                self._schedule(ticket, *previous)

    def finish(self, ticket, owner, initial, removed):
        res = owner.resources
        mode = res.policy.service_after
        if mode == "inherit":
            return "inherited"
        if not removed or not owner._key or not _idle(initial):
            return "skipped_unconfirmed"
        if mode == "immediate":
            return self._free(ticket, owner.port, owner._key, initial)

        seconds = res.policy.idle_seconds
        res.report["idle_seconds"] = seconds
        return self._schedule(ticket, owner.port, owner._key, initial, seconds)

    def _free(self, ticket, port, key, initial):
        # Do not replay the prompt's interrupt check after it has ended. A new job
        # cancels the old ticket even if the timer was already checking health.
        try:
            client = TelaClient()
            if port != client.port or key != client._key:
                return "skipped_changed_service"
            with self.lock:
                if self.latest is not ticket:
                    return "superseded"
            state = client.health()
            if not _idle(state) or not _same_render(initial, state):
                return "skipped_busy_or_changed"
            if not state["vram_loaded"]:
                return "already_idle"
            with self.lock:
                if self.latest is not ticket:
                    return "superseded"
                self.pending = None
                reply = client._call("POST", "/free")
            if reply.get("ok") is True:
                after = client.health()
                if _idle(after) and _same_render(initial, after) and not after["vram_loaded"]:
                    return "released"
            return "unconfirmed"
        except Exception:
            return "unconfirmed"
        finally:
            with self.lock:
                if self.latest is ticket:
                    self.timer = self.pending = None


def _idle(state):
    return (state.get("ready") is True and type(state.get("vram_loaded")) is bool
            and all(type(state.get(k)) is int and state[k] == 0 for k in ("jobs_queued", "jobs_in_progress"))
            and type(state.get("renders")) is int and state["renders"] >= 0)


def _same_render(initial, state):
    return (state["renders"] == initial["renders"] + 1 and
            all(initial.get(k) is not None and initial[k] == state.get(k) for k in ("version", "abi_version", "gpu"))
            and all(initial.get(k) == state.get(k) for k in ("instance_id", "started_at", "pid")))


class _ResponseSocket(socket.socket):
    """Poll our direct loopback response, including header/chunk reads.

    HTTPResponse.read(n) can wait for n bytes, and a socket inactivity timeout
    alone is reset by every trickle of data. Poll below its buffered reader;
    never retry a request or let a timeout poison an in-progress makefile.
    """

    def __init__(self, deadline, interrupt):
        super().__init__(socket.AF_INET, socket.SOCK_STREAM)
        self.deadline = deadline
        self.interrupt = interrupt

    def recv_into(self, *args):
        until = min(self.deadline, time.monotonic() + 30.)
        while True:
            if self.interrupt is not None:
                self.interrupt()
            left = until - time.monotonic()
            if left <= 0:
                raise TimeoutError("Tela response timed out")
            self.settimeout(min(.2, left) if self.interrupt is not None else left)
            try:
                return super().recv_into(*args)
            except TimeoutError:
                continue  # Continue this read, not the HTTP request.


class _LoopbackConnection(http.client.HTTPConnection):
    def __init__(self, port, timeout, deadline, interrupt):
        super().__init__("127.0.0.1", port, timeout=timeout)
        self.deadline, self.interrupt = deadline, interrupt

    def connect(self):
        self.sock = _ResponseSocket(self.deadline, self.interrupt)
        self.sock.settimeout(self.timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.connect((self.host, self.port))


class TelaClient:
    """Endpoint and secret belong to the operator, never a shared graph."""

    def __init__(self, *, timeout=3600, poll=0.65, interrupt: Callable = lambda: None, resources=None):
        self.resources = resources
        port = os.getenv("T8_TELA_PORT", "8765")
        if not re.fullmatch("[0-9]{1,5}", port) or not 0 < int(port) < 65536:
            raise ValueError("T8_TELA_PORT 应是有效的本机 TCP 端口。")
        self.port = int(port)
        self._key = os.getenv("T8_TELA_API_KEY", "")
        if self._key and not re.fullmatch(r"[!-~]+", self._key):
            raise ValueError("T8_TELA_API_KEY 格式无效，请检查环境变量。")
        if not _finite(timeout) or timeout <= 0 or not _finite(poll) or poll <= 0:
            raise ValueError("timeout and poll must be finite and positive")
        self.timeout, self.poll, self.interrupt = timeout, poll, interrupt

    def _check(self, deadline):
        self.interrupt()
        left = deadline - time.monotonic()
        if left <= 0:
            raise TelaError("Tela 请求超时。")
        return left

    def _call(self, method, path, *, deadline=None, body=None, content=False):
        # A new direct socket per call. No redirects, environment proxies or POST retries.
        left = self._check(deadline) if deadline is not None else 5.0
        # Read an accepted POST receipt first, so a concurrent cancel still
        # knows which single job to delete. Cleanup has its own bounded budget.
        stop = deadline if deadline is not None else time.monotonic() + left
        check = self.interrupt if deadline is not None and method == "GET" else None
        conn = _LoopbackConnection(self.port, min(left, 30.0), stop, check)
        headers = {"Accept": "video/mp4" if content else "application/json"}
        if self._key and path != "/health":
            headers["Authorization"] = "Bearer " + self._key
        if body is not None:
            headers["Content-Type"] = "application/json"
        try:
            conn.request(method, path, body, headers)
            res = conn.getresponse()
            if res.status not in (200, 201, 202):
                try:
                    error = _parse(res.read(32768))
                except TelaError:
                    error = {}
                detail = _message(error, self._key)
                hint = {401: "请检查 T8_TELA_API_KEY", 409: "服务忙或不支持在运行中取消",
                        413: "素材超过服务端的请求体限制"}.get(res.status, "")
                error_type = (_Rejected if method == "POST" and path == "/v1/videos"
                              and res.status in (400, 413, 415, 422) else TelaError)
                raise error_type(f"Tela HTTP {res.status} {method} {path} {hint}: {detail}")
            if content:
                if res.getheader("Content-Type", "").split(";")[0].lower() not in (
                        "video/mp4", "application/octet-stream"):
                    raise TelaError("下载结果不是 MP4。")
                length = res.length
                chunks = BytesIO()
                while True:
                    self._check(deadline)
                    part = res.read(1024 * 1024)
                    if not part:
                        break
                    chunks.write(part)
                if not chunks.tell() or (length is not None and chunks.tell() != length):
                    raise TelaError("Tela 成片下载不完整。")
                return chunks.getvalue()
            data = _parse(res.read())
            if check is not None:
                self._check(stop)
            return data
        except InterruptedError:
            raise
        except (OSError, http.client.HTTPException) as e:
            note = "提交状态未知，请确认服务端队列后再试。" if method == "POST" and path == "/v1/videos" else "检查 tela serve 进程。"
            if isinstance(e, TimeoutError):
                note = "请求超时；" + note
            raise TelaError(f"Tela 127.0.0.1:{self.port} {method} {path}: {type(e).__name__}；{note}") from None
        finally:
            conn.close()

    def health(self, deadline=None):
        data = self._call("GET", "/health", deadline=deadline)
        if data.get("ok") is not True or not isinstance(data.get("ready"), bool):
            raise TelaError("端口未返回有效的 Tela /health 信息。")
        return _select(data, "status ready version abi_version gpu vram_free_mb vram_total_mb "
                       "vram_loaded idle_unload_seconds jobs_queued jobs_in_progress renders residency "
                       "perf instance_id started_at pid", self._key)

    def inspect(self):
        end = time.monotonic() + self.timeout
        state = self.health(end)
        result = dict(port=self.port, health=state, models=[], authenticated_route_checked=False)
        warning = _reference_warning(state)
        if warning:
            result["reference_warning"] = warning
        if state["ready"]:
            listing = self._call("GET", "/v1/models", deadline=end).get("data")
            if not isinstance(listing, list):
                raise TelaError("Tela 没有返回可读的模型列表。")
            result.update(models=[_select(x, "id capabilities upscaler", self._key)
                                  for x in listing if isinstance(x, dict)],
                          authenticated_route_checked=True)
        return result

    def _delete(self, jid):
        try:
            response = self._call("DELETE", "/v1/videos/" + jid)
            if response.get("id") == jid and response.get("deleted") is True:
                return True
            log.warning("Tela did not confirm removal of %s", jid)
        except (TelaError, InterruptedError) as e:
            log.warning("Tela job %s may remain on the server: %s", jid, e)
        return False

    def render(self, payload, decode, progress=lambda value: None):
        started = time.monotonic()
        end = started + self.timeout
        state = self.health(end)
        if not state["ready"]:
            raise TelaError("Tela 正在加载或停止，尚未就绪，未提交任务。")
        warning = _reference_warning(state) if payload.get("refs") else None
        if warning:
            log.warning("%s", warning)
        raw = _payload_bytes(payload)
        del payload  # Do not retain a second full set of encoded references.
        self._check(end)
        phase = self.resources.phase if self.resources is not None else lambda name: None
        if self.resources is not None:
            self._check(end)
            self.resources.service_start(state)
        phase("submitting")
        self._check(end)
        gate, ticket, previous = _IdleGate.begin(self.port)
        try:
            job = self._call("POST", "/v1/videos", deadline=end, body=raw)
        except _Rejected:
            gate.rejected(ticket, previous, self, state)
            raise
        finally:
            del raw, previous
        jid = job.get("id")
        if not isinstance(jid, str) or not re.fullmatch(r"vid_[A-Za-z0-9_-]+", jid):
            raise TelaError("Tela 未返回合法任务 ID，不会重发或删除未知任务。")
        path = "/v1/videos/" + jid
        last = -1
        try:
            while True:
                self._check(end)
                if job.get("id") != jid:
                    raise TelaError("Tela 轮询任务 ID 不一致。")
                status = job.get("status")
                if status == "completed":
                    break
                if status in ("cancelled", "canceled"):
                    raise TelaError(f"Tela {jid} 已被服务取消，未自动重试。")
                if status not in ("queued", "in_progress"):
                    detail = _message(job, self._key)
                    raise TelaError(f"Tela {jid} 未完成: {detail}")
                if self.resources is not None:
                    stage = "queued" if status == "queued" else "running"
                    phase(stage)
                    self.resources.tick(stage)
                n = job.get("progress", 0)
                if _finite(n) and 0 <= n <= 100 and min(99, int(n)) > last:
                    last = min(99, int(n))
                    progress(last)
                wait = min(end, time.monotonic() + self.poll)
                while time.monotonic() < wait:
                    self._check(end)
                    time.sleep(max(0, min(0.2, wait - time.monotonic())))
                job = self._call("GET", path, deadline=end)
            phase("receiving")
            blob = self._call("GET", path + "/content", deadline=end, content=True)
            self._check(end)
            phase("verifying")
            video, info = decode(blob)
            self._check(end)
            report = dict(backend="tela", job_id=jid, engine_version=state.get("version"),
                          gpu=state.get("gpu"), elapsed_s=round(time.monotonic()-started, 4),
                          result=info, server=_select(job, "model size frames width height seconds elapsed_s tela", self._key))
            if warning:
                report["reference_warning"] = warning
        finally:
            cleanup_start = time.monotonic()
            phase("cleanup")
            # Only a job created by this execution. A rejected cancel is not success.
            removed = self._delete(jid)
        report["job_removed"] = removed
        if self.resources is not None:
            try:
                outcome = gate.finish(ticket, self, state, removed)
            except Exception:
                outcome = "unconfirmed"
            self.resources.report["service_release"] = outcome
            if outcome.startswith("skipped") or outcome == "unconfirmed":
                self.resources.warnings.append("未确认服务卸载：请检查独占服务的密钥、状态、任务计数和 /free 支持。成片已保留。")
        report["cleanup_s"] = round(time.monotonic()-cleanup_start, 4)
        report["elapsed_s"] = round(time.monotonic()-started, 4)
        progress(100)
        return video, report
