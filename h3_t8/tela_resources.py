"""Resource decisions for a separate Tela process. No CUDA context is created here."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import count
import os
import sys
import threading
import time

_MIB = 1 << 20
MAX_IDLE = min(2147483647, int(threading.TIMEOUT_MAX))


@dataclass(frozen=True)
class Policy:
    policy: str = "auto"
    vram_mb: int = 0
    ram_mb: int = 0
    reserve_mb: int = 1536
    service_after: str = "inherit"
    idle_seconds: int = 90
    monitor: bool = True

    def __post_init__(self):
        if self.policy not in ("auto", "fixed", "release", "off"):
            raise ValueError("未知 Tela 资源策略。")
        if self.service_after not in ("inherit", "immediate", "delayed"):
            raise ValueError("未知 Tela 服务卸载策略。")
        for name in ("vram_mb", "ram_mb", "reserve_mb", "idle_seconds"):
            n = getattr(self, name)
            lo, hi = (1, MAX_IDLE) if name == "idle_seconds" else (0, 2147483647)
            if type(n) is not int or not lo <= n <= hi:
                raise ValueError(f"Tela {name} 应为有效整数。")
        if type(self.monitor) is not bool:
            raise ValueError("Tela monitor 应为布尔值。")


def _device():
    # Never initialise an extra GPU, guess another card or target all devices.
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return None
    from comfy import model_management as mm

    dev = mm.get_torch_device()
    if dev.type == "cuda" and torch.cuda.device_count() == 1 and dev.index in (None, 0):
        return dev
    return None


def _nvml():
    import pynvml as nv

    nv.nvmlInit()
    try:
        if nv.nvmlDeviceGetCount() != 1:
            return None
        mem = nv.nvmlDeviceGetMemoryInfo(nv.nvmlDeviceGetHandleByIndex(0))
        return mem.free, mem.total
    finally:
        nv.nvmlShutdown()


def snapshot():
    """Device-wide, driver-free MiB, NOT torch's free + reserved cache or per-process VRAM."""
    out = {}
    try:
        import psutil
        out["ram_available_mb"] = psutil.virtual_memory().available // _MIB
    except Exception:
        pass
    try:
        dev = _device()
        mem = sys.modules["torch"].cuda.mem_get_info(dev) if dev is not None else _nvml()
        if mem is not None and 0 <= mem[0] <= mem[1] and mem[1] >= _MIB:
            out.update(vram_free_mb=mem[0] // _MIB, vram_total_mb=mem[1] // _MIB)
    except Exception:
        # Optional telemetry is not a reason to reject a job or assume free memory.
        pass
    return out


# Websocket scheduling can reorder notifications from worker threads.
# Process-local only: no project/session data or client identifier in this counter.
_event_sequence = count()


def _sender():
    try:
        from comfy_execution.utils import get_executing_context
        from server import PromptServer
        ctx = get_executing_context()
        srv = getattr(PromptServer, "instance", None)
        if not ctx or not srv or not srv.client_id:
            return None
        sid = srv.client_id
        ids = {"prompt_id": str(ctx.prompt_id), "node_id": str(ctx.node_id)}
        if all(1 <= len(v) <= 128 for v in ids.values()):
            return lambda data: srv.send_sync(
                "t8.tela.resources", {**ids, **data, "sequence": next(_event_sequence)}, sid,
            )
    except Exception:
        pass
    return None


def _same_host_gpu():
    # A service does not inherit the Comfy process's device mask. Never evict
    # models on an assumed physical device if that mapping is ambiguous.
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        return True
    try:
        return _nvml() is not None
    except Exception:
        return False


class Session:
    """One prompt, no shared mutable budgets or per-frame queries."""

    def __init__(self, backend, policy=None):
        self.policy = p = policy or Policy()
        self.backend = backend
        self.started = time.monotonic()
        self.next_sample = self.started
        self.send = _sender() if p.monitor else None
        self.report = dict(policy=p.policy, reserve_mb=p.reserve_mb, cleanup="none",
                           requested_vram_mb=p.vram_mb, requested_ram_mb=p.ram_mb)
        self.warnings = []
        self._last_phase = None
        self._last_sample = {}
        self._decoded = {}

    def _emit(self, phase, data):
        self._last_phase, self._last_sample = phase, data
        if "vram_total_mb" in data and "vram_free_mb" in data:
            used = data["vram_total_mb"] - data["vram_free_mb"]
            self.report["device_peak_sample_mb"] = max(used, self.report.get("device_peak_sample_mb", 0))
        if self.send is not None:
            try:
                self.send(dict(phase=phase, backend=self.backend, elapsed_s=round(time.monotonic()-self.started, 2),
                               release=self.report.get("service_release"),
                               server_budget=self.backend == "tela_service" and bool(self.policy.vram_mb or self.policy.ram_mb),
                               effective_vram_mb=self.report.get("effective_vram_mb"), **data))
            except Exception:
                self.send = None  # E.g. a disconnected browser cannot cancel a render.

    def phase(self, name):
        """Show a phase change immediately; don't run hardware probes per event."""
        if self.policy.monitor and name != self._last_phase:
            self._emit(name, self._last_sample)

    def tick(self, phase="running"):
        if self.policy.monitor and time.monotonic() >= self.next_sample:
            self.next_sample = time.monotonic() + 1.
            self._emit(phase, snapshot())

    def decoded(self, info):
        # Only counters read back from the output, not prompts, file paths,
        # models, requested step counts or untrusted service messages.
        if not isinstance(info, dict):
            return
        self._decoded = {name: info[name] for name in ("width", "height", "frames")
                         if type(info.get(name)) is int and info[name] > 0}
        timing = info.get("timing")
        if isinstance(timing, dict) and timing.get("warnings"):
            self._decoded["timing_warning"] = True

    def finish(self, ok):
        self.report["elapsed_s"] = round(time.monotonic()-self.started, 4)
        if self.policy.monitor:
            data = snapshot()
            self.report["after"] = data
            self._emit("done" if ok else "failed", {**data, **self._decoded} if ok else data)
        if self.warnings:
            self.report["warnings"] = self.warnings

    def _prepare(self, target, *, keep=False):
        p = self.policy
        self.report["target_free_mb"] = target
        if p.policy == "off" and not p.monitor:
            return {}
        data = self.report["before"] = snapshot()
        free = data.get("vram_free_mb")
        force = p.policy == "release"
        if p.policy == "off" or (not force and (keep or (free is not None and free >= target))):
            return data
        if free is None and not force:
            self.warnings.append("无法确认空闲显存，未自动卸载或调整显存预算。")
            return data
        try:
            dev = _device()
            if dev is None or (self.backend == "tela_service" and not _same_host_gpu()):
                self.report["cleanup"] = "no_matching_device"
                if force:
                    self.warnings.append("无法确认 Tela 与 ComfyUI 使用同一张显卡，未执行主动卸载。")
                return data
            from comfy import model_management as mm
            self._emit("reclaim", data)
            if not force:
                mm.soft_empty_cache()
                data = snapshot()
                self.report["cleanup"] = "cache"
            if force or data.get("vram_free_mb", target) < target:
                # Comfy expects the TOTAL free bytes required, not just the shortfall.
                mm.free_memory(1 << 60 if force else target * _MIB, dev)
                mm.soft_empty_cache()
                self.report["cleanup"] = "release" if force else "pressure"
                data = snapshot()
        except Exception:
            self.report["cleanup"] = "unavailable"
            self.warnings.append("当前 ComfyUI 无法按设备回收显存；依照可测余量继续。")
            data = snapshot()
        if free is not None and "vram_free_mb" not in data:
            self.warnings.append("回收后无法复测显存；不使用过期读数调整本次预算。")
        self.report["after_cleanup"] = data
        return data

    def local_budgets(self, vram=0, ram=0):
        p = self.policy
        vram, ram = p.vram_mb or int(vram or 0), p.ram_mb or int(ram or 0)
        self.report.update(configured_vram_mb=vram, configured_ram_mb=ram)
        inherit = not vram and bool(os.environ.get("TELA_VRAM_BUDGET"))
        # No configured cap: avoid replacing a native engine default on the fast path.
        target = (vram or 8192) + p.reserve_mb
        data = self._prepare(target, keep=inherit)
        available = data.get("vram_free_mb")
        if p.policy in ("auto", "release") and not inherit and available is not None and available < target:
            headroom = available - p.reserve_mb
            if headroom > 0:
                vram = headroom
            elif available > 0:
                vram = min(vram or available, max(1, available // 2))
                self.warnings.append("可用显存不足以预留指定空间，已临时按不超过一半的余量请求，可能显存不足。")
            else:
                self.warnings.append("未测得可用显存；0 不是有效的显存上限，已保留原设置，可能显存不足。")
        if ram and (host := data.get("ram_available_mb")) is not None and host < ram:
            if host > 0 and p.policy in ("auto", "release"):
                ram = host
            else:
                self.warnings.append("本机可用内存低于请求预算。")
        if p.service_after != "inherit":
            self.warnings.append("本地直跑任务结束即退出；服务卸载选项不适用。")
        self.report.update(effective_vram_mb=vram or None, effective_ram_mb=ram or None)
        self._emit("starting", data)
        self.next_sample = time.monotonic() + 1.
        return vram, ram

    def service_start(self, state):
        p = self.policy
        warm = state.get("vram_loaded") is True
        self.report.update(budget_source="service_startup", service_after=p.service_after,
                           service_warm=state.get("vram_loaded"), server_idle_seconds=state.get("idle_unload_seconds"))
        if p.vram_mb or p.ram_mb:
            self.report["suggested_startup_args"] = [
                arg for flag, amount in (("--vram-budget", p.vram_mb), ("--ram-budget", p.ram_mb))
                if amount for arg in (flag, f"{amount}mb")]
            self.warnings.append("常驻服务仅在启动时设置 --vram-budget / --ram-budget；未将预算发送给运行中的服务。")
        # The service can be shared. Queueing behind another render should not
        # evict local Comfy models based on the other job's transient peak.
        busy = any(type(state.get(k)) is int and state[k] > 0
                   for k in ("jobs_queued", "jobs_in_progress"))
        self.report["service_busy"] = busy
        data = self._prepare(p.reserve_mb + (0 if warm else 8192), keep=busy)
        self._emit("queued" if busy else "warm" if warm else "starting", data)
        self.next_sample = time.monotonic() + 1.
