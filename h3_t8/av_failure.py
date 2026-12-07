"""Attach the first AV failure phase without changing the exception or recovery."""

from __future__ import annotations

from contextlib import contextmanager
import errno
import json
import logging
import os
import sys


SCHEMA = "t8.h3.av_failure.v1"
EVENT = "t8.h3.av_failure"
_RECORD = "_t8_av_failure"
_HINT = "_t8_av_failure_hint"
_PROCESS = "_t8_ffmpeg_failure"
_log = logging.getLogger(__name__)

STAGES = {
    "preflight", "latent_input", "video_vae", "video_vae_output",
    "audio_vae", "audio_vae_output", "output_path", "delivery_input",
    "temporary_workspace", "encode_video", "verify_video", "write_audio",
    "mux_av", "verify_av", "publish_av", "cleanup",
}
_MODEL_STAGES = {"video_vae", "audio_vae"}
_DISK_ERRNOS = {errno.ENOSPC, getattr(errno, "EDQUOT", -1)}
_DISK_WINERRORS = {39, 112}
_DISK_STDERR = ("no space left on device", "there is not enough space on the disk",
                "disk quota exceeded", "the disk is full")


def error_hint(error, code, *, file=None, component=None):
    """Give an existing exception an explicit diagnosis at the point that knows it."""
    setattr(error, _HINT, (code, file, component))
    return error


def process_error(message, *, returncode, operation, attempts, stderr_tail):
    error = RuntimeError(message)
    setattr(error, _PROCESS, {
        "operation": operation, "returncode": returncode, "attempts": attempts, "stderr_tail": stderr_tail,
    })
    return error


def _actual_path(value):
    if isinstance(value, (str, os.PathLike)) and value:
        return os.fspath(value)
    return None


def vae_file(vae):
    """Prefer Core's disk-backed factory evidence, never invent a model name."""
    info = getattr(getattr(vae, "patcher", None), "cached_patcher_init", None)
    if isinstance(info, (tuple, list)) and len(info) >= 2:
        factory, args = info[:2]
        if (getattr(factory, "__module__", None) == "comfy.sd"
                and getattr(factory, "__name__", None) in {"load_vae_patcher", "load_checkpoint_vae_patcher"}
                and isinstance(args, (tuple, list)) and args):
            return _actual_path(args[0])
    return None


def _explicit_causes(error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        yield error
        error = error.__cause__


def _code(error, stage, fallback):
    torch = sys.modules.get("torch")
    oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    accelerator_type = getattr(torch, "AcceleratorError", None)
    for item in _explicit_causes(error):
        if isinstance(item, OSError) and (
            item.errno in _DISK_ERRNOS or getattr(item, "winerror", None) in _DISK_WINERRORS
        ):
            return "disk_full", item
        if isinstance(oom_type, type) and isinstance(item, oom_type):
            return "cuda_oom", item
        # Do not classify arbitrary RuntimeErrors or text mentioning "memory".
        if (isinstance(accelerator_type, type) and accelerator_type is not RuntimeError
                and isinstance(item, accelerator_type) and getattr(item, "error_code", None) == 2):
            return "accelerator_oom", item
        hint = getattr(item, _HINT, None)
        if hint is not None:
            return hint[0], item
        child = getattr(item, _PROCESS, None)
        if child is not None:
            if any(word in child["stderr_tail"].lower() for word in _DISK_STDERR):
                return "disk_full", item
            return fallback, item
        if isinstance(item, ModuleNotFoundError):
            return "component_missing", item
        if isinstance(item, FileNotFoundError):
            name = _actual_path(getattr(item, "filename", None))
            is_model_file = name and name.lower().endswith((".safetensors", ".ckpt", ".pth", ".pt", ".gguf"))
            return ("model_file_missing" if stage in _MODEL_STAGES and is_model_file else "file_missing"), item
        if isinstance(item, PermissionError):
            return "permission_denied", item
        if isinstance(item, FileExistsError):
            return "output_exists", item
    return fallback, error


def get_failure(error):
    """The same record is kept while the exception unwinds through outer phases."""
    return getattr(error, _RECORD, None)


def _notify_own_client(record):
    """Optional frontend summary, no local path, input, traceback or stderr."""
    try:
        from comfy_execution.utils import get_executing_context
        from server import PromptServer

        context = get_executing_context()
        server = getattr(PromptServer, "instance", None)
        sid = getattr(server, "client_id", None)
        if not context or not isinstance(sid, str) or not sid:
            return  # Without an owning websocket, do not broadcast.
        prompt_id, node_id = str(context.prompt_id), str(context.node_id)
        if not all(0 < len(value) <= 128 for value in (prompt_id, node_id)):
            return
        server.send_sync(EVENT, {
            "schema": SCHEMA, "prompt_id": prompt_id, "node_id": node_id,
            "stage": record["stage"], "code": record["code"], "status": "failed",
            "automatic_retry": False,
        }, sid)
    except Exception:
        # The optional transport must not replace or swallow the production error.
        return


def _record(error, stage, fallback, file, target, component):
    if get_failure(error) is not None:
        return
    code, cause = _code(error, stage, fallback)
    hint = getattr(cause, _HINT, (None, None, None))
    actual_file = _actual_path(getattr(cause, "filename", None)) or _actual_path(hint[1])
    if actual_file is None and file is not None:
        try:
            actual_file = _actual_path(file() if callable(file) else file)
        except Exception:
            # An unknown/custom loader must not hide the actual execution error.
            actual_file = None
    record = {
        "schema": SCHEMA, "status": "failed", "stage": stage, "code": code,
        "component": hint[2] or component, "file": actual_file, "target": _actual_path(target),
        "original_type": f"{type(error).__module__}.{type(error).__qualname__}",
        "original_message": str(error), "errno": getattr(cause, "errno", None),
        "winerror": getattr(cause, "winerror", None), "process": getattr(cause, _PROCESS, None),
        "automatic_retry": False, "precision_changed": False, "window_changed": False,
    }
    if cause is not error:
        record["explicit_cause"] = {"type": type(cause).__qualname__, "message": str(cause)}
    setattr(error, _RECORD, record)
    if callable(getattr(error, "add_note", None)):
        error.add_note(f"H3 AV: {stage} / {code} (details in the T8 AV failure server log)")
    _log.error("T8 AV failure %s", json.dumps(record, ensure_ascii=False, default=str))
    _notify_own_client(record)


@contextmanager
def failure_boundary(stage, fallback, *, file=None, target=None, component=None):
    if stage not in STAGES:
        raise ValueError(f"Unknown AV diagnostics phase: {stage}")
    try:
        yield
    except Exception as error:
        try:
            _record(error, stage, fallback, file, target, component)
        except Exception:
            # A reporter or model-provided metadata accessor may itself fail.
            # Keep the original exception object/type/arguments/traceback.
            pass
        raise


def cleanup_note(error, cleanup, path):
    """Never mask the primary error with cleanup; use a warning on valid output."""
    text = f"Temporary cleanup failed: {path}: {type(cleanup).__name__}: {cleanup}"
    try:
        if error is not None and callable(getattr(error, "add_note", None)):
            error.add_note(text)
        _log.warning("%s", text)
    except Exception:
        pass
    return text
