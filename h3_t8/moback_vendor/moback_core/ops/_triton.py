"""Optional Triton import and runtime backend selection."""

from contextlib import contextmanager
from contextvars import ContextVar
import logging
import os

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


# Request-local overrides must not change another node's process environment.
_BACKEND = ContextVar("moback_attention_backend", default="auto")


@contextmanager
def scoped_attention_backend(backend: str):
    if backend not in ("auto", "pytorch", "triton"):
        raise ValueError(f"Unknown MoBack attention backend: {backend!r}")
    if backend == "triton" and not HAS_TRITON:
        logging.getLogger("ComfyUI-MoBack").warning(
            "MoBack: Triton was requested but is unavailable; using PyTorch."
        )
    token = _BACKEND.set(backend)
    try:
        yield
    finally:
        _BACKEND.reset(token)


def triton_disabled() -> bool:
    backend = _BACKEND.get()
    if backend != "auto":
        return backend == "pytorch"
    return os.environ.get("MOBACK_DISABLE_TRITON", "").strip().lower() in ("1", "true", "yes")


def use_triton(tensor=None) -> bool:
    if not HAS_TRITON or triton_disabled():
        return False
    if tensor is not None and not tensor.is_cuda:
        return False
    return True
