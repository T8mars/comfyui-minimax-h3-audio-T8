"""Optional Triton import and runtime backend selection."""

import os

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def triton_disabled() -> bool:
    return os.environ.get("MOBACK_DISABLE_TRITON", "").strip().lower() in ("1", "true", "yes")


def use_triton(tensor=None) -> bool:
    if not HAS_TRITON or triton_disabled():
        return False
    if tensor is not None and not tensor.is_cuda:
        return False
    return True
