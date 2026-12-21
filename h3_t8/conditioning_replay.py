"""Explicit, local-only replay for a fixed H3 conditioning recipe (data only).

The caller must bind the complete recipe, ordered sources and actual encoder,
weight and runtime identities. No pickling or automatic directory search.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import torch


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _identity(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Expected complete recipe SHA-256")
    return value


def _tensor_id(x):
    if x.is_floating_point() and not bool(torch.isfinite(x).all()):
        raise ValueError("Nonfinite conditioning")
    return [str(x.dtype), list(x.shape), _hash(x.reshape(-1).view(torch.uint8).numpy())]


def save_positive(path, positive, *, identity):
    from safetensors.torch import save_file
    values = {}

    def pack(v):
        if isinstance(v, torch.Tensor):
            # A view into a shared encoder or GPU backing store is not portable.
            if v.layout != torch.strided or v.is_nested or v.is_quantized:
                raise ValueError("Unsupported tensor layout for conditioning replay")
            x = v.detach().to(device="cpu", copy=True).contiguous()
            key = str(len(values))
            values[key] = x
            return ["tensor", key, _tensor_id(x)]
        if type(v) in (list, tuple):
            return [type(v).__name__, [pack(u) for u in v]]
        if type(v) is dict and all(type(k) is str for k in v):
            return ["dict", [[k, pack(u)] for k, u in v.items()]]
        if v is None or type(v) in (int, str, float, bool):
            return ["value", v]
        raise ValueError(f"Unsupported conditioning member: {type(v).__name__}")

    path = Path(path)
    tree = pack(positive)
    if not values:
        raise ValueError("No tensor conditioning to save")
    manifest = _json({"version": 1, "identity": _identity(identity), "tree": tree})
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".cond-")
    os.close(fd)
    try:
        save_file(values, tmp, metadata={"recipe": manifest, "checksum": _hash(manifest.encode())})
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load_positive(path, *, identity):
    from safetensors import safe_open
    identity = _identity(identity)
    used = set()
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        raw = meta.get("recipe")
        if not raw or _hash(raw.encode()) != meta.get("checksum"):
            raise ValueError("Invalid conditioning manifest")
        recipe = json.loads(raw)
        if recipe["version"] != 1 or recipe["identity"] != identity:
            raise ValueError("Conditioning recipe mismatch; encode again")

        def unpack(item):
            kind = item[0]
            if kind == "tensor":
                _, key, info = item
                if key in used:
                    raise ValueError("Duplicate tensor reference")
                used.add(key)
                # Detach from the file mapping (especially on Windows).
                x = f.get_tensor(key).clone()
                if _tensor_id(x) != info:
                    raise ValueError("Invalid conditioning tensor")
                return x
            _, body = item
            if kind == "list":
                return [unpack(x) for x in body]
            if kind == "tuple":
                return tuple(unpack(x) for x in body)
            if kind == "dict":
                obj = {}
                for k, v in body:
                    if type(k) is not str or k in obj:
                        raise ValueError("Invalid conditioning field")
                    obj[k] = unpack(v)
                return obj
            if kind == "value" and (body is None or type(body) in (bool, str, int)
                                    or (type(body) is float and math.isfinite(body))):
                return body
            raise ValueError("Unsupported conditioning entry")

        positive = unpack(recipe["tree"])
        if not used or used != set(f.keys()):
            raise ValueError("Incomplete conditioning manifest")
        return positive
