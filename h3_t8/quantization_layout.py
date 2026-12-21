"""Resolve legacy H3 quantization layer names; never re-key a weight or choose an op."""
from collections import Counter
import json

_PREFIXES = ("model.diffusion_model.", "diffusion_model.")


def layer_key(name, state):
    """Prefer a literal match. Prefix aliases are safe only when unambiguous."""
    if not isinstance(name, str) or not name:
        raise ValueError("Invalid quantization layer name")
    if name + ".weight" in state:
        return name
    bare = next((name[len(p):] for p in _PREFIXES if name.startswith(p)), name)
    matches = [p + bare for p in ("", *_PREFIXES) if p + bare + ".weight" in state]
    if len(matches) != 1:
        raise ValueError(f"Quantization layer {name!r}: expected one matching weight, found {len(matches)}")
    return matches[0]


def align_legacy(layers, state):
    aligned = {}
    for name, spec in layers.items():
        key = layer_key(name, state)
        if not isinstance(spec, dict) or not isinstance(spec.get("format"), str) or not spec["format"]:
            raise ValueError(f"Invalid quantization format for {name!r}")
        if key in aligned and aligned[key] != spec:
            raise ValueError(f"Conflicting quantization aliases for {key!r}")
        aligned[key] = spec
    return aligned


def describe_quantization(header, metadata):
    """A native marker is a tensor. The header cannot tell us its value or kernel."""
    native = {k.removesuffix(".comfy_quant") for k in header if k.endswith(".comfy_quant")}
    result = {
        "native_markers": len(native),
        "native_without_exact_weight": sum(k + ".weight" not in header for k in native),
        "execution_verified": False,
        "legacy": "absent",
    }
    if "_quantization_metadata" not in metadata:
        return result
    try:
        raw = json.loads(metadata["_quantization_metadata"])
        if not isinstance(raw, dict) or not isinstance(raw.get("layers"), dict) or not raw["layers"]:
            raise ValueError("No quantization layers object")
        layers = align_legacy(raw["layers"], header)
        result.update(
            legacy="declared",
            matched_layers=len(layers),
            aliases_resolved=sum(k not in layers for k in raw["layers"]),
            overlaps_requiring_value_check=len(native.intersection(layers)),
            declared_formats=dict(Counter(v["format"] for v in layers.values())),
        )
    except (ValueError, TypeError, RecursionError) as exc:
        result.update(legacy="invalid", diagnostic=str(exc)[:512])
    return result
