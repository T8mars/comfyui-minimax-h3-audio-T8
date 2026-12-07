"""Bind Flash original block indices to the bytes selected by its loader."""
from dataclasses import dataclass
import json
from pathlib import Path
import re


ATTACHMENT = "t8_hyperflow_flash_layout_v1"
_ROOT_BLOCK = re.compile(r"^(?:diffusion_model\.)?blocks\.(\d+)\.")
# Public upstream config, not an inference from a MODEL class or filename.
_RELEASED = {"fl2va": (6, 21, 22), "ref2va": (9,)}


@dataclass(frozen=True)
class FlashLayout:
    variant: str
    source_indices: tuple[int, ...]
    evidence: str
    revision: str | None = None

    @property
    def dropped(self):
        return tuple(sorted(set(range(50)) - set(self.source_indices)))

    def report(self):
        return {"variant": self.variant, "evidence": self.evidence, "source_revision": self.revision,
                "removed_source_blocks": list(self.dropped),
                "source_to_live": {source: live for live, source in enumerate(self.source_indices)}}


def checkpoint_layout(path):
    """Read only the safetensors index/metadata, without loading any weights."""
    if not path or Path(path).suffix.lower() != ".safetensors":
        return None
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as source:
        raw = (source.metadata() or {}).get("hyperflow")
        if not isinstance(raw, str):
            return None
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(data, dict) or data.get("format") != 1:
            return None
        variant = data.get("variant")
        if not isinstance(variant, str) or variant not in _RELEASED:
            return None
        dropped = _RELEASED[variant]
        if data.get("dropped_blocks") != list(dropped) or data.get("blocks") != 50-len(dropped):
            return None
        listed = source.keys()
        actual = {int(match[1]) for key in listed if (match := _ROOT_BLOCK.match(key))}
        has_schedule = any(k in listed for k in ("hyperflow_sigmas", "diffusion_model.hyperflow_sigmas"))
        has_factors = any(_ROOT_BLOCK.match(k) and k.endswith((".down.weight", ".up.weight")) for k in listed)
        if actual != set(range(50-len(dropped))) or not has_schedule or not has_factors:
            return None
    revision = data.get("source_revision")
    kept = tuple(i for i in range(50) if i not in dropped)
    return FlashLayout(variant, kept, "selected_safetensors_header_and_live_topology",
                       revision if isinstance(revision, str) else None)


def live_blocks(model):
    return getattr(getattr(getattr(model, "model", None), "diffusion_model", None), "blocks", ())


def attached_layout(model):
    get = getattr(model, "get_attachment", None)
    layout = get(ATTACHMENT) if callable(get) else None
    if isinstance(layout, FlashLayout) and len(layout.source_indices) == len(live_blocks(model)):
        return layout
    return None


def explicit_layout(model, removed):
    raw = removed.split(",")
    if any(not re.fullmatch(r"\s*\d+\s*", token) for token in raw):
        raise ValueError("Removed source blocks must be comma-separated integers (0–49).")
    ids = [int(token) for token in raw]
    if len(set(ids)) != len(ids) or any(not 0 <= i < 50 for i in ids):
        raise ValueError("Removed source blocks must be distinct indices in 0–49.")
    kept = tuple(i for i in range(50) if i not in ids)
    if len(kept) != len(live_blocks(model)):
        raise ValueError("The explicit original block map does not describe the live block count.")
    return FlashLayout("manual", kept, "user_declared_removed_blocks_and_live_count")
