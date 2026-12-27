"""Read-only, opt-in checks of ComfyUI selectors, independent of load and sampling."""
from __future__ import annotations

import os

import folder_paths


def check_model_references(items):
    """Resolve saved *relative* selectors against Core, without opening a weight.

    A menu entry can point at a dangling symlink. Resolve again on every check.
    Only paths from Core's own inventory may be looked up; a same-name match
    elsewhere is a hint, not evidence that the contents are equivalent.
    """
    categories = {"diffusion_models", "vae", "clip", "loras", "latent_upscale_models", "checkpoints"}

    def safe_relative(name):
        if not isinstance(name, str) or not name or len(name) > 4096 or ":" in name or "\0" in name:
            return False
        return all(part not in ("", ".", "..") for part in name.replace("\\", "/").split("/"))

    if not isinstance(items, list) or not 0 < len(items) <= 64:
        raise ValueError("Send a batch of 1–64 saved model references")
    for item in items:
        if (not isinstance(item, dict) or set(item) != {"category", "selection"}
                or not isinstance(item["category"], str) or item["category"] not in categories
                or not safe_relative(item["selection"])):
            raise ValueError("Use a model category and its saved relative selector")

    def basename(name):
        return name.replace("\\", "/").rsplit("/", 1)[-1].casefold()

    inventory, resolved, results = {}, {}, []
    for item in items:
        folder, selected = item["category"], item["selection"]
        if folder not in inventory:
            names = inventory[folder] = {}
            for name in folder_paths.get_filename_list(folder):
                if safe_relative(name):
                    names.setdefault(basename(name), set()).add(name)
        candidates = inventory[folder].get(basename(selected), ())
        for name in candidates:
            if (folder, name) not in resolved:
                try:
                    path = folder_paths.get_full_path(folder, name)
                    resolved[folder, name] = bool(path and os.path.isfile(path))
                except OSError:
                    resolved[folder, name] = False
        found = resolved.get((folder, selected), False)
        results.append({"found": found, "listed": selected in candidates,
                        "same_name": [] if found else sorted(n for n in candidates if resolved[folder, n])})
    return {"results": results, "automatic_changes": False, "saved": False, "queued": False}
