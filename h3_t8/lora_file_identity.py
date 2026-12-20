"""Byte identity for Core's execution cache, deliberately separate from header hints."""
import hashlib
import os

import folder_paths


def fingerprints(names):
    # Only memoize during one ordered stack. A replacement can preserve both
    # file length and mtime, even in the same process.
    seen, result = {}, []
    try:
        for name in names:
            path = folder_paths.get_full_path_or_raise("loras", name)
            key = os.path.normcase(os.path.realpath(path))
            if key not in seen:
                digest = hashlib.sha256()
                with open(path, "rb") as stream:
                    before = os.fstat(stream.fileno())
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                        digest.update(block)
                    after = os.fstat(stream.fileno())
                current = os.stat(path)
                # Windows can expose a different ctime via path vs handle.
                if (not os.path.samestat(before, current) or before.st_ctime_ns != after.st_ctime_ns or any(
                        (s.st_size, s.st_mtime_ns) !=
                        (before.st_size, before.st_mtime_ns)
                        for s in (after, current))):
                    return float("nan")
                seen[key] = digest.hexdigest()
            result.append((name, seen[key]))
        return tuple(result)
    except (OSError, LookupError, ValueError, TypeError, RuntimeError):
        # Let the actual loader report a missing file / delegate an unknown
        # reader. Never let an unidentifiable resource reuse old model data.
        return float("nan")
