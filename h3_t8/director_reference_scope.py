"""D02: scope conditioning references on the immutable 24fps editorial clock.

This only chooses which source bytes enter a whole Director graph. It does not
cut or retime the source, edit user text, add a native context handler, or
control a window within a physical graph.
"""
from collections import Counter

from .director_keyframes import shot_clock

FIELD = "referenceScope"
REFERENCE_ROLES = frozenset(("ref_image", "ref_video", "ref_video_audio", "ref_audio"))
_MAX_FRAME = 2**53 - 1  # Exact in the browser's JSON and Python.
_KINDS = {"ref_image": "Picture", "ref_video": "Video", "ref_video_audio": "Audio",
          "ref_audio": "Audio", "drive_audio": "Audio", "first_frame": "Picture",
          "last_frame": "Picture", "middle_keyframe": "Picture"}


def validate_scopes(value, identity):
    """Preserve entered semantics; selection views can omit the other shots."""
    if not isinstance(value, list):
        raise ValueError("参考生效范围必须是列表")
    out = {}
    for row in value:
        if not isinstance(row, dict) or "asset_id" not in row:
            raise ValueError("参考范围必须绑定素材 UUID")
        aid = identity(row["asset_id"])
        if aid in out:
            raise ValueError("同一参考素材不能重复设置生效范围")
        # Keep the original audio slot for literal prompt remapping.
        keys = set(row) - {"mute_audio_shots"}
        if "mute_audio_shots" in row:
            muted = row["mute_audio_shots"]
            if (not isinstance(muted, list) or not muted
                    or len({identity(s) for s in muted}) != len(muted)):
                raise ValueError("视频伴音的静音镜头须为不重复的镜头 ID 列表")
        if keys == {"asset_id"} and "mute_audio_shots" in row:
            pass
        elif keys == {"asset_id", "shot_ids"}:
            ids = row["shot_ids"]
            if not isinstance(ids, list) or not ids:
                raise ValueError("请选择至少一个镜头；如需不限范围请删除规则")
            checked = [identity(sid) for sid in ids]
            if len(set(checked)) != len(checked):
                raise ValueError("参考范围内的镜头不得重复")
        elif keys == {"asset_id", "ranges"}:
            ranges = row["ranges"]
            if not isinstance(ranges, list) or not ranges:
                raise ValueError("请输入全片帧区间；如需不限范围请删除规则")
            for span in ranges:
                if (not isinstance(span, list) or len(span) != 2
                        or not all(type(frame) is int for frame in span)
                        or not 0 <= span[0] < span[1] <= _MAX_FRAME):
                    raise ValueError("参考范围须是 24fps 的全片整数帧 [开始,结束)，且结束大于开始")
        else:
            raise ValueError("每份参考请选择按镜头或按全片帧区间，不能混用")
        out[aid] = row
    return out


def project_windows(shots, assets):
    """Map whole physical graphs to full project's delivered-frame coordinates."""
    cursor = 0
    result = {}
    for shot in shots:
        try:
            size = shot_clock(shot, assets)["delivery_trim_frames"]
        except ValueError:
            cursor = None
        if cursor is not None and cursor + size <= _MAX_FRAME:
            result[shot["id"]] = (cursor, cursor + size)
            cursor += size
        else:
            cursor = None
            result[shot["id"]] = None
    return result


def interval_state(ranges, start, end):
    """Union of the matching half-open intervals, not a centre-frame heuristic."""
    cursor = start
    intersects = False
    for lo, hi in sorted(ranges):
        if hi <= start or lo >= end:
            continue
        intersects = True
        if lo > cursor:
            return "partial"
        cursor = max(cursor, hi)
        if cursor >= end:
            return "active"
    return "partial" if intersects else "outside"


def apply_reference_scopes(media, scopes, sid, window, *, keep_voice=None, hidden=()):
    """Retain grouped video + embedded audio and renumber actual used slots."""
    counters = Counter()
    actual, remap, decisions = [], {}, []
    for entry in media:
        aid, role = entry["asset_id"], entry["role"]
        old = entry["native"]
        row = scopes.get(aid) if role in REFERENCE_ROLES else None
        state = "always"
        if aid in hidden and role == "ref_image":
            state = "voice_only"
        elif row:
            if role == "ref_audio" and aid == keep_voice:
                state = "selected_voice"
            elif "shot_ids" in row:
                state = "active" if sid in row["shot_ids"] else "outside"
            elif "ranges" in row:
                state = interval_state(row["ranges"], *window) if window is not None else "clock_unavailable"
            if (role == "ref_video_audio" and state in ("always", "active")
                    and sid in row.get("mute_audio_shots", ())):
                state = "muted"
        new = None
        if state in ("always", "active", "selected_voice"):
            key = _KINDS[role]
            counters[key] += 1
            new = f"<{key} {counters[key]}>"
            actual.append({**entry, "native": new})
        remap[old] = new
        if row or state == "voice_only":
            decisions.append({"asset_id": aid, "role": role, "state": state,
                              "saved_slot": old, "effective_slot": new})
    return actual, remap, decisions
