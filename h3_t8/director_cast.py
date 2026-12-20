"""Per-shot cast bindings. Draft identities do not imply a generated appearance."""
FIELD = "castBindings"
VISUAL = ("face", "wardrobe", "prop")
KEYS = (*VISUAL, "voice")


def validate(rows, identity):
    if not isinstance(rows, list):
        raise ValueError("本镜角色需按列表保存")
    names = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"name", "appearance", *KEYS}:
            raise ValueError("角色卡字段不完整")
        name = row["name"]
        if not isinstance(name, str) or not name.strip() or name.strip() in names:
            raise ValueError("本镜角色名须非空且不重复")
        names.add(name.strip())
        if row["appearance"] not in ("on_camera", "voice_only"):
            raise ValueError("请指定出镜或仅旁白")
        for field in KEYS:
            if row[field] is not None:
                identity(row[field])


def asset_ids(shot):
    return list(dict.fromkeys(row[k] for row in shot.get(FIELD, ()) for k in KEYS if row[k]))


def sources(shot, assets, endpoints, fail):
    use, excluded = [], set()
    for row in shot.get(FIELD, ()):
        for kind in KEYS:
            aid = row[kind]
            if not aid:
                continue
            if kind in VISUAL and row["appearance"] == "voice_only":
                excluded.add(aid)
                continue
            if assets.get(aid, {}).get("kind") != ("audio" if kind == "voice" else "image"):
                fail(f"角色「{row['name']}」的素材类型不符或未重连", FIELD)
            if aid not in use:
                use.append(aid)
    # A shared asset may also be bound to someone who IS visible.
    excluded.difference_update(use)
    if excluded.intersection(endpoints):
        fail("仅旁白的图仍用作首尾或中间关键帧，请先确认画面锚点。", FIELD)
    return [aid for aid in use if aid not in endpoints], excluded


def describe(doc, shot, media, sampling):
    cards = []
    for row in shot[FIELD]:
        slots = {}
        for kind in KEYS:
            aid = row[kind]
            if not aid:
                continue
            hidden = kind in VISUAL and row["appearance"] == "voice_only"
            native = [] if hidden else [item["native"] for item in media if item["asset_id"] == aid]
            slots[kind] = {"asset_id": aid, "native": native,
                           "source": "shared" if aid in doc["sharedRefs"] else "shot",
                           "state": "voice_only" if hidden else "active" if native else "inactive"}
        cards.append({"name": row["name"], "appearance": row["appearance"], "slots": slots})
    mode = sampling["mode"]
    groups = ["low_loras", "high_loras"] if mode in ("two_pass","hyperflow") else ["loras"]
    holder = sampling if groups[0] in sampling else doc.get("generation") or {}
    stacks = {key: [dict(name=r.get("name"), strength=r.get("strength",1.),
                         start=r.get("start_percent",0.), end=r.get("end_percent",1.))
                    for r in holder.get(key, ()) if r.get("enabled", True)
                    and not (key == "loras" and holder.get("lora_mode") == "none")] for key in groups}
    return {"cards": cards, "lora_config": stacks, "lora_scope": "whole_shot_not_per_actor",
            "lora_source": "project" if holder is not sampling or shot.get("samplingInherit", True) else "shot",
            "anchors": [{"role": r["role"], "native": r["native"], "asset_id": r["asset_id"]}
                        for r in media if r["role"] in ("first_frame","middle_keyframe","last_frame")]}
