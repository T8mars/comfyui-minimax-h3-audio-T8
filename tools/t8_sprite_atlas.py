"""Offline CLI for a numbered sequence of existing transparent PNGs."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h3_t8"))
from sprite_atlas import (  # noqa: E402
    export_sprite_atlas, indexed_png_sequence, parse_plan_json, TEXTURE_SIZES,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Folder of frame_0000.png, frame_0001.png, …")
    parser.add_argument("output", type=Path, help="Folder where a new atlas folder will be created")
    parser.add_argument("--frames", required=True, type=int, help="Expected number, not auto-detected")
    parser.add_argument("--first-index", type=int, default=0)
    parser.add_argument("--action", default="idle")
    parser.add_argument("--direction", default="front")
    parser.add_argument("--fps", default="24")
    parser.add_argument("--prefix", default="sprites")
    parser.add_argument("--plan", type=Path, help="Optional JSON declaration for multiple clips")
    parser.add_argument("--texture-size", type=int, choices=TEXTURE_SIZES, default=2048)
    args = parser.parse_args()
    try:
        plan = (parse_plan_json(args.plan.read_text(encoding="utf-8-sig")) if args.plan else
                dict(clips=[dict(name=args.action, direction=args.direction, fps=args.fps, count=args.frames)]))
        frame_at = indexed_png_sequence(args.source, args.frames, args.first_index)
        path, report = export_sprite_atlas(
            frame_at, args.frames, args.frames, plan, args.output,
            prefix=args.prefix, texture_size=args.texture_size,
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"Sprite atlas: {error}\n")
    print(json.dumps(dict(atlas_folder=str(path), manifest=str(path / "manifest.json"),
                          preview=str(path / "preview.html"), frames=report["frame_count"]),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
