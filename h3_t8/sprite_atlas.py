"""Lossless 8-bit RGBA sprite export from an existing, ordered frame sequence."""

from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import uuid

from PIL import Image, ImageDraw, ImageOps


SCHEMA = "t8.sprite_atlas.v1"
TEXTURE_SIZES = (1024, 2048, 4096, 8192)
PREVIEW_TEMPLATE = Path(__file__).with_name("sprite_preview.html")


def _label(value, field):
    if (not isinstance(value, str) or not value.strip() or len(value) > 100
            or any(ord(c) < 32 for c in value)):
        raise ValueError(f"{field} must be a nonempty label of at most 100 characters")
    return value.strip()


def _clock(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("fps must be a number or fraction such as 24000/1001")
    try:
        fps = Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        raise ValueError("fps must be a number or fraction such as 24000/1001") from None
    if not (0 < fps <= 1000 and max(fps.numerator, fps.denominator) <= 2**31 - 1):
        raise ValueError("fps must be positive with a representable playback clock (up to 1000 fps)")
    return fps


def _label_list(value, field):
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of direction labels")
    normalized = [_label(label, field) for label in value]
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{field} contains a duplicate direction")
    return normalized


def _compile_plan(plan, count, width, height):
    if not isinstance(plan, dict) or set(plan) - {"clips", "expected_directions"}:
        raise ValueError("The sprite plan must contain clips and optionally expected_directions")
    source_clips = plan.get("clips")
    if not isinstance(source_clips, list) or not source_clips:
        raise ValueError("The sprite plan must declare at least one clip")
    expected_directions = _label_list(plan.get("expected_directions", []), "expected_directions")
    result, next_frame = [], 0
    seen = set()
    for i, row in enumerate(source_clips):
        if not isinstance(row, dict) or set(row) - {"name", "direction", "start_frame", "count", "fps", "pivot"}:
            raise ValueError(f"Clip {i + 1} has unknown fields")
        action = _label(row.get("name"), "name")
        direction = _label(row.get("direction"), "direction")
        start, span = row.get("start_frame", next_frame), row.get("count")
        if type(start) is not int or start != next_frame:
            raise ValueError(f"Clip {i + 1} must start at frame {next_frame}; gap or overlap")
        if type(span) is not int or span < 1 or start + span > count:
            raise ValueError(f"Clip {i + 1} has an invalid or missing frame range")
        fps = _clock(row.get("fps"))
        pivot = row.get("pivot", [width / 2, height])
        if (not isinstance(pivot, list) or len(pivot) != 2
                or any(type(coord) not in (int, float) for coord in pivot)
                or not all(math.isfinite(p) and 0 <= p <= limit
                           for p, limit in zip(pivot, (width, height), strict=True))):
            raise ValueError(f"Clip {i + 1} pivot must be [x,y] on the original frame")
        if (action, direction) in seen:
            raise ValueError(f"Duplicate action/direction: {action} / {direction}")
        seen.add((action, direction))
        duration = span / fps
        result.append(dict(name=action, direction=direction, start_frame=start, count=span,
                           fps=dict(num=fps.numerator, den=fps.denominator),
                           duration=dict(num=duration.numerator, den=duration.denominator), pivot=pivot))
        next_frame += span
    if next_frame != count:
        raise ValueError(f"Frame {next_frame} is not covered by the sprite plan")
    coverage = []
    for action in dict.fromkeys(c["name"] for c in result):
        provided = [c["direction"] for c in result if c["name"] == action]
        coverage.append(dict(name=action, provided=provided,
                             missing=[d for d in expected_directions if d not in provided]))
    return result, expected_directions, coverage


def _alpha_report(frame):
    alpha = frame.getchannel("A")
    histogram = alpha.histogram()
    transparent, opaque = histogram[0], histogram[255]
    partial = frame.width * frame.height - transparent - opaque
    enclosed = 0
    if transparent and (opaque or partial):
        # Count only fully transparent pixels disconnected from the outside.
        # These are candidates for visual inspection, not diagnosed defects.
        outside = ImageOps.expand(alpha.point([255] + [0] * 255), border=1, fill=255)
        ImageDraw.floodfill(outside, (0, 0), 128)
        enclosed = outside.histogram()[255]
    return dict(transparent=transparent, partially_transparent=partial,
                opaque=opaque, enclosed_transparent_px=enclosed)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _index(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def parse_plan_json(raw):
    def unique(fields):
        value = {}
        for key, item in fields:
            if key in value:
                raise ValueError(f"Duplicate sprite JSON field: {key}")
            value[key] = item
        return value

    try:
        return json.loads(raw, object_pairs_hook=unique)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid sprite JSON at line {error.lineno}, column {error.colno}") from error


def indexed_png_sequence(source, expected_frames, first_index=0):
    """Accept numbered frame_NNNN.png only; fail at the earliest missing index."""
    root = Path(source).resolve(strict=True)
    _index(first_index, "first_index")
    _index(expected_frames, "expected_frames")
    by_index = {}
    for path in root.iterdir():
        hit = re.fullmatch(r"frame_(\d+)\.png", path.name, flags=re.IGNORECASE | re.ASCII)
        if hit:
            index = int(hit[1])
            if index in by_index:
                raise ValueError(f"Duplicate PNG frame index {index}")
            path = path.resolve(strict=True)
            if path.parent != root or not path.is_file():
                raise ValueError(f"Frame {index} is not a local PNG in the source folder")
            by_index[index] = path
    # Direct range comparison preserves the input indices; no compaction or filling.
    for index in range(first_index, first_index + expected_frames):
        if index not in by_index:
            raise ValueError(f"Missing source PNG frame {index}")
    extras = sorted(i for i in by_index if not first_index <= i < first_index + expected_frames)
    if extras:
        raise ValueError(f"Unexpected source PNG frame {extras[0]} outside the planned range")

    def load(position):
        path = by_index[first_index + position]
        with path.open("rb") as handle:
            header = handle.read(29)
            if (len(header) != 29 or header[:8] != b"\x89PNG\r\n\x1a\n"
                    or header[12:16] != b"IHDR" or header[24] > 8):
                raise ValueError(f"Frame {first_index + position} must be a PNG with no more than 8 bits per channel")
            handle.seek(0)
            with Image.open(handle, formats=["PNG"]) as image:
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError(f"Frame {first_index + position} is animated; supply one PNG per frame")
                return image.convert("RGBA")

    return load


def export_sprite_atlas(frame_at, frame_count, expected_frames, plan, output_dir, *,
                        prefix="sprites", texture_size=2048, gutter=2, check_interrupt=lambda: None):
    """Verify and commit PNG pages, JSON and a file:// preview as one directory."""
    _index(expected_frames, "expected_frames")
    _index(frame_count, "frame_count")
    if not expected_frames:
        raise ValueError("Expected an explicit positive frame count")
    if frame_count < expected_frames:
        raise ValueError(f"Missing frame {frame_count}: expected {expected_frames}, received {frame_count}")
    if frame_count != expected_frames:
        raise ValueError(f"Unexpected frame {expected_frames}: expected {expected_frames}, received {frame_count}")
    if texture_size not in TEXTURE_SIZES or type(texture_size) is not int:
        raise ValueError("Select a supported maximum texture size")
    if type(gutter) is not int or not 0 <= gutter <= 8:
        raise ValueError("gutter must be 0 to 8 pixels")
    first = frame_at(0)
    if not isinstance(first, Image.Image) or first.mode != "RGBA":
        raise ValueError("Frame 0 did not supply RGBA pixels")
    width, height = first.size
    if width <= 0 or height <= 0:
        raise ValueError("Frame size must be nonempty")
    clips, expected_directions, coverage = _compile_plan(plan, frame_count, width, height)
    pitch_x, pitch_y = width + 2 * gutter, height + 2 * gutter
    cols, rows = texture_size // pitch_x, texture_size // pitch_y
    if not cols or not rows:
        raise ValueError("A source frame with its gutters cannot fit the selected texture; select a larger page")
    capacity = cols * rows
    cols = min(frame_count, cols)
    frame_records, page_records = [], []
    report = dict(schema=SCHEMA, frame_size=[width, height], frame_count=frame_count,
                  pixel_format="rgba8_straight", rect_format="x,y,width,height",
                  coordinate_origin="top_left", gutter_px=gutter, quality_reviewed=False,
                  expected_directions=expected_directions, direction_coverage=coverage,
                  clips=clips, frames=frame_records, pages=page_records)
    parent = Path(output_dir).resolve()
    prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(prefix))[:32].strip("_-") or "sprites"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / (prefix + "-" + uuid.uuid4().hex[:16])
    with tempfile.TemporaryDirectory(prefix=".atlas-", dir=parent) as temp:
        staged = Path(temp) / "export"
        staged.mkdir()
        for offset in range(0, frame_count, capacity):
            check_interrupt()
            count = min(frame_count - offset, capacity)
            page_cols = min(count, cols)
            page = Image.new("RGBA", (page_cols * pitch_x, ((count + cols - 1) // cols) * pitch_y))
            for tile in range(count):
                check_interrupt()
                index = offset + tile
                source = first if index == 0 else frame_at(index)
                if not isinstance(source, Image.Image) or source.mode != "RGBA" or source.size != (width, height):
                    raise ValueError(f"Frame {index} changed size or RGBA format")
                x = tile % cols * pitch_x + gutter
                y = tile // cols * pitch_y + gutter
                # No mask here: using alpha as a paste mask would premultiply it twice.
                page.paste(source, (x, y))
                frame_records.append(dict(index=index, page=len(page_records), rect=[x, y, width, height],
                                          rgba_sha256=_digest(source.tobytes()), alpha=_alpha_report(source)))
            name = f"atlas-{len(page_records):03d}.png"
            path = staged / name
            page.save(path, format="PNG")
            with Image.open(path, formats=["PNG"]) as saved:
                if saved.mode != "RGBA" or saved.size != page.size:
                    raise ValueError("Saved atlas page changed geometry or pixel format")
                for record in frame_records[offset:offset + count]:
                    x, y, w, h = record["rect"]
                    if _digest(saved.crop((x, y, x + w, y + h)).tobytes()) != record["rgba_sha256"]:
                        raise ValueError(f"PNG roundtrip mismatch for frame {record['index']}")
            page_records.append(dict(file=name, size=list(page.size), sha256=_digest(path.read_bytes())))
        if all(f["alpha"]["opaque"] == width * height for f in frame_records):
            raise ValueError("Every frame is fully opaque; supply existing RGBA sprites or matching alpha masks")
        report["alpha_checks"] = dict(
            wholly_transparent=[f["index"] for f in frame_records if f["alpha"]["transparent"] == width * height],
            wholly_opaque=[f["index"] for f in frame_records if f["alpha"]["opaque"] == width * height],
            possible_holes=[f["index"] for f in frame_records if f["alpha"]["enclosed_transparent_px"]],
            subjective_quality="not_reviewed",
        )
        manifest = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        (staged / "manifest.json").write_text(manifest + "\n", encoding="utf-8")
        # Labels are untrusted text. Neutralize any script closing tag in embedded JSON.
        embedded = manifest.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
        preview = PREVIEW_TEMPLATE.read_text(encoding="utf-8").replace("__T8_ATLAS_DATA__", embedded, 1)
        (staged / "preview.html").write_text(preview, encoding="utf-8")
        check_interrupt()
        if destination.exists():
            raise FileExistsError(f"Sprite export target already exists: {destination}")
        os.rename(staged, destination)
    return destination, report
