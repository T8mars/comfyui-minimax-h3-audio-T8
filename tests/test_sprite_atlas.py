import hashlib
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw
import numpy as np
import pytest
import torch

from h3_audio_t8_pkg import sprite_atlas
from h3_audio_t8_pkg.nodes_sprite_atlas import MiniMaxH3SpriteAtlasExportT8, _image_frames
from h3_audio_t8_pkg.nodes_sprite_atlas import folder_paths


WIDTH, HEIGHT = 896, 512
ROOT = Path(__file__).resolve().parents[1]


def sprite(index):
    # Hidden RGB, true transparency, intermediate alpha and a surrounded 4 px hole.
    frame = Image.new("RGBA", (WIDTH, HEIGHT), (10 + index, 20, 30, 0))
    canvas = ImageDraw.Draw(frame)
    canvas.rectangle((100 + index, 190, 250 + index, 250), fill=(220, 80, index, 255))
    canvas.line((90 + index, 190, 100 + index, 250), fill=(80, 160, 220, 137), width=10)
    canvas.rectangle((210, 200, 211, 201), fill=(30, 40, 50, 0))
    return frame


def plan(count=3):
    return dict(expected_directions=["正面", "左侧", "背面"], clips=[
        dict(name="待机", direction="正面", start_frame=0, count=count - 1, fps="24000/1001",
             pivot=[430, 480]),
        dict(name="待机", direction="左侧", start_frame=count - 1, count=1, fps="12"),
    ])


def test_png_and_manifest_recover_every_native_pixel_and_exact_clock(tmp_path):
    assert WIDTH * HEIGHT >= 400_000
    path, report = sprite_atlas.export_sprite_atlas(sprite, 3, 3, plan(), tmp_path, texture_size=1024)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == report
    assert report["direction_coverage"] == [dict(name="待机", provided=["正面", "左侧"], missing=["背面"])]
    assert report["clips"][0]["duration"] == {"num": 1001, "den": 12000}
    assert report["clips"][1]["pivot"] == [448.0, 512]
    assert report["alpha_checks"]["possible_holes"] == [0, 1, 2]
    for i, tile in enumerate(report["frames"]):
        page = report["pages"][tile["page"]]
        x, y, w, h = tile["rect"]
        atlas_file = path / page["file"]
        assert hashlib.sha256(atlas_file.read_bytes()).hexdigest() == page["sha256"]
        with Image.open(atlas_file) as atlas:
            assert atlas.mode == "RGBA" and max(atlas.size) <= 1024
            assert atlas.getpixel((0, 0)) == (0, 0, 0, 0)
            cropped = atlas.crop((x, y, x + w, y + h))
            assert cropped.tobytes() == sprite(i).tobytes()
        assert tile["index"] == i and tile["alpha"]["enclosed_transparent_px"] == 4
    assert len(report["pages"]) == 3
    assert "fetch(" not in (path / "preview.html").read_text(encoding="utf-8")


def test_transparency_conventions_preserve_rgb_and_intermediate_alpha():
    expected = sprite(0)
    raw = torch.tensor(np.array(expected), dtype=torch.float32)[None] / 255
    rgb, alpha = raw[..., :3], raw[..., 3]
    _, from_alpha = _image_frames(rgb, alpha, "opacity")
    _, from_transparency = _image_frames(rgb, 1.0 - alpha, "comfyui_transparency")
    _, from_rgba = _image_frames(raw, None, "opacity")
    assert all(fn(0).tobytes() == expected.tobytes() for fn in (from_alpha, from_transparency, from_rgba))
    with pytest.raises(ValueError, match="exactly 2 frames"):
        _image_frames(rgb.repeat(2, 1, 1, 1), alpha, "opacity")
    with pytest.raises(ValueError, match="already supplies alpha"):
        _image_frames(raw, alpha, "opacity")
    with pytest.raises(ValueError, match="RGB has no alpha"):
        _image_frames(rgb, None, "opacity")


def test_cli_refuses_missing_source_index_without_publishing(tmp_path):
    source = tmp_path / "sources"
    output = tmp_path / "output"
    source.mkdir()
    sprite(0).save(source / "frame_0001.png")
    sprite(2).save(source / "frame_0003.png")
    cmd = [sys.executable, str(ROOT / "tools/t8_sprite_atlas.py"), str(source), str(output),
           "--frames", "3", "--first-index", "1", "--action", "walk", "--fps", "30"]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    assert result.returncode == 2 and "Missing source PNG frame 2" in result.stderr
    assert not output.exists()
    sprite(1).save(source / "frame_0002.png")
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
    paths = json.loads(result.stdout)
    manifest = json.loads(Path(paths["manifest"]).read_text(encoding="utf-8"))
    assert manifest["frames"][1]["rgba_sha256"] == hashlib.sha256(sprite(1).tobytes()).hexdigest()
    assert Path(paths["preview"]).is_file()
    sprite(0).save(source / "frame_01.png")
    with pytest.raises(ValueError, match="Duplicate PNG frame index 1"):
        sprite_atlas.indexed_png_sequence(source, 3, 1)


def test_batch_count_clips_and_alpha_fail_before_publishing(tmp_path):
    one_clip = dict(clips=[dict(name="a", direction="front", count=3, fps=24)])
    with pytest.raises(ValueError, match="Missing frame 2"):
        sprite_atlas.export_sprite_atlas(sprite, 2, 3, one_clip, tmp_path)
    with pytest.raises(ValueError, match="gap or overlap"):
        sprite_atlas.export_sprite_atlas(sprite, 2, 2, dict(clips=[
            dict(name="a", direction="front", start_frame=1, count=2, fps=24),
        ]), tmp_path)
    with pytest.raises(ValueError, match="Frame 1 changed"):
        sprite_atlas.export_sprite_atlas(lambda i: sprite(0) if i == 0 else sprite(1).crop((0, 0, 895, 512)),
                                       3, 3, one_clip, tmp_path)
    with pytest.raises(ValueError, match="Every frame is fully opaque"):
        sprite_atlas.export_sprite_atlas(lambda _: Image.new("RGBA", (WIDTH, HEIGHT), (0, 30, 20, 255)),
                                       3, 3, one_clip, tmp_path)
    assert not list(tmp_path.iterdir())


def test_interruption_cannot_publish_incomplete_page_set(tmp_path):
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise InterruptedError("cancel after first native tile")

    with pytest.raises(InterruptedError, match="cancel after first native tile"):
        sprite_atlas.export_sprite_atlas(sprite, 3, 3, plan(), tmp_path,
                                       texture_size=1024, check_interrupt=cancel)
    assert not list(tmp_path.iterdir())


def test_export_node_returns_existing_preview_and_escapes_untrusted_action(tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    rgba = torch.tensor(np.array(sprite(0)), dtype=torch.float32)[None] / 255
    action = "</script><script>globalThis.bad=true</script>"
    result = MiniMaxH3SpriteAtlasExportT8.execute(rgba, 1, action, "正面", "24", "../../outside")
    root, manifest, preview, raw = result.result
    assert Path(root).parent == tmp_path / "t8_sprite_atlas"
    assert json.loads(raw)["clips"][0]["name"] == action
    assert Path(manifest).is_file() and result.ui.as_dict()["text"]
    html = Path(preview).read_text(encoding="utf-8")
    assert action not in html and r"\u003c/script\u003e" in html
    assert Path(MiniMaxH3SpriteAtlasExportT8.execute(rgba, 1, action, "正面", "24", "../../outside").result[0]) != Path(root)
