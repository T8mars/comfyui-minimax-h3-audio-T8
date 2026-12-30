"""Tela direct media, registered filenames and schedule/size semantics; no model needed."""
import json

import pytest
import torch

from h3_audio_t8_pkg.h3_t8 import nodes_tela as n, tela_local, tela_media, tela_plan as t


def make(**kw):
    return t.build(**dict(dict(prompt="test", width=896, height=512, frames=73, seed=88), **kw))


def dual(**kw):
    return n.MiniMaxH3TelaTwoPassT8.execute(**dict(dict(mode="refine", upscaler="u.safetensors",
            options=t.Options(knots=t.PIKA_KNOTS), refine_steps=2, denoise=.571428571), **kw)).result[0]


def test_auto_step_schedule_and_legacy_size():
    fixed = make(options=dual())
    assert fixed.output_size == (1120, 640)
    assert "steps" not in fixed.fields and "shift" not in fixed.fields
    assert fixed.fields["knots"] == t.PIKA_KNOTS
    assert "steps=2" in fixed.fields["latent-upscaler"]
    assert fixed.requested_two_pass["stage1_steps"] == 6
    assert fixed.requested_two_pass["stage2_steps"] == 2
    with pytest.raises(ValueError, match="knots"):
        make(options=dual(), steps=6)
    assert "steps" not in make().http()
    assert make(steps=8).http()["steps"] == 8


def test_resolve_per_consumer_not_on_shared_options():
    opt = dual(size_mode="scale", scale=1.3, target_width=33, target_height=0)
    assert make(options=opt).output_size == (1152, 672)
    assert make(options=opt, width=512, height=896).output_size == (672, 1152)
    assert opt.scale == 1.3 and not opt.high_size
    split = dual(size_mode="scale", scale=1.5, mode="split", split="4+2")
    job = make(options=split, width=352, height=224)
    assert job.output_size == (544, 352)
    assert job.requested_two_pass["stage1_steps"] == 4
    assert job.requested_two_pass["stage2_steps"] == 2
    assert "size=544x352" in job.http()["latent-upscaler"]


@pytest.mark.parametrize("factor", [0, -1, float("inf"), float("nan"), True, 2049])
def test_bad_scale(factor):
    with pytest.raises(ValueError):
        dual(size_mode="scale", scale=factor)
    assert make(options=dual(scale=factor)).output_size == (1120, 640)


def test_lazy_nested_and_native():
    video = n.MiniMaxH3TelaVideoT8
    key = "ref_images.ref_image_0"
    assert list(n._pending_media({key: [9, 0]}, {"ref_images": {"ref_image_0": (None, key)}})) == [key]
    assert list(n._pending_media({key: [9, 0]}, {"ref_images": {"ref_image_0": (object(), key)}})) == []
    assert video.check_lazy_status("native", native_video=None, **{key: None}) == ["native_video"]
    assert video.execute("native", native_video="unchanged", ref_images={"invalid": 42}).result[0] == "unchanged"


def test_direct_order_and_original_refs():
    a, b, c = (torch.full((1, 16, 16, 3), v) for v in (0., .5, 1.))
    old = t.references(image=c)
    job = make(reference_image=a, ref_images={"ref_image_2": b, "ref_image_0": torch.cat((a, c))}, refs=old)
    assert [m.data for m in job.media] == [tela_media.image_png(x) for x in (a, a, c, b, c)]
    assert len(job.http()["refs"]) == 5


def test_video_batch_audio_pair_and_independent_track():
    sound = {"waveform": torch.zeros((1, 2, 4800)), "sample_rate": 48000}
    frames = torch.zeros((3, 64, 64, 3))
    job = make(ref_videos={"ref_video_0": frames}, ref_video_audios={"ref_video_audio_0": sound},
               ref_audios={"ref_audio_0": sound})
    assert [m.extension for m in job.media] == ["mp4", "wav"]
    assert tela_media.has_audio_track(job.media[0].data)
    with pytest.raises(ValueError, match="原声"):
        make(ref_video_audios={"ref_video_audio_1": sound}, ref_videos={"ref_video_0": frames})


def test_registered_paths_and_legacy_stack(tmp_path, monkeypatch):
    import folder_paths
    paths = {}
    for cat in ("diffusion_models", "loras", "latent_upscale_models"):
        file = tmp_path / cat / "nested" / "custom.safetensors"
        file.parent.mkdir(parents=True)
        file.touch()
        paths[cat] = file
    name = "nested/custom.safetensors"
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda cat: [name])
    def resolve(cat, selected):
        assert selected == name
        return str(paths[cat])
    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", resolve, raising=False)
    for cls, attr in ((n.MiniMaxH3TelaVideoT8, "unet_name"), (n.MiniMaxH3TelaLoRAT8, "lora_name"),
                      (n.MiniMaxH3TelaTwoPassT8, "model_name")):
        combo = next(x for x in cls.define_schema().inputs if x.id == attr)
        assert name in combo.options
    loader = n.MiniMaxH3TelaLoRAT8
    old = loader.execute("legacy.safetensors", 0.25, "ref").result[0]
    stack = loader.execute(lora_name=name, previous=old, strength=-.75, placement="fold").result[0]
    job = make(model="ignored", unet_name=name, loras=stack, options=dual(
        model_name=name, options=t.Options(reset_loras=True)))
    msg = job.http()
    assert str(tmp_path) not in json.dumps(msg)
    assert msg["options"] == ["lora=none", "lora=legacy.safetensors:0.25:ref", "lora="+name+":-0.75:fold"]
    assert msg["model"] == name
    monkeypatch.setattr(tela_local, "_configuration", lambda: (tmp_path/"tela", tmp_path, "", ""))
    monkeypatch.delenv("T8_TELA_TEXT_ENCODER", raising=False)
    cmd = tela_local._command(job, tmp_path)
    assert cmd[cmd.index("--checkpoint")+1] == str(paths["diffusion_models"])
    assert cmd[cmd.index("--latent-upscaler")+1].startswith(str(paths["latent_upscale_models"])+":")
    assert [cmd[i+1] for i, k in enumerate(cmd) if k == "--lora"] == [
        "none", "legacy.safetensors:0.25:ref", str(paths["loras"])+":-0.75:fold"]
    paths["loras"].unlink()
    with pytest.raises(FileNotFoundError):
        tela_local._command(job, tmp_path)


@pytest.mark.parametrize("name", ["../outside", "x/../y", "C:/model", "/file", "sub/@args", "a:b", r"\\server\x"])
def test_bad_selections(name):
    with pytest.raises(ValueError):
        make(unet_name=name)
    with pytest.raises(ValueError):
        n.MiniMaxH3TelaLoRAT8.execute(lora_name=name)
    with pytest.raises(ValueError):
        dual(model_name=name)
