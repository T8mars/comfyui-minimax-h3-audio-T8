"""Local ReFrame workflow components; models and sampler remain ordinary graph inputs."""

import json
from pathlib import Path

import folder_paths
from comfy_api.latest import InputImpl, io, ui

from .conditioning import build_conditioning
from .core import nested_av_parts
from .reframe import bind_reframe_latent, conditioning_inputs, plate_report, prepare_reframe_plate
from .reframe_delivery import write_reframe_delivery
from .reframe_decode import decode_reframe_file


PLATE = io.Custom("T8_REFRAME_PLATE")
CATEGORY = "T8/MiniMax H3/Editing/ReFrame"


class MiniMaxH3ReFrameExactDecodeT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ReFrameExactDecodeT8",
            display_name="H3 ReFrame · Exact Source / 精确拆分粗剪源 (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="Decode a staged 24fps file directly as RGB8 and original PCM without the general "
                        "VIDEO color conversion path. Do not connect uncommitted crops or timeline trims.",
            inputs=[io.Video.Input("video")],
            outputs=[io.Image.Output("images"), io.Audio.Output("original_audio"), io.Float.Output("fps")])

    @classmethod
    def execute(cls, video):
        path = video.get_stream_source()
        if (not isinstance(path, (str, Path)) or
                video.get_active_trim_window() != (0.0, 0.0) or video.get_active_crop_rect() is not None):
            raise ValueError("Bake the selected crop/trim into a staged video file before exact ReFrame decode")
        return io.NodeOutput(*decode_reframe_file(path))


class MiniMaxH3ReFramePlateT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ReFramePlateT8",
            display_name="H3 ReFrame · Rough Cut / 粗剪板与空洞 (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="Existing rough cut and true binary hole, with optional feather and preserve masks. "
                        "Only holes are filled RGB 128; no retiming or frame replication for the delivered clip.",
            inputs=[io.Image.Input("rough_cut"), io.Mask.Input("hole_mask"),
                    io.Float.Input("fps", default=24, min=1, max=240, step=0.001),
                    io.Mask.Input("blend_alpha", optional=True),
                    io.Mask.Input("preserve_mask", optional=True)],
            outputs=[PLATE.Output("plate"), io.Image.Output("model_plate"), io.String.Output("report_json")])

    @classmethod
    def execute(cls, rough_cut, hole_mask, fps, blend_alpha=None, preserve_mask=None):
        plate = prepare_reframe_plate(rough_cut, hole_mask, fps, blend_alpha, preserve_mask)
        return io.NodeOutput(plate, plate.model_plate, json.dumps(plate_report(plate), ensure_ascii=False))


class MiniMaxH3ReFrameConditionT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ReFrameConditionT8",
            display_name="H3 ReFrame · Ref2VA Edit / 局部重绘条件 (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="Video 1 is the downsized rough cut. Optional Picture 1 is a clean reference, not "
                        "a forced first output frame. Connect your model and optional LoRAs to the sampler.",
            inputs=[PLATE.Input("plate"), io.Clip.Input("clip"), io.Vae.Input("video_vae"), io.Vae.Input("audio_vae"),
                    io.String.Input("prompt", multiline=True, default="Rebuild the missing area in <Video 1> naturally."),
                    io.Int.Input("reference_width", default=768, min=32, step=2),
                    io.Image.Input("clean_reference", optional=True)],
            outputs=[io.Conditioning.Output("positive"), io.Latent.Output("av_latent"),
                     io.String.Output("conditioned_prompt"), io.String.Output("report_json")])

    @classmethod
    def execute(cls, plate, clip, video_vae, audio_vae, prompt, reference_width=768, clean_reference=None):
        ref = conditioning_inputs(plate, reference_width)
        _, h, w, _ = plate.shape
        positive, native, _, used_prompt, _, report = build_conditioning(
            clip, video_vae, audio_vae, prompt, w, h, plate.model_frames,
            task_type="Ref2VA", audio_mode="native", add_source_as_reference=False,
            prompt_primary_audio_ordinal=0, ref_image_size="match", reference_video_policy="model_minimum",
            ref_images={"ref_image_0": clean_reference} if clean_reference is not None else None,
            ref_videos={"ref_video_0": ref}, allow_above_reference_area=True,
        )
        return io.NodeOutput(positive, bind_reframe_latent(plate, native, video_vae), used_prompt, report)


class MiniMaxH3ReFrameDeliverT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ReFrameDeliverT8", display_name="H3 ReFrame · Deliver / 原区原声交付 (EXP/T8)",
            category=CATEGORY, is_experimental=True, is_output_node=True,
            description="Restore pixels outside the explicit alpha. Save FFV1 RGB + unchanged input float32 "
                        "PCM master and a separate lossy browser MP4. Ignore generated audio.",
            inputs=[PLATE.Input("plate"), io.Latent.Input("sampled_av"), io.Vae.Input("video_vae"),
                    io.String.Input("filename_prefix", default="reframe"),
                    io.Audio.Input("original_audio", optional=True)],
            outputs=[io.Video.Output("review"), io.String.Output("master_path"), io.String.Output("report_json")])

    @classmethod
    def execute(cls, plate, sampled_av, video_vae, filename_prefix, original_audio=None):
        video, _ = nested_av_parts(sampled_av)
        output = Path(folder_paths.get_output_directory()).resolve()
        root = (output / "T8_ReFrame").resolve()
        if output not in root.parents:
            raise ValueError("ReFrame output directory escaped the ComfyUI output root")
        dest, receipt = write_reframe_delivery(plate, video_vae.decode(video), original_audio, root, filename_prefix)
        preview = dest / "review.mp4"
        relative = preview.relative_to(output)
        item = ui.SavedResult(relative.name, relative.parent.as_posix(), io.FolderType.output)
        return io.NodeOutput(InputImpl.VideoFromFile(str(preview)), str(dest / "master.mkv"),
                             json.dumps(receipt, ensure_ascii=False), ui=ui.PreviewVideo([item]))


NODES = [MiniMaxH3ReFrameExactDecodeT8, MiniMaxH3ReFramePlateT8,
         MiniMaxH3ReFrameConditionT8, MiniMaxH3ReFrameDeliverT8]
