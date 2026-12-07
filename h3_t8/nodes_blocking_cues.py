"""Native T8 blocking control; no cue or generated audio is routed to the master."""

import json
from pathlib import Path

import folder_paths
from comfy_api.latest import InputImpl, io, ui

from .blocking_cues import conditioning_parts, final_audio_for_blocking, prepare_blocking
from .conditioning import build_conditioning
from .core import nested_av_parts
from .nodes_branch_guide import append_branch_guide
from .nodes_trajectory_control_advanced import TrajectoryControlIO
from .performance_delivery import write_verified_rgb_master
from .reframe import _images


PLAN = io.Custom("T8_BLOCKING_CUE_PLAN")
BINDING = io.Custom("T8_BLOCKING_CUE_BINDING")
CATEGORY = "T8/MiniMax H3/Control/Experimental/Blocking and Cues"
LATENT_BINDING = "t8_blocking_condition_sha256"


class MiniMaxH3BlockingCuePlanT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Blocking · Two Cast / 双角色走位与节拍 (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="Bind two explicit trajectory IDs to independent images, foreground mattes and frame events. "
                        "White matte pixels are the visible character. This node does not generate or mix a soundtrack.",
            inputs=[TrajectoryControlIO.Input("trajectory_plan"), io.String.Input("target_a_id", default="A"),
                    io.String.Input("target_b_id", default="B"), io.Image.Input("target_a_image"),
                    io.Image.Input("target_b_image"), io.Mask.Input("target_a_matte"), io.Mask.Input("target_b_matte"),
                    io.String.Input("beats_json", multiline=True,
                        default='[{"target":"A","frame":12,"text":"Lift a hand","cue":"tap"},'
                                '{"target":"B","frame":28,"text":"Turn","cue":"chime"}]')],
            outputs=[PLAN.Output("plan"), io.String.Output("plan_json")])

    @classmethod
    def execute(cls, **kwargs):
        plan = prepare_blocking(**kwargs)
        return io.NodeOutput(plan, plan.manifest_json)


class MiniMaxH3BlockingCueConditionT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Blocking · Condition / 走位、声音与分角提示 (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="Encode the same two identities with separately switchable silhouette video, native audio "
                        "guide at frame 0, and per-role timed prompts. Timing beeps are conditioning only.",
            inputs=[PLAN.Input("plan"), io.Clip.Input("clip"), io.Vae.Input("video_vae"), io.Vae.Input("audio_vae"),
                    io.String.Input("prompt", multiline=True), io.Boolean.Input("use_visual", default=True),
                    io.Boolean.Input("use_audio", default=True), io.Boolean.Input("use_beats", default=True)],
            outputs=[io.Conditioning.Output("positive"), io.Latent.Output("av_latent"), BINDING.Output("binding"),
                     io.String.Output("compiled_prompt"), io.String.Output("report_json")])

    @classmethod
    def execute(cls, plan, clip, video_vae, audio_vae, prompt, use_visual=True, use_audio=True, use_beats=True):
        pictures, visual, cue, compiled, binding, report = conditioning_parts(plan, prompt, use_visual, use_audio, use_beats)
        width, height = report["raster"]
        positive, latent, _, used_prompt, _, standard_report = build_conditioning(
            clip, video_vae, audio_vae, compiled, width, height, report["native_frames"], task_type="Ref2VA",
            audio_mode="native", add_source_as_reference=False, prompt_primary_audio_ordinal=0,
            ref_images=pictures, ref_videos=visual, reference_video_policy="model_minimum", allow_above_reference_area=True)
        native_audio = None
        if cue is not None:
            positive, observation = append_branch_guide(positive, latent, 0, vae=None, image=None,
                                                         audio_vae=audio_vae, audio=cue)
            native_audio = json.loads(observation)
            if not native_audio.get("audio_encoded") or native_audio.get("resolved_frame_index") != 0:
                raise RuntimeError("Audio cue was not applied as a native guide at frame zero")
        result = {**latent, LATENT_BINDING: binding.condition_sha256}
        return io.NodeOutput(positive, result, binding, used_prompt,
            json.dumps({**report, "native_audio_guide": native_audio,
                        "native_conditioning": standard_report, "original_track_consumed_by_model": False}, ensure_ascii=False))


class MiniMaxH3BlockingCueDeliveryT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="H3 Blocking · Master / 原音母版与审片 (EXP/T8)",
            category=CATEGORY, is_experimental=True, is_output_node=True,
            description="Decode only generated video. Verified FFV1 and optional untouched separate original PCM; "
                        "H.264/AAC review proxy is lossy. No synthetic guide or generated soundtrack is exported.",
            inputs=[BINDING.Input("binding"), io.Latent.Input("sampled_av"), io.Vae.Input("video_vae"),
                    io.String.Input("filename_prefix", default="blocking"), io.Audio.Input("original_audio", optional=True)],
            outputs=[io.Video.Output("preview"), io.String.Output("master_path"), io.String.Output("report_json")])

    @classmethod
    def execute(cls, binding, sampled_av, video_vae, filename_prefix, original_audio=None):
        track, timeline = final_audio_for_blocking(binding, original_audio)
        video, _generated_audio_ignored = nested_av_parts(sampled_av)
        marker = sampled_av.get(LATENT_BINDING)
        if marker is not None and marker != binding.condition_sha256:
            raise ValueError("The sampled latent came from a different blocking condition binding")
        decoded = video_vae.decode(video)
        expected = (timeline["length"], timeline["height"], timeline["width"], 3)
        if getattr(decoded, "ndim", None) == 5 and tuple(decoded.shape) == (1, *expected):
            decoded = decoded[0]
        frames = _images(decoded, "decoded blocking shot", exact_shape=expected)
        output = Path(folder_paths.get_output_directory()).resolve()
        root = (output / "T8_Blocking").resolve()
        if output not in root.parents:
            raise ValueError("Blocking delivery escaped ComfyUI output root")
        info = dict(native_raster=[timeline["width"], timeline["height"]], native_frames=len(frames), fps=timeline["fps"],
            plan_sha256=binding.plan.plan_sha256, condition_sha256=binding.condition_sha256,
            sampler_retained_condition_marker=marker is not None,
            enabled=dict(visual=binding.visual, audio=binding.audio, per_target_beats=binding.beats),
            original_pcm_connected=track is not None, guide_audio_used=False, generated_audio_used=False)
        path, receipt = write_verified_rgb_master(frames, track, info, root, filename_prefix,
            schema="t8.h3.blocking-cue-delivery/v1", operation="Blocking cue master")
        preview = path / "review.mp4"
        rel = preview.relative_to(output)
        item = ui.SavedResult(rel.name, rel.parent.as_posix(), io.FolderType.output)
        return io.NodeOutput(InputImpl.VideoFromFile(str(preview)), str(path / "master.mkv"),
                             json.dumps(receipt, ensure_ascii=False), ui=ui.PreviewVideo([item]))


NODES = [MiniMaxH3BlockingCuePlanT8, MiniMaxH3BlockingCueConditionT8, MiniMaxH3BlockingCueDeliveryT8]
