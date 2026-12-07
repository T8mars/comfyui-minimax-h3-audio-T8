"""Separate performer replacement from setting replacement on the stock H3 sampler path."""

import json
from pathlib import Path

import folder_paths
from comfy_api.latest import InputImpl, io, ui

from .conditioning import build_conditioning
from .core import nested_av_parts, sorted_autogrow_values
from .nodes_branch_guide import append_branch_guide
from .performance_delivery import deliver_performance
from .reframe import _images
from .performance_transfer import (GUIDES, MODES, assemble_performance, finish_performance_shot,
                                   performance_shot, prepare_performance, shot_dialogue, shot_reference_inputs)


PLAN = io.Custom("T8_PERFORMANCE_PLAN")
SHOT = io.Custom("T8_PERFORMANCE_SHOT")
TAKE = io.Custom("T8_PERFORMANCE_TAKE")
CATEGORY = "T8/MiniMax H3/Editing/Performance Transfer"


class MiniMaxH3PerformancePlanT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 Performance · Scope / 保背景换人 · 保动作换景 (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="Explicit source clock and hard cuts. Replace Performer requires a target person and "
                        "source-aligned matte. Replace Setting gets the target scene and abstract pose/depth, "
                        "never the original RGB video as a reference. Original soundtrack is kept for assembly only.",
            inputs=[io.Image.Input("source"), io.Image.Input("motion"), io.Image.Input("target"),
                    io.Combo.Input("mode", options=list(MODES), default=MODES[0]),
                    io.Combo.Input("guide_kind", options=list(GUIDES), default=GUIDES[0]),
                    io.String.Input("cuts_json", default="[]", multiline=False),
                    io.Float.Input("fps", default=24, min=1, max=240, step=0.001),
                    io.Image.Input("actor", optional=True),
                    io.Mask.Input("replace_alpha", optional=True), io.Mask.Input("protect", optional=True),
                    io.Audio.Input("source_audio", optional=True)],
            outputs=[PLAN.Output("plan"), io.Int.Output("shot_count")])

    @classmethod
    def execute(cls, source, motion, target, mode, guide_kind, cuts_json="[]", fps=24, actor=None,
                replace_alpha=None, protect=None, source_audio=None):
        plan = prepare_performance(source, motion, target, cuts_json, mode, guide_kind, fps, actor=actor,
                                   replace_alpha=replace_alpha, protect=protect, source_audio=source_audio)
        return io.NodeOutput(plan, len(plan.edges)-1)


class MiniMaxH3PerformanceConditionT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 Performance · Condition Shot / 单镜条件 (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="Condition one cut-isolated shot using explicit media roles. Optional clean target "
                        "midframe is a native guide, not a hard compositor mask. Separate dialogue can drive "
                        "lip motion; never attach the original music automatically to the generator.",
            inputs=[PLAN.Input("plan"), io.Int.Input("shot_index", default=0, min=0, max=None),
                    io.Clip.Input("clip"), io.Vae.Input("video_vae"), io.Vae.Input("audio_vae"),
                    io.String.Input("prompt", multiline=True), io.Audio.Input("dialogue", optional=True),
                    io.Image.Input("midframe", optional=True), io.Int.Input("midframe_index", default=-1, min=-1, max=None)],
            outputs=[io.Conditioning.Output("positive"), io.Latent.Output("av_latent"), SHOT.Output("shot"),
                     io.String.Output("report_json")])

    @classmethod
    def execute(cls, plan, shot_index, clip, video_vae, audio_vae, prompt, dialogue=None, midframe=None,
                midframe_index=-1):
        shot = performance_shot(plan, shot_index)
        if ((midframe is None and midframe_index != -1)
                or (midframe is not None and (type(midframe_index) is not int
                    or not 0 <= midframe_index < shot.stop - shot.start))):
            raise ValueError("Provide one target midframe and a shot-local frame index before model-only padding")
        if midframe is not None:
            midframe = _images(midframe, "target midframe")
            if len(midframe) != 1:
                raise ValueError("Provide exactly one target midframe")
        pictures, videos = shot_reference_inputs(shot)
        audio = shot_dialogue(shot, dialogue)
        _, h, w, _ = plan.source.shape
        positive, latent, _, _, _, report = build_conditioning(
            clip, video_vae, audio_vae, prompt, w, h, shot.model_frames, task_type="Ref2VA",
            audio_mode="lock_source" if audio is not None else "native", add_source_as_reference=audio is not None,
            prompt_primary_audio_ordinal=int(audio is not None), ref_images=pictures, ref_videos=videos,
            drive_audio=audio, reference_video_policy="model_minimum", allow_above_reference_area=True)
        guide = None
        if midframe is not None:
            positive, guide_report = append_branch_guide(positive, latent, midframe_index, vae=video_vae,
                                                         image=midframe, audio_vae=None, audio=None)
            guide = json.loads(guide_report)
        return io.NodeOutput(positive, latent, shot, json.dumps(dict(
            mode=plan.mode, source_span=[shot.start, shot.stop], model_frames=shot.model_frames,
            picture_roles=["target", "isolated_source_actor"] if plan.actor is not None else ["target"],
            video_roles=["source_with_subject_hidden", plan.guide_kind] if plan.alpha is not None else [plan.guide_kind],
            dialogue_used=audio is not None, original_audio_used_for_conditioning=False, native=report,
            guide=guide, human_quality_verified=False), ensure_ascii=False))


class MiniMaxH3PerformanceFinishT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 Performance · Finish Shot / 单镜合成 (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="Decode sampled video, remove only H3 model tail padding. Replace Performer keeps "
                        "untargeted RGB and explicitly protected occluders/companions; no generated audio output.",
            inputs=[SHOT.Input("shot"), io.Latent.Input("sampled_av"), io.Vae.Input("video_vae")],
            outputs=[TAKE.Output("take"), io.Image.Output("preview_frames")])

    @classmethod
    def execute(cls, shot, sampled_av, video_vae):
        video, _ = nested_av_parts(sampled_av)
        take = finish_performance_shot(shot, video_vae.decode(video))
        return io.NodeOutput(take, take.frames)


class MiniMaxH3PerformanceAssembleT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 Performance · Assemble / 原切点与原音轨 (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="Connect takes of the same plan in shot order. No blending or timing changes. "
                        "The source track keeps its original PCM waveform; choose an appropriate output codec.",
            inputs=[PLAN.Input("plan"), io.Autogrow.Input("takes", template=io.Autogrow.TemplatePrefix(
                        input=TAKE.Input("take"), prefix="take_", min=1, max=32))],
            outputs=[io.Image.Output("frames"), io.Audio.Output("original_audio"), io.String.Output("report_json")])

    @classmethod
    def execute(cls, plan, takes):
        frames, audio, report = assemble_performance(plan, sorted_autogrow_values(takes))
        return io.NodeOutput(frames, audio, json.dumps(report, ensure_ascii=False))


class MiniMaxH3PerformanceDeliveryT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 Performance · Save / 无损母版与审片 (EXP/T8)",
            category=CATEGORY, is_experimental=True, is_output_node=True,
            description="Join ordered shots and save verified FFV1 RGB + original float32 PCM. "
                        "The H.264/AAC browser copy is separately labeled lossy.",
            inputs=[PLAN.Input("plan"), io.Autogrow.Input("takes", template=io.Autogrow.TemplatePrefix(
                        input=TAKE.Input("take"), prefix="take_", min=1, max=32)),
                    io.String.Input("filename_prefix", default="performance")],
            outputs=[io.Video.Output("review"), io.String.Output("master_path"), io.String.Output("report_json")])

    @classmethod
    def execute(cls, plan, takes, filename_prefix):
        output = Path(folder_paths.get_output_directory()).resolve()
        root = (output / "T8_Performance").resolve()
        if output not in root.parents:
            raise ValueError("Performance delivery directory escaped ComfyUI's output root")
        dest, report = deliver_performance(plan, sorted_autogrow_values(takes), root, filename_prefix)
        review = dest / "review.mp4"
        relative = review.relative_to(output)
        item = ui.SavedResult(relative.name, relative.parent.as_posix(), io.FolderType.output)
        return io.NodeOutput(InputImpl.VideoFromFile(str(review)), str(dest / "master.mkv"),
                             json.dumps(report, ensure_ascii=False), ui=ui.PreviewVideo([item]))


NODES = [MiniMaxH3PerformancePlanT8, MiniMaxH3PerformanceConditionT8,
         MiniMaxH3PerformanceFinishT8, MiniMaxH3PerformanceAssembleT8, MiniMaxH3PerformanceDeliveryT8]
