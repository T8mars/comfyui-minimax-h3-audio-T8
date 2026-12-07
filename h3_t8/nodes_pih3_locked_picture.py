"""Opt-in T8 delivery node; never replaces a previous file or a continuation latent."""
import json
from pathlib import Path
import uuid

import folder_paths
from comfy_api.latest import InputImpl,io,ui
from comfy.nested_tensor import NestedTensor

from .pih3_locked_picture import mux_locked_picture
from .audio_first import audit as audit_audio_first


class MiniMaxH3LockedPictureAudioSaveEXPT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__,
            display_name="H3 · 锁画面换音并保存 / Replace Soundtrack (EXP/T8)",
            category="T8/MiniMax H3/Audio/Experimental",is_output_node=True,is_experimental=True,
            description="选择已保存的原视频，接入新音轨。只编码音频；逐包复核画面内容、PTS 和 DTS 原样保留后才保存新 MP4。"
                        "使用完整原视频文件（不裁切、不从 IMAGE 重编码）。不覆盖原片，也不碰续拍 latent。",
            inputs=[io.Video.Input("picture"),io.Audio.Input("replacement_audio"),
                    io.String.Input("filename_prefix",default="P47/LockedPicture"),
                    io.Int.Input("aac_kbps",default=96,min=16,max=512,step=1)],
            outputs=[io.Video.Output("video"),io.String.Output("report_json")])

    @classmethod
    def execute(cls,picture,replacement_audio,filename_prefix,aac_kbps):
        source=picture.get_stream_source()
        if not isinstance(source,(str,Path)):
            raise ValueError("Use Load Video on a materialized original video file")
        window=getattr(picture,"get_active_trim_window",None)
        crop=getattr(picture,"get_active_crop_rect",None)
        if (callable(window) and tuple(window())!=(0.,0.)) or (callable(crop) and crop() is not None):
            raise ValueError("A virtual trim or crop cannot be packet-copied. Save the chosen picture as a file first.")
        w,h=picture.get_dimensions()
        dest,stem,_,subfolder,_=folder_paths.get_save_image_path(filename_prefix,folder_paths.get_output_directory(),w,h)
        file=f"{stem}_{uuid.uuid4().hex[:12]}.mp4"
        path=Path(dest)/file
        report=mux_locked_picture(source,replacement_audio["waveform"],replacement_audio["sample_rate"],path,aac_kbps)
        meta=json.dumps({**report,"file":path.as_posix()},ensure_ascii=False)
        return io.NodeOutput(InputImpl.VideoFromFile(str(path)),meta,
                              ui=ui.PreviewVideo([ui.SavedResult(file,subfolder,io.FolderType.output)]))


class MiniMaxH3PiH3FreezeAudioFinalizeEXPT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__,
            display_name="H3 pi-H3 · 冻音归档 / Finalize Frozen Audio (EXP/T8)",
            category="T8/MiniMax H3/Audio/Experimental",is_experimental=True,
            description="确认整段采样确实使用了锁音遮罩及同一音源。清除浮点往返误差，逐字节还原原始音频 latent；"
                        "不替换视频 latent。另一路输出完整保留未经修改的实际采样结果。",
            inputs=[io.Latent.Input("frozen_source"),io.Latent.Input("locked_sampler_input"),io.Latent.Input("sampled")],
            outputs=[io.Latent.Output("continuation"),io.Latent.Output("original_sample"),io.String.Output("report_json")])

    @classmethod
    def execute(cls,frozen_source,locked_sampler_input,sampled):
        original,text=audit_audio_first(frozen_source,locked_sampler_input,sampled)
        effect=json.loads(text)
        video,_=original["samples"].unbind()
        _,frozen=frozen_source["samples"].unbind()
        result=dict(original)
        result.pop("noise_mask",None)
        result["samples"]=NestedTensor((video,frozen))
        return io.NodeOutput(result,original,json.dumps({
            "schema":"t8.pih3.frozen_audio_finalize.v1",
            "verified_sampler_kept_audio_within_numeric_tolerance":True,
            "raw_sampler_audio_was_bit_exact":effect["audio_exact"],
            "raw_sampler_max_abs_error":effect["max_abs_difference"],
            "restored_audio_sha256":effect["source_sha256"],
            "original_sample_unchanged":True,
            "video_latent_reused_without_copy_or_reencoding":True,
            "frozen_stage_mask_removed_from_continuation":True,
        },ensure_ascii=False))


NODES=[MiniMaxH3LockedPictureAudioSaveEXPT8,MiniMaxH3PiH3FreezeAudioFinalizeEXPT8]
