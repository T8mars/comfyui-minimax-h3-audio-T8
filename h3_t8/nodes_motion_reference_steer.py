"""Experimental H3 motion reference controls. Does not change default generation."""
import json
import logging

from comfy_api.latest import io

CATEGORY = "T8/MiniMax H3/References/Experimental"
MODES = ["off", "full_frame", "feathered_roi", "reference_v"]
SCHEMA = "t8.h3_motion_reference_steer.v1"

class MiniMaxH3MotionReferenceSteerEXPT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__, display_name="H3 区域参考动作引导 / Motion Ref-Steer (EXP/T8)",
            category=CATEGORY, is_experimental=True,
            description="为指定目标时间片添加视觉参考／邻帧注意力偏置，可限画面矩形并向内羽化。"
                        "ROI限制的是直接偏置，不锁定区域外像素。参考 V 增益影响所有查询。"
                        "默认关闭；保留现有注意力实现和所选模型/LoRA。",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("mode",options=MODES,default="off"),
                io.String.Input("latent_slices",default="",tooltip="从 0 开始的目标潜空间时间片，例 1-7,10。不是成片帧号。留空不添加 logit 偏置。"),
                io.String.Input("blocks",default="20-29",tooltip="实际 DiT 层索引，例 20-29；已有替换的层不会被覆盖。"),
                io.String.Input("roi",default="0.25,0.15,0.75,0.85",tooltip="目标画布归一化 x0,y0,x1,y1。仅 feathered_roi 使用。"),
                io.Float.Input("feather",default=0.15,min=0.0,max=0.5,step=0.01),
                io.Float.Input("reference_bias",default=0.0,step=0.05,tooltip="对视觉参考 key 的加性 logit 偏置。"),
                io.Float.Input("neighbor_bias",default=0.0,step=0.05,tooltip="从相邻时间片 key 的 logit 减掉这个量；不会压制同一片。"),
                io.Float.Input("v_gain",default=1.0,min=0.0,step=0.05,tooltip="参考 V 的全局倍率；独立 ROI 对照请保持 1。"),
                io.Int.Input("query_chunk",default=192,min=1,advanced=True,tooltip="掩码 SDPA 每次处理的查询行；减小可限制临时显存。"),
            ],
            outputs=[io.Model.Output("model"), io.String.Output("setup_report")]
        )

    @classmethod
    def execute(cls,model,mode="off",latent_slices="",blocks="20-29",roi="0.25,0.15,0.75,0.85",
                feather=0.15,reference_bias=0.0,neighbor_bias=0.0,v_gain=1.0,query_chunk=192):
        if mode=="off":
            return io.NodeOutput(model,json.dumps({"schema":SCHEMA,"status":"off_identity"}))
        try:
            from .motion_reference_steer import Recipe, select
        except ImportError as exc:
            logging.getLogger(__name__).warning("Motion Ref-Steer left the MODEL unchanged: %s",exc)
            return io.NodeOutput(model,json.dumps({"schema":SCHEMA,"status":"delegated","reason":"missing_native_attention_api"}))
        params=Recipe.parse(mode,latent_slices,blocks,roi,feather,reference_bias,neighbor_bias,v_gain,query_chunk)
        chosen,report=select(model,params)
        return io.NodeOutput(chosen,json.dumps(report.snapshot(),ensure_ascii=False))

class MiniMaxH3MotionReferenceSteerAuditEXPT8(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.__name__,display_name="H3 区域参考动作引导 · 实际审计 (EXP/T8)",
            category=CATEGORY,is_experimental=True,is_output_node=True,
            description="接入引导节点的 MODEL，并连接实际采样后数据；报告已执行的层、偏置查询数和旁路。",
            inputs=[io.Model.Input("model"),io.AnyType.Input("after_sampling")],outputs=[io.String.Output("report_json")]
        )

    @classmethod
    def execute(cls,model,after_sampling):
        try:
            from .motion_reference_steer import audit_model
        except ImportError:
            result={"schema":SCHEMA,"status":"not_installed","reason":"missing_native_attention_api"}
        else:
            result=audit_model(model)
        raw=json.dumps(result,ensure_ascii=False)
        return io.NodeOutput(raw,ui={"text":[raw]})

    @classmethod
    def fingerprint_inputs(cls,**kwargs):
        return float("nan")

NODES=[MiniMaxH3MotionReferenceSteerEXPT8,MiniMaxH3MotionReferenceSteerAuditEXPT8]
