# H3 视频条件投影

想用小型编码器处理提示词或参考图时，在文本编码器和 H3 条件节点之间插入投影节点。投影权重放在 `ComfyUI/models/clip_projections/`；它不是底模或 LoRA。

- **有图片**：选 [4B 双图](2026-12-06_H3_4B_双图参考.json) 或 [8B 双图](2026-12-06_H3_8B_双图参考.json)。Qwen3-VL 编码器与 ClipProj 投影尺寸要匹配，保留参考图顺序。
- **只有文字**：选 Plato [2B](2026-12-06_H3_Plato_2B_纯文本.json) 或 [4B](2026-12-06_H3_Plato_4B_纯文本.json)。这里的文本投影不处理图像或视频条件。

不需要投影时沿用原来的 32B 路线。[适配表及常见错误](../../../docs/H3_VIDEO_CONDITION_PROJECTION.md)
