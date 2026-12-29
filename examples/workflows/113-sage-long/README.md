# H3 Sage 长视频防灰 · 单采和双采

防灰功能已经内置于 **MiniMax H3 Audio T8 v1.119.0**。只更新原来的主包，不要另外安装同名防灰插件。采用这条路线时，还需要能够正常运行的 KJNodes 与 SageAttention。将下面任意一个 JSON 拖到画布，并选择本机已有的模型和素材。01–03 也可以从插件工作流模板中打开。

| 画布 | 适用场景 |
|---|---|
| [01 · EverWorld 单采 6 步](01_EverWorld_单采6步_Sage防灰.json) | 看单路接线：KJ → 防灰 → BasicGuider。 |
| [02 · EverWorld 双采 6+2](02_EverWorld_双采6+2_Sage防灰.json) | **推荐先用**。共享一份 MODEL，保护一次后分给两路 BasicGuider；保留 LCM 尾段和 3D 潜空间放大。 |
| [03 · H3 独立双采 4+4](03_H3_独立双采4+4_Sage防灰.json) | 两条 LoRA / KJ 分支分别保护，使用普通提示词。改变方案后换未使用的 chain_id。 |
| [04 · 约 20 秒高显存测试](04_高显存边界测试_约20秒_非默认.json) | 仅做边界验证，不是默认预设，不列入常用模板。 |

- **01 / 02 / 04** 选择 EverWorld Omni Turbo，配合 H3 文本编码器和音视频 VAE，不需额外加速 LoRA。**03** 需 H3 FL2VA 和示例中的 LoRA，零强度的可选 LoRA 也要选本地有效文件。双采需要 H3 3D 潜空间放大权重。下载包不附模型。
- 不接 KJ 的工作流不需要防灰节点。只接 MODEL，不改 SIGMA、采样器或音频线。短片与分窗任务通常不触发。节点的 `armed` 表示已挂载，触发看控制台 `[T8 Sage Guard]`。
- **04**：481 帧，约 20 秒，896×512 → 1792×1024，6+2。按无参考、128 文本 token 的示例，Core 第一遍约 65,348 行、第二遍约 256,196 行。实际依输入而定；这张图的导入及提交前校验不等于整片实测。不要在显存不足的机器上直接排队。

[查看节点接法、原理和验证范围](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/blob/v1.119.0/docs/H3_SAGE_LONG_GUARD.md)
