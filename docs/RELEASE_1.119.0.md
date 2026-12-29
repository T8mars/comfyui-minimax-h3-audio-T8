# v1.119.0 · KJ H3 Sage 长视频防灰

**防灰节点已并入 MiniMax H3 Audio T8 主包，不需要另装插件。** 仅使用 KJ H3 Sage 的工作流需要接入。更新后重启 ComfyUI，在节点搜索中输入 **H3 Sage**。已有工作流不自动改线，原来的 859 个节点接口保留。

## 下载

- [完整节点主包](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.119.0/T8_v1.119.0.zip) · [四份工作流](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.119.0/T8_Sage_Workflows_v1.119.0.zip) · [SHA256SUMS](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.119.0/SHA256SUMS.txt)
- 使用 Git 或 Manager 更新原有节点组，或将主包解压到原插件目录，确保入口 `__init__.py` 位于该目录根部。使用过同名测试插件的用户，先将测试插件移出 `custom_nodes`。不要叠加原始全局启动补丁。
- 工作流包只有 JSON 与说明，不是另一个节点包。KJNodes、SageAttention 和模型权重不随主包分发；不使用这条路线的用户无需追加依赖。

## 接线

在 **KJ MiniMax H3 Memory Efficient Sage Attention Patch** 后插入 **H3 Sage · 长视频防灰 (T8)**，输出接回原来的 MODEL 线。

- **01 单采 6 步**：一个防灰节点接 BasicGuider。
- **02 共享双采 6+2**：一个节点的输出同时接一采、二采。保留 EverWorld 的 LCM 曲线与 3D 潜空间放大。
- **03 独立双采 4+4**：两路 KJ 后各接一个，分别进 model_pass1 / model_pass2。
- **04 长序列压力图**：高显存环境可选，不作为默认模板。

只在当前模型分支遇到危险的张量跨度时分组处理。不会在启动时改全局 Sage 算子、替换模型或更改采样参数。是否触发取决于实际张量布局，不固定为某个秒数。

[详细接线与状态说明](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/blob/v1.119.0/docs/H3_SAGE_LONG_GUARD.md) · [工作流目录](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/tree/v1.119.0/examples/workflows/113-sage-long)

## 验证范围

RTX 4060 Ti 合成大跨度张量与实际 KJ 前向对照通过。四份工作流完成前端导入和后端提交前校验。没有用这些结果代替 50 系显卡或完整 20 秒视频画质验收。

## English

The optional **H3 Sage Long Guard** is built into MiniMax H3 Audio T8. Update the existing node group and restart ComfyUI. Connect it **after** KJ’s MiniMax H3 Memory Efficient Sage Attention Patch. Use one guard for a shared model, or one on each independent branch. No global kernel replacement or sampler changes. The first three graphs are normal examples; the fourth is a high-memory stress case. Tested with synthetic strided inputs and the KJ forward on an RTX 4060 Ti; this does not certify 50-series hardware or a complete 20-second render.
