# v1.118.0 · EverWorld Omni Turbo 原生 6 步与 3D 双采

**第一次使用请选择 02 全任务双采；只想先看原生效果请选择 01。** 普通提示词即可。沿用现有 H3 文本编码器、视频 VAE 和音频 VAE，不需要提示词增强器或额外启动服务。

## 下载与更新

- [节点安装包](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.118.0/T8_v1.118.0.zip) · [四份工作流和两张示例参考图](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.118.0/T8_EverWorld_Workflows_v1.118.0.zip) · [SHA256SUMS](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.118.0/SHA256SUMS.txt)
- 使用 Git 或 Manager 更新，或者解压节点安装包到同一插件目录，确保 `__init__.py` 在插件目录根部。重启 ComfyUI 并刷新浏览器。此前安装过临时增量版 `ComfyUI-T8-EverWorld-Omni-Local` 的用户，更新主包后请先把临时版移出 `custom_nodes`，避免重复加载。
- [模型和原生工作流](https://huggingface.co/EverWorld/EverWorld-Omni-1.0-ComfyUI) · [T8 接线说明](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/blob/v1.118.0/docs/EVERWORLD_OMNI.md)。模型权重不随安装包分发。在 UNETLoader 中选择本机的 **Turbo** 整模，文件名可以不同。已有权重无需重复下载。不要给 Turbo 再套加速 LoRA；Base 50 步不使用这份曲线。
- 继续使用 Tela 的用户无需更换引擎，[上一版的 Tela 工作流和可选 Windows 引擎](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/tag/v1.117.1) 仍适用。EverWorld 这次走原生 ComfyUI。

## 如何使用

1. **全任务条件**按接线识别文生、首帧、尾帧、首尾帧、多参考和组合参考；可接参考视频、同序号视频原声及独立参考音频。组合模式的首尾帧不占 `<Picture 1>`，第一张参考图仍然是 1。
2. **Turbo 调度**一采用官方 LCM 六步，二采默认截取末两步 `0.571428571 → 0.333333333 → 0`。这是 T8 的第二遍细化方案，不是另一份官方权重。两遍共享同一底模、噪声节点和种子。
3. **二采条件对齐**在 3D 潜空间放大后按新尺寸重编码首尾帧，复用文本和参考条件。第二遍音画共同去噪，默认分别保存两版 MP4。03、04 的参考图可以换成自己的素材。

## 验证范围

新增 3 个节点，保留原有 856 个节点的注册顺序和接口。实测环境：ComfyUI 0.50.0、RTX 4060 Ti 16 GB、非剪枝 Turbo INT8 ConvRot、本地 H3 3D FP16 放大模型。验证 7 种接线和一组较长复测，共 8 对音视频，896×512 → 1344×768、24 fps，最长 124 帧（约 5.17 秒）。结果覆盖这些接线与文件解码，不是对所有权重、15 秒长片或人物一致性的承诺。

## English

EverWorld Omni Turbo now runs in native ComfyUI with three T8 nodes and four example graphs. Start with **02** for 6+2 or **01** for the original six steps. Select your own Turbo checkpoint. No extra acceleration LoRA, prompt enhancer or external inference server is required. For **03/04**, use the supplied input images or load your own. First and last frames do not consume reference picture numbers in Compose2VA. The optional second pass is a T8 extension using a learned H3 3D latent upscaler and the final two LCM transitions. Remove the temporary local add-on after upgrading, restart ComfyUI and reload the browser. No model weights are included.
