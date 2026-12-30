# EverWorld Omni · 工作流 / Workflows

| 画布 / Graph | 用法 |
|---|---|
| 01_Turbo_6.json | 原生 6 步。先检查环境 / Native six-step baseline |
| 02_Turbo_6plus2.json | 推荐入口。全任务，默认文生 / All modes, starts from text |
| 03_MultiRef_6plus2.json | 两张参考图 / Two image references |
| 04_Compose_6plus2.json | 首帧加另一张参考图 / First frame + one reference |
| [05_Tela_Turbo_6plus2.json](05_Tela_Turbo_6plus2.json) | Tela 本地直跑，单参考图 6+2 / Local Tela, one reference image |
| [06_Tela_Direct_6plus2.json](06_Tela_Direct_6plus2.json) | 双图直连，1.3 倍潜放 / Two direct images, 1.3× upscale |
| [07_Tela_Direct_LoRA_6plus2.json](07_Tela_Direct_LoRA_6plus2.json) | 双图直连和普通 H3 LoRA / Two images and a selectable LoRA |
| [08_Tela_Drive_Audio_6plus2.json](08_Tela_Drive_Audio_6plus2.json) | 单人照片 + 原声驱动口播 / Portrait + original speech |

### 08 · 原声驱动 / Original speech

选择一张照片和一条录音。录音接「参考音频 1」，`audio` 选 `forced`，按实际时长调整帧数。口型可能提前，详见 [接线与实测](../../../docs/RELEASE_1.120.1.md)。

Select a portrait and a speech recording. Use the first standalone audio port and `audio=forced`. Adjust frames to cover the recording. Lip sync is approximate.

### 06–07 · 双图直连 / Two direct references

选择两张自己的图片，或把 input 中的 EW_start.jpg 和 EW_end.jpg 放入 ComfyUI/input。核对底模和潜放模型下拉项，07 还要选择 LoRA。采样 6+2，按宽高分别对齐到最近的 32 倍数；896×512 × 1.3 → 1152×672。详见 [使用说明](../../../docs/RELEASE_1.120.0.md)。

### 05 · Tela 本地直跑 / Local Tela

请先换成自己的参考图，再核对模型名和提示词。示例不包含测试图。使用已安装的 Tela 0.6.3，无须手动开启常驻服务。LCM 896×512 → 3D 潜放 → 1120×640，73 帧，只保存二采结果。见 [配置及参数](../../../docs/RELEASE_1.119.3.md)。

Select your own image, update the prompt and check local model filenames. Uses Tela locally, without a persistent server. Saves only the final video.

### 01–04 · 原生工作流 / Native workflows

1. 安装 MiniMax H3 Audio T8 v1.118.0 或更新版本，重启 ComfyUI 后把画布 JSON 拖入。选择已下载的 EverWorld Omni Turbo 权重、H3 编码器和音视频 VAE。双采另选 H3 3D 潜空间放大模型。示例中的 `_r` 后缀是本地名称，不要求改名。
2. 03、04 请将本目录 `input` 内的两张茶壶测试片抽帧放入 `ComfyUI/input`，或者直接选择自己的图片。换图后记得改提示词。文件名冲突时先改名再手动选择，不覆盖你的素材。
3. 全任务条件按连线决定模式：不接素材就是文生；连首帧或首尾即为图生；连参考图、视频、音频就是多参；可以同时接首尾及参考。首尾帧不占 `<Picture 1>`。默认一采 896×512，二采 1344×768，24 fps，124 帧。两个版本都保存到 `output/EverWorld`。

Install Audio T8 v1.118.0 or newer, restart ComfyUI and drop a graph onto the canvas. Select your local Turbo weights, the H3 text encoder, both VAEs and, for two-pass graphs, the H3 3D latent upscaler. For 03 and 04, copy the two sample images from `input` into `ComfyUI/input` or select your own. Update the prompt when replacing images. A first/last frame does not consume a reference number in Compose2VA. Both passes save to `output/EverWorld`.

[模型 / Weights](https://huggingface.co/EverWorld/EverWorld-Omni-1.0-ComfyUI) · [详细说明 / Guide](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/blob/v1.118.0/docs/EVERWORLD_OMNI.md)
