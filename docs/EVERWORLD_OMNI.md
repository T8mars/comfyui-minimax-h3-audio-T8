# EverWorld Omni 1.0 Turbo · T8

[上游模型及五种任务](https://huggingface.co/EverWorld/EverWorld-Omni-1.0-ComfyUI) · [上游工作流](https://huggingface.co/EverWorld/EverWorld-Omni-1.0-ComfyUI/tree/c31979245877d29ce1ed3277d5f78e90b5dd1a07/workflows) · [T8 示例](../examples/workflows/112-everworld-omni)

## 选哪个工作流

| 文件 | 用途 |
| --- | --- |
| `01_Turbo_6.json` | 首次测试或只出原生 6 步。 |
| `02_Turbo_6plus2.json` | 通用双采。默认文生，按需连素材。 |
| `03_MultiRef_6plus2.json` | 参考图 1 + 2。替换两张输入，并同步更新普通提示词。 |
| `04_Compose_6plus2.json` | 固定首帧并加参考。可继续接尾帧、声音和更多参考。 |

工作流位置 `examples/workflows/112-everworld-omni`。03 / 04 示例使用测试片抽帧 `EW_start.jpg`、`EW_end.jpg`；从示例目录的 `input` 文件夹复制到 `ComfyUI/input`，也可直接在 Load Image 中选自己的图片。无须提示词增强器、Prompt Relay、外部 API、额外推理服务、Sol-Attn 或 RelayVSR。后两者可按需另接，RelayVSR 后处理不算 H3 二采。
另有 [05 · Tela 本地 6+2](../examples/workflows/112-everworld-omni/05_Tela_Turbo_6plus2.json)，使用一张自己的参考图。默认 896×512 → 1120×640，73 帧。见 [Tela 设置及参数](RELEASE_1.119.3.md)。以下参数和全任务说明仅适用于原生 01–04。

## 模型

使用有原生 MiniMax H3、Add Guide 及潜空间放大支持的 ComfyUI。示例中按本地文件命名，换名后请在加载器中选择自己已有的文件。加载器不会按名称替换模型，也不会自动给整模再叠加加速 LoRA。

| `ComfyUI/models` 下的目录 | 示例文件 |
| --- | --- |
| `diffusion_models` | `everworld_omni_1.0_turbo_int8_convrot_r.safetensors`（本地名称；下载的文件名不同请在加载器手选，无需重命名） |
| `text_encoders` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`，类型 `minimax` |
| `vae` | `minimax_h3_video_vae_int8_convrot.safetensors` 与 `minimax_h3_audio_vae_fp32.safetensors` |
| `latent_upscale_models` | `minimax_h3_latent_upscaler_3d_fp16.safetensors`，只在双采需要 |

支持加载器内选择其他已注册目录或权重，质量及兼容性取决于所选模型。这里验证的是 Turbo INT8 非剪枝版，不将其冒充为上游后续的 Pruned 版。Base 50 步请使用上游 Base 调度，不要照搬此处的 Turbo 参数。模型文件不随代码分发。

## 同一入口，不同任务

在 `H3 EverWorld Omni · 全任务条件` 直接写普通提示词，不用切换底模或手动选择任务。先断开不用的素材连线，清空提示词不等于断线。

| 连线 | 识别结果 |
| --- | --- |
| 不连素材 | T2VA，文生音视频 |
| `first_frame` | I2VA，首帧 |
| `last_frame` | L2VA，仅尾帧（T8 借助 Core 增补） |
| 首 + 尾 | FL2VA |
| 参考图、视频或音频，不连首尾 | Ref2VA |
| 任何首尾锚点 + 参考素材 | Compose2VA |

组合模式先做原生 ReferenceToVideo，再对首尾调用 AddGuide。不要把首尾帧算进参考图编号：首帧 + 一张人物参考图时，人物仍写 `<Picture 1>`。多参考图按输入序号依次编号；参考视频输入是 24 fps 的图像帧批次，写 `<Video 1>`，其原声接同序号的 `ref_video_audio_0`。配对原声排在独立参考声音之前，因此有一轨视频原声时，第一份独立声音是 `<Audio 2>`。独立参考声音不是锁定原声。

## 原生 6 步与扩展二采

- 官方 Turbo：BasicGuider（CFG 1），原生 LCM，已经移位的 Sigma 为 `1 → 0.972972973 → 0.923076923 → 0.8 → 0.571428571 → 0.333333333 → 0`，不再次 shift；不等同普通 6 步调度。
- 双采按多参 V1 的做法扩展，非官方独立训练的二采模型。把一采 `denoised_output` 送入原生 H3 3D 潜空间放大，仅改变视频空间尺寸，保留音频潜变量。按实际放大尺寸重新编码首尾锚点，复用提示词和参考条件，不重复加载 UNet。
- 二采用同一个噪声节点和 LCM，默认 `refine_steps=2`，即 `0.571428571 → 0.333333333 → 0`。改为 3 时从 `0.8` 开始，重绘幅度可能更大。一采始终是 6 步。二采音画共同去噪，成片的画面和声音来自同一遍，不是强锁一采音频。
- 默认 896×512 → 1344×768（宽高各 1.5 倍），24 fps，124 帧约 5.17 秒。帧数对齐到 `5 + 17n`。15 秒可用 362 帧，时长约 15.08 秒，需另测显存和耗时。双采两版分别保存至 `output/EverWorld`，一采前缀 `Turbo_6`，二采 `Turbo_6plus2`；手动改步数时可同步改文件前缀。
- 如果组合条件缺少 `MiniMaxH3AddGuide` 或加载器不识别 H3 3D upscaler，请核对 ComfyUI 版本及放大模型格式。不要把 2D 权重、像素超分模型或加速 LoRA 填进 3D 放大模型位置。
