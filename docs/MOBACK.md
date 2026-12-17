# MoBack-Turbo · 视频换景与主体重打光（T8 实验功能）

这是独立的四步视频编辑器，不是给 MiniMax-H3 打补丁的 LoRA。可以输入实拍素材，也能直接接 H3 的解码画面与原音。无需用户绘制遮罩；模型会重新生成画面，不能保证主体像素、文字或透明边缘完全不变。旧工作流不接新节点时行为不变。

## 连接方式

在 T8 / MiniMax H3 / Video / MoBack 下搜索 MoBack。示例见 [三个画布](../examples/workflows/110-moback/)。

1. **换景模型**：选 Turbo 目录、完整 Qwen3-VL 文件夹、Wan 2.1 VAE。目录模式下 high 和 low 都留在 (bundle)。手选模式则把已合并 Turbo 的高低噪专家放入 diffusion_models 并成对选择。不要使用 H3 权重。
2. **视频换景与重打光**：接加载器，再接 Load Video → video；或接 H3 解码后的 IMAGE 批次 → images，把音轨接 audio，填写原始 fps。二选一。VIDEO 使用原片的帧率和音轨。
3. **输出**：video 接 Save Video（已含选段音轨，无原声时保持静音）；images、fps 可供后续节点。report_json 记录处理帧数、补帧量、局部帧号、专家及请求设置。不会自动保存、上传或重生成声音。

| 模式 | reference_images | anchor_frames |
|---|---|---|
| A 文字换景 | 不接，提示词描述新环境和光线 | 留空 |
| B 背景参考图 | 1–3 张目标环境图，按批次顺序编号 | 单张留空对应起点；多张示例 0,24,48 |
| C 编辑关键帧 | 用“提取关键帧”选原帧，编辑背景后，按原顺序回接含主体的**完整已编辑画面** | 填写提取时使用的原片帧号 |

提示词可用 `<Video 1>` 指代视频，用 `<Picture 1>` 等指代参考图。描述想保留的服装、姿态与运动，不要把背景图当成编辑整帧。默认 strict 要求参考图与原片同宽高；resize 会拉伸到原片大小，画幅不一致时建议先手动裁切。

示例展示 49 帧、seed 42。使用自己的素材时请替换 Load Video / Load Image 的文件，并调整提示词、原片帧号和处理长度。示例文件名只是输入位置，不随插件分发媒体或模型。A 使用 PyTorch 注意力，B、C 使用 auto。本机实测使用同一段 864 × 480 的绿幕原片；C 的参考为 A 的首帧，参考帧中的小字等瑕疵也可能被传播。

## 时长、画幅和内存

- start 为从 0 起算的原片帧号。stride 为取帧间隔，输出 fps = 原 fps / stride。num_frames 为选取后的帧数，0 表示从起点取至结尾。锚点必须唯一且位于实际取到的原片帧上。比如起点 10、间隔 2、取 25 帧，可以填 10,34,58，对应片段内 0,12,24。
- 示例默认取 49 帧；短片改为 0。对非 4n+1 帧数，仅在推理内部重复最后一帧补齐，输出裁回选取长度。按原片时间裁切音频，不对声音变速、不把补帧计入导出。按固定帧率输出，不保留 VFR 逐帧时间戳。
- original 内部对齐后裁回原尺寸；max_side 只缩小，固定画幅 fixed 的宽高需符合 VAE 和 DiT 的对齐要求（官方模型 16 的倍数）。长片请先分镜，尤其不要在低显存机器上直接选择数分钟的全片。VIDEO 通过 Core 的 get_components 解码，长输入也会占用主机内存。
- 4 步由官方 LightX2VFourStep 调度，shift=5，前两步高噪、后两步低噪，不再叠加普通加速 LoRA。auto 按设备选择卸载策略，16GB 优先 FP8 + ultra_low_vram；attention 可选 pytorch 或 Triton。推理所需显存还与画幅、帧数、其他程序有关。失败会报出错误，不使用原片或其他结果冒充成片。

## 模型与依赖

使用 [官方权重](https://huggingface.co/ShaoDingBao/MoBack-Turbo/tree/main/comfyui)，只选一种精度的配对专家，以下为 FP8 示例。另需 [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) 和 [Wan VAE](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B/blob/main/Wan2.1_VAE.pth)。

```text
ComfyUI/models/
  moback/MoBack-Turbo/
    moback_turbo_high_fp8_e4m3fn_scaled.safetensors
    moback_turbo_low_fp8_e4m3fn_scaled.safetensors
    query_contract.json
    query_ema.safetensors
  text_encoders/Qwen3-VL-8B-Instruct/    # 完整 HF 目录，也可放入 LLM
  vae/Wan2.1_VAE.pth
```

安装后刷新模型列表。上游四个 FP8 包文件的校验值见 [校验清单](../h3_t8/moback_vendor/MoBack-Turbo-FP8.sha256)。不要误用 Stage-1 文生视频的 Query。推理依赖见 [可选清单](../requirements-moback.txt)，只在用到加载器时导入；不需要另装 ComfyUI-MoBack 插件。请在 ComfyUI 使用的 Python 环境内检查依赖，避免替换已有 Torch。需要支持 BF16 的 CUDA GPU。

[MoBack 原项目](https://github.com/Orange-3DV-Team/MoBack) · [上游 ComfyUI 节点](https://github.com/ShaoDingBao/ComfyUI-MoBack) · [第三方声明](../THIRD_PARTY_NOTICES.md)
