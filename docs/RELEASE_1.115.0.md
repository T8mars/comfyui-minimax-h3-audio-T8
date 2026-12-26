# v1.115.0 · H3 Tela 潜空间双采

新增 **H3 Tela · 潜空间双采 / Two Pass (T8)**（`MiniMaxH3TelaTwoPassT8`）。原有 854 个节点保持顺序和接口，新增 1 个，共 855 个。使用原生采样不需要安装 Tela，旧版 Options 的分段设置仍可用。

## 从一张图开始

1. 从[本版附件](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/tag/v1.115.0)下载 `T8_v1.115.0.zip`，或更新现有节点并重启。不要重复安装两份。按[环境配置](TELA.md)单独准备 Tela、FFmpeg 和模型，先检查 `tela_local`。
2. 解压[工作流包](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.115.0/T8_Tela_Workflows_v1.115.0.zip)。根目录 **01** 适合快速试效果，**02** 适合在完整一采之后细化。把画布 JSON 拖进 ComfyUI，选择自己的图片并修改提示词。参考图示例保留 `<Picture 1>`，首帧示例不需要。
3. 创建自己的画布时连接 **加速与采样 → 潜空间双采 → 极速生成 → Save Video**。在极速生成设置一采宽高，在双采节点填放大器文件名和目标宽高。旧 Options 的 `upscaler / split / high_size` 留空。模型与 LoRA 不必在两段之间重载。

| 路线 | 示例 | 实际步骤 |
| --- | --- | --- |
| 同表分段 `split` | 01 Pika 4+2 | 六步表先走四步，经 3D 潜放后续走两步。不是额外加两步。 |
| 完整细化 `refine` | 02 Pika 6+3 | 先走完六步，经 3D 潜放，降噪 0.80，再独立走三步。 |
| 普通或 Turbo | 03、04、07 | 八步表分成 4+4；03 和 04 用首帧，07 用参考图。裸底模八步是短表对照。 |
| 进阶细化 | 05、06 | 05 按原表尾段细化；06 改用 Euler 二采，目标 1344×768。 |

**注意**：不要在六步表上用 `split=6+3`。自定义表下 `steps=0` 由表决定步数；`refine_steps=0` 表示从选定降噪位置沿用尾段，换表后不保证正好三步。二采可独立选采样器，不支持中途更换底模或另设二采种子。

## 示例用到的权重

以下路径均相对于模型根目录；文件名是示例的默认选择，不是模型白名单。常驻模式在服务端准备模型，不要给已加载 Pika 的服务重复添加同一 LoRA。

| 目录 | 文件 |
| --- | --- |
| `diffusion_models` | `minimax_h3_ref2va_pruned_int8_convrot.safetensors`；03、04 用 `minimax_h3_fl2va_pruned_int8_convrot.safetensors` |
| `latent_upscale_models` | `minimax_h3_latent_upscaler_3d_fp16.safetensors` |
| `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| `loras` | Pika 用 `pika_h3_flex_ref2va_v1_bf16.safetensors`；04 用 `minimax_h3_fl2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors` |
| `vae` | 原生对照用 `minimax_h3_video_vae_fp16.safetensors` 和 `minimax_h3_audio_vae_fp32.safetensors` |

## 工作流与验证范围

- 工作流包包括 7 份直跑、2 份常驻服务、5 份原生对照及对应的 14 份 API JSON。不含权重、引擎、参考素材或凭据。API 示例须先把自己的图片放进 input 并在 LoadImage 指定实际文件名。
- 双采验证使用 896×512 一采、1120×640 或 1344×768 输出，73 帧、24 fps。实际测试涵盖 Pika 4+2、6+3、普通和 Turbo 4+4 等。直跑报告把请求、引擎观察值和解码结果分开，未观测的计数不会作为实测值。不同后端不保证逐帧一致或固定加速比。
- 本地直跑使用独立引擎，不继承 ComfyUI MODEL 上的补丁。常驻服务使用参考图时，请看[服务修订版说明](TELA.md)。本版附带的 **可选独立补丁包** 与 v1.114.0 的 RefFix1 相同；已安装者不必重复替换。
