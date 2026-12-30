# v1.119.3 · EverWorld Omni 1.0 Turbo × Tela 6+2

这次新增一张**单参考图、本地直跑**的工作流，原来 01–04 四张原生画布不变。**不需要手动启动常驻服务**，不改采样器代码，不需要额外的加速 LoRA。

## 使用

1. 下载 [05_Tela_Turbo_6plus2.json](../examples/workflows/112-everworld-omni/05_Tela_Turbo_6plus2.json) 拖入 ComfyUI。也可在 [GitHub Release](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/tag/v1.119.3) 取画布版或对应的 API JSON。API 文件用于程序提交，不要当作画布模板安装。
2. 在「加载图像」选择**自己的参考图**，修改提示词并保留 `<Picture 1>`。示例中的测试图文件名只是占位，不随包分发。将「极速生成」中的模型改成本机实际文件名，示例的 `_r` 不是强制后缀。
3. 选择 `tela_local`。已配置本地 Tela 的用户可以直接排队；首次使用见 [环境设置](TELA.md)。节点包不包含 Tela 或权重。实测使用 Tela 0.6.3、非剪枝 Turbo INT8、H3 INT8 文本编码器、FP16 视频 VAE、FP32 音频 VAE 和 H3 3D 潜空间放大模型。
4. 默认生成 73 帧、24 fps，保存最终带声 MP4 到 `ComfyUI/output/video/EverWorld/`。示例的资源策略为 `off`，不主动卸载 ComfyUI 模型；发生显存压力时可改为 `auto`。

## 为什么是 6+2

- 一采 896×512，LCM、CFG 1。节点中的 `steps=0` 表示由显式的七个采样点决定六步，不是跳过采样。保持 `shift` 留空。
- 3D 潜空间放大到 1120×640，再用 `refine`、LCM、`denoise=0.571428571`、`refine_steps=2` 做两步细化。灰色的 `split=4+2` 属于另一种模式，在这里不生效。
- 这是 Tela 的二采实现，不保证与原生 KSampler 逐像素相同。本次实测覆盖单参考图；若要原生全任务条件、多参或首尾组合，见 [原生工作流](EVERWORLD_OMNI.md)。

## English

Drop the canvas JSON into ComfyUI. Select your own image, keep `<Picture 1>` in the prompt, and match the checkpoint and 3D upscaler filenames to your installation. The sample image, model weights and Tela executable are not bundled. The default `tela_local` launches a local process, not a persistent HTTP service. Tested with Tela 0.6.3 and EverWorld Omni 1.0 Turbo INT8: six LCM steps at 896×512, 3D latent upscaling and two refinement steps at 1120×640. Only the final video is saved.
