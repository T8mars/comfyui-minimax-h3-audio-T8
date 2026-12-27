# Sulphur-3 Corrector

用 ComfyUI 画布时，打开 [文生音视频示例](S3_Corrector_T2VA_EXP.json)。[API 版](S3_Corrector_T2VA_EXP_API.json) 用于程序提交，不是另一张画布。

1. 底模由原有模型加载器读取。将 `s3_corrector.safetensors` 放在 `ComfyUI/models/loras/`，旧目录 `models/h3_correctors/` 也支持。
2. 用 **H3 Sulphur · Corrector 加载** 选择文件，把输出接到 Corrector 应用节点，再将修正后的模型接到采样链。Corrector 是独立网络，不能当普通 LoRA 加载。
3. 先保持示例的步数和时间表，固定种子，对照接入与旁路 Corrector 的结果。

[接线、参数与兼容性](../../../docs/SULPHUR3_CORRECTOR.md)
