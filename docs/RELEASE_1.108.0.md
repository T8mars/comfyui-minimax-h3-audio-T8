# v1.108.0 · H3 Motion Q-Norm

新增可选 **H3 动作增强 / Motion Q-Norm (T8 EXP)**。接在底模、所选 AdaLN 头和 LoRA 之后、Guider 之前。不改写模型，不需要单独下载供体权重。强度 0 原样旁路；1 表示完整参考增益，不表示两倍动作速度。

- 安装包注册 **807 个节点**，保留原有 806 个。附[单采与常规分辨率 Pika 6+3 双采](../examples/workflows/100-motion-qnorm/README.md)的 UI/API 示例；双采共用底模，各自选择 LoRA 与动作强度，并保留学习型潜空间放大器。示例须换成自己的输入素材。
- 实际 GPU 采样覆盖无外挂头、外挂 REF AdaLN、已烘焙头，以及文档列出的 FL／REF、FP8、HyperFlow Flash 和 FastH3 V2 配方。双采复用同一一采结果，验证了两路开关独立。未知裁层映射不盲套曲线；未验证组合不作画质保证。
- 60 段配对片与 8 组盲审没有得到通用默认值。7 组开关对照为开启更好 2、关闭更好 2、相近 3；另一组原曲线与柔峰相近。建议按镜头对照，不默认开启，不作为去拖影或口型修复。
- Sulphur-3 Corrector 也支持在 `models/loras/` 中查找模型；旧 `models/h3_correctors/` 不受影响，同名时优先旧目录。

[节点接法、实测范围和限制](MOTION_QNORM.md) · [众多已审示例中的 22 套创作工作流](../examples/workflows/98-nov12-reviewed/README.md) · [更新日志](../CHANGELOG.md)
