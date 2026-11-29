# H3 动作增强（实验接线）
- QNorm_Single_EXP.json：单采。修改动作强度，固定 seed 比较。
- QNorm_Pika_6plus3_EXP.json：普通 Pika 双采，保留原有两个 LoRA 分支和 3D 潜空间放大。选自己的首尾图；一采、二采分别调。默认 0.5/0。
- 对应的 _API.json 供 Comfy API 使用；在画布打开不带 _API 的文件。原工作流未被覆盖。

[节点参数、适配与边界](../../../docs/MOTION_QNORM.md)。没有要求下载新底模。
