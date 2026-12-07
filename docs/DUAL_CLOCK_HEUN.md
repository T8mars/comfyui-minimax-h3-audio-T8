# MiniMax H3 双时钟 Heun（可选）

在高级 ComfyUI 工作流中添加 **MiniMax H3 Dual-Clock Heun / 音画双时钟 Heun (EXP/T8)**。
输入原模型和本次使用的 H3 嵌套音画 latent。输出的 MODEL 接 guider；SAMPLER 和 SIGMAS 接 SamplerCustomAdvanced；
latent 仍接到采样器的 latent_image。已有 Euler 节点和工作流不变，节点不会自动安装或切换加速 LoRA。

| 设置 | 含义 |
| --- | --- |
| steps | 视频与音频共用的区间数，不是前向次数；两个轨道的 sigma 各自计算 |
| shift_video / shift_audio | 分别控制图像与声音的时间网格，默认 12 / 3 |
| 完整轨迹以 0 结尾 | 前 N−1 个区间各做两次联合前向；最后一个区间只做预测，不在 sigma=0 求导；共 2N−1 次联合前向 |
| 使用非零终点的 SIGMAS 切片 | 保留最后一次校正；N 个区间共 2N 次联合前向，不能与完整成片混为一谈 |

校正在联合预测状态上评估，使用各自时钟的步长。旧式 Core 的音频输出带有随 sigma 变化的缩放，
两个评估点要分别去除；新版 Core 返回音频时钟的原始速度。音频遮罩延续原 Euler 规则：完全锁定的部分使用平直视频时钟，
可编辑部分使用独立音频时钟，软边在两者之间。进度回调按区间更新，不把一次区间更新误当作一次模型前向。

做同预算对照时，例如比较 Heun 4 步和 **Multi-Rate Euler 7/7**，保留同一个底模、提示词、素材、分辨率、两种 shift、
LoRA、seed 及解码器。Heun 多一次端点校正并不保证任意素材画质、声音或速度优于 Euler；也没有声称专用 PDD 或蒸馏 sigma 网格
可以直接照搬。这不是一个加速模型。解析小场和实际生成的观察结果只适用于各自的验证输入。
