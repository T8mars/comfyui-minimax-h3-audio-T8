# H3 AnyFlow 2.0 四步配方（EXP）

AnyFlow 2.0 用一组主体适配权重，以及针对当前去噪区间的**视频与音频输出校正**。它不是 HyperFlow，也不能把完整包或步头放进普通 LoRA 加载器来代替本配方。节点只在接入时生效，不改旧工作流、导演台预设或模型默认值。

## 选哪一个节点

| 文件结构 | 节点 | 放置与选择 |
|---|---|---|
| 作者发布的完整 EMA `.pt` | **H3 AnyFlow 2.0 · 完整权重四步 / Full** | 完整文件放到 `ComfyUI/models/loras/` 或已配置的 LoRA 路径，只选一个文件。运行的是原权重中的 128 区间基，不使用拆分文件。 |
| 主体和四份步头 safetensors | **H3 AnyFlow 2.0 · 主体＋四步头 / Split** | 主体和四份步头放到同一模型目录。主体填 body，按 1→4 填四个步头槽；各步只使用对应的一份音画步头。 |

文字生成用 T2VA 配方，双参考素材用 Ref2VA 配方。已验证的是 33B H3 FL2VA / Ref2VA INT8 ConvRot 底模。节点不按底模文件名或来源限制用户选择，张量尺寸或真实接口不符会明确报错。拆分文件自带的来源和步序声明不一致时只发提示，不改文件顺序。原 MODEL 上的用户 LoRA 与补丁继续保留；已存在的自定义输出 callable 可委托时也会保留。未知组合未获画质认证。

## 连线与步数

1. 用 **MiniMax H3 Audio Conditioning** 生成正向条件和 AV latent，音频模式选 `native`。MODEL 可以先走自己选择的普通 LoRA／注意力链。
2. 把节点的 MODEL 和正向条件连接 **BasicGuider**（CFG 1）。把同一份 AV latent、**RandomNoise**、配方节点给出的 SAMPLER 和完整 SIGMAS 接到 **SamplerCustomAdvanced**。
3. 解码、裁切到实际帧数并保存。输出报告说明准备的配方、音画 sigma、注册权重和警告；**“已准备”不等于已采样**。

匹配发布配置的四个区间，视频 shift **12**、音频 shift **3**，原始末步系数 **0.6**。音画独立更新，不把普通 Euler 的同一套视频 sigma 同时用于音频。作者 T2VA 的演示脚本也给过 0.5；本文对照采用官方两份推理配置与拆分版一致的 **0.6**。不要截取这套四区间 SIGMAS 当作低噪二采表。

## 可选双采：AnyFlow 4 + Pika 3

参考[实验工作流](../examples/workflows/101-anyflow2/README.md)。一采完整跑完 AnyFlow 四步。用学习型 H3 **3D 潜空间放大器**从 896×512 放大到 1120×640，重建相同素材的高尺寸条件。二采从**同一个原始底模分支**加载对应 Pika LoRA；不叠加第一采的 AnyFlow 主体或步头。使用 Pika 的后 3 个 LCM 区间，视频起始 sigma 为 0.8。两个分支可以分别选择额外的 LoRA。

示例锁定并保存第一采生成的音轨，同时保存「仅学习型放大」和「放大后再采」供对照。这个组合不是 AnyFlow 在两采都运行，也不是作者官方二采或 2K 配方。

## 验证边界

本机 Windows、RTX 4060 Ti：完整权重和拆分版，各跑了 T2VA 与双图 Ref2VA 的 4 步原生成片（896×512／124 帧）；四组均进一步跑了 4+3 双采（1120×640／124 帧），二采保留一采音轨。完整包与拆分包的主体各有 624 个张量按原生布局逐字节一致；**成片不是逐帧或逐声采样相同**。只验证上述权重、任务和路线，不保证任意模型组合、人物素材、画质提升、不同精度或官方 BF16 复现。人工画质与主观听感在统一审片中另行确认。

[作者实现](https://github.com/NVlabs/AnyFlow/tree/8da70db572f8b336c219a4a626e017103b372455/AnyFlow2.0) · [完整权重与推理参数](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections/tree/8abc42a36aada4722d6923d8ffb216223aee60e7) · [拆分版](https://huggingface.co/DeepBeepMeep/MiniMax-H3/tree/079497ba18ed5987061dd06d2acd8870a3dd68a5/loras)
