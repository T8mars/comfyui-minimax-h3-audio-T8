# H3 Sage · 长视频防灰 (T8)

**这是 MiniMax H3 Audio T8 主包的可选 MODEL 节点。** 它处理 KJ H3 Sage 在特定长序列布局下读错数据的问题，不是调色、去灰或去噪滤镜。没有使用 KJ H3 Sage 的工作流无须改线；它也不会改变独立 Tela 服务里的注意力后端。

## 接线

更新原来的 MiniMax H3 Audio T8，重启 ComfyUI，刷新画布。搜索 **H3 Sage**，或从 **T8 → MiniMax H3 → Attention** 找到长视频防灰。仅使用该路线时才需具备能运行的 KJNodes 和 SageAttention。安装 T8 主包不会安装它们，也不会在启动时改全局算子。

```text
MODEL（含 LoRA）→ KJ: MiniMax H3 Memory Efficient Sage Attention Patch
                 → H3 Sage · 长视频防灰 (T8) → BasicGuider 或采样器的 MODEL 输入
```

| 图的结构 | 怎样接 |
|---|---|
| 单采 | KJ 后加一个防灰节点，接到原来接收 MODEL 的位置。 |
| 两遍共享 MODEL | KJ 和防灰只接一次。防灰输出同时接一采、二采的 BasicGuider。 |
| 两条独立 MODEL 线路 | 每个 KJ 后各接一个防灰节点，分别接到 `model_pass1`、`model_pass2`。保留两路 LoRA 及强度。 |

只接 MODEL 线，不改提示词、采样步数、SIGMA、放大器、VAE 或音频。节点应紧接 KJ，而不是代替 KJ。旧图不会被自动改写。更改补丁做对照时另开新链，避免复用旧结果。

[工作流目录](../examples/workflows/113-sage-long/README.md) 提供 3 份日常示例和 1 份高显存压力图。常用图也在 ComfyUI 的插件模板里。先用 02 检查接线；短片或分窗任务没有触发保护是正常现象。

## 如何判断已经生效

- `enabled` 默认开启。关闭时原样返回输入 MODEL，不撤销上游补丁。
- `report_json` 是**挂载状态**，不是一次采样后的统计。无需接显示节点也能用。
- `armed` 表示已挂载；`already_armed` 表示同一分支已保护；`partial` 表示只有部分层匹配；`disabled` 表示已关闭；`passthrough` 表示没有新增保护。未识别到原始 KJ 前向、当前分支不用目标算子或已检测到已知全局修复时，查看 `skipped`。
- 实际触发时，控制台出现 `[T8 Sage Guard] ... long stride detected`。后续注意力补丁可能接管前向。Relay、SLA、Sol、编译或自定义组合仍按各自规则执行，不能仅凭挂载状态宣称已经覆盖。无法确认可移植身份时，不复用跨进程缓存。

曾装过独立测试插件的用户请先将该测试插件移出 `custom_nodes`，避免同一节点 ID 重复注册。原始启动补丁 `ComfyUI-T8-H3-Sage-Fix` 和本节点不是同一个机制。它已改动的全局状态不能由本节点的开关撤销；若需对照，请先移出原补丁并重启。镜像内置的内存管理插件请先询问维护者，不要直接移除。

## 技术边界

KJ H3 前向会从一块 QKV 投影中切出各自的 NHD 视图。以 56 头、每头 128 个元素为例，每行实际有效数据为 7,168 个元素，行间距却可能是 21,504。部分 SageAttention 2.2.0 CUDA 读取路径会在超过无符号 32 位索引范围时回绕。保护依据是视图相对于自身 data_ptr 的最大元素偏移 `sum((shape[i] - 1) * stride[i]) >= 2**32`，不是字节数，也不把 storage_offset 加两次。

只在选中的 MODEL 副本上包装匹配的 KJ H3 前向。遇到危险跨度时按注意力头分组连续化，保留各头的完整时间轴及 K 的均值，仍使用原来的量化器和注意力内核。每组每个输入的暂存目标约 192 MiB，不是整机显存上限。低跨度时调用原路径，不额外搬运张量。

在 RTX 4060 Ti 的合成张量对照中，行跨度 21,504 的 V 在 199,729 个 token 时转置正确，199,730 时首次出现差异。保护后 201,013 个 token、56 头的量化值和 scale 与连续输入对照逐字节一致。分辨率、参考素材、音频、文本与分窗长度都会影响实际触发，不能用固定秒数判断。

本次覆盖 SM89 实机的 KJ 前向及 V 量化；同卡单测了有均值和无均值的 Q/K CUDA 量化。SM120/121 的分支测试不代表 50 系实卡通过。没有以合成测试替代 20 秒成片验收，也不保证所有长片异常都来自这个问题。

参考：[KJ H3 前向](https://github.com/kijai/ComfyUI-KJNodes/blob/main/nodes/ltxv_nodes.py) · [SageAttention 量化](https://github.com/thu-ml/SageAttention/blob/main/sageattention/quant.py) · [CUDA 读取实现](https://github.com/thu-ml/SageAttention/blob/main/csrc/fused/fused.cu)
