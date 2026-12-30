# v1.119.2 · Tela 参考图与视频

## #562 如何更新

原版 Tela 0.6.1 的 HTTP 服务在处理 `refs` 时可能报 `cannot upgrade shared ledger gate`，即使提示词和参考图都正确也会发生。这不是模型文件损坏。上游 [#595](https://github.com/sfumato-ai/tela/pull/595) 在 [0.6.2](https://github.com/sfumato-ai/tela/releases/tag/v0.6.2) 修复了这个问题。推荐使用 [官方 0.6.3](https://github.com/sfumato-ai/tela/releases/tag/v0.6.3)。

- **常驻服务**：等当前任务结束后，停止旧进程，用新版完整目录的 `tela serve` 启动原来的模型和参数。运行 T8 环境检查，选择 `tela_service`，确认 `health.version` 为 `0.6.3`。**只更新节点或改本地 EXE 路径不会替换服务端。**
- **本地直跑**：把 `T8_TELA_EXE` 指向新版 `bin/tela.exe` 后重启 ComfyUI。无需重下载 H3 权重。原生 ComfyUI 工作流不依赖 Tela。
- **安装**：[配置步骤与双采示例](TELA.md)。T8 不包含 Tela 二进制文件，不替用户启动或重启服务。不要把旧补丁或 DLL 混入新目录。

## 节点修复

- 环境检查和服务参考任务提示原版 0.6.1 风险；遇到锁错误时明确指出应重启服务。不会按版本名拦截已回移修复的引擎，不会删参考、重发任务或切换后端。
- 防止短密钥误改 `ready` 等固定字段；继续隐藏服务返回的敏感内容。任务被取消时显示明确原因。
- 本地和服务共用采样表检查：`shift` 需为正数对，`knots` 在 [0, 1] 内按引擎单精度严格递减。保留合法小数、科学计数法与原来的有效尾段，不自动改步数或采样表。

Windows / RTX 4060 Ti / cu134：同一图和参数下，原版 0.6.1 常驻 4+2 复现锁错误；0.6.3 的常驻 4+2、本地 6+3 和常驻图像 + 视频混合参考均完成了 73 帧的带声视频。验证的是这些组合的生成、解码和任务清理，不是全部平台和模型的画质保证。

## English

Update the actual **server** to official Tela 0.6.3 and restart it. The reference lock error in stock 0.6.1 was fixed upstream in 0.6.2. Verify `health.version` in service mode; changing `T8_TELA_EXE` alone only affects local jobs. No weights need to be downloaded again. This update also preserves health field names during redaction, reports cancellations and checks shift/knots at engine precision without altering valid schedules.
