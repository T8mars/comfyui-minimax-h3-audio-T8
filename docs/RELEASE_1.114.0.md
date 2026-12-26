# v1.114.0 · H3 Tela 独立生成与常驻服务参考修复

**原有工作流不必改线。** 本版保留原 849 个注册节点及顺序，末尾新增 5 个 H3 Tela 节点。只使用原生采样时不需要安装 Tela，也不需要下载服务补丁。

| 用途 | 安装与选择 |
|---|---|
| 只用原有工作流 | 更新 T8，重启 ComfyUI。 |
| 试用外部引擎 | 安装上游 Tela，按[接线与参数示例](TELA.md)设置路径，优先选 `tela_local`。 |
| 在本机连续创建任务 | 预先启动服务，在 T8 选择 `tela_service`。官方 0.6.1 服务带参考时见下方修复说明。 |

在画布搜索 **H3 Tela**：环境检查、多媒体参考、叠加 LoRA、加速与采样、极速生成。可以直接把 Load Image 接极速生成的 reference_image，再将 VIDEO 接 Save Video。也可接入 native_video 并手动切回原生路径。外部任务不会继承 ComfyUI MODEL 上的补丁；不自动下载、切换模型、改步数或在失败后重新提交。

## 参考素材锁冲突

官方 Tela 0.6.1 的 HTTP 服务在持有共享内存记账锁时读取参考素材，部分路径需要写锁，因而报 `cannot upgrade shared ledger gate`。这不是参考图分辨率或提示词问题。见 [上游问题 #562](https://github.com/sfumato-ai/tela/issues/562)。

- 插件的环境检查会提示受影响的原版服务，任务失败时给出处理步骤，不隐去错误。
- Windows x64 cu134 用户可从 [Release 附件](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/tag/v1.114.0) **另取** `Tela_0.6.1_T8_RefFix1_Windows_x64_cu134.zip`，与官方 0.6.1 同规格安装搭配。它将参考素材加载移出共享锁，并保留内存预算检查。启动旁置的 `tela-t8.exe`，确认服务报告 `0.6.1+t8.ref1`。不替换原版 EXE 或 DLL。
- 这是基于 [mangfufu 的上游 PR #565](https://github.com/sfumato-ai/tela/pull/565) 的独立非官方构建，受 [Tela 许可](https://github.com/sfumato-ai/tela/blob/v0.6.1/LICENSE) 约束。没有打进 T8 插件或 Registry。仅升级插件不会改动外部服务。官方引擎本地直跑不需要此补丁。

## 实测范围

RTX 4060 Ti 16 GB、Ref2VA INT8、Pika Flex 六步、896×512、73 帧、24 fps。原版服务同图复现，修订版同一服务连续两条带声视频通过逐帧解码，恢复原版后复现。另测坏视频被拒后，图像与视频混合参考可继续生成，空闲卸载后再次加载正常。此处是功能和媒体完整性验证，不代表所有硬件、模型或加速组合均已实测，也不承诺固定倍数的加速。

详见 [配置、六步参数表、服务启动与回退](TELA.md)。请保留原版，按需要选择路径。
