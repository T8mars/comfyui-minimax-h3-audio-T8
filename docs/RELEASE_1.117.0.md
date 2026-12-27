# v1.117.0 · Tela 任务控制、双采分块与导演台恢复

已有 v1.116.0 工作流可以直接使用。**先保存工程，再更新原来的插件目录，重启 ComfyUI 并刷新网页。** 本次没有更改节点接口，不需要重新接线或重新下载模型。只用原生 ComfyUI 时，无需安装 Tela。

## 下载与选图

- [节点安装包](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.117.0/T8_v1.117.0.zip)：解压到一个插件目录，确保 `__init__.py` 位于该目录根部。不要把同一插件装两份。
- [工作流包](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.117.0/T8_Tela_Workflows_v1.117.0.zip)：7 份 Tela 直跑、2 份常驻服务、5 份原生对照，各有画布和 API 文件。先选自己的参考图。API 子目录不拖入画布。
- [可选 RefFix1](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.117.0/Tela_0.6.1_T8_RefFix1_Windows_x64_cu134.zip)：只供使用 Tela 0.6.1 常驻服务的 Windows x64 cu134 用户处理参考素材。与上版相同，已装者不用重下。它不是完整引擎，不放在插件目录里。请按[配置说明](TELA.md)安装并保留原版、许可和 DLL。

| 需求 | 建议入口 |
| --- | --- |
| 先快速看构图和动作 | 根目录 01，Pika 4+2，按原采样表分段 |
| 完成一采后再细化 | 根目录 02，Pika 6+3，独立二采 |
| 同一个模型连续出片 | 常驻服务目录 06 或 07；先启动服务。共享服务保留 `inherit` |
| 原生 H3 的 DetailMixer 空间分块 | 见[二采接线](PASS2_EQUAL_BUDGET.md)，不是 Tela 的 split / refine |

## 更新后有什么不同

**Tela**：本地直跑在检查引擎版本时也可以取消。常驻服务已有排队或渲染任务时，自动模式不会因为此时显存紧张而清掉 ComfyUI 模型；手动选择 `release` 的行为不变。HTTP 检查、轮询和下载遵守总超时，取回视频时减少一次整份缓冲复制。提交后未取得任务 ID 时先检查服务队列，避免重复生成。

**原生二采**：DetailMixer 参与分块时，T8 按每块实际音视频张量尺寸重新配置自有采样器，并同步裁剪正负条件。第三方包装保留。显存够用时建议使用默认全幅；独立分块会改变局部细节，不是同步 Euler，也不等于分块 VAE 解码。开发版在 RTX 4060 Ti 16 GB、73 帧、896×512 → 1120×640、4+4 步下完成双块实测；四块仅完成 CPU 布局验证，不代表训练模型四块 GPU 已通过。

**导演台与遮罩**：模块加载失败可在原项目地址重试。通过反向代理子路径打开时，界面、回放和检查请求保留路径前缀。遮罩源帧失败不再误显示上一帧，重试保留未保存的笔画。

**语音与兼容性**：时间戳不完整、只匹配半个词或重复台词无法唯一定位时，保留音频，不强行裁切。独立执行器没有队列服务也保留成品。这不是自动消除片头音乐。另修复新版 ComfyUI 的分词与采样兼容、单帧解码边界、Windows 插帧进程状态误报及画布整理工具的参数错位。

## 验证范围

856 个节点的接口、默认值和注册顺序与 v1.116.0 一致。工作流包的 28 个 JSON 均沿用上一版，接口校验不等于逐图重新出片。GitHub 发布与 Comfy Registry 审核相互独立；Manager 尚未显示新版时可使用上面的节点安装包。

[完整改动](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/compare/v1.116.0...v1.117.0) · [工作流索引](../examples/workflows/README.md) · [语音验证边界](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/blob/v1.117.0/docs/SPEECH_VALIDATION_REPORT.md)
