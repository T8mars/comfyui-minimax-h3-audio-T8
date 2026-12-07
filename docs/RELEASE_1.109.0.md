# v1.109.0 · 导演台与音画工作流

本次保留旧节点 ID、已有工作流和默认采样。新路线是可选入口；没有自动替换底模、LoRA 或补丁。

- **导演台工作台**：试镜转高清、批次恢复、字幕与译文校订、单句对白重做、配乐避让、剪辑包、镜头批改、局部遮罩传播、转场和参考板。
- **可编辑工作流**：[扩画](../examples/workflows/105-reframe/README.md)、[保背景换人／保动作换景](../examples/workflows/106-performance-transfer/README.md)、[双角色走位](../examples/workflows/107-blocking/README.md)、[分镜稳定](../examples/workflows/108-shot-stability/README.md)。原文件保持不变；示例先替换自己的输入与模型。人审成片及其后期编辑不是公开示例的逐像素保证。
- **可选采样与兼容**：[AnyFlow 2](ANYFLOW2_H3.md)、[Pi-H3](PI_H3.md)、[条件投影](H3_VIDEO_CONDITION_PROJECTION.md)、[参考注意力隔离](H3_REFERENCE_ISOLATION.md)、[区域动作引导](H3_MOTION_REFERENCE_STEER.md)、[HyperFlow Flash 创意 LoRA](HYPERFLOW_FLASH_CREATIVE_LORA.md) 与 [AdaLN LoRA 映射](ADALN_LORA_REBASE.md)。CodecOPSD 对照为外部研究示例，不随 Registry 安装包加载。
- **交付及边界**：支持原声与画面分开校验、合规的音画导出和已有长片重交付；未达门槛的配方不迁移成默认。实验结果只对应记录的模型、设备和测试素材，不作任意组合、硬件或成片保证。

本版本不附权重、测试素材或私人检查点。参阅 [工作流总目录](../examples/workflows/README.md) 与 [更新日志](../CHANGELOG.md)。
