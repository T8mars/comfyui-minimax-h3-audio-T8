# v1.119.1 · Context IR 参考语义理解更新

修复 [#35](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/issues/35)。只影响 **T8 Context IR Provider / 参考语义理解 (Advanced)** 的可选外部分析。默认仍是本地校验，**不会联网、上传或扣费**。不改 H3 采样参数，不需要重下 H3 权重。

- [完整节点包](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.119.1/T8_v1.119.1.zip) · [示例工作流](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.119.1/2026-08-13_H3_Context_IR_Provider_Advanced.json) · [校验值](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.119.1/SHA256SUMS.txt)
- 更新原插件，重启 ComfyUI 并刷新页面。新建节点和示例中的外部模型名是 `gpt-6-luna`，外部分析仍须选择 `openai_compatible_visual` 并明确确认上传。
- **旧工作流直连 OpenAI**：如果还填着 `gpt-4.1-mini` 或 `gpt-4.1-mini-2025-04-14`，右键节点选 **T8 · 改用 / Use gpt-6-luna**，核对后保存。操作只改这一个模型名，不运行、不修改上传许可。也可直接编辑高级字段 `provider_model`；如果该字段来自连线，请改上游。API 工作流修改同名输入。
- **第三方或本地兼容接口**：保留服务商支持的模型名。仅对 OpenAI 官方 Chat Completions 端点上的 `gpt-6-luna` 加入 `reasoning_effort: "none"`，保留原来的 `temperature: 0`。不自动切换已保存模型，也不在错误后重新发送素材。

OpenAI [停用时间表](https://developers.openai.com/api/docs/deprecations)列出的旧型号停用日为 **2027-01-14**。参考 [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) 和 [迁移指南](https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra.md)。离线测试核对请求参数和兼容接口，不代表对外部服务的付费调用或画质验收。

## English

The Context IR Provider still defaults to local validation without network access. New nodes and examples use `gpt-6-luna` for optional external analysis. Only direct OpenAI Chat Completions requests for that model set `reasoning_effort: "none"` alongside `temperature: 0`.

Existing workflows are **not** silently rewritten. To migrate the old OpenAI default, right-click the provider, choose **Use gpt-6-luna**, then save. Alternatively, edit `provider_model` in the advanced settings, upstream source or API prompt. For other endpoints keep your provider's model ID. The menu action does not queue a request or change upload consent.
