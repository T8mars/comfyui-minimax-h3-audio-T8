# HyperFlow Flash：普通创作 LoRA

Flash 本身是独立的剪枝推理底模，不是这颗节点要加载的 LoRA。保持原 Flash
加载器、步表和采样配方不变，将 `H3 Flash · 创作 LoRA` 放在 `MODEL` 与
Guider 之间。普通 H3 角色、动作或风格 LoRA 放在 `ComfyUI/models/loras`。

- 默认 `auto` 使用 T8 Flash 加载节点从选定文件读到的层表，并核对实际模型
  层数。FL2VA 跳过原始 6、21、22 层；Ref2VA 跳过原始 9 层。层号从 0 开始。
  已删除层会记录，后续保留层按原始编号连接，不会把它们压到错误的目标上。
- 第三方加载器没有提供层表时，先核对所选权重。确认后填写
  `removed_source_blocks`；只有 LoRA 的编号本来就等于当前模型层号时，才选
  `as_loaded`。不明 Flash 层表保持输入模型并报告未应用。非 Flash 的默认路线
  仍委托标准 H3 LoRA 加载，不通过类名或文件名作准入限制。
- 并行的 LOW/HIGH 从**同一底模输出**分别接 LoRA 链；同链按节点顺序应用，可
  使用不同文件和强度。强度 `0` 或 `disabled` 不打开 LoRA 文件，也不改变模型。
- 普通线性 LoRA 的增量加在实际前向输出，底模的 INT8 权重或低秩因子不被写回。
  支持可核对的分离 Q/K/V 与已有 H3 Diffusers 格式转换。复杂权重补丁仍交给
  Core；无法落层的目标在报告里可见，不标成已应用。
- `report_json` 列出原始层、运行层、矩阵表示、实际强度和未消费张量。
  注册落层不是已经采样，也不是所有 LoRA 都有预期画质。正式对照应使用同一
  参考、提示词、种子和步表；审片样本至少按实际解码尺寸 0.4 MP 验收。

层表可与 [Flash 发布实现](https://github.com/Video-Rebirth/ComfyUI-HyperFlow-Flash)
和 [剪枝 LoRA 上游说明](https://github.com/BennyDaBall930/comfyui_hyperflow_int8_nodes/commit/3fa34afe67717b4906789dde434c56ec6f9934a2)
交叉核对。Flash checkpoint consumer 仍是独立依赖；本节点不打包它或其权重。
