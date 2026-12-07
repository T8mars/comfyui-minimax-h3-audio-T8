# MiniMax H3：离线适配 AdaLN LoRA

这个 CPU 工具只处理普通 LoRA 的 AdaLN 低秩权重和独立 bias 差量。它不修改正在运行的节点、原 LoRA 或底模，
不调采样步数，也不替模型选底模。源底模应当是训练或上轮转换实际使用的底模，不要仅凭文件名、宽度或 FL2VA/Ref2VA 标签猜。

## 先预检，再生成新文件

在项目根目录用装有 PyTorch 和 safetensors 的 Python 运行：

    python tools/rebase_h3_adaln_lora.py adapter.safetensors --source-base original.safetensors --target-base target.safetensors --report adaln-plan.json

预检默认不输出模型。查看 JSON 中每层的模块键、A/B 秩、实际 alpha/rank、bias 来源、源/目标基指纹，
以及采样格点、中点、音画时钟上的绝对 RMS、相对误差和去均值的动态误差。程序不把 metadata 中的 alpha
当作 Core 实际使用的每模块 alpha。已经匹配同一基的文件会报告 same_basis；没有 AdaLN 的文件报告 no_adaln；
找不到对应层、混合类型不可转换或有效算子误差超预算时，会明确指出层或键，不输出一个貌似成功的文件。

只有预检状态为 ready 时，复制 plan_sha256 并保留相同输入与投影参数。例如：

    python tools/rebase_h3_adaln_lora.py adapter.safetensors --source-base original.safetensors --target-base target.safetensors --expect-plan PLAN_SHA256 --output projected.safetensors --report adaln-result.json

默认沿用 A 的存储精度；如需用 float32 存 A，预检和写入都传 --fp32-a。默认逐层相对误差预算是 0.20
（20%，并非画质评分）。选择不同预算时必须重新看预检。--hash-checkpoints 额外完整读取两个底模，给新文件写入
精确目标底模 SHA；不启用时仅绑定实际时间基，不声称整底模相同。如果原 LoRA 已有明确源绑定，仍会核对。

## 哪些字节会变

- 重算 AdaLN 的 A 和独立 bias；经 Core 解析识别的 B/alpha 原始数据字节保留。非 AdaLN 原键、形状、dtype、数据字节保留，
  不在这个工具里重排注意力、MLP、PDD 或量化张量，也不为它们宣称兼容性。
- 读取 FP32 时间嵌入和两段 SiLU，或按对应曲线表插值。保留源 B，用新基上的 affine 最小二乘逼近源适配变化；
  残差使用写入精度后的系数计算。dense→curve 有损；curve→dense 只是在采样的时间流形上近似，不是逆向还原原权重。
- 同宽度不同基也不直接视为兼容。显式源、目标和形状都检查，但文件没有训练基出处时，不会伪造训练证明。
- 转换先写出临时文件并重开逐张量校验，再创建新文件，不覆盖现有文件。它没有安装 LoRA，也没有生成或预审视频。
