# T21｜MiniMax H3 原生加速实验

本页是**测量工具使用说明**，不是加速排行榜。既有工作流、节点参数和默认采样器不变。没有引入外部推理引擎，实验不启动 ComfyUI 服务。所有实验只在独占的 Python 进程运行，不能在正在工作的 ComfyUI 里重置 CUDA 统计。

## 可直接使用的改动

- 权重检查报告新增 `quantization`。区分逐层标记和旧式元数据，记录前缀对齐、冲突和缺失。文件头不能证明算子或精度已生效。Fun Control 加载时保留原来的逐层标记，不改模型文件。
- 安全音视频保存沿用单帧管道，不再为计算末帧摘要额外长期保留 RGB 数据。失败或取消不发布半成品。这只减少交付阶段的临时内存，不代表 VAE 已流式解码。

## 基准命令（PowerShell）

从插件根目录运行，使用安装了 ComfyUI 依赖的 Python。替换示例中的绝对路径。示例来自 `examples/workflows/90-h21-reviewed/03-memory/Core_pdd_native8.json`，使用本机已有权重。显存预留请按其他应用的占用设置，输出目录必须不存在。

```powershell
$common = @('--core','D:/ComfyUI','--reference','D:/ComfyUI/input/reference.png','--reserve-gib','10.5','--trace','--snapshots')
python tools/benchmark_h3_native.py @common --output D:/bench/cold --save-conditioning --save-recovery
python tools/benchmark_h3_native.py @common --output D:/bench/grid --replay-conditioning D:/bench/cold/positive.safetensors --series native,r2048,h2,r2048h2 --repeats 3
python tools/compare_h3_native.py D:/bench/grid --output D:/bench/grid-summary.json
```

- 使用 `--series` 时以系列名中的配置为准。新建的 `campaign.json` 记录预计顺序和轮数，缺任一轮、两组都少一张快照或输入状态错位都不作结论。每个实验组第一次运行单列。随后轮换排序，每组至少三次。重复测量复用进程而非复用生成结果；各轮重新加载模型。要在本轮交付后停止，在系列目录中新建 `STOP` 文件。不要混用不同工作负载、软硬件、采样表或冷/热状态。
- `--trace` 需要 CPython 3.12+，记录 Python 调用，不是 CUDA 指令计数。分头可能多次调用注意力，但不表示重复做了 LoRA 下投影。必须分别看实际切块、被已有回调接管的层、QKV、融合尝试、稀疏后端和驻留布局。遇到零命中，不把同组的耗时变动归给该开关。
- `--snapshots` 保存同一次采样的原始噪声、首/中/末回调中的当前状态与去噪估计，以及最终音视频 latent。回调状态不是下一步的输入承诺。指定两个单跑目录进行对照时要求同一脚本、工作负载和环境。对比模式默认要求逐位相同；近似算法必须另审。音频的低频占比、满幅样本数及尾段电平不替代口型、嗡声或音质人审。
- `--residency-cap-mib` 只降低基准进程给当前模型的驻留预算，不强制分配。以各轮实际设备和挂载回调的指纹为准，变化时不推荐。预检和解码前后记录系统可用 RAM、Windows 提交余量、可见的锁页统计、输出盘和预计 RGB 缓冲；未知字段为 null，不能当作零。
- `--replay-conditioning` 从本地 safetensors 回放完整正条件，核对条件配方、参考图、两路 VAE、文本编码器、Core 和张量内容。仅适用此处的固定单图 native 工作流。可以换种子；改提示、素材、画幅或编码器不能沿用。回放仍会校验权重文件指纹，不代表没有磁盘读取。不要把免编码算成 DiT 提速。
- `--save-recovery` 在最终解码前写入可校验的原生音视频检查点。若解码或封装失败，取该轮 `events.log` 中的 `delivery_checkpoint` 摘要，执行下列命令。只加载两路 VAE，不重新采样。该检查点不能替代第一采 LOW 边界。

```powershell
python tools/benchmark_h3_native.py --core D:/ComfyUI --reserve-gib 10.5 --retry-delivery D:/bench/cold --descriptor-sha <摘要> --output D:/bench/retry
```

## 分开验证的实验

|开关|用途和边界|
|---|---|
|`--heads 2`、`--rows 2048`、`--ffn 2`|分别是注意力分头、INT8 行切块、前馈分块。系列名可用 h2、h4、r1024、r2048、r4096、r2048h2 等。只对有切块的场景扫块大小。|
|`--memory-forward` 或系列名 h1、h1f2、h2f2|h1 只装 T8 的 block 路径，注意力仍是一组；f2 加入两块前馈。对很长的输入，Core 可能自动分两块，T8 block 默认只调用一次 MLP，比较 native 和 h2 不能把提速全部算给注意力。看每层 QKV、FC1 次数、权重补丁数和前馈委托计数。|
|`--one-cast` 或系列名 onecast、h2onecast|仅隔离进程。普通动态 LoRA 把 INT8 FC2 转成普通权重时，融合尝试会失败，再次进入模块并重做 LoRA。实验在该类层使用 Core 自身的直接 forward 标记；训练、无动态补丁、VBAR 和自定义回调不动。清理时恢复原标记。以 `one_cast_session.layers.direct` 及调用记录为准。|
|`--attention core-sol --reuse-producer-cast`，或系列名 `core-sol-reuse` / `core-spark-reuse`|只在一次稀疏注意力内保留普通动态 LoRA 的 QKV 权重，仍然分别投影每一行。与同一后端、相同采样表、不带此开关的结果比较。`producer_session.reused_casts` 为 0 不算优化命中。不同层、步和请求间均不复用；不作用于 H11。|
|音视频比较|时间和显存分别报告。计数同时变化时，`attribution.bundled_effect` 提示不能隔离单项因素。百分比只针对测量范围，不含 Python 进程启动、原始文件指纹和在线生成正条件的时间（若已回放）。|
|`--attention core-spark`、`core-sol`、`core-sla`|分别调用 Core 后端。SLA 只作为搭配相应训练权重的独立实验，不能推断任意底模支持。H11 另用 `--attention h11 --h11-runtime <清单>`，需要匹配其专属运行环境，不替换现有 Kitchen。|
|`--stock-steps 20 --forecast`|仅单段、确定性 Euler、CFG 1 的 20 或 25 步实验。用三个探测层的 AdaLN 门控拟合历史残差，非原引擎移植。保留末段完整计算；遇到短步、多段、已有缓存、控制或分支变化时不接管。查看 gate_session 的实际预测、完整计算和搬运字节。|
|`--reference-refresh 1` 或 `2`|原有 H21 每步刷新或隔步复用。与关闭组对照。并非投影后 K/V 缓存；未证明其为瓶颈时不增加第二份显存状态。|
|`--stock-steps 8 --speed-policy full`、`fixed`、`dense`、`online`|独立的原生 FLOW 基准，不冒充 PDD、Pika 或 HyperFlow。固定全尺寸、原 SPEED、仅粗段压缩密集参考、按粗段末次视频预测决定是否多保留一步。在线策略不与参考压缩叠加。保持原步数和音频时轴。可以用 `--reference-video` 配合含对应媒体指代的 `--prompt` 测多参考。|

SPEED 报告里的行数来自各段输入的 PackedLayout 重建，不等于 CUDA 实测。DCT 只缩空间；稀疏控制、关键帧与音频锁区保留旧路径。使用真实长片前先跑同源对照。原始快照和条件可能包含用户素材，不上传、不随插件分发。

## 复测两采

`tools/benchmark_h3_dual.py` 读取已有 Turbo 4+4 或 Pika 6+3 图，在**内存副本**中绑定测试素材、片长与目标尺寸。LOW 为 896×512，训练的 3D latent 放大器目标为 1120×640。保留图本身的条件、时钟、LoRA、音轨和两阶段连接规则；不是在原画布中提交队列。原工作流中的示例图若不在本机，请给出自己输入目录内的文件名。

```powershell
python tools/benchmark_h3_dual.py --core D:/ComfyUI --recipe pika63 --first first.png --last last.png --prompt "One continuous camera pullback." --output D:/bench/pika-check --validate-only
```

移除 `--validate-only` 并换一个新目录才会使用 GPU。Turbo 对照改为 `--recipe turbo44`，仅用首帧。两个阶段各保存实际前向数、噪声、起止状态、去噪与最终 latent，最终文件仍由原图保存节点输出。CPU 验证、解码成功和成片人审分别记录。视频、模型、用户提示与本地日志不进入发布包。

**只重试第二采。** Turbo 4+4 / Pika 6+3 首次加上 `--save-low`。成功记录 `low_checkpoint` 后，从 events.log 复制该行的摘要，下一次以 `--resume-low D:/bench/original-run --low-sha <摘要>` 取代 `--save-low`，更换输出目录，其他配置保持一致。先校验采样图、素材、模型、相关代码和文件内容，再恢复节点 12 的第二个输出（去噪结果含音频和元数据）。只免去第一采；条件、放大及第二采仍可能重算。确认 dual.json 的 `low_sampler_calls` 为零。不要与解码重试混用。

**六步 LCM 专项。** `--recipe pika24` 与 `--recipe pika42` 分别在第 2 或 4 次评估后换画幅，并只在内存副本中修改该参数。两段合计 6 次模型评估、5 次中间噪声，和独立的 6+3 不同。分别测试默认和加 `--spark` 的情况。检查两个画幅下首尾帧网格、音频长度和实际稀疏调用，不能凭开关判定生效。六步中途还有未完成的噪声状态，不能用上述去噪检查点代替。

## 如何核对变画幅结果

同一提示、输入和 seed，分别用 `--trace --stock-steps 8 --speed-policy full`、`fixed`、`dense`、`online` 单跑，**不要**加普通模式的 `--snapshots`。先用 `python tools/compare_h3_native.py D:/bench/full D:/bench/fixed --output D:/bench/grid.json` 核对变画幅本身，再比 fixed 和 dense，最后比 fixed 和 online。加入 Spark 的全套对照应另外运行。检查：

- 日志中的 `dit` 要和实际分段评估总数相等，音频与视频时长维不得变化。分段 token 量按输入重建，不能当实际 GPU 指令数。
- 只有粗段参考行数下降、精段恢复，才能算减少了参考行；未达门槛时显示 `reference_reduction_bypassed`。同理，未改变切换点时记录 `fixed_boundary_retained`，请求稀疏但未命中则记录 `sparse_zero_hits`。
- 尺寸变化时只核对噪声生成规则和最终音视频 latent 差异。没有取到起始噪声，`same_noise` 为 null。单次计时不代表稳定提速；数值、耗时、视觉质量和声音质量分别验收。

**同一首尾帧的条件回放。** 新建 2+4 实验可带 `--save-endpoints`，4+2 或两组相应的 `--spark` 实验可带 `--replay-endpoints D:/bench/pika24` 指向那次的输出目录。程序从采样器的输入连线确定低段和高段，分别保存两个画幅的正条件。只在上游图、输入文件、编码器与 VAE、条件代码和目标画幅匹配且起始 latent 为标准空白时复用。不是拿小图条件充当大图，也不复用未完成的 LCM 噪声。回放仅供受控比较采样耗时，不能拿首次含编码的总时长和回放的总时长计算提速。
