# 同预算二采：全幅时间分窗与空间分块

这项对照在现有 H16/T8 分块 PASS 2 上进行，只比较执行分区，不增加采样器，不复制 [SyncTile](https://github.com/alaintural/synctile-h3/releases/tag/v0.2.0) 的节点或权重，也不把它的 4K 样片当作本机资格。

## DetailMixer 怎样接有空间分块的二采

显存够时优先用 `full_frame_safe`。空间分块是独立采样后在重叠区混合，不是每一步全画面同步 Euler，也不是 VAE 分块。它可能改变局部表情、运动和细节。

1. `MiniMaxH3ChunkedTwoPassGlobalNoisePlanT8Advanced` 选择学习型 3D 放大器和目标尺寸。只试空间时设 `temporal_strategy=full_clip_safe`、`spatial_strategy=independent_tiles_exp`。
2. 用**目标尺寸**的 `MiniMaxH3AudioConditioningT8` 的 AV 输出和二采 sigma 表配置 `MiniMaxH3TwoPassDetailMixerT8Advanced`。将其 MODEL、SAMPLER、SIGMAS 三路一同接到 `MiniMaxH3ChunkedTwoPassUpscaleT8Advanced`。后者的 conditioning 接目标尺寸条件，latent 接**一采**去噪输出，另接全局 NOISE 和上一步的计划。
3. 若采样完成后才在解码时显存不足，单独看 `MiniMaxH3AVDecodeSafetyT8Advanced` 的 `video_decode_route`。Core 内部分块与用户选择的 `decode_tiled_exp` 不是同一条路径，不能靠改二采块宽验证解码参数生效。

外部执行器可在**每个实际块**上调用 [`rebind_dual_clock_sampler(model, piece, sampler)`](../h3_t8/sampling.py)。`piece` 是带当前视频和音频张量的原生嵌套 AV LATENT，不是裸视频或整幅画面的打包向量。用返回的采样器、同一块的 latent 和对应噪声执行，勿覆盖全幅采样器。这个函数只重算 T8 自有求解器的布局，不裁剪条件、生成噪声或改变模型；带第三方包装的采样器原样返回，包装器须自行提供相应适配。完整接法见 [分块执行器](../h3_t8/chunked_two_pass_upscale_advanced.py)。

### 独立实机对照（不是下方的同预算实验）

RTX 4060 Ti 16 GB，73 帧，896×512 → 1120×640，4+4 步，DetailMixer 开时间偏置，未开 STG、尾步或重启。相同首采、整段时间、同种子：

| 二采布局 | 二采用时 | 二采 PyTorch 分配峰值 |
|---|---:|---:|
| 全幅 | 134.8 秒 | 7.87 GiB |
| 672×640 两块，横向重叠 224 像素 | 146.1 秒 | 7.87 GiB |

两版都逐字节保留首采音频潜变量，成片解码音频相同。抽帧未见明显硬竖缝，但末帧笑容不同。这里只验证这条链路能运行，不代表全幅等效、节省显存或 12 GB 显卡通过。此例使用 `decode_regular`，不是对外部 VAE tile 参数的验证。

## 对照怎么接

1. 把粗采或编码得到的 LOW AV 潜空间保存为一份带独立文件 SHA 的检查点。两份工作流都读取这一个检查点；固定底模、LoRA、强度、提示词、学习型 3D 放大器、输出画幅、全局噪声种子、显式 sigmas 和 Euler 采样器。低 sigma 细化不等于从头重绘。
2. 全幅路线使用 `full_frame_safe`，只让时间窗口重叠；空间路线使用 `independent_tiles_exp`，整段时间不切窗，只切空间。本对照同为 448×256 → 896×512、73 帧、每块 3 步：全幅窗口 `[0,51)`、`[34,73)`；空间 tile 544×512、横向重叠 192 像素。两边各有两块、各 6 个可观察的 Euler 进度回调。
3. 独立保留原片 PCM，最终母带只接原轨。导出后分别核对帧数、时间戳、最后一帧以及 PCM 的样本数与哈希。
4. 用 `tools/check_pass2_equal_budget.py` 读取两次实跑的 API 图、原生执行回执及 Core 进度事件。它验证同一源潜空间与噪声合同，按实际窗口和 tile 尺寸统计重叠工作量，不用画幅或 sigma 长度假装整个任务 NFE 相同。结果分别列出视频潜空间位置步数、音频位置步数、放大窗数和实测阶段时间。视频位置步数容差默认 2%；这不等于总 FLOPs、音频计算量或耗时逐项相等。

私有记录至少包含 `verified.json`、`workflow.api.json`、`submitted.json`、`output_nodes.json` 及 `events.json`，其中的节点、种子和回调必须能追溯到真实运行，不能手填作为发布验收。

## 先判断画面，再比较资源

- 暗景看真实 tile 起点、重叠中心和边缘是否有网格。运动镜头同时对照边缘误差和相邻帧闪烁，不能从平均画幅推断清晰。
- 硬切处确认切换发生在原帧且无额外过渡；不要把故意的切换或真实动作当作闪烁扣分。检查尾帧和音画长度。
- 观测的整卡显存不等于进程峰值。后台负载不同、耗时未获得可复现收益、暗部/运动/硬切退化时，不保留为推荐示例，不更改原采样器默认值。

## 本机结论

在一条实际含暗部、快速手部和两个硬切的 896×512 / 73 帧对照中，两臂各观测到 6 个 Euler 回调；视频潜空间位置步数为 145152 / 143616（差约 1.06%），音频位置及放大窗口数分别报告。两臂保留第 24、48 帧硬切和同一份 146000 样本/声道的原音。空间分块在这条片上没有取得预设的 5% 时间或显存收益，因此不增加默认空间分块示例。结果只适用于这组素材、配方和设备，不能外推到 2K/4K 或其他显卡。
