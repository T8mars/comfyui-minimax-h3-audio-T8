# H3 Tela：用独立引擎生成视频（可选、实验性）

想继续用现有 T8 节点和补丁，**原工作流不需要改**。想用 Tela，在节点搜索中输入 **H3 Tela**，选择“极速生成”。这是单独的生成路径，不是加在 ComfyUI MODEL 上的补丁。无需把原生采样器和 Tela 串联。

## 本地直跑 · 推荐先用这条路径

1. 将 T8 安装到独立的 ComfyUI 测试环境，避免同时加载两个 T8 副本。单独安装 [官方 Tela](https://github.com/sfumato-ai/tela/releases/tag/v0.6.1) 及其运行依赖（含 FFmpeg），按上游许可使用。T8 不附带其二进制、模型或密钥。未配置 Tela 时，原生节点照常可用。
2. 在**启动 ComfyUI 的同一窗口**设置环境变量。下面是 PowerShell 例子，修改为本机真实路径；其他终端及已运行的进程不会自动获得设置。

```powershell
$env:T8_TELA_EXE = 'D:\Tela\bin\tela.exe'
$env:T8_TELA_MODELS = 'D:\ComfyUI\models'
$env:T8_TELA_TEXT_ENCODER = 'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
$env:T8_TELA_VRAM_MB = '8192'
& $env:T8_TELA_EXE --version
# 在此窗口调用你原来的 ComfyUI 启动命令
```

只要求指定可执行文件绝对路径。模型根目录默认使用当前 ComfyUI 的 models，文本编码器与显存预算可留空。按引擎规则放置 diffusion_models、text_encoders、loras、vae。模型填文件名或 ID，不填绝对路径。每次直跑新建一个离线子进程；不会下载模型，也不会主动卸载其他工作流的权重。显存预算不包括其他应用。若 FFmpeg 支持 NVIDIA 硬编，可在启动前显式设置 `$env:TELA_VIDEO_CODEC='h264_nvenc'`。

3. “环境检查”选 `tela_local` 并运行。这里只确认版本和目录，不代表模型已加载。将 Load Image 接“极速生成”的 reference_image，video 输出接 Save Video。选择文件、输入提示词后排队。需要时用文本显示节点查看 report_json。

### 可复现的 Pika Ref2VA 六步例子

| 位置 | 设置 |
|---|---|
| 极速生成 | tela_local · minimax_h3_ref2va_pruned_int8_convrot.safetensors · 896×512 · 73 帧 · seed 2608270801 · steps 0 · cfg 1 · audio generate |
| 叠加 LoRA → loras | pika_h3_flex_ref2va_v1_bf16.safetensors · 1.0 · fold |
| 加速与采样 → options | lcm · shift 12/3 · spark off · step_cache off · spectral off · dit int8 · text int8 · vae fp16 |
| knots | `1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0` |
| VAE | minimax_h3_video_vae_fp16.safetensors、minimax_h3_audio_vae_fp32.safetensors |

用 `<Picture 1>` 引用第一张图。上表是实测组合，不是模型白名单。7 个采样点构成 6 步，不是零步。自定义 knots 时 steps 留 0；否则 0 表示不覆盖引擎步数。H3 视频帧数按 5+17n 对齐，输入 72 会得到 73，120 会得到 124。单帧是另一个任务，不走视频节点。宽高用 32 的倍数。

**要试 Spark**，固定其他参数，先把两次的尺寸都设为 1024×576，再分别选 off 和 on。输入较小时，即使选 on 也可能跳过；本次 896×512 实测为 10774 行，低于引擎的 12288 行门槛。报告中的 requested 是请求值；observed 只摘录进程明确输出的计时、开关和跳过原因，不会把字段缺失当成加速命中。切换引擎、缓存、量化、折叠方式和编码器都可能改变画面或耗时。

## 其他接法

- **多媒体参考**：用 previous 串联图像、视频及音频，接 refs。主节点的 reference_image 在前，首帧和尾帧有独立输入。forced 模式使用一条独立音频，或者只用一个带声音的参考视频。none 不输出音轨。
- **叠加 LoRA**：按 previous 顺序传递文件名、强度、放置方式。清空继承项需显式选 reset_loras。不要对已预加载相同 LoRA 的服务重复叠加。
- **加速与采样**：inherit 不传该字段。可指定 Spark、步缓存、Spectral、参考缓存及参考压缩。潜空间放大需一起填写模型、前后步数和目标尺寸；例如 6 步填 4+2，不等于两套独立采样。各组合由引擎及硬件决定支持情况，本次未逐项完成 GPU 验收。
- **回到原生**：将原流程的 VIDEO 连接 native_video，切到 native；按需只计算选中的输入。不要同时给两条分支挂独立的保存节点，否则两路都会作为输出被排队。原生 MODEL 上的 LoRA、语义桥、Sol-Attn 等不会自动复制到 Tela。外部任务报错时不会自动换引擎重跑。

## 可选：本机常驻服务

**原版 0.6.1 的 HTTP 服务**在读取图像或视频参考时可能报 `cannot upgrade shared ledger gate`（[上游 #562](https://github.com/sfumato-ai/tela/issues/562)）。本地直跑不经过这段代码。只更新 T8 节点会增加提示，**不会替你修改正在运行的引擎**。

- 不需要常驻：上面的 `tela_local` 可继续用官方 0.6.1，无需补丁。
- 需要常驻且使用 Windows x64 cu134：从 [T8 v1.114.0 附件](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/tag/v1.114.0) 下载 **Tela_0.6.1_T8_RefFix1_Windows_x64_cu134.zip**，核对 SHA256SUMS.txt。先解压原版 [tela-windows-x86_64-cu134.zip](https://github.com/sfumato-ai/tela/releases/download/v0.6.1/tela-windows-x86_64-cu134.zip)。将附件内的 `bin/tela-t8.exe` 放在原版 `bin/tela.exe` **旁边**，保留附件许可、原目录的 DLL、assets 和 presets。不要覆盖原文件、混用 cu128 或把 EXE 放进 custom_nodes。另需 FFmpeg 与 ffprobe 在 PATH 中。
- 这是独立、非官方的 `0.6.1+t8.ref1`，基于 [mangfufu 的 PR #565](https://github.com/sfumato-ai/tela/pull/565) 的 `cefaf78` 构建。源码差异和编译说明随附件提供。请先阅读 [Tela BUSL-1.1 许可及生产使用条件](https://github.com/sfumato-ai/tela/blob/v0.6.1/LICENSE)，不适用本插件的 GPL-3.0-or-later 许可。其他平台可选本地直跑或自行使用包含相应修复的服务。
- 已有服务：停止旧服务后启动新进程，再做环境检查，确认 `health.version`。仅替换客户端或复制文件而不重启服务不会生效。回退时停止修订版，重新调用原来的 `tela.exe` 即可。原版 0.6.1 带参考请用直跑。

### 常驻 Pika 六步示例

下例在本机用两个 PowerShell 窗口分别启动服务和 ComfyUI。用密码管理器生成一个随机长密钥，按提示在两个窗口各粘贴一次同一个值（不要写入命令行、工作流或日志）。修改路径，确保 8765 端口空闲、显卡支持 NVENC，且上表模型已备齐。只监听 127.0.0.1。

```powershell
# 窗口 A：启动服务。Read-Host -MaskInput 需要 PowerShell 7.1 或更高版本。
$env:TELA_API_KEY = Read-Host 'Tela API key' -MaskInput
$exe = 'D:\Tela\bin\tela-t8.exe'
$models = 'D:\ComfyUI\models'
$serveArgs = @(
    'serve', '--offline', '--listen', '127.0.0.1:8765',
    '--models', $models, '--checkpoint', 'minimax_h3_ref2va_pruned_int8_convrot.safetensors',
    '--text-encoder', 'qwen3vl_32b_minimax_h3_int8_convrot.safetensors',
    '--quant', 'dit=int8', '--quant', 'text=int8',
    '--quant', 'vae-video-enc=fp16', '--quant', 'vae-video-dec=fp16',
    '--spark', 'off', '--lora', 'pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold',
    '--sampler', 'lcm', '--shift', '12/3', '--knots', '1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0',
    '--vram-budget', '8gb', '--idle-unload-seconds', '90',
    '--video-codec', 'h264_nvenc', '--preload-codecs', 'off', '--preview', 'off'
)
& $exe @serveArgs
```

```powershell
# 窗口 B：服务就绪后，先设置这两项，再从此窗口启动 ComfyUI。
$env:T8_TELA_PORT = '8765'
$env:T8_TELA_API_KEY = Read-Host 'Same Tela API key' -MaskInput
# 此处执行你原有的 ComfyUI 启动命令。
```

1. 选择 `tela_service` 运行“环境检查”。应看到 `ready=true`、`authenticated_route_checked=true`，使用此附件时版本为 `0.6.1+t8.ref1`。检查通过不等于模型已完成出片。
2. 接线仍是 Load Image → 极速生成 → Save Video，另接“加速与采样”。**model 留空、量化四项全选 inherit、不要重复连接 LoRA**，其余沿用上表的尺寸、帧数、knots、LCM、shift 和开关。示例提示：`Use <Picture 1> as the appearance and setting reference. The subject walks along the street. The camera pulls back gently. Soft footsteps.`
3. 服务会一直运行，空闲后可卸载显存，下次任务再加载。关闭 ComfyUI 不会关闭服务；确认没有任务后，在窗口 A 按 Ctrl+C 停止服务。切换接口前确认没有未完成的任务。

节点只发一次创建请求，轮询本次任务，取回并校验 MP4 后尝试删除该任务。中断时尝试取消，服务拒绝不代表停止成功；检查服务日志和 `job_removed`。T8 不会停止整个服务、丢掉参考图或静默切换版本。实测 Windows cu134：修订版同一进程连续生成两段 896×512、73 帧、带声音的参考图视频，空闲后卸载显存。再次测试还验证了错误素材被拒后，同一服务可重新加载并完成图像和视频混合参考；另在 [v0.5.26](https://github.com/sfumato-ai/tela/releases/tag/v0.5.26) 服务验证过带图带声的六步任务。

若出现坏包、坏帧或音轨不符，节点停止并报错，不用其他视频替代。先检查 FFmpeg、编码器和可用显存，排除其他进程抢占。详见[上游服务说明](https://github.com/sfumato-ai/tela/blob/v0.6.1/skills/tela/tasks/serve.md)。
