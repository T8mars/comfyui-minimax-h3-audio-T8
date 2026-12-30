# H3 Tela：用独立引擎生成视频（可选、实验性）

想继续用现有 T8 节点和补丁，**原工作流不需要改**。想用 Tela，在节点搜索中输入 **H3 Tela**，选择“极速生成”。这是单独的生成路径，不是加在 ComfyUI MODEL 上的补丁。无需把原生采样器和 Tela 串联。

> **遇到 `cannot upgrade shared ledger gate`？** 更新的是 **Tela 服务端引擎**，不是参考图。推荐 [官方 0.6.3](https://github.com/sfumato-ai/tela/releases/tag/v0.6.3)，不要把新 EXE 和旧 DLL 混放。运行“环境检查”时选实际使用的后端。见[常驻服务升级](#可选本机常驻服务)。

## 本地直跑 · 推荐先用这条路径

1. 安装或更新 T8 后重启 ComfyUI，避免同时加载两个 T8 副本。单独安装 [官方 Tela](https://github.com/sfumato-ai/tela/releases/tag/v0.6.3) 及其运行依赖（含 FFmpeg），按上游许可使用。T8 不附带其二进制、模型或密钥。未配置 Tela 时，原生节点照常可用。
2. 在**启动 ComfyUI 的同一窗口**设置环境变量。下面是 PowerShell 例子，修改为本机真实路径；其他终端及已运行的进程不会自动获得设置。

```powershell
$env:T8_TELA_EXE = 'D:\Tela\bin\tela.exe'
$env:T8_TELA_MODELS = 'D:\ComfyUI\models'
$env:T8_TELA_TEXT_ENCODER = 'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
$env:T8_TELA_VRAM_MB = '8192'
& $env:T8_TELA_EXE --version
# 在此窗口调用你原来的 ComfyUI 启动命令
```

只要求指定可执行文件绝对路径。模型根目录默认使用当前 ComfyUI 的 models，文本编码器与显存预算可留空。按引擎规则放置 diffusion_models、text_encoders、loras、vae。优先从下拉列表选择模型；旧图可继续手填文件名或 ID，不填绝对路径。每次直跑新建一个离线子进程；不下载模型、不关闭其他进程。默认显存紧张时会请 Comfy 回收同卡的可卸载模型，选 off 可关闭。若 FFmpeg 支持 NVIDIA 硬编，可在启动前显式设置 `$env:TELA_VIDEO_CODEC='h264_nvenc'`。

3. “环境检查”选 `tela_local` 并运行。这里只确认版本和目录，不代表模型已加载。将 Load Image 接“极速生成”的 reference_image，video 输出接 Save Video。选择文件、输入提示词后排队。需要时用文本显示节点查看 report_json。

### EverWorld Omni 1.0 Turbo · 单参考图 6+2

[拖入画布](../examples/workflows/112-everworld-omni/05_Tela_Turbo_6plus2.json)，选择自己的图片，核对底模名和提示词。使用本地直跑，Turbo 整模不叠加下面的 Pika LoRA。二采用 refine，灰色的 split 不生效。[完整说明](RELEASE_1.119.3.md)

**为什么 steps 是 0？** 这里的 0 不发送 `--steps`，不是不采样。上游 `knots` 有 7 个 σ 值，相邻两点采样一次，一采就是 6 步；本例 `shift` 留空，潜放后 `refine_steps=2` 再细化两步。手填正步数前应先清空 knots。两项都没指定时沿用引擎配置。二采的 0 则表示沿用降噪位置之后的原表尾段。画布显示请求的配方，非实测计数。

- **模型选择**：底模 `unet_name`、LoRA `lora_name`、潜放 `model_name` 与 ComfyUI 的 diffusion_models、loras、latent_upscale_models 共用文件列表。本地直跑使用 ComfyUI 解析的文件路径，支持额外模型目录。选 `[manual]` 使用旧图的手填值。HTTP 服务只接收相对文件名，需要服务端存在相应模型。下拉选择不等于接收原生 MODEL；云端还需能够运行 Tela 或连接配置好的服务。
- **多参考**：首图接 reference_image，第二张接“追加参考图 1”，接线后自动展开。视频口接 VIDEO 或 24 fps 的 IMAGE 帧批次，单独配原声可接同编号的视频音轨口。独立音频接参考音频口。先处理直连图、视频、音频，最后追加旧 refs；图片批次按张计。不要把参考视频接到 native_video。
- **双采**：fixed 使用固定宽高，旧工作流保持不变。scale 按输入宽高分别乘倍率，取最近的 32 倍数，恰好居中向上取整。例如 896×512 乘 1.3 得 1152×672。

### 原声驱动数字人口播

打开 [EverWorld 6+2 画布](../examples/workflows/112-everworld-omni/08_Tela_Drive_Audio_6plus2.json)，将照片接「参考图」，录音接「参考音频 1」，选择 `audio=forced` 保留录音并驱动画面。`generate` 是重新生成声音，不保证复述原话；`none` 不输出音轨。按录音长度设置帧数，口型同步仍需检查。[参数与实测](RELEASE_1.120.1.md)

### 可复现的 Pika Ref2VA 六步例子

| 位置 | 设置 |
|---|---|
| 极速生成 | tela_local · minimax_h3_ref2va_pruned_int8_convrot.safetensors · 896×512 · 73 帧 · seed 2608270801 · steps 0 · cfg 1 · audio generate |
| 叠加 LoRA → loras | pika_h3_flex_ref2va_v1_bf16.safetensors · 1.0 · fold |
| 加速与采样 → options | lcm · shift 12/3 · spark off · step_cache off · spectral off · dit int8 · text int8 · vae fp16 |
| knots | `1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0` |
| VAE | minimax_h3_video_vae_fp16.safetensors、minimax_h3_audio_vae_fp32.safetensors |

`shift` 留空继承，或填两个正数（视频/音频，如 `12/3`）。`knots` 必须在 [0, 1] 内严格递减；两个数按单精度读取后相等也会报错。节点不会擅自排序、补点或改步数。

用 `<Picture 1>` 引用第一张图。上表是实测组合，不是模型白名单。7 个采样点构成 6 步，不是零步。自定义 knots 时 steps 留 0；否则 0 表示不覆盖引擎步数。H3 视频帧数按 5+17n 对齐，输入 72 会得到 73，120 会得到 124。单帧是另一个任务，不走视频节点。宽高用 32 的倍数。

**要试 Spark**，固定其他参数，先把两次的尺寸都设为 1024×576，再分别选 off 和 on。输入较小时，即使选 on 也可能跳过；本次 896×512 实测为 10774 行，低于引擎的 12288 行门槛。报告中的 requested 是请求值；observed 只摘录进程明确输出的计时、开关和跳过原因，不会把字段缺失当成加速命中。切换引擎、缓存、量化、折叠方式和编码器都可能改变画面或耗时。

## 资源与速度：连续出片不反复卸载

**单条直跑用 `tela_local`；同一套模型连续生成，优先用 `tela_service` + `inherit`。** 前者每次启动独立进程，退出即释放其资源；后者由你启动服务并复用驻留的权重。ComfyUI 的清显存按钮不会直接管理另一进程。节点不启动后台服务，不改变底模、LoRA、采样表、步数、分辨率或精度。

旧图无需重接，默认按需回收、服务沿用原有策略。想自己调整，搜索 **H3 Tela · 资源与速度**，把它接在「加速与采样」或「潜空间双采」与「极速生成」的 `options` 之间。单采也能单独使用。只连一个；`native` 透传不会执行这套资源策略。

| 显存策略 | 什么时候用 | 生成前做什么 |
| --- | --- | --- |
| `auto`（默认） | 日常使用 | 显存够用时不清缓存、不卸模型。紧张时先释放 Comfy 缓存，复测后才请 Comfy 按需卸载同卡模型。仍不足才收紧本次直跑预算。 |
| `fixed` | 要复现实验预算 | 同样按需回收，但不降低已设置的预算。 |
| `release` | Comfy 模型占用过多 | 主动请求卸载同卡的 Comfy 模型，再评估直跑预算。后续原生节点可能需要重新加载。 |
| `off` | 自己管理显存 | 不请求回收、不自动调整；仍传递显式设置的直跑预算。 |

- **直跑预算**：显存和系统内存以 MiB 为单位。非零节点值优先；0 沿用 `T8_TELA_VRAM_MB` / `T8_TELA_RAM_MB` 或引擎默认。预算是引擎的调度参数，**不是进程硬上限**。显存预留默认 1536 MiB。例如设置 8192，回收后剩余 7168，则自动请求 5632；空闲充足时仍为 8192。没有设置显存预算时，按 8192 MiB 作为回收参考线，充足时不强加上限。如果可用显存连预留值都达不到，会提示风险，有余量时只按至多一半尝试。若原先使用引擎自身的 `TELA_VRAM_BUDGET`，未设置直跑显存预算时保留它。只有明确设置系统内存预算时，自动策略才会按实际可用内存收紧。
- **服务预算**：已运行的 HTTP 服务不接受每个任务更改内存参数。请启动时传 `--vram-budget 8gb`、按需加 `--ram-budget`。若在节点填了预算，报告中的 `resources.suggested_startup_args` 会给出对应的启动参数，不会替你重启服务。服务已热时不按冷启动预算重复腾空显存。**共享服务用 `inherit`**；仅独占、配置了密钥的本机服务可以选 `immediate`（完成后立即请求卸载）或 `delayed`（默认空闲 90 秒再请求）。延迟等待不占用节点，连续提交会取消旧计时，服务本身的超时仍会生效。
- 服务卸载仅在本次成片取回、任务删除确认后考虑。核对服务、渲染次数和空闲状态；忙碌、状态不全或服务更换则跳过。服务的 `/free` 是整台服务操作，无法保证与其他客户端原子互斥。**卸载显存不等于服务退出，也不保证归还全部系统内存。** 退出 ComfyUI 不会保留未到期的本地计时器；建议服务同时配置 `--idle-unload-seconds`。
- **实时状态**：运行时只向发起任务的客户端发送简短状态，约每秒刷新一次，右下角可关闭。显示的是**整卡**用量与系统可用内存，不是 Tela 进程独占量。CPU 前端会尝试通过可选的 NVML 读取单卡数据，不为监控初始化 CUDA；无法确认设备就不代卸模型。关闭「实时状态」不影响预算决策。
- 在极速生成的 `report_json → resources` 查看回收前后、实际请求预算和状态。`scheduled` 只是已安排，不代表已卸载；延迟结果见后台日志或稍后查「环境检查」的 `vram_loaded`。不支持卸载不影响已取回的成片。任务删除回执 `job_removed` 不是显存释放回执。

做速度或逐帧对照时请尽量保持同卡余量一致。显存紧张时，即使种子和采样表不变，Tela 内部调度也可能影响耗时和结果。[查看 v1.116.0 速度和一致性实测](RELEASE_1.116.0.md)。

### 排队、超时和回收怎么判断

**上一次的延迟卸载还在吗？** 新请求被明确拒绝（HTTP 400、413、415、422）且原服务、请求代次与空闲状态仍能核对时，客户端会恢复上一次的延迟检查。超时、服务重启、已有更新的任务或无法判定是否入队时，不会盲目卸载。独占服务建议同时设置服务端空闲卸载；共享服务保留 `inherit`。

- 进度按准备、提交、采样、取回校验和清理报告，100% 不再提前出现在清理之前。采样结束后可能还要等任务清理。服务端提交期间取消，需要先拿到自己的任务 ID 再做清理。
- `report_json → result → timing` 记录音视频起止、解码样本时长、帧率参考与偏差。`warnings` 中提示异常或无法确认的项目。短 AAC 填充与肉眼可见的偏移分开判断；只提示，不裁切、不补静音。

- `resources.service_busy=true` 表示提交前看到服务正在排队或渲染。自动模式不会用别的任务的瞬时显存占用去驱逐 ComfyUI 模型；显式 `release` 仍按用户选择处理。服务繁忙不表示本次任务已提交。
- `resources.service_release=scheduled` 只说明已安排延迟检查，不代表显存已释放。连续出片时建议选 `inherit`，或让独占服务的延迟时间长于两次提交的间隔。选 `immediate` 可能让下一次重新加载。
- 点击取消时，本地直跑也会中止本次 `--version` 检查。HTTP 的健康检查、轮询和下载按总期限处理，不会因服务持续发来少量数据而无限续期。若提交时没有拿到任务 ID，先查看服务队列再决定是否重试。插件不会重发 POST 或删除未知任务。

在单台 4060 Ti 上复核了 Pika 4+2：连续两次、延迟设为 9 秒，第二次命中缓存，结束约 11 秒时首次观测到模型已卸载。另一轮立即回收约 1 秒时首次观测到卸载。三次成片的解码画面和音频均与对照一致。这是轮询观测值，不是定时精度或提速承诺。

## 潜空间双采：先选哪一种？

从 [v1.117.1 工作流包](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/download/v1.117.1/T8_Tela_Workflows_v1.117.1.zip) 解压后，把根目录的 **01_Pika_4加2_快速.json** 或 **02_Pika_6加3_完整细化.json** 拖进画布。先在 Load Image 选择自己的图片。API 子目录只用于程序提交，不要拖入画布。详见[版本说明与工作流选择](RELEASE_1.117.1.md)。

**想快就选 split；想保留完整一采再细化，选 refine。** 两者都在同一次 Tela 任务里完成，不经过 MP4 二次编码，不需要手动再加载一次相同的底模或 LoRA。

1. 把「加速与采样 / Options」的 `options` 接到「潜空间双采 / Two Pass」，再把它的 `options` 接到「极速生成 / Video」。参考图、首帧和 LoRA 仍直接接 Video。
2. 在 Video 设置**一采**宽高，例如 896×512。把学习型放大器放在 **Tela 能访问的** `models/latent_upscale_models/`，在 Two Pass 填文件名，例如 `minimax_h3_latent_upscaler_3d_fp16.safetensors`。**输出**尺寸在 Two Pass 改，例如 1120×640；宽高各为 32 的正整数倍。
3. 旧 Options 的 `upscaler / split / high_size` 三项保持空白。原有的三项接法也继续可用，但不要再串一个 Two Pass。不会悄悄覆盖上游设置。

| 目的 | 上游采样表 | Two Pass 的设置 | 实际含义 |
|---|---|---|---|
| Pika 快速 4+2 | 上文 6 步 LCM 表，Video steps=0 | split，分段 4+2，二采 lcm | 同一张表：低分 4 步 → 潜放 → 高分余下 2 步 |
| Pika 完整 6+3 | 同一张 6 步表 | refine，降噪 0.8，额外 3 步，二采 lcm | 完整 6 步 → 潜放 → 重新加噪，独立排表再走 3 步 |
| Pika 沿用原表尾 3 步 | 同一张 6 步表 | refine，降噪 0.8，额外步数 **0**，二采 lcm | 一采完整 6 步；二采从 0.8 接原表尾段，经过 0.571429、0.333333 到 0 |
| 普通 4+4 | 8 步 Euler；不使用上面的 Pika 6 步表 | split，分段 4+4，二采 euler | 同一张 8 步表的前 4 步和后 4 步，不要求 Pika LoRA |

**普通 4+4 示例**：工作流 07 是 Ref2VA + 参考图，不添加加速 LoRA，CFG 1、负面留空。若要尝试另一种引导设置，可改用 CFG 3.5 并填入非空负面提示词，shift 12/3。可留空 knots、Video steps=8 使用引擎排表；若对齐原生等时间隔测试，Video steps=0，knots 填 `1.0,0.98823529,0.97297297,0.95238095,0.92307692,0.87804878,0.8,0.63157895,0.0`。8 步对裸底模只是短程测试，不保证比常规多步质量好。切换服务时留意它是否预载了 LoRA。

- **不要把 6+3 写进 split 配合 6 步表**。split 的两段之和必须与给定总步数相符；refine 才会先完成一采。refine 的 `denoise` 范围为 (0, 1]，调大往往更容易改变内容。只使用所选分支的参数。
- **二采控制**：`stage2_sampler=inherit` 跟随一采，也可单独指定。split 的切换 σ 设 0 使用原分界，指定其他值会改变后段排表。高级的 `stage2_spark_warmup` 只调预热比例，不会开启 Spark。没有独立的二采模型或种子接口。
- **怎么看报告**：`requested_two_pass` 是请求，不是逐步计数；自动沿用尾段时二采步数显示 null。直跑报告的 `observed.upscale_from / upscale_to / upscale_ms` 来自引擎日志；引擎明确报告切换采样器时，`observed.stage1_sampler` 和 `observed.stage2_sampler` 才会出现。`result` 来自成片解码。部分 LoRA 权重不匹配、视频 LoRA 缺少声音引导或纯底模低步数可能去噪不足时，会尽量提取引擎警告；没看到提示不等于所有权重均生效。服务模式请同时看服务端日志。
- **切换后端**：HTTP 需由服务端提供同名放大器和相应功能，量化仍在服务启动时设置。native 选项是透传已有视频，不会拿 ComfyUI 的 LATENT 送进 Tela。上游参数见 [Tela v0.6.3 两阶段放大说明](https://github.com/sfumato-ai/tela/blob/v0.6.3/skills/tela/tasks/upscale.md)。

**排查步数显示**：先看双采节点上方的配方提示和「潜空间双采」的模式。未参与当前模式的控件变灰，切换模式仍保留原值；由引擎决定的尾段不显示成固定步数。02 用的是 `refine`，分段栏里的 4+2 不参与计算；05 的额外步数为 0，表示使用原表尾段，换表后应重新核对。参见[导演台与双采速查](RELEASE_1.117.1.md)。

## 其他接法

- **多媒体参考**：可直接接主节点，也可用 previous 串联图像、视频及音频后接 refs。主节点的 reference_image 在前，首帧和尾帧有独立输入。forced 模式使用一条独立音频，或者只用一个带声音的参考视频。none 不输出音轨。
- **叠加 LoRA**：按 previous 顺序传递文件名、强度、放置方式。清空继承项需显式选 reset_loras。不要对已预加载相同 LoRA 的服务重复叠加。
- **加速与采样**：inherit 不传该字段。可指定 Spark、步缓存、Spectral、参考缓存及参考压缩。旧版潜放三项一起填写即为 split；独立二采降噪请改用上面的 Two Pass。各组合由引擎及硬件决定支持情况，本次未逐项完成 GPU 验收。
- **回到原生**：将原流程的 VIDEO 连接 native_video，切到 native；按需只计算选中的输入。不要同时给两条分支挂独立的保存节点，否则两路都会作为输出被排队。原生 MODEL 上的 LoRA、语义桥、Sol-Attn 等不会自动复制到 Tela。外部任务报错时不会自动换引擎重跑。

## 可选：本机常驻服务

原版 0.6.1 的 `tela serve` 读取图像或视频参考时会报 `cannot upgrade shared ledger gate`（[上游 #562](https://github.com/sfumato-ai/tela/issues/562)）。上游已在 [0.6.2](https://github.com/sfumato-ai/tela/releases/tag/v0.6.2) 合入 [#595](https://github.com/sfumato-ai/tela/pull/595)。本地直跑不经过这段服务代码。

1. 从 [官方 0.6.3](https://github.com/sfumato-ai/tela/releases/tag/v0.6.3) 选择与平台和驱动匹配的完整压缩包，核对官方校验值，解压到新目录，保留原来的 DLL、assets、presets 目录结构。FFmpeg 和 ffprobe 仍需在 PATH 中。已有旧版 `0.6.1+t8.ref1` 回移修复的用户可以继续使用原安装，不要将旧 `tela-t8.exe` 复制到新版目录。
2. 待旧服务任务结束，在启动它的窗口停止旧进程。把你原来的启动命令改为新目录的 `bin/tela.exe serve`，保留模型、端口、量化、密钥和参数。只更新 T8 插件、修改 `T8_TELA_EXE` 或重启 ComfyUI 不会替换已运行的服务。
3. 在 T8 的“环境检查”选择 `tela_service`，确认 `health.version` 为 `0.6.3`、`ready` 和 `authenticated_route_checked` 为真。若仍是 0.6.1，核对端口是否连到旧进程；不要删除 refs 来规避报错。检查只读，实际生成才验证权重和参考解码。

### 常驻 Pika 六步示例

下例在本机用两个 PowerShell 窗口分别启动服务和 ComfyUI。用密码管理器生成一个随机长密钥，按提示在两个窗口各粘贴一次同一个值（不要写入命令行、工作流或日志）。修改路径，确保 8765 端口空闲、显卡支持 NVENC，且上表模型已备齐。只监听 127.0.0.1。

```powershell
# 窗口 A：启动服务。Read-Host -MaskInput 需要 PowerShell 7.1 或更高版本。
$env:TELA_API_KEY = Read-Host 'Tela API key' -MaskInput
$exe = 'D:\Tela\bin\tela.exe'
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

1. 选择 `tela_service` 运行“环境检查”。应看到 `ready=true`、`authenticated_route_checked=true`，使用上方新版时 `health.version` 为 `0.6.3`。检查通过不等于模型已完成出片。
2. 接线仍是 Load Image → 极速生成 → Save Video，另接“加速与采样”。**unet_name 选 [manual]、model 留空、量化四项全选 inherit、不要重复连接 LoRA**，其余沿用上表的尺寸、帧数、knots、LCM、shift 和开关。示例提示：`Use <Picture 1> as the appearance and setting reference. The subject walks along the street. The camera pulls back gently. Soft footsteps.`
3. 服务会一直运行，空闲后可卸载显存，下次任务再加载。关闭 ComfyUI 不会关闭服务；确认没有任务后，在窗口 A 按 Ctrl+C 停止服务。切换接口前确认没有未完成的任务。

节点只发一次创建请求，轮询本次任务，取回并校验 MP4 后尝试删除该任务。中断时尝试取消，服务拒绝不代表停止成功；检查服务日志和 `job_removed`。T8 不会停止整个服务、丢掉参考图或静默切换版本。验证范围见[本版说明](RELEASE_1.119.2.md)。

本地直跑在直跑渲染前会先读引擎版本。5 分钟内相同程序可复用已成功的只读版本检查，路径或文件状态变化会重查；“环境检查”始终实测。若首次 30 秒版本探测超时且任务还有剩余时间，只重试一次只读的 `--version`（最多 60 秒，计入任务总超时）；成功后在 `engine.version_check_retried` 留下标记。不会重复提交渲染或 HTTP 任务。

若出现坏包、坏帧或音轨不符，节点停止并报错，不用其他视频替代。先检查 FFmpeg、编码器和可用显存，排除其他进程抢占。详见[上游服务说明](https://github.com/sfumato-ai/tela/blob/v0.6.3/skills/tela/tasks/serve.md)。
