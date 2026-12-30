# 更新日志 / Changelog

## 1.120.1 — 2026-12-31

- [Tela 原声驱动数字人](docs/RELEASE_1.120.1.md)：新增 EverWorld Turbo 一张照片配一条原声的 6+2 双采示例和音频模式提示。保留原有默认行为，口型可能提前。
- Added a Tela portrait workflow and a visible hint for `audio=forced`. The input recording drives motion without guaranteeing exact lip sync.

## 1.120.0 — 2026-12-31

- [Tela 多参考与双采](docs/RELEASE_1.120.0.md)：图片、视频、音频可直连，底模、LoRA、潜放模型从 ComfyUI 列表选择。双采新增倍率模式，按 H3 的 32 像素网格对齐；画布显示采样表对应步数。保留旧 refs、手填名称和固定尺寸。
- Added two EverWorld Turbo 6+2 workflows with direct references, with and without a LoRA. Local Tela resolves registered ComfyUI model paths. Cloud deployments still require a working engine and access to the selected weights.

## 1.119.3 — 2026-12-31

- 新增 [EverWorld Omni 1.0 Turbo × Tela 本地 6+2](docs/RELEASE_1.119.3.md) 参考图工作流，提供 ComfyUI 画布和 API JSON。选择自己的参考图后即可使用已配置的本地引擎，原生 01–04 工作流不变。
- Add a single-reference Tela workflow for EverWorld Omni Turbo: six LCM steps, 3D latent upscale and two refinement steps. No persistent service required.

## 1.119.2 — 2026-12-31

- [Tela 0.6.3 与参考素材修复](docs/RELEASE_1.119.2.md)：更新 [#562](https://github.com/sfumato-ai/tela/issues/562) 排查提示和服务启动示例，修复短密钥破坏状态字段、取消状态不明及 shift / knots 参数校验。**旧版常驻服务请另行升级并重启**，不丢弃参考、不自动重试。
- Recommend official Tela 0.6.3 for HTTP references (upstream fix in 0.6.2). Preserve health field names, identify cancellation and validate the submitted schedule before dispatch. Upgrade the running server separately.

## 1.119.1 — 2026-12-31

- [Context IR 参考语义理解](docs/RELEASE_1.119.1.md)（[#35](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/issues/35)）：更新外部分析默认模型与示例，修复直连 OpenAI 时的温度参数兼容性。旧图可右键迁移；本地校验、上传确认和第三方模型选择不变。
- Updated the optional Context IR provider to use gpt-6-luna for new nodes. Added an explicit migration action for saved OpenAI workflows without changing upload consent or retrying requests.

## 1.119.0 — 2026-12-30

- [KJ H3 Sage 长视频防灰](docs/RELEASE_1.119.0.md)：主包新增可选 MODEL 节点，针对长序列跨步读取的索引回绕；只保护接入的分支，不改全局算子。附单采 6 步、共享双采 6+2、独立双采 4+4 及非默认压力图。
- Built in the optional H3 Sage long-stride guard and three workflow templates. Existing graphs and all 859 earlier node interfaces are preserved. A separate high-memory test graph is available in the workflow directory.

## 1.118.0 — 2026-12-29

- [EverWorld Omni Turbo](docs/RELEASE_1.118.0.md)：新增全任务条件、原生六步 LCM 与二采条件对齐。支持文生、首尾帧、多参考和组合参考。内置四套工作流，默认双采 6+2，共用底模和种子。
- Added three EverWorld Omni Turbo nodes and four workflows: native 6-step LCM, optional 3D latent upscale with 2-step refinement, and resolution-aware first/last frame conditioning. Existing 856 nodes are unchanged.

## 1.117.1 — 2026-12-28

- [导演台](docs/RELEASE_1.117.1.md)：修复编辑框关闭丢稿、存储失败无提醒、保存回执丢失误报冲突；支持导出草稿、停止等待打开项目。批次可明确收起继续或本镜后暂停，退出不再自动提交下一镜。
- 优化长工程输入、历史回执查询和任务轮询；保留完整镜头 ID 校验。混音试听增加分段耗时。加载节点新增只读画布模型路径检查，不替换模型。
- [Tela](docs/TELA.md)：展示双采实际配方，减少多模态请求组包的内存占用，修正清理进度和明确拒单后的延迟卸载，增加音画时间偏移提示。856 个节点接口与 14 对示例工作流 JSON 不变。
- Director: safer drafts, save recovery, explicit batch controls, faster history and model path checks. Tela: recipe hints, leaner request encoding, safer release scheduling and A/V timing diagnostics.

## 1.117.0 — 2026-12-27

- [安装与选图](docs/RELEASE_1.117.0.md)：旧工作流无需重接，附 14 份画布和对应 API 文件。
- 遮罩编辑：源帧请求或解码失败时不再显示上一帧，停止等待并允许重试当前帧，保留未保存的笔画。
- 导演台：启动模块加载失败时显示重试入口，保留原工程链接；加载较慢时可以继续等待，不自动刷新。修复子路径代理下界面模块、成片回放和规则检查请求丢失路径前缀的问题。
- [Tela](docs/TELA.md)：冷启动版本探测可取消，HTTP 读取遵守总期限，服务繁忙时自动模式不再因其他任务误清 ComfyUI 模型。减少下载时整份视频的内存复制，修正过期资源提示和双采参数校验。
- [二采](docs/PASS2_EQUAL_BUDGET.md)：按当前 AV 块重建自有采样器布局，保留第三方包装与用户参数；同步裁剪正负条件。保持全幅默认，不把独立分块当成同步 Euler 或提速保证。
- [语音](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/blob/v1.117.0/docs/SPEECH_VALIDATION_REPORT.md)：精确裁切拒绝含糊的时间戳、半个词和重复台词；独立执行器没有队列服务时保留成品，明确告知宿主负责释放资源。
- 兼容新版 ComfyUI 的采样、文本分词与 VAE 行为，修正单帧解码边界和视频转换资源占用。补齐 Tela 的节点索引。
- [示例目录](examples/workflows/README.md) 补齐分类和接线说明。修复画布整理工具可能错排提示词、宽高和帧数的问题；不覆盖旧备份，不能确定参数归属的文件不写回。已发布工作流 JSON 不变。
- 修复 Windows 插帧任务刚结束时被误判为残留进程的问题；插帧检查工具可从独立解释器启动，皮肤效果验证工具可指定本地样片。
- 发布检查交叉核对 Registry 的节点和版本状态，避免把相互矛盾的状态报告为可安装。

## 1.116.0 — 2026-12-27

- 新增 [H3 Tela · 资源与速度](docs/TELA.md)：按需回收同卡显存，可设直跑显存和内存预算。余量充足时保留模型，旧图无需重接。
- 常驻服务支持沿用服务策略、空闲延迟或立即请求卸载。仅向任务发起端显示整卡显存、系统可用内存和引擎状态。
- [安装、工作流和速度对照](docs/RELEASE_1.116.0.md)：9 份含资源节点的 Tela 图，保留 5 份原生对照；均有画布和 API 版本。

## 1.115.0 — 2026-12-26

- 新增 [H3 Tela · 潜空间双采](docs/TELA.md)：支持同一采样表分段（4+2、4+4），或完整一采后独立细化（6+3）。原有 854 个节点接口保持不变。
- 二采可指定采样器、调整分段切换 σ 或独立细化的降噪与步数。直跑报告区分请求参数、引擎日志和实际视频尺寸。
- [版本说明与工作流](docs/RELEASE_1.115.0.md)：7 份本地直跑、2 份常驻服务、5 份原生对照，均提供画布与 API 格式。引擎和权重另备。

## 1.114.0 — 2026-12-26

- 新增 5 个可选 [H3 Tela 节点](docs/TELA.md)，支持本地直跑、回环地址常驻服务及手动切回原生路径。原有 849 个注册节点顺序不变。
- 支持多媒体参考、LoRA 叠加、采样表和加速选项；校验输出视频与音轨，报告请求和执行结果，不会静默重试。
- 提示官方 Tela 0.6.1 服务的参考素材锁冲突。单独提供 Windows x64 cu134 旁置修订版，不随插件自动安装。详见[版本说明](docs/RELEASE_1.114.0.md)。

## 1.113.0 — 2026-12-21

- 新增[原生加速对照工具](docs/t21-native-acceleration.md)，分别记录编码、采样、解码和保存耗时，核对实际生效的分块、稀疏注意力及 LoRA 处理。实验策略不开默认。
- 独立工具支持 Turbo 4+4、Pika 6+3 保存首采结果并单独重试第二采；支持从最终潜变量重新解码交付。六步 Pika 可对照 2+4 和 4+2。
- 权重诊断新增量化格式与前缀匹配信息，修复 Fun Control 逐层量化标记保留问题；减少音视频保存的额外内存占用，处理 Windows 上特定 FFmpeg 回读异常。[版本说明](docs/RELEASE_1.113.0.md)

## 1.112.0 — 2026-12-21

- 新增[分段保音与参考扩画工作流](examples/workflows/111-j20/README.md)，支持多段原声回贴、跨镜音乐、拖动定位与三个可选参考图槽。
- 导演台增加多音轨选取、角色绑定、补拍预览和逐帧擦线对比；新增首中尾及接缝抽查。
- 修复片尾及 LoRA 缓存失效、旋转素材定位和新版 Core 下 VAE 布局、采样方法恢复误报。[版本说明](docs/RELEASE_1.112.0.md)

## 1.111.1 — 2026-12-19

- 修复导演台录音选区、关键帧与裁片的帧偏差，以及混音、草稿恢复、参考素材和成片导出问题。
- 修复新版 Core 的 Sol-Attn Morton 重排、语义桥精度、双采遮罩、分段提示词和采样恢复等兼容问题。
- 更新 [三套 MoBack 工作流](examples/workflows/110-moback/)，编辑关键帧模式已联动原片帧号。[版本说明](docs/RELEASE_1.111.1.md)

## 1.111.0 — 2026-12-18

- 新增可选 [MoBack 四步换景与重打光](docs/MOBACK.md)：接视频或 H3 解码画面和原音，支持文字、背景图和编辑关键帧三种引导。
- 提供模型加载、关键帧提取、视频换景三个节点和[三套可编辑工作流](examples/workflows/110-moback/)。不修改 H3 模型与已有采样流程。[版本说明](docs/RELEASE_1.111.0.md)

## 1.110.0 — 2026-12-09

- 导演台支持按镜头或全片帧区间启用参考，分清视频配对声、独立参考音和驱动录音；不改变原稿或默认模型、采样。
- 手机实拍新增 VFR、方向、音轨预检与明确的另存转换，原片保留；修正短片 AAC 交付时钟和断线后已完成制品的恢复。
- 新增三份已验收的镜头工作流。保留旧图与默认路线；未通过时钟对照的 Steppe 不纳入。[版本说明](docs/RELEASE_1.110.0.md)

## 1.109.0 — 2026-12-07

- 新增 [H3 区域参考动作引导（实验）](docs/H3_MOTION_REFERENCE_STEER.md)：全帧／羽化 ROI 查询偏置、独立参考 V 增益与实际审计，默认关闭。
- 新增[参考注意力隔离（实验）](docs/H3_REFERENCE_ISOLATION.md)与实际审计节点；同一隔离拓扑下可选择请求内 CPU KV 复用，默认不改变原生行为。
- 新增可选的角色脸部、左手、右手局部返修节点：镜内传播与重新确认，独立回贴、区外 RGB 和原声保护，可按回执恢复原片。
- 导演台可逐词校订识别字幕、手动补录和标注说话人，按源词区间编辑译文；原文、译文可分别导出 SRT 与 VTT，采用范围不变时可恢复校订稿。
- 导演台支持在波形上裁切原声、对白与音乐，调整增益关键点与淡入淡出，独奏和对白避让；全轨试听可直接用于 MP4 或 EDL＋WAV，原片不变。
- 导演台新增 24fps 直切剪辑包，带 CMX3600 EDL、整轨 48kHz PCM WAV、重连清单与冻结源素材；保留原有 MP4 导出。
- 导演台可按音乐强拍、手标拍点和独立对白轨的停顿建立切点草稿，可拖动、关闭吸附、锁镜长并保存重开；不改原片或模型采样时钟。
- 导演台的镜头证据面板可管理场次、角色覆盖、道具交接和动作覆盖；按声明与输入变化标出相关待核项，不改作者稿或生成参数。
- 导演台支持按所选镜头批改明确标名的提示词字段，预览新增、修改或清空；只应用勾选项，可一次撤销，不改未选稿件或素材指代。
- 导演台“整片串播”可按说话人和帧区间重做单句对白，可对照原声、读取已登记候选，不改画面、原始采用片或续拍状态。
- 导演台的人工遮罩可在同一镜头内用 RAFT 向前后传播，可跳到低置信或切镜后无锚点的帧，单帧补笔再传播，原片和手稿保持独立。

- 新增可换素材的扩画、表演迁移、双角色走位、分镜稳定工作流；独立原声与遮罩边界写入各目录。未通过的空间分块、严格节拍与重绘实验不作默认推荐。
- 增补导演台 LOW 试镜转高清、批次恢复、分镜参考、LUT、转场、长片重新交付和原生 AV 输出回读；保留现有入口和默认流程。
- 新增可选 AnyFlow 2、Pi-H3、条件投影、双时钟 Heun 和 HyperFlow Flash 创意 LoRA 路线；模型与第三方模块需要按说明自行选择，不把未实测组合标为已验证。
- 保留旧快照、第三方补丁、旧工作流与已有前后端接线的防回归，更新本地采样准入检查。详见 [v1.109.0 说明](docs/RELEASE_1.109.0.md)。

## 1.108.0 — 2026-12-02

- 新增可选 [H3 动作增强 / Motion Q-Norm](docs/MOTION_QNORM.md)，按当前底模自身 Q-Norm 逐层缩放，支持双采独立接线；不改写底模。保留实验标识，不默认开启。[版本说明](docs/RELEASE_1.108.0.md)

- Corrector 加载节点支持从 `models/loras` 选择模型。旧 `models/h3_correctors` 目录继续可用，同名时优先读取旧目录。[用法](docs/SULPHUR3_CORRECTOR.md)

## 1.107.0 — 2026-11-26

- 新增 Sulphur-3 可选 Corrector 加载与应用节点。支持单采和双采，沿用所选 LoRA 和后处理顺序。附 20 步 Euler 候选工作流。[版本说明](docs/RELEASE_1.107.0.md) · [接线与验证范围](docs/SULPHUR3_CORRECTOR.md)

## 1.106.3 — 2026-11-17

- 保留旧shift协议优先级，避免旧用户层增加可选grids后被错误切到新接口；原四参数与原生Core0.45网格接口保持。
- 两种兼容负例先失败再修复，三Core回归通过；[说明](docs/RELEASE_1.106.3.md)。

## 1.106.2 — 2026-11-17（候选，未发布GitHub Release）

- 修复旧用户层只有可选grids参数时被新接口识别误拒，保留原调用及真实错误；已覆盖修复前失败与三Core修复后回归。
- 保留804节点和22套已审图；[说明](docs/RELEASE_1.106.2.md)。已发布的1.106.1附件和标签不替换。

## 1.106.1 — 2026-11-17

- 兼容Core0.45的FinalLayer显式PDD网格，同时保留旧四参数与shift接口、原始delegate和真实错误。
- 完成社区Issue/PR核对；保留原804节点及22套已审工作流，未修改采样配方或重新授予画质资格。
- [详情](docs/RELEASE_1.106.1.md) · [社区处理与验证边界](docs/COMMUNITY_ISSUES_20261117.md)

## 1.106.0 — 2026-11-17

- 追加16个独立创作入口：2D放大、定向编辑、LoRA区间、Flash独立加载、DMAD重加噪、IC、声音尾接/释放与最终音轨审计；原788节点和默认保留。
- 修正直接双时钟部分音频的续采缩放，保存已通过的4+4翻书和Flash6+3（9NFE）声音工作流。
- 保存22份已审UI/API图，指定通过媒体共28个不同SHA；失败原图、私人素材/模型/ROADMAP不发布。Realism原资产未取得授权，不宣称命名风格资格。
- [详情](docs/RELEASE_1.106.0.md) · [工作流](examples/workflows/98-nov12-reviewed/README.md) · [验收范围](docs/NOV12_ACCEPTANCE.md)

[首页](README.md) · [English](README_EN.md)

## 1.105.0

- 保留原780节点，追加8个独立入口：Stage真实复用、关联噪声、TaoMate-HD、NAG与实际调用审计、局部SFX、二采首尾条件、显式颜色稳定，总计788节点；旧图与默认保持。
- 导演台可选接入适配采样边界，Creator连接实际消费者；指定单采和标准4+4已实测失败交付后的0新增采样恢复。修复真实32B Qwen低显存前缀缓存误失效，保留用户模型与有序多LoRA。
- 修复有限AAC解码峰值被误拒、Source任意资源硬上限、实际时钟API兼容、DoRA空组合及交付合同，保留真实数值、维度和文件完整性检查。
- 保存[11套已审UI/API工作流](examples/workflows/97-nov09-reviewed/README.md)。原27方向有限验收已对账，32个已分配逻辑评分通过，最后服装画面于2026-11-09获接受；旧失败图不推广。
- 服装配方先给原片设色作为控制输入，再低噪声模型细化；`source_recolour`明确保原片纹理，不冒充任意款式/材质编辑或通用原生去闪烁。生成后无RGB校色。
- 保留原采样准入历史，追加本次确切源码与已审配方的有限记录，继续拒绝未知新增调用、篡改文件、借用媒体和缺失工作流。

[版本说明](docs/RELEASE_1.105.0.md) · [自动/GPU/性能/人工验收范围](docs/NOV08_FULL_ACCEPTANCE.md)。PH3专用图像栈按用户要求排除；不把指定素材、资产和配方验收扩大为任意组合认证。

## GitHub 源码修复：新版Core兼容与Issues／PR核对（2026-10-31）

- 补查“旧单桥正常、新多桥报错”的区别：新增Core链接图预检／V3分发／组合Apply／原生AV回归；三版Core的实际五种多桥组合各10例CPU衔接与最新Core的30例真实Bridge CUDA检查通过，未复现独立多桥故障。本次补检未改运行代码，原反馈仍需完整堆栈确认；GPU检查仅涉及Bridge适配器，不冒称完整H3成片验收。
- 原生H3 SigmaShift按未改变的实际执行函数与live字节码验证，保留真实模块SHA用于缓存身份；同文件新增其它Core节点不再导致误拒。Bridge计算、旧节点默认、采样表、音频与LoRA不改。
- 修复已注册非持久buffer被state_dict hook显式导出时的原始身份恢复，匹配扩画#32的错误类型；真损坏、未注册路径与伪造导出内容仍拒绝。
- 在本机最新Core、v0.43.0、v0.41.1分别验证，真实既有四份Bridge权重完成CPU软件衔接。15个开放Issue与两个PR已核对：#31已有更严格兼容实现，#29实际复现模式分发错误，未盲目合并。当前没有新增训练H3 GPU／原报告完整工作流／实际Python3.13运行资格。详见[兼容说明](docs/CORE_COMPAT_20261031.md)。

## GitHub 源码更新：Pika双采及两种6+3（2026-10-30）

- 末尾追加Pika原生LCM双采节点，4+2/3+3共6次前向；实际调用学习型3D潜空间放大，保持音视频时钟、随机噪声流及两阶段独立多LoRA链，原779节点定义保持。
- 保存八套已审原生工作流：文字、首尾、图片/视频参考，以及普通Pika6+3和可选完整NV 2K6+3。普通版默认约0.6MP，不加载2K Refiner，保留一采声音；原有单采和2K路线保留。
- 两份独立反馈按binding和成片SHA核对，指定画面与声音均通过。CPU、实际GPU、前端往返与完整播放分别记录；源码审计限定新桥接范围，不扩大历史准入资格，不包含模型、媒体或本地交接。详见[使用说明](docs/PIKA_DOUBLE_SAMPLING.md)及[八图索引](examples/workflows/95-pika-dual/index.json)。

## 当前版本：1.104.0

- 新增Pika Flex采样准备节点，复用现有LoRA加载器和Core LCM/FLOW_AV，自动提供作者6步sigma及12/3音视频时钟。
- 保留原778节点前缀、已有多LoRA、用户补丁和旧工作流默认值；保存文字、首尾帧、参考图三套已审原图，首尾图保留完整124帧。
- 三份指定画面人工通过；反馈中声音未审核状态保留。170项已有CPU回归、三条GPU实跑及浏览器往返已验证，发行检查另行记录。详见[版本说明](docs/RELEASE_1.104.0.md)与[用法](docs/PIKA_H3_FLEX.md)。

## 1.103.0

- 正式收入完整Open Regenerate合并权重与独立Sharp曲线、已有视频2K细化及共用底模HyperFlow8+3两种入口；另存8步低起点实验。
- 修复共享底模的内存分块配置与Sharp父层委托，保留原声、模型和LoRA选择；四个追加节点后合计778，原774源码节点前缀不变。
- 纳入已审导演台首尾交付、音轨字幕、逐帧MASK及此前Compact／音画循环／Solar源码更新；七套新已审图保留原JSON。完整TARA失败实验继续排除。
- 432项Core CPU回归和来源门禁通过；完整模型与人工接受仅限已绑定样片，发行包单独检查。详见[版本说明](docs/RELEASE_1.103.0.md)。

## GitHub 源码更新：完整配方2K与已审导演台改动（2026-10-29）

- 新增Open Regenerate完整配方加载、细化准备和实际运行报告，支持作者合并Refiner/Turbo/Sharp及独立时间曲线；保存已有视频和HyperFlow8+3两种2K工作流。所选已有视频完整3步已生成121帧2K并核对实际分支调用，8+3及8步低起点实验也已完成整片2K、实际分块/曲线调用、声音与浏览器核对。保留用户LoRA顺序、强度与原声；三组指定样片已获人工接受，不冒作者BF16逐位一致、加速引擎速度或任意输入保证。Kijai纯refiner仍可用既有原生LoRA加载器，无需更新节点。默认3步、8+3和8步低起点实验图均已保存；此前已审的导演台四套接线一并保存。版本保持1.102.0，仅同步GitHub源码。详见[接入说明](docs/OPEN_REGENERATE_2K.md)。
- 修复共享底模在一采后配置二采内存优化时误读另一活跃分支方法，造成FFN重复分块及注意力分组跳过的问题；按所选MODEL逻辑方法配置，保留用户明确选择的覆盖。Sharp临时hook保留上游父层替换，退出及异常后清理。
- 导演台按实际交付窗口定位首、中、尾条件，修正小数秒帧数和锁原声上下文偏移，保留普通节点旧默认及单采、双采和HyperFlow配置。
- 已采用音轨可用本地CPU模型识别为可编辑字幕稿，支持取消、读取既有任务和SRT/VTT导出，保留源音轨及来源记录。
- 新增逐帧手绘遮罩、擦除、撤销、明确范围复制、保存和导出；追加源RGB24绑定的MASK加载节点，沿用现有局部返工流程。
- TARA完整方法经复审仍有半脸问题，动作无明显收益，按原计划保留独立研究并从未发布候选的标准节点注册入口移除；旧774节点和新增MASK节点保留。仅偏置版本画面、声音通过，不冒称完整TARA通过或已有动作收益。详见[使用说明](docs/H27_DIRECTOR_WORK.md)和[TARA实验范围](docs/H27_TARA_EXP.md)。
- 修正TARA仅时间偏置模式误用两路原生坐标起点的问题：`align_clock=false` 保留原生RoPE，偏置独立按对应动作时间计算；关闭节点仍返回原模型，不自动换模或替换用户设置。
- 补齐两路有声参考视频的六种用途/次序边界，以及实际中文音轨的字幕裁切、编辑、取消和识别子进程异常恢复验证。完整TARA与仅偏置对照分别保存完整执行图及独立人审结果，不用组件对照替代完整方案。

## GitHub 源码更新：导演台与已审扩展（2026-10-27）

- 导演台多 LoRA 行可独立设置解析策略，配置随保存、复制与恢复保留；修复强度输入、损坏摘要及实际加载行来源显示。配置摘要区分草稿、冻结版本和已观察结果。
- 修复音色参考的选区裁切、多素材音频槽映射及整片导出的声明时钟；改善取消、任务终态与重启恢复记录。
- 局部返工明确支持道具、遮挡和细边缘；新计划核对完整逐帧内容，保留旧计划兼容。优化 CPU 遮罩扩展，并补齐 Python 3.13 兼容诊断。
- PTD 专用加载入口增加 Compact 4／8 hop 存储适配，修复同路径权重替换缓存及共享模型预处理恢复。指定 Compact 4 步完整训练模型已完成对照，指定样片画面与声音已于2026-10-27获人工接受；未扩大连续 HEAD／TAIL 协议。
- 新增默认关闭的音画循环设置、解码和运行报告入口。指定完整训练模型已生成三圈审片；其它模型与控制组合保留用户选择，不冒称全部验证。
- 新增 Solar 结构编码、默认关闭的静音采样作用域和实际运行报告；沿用独立 LoRA 加载器、共享种子及现有采样器。指定158帧4步对照已完成，原声用于最后交付，指定样片画面与声音已于2026-10-27获人工接受；不改变旧工作流。

版本保持1.102.0；本节为GitHub源码更新，不重复上传同版本Registry。详见[本次范围与工作流](docs/H24_SOURCE_UPDATE.md)。

## 1.102.0

### 导演台区域控制、关键帧与独立采样扩展（EXP）

- 保留原738节点，追加30个独立入口，总计768；旧工作流与用户模型／有序多LoRA选择保留。
- 增加区域裁剪控制、首中尾关键帧、字幕侧车与收尾事件；修复慢历史恢复、Windows原子保存和HyperFlow阶段进度／条件报告。
- 新增投影／INT8行分块、参考时序打包／逐步缓存、PTD4／6步及连续2+2／3+3、独立FreeVideo H21 v4与默认关闭MC算子。
- 修复FreeVideo High的FP32历史存储别名及隔离worker写pyc污染密封目录的问题，保留真实采样公式和完整性检查。
- 保存本次已审来源工作流；竖屏双采采用通过的LOW448×800到576×1024配方，不混入旧失败实验。
- 94组固定来源成片的人审通过不扩张为所有模型、设备、性能或冷恢复组合认证。见[版本说明](docs/RELEASE_1.102.0.md)与[工作流目录](examples/workflows/90-h21-reviewed/README.md)。

## 1.101.0

### 普通工作流功能命名整理（源码更新）

- 将 918 份公开普通提示词副本从 `Plain_001.json` 式编号改为原功能／采样／阶段加 `_普通提示词.json`，与对应原图同目录。
- 更新原版对照索引、分类说明及旧名／新名／SHA 映射；构建器与目录检查共用规则，防止再生成不可辨识的编号。
- 只改示例路径与文档引用，原工作流及普通版 JSON 字节保持，不改变节点、接线、模型、LoRA、采样或用户已保存画布。

### 视觉标记编辑器交互修复（源码更新）

- 拖动时实时显示框线与像素宽高；松开才写入草稿。竖图按真实显示区域换算，留白不参与框选。
- 新增人物／目标框按钮与自动唯一ID；直接编辑ID、角色、描述、颜色和动作关系，无需手改JSON。
- ID改名同步关系，删除框清理依赖关系；未完成的框／关系不能应用，取消不改节点，旧图与节点接口保留。
- 默认点选／移动／边角缩放，显式新增／重画；完整草稿撤销重做、未应用退出确认、重复打开保留草稿。
- 区分自动绘框和已有标记图；增加无ID／控制点／关系线的Prepare实际输入预览，与CPU输出逐像素核对。
- 外部连线字段提示来源、保留值与连线，不假写隐藏控件；子图／Reroute底图解析与局域网HTTP的SHA回退补齐。
- 名称／描述前置、技术ID折叠，支持图上选择人物→目标关系；本批仅前端与相关测试，无新GPU或生成画质认证。

### 普通提示词工作流补齐（源码更新）

- 为公开目录中 918 份含 Relay 的工作流保存独立普通提示词副本，含双采、分块、长视频及 Full／Cold 恢复路线；原 JSON 字节保持。
- 新增普通完整提示词入口，只有整段文字与帧数；兼容来源校验需要的零事件描述，不安装 Relay 注意力路由。旧 737 个节点接口与顺序保留，新入口追加为第 738 个。
- 模型、LoRA、步数、sigma、放大器、音频和阶段结构保留；SPEED 各阶段仍独立编辑文字，普通任务使用独立保存名称。
- [普通版总索引](examples/workflows/PLAIN_PROMPTS.md)提供逐图对应；原样片的画质验收不转移为新文字版本的验收。

### 2026-10-19 源码修复与用户工作流（不另发 Registry 版本）

- 模型类名／未验证 LoRA 及补丁组合改为警告，保留用户选择；真实接口、张量和文件完整性仍校验。
- 修复 Stage 加载前 forward/hook 误判及新版 Core bypass 生命周期识别；移除 Stage 自定元数据／张量大小上限。
- 修复新版 Core 多关键帧独立强度适配与实际启用状态报告；本机工作流采用独立已安装索引，旧 JSON 和素材不覆盖。
- 原样收录用户改好的[空间精准控制参考生视频](examples/workflows/84-visual-marker/MiniMax+H3空间精准控制参考生视频.json)，按要求不重跑。
- 修复已有分范围 CPU 证据；不声称新增完整模型 GPU、远端 Linux 或全部组合验收。细节见[模型组合策略](docs/PATCH_STACK_POLICY.md)及[Core 与索引维护](docs/MULTIKEYFRAME_CORE_COMPAT.md)。

### H14 已审 LoRA 生成行作用域（EXP）

- 新增独立 MODEL 行作用域与采样后实际调用审计两个节点，保留原735个接口、默认值和旧工作流，总注册737。
- plain LoRA 可显式选择生成音频／视频行的直接残差；完整目标预检、原生融合保留、异常清理和用户 owner 委托分开报告。
- 两段真实画布5秒、864×480原生音画人工审核通过，保存普通 LoRA／generated_audio 两张短名来源图，不改参数或重采。
- 只接受指定两片，不保证另一模态最终不变、声纹隔离、全部 LoRA 兼容或提速；大型fc2和generated_video成片未继承此次资格。
- [1.101.0说明](docs/RELEASE_1.101.0.md) · [用法](docs/H14_TOKEN_SCOPE.md) · [已审工作流](examples/workflows/89-h14-reviewed/README.md)。

## 1.100.0

### H13 已审AudioFirst与普通Hybrid（EXP）

- 追加同条件Tiny投影／实际成片锁音审计两个独立节点，复用原Source AV strict锁音；不另造采样器。
- 支持ComfyUI原生普通Wuli Hybrid八步模型，独立完整SHA准备工具，不需转换或额外FlashGen LoRA。
- 修复Wuli跨调用旧stat缓存可能误认权重内容的问题；每次完整SHA核对，保留真实错误。
- 两项真实画布5秒／0.4MP成片人工审核通过，保存两份短名来源图；旧733接口、默认、顺序和旧工作流保持。
- [1.100.0说明](docs/RELEASE_1.100.0.md) · [已审工作流](examples/workflows/88-h13-reviewed/README.md)。

## 1.99.0

### H11 已审原生增量（EXP）

- Spark独立补丁／预检／Audit；Wuli原生8步及4步三文件Compose，不自动换模型。
- Audio-only参考／条件，DRIVE与FINAL分开；EAV／Relay仍可外置。
- FreeVideo实时只读阶段提示与耗时卡；Bridge SHA绑定侧车；镜头提案票据。
- 七项人工审核通过，八份短名工作流保存；旧720接口／默认值及旧工作流保留。
- [1.99.0说明](docs/RELEASE_1.99.0.md) · [工作流](examples/workflows/87-h11-reviewed/README.md)。

## 1.98.2

### Topaz 解码与多显卡监控修复

- 显式选择软件／CUVID解码，避免部分官方构建默认QSV崩溃；放大／插帧所有读取步骤一致。
- 完整帧格式识别Main10，保留严格CFR、音频和发布审计；不自动转码、改时序或下载。
- Topaz独立监控所选NVIDIA序号，去除误用的DLSS单卡门禁；DLSS和旧720节点接口／工作流不改。
- [1.98.2说明](docs/RELEASE_1.98.2.md)。

## 1.98.1

### 发布准入记录修复

- 补齐已审核FreeVideo INT8三个精确采样调用；旧128项及未知调用拦截保持。
- 新增一个无依赖CPU回归；不改节点、参数或工作流，不重跑视频。
- [1.98.1说明](docs/RELEASE_1.98.1.md)。

## 1.98.0

### H09／Veda R2VA 已审配方（EXP）

- 七项具体人审通过，保存9张短名来源图；旧697接口、默认和顺序保持，追加23节点至720。
- 独立Veda R2VA、prepared FreeVideo INT8四档与Light8+3、Person Remover分离窗口、原声PCM规划、显式参考Join、可选FreeToken提案及导演台候选复用。
- 旧T2VA／FP8／8+2／4+4、分离双采、外置EAV／Relay和旧工作流不替换；默认不采用提案。
- 人物图需四份匹配原生前缀；文本／路由接受不是生成质量、多人声纹或提速证明。Frozen Cache仍条件研究未实现。
- [1.98.0说明](docs/RELEASE_1.98.0.md) · [9张工作流](examples/workflows/86-h09-reviewed/README.md)。

## 1.97.0

### H07 已审配方与独立诊断（EXP）

- 保存七张正确原生工作流：新参考音频时钟、清唱、有限背景plate合成、姿态、同Stage X2、动作拟音、专用PDD7+1。
- 追加可选FreeVideo音频t=1加载器、三个只读诊断和交付sidecar；旧692接口／默认／顺序保持，共697节点。
- 复用已通过样片，不新增GPU或重跑旧CPU矩阵；背景效果限制与未获授权模型／高清接缝余账明确保留。
- [1.97.0说明](docs/RELEASE_1.97.0.md) · [七项工作流](examples/workflows/85-h07-reviewed/README.md) · [拟音用法](docs/H07_FOLEY_USAGE.md)。

## 1.96.0

### VM01 视觉标记空间引导（EXP）

- 新增四个独立标记入口及可视框选编辑器，支持自动矩形、手绘图、真实Picture绑定和外置Prompt Relay；不依赖新增权重。
- 显式整框／clean-VAE与marked-Qwen分流，EAV和Bridge保持外置；旧688接口／默认／注册顺序及旧工作流保留。
- 三条真实画布5秒4+4原生音画获人审接受，保存三张生成模板和独立编辑器。色框残留仍说明，不保证去框或硬空间锁。
- 发布检查不重采或重复旧功能测试。详见[1.96.0说明](docs/RELEASE_1.96.0.md)和[工作流入口](examples/workflows/84-visual-marker/README.md)。

## 1.95.0

### H05 已审工作流与独立节点

- 11项指定案例通过人工审核，保存短名公开图；旧一体／分离图、FreeVideo四档／8+2／4+4和原节点默认保留。
- 新增Qwen独立参考视图、Source Clock／Conform／Control Map、独立LanPaint音频时钟适配、RES历史／完成态与外置EAV／Relay、独立FreeVideo视频解码、连续坐标learned放大、显式外部参考导入。
- 导演台只读失效说明／参考槽／计划时长；配方卡区分未限定alpha；冷H3音频参考crop兼容和Windows自有输出flush修复。
- A1仅扩大可见杯子＋握杯手回贴，blend5；B3为tau1.5／10%–90%，实际gain全1，不声称非零增强。失败实验不作推荐。
- 无新增验收采样或重复旧CPU测试；不是H05全部许可／来源／硬件研究完成。详见[发布说明](docs/RELEASE_1.95.0.md)和[工作流索引](docs/H05_REVIEWED_WORKFLOWS.md)。

## 1.94.0

### FreeVideo 新四档独立入口（EXP）

- 新增8个Quality v2入口：四档加载／采样、Light独立HIGH3、Stage保存／冷载入、外置LoRA／EAV／Prompt Relay。保留旧663完整接口、默认、8+2、真正4+4和六张旧图。
- Light为LOW8→外置放大→HIGH3；Medium／High／Max分别联合单采12／16／20，不强制双采、不混用旧MID。复用旧rowwise主体，按实际任务补采样表，不转换为普通UNET、不升级主Comfy环境。
- Light 8+3与Medium 12两条5秒原生画布完整音画获人审通过；公开4张短名Full／Cold模板。16／20仅CPU结构支持，Cold无额外GPU，EAV本次仅report_only。详见[1.94.0说明](docs/RELEASE_1.94.0.md)。

## 1.93.0

### RADAR r6：参考包与分离交付（EXP）

- 新增六个可组合参考包节点和一个master后处理保存出口，当前663个ID，保留旧656的完整接口、默认与工作流。
- 模型配方卡提供header证据与明确差异确认；导演台新增两条声明式连续性／画外对白规则，不自动保存或排队。
- 普通VAELoader支持固定LightVAE解码图；公开10张原生保存来源的短名图及三张通用master模块，私有素材／缓存不随包。
- 五项指定代表已获人工通过；Cold、模板、EAV report_only、参考producer和Light仅decode的边界明确，不承诺所有素材／身份／速度。详见[1.93.0说明](docs/RELEASE_1.93.0.md)。

## 1.92.0

### Temporal Chunk 窗口对白作用域（EXP）

- 新增24个显式选择的入口：Global／Performance／Speech分离、首窗起原生文本重编码、v5及H16独立前缀合同、整合／分离、外置EAV／Relay、完成态音频门和literal Full／Cold。
- 固定v5原生4+4／12秒／187／34样片已获用户通过；保存4张原生画布公开模板和4张外置效果CPU接线模板。H16仍仅CPU资格，不泛化画质或硬时间隔离。
- 旧632接口、默认和工作流保持，缓存家族不混用，不提交私有交接／模型／媒体。详见[1.92.0说明](docs/RELEASE_1.92.0.md)。

## 1.91.0

### FreeVideo FP8 与真正分段4+4（EXP）

- 新增12个独立引擎节点：加载、在线LoRA、8+2 LOW/HIGH、Stage保存/冷载入、外置EAV/Relay、4+4 LOW/HIGH与MID保存/冷载入。旧620入口及默认不变。
- 三条固定5秒完整音画已获用户通过，保存六张可编辑Full/Cold模板；4+4继续实际未完成音频，8+2保留完成LOW音频，缓存类型不混用。
- 独立Python与官方rowwise FP8模型，不升级主环境、不冒称普通UNET转换；模型/配置/素材/私有交接不随包。详见[1.91.0说明](docs/RELEASE_1.91.0.md)。

## 1.90.0

### 2026-10-04 Kijai 九原件与分离双采（EXP）

- 新增 Kijai Acc-8Step 相对32头独立加载入口，区分FL2VA／Ref2VA、Full／Pruned，保留backbone、AdaLN、bias及绝对0:4／4:8联合音频。
- 保存九个家族18张Full_Save／Cold_HIGH；MODEL、Noise、条件、EAV及Prompt Relay独立外置，旧图不覆盖。
- DMAD、PDMD4、ELM、FlashGen与Ref Difference保持各自已验收配方；Ref Difference非加速、ELM非无限KV。只读Core Bypass身份与显式默认LCM识别，不清空用户补丁或替换旧数学。
- 九份指定完整音画已获真人通过；发布模板仅清理注释／私有元数据及本地LoRA别名，素材、Stage和编辑后质量不随包认证。详见[1.90.0说明](docs/RELEASE_1.90.0.md)。

## 1.89.0

### 2026-10-03 RADAR 集成与独立阶段（EXP）

- 新增导演台手动源证据／事实与意图分离、声明式Skill快照、显式候选采用，以及外片Take登记／采用／续拍；不自动猜台词、采用或触发队列。
- 新增Union2专用控制、A/B交替独唱、外置可见脸MASK、完整检测与显式确认的无脸lazy旁路；旧节点、旧默认和旧工作流保留。
- 新增独立HyperFlow pruned曲线fit／加载／HEAD／TAIL／存取／外置EAV与Prompt Relay入口；不替代完整教师路线或普通加载器，不认证Core dynamic VRAM模式。
- 保存65–70目录39张通用模板，附LMS／Orbit／Wallpaper R32现有加载器对照；指定10项代表用例已获人审通过，不泛化所有素材、硬件或作者完整配方。
- 技术资格与人审分别记录；原失败证据保留，不打包私有模型、媒体、实际检查点或本地交接。详见[1.89.0说明](docs/RELEASE_1.89.0.md)。GitHub与Registry可安装性独立。

## 1.88.1

### 2026-10-02 分离式音频复审修正

- 新增显式 JointClock RF Restart 节点：RF 联合重噪后各音频/视频时钟只初始化一次，避免再次音频 rebase；旧节点、默认数学、原 inpaint 锚点/噪声/遮罩、旧工作流保留。
- B8 Long Relay 新增独立4步音频尾采强度0.35配方；B8/C1/C2指定原生画布候选均已获用户复审通过，不泛化到任意素材或模型。
- 保存六张完整/冷恢复配对修正版，补齐上次未收入GitHub的四张PDD分离图；新增[所有分离图入口](examples/workflows/SEPARATED_WORKFLOWS.md)。恢复图需真实检查点路径/manifest/SHA，QualityGate/confirm不自动接受。
- 仅发布源码和通用模板，不打包私有实跑图、检查点、模型、媒体或本地交接；Registry可安装性独立。详见[1.88.1说明](docs/RELEASE_1.88.1.md)。

## 1.88.0

### 2026-10-02 Veda 与分离式采样（EXP）

- 追加独立阶段、交接、外置EAV／Prompt Relay及显式保存／恢复入口，旧一体节点／工作流和原采样配方保留。未来新增采样入口通过分离图准入检查，不能只增加一体调用而遗漏独立接线。
- Veda支持官方新版tile-score预测器及原生8步配方，Windows使用显式Flex动态编译；不把预测器当UNET，不承诺首次或普遍提速，Relay的Dense委托如实报告。
- 多人新增独立Source Save／Load与四份opt-in图；双人、三人原8步／新进程冷侧0采样完整124帧画音逐值一致，真实画布编辑保存／刷新重开审计通过。旧84份Face图与原审批默认不变。
- 当前完整CPU4416项及导演台429项通过（不叠加重叠范围），发行包按真实Core与线上基线另验；人工画质最后汇总，版本号不代表Registry已可安装。详见[1.88.0说明](docs/RELEASE_1.88.0.md)。不恢复QuantFunc／Nunchaku，不上传模型、媒体或私有交接。

## 1.87.0

### 2026-09-30 语义桥自动参数与显式多桥组合（EXP）

- 新增“自动模型参数”：按权重内容与固定应用契约配置，动漫战斗模型 alpha=1.0，精确识别的武术 v1 为0.12；原版／BUNNY旧默认0.10保留。未知自训权重仍走手动入口，固定契约错误在采样前报告。
- 新增“多桥组合”：最多8个桥按 first→second 有序串行，每桥独立参数；最终只接一次Apply或Relay／内循环插口。不是LoRA加法融合，顺序与内容身份进入缓存，原工作流不迁移。
- 修正训练器MLP残差底座为归一化输入，保留旧六张量数学及输入默认。软件回归、真实权重CPU/CUDA数值和原生配置／组合画布验证不等于新多桥视频质量验收。详见[1.87.0说明](docs/RELEASE_1.87.0.md)和[语义桥接线](docs/SEMANTIC_BRIDGE_EXP.md)。
- 本次不包含暂停中的Veda／分离采样开发、权重、媒体或私有交接。Registry上传、审核Active和实际可安装分别核实，不用新版本号绕过安全审核。


## 1.85.0

### 2026-09-21 导演台交互修正

- 修复启动环境 PATH 缺少 FFmpeg 时 SafeAVSave 在最终保存阶段失败：自动查找整合包与 imageio-ffmpeg 的现有程序，支持 T8_FFMPEG_PATH 指定路径；导演台提交前先检查编码器，失败窗口直接显示节点和原因。
- 紧凑预览完整等比显示图片／视频，不再裁切竖图；桌面设置栏加宽并分双列，页头、项目与工具按钮合并，减少占用剧本空间。

- 修复当前镜头生成误检整片、被其他首尾／录音草稿阻断的问题；当前镜头编译、D3 预检与导出使用相同范围。全部生成提交前检查全片，报错标注具体镜头。新建项目不再预置三个未完成示例镜头。

- 全局 D3 模式下可直接编辑右侧功能开关，共用镜头与新镜头同步；取消全局保留当前选择并改为本镜独立设置，修复旧本镜值覆盖显式全局的问题。
- 模型、多 LoRA 与分辨率移到顶部“模型设置”窗口，不再占据剧本区。
- 输入预览采用紧凑高度，宽屏下与素材卡并排，增加收起／展开预览；原图比例和生成尺寸不变。

Meridian 四节点与运镜／源时间编辑器、Avatar 渐进音频驱动、原生音色／情绪、一采动态预览及诊断功能已保存正式工作流。指定样片人审通过，原有采样和接缝配方不迁移。

### 2026-09-20 GitHub 源码更新

- 曜石导演台入口移入 ComfyUI 官方左侧栏，移除会遮挡画布工具栏的右下角悬浮按钮；节点内入口继续保留。
- 新增曜石导演台正式入口与干净启动工作流：统一图片／视频／音频素材、全片共享参考、首尾帧、Ref2VA、录音驱动、参考音色、新手／高级提示词和逐镜生成；高级面板可编译已验证的 Bridge、Relay、FastH3 V2 与低显存组合。
- 导演台新增全片 D3 默认配置与逐镜继承开关、按顺序生成全部镜头；模型、文本编码器、视频／音频 VAE 可从本机 H3 文件选择，LoRA 支持逐条叠加、独立强度、启用／移除与手动排序。
- 导演台新增 0.4／0.5／0.6／0.8 MP 总像素档位；后端按画幅计算并对齐 H3 要求的 32 像素网格，预检报告回显实际宽高与像素量。
- 新增 H16-3 `DeciiaChunkedPass2Sampler` 与正式 I2VA 4+4 模板；安全默认保留一采音频，`refined_exp` 才启用绝对时间轴、重叠交叉淡化和安静尾段保护。
- 修复新版 Topaz 官方 TensorRT 定义中 `[C]`／`[R]` 占位符解析，并保留旧版兼容；本机 `iris-3` 2×短片实际运行及原声保持已验收。
- 本次为同版本 GitHub 源码更新，不重复发布 Registry 1.85.0；安装 GitHub 最新源码后需完全重启 ComfyUI。

本次模型／文档整理：

- [TAEH3 模型](https://huggingface.co/t8star/Taeh3-Comfy)：时序及独立 2D tiny decoder，分别保留 MIT／Apache-2.0 许可。
- [Meridian 模型](https://huggingface.co/t8star/Meridian-Comfy)：合并 DMD 的原生 ConvRot INT8，附正确 Omega 1B512 原始 PT，目录／许可分别注明。
- 节点说明及模型参数提示新增下载入口；旧输入、默认值、采样逻辑和最终音频不变。
- [模型位置与源码准备](docs/MODEL_DOWNLOADS_1.85.md)，避免把权重文件夹误当完整程序或clone到非空目录。
- 中英文首页只保留安装、入口、模型与注意事项；历史内容独立保存，新增首页检查及 CI 防止再次堆积。

[完整 1.85.0 发布说明](docs/RELEASE_1.85.0.md)

## 历史版本

|版本|说明|
|---|---|
|1.84.0|[Semantic Bridge 与 H16 已完成部分](docs/RELEASE_1.84.0.md)|
|1.83.0|[FastH3 V2 与帧数合同](docs/RELEASE_1.83.0.md)|
|1.82.0|[版本说明](docs/RELEASE_1.82.0.md)|
|1.81.0|[版本说明](docs/RELEASE_1.81.0.md)|
|1.80.0|[版本说明](docs/RELEASE_1.80.0.md)|
|1.79.6|[版本说明](docs/RELEASE_1.79.6.md)|
|1.79.5|[版本说明](docs/RELEASE_1.79.5.md)|
|1.79.4|[版本说明](docs/RELEASE_1.79.4.md)|
|1.79.3|[版本说明](docs/RELEASE_1.79.3.md)|
|1.79.1|[版本说明](docs/RELEASE_1.79.1.md)|
|1.79.0|[版本说明](docs/RELEASE_1.79.0.md)|
|1.78.0|[版本说明](docs/RELEASE_1.78.0.md)|
|1.77.0|[版本说明](docs/RELEASE_1.77.0.md)|

旧首页逐条记录：[中文归档](docs/CHANGELOG_ARCHIVE_ZH.md) · [English archive](docs/CHANGELOG_ARCHIVE_EN.md)。
归档中的旧“未发布／待验收”状态仅供溯源，不覆盖当前版本说明。

详细功能、参数和安装合同：[中文](docs/README_DETAILS_ZH.md) · [English](docs/README_DETAILS_EN.md)。
