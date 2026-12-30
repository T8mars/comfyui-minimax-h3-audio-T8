# Tela 原声驱动数字人 · EverWorld Omni 1.0 Turbo

[画布工作流](../examples/workflows/112-everworld-omni/08_Tela_Drive_Audio_6plus2.json) · [Tela 配置](TELA.md) · [全部 EverWorld 示例](../examples/workflows/112-everworld-omni/README.md)

## 用一张照片和一条录音生成口播

1. 将画布 JSON 拖进 ComfyUI。把 `portrait.png` 换成嘴部无遮挡的单人正脸照，把 `speech.wav` 换成一条人声清楚的录音。文件名只是占位符，不用给自己的文件改名。
2. 照片接主节点的「参考图」，录音接「参考音频 1」，不要接「视频配音轨」或 `native_video`。提示词用 `<Picture 1>` 指定人物、`<Audio 1>` 指定表演，不必重写台词。
3. 确认 `backend=tela_local`、`audio=forced`，核对本机底模、3D 潜放模型及输出帧数。节点包不含引擎、权重或示例素材。执行主机须已配置可用的 Tela。
4. 运行后查看 `output/video/EverWorld`。换录音时应调整 `frames` 覆盖录音。示例 124 帧、24 fps，约 5.17 秒，不会根据音频长度自动改帧数。

| audio | 何时使用 |
|---|---|
| `forced` | 保留输入录音并用它驱动画面。可接一条独立音频，或只用一个自带音轨的参考视频。 |
| `generate` | 让模型生成新声音，不保证复述参考录音。仍是默认选项。 |
| `none` | 不输出音轨。 |

本次增加工作流和画布提示，不改变旧工作流的参数或采样逻辑。上游七个 knots 决定一采六步，主节点 `steps=0` 并非不采样。3D 潜放 1.3 倍，宽高分别对齐 32：896×512 → 1152×672，LCM 再细化两步。

## 口型边界

本机 Tela 0.6.3、RTX 4060 Ti 16 GB 实测。4.992 秒录音在输出中时长不变，画面多出约 0.175 秒。相同照片、提示词和种子下，将录音提前 18 帧，测得嘴部开合曲线约提前 17 帧。原始样例两处明显张嘴分别比检测到的人声早约 0.41 秒和 0.35 秒。加入时间提示只改善了第二处。嘴部开合也包括预备动作和微笑，不能代表逐字口型准确率。请检查开口、停顿和句末，不建议统一移动音轨。

## Original-audio portrait example

Load the canvas JSON, select a portrait and a clean recording, then connect them to the first image and standalone audio inputs. Use `audio=forced` to keep the recording rather than synthesize new speech. Set the frame count to cover the recording. This example uses local Tela, 124 frames at 24 fps, a six-step Turbo schedule and two refinement steps. The source audio guides motion but does not guarantee phoneme-level alignment. The engine, weights and media are not bundled.
