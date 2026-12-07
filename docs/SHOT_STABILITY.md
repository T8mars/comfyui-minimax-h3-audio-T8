# 分镜稳定与原音交付

这是一条可选的 RGB 后处理流程，不是新的去闪算法。它不介入采样，不修改现有工作流，也不能恢复已经丢失的纹理。节点在指定区间内调用 [ComfyUI 原生 Video Deflicker](https://github.com/Comfy-Org/ComfyUI/commit/ba546e921c43af6431b391a29f6823891d44a339) 或 [现有 T8 局部颜色稳定](MASKED_COLOR_STABILIZE.md)，再逐帧校验导出。

1. **Load Video → H3 ReFrame · Exact Source**：接好解出的 `images`、`fps`、`original_audio`。用定稿的 24 fps SDR 源。在导入前把裁剪和变速实际做进素材。同期干净引导流可另走同样的拆分节点，接 `guide_frames`。
2. **分镜稳定与原音交付**：`plan_json` 的分镜是从零开始、左闭右开的 `[start,end)`。显式分镜从 0 开始，按顺序覆盖直到末帧之后，不允许有缺口、重叠或自动截尾。把有意的闪白、闪黑或已确认的短区间加入 `protect`；其中的帧原样直通，两边也分别处理，没有跨界的光流平滑。

   示例：96 帧，48 处硬切，有意闪白在第 31–32 帧。

   ```json
   {
     "shots": [
       {"start": 0, "end": 48, "mode": "core_deflicker"},
       {"start": 48, "end": 96, "mode": "paired_color"}
     ],
     "protect": [[31, 33]]
   }
   ```

   | 路线 | 使用条件 |
   | --- | --- |
   | `bypass` | 不处理；空分镜表也是整段直通。 |
   | `core_deflicker` | 接 Core **Load Optical Flow Model** 的 `OPTICAL_FLOW`。默认从当前画面估光流，可显式改用同步的 `guide_frames`。 |
   | `paired_color` | 同步的 `guide_frames` 提供正确的场景光变，现有颜色节点跟着它的变化，不把全片亮度拉平。 |
   | `first_frame` | 每个连续区间用首个有效参考帧做固定参照；可不接引导，此时输入首帧的偏色会被沿用。会压掉真实光变，只用在本应稳定的区间。 |
   | `core_then_paired` | 先原生去闪，再局部配色；不建议叠加作默认，尤其要检查快速手部和高光。 |

   `color_mask` 只控制颜色路线，不限制 Core 去闪。可接一张全段遮罩或与源同长的逐帧遮罩。全黑区间的颜色直通。只有启用 Core 路线才需要对应原生节点和光流权重。
3. 输出目录 `T8_ShotStability` 内含无损 **FFV1 / PCM 母版**、H.264/AAC 审片代理和处理回执。原音只从 `original_audio` 直接写入，未连接时无音轨。母版颜色修正不代表采样效果或画质通过。
