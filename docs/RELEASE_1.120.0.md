# v1.120.0 · Tela 多参考、模型选择与双采倍率

## 选工作流

- [06 · 双图直连](../examples/workflows/112-everworld-omni/06_Tela_Direct_6plus2.json)：EverWorld Omni 1.0 Turbo，直接连接两张图，不叠加 LoRA。
- [07 · 双图直连与 LoRA](../examples/workflows/112-everworld-omni/07_Tela_Direct_LoRA_6plus2.json)：同配方，加一份可替换的普通 H3 LoRA。示例为 five_view、0.8、fold。并非所有 LoRA 都有相同效果。
- [GitHub Release](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/releases/tag/v1.120.0) 附画布和对应 API JSON。带 _API 后缀的是程序提交格式，不要当作画布导入。

## 接线与模型

1. 更新原 T8 节点包后重启 ComfyUI 并刷新页面。先按 [Tela 使用说明](TELA.md) 配置本地引擎，示例按 tela_local 运行，无需另开常驻服务。节点包不含权重或引擎。
2. 选择两张自己的图片并修改提示词；也可用示例目录 input 下两张图。首图接 reference_image，第二张接追加参考图 1，接线后自动出现下一口。视频、音频也能直连；原来的 refs 仍可追加素材。native_video 只用于原生成片直通。
3. 从底模、潜放模型、LoRA 下拉列表选择实际文件。本地使用 ComfyUI 注册目录及额外路径，保留 [manual] 兼容老工作流。这里传递权重文件，不是接收打过补丁的 MODEL。云端仍需平台支持 Tela 并挂载对应权重。HTTP 服务不会自动上传本地模型。

## 6+2 与尺寸

一采 steps=0 表示不覆盖采样表。示例提供七个 σ 值，实际有六段，shift 留空。3D 潜放后 refine 再细化两步。不填 knots 且 steps 为 0 时沿用引擎设置。

scale 模式按输入宽高乘倍率，分别取最近的 32 倍数，正好居中时向上。896×512 × 1.3 → 1152×672，比例有轻微变化。要保持这个示例的 7:4，可用 1.25× → 1120×640。旧图默认仍使用 fixed 固定宽高。画布标记为请求参数，不是实测计时或内核调用次数。

本机 Tela 0.6.3 使用双图和普通 H3 LoRA 生成 1152×672、73 帧的带声视频。旧图和新图都做了浏览器导入和导出对照。混合音视频参考已检查输入与编码，未验证所有云端环境和权重组合。
