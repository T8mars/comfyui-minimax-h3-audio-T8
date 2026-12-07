import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const stages = {
    preflight: "解码预检", latent_input: "检查音画 latent", video_vae: "视频 VAE 解码",
    video_vae_output: "检查视频 VAE 输出", audio_vae: "音频 VAE 解码",
    audio_vae_output: "检查音频 VAE 输出", output_path: "确定输出位置",
    delivery_input: "检查封装输入", temporary_workspace: "创建临时工作目录",
    encode_video: "编码视频", verify_video: "回读视频轨", write_audio: "写入临时音轨",
    mux_av: "合并音画轨", verify_av: "回读成片", publish_av: "发布已核验成片", cleanup: "清理临时文件",
};
const causes = {
    invalid_latent: "输入 latent 不合法", vae_nonfinite_output: "VAE 输出含 NaN 或无穷值",
    invalid_vae_output: "VAE 输出形状或元数据不合法", cuda_oom: "真正的 CUDA 显存不足",
    accelerator_oom: "加速设备报告内存不足", disk_full: "磁盘空间或配额不足",
    ffmpeg_missing: "找不到可执行的 FFmpeg", component_missing: "运行组件缺失",
    model_file_missing: "VAE 模型文件缺失", file_missing: "阶段需要的文件缺失",
    permission_denied: "访问被拒绝", output_exists: "目标已存在，未覆盖",
    mux_failed: "音画合轨失败", encode_failed: "编码失败", verification_failed: "回读未通过",
    audio_write_failed: "临时音轨写入失败", publish_failed: "成片发布失败",
    preflight_blocked: "未通过解码预检", vae_decode_failed: "VAE 执行失败",
    invalid_decode_options: "解码参数不合法", invalid_output_path: "输出路径不合法",
    invalid_media_input: "媒体输入不合法", workspace_failed: "临时工作目录不可用",
};

let panel, summary, currentPrompt, rendered, installed = false;

function ensurePanel() {
    if (panel) return;
    panel = document.createElement("aside");
    panel.setAttribute("aria-label", "H3 音视频运行故障定位");
    panel.style.cssText = "position:fixed;right:18px;bottom:18px;z-index:1200;max-width:min(92vw,440px);padding:12px 16px;border:1px solid #d99088;border-radius:10px;background:#281c25;color:#fff3ef;font:14px/1.6 system-ui;box-shadow:0 4px 20px #0008";
    panel.hidden = true;
    const close = document.createElement("button");
    close.textContent = "关闭";
    close.style.cssText = "float:right;margin-left:12px;font:inherit";
    close.onclick = () => { panel.hidden = true; };
    summary = document.createElement("div");
    summary.style.whiteSpace = "pre-wrap";
    summary.setAttribute("role", "alert");
    panel.append(close, summary);
    document.body.append(panel);
}

function install() {
    if (installed) return;
    installed = true;
    api.addEventListener("execution_start", ({ detail }) => {
        currentPrompt = typeof detail?.prompt_id === "string" ? detail.prompt_id : undefined;
        rendered = undefined;
        if (panel) panel.hidden = true;
    });
    api.addEventListener("t8.h3.av_failure", ({ detail: d }) => {
        if (!d || d.schema !== "t8.h3.av_failure.v1" || d.status !== "failed" || d.automatic_retry !== false
            || typeof d.node_id !== "string" || d.node_id.length < 1 || d.node_id.length > 128
            || typeof d.prompt_id !== "string" || d.prompt_id.length < 1 || d.prompt_id.length > 128
            || !Object.hasOwn(stages, d.stage) || !Object.hasOwn(causes, d.code)
            || (currentPrompt && d.prompt_id !== currentPrompt) || rendered === d.prompt_id) return;
        if (!document.body) return;
        ensurePanel();
        summary.textContent = "H3 音视频处理失败 · 节点 " + d.node_id + "\n"
            + "首个失败阶段：" + stages[d.stage] + "\n原因：" + causes[d.code]
            + "\n原始错误仍在 ComfyUI 报错框；文件和系统错误码见服务端 T8 AV failure 日志。";
        rendered = d.prompt_id;
        panel.hidden = false;
    });
}

install();
app.registerExtension({ name: "minimax-h3-audio-t8.av-failure", setup: install });
