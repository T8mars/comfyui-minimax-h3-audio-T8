import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const phases = {
    checking: "检查本地引擎", starting: "准备引擎", reclaim: "按需释放显存", warm: "复用常驻服务",
    queued: "等待服务", running: "正在生成", done: "生成完成", failed: "本次未完成",
};
const engines = { tela_local: "本地直跑", tela_service: "常驻服务" };
const releases = {
    released: "已卸载", already_idle: "已空闲", scheduled: "已安排空闲卸载",
    skipped_unconfirmed: "未确认卸载", skipped_busy_or_changed: "已跳过卸载",
    unconfirmed: "未确认卸载", superseded: "新任务已接管",
    skipped_changed_service: "服务已切换，未卸载",
};
let ui, active, promptId, timer, installed = false;
const dismissed = new Set();
let lastSequence = -1;
const valid = n => Number.isSafeInteger(n) && n >= 0;
const gib = n => (n / 1024).toFixed(1);
function hide() {
    clearTimeout(timer);
    if (ui) ui.root.hidden = true;
}
function createPanel() {
    const root = document.createElement("aside");
    root.setAttribute("aria-label", "Tela 资源与速度");
    root.style.cssText = "position:fixed;z-index:1001;bottom:64px;right:14px;pointer-events:none;width:min(254px,calc(100vw - 36px));box-sizing:border-box;background:#181d25f5;color:#edf2fa;border:1px solid #445063;border-radius:12px;box-shadow:0 6px 22px #0005;padding:12px 15px;font:13px/1.65 system-ui;font-variant-numeric:tabular-nums";
    const close = document.createElement("button");
    close.type = "button";
    close.textContent = "×";
    close.setAttribute("aria-label", "本次隐藏资源状态");
    close.style.cssText = "float:right;pointer-events:auto;cursor:pointer;color:inherit;background:none;border:0;padding:0 3px;font:18px/1.2 system-ui";
    close.onclick = () => { dismissed.add(active); hide(); };
    const title = document.createElement("strong");
    title.style.cssText = "display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis";
    const status = document.createElement("div");
    status.style.color = "#8ce3c1";
    const info = document.createElement("div");
    info.style.cssText = "color:#c4cfdf;white-space:pre-line";
    const meter = document.createElement("progress");
    meter.style.cssText = "width:100%;height:6px;accent-color:#7cd4b1";
    meter.setAttribute("aria-label", "整卡显存占用");
    root.append(close, title, status, info, meter);
    document.body.append(root);
    return { root, title, status, info, meter };
}

function place() {
    if (!ui || ui.root.hidden) return;
    // Keep the graph navigator usable. No dependency on a specific frontend version.
    const map = document.querySelector(".litegraph-minimap, [data-testid='minimap-container']")?.getBoundingClientRect();
    // The overlay is click-through: keep the close control on screen even
    // in a short split view rather than adding a wheel-trapping scrollbar.
    ui.root.style.maxHeight = Math.max(48, window.innerHeight - 24) + "px";
    ui.root.style.overflow = "hidden";
    const room = Math.max(12, window.innerHeight - ui.root.offsetHeight - 92);
    const above = map?.height && map.right > window.innerWidth - 276 ? window.innerHeight - map.top + 12 : 64;
    ui.root.style.bottom = Math.min(room, Math.max(64, above)) + "px";
}

function update({detail: d}) {
    if (!d || !Object.hasOwn(phases, d.phase) || !Object.hasOwn(engines, d.backend)
        || !Number.isFinite(d.elapsed_s) || d.elapsed_s < 0
        || ![d.node_id, d.prompt_id].every(s => typeof s === "string" && s.length > 0 && s.length <= 128)) return;
    if (promptId && promptId !== d.prompt_id) return;
    const key = JSON.stringify([d.prompt_id, d.node_id]);
    if (dismissed.has(key)) return;
    // Ignore out-of-order notifications. A fresh invocation of a mapped
    // node has its own sequence; legacy servers may omit it entirely.
    if (valid(d.sequence)) {
        if (d.sequence <= lastSequence) return;
        lastSequence = d.sequence;
    }
    active = key;
    ui ??= createPanel();
    clearTimeout(timer);
    const end = d.phase === "done" || d.phase === "failed";
    ui.title.textContent = "Tela  ·  " + engines[d.backend] + "  #" + d.node_id;
    ui.title.title = ui.title.textContent;
    ui.status.textContent = phases[d.phase] + "  ·  " + d.elapsed_s.toFixed(1) + " 秒";
    ui.status.style.color = d.phase === "failed" ? "#ffbca0" : "#8ce3c1";
    const lines = [];
    const free = d.vram_free_mb, total = d.vram_total_mb;
    ui.meter.hidden = !(valid(free) && valid(total) && total > 0 && free <= total);
    if (!ui.meter.hidden) {
        ui.meter.max = total;
        ui.meter.value = total - free;
        lines.push("整卡显存  " + gib(total-free) + " / " + gib(total) + " GiB");
    } else {
        lines.push("显存暂不可读");
    }
    if (valid(d.ram_available_mb)) lines.push("系统可用内存  " + gib(d.ram_available_mb) + " GiB");
    if (valid(d.effective_vram_mb)) lines.push("直跑显存预算  " + d.effective_vram_mb + " MiB");
    if (d.server_budget === true) lines.push("服务预算以启动参数为准");
    if (Object.hasOwn(releases, d.release)) lines.push(releases[d.release]);
    ui.info.textContent = lines.join("\n");
    ui.root.hidden = false;
    place();
    timer = setTimeout(hide, end ? 6000 : 30000);
}

function install() {
    if (installed) return;
    installed = true;
    api.addEventListener("t8.tela.resources", update);
    const reset = id => {
        active = undefined;
        promptId = typeof id === "string" ? id : undefined;
        lastSequence = -1;
        dismissed.clear();
        hide();
    };
    api.addEventListener("execution_start", e => reset(e.detail?.prompt_id));
    api.addEventListener("reconnecting", () => reset());
    window.addEventListener("resize", place);
}
app.registerExtension({ name: "minimax-h3-audio-t8.tela-resources", setup: install });
