import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const phases = {
    checking: "检查本地引擎", starting: "准备引擎", reclaim: "按需释放显存", warm: "复用常驻服务",
    submitting: "正在提交 · 取消需先确认任务 ID", queued: "等待服务", running: "正在生成",
    receiving: "取回成片", verifying: "校验画面与声音", cleanup: "清理本次任务",
    done: "生成完成", failed: "本次未完成",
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
    if (d.phase === "done") {
        if ([d.width,d.height,d.frames].every(n=>valid(n) && n > 0))
            lines.push("实测  " + d.width + "×" + d.height + " · " + d.frames + " 帧");
        if (d.timing_warning === true) {
            lines.push("请核对音画时间，详见 report_json");
            ui.status.style.color = "#ffd493";
        }
    }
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
// Annotate the existing graph; never insert, reorder, or serialize a widget.
const twoPass = "MiniMaxH3TelaTwoPassT8";
const optionsNode = "MiniMaxH3TelaOptionsT8";
const renderNode = "MiniMaxH3TelaVideoT8";
const resourcesNode = "MiniMaxH3TelaResourcesT8";
const typeOf = node => node?.comfyClass || node?.type;
const installedNodes = new WeakSet();
const dimmed = new WeakMap();

function socket(node, name) {
    const index = node?.inputs?.findIndex(input=>input.name===name) ?? -1;
    if (index < 0) return null;
    if (node.isInputConnected) return node.isInputConnected(index) ? index : null;
    return node.inputs[index].link != null ? index : null;
}
function field(node, name) {
    if (socket(node,name) !== null) return undefined; // Don't guess a linked widget's value.
    return node?.widgets?.find(w=>w.name===name)?.value;
}
function upstream(node) {
    const visited = new Set();
    while (node && !visited.has(node)) {
        visited.add(node);
        const input = socket(node,"options");
        if (input === null) return null;
        node = node.getInputNode?.(input);
        if (typeOf(node) !== resourcesNode) return node;
    }
    return null;
}
function downstream(node) {
    const visited = new Set();
    while (node && !visited.has(node)) {
        visited.add(node);
        const next = node.getOutputNodes?.(0);
        if (next?.length !== 1) return null;
        node = next[0];
        if (typeOf(node) !== resourcesNode) return typeOf(node) === renderNode ? node : null;
    }
    return null;
}

function dimInactive(node) {
    const mode = field(node, "mode");
    for (const w of node.widgets || []) {
        const skip = (mode === "split" && ["denoise","refine_steps"].includes(w.name)) ||
                     (mode === "refine" && ["split","split_sigma"].includes(w.name));
        if (skip && !dimmed.has(w) && !w.disabled) {
            dimmed.set(w, {disabled:w.disabled,tooltip:w.tooltip});
            w.disabled = true;
            w.tooltip = "当前模式不使用此值。切换模式会恢复原设置。";
        } else if (!skip && dimmed.has(w)) {
            Object.assign(w, dimmed.get(w)); dimmed.delete(w);
        }
    }
}

function recipeLabel(node) {
    const isVideo = typeOf(node) === renderNode;
    const dual = isVideo ? upstream(node) : node;
    if (typeOf(dual) !== twoPass) return "";
    const video = isVideo ? node : downstream(dual);
    if (field(video,"backend") === "native") return "原生直通 · 不执行 Tela";
    const mode = field(dual,"mode");
    if (!["split","refine"].includes(mode)) return "双采方式由上游提供";
    const options = upstream(dual);
    const knots = typeOf(options) === optionsNode ? field(options,"knots") : null;
    const steps = field(video,"steps");
    const stepSource = !video || steps === undefined || (options && knots === undefined) ? "上游" : null;
    const count = typeof knots==="string" && knots.trim() ? knots.split(",").length-1 : 0;
    if (steps && count) return "steps 和 knots 同时指定 · 请核对";
    const sampler = field(dual,"stage2_sampler");
    const method = sampler === "inherit" ? field(options,"sampler") : sampler;
    const stage = method && method!=="inherit" ? String(method).toUpperCase() : "沿用采样器";
    const size = (n,x,y) => field(n,x) && field(n,y) ? field(n,x)+"×"+field(n,y) : "动态尺寸";
    const dest = size(dual,"target_width","target_height");
    const dims = video ? size(video,"width","height")+" → "+dest : dest;
    const refine = field(dual,"refine_steps");
    const segments = mode==="split" ? field(dual,"split") || "上游分段" :
        (stepSource || steps || count || "自动") + " + " + (refine === undefined ? "上游" : refine || "引擎决定");
    const note = mode==="split" ? "分段" : "细化 "+(field(dual,"denoise") ?? "动态");
    return "配方 " + [segments, dims, stage, note].join(" · ");
}
function attachRecipe(node) {
    if (![twoPass,renderNode].includes(typeOf(node)) || installedNodes.has(node)) return;
    installedNodes.add(node);
    if (typeOf(node) === twoPass) {
        const sync = () => { dimInactive(node); node.setDirtyCanvas?.(true,false); };
        for (const event of ["onConfigure","onWidgetChanged","onConnectionsChange"]) {
            const original = node[event];
            node[event] = function(...args) {
                const result = original?.apply(this,args);
                sync();
                return result;
            };
        }
        const mode = node.widgets?.find(w=>w.name==="mode");
        if (mode) {
            const original = mode.callback;
            mode.callback = function(...args) {
                const result = original?.apply(this,args);
                sync();
                return result;
            };
        }
        dimInactive(node);
    }
    if (typeof window.LGraphBadge !== "function" || !Array.isArray(node.badges)) return;
    const badge = new window.LGraphBadge({text:"",fgColor:"#cff8ea",bgColor:"#163a34",fontSize:12});
    node.badges.push(()=>{
        // Nodes can be disconnected or only partially configured during graph loading.
        try { badge.text = recipeLabel(node); } catch { badge.text = ""; }
        return badge;
    });
}
app.registerExtension({ name: "minimax-h3-audio-t8.tela-resources", setup: install, nodeCreated: attachRecipe });
