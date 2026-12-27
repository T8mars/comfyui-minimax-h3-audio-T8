import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const BASE = "/minimax_h3_t8/director";
let overlay;
function openDirector(node) {
    if (overlay?.open) { overlay.restore(); return; }
    const dialog = document.createElement("dialog");
    dialog.style.cssText = "position:fixed;inset:1vh 1vw;width:98vw;height:98vh;max-width:none;max-height:none;padding:0;border:1px solid #62523c;border-radius:14px;background:#101314;color:#fff;z-index:10000";
    const bar = document.createElement("div");
    bar.style.cssText = "height:42px;display:flex;align-items:center;justify-content:space-between;padding:0 16px;font-size:14px";
    const label = document.createElement("span"); label.textContent = "曜石导演台 · 正在连接…";
    const full = dialog.style.cssText;
    bar.style.gap = "8px";
    label.style.cssText = "min-width:0;flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis";
    function action(title) {
        const button = document.createElement("button");
        button.type = "button"; button.textContent = title;
        button.style.cssText = "flex:none;cursor:pointer;min-height:30px";
        return button;
    }
    const close = action("返回画布");
    const fold = action("收起并继续"); fold.hidden = true;
    const pause = action("本镜后暂停"); pause.hidden = true;
    bar.append(label, pause, fold, close);
    const frame = document.createElement("iframe");
    frame.title = "曜石导演台"; frame.src = api.apiURL(BASE + "/ui");
    frame.style.cssText = "width:100%;height:calc(100% - 42px);border:0;display:block";
    let ready = false, connected = null, activity = {}, disposed = false, timer;
    let compact = false;
    function showState() {
        if (!ready) return;
        fold.hidden = !compact && !activity.batch;
        fold.textContent = compact ? "展开导演台" : "收起并继续";
        close.hidden = compact;
        pause.hidden = !compact || !activity.batch;
        pause.disabled = !!activity.pausing;
        pause.textContent = activity.pausing ? "将暂停" : "本镜后暂停";
        close.title = activity.batch ? "返回画布；本镜继续，不再提交下一镜" : "返回画布";
        if (compact) {
            label.textContent = activity.batch ? activity.progress || "批次进行中" : "批次已停止，请查看结果";
            label.title = label.textContent;
            return;
        }
        const connection = connected === true ? "已连接当前 Core" : connected === false ? "服务未就绪，请检查 Core" : "正在核对服务";
        label.textContent = "曜石导演台 · " + connection + (activity.batch ? " · 返回或 Esc 后不再提交下一镜" : "");
        label.title = label.textContent;
    }
    // Only this explicit action keeps the existing frame and batch alive.
    // A non-modal progress bar stays reachable without taking over the canvas.
    function setCompact(value) {
        if (disposed || compact === value) return;
        compact = value;
        dialog.close();
        frame.style.display = compact ? "none" : "block";
        dialog.style.cssText = compact
            ? full + ";inset:auto 8px 12px auto;margin:0;width:min(480px,calc(100vw - 20px));height:42px;box-shadow:0 4px 18px #0009"
            : full;
        showState();
        if (compact) dialog.show(); else dialog.showModal();
        (compact ? fold : close).focus();
    }
    dialog.restore = () => { if (compact) setCompact(false); else close.focus(); };
    fold.onclick = () => setCompact(!compact);
    pause.onclick = () => frame.contentWindow?.dispatchEvent(new Event("t8-director:pause"));
    function cleanup() {
        if (disposed) return;
        disposed = true;
        clearTimeout(timer);
        window.removeEventListener("message", receive);
        // Closing a dialog alone hides but does not destroy a running iframe.
        try { frame.contentWindow?.dispatchEvent(new Event("t8-director:leaving")); } catch { /* Unavailable frame. */ }
        dialog.remove();
        if (overlay === dialog) overlay = null;
    }
    function leave() {
        // A last keystroke may still be waiting for the coalesced storage write.
        let unsafe = activity.unsafe;
        try {
            unsafe ||= frame.contentWindow?.dispatchEvent(new Event("t8-director:check-leave", {cancelable:true})) === false;
        } catch { /* No script access to a failed frame. */ }
        if (unsafe && !window.confirm("当前有未保护的编辑，离开可能丢失。确定返回画布？")) return;
        dialog.close();
        cleanup();
    }
    close.onclick = leave;
    dialog.addEventListener("cancel", event => { event.preventDefault(); leave(); });
    // close events are queued; the same dialog may already be open again
    // after switching between modal and compact display.
    dialog.addEventListener("close", () => { if (!dialog.open) cleanup(); });
    function failed() { if (!ready) label.textContent = "曜石导演台 · 页面加载失败，返回画布后可重试"; }
    frame.addEventListener("error", failed);
    frame.addEventListener("load", () => {
        try { if (!frame.contentDocument?.getElementById("t8-obsidian-lab")) failed(); }
        catch { failed(); }
    });
    const receive = (event) => {
        if (event.origin !== location.origin || event.source !== frame.contentWindow || disposed) return;
        if (event.data?.type === "t8-director:activity") { activity = event.data; showState(); return; }
        if (event.data?.type === "t8-director:core") { connected = event.data.connected === true; showState(); return; }
        const project = node?.widgets?.find(w => w.name === "project_json");
        if (event.data?.type === "t8-director:ready") {
            clearTimeout(timer); ready = true; showState();
            if (project?.value) {
                try { frame.contentWindow.postMessage({ type: "t8-director:init", project: JSON.parse(project.value) }, location.origin); }
                catch { label.textContent = "节点项目JSON无效，原内容保留，请用项目备份恢复"; }
            }
            return;
        }
        if (!node || event.data?.type !== "t8-director:saved") return;
        const shot = node.widgets?.find(w => w.name === "shot_id");
        if (project) project.value = JSON.stringify(event.data.project);
        if (shot) shot.value = event.data.project.current;
        app.graph?.setDirtyCanvas(true, true);
    };
    window.addEventListener("message", receive);
    timer = setTimeout(failed, 20000);
    dialog.append(bar, frame); document.body.append(dialog); dialog.showModal(); overlay = dialog;
}

function renderDirectorSidebar(el) {
    el.replaceChildren();
    el.dataset.t8DirectorSidebar = "true";
    el.style.cssText = "height:100%;overflow:auto;box-sizing:border-box;padding:16px;color:inherit;font-family:inherit";

    const card = document.createElement("section");
    card.style.cssText = "display:grid;gap:14px;padding:16px;border:1px solid color-mix(in srgb,currentColor 18%,transparent);border-radius:12px;background:color-mix(in srgb,currentColor 5%,transparent)";

    const heading = document.createElement("div");
    const title = document.createElement("h2");
    title.textContent = "曜石导演台";
    title.style.cssText = "margin:0 0 6px;font-size:16px;line-height:1.3";
    const summary = document.createElement("p");
    summary.textContent = "统一管理素材、镜头、画幅、声音与生成路线。";
    summary.style.cssText = "margin:0;opacity:.72;font-size:12px;line-height:1.6";
    heading.append(title, summary);

    const open = document.createElement("button");
    open.type = "button";
    open.dataset.action = "open-t8-director";
    open.textContent = "打开导演台";
    open.title = "在宽屏工作区打开曜石导演台";
    open.style.cssText = "width:100%;padding:10px 12px;border:1px solid #7d6848;border-radius:9px;background:#2a241c;color:#f0cf98;font:600 13px/1.2 inherit;cursor:pointer";
    open.addEventListener("click", () => openDirector());

    const hint = document.createElement("p");
    hint.textContent = "需要把项目同步到工作流时，请使用“曜石导演台 / Obsidian Director”节点上的打开按钮。";
    hint.style.cssText = "margin:0;opacity:.58;font-size:11px;line-height:1.55";
    card.append(heading, open, hint);
    el.append(card);
}

app.registerExtension({
    name: "T8.ObsidianDirector.D1",
    nodeCreated(node) {
        if (node.comfyClass !== "MiniMaxH3DirectorProjectT8") return;
        node.addWidget("button", "打开曜石导演台", null, () => openDirector(node), { serialize: false });
    },
    setup() {
        const manager = app.extensionManager;
        if (!manager?.registerSidebarTab) {
            console.warn("[T8 Director] 当前 ComfyUI 不支持独立侧栏；请从导演台节点按钮进入。");
            return;
        }
        manager.registerSidebarTab({
            id: "t8-obsidian-director",
            icon: "pi pi-video",
            title: "导演台",
            tooltip: "T8 曜石导演台",
            type: "custom",
            render: renderDirectorSidebar,
        });
    }
});
