import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const listeners = new Map();
const elements = [];
const api = { addEventListener(name, callback) {
    listeners.set(name, [...(listeners.get(name) || []), callback]);
} };
const app = { registerExtension(extension) { extension.setup(); } };
function element(name) {
    return {
        name, attributes: {}, style: {}, children: [], hidden: false, textContent: "",
        setAttribute(k, v) { this.attributes[k] = v; },
        append(...children) { this.children.push(...children); },
        set innerHTML(_) { throw new Error("Untrusted events must only use textContent"); },
    };
}
const document = { body: { append(item) { elements.push(item); } }, createElement: element };
const scope = vm.createContext({ document });
const module = new vm.SourceTextModule(
    fs.readFileSync(new URL("../web/av_failure.js", import.meta.url), "utf8"), { context: scope },
);
await module.link((specifier) => {
    const key = specifier.endsWith("/api.js") ? "api" : "app";
    return new vm.SyntheticModule([key], function () {
        this.setExport(key, key === "api" ? api : app);
    }, { context: scope });
});
await module.evaluate();
assert.ok([...listeners.values()].every(values => values.length === 1));
const emit = (type, detail) => { for (const cb of (listeners.get(type) || [])) cb({ detail }); };
const fault = {
    schema: "t8.h3.av_failure.v1", prompt_id: "owned-1", node_id: "31",
    stage: "mux_av", code: "disk_full", status: "failed", automatic_retry: false,
};
emit("execution_start", { prompt_id: "owned-1" });
emit("t8.h3.av_failure", { ...fault, prompt_id: "other-job" });
emit("t8.h3.av_failure", { ...fault, stage: "toString" });
emit("t8.h3.av_failure", { ...fault, code: "unknown" });
assert.equal(elements.length, 0);
emit("t8.h3.av_failure", { ...fault, original_message: "<img src=x>" });
assert.equal(elements.length, 1);
const [panel] = elements, [close, text] = panel.children;
assert.equal(panel.hidden, false);
assert.equal(text.attributes.role, "alert");
assert.ok(text.textContent.includes("合并音画轨") && text.textContent.includes("磁盘空间"));
assert.ok(!text.textContent.includes("<img"));
emit("t8.h3.av_failure", { ...fault, stage: "verify_av" });
assert.ok(!text.textContent.includes("回读成片"));
close.onclick();
assert.equal(panel.hidden, true);
emit("execution_start", { prompt_id: "owned-2" });
emit("t8.h3.av_failure", { ...fault, prompt_id: "owned-2", code: "vae_nonfinite_output", stage: "video_vae_output" });
assert.ok(text.textContent.includes("NaN") && text.textContent.includes("检查视频 VAE 输出"));
console.log("D22 UI: scoped first error, no foreign/malformed messages, escaped text, closes cleanly.");
