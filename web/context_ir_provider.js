import { app } from "../../scripts/app.js";

const PROVIDER = "MiniMaxH3ContextIRProviderT8Advanced";
const OLD_MODELS = new Set(["gpt-4.1-mini", "gpt-4.1-mini-2025-04-14"]);

// Saved values can be deliberate. Never rewrite a graph on load, infer a
// linked value from its stale widget, or switch a third-party deployment.
function oldModelWidget(node) {
    if (node.inputs?.some(input => input.link != null &&
        (input.name === "endpoint" || input.name === "provider_model"))) return;
    const field = name => node.widgets?.find(w => w.name === name);
    const model = field("provider_model");
    if (!OLD_MODELS.has(model?.value?.trim?.())) return;
    try {
        const url = new URL(field("endpoint")?.value);
        if (url.origin === "https://api.openai.com" && !url.username && !url.password &&
            /^\/v1\/chat\/completions\/?$/.test(url.pathname)) return model;
    } catch {
        // Incomplete endpoint while editing: leave it alone.
    }
}

app.registerExtension({
    name: "T8.ContextIRProviderModel",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== PROVIDER) return;
        const previous = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (...args) {
            const result = previous?.apply(this, args);
            const options = args[1];
            const graph = this.graph;
            const model = oldModelWidget(this);
            if (!Array.isArray(options) || !graph || !model) return result;
            const selected = model.value;
            options.push({
                content: "T8 · 改用 / Use gpt-6-luna（仅改模型名，不运行）",
                callback: () => {
                    if (this.graph !== graph || graph.getNodeById(this.id) !== this ||
                        oldModelWidget(this) !== model || model.value !== selected) return;
                    graph.beforeChange?.();
                    try {
                        model.value = "gpt-6-luna";
                    } finally {
                        graph.afterChange?.();
                    }
                    this.setDirtyCanvas?.(true, true);
                },
            });
            return result;
        };
    },
});
