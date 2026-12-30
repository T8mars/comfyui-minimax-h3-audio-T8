"""Only a deliberate menu action may migrate an old, unlinked OpenAI widget."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_context_ir_model_migration_menu():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for the Context IR menu test")
    src = Path(__file__).resolve().parents[1] / "web" / "context_ir_provider.js"
    program = r"""
const assert = require("node:assert/strict");
let extension;
const app = {registerExtension(ext) {extension = ext;}};
const source = require("node:fs").readFileSync(process.argv[1], "utf8");
new Function("app", source.replace(/^import .*app\.js.*$/m, ""))(app);
const target = "MiniMaxH3ContextIRProviderT8Advanced";
const endpoint = "https://api.openai.com/v1/chat/completions";
const old = "gpt-4.1-mini";
class Node {
    constructor(url = endpoint, model = old) {
        this.inputs = [];
        this.id = 1;
        this.changes = [];
        this.graph = {
            getNodeById: id => id === 1 ? this : null,
            beforeChange: () => this.changes.push("before"),
            afterChange: () => this.changes.push("after"),
        };
        this.widgets = Object.entries({
            provider_mode: "openai_compatible_visual", confirm_external_upload: false,
            provider_model: model, api_key_env: "DEMO_KEY", endpoint: url
        }).map(([name,value]) => ({name,value}));
    }
    getExtraMenuOptions(_, options) { options.push({content: "previous"}); return 7; }
    get model() {return this.widgets.find(w => w.name === "provider_model");}
    menu() {
        const options = [];
        assert.equal(this.getExtraMenuOptions(null, options), 7);
        assert.equal(options[0].content, "previous");
        return options.slice(1);
    }
}
class Other extends Node {}
const prior = Node.prototype.getExtraMenuOptions;
extension.beforeRegisterNodeDef(Other, {name: "Other"});
assert.equal(Other.prototype.getExtraMenuOptions, prior);
extension.beforeRegisterNodeDef(Node, {name: target});
for (const [url, model] of [[endpoint,old],["https://API.OPENAI.COM:443/v1/chat/completions/?x=1",old+"-2025-04-14"]]) {
    const n = new Node(url,model);
    const original = JSON.stringify(n.widgets);
    const menu = n.menu();
    assert.equal(menu.length, 1);
    assert.equal(JSON.stringify(n.widgets), original);
    assert.match(menu[0].content, /gpt-6-luna/);
    menu[0].callback();
    assert.equal(n.model.value, "gpt-6-luna");
    assert.equal(JSON.stringify(n.widgets), original.replace(model,"gpt-6-luna"));
    assert.deepEqual(n.changes,["before","after"]);
    assert.deepEqual(n.menu(),[]);
}
for (const [url, model] of [
    [endpoint,"my-model"], [endpoint+"-proxy",old], ["https://api.openai.com.example.com/v1/chat/completions",old],
    ["https://api.openai.com:8443/v1/chat/completions",old], ["http://localhost:8000/v1/chat/completions",old],
]) assert.deepEqual(new Node(url,model).menu(),[]);
for (const name of ["endpoint","provider_model"]) {
    const n = new Node();
    const [menu] = n.menu();
    n.inputs.push({name,link:0});
    assert.deepEqual(n.menu(),[]);
    menu.callback();
    assert.equal(n.model.value,old);
}
const changed = new Node();
const [menu] = changed.menu();
changed.model.value = "new-user-choice";
menu.callback();
assert.equal(changed.model.value,"new-user-choice");
assert.deepEqual(changed.changes,[]);
"""
    subprocess.run([node, "-e", program, str(src)], check=True, timeout=25)
