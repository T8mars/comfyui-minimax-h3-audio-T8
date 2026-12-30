"""Isolated Chromium test: no running Comfy, user profile, or network."""
from pathlib import Path

import pytest


def test_tela_panel_rejects_delayed_messages_and_preserves_hidden_nodes():
    playwright = pytest.importorskip("playwright.sync_api")
    module = (Path(__file__).resolve().parents[1] / "web/tela_resources.js").read_text(encoding="utf-8")
    pages = {
        "/": ("text/html", '<!doctype html><meta charset="utf-8"><script type="module" '
              'src="/extensions/t8/tela_resources.js"></script><main>graph</main>'),
        "/extensions/t8/tela_resources.js": ("text/javascript", module),
        "/scripts/app.js": ("text/javascript", "export const app={registerExtension(e){window.extension=e;e.setup();e.setup()}}"),
        "/scripts/api.js": ("text/javascript", "export const api = window.events = new EventTarget()"),
    }
    origin = "http://127.0.0.1:28976"

    def reply(route):
        item = pages.get(route.request.url.removeprefix(origin))
        if item is None:
            route.abort()
        else:
            kind, body = item
            route.fulfill(status=200, body=body, content_type=kind + "; charset=utf-8")

    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 360, "height": 290})
            page.route("**/*", reply)
            page.set_default_timeout(4000)
            page.goto(origin + "/")
            panel = page.locator('aside[aria-label="Tela 资源与速度"]')

            def event(name="t8.tela.resources", **d):
                page.evaluate("([name,detail])=>window.events.dispatchEvent(new CustomEvent(name,{detail}))",
                              [name, d])

            def send(prompt, seq, **kw):
                d = dict(backend="tela_service", prompt_id=prompt, node_id="4", phase="running",
                         elapsed_s=2.8, sequence=seq, vram_free_mb=7168, vram_total_mb=16384)
                event(**{**d, **kw})

            event("execution_start", prompt_id="first")
            send("first", 1)
            assert panel.count() == 1 and "9.0 / 16.0 GiB" in panel.inner_text()
            event("execution_start", prompt_id="second")
            send("first", 2, phase="failed")
            assert not panel.is_visible()
            send("second", 5, phase="done", release="skipped_changed_service",
                 width=1120, height=640, frames=73, timing_warning=True)
            send("second", 4)
            assert "生成完成" in panel.inner_text() and "服务已切换" in panel.inner_text()
            assert "1120×640 · 73 帧" in panel.inner_text() and "核对音画" in panel.inner_text()
            panel.locator("button").click()
            send("second", 6, node_id="9" * 128)
            assert panel.is_visible()
            assert panel.evaluate("el=>el.scrollWidth===el.clientWidth")
            assert panel.evaluate("el=>getComputedStyle(el).pointerEvents") == "none"
            page.set_viewport_size({"width": 310, "height": 132})
            button = panel.locator("button")
            button.click()
            send("second", 7, node_id="4")
            assert not panel.is_visible()
            event("reconnecting")
            send("third", None)
            assert panel.is_visible() and "正在生成" in panel.inner_text()
            assert "核对音画" not in panel.inner_text() and "1120×640" not in panel.inner_text()
            _check_recipe_badges(page)
        finally:
            browser.close()


def _check_recipe_badges(page):
    state = page.evaluate("""() => {
        window.LGraphBadge = class {constructor(fields){Object.assign(this, fields);}};
        const mk=(type, values, input)=>({
            comfyClass:'MiniMaxH3Tela'+type+'T8', widgets:Object.entries(values).map(([name,value])=>({name,value})),
            inputs:[{name:'options'}], isInputConnected(i){return i===0?!!input:this.connected;},
            getInputNode(){return input;}, badges:[], calls:0, onConfigure(){this.calls++;return 17;}
        });
        const options=mk('Options',{knots:'1.0,0.97,0.92,0.8,0.57,0.33,0',sampler:'lcm'});
        const dual=mk('TwoPass',{mode:'refine',target_width:1120,target_height:640,split:'4+2',
            split_sigma:0,denoise:.8,refine_steps:3,stage2_sampler:'inherit'},options);
        const resources=mk('Resources',{},dual);
        const video=mk('Video',{steps:0,width:896,height:512,backend:'tela_local'},resources);
        dual.getOutputNodes=()=>[resources];resources.getOutputNodes=()=>[video];
        const label=n=>n.badges[0]().text, field=k=>dual.widgets.find(x=>x.name===k);
        const values=()=>JSON.stringify(dual.widgets.map(x=>x.value));
        const before=values(), disabled=()=>dual.widgets.filter(w=>w.disabled).map(w=>w.name);
        field('denoise').tooltip='keep';
        for(const n of [dual,video,dual])window.extension.nodeCreated(n);
        const ret=dual.onConfigure();
        const result={ret,calls:dual.calls,unique:dual.badges.length,fixed:label(video),preview:label(dual),
            unchanged:before===values(),refine:disabled()};
        const direct=mk('Video',{steps:0,backend:'tela_local',audio:'generate'},options);
        window.extension.nodeCreated(direct);
        result.single=label(direct);
        const audio = direct.widgets.find(w=>w.name==="audio");
        result.help = [audio.label, audio.tooltip, audio.value];
        audio.value="forced";
        result.forced=label(direct);
        direct.inputs.push({name:"audio"});direct.connected=true;
        result.linkedAudio=label(direct);
        direct.connected=false;audio.value="none";
        result.mute=label(direct);
        video.widgets.push({name:"audio",value:"forced"});
        result.drivenDual=label(video);
        video.widgets.pop();
        const byScale=mk('TwoPass',{mode:'refine',size_mode:'scale',scale:1.3,target_width:1120,
            target_height:640,refine_steps:2,stage2_sampler:'inherit'},options);
        byScale.getOutputNodes=()=>[video];
        window.extension.nodeCreated(byScale);
        result.scale=label(byScale);
        result.scaleDisabled=byScale.widgets.filter(w=>w.disabled).map(w=>w.name);
        const sizing=byScale.widgets.find(w=>w.name==='size_mode');
        sizing.value='fixed'; sizing.callback();
        result.fixedDisabled=byScale.widgets.filter(w=>w.disabled).map(w=>w.name);
        const stack=mk('LoRA',{filename:'legacy',lora_name:'chosen'});
        window.extension.nodeCreated(stack);
        result.manualDisabled=stack.widgets[0].disabled;
        stack.widgets[1].value='[manual]';stack.widgets[1].callback();
        result.legacy=stack.widgets[0].value;
        result.restored=!stack.widgets[0].disabled;
        field('refine_steps').value=0;
        result.auto=label(video);
        field('mode').value='split';field('mode').callback();
        result.split=disabled();result.splitLabel=label(dual);
        dual.inputs.push({name:'mode'});dual.connected=true;dual.onConnectionsChange();
        result.dynamic=label(video);result.linkedDisabled=disabled();result.tooltip=field('denoise').tooltip;
        video.widgets.find(w=>w.name==='backend').value='native';
        result.native=label(video);
        return result;
    }""")
    assert state['ret'] == 17 and state['calls'] == 1 and state['unique'] == 1 and state['unchanged']
    assert state['fixed'] == state['preview']
    assert "forced" in state["help"][0] and "参考音频" in state["help"][1] and state["help"][2] == "generate"
    for key in ("single", "linkedAudio", "mute", "native"):
        assert "原声驱动" not in state[key]
    assert "原声驱动" in state["forced"] and "原声驱动" in state["drivenDual"]
    assert "6 + 3" in state["drivenDual"]
    assert '6' in state['single'] and 'knots' in state['single']
    assert '6 + 2' in state['scale'] and '1152×672 (1.3×)' in state['scale']
    assert state['scaleDisabled'] == ['target_width', 'target_height']
    assert state['fixedDisabled'] == ['scale']
    assert state['manualDisabled'] and state['restored'] and state['legacy'] == 'legacy'
    assert all(s in state['fixed'] for s in ('6 + 3', '896×512 → 1120×640', 'LCM', '细化 0.8'))
    assert '4+2' not in state['fixed'] and '引擎决定' in state['auto']
    assert state['refine'] == ['split', 'split_sigma']
    assert state['split'] == ['denoise', 'refine_steps'] and '4+2' in state['splitLabel']
    assert state['linkedDisabled'] == [] and state['tooltip'] == 'keep'
    assert '上游' in state['dynamic'] and '不执行 Tela' in state['native']
