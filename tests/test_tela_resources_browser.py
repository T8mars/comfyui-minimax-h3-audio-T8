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
        "/scripts/app.js": ("text/javascript", "export const app={registerExtension(e){e.setup(); e.setup()}}"),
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
            send("second", 5, phase="done", release="skipped_changed_service")
            send("second", 4)
            assert "生成完成" in panel.inner_text() and "服务已切换" in panel.inner_text()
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
        finally:
            browser.close()
