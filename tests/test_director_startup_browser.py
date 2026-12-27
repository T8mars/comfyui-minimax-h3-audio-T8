"""Fail a static or dynamic ES module; no silent, half-wired Director page."""
from functools import partial
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright
import pytest

from director_static_server import DirectorStaticServer

ROOT = Path(__file__).resolve().parents[1] / "web" / "director"


@pytest.mark.parametrize("module, slow", [("sampling_ui.mjs", False), ("workbench.mjs", False), ("workbench.mjs", True)])
def test_manual_retry_or_slow_start_without_losing_draft_or_route(module, slow):
    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def guess_type(self, path):
            return "text/javascript" if path.endswith(".mjs") else super().guess_type(path)

    server = DirectorStaticServer(("127.0.0.1", 0), partial(Handler, directory=str(ROOT)))
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 390, "height": 670})
            writes, failures = [], []
            page.on("request", lambda req: writes.append(req.method) if req.method != "GET" else None)
            page.route("**/models", lambda route: route.fulfill(json={}))
            page.route("**/results/**", lambda route: route.fulfill(json={"results": []}))

            def unavailable(route):
                failures.append(route)
                if not slow:
                    route.abort("connectionrefused")

            url = f"http://127.0.0.1:{server.server_port}/index.html?entry=resume#preview"
            page.route("**/" + module, unavailable, times=1)
            page.goto(url, wait_until="commit" if slow else "networkidle")
            expect(page.locator("#t8-obsidian-lab")).not_to_be_visible()
            panel = page.locator("#t8-director-start")
            if slow:
                expect(panel).to_contain_text("可以继续等待", timeout=15000)
            else:
                expect(panel).to_contain_text("加载失败")
            retry = panel.get_by_role("button", name="重新加载")
            expect(retry).to_be_in_viewport()
            assert len(failures) == 1 and not writes
            page.evaluate("localStorage.setItem('t8director.draft:other', 'unchanged')")
            if slow:
                # Holding only this request must not cause a reload or a permanent error.
                page.evaluate("window.slowMarker = 42")
                failures[0].continue_()
                expect(panel).to_have_count(0)
                assert page.evaluate("window.slowMarker") == 42
            else:
                with page.expect_navigation(wait_until="networkidle"):
                    retry.click()
            expect(panel).to_have_count(0)
            expect(page.locator('[data-field="simplePrompt"]')).to_be_visible()
            assert page.url == url
            assert page.evaluate("localStorage.getItem('t8director.draft:other')") == "unchanged"
            assert not writes
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
