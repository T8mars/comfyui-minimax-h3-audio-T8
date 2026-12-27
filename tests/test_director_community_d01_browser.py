"""User selects an older LOW in an isolated real browser (no shared user Core)."""
from functools import partial
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from threading import Thread
from uuid import uuid4

from playwright.sync_api import expect, sync_playwright

from director_static_server import DirectorStaticServer
from h3_audio_t8_pkg.director_project import new_project


def test_choose_old_preview_and_submit_exact_version():
    project = new_project()
    shot = project["doc"]["shots"][0]
    shot["simplePrompt"] = "A red ball rolls."
    project["doc"]["sampling"] = {"mode": "two_pass"}
    old, newer, queued = [str(uuid4()) for _ in range(3)]
    records = [
        {"shot_id": shot["id"], "prompt_id": str(uuid4()), "request_id": take, "state": "success",
         "recipe": "director_t2va_generate_two_pass_4plus4_low_preview", "preview_only": True,
         "low_stage": {"artifact_sha256": "a"*64}, "outputs": {}}
        for take in (newer, old)
    ]

    class ServerFiles(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def guess_type(self, path):
            return "text/javascript" if path.endswith(".mjs") else super().guess_type(path)

    root = Path(__file__).resolve().parents[1]
    http = DirectorStaticServer(("127.0.0.1", 0), partial(ServerFiles, directory=str(root/"web/director")))
    Thread(target=http.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            errors, submissions = [], []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.route("**/models", lambda route: route.fulfill(json={}))
            protocol = {}
            page.route("**/batch-features", lambda route: route.fulfill(json=protocol))
            page.route("**/results/**", lambda route: route.fulfill(json={"results": records}))
            page.route("**/jobs/**", lambda route: route.fulfill(json={"state": "queued"}))
            def generate(route):
                submissions.append(route.request.post_data_json)
                route.fulfill(json={"prompt_id": queued, "recipe":"director_t2va_generate_two_pass_4plus4"})
            page.route("**/generate", generate)
            page.goto(f"http://127.0.0.1:{http.server_port}/index.html", wait_until="networkidle")
            page.evaluate("project=>window.postMessage({type:'t8-director:init',project},location.origin)", project)
            page.locator('[data-view="output"]').click()
            selector = page.locator("[data-result-version]")
            expect(selector.locator("option")).to_have_count(3)
            selector.select_option(records[1]["prompt_id"])
            expect(page.locator("[data-adopt-version]")).to_be_disabled()
            expect(page.locator("[data-promote-preview]")).to_be_enabled()
            page.locator("[data-promote-preview]").click()
            expect(page.locator("[data-notice]")).to_contain_text("未提交生成")
            assert not submissions
            protocol["preview_take_protocol"] = 1
            with page.expect_response("**/generate"):
                page.locator("[data-promote-preview]").click()
            assert submissions[0]["take_operation"] == {"kind":"promote_preview","request_id": old}
            assert submissions[0]["shot_id"] == shot["id"] and submissions[0]["project"]["id"] == project["id"]
            assert submissions[0]["request_id"] not in (newer, old)
            assert not errors
            browser.close()
    finally:
        http.shutdown()
        http.server_close()
