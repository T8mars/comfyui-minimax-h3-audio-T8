"""Isolated Chromium preview/reconnect interaction; no user browser or GPU."""
from functools import partial
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from threading import Thread
import uuid

import pytest
from playwright.sync_api import expect, sync_playwright

from director_static_server import DirectorStaticServer

from h3_audio_t8_pkg.director_project import new_project


def test_reference_reconnect_explicitly_distinguishes_exact_and_same_name_different_bytes():
    root = Path(__file__).resolve().parents[1] / "web" / "director"

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def guess_type(self, path):
            return "text/javascript" if path.endswith(".mjs") else super().guess_type(path)

    p = new_project()
    original = {"id": str(uuid.uuid4()), "name": "same.png", "kind": "image", "sha256": "a"*64,
                "size": 101, "width": 896, "height": 512}
    exact = dict(original, id=str(uuid.uuid4()), name="renamed.png")
    different = dict(original, id=str(uuid.uuid4()), sha256="b"*64, size=102)
    p["assets"] = [original]
    shot = p["doc"]["shots"][0]
    shot.update(mode="first", first=original["id"], tray=[original["id"]], simplePrompt="@image1 Keep framing")
    p['doc']['referenceScope']=[{'asset_id':original['id'],'shot_ids':[shot['id']]}]
    server = DirectorStaticServer(("127.0.0.1", 0), partial(Handler, directory=str(root)))
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.route("**/models", lambda route: route.fulfill(json={}))
            page.route("**/projects/"+p["id"], lambda route: route.fulfill(json=p))
            page.route("**/results/**", lambda route: route.fulfill(json={"results":[]}))
            evidence, queued, errors = [], [], []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.route("**/generate", lambda route: (queued.append(route.request.url), route.abort()))
            candidate = [different]
            page.route("**/assets", lambda route: route.fulfill(status=201,json=candidate[0]))

            def inspect(route):
                req = route.request.post_data_json
                evidence.append(req)
                file = candidate[0]
                route.fulfill(json={"project_id": p["id"], "old_id": original["id"], "new_id": file["id"],
                                    "old": original, "new": file, "matching_name": file == different,
                                    "relation": "different" if file == different else "exact"})

            def compile_preview(route):
                req = route.request.post_data_json
                assert req["project"]["doc"]["referenceScope"]==[{"asset_id":exact["id"],"shot_ids":[p["current"]]}]
                shot = req["project"]["doc"]["shots"][0]
                source = next(a for a in req["project"]["assets"] if a["id"] == shot["first"])
                route.fulfill(json={"ready": True, "shots": [{"id": p["current"],
                    "canvas":{"preprocessing":[],"width":896,"height":512},
                    "reference_submission": {"slots":[{"native":"<Picture 1>","role":"first_frame",
                        "name":source["name"],"input_sha256":"c"*64}], "prompt":"<Picture 1> Keep framing",
                        "content_sha256":"d"*64}}]})

            page.route("**/assets/reconnect/inspect", inspect)
            page.route("**/compile", compile_preview)
            page.goto(f"http://127.0.0.1:{server.server_port}/index.html?project_id={p['id']}", wait_until="networkidle")

            def reselect(file):
                page.locator(f'[data-reconnect-asset="{original["id"]}"]').click()
                page.locator('input[type=file][accept="image/*,video/*,audio/*"]').last.set_input_files({
                    "name":file["name"], "mimeType":"image/png", "buffer":b"simulated fixture bytes"})

            messages = []
            page.on("dialog", lambda dialog: (messages.append(dialog.message), dialog.dismiss()))
            reconnect = page.locator('[data-service="reconnect"]')
            # The workbench puts project actions in a menu on wider viewports too.
            reconnect.evaluate("el=>el.click()")
            reselect(different)
            page.wait_for_function("() => document.querySelector('[data-dialog]').open")
            expect(page.locator(f'[data-reconnect-asset="{original["id"]}"]')).to_be_visible()
            # The dialog callback runs before the request's dependent draft effects.
            for _ in range(12):
                if messages:
                    break
                page.wait_for_timeout(50)
            assert messages and "名称相同，文件内容不同" in messages[0]
            candidate[0] = exact
            reselect(exact)
            expect(page.locator('[data-dialog]')).not_to_be_visible()
            assert len(messages) == 1 and len(evidence) == 2
            assert evidence[0]["project"]["doc"]["shots"][0]["first"] == original["id"]
            page.locator('[data-action="check"]').first.evaluate("el=>el.click()")
            submission = page.locator('[data-reference-submission]')
            expect(submission).to_contain_text("本镜送模素材与提示词")
            expect(submission).to_contain_text("renamed.png")
            expect(submission).to_contain_text("<Picture 1> Keep framing")
            assert not errors and not queued
            browser.close()
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("change", ["selection", "inside_alias"])
def test_candidate_never_replaces_an_obsolete_or_partial_alias(tmp_path, monkeypatch, change):
    from h3_audio_t8_pkg.director_project import ProjectStore
    from h3_audio_t8_pkg.director_routes import PREFIX
    from test_director_caption_routes import routes_for
    from test_director_prompt_batch_browser import serve
    from test_director_reference_board import sample

    store = ProjectStore(tmp_path/'user', tmp_path/'input')
    project, *_ = sample(store)
    saved = store.save(project, 0)
    with serve(routes_for(monkeypatch, store)) as origin, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(f'{origin}{PREFIX}/ui?project_id={saved["id"]}', wait_until='networkidle')
        text = page.locator('[data-field="simplePrompt"]')
        popup = page.locator('.w-reference-popup')
        text.fill('保留这段 @')
        expect(popup).to_be_visible()
        if change == "selection":
            text.press("Control+a")
        else:
            text.fill('保留这段 @image1')
            text.press("Home")
            for _ in range(len('保留这段 @')):
                text.press("ArrowRight")
        expect(popup).to_be_hidden(timeout=1000)
        if change == "inside_alias":
            expect(text).to_have_value('保留这段 @image1')
        else:
            expect(text).to_have_value('保留这段 @')
        browser.close()
