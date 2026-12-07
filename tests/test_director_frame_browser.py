"""Actual browser UI with real decoded CPU video/PNG; isolated HTTP boundary."""
from playwright.sync_api import sync_playwright, expect

from test_director_film import setup
from test_director_d1 import asset
from test_director_caption_routes import routes_for
from test_director_prompt_batch_browser import serve
from h3_audio_t8_pkg import director_routes
from h3_audio_t8_pkg.director_project import file_sha, validate_project


def test_frame_preview_cancel_replace_new_shot_and_undo(tmp_path, monkeypatch):
    import folder_paths

    store, output, project, records = setup(tmp_path)
    old_asset = asset(store)
    project['assets'] = [old_asset]
    project['doc']['shots'][1].update(first=old_asset['id'], tray=[old_asset['id']], simplePrompt='原文 @image1', writingMode='simple')

    saved = store.save(project, 0)
    before_hashes = {path: file_sha(path) for path in output.glob('*.mp4')}
    monkeypatch.setattr(folder_paths, 'get_output_directory', lambda: str(output))
    monkeypatch.setattr(director_routes, 'director_project_results', lambda *_a, **_kw: {'results': records})
    app = routes_for(monkeypatch, store)
    with serve(app) as origin, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width': 1366, 'height': 900})
        errors, writes = [], []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda req: writes.append(req.url) if req.method != 'GET' else None)
        page.goto(f"{origin}{director_routes.PREFIX}/ui?project_id={saved['id']}", wait_until='networkidle')
        expect(page.locator('[data-save]')).to_contain_text('已载入项目')
        expect(page.locator('.o-shotbar [data-shot]')).to_have_count(2)
        draft_js = "() => JSON.parse(localStorage.getItem('t8director.draft:' + sessionStorage.getItem('t8director.tab')))"
        page.wait_for_function(f"({draft_js})()?.doc?.shots?.length === 2")
        original = page.evaluate(draft_js)

        def open_frame():
            page.locator('[data-view="output"]').click()
            expect(page.locator('[data-frame-open]')).to_be_enabled()
            page.locator('[data-frame-open]').click()
            expect(page.locator('[data-frame-number]')).to_have_value('11')

        def preview():
            page.locator('[data-frame-extract]').click()
            expect(page.locator('[data-frame-status]')).to_contain_text('尚未改动')
            page.wait_for_function("document.querySelector('[data-frame-preview] img')?.naturalWidth===64")

        def undo():
            page.locator('.w-header-actions > .w-menu > summary').click()
            page.locator('[data-action="undo"]').click()

        open_frame()
        preview()
        assert page.evaluate(draft_js) == original
        expect(page.locator('[data-frame-apply]')).to_be_disabled()
        page.locator('[data-frame-close]').click()
        assert page.evaluate(draft_js) == original
        open_frame()
        preview()
        page.locator('[data-frame-replace]').check()
        expect(page.locator('[data-frame-apply]')).to_be_enabled()
        for width in (1366, 640):
            page.set_viewport_size({'width': width, 'height': 900})
            assert page.locator('[data-frame-dialog]').evaluate('d=>d.scrollWidth<=d.clientWidth')
        page.set_viewport_size({'width': 1366, 'height': 900})
        page.screenshot(path=str(tmp_path/'frame-picker.png'))
        print('FRAME_SCREENSHOT', tmp_path/'frame-picker.png')
        page.locator('[data-frame-apply]').click()
        after = page.evaluate(draft_js)
        validate_project(after)
        source, target = after['doc']['shots']
        assert source == original['doc']['shots'][0]
        assert target['first'] != old_asset['id'] and target['simplePrompt'] == '原文 @image1'
        assert target['adoptedResultId'] == original['doc']['shots'][1]['adoptedResultId']
        assert old_asset['id'] in target['tray'] and target['sound'] == 'native'
        assert after['current'] == target['id']
        frame_asset = next(item for item in after['assets'] if item['id'] == target['first'])
        assert frame_asset['source_frame']['frame'] == 11
        assert len(frame_asset['source_frame']['media_sha256']) == 64
        undo()
        undone = page.evaluate(draft_js)
        assert undone['doc'] == original['doc']
        assert len(undone['assets']) == 2  # Existing undo retains uploaded/extracted source files.
        page.locator(f'[data-shot="{source["id"]}"]').click()
        open_frame()
        preview()
        page.locator('[data-frame-number]').fill('0')
        expect(page.locator('[data-frame-apply]')).to_be_disabled()
        preview()
        page.locator('[data-frame-target]').select_option('new')
        page.locator('[data-frame-apply]').click()
        expect(page.locator('.o-shotbar [data-shot]')).to_have_count(3)
        after = page.evaluate(draft_js)
        validate_project(after)
        assert after['doc']['shots'][0] == original['doc']['shots'][0]
        assert after['doc']['shots'][2] == original['doc']['shots'][1]
        assert after['doc']['shots'][1]['mode'] == 'first'
        assert 'adoptedResultId' not in after['doc']['shots'][1]
        undo()
        assert page.evaluate(draft_js)['doc'] == original['doc']
        assert all(url.endswith(('/prepare', '/frames')) for url in writes)
        assert not errors
        assert {path: file_sha(path) for path in before_hashes} == before_hashes
        assert store.load(saved['id']) == saved
        browser.close()
