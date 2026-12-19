"""Real transition editor and decoded CPU endpoints, without generation."""
from playwright.sync_api import expect, sync_playwright

from h3_audio_t8_pkg import director_routes
from test_director_caption_routes import routes_for
from test_director_editorial import fixture
from test_director_prompt_batch_browser import serve


def test_broken_transition_preview_blocks_commit_until_both_frames_decode(tmp_path, monkeypatch):
    import folder_paths

    store, output, saved, records, _ = fixture(tmp_path, browser=True)
    monkeypatch.setattr(folder_paths, 'get_output_directory', lambda: str(output))
    monkeypatch.setattr(director_routes, 'director_project_results', lambda *a, **kw: {'results': records})
    app = routes_for(monkeypatch, store)
    errors = []
    with serve(app) as origin, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width': 1366, 'height': 900})
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(f"{origin}{director_routes.PREFIX}/ui?project_id={saved['id']}", wait_until='networkidle')
        page.locator('[data-view="output"]').click()
        opener = page.locator('[data-transition-open]')
        commit = page.locator('[data-transition-commit]')
        status = page.locator('[data-transition-status]')
        cards = page.locator('.o-shotbar [data-shot]')
        # The prepare request succeeds but one PNG fails to decode in the browser.
        page.route('**/assets/*', lambda route: route.fulfill(body=b'broken', content_type='image/png'), times=1)
        opener.click()
        expect(page.locator('[data-transition-endpoints] img')).to_have_count(2)
        expect(status).to_contain_text('预览失败')
        expect(commit).to_be_disabled()
        expect(cards).to_have_count(2)
        page.locator('[data-transition-close]').click()
        opener.click()
        expect(commit).to_be_enabled()
        assert page.locator('[data-transition-endpoints] img').evaluate_all(
            'images => images.map(image => image.naturalWidth)') == [896, 896]
        page.locator('[data-transition-prompt]').fill('慢慢从门内转到街上。')
        commit.click()
        expect(cards).to_have_count(3)
        assert store.load(saved['id']) == saved and not errors
        browser.close()
