"""Create and download a real edit package without starting generation."""
from playwright.sync_api import expect, sync_playwright

from h3_audio_t8_pkg import director_routes
from h3_audio_t8_pkg.director_film import load_film
from h3_audio_t8_pkg.director_project import file_sha
from test_director_caption_routes import routes_for
from test_director_editorial import fixture, verify_zip
from test_director_prompt_batch_browser import serve


def test_browser_native_editorial_download_and_reconnect(tmp_path,monkeypatch):
    import folder_paths

    store,output,project,records,_ = fixture(tmp_path,browser=True)
    cached = {path: file_sha(path) for path in output.iterdir()}
    monkeypatch.setattr(director_routes,'director_project_results',lambda *_a,**_kw:{'results':records})
    monkeypatch.setattr(folder_paths,'get_output_directory',lambda:str(output))
    app = routes_for(monkeypatch,store)
    errors, submissions = [], []
    with serve(app) as origin, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width':1366,'height':900},accept_downloads=True)
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.on('request',lambda request:submissions.append(request.url) if request.method=='POST' else None)
        url = f'{origin}{director_routes.PREFIX}/ui?project_id={project["id"]}'
        page.goto(url,wait_until='networkidle')
        expect(page.locator('[data-save]')).to_contain_text('已载入项目')
        page.locator('[data-film-open]').click()
        page.wait_for_function("document.querySelector('.w-film-player')?.videoWidth*document.querySelector('.w-film-player')?.videoHeight>=400000")
        editor = page.locator('[data-film-editorial]')
        editor.locator('summary').click()
        editor.locator('[data-film-editorial-export]').click()
        assert not any('/exports/' in url for url in submissions)
        editor.locator('[data-film-editorial-confirm]').check()
        editor.locator('[data-film-editorial-export]').click()
        media = page.locator('[data-film-export-status]')
        link = media.get_by_role('link',name='下载剪辑包 ZIP')
        expect(link).to_be_visible(timeout=45000)
        expect(media).to_contain_text('24fps 直切 · 2 镜 · 46 帧')
        expect(page.get_by_text('导出整片 MP4',exact=True)).to_be_visible()
        film_id = link.get_attribute('href').split('/')[-4]
        target = tmp_path/'browser-editorial.zip'
        with page.expect_download() as event:
            link.click()
        assert event.value.suggested_filename=='director-editorial.zip'
        event.value.save_as(target)
        verify_zip(target,load_film(store,project['id'],film_id))

        page.reload(wait_until='networkidle')
        # Same-tab reload protects the local draft before reading the service
        # export log. The checked film ID below pins this to the same project.
        expect(page.locator('[data-save]')).to_contain_text('本地恢复副本')
        page.locator('[data-film-open]').click()
        page.locator('[data-film-last-export]').click()
        expect(link).to_be_visible(timeout=12000)
        assert film_id in link.get_attribute('href')
        assert sum('/exports/' in url for url in submissions)==1
        assert not any(url.rsplit('/',1)[-1] in ('generate','batches','prompt') for url in submissions)
        assert not errors and {path:file_sha(path) for path in output.iterdir()}==cached
        browser.close()
