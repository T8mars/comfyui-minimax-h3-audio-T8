"""Actual HTTP/UI: edit word boundary and manual speaker, reopen both tracks."""
from playwright.sync_api import expect, sync_playwright

from h3_audio_t8_pkg import director_routes
from h3_audio_t8_pkg.director_project import file_sha
from test_director_caption_routes import routes_for
from test_director_caption_words import fixture
from test_director_prompt_batch_browser import serve


def test_browser_caption_word_review_translation_isolation_and_restore(tmp_path,monkeypatch):
    import folder_paths

    store,output,project,records,model=fixture(tmp_path,monkeypatch)
    before={p:file_sha(p) for p in output.iterdir()}
    monkeypatch.setattr(director_routes,'director_project_results',lambda *_a,**_kw:{'results':records})
    monkeypatch.setattr(folder_paths,'get_output_directory',lambda:str(output))
    with serve(routes_for(monkeypatch,store)) as origin,sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        page=browser.new_page(viewport={'width':1366,'height':950},accept_downloads=True)
        errors,submitted=[],[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda req:submitted.append(req.url) if req.method=='POST' else None)
        page.goto(f'{origin}{director_routes.PREFIX}/ui?project_id={project["id"]}',wait_until='networkidle')
        expect(page.locator('[data-save]')).to_contain_text('已载入项目')

        def open_panel():
            page.locator('[data-film-open]').click()
            page.wait_for_function("document.querySelector('.w-film-player')?.videoWidth*document.querySelector('.w-film-player')?.videoHeight>=400000")
            page.locator('.w-film-captions > summary').click()
        open_panel()
        page.locator('[data-caption-asr] > summary').click()
        page.locator('[data-caption-asr-model]').fill(str(model))
        page.locator('[data-caption-asr-start]').click()
        expect(page.locator('[data-caption-asr-status]')).to_contain_text('识别草稿已加入',timeout=45000)
        panel=page.locator('[data-caption-words]')
        panel.locator('summary').click()
        control=lambda name:panel.locator(f'[data-word-{name}]')
        expect(control('original')).to_contain_text('[3520, 7360)')
        control('end').fill('7410');control('speaker').fill('标注 A');control('text').fill('Hello!')
        control('apply').click()
        expect(control('mode')).to_be_checked()
        control('next').click()
        control('speaker').fill('标注 B');control('apply').click()
        control('insert').click();expect(control('original')).to_contain_text('手动补录')
        control('text').fill('Tripod.');control('apply').click()
        control('first').fill('1');control('last').fill('1')
        control('translation').fill('早上好');control('translation-apply').click()
        expect(control('translations')).to_contain_text('早上好')
        page.locator('[data-caption-save]').click()
        status=page.locator('[data-caption-status]')
        expect(status).to_contain_text('译文 1 条')
        source_link=status.get_by_role('link',name='下载 SRT',exact=True)
        translation_link=status.get_by_role('link',name='下载译文 VTT',exact=True)
        manifest_link=status.get_by_role('link',name='来源清单',exact=True)
        expected_source=page.request.get(source_link.get_attribute('href')).body()
        assert '标注 A: Hello!'.encode() in expected_source and b'Tripod.' in expected_source and '早上好'.encode() not in expected_source
        assert '早上好'.encode() in page.request.get(translation_link.get_attribute('href')).body()
        old=page.request.get(manifest_link.get_attribute('href')).json()
        page.reload(wait_until='networkidle')
        open_panel()
        page.locator('[data-caption-reopen]').click()
        expect(status).to_contain_text('已恢复上次字幕稿')
        panel.locator('summary').click()
        expect(control('original')).to_contain_text('[3520, 7360)')
        expect(control('end')).to_have_value('7410')
        expect(control('speaker')).to_have_value('标注 A')
        control('translations').locator('[data-word-edit="0"]').click()
        control('translation').fill('你好，早上好');control('translation-apply').click()
        page.locator('[data-caption-save]').click()
        expect(status).to_contain_text('译文 1 条')
        actual=page.request.get(manifest_link.get_attribute('href')).json()
        assert actual['film_id']!=old['film_id']
        assert actual['input']['tracks'][0]['word_review']['words']==old['input']['tracks'][0]['word_review']['words']
        assert page.request.get(source_link.get_attribute('href')).body()==expected_source
        assert '你好，早上好'.encode() in page.request.get(translation_link.get_attribute('href')).body()
        assert not any(url.rsplit('/',1)[-1] in ('prompt','generate','batches') for url in submitted)
        assert not errors and {p:file_sha(p) for p in output.iterdir()}==before
        browser.close()
