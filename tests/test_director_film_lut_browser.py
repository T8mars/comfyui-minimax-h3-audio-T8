"""Isolated Chrome via real local Director LUT upload, preview and export."""
from hashlib import sha256
from uuid import uuid4

from playwright.sync_api import expect, sync_playwright

from h3_audio_t8_pkg.director_routes import PREFIX
from test_director_caption_routes import routes_for
from test_director_film_lut import CORRECTION, native_fixture
from test_director_prompt_batch_browser import serve


def test_lut_browser_compare_explicit_grade_and_no_model_queue(tmp_path,monkeypatch):
    store, project, film, paths = native_fixture(tmp_path)
    saved = store.save(project,0)
    app = routes_for(monkeypatch,store)
    digest = sha256(CORRECTION).hexdigest()
    with serve(app) as origin, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width':1440,'height':960})
        page.route('**/films/prepare',lambda route:route.fulfill(json=film))
        exceptions,queue,previews,exports = [],[],[],[]
        page.on('pageerror',lambda e:exceptions.append(str(e)))
        page.route('**/generate',lambda route:(queue.append(route.request.url),route.abort()))
        page.route('**/lut/preview',lambda route:(previews.append(route.request.post_data_json),route.continue_()))
        page.route('**/exports/*',lambda route:(exports.append(route.request.post_data_json)
                    if route.request.method=='POST' else None,route.continue_()))
        page.goto(f'{origin}{PREFIX}/ui?project_id={saved["id"]}',wait_until='networkidle')
        page.locator('[data-film-open]').click()
        dialog = page.get_by_role('dialog',name='整片串播')
        dialog.get_by_text('导出整片 MP4',exact=True).click()
        dialog.get_by_text('可选调色 · 3D LUT',exact=True).click()
        dialog.locator('[data-lut-file]').set_input_files({'name':'My .cube','mimeType':'application/octet-stream','buffer':CORRECTION})
        enabled = dialog.get_by_role('checkbox',name='将此 LUT 用于整片 MP4')
        expect(enabled).to_be_enabled()
        expect(enabled).not_to_be_checked()
        dialog.locator('[data-lut-range]').select_option('limited')
        enabled.check()
        expect(dialog.locator('[data-lut-status]')).to_contain_text('可能出现高光或阴影截断')
        dialog.get_by_role('button',name='对照预览当前帧').click()
        expect(dialog.get_by_alt_text('LUT 开启的同帧预览')).to_be_visible(timeout=12000)
        expect(dialog.get_by_alt_text('LUT 关闭的同帧预览')).to_have_js_property('naturalWidth',896)
        assert len(previews)==2 and previews[0]['lut'] is None
        assert previews[1]['lut']=={'sha256':digest,'untagged_range':'limited'}
        assert [(x['width'],x['height']) for x in previews]==[(896,512)]*2
        enabled.uncheck()
        expect(dialog.get_by_alt_text('LUT 开启的同帧预览')).to_have_count(0)
        enabled.check()
        dialog.locator('[data-film-encoding]').check()
        dialog.get_by_role('button',name='开始导出 MP4').click()
        expect(dialog.get_by_role('link',name='下载整片 MP4')).to_be_visible(timeout=20000)
        expect(dialog.locator('[data-film-export-status]')).to_contain_text('BT.709 LUT '+digest[:12])
        assert exports[-1]['lut']==previews[1]['lut']
        response = page.request.post(f'{origin}{PREFIX}/films/{project["id"]}/{film["id"]}/lut/preview',
                                     data={**previews[1],'frame':99})
        assert response.status==400 and '已采用' in response.json()['error']
        foreign = page.request.post(f'{origin}{PREFIX}/films/{uuid4()}/{film["id"]}/lut',data=CORRECTION)
        assert not foreign.ok
        assert not exceptions and not queue
        browser.close()
