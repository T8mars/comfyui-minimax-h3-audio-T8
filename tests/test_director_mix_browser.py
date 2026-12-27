"""Real HTTP, editable waveform/solo, and exact package WAV from isolated Chromium."""
import re
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright

from h3_audio_t8_pkg import director_routes
from h3_audio_t8_pkg.director_project import file_sha
from test_director_caption_routes import routes_for
from test_director_mix import fixture
from test_director_prompt_batch_browser import serve


def test_native_browser_waveform_gain_drag_solo_and_frozen_wav_export(tmp_path,monkeypatch):
    import folder_paths

    store,output,project,records,*_=fixture(tmp_path,browser=True)
    source_hashes={path:file_sha(path) for path in output.iterdir()}
    monkeypatch.setattr(director_routes,'director_project_results',lambda *_a,**_kw:{'results':records})
    monkeypatch.setattr(folder_paths,'get_output_directory',lambda:str(output))
    app=routes_for(monkeypatch,store)
    with serve(app) as origin,sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        page=browser.new_page(viewport={'width':1366,'height':930},accept_downloads=True)
        errors,submitted=[],[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.on('request',lambda request:submitted.append(request.url) if request.method=='POST' else None)
        page.goto(f'{origin}{director_routes.PREFIX}/ui?project_id={project["id"]}',wait_until='networkidle')
        expect(page.locator('[data-save]')).to_contain_text('已载入项目')
        page.locator('[data-film-open]').click()
        page.wait_for_function("document.querySelector('.w-film-player')?.videoWidth*document.querySelector('.w-film-player')?.videoHeight>=400000")
        panel=page.locator('[data-film-mix]')
        panel.locator('summary').click()
        def control(name):
            return panel.locator(f'[data-mix-{name}]')
        control('dialogue').select_option(project['assets'][0]['id'])
        control('music').select_option(project['assets'][1]['id'])
        control('analyze').click()
        expect(control('status')).to_contain_text('已固定 46 帧',timeout=40000)
        expect(control('timing')).to_contain_text('分析处理')
        expect(control('timing')).to_contain_text('排队')
        control('track').select_option('music')
        # One-frame trims still have two legal envelope boundaries.
        out_frame=panel.locator('[data-mix-field="out_frame"]')
        out_frame.fill('1')
        out_frame.press('Tab')
        control('point-add').click()
        expect(control('point-frame')).to_have_value('1')
        control('point-add').click()
        expect(control('status')).to_contain_text('已占用')
        control('point-remove').click()
        out_frame.fill('46')
        out_frame.press('Tab')
        # A failed solo must not offer the last full-track WAV as its result.
        control('preview').click()
        expect(control('status')).to_contain_text('全轨试听就绪')
        expect(control('timing')).to_contain_text('渲染处理')
        expect(control('timing')).to_contain_text('传输及其他')
        page.route('**/mix/*/renders/*',lambda r:r.fulfill(status=400,json={'error':'试听失败测试'}),times=1)
        control('solo').click()
        expect(control('status')).to_contain_text('试听失败测试')
        expect(control('timing')).not_to_contain_text('渲染处理')
        expect(control('download')).to_be_hidden()
        expect(control('use')).to_be_disabled()
        assert control('audio').get_attribute('src') is None
        expect(control('wave').locator('.mix-signal')).to_have_attribute('d',re.compile('^M'))
        control('point-add').click()
        expect(control('point-frame')).to_have_value('23')
        expect(control('point-gain')).to_have_value('-6')
        marker=control('wave').locator('[data-mix-handle="1"]')
        marker.scroll_into_view_if_needed()
        bounds=marker.bounding_box()
        area=control('wave').bounding_box()
        assert bounds and area
        x,y=bounds['x']+bounds['width']/2,bounds['y']+bounds['height']/2
        page.mouse.move(x,y)
        page.mouse.down()
        page.mouse.move(x+area['width']/9,y-5,steps=5)
        page.mouse.up()
        new_frame=int(control('point-frame').input_value())
        assert 23<new_frame<46
        control('duck').check()
        expect(control('sidechain')).to_have_value('dialogue')
        control('solo').click()
        expect(control('status')).to_contain_text('独奏只供试听')
        expect(control('use')).to_be_disabled()
        control('preview').click()
        expect(control('status')).to_contain_text('全轨试听就绪')
        control('use').click()
        expect(control('status')).to_contain_text('已选为当前整片')
        # A gain edit cannot unintentionally export the old selected WAV.
        control('point-gain').fill('-9')
        control('point-gain').press('Tab')
        editor=page.locator('[data-film-editorial]')
        editor.locator('summary').click()
        editor.locator('[data-film-editorial-confirm]').check()
        editor.locator('[data-film-editorial-export]').click()
        status=page.locator('[data-film-export-status]')
        expect(status).to_contain_text('混音已变化')
        assert not any('/exports/' in url for url in submitted)
        control('preview').click()
        expect(control('status')).to_contain_text('全轨试听就绪')
        page.wait_for_function("document.querySelector('[data-mix-audio]')?.readyState>=1")
        expect(control('timing')).to_contain_text('WAV 元数据')
        wav_url=control('download').get_attribute('href')
        wav=page.request.get(wav_url).body()
        control('use').click()
        editor.locator('[data-film-editorial-export]').click()
        link=status.get_by_role('link',name='下载剪辑包 ZIP')
        expect(link).to_be_visible(timeout=45000)
        with page.expect_download() as result:
            link.click()
        package=tmp_path/'mixed-browser.zip'
        result.value.save_as(package)
        with ZipFile(package) as zip:
            assert zip.read('timeline.wav')==wav
        assert not any(url.rsplit('/',1)[-1] in ('generate','batches','prompt') for url in submitted)
        assert {path:file_sha(path) for path in output.iterdir()}==source_hashes
        assert not errors
        browser.close()
