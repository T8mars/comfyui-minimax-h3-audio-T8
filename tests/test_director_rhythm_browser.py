"""Isolated Chromium, native film/asset routes, actual 896×512 media."""
from playwright.sync_api import expect, sync_playwright

from h3_audio_t8_pkg import director_routes
from h3_audio_t8_pkg.director_project import file_sha
from h3_audio_t8_pkg.director_rhythm_film import FIELD
from test_director_caption_routes import routes_for
from test_director_prompt_batch_browser import serve
from test_director_rhythm_film import fixture


def test_browser_native_rhythm_analysis_snap_drag_lock_save_reopen(tmp_path,monkeypatch):
    import folder_paths

    store,output,original,records=fixture(tmp_path)
    clips={p.name:file_sha(p) for p in output.glob('*.mp4')}
    monkeypatch.setattr(director_routes,'director_project_results',lambda *_a,**_kw:{'results':records})
    monkeypatch.setattr(folder_paths,'get_output_directory',lambda:str(output))
    app=routes_for(monkeypatch,store)
    errors,queues=[],[]
    with serve(app) as origin,sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        page=browser.new_page(viewport={'width':1366,'height':900})
        page.on('pageerror',lambda error:errors.append(str(error)))
        for suffix in ('generate','batches','prompt'):
            page.route('**/'+suffix,lambda route:(queues.append(route.request.url),route.abort())
                       if route.request.method=='POST' else route.continue_())
        url=f'{origin}{director_routes.PREFIX}/ui?project_id={original["id"]}'
        page.goto(url,wait_until='networkidle')
        expect(page.locator('[data-save]')).to_contain_text('已载入项目')

        def open_panel(p):
            p.locator('[data-film-open]').click()
            p.wait_for_function("document.querySelector('.w-film-player')?.videoWidth*document.querySelector('.w-film-player')?.videoHeight>=400000")
            p.locator('[data-film-rhythm] > summary').click()
            return p.locator('[data-film-rhythm]')

        pane=open_panel(page)
        def loc(name):return pane.locator(f'[data-rhythm-{name}]')
        expect(loc('status')).to_contain_text('还没有')
        loc('music').select_option(original['assets'][0]['id'])
        loc('dialogue').select_option(original['assets'][1]['id'])
        loc('music-offset').fill('7')
        loc('dialogue-offset').fill('-10')
        loc('analyze').click()
        expect(loc('status')).to_contain_text('已更新独立切点草稿')
        expect(pane.locator('[data-rhythm-marker="pause"]')).to_have_attribute('data-rhythm-marker-frame','94')
        assert pane.locator('[data-rhythm-marker="accent"]').count()>1
        loc('bar-beat').select_option(index=1)
        loc('bar-size').fill('4')
        with page.expect_response(lambda res:res.url.endswith('/rhythm'), timeout=6000) as anchored:
            loc('bar-add').click()
        assert anchored.value.ok,anchored.value.text()
        expect(loc('bars')).to_contain_text('每 4 拍')
        expect(pane.locator('[data-rhythm-marker="bar"]').first).to_have_attribute('data-rhythm-marker-frame','24')

        loc('cut').select_option('2')
        slider=loc('frame')
        expect(slider).to_have_value('142')
        # Each genuine keyboard input is acknowledged before the next. 145 is
        # 3 frames from the detected beat at 148 and snaps there.
        for position in (143,144,148):
            with page.expect_response(lambda res:res.url.endswith('/rhythm')) as result:
                slider.press('ArrowRight')
            assert result.value.ok,result.value.text()
            expect(slider).to_have_value(str(position))
        with page.expect_response(lambda res:res.url.endswith('/rhythm')) as toggled:
            loc('snap').uncheck()
        assert toggled.value.ok and not toggled.value.json()['draft']['cut']['snap']
        expect(slider).to_be_enabled()
        with page.expect_response(lambda res:res.url.endswith('/rhythm')) as free:
            slider.press('ArrowLeft')
        assert free.value.ok and free.value.json()['draft']['cut']['positions'][2]==147
        expect(slider).to_have_value('147')
        expect(slider).to_be_enabled()
        slider.scroll_into_view_if_needed()
        box=slider.bounding_box()
        assert box and box['width']>40
        x,y=box['x']+box['width']*.49,box['y']+box['height']/2
        page.mouse.move(x,y)
        page.mouse.down()
        page.mouse.move(x+box['width']*.09,y,steps=6)
        with page.expect_response(lambda res:res.url.endswith('/rhythm')) as dragged:
            page.mouse.up()
        assert dragged.value.ok,dragged.value.text()
        expected=dragged.value.json()['draft']['cut']['positions'][2]
        assert expected!=147
        expect(slider).to_have_value(str(expected))
        loc('lock-shot').select_option('1')
        with page.expect_response(lambda res:res.url.endswith('/rhythm')) as locked:
            loc('locked').check()
        assert locked.value.ok and locked.value.json()['draft']['cut']['locked'][1]
        expect(slider).to_be_disabled()
        expect(loc('value')).to_contain_text('相邻镜头已锁定')
        assert store.load(original['id'])==original
        loc('apply').click()
        expect(loc('status')).to_contain_text('已写入工程草稿')
        page.locator('[data-film-close]').click()
        page.locator('[data-service="save"]').first.click()
        expect(page.locator('[data-save]')).to_contain_text('已真实保存')
        written=store.load(original['id'])
        assert written['doc']['shots']==original['doc']['shots']
        assert written['doc']['sampling']==original['doc']['sampling']
        assert written['doc'][FIELD]['cut']['positions']==[0,60,expected,240]
        assert clips=={p.name:file_sha(p) for p in output.glob('*.mp4')}

        fresh=browser.new_page(viewport={'width':1366,'height':900})
        fresh.on('pageerror',lambda error:errors.append(str(error)))
        fresh.goto(url,wait_until='networkidle')
        pane=open_panel(fresh)
        expect(loc('status')).to_contain_text('原剪辑帧保留')
        expect(loc('snap')).not_to_be_checked()
        loc('cut').select_option('2')
        expect(loc('frame')).to_have_value(str(expected))
        expect(loc('frame')).to_be_disabled()
        assert not errors and not queues
        browser.close()


def test_modified_inputs_do_not_apply_stale_draft_or_disappear_on_close(tmp_path, monkeypatch):
    import folder_paths

    store, output, original, records = fixture(tmp_path)
    monkeypatch.setattr(director_routes, 'director_project_results', lambda *_a, **_kw: {'results': records})
    monkeypatch.setattr(folder_paths, 'get_output_directory', lambda: str(output))
    app = routes_for(monkeypatch, store)
    with serve(app) as origin, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(f'{origin}{director_routes.PREFIX}/ui?project_id={original["id"]}', wait_until='networkidle')
        page.locator('[data-film-open]').click()
        page.locator('[data-film-rhythm] > summary').click()

        def field(name):
            return page.locator(f'[data-rhythm-{name}]')

        expect(field('status')).to_contain_text('还没有')
        field('manual').fill('20, 60')
        field('analyze').click()
        expect(field('apply')).to_be_enabled()
        field('manual').fill('20, 80')
        expect(field('apply')).to_be_disabled(timeout=1000)
        expect(field('status')).to_contain_text('重新分析')
        field('manual').fill('20，60')
        expect(field('apply')).to_be_enabled()
        field('apply').click()
        expect(field('status')).to_contain_text('已写入')
        field('manual').fill('20, 75')
        page.on('dialog', lambda dialog: dialog.dismiss())
        page.locator('[data-film-close]').click()
        expect(field('manual')).to_be_visible()
        expect(field('manual')).to_have_value('20, 75')
        assert store.load(original['id']) == original
        browser.close()
