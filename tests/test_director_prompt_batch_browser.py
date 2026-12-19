"""Isolated Chromium through the real Director static routes and ProjectStore API."""
import asyncio
from contextlib import contextmanager
from copy import deepcopy
from difflib import unified_diff
import json
from threading import Thread
from uuid import uuid4

from aiohttp import web
from playwright.sync_api import expect, sync_playwright

from h3_audio_t8_pkg.director_routes import PREFIX
from h3_audio_t8_pkg.director_project import ProjectStore, new_project
from test_director_caption_routes import routes_for
from test_director_d1 import asset


@contextmanager
def serve(app):
    loop = asyncio.new_event_loop()
    runner = web.AppRunner(app)
    worker = Thread(target=loop.run_forever, daemon=True)
    worker.start()
    async def bind():
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        return f'http://127.0.0.1:{runner.addresses[0][1]}'
    try:
        origin = asyncio.run_coroutine_threadsafe(bind(), loop).result(15)
        yield origin
    finally:
        asyncio.run_coroutine_threadsafe(runner.cleanup(), loop).result(15)
        loop.call_soon_threadsafe(loop.stop)
        worker.join(timeout=15)
        loop.close()


def seed(store):
    project = new_project()
    art = asset(store,'image','fixture-reference.png')
    project['assets'] = [art]
    project['doc']['global'] = '全片设定：不随批改变化'
    first = project['doc']['shots'][0]
    rows = [first,dict(deepcopy(first),id=str(uuid4())),dict(deepcopy(first),id=str(uuid4()))]
    project['doc']['shots'] = rows
    for i, (shot, name, color) in enumerate(zip(rows, ('街口','室内','走廊'), ('暖光','逆光','天光'))):
        source = f'灯光：{color}\r\n对白：保留  @image1\r\n时码：0–48 帧\r\n备注：不删'
        shot.update(name=name, mode='refs', refs=[art['id']], tray=[art['id']], rev=7,
                    writingMode='advanced' if i==1 else 'simple',
                    duration=2 if i==1 else 4, manualDuration=4, autoDuration=True,
                    simpleInitialized=True, advancedInitialized=True,
                    simplePrompt=source if i!=1 else '不改第二镜的新手稿',
                    prompt=source if i==1 else '不改高级稿',
                    events=[{'id':str(uuid4()),'start':0,'end':2,'text':'@image1 原台词与动作　'}])
    return store.save(project,0)


def test_prompt_batch_real_save_decline_lock_single_undo_and_fresh_context(tmp_path,monkeypatch):
    store = ProjectStore(tmp_path/'user', tmp_path/'input')
    original = seed(store)
    app = routes_for(monkeypatch,store)
    errors,queues=[],[]
    with serve(app) as origin, sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        page=browser.new_page(viewport={'width':1280,'height':800})
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.route('**/generate',lambda route:(queues.append(route.request.url),route.abort()))
        page.route('**/batches',lambda route:(queues.append(route.request.url),route.abort()))
        url=f'{origin}{PREFIX}/ui?project_id={original["id"]}'
        page.goto(url,wait_until='networkidle')
        expect(page.locator('[data-save]')).to_contain_text('已载入项目')
        cards=page.locator('.o-shotbar [data-shot]')
        expect(cards).to_have_count(3)
        ids=[row['id'] for row in original['doc']['shots']]
        for uid in ids[:2]:
            page.locator(f'[data-shot-check="{uid}"]').check()
        page.locator('.w-shot-actions > .w-menu > summary').click()
        page.locator('[data-prompt-batch-open]').click()
        dialog=page.get_by_role('dialog',name='批改镜头提示词')
        expect(dialog).to_be_visible()
        expect(dialog.locator('[data-prompt-batch-target]:checked')).to_have_count(2)

        def edit(i,label,mode,value=''):
            if i:
                dialog.locator('[data-prompt-batch-add]').click()
            section=dialog.locator('[data-prompt-batch-edit]').nth(i)
            section.locator('[data-batch-edit-label]').fill(label)
            section.locator('[data-batch-edit-mode]').select_option(mode)
            if mode=='set':
                section.locator('[data-batch-edit-value]').fill(value)
        edit(0,'灯光','set','冷色窗边侧光')
        edit(1,'备注','clear')
        edit(2,'对白','clear')
        edit(3,'季节','set','冬天')
        dialog.locator('[data-prompt-batch-locks]').fill('时间；对白；时码')
        dialog.locator('[data-prompt-batch-preview]').click()
        rows=dialog.locator('[data-prompt-batch-row]')
        expect(rows).to_have_count(8)
        for state in ('change','clear','add','locked'):
            expect(dialog.locator(f'[data-prompt-batch-row="{state}"]')).to_have_count(2)
        for lock in dialog.locator('[data-prompt-batch-row="locked"] [data-batch-accept]').all():
            expect(lock).to_be_disabled()
        apply=dialog.locator('[data-prompt-batch-apply]')
        expect(apply).to_be_disabled()
        # Click one row, explicitly decline it, then apply only the two lights.
        refused=dialog.locator('[data-prompt-batch-row="clear"]').first.locator('[data-batch-accept]')
        refused.check()
        refused.uncheck()
        for light in dialog.locator('[data-prompt-batch-row="change"] [data-batch-accept]').all():
            light.check()
        assert store.load(original['id'])==original
        apply.click()
        expect(dialog).not_to_be_visible()
        expected=deepcopy(original['doc'])
        for shot,old in zip(expected['shots'],('暖光','逆光')):
            field='prompt' if shot['writingMode']=='advanced' else 'simplePrompt'
            shot[field]=shot[field].replace(f'灯光：{old}', '灯光：冷色窗边侧光')
            shot['rev']+=1

        save=page.locator('[data-service="save"]').first
        save.click()
        expect(page.locator('[data-save]')).to_contain_text('版本 2')
        actual=store.load(original['id'])['doc']
        assert actual==expected, '\n'.join(unified_diff(
            json.dumps(expected,ensure_ascii=False,indent=2,sort_keys=True).splitlines(),
            json.dumps(actual,ensure_ascii=False,indent=2,sort_keys=True).splitlines(), 'expected', 'saved'))
        cold=browser.new_page(viewport={'width':1280,'height':800})
        cold.on('pageerror',lambda e:errors.append(str(e)))
        cold.goto(url,wait_until='networkidle')
        expect(cold.locator('[data-save]')).to_contain_text('版本 2')
        expect(cold.locator('[data-field="simplePrompt"]')).to_have_value(expected['shots'][0]['simplePrompt'].replace('\r\n','\n'))
        cold.locator(f'[data-shot="{ids[1]}"]').click()
        expect(cold.locator('[data-field="prompt"]')).to_have_value(expected['shots'][1]['prompt'].replace('\r\n','\n'))
        cold.close()

        page.locator('.w-header-actions > details > summary').click()
        page.locator('[data-action="undo"]').click()
        save.click()
        expect(page.locator('[data-save]')).to_contain_text('版本 3')
        restored=store.load(original['id'])
        assert restored['doc']==original['doc']
        assert restored['assets']==original['assets']
        assert not queues and not errors
        browser.close()


def test_batch_duplicate_names_use_timeline_positions_through_undo_redo(tmp_path,monkeypatch):
    store = ProjectStore(tmp_path/'user', tmp_path/'input')
    project = seed(store)
    first, _, last = project['doc']['shots']
    last.update(name=first['name'], simplePrompt=first['simplePrompt'])
    original = store.save(project, project['revision'])
    with serve(routes_for(monkeypatch, store)) as origin, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width':1280, 'height':800})
        page.goto(f'{origin}{PREFIX}/ui?project_id={original["id"]}', wait_until='networkidle')
        for shot in (first, last):
            page.locator(f'[data-shot-check="{shot["id"]}"]').check()
        page.locator('.w-shot-actions > .w-menu > summary').click()
        page.locator('[data-prompt-batch-open]').click()
        page.locator('[data-batch-edit-label]').fill('灯光')
        page.locator('[data-batch-edit-value]').fill('夕阳')
        page.locator('[data-prompt-batch-preview]').click()
        rows = page.locator('[data-prompt-batch-row="change"]')
        expect(rows).to_have_count(2)
        labels = rows.locator('strong').all_text_contents()
        assert '第 1 镜' in labels[0] and '第 3 镜' in labels[1], labels
        rows.filter(has_text='第 3 镜').locator('[data-batch-accept]').check()
        page.locator('[data-prompt-batch-apply]').click()
        expected = deepcopy(original['doc'])
        edited = expected['shots'][2]
        edited['simplePrompt'] = edited['simplePrompt'].replace('暖光','夕阳')
        edited['rev'] += 1
        for rev, action, doc in [(3, None, expected), (4, 'undo', original['doc']), (5, 'redo', expected)]:
            if action:
                page.locator('.w-header-actions > details > summary').click()
                page.locator(f'[data-action="{action}"]').click()
            page.locator('[data-service="save"]').first.click()
            expect(page.locator('[data-save]')).to_contain_text(f'版本 {rev}')
            assert store.load(original['id'])['doc'] == doc
        browser.close()
