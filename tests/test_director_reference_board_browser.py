"""Isolated Chromium, real static UI/HTTP original and project persistence."""
from hashlib import sha256

from PIL import Image
from playwright.sync_api import expect, sync_playwright

from h3_audio_t8_pkg.director_project import ProjectStore, compile_project
from h3_audio_t8_pkg.director_routes import PREFIX
from test_director_caption_routes import routes_for
from test_director_prompt_batch_browser import serve
from test_director_reference_board import add_board, sample


def test_reference_board_new_mixed_reuse_replace_reopen(tmp_path, monkeypatch):
    store = ProjectStore(tmp_path/'user',tmp_path/'input')
    project, vertical, wide, missing, new = sample(store)
    saved = store.save(project,0)
    app = routes_for(monkeypatch,store)
    with serve(app) as origin, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width':1280,'height':800},accept_downloads=True)
        exceptions = []
        page.on('pageerror',lambda e:exceptions.append(str(e)))
        url = f'{origin}{PREFIX}/ui?project_id={saved["id"]}'
        page.goto(url,wait_until='networkidle')
        expect(page.locator('[data-save]')).to_contain_text('已载入项目')
        menu = page.get_by_text('更多',exact=True).first
        opener = page.locator('[data-reference-boards-open]')
        def open_board():
            if not opener.is_visible():
                menu.click()
            opener.click()
        open_board()
        dlg = page.get_by_role('dialog',name='镜头参考板')
        dlg.get_by_role('textbox',name='参考板名称').fill('勘景拼板')
        dlg.get_by_label('新建参考板用途').select_option('location')
        dlg.get_by_role('button',name='新建参考板').click()
        picker = dlg.get_by_label('选择原图素材')
        cards = dlg.locator('.w-board-cell')
        for row, label in [(vertical,'竖图'),(wide,'旧站台'),(missing,'缺图')]:
            picker.select_option(row['id'])
            dlg.get_by_label('格子标签').fill(label)
            dlg.get_by_role('button',name='添加一格').click()
        expect(cards).to_have_count(3)
        expect(cards.nth(0)).to_contain_text('竖图 · 512×896 · 4:7')
        expect(cards.nth(1)).to_contain_text('横图 · 896×512 · 7:4')
        link = cards.nth(0).get_by_role('link',name='打开原图')
        original = page.request.get(link.get_attribute('href'))
        assert original.ok and sha256(original.body()).hexdigest()==vertical['sha256']
        cards.nth(1).get_by_role('button',name='用在当前镜头').click()
        expect(cards.nth(1).get_by_role('button',name='取消本镜引用')).to_be_visible()
        dlg.get_by_role('button',name='关闭').click()
        page.locator('.o-shotbar [data-shot]').nth(1).click()
        open_board()
        expect(dlg).to_contain_text('当前镜头：第2镜')
        cards.nth(1).get_by_role('button',name='用在当前镜头').click()
        cards.nth(1).get_by_role('button',name='2 · 旧站台').click()
        expect(dlg).to_contain_text('选中格已用于 2 镜')
        picker.select_option(new['id'])
        dlg.get_by_label('格子标签').fill('新站台')
        dlg.get_by_role('button',name='更换选中格原图').click()
        (store.input_root/missing['server_path']).unlink()
        dlg.get_by_role('button',name='关闭').click()
        open_board()
        expect(cards.nth(2)).to_contain_text('原图缺失')
        expect(cards.nth(2).get_by_role('button',name='用在当前镜头')).to_be_disabled()
        with page.expect_download() as event:
            dlg.get_by_role('button',name='下载拼板 PNG').click()
        with Image.open(event.value.path()) as image:
            assert image.size==(896,512)
        dlg.get_by_role('button',name='关闭').click()
        page.locator('[data-service="save"]').click()
        expect(page.locator('[data-save]')).to_contain_text('已真实保存到服务端')
        # Use a new browser context to distinguish server persistence from
        # the same tab's intentionally preferred local recovery draft.
        page = browser.new_page(viewport={'width':1280,'height':800})
        page.on('pageerror',lambda e:exceptions.append(str(e)))
        page.goto(url,wait_until='networkidle')
        expect(page.locator('[data-save]')).to_contain_text('已载入项目')
        menu = page.get_by_text('更多',exact=True).first
        opener = page.locator('[data-reference-boards-open]')
        open_board()
        cards = page.get_by_role('dialog',name='镜头参考板').locator('.w-board-cell')
        expect(cards.nth(1)).to_contain_text('新站台')
        expect(cards.nth(1).get_by_role('button',name='取消本镜引用')).to_be_visible()
        reopened = store.load(saved['id'])
        compiled = compile_project(reopened,store)
        assert compiled['ready'],compiled['errors']
        assert [x.get('reference_board_prompt','').count('新站台') for x in compiled['shots']]==[1,1,0]
        # Both linked shots changed once at link and once at replacement.
        assert [s['rev'] for s in reopened['doc']['shots']] == [3, 3, 1]
        assert exceptions==[]
        browser.close()


def test_board_selection_never_reuses_another_cells_source(tmp_path, monkeypatch):
    store = ProjectStore(tmp_path/'user', tmp_path/'input')
    project, vertical, wide, missing, _ = sample(store)
    add_board(project, [vertical, wide, missing])
    saved = store.save(project, 0)
    (store.input_root/missing['server_path']).unlink()
    with serve(routes_for(monkeypatch, store)) as origin, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(f'{origin}{PREFIX}/ui?project_id={saved["id"]}', wait_until='networkidle')
        page.locator('[data-reference-boards-open]').evaluate('el=>el.click()')
        dlg = page.get_by_role('dialog', name='镜头参考板')
        picker = dlg.get_by_label('选择原图素材')
        cards = dlg.locator('.w-board-cell')
        picker.select_option(vertical['id'])
        cards.nth(1).locator('button').first.click()
        expect(picker).to_have_value(wide['id'], timeout=1000)
        dlg.get_by_label('格子标签').fill('只改标签')
        dlg.get_by_role('button', name='更换选中格原图').click()
        expect(cards.nth(1)).to_contain_text('只改标签')
        cards.nth(1).get_by_role('button', name='取消本镜引用').click()
        cards.nth(2).locator('button').first.click()
        expect(picker).to_have_value('')
        dlg.get_by_role('button', name='关闭').click()
        page.locator('[data-service="save"]').click()
        expect(page.locator('[data-save]')).to_contain_text('已真实保存到服务端')
        doc = store.load(saved['id'])['doc']
        assert doc['referenceBoards'][0]['cells'][1]['asset_id'] == wide['id']
        assert [s['rev'] for s in doc['shots']] == [3, 2, 1]
        browser.close()
