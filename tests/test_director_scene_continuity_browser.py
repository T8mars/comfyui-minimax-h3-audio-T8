"""Scene controls with real Chrome, Radar routes and ProjectStore, no model/queue."""
from copy import deepcopy

from playwright.sync_api import expect, sync_playwright

from h3_audio_t8_pkg.director_project import ProjectStore, new_project
from h3_audio_t8_pkg.director_routes import PREFIX
from h3_audio_t8_pkg.director_scene_continuity import FIELD, inspect
from test_director_caption_routes import routes_for
from test_director_prompt_batch_browser import serve
from test_director_scene_continuity import check, fixture


def open_ledger(page):
    page.locator('.w-header-actions > details > summary').click()
    page.locator('[data-radar-open]').click()
    pane=page.locator('[data-radar-scene-continuity]')
    pane.locator(':scope > summary').click()
    return pane


def close_ledger(page):
    page.locator('[data-radar-close]').click()
    expect(page.locator('[data-radar-dialog]')).not_to_be_visible()


def edit_group(pane,title):
    pane.locator('summary').filter(has_text=title).click()


def save_project(page):
    page.locator('[data-service="save"]').first.click()
    expect(page.locator('[data-save]')).to_contain_text('已真实保存')


def test_browser_scene_handover_stale_dependency_conflict_and_preserved_scope(tmp_path,monkeypatch):
    store=ProjectStore(tmp_path/'user',tmp_path/'input')
    project=fixture()
    for i,shot in enumerate(project['doc']['shots']):
        shot['name']='镜头 '+str(i+1)
        shot.update(simpleInitialized=True,advancedInitialized=True)
    shots=[row['id'] for row in project['doc']['shots']]
    a,b,c,d=shots
    for uid,prop in [(a,'key'),(b,'key'),(b,'note'),(c,'note'),(d,'key')]:
        check(project,uid,prop)
    original=store.save(project,0)
    room,street=[row['id'] for row in project['doc'][FIELD]['scenes']]
    app=routes_for(monkeypatch,store)
    errors,queues=[],[]
    with serve(app) as origin,sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        page=browser.new_page(viewport={'width':1280,'height':860})
        page.on('pageerror',lambda err:errors.append(str(err)))
        for suffix in ('generate','batches'):
            page.route('**/'+suffix,lambda route:(queues.append(route.request.url),route.abort()))
        url=f'{origin}{PREFIX}/ui?project_id={original["id"]}'
        page.goto(url,wait_until='networkidle')
        expect(page.locator('[data-save]')).to_contain_text('已载入项目')
        pane=open_ledger(page)
        def prop(shot,key):
            return pane.locator(f'[data-sc-report-shot="{shot}"] [data-sc-report-prop="{key}"]')
        expect(pane.locator('[data-sc-status]')).to_contain_text('已核对')
        expect(pane.locator('[data-sc-report]')).to_contain_text('原始角色A（全片）')
        expect(pane.locator('[data-sc-report]')).to_contain_text('穿大衣的 A（场次）')
        expect(pane.locator('[data-sc-report]')).to_contain_text('本镜摘下帽子（镜头）')
        expect(pane.locator('[data-sc-beat-state="uncovered"]')).to_contain_text('归还钥匙')
        expect(prop(b,'key')).to_contain_text('原始角色B（B）（镜头）')
        expect(prop(b,'key')).to_have_attribute('data-sc-review','reviewed')
        pane.locator('[data-sc-scene]').select_option(street)
        expect(prop(d,'key')).to_contain_text('原始角色A（A）（全片）')
        expect(prop(d,'key')).to_have_attribute('data-sc-review','reviewed')
        close_ledger(page)

        update=original['doc']['shots'][0]['simplePrompt']+'；手部特写'
        page.locator(f'[data-shot="{a}"]').click()
        page.locator('[data-field="simplePrompt"]').fill(update)
        page.locator('[data-field="simplePrompt"]').press('Tab')
        pane=open_ledger(page)
        pane.locator('[data-sc-scene]').select_option(room)
        expect(prop(a,'key')).to_have_attribute('data-sc-review','stale')
        expect(prop(b,'key')).to_have_attribute('data-sc-review','stale')
        expect(prop(b,'note')).to_have_attribute('data-sc-review','reviewed')
        expect(prop(c,'note')).to_have_attribute('data-sc-review','reviewed')
        with page.expect_response(lambda res:res.url.endswith('/radar/operate')) as review:
            prop(b,'key').get_by_role('button',name='核对该项').click()
        assert review.value.ok,review.value.text()
        expect(prop(b,'key')).to_have_attribute('data-sc-review','reviewed')
        expect(page.locator(f'[data-shots] [data-shot="{a}"]')).to_have_attribute('aria-pressed','true')
        pane.locator('[data-sc-scene]').select_option(street)
        expect(prop(d,'key')).to_have_attribute('data-sc-review','reviewed')

        # Change the proposed handover with actual controls: wrong source is
        # visible but retained as the user's proposal, not inherited state.
        pane.locator('[data-sc-scene]').select_option(room)
        pane.locator('[data-sc-shot]').select_option(a)
        edit_group(pane,'道具交接与本镜跟踪')
        pane.locator('[data-sc-move-prop]').select_option('key')
        pane.locator('[data-sc-from]').select_option('B')
        pane.locator('[data-sc-to]').select_option('A')
        pane.locator('[data-sc-action="move"]').click()
        pane.locator('[data-sc-action="apply"]').click()
        expect(prop(a,'key')).to_have_attribute('data-sc-review','conflict')
        expect(prop(a,'key')).to_contain_text('未覆盖原状态')
        expect(prop(b,'key')).to_contain_text('原始角色A（A）（全片）')
        assert store.load(original['id'])==original
        close_ledger(page)
        save_project(page)
        persisted=store.load(original['id'])
        assert persisted['doc'][FIELD]['shots'][a]['moves']['key']=={'from':'B','to':'A'}
        expected=deepcopy(original['doc']['shots'])
        expected[0]['simplePrompt']=update
        expected[0]['rev']+=1
        assert persisted['doc']['shots']==expected
        assert not inspect(persisted)['blocks_generation']

        cold=browser.new_page(viewport={'width':1280,'height':860})
        cold.on('pageerror',lambda err:errors.append(str(err)))
        cold.goto(url,wait_until='networkidle')
        pane=open_ledger(cold)
        pane.locator('[data-sc-scene]').select_option(room)
        expect(prop(a,'key')).to_have_attribute('data-sc-review','conflict')
        expect(prop(b,'note')).to_have_attribute('data-sc-review','reviewed')
        pane.locator('[data-sc-scene]').select_option(street)
        expect(prop(d,'key')).to_have_attribute('data-sc-review','reviewed')
        assert not errors and not queues
        browser.close()


def test_browser_builds_scene_roles_props_beats_and_shot_overrides_without_json(tmp_path,monkeypatch):
    store=ProjectStore(tmp_path/'user',tmp_path/'input')
    project=new_project()
    project['doc']['shots'][0].update(simpleInitialized=True,advancedInitialized=True)
    original=store.save(project,0)
    app=routes_for(monkeypatch,store)
    with serve(app) as origin,sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        page=browser.new_page(viewport={'width':1280,'height':860})
        page.goto(f'{origin}{PREFIX}/ui?project_id={original["id"]}',wait_until='networkidle')
        pane=open_ledger(page)
        def fill(name,value):pane.locator(f'[data-sc-{name}]').fill(value)
        def pick(name,value):pane.locator(f'[data-sc-{name}]').select_option(value)
        def run(name):pane.locator(f'[data-sc-action="{name}"]').click()
        fill('role-id','A')
        fill('role-name','前台主人')
        run('role')
        fill('role-id','B')
        fill('role-name','访客')
        run('role')
        fill('prop-id','card')
        fill('prop-name','通行卡')
        pick('prop-holder','A')
        run('prop')
        fill('scene-name','大堂')
        run('scene')
        run('assign')
        edit_group(pane,'覆盖角色与场次起始持有人')
        pick('over-role','A')
        fill('over-text','值班的 A')
        run('override')
        pick('role-scope','shot')
        fill('over-text','A 走到通道口')
        run('override')
        edit_group(pane,'动作节拍与本镜覆盖')
        fill('beat-id','card')
        fill('beat-text','递出通行卡')
        run('beat')
        pane.locator('[data-sc-beats] input').check()
        edit_group(pane,'道具交接与本镜跟踪')
        pick('from','A')
        pick('to','B')
        run('move')
        run('apply')
        expect(pane.locator('[data-sc-beat-state="covered"]')).to_contain_text('递出通行卡')
        expect(pane.locator('[data-sc-report]')).to_contain_text('A 走到通道口（镜头）')
        expect(pane.locator('[data-sc-report-prop="card"]')).to_contain_text('访客（B）')
        close_ledger(page)
        save_project(page)
        current=store.load(project['id'])
        assert current['doc']['shots']==original['doc']['shots']
        assert current['doc'][FIELD]['scenes'][0]['shots']==[project['current']]
        browser.close()


def test_remove_beat_after_its_only_covering_shot_is_deleted(tmp_path, monkeypatch):
    store = ProjectStore(tmp_path/'user', tmp_path/'input')
    project = fixture()
    removed = project['doc']['shots'].pop(1)['id']
    original = store.save(project, 0)
    app = routes_for(monkeypatch, store)
    with serve(app) as origin, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width': 1280, 'height': 860})
        page.goto(f'{origin}{PREFIX}/ui?project_id={original["id"]}', wait_until='networkidle')
        pane = open_ledger(page)
        expect(pane.locator('[data-sc-status]')).to_contain_text('已核对')
        edit_group(pane, '动作节拍与本镜覆盖')
        beat = pane.locator('[data-sc-beat-id]')
        remove = pane.locator('[data-sc-action="remove-beat"]')
        beat.fill('handover')
        remove.click()
        expect(pane.locator('[data-sc-status]')).to_contain_text('请先取消')
        beat.fill('door')
        page.once('dialog', lambda dialog: dialog.dismiss())
        remove.click()
        expect(pane.locator('[data-sc-report]')).to_contain_text('开门')
        page.once('dialog', lambda dialog: dialog.accept())
        remove.click()
        expect(pane.locator('[data-sc-status]')).to_contain_text('未应用编辑')
        pane.locator('[data-sc-action="apply"]').click()
        expect(pane.locator('[data-sc-status]')).to_contain_text('已应用')
        close_ledger(page)
        save_project(page)
        expected = deepcopy(original['doc'][FIELD])
        del expected['scenes'][0]['beats']['door']
        expected['shots'][removed]['beats'] = []
        assert store.load(original['id'])['doc'][FIELD] == expected
        browser.close()


def test_candidate_adoption_invalidates_visible_checks_without_discarding_panel_edits(tmp_path, monkeypatch):
    from h3_audio_t8_pkg.director_radar import apply_operation

    store = ProjectStore(tmp_path/'user', tmp_path/'input')
    project = fixture()
    sid = project['current']
    project['doc']['shots'][0].update(simpleInitialized=True, advancedInitialized=True)
    project = apply_operation(project, sid, 'intent_update', {'text': '改递出信封', 'reason': '修订道具', 'dependencies': []})
    project = apply_operation(project, sid, 'candidate_create', {})
    check(project, sid, 'key')
    saved = store.save(project, 0)
    app = routes_for(monkeypatch, store)
    with serve(app) as origin, sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width': 1280, 'height': 860})
        page.goto(f'{origin}{PREFIX}/ui?project_id={saved["id"]}', wait_until='networkidle')
        pane = open_ledger(page)
        key = pane.locator(f'[data-sc-report-shot="{sid}"] [data-sc-report-prop="key"]')
        expect(key).to_have_attribute('data-sc-review', 'reviewed')
        page.locator('[data-radar-adopt]').click()
        expect(page.locator('[data-radar-candidate-state]')).to_contain_text('已显式采用')
        expect(key).to_have_count(0)
        pane.locator('[data-sc-action="read"]').click()
        expect(key).to_have_attribute('data-sc-review', 'stale')
        pane.locator('[data-sc-scene-name]').fill('门厅')
        pane.locator('[data-sc-action="rename"]').click()
        page.locator('[data-radar-revert]').click()
        expect(page.locator('[data-radar-candidate-state]')).to_contain_text('已回退')
        pane.locator('[data-sc-action="apply"]').click()
        expect(key).to_have_attribute('data-sc-review', 'reviewed')
        expect(pane.locator('[data-sc-scene] option:checked')).to_have_text('门厅')
        assert store.load(saved['id']) == saved
        browser.close()
