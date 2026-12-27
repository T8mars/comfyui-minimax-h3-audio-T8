"""Private Chromium and loopback Director regressions; no running Core is used."""
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import pytest
from playwright.sync_api import expect

import test_director_audit20_session_browser as sessions
from h3_audio_t8_pkg.director_project import new_project, ProjectStore
from h3_audio_t8_pkg.director_routes import PREFIX
from test_director_caption_routes import routes_for
from test_director_prompt_batch_browser import serve


director_page = sessions.director_page


def test_esc_and_title_close_are_not_discard(director_page):
    page, _, url = director_page
    page.goto(url, wait_until="networkidle")
    opener = page.get_by_role("button", name="放大编辑完整提示词", exact=True)
    opener.click()
    page.locator("[data-editor]").fill("临时输入 A")
    for method in ("esc", "title", "reload"):
        if method == "esc":
            page.keyboard.press("Escape")
        elif method == "title":
            page.locator('.o-dialoghead [data-action="close"]').click()
        else:
            page.reload(wait_until="networkidle")
        expect(page.locator("[data-dialog]")).not_to_be_visible()
        opener.click()
        expect(page.locator("[data-editor-restore]")).to_be_visible()
        expect(page.locator("[data-editor]")).to_have_attribute("readonly", "")
    page.locator("[data-editor-restore]").click()
    expect(page.locator("[data-editor]")).to_have_value("临时输入 A")
    page.locator('[data-action="editor-save"]').click()
    expect(page.locator('[data-field="simplePrompt"]')).to_have_value("临时输入 A")
    opener.click()
    expect(page.locator("[data-editor-restore]")).to_have_count(0)


def test_no_locks_quota_reloads_and_immediate_reload(director_page):
    page, context, url = director_page
    context.add_init_script("Object.defineProperty(navigator,'locks',{value:undefined})")
    page.goto(url, wait_until="networkidle")
    initial = page.evaluate(sessions.TAB)
    edit = page.locator('[data-field="simplePrompt"]')
    edit.fill("输入后立即刷新")
    page.reload(wait_until="networkidle")
    expect(edit).to_have_value("输入后立即刷新")
    context.add_init_script("""
        const origWrite=Storage.prototype.setItem;
        Storage.prototype.setItem=function(k,v){
          if(this===localStorage)throw new DOMException("full","QuotaExceededError");
          return origWrite.call(this,k,v)
        }
    """)
    page.reload(wait_until="networkidle")
    edit.fill("临时保护，关闭前需导出")
    edit.press("Tab")
    expect(page.locator("[data-recovery-warning]")).to_be_visible()
    with page.expect_download() as dl:
        page.locator("[data-recovery-export]").click()
    assert "临时保护" in dl.value.path().read_text("utf8")
    page.on("dialog", lambda d: d.accept())
    for _ in range(2):
        page.reload(wait_until="networkidle")
        assert initial == page.evaluate(sessions.TAB)
        expect(edit).to_have_value("临时保护，关闭前需导出")
    assert page.evaluate("Object.keys(localStorage).filter(k=>k.startsWith('t8director.draft:')).length") == 1


def test_long_project_collision_and_real_save_loss(director_page, tmp_path, monkeypatch):
    import folder_paths
    import requests

    page, context, _ = director_page
    store = ProjectStore(tmp_path / "user", tmp_path / "input")
    project = new_project()
    shots = project["doc"]["shots"]
    for i in range(199):
        shot = deepcopy(shots[0])
        shot["id"] = str(uuid4())
        shot["name"] = f"镜头{i+2}"
        shots.append(shot)
    shots[-1]["id"] = shots[0]["id"][:8] + shots[-1]["id"][8:]
    saved = store.save(project, 0)
    out = tmp_path / "output"
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(out))
    folder = out / "T8_Director" / saved["id"][:8]
    folder.mkdir(parents=True)
    (folder / (shots[0]["id"][:8]+"_a.mp4")).write_bytes(b"ambiguous")
    (folder / (shots[1]["id"][:8]+"_b.mp4")).write_bytes(b"unique")
    context.unroute("**/projects/**")
    context.unroute("**/results/**")
    reads, writes = [], []
    def submit(route):
        if route.request.method == "POST":
            writes.append(route.request.post_data_json)
            if len(writes) == 1:
                assert route.fetch().ok
                route.abort("failed")
                return
        route.continue_()
    context.route("**/projects/**", submit)
    page.on("request", lambda r: reads.append(r) if "/results/" in r.url else None)
    with serve(routes_for(monkeypatch, store)) as origin:
        target = origin + PREFIX + "/results/" + project["id"]
        with requests.Session() as client:
            client.trust_env = False
            assert client.post(target, json={"shot_ids":"invalid"}).status_code == 400
            assert client.get(target, params={"shot":shots[1]["id"]}).status_code == 200
            for size in (193, 194, 200):
                response = client.post(target, json={"shot_ids":[s["id"] for s in shots[:size]]})
                assert response.ok
                records = response.json()["results"]
                assert len(records) == (1 if size == 200 else 2)
                assert any(x["shot_id"] == shots[1]["id"] for x in records)
        page.goto(origin+PREFIX+"/ui?project_id="+project["id"], wait_until="networkidle")
        expect(page.locator("[data-shot]")).to_have_count(200)
        assert reads and reads[0].method == "POST"
        assert len(reads[0].post_data_json["shot_ids"]) == 200
        edit = page.locator('[data-field="simplePrompt"]')
        edit.fill("第一稿")
        # Wait for the deliberate response drop, not for a fixed wall-clock
        # budget that also includes validation and fsync of all 200 shots.
        with page.expect_event("requestfailed", predicate=lambda r: r.method == "POST" and "/projects/" in r.url):
            page.locator('[data-service="save"]').click()
        expect(page.locator("[data-save]")).to_contain_text("保存未完成")
        edit.fill("第二稿")
        page.locator('[data-service="save"]').click()
        expect(page.locator("[data-save]")).to_contain_text("后续编辑")
        assert len(writes) == 1 and store.load(project["id"])["revision"] == 2
        expect(edit).to_have_value("第二稿")
        page.locator('[data-service="save"]').click()
        expect(page.locator("[data-save]")).to_contain_text("版本 3")
        assert store.load(project["id"])["doc"]["shots"][0]["simplePrompt"] == "第二稿"


def test_hung_save_checks_exact_receipt_only_on_manual_retry(director_page):
    page, context, url = director_page
    page.add_init_script("""{
      const later=window.setTimeout.bind(window);
      window.setTimeout=(fn,ms,...args)=>later(fn,ms===30000 ? 500 : ms,...args);
    }""")
    writes, checks = [], []
    def project(route):
        if route.request.method == "POST":
            writes.append(route.request.post_data_json["project"])
            return  # The server received it, but the response never arrives.
        checks.append(route.request.url)
        route.fulfill(json={**writes[-1],"revision":writes[-1]["revision"]+1})
    context.route("**/projects/**", project)
    page.goto(url, wait_until="networkidle")
    page.locator('[data-field="simplePrompt"]').fill("保留稿件")
    button = page.locator('[data-service="save"]')
    button.click()
    expect(page.locator("[data-save]")).to_contain_text("保存未完成")
    expect(page.get_by_text("保存等待超时", exact=False).first).to_be_visible()
    assert len(writes) == 1 and not checks
    button.click()
    expect(page.locator("[data-save]")).to_contain_text("已真实保存")
    draft = page.evaluate(sessions.DRAFT)
    assert len(writes) == len(checks) == 1
    assert draft["directorSaveId"] == writes[0]["directorSaveId"]
    assert draft["doc"]["shots"][0]["simplePrompt"] == "保留稿件"


def test_startup_cancel_late_response_and_prefixed_return(director_page):
    page, context, url = director_page
    project = new_project()
    waiting = []
    context.route("**/projects/**", lambda route: waiting.append(route))
    target = url.replace("index.html", "studio/123/api/minimax_h3_t8/director/ui")
    page.route(target+"*", lambda route: route.fulfill(response=route.fetch(url=url)))
    for pattern in ("**/director/*.mjs*", "**/director/ui-modules/*.mjs*"):
        page.route(pattern, lambda r: r.fulfill(response=r.fetch(url=url.replace("index.html", r.request.url.split("/")[-1]))))
    page.goto(target+"?project_id="+project["id"])
    expect(page.locator(".t8-opening-project")).to_be_visible()
    page.get_by_role("button",name="停止等待，返回编辑").click()
    edit = page.locator('[data-field="simplePrompt"]')
    edit.fill("new")
    assert waiting
    waiting[0].fulfill(json=project)
    expect(edit).to_have_value("new")
    assert page.locator(".w-back").get_attribute("href") == url.replace("index.html","studio/123/")


@pytest.mark.parametrize("compact", [False, True])
def test_embedded_batch_pause_and_escape_dispose(director_page, compact):
    page, context, url = director_page
    host = (Path(__file__).resolve().parents[1]/"web/director.js").read_text("utf8")
    page.goto(url.replace("index.html","empty"))
    page.set_content("<body></body>")
    page.evaluate("""source=>{
      const api={apiURL:()=>'/index.html'};
      const app={registerExtension(ext){window.ext=ext}};
      eval(source);
    }""",host[host.index("const BASE"):])
    p = new_project()
    row = p["doc"]["shots"][0]
    storage = {"project":p, "id":p["id"]}
    page.evaluate("""({project,id})=>{
      sessionStorage.setItem('t8director.tab','embedding');
      localStorage.setItem('t8director.draft:embedding',JSON.stringify(project));
      localStorage.setItem('t8director.batch:'+id,'batch1');
    }""", storage)
    status = {"project_id":p["id"],"id":"batch1","items":[
        {"state":"running","shot_id":row["id"],"prompt_id":"original"},
        {"state":"not_submitted","shot_id":str(uuid4())}
    ],"next_index":0,"complete":False}
    actions = []
    def job(route):
        actions.append("poll")
        route.fulfill(json={"state":"running","prompt_id":"original","progress":{"fraction":0.8}})
    context.route("**/jobs/original",job)
    context.route("**/batches/batch1",lambda r:r.fulfill(json=status))
    context.route("**/continue",lambda r: (actions.append("continue"),r.abort()))
    page.evaluate("ext.nodeCreated({comfyClass:'MiniMaxH3DirectorProjectT8',addWidget(a,b,c,open){open()}})")
    frame = page.frame_locator("iframe")
    expect(page.locator("dialog>div>span")).to_contain_text("已连接当前 Core")
    frame.locator('[data-service="resume-batch"]').click()
    expect(frame.locator("[data-batch-progress]")).to_contain_text("80%")
    if frame.locator("[data-dialog]").is_visible():
        frame.locator('.o-dialoghead [data-action="close"]').click()
    pause = frame.locator('[data-service="pause-batch"]')
    for width in (1366, 1200, 1024, 960, 768, 390):
        page.set_viewport_size({"width":width,"height":540})
        expect(pause).to_be_visible()
        assert pause.evaluate("e=>{const r=e.getBoundingClientRect();return r.x>=0&&r.right<=innerWidth&&r.bottom<=innerHeight}")
    if compact:
        # Compact mode must be an explicit choice: retain a single reachable frame
        # and a visible pause action without creating another runner on reopen.
        page.get_by_role("button",name="收起并继续").click()
        expect(page.locator("iframe")).to_be_hidden()
        expect(page.locator("dialog>div>span")).to_contain_text("80%")
        page.get_by_role("button",name="本镜后暂停").click()
        expect(page.get_by_role("button",name="将暂停")).to_be_disabled()
        page.get_by_role("button",name="展开导演台").click()
        expect(page.locator("iframe")).to_have_count(1)
        expect(pause).to_be_disabled()
    page.get_by_role("button",name="返回画布").focus()
    page.keyboard.press("Escape")
    expect(page.locator("iframe")).to_have_count(0)
    count=len(actions)
    page.wait_for_timeout(1700)
    assert len(actions)==count and "continue" not in actions
    context.route(url,lambda r:r.fulfill(status=404,body="missing"))
    page.evaluate("ext.nodeCreated({comfyClass:'MiniMaxH3DirectorProjectT8',addWidget(a,b,c,open){open()}})")
    expect(page.locator("dialog>div>span")).to_contain_text("页面加载失败")
    page.get_by_role("button",name="返回画布").click()
    expect(page.locator("iframe")).to_have_count(0)
