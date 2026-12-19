"""Real, offline DOM gestures against the VM01 template. Never starts or queues Core."""
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://marker.invalid/"


@pytest.fixture(scope="module")
def browser():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as pw:
        chromium = pw.chromium.launch(headless=True, args=["--disable-gpu"])
        try:
            yield chromium
        finally:
            chromium.close()


@pytest.fixture
def editor(browser):
    page = browser.new_page(viewport={"width": 1300, "height": 940})
    page.set_default_timeout(4000)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    modules = {ORIGIN + f.name: f for f in (ROOT / "web").glob("visual_marker_*.mjs")}

    def serve(route):
        url = route.request.url
        if url == ORIGIN:
            route.fulfill(content_type="text/html", body="<!doctype html><body></body>")
        elif url in modules:
            route.fulfill(content_type="text/javascript", path=modules[url])
        else:
            errors.append(url)
            route.abort()

    page.route("**/*", serve)
    page.goto(ORIGIN)
    workflow = json.loads((ROOT / "examples/workflows/84-visual-marker/VM01_Editor.json").read_bytes())
    values = next(n["widgets_values"] for n in workflow["nodes"] if n["type"] == "MiniMaxH3VisualMarkerPrepareEXPT8")
    page.evaluate("""async values => {
        const {openMarkerEditorView} = await import('./visual_marker_editor_view.mjs');
        const names=['mode','markers_json','line_width','expected_source_sha256'];
        window.node={widgets:names.map((name,i)=>({name,value:values[i]})),inputs:[]};
        const src=document.createElement('canvas');
        src.width=800;src.height=450;src.getContext('2d').fillRect(0,0,800,450);
        openMarkerEditorView(node,{upstreamSource:()=>src.toDataURL()});
    }""", values)
    page.get_by_text("读取上游底图", exact=True).click()
    page.wait_for_function("document.querySelector('canvas').width === 800")
    try:
        yield page
    finally:
        page.close()
        assert not errors


def point(page, x, y):
    rect = page.locator("canvas").bounding_box()
    scale = min(rect["width"] / 800, rect["height"] / 450)
    return (rect["x"] + rect["width"] / 2 + (x - .5) * 800 * scale,
            rect["y"] + rect["height"] / 2 + (y - .5) * 450 * scale)


def draft(page):
    return json.loads(page.locator(".t8-marker-json").input_value())


def test_undo_new_box_never_reassigns_redraw_to_an_existing_actor(editor):
    initial = draft(editor)
    editor.get_by_text("＋ 目标框", exact=True).click()
    editor.get_by_text("撤销", exact=True).click()
    editor.mouse.move(*point(editor, .48, .35))
    editor.mouse.down()
    editor.mouse.move(*point(editor, .66, .50))
    editor.mouse.up()
    assert draft(editor) == initial
    editor.get_by_text("重做", exact=True).click()
    assert editor.get_by_label("当前标记", exact=True).input_value() == "target_B"


def test_live_drag_then_escape_and_reverse_draw(editor):
    editor.get_by_text("＋ 人物框", exact=True).click()
    editor.mouse.move(*point(editor, .65, .65))
    editor.mouse.down()
    editor.mouse.move(*point(editor, .45, .25))
    assert "正在框选 actor_B" in editor.locator("output").inner_text()
    assert editor.locator("canvas").evaluate(
        "c=>c.getContext('2d').getImageData(430,200,1,1).data[0]") > 0
    assert "xyxy" not in draft(editor)["markers"][-1]
    editor.keyboard.press("Escape")
    editor.mouse.up()
    assert "xyxy" not in draft(editor)["markers"][-1]
    editor.mouse.move(*point(editor, .65, .65))
    editor.mouse.down()
    editor.mouse.move(*point(editor, .45, .25))
    editor.mouse.up()
    assert draft(editor)["markers"][-1]["xyxy"] == pytest.approx([.45, .25, .65, .65], abs=.004)


def test_actor_rename_while_picking_target_keeps_pending_relation_valid(editor):
    editor.get_by_text("点选建关系", exact=True).click()
    editor.mouse.click(*point(editor, .25, .30))
    editor.get_by_text("高级：标记ID与角色ID", exact=True).click()
    editor.get_by_label("标记 ID", exact=True).fill("walker")
    editor.mouse.click(*point(editor, .85, .85))
    editor.get_by_label("关系2动作", exact=True).fill("wave")
    assert [r["actor_marker_id"] for r in draft(editor)["relations"]] == ["walker", "walker"]
    editor.get_by_text("应用，继续编辑", exact=True).click()
    assert json.loads(editor.evaluate("node.widgets[1].value")) == draft(editor)
    assert len(editor.evaluate("node.widgets[3].value")) == 64


def test_undo_bad_id_does_not_undo_last_good_edit(editor):
    editor.get_by_label("名称／描述", exact=True).fill("new person")
    editor.get_by_text("高级：标记ID与角色ID", exact=True).click()
    editor.get_by_label("标记 ID", exact=True).fill("target_A")
    assert editor.get_by_text("应用并完成", exact=True).is_disabled()
    editor.get_by_text("撤销", exact=True).click()
    assert editor.get_by_label("标记 ID", exact=True).input_value() == "actor_A"
    assert draft(editor)["markers"][0]["description"] == "new person"
    assert editor.get_by_text("应用并完成", exact=True).is_enabled()


def test_invalid_source_and_duplicate_json_never_rebind_the_workflow(editor):
    # A one-pixel-wide IMAGE is rejected by Prepare; retain the previous good preview.
    editor.evaluate("""async () => {
        const tiny = document.createElement("canvas");
        tiny.width=1; tiny.height=12;
        const blob = await new Promise(resolve => tiny.toBlob(resolve));
        const file = document.querySelector("input[type=file]");
        const data = new DataTransfer();
        data.items.add(new File([blob], "narrow.png", {type:"image/png"}));
        file.files=data.files; file.dispatchEvent(new Event("change"));
    }""")
    editor.wait_for_function("document.querySelector('[role=status]').textContent.includes('读取失败')")
    assert editor.locator("canvas").evaluate("c=>c.width") == 800
    editor.get_by_text("高级：JSON草稿／复制", exact=True).click()
    text = editor.locator(".t8-marker-json")
    original = text.input_value()
    text.fill(original.replace('"markers":', '"markers":[], "markers":'))
    assert editor.get_by_text("应用并完成", exact=True).is_disabled()
    editor.get_by_text("撤销", exact=True).click()
    assert text.input_value() == original
    assert editor.evaluate("node.widgets[3].value") == ""


def test_applied_source_binding_covers_dimensions_and_rgb(editor):
    from hashlib import sha256

    editor.get_by_text("应用并完成", exact=True).click()
    pixels = sha256(bytes(800 * 450 * 3 * 4)).hexdigest()
    expected = sha256(f"800x450:{pixels}".encode("ascii")).hexdigest()
    assert editor.evaluate("node.widgets[3].value") == expected
