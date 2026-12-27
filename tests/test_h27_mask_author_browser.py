"""Owned headless UI: live strokes, frame isolation, undo, saved reopen and centering."""

from urllib.parse import urlsplit

from playwright.sync_api import expect

import test_director_captions_browser as cases
from h3_audio_t8_pkg import director_mask_author as masks
from h3_audio_t8_pkg.director_project import file_sha
from h3_audio_t8_pkg.director_film import film_media

caption_page = cases.caption_page


def connect(page, store):
    calls = []

    def api(route):
        parts = urlsplit(route.request.url).path.split("/")
        parts = parts[parts.index("films") + 1 :]
        owner, fid, kind = parts[:3]
        try:
            if kind == "mask-frames":
                result = masks.preview_frame(
                    store, owner, fid, int(parts[3]), int(parts[4])
                )
            else:
                index, uid = int(parts[3]), parts[4]
                calls.append((owner, fid, index, uid))
                if len(parts) > 5 and parts[5] == "export":
                    path = masks.export_author(store, owner, fid, index, uid)
                    result = {"ready": True, "author_sha256": path.stem}
                elif route.request.method == "POST":
                    result = masks.save_author(
                        store, owner, fid, index, uid, route.request.post_data_json
                    )
                else:
                    result = masks.load_author(store, owner, fid, index, uid)
            route.fulfill(json=result)
        except ValueError as error:
            route.fulfill(status=400, json={"error": str(error)})

    page.route("**/films/*/*/masks/**", api)
    page.route("**/films/*/*/mask-frames/**", api)
    page.locator("[data-film-mask]").click()
    expect(page.locator("[data-mask-canvas]")).to_have_attribute("aria-busy", "false")
    return calls


def alpha(page):
    return page.locator("[data-mask-canvas]").evaluate(
        "e=>{const a=e.getContext('2d').getImageData(0,0,e.width,e.height).data;let n=0;for(let i=3;i<a.length;i+=4)n+=a[i]>0;return n;}"
    )


def test_live_brush_save_explicit_copy_undo_and_reopen_keep_source(
    caption_page, tmp_path
):
    page, state, store, project = caption_page
    film = state["films"][0]
    media = film_media(store, project["id"], film["id"], 0)
    before = file_sha(media)
    calls = connect(page, store)
    canvas = page.locator("[data-mask-canvas]")
    box = canvas.bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.2, box["y"] + box["height"] * 0.3)
    page.mouse.down()
    page.mouse.move(
        box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5, steps=5
    )
    assert alpha(page) > 0  # Visible BEFORE pointerup, not a delayed rectangle.
    page.mouse.up()
    page.locator("[data-mask-save]").click()
    expect(page.locator("[data-mask-status]")).to_contain_text("已保存")
    page.locator("[data-mask-next]").click()
    expect(canvas).to_have_attribute("aria-busy", "false")
    assert alpha(page) == 0
    page.locator("[data-mask-prev]").click()
    expect(canvas).to_have_attribute("aria-busy", "false")
    painted = alpha(page)
    assert painted > 0
    page.locator("[data-mask-copy-start]").fill("2")
    page.locator("[data-mask-copy-end]").fill("2")
    page.locator("[data-mask-copy]").click()
    page.locator("[data-mask-undo]").click()
    page.locator("[data-mask-copy]").click()
    page.locator("[data-mask-export]").click()
    expect(page.locator("[data-mask-download]")).to_be_visible()
    assert "sha=" in page.locator("[data-mask-download]").get_attribute("href")
    owner, fid, index, uid = calls[-1]
    saved = masks.load_author(store, owner, fid, index, uid)
    assert (
        saved["strokes"]["0"] == saved["strokes"]["2"] and "1" not in saved["strokes"]
    )
    modal = page.locator("[data-mask-author]")
    bounds = modal.bounding_box()
    assert bounds["y"] >= 0 and bounds["y"] + bounds["height"] <= 768.1
    assert abs(bounds["y"] + bounds["height"] / 2 - 384) < 4
    page.screenshot(path=str(tmp_path / "mask-author.png"))
    page.locator("[data-mask-close]").click()
    expect(modal).not_to_be_visible()
    page.locator("[data-film-mask]").click()
    expect(canvas).to_have_attribute("aria-busy", "false")
    assert alpha(page) == painted and file_sha(media) == before
    assert state["submissions"] == [] and state["errors"] == []


def test_unsaved_close_cancel_clear_and_undo_are_explicit(caption_page):
    page, _, store, _ = caption_page
    connect(page, store)
    canvas = page.locator("[data-mask-canvas]")
    box = canvas.bounding_box()
    page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
    assert alpha(page) > 0
    page.once("dialog", lambda d: d.dismiss())
    page.locator("[data-mask-close]").click()
    expect(page.locator("[data-mask-author]")).to_be_visible()
    painted = alpha(page)
    page.locator("[data-mask-clear]").click()
    assert alpha(page) == 0
    page.locator("[data-mask-undo]").click()
    assert alpha(page) == painted, (alpha(page), painted, page.locator('[data-mask-status]').inner_text(),
                                   page.locator('[data-mask-position]').inner_text())
    page.locator("[data-mask-save]").click()
    expect(page.locator("[data-mask-status]")).to_contain_text("已保存")
    page.locator("[data-mask-close]").click()
    expect(page.locator("[data-mask-author]")).not_to_be_visible()


def test_fast_scrub_keeps_one_preview_in_flight_and_discards_old_reply(caption_page):
    page, _, store, _ = caption_page
    connect(page, store)
    pending = []

    def delayed(route):
        pending.append(route)

    page.route("**/films/*/*/mask-frames/**", delayed)
    slider = page.locator("[data-mask-frame]")
    slider.evaluate(
        "e=>{e.value='1';e.dispatchEvent(new Event('input',{bubbles:true}));}"
    )
    page.wait_for_function(
        '() => document.querySelector("[data-mask-canvas]").getAttribute("aria-busy")==="true"'
    )
    # Let the first request reach the endpoint; later requests must be coalesced.
    for _ in range(50):
        if pending:
            break
        page.wait_for_timeout(10)
    assert len(pending) == 1
    slider.evaluate(
        "e=>{for(let i=2;i<=8;i++){e.value=String(i);e.dispatchEvent(new Event('input',{bubbles:true}));}}"
    )
    assert len(pending) == 1
    first = pending[0]
    parts = urlsplit(first.request.url).path.split("/")
    parts = parts[parts.index("films") + 1 :]
    first.fulfill(
        json=masks.preview_frame(
            store, parts[0], parts[1], int(parts[3]), int(parts[4])
        )
    )
    for _ in range(100):
        if len(pending) > 1:
            break
        page.wait_for_timeout(10)
    assert len(pending) == 2 and pending[1].request.url.endswith("/8")
    second = pending[1]
    second.fulfill(
        json=masks.preview_frame(store, parts[0], parts[1], int(parts[3]), 8)
    )
    expect(page.locator("[data-mask-canvas]")).to_have_attribute("aria-busy", "false")
    expect(page.locator("[data-mask-position]")).to_contain_text("第 8 帧")


def test_blank_copy_does_not_overwrite_first_frame(caption_page):
    page, _, store, _ = caption_page
    connect(page, store)
    canvas = page.locator("[data-mask-canvas]")
    canvas.click()
    painted = alpha(page)
    assert painted
    page.locator("[data-mask-next]").click()
    expect(canvas).to_have_attribute("aria-busy", "false")
    page.locator("[data-mask-clear]").click()
    page.locator("[data-mask-copy-start]").fill("")
    page.locator("[data-mask-copy-end]").fill("")
    page.locator("[data-mask-copy]").click()
    page.locator("[data-mask-prev]").click()
    expect(canvas).to_have_attribute("aria-busy", "false")
    assert alpha(page) == painted


def test_previous_download_is_not_shown_after_reopening(caption_page):
    page, _, store, _ = caption_page
    connect(page, store)
    page.locator("[data-mask-canvas]").click()
    page.locator("[data-mask-export]").click()
    link = page.locator("[data-mask-download]")
    expect(link).to_be_visible()
    page.locator("[data-mask-close]").click()
    page.locator("[data-film-mask]").click()
    expect(page.locator("[data-mask-canvas]")).to_have_attribute("aria-busy", "false")
    assert not link.is_visible()


def test_invalid_save_receipt_must_not_discard_drawing(caption_page):
    page, _, store, _ = caption_page
    connect(page, store)
    expect(page.locator("[data-mask-image]")).to_be_visible()
    page.locator("[data-mask-canvas]").click()
    painted = alpha(page)
    assert painted > 0

    def wrong_owner(route):
        value = route.request.post_data_json
        value.update(id="different", revision=1, strokes={})
        route.fulfill(json=value)

    page.route("**/films/*/*/masks/*/*", wrong_owner)
    page.locator("[data-mask-save]").click()
    expect(page.locator("[data-mask-frame]")).to_be_enabled()
    page.locator("[data-mask-next]").click()
    page.locator("[data-mask-prev]").click()
    expect(page.locator("[data-mask-canvas]")).to_have_attribute("aria-busy", "false")
    assert alpha(page) == painted and "未完成" in page.locator("[data-mask-status]").inner_text()


def test_failed_frame_retry_does_not_erase_rejected_receipt(caption_page):
    page, _, store, _ = caption_page
    connect(page, store)
    canvas = page.locator("[data-mask-canvas]")
    image = page.locator("[data-mask-image]")
    expect(image).to_be_visible()
    canvas.click()
    painted = alpha(page)
    assert painted > 0
    page.route("**/films/*/*/mask-frames/*/1", lambda r: r.abort("failed"), times=1)
    page.locator("[data-mask-next]").click()
    status = page.locator("[data-mask-status]")
    expect(status).to_contain_text("源帧未读取")
    page.route("**/films/*/*/masks/*/*", lambda r: r.fulfill(json={"id": "wrong"}), times=1)
    page.locator("[data-mask-save]").click()
    expect(status).to_contain_text("未完成")
    page.locator("[data-mask-prev]").click()
    expect(image).to_be_visible()
    expect(status).not_to_contain_text("未读取")
    assert alpha(page) == painted
    expect(status).to_contain_text("未完成")


def test_undo_after_saved_first_base_explicitly_removes_base(caption_page):
    import uuid
    from unittest.mock import patch

    page, _, store, _ = caption_page
    calls = connect(page, store)
    page.locator("[data-mask-save]").click()
    expect(page.locator("[data-mask-status]")).to_contain_text("已保存")
    saved = masks.load_author(store, *calls[-1])
    run_id = str(uuid.uuid4())
    preview = masks.preview_frame(store, *calls[-1][:3], 0)
    run = {"id": run_id, "author_sha256": saved["sha256"], "scene_cuts": [],
           "anchors": [2], "frames": [{"state": "propagated", "frame": 0, "png_sha256": "1"*64}]}
    page.route("**/mask-propagation/models", lambda r: r.fulfill(json={"models": []}))
    page.route("**/propagation", lambda r: r.fulfill(json={"run": run, "current": True}))
    page.route("**/propagation/*/frames/0", lambda r: r.fulfill(json={
        "frame": 0, "run_id": run_id, "mask_url": preview["data_url"]}))
    page.locator("[data-mask-track] summary").click()
    page.locator("[data-mask-track-load]").click()
    page.locator("[data-mask-track-base]").click(timeout=4000)
    with patch("h3_audio_t8_pkg.director_mask_tracking.suggest_png", return_value=b""):
        page.locator("[data-mask-save]").click()
        expect(page.locator("[data-mask-status]")).to_contain_text("已保存")
    assert "0" in masks.load_author(store, *calls[-1])["bases"]
    page.locator("[data-mask-undo]").click()
    page.locator("[data-mask-save]").click()
    expect(page.locator("[data-mask-frame]")).to_be_enabled()
    current = masks.load_author(store, *calls[-1])
    assert current.get("bases", {}) == {} and current["strokes"] == {}


def test_reopen_while_old_frame_pending_does_not_block_new_preview(caption_page):
    page, _, store, _ = caption_page
    connect(page, store)
    pending = []
    page.route("**/films/*/*/mask-frames/*/1", lambda route: pending.append(route))
    page.locator("[data-mask-next]").click()
    for _ in range(100):
        if pending:
            break
        page.wait_for_timeout(10)
    assert pending
    page.locator("[data-mask-close]").click()
    page.locator("[data-film-mask]").click()
    canvas = page.locator("[data-mask-canvas]")
    try:
        expect(canvas).to_have_attribute("aria-busy", "false", timeout=3000)
    finally:
        pending[0].abort()
    expect(page.locator("[data-mask-position]")).to_contain_text("第 0 帧")
    assert "未读取" not in page.locator("[data-mask-status]").inner_text()
    assert page.locator("[data-mask-image]").evaluate("e=>e.complete && e.naturalWidth>0")


def test_mask_preview_failure_stops_loading_and_allows_same_frame_retry(caption_page):
    page, _, store, _ = caption_page
    connect(page, store)
    canvas = page.locator("[data-mask-canvas]")
    retry = page.locator("[data-mask-retry]")
    image = page.locator("[data-mask-image]")
    canvas.click()
    original = alpha(page)
    assert original > 0

    def broken_png(route):
        parts = urlsplit(route.request.url).path.split("/")
        parts = parts[parts.index("films") + 1:]
        result = masks.preview_frame(store, parts[0], parts[1], int(parts[3]), int(parts[4]))
        route.fulfill(json={**result, "data_url": "data:image/png;base64,AAAA"})

    page.route("**/films/*/*/mask-frames/*/1", broken_png, times=1)
    page.route("**/films/*/*/mask-frames/*/1", lambda route: route.abort("failed"), times=1)
    page.locator("[data-mask-next]").click()
    expect(retry).to_be_visible()
    expect(canvas).to_have_attribute("aria-busy", "false")
    expect(page.locator("[data-mask-status]")).to_contain_text("源帧未读取")
    assert image.get_attribute("src") is None
    canvas.click()
    assert alpha(page) == 0  # No painting over a blank frame or stale preview.
    retry.click()
    expect(page.locator("[data-mask-status]")).to_contain_text("解码失败")
    expect(retry).to_be_visible()
    retry.click()
    expect(canvas).to_have_attribute("aria-busy", "false")
    expect(retry).not_to_be_visible()
    expect(page.locator("[data-mask-position]")).to_contain_text("第 1 帧")
    expect(page.locator("[data-mask-status]")).not_to_contain_text("未读取")
    assert image.evaluate("e=>e.complete && e.naturalWidth>0")
    page.locator("[data-mask-prev]").click()
    expect(canvas).to_have_attribute("aria-busy", "false")
    assert alpha(page) == original
