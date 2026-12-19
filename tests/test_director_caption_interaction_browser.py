"""Offline Chromium: a real caption editor with controlled service replies."""
from pathlib import Path
from urllib.parse import urlsplit

import pytest


playwright = pytest.importorskip('playwright.sync_api')
WEB = Path(__file__).resolve().parents[1] / 'web' / 'director'
PAGE = """<!DOCTYPE html><meta charset="utf-8"><details open id="editor"></details>
<script type="module">
import {createFilmCaptionEditor} from './caption_ui.mjs';
const entries=['A','B'].map((name,i)=>({shot_id:name,name,version_id:name,media_sha256:name,
     media:{fps:24,has_audio:true},in_frame:i*2,out_frame:24}));
const film={id:'film',project_id:'project',sha256:'hash',entries};
const track=(i)=>({shot_id:entries[i].name,version_id:entries[i].name,media_sha256:entries[i].name,
    clock:{unit:'frames'},source:{kind:'manual_planned_text'},cues:[{start:2,end:24,text:'manual cue'}]});
const review={...track(0),clock:{unit:'samples',rate:16000},source:{kind:'recognized_audio'},
    cues:[],word_review:{schema:'t8.director.caption_words.v1',mode:'word_review',samples:16000,
    words:[{id:0,start:0,end:3200,text:'One',speaker:'',
      source:{start:0,end:3200,text:'one',group:0,join_left:false}}],
    translations:[{first:0,last:0,text:'First translation'}]}};
const replies={film_id:'film',project_id:'project',film_sha256:'hash',cues:[],notices:[],
    target:{caption_id:'caption',project_id:'project',film_id:'film'},id:'caption'};
window.state={review,other:track(1),sent:null};
window.editorUI=createFilmCaptionEditor({host:document.querySelector('#editor'),film,
    escape:String,
    restoreDraft:async()=>({draft:{schema:'t8.director.caption_input.v1',film_sha256:'hash',
        tracks:[state.review,state.other]}}),
    importSpeech:async()=>({...track(1),source:{kind:'speech_planned_text'},clock:{unit:'samples',rate:16000}}),
    save:async(_,payload)=>{
        state.sent=payload;
        const {schema,film_sha256,tracks}=payload;
        return {...replies,input:{tracks,film_sha256,schema},...state.reply};
    }
});
</script>"""


@pytest.fixture(scope='module')
def browser():
    with playwright.sync_playwright() as pw:
        b = pw.chromium.launch(headless=True, args=['--disable-gpu'])
        yield b
        b.close()


@pytest.fixture
def ui(browser):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("dialog", lambda dlg: dlg.accept())

    def serve(route):
        path = urlsplit(route.request.url).path
        if path == '/demo':
            route.fulfill(content_type='text/html', body=PAGE)
        elif path in ('/caption_ui.mjs', '/caption_words_ui.mjs'):
            route.fulfill(content_type='text/javascript', path=WEB / path[1:])
        else:
            route.abort()

    page.set_default_timeout(2500)
    page.route('**/*', serve)
    page.goto('https://caption.invalid/demo')
    page.wait_for_function('window.editorUI')
    yield page
    page.close()
    assert not errors


def captions(page, name):
    return page.locator(f'[data-caption-{name}]')


def test_changing_shot_cannot_reassign_pending_text_or_reset_its_frame_range(ui):
    captions(ui, 'start').fill('7')
    captions(ui, 'text').fill('Draft for A only')
    captions(ui, 'shot').select_option('B')
    assert captions(ui, 'shot').input_value() == 'A'
    assert captions(ui, 'start').input_value() == '7'
    captions(ui, 'add').click()
    captions(ui, 'shot').select_option('B')
    assert captions(ui, 'shot').input_value() == 'B'
    captions(ui, 'save').click()
    assert ui.evaluate('state.sent.tracks[0].shot_id') == 'A'


@pytest.mark.parametrize('same_track', [False, True])
def test_removing_a_cue_never_deletes_word_timing_or_translation(ui, same_track):
    if same_track:
        ui.evaluate("state.review.word_review.mode='cue_draft';state.review.cues=state.other.cues")
    captions(ui, 'reopen').click()
    captions(ui, 'remove').first.click()
    captions(ui, 'save').click()
    tracks = ui.evaluate('state.sent.tracks')
    assert [t.get('word_review') for t in tracks if t['shot_id'] == 'A'] == [ui.evaluate('state.review.word_review')]
    assert len(tracks) == (2 if same_track else 1)


def test_word_mode_cannot_discard_a_pending_cue_edit(ui):
    captions(ui, 'reopen').click()
    captions(ui, 'edit').click()
    captions(ui, 'edit-text').fill('Not applied yet')
    captions(ui, 'words').locator('summary').click()
    assert ui.locator('[data-word-mode]').is_disabled()
    assert captions(ui, 'edit-text').count() == 1
    assert captions(ui, 'edit-text').input_value() == 'Not applied yet'
    assert ui.locator('[data-word-mode]').is_checked()
    captions(ui, 'edit-apply').click()
    ui.locator('[data-word-mode]').uncheck()
    assert not ui.locator('[data-word-mode]').is_checked()
    assert 'Not applied yet' in captions(ui, 'rows').inner_text()


def test_file_import_cannot_discard_a_pending_cue_edit(ui):
    captions(ui, 'text').fill('Keep A')
    captions(ui, 'add').click()
    captions(ui, 'edit').click()
    captions(ui, 'edit-text').fill('Pending edit')
    captions(ui, 'import-panel').locator('summary').click()
    empty = b'{"schema":"t8.director.caption_input.v1","film_sha256":"hash","tracks":[]}'
    captions(ui, 'import').set_input_files({
        'name': 'empty.json', 'mimeType': 'application/json', 'buffer': empty,
    })
    ui.wait_for_function("!document.querySelector('[data-caption-save]').disabled")
    assert captions(ui, 'edit-text').count() == 1
    assert captions(ui, 'edit-text').input_value() == 'Pending edit'
    captions(ui, 'edit-cancel').click()
    captions(ui, 'import').set_input_files({
        'name': 'empty.json', 'mimeType': 'application/json', 'buffer': empty,
    })
    ui.wait_for_function("!document.querySelector('[data-caption-save]').disabled")
    assert captions(ui, 'rows').inner_text() == ''


def test_reopening_a_previous_draft_does_not_mix_unsent_text_into_it(ui):
    captions(ui, 'text').fill('Draft A')
    captions(ui, 'reopen').click()
    assert captions(ui, 'rows').inner_text() == ''
    assert captions(ui, 'text').input_value() == 'Draft A'
    captions(ui, 'text').fill('')
    captions(ui, 'reopen').click()
    assert 'manual cue' in captions(ui, 'rows').inner_text()


def test_speech_reply_for_another_shot_does_not_replace_the_draft(ui):
    captions(ui, 'text').fill('Keep A')
    captions(ui, 'add').click()
    captions(ui, 'import-panel').locator('summary').click()
    captions(ui, 'confirm').check()
    captions(ui, 'speech').set_input_files({'name':'speech.json','mimeType':'application/json','buffer':b'{}'})
    ui.wait_for_function("!document.querySelector('[data-caption-save]').disabled")
    assert 'Keep A' in captions(ui, 'rows').inner_text()
    assert 'manual cue' not in captions(ui, 'rows').inner_text()


@pytest.mark.parametrize("bad", [
    {"film_id": "other"}, {"project_id": "other"}, {"id": "old-caption"},
    {"input": {"tracks": []}}, {"notices": None}, {"film_sha256": "another-hash"},
])
def test_unrelated_or_incomplete_receipt_cannot_mark_draft_saved(ui, bad):
    captions(ui, 'text').fill('Keep this pending')
    captions(ui, 'add').click()
    ui.evaluate('reply=>state.reply=reply', bad)
    captions(ui, 'save').click()
    assert ui.evaluate('editorUI.isDirty()')
    assert '未确认保存' in captions(ui, 'status').inner_text()
    ui.evaluate('state.reply={}')
    captions(ui, 'save').click()
    assert not ui.evaluate('editorUI.isDirty()')
