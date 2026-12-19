"""Exercise the shipped editor and actually decode both versions in Chromium."""
from functools import partial
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from threading import Thread
import re

import pytest
from playwright.sync_api import expect, sync_playwright

from director_static_server import DirectorStaticServer
from test_director_dialogue import fixture
from h3_audio_t8_pkg.director_dialogue import load_plan, media_file, perform, prepare, take
from h3_audio_t8_pkg.director_film import film_media, prepare_film


def test_dialogue_marks_two_roles_and_plays_only_exact_candidate(tmp_path):
    store,output,project,records,_,asset = fixture(tmp_path)
    modules = Path(__file__).resolve().parents[1]/'web'/'director'
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self,*_args):pass
        def guess_type(self,path):return 'text/javascript' if path.endswith('.mjs') else super().guess_type(path)
    server = DirectorStaticServer(('127.0.0.1',0),partial(Quiet,directory=str(modules)))
    Thread(target=server.serve_forever,daemon=True).start()
    errors,requests,jobs = [],[],[]
    try:
        with sync_playwright() as playwright:
            browser=playwright.chromium.launch(headless=True)
            page=browser.new_page(viewport={'width':1366,'height':900})
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.route('**/models',lambda route:route.fulfill(json={}))
            page.route('**/results/**',lambda route:route.fulfill(json={'results':records}))
            page.route('**/generate',lambda route:(requests.append('generate'),route.fulfill(json={})))
            page.route('**/assets',lambda route:(requests.append('upload'),route.fulfill(json=asset)))
            page.route('**/films/prepare',lambda route:route.fulfill(json=prepare_film(store,route.request.post_data_json['project'],records,output)))
            def respond_video(route,path):
                data=path.read_bytes()
                headers={'Content-Type':'video/mp4','Accept-Ranges':'bytes'}
                requested=route.request.headers.get('range','')
                match=re.fullmatch(r'bytes=(\d+)-(\d*)',requested)
                if not match:
                    route.fulfill(body=data,headers=headers)
                    return
                first,last=int(match[1]),min(len(data)-1,int(match[2] or len(data)-1))
                if first>last:
                    route.fulfill(status=416,headers={**headers,'Content-Range':f'bytes */{len(data)}'})
                    return
                route.fulfill(status=206,body=data[first:last+1],headers={**headers,'Content-Range':f'bytes {first}-{last}/{len(data)}'})
            def original(route):
                owner,film,_,index = route.request.url.split('/')[-4:]
                respond_video(route,film_media(store,owner,film,int(index)))
            page.route('**/films/*/*/media/*',original)
            def dialogue(route):
                parts = route.request.url.split('/films/',1)[1].split('/')
                owner,film,_,plan = parts[:4]
                if len(parts)==4:
                    job=(prepare(store,owner,film,plan,route.request.post_data_json) if route.request.method=='POST'
                         else load_plan(store,owner,film,plan))
                elif len(parts)==5:
                    if route.request.method=='POST':
                        job=perform(store,owner,film,plan,parts[4],route.request.post_data_json)
                        jobs.append(job)
                    else:
                        job=take(store,owner,film,plan,parts[4])
                else:
                    respond_video(route,media_file(store,owner,film,plan,parts[4]))
                    return
                route.fulfill(json=job)
            page.route('**/films/*/*/dialogue/**',dialogue)
            page.goto(f'http://127.0.0.1:{server.server_port}/index.html',wait_until='networkidle')
            assert not errors
            page.evaluate("project=>window.postMessage({type:'t8-director:init',project},location.origin)",project)
            page.locator('[data-film-open]').click()
            page.wait_for_function("document.querySelector('.w-film-player')?.readyState>=2")
            page.get_by_text('单句对白返修',exact=True).click()
            def field(name):return page.locator(f'[data-dd-{name}]')
            for start,end,role,text in [(10,34,'A','原声第一句'),(52,76,'B','原声第二句')]:
                if role=='B':
                    page.locator('.w-film-player').evaluate(f"v=>v.currentTime={start}/24")
                    page.wait_for_function(f"(v=>!v.seeking&&Math.abs(v.currentTime-{start}/24)<0.001)(document.querySelector('.w-film-player'))")
                    page.locator('[data-dd-mark="start"]').click()
                    expect(field('start')).to_have_value(str(start))
                else:
                    field('start').fill(str(start))
                field('end').fill(str(end))
                field('role').select_option(role)
                field('text').fill(text)
                field('add').click()
            expect(field('line').locator('option')).to_have_count(3)
            field('confirm').check()
            page.locator('[data-dd-run="original"]').click()
            expect(field('status')).to_contain_text('原声已就绪',timeout=15_000)
            field('redo-role').select_option('A')
            page.locator('[data-dd-run="redo"]').click()
            expect(field('status')).to_contain_text('不是同一说话人')
            assert not requests
            field('redo-role').select_option('B')
            field('redo-text').fill('重做后第二句')
            field('file').set_input_files(store.input_root/asset['server_path'])
            field('fade').fill('12')
            page.locator('[data-dd-run="redo"]').click()
            expect(field('status')).to_contain_text('已生成独立候选',timeout=15_000)
            expect(field('clock')).to_contain_text('48000 样本、48000 Hz、2 声道')
            assert [job['mode'] for job in jobs]==['original','redo']
            page.wait_for_function("[...document.querySelectorAll('[data-dd-results] video')].length===2&&[...document.querySelectorAll('[data-dd-results] video')].every(v=>v.videoWidth*v.videoHeight>=400000)")
            assert len({item['media_sha256'] for item in jobs})==2
            page.locator('[data-film-close]').click()
            page.locator('[data-film-open]').click()
            page.get_by_text('单句对白返修',exact=True).click()
            field('recover').click()
            expect(field('status')).to_contain_text('未重新生成')
            assert len(jobs)==2 and requests==['upload'] and not errors
            browser.close()
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture()
def editor():
    """Exercise the shipped UI with controlled async responses; real media is tested above."""
    modules = Path(__file__).resolve().parents[1]/'web'/'director'

    def serve(route):
        name = route.request.url.rsplit('/', 1)[-1]
        if re.fullmatch(r'[\w-]+\.mjs', name):
            route.fulfill(path=modules/name, content_type='text/javascript')
        else:
            route.fulfill(body='<div id="host"></div>', content_type='text/html')

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.route('**/*', serve)
        page.goto('http://127.0.0.1/')
        page.evaluate("""async()=>{
            const {createDialogueEditor}=await import('/dialogue_ui.mjs');
            const entry={shot_id:'a',version_id:'b',media_sha256:'c',in_frame:0,out_frame:96,name:'A'};
            const film={entries:[entry],id:'film',project_id:'test',sha256:'f'};
            window.takes=[];
            // Delay loadedmetadata until manually triggered in the seek test.
            Object.defineProperty(HTMLMediaElement.prototype,'src',{set(){}});
            const api=async(f,plan,id,body)=>{
                if(!id){
                    if(window.delay)await new Promise(resolve=>window.resumePlan=resolve);
                    return {sha256:'p',source_audio:{sample_rate:48000,channels:2},
                            cues_samples:body.cues.map(c=>({id:c.id,start_sample:96000,end_sample:144000}))};
                }
                if(body){
                    takes.push(id);
                    if(window.rejectTake)throw Object.assign(Error('候选未登记'),{status:400});
                }else window.recovered=id;
                return {source:entry,mode:'original',audio_first_time:{num:1,den:2},
                        audio_repair:{start_sample:96000,end_sample:144000,sample_rate:48000,role_id:'A'}};
            };
            const host=document.querySelector('#host');
            createDialogueEditor({host,film,api,player:document.createElement('video')}).showShot(0);
            for(const [start,text] of [[10,'第一句'],[60,'第二句']]){
                host.querySelector('[data-dd-start]').value=start;
                host.querySelector('[data-dd-end]').value=start+24;
                host.querySelector('[data-dd-text]').value=text;
                host.querySelector('[data-dd-add]').click();
            }
            host.querySelector('[data-dd-confirm]').click();
        }""")
        try:
            yield page
        finally:
            browser.close()


def test_switching_same_speaker_does_not_reuse_recording(editor):
    def field(name):
        return editor.locator(f'[data-dd-{name}]')

    editor.locator('[data-dd-run="original"]').click()
    expect(field('clock')).to_contain_text('48000')
    field('redo-role').select_option('A')
    field('redo-text').fill('仅第二句')
    field('file').set_input_files({'name': 'second.wav', 'mimeType': 'audio/wav', 'buffer': b'test'})
    field('fade').fill('50')
    field('offset').fill('100')
    field('line').select_option(index=1)
    assert field('file').evaluate('e=>e.files.length') == 0
    for name in ('offset', 'redo-role', 'redo-text'):
        expect(field(name)).to_have_value('')
    expect(field('fade')).to_have_value('0')
    expect(field('clock')).to_have_text('')


def test_late_plan_does_not_submit_removed_line(editor):
    editor.evaluate('window.delay=true')
    editor.locator('[data-dd-run="original"]').click()
    editor.locator('[data-dd-remove]').click()
    editor.evaluate('window.resumePlan()')
    assert editor.evaluate('takes') == []
    expect(editor.locator('[data-dd-clock]')).to_have_text('')


def test_failed_take_preserves_last_registered_request(editor):
    run = editor.locator('[data-dd-run="original"]')
    run.click()
    editor.evaluate('window.rejectTake=true')
    run.click()
    expect(editor.locator('[data-dd-status]')).to_contain_text('候选未登记')
    editor.locator('[data-dd-recover]').click()
    assert editor.evaluate('takes.length===2 && window.recovered===takes[0]')


def test_dialogue_seek_accounts_for_audio_origin(editor):
    editor.locator('[data-dd-run="original"]').click()
    seek = editor.locator('[data-dd-results] video').evaluate(
        "v=>{v.dispatchEvent(new Event('loadedmetadata'));return v.currentTime}")
    assert seek == pytest.approx(.5 + 96000 / 48000 - .35)
