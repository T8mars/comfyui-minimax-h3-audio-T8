"""Owned Chromium + actual local RAFT on a native 896×512 frozen shot."""
from functools import partial
from http.server import SimpleHTTPRequestHandler
import os
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import expect, sync_playwright

from director_static_server import DirectorStaticServer
from h3_audio_t8_pkg import director_mask_author as author, director_mask_tracking as tracking
from h3_audio_t8_pkg.director_film import film_media, prepare_film
from test_director_mask_tracking import tracking_fixture


def test_tracking_overlay_correct_reopen_and_cut_in_actual_chromium(tmp_path,monkeypatch):
    path=os.environ.get('T8_D11_MODEL')
    if not path:
        pytest.skip('set T8_D11_MODEL to run the local RAFT integration')
    import folder_paths
    monkeypatch.setattr(folder_paths,'get_full_path_or_raise',lambda kind,name:path)
    store,project,film,ids,_=tracking_fixture(tmp_path)
    errors,films,requests=[],[],[]
    records=[]
    for shot in project['doc']['shots']:
        records.append({'shot_id':shot['id'],'prompt_id':shot['adoptedResultId'],'state':'success',
                        'outputs':{'save':{'images':[{'filename':'motion.mp4','type':'output'}]}}})
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self,*_args):pass
        def guess_type(self,name):return 'text/javascript' if name.endswith('.mjs') else super().guess_type(name)
    modules=Path(__file__).resolve().parents[1]/'web'/'director'
    http=DirectorStaticServer(('127.0.0.1',0),partial(Quiet,directory=str(modules)))
    Thread(target=http.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True)
            page=browser.new_page(viewport={'width':1440,'height':900})
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.route('**/models',lambda route:route.fulfill(json={}))
            page.route('**/mask-propagation/models',lambda route:route.fulfill(json={'models':['local-raft'],'architectures':['raft_small']}))
            page.route('**/results/**',lambda route:route.fulfill(json={'results':records}))
            page.route('**/generate',lambda route:(requests.append('generate'),route.fulfill(json={})))
            def prepare(route):
                value=prepare_film(store,route.request.post_data_json['project'],records,tmp_path/'output')
                films.append(value)
                route.fulfill(json=value)
            page.route('**/films/prepare',prepare)
            def media(route):
                owner,fid,_,index=urlsplit(route.request.url).path.split('/')[-4:]
                route.fulfill(content_type='video/mp4',body=film_media(store,owner,fid,int(index)).read_bytes())
            page.route('**/films/*/*/media/*',media)
            def mask_route(route):
                pieces=urlsplit(route.request.url).path.split('/films/',1)[1].split('/')
                owner,fid,kind,pos,*rest=pieces
                if kind=='mask-frames':
                    data=author.preview_frame(store,owner,fid,int(pos),int(rest[0]))
                else:
                    uid,*segments=rest
                    args=store,owner,fid,int(pos),uid
                    if not segments:
                        data=(author.save_author(*args,route.request.post_data_json) if route.request.method=='POST'
                              else author.load_author(*args))
                    elif len(segments)==1:
                        data=tracking.latest(*args)
                    elif len(segments)==2:
                        data=tracking.propagate(*args,segments[1],route.request.post_data_json)
                    else:
                        data=tracking.suggestion(*args,segments[1],int(segments[3]))
                route.fulfill(json=data)
            page.route('**/films/*/*/masks/**',mask_route)
            page.route('**/films/*/*/mask-frames/**',mask_route)
            page.goto(f'http://127.0.0.1:{http.server_port}/index.html',wait_until='networkidle')
            page.evaluate('''([project,film,uid])=>{
                const e=film.entries[0],sig=JSON.stringify([e.shot_id,e.version_id,e.media_sha256,e.in_frame,e.out_frame]);
                localStorage.setItem('t8director.maskSource:'+film.project_id+':'+sig,JSON.stringify({film_id:film.id,index:0,author_id:uid}));
                window.postMessage({type:'t8-director:init',project},location.origin);
            }''',[project,film,ids[3]])
            expect(page.locator('.o-shotbar [data-shot]')).to_have_count(2)
            page.locator('[data-film-open]').click()
            page.wait_for_function("document.querySelector('.w-film-player')?.videoWidth*document.querySelector('.w-film-player')?.videoHeight>=400000")
            page.locator('[data-film-mask]').click()
            canvas=page.locator('[data-mask-canvas]')
            expect(canvas).to_have_attribute('aria-busy','false')
            page.locator('[data-mask-track] summary').click()
            expect(page.locator('[data-mask-model]')).to_have_value('local-raft')
            page.locator('[data-mask-track-run]').click()
            expect(page.locator('[data-mask-track-state]')).to_contain_text('传播已完成',timeout=40_000)
            expect(page.locator('[data-mask-track-issues]')).to_contain_text('切镜后无人工锚点 17–21')
            expect(page.locator('[data-mask-track-issues]')).to_contain_text('低置信待补画')
            start_tracking_id=tracking.latest(store,*ids)['run']['id']
            page.locator('[data-mask-frame]').evaluate("e=>{e.value='2';e.dispatchEvent(new Event('input',{bubbles:true}));}")
            expect(canvas).to_have_attribute('aria-busy','false')
            expect(page.locator('[data-mask-track-base]')).to_be_enabled()
            page.locator('[data-mask-track-base]').click()
            page.locator('[data-mask-tool="erase"]').click()
            canvas.scroll_into_view_if_needed()
            box=canvas.bounding_box()
            page.mouse.click(box['x']+.337*box['width'],box['y']+.49*box['height'])
            page.locator('[data-mask-save]').click()
            expect(page.locator('[data-mask-status]')).to_contain_text('已保存')
            edited=author.load_author(store,*ids)
            assert edited['bases']['2']['run_id']==start_tracking_id and edited['strokes']['2'][0]['tool']=='erase'
            page.locator('[data-mask-close]').click()
            page.locator('[data-film-close]').click()
            page.locator('[data-film-open]').click()
            page.locator('[data-film-mask]').click()
            expect(canvas).to_have_attribute('aria-busy','false')
            assert len(films)==2 and films[0]['id']!=films[1]['id']
            page.locator('[data-mask-track] summary').click()
            page.locator('[data-mask-track-load]').click()
            expect(page.locator('[data-mask-track-state]')).to_contain_text('属于旧手稿')
            page.locator('[data-mask-track-run]').click()
            expect(page.locator('[data-mask-track-state]')).to_contain_text('传播已完成',timeout=40_000)
            assert tracking.latest(store,*ids)['run']['anchors']==[2,4,14] and not requests and not errors
            browser.close()
    finally:
        http.shutdown()
        http.server_close()
