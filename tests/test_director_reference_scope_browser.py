"""Isolated Chromium D02 editing and authoritative compiler preview."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import uuid

from playwright.sync_api import expect

from h3_audio_t8_pkg.director_routes import PREFIX
from test_director_d1 import asset
from test_director_external_browser import actual_browser, DRAFT
from test_director_external_routes import external_route, radar_routes
from test_director_radar_routes import dispatch
from test_h24_director_audio_bindings import _tone


def test_reference_scope_editor_persists_undo_reopen_and_real_compilation(external_route):
    store, output, source, original, handlers = external_route
    p = deepcopy(original['project'])
    image = asset(store,name='Red reference.png')
    voices=[_tone(store,419),_tone(store,877)]
    p['assets'].extend([image,*voices])
    p['doc']['sharedRefs']=[image['id']]
    first=p['doc']['shots'][0]
    first['simplePrompt']='Keep this shot. @image1'
    p['doc']['shots'].extend({**deepcopy(first),'id':str(uuid.uuid4()),'name':name} for name in ('Middle','Last'))
    ids=[s['id'] for s in p['doc']['shots']]
    p=store.save(p,p['revision'])
    with actual_browser((store,output,source,{**original,'project':p},handlers)) as (page,_,errors):
        previews=[]
        def preview(route):
            req=route.request.post_data_json
            with ThreadPoolExecutor(max_workers=1) as worker:
                code,data=worker.submit(dispatch,handlers[PREFIX+'/compile'],req).result(20)
            previews.append(data)
            route.fulfill(status=code,json=data)
        page.route('**/compile',preview)
        def act(selector):
            page.locator(selector).first.evaluate('el=>el.click()')
        act('[data-service="reference-scope"]')
        expect(page.locator('[data-ref-scope-form]')).to_be_visible()
        page.locator('[data-ref-scope-mode]').select_option('shots')
        page.locator(f'[data-ref-scope-shot="{ids[0]}"]').check()
        page.locator(f'[data-ref-scope-shot="{ids[2]}"]').check()
        page.locator('[data-ref-scope-form] button[type="submit"]').click()
        expect(page.locator('[data-ref-scope-form]')).not_to_be_visible()
        expected=[{'asset_id':image['id'],'shot_ids':[ids[0],ids[2]]}]
        assert page.evaluate(DRAFT)['doc']['referenceScope']==expected
        act('[data-action="undo"]')
        assert 'referenceScope' not in page.evaluate(DRAFT)['doc']
        act('[data-action="redo"]')
        assert page.evaluate(DRAFT)['doc']['referenceScope']==expected
        act('[data-service="reference-scope"]')
        page.locator('[data-ref-scope-mode]').select_option('frames')
        fields=page.locator('[data-ref-scope-frames]')
        fields.fill('0-96\n192-288')
        page.locator('[data-ref-scope-form] button[type="submit"]').click()
        page.locator('[data-service="save"]').click()
        expect(page.locator('[data-save]')).to_contain_text('已真实保存')
        server_scope=[{'asset_id':image['id'],'ranges':[[0,96],[192,288]]}]
        assert store.load(p['id'])['doc']['referenceScope']==server_scope
        page.reload(wait_until='networkidle')
        expect(page.locator('.o-shotbar [data-shot]')).to_have_count(3)
        page.locator(f'[data-shot="{ids[1]}"]').click()
        act('[data-action="check"]')
        scope=page.locator('[data-reference-scope-report]')
        expect(scope).to_contain_text('全片帧 [96, 192)')
        expect(scope).to_contain_text('本镜不生效')
        expect(page.locator('[data-reference-submission]')).to_contain_text('本镜未引用素材')
        assert previews[-1]['ready'] and previews[-1]['shots'][0]['source_drafts']['simple'].endswith('@image1')
        page.keyboard.press('Escape')
        for audio in voices:
            act('[data-action="library"]')
            page.locator(f'[data-library-asset="{audio["id"]}"]').get_by_role("button",name="作独立参考音").click()
            expect(page.locator('[data-library-grid]')).not_to_be_visible()
        updated=page.evaluate(DRAFT)['doc']['shots'][1]
        assert updated['sound']=='native' and updated['audio'] is None and updated['refs']==[a['id'] for a in voices]
        act('[data-action="check"]')
        expect(page.locator('[data-reference-submission]')).to_contain_text('877.wav')
        compiled=previews[-1]['shots'][0]
        assert [(a['asset_id'],a['role']) for a in compiled['media_map']]==[(a['id'],'ref_audio') for a in voices]
        assert compiled['delivery_audio']=='generated' and not errors


def test_ten_bit_keeps_source_precision_and_reports_browser_media_boundary(external_route,tmp_path):
    import json
    from test_dec09_d01_camera_e2e import make_phone
    camera=make_phone(external_route,ten_bit=True)
    store,output,source,original,_ = camera
    before=source.read_bytes()
    with actual_browser(camera) as (page,observed,_errors):
        page.locator('[data-external-take-open]').click()
        page.locator('[data-service="preview-external-conversion"]').click()
        expect(page.locator('[data-normalize-panel]')).to_contain_text('部分浏览器无法播放 10 位 H.264')
        page.locator('[data-normalize-rotation]').select_option('apply')
        page.locator('[data-normalize-audio]').select_option('1')
        page.locator('[data-service="register-normalized-take"]').click()
        expect(page.locator('[data-normalize-panel]')).not_to_be_visible(timeout=15000)
        post=next(body for method,path,body in observed if method=='POST' and path.endswith('/external-takes'))
        record=__import__('h3_audio_t8_pkg.director_external',fromlist=['external_results']).external_results(
            store,original['project']['id'],output)[0]
        assert record['external_take_id']==post['take_id'] and record['conversion']['output_depth']==10
        media=record['outputs']['external']['images'][0]
        evidence=page.evaluate("""async row=>{
            const v=document.createElement('video');
            v.muted=true;
            v.preload='auto';
            const url=new URL('/view',location.href);
            for(const field of ['filename','subfolder','type']) if(row[field])url.searchParams.set(field,row[field]);
            return await new Promise(resolve=>{
                const timer=setTimeout(()=>resolve({state:'timeout',ready:v.readyState}),8000);
                const finish=state=>{clearTimeout(timer);resolve({state,ready:v.readyState,error:v.error?.code||null,width:v.videoWidth,height:v.videoHeight})};
                v.addEventListener('loadeddata',()=>finish('decodable'),{once:true});
                v.addEventListener('error',()=>finish('unsupported'),{once:true});
                v.src=url.href; v.load();
            });
        }""",media)
        print('Hi10P headless Chromium:',json.dumps(evidence))
        assert evidence['state'] in {'decodable','unsupported'}, evidence
        if evidence['state']=='decodable':
            assert (evidence['width'],evidence['height'])==(512,1024)
        else:
            assert evidence['error'] in (3,4)
    assert source.read_bytes()==before


def test_real_audio_reference_checkbox_survives_save_and_reopen(external_route):
    from test_h24_director_audio_bindings import _video
    store, output, source, original, handlers = external_route
    p=deepcopy(original['project'])
    video=_video(store,'red',True)
    p['assets'].append(video)
    p['doc']['sharedRefs']=[video['id']]
    p=store.save(p,p['revision'])
    with actual_browser((store,output,source,{**original,'project':p},handlers)) as (page,_,errors):
        def open_scope():
            page.locator('[data-service="reference-scope"]').first.evaluate('el=>el.click()')
            expect(page.locator('[data-ref-audio-box]')).to_be_visible()
        open_scope()
        checks = page.locator('[data-ref-audio-shot]')
        expect(checks).to_be_checked()
        checks.uncheck()
        page.locator('[data-ref-scope-form] button[type="submit"]').click()
        expected=[dict(asset_id=video['id'],mute_audio_shots=[p['current']])]
        assert page.evaluate(DRAFT)['doc']['referenceScope']==expected
        page.locator('[data-service="save"]').click()
        expect(page.locator('[data-save]')).to_contain_text('已真实保存')
        assert store.load(p['id'])['doc']['referenceScope']==expected
        open_scope()
        expect(checks).not_to_be_checked()
        checks.check()
        page.locator('[data-ref-scope-form] button[type="submit"]').click()
        assert 'referenceScope' not in page.evaluate(DRAFT)['doc']
        assert not errors


def test_cast_browser_preview_and_reopen_without_relay(external_route):
    store, output, source, original, handlers = external_route
    p = deepcopy(original['project'])
    picture = asset(store,name='Face.png')
    voice = _tone(store,553)
    p["assets"].extend([picture,voice])
    p["doc"]["sharedRefs"] = [picture["id"]]
    p["doc"]["shots"][0].update(simplePrompt="ordinary @image1, voice @audio1 <Audio 1>",mode="refs")
    p=store.save(p,p['revision'])
    with actual_browser((store,output,source,{**original,'project':p},handlers)) as (page,_,_errors):
        def check(route):
            body = route.request.post_data_json
            with ThreadPoolExecutor(max_workers=1) as pool:
                code,data=pool.submit(dispatch,handlers[PREFIX+'/compile'],body).result(25)
            route.fulfill(status=code,json=data)
        page.route('**/compile',check)
        def open_editor():
            page.locator('[data-service="shot-cast"]').first.evaluate("el=>el.click()")
        open_editor()
        page.locator('[data-cast="name"]').fill('小林')
        page.locator('[data-cast="appearance"]').select_option('voice_only')
        page.locator('[data-cast="voice"]').select_option(voice['id'])
        page.locator('[data-cast="face"]').select_option(picture['id'])
        page.locator('[data-cast-preview]').click()
        expect(page.locator('[data-cast-note]')).to_contain_text('旁白不送图')
        expect(page.locator('[data-cast-note]')).to_contain_text('<Audio 1>')
        assert not page.evaluate(DRAFT)['doc']['shots'][0].get("castBindings")
        page.locator('[data-cast-form] button[type="submit"]').click()
        expect(page.locator('[data-cast-form]')).not_to_be_visible()
        shot = page.evaluate(DRAFT)['doc']['shots'][0]
        assert shot['castBindings'][0]['voice']==voice['id']
        assert shot['simplePrompt']=='ordinary @image1, voice @audio1 <Audio 1>'
        open_editor()
        expect(page.locator('[data-cast="name"]')).to_have_value('小林')
        expect(page.locator('[data-cast="face"]')).to_have_value(picture['id'])
