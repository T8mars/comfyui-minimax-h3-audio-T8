from pathlib import Path
import subprocess
from playwright.sync_api import sync_playwright, expect

from h3_audio_t8_pkg.video_outpaint_plan import build_outpaint_plan


def test_headless_drag_matches_exported_plan(tmp_path):
    clip = tmp_path / "原片.webm"
    subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i","color=c=red:s=288x512:r=24:d=1",
                    "-c:v","libvpx","-threads","1",str(clip)], check=True)
    module = (Path(__file__).parents[1]/"web"/"outpaint_position.js").read_text(encoding="utf8")
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True)
        try:
            page=browser.new_page(viewport={"width":1280,"height":850})
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            def dispatch(route):
                name=route.request.url.rsplit("/",1)[-1]
                if not name:
                    return route.fulfill(content_type="text/html",body="<body></body>")
                source={"app.js":"export const app={registerExtension(e){window.ext=e}}",
                        "api.js":"export const api={}", "position.js":module}[name]
                return route.fulfill(content_type="text/javascript", body=source)
            page.route("http://j20.test/**",dispatch)
            page.goto("http://j20.test/")
            page.evaluate("""async () => {
                await import('/extensions/t8/position.js');
                class Node { addWidget(type,name,v,callback){this.open=callback} }
                ext.beforeRegisterNodeDef(Node,{name:'MiniMaxH3VideoOutpaintPlanT8'});
                const node=window.node=new Node();
                node.widgets=Object.entries({left:0,top:0,right:0,bottom:0,anchor_x:.5,anchor_y:.5,aspect:'16:9'})
                   .map(([name,value])=>({name,value}));
                node.onNodeCreated();node.open();
            }""")
            page.locator("input[type=file]").set_input_files(clip)
            expect(page.locator("[data-apply]")).to_be_enabled()
            canvas=page.locator("canvas")
            r=canvas.bounding_box()
            center=r["x"]+r["width"]/2
            y=r["y"]+r["height"]/2
            initial=page.locator("[role=status]").text_content()
            page.mouse.move(center,y)
            page.mouse.down()
            page.mouse.move(center+100,y,steps=4)
            label=page.locator("[role=status]").text_content()
            assert initial!=label
            page.mouse.up()
            page.locator("[data-apply]").click()
            params=page.evaluate("Object.fromEntries(node.widgets.map(w=>[w.name,w.value]))")
            plan=build_outpaint_plan(source_sha256="d"*64,width=288,height=512,frame_count=24,**params)
            assert " / ".join(map(str,plan["output"]["margins"])) in label
            assert plan["output"]["margins"][0] > plan["output"]["margins"][2]
            assert not errors
        finally:
            browser.close()
