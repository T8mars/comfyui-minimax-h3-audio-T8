import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const PLAN = "MiniMaxH3VideoOutpaintPlanT8";
const geometryKeys = ["aspect", "left", "top", "right", "bottom", "anchor_x", "anchor_y"];
const widget = (node, name) => node.widgets?.find(w => w.name === name);
const clamp = (x, high) => Math.max(0, Math.min(high, Math.round(x)));

// Same integer geometry as build_outpaint_plan; canvas thumbnails are never used for output dimensions.
export function sourcePlacement(sourceWidth, sourceHeight, settings) {
    const { aspect, left, top, right, bottom, anchor_x, anchor_y } = settings;
    const sw = sourceWidth, sh = sourceHeight;
    if (aspect === "custom") return { sw, sh, width: sw+left+right, height: sh+top+bottom, x: left, y: top };
    const [a,b] = aspect === "source" ? [sw,sh] : aspect.split(":").map(Number);
    if (!(a > 0 && b > 0)) throw Error("请选择有效画幅");
    const count = Math.max(Math.ceil(sw/a), Math.ceil(sh/b)), width = a*count, height = b*count;
    return { sw, sh, width, height, x:Math.floor((width-sw)*anchor_x), y:Math.floor((height-sh)*anchor_y) };
}

function upstream(node) {
    const index = node.inputs?.findIndex(i => i.name === "source_video");
    if (!(index >= 0)) return null;
    const input = node.getInputNode?.(index);
    if ((input?.comfyClass ?? input?.type) !== "LoadVideo") return null;
    const name = widget(input,"file")?.value ?? widget(input,"video")?.value;
    if (typeof name !== "string" || !name) return null;
    const parts = name.replaceAll("\\","/").split("/");
    if (parts.includes("..") || parts.includes("") || parts[0].includes(":")) return null;
    return api.apiURL("/view?"+new URLSearchParams({type:"input", filename:parts.pop(),subfolder:parts.join("/")}));
}

export function openPosition(node) {
    node._t8ClosePosition?.();
    const values = () => Object.fromEntries(geometryKeys.map(k => [k,widget(node,k)?.value]));
    const settings = values(), graph = node.graph, source = upstream(node);
    const d = document.createElement("dialog");
    d.style.cssText = "position:fixed;inset:0;margin:auto;max-width:94vw;max-height:92dvh;padding:18px;overflow:auto;border:1px solid #596778;border-radius:14px;color:#edf3fa;background:#171d26";
    d.innerHTML = `<strong style="font-size:17px">扩画定位 · 拖动原片</strong>
        <p>使用上游 LoadVideo，或在此选择同一原片做本地预览。不会上传、换源或运行采样。</p>
        <input aria-label="本地预览原片" type="file" accept="video/*">
        <label>输出画幅 <select aria-label="输出画幅"></select></label>
        <button data-center>居中</button>
        <canvas tabindex="0" aria-label="拖动调整原片位置，方向键微调" style="display:block;max-width:85vw;max-height:54dvh;margin:14px auto;cursor:move;touch-action:none"></canvas>
        <label>预览进度 <input type="range" min="0" max="1" step="0.001" value="0" style="width:60%"></label>
        <p role="status">请选择预览视频</p>
        <p>阴影区为待补画面。应用后用几何预览节点核对真实源尺寸及方向；不改音轨、时长或生成预算。</p>
        <button data-apply disabled>写入节点（不运行）</button> <button data-cancel>取消</button>`;
    document.body.append(d);
    const $ = s => d.querySelector(s), canvas = $("canvas"), context = canvas.getContext("2d");
    const select = $("select"), note = $("[role=status]"), apply = $("[data-apply]");
    for (const aspect of ["9:16","16:9","4:3","3:4","1:1","9:12","custom","source"])
        select.append(new Option(aspect==="custom"?"沿用自定边距":aspect==="source"?"原比例":aspect,aspect));
    select.value = settings.aspect;
    let video, url, box, drag;
    function dispose(){
        if (video) { video.onloadeddata = video.onerror = video.onseeked = null; video.removeAttribute("src"); video.load(); }
        if (url) URL.revokeObjectURL(url);
        url=null;
    }
    const close = () => {dispose(); d.remove(); if(node._t8ClosePosition===close) delete node._t8ClosePosition;};
    node._t8ClosePosition = close;
    d.onclose=close;
    $("[data-cancel]").onclick=()=>d.close();
    function paint() {
        if (!box) return;
        const {width,height,x,y,sw,sh} = box;
        const scale = Math.min(1060/width,640/height,1);
        canvas.width = Math.max(1,Math.round(width*scale));
        canvas.height = Math.max(1,Math.round(height*scale));
        context.scale(canvas.width/width,canvas.height/height);
        context.fillStyle = "#293c50"; context.fillRect(0,0,width,height);
        context.drawImage(video,x,y,sw,sh);
        context.strokeStyle = "#ffce7a";context.lineWidth = 2/scale;context.strokeRect(x,y,sw,sh);
        const margins=[x,y,width-sw-x,height-sh-y];
        note.textContent = `原片 ${sw} × ${sh} → 输出 ${width} × ${height} px　左 / 上 / 右 / 下：${margins.join(" / ")}`;
        apply.disabled = margins.some(v=>v<0||v>32768)||width*height>64000000;
        if (apply.disabled) note.textContent+=" · 超出扩画计划可用范围";
    }
    function reset() {
        if (!video?.videoWidth || video.readyState<2) return;
        box = sourcePlacement(video.videoWidth,video.videoHeight,{...settings,aspect:select.value});
        drag=null; paint();
    }
    function load(src,local=false) {
        dispose(); box=null;drag=null;apply.disabled=true;canvas.width=1;
        const current = video = document.createElement("video");
        current.muted=true;current.playsInline=true;current.preload="auto";
        note.textContent="正在读取首帧…";$("input[type=range]").value="0";
        current.onloadeddata=()=>{if(current===video)reset();};
        current.onseeked=()=>{if(current===video)paint();};
        current.onerror=()=>{if(current===video){apply.disabled=true;note.textContent="预览失败，请选择浏览器可读取的同一原片。";}};
        if(local)url=src;
        current.src=src;
    }
    $("input[type=file]").onchange=e=>{const file=e.target.files?.[0];if(file)load(URL.createObjectURL(file),true);};
    $("input[type=range]").oninput=e=>{if(Number.isFinite(video?.duration))video.currentTime=video.duration*Number(e.target.value);};
    select.onchange=reset;
    function move(x,y){
        if(!box)return;
        box.x=clamp(x,box.width-box.sw);box.y=clamp(y,box.height-box.sh);paint();
    }
    $("[data-center]").onclick=()=>{if(box)move(Math.floor((box.width-box.sw)/2),Math.floor((box.height-box.sh)/2));};
    function point(e) {
        const r=canvas.getBoundingClientRect();
        return [(e.clientX-r.left)*box.width/r.width,(e.clientY-r.top)*box.height/r.height];
    }
    canvas.onpointerdown=e=>{
        if(!box||e.button!==0||drag)return;
        const [x,y]=point(e);
        if(x<box.x||x>box.x+box.sw||y<box.y||y>box.y+box.sh)return;
        drag={id:e.pointerId,dx:x-box.x,dy:y-box.y};canvas.setPointerCapture(e.pointerId);
    };
    canvas.onpointermove=e=>{
        if(e.pointerId!==drag?.id)return;
        const [x,y]=point(e);move(x-drag.dx,y-drag.dy);
    };
    canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=e=>{if(drag?.id===e.pointerId)drag=null;};
    canvas.onkeydown=e=>{
        const delta={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[e.key];
        if(!delta||!box)return;
        e.preventDefault();e.stopPropagation();const step=e.shiftKey?16:1;move(box.x+delta[0]*step,box.y+delta[1]*step);
    };
    apply.onclick=()=>{
        if(!box||node.graph!==graph||source!==upstream(node)||JSON.stringify(values())!==JSON.stringify(settings)||
           geometryKeys.some(k=>!widget(node,k)||node.inputs?.some((slot,i)=>slot.name===k&&node.isInputConnected?.(i)))){
            note.textContent="上游或定位控件已变化，或使用了接线控制；未覆盖。";return;
        }
        const {width,height,sw,sh,x,y}=box;
        const anchor=(start,space)=>space?(start===space?1:(start+.5)/space):.5;
        // Half-pixel bias keeps floor(anchor * free_space) stable after a JSON round trip.
        const next=select.value==="custom"
            ? {aspect:"custom",left:x,top:y,right:width-sw-x,bottom:height-sh-y}
            : {aspect:select.value,left:0,top:0,right:0,bottom:0,anchor_x:anchor(x,width-sw),anchor_y:anchor(y,height-sh)};
        graph?.beforeChange?.();
        try{
            for(const [key,value] of Object.entries(next))widget(node,key).value=value;
            for(const [key,value] of Object.entries(next))widget(node,key).callback?.(value);
        }finally{graph?.afterChange?.();}
        node.setDirtyCanvas?.(true,true);d.close();
    };
    d.showModal();
    if(source)load(source);
}

app.registerExtension({
    name:"T8.H3.Outpaint.Position",
    beforeRegisterNodeDef(type,data){
        if(data.name!==PLAN)return;
        const old=type.prototype.onNodeCreated,removed=type.prototype.onRemoved;
        type.prototype.onNodeCreated=function(...args){
            const result=old?.apply(this,args);
            if(!this.widgets?.some(w=>w.name==="拖动原片定位（不运行）"))
                this.addWidget("button","拖动原片定位（不运行）",null,()=>openPosition(this),{serialize:false});
            return result;
        };
        type.prototype.onRemoved=function(...args){
            this._t8ClosePosition?.();return removed?.apply(this,args);
        };
    }
});
