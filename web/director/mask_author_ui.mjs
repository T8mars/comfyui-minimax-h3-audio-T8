import {createModalAccess} from './modal_ui.mjs';
import {directorUUID} from './session.mjs';

const MAX_TRACK_FRAMES=720;

export function createMaskAuthor({root,api}) {
    const dialog=document.createElement('dialog');dialog.className='o-modal w-mask-author';dialog.dataset.maskAuthor='';
    dialog.style.cssText='width:min(1050px,94vw);max-height:90dvh;overflow:auto';
    dialog.innerHTML=`<div class="o-row o-between"><h3>逐帧绘制遮罩</h3><button type="button" data-mask-close>关闭</button></div>
      <p>只编辑已采用版本的遮罩。手稿未画帧为空；不会改原片或声音。</p>
      <div class="o-row" style="display:flex;align-items:center;gap:8px;flex-wrap:wrap"><button type="button" data-mask-prev>上一帧</button><input data-mask-frame type="range" aria-label="源片帧" style="width:auto;min-width:100px;flex:1"><button type="button" data-mask-next>下一帧</button><button type="button" data-mask-retry hidden>重试当前帧</button><output data-mask-position></output></div>
      <div class="o-row"><button type="button" data-mask-tool="paint" aria-pressed="true">画笔</button><button type="button" data-mask-tool="erase" aria-pressed="false">擦除</button><label>画笔像素 <input data-mask-width type="number" min="1" value="16" step="1" style="width:6em"></label><button type="button" data-mask-undo>撤销</button><button type="button" data-mask-clear>本帧清空</button></div>
      <div data-mask-plane style="position:relative;margin:auto"><img data-mask-image alt="实际源帧" style="display:block;width:100%;height:100%"><canvas data-mask-canvas style="position:absolute;inset:0;width:100%;height:100%;touch-action:none;opacity:.45;cursor:crosshair"></canvas></div>
      <div class="o-row"><label>复制到源帧 <input data-mask-copy-start type="number" step="1" style="width:7em"></label><label>至（含） <input data-mask-copy-end type="number" step="1" style="width:7em"></label><button type="button" data-mask-copy>复制当前帧遮罩</button></div>
      <div class="o-row"><button type="button" data-mask-save>保存遮罩稿</button><button type="button" data-mask-export>保存并导出逐帧 MASK</button><a data-mask-download hidden download="frame-masks.zip">下载已保存的 MASK</a></div><div data-mask-status role="status"><div data-mask-preview-status></div><div data-mask-operation></div></div>
      <details data-mask-track><summary>将人工遮罩向前后传播</summary><p class="o-tip">先在范围内画至少一帧。绿色是光流建议，不会替换手稿；切镜后需重新标记。要擦改建议，请先用建议作本帧底稿。</p>
      <div class="o-grid"><label>从源帧<input data-mask-track-start type="number" step="1"></label><label>到源帧（含）<input data-mask-track-end type="number" step="1"></label>
      <label>光流模型<input data-mask-model list="t8-mask-flow-models" placeholder="选择本机 optical_flow 文件"><datalist id="t8-mask-flow-models"></datalist></label>
      <label>模型架构<select data-mask-model-type><option value="raft_small">RAFT Small</option><option value="raft_large">RAFT Large</option></select></label></div>
      <div class="o-row"><label>切镜阈值 <input data-mask-cut type="number" min="0.01" max="1" step="0.01" value="0.20" style="width:6em"></label><label>最低置信 <input data-mask-confidence type="number" min="0.01" max="1" step="0.01" value="0.30" style="width:6em"></label></div>
      <div class="o-row"><button type="button" data-mask-track-run>保存手稿并传播</button><button type="button" data-mask-track-load>读取上次建议</button><button type="button" data-mask-track-base disabled>用建议作本帧底稿</button><a data-mask-track-file hidden download="propagated-masks.zip">下载独立传播 MASK</a></div>
      <p data-mask-track-state role="status"></p><div class="o-row" data-mask-track-issues></div></details>`;
    root.append(dialog);const modal=createModalAccess(dialog,{root}),$=s=>dialog.querySelector(s),canvas=$('[data-mask-canvas]'),context=canvas.getContext('2d',{willReadFrequently:true});
    let film=null,index=0,authorId=null,draft=null,saved='',frame=0,tool='paint',undo=[],drag=null,serial=0,ready=false,busy=false,previewInFlight=false,pendingPreview=null,previewTimer=null;
    let track=null,shownMask=null,modelLoading=false,modelsReady=false;
    // A retry may clear a frame error, never an unrelated save rejection.
    const status=$('[data-mask-operation]'),previewStatus=$('[data-mask-preview-status]'),slider=$('[data-mask-frame]');
    const dirty=()=>draft&&JSON.stringify(draft)!==saved;
    function mayClose(){return !dialog.open||!dirty()||confirm('遮罩稿尚未保存。关闭后会丢失本次未保存绘制，仍要关闭？');}
    function close(){if(!mayClose())return false;serial++;ready=false;dialog.close();return true;}
    function changed(){status.textContent='遮罩稿已更改，尚未保存。';$('[data-mask-download]').hidden=true;updateSuggestion();}
    function snapshot(){undo.push([structuredClone(draft.strokes),structuredClone(draft.bases||{})]);}
    function restoreUndo(){const row=undo.pop();if(!row)return;draft.strokes=row[0];if(Object.keys(row[1]).length)draft.bases=row[1];else delete draft.bases;}
    function exactSource(entry){return JSON.stringify([entry.shot_id,entry.version_id,entry.media_sha256,entry.in_frame,entry.out_frame]);}
    function selectedMask(){
        const reference=draft?.bases?.[String(frame)];if(reference)return {...reference,fromTrack:false};
        if(!track?.current||track.author_sha256!==draft?.sha256||dirty()||Object.hasOwn(draft.strokes,String(frame)))return null;
        const row=track.frames.find(item=>item.frame===frame&&item.state==='propagated');
        return row?{run_id:track.id,png_sha256:row.png_sha256,fromTrack:true}:null;
    }
    async function updateSuggestion(){
        const choice=selectedMask(),ticket=serial,requested=frame,button=$('[data-mask-track-base]');
        button.disabled=true;
        if(!choice){if(shownMask){shownMask=null;draw();}return;}
        if(shownMask?.frame===frame&&shownMask?.run_id===choice.run_id){button.disabled=!choice.fromTrack;draw();return;}
        shownMask=null;draw();
        try{
            const response=await api.suggestion(film,index,authorId,choice.run_id,requested);
            if(!response||response.frame!==frame||response.run_id!==choice.run_id||ticket!==serial)return;
            const img=new Image();img.src=response.mask_url;await img.decode();
            const current=selectedMask();if(ticket!==serial||current?.run_id!==choice.run_id)return;
            if(img.width!==canvas.width||img.height!==canvas.height)throw Error('建议遮罩尺寸与源片不同');
            const buffer=document.createElement('canvas');buffer.width=img.width;buffer.height=img.height;
            const ctx=buffer.getContext('2d');ctx.drawImage(img,0,0);
            const pixels=ctx.getImageData(0,0,img.width,img.height);
            for(let i=0;i<pixels.data.length;i+=4){const value=pixels.data[i];pixels.data[i]=66;pixels.data[i+1]=233;pixels.data[i+2]=179;pixels.data[i+3]=value;}
            ctx.putImageData(pixels,0,0);shownMask={...choice,frame,buffer};button.disabled=!current.fromTrack;draw();
        }catch(error){if(ticket===serial)$('[data-mask-track-state]').textContent='未能读取建议帧：'+error.message;}
    }
    function presentTrack(value){
        track=value;const description=$('[data-mask-track-state]'),issues=$('[data-mask-track-issues]'),link=$('[data-mask-track-file]');
        issues.replaceChildren();link.hidden=true;
        if(!value){description.textContent='暂无已保存的传播建议。';updateSuggestion();return;}
        const segments=[];const names={low_confidence:'低置信待补画',cut_no_anchor:'切镜后无人工锚点'};
        for(const row of value.frames){if(!names[row.state])continue;const last=segments.at(-1);if(last?.state===row.state&&last.end+1===row.frame)last.end=row.frame;else segments.push({state:row.state,start:row.frame,end:row.frame});}
        for(const issue of segments){const jump=document.createElement('button');jump.type='button';jump.dataset.maskTrackJump=issue.start;jump.textContent=`${names[issue.state]} ${issue.start}–${issue.end}`;issues.append(jump);}
        description.textContent=`${value.current?'传播已完成':'上次建议属于旧手稿，不能直接覆盖'} · 人工 ${value.anchors.length} 帧 · 建议 ${value.frames.filter(row=>row.state==='propagated').length} 帧 · 切镜 ${value.scene_cuts.join('、')||'无'}`;
        link.href=value.downloadUrl;link.hidden=false;updateSuggestion();
    }
    $('[data-mask-track]').addEventListener('toggle',async()=>{
        if(!$('[data-mask-track]').open||modelsReady||modelLoading)return;
        modelLoading=true;
        try{const value=await api.models();const list=$('#t8-mask-flow-models');list.replaceChildren();for(const name of value.models){const option=document.createElement('option');option.value=name;list.append(option);}if(value.models.length===1&&!$('[data-mask-model]').value)$('[data-mask-model]').value=value.models[0];modelsReady=true;}
        catch(error){$('[data-mask-track-state]').textContent='无法读取光流模型：'+error.message;}finally{modelLoading=false;}
    });
    function draw(){
        context.clearRect(0,0,canvas.width,canvas.height);
        if(shownMask?.frame===frame&&selectedMask()?.run_id===shownMask.run_id)context.drawImage(shownMask.buffer,0,0);
        for(const stroke of draft?.strokes[String(frame)]||[]){
            context.globalCompositeOperation=stroke.tool==='erase'?'destination-out':'source-over';
            context.strokeStyle=context.fillStyle='#ff5045';context.lineWidth=stroke.width*Math.min(canvas.width,canvas.height);context.lineCap=context.lineJoin='round';
            if(stroke.points.length>1){context.beginPath();stroke.points.forEach(([x,y],i)=>i?context.lineTo(x*(canvas.width-1),y*(canvas.height-1)):context.moveTo(x*(canvas.width-1),y*(canvas.height-1)));context.stroke();}
            for(const [x,y] of stroke.points){context.beginPath();context.arc(x*(canvas.width-1),y*(canvas.height-1),context.lineWidth/2,0,2*Math.PI);context.fill();}
        }
        context.globalCompositeOperation='source-over';
    }
    const preview=$('[data-mask-image]'),retry=$('[data-mask-retry]');
    function clearPreview(){
        ready=false;previewStatus.textContent='';preview.onload=null;preview.onerror=null;
        preview.removeAttribute('src');preview.style.visibility='hidden';retry.hidden=true;
    }
    function failPreview(ticket,message){
        if(ticket!==serial||!dialog.open)return;
        clearPreview();canvas.setAttribute('aria-busy','false');
        retry.hidden=false;previewStatus.textContent='源帧未读取：'+message;
    }
    async function readLatest(){
        if(previewInFlight||busy||pendingPreview===null||!draft||!dialog.open)return;
        const selectedFrame=pendingPreview,selectedFilm=film,selectedIndex=index,source=draft.source,ticket=serial;
        pendingPreview=null;previewInFlight=ticket;
        try{const result=await api.frame(selectedFilm,selectedIndex,selectedFrame);if(ticket!==serial||!dialog.open)return;
            if(!result||result.frame!==frame||result.media_sha256!==source.media_sha256)throw Error('源片或项目已切换，未套用旧帧');
            if(typeof result.data_url!=='string'||!result.data_url.startsWith('data:image/'))throw Error('缺少预览图');
            preview.onload=()=>{
                if(ticket!==serial||!dialog.open)return;
                ready=true;preview.style.visibility='visible';canvas.setAttribute('aria-busy','false');draw();
            };
            preview.onerror=()=>failPreview(ticket,'预览图解码失败');
            preview.src=result.data_url;
        }catch(error){failPreview(ticket,error.message);}
        finally{
            // Coalesce scrubbing in one session. A late response from a
            // closed editor must not unlock another shot's pending request.
            if(previewInFlight===ticket){
                previewInFlight=false;
                if(pendingPreview!==null&&dialog.open)queueMicrotask(readLatest);
            }
        }
    }
    async function select(next){
        if(!draft||busy)return;
        const source=draft.source;if(!Number.isInteger(next)||next<source.in_frame||next>=source.out_frame)return;
        if(drag){restoreUndo();drag=null;}
        frame=next;slider.value=String(frame);$('[data-mask-position]').textContent=`源片第 ${frame} 帧 · ${(frame/source.fps).toFixed(3)} 秒`;
        clearPreview();canvas.setAttribute('aria-busy','true');shownMask=null;draw();serial++;updateSuggestion();
        pendingPreview=frame;clearTimeout(previewTimer);previewTimer=setTimeout(readLatest,80);
    }
    function point(event){const b=canvas.getBoundingClientRect();return [Math.max(0,Math.min(1,(event.clientX-b.left)/b.width)),Math.max(0,Math.min(1,(event.clientY-b.top)/b.height))];}
    function extendStroke(event){const next=point(event),last=drag.stroke.points.at(-1);if(next[0]!==last[0]||next[1]!==last[1])drag.stroke.points.push(next);}
    canvas.addEventListener('pointerdown',event=>{
        if(!ready||busy||drag||event.button!==0)return;const width=Number($('[data-mask-width]').value);if(!Number.isFinite(width)||width<=0){status.textContent='画笔像素必须为正数。';return;}
        snapshot();const stroke={tool,width:width/Math.min(canvas.width,canvas.height),points:[point(event)]};
        (draft.strokes[String(frame)]??=[]).push(stroke);drag={pointer:event.pointerId,stroke};canvas.setPointerCapture(event.pointerId);draw();event.preventDefault();
    });
    canvas.addEventListener('pointermove',event=>{if(drag?.pointer!==event.pointerId)return;extendStroke(event);draw();event.preventDefault();});
    canvas.addEventListener('pointerup',event=>{if(drag?.pointer!==event.pointerId)return;extendStroke(event);drag=null;canvas.releasePointerCapture(event.pointerId);draw();changed();});
    function cancelStroke(event){
        if(drag?.pointer!==event.pointerId)return;
        restoreUndo();drag=null;draw();
    }
    canvas.addEventListener('pointercancel',cancelStroke);
    canvas.addEventListener('lostpointercapture',cancelStroke);
    dialog.addEventListener('close',()=>{if(dialog.open)return;serial++;ready=false;drag=null;pendingPreview=null;clearTimeout(previewTimer);});
    slider.addEventListener('input',()=>select(Number(slider.value)));
    dialog.addEventListener('cancel',event=>{event.preventDefault();close();});
    async function save(){
        // Omitted bases mean "preserve" to older servers. Undoing the first
        // saved suggestion must explicitly send an empty map to remove it.
        const ticket=serial,body={...draft,bases:draft.bases??{}};
        const result=await api.save(film,index,authorId,body);
        if(ticket!==serial||!dialog.open)return false;
        if(!result)throw Error('项目已切换；当前稿件保留');
        if(result.id!==authorId||result.film_id!==film.id||result.project_id!==film.project_id||
           exactSource(result.source)!==exactSource(draft.source)||!result.sha256||
           (result.revision!==draft.revision+1&&(dirty()||result.revision!==draft.revision||result.sha256!==draft.sha256)))
            throw Error('遮罩保存回执不属于当前稿件或版本');
        draft=result;saved=JSON.stringify(draft);status.textContent='遮罩稿已保存，可重新打开继续编辑。';return true;
    }
    dialog.addEventListener('click',async event=>{
        const button=event.target.closest('button');if(!button)return;
        if(button.hasAttribute('data-mask-close')){close();return;}
        if(busy||drag)return;
        if(button.dataset.maskTool){tool=button.dataset.maskTool;dialog.querySelectorAll('[data-mask-tool]').forEach(x=>x.setAttribute('aria-pressed',String(x===button)));return;}
        if(!draft)return;
        if(button.dataset.maskTrackJump!==undefined){select(Number(button.dataset.maskTrackJump));return;}
        if(button.hasAttribute('data-mask-track-base')){
            const pick=selectedMask();if(!pick?.fromTrack||!shownMask||shownMask.frame!==frame)return;
            snapshot();draft.strokes[String(frame)]=[];(draft.bases??={})[String(frame)]={run_id:pick.run_id,png_sha256:pick.png_sha256};draw();changed();return;
        }
        if(button.hasAttribute('data-mask-track-run')||button.hasAttribute('data-mask-track-load')){
            busy=true;slider.disabled=true;const at=serial;const state=$('[data-mask-track-state]');
            try{
                if(button.hasAttribute('data-mask-track-load')){const loaded=await api.tracking(film,index,authorId);if(at===serial&&dialog.open)presentTrack(loaded);return;}
                const start=$('[data-mask-track-start]').valueAsNumber,end=$('[data-mask-track-end]').valueAsNumber,source=draft.source;
                const model_name=$('[data-mask-model]').value.trim(),model_type=$('[data-mask-model-type]').value;
                const minimum_confidence=$('[data-mask-confidence]').valueAsNumber,scene_cut_threshold=$('[data-mask-cut]').valueAsNumber;
                if(!model_name||!Number.isInteger(start)||!Number.isInteger(end)||start<source.in_frame||end>=source.out_frame||start>=end||end-start>=MAX_TRACK_FRAMES||
                    !Number.isFinite(minimum_confidence)||!Number.isFinite(scene_cut_threshold)||!$('[data-mask-cut]').reportValidity()||!$('[data-mask-confidence]').reportValidity())throw Error(`请选择本镜内 2–${MAX_TRACK_FRAMES} 帧、光流模型及有效阈值。`);
                if(!Object.keys(draft.strokes).some(key=>start<=Number(key)&&Number(key)<=end))throw Error('选区内至少画一帧人工遮罩。');
                if((dirty()||!draft.sha256)&&!await save())return;
                state.textContent='CPU 光流计算中；保留手稿和源片，不会启动视频采样。';
                const run=await api.tracking(film,index,authorId,directorUUID(),{author_sha256:draft.sha256,start,end,model_name,model_type,minimum_confidence,scene_cut_threshold});
                if(at===serial&&dialog.open)presentTrack(run);
            }catch(error){if(at===serial)state.textContent='传播未完成：'+error.message;}
            finally{if(at===serial){busy=false;slider.disabled=false;if(pendingPreview!==null)readLatest();}}
            return;
        }
        if(button.hasAttribute('data-mask-retry')){select(frame);return;}
        if(button.hasAttribute('data-mask-prev')){select(frame-1);return;}
        if(button.hasAttribute('data-mask-next')){select(frame+1);return;}
        if(button.hasAttribute('data-mask-clear')){snapshot();draft.strokes[String(frame)]=[];if(draft.bases)delete draft.bases[String(frame)];draw();changed();return;}
        if(button.hasAttribute('data-mask-undo')){if(undo.length){restoreUndo();draw();changed();}return;}
        if(button.hasAttribute('data-mask-copy')){
            const a=$('[data-mask-copy-start]').valueAsNumber,b=$('[data-mask-copy-end]').valueAsNumber,source=draft.source;
            if(!Number.isInteger(a)||!Number.isInteger(b)||a>b||a<source.in_frame||b>=source.out_frame){status.textContent='复制范围须在本镜已采用的整数帧范围内。';return;}
            if(draft.bases?.[String(frame)]){status.textContent='此帧以同帧传播建议为底稿，不能把该建议复制为其它源帧。';return;}
            if(!Object.hasOwn(draft.strokes,String(frame))){status.textContent='本帧没有人工遮罩。请先绘制，或明确清空本帧后再复制空遮罩。';return;}
            snapshot();const current=structuredClone(draft.strokes[String(frame)]);for(let i=a;i<=b;i++){draft.strokes[String(i)]=structuredClone(current);if(draft.bases)delete draft.bases[String(i)];}draw();changed();return;
        }
        if(button.hasAttribute('data-mask-save')||button.hasAttribute('data-mask-export')){
            const at=serial;busy=true;slider.disabled=true;
            try{if(await save()&&button.hasAttribute('data-mask-export')){const ticket=serial,url=await api.export(film,index,authorId);if(ticket===serial&&dialog.open&&url){const a=$('[data-mask-download]');a.href=url;a.hidden=false;status.textContent='逐帧 MASK 已导出。未画帧为空，原片与原声保留。';}}}
            catch(error){if(at===serial)status.textContent='未完成：'+error.message+'；当前绘制保留，没有自动重试。';}
            finally{if(at===serial){busy=false;slider.disabled=false;if(pendingPreview!==null)readLatest();}}
        }
    });
    return {mayClose,close,dispose(){serial++;dialog.remove();},async open(selected,selectedIndex){
        if(dialog.open&&!mayClose())return;film=selected;index=selectedIndex;ready=false;busy=true;draft=null;undo=[];drag=null;serial++;modal.show();status.textContent='读取该采用版本的遮罩稿…';
        // Reset prior media and downloads before requesting another shot.
        clearTimeout(previewTimer);pendingPreview=null;previewInFlight=false;slider.disabled=true;
        const download=$('[data-mask-download]');download.hidden=true;download.removeAttribute('href');
        $('[data-mask-position]').textContent='';$('[data-mask-track-base]').disabled=true;
        clearPreview();
        canvas.setAttribute('aria-busy','true');context.clearRect(0,0,canvas.width,canvas.height);
        track=null;shownMask=null;$('[data-mask-track]').open=false;$('[data-mask-track-file]').hidden=true;$('[data-mask-track-issues]').replaceChildren();$('[data-mask-track-state]').textContent='';
        const entry=selected.entries[selectedIndex],key='t8director.maskSource:'+selected.project_id+':'+exactSource(entry);
        authorId=null;
        try{const pointer=JSON.parse(localStorage.getItem(key)||'null');if(pointer?.film_id&&pointer?.author_id&&Number.isInteger(pointer.index)){film={id:pointer.film_id,project_id:selected.project_id};index=pointer.index;authorId=pointer.author_id;}else authorId=localStorage.getItem('t8director.maskAuthor:'+film.id+':'+index);}catch{/* local storage is optional */}
        if(!authorId)authorId=directorUUID();
        const ticket=serial;
        try{const result=await api.load(film,index,authorId);if(ticket!==serial||!dialog.open)return;if(!result||result.id!==authorId||result.film_id!==film.id||result.project_id!==film.project_id||exactSource(result.source)!==exactSource(entry))throw Error('项目或采用范围已切换');
            draft=result;saved=JSON.stringify(draft);const s=draft.source;canvas.width=s.width;canvas.height=s.height;
            try{localStorage.setItem(key,JSON.stringify({film_id:film.id,index,author_id:authorId}));}catch{/* save remains available */}
            $('[data-mask-plane]').style.cssText+=`;aspect-ratio:${s.width}/${s.height};width:min(100%,${50*s.width/s.height}dvh)`;
            slider.min=String(s.in_frame);slider.max=String(s.out_frame-1);slider.disabled=false;$('[data-mask-copy-start]').value=String(s.in_frame);$('[data-mask-copy-end]').value=String(s.in_frame);
            $('[data-mask-track-start]').value=String(s.in_frame);$('[data-mask-track-end]').value=String(Math.min(s.out_frame-1,s.in_frame+MAX_TRACK_FRAMES-1));
            busy=false;status.textContent='源帧载入后可绘制。遮挡帧请清空；复制后逐帧检查。';await select(s.in_frame);
        }catch(error){if(ticket===serial){status.textContent='无法打开遮罩稿：'+error.message;busy=false;canvas.setAttribute('aria-busy','false');}}
    }};
}
