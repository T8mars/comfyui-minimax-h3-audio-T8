import {createModalAccess} from './modal_ui.mjs';

export function adjacentTransitionShots(doc, activeId, linked) {
    const index=doc.shots.findIndex(s=>s.id===activeId);
    if(index<0||index+1>=doc.shots.length||(linked&&index===0))return null;
    return [doc.shots[linked?index-1:index],doc.shots[index+1]];
}

function sourcesIssue(pair,sources){
    if(!pair||!Array.isArray(sources)||sources.length!==2||!sources.every((row,i)=>row?.shot_id===pair[i].id))return '左右镜或顺序已变化';
    for(const [index,shot] of pair.entries()){
        const row=sources[index];
        if(shot.adoptedResultId!==row.version_id)return '左右镜采用版本已变化';
        if((shot.filmTrim?.in_frame??0)!==row.in_frame||(shot.filmTrim?.out_frame??row.frames)!==row.out_frame)return '左右镜采用范围已变化';
    }
    return '';
}

export function transitionDraftIssue(doc,shot){
    const source=shot.transitionBinding;
    if(!source)return '';
    const issue=sourcesIssue(adjacentTransitionShots(doc,shot.id,true),source.sources);
    if(issue)return issue;
    return shot.mode!=='ends'||shot.first!==source.sources[0].asset_id||shot.last!==source.sources[1].asset_id?'首尾帧或画面模式已手动更改':'';
}

export function applyTransitionDraft(doc,activeId,result,makeShot,form={}){
    const index=doc.shots.findIndex(row=>row.id===activeId),current=doc.shots[index];
    const editing=!!current?.transitionBinding;
    const pair=adjacentTransitionShots(doc,activeId,editing);
    const issue=sourcesIssue(pair,result?.binding?.sources);
    if(issue)throw Error(issue+'，请重新取帧。');
    const [first,last]=result.assets||[];
    if(first?.kind!=='image'||last?.kind!=='image'||!result.binding.sources.every((row,i)=>row.asset_id===result.assets[i].id&&row.asset_sha256===result.assets[i].sha256))
        throw Error('首尾图片与冻结来源不匹配。');
    const next=structuredClone(doc);
    let shot;
    if(editing){
        shot=next.shots[index];
        const prior=shot.transitionBinding.sources;
        if(shot.first!==first.id||shot.last!==last.id||shot.mode!=='ends'||!Array.isArray(prior)||prior.length!==2||prior.some((row,i)=>
            ['shot_id','version_id','in_frame','out_frame','media_sha256'].some(key=>row?.[key]!==result.binding.sources[i][key]))){
            delete shot.adoptedResultId;
            delete shot.filmTrim;
        }
        shot.rev=(shot.rev||0)+1;
    }else{
        const duration=Number(form.duration),prompt=form.prompt?.trim();
        if(!prompt||!Number.isFinite(duration)||duration<=0)throw Error('请填写转场提示词和有效时长。');
        shot=makeShot(('过渡镜 · '+pair[0].name+' → '+pair[1].name).slice(0,200),'ends');
        shot.ownRatio=pair[0].ownRatio||pair[0].ratio||doc.ratio;
        shot.ratio=doc.sharedRatio?doc.ratio:shot.ownRatio;
        Object.assign(shot,{writingMode:'simple',simplePrompt:prompt,simpleInitialized:true,advancedInitialized:false,
                           autoDuration:false,duration,manualDuration:duration});
        next.shots.splice(index+1,0,shot);
    }
    Object.assign(shot,{mode:'ends',first:first.id,last:last.id,selected:first.id,
        tray:[...new Set([...(shot.tray||[]),first.id,last.id])],transitionBinding:structuredClone(result.binding)});
    return {doc:next,shotId:shot.id,assets:result.assets};
}

export function createTransitionEditor(root,ctx){
    const dialog=document.createElement('dialog');
    dialog.className='w-frame-dialog';dialog.dataset.transitionDialog='';
    dialog.innerHTML='<header class="o-row o-between"><h3>用两镜边界制作过渡镜</h3><button type="button" data-transition-close>关闭</button></header><p data-transition-status role="status"></p><div data-transition-endpoints class="w-transition-endpoints"></div><form data-transition-form><div data-transition-new><label>普通提示词<textarea required data-transition-prompt placeholder="描述怎样从左图自然过渡到右图，以及要生成的声音"></textarea></label><label>时长 / 秒 <input required data-transition-duration type="number" min="0.1" step="any" value="2"></label></div><p class="o-tip">只创建或更新本镜草稿；左右原镜、音轨和已保存版本保留。新镜默认由模型生成自己的声音，确认后再单独生成。</p><div class="o-row o-gap"><button data-transition-commit type="submit" disabled>插入过渡镜（可撤销）</button><button data-transition-unlink type="button" hidden>解除来源绑定（保留图片）</button></div></form>';
    root.append(dialog);
    const modal=createModalAccess(dialog,{root});
    const q=selector=>dialog.querySelector(selector),status=q('[data-transition-status]'),form=q('form');
    const commit=q('[data-transition-commit]'),endpoints=q('[data-transition-endpoints]');
    let epoch=0,snapshot,context,target,prepared;
    const live=ticket=>ticket===epoch&&dialog.open&&context===ctx.context()&&snapshot===ctx.snapshot();
    const close=()=>{epoch++;prepared=null;endpoints.replaceChildren();dialog.close();};
    q('[data-transition-close]').onclick=close;
    dialog.addEventListener('cancel',event=>{event.preventDefault();close();});
    async function open(){
        if(root.querySelector('dialog[open]')){ctx.notify('请先关闭当前编辑窗口。');return;}
        const ticket=++epoch,shot=ctx.shot(),editing=!!shot.transitionBinding;
        context=ctx.context();snapshot=ctx.snapshot();target=shot.id;prepared=null;
        commit.disabled=true;form.reset();endpoints.replaceChildren();
        q('[data-transition-new]').hidden=editing;
        q('[data-transition-prompt]').required=!editing;
        q('[data-transition-duration]').required=!editing;
        q('[data-transition-unlink]').hidden=!editing;
        commit.textContent=editing?'更新本镜来源（可撤销）':'插入过渡镜（可撤销）';
        status.textContent='正在核对左右采用版本与裁剪端点，不会提交生成…';
        modal.show();
        try{
            const result=await ctx.prepare(target);
            if(!live(ticket)){
                if(dialog.open&&ticket===epoch)status.textContent='草稿已变化，请关闭后重试；未写入镜头。';
                return;
            }
            if(!result)throw Error('当前草稿已变化，未插入过渡镜。');
            if(result.assets?.length!==2)throw Error('过渡镜预览失败：请重新提取左右两张端点图。');
            const figures=result.assets.map((asset,i)=>{
                const figure=document.createElement('figure'),image=document.createElement('img'),caption=document.createElement('figcaption');
                const side=i?'右镜采用首帧':'左镜采用末帧';
                image.src=asset.url;image.alt=side;
                caption.textContent=side+' · '+result.names[i]+' · 源帧 '+result.binding.sources[i].frame;
                figure.append(image,caption);return figure;
            });
            endpoints.replaceChildren(...figures);
            status.textContent='正在加载两张端点预览…';
            await Promise.all(Array.from(endpoints.querySelectorAll('img'),async image=>{
                try{await image.decode();}
                catch{throw Error(image.alt+'预览失败，请检查图片后关闭重试。');}
            }));
            if(!live(ticket)){
                if(dialog.open&&ticket===epoch)status.textContent='草稿已变化，请关闭后重试；未写入镜头。';
                return;
            }
            status.textContent=editing?'已固定两端。更新只改过渡镜；若来源不同，需要重新出片。':'已固定两端。请写明动作与声音，再插入独立新镜。';
            prepared=result;commit.disabled=false;
        }catch(error){if(live(ticket))status.textContent=error.message;}
    }
    form.onsubmit=event=>{
        event.preventDefault();
        if(!live(epoch)||!prepared){status.textContent='当前草稿已变化，请关闭后重试。';return;}
        try{ctx.apply(target,prepared,{prompt:q('[data-transition-prompt]').value,duration:q('[data-transition-duration]').value});close();}
        catch(error){status.textContent=error.message;}
    };
    q('[data-transition-unlink]').onclick=()=>{
        if(!live(epoch)){status.textContent='当前草稿已变化，请关闭后重试。';return;}
        ctx.unlink(target);close();
    };
    return {open};
}
