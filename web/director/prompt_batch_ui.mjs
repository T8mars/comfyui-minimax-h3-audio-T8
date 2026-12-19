import {createModalAccess} from './modal_ui.mjs';
import {planPromptBatch} from './prompt_batch.mjs';

const changeNames={add:'新增',change:'修改',clear:'清空',locked:'已锁定',ambiguous:'同名字段重复，需单独处理',inline_lock:'同一行含锁定字段，需单独处理',references:'素材指代发生变化，需单独处理',unchanged:'无变化'};
const applicable=new Set(['add','change','clear']);
const initialLocks='对白、台词、参考、素材、时间、时码、时间轴';
function element(tag,text){
    const el=document.createElement(tag);if(text!==undefined)el.textContent=text;return el;
}

export function createPromptBatchEditor(root,ctx){
    const dialog=element('dialog');dialog.className='w-prompt-batch-dialog';dialog.dataset.promptBatchDialog='';
    dialog.innerHTML='<header class="o-row o-between"><h3>批改镜头提示词</h3><button type="button" data-prompt-batch-close>关闭</button></header><p class="o-tip">按独立的「字段：内容」行批改，例如「灯光：冷色侧光」。不会改整镜事件、引用编号或采样设置。</p><fieldset><legend>目标镜头</legend><div class="w-prompt-batch-targets" data-prompt-batch-targets></div></fieldset><label>编辑哪份草稿<select data-prompt-batch-scope><option value="active">各镜正在使用的草稿</option><option value="simple">新手模式完整提示词</option><option value="advanced">高级模式整镜描述</option></select></label><label>锁定字段（用顿号隔开）<input data-prompt-batch-locks maxlength="1000"></label><fieldset><legend>指定要改的字段</legend><div data-prompt-batch-edits></div><button type="button" data-prompt-batch-add>＋ 添加字段</button></fieldset><button type="button" data-prompt-batch-preview>查看变更预览</button><p data-prompt-batch-status role="status"></p><section data-prompt-batch-result hidden><h4>勾选要应用的变更</h4><div class="w-prompt-batch-result" data-prompt-batch-rows></div><button type="button" data-prompt-batch-apply class="o-primary" disabled>应用勾选项（可一次撤销）</button></section>';
    root.append(dialog);const modal=createModalAccess(dialog,{root});
    const $=selector=>dialog.querySelector(selector),status=$('[data-prompt-batch-status]');
    let plan=null,owner=null;
    const preview=$('[data-prompt-batch-result]'),rows=$('[data-prompt-batch-rows]'),edits=$('[data-prompt-batch-edits]');
    const invalidate=()=>{plan=null;rows.replaceChildren();preview.hidden=true;$('[data-prompt-batch-apply]').disabled=true;};
    function addField(){
        const entry=element('div');entry.className='w-prompt-batch-edit';entry.dataset.promptBatchEdit='';
        entry.innerHTML='<label>字段名<input data-batch-edit-label type="text" maxlength="40" placeholder="例如：灯光"></label><label>操作<select data-batch-edit-mode><option value="set">填写／替换</option><option value="clear">清空内容</option></select></label><label>新内容<input data-batch-edit-value type="text" maxlength="4000"></label><button type="button" data-batch-edit-remove>删除此项</button>';
        edits.append(entry);return entry;
    }
    function open(){
        if(root.querySelector('dialog[open]')){ctx.notify('请先保存或关闭当前窗口，再批改提示词。');return;}
        const opener=document.activeElement,doc=ctx.doc();
        owner=ctx.context();invalidate();status.textContent='';edits.replaceChildren();addField();
        $('[data-prompt-batch-locks]').value=initialLocks;$('[data-prompt-batch-scope]').value='active';
        const targets=$('[data-prompt-batch-targets]');targets.replaceChildren();
        const selected=new Set(ctx.selected());
        if(!doc.shots.some(shot=>selected.has(shot.id)))selected.add(ctx.current());
        for(const [position,shot] of doc.shots.entries()){
            const label=element('label'),box=element('input');
            box.type='checkbox';box.dataset.promptBatchTarget=shot.id;box.checked=selected.has(shot.id);
            label.append(box,element('span','第 '+(position+1)+' 镜 · '+shot.name));targets.append(label);
        }
        modal.show(opener);$('[data-batch-edit-label]').focus();
    }
    const choices=()=>[...rows.querySelectorAll('[data-batch-accept]:checked')].map(el=>el.value);
    function draw(){
        const columns={simplePrompt:'新手提示词',prompt:'高级整镜'};
        for(const item of plan.rows){
            const row=element('article'),head=element('label'),tag=element('input');
            row.dataset.promptBatchRow=item.state;
            tag.type='checkbox';tag.value=item.id;tag.dataset.batchAccept='';tag.disabled=!applicable.has(item.state);
            const label='第 '+item.shotNumber+' 镜 · '+item.shotName+' · '+columns[item.field]+' · '+item.label+' · '+changeNames[item.state];
            head.append(tag,element('strong',label));row.append(head);
            if(item.before!==null||item.after!==null){
                const comparison=element('div');comparison.className='w-prompt-batch-compare';
                for(const [name,value] of [['当前',item.before],['拟应用',item.after]]){
                    const cell=element('div');cell.append(element('small',name),element('pre',value===null?'未设置':value||'（空）'));comparison.append(cell);
                }
                row.append(comparison);
            }
            rows.append(row);
        }
        preview.hidden=false;const count=plan.rows.filter(item=>applicable.has(item.state)).length;
        status.textContent=count?'已预览 '+count+' 项变更。只会应用你勾选的行。':'没有可应用的变更；歧义、锁定与素材冲突的行不会写入。';
        preview.scrollIntoView({block:'nearest'});
    }
    function generatePreview(){
        invalidate();
        const shotIds=[...dialog.querySelectorAll('[data-prompt-batch-target]:checked')].map(box=>box.dataset.promptBatchTarget);
        const items=[...edits.children].map(el=>{
            const mode=el.querySelector('[data-batch-edit-mode]').value;
            return {mode,label:el.querySelector('[data-batch-edit-label]').value.trim(),value:mode==='clear'?'':el.querySelector('[data-batch-edit-value]').value};
        });
        const locks=$('[data-prompt-batch-locks]').value.split(/[、，,；;]/).map(value=>value.trim()).filter(Boolean);
        plan=planPromptBatch({doc:ctx.doc(),shotIds,scope:$('[data-prompt-batch-scope]').value,edits:items,locks});
        draw();
    }
    dialog.addEventListener('input',event=>{
        if(event.target.matches('[data-batch-accept]')){$('[data-prompt-batch-apply]').disabled=choices().length===0;return;}
        if(event.target.matches('[data-batch-edit-mode]'))event.target.closest('[data-prompt-batch-edit]').querySelector('[data-batch-edit-value]').disabled=event.target.value==='clear';
        if(plan){invalidate();status.textContent='编辑条件已修改，请重新预览。';}
    });
    dialog.addEventListener('click',event=>{
        const b=event.target.closest('button');if(!b||b.disabled)return;
        if(b.hasAttribute('data-prompt-batch-close')){dialog.close();return;}
        if(owner!==ctx.context()){dialog.close();ctx.notify('工程已切换，未应用旧变更。');return;}
        try{
            if(b.hasAttribute('data-prompt-batch-add')){
                if(edits.children.length>=30)throw Error('一次最多配置 30 个字段。');
                invalidate();addField().querySelector('input').focus();
            }else if(b.hasAttribute('data-batch-edit-remove')){
                invalidate();b.closest('[data-prompt-batch-edit]').remove();if(!edits.children.length)addField();
            }else if(b.hasAttribute('data-prompt-batch-preview'))generatePreview();
            else if(b.hasAttribute('data-prompt-batch-apply')){
                if(!plan)throw Error('请重新预览后应用。');
                ctx.apply(plan,choices());dialog.close();
            }
        }catch(error){status.textContent=error.message;}
    });
    dialog.addEventListener('close',()=>{if(!dialog.open){owner=null;invalidate();}});
    return {open};
}
