const schema='t8.director.caption_words.v1';
const int=(n,a,b)=>Number.isSafeInteger(n)&&n>=a&&n<=b;
const text=(value,limit)=>typeof value==='string'&&value.length<=limit&&!value.includes('\0');

export function validateWordReview(track){
    const r=track.word_review;
    if(r===undefined)return;
    if(r?.schema!==schema||!['cue_draft','word_review'].includes(r.mode)||track.source.kind!=='recognized_audio'||track.clock.rate!==16000||track.clock.unit!=='samples'||!int(r.samples,1,Number.MAX_SAFE_INTEGER)||!Array.isArray(r.words)||r.words.length>30000||!Array.isArray(r.translations)||r.translations.length>4096)throw Error('逐词稿必须绑定实际识别的 16kHz 源音轨。');
    let previous=-1;
    const ids=new Map();
    r.words.forEach((w,i)=>{
        if(!int(w?.id,-Number.MAX_SAFE_INTEGER,Number.MAX_SAFE_INTEGER)||ids.has(w.id)||!int(w.start,0,r.samples-1)||!int(w.end,w.start+1,r.samples)||!text(w.text,1024)||!text(w.speaker,48)||/[\r\n]/.test(w.speaker))throw Error('逐词起止、身份或说话人无效。');
        if(w.source===null){if(w.id>=0)throw Error('手动补录词不能冒充识别词。');}
        else{
            if(w.id<=previous||!int(w.source?.start,0,r.samples-1)||!int(w.source?.end,w.source.start+1,Number.MAX_SAFE_INTEGER)||!int(w.source?.group,0,Number.MAX_SAFE_INTEGER)||typeof w.source?.join_left!=='boolean'||!text(w.source.text,1024))throw Error('原始词记录不完整或顺序失真。');
            previous=w.id;
        }
        ids.set(w.id,i);
    });
    const used=new Set();
    for(const row of r.translations){
        const key=row?.first+':'+row?.last;
        if(!ids.has(row?.first)||!ids.has(row?.last)||ids.get(row.first)>ids.get(row.last)||used.has(key)||!text(row.text,4000)||!row.text.trim())throw Error('译文必须绑定一段有序的源词，且同一个区间只能有一条。');
        used.add(key);
    }
}

export function createWordReview(host,{track:current,update,notify}){
    host.innerHTML='<summary>逐词校订与译文</summary><p class="o-tip">原始识别记录只读。说话人由你标记，不自动辨认。译文按源词范围填写，不改原句，也不烧录到视频。</p><p data-word-empty>当前镜头还没有可校订的识别词；可先识别实际音轨。</p><div data-word-controls hidden><label class="o-check"><input type="checkbox" data-word-mode>用逐词校订稿生成原文；不覆盖原分句稿</label><div class="o-row"><button type="button" data-word-prev>上一个词</button><label>第几个词<input data-word-position type="number" min="1" step="1"></label><button type="button" data-word-next>下一个词</button></div><p data-word-original></p><div class="o-grid"><label>校订入点（样本）<input data-word-start type="number" min="0" step="1"></label><label>校订出点（样本，不含）<input data-word-end type="number" min="1" step="1"></label><label>说话人（手动）<input data-word-speaker maxlength="48"></label></div><label>词文字<textarea data-word-text rows="2" maxlength="1024"></textarea></label><div class="o-row"><button type="button" data-word-apply>应用此词修改</button><button type="button" data-word-cancel>取消此词未应用修改</button></div><hr><h4>译文轨（单独导出）</h4><div class="o-grid"><label>从第几个词<input data-word-first type="number" min="1" step="1"></label><label>到第几个词（含）<input data-word-last type="number" min="1" step="1"></label></div><p data-word-reference></p><label>此词区间的译文<textarea data-word-translation rows="2" maxlength="4000"></textarea></label><div class="o-row"><button type="button" data-word-translation-apply>应用译文</button><button type="button" data-word-translation-cancel>取消译文未应用修改</button></div><ol data-word-translations></ol></div>';
    const $=name=>host.querySelector('[data-word-'+name+']');
    $('cancel').insertAdjacentHTML('afterend','<button type="button" data-word-insert>在此词后补录</button><button type="button" data-word-delete-manual>删除本条补录</button>');
    let active=null,pos=0,wordDirty=false,translationDirty=false,busy=false,range=null;
    const currentReview=()=>current()?.word_review;
    const say=message=>notify(message);
    function snapshot(){return structuredClone(currentReview());}
    function pending(){return wordDirty||translationDirty;}
    function renderRef(){
        const r=currentReview();if(!r)return;
        const a=$('first').valueAsNumber-1,b=$('last').valueAsNumber-1;
        if(!int(a,0,r.words.length-1)||!int(b,a,r.words.length-1)){$('reference').textContent='请输入有效源词区间。';return;}
        const words=r.words.slice(a,b+1);
        const ref=words.map(w=>w.text).join(' ').slice(0,240);
        const start=Math.min(...words.map(w=>w.start)),end=Math.max(...words.map(w=>w.end));
        $('reference').textContent=`源词 ${a+1}–${b+1} · ${(start/16000).toFixed(3)}–${(end/16000).toFixed(3)} 秒：${ref}`;
    }
    function loadRange(a,b){
        const r=currentReview();
        if(!r?.words[a]||!r?.words[b])return;
        range=[a,b];$('first').value=a+1;$('last').value=b+1;
        $('translation').value=r.translations.find(t=>t.first===r.words[a].id&&t.last===r.words[b].id)?.text??'';
        translationDirty=false;renderRef();
    }
    function sync(){
        host.querySelectorAll('input,textarea,button').forEach(n=>n.disabled=busy);
        const r=currentReview();if(!r?.words.length)return;
        $('prev').disabled=busy||pos===0;$('next').disabled=busy||pos===r.words.length-1;
        $('delete-manual').disabled=busy||r.words[pos].source!==null;
    }
    function render(){
        const track=current(),r=track?.word_review;
        if(active!==track?.shot_id){active=track?.shot_id??null;pos=0;range=null;wordDirty=false;translationDirty=false;}
        const show=!!r?.words.length;$('controls').hidden=!show;$('empty').hidden=show;
        if(!show){sync();return;}
        pos=Math.min(pos,r.words.length-1);
        const w=r.words[pos];
        $('mode').checked=r.mode==='word_review';
        for(const field of ['position','first','last'])$(field).max=r.words.length;
        if(!wordDirty){
            $('position').value=pos+1;
            $('original').textContent=w.source?`原始词 #${w.id} · [${w.source.start}, ${w.source.end}) 样本 · ${w.source.text}`:'手动补录 · 没有原始识别时码';
            $('start').max=r.samples-1;$('end').max=r.samples;
            $('start').value=w.start;$('end').value=w.end;$('text').value=w.text;$('speaker').value=w.speaker;
        }
        if(!range){let a=pos,b=pos;if(w.source){while(a>0&&r.words[a-1].source?.group===w.source.group)a--;while(b<r.words.length-1&&r.words[b+1].source?.group===w.source.group)b++;}loadRange(a,b);}
        else if(!translationDirty)loadRange(...range);else renderRef();
        const list=$('translations'),index=new Map(r.words.map((word,i)=>[word.id,i]));list.replaceChildren();
        r.translations.forEach((t,i)=>{
            const item=document.createElement('li'),label=document.createElement('span'),edit=document.createElement('button'),remove=document.createElement('button');
            label.textContent=`词 ${index.get(t.first)+1}–${index.get(t.last)+1} · ${t.text}`;
            edit.type=remove.type='button';edit.textContent='编辑译文';edit.dataset.wordEdit=String(i);remove.textContent='删除译文';remove.dataset.wordRemove=String(i);
            item.append(label,edit,remove);list.append(item);
        });
        sync();
    }
    function navigate(i){
        const r=currentReview();
        if(!int(i,0,r.words.length-1)||wordDirty){$('position').value=pos+1;say(wordDirty?'请先应用或取消当前词修改。':'词序号超出范围。');return;}
        pos=i;render();
    }
    function apply(next){update(next);render();}
    host.addEventListener('input',e=>{
        if([$('start'),$('end'),$('text'),$('speaker')].includes(e.target))wordDirty=true;
        if(e.target===$('translation'))translationDirty=true;
        if(e.target===$('first')||e.target===$('last'))renderRef();
    });
    host.addEventListener('change',e=>{
        if(busy||!currentReview()?.words.length)return;
        e.stopPropagation();
        if(e.target===$('position'))navigate($('position').valueAsNumber-1);
        if(e.target===$('mode')){const next=snapshot();next.mode=e.target.checked?'word_review':'cue_draft';apply(next);}
        if(e.target===$('first')||e.target===$('last')){
            const a=$('first').valueAsNumber-1,b=$('last').valueAsNumber-1;
            if(!int(a,0,currentReview().words.length-1)||!int(b,a,currentReview().words.length-1))return;
            if(translationDirty){range=[a,b];renderRef();}else loadRange(a,b);
        }
    });
    host.addEventListener('click',e=>{
        const b=e.target.closest('button');if(!b)return;e.stopPropagation();
        const r=currentReview();if(busy||!r?.words.length)return;
        try{
            if(b===$('prev'))navigate(pos-1);
            else if(b===$('next'))navigate(pos+1);
            else if(b===$('cancel')){wordDirty=false;render();}
            else if(b===$('insert')||b===$('delete-manual')){
                if(pending())throw Error('请先应用或取消正在编辑的词和译文。');
                const next=snapshot(),w=next.words[pos];
                if(b===$('insert')){
                    const id=Math.min(0,...next.words.map(item=>item.id))-1,start=Math.min(w.end,next.samples-1);
                    next.words.splice(pos+1,0,{id,source:null,start,end:Math.min(next.samples,start+1600),text:'',speaker:w.speaker});
                    validateWordReview({...current(),word_review:next});pos++;range=null;next.mode='word_review';apply(next);$('text').focus();
                }else{
                    if(w.source!==null)throw Error('不能删除原始词；可清空显示文字保留原始记录。');
                    if(next.translations.some(t=>t.first===w.id||t.last===w.id))throw Error('该补录词是译文的边界，请先调整或删除对应译文。');
                    next.words.splice(pos,1);pos=Math.max(0,pos-1);range=null;apply(next);
                }
            }
            else if(b===$('apply')){
                const next=snapshot(),w=next.words[pos];
                w.start=$('start').valueAsNumber;w.end=$('end').valueAsNumber;w.text=$('text').value;w.speaker=$('speaker').value.trim();
                next.mode='word_review';validateWordReview({...current(),word_review:next});wordDirty=false;apply(next);
            }else if(b===$('translation-apply')){
                const next=snapshot(),a=$('first').valueAsNumber-1,z=$('last').valueAsNumber-1;
                if(!int(a,0,r.words.length-1)||!int(z,a,r.words.length-1))throw Error('请输入有效源词区间。');
                const row={first:r.words[a].id,last:r.words[z].id,text:$('translation').value};
                const at=next.translations.findIndex(t=>t.first===row.first&&t.last===row.last);
                if(at<0)next.translations.push(row);else next.translations[at]=row;
                validateWordReview({...current(),word_review:next});range=[a,z];translationDirty=false;apply(next);
            }else if(b===$('translation-cancel')){translationDirty=false;if(range)loadRange(...range);}
            else if(b.dataset.wordEdit!==undefined){
                if(translationDirty){say('请先应用或取消未提交的译文。');return;}
                const row=r.translations[Number(b.dataset.wordEdit)];
                loadRange(r.words.findIndex(w=>w.id===row.first),r.words.findIndex(w=>w.id===row.last));$('translation').focus();
            }else if(b.dataset.wordRemove!==undefined){
                if(translationDirty){say('请先应用或取消未提交的译文。');return;}
                const next=snapshot();next.translations.splice(Number(b.dataset.wordRemove),1);apply(next);
            }
        }catch(error){say(error.message);}
    });
    return {render,pending,reset(){active=null;pos=0;range=null;wordDirty=translationDirty=false;render();},busy(value){busy=value;sync();}};
}
