import {directorUUID} from './session.mjs';

const roles=[['A','说话人 A'],['B','说话人 B'],['C','说话人 C']];
const options=roles.map(([id,label])=>`<option value="${id}">${label}</option>`).join('');

// Frozen media comparisons only; never mutate the project or seek another shot.
export function createDialogueEditor({host,film,player,api,upload,toTime}) {
    host.innerHTML=`<summary>单句对白返修</summary>
    <p data-dd-shot></p><p class="o-tip">定位到对白起止，给每句标明说话人。重做只换音轨，保留画面和原始续拍状态；不会重做嘴型或自动采用。</p>
    <div class="o-row"><button type="button" data-dd-mark="start">用当前帧设起点</button><button type="button" data-dd-mark="end">用当前帧设最后一帧</button></div>
    <div class="o-grid"><label>源片起始帧<input data-dd-start type="number" step="1"></label><label>结束帧（不含）<input data-dd-end type="number" step="1"></label></div>
    <div class="o-grid"><label>原台词说话人<select data-dd-role>${options}</select></label><label>原台词<input data-dd-text maxlength="4096"></label></div>
    <div class="o-row"><button type="button" data-dd-add>添加已标句</button><button type="button" data-dd-remove>移除所选句</button></div>
    <label>选择待返修台词<select data-dd-line></select></label>
    <label class="o-check"><input type="checkbox" data-dd-confirm>我已核对说话人标签和时间窗</label>
    <div class="o-grid"><label>重做音轨归属<select data-dd-redo-role><option value="">请选择</option>${options}</select></label><label>重做台词说明<input data-dd-redo-text maxlength="4096"></label></div>
    <label>选择已录制／生成的单句音轨<input type="file" accept="audio/*,.wav,.flac,.m4a,.ogg,.mp3" data-dd-file></label>
    <div class="o-grid"><label>另选音轨起始样本（留空＝使用完整音轨）<input data-dd-offset type="number" min="0" step="1"></label><label>淡接时长（毫秒，仅选区内）<input data-dd-fade type="number" min="0" max="1000" step="1" value="0"></label></div>
    <div class="o-row"><button type="button" data-dd-run="original">原声对照</button><button type="button" data-dd-run="redo">生成重做候选</button><button type="button" data-dd-recover>读取上次已登记请求</button></div>
    <p data-dd-clock></p><p data-dd-status role="status"></p><div data-dd-results></div>`;
    const get=name=>host.querySelector(`[data-dd-${name}]`),tell=message=>{get('status').textContent=message;};
    const clipState=new Map();
    let index=-1,epoch=0,busy=false,disposed=false;
    const pauseAlternates=()=>get('results').querySelectorAll('video').forEach(video=>video.pause());
    const signature=(entry)=>JSON.stringify([entry.shot_id,entry.version_id,entry.media_sha256,entry.in_frame,entry.out_frame]);
    const key=()=>`t8director.dialogue:${film.project_id}:${signature(film.entries[index])}`;
    function state(){if(!clipState.has(index))clipState.set(index,{cues:[],start:'',end:'',role:'A',text:'',selected:'',confirmed:false});return clipState.get(index);}
    function sync(){Object.assign(state(),{start:get('start').value,end:get('end').value,role:get('role').value,text:get('text').value,selected:get('line').value,confirmed:get('confirm').checked});}
    function draw(){
        const s=state(),entry=film.entries[index];
        get('shot').textContent=`第 ${index+1} 镜 · ${entry.name} · 可选源帧 ${entry.in_frame}–${entry.out_frame-1}`;
        for(const name of ['start','end','role','text'])get(name).value=s[name];
        for(const name of ['start','end']){get(name).min=entry.in_frame+(name==='end'?1:0);get(name).max=entry.out_frame-(name==='start'?1:0);}
        get('confirm').checked=s.confirmed;
        get('line').replaceChildren();
        const empty=document.createElement('option');empty.value='';empty.textContent='请选择已标台词';get('line').append(empty);
        for(const cue of s.cues){const option=document.createElement('option');option.value=cue.id;option.textContent=`${cue.role_id} · ${cue.start_frame}–${cue.end_frame-1} · ${cue.text}`;get('line').append(option);}
        get('line').value=s.selected;
    }
    function resetCue(){
        // A recording is bound to a line, not just a speaker. Invalidate
        // outstanding plan/upload responses before they can submit a take.
        epoch++;busy=false;pauseAlternates();
        for(const name of ['file','redo-role','redo-text','offset'])get(name).value='';
        get('fade').value='0';get('clock').textContent='';tell('');
    }
    function edit(event){
        if(event.target===get('line')){sync();resetCue();}
        else if(busy&&event.target.matches('[data-dd-confirm],[data-dd-file],[data-dd-redo-role],[data-dd-redo-text],[data-dd-offset],[data-dd-fade]')){
            epoch++;busy=false;tell('返修设置已更改，不再显示旧请求结果。');
        }
    }
    function showShot(next){
        if(next===index)return;
        if(index>=0)sync();
        index=next;resetCue();get('results').replaceChildren();draw();
    }
    function media(job){
        const title=document.createElement('p'),label=job.mode==='original'?'原声（原文件）':'重做候选（未采用）';
        title.textContent=`${label} · ${job.audio_repair.start_sample}–${job.audio_repair.end_sample} 样本 · ${job.audio_repair.role_id}`;
        const video=document.createElement('video');video.className='w-film-player';video.controls=true;video.preload='metadata';video.playsInline=true;
        video.ariaLabel=label;video.src=job.media_url;
        // Samples are relative to the first decoded audio PTS, not video time zero.
        const first=job.output_audio?.first_time??job.audio_first_time??film.entries[index].decoded_clock?.audio?.first_time;
        const seconds=(first?first.num/first.den:0)+job.audio_repair.start_sample/job.audio_repair.sample_rate;
        video.addEventListener('loadedmetadata',()=>{video.currentTime=Math.max(0,seconds-0.35);});
        video.addEventListener('play',()=>{player.pause();for(const other of get('results').querySelectorAll('video'))if(other!==video)other.pause();});
        video.addEventListener('error',()=>{if(!disposed&&video.isConnected)tell('此对白版本无法播放，不会替换成其它视频。');});
        const link=document.createElement('a');link.href=job.media_url;link.download='';link.textContent='保存此版本';
        get('results').prepend(title,video,link);
    }
    function remember(value){
        // Store before dispatch so an interrupted connection remains recoverable.
        // A rejected request must not displace an earlier registered take.
        const slot=key(),pending=JSON.stringify(value);
        try{
            const previous=localStorage.getItem(slot);
            localStorage.setItem(slot,pending);
            return ()=>{
                try{
                    if(localStorage.getItem(slot)!==pending)return;
                    if(previous===null)localStorage.removeItem(slot);
                    else localStorage.setItem(slot,previous);
                }catch{}
            };
        }catch{}
    }
    async function operate(mode){
        if(busy)return;
        const token=epoch,here=index,live=()=>!disposed&&epoch===token;
        let restore;
        busy=true;sync();
        try{
            if(mode==='recover'){
                const record=JSON.parse(localStorage.getItem(key())||'null');
                if(!record?.film||!record?.plan||!record?.take)throw Error('此镜采用版本和帧范围没有已记录的对白请求。');
                const result=await api({id:record.film,project_id:film.project_id},record.plan,record.take);
                if(live()&&result){
                    if(signature(result.source)!==signature(film.entries[here]))throw Error('上次请求的原片版本或帧范围不同。');
                    media(result);tell('已读取同一请求，未重新生成。');
                }
                return;
            }
            const s=state(),selected=s.cues.find(cue=>cue.id===s.selected),body={};
            if(!selected||!s.confirmed)throw Error('先添加并选中一条台词，再确认说话人和时间窗。');
            let file;
            if(mode==='redo'){
                if(get('redo-role').value!==selected.role_id)throw Error('重做音轨归属与所选原句不是同一说话人。');
                file=get('file').files[0];if(!file)throw Error('请选一条重做音轨。');
                const text=get('redo-text').value.trim();if(!text)throw Error('请输入实际重做的台词。');
                for(const field of ['offset','fade'])if(!get(field).reportValidity()||get(field).validity.badInput)throw Error('请输入合法的起始样本和淡接值。');
                Object.assign(body,{replacement_role:selected.role_id,replacement_text:text,fade_ms:get('fade').valueAsNumber||0});
                if(get('offset').value!=='')body.replacement={first_sample:get('offset').valueAsNumber};
            }
            const cues=s.cues.map(cue=>({...cue}));
            const voices=roles.flatMap(([role_id],i)=>cues.some(cue=>cue.role_id===role_id)?[{role_id,reference_ordinal:i+1}]:[]);
            const marker={film_sha256:film.sha256,index:here,cues,voices,confirmed_speaker_labels:true};
            const cache=JSON.stringify(marker);
            const planId=s.savedPlan?.cache===cache?s.savedPlan.id:directorUUID();
            tell('正在核对固定原片和真实音画时钟…');
            const plan=await api(film,planId,null,marker);
            if(!live()||!plan)return;
            s.savedPlan={cache,id:planId};
            const samples=plan.cues_samples.find(cue=>cue.id===selected.id);
            get('clock').textContent=`重做音轨需要 ${samples.end_sample-samples.start_sample} 样本、${plan.source_audio.sample_rate} Hz、${plan.source_audio.channels} 声道。`;
            if(file){
                tell('正在确认重做素材；不会替换项目素材…');
                const asset=await upload(file);
                if(!live())return;
                if(asset.kind!=='audio')throw Error('请使用可解码的音频文件。');
                body.replacement={...body.replacement,asset_id:asset.id,sha256:asset.sha256};
            }
            const takeId=directorUUID();restore=remember({film:film.id,plan:planId,take:takeId});
            tell(mode==='redo'?'正在更换选区音频并核对每帧画面；未提交模型生成…':'正在核对原声；不重新编码…');
            const result=await api(film,planId,takeId,{...body,mode,plan_sha256:plan.sha256,
                selection:{cue_id:selected.id,role_id:selected.role_id,start_frame:selected.start_frame,end_frame:selected.end_frame}});
            if(live()&&result){media(result);tell(mode==='redo'?'已生成独立候选；原片及采用版未改动。':'原声已就绪；未重新编码。');}
        }catch(error){
            if(error.status)restore?.();
            if(live())tell(error.message+' 未自动换用其它媒体。');
        }
        finally{if(live())busy=false;}
    }
    function click(event){
        const button=event.target.closest('button');if(!button||index<0)return;
        if(button.hasAttribute('data-dd-recover')){operate('recover');return;}
        if(button.dataset.ddRun){operate(button.dataset.ddRun);return;}
        if(button.dataset.ddMark){
            if(player.readyState<1){tell('请等当前镜头可以播放再标记。');return;}
            const entry=film.entries[index],relative=player.currentTime-toTime(entry).start;
            const frame=Math.min(entry.out_frame-1,Math.max(entry.in_frame,entry.in_frame+Math.floor((relative+1e-6)*entry.media.fps)));
            player.pause();get(button.dataset.ddMark).value=frame+(button.dataset.ddMark==='end'?1:0);sync();return;
        }
        if(button.hasAttribute('data-dd-add')){
            sync();const s=state(),entry=film.entries[index],start_frame=get('start').valueAsNumber,end_frame=get('end').valueAsNumber;
            if(!Number.isInteger(start_frame)||!Number.isInteger(end_frame)||!(entry.in_frame<=start_frame&&start_frame<end_frame&&end_frame<=entry.out_frame)||!s.text.trim()){
                tell('请标记采用范围内的起止帧，并填写原台词。');return;
            }
            s.selected=`line_${directorUUID().replaceAll('-','')}`;s.cues.push({id:s.selected,role_id:s.role,start_frame,end_frame,text:s.text.trim()});
            s.confirmed=false;resetCue();draw();tell('已标句。可以继续添加其他说话人的台词。');return;
        }
        if(button.hasAttribute('data-dd-remove')){
            sync();const s=state();
            if(!s.selected){tell('请先选择要移除的已标台词。');return;}
            s.cues=s.cues.filter(cue=>cue.id!==s.selected);s.selected='';s.confirmed=false;resetCue();draw();
        }
    }
    host.addEventListener('click',click);
    host.addEventListener('input',edit);
    player.addEventListener('play',pauseAlternates);
    return {showShot,dispose(){disposed=true;epoch++;host.removeEventListener('click',click);host.removeEventListener('input',edit);player.removeEventListener('play',pauseAlternates);pauseAlternates();}};
}
