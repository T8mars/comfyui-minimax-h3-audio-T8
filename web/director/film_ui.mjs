import {createMaskAuthor} from './mask_author_ui.mjs';
import { createModalAccess } from './modal_ui.mjs';
import { createFilmCaptionEditor, captionResultHTML } from './caption_ui.mjs';
import { createDialogueEditor } from './dialogue_ui.mjs';
import { createRhythmEditor } from './rhythm_ui.mjs';
import { createMixEditor } from './mix_ui.mjs';
import { createFilmLutControls } from './film_lut_ui.mjs';

// Playlist playback is intentionally separate from encoding a deliverable MP4.
export function filmClipTimes(entry) {
    const fps=entry?.media?.fps;
    if(!Number.isFinite(fps)||fps<=0||!Number.isInteger(entry.in_frame)||!Number.isInteger(entry.out_frame)||entry.in_frame<0||entry.out_frame<=entry.in_frame)throw Error('整片镜头时间无效');
    const first=entry.origin==='external'?entry.decoded_clock?.video?.first_time:null;
    const offset=first?first.num/first.den:0;
    if(!Number.isFinite(offset))throw Error('外片源时钟无效');
    return {start:offset+entry.in_frame/fps,end:offset+entry.out_frame/fps,duration:(entry.out_frame-entry.in_frame)/fps};
}
export function createFilmViewer({root,prepare,notify,locate,escape:esc,startExport,exportStatus,lut,saveCaptions,captionStatus,reopenCaptions,importSpeechTrack,captionASR,maskAuthor,repairNotes,dialogue,dialogueUpload,rhythm,applyRhythm,mix,projectAssets}) {
    const dialog=document.createElement('dialog');dialog.className='w-film-dialog';dialog.dataset.filmDialog='';
    dialog.innerHTML='<div class="o-row o-between"><h3>整片串播</h3><div class="o-row"><button type="button" data-film-last-caption>上次字幕</button><button type="button" data-film-last-export>上次导出</button><button type="button" data-film-close>关闭</button></div></div><p data-film-state role="status"></p><p data-film-export-status role="status"></p><p data-film-caption-status role="status"></p><div data-film-body></div>';
    root.append(dialog);
    const modal=createModalAccess(dialog,{root});
    const maskEditor=maskAuthor?createMaskAuthor({root,api:maskAuthor}):null;
    let manifest=null,index=0,sequence=0,exportSequence=0,captionSequence=0,captionEditor=null,advancing=false,finished=false;
    let repairMarks={},repairSequence=0,dialogueEditor=null,rhythmEditor=null;
    let mixEditor=null,mixBinding=null,mixPending=false;
    let lutControls=null;
    const body=dialog.querySelector('[data-film-body]'),status=dialog.querySelector('[data-film-state]');
    function mayClose(){
        if(maskEditor&&!maskEditor.mayClose())return false;
        if(mixEditor&&!mixEditor.mayClose())return false;
        if(rhythmEditor?.isDirty()&&!confirm('节奏切点尚未写入工程。要放弃本面板的编辑并关闭吗？'))return false;
        return !captionEditor?.isDirty()||confirm('字幕稿尚未保存。关闭会丢失此处未保存的稿件；可取消后先添加文字框里的字幕，再下载字幕稿 JSON。仍要关闭？');
    }
    function cleanup(){sequence++;captionEditor?.dispose();captionEditor=null;dialogueEditor?.dispose();dialogueEditor=null;rhythmEditor?.dispose();rhythmEditor=null;mixEditor?.dispose();mixEditor=null;mixBinding=null;mixPending=false;lutControls?.dispose();lutControls=null;body.querySelectorAll('video').forEach(video=>video.pause());}
    function close(){if(!mayClose())return false;cleanup();dialog.close();return true;}
    dialog.querySelector('[data-film-close]').addEventListener('click',close);
    dialog.addEventListener('cancel',event=>{if(!mayClose()){event.preventDefault();return;}cleanup();});
    async function followExport(target,ticket,exportTicket){
        const host=dialog.querySelector('[data-film-export-status]');
        while(dialog.open&&ticket===sequence&&exportTicket===exportSequence){
            try{
                const job=await exportStatus(target);
                if(!dialog.open||ticket!==sequence||exportTicket!==exportSequence)return;
                if(!job){host.textContent='当前项目没有可读取的导出任务。';return;}
                target=job.target;
                if(job.state==='success'){
                    const editorial=job.options?.policy==='cmx3600_24fps_pcm48k_stereo_cut_v1';
                    const dimensions=editorial?'24fps 直切 · '+job.media.events+' 镜':job.media.width+'×'+job.media.height;
                    const label=editorial?'下载剪辑包 ZIP':'下载整片 MP4';
                    host.replaceChildren(document.createTextNode(`导出已完成 · ${dimensions} · ${job.media.frames} 帧 `));
                    const link=document.createElement('a');link.href=job.download_url;link.download='';link.textContent=label;host.append(link);
                    const note=document.createElement('small');note.textContent=(job.media.color_grade?' · BT.709 LUT '+job.media.color_grade.table.sha256.slice(0,12):'')+' · 使用该任务冻结的清单，不代表当前草稿。SHA '+job.output_sha256;host.append(note);return;
                }
                if(!['queued','running'].includes(job.state)){host.textContent='导出未完成：'+(job.error||job.state)+'；原片保留，可明确重新导出。';return;}
                host.textContent=`CPU 导出中 · ${job.done}/${job.total} 镜。关闭窗口不会取消；可从“上次导出”恢复查看。`;
                await new Promise(resolve=>setTimeout(resolve,1000));
            }catch(error){if(ticket===sequence&&exportTicket===exportSequence)host.textContent='暂时无法核对导出：'+error.message+'；没有自动重发，请点“上次导出”重查。';return;}
        }
    }
    dialog.querySelector('[data-film-last-export]').addEventListener('click',()=>followExport(null,sequence,++exportSequence));
    dialog.querySelector('[data-film-last-caption]').addEventListener('click',async()=>{
        const ticket=sequence,captionTicket=++captionSequence,host=dialog.querySelector('[data-film-caption-status]');
        host.textContent='正在只读核对上次字幕，不会重新生成或套用到当前整片。';
        try{const result=await captionStatus();if(!dialog.open||ticket!==sequence||captionTicket!==captionSequence)return;host.innerHTML=result?captionResultHTML(result,esc):'当前项目没有可读取的字幕附件。';}
        catch(error){if(ticket===sequence&&captionTicket===captionSequence)host.textContent='未能读取上次字幕：'+error.message+'；没有自动重发。';}
    });
    function drawCurrent(autoplay=false){
        const player=body.querySelector('video'),entry=manifest.entries[index],times=filmClipTimes(entry),ticket=sequence;
        advancing=true;finished=false;
        const describe=()=>{status.textContent=`第 ${index+1}/${manifest.entries.length} 镜 · ${entry.name} · 本段 ${times.duration.toFixed(2)} 秒`;};
        const live=()=>ticket===sequence&&dialog.open;
        const lastFrame=times.end-1/entry.media.fps;
        describe();
        dialogueEditor?.showShot(index);
        lutControls?.onShot();
        body.querySelectorAll('[data-film-shot]').forEach(button=>button.setAttribute('aria-current',String(Number(button.dataset.filmShot)===index)));
        player.onloadedmetadata=()=>{
            if(ticket!==sequence||!dialog.open)return;
            player.currentTime=times.start;advancing=false;
            if(autoplay)player.play().catch(()=>{status.textContent+=' · 请点击播放';});
        };
        player.onended=()=>next(true);
        player.onplay=()=>{
            if(!live()||advancing){player.pause();return;}
            // A native replay after the last clip is still a bounded clip play.
            // Seeking back inside the range first keeps the user's chosen position.
            if((finished&&player.currentTime>=lastFrame-0.001)||player.currentTime<times.start||player.currentTime>=times.end-0.5/entry.media.fps)player.currentTime=times.start;
            finished=false;describe();
        };
        player.ontimeupdate=()=>{if(live()&&!advancing&&!player.paused&&player.currentTime>=times.end-0.5/entry.media.fps)next(true);};
        player.onseeking=()=>{if(!live()||advancing)return;if(player.currentTime<times.start)player.currentTime=times.start;else if(player.currentTime>=times.end)player.currentTime=lastFrame;};
        player.onerror=()=>{advancing=true;status.textContent='此镜无法播放或冻结媒体校验失败；不会跳过或替换，请核对。';};
        player.src=entry.media_url;
    }
    function next(autoplay){
        if(advancing||finished||!dialog.open)return;
        const player=body.querySelector('video');player.pause();advancing=true;
        if(index+1<manifest.entries.length){index++;drawCurrent(autoplay);}
        else {
            const entry=manifest.entries[index],times=filmClipTimes(entry);
            finished=true;advancing=false;player.currentTime=times.end-1/entry.media.fps;
            status.textContent=`整片播放结束 · ${manifest.duration.toFixed(2)} 秒。串播可能有加载间隙，不是已导出的 MP4。`;
        }
    }
    function markRepair(kind){
        const player=body.querySelector('video'),entry=manifest?.entries[index];
        if(!entry||!player||player.readyState<1)return;
        player.pause();
        const local=player.currentTime-filmClipTimes(entry).start;
        const frame=Math.max(entry.in_frame,Math.min(entry.out_frame-1,entry.in_frame+Math.floor((local+1e-6)*entry.media.fps)));
        repairMarks[kind]={index,frame:kind==='end'?frame+1:frame};
        body.querySelector('[data-repair-marks]').textContent=['start','end'].map((key,i)=>{
            const mark=repairMarks[key];
            return (i===0?'起点：':'止点（不含）：')+(mark?`第 ${mark.index+1} 镜 · 源帧 ${mark.frame}`:'未标记');
        }).join('；');
    }
    async function showRepairNotes(input){
        const at=manifest,ticket=sequence,repair=++repairSequence;
        const live=()=>dialog.open&&sequence===ticket&&repairSequence===repair&&manifest===at;
        const message=body.querySelector('[data-repair-status]'),rows=body.querySelector('[data-repair-list]');
        if(!at||!message||!rows)return;
        message.textContent=input?'正在核对固定媒体并保存返修单…':'正在核对当前采用版的返修单…';
        try{
            if(input){const saved=await repairNotes(at,input);if(!live()||!saved)return;}
            const result=await repairNotes(at);
            if(!live()||!result||result.film_sha256!==at.sha256)return;
            rows.innerHTML=result.notes.map(({state,...note})=>`<li><strong>${state==='stale'?'旧版记录 · 不用于新采用版':'对应当前采用版'}</strong><p>${esc(note.text)}</p><p>${note.spans.map(span=>`第 ${span.shot_number} 镜 · 源帧 ${span.in_frame}–${span.out_frame-1} · SHA ${esc(span.media_sha256.slice(0,12))}`).join('；')}</p><a download="repair-${esc(note.sha256.slice(0,12))}.json" href="data:application/json;charset=utf-8,${esc(encodeURIComponent(JSON.stringify(note,null,2)))}">下载返修单 JSON</a></li>`).join('')||'<li>暂无返修单。</li>';
            message.textContent=input?'已保存返修单；没有修改采用版。':'已核对返修单。';
        }catch(error){if(live())message.textContent='无法核对返修单：'+error.message;}
    }
    dialog.addEventListener('click',event=>{
        const button=event.target.closest('button');if(!button)return;
        if(button.dataset.repairMark){markRepair(button.dataset.repairMark);return;}
        if(button.hasAttribute('data-repair-refresh')){showRepairNotes();return;}
        if(button.hasAttribute('data-repair-save')){
            const text=body.querySelector('[data-repair-text]').value;
            if(!text.trim()||!repairMarks.start||!repairMarks.end){body.querySelector('[data-repair-status]').textContent='请先标记起点和止点，再输入返修说明。';return;}
            showRepairNotes({...repairMarks,text});return;
        }
        if(button.hasAttribute('data-film-mask')){body.querySelectorAll('video').forEach(video=>video.pause());maskEditor?.open(manifest,index);return;}
        if(button.dataset.filmLocate&&close())locate(button.dataset.filmLocate);
        if(button.dataset.filmShot!==undefined){index=Number(button.dataset.filmShot);drawCurrent(false);}
        if(button.hasAttribute('data-film-previous')&&index>0){index--;drawCurrent(false);}
        if(button.hasAttribute('data-film-next')){advancing=false;next(false);}
        if(button.hasAttribute('data-film-restart')){index=0;drawCurrent(true);}
        if(button.matches('[data-film-export], [data-film-editorial-export]')){
            if(mixPending){dialog.querySelector('[data-film-export-status]').textContent='混音已变化，请在「波形混音」重新试听并选用，或明确改回原声。';return;}
            const editorial=button.hasAttribute('data-film-editorial-export');
            let options;
            if(editorial){
                const confirm=body.querySelector('[data-film-editorial-confirm]');if(!confirm.reportValidity())return;
                options={policy:'cmx3600_24fps_pcm48k_stereo_cut_v1',confirm_encoding:confirm.checked,allow_silent:body.querySelector('[data-film-editorial-silence]').checked};
            }else{
                const width=body.querySelector('[data-film-width]'),height=body.querySelector('[data-film-height]'),confirm=body.querySelector('[data-film-encoding]');
                if(!width.reportValidity()||!height.reportValidity()||!confirm.reportValidity())return;
                options={width:width.valueAsNumber,height:height.valueAsNumber,policy:'h264_24fps_aac48k_stereo_contain_v1',confirm_encoding:confirm.checked,allow_silent:body.querySelector('[data-film-silence]').checked};
                try{const grade=lutControls?.binding();if(grade)options.lut=grade;}
                catch(error){dialog.querySelector('[data-film-export-status]').textContent=error.message;return;}
            }
            const ticket=sequence,exportTicket=++exportSequence;button.disabled=true;
            if(mixBinding)options.mix=structuredClone(mixBinding);
            dialog.querySelector('[data-film-export-status]').textContent='正在登记导出；不加载模型、不重新采样。';
            startExport(manifest,options).then(target=>followExport(target,ticket,exportTicket)).catch(error=>{if(ticket===sequence)dialog.querySelector('[data-film-export-status]').textContent='导出提交未确认：'+error.message+'；可先点“上次导出”核对，未自动重发。';}).finally(()=>{button.disabled=false;});
        }
    });
    async function open(){
        if(!mayClose())return;
        captionEditor?.dispose();captionEditor=null;
        dialogueEditor?.dispose();dialogueEditor=null;
        rhythmEditor?.dispose();rhythmEditor=null;
        mixEditor?.dispose();mixEditor=null;mixBinding=null;mixPending=false;
        lutControls?.dispose();lutControls=null;
        const ticket=++sequence;manifest=null;index=0;
        repairMarks={};repairSequence++;
        exportSequence++;dialog.querySelector('[data-film-export-status]').textContent='';
        captionSequence++;dialog.querySelector('[data-film-caption-status]').textContent='';
        root.querySelectorAll('video,audio').forEach(media=>media.pause());
        body.replaceChildren();status.textContent='正在核对采用版本、解码并固定媒体副本；不加载模型、不提交生成…';
        modal.show();
        try{
            const result=await prepare();
            if(ticket!==sequence||!dialog.open)return;
            if(!result){status.textContent='项目或草稿已经变化，请关闭后重新准备整片。';return;}
            if(!result.ready){
                status.textContent='整片尚未准备好；没有替换任何采用版本。';
                body.innerHTML='<ul class="w-film-issues">'+result.errors.map(issue=>`<li>第 ${issue.shot_number} 镜 · ${esc(issue.name)}：${esc(issue.message)} <button type="button" data-film-locate="${esc(issue.shot_id)}">去处理</button></li>`).join('')+'</ul>';
                return;
            }
            manifest=result;
            body.innerHTML='<p class="o-tip">使用准备时的镜头顺序、采用版本及帧范围，媒体副本已固定 SHA。只做串播，不保证无缝切换；重新编辑后需重新准备。</p><video class="w-film-player" controls preload="metadata" playsinline aria-label="整片串播播放器"></video><div class="o-row"><button type="button" data-film-previous>上一镜</button><button type="button" data-film-restart>从头播放</button><button type="button" data-film-next>下一镜</button><a data-film-manifest download>下载固定清单</a></div><ol class="w-film-shots">'+manifest.entries.map((entry,i)=>`<li><button type="button" data-film-shot="${i}">${i+1} · ${esc(entry.name)} <small>${entry.seconds.toFixed(2)} 秒</small></button></li>`).join('')+'</ol>';
            body.querySelector('[data-film-manifest]').href=result.manifest_url;
            if(rhythm&&applyRhythm&&projectAssets){
                const panel=document.createElement('details');panel.className='w-film-rhythm';panel.dataset.filmRhythm='';body.append(panel);
                rhythmEditor=createRhythmEditor(panel,{film:manifest,api:rhythm,assets:projectAssets,apply:applyRhythm});
            }
            if(mix&&projectAssets){
                const panel=document.createElement('details');panel.className='w-film-mix';panel.dataset.filmMix='';body.append(panel);
                mixEditor=createMixEditor(panel,{film:manifest,api:mix,assets:projectAssets,selectMix:(binding,pending=false)=>{
                    mixBinding=binding;mixPending=pending;
                    const text=pending?'之前选用的混音已过期，请重新试听或选用原声。':binding?'当前 MP4 和 EDL＋WAV 都使用同一份全轨混音。':'导出使用采用成片的原声。';
                    dialog.querySelector('[data-film-export-status]').textContent=text;
                    body.querySelectorAll('[data-film-mix-export-note]').forEach(node=>node.textContent=text);
                }});
            }
            if(repairNotes)body.insertAdjacentHTML('beforeend','<details class="w-film-repairs"><summary>区间批注与返修单</summary><p class="o-tip">可跨镜头。先播放定位，标记起点和最后一帧；换用其它成片后，旧批注仍保留但标旧。</p><div class="o-row"><button type="button" data-repair-mark="start">标记起点</button><button type="button" data-repair-mark="end">标记最后一帧</button><button type="button" data-repair-refresh>读取已存返修单</button></div><p data-repair-marks>尚未标记。</p><label>返修说明<textarea rows="3" maxlength="10000" data-repair-text></textarea></label><button type="button" data-repair-save>保存为返修单</button><p data-repair-status role="status"></p><ul data-repair-list></ul></details>');
            if(dialogue&&dialogueUpload){
                const host=document.createElement('details'),player=body.querySelector('video');
                host.className='w-film-dialogue';body.append(host);
                dialogueEditor=createDialogueEditor({host,film:manifest,player,api:dialogue,upload:dialogueUpload,
                    toTime:entry=>filmClipTimes(entry)});
            }
            const first=manifest.entries[0].media;
            body.insertAdjacentHTML('beforeend',`<details class="w-film-export"><summary>导出整片 MP4</summary><p class="o-tip">独立 CPU 编码：24fps H.264、48kHz 双声道 AAC。按固定帧范围硬切，等比缩放＋黑边；不裁切、不加转场。默认使用原声；也可选用波形混音的试听 WAV。只支持 24fps 成片。</p><div class="o-grid"><label>输出宽度<input type="number" data-film-width value="${first.width}" min="32" max="4096" step="2" required></label><label>输出高度<input type="number" data-film-height value="${first.height}" min="32" max="4096" step="2" required></label></div><label class="o-check"><input type="checkbox" data-film-encoding required>我确认以上画面与音频编码规格</label><label class="o-check"><input type="checkbox" data-film-silence>允许为没有音轨的镜头补静音</label><button type="button" data-film-export>开始导出 MP4</button></details>`);
            if(startExport)body.insertAdjacentHTML('beforeend','<details class="w-film-editorial" data-film-editorial><summary>导出剪辑包（EDL + WAV）</summary><p class="o-tip">保存固定采用范围内的 24fps 直切表、48kHz 双声道 WAV、媒体对应表和原画幅源文件。解压后以 24fps 导入 EDL，按 media 目录重连，WAV 放在时间线起点；不应用节奏草稿或叠化；音轨可选原声或已选用的全轨混音。</p><label class="o-check"><input type="checkbox" data-film-editorial-confirm required>确认只导出固定采用范围与直切</label><label class="o-check"><input type="checkbox" data-film-editorial-silence>允许为没有音轨或音轨不足的镜头补静音</label><button type="button" data-film-editorial-export>开始导出剪辑包</button></details>');
            if(lut){
                const host=document.createElement('details'),player=body.querySelector('video');
                const w=body.querySelector('[data-film-width]'),h=body.querySelector('[data-film-height]');
                host.className='w-film-lut';body.querySelector('[data-film-encoding]').closest('label').before(host);
                lutControls=createFilmLutControls({host,film:manifest,api:lut,dimensionsFields:[w,h],
                    dimensions:()=>({width:w.valueAsNumber,height:h.valueAsNumber}),
                    sourceFrame:()=>{
                        const entry=manifest.entries[index];
                        player.pause();
                        const entered=Math.floor((player.currentTime-filmClipTimes(entry).start)*entry.media.fps+1e-6);
                        return {index,frame:Math.max(entry.in_frame,Math.min(entry.out_frame-1,entry.in_frame+entered))};
                    }});
            }
            if(mix)for(const detail of body.querySelectorAll('.w-film-export,.w-film-editorial')){
                const note=document.createElement('p');note.className='o-tip';note.dataset.filmMixExportNote='';note.textContent='导出使用采用成片的原声。';detail.append(note);
            }
            if(maskEditor)body.insertAdjacentHTML('beforeend','<button type="button" data-film-mask>绘制当前镜头遮罩</button>');
            const captions=document.createElement('details');captions.className='w-film-captions';body.append(captions);
            captionEditor=createFilmCaptionEditor({host:captions,film:manifest,save:saveCaptions,restoreDraft:reopenCaptions,importSpeech:importSpeechTrack,asr:captionASR,escape:esc});
            drawCurrent(false);
        }catch(error){if(ticket===sequence&&dialog.open)status.textContent='整片准备失败：'+error.message;else notify('整片准备未完成：'+error.message);}
    }
    return {open,close};
}
