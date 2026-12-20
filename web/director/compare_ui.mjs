import { filmClipTimes } from './film_ui.mjs';
import { createModalAccess } from './modal_ui.mjs';

export function comparisonWindow(entries) {
    if(!Array.isArray(entries)||entries.length!==2)throw Error('对比需要两版成片');
    const times=entries.map(filmClipTimes);
    return {times,duration:Math.min(...times.map(time=>time.duration))};
}

export function comparisonTransport(entries, offsetFrames=0) {
    const {times}=comparisonWindow(entries);
    if(!Number.isSafeInteger(offsetFrames))throw Error('偏移需要整数 A 帧');
    const offset=offsetFrames/entries[0].media.fps;
    return {times,duration:times[0].duration,overlapStart:Math.max(0,-offset),
        overlapEnd:Math.min(times[0].duration,times[1].duration-offset), offset};
}

// A is the transport master. B follows time, never playback rate or audio mix.
export function createVersionComparison({root,versions,resultKey,videos,prepare,escape:esc}) {
    const dialog=document.createElement('dialog');dialog.className='w-compare-dialog';dialog.dataset.compareDialog='';
    dialog.innerHTML='<div class="o-row o-between"><h3>本镜 A/B 对比</h3><button type="button" data-compare-close>关闭</button></div><p>固定成片原件的副本，不是低清代理。A 播完整范围，B 只跟随有对应帧的区间；声音只听一路。</p><div class="w-compare-selectors"><label>A 版本<select data-compare-a></select></label><label>B 版本<select data-compare-b></select></label><button type="button" data-compare-prepare>准备对比</button><label>监听声音<select data-compare-audio><option value="a">仅 A</option><option value="b">仅 B</option></select></label></div><div class="o-row"><button type="button" data-compare-step="-1">上一帧</button><button type="button" data-compare-step="1">下一帧</button><label>B 偏移（A 帧；正数让 B 提前） <input type="number" step="1" value="0" data-compare-offset></label><label>查看局部 <select data-compare-zoom><option value="1">适配</option><option value="1.5">中央 150%</option><option value="2">中央 200%</option></select></label></div><p data-compare-status role="status"></p><p data-compare-frames></p><div class="w-compare-videos"><figure><figcaption>A · 主控播放</figcaption><div style="overflow:hidden"><video data-compare-video-a controls playsinline preload="metadata"></video></div></figure><figure><figcaption>B · 同步跟随</figcaption><div style="overflow:hidden"><video data-compare-video-b playsinline preload="metadata"></video></div></figure></div>';
    dialog.insertAdjacentHTML('beforeend', `<fieldset class="w-compare-tools" data-compare-tools disabled>
        <legend>对照与标记</legend>
        <div class="o-row">
            <button type="button" data-compare-play>播放 / 暂停</button>
            <label><input type="checkbox" data-compare-wipe> 左 A / 右 B 擦线</label>
            <input type="range" aria-label="擦线位置" data-wipe-pos min="0" max="100" value="50" disabled>
            <button type="button" data-cut-mark>标记当前切点</button>
            <button type="button" data-cut-back disabled>跳回标记</button>
        </div>
        <div class="o-row"><label>本镜反馈 <input data-compare-note type="text" placeholder="例如：右侧人物在转身时嘴型漂移"></label>
            <button type="button" data-note-save>保存到本机</button>
            <span data-note-state role="status"></span></div>
        </fieldset>`);
    root.append(dialog);
    const modal=createModalAccess(dialog,{root});
    const $=selector=>dialog.querySelector(selector),a=$('[data-compare-video-a]'),b=$('[data-compare-video-b]'),status=$('[data-compare-status]');
    let sequence=0,window=null,timer=null,ready=false,entries=null,bOutOfRange=false,bPlayPending=false,bPlayBlocked=false;
    const pause=()=>{a.pause();b.pause();};
    function audio(){const listen=$('[data-compare-audio]').value;a.muted=listen!=='a';b.muted=listen!=='b';}
    const stage=$('.w-compare-videos'), tools=$('[data-compare-tools]');
    const wipe=$('[data-compare-wipe]'), slider=$('[data-wipe-pos]'), back=$('[data-cut-back]');
    const note=$('[data-compare-note]'), noteState=$('[data-note-state]');
    let cut=null, noteKey='';
    function showWipe(){
        const on=ready&&wipe.checked&&!bOutOfRange;
        stage.classList.toggle('w-wipe',on);
        stage.style.setProperty('--wipe',slider.value+'%');
        slider.disabled=!on;
        a.controls=!on;
    }
    wipe.addEventListener('change',showWipe);
    slider.addEventListener('input',showWipe);
    $('[data-compare-play]').onclick=async()=>{
        if(!ready)return;
        if(!a.paused)return pause();
        const ticket=sequence;
        try{await a.play();}catch{if(ticket===sequence)status.textContent='播放失败，请检查原片。';}
    };
    function setCut(value){
        cut=value;back.disabled=cut===null;
        back.textContent=cut===null?'跳回标记':'跳回 A #'+(cut+entries[0].in_frame);
    }
    $('[data-cut-mark]').onclick=()=>{
        if(!ready)return;
        pause();
        const count=entries[0].out_frame-entries[0].in_frame;
        setCut(Math.max(0,Math.min(count-1,Math.floor((a.currentTime-window.times[0].start+1e-6)*entries[0].media.fps))));
        noteState.textContent='已标记，保存反馈后可在本机恢复。';
    };
    back.onclick=()=>{
        if(!ready||cut===null)return;
        pause();a.currentTime=window.times[0].start+cut/entries[0].media.fps;
        sync(true);
    };
    note.oninput=()=>{noteState.textContent='尚未保存';};
    $('[data-note-save]').onclick=()=>{
        if(!ready||!noteKey)return;
        try{
            localStorage.setItem(noteKey,JSON.stringify({cut,text:note.value,offset:Math.round(window.offset*entries[0].media.fps)}));
            noteState.textContent='已保存 · 仅本机当前镜头与这两版';
        }catch{noteState.textContent='浏览器存储不可用，请手动复制反馈。';}
    };
    function restoreNote(){
        noteKey='t8.compare.v1:'+JSON.stringify(entries.map(e=>[e.comparison_project_id,e.shot_id,e.version_id,e.media_sha256]));
        try{
            const saved=JSON.parse(localStorage.getItem(noteKey));
            if(!saved||typeof saved.text!=='string')return;
            note.value=saved.text;
            if(Number.isSafeInteger(saved.cut)&&saved.cut>=0&&saved.cut<entries[0].out_frame-entries[0].in_frame)setCut(saved.cut);
            if(Number.isSafeInteger(saved.offset)){
                $('[data-compare-offset]').value=String(saved.offset);
                window=comparisonTransport(entries,saved.offset);
            }
            noteState.textContent='已恢复本机反馈';
        }catch{noteState.textContent='本机反馈无法读取。';}
    }
    function clearReview(){
        tools.disabled=true;noteKey='';note.value='';noteState.textContent='';setCut(null);
        wipe.checked=false;slider.value='50';showWipe();
        $('[data-compare-offset]').value='0';
        for(const video of [a,b]){
            video.onloadedmetadata=null;
            if(video.hasAttribute('src')){video.removeAttribute('src');video.load();}
        }
    }
    function clear(){sequence++;ready=false;window=null;entries=null;bOutOfRange=false;bPlayPending=false;bPlayBlocked=false;pause();if(timer)clearInterval(timer);timer=null;clearReview();}
    function close(){clear();dialog.close();}
    $('[data-compare-close]').addEventListener('click',close);
    dialog.addEventListener('cancel',clear);
    dialog.addEventListener('close',clear);
    $('[data-compare-audio]').addEventListener('change',audio);
    // Native video volume controls may unmute A even while the selector listens to B.
    // Honor that explicit control, but never leave both tracks audible.
    a.addEventListener('volumechange',()=>{if(!a.muted){if(!b.muted)b.muted=true;$('[data-compare-audio]').value='a';}});
    b.addEventListener('volumechange',()=>{if(!b.muted){if(!a.muted)a.muted=true;$('[data-compare-audio]').value='b';}});
    function sync(force=false){
        if(!ready||!window)return;
        const elapsed=Math.max(0,Math.min(window.duration,a.currentTime-window.times[0].start));
        const fps=entries[0].media.fps, fpsB=entries[1].media.fps;
        // Chromium represents media time at microsecond precision; avoid
        // reporting the previous frame for an exact 24 fps seek such as 7/24.
        const frameA=Math.min(entries[0].out_frame-1,entries[0].in_frame+Math.floor((elapsed+1e-6)*fps));
        const bTime=elapsed+window.offset;
        const frameB=Math.min(entries[1].out_frame-1,entries[1].in_frame+Math.floor((bTime+1e-6)*fpsB));
        const wasOutside=bOutOfRange;
        bOutOfRange=bTime<0||bTime>=window.times[1].duration;
        if(bOutOfRange!==wasOutside)showWipe();
        b.style.visibility=bOutOfRange?'hidden':'visible';
        if(bOutOfRange)b.pause();
        else{
            const target=window.times[1].start+(a.paused?(frameB-entries[1].in_frame)/fpsB:bTime);
            if((force||Math.abs(b.currentTime-target)>Math.max(1/fpsB,0.04))&&Math.abs(b.currentTime-target)>1e-6)b.currentTime=target;
            if(!a.paused&&b.paused&&!bPlayPending&&!bPlayBlocked){
                const ticket=sequence;bPlayPending=true;
                b.play().catch(error=>{
                    if(ticket===sequence&&ready&&!bOutOfRange&&!a.paused&&error.name!=='AbortError'){
                        bPlayBlocked=true;status.textContent='B 播放被浏览器阻止；仍可逐帧比较，或暂停后再播放。';
                    }
                }).finally(()=>{if(ticket===sequence)bPlayPending=false;});
            }
        }
        $('[data-compare-frames]').textContent=`定位的源帧：A #${frameA} · B ${bOutOfRange?'无对应帧':'#'+frameB}`;
        if(a.currentTime<window.times[0].start)a.currentTime=window.times[0].start;
        if(elapsed>=window.duration-0.005){pause();status.textContent='A 播放范围结束；不会按 B 的较短长度截断。';}
    }
    a.addEventListener('play',()=>{
        if(!ready){pause();return;}
        if(a.currentTime-window.times[0].start>=window.duration-0.01)a.currentTime=window.times[0].start;
        bPlayBlocked=false;
        audio();sync(true);
    });
    a.addEventListener('pause',()=>b.pause());
    a.addEventListener('seeking',()=>sync(true));
    a.addEventListener('ratechange',()=>{a.playbackRate=1;b.playbackRate=1;});
    a.addEventListener('ended',pause);
    b.addEventListener('ended',()=>{if(ready)sync();});
    $('[data-compare-offset]').addEventListener('change',()=>{
        if(!ready)return;
        try{window=comparisonTransport(entries,$('[data-compare-offset]').valueAsNumber);sync(true);}
        catch(error){status.textContent=error.message;}
    });
    for(const button of dialog.querySelectorAll('[data-compare-step]'))button.addEventListener('click',()=>{
        if(!ready)return;
        pause();
        const fps=entries[0].media.fps;
        const frame=Math.floor((a.currentTime-window.times[0].start+1e-6)*fps)+Number(button.dataset.compareStep);
        a.currentTime=window.times[0].start+Math.max(0,Math.min(entries[0].out_frame-entries[0].in_frame-1,frame))/fps;
        sync(true);
    });
    $('[data-compare-zoom]').addEventListener('change',event=>{
        for(const video of [a,b])video.style.transform=`scale(${event.target.value})`;
    });
    for(const video of [a,b])video.addEventListener('error',()=>{if(dialog.open&&window){clear();status.textContent='固定媒体无法播放；不会自动替换版本，请重新准备或检查原片。';}});
    for(const selector of ['[data-compare-a]','[data-compare-b]'])$(selector).addEventListener('change',()=>{clear();status.textContent='选择已更改，请点击“准备对比”。';});
    async function preparePair(){
        clear();const ticket=sequence;status.textContent='正在核对媒体并保留固定副本…';a.removeAttribute('src');b.removeAttribute('src');a.load();b.load();
        const keys=[$('[data-compare-a]').value,$('[data-compare-b]').value];
        try{
            if(keys[0]===keys[1])throw Error('请选择两个不同的版本');
            const result=await prepare(keys);
            if(ticket!==sequence||!dialog.open)return;
            if(!result){status.textContent='工程或镜头已变化，请关闭后重新对比。';return;}
            entries=result;window=comparisonTransport(entries,Number($('[data-compare-offset]').value));audio();let loaded=0;
            [a,b].forEach((video,index)=>{
                video.onloadedmetadata=()=>{
                    if(ticket!==sequence||!dialog.open)return;
                    video.currentTime=window.times[index].start;
                    if(++loaded===2){ready=true;tools.disabled=false;restoreNote();status.textContent=`已固定两版 · A ${window.duration.toFixed(2)} 秒 · B ${window.times[1].duration.toFixed(2)} 秒 · 点击 A 播放`;sync(true);timer=setInterval(()=>sync(),50);}
                };
                video.src=entries[index].media_url;
            });
        }catch(error){if(ticket===sequence&&dialog.open)status.textContent='无法对比：'+error.message;}
    }
    $('[data-compare-prepare]').addEventListener('click',preparePair);
    function open(preferred){
        clear();root.querySelectorAll('video,audio').forEach(media=>media.pause());
        const records=versions().filter(row=>row.state==='success'&&videos(row).length===1);
        const options=records.map((row,index)=>`<option value="${esc(resultKey(row))}">${esc(`${records.length-index} · ${row.submitted_at?new Date(row.submitted_at*1000).toLocaleString():'时间未记录'} · seed ${row.seed??'未记录'}`)}</option>`).join('');
        $('[data-compare-a]').innerHTML=options;$('[data-compare-b]').innerHTML=options;
        const first=records.find(row=>resultKey(row)===preferred)||records[0],second=records.find(row=>row!==first);
        $('[data-compare-a]').value=first?resultKey(first):'';$('[data-compare-b]').value=second?resultKey(second):'';
        modal.show();
        if(records.length<2){status.textContent='至少需要本镜两个成功的单一成片版本。';return;}
        preparePair();
    }
    return {open};
}
