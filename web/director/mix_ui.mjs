const roleName={original:'成片原声',dialogue:'对白',music:'音乐／BGM'};
const fieldName={in_frame:'源入帧',out_frame:'源出帧（不含）',place_frame:'放在整片第几帧',fade_in:'淡入帧数',fade_out:'淡出帧数'};
const ns='http://www.w3.org/2000/svg';
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
function element(tag,text){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n;}
function svg(tag,attrs){const n=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);return n;}
function choice(select,options,wanted=select.value){
    select.replaceChildren(...options.map(([value,label])=>{const o=element('option',label);o.value=value;return o;}));
    if(options.some(([id])=>id===wanted))select.value=wanted;
}

export function createMixEditor(host,{film,assets,api,selectMix}){
    host.innerHTML='<summary>波形混音</summary><p class="o-tip">把已采用画面的原声、独立对白和音乐放到同一条 24fps 时间线上。可单独调增益、淡入淡出及裁切；不会改原片。试听不自动用于导出。</p><div class="w-mix-fields"><label>对白轨<select data-mix-dialogue></select></label><label>音乐轨<select data-mix-music></select></label><button type="button" data-mix-analyze>读取音轨波形</button></div><p role="status" data-mix-status></p><div data-mix-editor hidden><div class="w-mix-fields"><label>正在编辑<select data-mix-track></select></label><label class="o-check"><input type="checkbox" data-mix-mute>静音此轨</label></div><div class="w-mix-fields" data-mix-fields></div><div class="w-mix-wave" data-mix-wave></div><p class="o-tip">竖线是冻结画面的切点。双击波形添加增益点，拖点调整帧位和音量；也可用下方数字键入。帧号从 0 开始。</p><div class="w-mix-fields"><label>增益点<select data-mix-point></select></label><label>整片帧<input type="number" step="1" data-mix-point-frame></label><label>增益 dB<input type="number" min="-60" max="12" step="0.1" data-mix-point-gain></label><button type="button" data-mix-point-add>增加一点</button><button type="button" data-mix-point-remove>删除此点</button></div><div class="w-mix-fields"><label class="o-check"><input type="checkbox" data-mix-duck>说话时降低音乐</label><label>避让来源<select data-mix-sidechain></select></label><label>避让深度 %<input type="number" min="0" max="100" step="1" data-mix-amount></label></div><div class="o-row"><button type="button" data-mix-preview>生成全轨试听</button><button type="button" data-mix-solo>仅试听此轨</button><button type="button" data-mix-use>将这份全轨混音用于导出</button><button type="button" data-mix-original>导出时使用原声</button></div><audio controls preload="metadata" data-mix-audio></audio><a data-mix-download download="director-mix.wav" hidden>下载这份试听 WAV</a></div>';
    const $=name=>host.querySelector('[data-mix-'+name+']');
    // Original-sound fallback remains available after changing source selectors.
    host.insertBefore($('original'),$('editor'));
    for(const [field,label] of Object.entries(fieldName)){
        const titled=element('label',label),input=element('input');
        input.type='number';input.min=0;input.step=1;input.dataset.mixField=field;titled.append(input);$('fields').append(titled);
    }
    let source=null,config=null,render=null,changed=false,chosen=false,blocked=false,busy=false,disposed=false,point=0,drag=null;
    const report=text=>{$('status').textContent=text;};
    // A proxy or older backend may omit Server-Timing. Never infer the
    // duration of a missing phase or put diagnostics in the signed mix.
    const timing = element('small');
    timing.className='o-tip'; timing.dataset.mixTiming='';
    $('status').after(timing);
    let activeRequest;
    function startTiming(label) {
        const controller=new AbortController();
        const metrics = {start:performance.now(),signal:controller.signal};
        timing.textContent='';
        const timer = setInterval(()=>{
            if(!disposed)timing.textContent=label+'已等待 '+Math.floor((performance.now()-metrics.start)/1000)+' 秒';
        },1000);
        activeRequest=()=>{clearInterval(timer);controller.abort();};
        metrics.stop=()=>{
            activeRequest=null;
            clearInterval(timer);
            if(disposed)return;
            const total=performance.now()-metrics.start;
            const parts=[label+'请求 '+Math.round(total)+' ms'];
            const header=metrics.header||'';
            const queue=header.match(/\bt8_queue;dur=([\d.]+)/);
            const work=header.match(/\bt8_(?:analyze|render);dur=([\d.]+)/);
            if(queue&&work&&Number.isFinite(+queue[1]+ +work[1])){
                parts.push('排队 '+Math.round(+queue[1])+' ms',label+'处理 '+Math.round(+work[1])+' ms',
                    '传输及其他 '+Math.max(0,Math.round(total-queue[1]-work[1]))+' ms');
            }
            timing.textContent=parts.join(' · ');
        };
        return metrics;
    }
    $('audio').addEventListener('loadedmetadata',()=>{
        if(disposed||!render||$('audio').currentSrc!==render.url||render.loaded)return;
        render.loaded=true;
        timing.textContent+=' · WAV 元数据 '+Math.round(performance.now()-render.loadStart)+' ms';
    });
    const current=()=>$('track').value;
    const track=()=>config?.tracks[current()];
    const sync=()=>{
        for(const n of host.querySelectorAll('select,input,button'))n.disabled=busy;
        $('original').disabled=busy||(!chosen&&!blocked);
        if(!source)return;
        $('duck').disabled=busy||!source.tracks.music;
        $('sidechain').disabled=$('amount').disabled=busy||!config.duck.enabled;
        $('point-remove').disabled=busy||track().points.length<=1;
        $('use').disabled=busy||!render||render.solo!==null||!matches(render);
    };
    const matches=row=>JSON.stringify(row.requestConfig)===JSON.stringify(config);
    function refresh(){
        const rows=[['','不使用'],...assets().filter(a=>a.has_audio&&!a.missing&&['audio','video'].includes(a.kind)).map(a=>[a.id,a.name])];
        choice($('dialogue'),rows);choice($('music'),rows);
    }
    function clearPreview(){
        timing.textContent='';
        const player=$('audio');player.pause();player.removeAttribute('src');player.load();
        $('download').removeAttribute('href');$('download').hidden=true;render=null;
    }
    function invalidate(){
        changed=true;clearPreview();
        if(chosen){selectMix(null,true);chosen=false;blocked=true;}
        report('设置已修改，请重新生成试听；不会沿用旧的混音导出。');
    }
    function draw(){
        if(!source){$('editor').hidden=true;sync();return;}
        const t=track();
        $('editor').hidden=false;
        $('mute').checked=t.muted;
        for(const n of $('fields').querySelectorAll('input'))n.value=t[n.dataset.mixField];
        point=clamp(point,0,t.points.length-1);
        choice($('point'),t.points.map((p,i)=>[String(i),`${p.frame} 帧 · ${p.gain_db10/10} dB`]),String(point));
        $('point-frame').value=t.points[point].frame;$('point-gain').value=t.points[point].gain_db10/10;
        $('duck').checked=config.duck.enabled;$('amount').value=config.duck.amount;
        choice($('sidechain'),['dialogue','original'].filter(role=>source.tracks[role]).map(role=>[role,roleName[role]]),config.duck.from);
        drawWave();sync();
    }
    const xx=f=>f*720/source.frames;
    const yy=g=>100-(g+600)*100/720;
    function drawWave(){
        const t=track(),overview=source.tracks[current()],count=overview.waveform.length;
        const chart=svg('svg',{viewBox:'0 0 720 100',preserveAspectRatio:'none',role:'img','aria-label':roleName[current()]+'的波形、切点和增益'});
        chart.append(svg('rect',{x:xx(t.place_frame),y:0,width:xx(t.out_frame-t.in_frame),height:100,class:'mix-region'}));
        chart.append(svg('path',{d:'M0 50H720',class:'mix-cut'}));
        let signal='';
        overview.waveform.forEach(([lo,hi],i)=>{
            const from=(i+.5)*overview.samples/(count*2000);
            if(from<t.in_frame||from>=t.out_frame)return;
            const x=xx(from-t.in_frame+t.place_frame);
            signal+=`M${x.toFixed(2)} ${(50-hi*49/32768).toFixed(2)}V${(50-lo*49/32768).toFixed(2)}`;
        });
        chart.append(svg('path',{d:signal,class:'mix-signal'}));
        for(const cut of source.cuts.slice(1,-1))chart.append(svg('path',{d:`M${xx(cut)} 0V100`,class:'mix-cut'}));
        const left=t.place_frame,right=left+t.out_frame-t.in_frame;
        const curve=[[left,t.points[0].gain_db10],...t.points.map(p=>[p.frame,p.gain_db10]),[right,t.points.at(-1).gain_db10]];
        chart.append(svg('polyline',{points:curve.map(([f,g])=>`${xx(f)},${yy(g)}`).join(' '),class:'mix-gain'}));
        t.points.forEach((p,i)=>chart.append(svg('circle',{cx:xx(p.frame),cy:yy(p.gain_db10),r:i===point?6:4,class:'mix-point','data-mix-handle':i})));
        $('wave').replaceChildren(chart);
    }
    function applyPoint(frame,gain,i=point){
        const t=track(), pts=t.points,end=t.place_frame+t.out_frame-t.in_frame;
        const prev=i>0?pts[i-1].frame+1:t.place_frame,next=i<pts.length-1?pts[i+1].frame-1:end;
        if(!Number.isSafeInteger(frame)||frame<prev||frame>next||!Number.isSafeInteger(gain)||gain<-600||gain>120)throw Error('增益点须按顺序位于音轨裁切范围，增益 -60 至 +12 dB。');
        pts[i]={frame,gain_db10:gain};point=i;invalidate();draw();
    }
    function addPoint(frame){
        const t=track();
        if(t.points.length>=512)throw Error('本轨已达到 512 个增益点。');
        if(frame===undefined){
            const a=t.place_frame,b=a+t.out_frame-t.in_frame;
            // Both ends are valid gain frames; use *outside* sentinels.
            const ordered=[a-1,...t.points.map(p=>p.frame),b+1];
            const windows=ordered.slice(1).map((z,i)=>[ordered[i],z]).sort((x,y)=>(y[1]-y[0])-(x[1]-x[0]));
            const gap=windows[0];
            if(gap[1]-gap[0]<2)throw Error('该区间的增益帧位已占用，请调整或删除已有点。');
            frame=Math.floor((gap[0]+gap[1])/2);
        }
        const old=t.points.findIndex(p=>p.frame===frame);
        if(old>=0){point=old;draw();return;}
        const i=t.points.findIndex(p=>p.frame>frame);
        const at=i<0?t.points.length:i,prev=t.points[at-1],next=t.points[at];
        const amp=prev&&next?Math.round(prev.gain_db10+(next.gain_db10-prev.gain_db10)*(frame-prev.frame)/(next.frame-prev.frame)):(prev||next).gain_db10;
        t.points.splice(at,0,{frame,gain_db10:amp});point=at;invalidate();draw();
    }
    function changeTrim(field,number){
        const t=track(),candidate={...t,[field]:number};
        const {in_frame:a,out_frame:b,place_frame:start,fade_in:fi,fade_out:fo}=candidate;
        const end=start+b-a,max=Math.ceil(source.tracks[current()].samples/2000);
        if(!Number.isSafeInteger(number)||a<0||b<=a||b>max||start<0||end>source.frames||fi<0||fo<0||fi+fo>b-a)throw Error('裁切或淡入淡出超出实际音轨／整片范围。');
        const delta=start-t.place_frame,pts=t.points.map(row=>({...row,frame:row.frame+delta}));
        if(pts.some(row=>row.frame<start||row.frame>end))throw Error('新裁切超出已有增益点；请先移动或删除该点。');
        config.tracks[current()]={...candidate,points:pts};invalidate();draw();
    }
    function underPointer(event,box){
        const t=track(),start=t.place_frame,end=start+t.out_frame-t.in_frame;
        return {frame:clamp(Math.round((event.clientX-box.left)*source.frames/Math.max(1,box.width)),start,end),
                gain:clamp(Math.round((1-(event.clientY-box.top)/Math.max(1,box.height))*720-600),-600,120)};
    }
    $('wave').addEventListener('dblclick',event=>{if(!busy&&track()&&!event.target.matches('[data-mix-handle]')){
        try{addPoint(underPointer(event,$('wave').getBoundingClientRect()).frame);}catch(error){report(error.message);}
    }});
    $('wave').addEventListener('pointerdown',event=>{
        const handle=event.target.closest('[data-mix-handle]');if(!handle||busy)return;
        drag={index:Number(handle.dataset.mixHandle),box:$('wave').getBoundingClientRect(),pointer:event.pointerId,moved:false};
        $('wave').setPointerCapture(event.pointerId);event.preventDefault();
    });
    $('wave').addEventListener('pointermove',event=>{
        if(!drag||drag.pointer!==event.pointerId)return;
        const {frame,gain}=underPointer(event,drag.box);
        const marker=$('wave').querySelector('[data-mix-handle="'+drag.index+'"]');
        marker.setAttribute('cx',xx(frame));marker.setAttribute('cy',yy(gain));drag.moved=true;
    });
    $('wave').addEventListener('pointerup',event=>{
        if(!drag||drag.pointer!==event.pointerId)return;
        const last=drag;drag=null;
        try{if(last.moved){const {frame,gain}=underPointer(event,last.box);applyPoint(frame,gain,last.index);}else{point=last.index;draw();}}
        catch(error){draw();report(error.message);}
    });
    $('wave').addEventListener('pointercancel',()=>{drag=null;if(source)draw();});
    host.addEventListener('change',event=>{
        if(busy)return;
        const n=event.target;
        try{
            if(n===$('dialogue')||n===$('music')){
                if(!source)return;
                if(changed&&!confirm('切换音源会放弃尚未导出的混音设置。继续？')){
                    $('dialogue').value=source.sources.dialogue?.id||'';$('music').value=source.sources.music?.id||'';return;
                }
                invalidate();source=null;config=null;changed=false;draw();report('音源已更换，请重新读取音轨波形。');return;
            }
            if(!source)return;
            if(n===$('track')){point=0;draw();return;}
            if(n===$('point')){point=Number(n.value);draw();return;}
            if(n===$('point-frame')||n===$('point-gain')){applyPoint($('point-frame').valueAsNumber,Math.round($('point-gain').valueAsNumber*10));return;}
            if(n.dataset.mixField){changeTrim(n.dataset.mixField,n.valueAsNumber);return;}
            if(n===$('mute'))track().muted=n.checked;
            else if(n===$('duck'))config.duck.enabled=n.checked;
            else if(n===$('sidechain'))config.duck.from=n.value;
            else if(n===$('amount')){
                const value=n.valueAsNumber;if(!Number.isSafeInteger(value)||value<0||value>100)throw Error('避让深度须为 0 至 100 的整数。');config.duck.amount=value;
            }else return;
            invalidate();draw();
        }catch(error){draw();report(error.message);}
    });
    async function measure(){
        if(changed&&!confirm('重新读取会重置没有导出的设置。继续？'))return;
        busy=true;sync();report('正在读取固定的原声与选定音轨，不生成视频。');
        const metrics=startTiming('分析');
        try{
            const next=await api.prepare(film,$('dialogue').value||null,$('music').value||null,metrics);
            if(disposed||!next)return;
            if(chosen){selectMix(null,true);blocked=true;}
            chosen=false;clearPreview();source=next;config=structuredClone(next.defaults);changed=false;point=0;
            choice($('track'),Object.keys(next.tracks).map(role=>[role,roleName[role]]),'dialogue');
            report('已固定 '+source.frames+' 帧的音轨波形，可以调音。');draw();
        }catch(error){if(!disposed)report(error.message);}
        finally{metrics.stop();busy=false;if(!disposed)sync();}
    }
    async function audition(solo){
        if(!source)return;
        busy=true;clearPreview();sync();report('正在合成试听 WAV…');
        const metrics=startTiming('渲染');
        try{
            const requestConfig=structuredClone(config),result=await api.render(film,source,requestConfig,solo,metrics);
            if(disposed||!result)return;
            render={...result,requestConfig,loadStart:performance.now()};$('audio').src=result.url;$('download').href=result.url;$('download').hidden=false;
            report((solo?'独奏只供试听，不会写进导出。':'全轨试听就绪，可指定此 WAV 用于导出。')+' · '+result.samples+' 样本');
        }catch(error){if(!disposed)report(error.message+(chosen?' 已选定的导出音轨未更改。':''));}
        finally{metrics.stop();busy=false;if(!disposed)sync();}
    }
    host.addEventListener('toggle',()=>{if(host.open)refresh();});
    host.addEventListener('click',event=>{
        if(busy)return;
        const button=event.target.closest('button');if(!button)return;
        if(button===$('analyze')){measure();return;}
        if(button===$('original')){selectMix(null);chosen=false;blocked=false;sync();report('导出已改回采用成片的原声。');return;}
        if(!source)return;
        try{
            if(button===$('preview'))audition(null);
            else if(button===$('solo'))audition(current());
            else if(button===$('point-add'))addPoint();
            else if(button===$('point-remove')&&track().points.length>1){track().points.splice(point,1);invalidate();draw();}
            else if(button===$('use')&&render&&render.solo===null&&matches(render)){
                selectMix({analysis_id:source.id,render_id:render.id,render_sha256:render.sha256});chosen=true;blocked=false;changed=false;sync();
                report('此全轨 WAV 已选为当前整片的导出音轨。');
            }
        }catch(error){report(error.message);}
    });
    refresh();sync();
    return {mayClose(){return !(changed||chosen)||confirm('关闭会清除本窗口的混音选用状态，已导出的文件和原片保留。继续？');},dispose(){disposed=true;activeRequest?.();$('audio').pause();}};
}
