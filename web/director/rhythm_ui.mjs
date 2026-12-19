const label={accent:'强拍建议',beat:'拍点',bar:'小节起拍',pause:'对白停顿'};
function node(tag,text){const element=document.createElement(tag);if(text!==undefined)element.textContent=text;return element;}

export function createRhythmEditor(host,{film,api,assets,apply}){
    host.innerHTML='<summary>节奏切点草稿</summary><p class="o-tip">在固定采用画面上独立记切点，不改镜头时长、采用范围或当前采样时钟。轨道从第一解码样本放在所填的整片帧位置；手标模式按剪辑帧标拍。</p>\
    <div class="w-rhythm-fields"><label>音乐／鼓轨<select data-rhythm-music></select></label><label>音乐起点（剪辑帧）<input type="number" step="1" value="0" data-rhythm-music-offset></label><label>独立对白轨<select data-rhythm-dialogue></select></label><label>对白起点（剪辑帧）<input type="number" step="1" value="0" data-rhythm-dialogue-offset></label></div>\
    <label>手标拍点（剪辑帧，逗号隔开；与音乐二选一）<input data-rhythm-manual placeholder="例如 16, 32, 48"></label><div class="o-row"><button type="button" data-rhythm-analyze>分析节奏</button><button type="button" data-rhythm-restore>读取工程草稿</button></div><p data-rhythm-status role="status"></p>\
    <div data-rhythm-editor hidden><div data-rhythm-strip aria-hidden="true"></div><ol data-rhythm-cuts></ol>\
    <div class="w-rhythm-fields"><label>切点<select data-rhythm-cut></select></label><label>剪辑帧（可拖动）<input data-rhythm-frame aria-label="剪辑切点帧" type="range" step="1"></label><output data-rhythm-value></output><label><input data-rhythm-snap type="checkbox">吸附到附近节奏标记</label></div>\
    <div class="w-rhythm-fields"><label>锁定镜头<select data-rhythm-lock-shot></select></label><label><input data-rhythm-locked type="checkbox">锁定这个镜头在草稿里的时长</label></div>\
    <div class="w-rhythm-fields"><label>小节起拍<select data-rhythm-bar-beat></select></label><label>每小节拍数<input data-rhythm-bar-size type="number" min="1" max="16" step="1" value="4"></label><button type="button" data-rhythm-bar-add>设置此处小节起拍</button><button type="button" data-rhythm-bar-clear>清除所有小节起拍</button></div><p data-rhythm-bars></p>\
    <details><summary>音轨时钟与切点建议</summary><p data-rhythm-clocks></p><ol data-rhythm-markers></ol></details>\
    <button type="button" data-rhythm-apply class="o-primary">将切点草稿写入工程</button></div>';
    const $=name=>host.querySelector('[data-rhythm-'+name+']');
    let draft=null,dirty=false,busy=false,disposed=false,restored=false;
    const sources=['music','dialogue','manual','music-offset','dialogue-offset'];
    const status=text=>{$('status').textContent=text;};
    const format=n=>n+' 帧 · '+(n/24).toFixed(3)+' 秒';
    function options(select,rows,wanted){
        const current=wanted??select.value;
        select.replaceChildren(...rows.map(([v,text])=>{const option=node('option',text);option.value=v;return option;}));
        if(rows.some(([v])=>v===current))select.value=current;
    }
    const available=()=>assets().filter(row=>['audio','video'].includes(row.kind)&&row.has_audio&&!row.missing);
    function assetOptions(){
        const rows=[['','不使用'],...available().map(row=>[row.id,row.name])];
        options($('music'),rows);options($('dialogue'),rows);
    }
    function hideDraft(){
        draft=null;dirty=false;$('editor').hidden=true;loadInputs();
    }
    function refreshControls(){
        const stale=draft&&inputsChanged();
        $('apply').disabled=!draft||!dirty||busy||stale;
        $('analyze').disabled=$('restore').disabled=busy;
        for(const name of sources)$(name).disabled=busy;
        if(!draft)return;
        $('editor').hidden=Boolean(stale);
        if(stale)return;
        const cut=draft.cut,index=Number($('cut').value),frame=$('frame');
        $('cut').disabled=busy||cut.positions.length<=2;
        $('lock-shot').disabled=$('locked').disabled=$('snap').disabled=busy;
        $('bar-beat').disabled=$('bar-size').disabled=$('bar-add').disabled=busy||!draft.beats.length;
        $('bar-clear').disabled=busy||!draft.bars.length;
        const allowed=index>0&&index<cut.positions.length-1;
        frame.disabled=busy||!allowed||cut.locked[index-1]||cut.locked[index]||cut.positions[index+1]-cut.positions[index-1]<2;
        // While disabled for the request, keep the user's control values visible.
        // Only reconcile them to the server-approved draft after the request.
        if(busy)return;
        $('snap').checked=cut.snap;
        $('locked').checked=Boolean(cut.locked[Number($('lock-shot').value)]);
        if(allowed){frame.min=cut.positions[index-1]+1;frame.max=cut.positions[index+1]-1;frame.value=cut.positions[index];}
        $('value').textContent=allowed?format(cut.positions[index])+(cut.locked[index-1]||cut.locked[index]?' · 相邻镜头已锁定':''):'仅一镜，无内部切点';
    }
    function draw(){
        if(!draft){$('editor').hidden=true;refreshControls();return;}
        const cut=draft.cut,end=cut.positions.at(-1),strips=$('strip'),cuts=$('cuts'),markers=$('markers');
        options($('cut'),cut.positions.slice(1,-1).map((value,i)=>[String(i+1),'第 '+(i+1)+' / '+(i+2)+' 镜之间 · '+value+' 帧']));
        options($('lock-shot'),film.entries.map((entry,i)=>[String(i),(i+1)+' · '+entry.name]));
        const music=draft.tracks.music,offset=music?.offset_frames??0,rate=music?.decoded.sample_rate??24;
        const beatRows=draft.beats.map(beat=>[String(beat.sample),label[beat.kind]+' · '+(beat.sample/rate+offset/24).toFixed(3)+' 秒']);
        options($('bar-beat'),beatRows);
        $('bars').textContent=draft.bars.length?draft.bars.map(row=>(row.sample/rate+offset/24).toFixed(3)+' 秒起，每 '+row.beats_per_bar+' 拍').join('；'):'小节不自动猜测；选择拍点并设置每小节拍数。';
        $('clocks').textContent=Object.entries(draft.tracks).filter(([,track])=>track).map(([key,track])=>(key==='music'?'音乐':'对白')+' · '+track.decoded.sample_rate+'Hz · '+track.decoded.channels+' 声道 · '+track.decoded.samples+' 样本 · 起点 '+track.offset_frames+' 帧').join('；')||'手标剪辑帧；未分析音乐源。';
        strips.replaceChildren();cuts.replaceChildren();markers.replaceChildren();
        const visible=cut.markers.length>600?cut.markers.filter((_,i)=>i%Math.ceil(cut.markers.length/600)===0):cut.markers;
        for(const row of visible){
            const marker=node('i');marker.dataset.rhythmMark=row.kind;marker.style.left=(100*row.frame/end)+'%';strips.append(marker);
            const li=node('li',label[row.kind]+' · '+format(row.frame));li.dataset.rhythmMarker=row.kind;
            li.dataset.rhythmMarkerFrame=row.frame;markers.append(li);
        }
        if(visible.length!==cut.markers.length)markers.append(node('li','标记较多，仅缩略显示；吸附仍使用完整数据。'));
        for(const [i,endFrame] of cut.positions.entries()){
            const line=node('b');line.style.left=(100*endFrame/end)+'%';strips.append(line);
            if(i){
                const li=node('li','第 '+i+' 镜 · '+cut.positions[i-1]+'–'+endFrame+' 帧 · 时长 '+(endFrame-cut.positions[i-1])+' 帧'+(cut.locked[i-1]?'（已锁）':''));
                li.dataset.rhythmRange=i-1;cuts.append(li);
            }
        }
        $('editor').hidden=false;refreshControls();
    }
    function loadInputs(){
        for(const name of ['music','dialogue']){
            $(name).value=draft?.tracks[name]?.asset_id??'';
            $(name+'-offset').value=draft?.tracks[name]?.offset_frames??0;
        }
        $('manual').value=!draft||draft.tracks.music?'':draft.beats.map(row=>row.sample).join(', ');
        analyzedInputs=JSON.stringify(analysisInput());
    }
    async function run(action,value){
        if(disposed||busy)return;
        busy=true;refreshControls();
        try{
            const result=await api(film,action,value);
            if(disposed||!result)return;
            if(result.status==='stale'){hideDraft();status('上次草稿对应旧的画面顺序或采用范围。不会套用，请按当前固定清单重新分析。');return;}
            if(result.status==='empty'){hideDraft();status('本工程还没有节奏草稿。');return;}
            draft=result.draft;dirty=action!=='restore';if(action!=='edit')loadInputs();
            draw();
            status(action==='restore'?'已读取对应的固定画面与音轨，原剪辑帧保留。':'已更新独立切点草稿；未改成片或采样时钟。');
        }catch(error){if(!disposed){draw();status(error.message);}}
        finally{busy=false;if(!disposed)refreshControls();}
    }
    function edit(command){if(draft)run('edit',{draft,command});}
    function track(name){
        const id=$(name).value;
        if(!id)return null;
        const raw=$(name+'-offset').valueAsNumber;
        if(!Number.isSafeInteger(raw))throw Error('起点偏移必须为整数剪辑帧。');
        return {asset_id:id,offset_frames:raw};
    }
    function analysisInput(){
        const text=$('manual').value.trim();
        const parts=text?text.split(/[,，、\s]+/):[];
        if(parts.some(value=>!/^\d+$/.test(value)))throw Error('手标拍点只填写整数剪辑帧。');
        return {music:track('music'),dialogue:track('dialogue'),manual:parts.map(Number)};
    }
    let analyzedInputs=JSON.stringify(analysisInput());
    function inputsChanged(){
        try{return JSON.stringify(analysisInput())!==analyzedInputs;}
        catch{return true;}
    }
    const isDirty=()=>dirty||inputsChanged();
    function sourceChanged(event){
        if(busy||!sources.some(name=>event.target===$(name)))return;
        refreshControls();
        if(draft)status(inputsChanged()?'节奏输入已变化，请重新分析，或恢复原输入继续编辑原草稿。':'节奏输入与原草稿一致，可继续编辑。');
    }
    host.addEventListener('input',sourceChanged);
    host.addEventListener('change',sourceChanged);
    host.addEventListener('toggle',()=>{if(host.open&&!restored){restored=true;assetOptions();run('restore',null);}});
    $('frame').addEventListener('input',()=>{$('value').textContent=format(Number($('frame').value))+' · 预览拖动';});
    host.addEventListener('change',event=>{
        if(busy)return;
        const target=event.target;
        if(target===$('frame'))edit({op:'move',index:Number($('cut').value),frame:Number(target.value)});
        else if(target===$('snap'))edit({op:'snap',enabled:target.checked});
        else if(target===$('locked'))edit({op:'lock',shot_index:Number($('lock-shot').value),locked:target.checked});
        else if(target===$('cut')||target===$('lock-shot'))refreshControls();
    });
    host.addEventListener('click',event=>{
        if(busy)return;
        const button=event.target.closest('button');if(!button)return;
        try{
            if(button===$('analyze')){
                const input=analysisInput();
                if(dirty&&!confirm('重新分析会替换还未写入工程的切点草稿。继续吗？'))return;
                status('正在解码音轨并测量节奏，不会提交生成。');
                run('analyze',input);
            }else if(button===$('restore')){
                if(!isDirty()||confirm('放弃本面板未写入工程的节奏编辑？'))run('restore',null);
            }else if(button===$('bar-add')){
                const sample=Number($('bar-beat').value),beats_per_bar=$('bar-size').valueAsNumber;
                if(!$('bar-beat').value||!Number.isSafeInteger(beats_per_bar))throw Error('请选择实际拍点与每小节拍数。');
                const anchors=[...draft.bars.filter(row=>row.sample!==sample),{sample,beats_per_bar}].sort((a,b)=>a.sample-b.sample);
                edit({op:'bars',anchors});
            }else if(button===$('bar-clear'))edit({op:'bars',anchors:[]});
            else if(button===$('apply')&&draft&&dirty&&!inputsChanged()){
                apply(film,structuredClone(draft));dirty=false;refreshControls();
                status('已写入工程草稿，可撤销；请保存项目。成片、采用范围和采样不变。');
            }
        }catch(error){status(error.message);}
    });
    refreshControls();
    return {isDirty,dispose(){disposed=true;}};
}
