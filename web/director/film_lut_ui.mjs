// Only the explicit MP4 export consumes this optional artist LUT.
export function createFilmLutControls({host,film,api,dimensions,sourceFrame,dimensionsFields}) {
    host.innerHTML='<summary>可选调色 · 3D LUT</summary><p class="o-tip">预览当前帧与 MP4 导出共用同一色彩变换。不会改提示词、原片、原声音轨或剪辑包。播放器继续播放未调色的原片。</p><label>载入你已有的 .cube <input type="file" accept=".cube" data-lut-file></label><label class="o-check"><input type="checkbox" data-lut-enable disabled>将此 LUT 用于整片 MP4</label><label>未标记的素材<select data-lut-range><option value="deny">不猜测，要求有效标记</option><option value="limited">我确认是 BT.709 SDR，未标记范围按有限处理</option><option value="full">我确认是 BT.709 SDR，未标记范围按全范围处理</option></select></label><p class="o-tip">仅处理 BT.709 SDR；不把 HDR 当 SDR。超出 SDR 的值会截断，不自动修复过曝。</p><button type="button" data-lut-preview>对照预览当前帧</button><p role="status" data-lut-status></p><div class="w-lut-preview" data-lut-images></div>';
    const find=selector=>host.querySelector(selector);
    const file=find('[data-lut-file]'),enabled=find('[data-lut-enable]'),range=find('[data-lut-range]');
    const preview=find('[data-lut-preview]'),status=find('[data-lut-status]'),images=find('[data-lut-images]');
    let selected=null, request=null, upload=null, urls=[], gone=false;
    function resetPreview(){
        request?.abort();request=null;images.replaceChildren();
        urls.forEach(url=>URL.revokeObjectURL(url));urls=[];
        preview.disabled=!!upload;
    }
    function describe(){
        if(upload)return '正在检查 .cube 文件…';
        if(!selected)return '默认关闭，使用原片颜色。';
        const table=selected.meta;
        return (enabled.checked?'已启用：':'未启用：')+selected.name+' · '+table.size+'³ · SHA '+table.sha256.slice(0,12)+
            (table.table_outside_sdr?' · 表内有超出 SDR 的数值，可能出现高光或阴影截断。':'');
    }
    function changed(){
        resetPreview();status.textContent=describe();
    }
    function binding(){
        if(upload)throw Error('LUT 校验还没完成；为避免用错颜色，请等它结束。');
        return selected&&enabled.checked?{sha256:selected.meta.sha256,untagged_range:range.value}:null;
    }
    const onFile=async()=>{
        const pick=file.files?.[0];
        upload?.abort();upload=null;selected=null;enabled.checked=false;enabled.disabled=true;
        resetPreview();
        if(!pick){status.textContent=describe();return;}
        if(!/\.cube$/i.test(pick.name)||!pick.size||pick.size>16*1024*1024){
            file.value='';status.textContent='请选择不超过 16 MiB 的 .cube；LUT 未启用。';return;
        }
        const task=new AbortController();upload=task;preview.disabled=true;status.textContent=describe();
        try{
            const meta=await api.upload(film,pick,task.signal);
            if(upload!==task||gone)return;
            selected={meta,name:pick.name};
            enabled.disabled=false;
        }catch(error){
            if(upload!==task||gone)return;
            status.textContent=error.message+'；LUT 未启用。';return;
        }finally{
            if(upload===task){upload=null;preview.disabled=false;}
        }
        if(!gone)status.textContent=describe()+'；勾选后才参与导出。';
    };
    file.addEventListener('change',onFile);
    enabled.addEventListener('change',changed);
    range.addEventListener('change',changed);
    for(const field of dimensionsFields)field.addEventListener('input',changed);
    preview.onclick=async()=>{
        resetPreview();
        const task=new AbortController();request=task;preview.disabled=true;
        const live=()=>request===task&&!gone;
        try{
            const options={...sourceFrame(),...dimensions()},grade=binding();
            status.textContent='正在按导出画布计算第 '+(options.index+1)+' 镜、源帧 '+options.frame+'…';
            const plain=await api.preview(film,{...options,lut:null},task.signal);
            const graded=grade?await api.preview(film,{...options,lut:grade},task.signal):null;
            if(!live())return;
            for(const [label,blob] of [['LUT 关闭',plain],['LUT 开启',graded]]){
                if(!blob)continue;
                const figure=document.createElement('figure'),img=document.createElement('img'),caption=document.createElement('figcaption');
                const url=URL.createObjectURL(blob);urls.push(url);
                img.alt=label+'的同帧预览';img.src=url;
                caption.textContent=label+' · '+options.width+'×'+options.height+' · 源帧 '+options.frame;
                figure.append(img,caption);images.append(figure);
            }
            status.textContent=describe()+' · 预览未经过最终 H.264 有损压缩。';
        }catch(error){if(live())status.textContent='未生成调色预览：'+error.message;}
        finally{if(live()){request=null;preview.disabled=false;}}
    };
    return {binding,onShot:changed,dispose(){
        gone=true;upload?.abort();upload=null;resetPreview();
        for(const field of dimensionsFields)field.removeEventListener('input',changed);
    }};
}
