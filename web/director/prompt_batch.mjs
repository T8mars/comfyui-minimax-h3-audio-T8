// Named-line changes against the existing plain-text drafts. No parsing or
// rewriting adjacent prose, aliases, sound decisions or event timing.
const draftFor=(shot,scope)=>scope==='active'?(shot.writingMode==='advanced'?'prompt':'simplePrompt'):scope==='advanced'?'prompt':'simplePrompt';
function labelOf(line){
    const colon=line.search(/[:：]/);
    if(colon<0)return;
    const name=line.slice(0,colon).trim(),payload=line.slice(colon+1).trimStart();
    if(name)return {name,payload,prefix:line.slice(0,line.length-payload.length)};
}
const includesLock=(text,locks)=>locks.length>0&&text.split(/[；;。|｜，,、]/).some(part=>locks.includes(labelOf(part)?.name));
const heading=name=>typeof name==='string'&&name.trim()===name&&name.length>0&&name.length<=40&&!/[:：\r\n@<>]/.test(name);
const tokens=text=>text.match(/@(?:missing_)?(?:image|video|audio)\d+\b|<(?:Picture|Video|Audio)\s+\d+>/giu)||[];

function validateEdits(edits,locks){
    if(!Array.isArray(edits)||!edits.length||edits.length>30||!Array.isArray(locks)||locks.some(label=>!heading(label)))throw Error('请明确设置待改字段和保留字段。');
    const names=new Set(),locked=new Set(locks);
    return edits.map(edit=>{
        if(!edit||!heading(edit.label)||names.has(edit.label)||!['set','clear'].includes(edit.mode)||typeof edit.value!=='string'||
            /[\r\n]/.test(edit.value)||edit.value.length>4000||edit.mode==='set'&&!edit.value.trim()||edit.mode==='clear'&&edit.value!=='')throw Error('每个字段只出现一次；填一行非空内容，或明确选择清空。');
        names.add(edit.label);
        return {label:edit.label,mode:edit.mode,value:edit.value,locked:locked.has(edit.label),locks:[...locked]};
    });
}

function describe(text,row){
    const lines=text.split(/(\r\n|\r|\n)/),matches=[];
    for(let i=0;i<lines.length;i+=2){const found=labelOf(lines[i]);if(found?.name===row.label)matches.push({i,found});}
    const match=matches[0];
    if(row.locked)return {state:'locked',before:null,after:null};
    if(matches.length>1)return {state:'ambiguous',before:null,after:null};
    if(!match){
        if(row.mode==='clear')return {state:'unchanged',before:null,after:null};
        if(includesLock(row.value,row.locks))return {state:'inline_lock',before:null,after:row.value};
        return {state:tokens(row.value).length?'references':'add',before:null,after:row.value};
    }
    const before=match.found.payload,after=row.value;
    if(before===after)return {state:'unchanged',before,after};
    if(includesLock(before,row.locks)||includesLock(after,row.locks))return {state:'inline_lock',before,after:null};
    // Existing Comfy references are identities, not text eligible to be
    // re-numbered or removed accidentally in a multi-shot edit.
    if(JSON.stringify(tokens(before))!==JSON.stringify(tokens(after)))return {state:'references',before,after};
    return {state:row.mode==='clear'?'clear':'change',before,after};
}

function rewrite(text,row){
    const lines=text.split(/(\r\n|\r|\n)/);
    if(row.state==='add'){
        const sep=lines[1]||'\n',suffix=/[\r\n]$/.test(text);
        return text+(text&&!suffix?sep:'')+row.label+'：'+row.after+(suffix?sep:'');
    }
    for(let i=0;i<lines.length;i+=2){
        const found=labelOf(lines[i]);if(found?.name!==row.label)continue;
        lines[i]=found.prefix+row.after;
        break;
    }
    return lines.join('');
}

export function planPromptBatch({doc,shotIds,scope='active',edits,locks=[]}){
    if(!doc||!Array.isArray(doc.shots)||!Array.isArray(shotIds)||!shotIds.length||new Set(shotIds).size!==shotIds.length||
        shotIds.some(id=>!doc.shots.some(shot=>shot.id===id))||!['active','simple','advanced'].includes(scope))throw Error('请选择本工程内的明确目标镜头和提示词草稿。');
    const specs=validateEdits(edits,locks),rows=[];
    for(const [index,shot] of doc.shots.entries()){
        if(!shotIds.includes(shot.id))continue;
        const field=draftFor(shot,scope),text=shot[field];
        if(typeof text!=='string')throw Error('目标草稿字段缺失，不能猜测合并。');
        for(const spec of specs)rows.push({id:String(rows.length),shotId:shot.id,shotNumber:index+1,shotName:shot.name,field,label:spec.label,...describe(text,spec)});
    }
    return {source:JSON.stringify(doc),rows,intent:{shotIds:[...shotIds],scope,edits:structuredClone(edits),locks:[...locks]}};
}

export function applyPromptBatch(doc,plan,accepted){
    if(plan?.source!==JSON.stringify(doc))throw Error('预览后工程发生变化，请重新预览；未写入任何镜头。');
    const {rows}=planPromptBatch({...plan.intent,doc});
    if(!Array.isArray(accepted)||!accepted.length||new Set(accepted).size!==accepted.length||
        accepted.some(id=>!rows.some(row=>row.id===id&&['add','change','clear'].includes(row.state))))throw Error('请选择至少一项可接受变更，锁定或不明确的行不能应用。');
    const next=structuredClone(doc),changed=new Set();
    for(const row of rows.filter(item=>accepted.includes(item.id))){
        const shot=next.shots.find(item=>item.id===row.shotId);
        shot[row.field]=rewrite(shot[row.field],row);
        shot[row.field==='prompt'?'advancedInitialized':'simpleInitialized']=true;
        changed.add(shot.id);
    }
    for(const shot of next.shots)if(changed.has(shot.id))shot.rev++;
    return {doc:next,changedShotIds:[...changed],applied:accepted.length};
}
