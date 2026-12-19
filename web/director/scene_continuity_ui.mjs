import {directorUUID} from './session.mjs';

const empty=()=>({version:1,roles:{},props:{},scenes:[],shots:{}});
const shotDefaults=()=>({role_overrides:{},moves:{},watch:[],beats:[],reviewed:{}});
const levels={project:'全片',scene:'场次',shot:'镜头'};
const reviewNames={reviewed:'已核对',stale:'待重新核对',unchecked:'尚未核对',conflict:'持有人冲突'};
const keyPattern=/^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$/;
function node(tag,text){const el=document.createElement(tag);if(text!==undefined)el.textContent=text;return el;}

export function createSceneContinuityPanel(host,{snapshot,submit,inspect}){
    host.innerHTML='<summary>场次连续性 · 角色、道具与动作覆盖</summary><p class="o-tip">记录创作声明，不是识别结果；不会改台词、覆盖作者稿或阻止生成。先设置全片，再为场次与本镜指定例外。</p>\
    <fieldset><legend>全片定义</legend><div class="w-scene-fields"><label>角色 ID<input data-sc-role-id placeholder="A" maxlength="48"></label><label>角色名称<input data-sc-role-name maxlength="4096"></label><button type="button" data-sc-action="role">新增／更新角色</button></div>\
    <div class="w-scene-fields"><label>道具 ID<input data-sc-prop-id placeholder="key" maxlength="48"></label><label>道具名称<input data-sc-prop-name maxlength="4096"></label><label>全片默认持有人<select data-sc-prop-holder></select></label><button type="button" data-sc-action="prop">新增／更新道具</button></div><p data-sc-global></p></fieldset>\
    <fieldset><legend>场次和镜头</legend><div class="w-scene-fields"><label>场次<select data-sc-scene></select></label><label>新场次或新名称<input data-sc-scene-name maxlength="4096"></label><button type="button" data-sc-action="scene">新增场次</button><button type="button" data-sc-action="rename">更新名称</button></div>\
    <div class="w-scene-fields"><label>镜头<select data-sc-shot></select></label><button type="button" data-sc-action="assign">分配到此场</button><button type="button" data-sc-action="unassign">移出此场</button></div><p data-sc-members></p>\
    <details><summary>覆盖角色与场次起始持有人</summary><div class="w-scene-fields"><label>角色<select data-sc-over-role></select></label><label>层级<select data-sc-role-scope><option value="scene">场次</option><option value="shot">选中镜头</option></select></label><label>角色覆盖说明<input data-sc-over-text maxlength="4096"></label><button type="button" data-sc-action="override">设为覆盖</button><button type="button" data-sc-action="inherit">恢复继承</button></div>\
    <div class="w-scene-fields"><label>道具<select data-sc-start-prop></select></label><label>场次起始持有人<select data-sc-start-holder></select></label><button type="button" data-sc-action="start">设为场次起始</button><button type="button" data-sc-action="start-inherit">跟随全片默认</button></div></details>\
    <details><summary>道具交接与本镜跟踪</summary><div class="w-scene-fields"><label>道具<select data-sc-move-prop></select></label><label>交出<select data-sc-from></select></label><label>接收<select data-sc-to></select></label><button type="button" data-sc-action="move">声明交接</button><button type="button" data-sc-action="remove-move">移除交接</button></div><div data-sc-watch></div><p data-sc-moves></p></details>\
    <details><summary>动作节拍与本镜覆盖</summary><div class="w-scene-fields"><label>节拍 ID<input data-sc-beat-id placeholder="handover" maxlength="48"></label><label>可见动作<input data-sc-beat-text maxlength="4096"></label><button type="button" data-sc-action="beat">新增／更新节拍</button><button type="button" data-sc-action="remove-beat">移除节拍</button></div><div data-sc-beats></div></details></fieldset>\
    <div class="o-row"><button type="button" data-sc-action="apply" class="o-primary">应用连续性声明</button><button type="button" data-sc-action="read">核对当前设置</button><button type="button" data-sc-action="discard">放弃面板内未应用编辑</button></div><p data-sc-status role="status"></p><div data-sc-report></div>';
    const $=name=>host.querySelector('[data-sc-'+name+']');
    const names=()=>new Map(snapshot().doc.shots.map((shot,i)=>[shot.id,'第 '+(i+1)+' 镜 · '+(shot.name||'未命名')]));
    const saved=()=>snapshot().doc.sceneContinuity;
    let ledger=empty(),dirty=false,running=false,epoch=0,report=null;
    const status=message=>{$('status').textContent=message;};
    const read=name=>$(name).value;
    const sorted=object=>Object.entries(object).sort(([a],[b])=>a.localeCompare(b));
    const inScene=()=>ledger.scenes.find(scene=>scene.id===read('scene'));
    const subject=()=>read('shot');
    const roleName=id=>id===null?'未绑定':(Object.hasOwn(ledger.roles,id)?ledger.roles[id]+'（'+id+'）':id);
    function fill(name,items,prefer){
        const select=$(name),current=prefer??select.value;
        select.replaceChildren(...items.map(([value,title])=>{const o=node('option',title);o.value=value;return o;}));
        if(items.some(([id])=>id===current))select.value=current;
    }
    function text(name){const value=read(name).trim();if(!value)throw Error('请填写相应名称或说明');return value;}
    function key(name){const value=text(name);if(!keyPattern.test(value))throw Error('ID 用字母、数字、下划线、短横线或点，最长 48 位');return value;}
    function select(name,label){const value=read(name);if(!value)throw Error('请先选择'+label);return value;}
    function sceneRequired(){const scene=inScene();if(!scene)throw Error('请先新增或选择场次');return scene;}
    function memberRequired(){
        const scene=sceneRequired(),id=select('shot','镜头');
        if(!scene.shots.includes(id))throw Error('请先把所选镜头分配到此场');
        return id;
    }
    function entry(id){return ledger.shots[id]??(ledger.shots[id]=shotDefaults());}
    function options(){
        const roles=sorted(ledger.roles).map(([id,name])=>[id,name+'（'+id+'）']);
        const props=sorted(ledger.props).map(([id,item])=>[id,item.name+'（'+id+'）']);
        for(const name of ['prop-holder','start-holder','from','to'])fill(name,[['','未绑定'],...roles]);
        fill('over-role',roles);
        for(const name of ['start-prop','move-prop'])fill(name,props);
        $('global').textContent='角色：'+(roles.map(([,name])=>name).join('、')||'无')+'；道具：'+(props.map(([id,name])=>name+' · '+roleName(ledger.props[id].holder)).join('、')||'无');
    }
    function box(parent,type,id,title,checked){
        const label=node('label'),input=node('input');
        input.type='checkbox';input.checked=checked;input.value=id;
        input.dataset.sceneToggle=type;label.append(input,document.createTextNode(title));parent.append(label);
    }
    function form(sceneID,shotID){
        fill('scene',ledger.scenes.map(scene=>[scene.id,scene.name]),sceneID);
        const scene=inScene(),ids=names();
        fill('shot',[...ids].map(([id,name])=>[id,(scene?.shots.includes(id)?'✓ ': '')+name]),
             shotID??read('shot')??snapshot().current);
        const id=subject(),local=ledger.shots[id];
        const owned=!!scene?.shots.includes(id);
        const members=scene?.shots.filter(id=>ids.has(id)).map(id=>ids.get(id));
        $('members').textContent='本场镜头：'+(members?.join('、')||'无');
        for(const name of ['watch','beats'])$(name).replaceChildren();
        if(!owned){
            for(const name of ['watch','beats'])$(name).textContent='需先把所选镜头分配到本场。';
            $('moves').textContent='';return;
        }
        for(const [id,prop] of sorted(ledger.props))box($('watch'),'watch',id,'跟踪 '+prop.name,local?.watch.includes(id)??false);
        for(const [id,title] of sorted(scene.beats))box($('beats'),'beats',id,title,local?.beats.includes(id)??false);
        $('moves').textContent=sorted(local?.moves??{}).map(([prop,move])=>ledger.props[prop].name+'：'+roleName(move.from)+' → '+roleName(move.to)).join('；');
    }
    function realm(at,heading,values){
        const items=Object.entries(values).map(([key,role])=>key+' · '+role.value+'（'+levels[role.level]+'）');
        at.append(node('p',heading+'：'+(items.join('；')||'无')));
    }
    function render(){
        const out=$('report');out.replaceChildren();
        if(!report||dirty)return;
        if(report.orphan_shots.length)out.append(node('p','有 '+report.orphan_shots.length+' 个已删除镜头的旧声明；不会套到其它镜头。'));
        const lookup=names(),scene=inScene(),summary=report.scenes.find(item=>item.id===scene?.id);
        if(!summary){out.append(node('p','暂无场次核对。'));return;}
        const labels=Object.fromEntries(sorted(ledger.roles).map(([id,name])=>[id,{value:name,level:'project'}]));
        realm(out,'全片角色来源',labels);
        realm(out,'本场生效角色',summary.roles);
        const coverage=node('ul');coverage.dataset.scCoverage='';
        for(const beat of summary.coverage){
            const line=node('li',(beat.state==='covered'?'已覆盖':'无镜头覆盖')+' · '+beat.text+(beat.shot_ids.length?' · '+beat.shot_ids.map(id=>lookup.get(id)).join('、'):''));
            line.dataset.scBeatState=beat.state;coverage.append(line);
        }
        if(coverage.children.length)out.append(node('h4','动作覆盖（不作为台词）'),coverage);
        for(const shot of summary.shots){
            const block=node('section');block.dataset.scReportShot=shot.shot_id;
            block.append(node('h4',lookup.get(shot.shot_id)??shot.shot_id));
            realm(block,'本镜生效角色',shot.roles);
            for(const [prop,item] of Object.entries(shot.props)){
                const line=node('div');line.dataset.scReportProp=prop;line.dataset.scReview=item.review;
                line.append(node('span',item.start.name+'：'+roleName(item.start.holder)+'（'+levels[item.start.level]+'） → '+roleName(item.end.holder)+' · '+reviewNames[item.review]));
                if(item.source_shots.length)line.append(node('small','；依赖 '+item.source_shots.map(id=>lookup.get(id)).join('、')));
                if(item.review==='conflict')line.append(node('small','；保留声明 '+roleName(item.proposed_move.from)+' → '+roleName(item.proposed_move.to)+'，未覆盖原状态'));
                else if(item.review!=='reviewed'){
                    const check=node('button','核对该项');check.type='button';check.dataset.scAction='confirm';
                    Object.assign(check.dataset,{scShotId:shot.shot_id,scPropId:prop,scHash:item.input_sha256});line.append(check);
                }
                block.append(line);
            }
            out.append(block);
        }
    }
    function changed(){dirty=true;report=null;options();form();render();status('本面板有未应用编辑。应用后再保存项目。');}
    function reset(){
        epoch++;running=false;dirty=false;ledger=structuredClone(saved()??empty());report=null;
        options();form(undefined,snapshot().current);render();status('仅编辑声明，不自动保存或提交生成。');
    }
    function invalidateReport(){
        if(!report)return;
        report=null;render();status('草稿已变化，请重新核对当前设置。');
    }
    function show(result){if(result?.scene_continuity){report=result.scene_continuity;render();}}
    async function request(operation,value){
        if(running)return;
        const ticket=epoch;
        running=true;
        try{
            if(operation==='read'&&dirty)throw Error('请先应用或放弃面板内的编辑，再核对。');
            if(operation==='continuity_review'&&dirty)throw Error('请先应用当前声明，再核对。');
            status(operation==='read'?'正在只读核对场次…':'正在应用连续性声明…');
            const result=operation==='read'?await inspect():await submit(operation,value);
            if(ticket!==epoch)return;
            if(!result){status('未确认完成，当前编辑保留；可查看面板上方提示后重试。');return;}
            if(operation!=='read'){dirty=false;ledger=structuredClone(result.project.doc.sceneContinuity);options();form();}
            show(result);
            status(operation==='read'?'已核对。冲突与未覆盖仅作提示。':'已应用到项目草稿；请保存项目。');
        }catch(error){if(epoch===ticket)status(error.message);}
        finally{if(epoch===ticket)running=false;}
    }
    host.addEventListener('change',event=>{
        if(event.target===$('scene')||event.target===$('shot')){form();render();return;}
        const type=event.target.dataset.sceneToggle;
        if(!type||running)return;
        try{
            const row=entry(memberRequired()),id=event.target.value;
            row[type]=event.target.checked?[...new Set([...row[type],id])]:row[type].filter(key=>key!==id);
            changed();
        }catch(error){status(error.message);}
    });
    host.addEventListener('click',event=>{
        const button=event.target.closest('[data-sc-action]');if(!button||running)return;
        const action=button.dataset.scAction;
        try{
            if(action==='read'){request('read');return;}
            if(action==='apply'){if(!dirty)throw Error('没有未应用的变更。');request('continuity_update',structuredClone(ledger));return;}
            if(action==='confirm'){request('continuity_review',{review_shot_id:button.dataset.scShotId,prop:button.dataset.scPropId,input_sha256:button.dataset.scHash});return;}
            if(action==='discard'){if(dirty&&!confirm('放弃还未应用到工程的连续性编辑？'))return;reset();request('read');return;}
            if(action==='role')ledger.roles[key('role-id')]=text('role-name');
            else if(action==='prop')ledger.props[key('prop-id')]={name:text('prop-name'),holder:read('prop-holder')||null};
            else if(action==='scene'){
                const id=directorUUID();ledger.scenes.push({id,name:text('scene-name'),shots:[],role_overrides:{},prop_start:{},beats:{}});
                changed();form(id);return;
            }else if(action==='rename')sceneRequired().name=text('scene-name');
            else if(action==='assign'||action==='unassign'){
                const scene=sceneRequired(),id=select('shot','镜头');
                const previous=ledger.scenes.find(other=>other.shots.includes(id));
                if(action==='unassign'&&previous!==scene)throw Error('这镜不属于当前场次。');
                if(previous!==scene||action==='unassign'){
                    if(ledger.shots[id]?.beats.length)throw Error('请先在原场取消这个镜头的动作覆盖，再移动。');
                    if(previous)previous.shots=previous.shots.filter(key=>key!==id);
                    if(action==='assign')scene.shots.push(id);
                }
            }else if(action==='override'||action==='inherit'){
                const role=select('over-role','角色'),scope=read('role-scope');
                const target=scope==='shot'?entry(memberRequired()):sceneRequired();
                if(action==='inherit')delete target.role_overrides[role];
                else target.role_overrides[role]=text('over-text');
            }else if(action==='start'||action==='start-inherit'){
                const target=sceneRequired(),prop=select('start-prop','道具');
                if(action==='start-inherit')delete target.prop_start[prop];
                else target.prop_start[prop]=read('start-holder')||null;
            }else if(action==='move'||action==='remove-move'){
                const row=entry(memberRequired()),prop=select('move-prop','道具');
                if(action==='remove-move')delete row.moves[prop];
                else{
                    const from=read('from')||null,to=read('to')||null;
                    if(from===to)throw Error('交出人与接收人须不同。');
                    row.moves[prop]={from,to};
                }
            }else if(action==='beat'||action==='remove-beat'){
                const scene=sceneRequired(),id=key('beat-id');
                if(action==='beat')scene.beats[id]=text('beat-text');
                else{
                    const covering=scene.shots.filter(shot=>ledger.shots[shot]?.beats.includes(id));
                    const current=names();
                    if(covering.some(shot=>current.has(shot)))throw Error('请先取消对应镜头的动作覆盖。');
                    if(covering.length&&!confirm('此节拍仍由 '+covering.length+' 个已删除镜头引用。确认移除该节拍及这些旧引用？'))return;
                    for(const shot of covering)ledger.shots[shot].beats=ledger.shots[shot].beats.filter(beat=>beat!==id);
                    delete scene.beats[id];
                }
            }else return;
            changed();
        }catch(error){status(error.message);}
    });
    host.addEventListener('toggle',()=>{if(host.open&&!dirty&&!report&&saved())request('read');});
    return {reset,invalidateReport,isDirty:()=>dirty};
}
