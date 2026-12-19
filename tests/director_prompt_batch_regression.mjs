import assert from 'node:assert/strict';
import test from 'node:test';
import {applyPromptBatch,planPromptBatch} from '../web/director/prompt_batch.mjs';

const make=(id,lighting,mode='simple')=>({id,name:id,rev:7,writingMode:mode,simpleInitialized:true,advancedInitialized:true,
    simplePrompt:'对白：你好 @image2\r\n灯光 ： '+lighting+'  \r\n时间：0–48 帧\r\n备注：保留双空格  \r\n',
    prompt:'灯光：高级稿暖光\n对白：重叠声',refs:['ref-'+id],events:[{id:'event-'+id,start:0,end:2,text:'@audio1 原台词\n原动作'}]});

test('two selected shots, exact byte preservation, one declined row, independent advanced drafts',()=>{
    const doc={global:'灯光：全片不改',shots:[make('one','日光'),make('two','补光'),make('three','窗光')]};
    const snapshot=structuredClone(doc);
    const plan=planPromptBatch({doc,shotIds:['one','two'],edits:[{label:'灯光',mode:'set',value:'侧后方蓝光'},
        {label:'对白',mode:'clear',value:''},{label:'备注',mode:'set',value:'不接受'}],locks:['对白','时间']});
    assert.deepEqual(plan.rows.map(row=>row.state),['change','locked','change','change','locked','change']);
    const out=applyPromptBatch(doc,plan,plan.rows.filter(row=>row.label==='灯光').map(row=>row.id));
    assert.deepEqual(out.changedShotIds,['one','two']);
    assert.deepEqual(out.doc.shots[0],{...snapshot.shots[0],rev:8,simplePrompt:snapshot.shots[0].simplePrompt.replace('日光  ','侧后方蓝光')});
    assert.deepEqual(out.doc.shots[1],{...snapshot.shots[1],rev:8,simplePrompt:snapshot.shots[1].simplePrompt.replace('补光  ','侧后方蓝光')});
    assert.deepEqual(out.doc.shots[2],snapshot.shots[2]);assert.deepEqual(doc,snapshot);
    assert.throws(()=>applyPromptBatch(doc,plan,['1']),/锁定/);
    const reopened=JSON.parse(JSON.stringify(out.doc));assert.deepEqual(reopened,out.doc);
});

test('explicit add and clear, duplicates and changed reference identities refuse, never change time events',()=>{
    const doc={shots:[make('one','窗光','advanced'),make('two','室内','advanced')]};
    doc.shots[0].prompt='灯光：逆光\n灯光：窗光\n参考：看 @image1\n';
    const plan=planPromptBatch({doc,shotIds:['one','two'],edits:[{label:'灯光',mode:'clear',value:''},
        {label:'参考',mode:'set',value:'看 @image3'},{label:'滤镜',mode:'set',value:'暖灰'}]});
    assert.deepEqual(plan.rows.map(row=>row.state),['ambiguous','references','add','clear','references','add']);
    const result=applyPromptBatch(doc,plan,['2','3','5']);
    assert.equal(result.doc.shots[0].prompt,doc.shots[0].prompt+'滤镜：暖灰\n');
    assert.equal(result.doc.shots[1].prompt,'灯光：\n对白：重叠声\n滤镜：暖灰');
    assert.deepEqual(result.doc.shots[1].events,doc.shots[1].events);
    assert.equal(result.doc.shots[1].rev,8,'one revision for two accepted fields');
    const stale=structuredClone(doc);stale.shots[0].events[0].text='改稿';
    assert.throws(()=>applyPromptBatch(stale,plan,['2']),/重新预览/);
});

test('recognizable embedded protected labels are left untouched',()=>{
    const doc={shots:[make('one','逆光；对白：你好')],global:''};
    const plan=planPromptBatch({doc,shotIds:['one'],edits:[{label:'灯光',mode:'set',value:'窗边日光'}],locks:['对白']});
    assert.equal(plan.rows[0].state,'inline_lock');
    assert.throws(()=>applyPromptBatch(doc,plan,['0']),/不能应用/);
});

test('inline locked fields survive Chinese and ASCII list punctuation, full-width indentation and additions',()=>{
    const doc={shots:[make('one','逆光，台词：保留'),make('two','逆光、　对白　: 原文'),make('three','逆光,对白: 原文')]};
    const plan=planPromptBatch({doc,shotIds:doc.shots.map(shot=>shot.id),locks:['对白','台词'],
        edits:[{label:'灯光',mode:'clear',value:''},{label:'动作',mode:'set',value:'微笑；台词：改写'}]});
    assert.deepEqual(plan.rows.map(row=>row.state),Array(6).fill('inline_lock'));
    for(const row of plan.rows)assert.throws(()=>applyPromptBatch(doc,plan,[row.id]),/不能应用/);
    const change=planPromptBatch({doc:{shots:[make('one','逆光，保留对白意图')]},shotIds:['one'],locks:['对白'],
        edits:[{label:'灯光',mode:'set',value:'冷光，远处背光'}]});
    assert.equal(change.rows[0].state,'change');
});

test('batch cannot erase or introduce unresolved media slots, including storyboard placeholders',()=>{
    for(const marker of ['@missing_image2','@missing_video3','@missing_audio9','@image01','<Audio 01>']){
        const doc={shots:[make('one','背光 '+marker)]};
        const plan=planPromptBatch({doc,shotIds:['one'],edits:[
            {label:'灯光',mode:'clear',value:''},{label:'人物',mode:'set',value:marker}]});
        assert.deepEqual(plan.rows.map(row=>row.state),['references','references'],marker);
        assert.throws(()=>applyPromptBatch(doc,plan,['0']),/不能应用/);
        const safe=planPromptBatch({doc,shotIds:['one'],edits:[{label:'灯光',mode:'set',value:'侧光 '+marker}]});
        assert.equal(safe.rows[0].state,'change');
    }
});
