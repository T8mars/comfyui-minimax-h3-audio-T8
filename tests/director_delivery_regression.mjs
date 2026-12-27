import test from 'node:test';
import assert from 'node:assert/strict';
import {harness,project,clone,flush} from './director_audit20_harness.mjs';

for (const outcome of ['acknowledged','later edits','different writer','different content']) {
    test('normal save, lost acknowledgement: '+outcome, async()=>{
        let saved, posts=0;
        const h=harness({route:async(req,response)=>{
            if(!req.path.includes('/projects/'))return;
            if(req.method==='GET')return response(saved);
            if(++posts>1)return response({error:'conflict'},409);
            saved={...clone(req.body.project),revision:2};
            throw Error('lost response');
        }});
        await h.service.restore();
        const initial=h.doc().shots[0].simplePrompt;
        await h.click({service:'save'});
        assert.equal(h.service.envelope().revision,1);
        if(outcome==='later edits')h.doc().shots[0].simplePrompt='after';
        if(outcome==='different writer')saved.directorSaveId='other';
        if(outcome==='different content')saved.doc.shots[0].simplePrompt='other';
        await h.click({service:'save'});
        assert.equal(posts,1);
        assert.equal(h.service.envelope().revision,outcome.startsWith('different')?1:2);
        assert.equal(h.doc().shots[0].simplePrompt,outcome==='later edits'?'after':initial);
        if(outcome==='later edits'){
            assert.match(h.$('[data-save]').textContent,/后续编辑/);
            assert.equal(h.messages.find(m=>m.type==='t8-director:saved').project.doc.shots[0].simplePrompt,initial);
        }
        if(outcome.startsWith('different'))assert.match(h.notices.at(-1),/未覆盖/);
    });
}

for(const size of [1,193,194,200,300])test('whole project lookup: '+size,async()=>{
    const p=project();
    p.doc.shots=Array.from({length:size},(_,i)=>({...p.doc.shots[0],id:'11111111-1111-4111-8111-'+String(i).padStart(12,'0')}));
    p.current=p.doc.shots[0].id;
    const h=harness({initial:p});
    await h.service.restore();
    await h.service.taskSnapshot();
    const calls=h.requests.filter(r=>r.path.includes('/results/'));
    assert.equal(calls.length,2);
    for(const call of calls){
        assert.equal(call.method,size===1?'GET':'POST');
        if(size>1)assert.deepEqual(call.body.shot_ids,p.doc.shots.map(s=>s.id));
    }
});

test('in-flight poll is single-flight; non-JSON 404 stops observation',async()=>{
    let resolvePoll,reads=0;
    const h=harness({route:async(req,response)=>{
        if(req.path.endsWith('/generate'))return response({prompt_id:'original',recipe:'isolated'});
        if(req.path.endsWith('/jobs/original')){
            reads++;
            return new Promise(resolve=>{resolvePoll=resolve;});
        }
    }});
    await h.service.restore();
    const run=h.click({action:'generate'});
    await flush();
    const poll=[...h.intervals.values()][0];
    assert.ok(poll);
    await poll();await poll();
    assert.equal(reads,1);
    resolvePoll({status:404,ok:false,json:async()=>{throw new SyntaxError('html');}});
    await run;
    assert.equal(h.intervals.size,0);
    assert.match(h.notices.at(-1),/找不到/);
    assert.equal(h.requests.filter(r=>r.path.endsWith('/generate')).length,1);
});
