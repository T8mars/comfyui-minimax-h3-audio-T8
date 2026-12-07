import assert from 'node:assert/strict';
import {applyTransitionDraft, transitionDraftIssue} from '../web/director/transition_ui.mjs';

const left = {id:'left',name:'L',adoptedResultId:'take-l',filmTrim:{in_frame:4,out_frame:20},ratio:'16:9'};
const right = {id:'right',name:'R',adoptedResultId:'take-r',filmTrim:{in_frame:7,out_frame:24}};
const base = {sharedRatio:true,ratio:'16:9',shots:[left,right]};
const result = {
    assets:[{id:'a',sha256:'aa',kind:'image'},{id:'b',sha256:'bb',kind:'image'}],
    binding:{sources:[
        {shot_id:'left',version_id:'take-l',in_frame:4,out_frame:20,frames:42,frame:19,asset_id:'a',asset_sha256:'aa'},
        {shot_id:'right',version_id:'take-r',in_frame:7,out_frame:24,frames:42,frame:7,asset_id:'b',asset_sha256:'bb'},
    ]},
};
const makeShot=(name,mode)=>({id:'trans',name,mode,sound:'native',rev:1,prompt:'',events:[],tray:[]});
const initial = structuredClone(base);
const newState = applyTransitionDraft(base,'left',result,makeShot,{prompt:'A normal prompt.',duration:'2.33'});
assert.deepEqual(base,initial);
assert.deepEqual(newState.doc.shots.map(s=>s.id),['left','trans','right']);
const mid=newState.doc.shots[1];
assert.equal(mid.simplePrompt,'A normal prompt.');
assert.equal(mid.manualDuration,2.33);
assert.equal(mid.mode,'ends');
assert.equal(transitionDraftIssue(newState.doc,mid),'');
assert.deepEqual(newState.doc.shots.filter(s=>s.id!=='trans'), initial.shots);
const edited=structuredClone(newState.doc), prior=edited.shots[1];
prior.adoptedResultId='old-transition-video';
prior.filmTrim={in_frame:0,out_frame:32};
edited.shots[0].filmTrim.out_frame=18;
assert.match(transitionDraftIssue(edited,prior),/采用范围/);
assert.throws(()=>applyTransitionDraft(edited,'trans',result,makeShot),/采用范围/);
const refreshed=structuredClone(result);
Object.assign(refreshed.binding.sources[0], {out_frame:18, frame:17, asset_id:'a2',asset_sha256:'a2a2'});
refreshed.assets[0]={id:'a2',sha256:'a2a2',kind:'image'};
const update=applyTransitionDraft(edited,'trans',refreshed,makeShot), row=update.doc.shots[1];
assert.equal(row.id,'trans');
assert.equal(row.simplePrompt,mid.simplePrompt);
assert.equal(row.adoptedResultId,undefined);
assert.equal(prior.adoptedResultId,'old-transition-video');
assert.equal(transitionDraftIssue(update.doc,row),'');
assert.deepEqual(update.doc.shots.filter(s=>s.id!=='trans'),edited.shots.filter(s=>s.id!=='trans'));
const broken=structuredClone(update.doc);
broken.shots[1].transitionBinding.sources[0]=null;
assert.match(transitionDraftIssue(broken, broken.shots[1]), /顺序/);
console.log('Direct transition insert, stale checks and in-place refresh passed.');
