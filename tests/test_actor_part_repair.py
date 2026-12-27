"""Actor-side selection, truthful cut/occlusion state, exact RGB/PCM and rollback."""
import asyncio
import json

import numpy as np
from PIL import Image,ImageDraw
import pytest
import torch

from h3_audio_t8_pkg import actor_part_repair as repair
from h3_audio_t8_pkg import multiface_refine_advanced as mf
from h3_audio_t8_pkg.nodes_actor_part_repair import NODES


def motion_fixture(width=896,height=512):
    """Two independently rendered graphic actors; B is in the foreground."""
    count=29
    images=[]
    actor_a=[]
    actor_b=[]
    boxes=[]
    def coords(x,y):return round(x*width/896),round(y*height/512)
    def area(x1,y1,x2,y2):return (*coords(x1,y1),*coords(x2,y2))
    for i in range(count):
        first=i<23
        image=Image.new('RGB',(width,height),(25,36,54) if first else (214,197,156))
        backdrop=ImageDraw.Draw(image)
        for a in range(24,896,44):
            backdrop.rectangle(area(a,34,a+2,470),fill=(30,46,67) if first else (191,169,128))
        ax=172+24*i if first else 530-13*(i-23)
        bx=742-24*i if first else 235+8*(i-23)
        def drawperson(cx,base,sleeve,face,fg):
            matte=Image.new('L',(width,height))
            mask=ImageDraw.Draw(matte)
            draw=ImageDraw.Draw(image)
            # Perspective is frontal: actor's left lies on the right of image.
            parts={'face':(cx-21,111,cx+21,156),'left_hand':(cx+53,235,cx+78,262),
                   'right_hand':(cx-78,235,cx-53,262)}
            rectangles=((cx-36,157,cx+36,323),(cx-33,318,cx-4,423),(cx+3,318,cx+33,423),
                        (cx-62,205,cx-28,252),(cx+28,205,cx+62,252))
            for j,box in enumerate(rectangles):
                draw.rectangle(area(*box),fill=base if j<3 else sleeve)
                mask.rectangle(area(*box),fill=255)
            for part,box in parts.items():
                draw.ellipse(area(*box),fill=face)
                mask.ellipse(area(*box),fill=255)
                u,v,z,t=box
                for d in (0,1,2):
                    draw.line((*coords(u+7,v+9+d*4),*coords(z-7,v+12+d*4)),fill=fg,width=max(1,round(height/256)))
            for y in range(170,306,15):
                draw.line((*coords(cx-26,y),*coords(cx+26,y)),fill=fg,width=max(1,round(height/256)))
            return np.asarray(matte).copy()>0,parts
        a,part=drawperson(ax,(31,125,158),(30,147,179),(247,187,124),(57,21,66))
        b,_=drawperson(bx,(164,54,109),(198,53,87),(226,154,104),(66,121,46))
        images.append(np.array(image))
        actor_a.append(a&~b)
        actor_b.append(b)
        boxes.append(part)
    rgb=torch.from_numpy(np.stack(images)).float()/255
    return rgb,torch.from_numpy(np.stack(actor_a)),torch.from_numpy(np.stack(actor_b)),boxes


def box_anchor(boxes,frame,part,*,offset=0):
    return {'frame':frame-offset,'part':part,'state':'visible',
            'box':[value/(896 if i%2==0 else 512) for i,value in enumerate(boxes[frame][part])]}


def anchors(boxes):
    return [box_anchor(boxes,0,p) for p in repair.PARTS]+[box_anchor(boxes,4,p) for p in repair.PARTS]+[
        {'frame':i,'part':p,'state':'occluded'} for i in range(9,15) for p in repair.PARTS]+[
        box_anchor(boxes,18,p) for p in repair.PARTS]+[box_anchor(boxes,22,p) for p in repair.PARTS]


def source_audio(frames):
    samples=torch.arange(frames*2000,dtype=torch.float32)
    return {'sample_rate':48000,'waveform': (torch.sin(samples*.029)*.13+torch.sin(samples*.057)*.041)[None,None]}


def staged_candidate(window):
    # Intentionally changes everything, including B and the background. The
    # dedicated apply node, not the candidate generator, must protect them.
    return torch.roll(window,shifts=1,dims=-1)*.76+.13


def _geometry(monkeypatch, tmp_path):
    source,a,b,boxes=motion_fixture(192,112)
    model=tmp_path/'test.pth'
    model.write_bytes(b'synthetic flow only')
    monkeypatch.setattr(repair.flow,'_load_raft',lambda *_: (None,False))
    def static(frames,*_,**_kwargs):
        zero=[torch.zeros((2,*frames.shape[-2:])) for _ in range(len(frames)-1)]
        return zero,zero
    monkeypatch.setattr(repair.flow,'_estimate_sequence',static)
    args=dict(frames=source,character_id='A',shot_id=0,shot_start=0,shot_out=29,window_in=0,window_out=29,
              parts=repair.PARTS,anchors_json=anchors(boxes),minimum_confidence=.25,scene_cut_threshold=.28,
              checkpoint=model,model_type='raft_small',target_actor=a,protected_people=b)
    return args,boxes


def test_explicit_parts_occlusion_cut_and_bit_exact_restore(monkeypatch,tmp_path):
    args,boxes=_geometry(monkeypatch,tmp_path)
    source,other=args['frames'],args['protected_people']
    scope,window,mask,_,text=repair.build_scope(**args)
    manifest=json.loads(text)
    assert manifest['parts']==['face','left_hand','right_hand'] and manifest['cut_before']==23
    assert all(manifest['states'][10]['parts'][part]['state']=='occluded' for part in repair.PARTS)
    assert all(manifest['states'][18]['parts'][part]['state']=='manual' for part in repair.PARTS)
    assert all(manifest['states'][23]['parts'][part]['state']=='cut_requires_new_shot' for part in repair.PARTS)
    assert not mask[9:15].any() and not mask[23:].any() and not (other&mask.bool()).any()
    audio=source_audio(len(source))
    before_pcm=repair.tensor_digest(audio['waveform'])
    candidate=staged_candidate(window)
    review,reused,_,_=repair.apply_candidate(source,candidate,scope,False,audio)
    assert reused is audio and torch.equal(review,source)
    result,reused,state,_=repair.apply_candidate(source,candidate,scope,True,audio)
    assert state['modified_pixels']>0 and reused is audio and repair.tensor_digest(audio['waveform'])==before_pcm
    assert torch.equal(result[~mask.bool()],source[~mask.bool()]) and torch.equal(result[other],source[other])
    restored,played,_=repair.restore_source(source,result,state,audio)
    assert torch.equal(restored,source) and played is audio
    with pytest.raises(ValueError,match='不能借用前镜身份'):
        repair.build_scope(**{**args,'window_in':23,'anchors_json':[box_anchor(boxes,23,p) for p in repair.PARTS]})
    different={**args,'shot_id':1,'shot_start':23,'window_out':6,'anchors_json':[box_anchor(boxes,23,p,offset=23) for p in repair.PARTS]}
    fresh,_,new_mask,_,_=repair.build_scope(**different)
    assert fresh['manifest']['shot']==[23,29]
    assert new_mask[0].any()


def test_part_swap_or_tamper_fails_closed(monkeypatch,tmp_path):
    args,boxes=_geometry(monkeypatch,tmp_path)
    bad=box_anchor(boxes,0,'left_hand')
    bad['part']='right_hand'
    plan,source,mask,_,_=repair.build_scope(**{**args,'window_out':5,'parts':('left_hand','right_hand'),
                  'anchors_json':[box_anchor(boxes,0,'left_hand'),bad]})
    assert not mask.any()
    with pytest.raises(ValueError,match='空返修'):
        repair.apply_candidate(args['frames'],staged_candidate(source),plan,True)
    with pytest.raises(ValueError,match='已经变化'):
        altered=args['frames'].clone()
        altered[-1,12,12,0]=0
        repair.apply_candidate(altered,staged_candidate(source),plan,True)
    plan['mask'][0,8,8]=True
    with pytest.raises(ValueError,match='已经变化'):
        repair.apply_candidate(args['frames'],staged_candidate(source),plan,True)


def test_native_identity_assignment_adapter_does_not_borrow_other_actor(monkeypatch,tmp_path):
    args,boxes=_geometry(monkeypatch,tmp_path)
    base,own,protect=args['frames'],args.pop('target_actor'),args.pop('protected_people')
    def packed(mask):
        return torch.from_numpy(np.packbits(mask.numpy(),axis=-1,bitorder='little'))
    source=mf._source_contract(base)
    p=torch.stack([packed(own[:23]),packed(protect[:23])],dim=1)
    shot={'shot_id':0,'start_frame':0,'end_frame':22,'frame_count':23,'object_count':2,
          'track_keys':['0:0','0:1'],'packed_masks':p,'packed_masks_sha256':mf._tensor_sha256(p)}
    native={'schema':mf.TRACK_PLAN_SCHEMA,'source':source,'shots':[shot]}
    native['sha256']=mf._hash_json(mf._json_safe(native))
    assignment={'schema':mf.ASSIGNMENT_SCHEMA,'source':source,'track_plan':native,
                'mappings':[{'shot_id':0,'track_index':0,'track_key':'0:0','character_id':'A'}]}
    assignment['sha256']=mf._hash_json(mf._json_safe(assignment))
    scope,_,mask,_,_=repair.build_scope(**{**args,'shot_out':23,'window_out':23,'identity_assignment':assignment})
    assert scope['manifest']['source_binding']['track_key']=='0:0'
    assert not (mask.bool() & protect[:23]).any()
    with pytest.raises(ValueError,match='exactly one mapping'):
        repair.build_scope(**{**args,'shot_out':23,'window_out':23,'character_id':'B','identity_assignment':assignment})


def test_actor_part_nodes_are_appended_and_default_does_not_apply():
    from h3_audio_t8_pkg import _FlashCreativeLoRAExtension, comfy_entrypoint

    current=asyncio.run(comfy_entrypoint().get_node_list())
    prior=asyncio.run(_FlashCreativeLoRAExtension().get_node_list())
    assert current[:len(prior)]==prior and current[len(prior):len(prior)+len(NODES)]==NODES
    contracts=[n.define_schema() for n in NODES]
    assert len({schema.node_id for schema in contracts})==3 and all(s.is_experimental for s in contracts)
    assert next(field.default for field in contracts[1].inputs if field.id=='accept') is False
