"""Shot-local face/left/right-hand tracking and a separate guarded RGB commit."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import threading

import torch
import torch.nn.functional as F

from . import optical_flow_advanced as flow
from .director_project import file_sha, sha


SCHEMA = 'h3_t8_actor_part_scope/v1'
STATE = 'h3_t8_actor_part_applied/v1'
PARTS = ('face','left_hand','right_hand')
COLORS = ((.2,.9,1),(.95,.22,.55),(1,.75,.18))
_LOCK = threading.RLock()


def _int(x, a, b):
    return type(x) is int and a<=x<=b


def _number(x, a, b):
    return type(x) in (float,int) and math.isfinite(x) and a<=x<=b


def _frames(value):
    if (not isinstance(value,torch.Tensor) or value.ndim!=4 or value.shape[-1]!=3 or not value.is_floating_point()
            or not value.numel() or min(value.shape[1:3])<16):
        raise ValueError('需要原生 [帧, 高, 宽, RGB] 浮点画面')
    if not bool(torch.isfinite(value).all()):
        raise ValueError('画面含有非有限值')
    return tuple(value.shape)


def tensor_digest(value):
    """Hash all bytes, not a perimeter/sample proxy; keep transfer bounded."""
    h=hashlib.sha256()
    h.update(repr((str(value.dtype),tuple(value.shape))).encode('ascii'))
    for row in value.detach().split(1):
        h.update(row.to('cpu').contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def _mask(value, shape, label, threshold=.5):
    if not isinstance(value,torch.Tensor) or tuple(value.shape)!=shape:
        raise ValueError(f'{label}必须逐帧对应实际源画幅，不自动广播、缩放或换轨')
    if value.dtype!=torch.bool and (not value.is_floating_point() or not bool(torch.isfinite(value).all())
                                   or bool(((value<0)|(value>1)).any())):
        raise ValueError(f'{label}必须为 0–1 的有效遮罩')
    return value.detach().cpu()>threshold if value.dtype!=torch.bool else value.detach().cpu().clone()


def _assignment_masks(frames, identity_assignment, character, shot_id, source_a, source_b, start, end):
    from .multiface_refine_advanced import (ASSIGNMENT_SCHEMA, TRACK_PLAN_SCHEMA, _mask_at_source, _selected_mapping,
                                            _source_contract, _tensor_sha256, _validate_hashed_dict)

    if source_a is not None or source_b is not None:
        raise ValueError('只能选复用多人角色绑定或明确人工声明的目标／保护遮罩，不能混用')
    cast=_validate_hashed_dict(identity_assignment,ASSIGNMENT_SCHEMA,'identity_assignment')
    tracks=_validate_hashed_dict(cast['track_plan'],TRACK_PLAN_SCHEMA,'track_plan')
    if _source_contract(frames)['proxy_sha256']!=cast['source']['proxy_sha256'] or tracks['source']['proxy_sha256']!=cast['source']['proxy_sha256']:
        raise ValueError('源画面与多人角色绑定不一致，不能套用旧选人')
    person=_selected_mapping(cast,character,shot_id)
    shot=next((row for row in tracks['shots'] if row['shot_id']==shot_id),None)
    if (shot is None or (start,end)!=(shot['start_frame'],shot['end_frame']+1)
            or shot['packed_masks_sha256']!=_tensor_sha256(shot['packed_masks'])):
        raise ValueError('镜头出入点或跟踪遮罩摘要与该角色绑定不一致')
    height,width=frames.shape[1:3]
    selected=int(person['track_index'])
    if not 0<=selected<shot['object_count'] or person['track_key']!=shot['track_keys'][selected]:
        raise ValueError('角色绑定没有指向此镜实际轨迹')
    own,other=[],[]
    for i in range(end-start):
        own.append(_mask_at_source(shot,i,selected,height,width))
        guard=torch.zeros((height,width),dtype=torch.bool)
        for j in range(shot['object_count']):
            if j!=selected:guard|=_mask_at_source(shot,i,j,height,width)
        other.append(guard)
    return torch.stack(own),torch.stack(other),{'kind':'shot_local_multiface_assignment','track_key':person['track_key'],
                                                'assignment_sha256':cast['sha256']}


def _anchors(value, parts, lo, hi, height, width):
    rows=json.loads(value) if isinstance(value,str) else value
    if not isinstance(rows,list) or len(rows)>(hi-lo)*len(parts):
        raise ValueError('关键帧须为没有重复部位／帧的 JSON 列表')
    result={p:{} for p in parts}
    for row in rows:
        if (not isinstance(row,dict) or row.get('part') not in parts or not _int(row.get('frame'),lo,hi-1)
                or row['frame']-lo in result[row['part']]):
            raise ValueError('每条关键帧须选择已启用部位，使用镜内帧号；同部位同帧不重复')
        state=row.get('state')
        frame=row['frame']-lo
        if state=='occluded' and set(row)=={'part','frame','state'}:
            result[row['part']][frame]=None
            continue
        if state!='visible' or set(row)!={'part','frame','state','box'}:
            raise ValueError('visible 需要归一化框；occluded 不提供框')
        box=row['box']
        if (not isinstance(box,list) or len(box)!=4 or not all(_number(x,0,1) for x in box)
                or not box[0]<box[2] or not box[1]<box[3]):
            raise ValueError('可见框须为有效的 [左,上,右,下] 归一化坐标')
        x,y=math.floor(box[0]*width),math.floor(box[1]*height)
        r,b=math.ceil(box[2]*width),math.ceil(box[3]*height)
        mask=torch.zeros((height,width),dtype=torch.bool);mask[y:b,x:r]=True
        result[row['part']][frame]=mask
    if any(not any(mask is not None for mask in result[p].values()) for p in parts):
        raise ValueError('每个选中的部位至少需要一帧人工确认；左右手是人物自身左右')
    return result


def _ranges(blocked):
    lo=None
    for index,block in enumerate([*blocked,True]):
        if block:
            if lo is not None:
                yield lo,index
                lo=None
        elif lo is None:
            lo=index


def _part_track(anchors, safe, alive, frames, forward, backward, deltas, floor, cut):
    count,height,width=safe.shape
    output=torch.zeros_like(safe)
    states=['cut_requires_new_shot' if i>=cut else 'needs_anchor' for i in range(count)]
    scores=[0.]*count
    manual={}
    blocked=[i>=cut or not alive[i] or (i in anchors and anchors[i] is None) for i in range(count)]
    for i in range(cut):
        if i in anchors and anchors[i] is None:states[i]='occluded'
        elif not alive[i]:states[i]='actor_not_visible'
    for i,mask in anchors.items():
        if mask is None or i>=cut:continue
        accepted=mask & safe[i]
        if not bool(accepted.any()) or int(accepted.sum())/int(mask.sum())<.32:
            states[i]='anchor_outside_actor_or_protected';blocked[i]=True
            continue
        manual[i]=accepted
        output[i]=accepted;states[i]='manual';scores[i]=1.
    for lo,hi in _ranges(blocked):
        picks=[i for i in range(lo,hi) if i in manual]
        if not picks or hi-lo<=1:continue
        if forward is None:raise ValueError('未执行选定的跟踪后端')
        masks,confidence=flow.propagate_masks_with_flows(
            keyframe_masks=torch.stack([manual[i] for i in picks]),keyframe_indices=[i-lo for i in picks],
            forward=forward[lo:hi-1],backward=backward[lo:hi-1],scene_deltas=deltas[lo:hi-1],
            scene_cut_threshold=2.,consistency_threshold=2.,minimum_confidence=.035,extend_edges=True,
            visibility_frames=frames[lo:hi])
        for i in range(lo,hi):
            if i in manual:continue
            small=masks[i-lo]>.35
            if not bool(small.any()):states[i]='needs_review';continue
            nearest=min(picks,key=lambda k:abs(k-i))
            proposed=F.interpolate(masks[i-lo][None,None],size=(height,width),mode='bilinear',align_corners=False)[0,0]>.35
            constrained=proposed & safe[i]
            keep=int(constrained.sum())
            footprint=min(1.,keep/max(1,.58*int(manual[nearest].sum())))
            score=float(confidence[i-lo][small].mean())*footprint
            scores[i]=round(score,6)
            if keep/max(1,int(proposed.sum()))<.82 or score<floor or not keep:
                states[i]='needs_review';continue
            output[i]=constrained;states[i]='tracked'
    # A later good-looking proposal cannot jump an uncertain frame. Only a
    # continuous run connected to an accepted anchor remains writable.
    return output,states,scores


def _close_unanchored(mask,states):
    for lo,hi in _ranges([name not in ('manual','tracked') for name in states]):
        if 'manual' not in states[lo:hi]:
            mask[lo:hi]=False
            states[lo:hi]=['needs_reanchor']*(hi-lo)


def build_scope(frames, character_id, shot_id, shot_start, shot_out, window_in, window_out, parts, anchors_json,
                minimum_confidence, scene_cut_threshold, checkpoint, model_type, *,
                identity_assignment=None,target_actor=None,protected_people=None):
    """Frames/spot identities are fixed before RAFT. Return unmodified candidate inputs."""
    total,height,width,_=_frames(frames)
    if not isinstance(character_id,str) or not character_id.strip() or len(character_id)>96 or not _int(shot_id,0,2**31):
        raise ValueError('请给本镜选定角色与稳定镜头编号')
    if (not _int(shot_start,0,total-1) or not _int(shot_out,shot_start+1,total)
            or not _int(window_in,0,shot_out-shot_start-1) or not _int(window_out,window_in+1,shot_out-shot_start)):
        raise ValueError('选区须在单镜内指定有效的半开帧范围，不能跨镜')
    if (not isinstance(parts,(list,tuple)) or not parts or any(p not in PARTS for p in parts)
            or len(set(parts))!=len(parts) or not _number(minimum_confidence,.01,1) or not _number(scene_cut_threshold,.01,1)):
        raise ValueError('请选择不同部位及有效的光流置信和切镜阈值')
    parts=tuple(p for p in PARTS if p in parts)
    start,end=shot_start+window_in,shot_start+window_out
    count=end-start
    if count*height*width*len(parts)>240_000_000:
        raise ValueError('部位遮罩的 CPU 像素预算不足；请分段或按部位处理，不改源画幅')
    if identity_assignment is not None:
        own,other,binding=_assignment_masks(frames,identity_assignment,character_id,shot_id,target_actor,protected_people,shot_start,shot_out)
        own,other=own[window_in:window_out],other[window_in:window_out]
    else:
        target=_mask(target_actor,(total,height,width),'选定角色遮罩')
        protect=_mask(protected_people,(total,height,width),'其它人物保护遮罩',0)
        own,other=target[start:end],protect[start:end]
        binding={'kind':'explicit_actor_and_protection_masks','target_sha256':tensor_digest(own),'protected_sha256':tensor_digest(other)}
    safe=own & ~other
    alive=[bool(x) for x in safe.flatten(1).any(1)]
    authored=_anchors(anchors_json,parts,window_in,window_out,height,width)
    source=frames[start:end]
    pairs=None
    if start>shot_start:
        for offset in range(shot_start,start,16):
            prior=flow._analysis_frames(frames[offset:min(offset+17,start+1)],384)
            if any(value>=scene_cut_threshold for value in flow._scene_deltas(prior)):
                raise ValueError('选区起点之前已检测到切镜；请新建镜头及人物绑定，不能借用前镜身份')
    if count>1:
        rgb=flow._analysis_frames(source,384)
        deltas=flow._scene_deltas(rgb)
        cut=next((i+1 for i,value in enumerate(deltas) if value>=scene_cut_threshold),count)
        if cut>1 and any(any(i<cut and a is not None for i,a in marks.items()) for marks in authored.values()):
            if checkpoint is None:
                raise ValueError('此选区需要明确选择光流模型，不自动切换后端')
            path=Path(checkpoint).resolve(strict=True)
            weight_sha=file_sha(path)
            with _LOCK:
                raft,_=flow._load_raft(path,model_type,'fp32')
                pairs=flow._estimate_sequence(rgb[:cut],raft,precision='fp32',pair_batch_size=1,bidirectional=True,device_override=torch.device('cpu'))
            if file_sha(path)!=weight_sha:
                raise ValueError('光流权重在运行期间已改变')
    else:
        cut=count;rgb=None;deltas=[]
    if pairs is None:
        weight_sha=None
    masks,states,scores={},{},{}
    for p in parts:
        masks[p],states[p],scores[p]=_part_track(authored[p],safe,alive,rgb,*(pairs or (None,None)),deltas,minimum_confidence,cut)
    for i in range(cut):
        # Distinct hands/face are not identities if their proposals collapse
        # onto the same region. A single manual anchor can survive an ambiguous suggestion.
        conflicted=set()
        for j,a in enumerate(parts[:-1]):
            for b in parts[j+1:]:
                first,second=masks[a][i],masks[b][i]
                area=min(int(first.sum()),int(second.sum()))
                if area and int((first&second).sum())/area>.25:
                    keep_a=states[a][i]=='manual';keep_b=states[b][i]=='manual'
                    if keep_a==keep_b:conflicted.update((a,b))
                    elif keep_a:conflicted.add(b)
                    else:conflicted.add(a)
        for p in conflicted:
            masks[p][i]=False;states[p][i]='part_overlap_needs_review'
    for p in parts:_close_unanchored(masks[p],states[p])
    combined=torch.zeros_like(safe)
    for p in parts:combined|=masks[p]
    manifest={'schema':SCHEMA,'source_sha256':tensor_digest(frames),'source_shape':list(frames.shape),
              'character_id':character_id.strip(),'shot_id':shot_id,'shot':[shot_start,shot_out],
              'window':[start,end],'parts':list(parts),'source_binding':binding,
              'cut_before':start+cut if cut<count else None,'mask_sha256':tensor_digest(combined),
              'other_people_sha256':tensor_digest(other),'raft_sha256':weight_sha,
              'backend':'torchvision_raft_cpu_bidirectional' if pairs is not None else 'manual_anchors_only',
              'minimum_confidence':minimum_confidence,'scene_cut_threshold':scene_cut_threshold,
              'automatic_identity_proof':False,'audio_modified':False,
              'states':[{'frame':start+i,'parts':{p:{'state':states[p][i],'score':scores[p][i]} for p in parts}}
                        for i in range(count)]}
    ids=set(round(i*(count-1)/max(1,min(count,8)-1)) for i in range(min(count,8)))
    for p in parts:
        ids.update(list(authored[p])[:2])
        for label in ('needs_review','needs_reanchor','occluded','cut_requires_new_shot'):
            first=next((i for i,s in enumerate(states[p]) if s==label),None)
            if first is not None:ids.add(first)
    indices=sorted(ids)
    preview=source[indices].detach().float().cpu().clone()
    for frame,i in enumerate(indices):
        for p in parts:
            mask=masks[p][i]
            preview[frame][mask]=.55*preview[frame][mask]+.45*torch.tensor(COLORS[PARTS.index(p)])
    manifest['preview_frames']=[start+i for i in indices]
    plan={'manifest':manifest,'sha256':sha(manifest),'mask':combined,'protected':other}
    return plan,source.clone(),combined.float(),preview,json.dumps(manifest,ensure_ascii=False,sort_keys=True,allow_nan=False)


def _verified(frames, plan):
    manifest=plan['manifest']
    if (manifest.get('schema')!=SCHEMA or sha(manifest)!=plan.get('sha256') or list(_frames(frames))!=manifest['source_shape']
            or tensor_digest(frames)!=manifest['source_sha256'] or tensor_digest(plan['mask'])!=manifest['mask_sha256']
            or tensor_digest(plan['protected'])!=manifest['other_people_sha256'] or bool((plan['mask']&plan['protected']).any())):
        raise ValueError('返修计划、源帧、遮罩或人物保护已经变化，拒绝回贴')
    return manifest


def _audio_digest(audio):
    if audio is None:return None
    if (not isinstance(audio,dict) or not isinstance(audio.get('waveform'),torch.Tensor)
            or audio['waveform'].ndim!=3 or not audio['waveform'].numel()
            or not _int(audio.get('sample_rate'),1,2**31) or not bool(torch.isfinite(audio['waveform']).all())):
        raise ValueError('原声必须为可验证的 ComfyUI AUDIO')
    return sha({'sample_rate':audio['sample_rate'],'pcm_sha256':tensor_digest(audio['waveform'])})


def apply_candidate(frames, candidate, plan, accept, source_audio=None, candidate_mask=None):
    """Application never runs the model. Candidate geometry must use the selected source window."""
    manifest=_verified(frames,plan)
    start,end=manifest['window']
    if type(accept) is not bool or _frames(candidate)!=(end-start,*frames.shape[1:]):
        raise ValueError('候选须对应实际选区帧数和原画幅；不接受暗中补帧或缩放')
    original_audio=_audio_digest(source_audio)
    flags=plan['mask'].clone()
    if candidate_mask is not None:flags&=_mask(candidate_mask,tuple(flags.shape),'候选允许回贴遮罩',0)
    if accept and not bool(flags.any()):raise ValueError('当前选区没有可确认帧，不能提交空返修')
    output=frames.clone()
    if accept:
        output[start:end]=torch.where(flags.to(frames.device)[...,None],candidate.to(frames),frames[start:end])
    report={'schema':STATE,'plan_sha256':plan['sha256'],'source_sha256':manifest['source_sha256'],
            'output_sha256':tensor_digest(output),'audio_sha256':original_audio,'accepted':accept,
            'allowed_pixels':int(flags.sum()),'modified_pixels':int((output[start:end]!=frames[start:end]).any(-1).sum().item()),
            'outside_rgb_bit_exact':True,'protected_people_unchanged':True,'audio_modified':False}
    state={**report,'sha256':sha(report)}
    return output,source_audio,state,json.dumps(report,ensure_ascii=False,sort_keys=True)


def restore_source(frames, current, state, source_audio=None):
    if (state.get('schema')!=STATE or state.get('sha256')!=sha({k:v for k,v in state.items() if k!='sha256'})
            or tensor_digest(frames)!=state['source_sha256'] or tensor_digest(current)!=state['output_sha256']
            or _audio_digest(source_audio)!=state['audio_sha256']):
        raise ValueError('恢复需要原始媒体及与该返修匹配的改后画面、原声回执')
    return frames.clone(),source_audio,json.dumps({'restored_sha256':state['source_sha256'],'audio_sha256':state['audio_sha256']})
