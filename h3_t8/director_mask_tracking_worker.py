"""Isolated CPU RAFT: use the existing estimator, cut detector and mask transport."""
import json
from pathlib import Path
import sys


def run(job):
    import av
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from optical_flow_advanced import (
        _analysis_size, _estimate_sequence, _load_raft, _scene_deltas, propagate_masks_with_flows,
    )

    torch.set_num_threads(2)
    start, end = job['start'], job['end']
    w, h = job['width'], job['height']
    # Keep the float frame/flow/confidence working set bounded on longer ranges,
    # independently of delivered dimensions. Manual anchors are still exact.
    count = end-start+1
    dh, dw = _analysis_size(h, w, 384)
    if count*dh*dw > 42_000_000:
        scale = (42_000_000/(count*dh*dw))**.5
        dh, dw = _analysis_size(h,w,int(max(dh,dw)*scale))
    scratch = Path(job['scratch'])
    anchors = {}
    for frame in job['anchors']:
        with Image.open(scratch/f'anchor-{frame}.png') as image:
            if image.size != (w, h) or image.mode != 'L':
                raise ValueError('人工遮罩与源画幅不一致')
            anchors[frame-start] = torch.from_numpy(np.asarray(image).copy()).float()/255
    frames = []
    with av.open(job['source']) as video:
        if len(video.streams.video) != 1:
            raise ValueError('遮罩传播需要唯一画面轨')
        video.streams.video[0].codec_context.thread_count = 1
        for i, frame in enumerate(video.decode(video=0)):
            if i > end:
                break
            if i >= start:
                if (frame.width, frame.height) != (w,h):
                    raise ValueError('实际源画幅中途变化，未传播')
                frames.append(frame.to_ndarray(width=dw,height=dh,format='rgb24'))
    if len(frames) != end-start+1:
        raise ValueError('实际帧数与选区不一致')
    rgb = torch.from_numpy(np.stack(frames)).permute(0,3,1,2).float()/255
    del frames
    deltas = _scene_deltas(rgb)
    cuts = [i+1 for i,value in enumerate(deltas) if value>=job['scene_cut_threshold']]
    model = None
    rows = []
    for lo, hi in zip([0,*cuts], [*cuts,len(rgb)]):
        local = {i:anchors[i] for i in anchors if lo<=i<hi}
        masks = confidence = None
        if local and hi-lo>1:
            if model is None:
                model, _ = _load_raft(Path(job['model_path']),job['model_type'],'fp32')
            block = rgb[lo:hi]
            forward, backward = _estimate_sequence(block,model,precision='fp32',pair_batch_size=1,
                                                    bidirectional=True,device_override=torch.device('cpu'))
            masks, confidence = propagate_masks_with_flows(
                keyframe_masks=torch.stack([local[key] for key in sorted(local)]),
                keyframe_indices=[key-lo for key in sorted(local)],forward=forward,backward=backward,
                scene_deltas=deltas[lo:hi-1],scene_cut_threshold=job['scene_cut_threshold'],
                consistency_threshold=2.0,minimum_confidence=.035,extend_edges=True,visibility_frames=block)
        for at in range(lo,hi):
            score = 0.0
            phase = 'manual' if at in local else 'cut_no_anchor' if not local else 'low_confidence'
            row = {'frame':start+at,'state':phase,'cut_before':at in cuts,'score':1.0 if at in local else score}
            if masks is not None and at not in local:
                mask = masks[at-lo]
                support = mask > .35
                if bool(support.any()):
                    # High scores on a few surviving pixels do not certify a vanished subject.
                    closest = min(local,key=lambda index:abs(at-index))
                    ref_coverage = float((local[closest]>.35).float().mean())
                    ratio = float(support.float().mean())/max(ref_coverage,1e-6)
                    score = float(confidence[at-lo][support].mean())*min(1.0,ratio/.58)
                    row['score'] = round(score,6)
                    if score>=job['minimum_confidence']:
                        raw = F.interpolate(mask[None,None],size=(h,w),mode='bilinear',align_corners=False)[0,0]
                        Image.fromarray(raw.mul(255).round().byte().numpy()).save(scratch/f'track-{start+at}.png')
                        row['state'] = 'propagated'
            rows.append(row)
    return {'frames':rows,'scene_cuts':[start+i for i in cuts],'analysis_raster':[dw,dh],
            'model_executed':model is not None,'backend':'torchvision_raft_cpu_bidirectional'}


if __name__ == '__main__':
    job_path, output = map(Path,sys.argv[1:])
    results = run(json.loads(job_path.read_text(encoding='utf-8')))
    with output.open('x',encoding='utf-8') as handle:
        json.dump(results,handle,ensure_ascii=False,allow_nan=False)
