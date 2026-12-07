import asyncio
import io
import json
import os
from pathlib import Path
from uuid import uuid4
import zipfile

import av
import numpy as np
import pytest
from PIL import Image
from aiohttp.test_utils import TestClient, TestServer

from h3_audio_t8_pkg.director_film import film_media, prepare_film
from h3_audio_t8_pkg.director_mask_author import export_author, load_author, load_mask_sequence, render_authored, save_author
from h3_audio_t8_pkg.director_mask_tracking import download, latest, propagate, suggest_png
from h3_audio_t8_pkg.director_project import ProjectStore, file_sha, new_project
from test_director_caption_routes import routes_for


def tracking_fixture(root):
    store=ProjectStore(root/'user',root/'input')
    output=root/'output';output.mkdir()
    project=new_project();owner=project['id']; shot=project['doc']['shots'][0]
    shot.update(name='遮挡重现再切镜',adoptedResultId='source-adopted')
    from copy import deepcopy
    other=deepcopy(shot);other.update(id=str(uuid4()), name='另一镜独立遮罩',adoptedResultId='other')
    project['doc']['shots'].append(other)
    source=output/'motion.mp4'
    width,height=896,512
    rng=np.random.default_rng(5)
    noise=rng.integers(0,40,size=(64,112,1),dtype=np.uint8).repeat(8,0).repeat(8,1)
    back=np.full((height,width,3),[47,71,90],dtype=np.uint8)+noise
    patch=rng.integers(0,65,size=(20,26,1),dtype=np.uint8).repeat(6,0).repeat(6,1)+np.array([188,20,35],dtype=np.uint8)
    with av.open(str(source),'w') as container:
        stream=container.add_stream('libx264',rate=24)
        stream.width,stream.height,stream.pix_fmt=width,height,'yuv420p'
        stream.options={'threads':'1','bf':'0','crf':'16'}
        for frame in range(22):
            if frame>=17:
                rgb=np.full_like(back,[216,211,155])-noise
                rgb[45:155,500:810]=[16,29,54]
            else:
                rgb=back.copy()
                x=200+frame*12
                rgb[192:312,x:x+156]=patch
                if 7<=frame<=10:
                    rgb[182:332,270:493]=[32,210,30]
            image=av.VideoFrame.from_ndarray(rgb,format='rgb24')
            for packet in stream.encode(image):container.mux(packet)
        for packet in stream.encode():container.mux(packet)
    records=[{'shot_id':item['id'],'prompt_id':item['adoptedResultId'],'state':'success',
                'outputs':{'save':{'images':[{'filename':'motion.mp4','type':'output'}]}}} for item in project['doc']['shots']]
    film=prepare_film(store,project,records,output);assert film['ready'],film
    uid=str(uuid4())
    ids=owner,film['id'],0,uid
    draft=load_author(store,*ids)
    w,h=width-1,height-1
    for frame in (4,14):
        mid=200+frame*12+78
        draft['strokes'][str(frame)]=[{'tool':'paint','width':.17,'points':[[mid/w,240/h],[mid/w,265/h]]}]
    saved=save_author(store,*ids,draft)
    return store,project,film,ids,saved


def read_mask(path,frame):
    with zipfile.ZipFile(path) as archive:
        return np.asarray(Image.open(io.BytesIO(archive.read(f'frames/{frame:06d}.png'))))


def test_d11_actual_raft_04mp_cut_occlusion_and_corrected_reopen(tmp_path,monkeypatch):
    model=os.environ.get('T8_D11_MODEL')
    if not model:
        pytest.skip('set T8_D11_MODEL to a local torchvision RAFT-small checkpoint')
    import folder_paths

    store,project,film,ids,saved=tracking_fixture(tmp_path)
    source=film_media(store,*ids[:3]); source_sha=file_sha(source)
    assert saved['source']['width']*saved['source']['height']==458752
    monkeypatch.setattr(folder_paths,'get_full_path_or_raise',lambda kind,name:str(Path(model).resolve()) if kind=='optical_flow' and name=='local-raft' else None)
    request=dict(author_sha256=saved['sha256'],start=0,end=21,model_name='local-raft',model_type='raft_small',
                 scene_cut_threshold=.2,minimum_confidence=.3)
    manual=export_author(store,*ids)
    run_id=str(uuid4())
    app=routes_for(monkeypatch,store)
    async def run_http():
        async with TestClient(TestServer(app)) as client:
            base=f'/minimax_h3_t8/director/films/{ids[0]}/{ids[1]}/masks/0/{ids[3]}/propagation'
            assert await (await client.get(base)).json()=={'run':None,'current':False}
            result=await client.post(base+'/'+run_id,json=request)
            assert result.status==201,await result.text()
            value=await result.json()
            replay=await client.post(base+'/'+run_id,json=request)
            assert replay.status==201 and await replay.json()==value
            assert (await (await client.get(base)).json())['run']==value
            response=await client.get(base+'/'+run_id+'/frames/2')
            assert response.status==200 and (await response.json())['mask_url'].startswith('data:image/png;base64,')
            assert (await client.get(base+'/'+run_id+'/frames/8')).status==400
            response=await client.get(base+'/'+run_id+'/file')
            assert response.status==200 and (await response.read())[:4]==b'PK\x03\x04'
            return value

    run=asyncio.run(run_http())
    path=download(store,*ids,run['id'])
    history=latest(store,*ids)
    assert history=={'run':run,'current':True} and run['model_executed'] and run['scene_cuts']==[17]
    assert run['anchors']==[4,14] and load_author(store,*ids)==saved
    assert [(r['frame'],r['state']) for r in run['frames'] if r['frame']>=17]==[(i,'cut_no_anchor') for i in range(17,22)]
    assert not read_mask(path,17).any() and not read_mask(path,21).any()
    assert all(np.array_equal(read_mask(path,i),read_mask(manual,i)) for i in (4,14))
    assert run['frames'][8]['state']=='low_confidence' and not read_mask(path,8).any()
    assert run['frames'][2]['state']=='propagated' and run['frames'][15]['state']=='propagated'
    yy,xx=np.where(read_mask(path,2)>127)
    assert abs(np.mean(xx)-(200+2*12+78))<20
    with pytest.raises(ValueError,match='没有可采用'):
        suggest_png(store,saved,run['id'],8)
    with pytest.raises(ValueError,match='来源'):
        download(store,ids[0],ids[1],1,ids[3],run['id'])

    row=run['frames'][2]
    edited={**saved,'strokes':{**saved['strokes'],'2':[{'tool':'erase','width':.07,'points':[[302/895,251/511]]}]},
            'bases':{'2':{'run_id':run['id'],'png_sha256':row['png_sha256']}}}
    corrected=save_author(store,*ids,edited)
    assert corrected==load_author(store,*ids) and not latest(store,*ids)['current']
    after_mask=np.asarray(render_authored(store,corrected,2))
    before_mask=read_mask(path,2)
    assert after_mask[251,302]==0 and before_mask[251,302]>127
    assert 0<np.count_nonzero(after_mask)<np.count_nonzero(before_mask)
    latest_run=propagate(store,*ids,str(uuid4()),{**request,'author_sha256':corrected['sha256']})
    corrected_path=download(store,*ids,latest_run['id'])
    assert latest_run['anchors']==[2,4,14] and latest(store,*ids)['current']
    assert np.array_equal(read_mask(corrected_path,2),after_mask)
    assert all(np.array_equal(read_mask(corrected_path,i),read_mask(path,i)) for i in (4,14))
    assert file_sha(source)==source_sha and project['doc']['shots'][0]['adoptedResultId']=='source-adopted'
    import torch
    with av.open(str(source)) as media:
        source_frames=torch.from_numpy(np.stack([frame.to_ndarray(format='rgb24') for frame in media.decode(video=0)])).float()/255
    masks,manifest=load_mask_sequence(corrected_path,source_frames)
    assert tuple(masks.shape)==(22,512,896) and manifest['automatic_tracking']
    assert np.array_equal(masks[2].mul(255).round().byte().numpy(),after_mask)
    assert not masks[17:].count_nonzero()
    (tmp_path/'qualification.json').write_text(json.dumps({'source':str(source),'source_sha':source_sha,'base_mask':str(path),
        'corrected_mask':str(corrected_path),'run':run,'corrected':latest_run,'consumed_mask_shape':list(masks.shape)},ensure_ascii=False,indent=2),encoding='utf-8')


def test_d11_anchor_and_range_validation_without_running_a_model(tmp_path):
    store,_,_,ids,saved=tracking_fixture(tmp_path)
    body=dict(author_sha256=saved['sha256'],start=20,end=22,model_name='not-a-valid-file',model_type='raft_small',
              scene_cut_threshold=.2,minimum_confidence=.3)
    with pytest.raises(ValueError,match='本镜采用帧范围'):
        propagate(store,*ids,str(uuid4()),body)
    with pytest.raises(ValueError,match='未画人工遮罩'):
        propagate(store,*ids,str(uuid4()),{**body,'start':18,'end':21})
    with pytest.raises(ValueError,match='最新人工遮罩稿'):
        propagate(store,*ids,str(uuid4()),{**body,'start':0,'end':20,'author_sha256':'stale'})
