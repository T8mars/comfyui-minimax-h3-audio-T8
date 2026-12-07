"""Same frozen native-resolution color chart and moving footage, pre/post LUT."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

import av
import numpy as np
from PIL import Image
import pytest

from h3_audio_t8_pkg.director_film import prepare_film
from h3_audio_t8_pkg.director_film_export import POLICY, export_file, lut_preview, reserve_export, run_export
from h3_audio_t8_pkg.director_film_lut import MAX_UPLOAD, _cube_path, _input_domain, color_input, parse_cube, register_cube, video_filter
from h3_audio_t8_pkg.director_project import ProjectStore, file_sha, new_project
from h3_audio_t8_pkg.ffmpeg_utils import resolve_ffmpeg
from test_director_film import video

WIDTH, HEIGHT = 896, 512
CORRECTION = b'''# authored for regression, not a bundled creative LUT
TITLE "Test warm-to-cool"
LUT_3D_SIZE 2
LUT_3D_INPUT_RANGE 0.0 1.0
0.035 0.01 0.10
0.68 0.01 0.10
0.035 0.90 0.10
0.68 0.90 0.10
0.035 0.01 1.12
0.68 0.01 1.12
0.035 0.90 1.12
0.68 0.90 1.12
'''
OPTIONS = {'policy':POLICY,'confirm_encoding':True,'width':WIDTH,'height':HEIGHT}


def run_ffmpeg(*options):
    return subprocess.run([resolve_ffmpeg(),'-hide_banner','-loglevel','error','-nostdin','-y',*map(str,options)],
                          capture_output=True,check=True,timeout=90)


def native_fixture(tmp_path):
    store = ProjectStore(tmp_path/'user',tmp_path/'input')
    output = tmp_path/'output'
    output.mkdir()
    root = Path(os.environ['T8_D14_BASELINE']) if 'T8_D14_BASELINE' in os.environ else None
    paths = [output/'0.mp4',output/'1.mp4']
    if root and (root/'source-color-chart.mp4').exists() and (root/'source-actor-motion.mp4').exists():
        for name,path in zip(('source-color-chart.mp4','source-actor-motion.mp4'),paths):
            shutil.copyfile(root/name,path)
    else:
        run_ffmpeg('-f','lavfi','-i','smptehdbars=size=896x512:rate=24','-f','lavfi','-i',
                   'sine=frequency=440:sample_rate=48000','-vf','setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709',
                   '-c:v','libx264','-threads','1','-bf','0','-c:a','aac','-ar','48000','-ac','2',
                   '-t','1','-pix_fmt','yuv420p','-movie_timescale','48000',paths[0])
        video(paths[1],110,width=WIDTH,height=HEIGHT,tone=660,frames=12)
    if 'T8_D14_CAMERA' in os.environ:
        shutil.copyfile(os.environ['T8_D14_CAMERA'],paths[1])
    project = new_project()
    first = project['doc']['shots'][0]
    first.update(name='Chart',adoptedResultId='lut-chart')
    second = dict(deepcopy(first),id=str(uuid4()),name='Actor',adoptedResultId='lut-actor')
    project['doc']['shots'].append(second)
    first['filmTrim'] = {'in_frame':3,'out_frame':19}
    second['filmTrim'] = {'in_frame':2,'out_frame':10}
    records = [{'shot_id':s['id'],'prompt_id':s['adoptedResultId'],'state':'success',
                'outputs':{'save':{'images':[{'filename':clip.name,'type':'output'}]}}}
               for s,clip in zip(project['doc']['shots'],paths)]
    film = prepare_film(store,project,records,output)
    assert film['ready'],film
    assert all((x['media']['width'],x['media']['height'])==(WIDTH,HEIGHT) for x in film['entries'])
    return store, project, film, paths


def read_audio(path):
    with av.open(str(path)) as media:
        return np.concatenate([frame.to_ndarray() for frame in media.decode(audio=0)],axis=-1)


def final_rgb(path,wanted):
    # Match the display conversion used after the shared YUV420 stage.
    filter = f'trim=start_frame={wanted}:end_frame={wanted+1},scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24'
    out = run_ffmpeg('-filter_threads','1','-threads','1','-i',path,'-vf',filter,'-frames:v','1',
                     '-an','-f','rawvideo','-pix_fmt','rgb24','-threads','1','-')
    return np.frombuffer(out.stdout,np.uint8).astype(np.int16).reshape(HEIGHT,WIDTH,3)


def test_preview_export_same_lut_preserves_original_and_final_audio(tmp_path):
    store, project, film, paths = native_fixture(tmp_path)
    owner = project['id']
    hashes = [file_sha(path) for path in paths]
    grade = register_cube(store,owner,CORRECTION)
    assert grade['table_outside_sdr'] and grade['table_max']==1.12
    assert grade['sha256']==sha256(CORRECTION).hexdigest()
    binding = {'sha256':grade['sha256'],'untagged_range':'limited'}
    outputs=[]
    for options in [OPTIONS,{**OPTIONS,'lut':binding}]:
        job_id = str(uuid4())
        queued, created = reserve_export(store,owner,film['id'],job_id,options)
        assert queued['state']=='queued' and created
        job = run_export(store,owner,film['id'],job_id)
        assert job['state']=='success',job.get('error')
        assert (job['media']['width'],job['media']['height'],job['media']['frames'])==(896,512,24)
        outputs.append(export_file(store,owner,film['id'],job_id))
    assert job['media']['color_grade']['decoded_output']['signal']==dict(matrix=1,primaries=1,transfer=1,range=1)
    assert [file_sha(path) for path in paths]==hashes
    assert np.array_equal(read_audio(outputs[0]),read_audio(outputs[1]))
    results=[]
    for index, source_frame, final_frame in [(0,3,0),(0,18,15),(1,6,20)]:
        args = {'index':index,'frame':source_frame,'width':WIDTH,'height':HEIGHT}
        before = lut_preview(store,owner,film['id'],{**args,'lut':None})
        after = lut_preview(store,owner,film['id'],{**args,'lut':binding})
        with Image.open(BytesIO(before)) as im:
            assert im.size == (WIDTH,HEIGHT)
            baseline = np.array(im,dtype=np.int16)
        with Image.open(BytesIO(after)) as im:
            assert im.size == (WIDTH,HEIGHT)
            preview = np.array(im,dtype=np.int16)
        decoded = final_rgb(outputs[1],final_frame)
        difference = np.abs(decoded-preview)
        metrics = {'chart_or_motion':index,'source_frame':source_frame,'export_frame':final_frame,
                   'lut_mean_change':float(np.abs(preview-baseline).mean()),'export_mean_abs_error':float(difference.mean()),
                   'export_p99_abs_error':float(np.percentile(difference,99))}
        assert metrics['lut_mean_change']>=8,metrics
        assert metrics['export_mean_abs_error']<4 and metrics['export_p99_abs_error']<=10,metrics
        results.append(metrics)
        if root:=os.environ.get('T8_D14_ARTIFACTS'):
            root = Path(root)
            root.mkdir(parents=True,exist_ok=True)
            (root/f'frame-{final_frame:02d}-bypass.png').write_bytes(before)
            (root/f'frame-{final_frame:02d}-graded.png').write_bytes(after)
            Image.fromarray(decoded.astype(np.uint8)).save(root/f'frame-{final_frame:02d}-export-decoded.png')
    if root:=os.environ.get('T8_D14_ARTIFACTS'):
        import json
        root = Path(root)
        for tag,path in zip(('bypass','graded'),outputs):
            shutil.copyfile(path,root/f'{tag}.mp4')
        report = {'frames':results,'resolution':[WIDTH,HEIGHT],'decoded_audio_bit_exact':True,
                  'grade_readback':job['media']['color_grade'],'source_sha256':hashes,
                  'baseline_sha256':file_sha(outputs[0]),'graded_sha256':file_sha(outputs[1])}
        print(json.dumps(report,ensure_ascii=False))
        (root/'proof.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')


@pytest.mark.parametrize('data', [b'LUT_1D_SIZE 2\n0 0 0\n1 1 1\n',
    CORRECTION.replace(b'0.68 0.90 1.12',b'0.68 0.90 nan'),CORRECTION[:-17],
    CORRECTION.replace(b'0.0 1.0',b'1.0 0.0'), CORRECTION.replace(b'1.12',b'9e400'),
    CORRECTION+b'0 0 0\n',b'\x9d'],ids=['1d','nan','truncated','domain','overflow','surplus','binary'])
def test_reject_actual_invalid_tables(data):
    with pytest.raises(ValueError):
        parse_cube(data)


def test_reject_file_over_upload_budget():
    with pytest.raises(ValueError,match='16 MiB'):
        parse_cube(b'x'*(MAX_UPLOAD+1))


def test_nonzero_domain_is_measured_not_just_a_tag(tmp_path):
    cube = b'LUT_3D_SIZE 2\nDOMAIN_MIN 0.25 0.25 0.25\nDOMAIN_MAX 0.75 0.75 0.75\n'
    cube += ''.join(f'{r} {g} {b}\n' for b in (0,1) for g in (0,1) for r in (0,1)).encode()
    canonical, meta = parse_cube(cube)
    assert b'DOMAIN_MIN' not in canonical and meta['input_min']==[0.25]*3
    (tmp_path/'unit.cube').write_bytes(canonical)
    # Planar GBR float input, controlled values below, inside and above the domain.
    raw = np.broadcast_to(np.array([0.08,0.40,0.92],dtype='<f4')[:,None,None],(3,HEIGHT,WIDTH)).copy()
    command = [resolve_ffmpeg(),'-v','error','-filter_threads','1','-f','rawvideo','-pixel_format','gbrpf32le',
               '-video_size',f'{WIDTH}x{HEIGHT}','-i','-','-vf',
               _input_domain(meta)+',lut3d=file=unit.cube:interp=tetrahedral',
               '-frames:v','1','-threads','1','-f','rawvideo','-pix_fmt','gbrpf32le','-']
    result = subprocess.run(command,cwd=tmp_path,input=raw.tobytes(),capture_output=True,check=True,timeout=90)
    mapped=np.frombuffer(result.stdout,dtype='<f4').reshape((3,HEIGHT,WIDTH))
    assert np.allclose(mapped[:,HEIGHT//2,WIDTH//2],[0,0.30,1.0],atol=1e-6)


def test_fully_tagged_full_range_10bit_is_not_relabelled_as_limited_input(tmp_path):
    source = tmp_path/'full10.mp4'
    run_ffmpeg('-f','lavfi','-i','smptehdbars=size=896x512:rate=24','-filter_threads','1',
               '-vf','scale=in_range=tv:out_range=pc,format=yuv420p10le,setparams=range=full:color_primaries=bt709:color_trc=bt709:colorspace=bt709',
               '-c:v','libx264','-threads','1','-frames:v','2',source)
    native = color_input(source,'deny')
    assert native['range']=='full' and native['bits']==10 and native['assigned']==[]
    assert color_input(source,'limited')==native
    assert 'rangein=full:' in video_filter(0,1,WIDTH,HEIGHT,native,parse_cube(CORRECTION)[1])


def test_preview_export_fail_closed_on_unbound_lut_hdr_and_missing_tags(tmp_path):
    store, project, film, paths = native_fixture(tmp_path)
    owner = project['id']
    row = register_cube(store,owner,CORRECTION)
    digest = row['sha256']
    colors = {'sha256':digest,'untagged_range':'deny'}
    with pytest.raises(ValueError, match='未标记'):
        reserve_export(store,owner,film['id'],str(uuid4()),{**OPTIONS,'lut':colors})
    preview = {'index':0,'frame':3,'width':WIDTH,'height':HEIGHT,
               'lut':{**colors,'untagged_range':'limited'}}
    with pytest.raises(ValueError,match='已采用'):
        lut_preview(store,owner,film['id'],{**preview,'frame':19})
    hdr = tmp_path/'pq.mp4'
    run_ffmpeg('-i',paths[0],'-map','0:v:0','-c:v','copy','-bsf:v',
               'h264_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9',hdr)
    with pytest.raises(ValueError,match='仅支持 BT.709 SDR'):
        color_input(hdr,'limited')
    with pytest.raises(FileNotFoundError):
        lut_preview(store,owner,film['id'],{**preview,'lut':{**preview['lut'],'sha256':'0'*64}})
    job_id = str(uuid4())
    reserve_export(store,owner,film['id'],job_id,{**OPTIONS,'lut':preview['lut']})
    _cube_path(store,owner,digest).write_bytes(CORRECTION+b'bad')
    with pytest.raises(ValueError,match='原件已变化'):
        lut_preview(store,owner,film['id'],preview)
    failed = run_export(store,owner,film['id'],job_id)
    assert failed['state']=='error' and '原件已变化' in failed['error']
    with pytest.raises(ValueError,match='尚未成功'):
        export_file(store,owner,film['id'],job_id)
