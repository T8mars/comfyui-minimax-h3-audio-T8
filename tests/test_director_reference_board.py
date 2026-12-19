from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import uuid

from PIL import Image, ImageDraw
import pytest

from h3_audio_t8_pkg.director_project import ProjectStore, compile_project, new_project, validate_project
from h3_audio_t8_pkg.director_reference_board import FIELD, LINKS, inspect, original_path, render_sheet
from h3_audio_t8_pkg.director_bundle import prepare_bundle, build_bundle, import_bundle, inspect_bundle
from h3_audio_t8_pkg.director_generation import _relay_plan_inputs
from test_director_bundle import upload


def uid():
    return str(uuid.uuid4())


def picture(store, name, size, rgb, *, rotate=False):
    aid = uid()
    path = store.input_root / 't8_director' / aid / ('source.jpg' if rotate else 'source.png')
    path.parent.mkdir(parents=True)
    image = Image.new('RGB', size, rgb)
    draw = ImageDraw.Draw(image)
    draw.rectangle((size[0]//8, size[1]//8, size[0]*7//8, size[1]*7//8), outline='white', width=6)
    if rotate:
        exif = image.getexif()
        exif[274] = 6
        image.save(path, exif=exif)
    else:
        image.save(path)
    return store.register_asset(path, aid, name)


def make_cell(asset, label):
    return dict(id=uid(), asset_id=asset['id'], sha256=asset['sha256'], width=asset['width'], height=asset['height'], label=label)


def sample(store):
    project = new_project()
    shared = picture(store, '全片原图', (896,512), '#666666')
    vertical = picture(store, '长椅竖图', (896,512), '#234e77', rotate=True)
    wide = picture(store, '原地点横图', (896,512), '#245b44')
    missing = picture(store, '待恢复图', (896,512), '#763942')
    new = picture(store, '新地点横图', (896,512), '#805220')
    project['assets'] = [shared, vertical, wide, missing, new]
    doc = project['doc']
    doc['shots'] += [dict(deepcopy(doc['shots'][0]),id=uid()) for _ in range(2)]
    for i, shot in enumerate(doc['shots'], 1):
        shot.update(name=f'第{i}镜', mode='text', simplePrompt='@image1 保持原调度', writingMode='simple')
    doc['sharedRefs'] = [shared['id']]
    project['aliasMaps'] = {shot['id']:{'@image1': shared['id']} for shot in doc['shots']}
    return project, vertical, wide, missing, new


def add_board(project, assets):
    board = {'id':uid(),'purpose':'location','title':'站台勘景','cells':[make_cell(a, a['name']) for a in assets]}
    project['doc'][FIELD] = [board]
    for shot in project['doc']['shots'][:2]:
        shot[LINKS] = {'location':board['cells'][1]['id']}
    return board


def test_real_images_mixed_orientation_missing_original_and_shot_scope(tmp_path):
    store = ProjectStore(tmp_path/'user', tmp_path/'input')
    project, vertical, wide, missing, new = sample(store)
    board = add_board(project,[vertical,wide,missing])
    before = deepcopy(project)
    before_compiled = compile_project(project, store)
    assert before_compiled['ready'], before_compiled['errors']
    assert project == before
    assert before_compiled['shots'][0]['aliases'][0]['native']=='<Picture 1>'
    assert before_compiled['shots'][0]['media_map'][-1]['sha256']==wide['sha256']
    assert '空间，不参考其中的人物身份' in before_compiled['shots'][0]['prompt']
    assert '原地点横图' in _relay_plan_inputs(before_compiled['shots'][0])['global_prompt']
    assert 'reference_board_prompt' not in before_compiled['shots'][2]
    (store.input_root/missing['server_path']).unlink()
    view = inspect(store, project, board['id'])
    assert [row['available'] for row in view['cells']]==[True,True,False]
    assert [(row['orientation'], row['ratio']) for row in view['cells']]==[('portrait',[4,7]),('landscape',[7,4]),('landscape',[7,4])]
    original = original_path(store,vertical['id'],vertical['sha256']).read_bytes()
    assert sha256(original).hexdigest()==vertical['sha256']
    with pytest.raises(ValueError, match='SHA'):
        original_path(store,vertical['id'],wide['sha256'])
    data = render_sheet(store, view)
    with Image.open(BytesIO(data)) as sheet:
        assert sheet.size == (896,512)
        assert sheet.getpixel((152,103)) != sheet.getpixel((42,42)) # contained portrait
        assert sheet.getpixel((478,103)) != sheet.getpixel((318,21)) # contained landscape
        assert sheet.getpixel((626,42))==sheet.getpixel((802,174)) # missing placeholder
    original_cell_id = board['cells'][1]['id']
    board['cells'][1] = {**make_cell(new, '新站台 · <Picture 99>'),'id':original_cell_id}
    after = compile_project(project, store)
    assert after['ready'], after['errors']
    for i in range(2):
        assert after['shots'][i]['media_map'][-1]['sha256']==new['sha256']
        assert '新站台 · ＜Picture 99＞' in after['shots'][i]['prompt']
        assert '原地点横图' not in after['shots'][i]['prompt']
        assert after['shots'][i]['source_drafts']==before_compiled['shots'][i]['source_drafts']
    assert after['shots'][2]==before_compiled['shots'][2]
    assert file_sha(store.input_root/wide['server_path'])==wide['sha256']
    (store.input_root/new['server_path']).unlink()
    bad = compile_project(project, store)
    assert not bad['ready'] and {e['shot_id'] for e in bad['errors']}=={s['id'] for s in project['doc']['shots'][:2]}
    assert compile_project(project,store,shot_id=project['doc']['shots'][2]['id'])['ready']
    saved = store.save(project,0)
    assert store.load(project['id'])['doc'][FIELD]==saved['doc'][FIELD]
    if root := os.environ.get('T8_D13_ARTIFACTS'):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        path = root/'reference-board-mixed-orientation.png'
        path.write_bytes(data)
        with Image.open(path) as image:
            image.load()
            print(f'contact sheet {path.resolve()} {image.width}x{image.height} sha256={file_sha(path)}')
        print(f'original exif portrait sha256={sha256(original).hexdigest()}; verified same bytes')
        print('location replacement changed exactly two compiled prompts; independent shot unchanged')


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def test_bundle_copy_remaps_reference_original_but_keeps_cell_identifier_and_bytes(tmp_path):
    store = ProjectStore(tmp_path/'user', tmp_path/'input')
    project, vertical, wide, missing, _ = sample(store)
    board = add_board(project,[vertical,wide,missing])
    output = tmp_path/'output'
    output.mkdir()
    plan = prepare_bundle(store, project, [], output, include_results=False)
    assert plan['ready'], plan
    archive = build_bundle(store, project['id'], plan['id'])
    destination = ProjectStore(tmp_path/'fresh-user', tmp_path/'fresh-input')
    new_id = uid()
    upload_id = upload(destination,archive)
    inspect_bundle(destination,upload_id)
    import_bundle(destination, output, upload_id, new_id)
    saved = destination.load(new_id)
    fresh = saved['doc'][FIELD][0]
    assert fresh['cells'][1]['id']==board['cells'][1]['id']
    assert fresh['cells'][1]['asset_id']!=wide['id']
    assert fresh['cells'][1]['sha256']==wide['sha256']
    compiled = compile_project(saved, destination)
    assert compiled['ready'] and compiled['shots'][0]['media_map'][-1]['sha256']==wide['sha256']
    saved['doc']['shots'][0][LINKS]={'pose':fresh['cells'][1]['id']}
    with pytest.raises(ValueError, match='用途'):
        validate_project(saved)


@pytest.mark.parametrize("drift", ["dimensions", "size", "legacy"])
def test_inspection_checks_registered_original_like_compilation(tmp_path, drift):
    store = ProjectStore(tmp_path/'user', tmp_path/'input')
    project, vertical, wide, *_ = sample(store)
    board = add_board(project, [vertical, wide])
    if drift == "dimensions":
        wide["width"] = board["cells"][1]["width"] = 123
    elif drift == "size":
        wide["size"] += 1
    else:
        del wide["server_path"]
    before = deepcopy(project)
    assert compile_project(project, store)["ready"] is (drift == "legacy")
    view = inspect(store, project, board["id"])
    assert [row["available"] for row in view["cells"]] == [True, drift == "legacy"]
    assert project == before
