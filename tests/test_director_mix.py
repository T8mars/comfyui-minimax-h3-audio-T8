"""Pure PCM and native 896×512 frozen-film mixing, receipts, and both exports."""
import asyncio
from copy import deepcopy
from fractions import Fraction
import hashlib
import io
from uuid import uuid4
import wave
from zipfile import ZipFile

from aiohttp.test_utils import TestClient, TestServer
import av
import numpy as np
import pytest

from h3_audio_t8_pkg import director_routes
from h3_audio_t8_pkg import director_mix_film as mix_film
from h3_audio_t8_pkg.director_editorial import POLICY as EDL
from h3_audio_t8_pkg.director_film import prepare_film
from h3_audio_t8_pkg.director_film_export import POLICY as MP4, _read_status, export_file, reserve_export, run_export
from h3_audio_t8_pkg.director_media import run_media
from h3_audio_t8_pkg.director_mix_pcm import defaults, render_wav
from h3_audio_t8_pkg.director_project import file_sha
from test_director_caption_routes import routes_for
from test_director_editorial import fixture as edit_fixture


def register_wav(store,pcm,name,rate=48000):
    uid = str(uuid4())
    path = store.input_root/'t8_director'/uid/'source.wav'
    path.parent.mkdir(parents=True)
    with wave.open(str(path),'wb') as wav:
        wav.setparams((2,2,rate,0,'NONE','not compressed'))
        wav.writeframes(pcm.astype('<i2').tobytes())
    return store.register_asset(path,uid,name)


def read_pcm(audio):
    with wave.open(io.BytesIO(audio),'rb') as wav:
        assert (wav.getframerate(),wav.getsampwidth(),wav.getnchannels())==(48000,2,2)
        return np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').reshape(-1,2)


def test_gain_curve_trim_fades_silence_and_clipping_no_automatic_normalization(tmp_path):
    tone = np.repeat(np.full((8000,1),10000,np.int16),2,axis=1)
    setup = defaults({'music':8000},6)
    track = setup['tracks']['music']
    track.update(in_frame=1,out_frame=4,place_frame=2,fade_in=1,fade_out=1,
                 points=[{'frame':3,'gain_db10':0},{'frame':4,'gain_db10':-60}])
    file = tmp_path/'fade.wav'
    render_wav({'music':tone},setup,6,file,block=1231)
    audio = read_pcm(file.read_bytes())
    assert len(audio)==12000 and np.all(audio[:4000]==0) and np.all(audio[10000:]==0)
    assert list(audio[[4000,5000,6000,7000,8000,9999],0])==[0,5000,10000,7079,5009,0]
    track.update(fade_in=0,fade_out=0,points=[{'frame':2,'gain_db10':120}])
    with pytest.raises(ValueError,match='没有自动压缩'):
        render_wav({'music':tone},setup,6,tmp_path/'clip.wav')
    with pytest.raises(ValueError,match='独奏音轨不存在'):
        render_wav({'music':tone},setup,6,tmp_path/'missing.wav',solo='dialogue')


def test_duck_window_across_block_and_cut_no_voice_keeps_music_identical(tmp_path):
    music = np.full((60000,2),4000,dtype='<i2')
    speech = np.zeros_like(music)
    speech[26000:36000]=6000
    config = defaults({'dialogue':len(speech),'music':len(music)},30)
    config['tracks']['music']['points'][0]['gain_db10']=0
    config['duck'].update(enabled=True,amount=50)
    a,b,c = (tmp_path/f'{k}.wav' for k in ('a','b','c'))
    inputs = {'dialogue':speech,'music':music}
    render_wav(inputs,config,30,a,block=30000)
    render_wav(inputs,config,30,b,block=8192)
    assert a.read_bytes()==b.read_bytes()
    mix = read_pcm(a.read_bytes())
    assert list(mix[[0,20000,30000,50000],0])==[4000,4000,8000,4000]
    config['duck']['enabled']=False
    render_wav(inputs,config,30,c)
    clean = read_pcm(c.read_bytes())
    assert np.array_equal(clean.astype(np.int32)-speech,music)
    config['duck']['enabled']=True
    render_wav({'dialogue':np.zeros_like(speech),'music':music},config,30,tmp_path/'silent.wav')
    assert np.array_equal(read_pcm((tmp_path/'silent.wav').read_bytes()),music)


def fixture(tmp_path, *, browser=False):
    store, output, project, records, native = edit_fixture(tmp_path,browser=browser)
    dialogue=np.zeros((92000,2),dtype='<i2')
    x=np.arange(22000)
    dialogue[28000:50000] = (6400*np.sin(2*np.pi*x*232/48000)).astype('<i2')[:,None]
    music=np.full_like(dialogue,3000)
    project['assets']=[register_wav(store,dialogue,'对白.wav'),register_wav(store,music,'音乐.wav')]
    return store,output,store.save(project,project['revision']),records,native,dialogue,music


def test_native_audio_gap_is_not_flattened_onto_the_mix_timeline(tmp_path):
    # MOV's PCM muxer coalesces packets and drops arbitrary per-packet gaps.
    # Matroska preserves two 20ms packets with a 40ms hole between them.
    source=tmp_path/'gap.mka'
    with av.open(str(source),'w') as mov:
        track=mov.add_stream('pcm_s16le',rate=48000)
        track.layout='stereo'
        for pts in (0,2880):
            frame=av.AudioFrame.from_ndarray(np.zeros((1,1920),dtype='<i2'),format='s16',layout='stereo')
            frame.sample_rate,frame.pts,frame.time_base=48000,pts,Fraction(1,48000)
            for packet in track.encode(frame):
                mov.mux(packet)
        for packet in track.encode():
            mov.mux(packet)
    with pytest.raises(ValueError,match='PTS 间隙或重叠'):
        run_media('mix_pcm_clock',source)


def test_export_status_retries_windows_sharing_without_inventing_progress():
    class Receipt:
        reads=0
        def read_text(self, **_):
            self.reads+=1
            if self.reads<3:
                error=PermissionError(13,'receipt busy')
                error.winerror=32
                raise error
            return '{"state":"running","done":1}'
    source=Receipt()
    assert _read_status(source)=={'state':'running','done':1} and source.reads==3


def test_native_cut_pcm_http_preview_exact_edl_and_aac_uses_same_wave(tmp_path,monkeypatch):
    store,output,project,records,native,dialogue,music=fixture(tmp_path)
    film=prepare_film(store,project,records,output)
    assert film['ready'] and all(x['media']['width']*x['media']['height']>=400000 for x in film['entries'])
    source_hashes = {path:file_sha(path) for path in output.iterdir()}
    aid,rid,solo_id=(str(uuid4()) for _ in range(3))
    app=routes_for(monkeypatch,store)
    route = director_routes.PREFIX+f"/films/{project['id']}/{film['id']}/mix/{aid}"
    body = {'project':project,'film_sha256':film['sha256'],'dialogue_asset':project['assets'][0]['id'],
            'music_asset':project['assets'][1]['id']}
    async def scenario():
        async with TestClient(TestServer(app)) as client:
            response = await client.post(route,json=body)
            assert response.ok,await response.text()
            analysis = await response.json()
            assert analysis['cuts']==[0,20,46]
            assert analysis['tracks']['dialogue']['rate']==48000 and analysis['tracks']['music']['clock']['sample_rate']==48000
            assert analysis['tracks']['music']['pcm_sha256']==hashlib.sha256(music.tobytes()).hexdigest()
            assert analysis['tracks']['dialogue']['pcm_sha256']==hashlib.sha256(dialogue.tobytes()).hexdigest()
            assert np.array_equal(np.fromfile(mix_film._verified_pcm(store,analysis['tracks']['original']),dtype='<i2').reshape(-1,2)[:40000],
                                  native[0][10000:50000])
            assert (await client.post(route,json=body)).ok
            assert (await client.post(route,json={**body,'music_asset':None})).status==400

            # No decoder is usable during gain/solo/mute edits. The captured
            # PCM bytes, not even a second decode, must feed both auditions.
            with monkeypatch.context() as no_decode:
                no_decode.setattr(mix_film,'resolve_ffmpeg',lambda:pytest.fail('audition tried to initialize FFmpeg'))
                config=deepcopy(analysis['defaults'])
                config['tracks']['music']['points'][0]['gain_db10']=0
                options={'analysis_sha256':analysis['sha256'],'recipe':config,'solo':None}
                response = await client.post(route+'/renders/'+rid,json=options)
                assert response.ok,await response.text()
                base = await response.json()
                config['duck'].update(enabled=True,amount=65)
                duck_id = str(uuid4())
                current = await (await client.post(route+'/renders/'+duck_id,json=options)).json()
                assert current['samples']==92000,current
                solo = await (await client.post(route+'/renders/'+solo_id,json={**options,'solo':'music'})).json()
                files=[]
                for render in (base, current, solo):
                    response = await client.get(route+'/renders/'+render['id']+'/wav')
                    assert response.ok and response.headers['X-T8-PCM-SHA256']==render['pcm_sha256']
                    files.append(await response.read())
                return current,solo,files

    current,solo,files=asyncio.run(asyncio.wait_for(scenario(),timeout=60))
    base,ducked,independent=map(read_pcm,files)
    assert np.array_equal(independent,music) and np.array_equal(base.astype(np.int32)-dialogue,music)
    assert np.mean((ducked-dialogue)[38000:43000]) < 0.7*3000
    assert np.array_equal((ducked-dialogue)[:20000],music[:20000])
    bind={'analysis_id':aid,'render_id':current['id'],'render_sha256':current['sha256']}
    options={'policy':MP4,'confirm_encoding':True,'width':896,'height':512,'mix':bind}
    args=(store,project['id'],film['id'])
    with pytest.raises(ValueError,match='独奏不会写入'):
        reserve_export(*args,str(uuid4()),{**options,'mix':{'analysis_id':aid,'render_id':solo['id'],'render_sha256':solo['sha256']}})
    with pytest.raises(ValueError,match='独奏不会写入'):
        reserve_export(*args,str(uuid4()),{**options,'mix':{**bind,'render_sha256':'0'*64}})
    for label,opt in [('movie',options),('editorial',{'policy':EDL,'confirm_encoding':True,'mix':bind})]:
        task=str(uuid4())
        reserve_export(*args,task,opt)
        job=run_export(*args,task)
        assert job['state']=='success',job
        assert job['media']['mix_input']['pcm_sha256']==current['pcm_sha256']
        path=export_file(*args,task)
        if label=='editorial':
            with ZipFile(path) as zip:
                assert zip.read('timeline.wav')==files[1]
        else:
            with av.open(str(path)) as container:
                assert all(f.width*f.height>=400000 for f in container.decode(video=0))
            with av.open(str(path)) as container:
                audio=np.concatenate([f.to_ndarray() for f in container.decode(audio=0)],axis=1)
                valid=min(audio.shape[1],len(ducked))
                assert np.mean(np.abs(audio[:,:valid].T-ducked[:valid]/32768)) < .008
    assert {path:file_sha(path) for path in output.iterdir()}==source_hashes and store.load(project['id'])==project


def test_partial_last_frame_fades_meet_at_full_gain_without_overlapping(tmp_path):
    tone = np.full((2201,2),10000,dtype='<i2')
    recipe = defaults({'original':len(tone)},3)
    recipe['tracks']['original'].update(place_frame=1,fade_in=1,fade_out=1,
                                        points=[{'frame':1,'gain_db10':0}])
    for block in (777,48000):
        target = tmp_path/f'partial-{block}.wav'
        render_wav({'original':tone},recipe,3,target,block=block)
        pcm = read_pcm(target.read_bytes())[:,0]
        assert np.all(pcm[:2000]==0) and np.all(pcm[4201:]==0)
        assert list(pcm[[2000,2550,3100,3650,4200]]) == [0,5000,10000,5000,0]


@pytest.mark.parametrize('fail_at', ['mix_sources','mix_renders'])
def test_mix_receipt_write_failure_does_not_poison_retry(tmp_path,monkeypatch,fail_at):
    from types import SimpleNamespace
    store = SimpleNamespace(root=tmp_path)
    owner,film,aid,rid = (str(uuid4()) for _ in range(4))
    real = mix_film.atomic_json

    def write_receipt(path,row):
        if fail_at in path.parts:
            raise PermissionError('receipt unwritable')
        real(path,row)

    def build(candidate,log):
        candidate.write_bytes(np.full((2000,2),4000,dtype='<i2').tobytes())
        return {}

    def attempt():
        track = mix_film._pcm_cache(store,'0'*64,{},build)
        source = {'sha256':'1'*64,'film_sha256':'2'*64,'tracks':{'original':track},'frames':1}
        monkeypatch.setattr(mix_film,'analysis',lambda *args:source)
        value = {'analysis_sha256':source['sha256'],'recipe':defaults({'original':2000},1),'solo':None}
        return mix_film.render(store,owner,film,aid,rid,value)

    with monkeypatch.context() as patch:
        patch.setattr(mix_film,'atomic_json',write_receipt)
        with pytest.raises(PermissionError,match='receipt unwritable'):
            attempt()
    assert not list((tmp_path/fail_at).rglob('*.*'))
    row = attempt()
    assert row['samples']==2000 and attempt()==row
    assert len(list(tmp_path.rglob('*.s16')))==len(list(tmp_path.rglob('*.wav')))==1


def test_repeated_mix_analysis_checks_same_size_pcm_change(tmp_path,monkeypatch):
    store,output,project,records,*_ = fixture(tmp_path)
    film = prepare_film(store,project,records,output)
    args = (store,project['id'],film['id'],str(uuid4()),{
        'project':project,'film_sha256':film['sha256'],'dialogue_asset':None,'music_asset':None})
    row = mix_film.prepare(*args)
    original = mix_film._verified_pcm(store,row['tracks']['original'])
    # Replaying an immutable analysis does not allocate a second set of WAVs.
    with monkeypatch.context() as patch:
        patch.setattr(mix_film.shutil, 'disk_usage', lambda _: type('Disk', (), {'free':0})())
        assert mix_film.prepare(*args) == row
        with pytest.raises(ValueError, match='空间不足'):
            mix_film.prepare(*args[:3], str(uuid4()), args[-1])

    changed = b'\x7f'*original.stat().st_size
    original.write_bytes(changed)
    with pytest.raises(ValueError,match='固定混音音源'):
        mix_film.prepare(*args)
    assert original.read_bytes()==changed


@pytest.mark.parametrize('fade_in,fade_out,count', [(1, 0, 501), (0, 1, 501), (1, 1, 4000)])
def test_fades_use_the_actual_last_sample_and_reach_peak(tmp_path, fade_in, fade_out, count):
    pcm = np.full((count, 2), 20000, dtype='<i2')
    recipe = defaults({'original': count}, 2)
    recipe['tracks']['original'].update(fade_in=fade_in, fade_out=fade_out)
    wav = tmp_path / 'full.wav'
    render_wav({'original': pcm}, recipe, 2, wav, block=73)
    signal = read_pcm(wav.read_bytes())
    assert signal[0, 0] == (0 if fade_in else 20000)
    assert signal[count - 1, 0] == (0 if fade_out else 20000)
    assert signal.max() == 20000 and not signal[count:].any()


@pytest.mark.parametrize('overflow', [32768, 32769, -32769])
def test_late_overload_does_not_clip_or_leave_partial_audio(tmp_path, overflow):
    wav = tmp_path / 'retry.wav'
    original = np.full((4000, 2), 2000, dtype='<i2')
    music = np.zeros_like(original)
    original[-1] = 16384 if overflow > 0 else -16384
    music[-1] = overflow - int(original[-1, 0])
    sources = {'original': original, 'music': music}
    recipe = defaults({k: len(v) for k, v in sources.items()}, 2)
    recipe['tracks']['music']['points'][0]['gain_db10'] = 0
    with pytest.raises(ValueError, match="没有自动压缩"):
        render_wav(sources, recipe, 2, wav, block=2000)
    assert not wav.exists()
    original[-1] = [32767, -32768]
    music[-1] = 0
    render_wav(sources, recipe, 2, wav, block=2000)
    assert np.array_equal(read_pcm(wav.read_bytes()), original)
    with pytest.raises(FileExistsError):
        render_wav(sources, recipe, 2, wav)
    assert np.array_equal(read_pcm(wav.read_bytes()), original)


@pytest.mark.parametrize('block', [0, -2, False, True, 1.5])
def test_mix_never_claims_a_full_render_from_invalid_block_size(tmp_path, block):
    wav = tmp_path / 'bad.wav'
    source = np.zeros((2000, 2), dtype='<i2')
    with pytest.raises(ValueError, match='块'):
        render_wav({'original': source}, defaults({'original': 2000}, 1), 1, wav, block=block)
    assert not wav.exists()


def test_empty_sources_do_not_produce_an_apparently_valid_silent_file(tmp_path):
    with pytest.raises(ValueError, match='音轨'):
        render_wav({}, defaults({}, 1), 1, tmp_path / 'empty.wav')


def _timed_packets(path, drift=0):
    with av.open(str(path), 'w') as container:
        if path.suffix == '.mkv':
            video = container.add_stream('ffv1', rate=24)
            video.width, video.height, video.pix_fmt = 64, 32, 'bgr0'
        audio = container.add_stream('pcm_s16le', rate=48000)
        audio.layout = 'stereo'
        if path.suffix == '.mkv':
            for index in range(5):
                picture = av.VideoFrame.from_ndarray(np.zeros((32, 64, 3), dtype=np.uint8), format='rgb24')
                picture.pts = index
                container.mux(video.encode(picture))
            container.mux(video.encode())
        for i in range(5):
            frame = av.AudioFrame.from_ndarray(np.zeros((1, 2048), dtype='<i2'), format='s16', layout='stereo')
            frame.sample_rate, frame.pts, frame.time_base = 48000, i*(1024+drift), Fraction(1, 48000)
            container.mux(audio.encode(frame))
        container.mux(audio.encode())


@pytest.mark.parametrize("operation", ["mix_pcm_clock", "dialogue_audio", "external"])
def test_pcm_millisecond_rounding_is_not_a_gap(tmp_path, operation):
    # Matroska stores 1024-sample packets at 0, 21, 43, 64, 85 ms.
    source = tmp_path / "continuous.mkv"
    _timed_packets(source)
    options = {"output_npy": tmp_path / 'audio.npy'} if operation == 'dialogue_audio' else {}
    result = run_media(operation, source, **options)
    clock = result['decoded_clock']['audio'] if operation == 'external' else result
    assert clock['samples'] == 5120
    assert clock['end_time'] == {'num': 8, 'den': 75}


@pytest.mark.parametrize("drift", [-1, 1])
def test_mix_native_sample_grid_rejects_a_single_missing_or_repeated_sample(tmp_path, drift):
    from h3_audio_t8_pkg.director_media_worker import mix_pcm_clock

    source = tmp_path / 'off.nut'
    _timed_packets(source, drift)
    with av.open(str(source)) as f:
        pts = [fr.pts*fr.time_base for fr in f.decode(audio=0)]
        assert pts[1] - pts[0] == Fraction(1024 + drift, 48000)
    with pytest.raises(ValueError, match='PTS 间隙或重叠'):
        mix_pcm_clock(source)
