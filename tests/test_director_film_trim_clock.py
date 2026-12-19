from copy import deepcopy
from fractions import Fraction
import uuid

import av

from h3_audio_t8_pkg import director_film_export as exporter
from h3_audio_t8_pkg.director_film import prepare_film
from test_director_film import setup
from test_h24_film_export_recovery import reserve, run


def test_one_frame_trims_under_hash_folder_keep_frame_and_audio_clocks(tmp_path):
    root = tmp_path / "剪辑#1"
    root.mkdir()
    store, output, project, records = setup(root)
    shots = project["doc"]["shots"]
    for _ in range(4):
        sid = str(uuid.uuid4())
        shots.append({**deepcopy(shots[0]), "id": sid})
        records.append({**deepcopy(records[0]), "shot_id": sid})
    for index, shot in enumerate(shots):
        shot["filmTrim"] = {"in_frame": index, "out_frame": index + 1}
    film = prepare_film(store, project, records, output)
    assert film["ready"]
    options = {"policy": exporter.POLICY, "confirm_encoding": True, "width": 64, "height": 32}
    job = reserve(store, project, film, options)
    result = run(store, project, film, job)
    assert result["state"] == "success", result
    path = exporter.export_file(store, project["id"], film["id"], job)
    with av.open(str(path)) as media:
        pts = [Fraction(f.pts) * f.time_base for f in media.decode(video=0)]
        stream = media.streams.audio[0]
        samples = Fraction(stream.duration) * stream.time_base * stream.rate
    assert pts == [Fraction(i, 24) for i in range(len(shots))]
    assert samples == len(shots) * 2000
