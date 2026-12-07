import json
from pathlib import Path

import av
import pytest
import torch

from h3_audio_t8_pkg import long_video_delivery as delivery
from h3_audio_t8_pkg import long_video_redelivery as recovery
from h3_audio_t8_pkg.core import empty_av_latent
from helpers import make_audio


@pytest.fixture
def accepted(monkeypatch, tmp_path):
    monkeypatch.setattr(delivery.folder_paths, "get_output_directory", lambda: str(tmp_path))
    chain_id = "two"
    latent, _ = empty_av_latent(896, 512, 124)
    paths = []
    for i, count in enumerate((5, 8)):
        frame_start = 0 if i == 0 else 5
        candidate, _, _ = delivery.save_long_video_candidate(
            torch.full((count, 512, 896, 3), 0.25 + 0.5 * i),
            make_audio(count / 24, sample_rate=32000, value=0.1 - 0.2 * i, channels=2),
            latent, chain_id, i, frame_start / 24, i == 0, "a" if i else "", i,
            "b" if i else "a", "test", "test", "test", i, 24, 8, 28,
        )
        accepted_video, accepted, manifest, _ = delivery.accept_long_video_candidate(candidate, True)
        assert accepted
        paths.append((Path(accepted_video), Path(candidate).parent / "candidate.mp4"))
    return chain_id, paths, Path(manifest)


def _last_frame(path):
    with av.open(str(path)) as container:
        frames = list(container.decode(video=0))
        assert (len(frames), frames[-1].width, frames[-1].height) == (13, 896, 512)
        assert [f.pts for f in frames] == list(range(13))
        return frames[-1].to_ndarray(format="rgb24").tobytes()


def test_interruption_and_deleted_final_need_no_resampling(accepted, monkeypatch):
    chain, paths, manifest = accepted
    original_manifest = manifest.read_bytes()
    assert recovery.inspect_redelivery(chain)["first_window_to_prepare"] == 0
    run = recovery._Delivery(chain, "H3_Long_Video", True, "cosine_bridge", 5.0, 18)
    assert not run.cache.exists()
    second = run.windows[1].location
    second.mkdir(parents=True)
    orphan = second / "incomplete-video.mp4.tmp"
    orphan.write_bytes(b"partial")
    build = recovery._build_window
    attempts = []

    def interrupt(run, window, *args):
        attempts.append(window.segment["index"])
        if window.segment["index"] == 1:
            raise InterruptedError("interrupted before window receipt")
        return build(run, window, *args)

    monkeypatch.setattr(recovery, "_build_window", interrupt)
    with pytest.raises(InterruptedError, match="before window receipt"):
        recovery.redeliver_long_video(chain)
    assert attempts == [0, 1]
    plan = recovery.inspect_redelivery(chain)
    assert [row["state"] for row in plan["windows"]] == ["cache_hit", "can_build_from_accepted"]
    assert plan["first_window_to_prepare"] == 1
    assert not list(run.assembled.glob("*.mp4"))
    monkeypatch.setattr(recovery, "_build_window", build)
    first, report = recovery.redeliver_long_video(chain)
    report = json.loads(report)
    assert report["first_window_to_prepare"] == 1 and not report["sampling_started"]
    assert report["verified"]["logical_audio_samples"] == round(13 * 32000 / 24)
    final_frame = _last_frame(first)
    original_sha = delivery._sha256_file(Path(first))
    assert orphan.read_bytes() == b"partial"
    assert recovery.redeliver_long_video(chain)[0] == first
    Path(first).unlink()
    for original, candidate in paths:
        original.unlink()
        candidate.unlink()

    def unexpected(*args, **kwargs):
        pytest.fail("Remux from committed windows tried to encode a window")

    monkeypatch.setattr(recovery, "_build_window", unexpected)
    assert recovery.inspect_redelivery(chain)["action"] == "remux_only"
    recovered, report = recovery.redeliver_long_video(chain)
    assert not json.loads(report)["remote_tasks_started"]
    assert _last_frame(recovered) == final_frame
    assert delivery._sha256_file(Path(recovered)) == original_sha
    assert manifest.read_bytes() == original_manifest


def test_corrupted_cache_is_not_reused_and_candidate_requires_accepted_hash(accepted):
    chain, paths, manifest = accepted
    run = recovery._Delivery(chain, "H3_Long_Video", True, "cosine_bridge", 5.0, 18)
    output, _ = recovery.redeliver_long_video(chain)
    path = Path(output)
    changed = path.read_bytes() + b"not the committed final"
    path.write_bytes(changed)
    original, candidate = paths[1]
    original.unlink()
    window = run.windows[1]
    window.committed()[1].write_bytes(b"partial audio")
    plan = recovery.inspect_redelivery(chain)
    assert plan["windows"][1]["state"] == "can_build_from_candidate"
    recovered, report = recovery.redeliver_long_video(chain)
    assert recovered != output
    assert json.loads(report)["windows"][1]["state"] == "can_build_from_candidate"
    assert path.read_bytes() == changed
    window.committed()[0].write_bytes(b"partial video")
    candidate.write_bytes(b"wrong accepted hash")
    Path(recovered).unlink()
    plan = recovery.inspect_redelivery(chain)
    assert plan["first_unavailable_window"] == 1 and plan["action"] == "restore_missing_window"
    with pytest.raises(FileNotFoundError, match="accepted window 1"):
        recovery.redeliver_long_video(chain)
    assert not recovery._Delivery(chain, "H3_Long_Video", True, "cosine_bridge", 5.0, 23).windows[0].committed()


def test_recovery_plan_empty_is_read_only(monkeypatch, tmp_path):
    monkeypatch.setattr(delivery.folder_paths, "get_output_directory", lambda: str(tmp_path))
    report = recovery.inspect_redelivery("does-not-exist")
    assert report["action"] == "accepted_chain_incomplete" and report["next_unaccepted_window"] == 0
    assert not list(tmp_path.iterdir())
