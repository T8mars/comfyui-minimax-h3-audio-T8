import errno
import logging
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from h3_audio_t8_pkg import (
    audio_ops,
    av_decode_safety_advanced as safety,
    h3_av_delivery as saver,
)
from h3_audio_t8_pkg.av_failure import EVENT, failure_boundary, get_failure
from test_av_decode_safety_advanced import FakeAudioVAE, FakeVideoVAE, latent, runtime
from test_h3_av_delivery import media


def test_first_failure_survives_unchanged_through_wrappers_and_broken_reporter(
    caplog, monkeypatch
):
    error = OSError(errno.ENOSPC, "no capacity", "C:/owned/raw.f32le")
    before = error.args, str(error)
    import h3_audio_t8_pkg.av_failure as failure

    monkeypatch.setattr(
        failure,
        "_notify_own_client",
        lambda _: (_ for _ in ()).throw(OSError("event down")),
    )
    caplog.set_level(logging.ERROR)
    with (
        pytest.raises(OSError) as got,
        failure_boundary("mux_av", "mux_failed", target="C:/owned/final.mp4"),
    ):
        with failure_boundary(
            "write_audio", "audio_write_failed", target="C:/owned/final.mp4"
        ):
            raise error
    assert got.value is error and (error.args, str(error)) == before
    info = get_failure(error)
    assert info["errno"] == errno.ENOSPC and info["code"] == "disk_full"
    assert info["stage"] == "write_audio" and info["file"] == "C:/owned/raw.f32le"
    assert info["target"] == "C:/owned/final.mp4" and info["original_message"] == str(
        error
    )
    assert caplog.text.count("T8 AV failure") == 1 and "event down" not in caplog.text


def test_metadata_may_be_unknown_and_cancel_is_not_an_av_error():
    def probe_path():
        raise AttributeError("foreign VAE accessor")

    with pytest.raises(RuntimeError) as observed:
        with failure_boundary("video_vae", "vae_decode_failed", file=probe_path):
            raise RuntimeError("decoder error")
    assert get_failure(observed.value)["file"] is None
    assert get_failure(observed.value)["stage"] == "video_vae"
    cancel = KeyboardInterrupt("user cancel")
    with pytest.raises(KeyboardInterrupt):
        with failure_boundary("encode_video", "encode_failed"):
            raise cancel
    assert get_failure(cancel) is None


def test_only_targeted_frontend_event_and_schema_has_no_sensitive_raw_values(
    monkeypatch,
):
    from comfy_execution.utils import CurrentNodeContext
    from server import PromptServer

    messages = []
    server = SimpleNamespace(
        client_id="owning-websocket",
        send_sync=lambda name, status, sid: messages.append((name, status, sid)),
    )
    monkeypatch.setattr(PromptServer, "instance", server, raising=False)

    def invoke():
        with pytest.raises(FileNotFoundError):
            with failure_boundary(
                "video_vae", "vae_decode_failed", file="sensitive-file"
            ):
                raise FileNotFoundError("sensitive-native-message")

    invoke()  # No current node context.
    with CurrentNodeContext("local-prompt", "46", None):
        invoke()
    name, payload, sid = messages[0]
    assert len(messages) == 1 and name == EVENT and sid == "owning-websocket"
    assert payload["stage"] == "video_vae" and payload["code"] == "file_missing"
    assert payload["node_id"] == "46" and payload["prompt_id"] == "local-prompt"
    assert not any(
        k in payload
        for k in ("file", "target", "original_message", "traceback", "stderr_tail")
    )
    server.client_id = None
    with CurrentNodeContext("without-client", "46", None):
        invoke()
    assert len(messages) == 1


@pytest.mark.parametrize(
    ("kind", "args", "code"),
    [
        (
            RuntimeError,
            ("out of memory in supplied text, not CUDA",),
            "vae_decode_failed",
        ),
        (torch.cuda.OutOfMemoryError, ("typed cuda",), "cuda_oom"),
        (
            FileNotFoundError,
            (errno.ENOENT, "not present", "model.safetensors"),
            "model_file_missing",
        ),
        (ModuleNotFoundError, ("decoder dependency",), "component_missing"),
    ],
)
@pytest.mark.parametrize("mode", ["decode_regular", "decode_tiled_exp"])
def test_decoder_propagates_original_object_once_without_retry(
    monkeypatch, kind, args, code, mode
):
    error = kind(*args)
    monkeypatch.setattr(safety, "runtime_snapshot", lambda: runtime())
    video, audio, invoked = FakeVideoVAE(), FakeAudioVAE(), []

    def decode(*args, **kwargs):
        invoked.append(kwargs)
        raise error

    video.decode = video.decode_tiled = decode
    with pytest.raises(type(error)) as failure:
        safety.decode_av_safely(latent(), video, audio, mode=mode)
    info = get_failure(failure.value)
    assert failure.value is error and info["original_message"] == str(error)
    assert info["stage"] == "video_vae" and info["code"] == code
    assert (
        info["automatic_retry"] is False
        and info["precision_changed"] is False
        and info["window_changed"] is False
    )
    assert audio.decode_calls == 0 and len(invoked) == 1
    if mode == "decode_tiled_exp":
        assert invoked[0]["tile_x"] == 32 and invoked[0]["overlap"] == 8


@pytest.mark.parametrize(
    "decode", [audio_ops.decode_av_latent, safety.decode_av_safely]
)
@pytest.mark.parametrize("kind", ["video", "audio"])
def test_vae_nonfinite_output_is_not_invalid_input_and_stops_chain(
    monkeypatch, decode, kind
):
    monkeypatch.setattr(safety, "runtime_snapshot", lambda: runtime())
    video, audio = FakeVideoVAE(), FakeAudioVAE()
    selected = video if kind == "video" else audio
    actual = selected.decode

    def fault(value):
        shape_correct = actual(value)
        shape_correct.view(-1)[0] = float("inf")
        return shape_correct

    selected.decode = fault
    kwargs = {"mode": "decode_regular"} if decode is safety.decode_av_safely else {}
    with pytest.raises(ValueError) as got:
        decode(latent(), video, audio, **kwargs)
    assert get_failure(got.value)["stage"] == kind + "_vae_output"
    assert get_failure(got.value)["code"] == "vae_nonfinite_output"
    assert audio.decode_calls == (1 if kind == "audio" else 0)


def test_preflight_retains_report_only_and_does_not_produce_a_pass_from_invalid_latent(
    monkeypatch,
):
    monkeypatch.setattr(safety, "runtime_snapshot", lambda: runtime())
    value = latent()
    v, a = value["samples"].unbind()
    a.view(-1)[0] = float("nan")
    video, audio = FakeVideoVAE(), FakeAudioVAE()
    preflight = safety.decode_av_safely(value, video, audio)
    assert (
        preflight[0].numel() == 0
        and '"decoded": false' in preflight[-1]
        and '"status": "blocked"' in preflight[-1]
    )
    with pytest.raises(ValueError, match="audio_latent_nonfinite") as got:
        safety.decode_av_safely(value, video, audio, mode="decode_regular")
    assert (
        get_failure(got.value)["stage"] == "latent_input"
        and get_failure(got.value)["code"] == "invalid_latent"
    )
    assert video.decode_calls == audio.decode_calls == 0
    with pytest.raises(ValueError, match="nested") as wrong_rank:
        safety.decode_av_safely({"samples": v}, video, audio, mode="decode_regular")
    assert get_failure(wrong_rank.value)["code"] == "invalid_latent"


def test_permissive_unknown_compatible_vae_is_never_substituted(monkeypatch):
    monkeypatch.setattr(safety, "runtime_snapshot", lambda: runtime())

    class ForeignVideoVAE:
        def decode(self, z):
            return torch.ones(5, 16, 16, 3)

    video = ForeignVideoVAE()
    audio = FakeAudioVAE()
    images, *_ = safety.decode_av_safely(
        latent(), video, audio, mode="decode_regular", enforcement="report_only"
    )
    assert images.shape == (5, 16, 16, 3) and torch.all(images == 1)
    assert audio.decode_calls == 1


@pytest.mark.parametrize(
    ("fault", "phase", "code"),
    [
        ("raw", "write_audio", "disk_full"),
        ("mux", "mux_av", "mux_failed"),
        ("validate", "verify_av", "verification_failed"),
        ("hash", "verify_av", "verification_failed"),
        ("publish", "publish_av", "permission_denied"),
    ],
)
def test_safe_save_fails_at_actual_first_stage_and_never_publishes(
    monkeypatch, tmp_path, fault, phase, code
):
    save = tmp_path / "user-final.mp4"
    original = (
        OSError(errno.ENOSPC, "disk full", str(tmp_path / "written-audio"))
        if fault == "raw"
        else PermissionError(errno.EACCES, "denied", str(save))
        if fault == "publish"
        else ValueError("original " + fault)
    )
    calls = []

    def marker(name, fn):
        def step(*args, **kwargs):
            calls.append(name)
            if name == fault:
                raise original
            return fn(*args, **kwargs)

        return step

    monkeypatch.setattr(
        saver.delivery,
        "_encode_rgb_frames_isolated",
        marker("encode", lambda path, *a, **k: path.write_bytes(b"v")),
    )
    monkeypatch.setattr(saver.delivery, "_strict_validate_mp4", lambda *a, **k: None)
    monkeypatch.setattr(
        saver.delivery,
        "_write_planar_audio_raw",
        marker("raw", lambda path, *a: path.write_bytes(b"a")),
    )
    monkeypatch.setattr(
        saver,
        "_mux_h3_world_audio",
        marker("mux", lambda v, a, path, **k: path.write_bytes(b"verified")),
    )
    monkeypatch.setattr(
        saver, "_verify_delivery", marker("validate", lambda *a, **k: {})
    )
    monkeypatch.setattr(
        saver.delivery,
        "_sha256_file",
        marker("hash", lambda path: "prepublished-content"),
    )
    monkeypatch.setattr(saver.os, "link", marker("publish", saver.os.link))
    with pytest.raises(type(original)) as got:
        saver.save_h3_av_safe(*media(), save)
    assert got.value is original and calls[-1] == fault and calls.count(fault) == 1
    info = get_failure(original)
    assert (
        info["stage"] == phase
        and info["code"] == code
        and info["target"] == str(save.resolve())
    )
    assert not save.exists() and not list(tmp_path.iterdir())


def test_missing_ffmpeg_is_real_resolver_failure_not_disk_or_oom(monkeypatch, tmp_path):
    binary = tmp_path / "missing-ffmpeg.exe"
    monkeypatch.setenv("T8_FFMPEG_PATH", str(binary))
    with pytest.raises(RuntimeError, match="T8_FFMPEG_PATH") as got:
        saver.save_h3_av_safe(*media(), tmp_path / "result.mp4")
    report = get_failure(got.value)
    assert (
        report["stage"] == "encode_video"
        and report["code"] == "ffmpeg_missing"
        and report["file"] == str(binary)
    )
    assert not list(tmp_path.iterdir())


def test_existing_mp4_is_not_overwritten_and_report_keeps_the_location(tmp_path):
    target = tmp_path / "existing.mp4"
    target.write_bytes(b"original-verified-media")
    with pytest.raises(ValueError, match="new MP4") as got:
        saver.save_h3_av_safe(*media(), target)
    info = get_failure(got.value)
    assert info["stage"] == "output_path" and info["code"] == "output_exists"
    assert (
        info["file"] == str(target.resolve())
        and target.read_bytes() == b"original-verified-media"
    )


@pytest.mark.parametrize(
    ("stderr", "code"),
    [
        ("ffmpeg: No space left on device", "disk_full"),
        ("ffmpeg: malformed packet", "mux_failed"),
    ],
)
def test_native_child_exit_and_stderr_retained_without_memory_guess(
    tmp_path, stderr, code
):
    directory = tmp_path / "child.log"
    with pytest.raises(RuntimeError, match="exit code 23 after 1 attempt") as got:
        with failure_boundary("mux_av", "mux_failed", target=tmp_path / "final.mp4"):
            saver.delivery._run_isolated_ffmpeg(
                [
                    sys.executable,
                    "-c",
                    f"import sys; sys.stderr.write({stderr!r}); sys.exit(23)",
                ],
                directory,
            )
    info = get_failure(got.value)
    assert info["code"] == code and info["process"]["returncode"] == 23
    assert info["process"]["stderr_tail"] == stderr and info["process"]["attempts"] == 1


def test_ffmpeg_cleanup_does_not_convert_primary_encoder_error(monkeypatch, tmp_path):
    class Process:
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            raise OSError("cleanup inaccessible")

    original = ValueError("first interruption check failed")

    def interrupt():
        raise original

    with monkeypatch.context() as scoped:
        scoped.setattr(saver.delivery, "_interruption_check", interrupt)
        scoped.setattr(subprocess, "Popen", lambda *a, **k: Process())
        with pytest.raises(ValueError) as got:
            with failure_boundary("mux_av", "mux_failed"):
                saver.delivery._run_isolated_ffmpeg(["unused"], tmp_path / "p.log")
    assert got.value is original
    assert (
        get_failure(got.value)["original_message"] == "first interruption check failed"
    )


def test_temporary_cleanup_error_cannot_override_vae_or_encoder_primary(
    monkeypatch, tmp_path
):
    real_mk = saver.tempfile.TemporaryDirectory

    class VisibleCleanupFault:
        def __init__(self, *args, **kwargs):
            self.actual = real_mk(*args, **kwargs)
            self.name = self.actual.name

        def cleanup(self):
            self.actual.cleanup()
            raise PermissionError(errno.EACCES, "post-cleanup diagnostic fixture")

    monkeypatch.setattr(saver.tempfile, "TemporaryDirectory", VisibleCleanupFault)
    original = RuntimeError("encoder primary")

    def fail(*a, **k):
        raise original

    monkeypatch.setattr(saver.delivery, "_encode_rgb_frames_isolated", fail)
    with pytest.raises(RuntimeError) as got:
        saver.save_h3_av_safe(*media(), tmp_path / "out.mp4")
    assert got.value is original and get_failure(original)["stage"] == "encode_video"
    assert any(
        "post-cleanup diagnostic fixture" in x
        for x in getattr(original, "__notes__", [])
    ) or sys.version_info < (3, 11)
    assert not list(tmp_path.iterdir())
