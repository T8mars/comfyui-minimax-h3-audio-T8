"""Explicit post-sampling decode restart. No sampler, prompt or model fallback."""
import hashlib
import json
from pathlib import Path
import os
import tempfile

from .native_latent_checkpoint_advanced import save_native_h3_av_checkpoint, load_native_h3_av_checkpoint


def stage_delivery(latent, folder, *, video_sha, audio_sha, recipe_sha):
    """The final checkpoint is different from an intermediate progressive LOW boundary."""
    folder = Path(folder)
    dest = folder / 'delivery.json'
    if dest.exists():
        raise FileExistsError(dest)
    _, status, rel, digest, manifest, _ = save_native_h3_av_checkpoint(
        latent, folder, 'decode', checkpoint_id="t21_delivery", confirm_save=True, verify_after_write=True)
    if status != "SAVED_VERIFIED":
        raise RuntimeError("Expected verified native AV checkpoint")
    data = json.dumps(dict(schema="t8.delivery-restart.v1", checkpoint=rel, sha256=digest,
                           manifest=manifest, video_sha=video_sha, audio_sha=audio_sha,
                           recipe_sha=recipe_sha), allow_nan=False, sort_keys=True).encode()
    return _publish(dest, data)


def _publish(dest, data):
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".restart-")
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def restore_delivery(folder, expected, *, video_sha, audio_sha):
    folder = Path(folder)
    data = (folder / 'delivery.json').read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Delivery descriptor mismatch")
    record = json.loads(data)
    if (record["schema"] != "t8.delivery-restart.v1"
            or (record["video_sha"], record["audio_sha"]) != (video_sha, audio_sha)):
        raise ValueError("Decode VAEs or delivery schema differ from this run")
    latent, status, verified, label, _, _, _, _ = load_native_h3_av_checkpoint(
        folder, record["checkpoint"], expected_manifest_json=record["manifest"],
        expected_file_sha256=record["sha256"])
    if status != 'MATCH_EXTERNAL' or not verified or label != "t21_delivery":
        raise ValueError("Invalid persisted AV checkpoint")
    return latent, {"source_recipe": record["recipe_sha"], "resume": status, "sampler_calls": 0}


def save_low_for_upscale(denoised, folder, recipe_sha):
    """Only the second (denoised) socket of the existing Turbo/Pika LOW sampler.
    Not a generic progressive resume or a completed video.
    """
    folder = Path(folder)
    dest = folder / "low-boundary.json"
    if dest.exists():
        raise FileExistsError(dest)
    _, status, rel, digest, manifest, _ = save_native_h3_av_checkpoint(
        denoised, folder, "low", checkpoint_id="t21_low_denoised", confirm_save=True, verify_after_write=True)
    if status != "SAVED_VERIFIED":
        raise RuntimeError("Missing verified LOW boundary")
    record = dict(schema="t8.low-upscale.v1", recipe_sha=recipe_sha, sha256=digest, manifest=manifest,
                  checkpoint=rel, socket=["12", 1])
    return _publish(dest, json.dumps(record, allow_nan=False, sort_keys=True).encode())


def load_low_for_upscale(folder, expected, recipe_sha):
    folder = Path(folder)
    data = (folder/"low-boundary.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("LOW boundary descriptor mismatch")
    row = json.loads(data)
    if (row.get("schema") != "t8.low-upscale.v1" or row.get("recipe_sha") != recipe_sha
            or row.get("socket") != ["12", 1]):
        raise ValueError("LOW recipe, source or upstream socket changed")
    latent, status, verified, label, *_ = load_native_h3_av_checkpoint(
        folder, row["checkpoint"], expected_manifest_json=row["manifest"],
        expected_file_sha256=row["sha256"])
    if status != "MATCH_EXTERNAL" or not verified or label != "t21_low_denoised":
        raise ValueError("Invalid LOW boundary")
    return latent
