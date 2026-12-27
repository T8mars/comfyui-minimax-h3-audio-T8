from __future__ import annotations

import gc
import atexit
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import threading
from typing import Mapping
import unicodedata

import numpy as np
import torch
import torchaudio

import folder_paths

from .core import validate_audio


ASR_LANGUAGE_CODES = {
    "auto": None,
    "Arabic": "ar",
    "Chinese": "zh",
    "English": "en",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Japanese": "ja",
    "Korean": "ko",
    "Portuguese": "pt",
    "Russian": "ru",
    "Spanish": "es",
}

_ASR_MODEL = None
_ASR_MODEL_PATH: str | None = None
_ASR_LOCK = threading.Lock()
_ASR_CANCEL_CHECK = ContextVar('t8_asr_cancel_check', default=None)
_SPEAKER_MODEL = None
_SPEAKER_EXTRACTOR = None
_SPEAKER_MODEL_PATH: str | None = None
_SPEAKER_LOCK = threading.Lock()
_CHARACTER_ERROR_RANGES = (
    (0x3400, 0x4DBF),   # CJK Extension A
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0xF900, 0xFAFF),   # CJK Compatibility Ideographs
    (0x20000, 0x2FA1F), # CJK Extensions B-F and compatibility supplement
    (0x3040, 0x30FF),   # Hiragana and Katakana
    (0x31F0, 0x31FF),   # Katakana phonetic extensions
    (0x1100, 0x11FF),   # Hangul Jamo
    (0x3130, 0x318F),   # Hangul compatibility Jamo
    (0xAC00, 0xD7AF),   # Hangul syllables
)


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


def _uses_character_error_units(character: str) -> bool:
    codepoint = ord(character)
    return any(start <= codepoint <= end for start, end in _CHARACTER_ERROR_RANGES)


def normalized_asr_units(text: str) -> list[str]:
    """Return Unicode-aware WER/CER units without silently dropping scripts.

    CJK ideographs, Japanese kana and Korean jamo/syllables remain per-character
    units. Other scripts use NFKC/casefolded Unicode word units, preserving
    combining marks and internal apostrophes. This keeps Arabic, Cyrillic and
    accented Latin text evaluable instead of treating it as an empty transcript.
    """

    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    normalized = normalized.replace("’", "'").replace("ʼ", "'")
    units: list[str] = []
    word: list[str] = []

    def flush_word() -> None:
        if word:
            units.append("".join(word))
            word.clear()

    for index, character in enumerate(normalized):
        if _uses_character_error_units(character):
            flush_word()
            units.append(character)
            continue
        category = unicodedata.category(character)
        if character.isalnum() or (category.startswith("M") and word):
            word.append(character)
            continue
        next_character = normalized[index + 1] if index + 1 < len(normalized) else ""
        if character == "'" and word and next_character.isalnum():
            word.append(character)
            continue
        flush_word()
    flush_word()
    return units


def _word_unit_stream(words: list[dict]) -> tuple[list[str], list[int]]:
    heard_units: list[str] = []
    owners: list[int] = []
    for word_index, word in enumerate(words):
        units = normalized_asr_units(word.get("word", ""))
        heard_units.extend(units)
        owners.extend([word_index] * len(units))
    return heard_units, owners


def _levenshtein(expected: list[str], heard: list[str], *, substring=False) -> int:
    # Free prefix/suffix only for the duplicate veto, never for scoring/cutting.
    row = [0] * (len(heard) + 1) if substring else list(range(len(heard) + 1))
    for expected_index, expected_unit in enumerate(expected, 1):
        next_row = [expected_index]
        for heard_index, heard_unit in enumerate(heard, 1):
            next_row.append(
                min(
                    next_row[-1] + 1,
                    row[heard_index] + 1,
                    row[heard_index - 1] + (expected_unit != heard_unit),
                )
            )
        row = next_row
    return min(row) if substring else row[-1]


def transcript_metrics(expected: str, heard: str) -> dict:
    expected_units = normalized_asr_units(expected)
    heard_units = normalized_asr_units(heard)
    if not expected_units:
        raise ValueError("expected transcript contains no evaluable Unicode letters or numbers")
    word_unit_distance = _levenshtein(expected_units, heard_units)
    expected_nfkc = unicodedata.normalize("NFKC", str(expected or "")).casefold()
    heard_nfkc = unicodedata.normalize("NFKC", str(heard or "")).casefold()
    expected_characters = [character for character in expected_nfkc if character.isalnum()]
    heard_characters = [character for character in heard_nfkc if character.isalnum()]
    character_distance = _levenshtein(expected_characters, heard_characters)
    contains_cjk = any(_uses_character_error_units(character) for character in expected_nfkc)
    primary_name = "CER" if contains_cjk else "WER"
    if contains_cjk:
        primary_distance = character_distance
        primary_expected_count = len(expected_characters)
        primary_heard_count = len(heard_characters)
        primary_unit_mode = "unicode_alphanumeric_characters"
    else:
        primary_distance = word_unit_distance
        primary_expected_count = len(expected_units)
        primary_heard_count = len(heard_units)
        primary_unit_mode = "unicode_words"
    primary_error_rate = primary_distance / max(1, primary_expected_count)
    return {
        "expected_units": len(expected_units),
        "heard_units": len(heard_units),
        "word_unit_edit_distance": word_unit_distance,
        "word_unit_error_rate": word_unit_distance / max(1, len(expected_units)),
        "edit_distance": primary_distance,
        "word_or_character_error_rate": primary_error_rate,
        "primary_metric": primary_name,
        "primary_unit_mode": primary_unit_mode,
        "primary_expected_units": primary_expected_count,
        "primary_heard_units": primary_heard_count,
        "normalization": "Unicode NFKC + casefold; CJK/kana/hangul characters, other-script words",
        "primary_error_rate": primary_error_rate,
        "character_error_rate": character_distance / max(1, len(expected_characters)),
        "character_edit_distance": character_distance,
        "expected_characters": len(expected_characters),
        "heard_characters": len(heard_characters),
        "normalized_similarity": max(
            0.0,
            1.0 - primary_distance / max(1, primary_expected_count, primary_heard_count),
        ),
    }


def _target_alignment(words, expected, *, duration=None, untimed=(), vad_seconds=None):
    """Only whole, uniquely timed ASR words can define an audio cut."""
    target = normalized_asr_units(expected)
    if not target:
        raise ValueError("expected_text cannot be empty")
    if any(normalized_asr_units(word.get("word", "")) for word in untimed):
        return [], "untimed_words"
    units, owners = _word_unit_stream(words)
    times = {}
    previous = (0.0, 0.0)
    for index in dict.fromkeys(owners):
        word = words[index]
        try:
            start, end = float(word["start"]), float(word["end"])
        except (TypeError, ValueError, KeyError, OverflowError):
            return [], "invalid_timestamps"
        if (not math.isfinite(start) or not math.isfinite(end)
                or start < previous[0] or end < previous[1] or end < start
                or (duration is not None and end > duration)):
            return [], "invalid_timestamps"
        times[index] = previous = (start, end)

    spans = []
    partial = False
    for i in range(len(units) - len(target) + 1):
        j = i + len(target)
        if units[i] != target[0] or units[i:j] != target:
            continue
        first, last = owners[i], owners[j - 1]
        if (i and owners[i - 1] == first) or (j < len(units) and owners[j] == last):
            partial = True
            continue
        start, end = times[first][0], times[last][1]
        left = times[owners[i - 1]][1] if i else 0.0
        right = times[owners[j]][0] if j < len(units) else duration
        if end <= start or left > start or (right is not None and right < end):
            return [], "overlapping_or_empty_target"
        spans.append({
            "start_seconds": start, "end_seconds": end,
            "start_unit_index": i, "end_unit_index": j,
            "start_word_index": first, "end_word_index": last + 1,
            "previous_word_end": left, "next_word_start": right,
        })
    if partial:
        return [], "partial_word_match"
    if not spans:
        return [], "target_not_found"
    if len(spans) != 1:
        return spans, "ambiguous_multiple_exact_targets"
    # Whisper can collapse repeated lines into one transcript. The VAD duration
    # includes padding (typically 400 ms each side), so veto only a substantial
    # unexplained excess over the entire timed transcript, not the target alone.
    if vad_seconds is not None:
        extent = times[owners[-1]][1] - times[owners[0]][0]
        if not math.isfinite(vad_seconds) or vad_seconds < 0 or vad_seconds > extent + 1.0:
            return [], "incomplete_vad_coverage"
    # A second reading with a small recognition error is ambiguous too.
    # Never turn an approximate match into a valid crop.
    errors = min(2, len(target) // 4)
    if errors:
        left = units[:spans[0]["start_unit_index"]]
        right = units[spans[0]["end_unit_index"]:]
        for context in (left, right):
            if (len(context) >= len(target) - errors
                    and _levenshtein(target, context, substring=True) <= errors):
                return [], "ambiguous_near_repeat"
    return spans, "unique_exact_target"


def exact_target_word_spans(words: list[dict], expected: str) -> list[dict]:
    return _target_alignment(words, expected)[0]


def exact_target_word_bounds(words: list[dict], expected: str) -> tuple[float, float] | None:
    spans = exact_target_word_spans(words, expected)
    if len(spans) != 1:
        return None
    return spans[0]["start_seconds"], spans[0]["end_seconds"]


def _candidate_asr_roots() -> list[Path]:
    roots = [
        Path(folder_paths.models_dir) / "TTS",
        Path(folder_paths.models_dir) / "asr",
    ]
    configured = os.environ.get("H3_T8_ASR_MODEL_DIR", "").strip()
    if configured:
        roots.insert(0, Path(configured).expanduser())
    return roots


def resolve_asr_model_directory(value: str) -> Path:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError(
            "ASR verification requires a faster-whisper CTranslate2 model directory; "
            "provide an absolute path or a directory name under ComfyUI/models/TTS"
        )
    candidate = Path(raw).expanduser()
    candidates = [candidate] if candidate.is_absolute() else [
        root / candidate for root in _candidate_asr_roots()
    ]
    for path in candidates:
        resolved = path.resolve()
        if (resolved / "config.json").is_file() and (resolved / "model.bin").is_file():
            return resolved
    raise ValueError(
        f"faster-whisper model directory {raw!r} is missing config.json or model.bin"
    )


def resolve_speaker_model_directory(value: str) -> Path:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError(
            "speaker verification requires a local WavLM X-Vector model directory"
        )
    candidate = Path(raw).expanduser()
    candidates = [candidate] if candidate.is_absolute() else [
        root / candidate for root in _candidate_asr_roots()
    ]
    for path in candidates:
        resolved = path.resolve()
        if (
            (resolved / "config.json").is_file()
            and (resolved / "preprocessor_config.json").is_file()
            and (resolved / "pytorch_model.bin").is_file()
        ):
            return resolved
    raise ValueError(
        f"speaker model directory {raw!r} is missing the local WavLM X-Vector files"
    )


def _audio_to_asr_array(audio: Mapping) -> np.ndarray:
    waveform, sample_rate = validate_audio(audio, "speech_audio")
    mono = torch.nan_to_num(
        waveform.detach().to(device="cpu", dtype=torch.float32)
    ).mean(dim=1)
    if sample_rate != 16000:
        mono = torchaudio.functional.resample(mono, sample_rate, 16000)
    return mono[0].contiguous().numpy()


def _load_asr_model(model_path: Path, cpu_threads: int):
    global _ASR_MODEL, _ASR_MODEL_PATH
    canonical = str(model_path)
    if (_ASR_MODEL is not None and _ASR_MODEL_PATH == canonical
            and getattr(_ASR_MODEL, 'alive', False)
            and getattr(_ASR_MODEL, 'cpu_threads', None) == int(cpu_threads)):
        return _ASR_MODEL, True
    _release_asr_model()
    from .asr_process import ASRProcess
    _ASR_MODEL = ASRProcess(canonical, int(cpu_threads), _check_asr_cancel)
    _ASR_MODEL_PATH = canonical
    return _ASR_MODEL, False


def _release_asr_model() -> bool:
    global _ASR_MODEL, _ASR_MODEL_PATH
    released = _ASR_MODEL is not None
    if callable(getattr(_ASR_MODEL, 'close', None)):
        _ASR_MODEL.close()
    _ASR_MODEL = None
    _ASR_MODEL_PATH = None
    gc.collect()
    return released


def _check_asr_cancel():
    check = _ASR_CANCEL_CHECK.get()
    if check is not None:
        check()
    else:
        from comfy.model_management import throw_exception_if_processing_interrupted
        throw_exception_if_processing_interrupted()


@contextmanager
def _asr_guard():
    while True:
        _check_asr_cancel()
        if _ASR_LOCK.acquire(timeout=.05):
            break
    try:
        _check_asr_cancel()
        yield
    finally:
        _ASR_LOCK.release()


def transcribe_audio(audio, model_directory, language='auto', beam_size=5, cpu_threads=8,
                     unload_after=True, cancel_check=None):
    """Actual transcription, with caller cancellation and no audio mutation."""
    validate_audio(audio, 'ASR audio')
    if language not in ASR_LANGUAGE_CODES or type(beam_size) is not int or beam_size < 1:
        raise ValueError('Invalid ASR language or beam size')
    if type(cpu_threads) is not int or cpu_threads < 1:
        raise ValueError('ASR cpu_threads must be a positive integer')
    path = resolve_asr_model_directory(model_directory)
    token = _ASR_CANCEL_CHECK.set(cancel_check)
    try:
        with _asr_guard():
            model, reused = _load_asr_model(path, cpu_threads)
            try:
                result = _transcribe(model, audio, language, beam_size)
                _check_asr_cancel()
                return {**result, 'engine': 'faster-whisper', 'device': 'cpu', 'compute_type': 'int8',
                        'vad_filter': True, 'model_reused': reused}
            finally:
                if unload_after:
                    _release_asr_model()
    finally:
        _ASR_CANCEL_CHECK.reset(token)


atexit.register(_release_asr_model)


def _load_speaker_model(model_path: Path):
    global _SPEAKER_EXTRACTOR, _SPEAKER_MODEL, _SPEAKER_MODEL_PATH
    canonical = str(model_path)
    if _SPEAKER_MODEL is not None and _SPEAKER_MODEL_PATH == canonical:
        return _SPEAKER_EXTRACTOR, _SPEAKER_MODEL, True
    try:
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
    except ImportError as exc:
        raise RuntimeError(
            "transformers with WavLMForXVector is required for optional speaker verification"
        ) from exc
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        canonical,
        local_files_only=True,
    )
    speaker_model = WavLMForXVector.from_pretrained(
        canonical,
        local_files_only=True,
    ).to(device="cpu")
    speaker_model.eval()
    _SPEAKER_EXTRACTOR = extractor
    _SPEAKER_MODEL = speaker_model
    _SPEAKER_MODEL_PATH = canonical
    return _SPEAKER_EXTRACTOR, _SPEAKER_MODEL, False


def _release_speaker_model() -> bool:
    global _SPEAKER_EXTRACTOR, _SPEAKER_MODEL, _SPEAKER_MODEL_PATH
    released = _SPEAKER_MODEL is not None
    _SPEAKER_EXTRACTOR = None
    _SPEAKER_MODEL = None
    _SPEAKER_MODEL_PATH = None
    gc.collect()
    return released


def _speaker_array(audio: Mapping) -> np.ndarray:
    waveform, sample_rate = validate_audio(audio, "speaker_audio")
    mono = torch.nan_to_num(
        waveform.detach().to(device="cpu", dtype=torch.float32)
    ).mean(dim=1)
    if sample_rate != 16000:
        mono = torchaudio.functional.resample(mono, sample_rate, 16000)
    return mono[0].contiguous().numpy()


def _speaker_cosine(extractor, model, reference_audio: Mapping, generated_audio: Mapping):
    arrays = [_speaker_array(reference_audio), _speaker_array(generated_audio)]
    inputs = extractor(
        arrays,
        sampling_rate=16000,
        padding=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        embeddings = model(**inputs).embeddings
    embeddings = torch.nn.functional.normalize(embeddings, dim=-1).cpu()
    return float(torch.nn.functional.cosine_similarity(embeddings[0], embeddings[1], dim=0))


def _transcribe(
    model,
    audio: Mapping,
    language: str,
    beam_size: int,
) -> dict:
    array = _audio_to_asr_array(audio)
    language_code = ASR_LANGUAGE_CODES.get(language)
    if language not in ASR_LANGUAGE_CODES:
        raise ValueError(f"unsupported ASR language: {language}")
    segments, info = model.transcribe(
        array,
        language=language_code,
        beam_size=int(beam_size),
        word_timestamps=True,
        condition_on_previous_text=False,
        # Preserve the original timeline, but exclude leading/trailing
        # non-speech from Whisper's word timestamps. Without VAD the first
        # requested word can be stamped at 0.0 even when H3 decoded an
        # alignment pad. Exact-target trimming below still fails closed.
        vad_filter=True,
    )
    realized = []
    for segment in segments:
        _check_asr_cancel()
        realized.append(segment)
    words = []
    untimed_words = []
    for segment in realized:
        if not segment.words and segment.text.strip():
            untimed_words.append({'word': segment.text.strip(), 'start': None, 'end': None,
                                  'kind': 'segment_without_word_timestamps'})
        for word in segment.words or []:
            if word.start is None or word.end is None:
                untimed_words.append({'word': str(word.word).strip(),
                                      'start': word.start, 'end': word.end})
                continue
            words.append(
                {
                    "start": float(word.start),
                    "end": float(word.end),
                    "word": str(word.word).strip(),
                    "probability": getattr(word, 'probability', None),
                }
            )
    return {
        "text": " ".join(segment.text.strip() for segment in realized).strip(),
        "language": str(info.language),
        "language_probability": float(info.language_probability),
        "duration_seconds": float(info.duration),
        "duration_after_vad": getattr(info, "duration_after_vad", None),
        "words": words,
        "untimed_words": untimed_words,
    }


def analyze_dialogue_boundary(
    audio: Mapping,
    expected_text: str,
    asr_model_directory: str,
    language: str = "auto",
    beam_size: int = 5,
    cpu_threads: int = 8,
    unload_after_analyze: bool = True,
    tail_activity_threshold_dbfs: float = -45.0,
):
    waveform, sample_rate = validate_audio(audio, "dialogue_mix")
    expected_text = str(expected_text or "").strip()
    if not expected_text:
        raise ValueError("expected_text cannot be empty")
    if language not in ASR_LANGUAGE_CODES:
        raise ValueError(f"unsupported ASR language: {language}")
    if not 1 <= int(beam_size) <= 20:
        raise ValueError("beam_size must be between 1 and 20")
    if not 1 <= int(cpu_threads) <= 64:
        raise ValueError("cpu_threads must be between 1 and 64")
    if not -120.0 <= float(tail_activity_threshold_dbfs) <= 0.0:
        raise ValueError("tail_activity_threshold_dbfs must be between -120 and 0")

    model_path = resolve_asr_model_directory(asr_model_directory)
    with _asr_guard():
        model, reused = _load_asr_model(model_path, int(cpu_threads))
        released = False
        try:
            result = _transcribe(model, audio, language, int(beam_size))
        finally:
            if unload_after_analyze:
                released = _release_asr_model()

    words = result["words"]
    heard_units, _owners = _word_unit_stream(words)
    spans, alignment = _target_alignment(
        words, expected_text, duration=waveform.shape[-1] / sample_rate,
        untimed=result.get("untimed_words", ()), vad_seconds=result.get("duration_after_vad"),
    )
    unique_target_found = len(spans) == 1
    start_seconds = 0.0
    end_seconds = 0.0
    before_units: list[str] = []
    after_units: list[str] = []
    tail_signal = {
        "measured": False,
        "warning": "No unique exact ASR target boundary was available.",
    }
    if unique_target_found:
        span = spans[0]
        start_seconds = span["start_seconds"]
        end_seconds = span["end_seconds"]
        before_units = heard_units[: span["start_unit_index"]]
        after_units = heard_units[span["end_unit_index"] :]
        end_sample = min(waveform.shape[-1], round(end_seconds * sample_rate))
        tail = waveform.detach().to(device="cpu", dtype=torch.float32)[..., end_sample:]
        if tail.numel():
            rms = float(tail.square().mean().sqrt())
            threshold = 10.0 ** (float(tail_activity_threshold_dbfs) / 20.0)
            active_ratio = float((tail.abs().mean(dim=1) >= threshold).float().mean())
            tail_signal = {
                "measured": True,
                "start_sample": end_sample,
                "sample_count": int(tail.shape[-1]),
                "duration_seconds": tail.shape[-1] / sample_rate,
                "rms_dbfs": 20.0 * math.log10(max(rms, 1e-12)),
                "activity_threshold_dbfs": float(tail_activity_threshold_dbfs),
                "samples_above_threshold_ratio": active_ratio,
                "is_not_a_speech_classifier": True,
            }
        else:
            tail_signal = {
                "measured": True,
                "start_sample": end_sample,
                "sample_count": 0,
                "duration_seconds": 0.0,
                "rms_dbfs": -240.0,
                "activity_threshold_dbfs": float(tail_activity_threshold_dbfs),
                "samples_above_threshold_ratio": 0.0,
                "is_not_a_speech_classifier": True,
            }

    clean_exact = unique_target_found and not before_units and not after_units
    if len(spans) == 0:
        status = alignment
    elif len(spans) > 1:
        status = "ambiguous_multiple_exact_targets"
    elif clean_exact:
        status = "clean_exact_target"
    else:
        status = "unique_target_with_lexical_extras"
    metrics = transcript_metrics(expected_text, result["text"])
    report = {
        "schema": "minimax_h3_t8_dialogue_boundary_v1",
        "status": status,
        "unique_exact_target_found": unique_target_found,
        "clean_exact_target": clean_exact,
        "exact_target_span_count": len(spans),
        "expected_text": expected_text,
        "transcript": result["text"],
        "transcript_metrics": metrics,
        "target_bounds": (
            {
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
                "start_sample": round(start_seconds * sample_rate),
                "end_sample": round(end_seconds * sample_rate),
            }
            if unique_target_found
            else None
        ),
        "lexical_extras": {
            "before_units": before_units,
            "after_units": after_units,
            "before_count": len(before_units),
            "after_count": len(after_units),
        },
        "tail_signal_activity": tail_signal,
        "asr": {
            "engine": "faster-whisper",
            "device": "cpu",
            "compute_type": "int8",
            "vad_filter": True,
            "model_directory": str(model_path),
            "model_reused": reused,
            "detected_language": result["language"],
            "language_probability": result["language_probability"],
            "unload": {
                "requested": bool(unload_after_analyze),
                "released": bool(released),
                "scope": "optional_cpu_asr_only",
            },
        },
        "claims": {
            "audio_was_modified": False,
            "boundary_is_exact_model_ground_truth": False,
            "tail_energy_proves_speech": False,
        },
        "limitations": [
            "The boundary is accepted only when ASR finds exactly one contiguous exact target-unit sequence.",
            "ASR can miss mumbling or hallucinated non-lexical vocalization.",
            "Tail energy reports signal activity, not whether that signal is speech, music, ambience, or effects.",
        ],
    }
    return (
        result["text"],
        bool(unique_target_found),
        bool(clean_exact),
        float(start_seconds),
        float(end_seconds),
        int(len(before_units)),
        int(len(after_units)),
        _json(report),
    )


def _trim_audio_to_bounds(
    audio: Mapping,
    bounds: tuple[float, float],
    pre_padding_seconds: float,
    post_padding_seconds: float,
) -> tuple[dict, dict]:
    waveform, sample_rate = validate_audio(audio, "speech_audio")
    start = max(0, round((bounds[0] - pre_padding_seconds) * sample_rate))
    end = min(
        waveform.shape[-1],
        round((bounds[1] + post_padding_seconds) * sample_rate),
    )
    if end <= start:
        return dict(audio), {"applied": False, "reason": "empty_sample_range"}
    if start == 0 and end == waveform.shape[-1]:
        return dict(audio), {"applied": False, "reason": "already_full_range"}
    trimmed = waveform[..., start:end].detach().to(device="cpu", dtype=torch.float32).clone()
    fade = min(round(0.012 * sample_rate), trimmed.shape[-1] // 2)
    if fade:
        phase = torch.linspace(0.0, math.pi / 2.0, fade, dtype=trimmed.dtype)
        curve = phase.sin().square().to(trimmed.device)
        trimmed[..., :fade] *= curve
        trimmed[..., -fade:] *= curve.flip(0)
    return {
        "waveform": trimmed.contiguous(),
        "sample_rate": int(sample_rate),
    }, {
        "applied": True,
        "reason": "unique_exact_target",
        "start_sample": start,
        "end_sample": end,
        "start_seconds": start / sample_rate,
        "end_seconds": end / sample_rate,
        "pre_padding_seconds": float(pre_padding_seconds),
        "post_padding_seconds": float(post_padding_seconds),
    }


def _apply_peak_limit(audio: Mapping, peak_limit_dbfs: float) -> tuple[dict, dict]:
    waveform, sample_rate = validate_audio(audio, "speech_audio")
    if not -24.0 <= float(peak_limit_dbfs) <= 0.0:
        raise ValueError("peak_limit_dbfs must be between -24 and 0")
    peak_before = float(waveform.detach().abs().amax())
    limit = 10.0 ** (float(peak_limit_dbfs) / 20.0)
    gain = min(1.0, limit / max(peak_before, 1e-12))
    output = {
        "waveform": (
            waveform.detach().to(device="cpu", dtype=torch.float32) * gain
        ).contiguous(),
        "sample_rate": int(sample_rate),
    }
    return output, {
        "limit_dbfs": float(peak_limit_dbfs),
        "peak_before": peak_before,
        "gain": gain,
        "attenuation_db": 20.0 * math.log10(max(gain, 1e-12)),
        "applied": gain < 1.0,
    }


def verify_speech_audio(
    audio: Mapping,
    expected_text: str,
    verify_mode: str = "off",
    asr_model_directory: str = "",
    language: str = "auto",
    min_similarity: float = 0.85,
    beam_size: int = 5,
    cpu_threads: int = 8,
    unload_after_verify: bool = True,
    strict: bool = False,
    pre_padding_seconds: float = 0.12,
    post_padding_seconds: float = 0.25,
    reference_audio: Mapping | None = None,
    speaker_check_mode: str = "off",
    speaker_model_directory: str = "",
    min_speaker_similarity: float = 0.86,
    unload_speaker_after_verify: bool = True,
    peak_limit_dbfs: float = -1.0,
):
    waveform, sample_rate = validate_audio(audio, "speech_audio")
    verify_mode = str(verify_mode)
    if verify_mode not in {"off", "verify_only", "trim_exact_target"}:
        raise ValueError("verify_mode must be off, verify_only, or trim_exact_target")
    speaker_check_mode = str(speaker_check_mode)
    if speaker_check_mode not in {"off", "report_cosine", "require_threshold"}:
        raise ValueError(
            "speaker_check_mode must be off, report_cosine, or require_threshold"
        )
    expected_text = str(expected_text or "").strip()
    if verify_mode != "off" and not expected_text:
        raise ValueError("expected_text cannot be empty")
    if verify_mode == "off" and speaker_check_mode == "off":
        output, peak_report = _apply_peak_limit(audio, peak_limit_dbfs)
        report = {
            "schema": "minimax_h3_t8_speech_verify_v1",
            "status": "disabled",
            "warning": "No ASR or speaker-identity verification was run.",
            "peak_limit": peak_report,
        }
        return output, "", 0.0, 0.0, False, _json(report)
    if not 0.0 <= float(min_similarity) <= 1.0:
        raise ValueError("min_similarity must be between 0 and 1")
    if not 1 <= int(beam_size) <= 20:
        raise ValueError("beam_size must be between 1 and 20")
    if not 1 <= int(cpu_threads) <= 64:
        raise ValueError("cpu_threads must be between 1 and 64")
    if not all(math.isfinite(t) and t >= 0.0 for t in (pre_padding_seconds, post_padding_seconds)):
        raise ValueError("ASR trim padding must be finite and nonnegative")

    output = dict(audio)
    transcript = ""
    text_similarity = 0.0
    text_accepted = verify_mode == "off"
    text_report = {"status": "not_run"}
    if verify_mode != "off":
        model_path = resolve_asr_model_directory(asr_model_directory)
        with _asr_guard():
            model, reused = _load_asr_model(model_path, int(cpu_threads))
            released = False
            try:
                raw_result = _transcribe(model, audio, language, int(beam_size))
                spans, reason = _target_alignment(
                    raw_result["words"], expected_text, duration=waveform.shape[-1] / sample_rate,
                    untimed=raw_result.get("untimed_words", ()),
                    vad_seconds=raw_result.get("duration_after_vad"),
                )
                trim_report = {
                    "applied": False,
                    "exact_target_span_found": len(spans) == 1,
                    "exact_target_span_count": len(spans),
                    "reason": reason,
                }
                final_result = raw_result
                if len(spans) == 1:
                    span = spans[0]
                    start, end = span["start_seconds"], span["end_seconds"]
                    # Measure the original timeline, not the padded/faded result. ASR
                    # does not distinguish music from breath, noise, or other speech.
                    lead = waveform[..., :round(start * sample_rate)]
                    rms = float(lead.detach().float().square().mean().sqrt()) if lead.numel() else 0.0
                    trim_report["lead_in"] = {
                        "sample_count": lead.shape[-1], "seconds": lead.shape[-1] / sample_rate,
                        "rms_dbfs": 20.0 * math.log10(max(rms, 1e-12)),
                        "is_not_a_speech_classifier": True,
                    }
                    trim_report["reason"] = "verify_only"
                    if verify_mode == "trim_exact_target":
                        output, details = _trim_audio_to_bounds(
                            audio, (start, end),
                            min(float(pre_padding_seconds), start - span["previous_word_end"]),
                            min(float(post_padding_seconds), span["next_word_start"] - end),
                        )
                        trim_report.update(details)
                        if trim_report["applied"]:
                            final_result = _transcribe(model, output, language, int(beam_size))
                metrics = transcript_metrics(expected_text, final_result["text"])
                transcript = final_result["text"]
                text_similarity = float(metrics["normalized_similarity"])
                text_accepted = text_similarity >= float(min_similarity)
                text_report = {
                    "status": "accepted" if text_accepted else "rejected",
                    "verify_mode": verify_mode,
                    "expected_text": expected_text,
                    "raw_transcript": raw_result["text"],
                    "transcript": transcript,
                    "metrics": metrics,
                    "minimum_similarity": float(min_similarity),
                    "trim": trim_report,
                    "asr": {
                        "engine": "faster-whisper",
                        "device": "cpu",
                        "compute_type": "int8",
                        "vad_filter": True,
                        "model_directory": str(model_path),
                        "model_reused": reused,
                        "detected_language": final_result["language"],
                        "language_probability": final_result["language_probability"],
                    },
                }
            finally:
                if unload_after_verify:
                    released = _release_asr_model()
            text_report["asr"]["unload"] = {
                "requested": bool(unload_after_verify),
                "released": bool(released),
                "scope": "optional_cpu_asr_only",
            }

    output, peak_report = _apply_peak_limit(output, peak_limit_dbfs)
    speaker_similarity = 0.0
    speaker_accepted = speaker_check_mode == "off"
    speaker_report = {"status": "not_run"}
    if speaker_check_mode != "off":
        if reference_audio is None:
            raise ValueError("speaker verification requires connected reference_audio")
        if not 0.0 <= float(min_speaker_similarity) <= 1.0:
            raise ValueError("min_speaker_similarity must be between 0 and 1")
        speaker_path = resolve_speaker_model_directory(speaker_model_directory)
        with _SPEAKER_LOCK:
            extractor, speaker_model, speaker_reused = _load_speaker_model(speaker_path)
            speaker_released = False
            try:
                speaker_similarity = _speaker_cosine(
                    extractor,
                    speaker_model,
                    reference_audio,
                    output,
                )
            finally:
                if unload_speaker_after_verify:
                    speaker_released = _release_speaker_model()
        speaker_accepted = speaker_similarity >= float(min_speaker_similarity)
        speaker_report = {
            "status": (
                "threshold_pass" if speaker_accepted else "threshold_fail"
            ),
            "mode": speaker_check_mode,
            "cosine_similarity": speaker_similarity,
            "threshold": float(min_speaker_similarity),
            "threshold_is_dataset_dependent": True,
            "model": {
                "engine": "transformers.WavLMForXVector",
                "device": "cpu",
                "model_directory": str(speaker_path),
                "model_reused": speaker_reused,
            },
            "unload": {
                "requested": bool(unload_speaker_after_verify),
                "released": bool(speaker_released),
                "scope": "optional_cpu_speaker_model_only",
            },
        }

    accepted = text_accepted and (
        speaker_accepted if speaker_check_mode == "require_threshold" else True
    )
    report = {
        "schema": "minimax_h3_t8_speech_verify_v1",
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "peak_limit": peak_report,
        "text_verification": text_report,
        "speaker_verification": speaker_report,
        "limitations": [
            "ASR verifies spoken text but not speaker identity.",
            "Speaker cosine is model- and dataset-dependent; report_cosine does not gate acceptance.",
            "A single cosine observation is not enough to claim high-fidelity voice cloning.",
        ],
    }
    if strict and not accepted:
        raise ValueError(
            "speech verification failed: "
            f"text_similarity={text_similarity:.3f}, "
            f"speaker_similarity={speaker_similarity:.3f}"
        )
    return (
        output,
        transcript,
        text_similarity,
        speaker_similarity,
        bool(accepted),
        _json(report),
    )
