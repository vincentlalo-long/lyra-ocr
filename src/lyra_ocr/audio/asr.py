"""Word-level Automatic Speech Recognition (ASR) engine using faster-whisper."""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import re
import sys
import threading
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

import numpy as np

from lyra_ocr.audio.forced_align import _tokenize_words
from lyra_ocr.audio.vad import compute_vocal_activity_profile
from lyra_ocr.config import ASRAlignmentThresholds, DEFAULT_ASR_ALIGNMENT_THRESHOLDS
from lyra_ocr.lang import LANGUAGE_PROFILES, get_language_profile
from lyra_ocr.lyric.models import _word_timing_fits_span

if TYPE_CHECKING:
    from lyra_ocr.lyric.models import LyricCue
    from lyra_ocr.lyric.reference import ReferenceBundle

logger = logging.getLogger(__name__)

_ASR_CACHE_VERSION = 2
_AUDIO_SAMPLE_RATE = 16000
_VAD_HOP_MS = 50
_LANGUAGE_WINDOW_SECONDS = 10
_LANGUAGE_MIN_PROBABILITY = 0.80

_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]+")
_HALLUCINATION_TRIM_RE = re.compile(
    r"^[\s\[\]()（）「」『』【】♪♫*~_\-.,!?。！？]+|[\s\[\]()（）「」『』【】♪♫*~_\-.,!?。！？]+$"
)
_WHISPER_HALLUCINATION_RE = re.compile(
    r"^(?:bgm|music|instrumental|applause|字幕|エンディング|オープニング|thanks for watching|thank you for watching)$",
    re.IGNORECASE,
)
_REGION_SUBTAG_RE = re.compile(r"^(?:[a-z]{2}|\d{3})$")
_LANG_DETECT_MODEL_LOCK = threading.Lock()
_lang_detect_model_cls: type | None = None
_lang_detect_model: Any = None


@dataclass
class ASRWord:
    word: str
    start_ms: int
    end_ms: int
    probability: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ASRWord:
        return cls(
            word=str(d.get("word", "")),
            start_ms=int(d.get("start_ms", 0)),
            end_ms=int(d.get("end_ms", 0)),
            probability=float(d.get("probability", 1.0)),
        )


@dataclass
class ASRSegment:
    text: str
    start_ms: int
    end_ms: int
    words: list[ASRWord] = field(default_factory=list)
    language: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "language": self.language,
            "words": [w.to_dict() for w in self.words],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ASRSegment:
        return cls(
            text=str(d.get("text", "")),
            start_ms=int(d.get("start_ms", 0)),
            end_ms=int(d.get("end_ms", 0)),
            language=str(d.get("language", "")),
            words=[ASRWord.from_dict(w) for w in d.get("words", [])],
        )


@dataclass
class ASRTranscript:
    segments: list[ASRSegment] = field(default_factory=list)
    language: str = ""
    model_size: str = "small"
    audio_hash: str = ""
    audio_source: str = ""
    cache_version: int = _ASR_CACHE_VERSION
    requested_language: str | None = None
    transcription_settings: dict[str, float | int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "model_size": self.model_size,
            "audio_hash": self.audio_hash,
            "audio_source": self.audio_source,
            "cache_version": self.cache_version,
            "requested_language": self.requested_language,
            "transcription_settings": self.transcription_settings,
            "segments": [s.to_dict() for s in self.segments],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ASRTranscript:
        return cls(
            language=str(d.get("language", "")),
            model_size=str(d.get("model_size", "small")),
            segments=[ASRSegment.from_dict(s) for s in d.get("segments", [])],
            audio_hash=str(d.get("audio_hash", "")),
            audio_source=str(d.get("audio_source", "")),
            cache_version=int(d.get("cache_version", 1)),
            requested_language=d.get("requested_language"),
            transcription_settings=dict(d.get("transcription_settings") or {}),
        )


def save_asr_transcript(transcript: ASRTranscript, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(transcript.to_dict(), indent=2, ensure_ascii=False) + "\n"
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent, delete=False)
    pending = Path(tmp.name)
    try:
        with tmp:
            tmp.write(payload)
        pending.replace(out)
    finally:
        pending.unlink(missing_ok=True)
    return out


def _normalize_whisper_lang(language: str | None) -> str | None:
    if not language:
        return None
    raw = language.strip()
    lang = raw.lower()
    if lang in ("", "und", "auto", "unknown"):
        return None
    profile = get_language_profile(raw)
    if profile.code != "und":
        return profile.whisper_lang
    for code, prof in LANGUAGE_PROFILES.items():
        if code.lower() == lang:
            return prof.whisper_lang
    if "-" in lang:
        base = lang.split("-", 1)[0]
        if base in ("", "und", "auto", "unknown"):
            return None
        base_prof = get_language_profile(base)
        if base_prof.code != "und" and base_prof.whisper_lang:
            return base_prof.whisper_lang
        return base
    return lang


def _asr_cache_matches_language(cached: ASRTranscript, language: str | None) -> bool:
    """Return True if a cached ASR transcript's language is compatible with the requested language."""
    whisper_lang = _normalize_whisper_lang(language)
    cached_lang = _normalize_whisper_lang(cached.language) if cached.language else None
    return whisper_lang is None or cached_lang == whisper_lang


def _normalize_asr_layer_tag(lang: str | None) -> str:
    """Lowercase a BCP-47 tag and strip region subtags while preserving script tags (e.g. ja-latn)."""
    if not lang:
        return ""
    parts = [p for p in lang.strip().replace("_", "-").lower().split("-") if p]
    if not parts:
        return ""
    base = parts[0]
    if len(parts) >= 2 and len(parts[1]) == 4 and parts[1].isalpha():
        return f"{base}-{parts[1]}"
    if len(parts) >= 2 and _REGION_SUBTAG_RE.match(parts[1]):
        return base
    return "-".join(parts)


def is_asr_compatible_layer(layer_lang: str, vocal_lang: str | None) -> bool:
    """Use ASR text only for an explicitly matching native sung-language tag."""
    norm_layer = _normalize_asr_layer_tag(layer_lang)
    norm_vocal = _normalize_asr_layer_tag(vocal_lang)
    return (
        bool(norm_layer)
        and bool(norm_vocal)
        and norm_layer == norm_vocal
        and norm_vocal != "ja-latn"
        and not norm_vocal.endswith("-latn")
        and _normalize_whisper_lang(norm_vocal) is not None
    )


_CUDA_PRELOAD_LOCK = threading.Lock()
_cuda_libs_preloaded = False


def _preload_ctranslate2_cuda_libs() -> None:
    """Preload pip-installed CUDA 12/cuDNN 9 shared libraries for CTranslate2 on Linux.

    When PyTorch installs CUDA 13 wheels alongside faster-whisper (which links
    against CUDA 12 ``libcublas.so.12``), pip's ``nvidia/*/lib`` directories are
    not on ``LD_LIBRARY_PATH`` by default. Loading them with ``RTLD_GLOBAL``
    lets CTranslate2 resolve ``libcublas.so.12`` without manual env vars.
    """
    global _cuda_libs_preloaded
    if _cuda_libs_preloaded or sys.platform != "linux":
        return
    with _CUDA_PRELOAD_LOCK:
        if _cuda_libs_preloaded:
            return
        _cuda_libs_preloaded = True
        lib_names = (
            ("cublas", "libcublasLt.so.12"),
            ("cublas", "libcublas.so.12"),
            ("cudnn", "libcudnn_ops.so.9"),
            ("cudnn", "libcudnn_cnn.so.9"),
        )
        rtld_global = getattr(os, "RTLD_GLOBAL", ctypes.RTLD_GLOBAL)
        for sp in sys.path:
            nvidia_dir = Path(sp) / "nvidia"
            if not nvidia_dir.is_dir():
                continue
            for subdir, filename in lib_names:
                candidate = nvidia_dir / subdir / "lib" / filename
                if candidate.is_file():
                    try:
                        ctypes.CDLL(str(candidate), mode=rtld_global)
                    except OSError:
                        pass
            break


def _get_lang_detect_model(whisper_cls: type) -> Any:
    """Return a cached WhisperModel('tiny') instance keyed by class (thread-safe)."""
    global _lang_detect_model_cls, _lang_detect_model
    with _LANG_DETECT_MODEL_LOCK:
        if _lang_detect_model is None or _lang_detect_model_cls is not whisper_cls:
            _lang_detect_model = whisper_cls("tiny", device="cpu", compute_type="int8")
            _lang_detect_model_cls = whisper_cls
        return _lang_detect_model


def _detect_peak_vocal_language(
    audio_16k: np.ndarray,
    vocal_profile: np.ndarray | None,
) -> str | None:
    audio = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    hop_samples = _AUDIO_SAMPLE_RATE * _VAD_HOP_MS // 1000
    if audio.size < hop_samples:
        return None
    if vocal_profile is None:
        vocal_profile = compute_vocal_activity_profile(audio, hop_ms=_VAD_HOP_MS)
    profile = np.asarray(vocal_profile, dtype=float).reshape(-1)[:audio.size // hop_samples]
    window_frames = min(profile.size, _LANGUAGE_WINDOW_SECONDS * 1000 // _VAD_HOP_MS)
    if not window_frames:
        return None
    cumulative = np.concatenate(([0.0], np.cumsum(np.where(np.isfinite(profile), profile, 0.0))))
    window_scores = cumulative[window_frames:] - cumulative[:-window_frames]
    start_frame = int(np.argmax(window_scores))
    if window_scores[start_frame] <= 0:
        return None
    window = audio[start_frame * hop_samples:(start_frame + window_frames) * hop_samples]
    if not np.all(np.isfinite(window)) or not np.any(window):
        return None

    try:
        from faster_whisper import WhisperModel

        model = _get_lang_detect_model(WhisperModel)
        if hasattr(model, "detect_language"):
            language, probability, _ = model.detect_language(audio=window)
        else:
            _, info = model.transcribe(window, language=None, vad_filter=False)
            language, probability = info.language, info.language_probability
    except Exception as exc:
        logger.debug("Whisper language detection unavailable: %s", exc)
        return None
    if probability >= _LANGUAGE_MIN_PROBABILITY:
        return _normalize_whisper_lang(language)
    return None


def resolve_vocal_language(
    cues: Sequence[LyricCue] | Sequence[str],
    *,
    explicit_lang: str = "auto",
    audio_16k: np.ndarray | None = None,
    vocal_profile: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
    detected_audio_lang: str | None = None,
) -> str | None:
    """Resolve a Whisper language from cue votes, peak vocal audio, and language metadata.

    The vocal profile uses 50 ms frames aligned to the supplied 16 kHz audio.
    Romaji and undetermined scripts do not cast native-language votes.
    """
    if explicit_lang.strip().lower() != "auto":
        return _normalize_whisper_lang(explicit_lang)

    counts: Counter[str] = Counter()
    for cue in cues:
        lang = cue if isinstance(cue, str) else cue.lang
        whisper_lang = _normalize_whisper_lang(lang)
        if whisper_lang is not None and lang.strip().lower() != "ja-latn":
            counts[whisper_lang] += 1

    if len(counts) == 1:
        return next(iter(counts))

    dominant_lang = None
    if counts:
        leader, votes = counts.most_common(1)[0]
        if votes * 3 >= sum(counts.values()) * 2:
            dominant_lang = leader

    metadata_lang = None
    for key in ("vocal_lang", "vocal_language", "language", "lang"):
        value = (metadata or {}).get(key)
        if isinstance(value, str) and (metadata_lang := _normalize_whisper_lang(value)) is not None:
            break

    if detected_audio_lang is not None:
        audio_lang = _normalize_whisper_lang(detected_audio_lang)
    elif audio_16k is not None:
        audio_lang = _detect_peak_vocal_language(audio_16k, vocal_profile)
    else:
        audio_lang = None
    if audio_lang is not None:
        if metadata_lang is not None:
            return audio_lang if metadata_lang == audio_lang else None
        if dominant_lang is not None:
            return audio_lang if dominant_lang == audio_lang else None
        return audio_lang if not counts or audio_lang in counts else None
    return dominant_lang or (metadata_lang if metadata_lang in counts else None)


def infer_vocal_language_from_cues(
    cues: list[LyricCue],
    *,
    thresholds: ASRAlignmentThresholds | None = None,
) -> str | None:
    """Keep the legacy build's cue-only Whisper routing until it adopts the resolver."""
    if not cues:
        return None
    if any(get_language_profile((c.lang or "").strip()).whisper_lang == "ja" for c in cues):
        return "ja"

    cfg = thresholds or DEFAULT_ASR_ALIGNMENT_THRESHOLDS
    counts = Counter(
        c.lang.strip()
        for c in cues
        if (c.lang or "").strip() and c.lang.strip() != "und"
    )
    if not counts:
        return None

    for lang, cnt in counts.most_common():
        if lang != "en" and cnt >= cfg.non_en_min_cues:
            return lang

    return counts.most_common(1)[0][0]


def load_asr_transcript(
    path: str | Path,
    *,
    expected_language: str | None = None,
) -> ASRTranscript | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        loaded = ASRTranscript.from_dict(data)
    except Exception as exc:
        logger.warning("Failed to load ASR transcript cache %s: %s", p, exc)
        return None
    if expected_language is not None and not _asr_cache_matches_language(loaded, expected_language):
        logger.info(
            "Ignoring stale ASR cache %s (cached language=%r != requested=%r)",
            p,
            loaded.language,
            _normalize_whisper_lang(expected_language),
        )
        return None
    return loaded


def _run_whisper_transcribe(
    model: Any,
    audio_input: str | np.ndarray,
    whisper_lang: str | None,
    *,
    vad_filter: bool,
    condition_on_previous_text: bool = True,
    thresholds: ASRAlignmentThresholds | None = None,
) -> tuple[list[ASRSegment], str, float]:
    """Run one faster-whisper pass and filter out non-speech / hallucination segments."""
    cfg = thresholds or DEFAULT_ASR_ALIGNMENT_THRESHOLDS
    kwargs: dict[str, Any] = {
        "language": whisper_lang,
        "word_timestamps": True,
        "vad_filter": vad_filter,
    }
    if not condition_on_previous_text:
        kwargs["condition_on_previous_text"] = False

    segments_iter, info = model.transcribe(audio_input, **kwargs)
    detected_lang = getattr(info, "language", "") or whisper_lang or ""
    info_duration = float(getattr(info, "duration", 0.0) or 0.0)

    segments: list[ASRSegment] = []
    for seg in segments_iter:
        seg_text = str(getattr(seg, "text", "") or "").strip()
        if not seg_text:
            continue
        no_speech_prob = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        if no_speech_prob > cfg.whisper_no_speech_prob_max:
            continue
        seg_clean = _HALLUCINATION_TRIM_RE.sub("", seg_text)
        if not seg_clean or _WHISPER_HALLUCINATION_RE.match(seg_clean):
            continue

        words: list[ASRWord] = []
        for w in getattr(seg, "words", None) or ():
            w_text = str(getattr(w, "word", "") or "").strip()
            if not w_text:
                continue
            w_start = int(round(float(getattr(w, "start", 0.0)) * 1000))
            w_end = int(round(float(getattr(w, "end", 0.0)) * 1000))
            w_prob = float(getattr(w, "probability", 1.0))
            words.append(
                ASRWord(word=w_text, start_ms=w_start, end_ms=max(w_start, w_end), probability=w_prob)
            )

        seg_start = int(round(float(getattr(seg, "start", 0.0)) * 1000))
        seg_end = int(round(float(getattr(seg, "end", 0.0)) * 1000))
        segments.append(
            ASRSegment(
                text=seg_text,
                start_ms=seg_start,
                end_ms=max(seg_start, seg_end),
                words=words,
                language=detected_lang,
            )
        )

    return segments, detected_lang, info_duration


def _compute_asr_audio_hash(audio_input: str | np.ndarray) -> str:
    if isinstance(audio_input, np.ndarray):
        digest = hashlib.sha256(b"pcm-f32\x00")
        digest.update(audio_input)
    else:
        with Path(audio_input).open("rb") as source:
            digest = hashlib.file_digest(source, lambda: hashlib.sha256(b"file\x00"))
    return digest.hexdigest()


def _asr_transcription_settings(cfg: ASRAlignmentThresholds) -> dict[str, float | int]:
    return {
        "whisper_no_speech_prob_max": cfg.whisper_no_speech_prob_max,
        "whisper_fallback_min_segments": cfg.whisper_fallback_min_segments,
        "whisper_fallback_min_words": cfg.whisper_fallback_min_words,
        "whisper_fallback_min_duration_sec": cfg.whisper_fallback_min_duration_sec,
    }


def _is_asr_cache_reusable(
    cached: ASRTranscript | None,
    *,
    audio_hash: str,
    audio_source_label: str,
    model_size: str,
    transcription_settings: dict[str, float | int],
    audio_dur_sec: float | None,
    cfg: ASRAlignmentThresholds,
) -> bool:
    if cached is None:
        return False
    if not (
        cached.cache_version == _ASR_CACHE_VERSION
        and cached.audio_hash == audio_hash
        and cached.audio_source == audio_source_label
        and cached.model_size == model_size
        and cached.transcription_settings == transcription_settings
    ):
        return False
    return (
        audio_dur_sec is None
        or audio_dur_sec < cfg.whisper_cache_long_audio_min_sec
        or len(cached.segments) > cfg.whisper_cache_min_segments_long_audio
    )


def load_cached_asr_language(
    audio_source: str | Path | np.ndarray,
    cache_dir: str | Path,
    *,
    model_size: str = "small",
    audio_source_label: str = "",
    thresholds: ASRAlignmentThresholds | None = None,
) -> str | None:
    """Return the normalized language from a valid cached asr_transcript.json, or None."""
    cache_file = Path(cache_dir) / "asr_transcript.json"
    if not cache_file.is_file():
        return None
    cfg = thresholds or DEFAULT_ASR_ALIGNMENT_THRESHOLDS
    audio_dur_sec: float | None = None
    if isinstance(audio_source, np.ndarray):
        audio_input: str | np.ndarray = np.ascontiguousarray(audio_source, dtype=np.float32).reshape(-1)
        if audio_input.size == 0:
            return None
        audio_dur_sec = float(audio_input.size) / _AUDIO_SAMPLE_RATE
    else:
        p = Path(audio_source)
        if not p.is_file():
            return None
        audio_input = str(p)
    audio_hash = _compute_asr_audio_hash(audio_input)
    cached = load_asr_transcript(cache_file)
    if not _is_asr_cache_reusable(
        cached,
        audio_hash=audio_hash,
        audio_source_label=audio_source_label,
        model_size=model_size,
        transcription_settings=_asr_transcription_settings(cfg),
        audio_dur_sec=audio_dur_sec,
        cfg=cfg,
    ):
        return None
    assert cached is not None
    if not cached.language or not _asr_cache_matches_language(cached, cached.requested_language):
        return None
    return _normalize_whisper_lang(cached.language)


def transcribe_audio_words(
    audio_source: str | Path | np.ndarray,
    *,
    cache_dir: str | Path | None = None,
    language: str | None = None,
    model_size: str = "small",
    thresholds: ASRAlignmentThresholds | None = None,
    audio_source_label: str = "",
    force: bool = False,
) -> ASRTranscript | None:
    """Transcribe audio into word-level timestamps using faster-whisper, with disk caching."""
    cfg = thresholds or DEFAULT_ASR_ALIGNMENT_THRESHOLDS
    whisper_lang = _normalize_whisper_lang(language)
    transcription_settings = _asr_transcription_settings(cfg)

    audio_dur_sec: float | None = None
    if isinstance(audio_source, np.ndarray):
        audio_input: str | np.ndarray = np.ascontiguousarray(audio_source, dtype=np.float32).reshape(-1)
        if audio_input.size == 0:
            return None
        audio_dur_sec = float(audio_input.size) / _AUDIO_SAMPLE_RATE
    else:
        p = Path(audio_source)
        if not p.is_file():
            logger.warning("ASR audio source does not exist: %s", p)
            return None
        audio_input = str(p)
        if p.suffix.lower() == ".wav":
            try:
                import wave

                with wave.open(audio_input, "rb") as wf:
                    rate = wf.getframerate()
                    if rate > 0:
                        audio_dur_sec = float(wf.getnframes()) / float(rate)
            except Exception:
                audio_dur_sec = None

    cache_file = Path(cache_dir) / "asr_transcript.json" if cache_dir else None
    audio_hash = ""
    if cache_file is not None:
        audio_hash = _compute_asr_audio_hash(audio_input)

        cached = None if force else load_asr_transcript(cache_file)
        if (
            cached is not None
            and cached.cache_version == _ASR_CACHE_VERSION
            and cached.audio_hash == audio_hash
            and cached.audio_source == audio_source_label
            and cached.model_size == model_size
            and cached.requested_language == whisper_lang
            and cached.transcription_settings == transcription_settings
            and _asr_cache_matches_language(cached, whisper_lang)
        ):
            if _is_asr_cache_reusable(
                cached,
                audio_hash=audio_hash,
                audio_source_label=audio_source_label,
                model_size=model_size,
                transcription_settings=transcription_settings,
                audio_dur_sec=audio_dur_sec,
                cfg=cfg,
            ):
                return cached
            logger.info(
                "Invalidating starved ASR cache %s (%d segments on %.1fs audio)",
                cache_file,
                len(cached.segments),
                audio_dur_sec,
            )

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        logger.info("faster-whisper not installed; skipping word-level ASR")
        return None

    def _transcribe_with_music_fallback(model: Any) -> tuple[list[ASRSegment], str]:
        segments, detected_lang, info_dur = _run_whisper_transcribe(
            model,
            audio_input,
            whisper_lang,
            vad_filter=True,
            thresholds=cfg,
        )
        eff_dur = audio_dur_sec if audio_dur_sec is not None else info_dur
        total_words = sum(len(s.words) for s in segments)
        if eff_dur >= cfg.whisper_fallback_min_duration_sec and (
            len(segments) < cfg.whisper_fallback_min_segments
            or total_words < cfg.whisper_fallback_min_words
        ):
            logger.info(
                "Whisper vad_filter=True returned %d segments / %d words on %.1fs audio; retrying without VAD",
                len(segments),
                total_words,
                eff_dur,
            )
            retry_segs, retry_lang, _ = _run_whisper_transcribe(
                model,
                audio_input,
                whisper_lang,
                vad_filter=False,
                condition_on_previous_text=False,
                thresholds=cfg,
            )
            retry_words = sum(len(s.words) for s in retry_segs)
            if len(retry_segs) > len(segments) or retry_words > total_words:
                return retry_segs, (retry_lang or detected_lang)
        return segments, detected_lang

    _preload_ctranslate2_cuda_libs()
    try:
        model = WhisperModel(model_size, device="auto", compute_type="default")
        segments, detected_lang = _transcribe_with_music_fallback(model)
    except Exception as exc:
        logger.warning("faster-whisper failed (%s); trying CPU int8 fallback", exc)
        try:
            model = WhisperModel(model_size, device="cpu", compute_type="int8")
            segments, detected_lang = _transcribe_with_music_fallback(model)
        except Exception as exc_cpu:
            logger.warning("ASR transcription unavailable: %s", exc_cpu)
            return None

    transcript = ASRTranscript(
        segments=segments,
        language=detected_lang,
        model_size=model_size,
        audio_hash=audio_hash,
        audio_source=audio_source_label,
        requested_language=whisper_lang,
        transcription_settings=transcription_settings,
    )
    if cache_file is not None:
        save_asr_transcript(transcript, cache_file)
    return transcript


def asr_to_reference_bundle(
    transcript: ASRTranscript | None,
    target_lang: str = "",
) -> ReferenceBundle | None:
    """Expose ASR reference text only to an explicitly compatible target layer."""
    if not transcript or not is_asr_compatible_layer(target_lang, transcript.language):
        return None

    from lyra_ocr.lyric.reference import ReferenceBundle, ReferenceLine

    ref_lines = [
        ReferenceLine(
            text=seg.text.strip(),
            start_ms=seg.start_ms,
            end_ms=seg.end_ms,
            source="asr_whisper",
            language=transcript.language,
        )
        for seg in transcript.segments
        if seg.text.strip()
    ]
    if not ref_lines:
        return None
    return ReferenceBundle(
        lines=ref_lines,
        source="asr_whisper",
        provider="faster_whisper",
        language=transcript.language,
    )


def _clean_match_str(text: str) -> str:
    norm = unicodedata.normalize("NFC", (text or "").lower())
    return re.sub(r"[^\w]+|_", " ", norm).strip()


def align_multiline_cues_with_asr(
    cues_group: list[LyricCue],
    transcript: ASRTranscript | None,
) -> bool:
    """Partition ASR word spans monotonically across simultaneous multi-line cues."""
    if not cues_group or not transcript or not transcript.segments:
        return False

    if not all(is_asr_compatible_layer(cue.lang, transcript.language) for cue in cues_group):
        return False

    t_start = min(c.start_ms for c in cues_group)
    t_end = max(c.end_ms for c in cues_group)
    win_start = t_start - 500
    win_end = t_end + 500

    words_in_win: list[ASRWord] = []

    for seg in transcript.segments:
        if seg.end_ms < win_start or seg.start_ms > win_end:
            continue
        words_in_win.extend(
            word for word in seg.words
            if word.end_ms >= win_start and word.start_ms <= win_end and word.word.strip()
        )

    words_in_win.sort(key=lambda w: (w.start_ms, w.end_ms))
    k = len(cues_group)
    n = len(words_in_win)
    if n < k:
        return False

    cue_norms = [_clean_match_str(c.text) for c in cues_group]
    if any(not cn for cn in cue_norms):
        return False

    def span_score(cue_idx: int, s: int, e: int) -> float:
        span_txt = _clean_match_str(" ".join(w.word for w in words_in_win[s:e]))
        target = cue_norms[cue_idx]
        if not span_txt or not target:
            return 0.0
        la, lb = len(target), len(span_txt)
        if (2.0 * min(la, lb) / max(1, la + lb)) < 0.30:
            return 0.0
        seq_r = SequenceMatcher(None, target, span_txt).ratio()
        t_toks = set(target.split())
        s_toks = set(span_txt.split())
        tok_r = len(t_toks & s_toks) / max(1, len(t_toks | s_toks))
        return 0.65 * seq_r + 0.35 * tok_r

    # DP[i][j] = best cumulative score aligning cues 0..i-1 using prefixes ending at <= j
    neg_inf = -1e9
    dp = [[neg_inf] * (n + 1) for _ in range(k + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (n + 1) for _ in range(k + 1)]
    for j in range(n + 1):
        dp[0][j] = 0.0

    for i in range(1, k + 1):
        max_span_w = max(6, len(cue_norms[i - 1].split()) * 3 + 4)
        for e in range(i, n + 1):
            # Allow skipping gaps before this line: carry best from earlier s <= prev_e
            s_min = max(i - 1, e - max_span_w)
            best_val = neg_inf
            best_pair: tuple[int, int] | None = None
            for s in range(s_min, e):
                prev_best = dp[i - 1][s]
                if prev_best <= neg_inf / 2:
                    continue
                sc = span_score(i - 1, s, e)
                val = prev_best + sc
                if val > best_val:
                    best_val = val
                    best_pair = (s, e)
            # Also allow advancing e without changing previous choice? No, we propagate max prefix below
            dp[i][e] = best_val
            back[i][e] = best_pair

        # Propagate running prefix max only when we don't overwrite exact spans:
        # Actually compute prefix_max array so dp[i-1][s] already includes skipping noise words!
        # Let's keep track cleanly:
        for e in range(1, n + 1):
            if dp[i][e - 1] > dp[i][e]:
                dp[i][e] = dp[i][e - 1]
                back[i][e] = back[i][e - 1]

    if dp[k][n] <= neg_inf / 2:
        return False

    avg_score = dp[k][n] / k
    if avg_score < 0.50:
        return False

    # Traceback exact assigned spans (s, e)
    spans: list[tuple[int, int]] = []
    curr_e = n
    for i in range(k, 0, -1):
        pair = back[i][curr_e]
        if pair is None:
            return False
        s, e = pair
        spans.append((s, e))
        curr_e = s
    spans.reverse()

    timings: list[tuple[int, int]] = []
    for cue_idx, (s, e) in enumerate(spans):
        span_words = words_in_win[s:e]
        if not span_words or span_score(cue_idx, s, e) < 0.50:
            return False
        start_ms = span_words[0].start_ms
        end_ms = max(word.end_ms for word in span_words)
        if start_ms < 0 or any(word.start_ms >= word.end_ms for word in span_words):
            return False
        if timings and start_ms < timings[-1][1]:
            return False
        if not all(_word_timing_fits_span(word, start_ms, end_ms) for word in cues_group[cue_idx].words):
            return False
        timings.append((start_ms, end_ms))

    for cue, (start_ms, end_ms) in zip(cues_group, timings):
        cue.timing = {**cue.timing, "asr_ms": start_ms}
        cue.timing_source = "asr"
        cue.start_ms = start_ms
        cue.end_ms = end_ms
        if "asr_aligned" not in cue.qa_flags:
            cue.qa_flags = list(cue.qa_flags) + ["asr_aligned"]

    return True


def asr_vocal_gate_score(
    cue: LyricCue,
    transcript: ASRTranscript | None,
) -> float:
    """Return [0.0, 1.0] vocal confidence score from ASR word overlaps around cue window."""
    if not transcript or not transcript.segments:
        return 0.0

    win_start = cue.start_ms - 600
    win_end = cue.end_ms + 600
    cue_dur = max(1, cue.end_ms - cue.start_ms)

    direct_overlap_ms = 0
    window_overlap = False
    probs: list[float] = []

    for seg in transcript.segments:
        if seg.end_ms < win_start or seg.start_ms > win_end:
            continue
        if seg.words:
            for w in seg.words:
                if w.end_ms >= win_start and w.start_ms <= win_end:
                    window_overlap = True
                    probs.append(w.probability)
                    ov = min(cue.end_ms, w.end_ms) - max(cue.start_ms, w.start_ms)
                    if ov > 0:
                        direct_overlap_ms += ov
        else:
            window_overlap = True
            probs.append(0.85)
            ov = min(cue.end_ms, seg.end_ms) - max(cue.start_ms, seg.start_ms)
            if ov > 0:
                direct_overlap_ms += ov

    if not window_overlap:
        return 0.0

    mean_prob = sum(probs) / len(probs) if probs else 0.85
    if direct_overlap_ms > 0:
        ratio = min(1.0, float(direct_overlap_ms) / float(cue_dur))
        return round(min(1.0, max(0.5 * mean_prob, ratio * mean_prob)), 4)

    return round(min(0.5, 0.5 * mean_prob), 4)


def asr_has_new_prefix_onset(
    cue_text: str,
    second_start_ms: int,
    transcript: ASRTranscript | None,
    *,
    cue_lang: str = "",
    first_start_ms: int | None = None,
    window_before_ms: int = 450,
    window_after_ms: int = 1100,
) -> bool:
    """Check for a new prefix onset when the caller supplies a matching cue language."""
    if not cue_text or not cue_text.strip() or transcript is None or not transcript.segments:
        return False

    if not is_asr_compatible_layer(cue_lang, transcript.language):
        return False

    win_start = second_start_ms - window_before_ms
    if first_start_ms is not None:
        win_start = max(win_start, first_start_ms + 300)
    win_end = second_start_ms + window_after_ms

    if win_start > win_end:
        return False

    words_in_win: list[ASRWord] = []
    for seg in transcript.segments:
        if seg.end_ms < win_start or seg.start_ms > win_end:
            continue
        if seg.words:
            words_in_win.extend(
                word for word in seg.words
                if win_start <= word.start_ms <= win_end and word.start_ms < word.end_ms and word.word.strip()
            )
        elif win_start <= seg.start_ms <= win_end and seg.start_ms < seg.end_ms:
            words_in_win.extend(ASRWord(word, seg.start_ms, seg.end_ms) for word in seg.text.split())

    if not words_in_win:
        return False

    words_in_win.sort(key=lambda w: (w.start_ms, w.end_ms))

    cue_clean = _clean_match_str(cue_text)
    if not cue_clean:
        return False

    is_cjk = bool(_CJK_RE.search(cue_clean))

    # Candidate ASR prefixes from consecutive 1-2 words starting at each index in onset window
    asr_candidates: list[str] = []
    for k in range(len(words_in_win)):
        wk_clean = _clean_match_str(words_in_win[k].word)
        if wk_clean:
            asr_candidates.append(wk_clean)
        if k + 1 < len(words_in_win):
            wk1_clean = _clean_match_str(words_in_win[k + 1].word)
            if wk_clean and wk1_clean:
                asr_candidates.append(f"{wk_clean} {wk1_clean}")
                if is_cjk or _CJK_RE.search(wk_clean) or _CJK_RE.search(wk1_clean):
                    asr_candidates.append(f"{wk_clean}{wk1_clean}")
        if is_cjk and k + 2 < len(words_in_win):
            wk1_clean = _clean_match_str(words_in_win[k + 1].word)
            wk2_clean = _clean_match_str(words_in_win[k + 2].word)
            if wk_clean and wk1_clean and wk2_clean:
                asr_candidates.append(f"{wk_clean}{wk1_clean}{wk2_clean}")

    if is_cjk:
        joined_cjk = "".join(_clean_match_str(w.word) for w in words_in_win if _CJK_RE.search(w.word))
        if len(joined_cjk) >= 3:
            for sz in (3, 4):
                for i in range(len(joined_cjk) - sz + 1):
                    asr_candidates.append(joined_cjk[i : i + sz])

    if not asr_candidates:
        return False

    def _append_word_continuations(
        words: list[str],
        *,
        min_single_len: int = 3,
        include_joined: bool = False,
    ) -> None:
        if len(words) < 2:
            return
        tail = words[len(words) // 2 :]
        cue_continuations.append(" ".join(tail))
        for j in range(len(tail) - 1):
            cue_continuations.append(f"{tail[j]} {tail[j + 1]}")
            if include_joined:
                cue_continuations.append(f"{tail[j]}{tail[j + 1]}")
        for tw in tail:
            if len(tw) >= min_single_len or len(tail) == 1:
                cue_continuations.append(tw)

    cue_prefixes: list[str] = []
    cue_continuations: list[str] = []
    if is_cjk:
        cjk_chars = re.sub(r"\s+", "", cue_clean)
        if len(cjk_chars) >= 4:
            cue_prefixes.append(cjk_chars[:4])
        if len(cjk_chars) >= 3:
            cue_prefixes.append(cjk_chars[:3])
        if len(cjk_chars) <= 4:
            cue_prefixes.append(cjk_chars)
        if len(cjk_chars) >= 4:
            # Everything past the opening prefix (including the middle clause of a
            # long CJK line) is a continuation, never a fresh line onset.
            cont_start = 4 if len(cjk_chars) >= 8 else len(cjk_chars) // 2
            tail_chars = cjk_chars[cont_start:]
            cue_continuations.append(tail_chars)
            for sz in (3, 4):
                if len(tail_chars) >= sz:
                    for pos in range(len(tail_chars) - sz + 1):
                        cue_continuations.append(tail_chars[pos : pos + sz])
        c_words = cue_clean.split()
        if c_words and not _CJK_RE.search(c_words[0]):
            cue_prefixes.append(c_words[0])
            if len(c_words) >= 2 and not _CJK_RE.search(c_words[1]):
                cue_prefixes.append(f"{c_words[0]} {c_words[1]}")
            if len(c_words) >= 2:
                _append_word_continuations(c_words, min_single_len=2, include_joined=True)
    else:
        cue_words = cue_clean.split()
        if cue_words:
            cue_prefixes.append(cue_words[0])
            if len(cue_words) >= 2:
                cue_prefixes.append(f"{cue_words[0]} {cue_words[1]}")
                _append_word_continuations(cue_words)

    from lyra_ocr.lyric.reference import line_similarity

    def _best_target_sim(targets: list[str]) -> float:
        best = 0.0
        for asr_cand in asr_candidates:
            for target in targets:
                sim = line_similarity(asr_cand, target)
                if sim < 0.65:
                    sim = max(sim, SequenceMatcher(None, asr_cand, target).ratio())
                if sim > best:
                    best = sim
        return best

    best_prefix_sim = _best_target_sim(cue_prefixes)
    best_cont_sim = _best_target_sim(cue_continuations) if cue_continuations else 0.0
    if best_cont_sim > best_prefix_sim + 0.08:
        return False

    return best_prefix_sim >= 0.65


def _norm_word_token(tok: str) -> str:
    """Normalize a word token for sequence matching while preserving Unicode letters."""
    norm = unicodedata.normalize("NFC", (tok or "").lower())
    return re.sub(r"[\W_]+", "", norm)


def _split_asr_word_tokens(w: ASRWord) -> list[tuple[str, int, int]]:
    """Expand an ASRWord into token-level (text, start_ms, end_ms) tuples."""
    raw = (w.word or "").strip()
    if not raw or w.start_ms >= w.end_ms:
        return []
    if _CJK_RE.search(raw):
        sub_tokens = _tokenize_words(raw)
    else:
        sub_tokens = raw.split()

    if not sub_tokens:
        return []
    ws = int(w.start_ms)
    we = max(ws, int(w.end_ms))
    if len(sub_tokens) == 1:
        return [(sub_tokens[0], ws, we)]

    total_chars = sum(max(1, len(t)) for t in sub_tokens)
    dur = we - ws
    out: list[tuple[str, int, int]] = []
    acc = 0
    for idx, sub in enumerate(sub_tokens):
        w_len = max(1, len(sub))
        t0 = ws + int(round(dur * acc / total_chars))
        acc += w_len
        t1 = we if idx == len(sub_tokens) - 1 else ws + int(round(dur * acc / total_chars))
        out.append((sub, t0, max(t0, t1)))
    return out


def _clear_asr_word_alignment(cue: LyricCue) -> None:
    cue.words = []
    cue.qa_flags = [flag for flag in cue.qa_flags if flag != "asr_word_aligned"]


def align_cues_words_with_asr(
    cues: list[LyricCue],
    transcript: ASRTranscript | None,
    *,
    thresholds: ASRAlignmentThresholds | None = None,
) -> int:
    """Populate cue.words with real ASR word timings (interpolating unmatched words)."""
    if not cues or transcript is None or not transcript.segments:
        return 0

    cfg = thresholds or DEFAULT_ASR_ALIGNMENT_THRESHOLDS
    aligned_count = 0

    for cue in cues:
        if not is_asr_compatible_layer(cue.lang, transcript.language):
            continue
        cue_tokens = _tokenize_words(cue.text, lang=cue.lang or "und")
        if not cue_tokens:
            continue
        cue_start = int(cue.start_ms)
        cue_end = int(cue.end_ms)
        if cue_end - cue_start < len(cue_tokens):
            _clear_asr_word_alignment(cue)
            continue
        if not all(_word_timing_fits_span(word, cue_start, cue_end) for word in cue.words):
            _clear_asr_word_alignment(cue)
        if "asr_aligned" in cue.qa_flags and cue.words:
            continue

        win_start = cue_start - cfg.word_window_pad_ms
        win_end = cue_end + cfg.word_window_pad_ms

        asr_tokens: list[tuple[str, int, int]] = []
        for seg in transcript.segments:
            if seg.end_ms < win_start or seg.start_ms > win_end:
                continue
            for w in seg.words or ():
                if w.end_ms >= win_start and w.start_ms <= win_end and w.word.strip():
                    asr_tokens.extend(_split_asr_word_tokens(w))

        if not asr_tokens:
            continue

        asr_tokens.sort(key=lambda item: (item[1], item[2]))
        cue_norms = [_norm_word_token(t) for t in cue_tokens]
        asr_norms = [_norm_word_token(item[0]) for item in asr_tokens]

        matcher = SequenceMatcher(None, cue_norms, asr_norms, autojunk=False)
        matched_spans: list[tuple[int, int] | None] = [None] * len(cue_tokens)

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for offset in range(i2 - i1):
                    ci = i1 + offset
                    aj = j1 + offset
                    matched_spans[ci] = (asr_tokens[aj][1], asr_tokens[aj][2])
            elif tag == "replace":
                j_cursor = j1
                for ci in range(i1, i2):
                    if not cue_norms[ci]:
                        continue
                    for aj in range(j_cursor, j2):
                        if not asr_norms[aj]:
                            continue
                        if SequenceMatcher(None, cue_norms[ci], asr_norms[aj]).ratio() >= cfg.fuzzy_token_similarity_min:
                            matched_spans[ci] = (asr_tokens[aj][1], asr_tokens[aj][2])
                            j_cursor = aj + 1
                            break

        n_matched = sum(1 for span in matched_spans if span is not None)
        match_ratio = n_matched / len(cue_tokens)
        cue_str = " ".join(t for t in cue_norms if t)
        asr_str = " ".join(t for t in asr_norms if t)
        str_sim = SequenceMatcher(None, cue_str, asr_str).ratio() if (cue_str and asr_str) else 0.0
        total_sim = max(matcher.ratio(), str_sim)

        if not n_matched or (match_ratio < cfg.word_match_ratio_min and total_sim < cfg.total_similarity_min):
            continue

        # Words heard wholly outside the cue can match its text but cannot anchor its timing.
        clamped_spans: list[tuple[int, int] | None] = []
        for span in matched_spans:
            if span is None:
                clamped_spans.append(None)
            else:
                cs = max(cue_start, span[0])
                ce = min(cue_end, span[1])
                clamped_spans.append((cs, ce) if cs < ce else None)
        if all(span is None for span in clamped_spans):
            _clear_asr_word_alignment(cue)
            continue

        # Normalize matched spans monotonically before interpolating gaps.
        # Reserve >= 1 ms per token so touching Whisper words never collapse an
        # intervening unmatched token to zero duration.
        n_toks = len(cue_tokens)
        prev_matched_idx: int | None = None
        for i, span in enumerate(clamped_spans):
            if span is None:
                continue
            lo_i = cue_start + i
            hi_i = cue_end - (n_toks - 1 - i)
            cs = max(lo_i, min(span[0], hi_i - 1))
            ce = max(cs + 1, min(span[1], hi_i))
            if prev_matched_idx is not None:
                ps, pe = clamped_spans[prev_matched_idx]  # type: ignore[misc]
                gap_tokens = i - prev_matched_idx - 1
                min_cs = pe + gap_tokens
                if cs < min_cs:
                    deficit = min_cs - cs
                    spare_p = max(0, pe - ps - 1)
                    spare_i = max(0, ce - cs - 1)
                    total_spare = spare_p + spare_i
                    if total_spare > 0:
                        shrink_p = min(spare_p, (deficit * spare_p) // total_spare)
                        rem = deficit - shrink_p
                        shrink_i = min(spare_i, rem)
                        rem -= shrink_i
                        if rem > 0 and spare_p > shrink_p:
                            extra_p = min(spare_p - shrink_p, rem)
                            shrink_p += extra_p
                            rem -= extra_p
                        pe -= shrink_p
                        clamped_spans[prev_matched_idx] = (ps, pe)
                        cs += shrink_i
                    else:
                        rem = deficit
                    if rem > 0:
                        cs = min(hi_i - 1, cs + rem)
                        ce = max(cs + 1, min(hi_i, ce + rem))
            clamped_spans[i] = (cs, ce)
            prev_matched_idx = i

        # Linearly interpolate contiguous runs of unmatched tokens between neighbors
        idx = 0
        while idx < n_toks:
            if clamped_spans[idx] is not None:
                idx += 1
                continue
            run_start = idx
            while idx < n_toks and clamped_spans[idx] is None:
                idx += 1
            run_end = idx - 1

            left_ms = clamped_spans[run_start - 1][1] if run_start > 0 and clamped_spans[run_start - 1] is not None else cue_start
            right_ms = cue_end
            for next_i in range(run_end + 1, n_toks):
                next_span = clamped_spans[next_i]
                if next_span is not None:
                    right_ms = next_span[0]
                    break
            cnt = run_end - run_start + 1
            if right_ms - left_ms < cnt:
                right_ms = left_ms + cnt

            span_ms = right_ms - left_ms
            for k in range(cnt):
                t0 = left_ms + (span_ms * k) // cnt
                t1 = right_ms if k == cnt - 1 else left_ms + (span_ms * (k + 1)) // cnt
                clamped_spans[run_start + k] = (t0, max(t0 + 1, t1))

        # Two-pass monotonic feasibility projection within [cue_start, cue_end].
        # Since cue_end - cue_start >= n_toks (checked above), this guarantees
        # cue_start <= s_0 < e_0 <= s_1 < e_1 ... <= cue_end with zero drops.
        final_spans: list[tuple[int, int]] = []
        prev_end = cue_start
        for span in clamped_spans:
            assert span is not None
            cs = max(prev_end, span[0])
            ce = max(cs + 1, span[1])
            final_spans.append((cs, ce))
            prev_end = ce

        next_start = cue_end
        for i in range(n_toks - 1, -1, -1):
            cs, ce = final_spans[i]
            ce = min(next_start, ce)
            cs = min(ce - 1, cs)
            final_spans[i] = (cs, ce)
            next_start = cs

        clamped_spans = list(final_spans)

        if any(span is None or span[0] >= span[1] for span in clamped_spans):
            _clear_asr_word_alignment(cue)
            continue

        cue.words = [
            {
                "word": tok,
                "start_ms": int(span[0]),
                "end_ms": int(span[1]),
            }
            for tok, span in zip(cue_tokens, clamped_spans)
            if span is not None
        ]
        # Only a matched opening phrase can anchor a line. Interpolated words
        # and repeated openings elsewhere in the window are ambiguous.
        opening = cue_norms[:2]
        if len(opening) == 2 and all(opening) and matched_spans[0] and matched_spans[1]:
            hits = [i for i in range(len(asr_norms) - 1) if asr_norms[i:i + 2] == opening]
            if len(hits) == 1 and asr_tokens[hits[0]][1] == matched_spans[0][0]:
                cue.timing = {**cue.timing, "asr_ms": matched_spans[0][0], "asr_match_ratio": match_ratio}
        if "asr_word_aligned" not in cue.qa_flags:
            cue.qa_flags = list(cue.qa_flags) + ["asr_word_aligned"]
        aligned_count += 1

    return aligned_count


