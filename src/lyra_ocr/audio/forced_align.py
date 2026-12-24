"""Windowed acoustic onset alignment and word-level timing generation."""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
from scipy import signal

from lyra_ocr.lang import get_language_profile
from lyra_ocr.lyric.models import LyricCue

logger = logging.getLogger(__name__)


def _compute_onset_envelope(
    audio: np.ndarray,
    sample_rate: int = 16000,
    hop_ms: int = 10,
) -> np.ndarray:
    """Compute 10ms frame vocal band onset envelope."""
    if len(audio) == 0:
        return np.zeros(0, dtype=np.float32)

    nyq = 0.5 * sample_rate
    low = 300.0 / nyq
    high = min(3400.0 / nyq, 0.99)
    sos = signal.butter(2, [low, high], btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, audio)

    hop_samples = int(sample_rate * (hop_ms / 1000.0))
    n_frames = int(len(filtered) / hop_samples)
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)

    energies = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s = i * hop_samples
        e = s + hop_samples
        frame = filtered[s:e]
        energies[i] = np.sqrt(np.mean(frame ** 2)) if len(frame) > 0 else 0.0

    diff = np.diff(energies, prepend=energies[0])
    onset_env = np.maximum(0.0, diff) + 0.3 * energies
    return onset_env


def _tokenize_words(text: str, *, lang: str = "und") -> list[str]:
    if lang and lang != "und":
        profile = get_language_profile(lang)
        if not profile.is_cjk_unspaced and " " in text.strip():
            return text.split()
    return re.findall(
        r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]|[^\s\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+",
        text,
    )


def _drop_cue_words(cue: LyricCue) -> None:
    cue.words = []
    cue.qa_flags = [
        flag for flag in cue.qa_flags if flag not in {"asr_aligned", "asr_word_aligned"}
    ]


def _clamp_cue_words(cue: LyricCue) -> None:
    """Clamp cue.words timestamps into [cue.start_ms, cue.end_ms] enforcing start_ms < end_ms."""
    if not cue.words:
        return
    c_start = int(cue.start_ms)
    c_end = int(cue.end_ms)
    if c_end <= c_start or (c_end - c_start) < len(cue.words):
        _drop_cue_words(cue)
        return

    clamped: list[dict[str, Any]] = []
    prev_end = c_start
    for w in cue.words:
        w_start = max(prev_end, min(c_end, max(c_start, int(w.get("start_ms", c_start)))))
        w_end = min(c_end, max(w_start, int(w.get("end_ms", w_start))))
        if w_start >= w_end:
            _drop_cue_words(cue)
            return
        updated = dict(w)
        updated["start_ms"] = w_start
        updated["end_ms"] = w_end
        clamped.append(updated)
        prev_end = w_end
    cue.words = clamped


def _resolve_layer_boundaries(lcues: list[LyricCue]) -> None:
    """Resolve monotonic, non-overlapping [start_ms, end_ms] boundaries within a single layer."""
    if not lcues:
        return

    lcues.sort(key=lambda c: (int(c.start_ms), int(c.end_ms)))

    # First split any tie groups that share the exact same start_ms.
    i = 0
    n = len(lcues)
    while i < n:
        j = i + 1
        while j < n and int(lcues[j].start_ms) == int(lcues[i].start_ms):
            j += 1
        k = j - i
        if k > 1:
            t_start = int(lcues[i].start_ms)
            group_max_end = max(int(c.end_ms) for c in lcues[i:j])
            next_start = int(lcues[j].start_ms) if j < n else None
            span_end = min(group_max_end, next_start) if next_start is not None else group_max_end
            span_end = max(t_start + k, span_end)
            span = span_end - t_start
            for idx, cue in enumerate(lcues[i:j]):
                cue.start_ms = t_start + (span * idx) // k
                cue.end_ms = t_start + (span * (idx + 1)) // k
        i = j

    # Forward sweep to guarantee start_ms < end_ms <= next.start_ms.
    for idx, cue in enumerate(lcues):
        if idx > 0 and cue.start_ms < lcues[idx - 1].end_ms:
            cue.start_ms = int(lcues[idx - 1].end_ms)
        if cue.end_ms <= cue.start_ms:
            cue.end_ms = int(cue.start_ms + 1)
        if idx + 1 < n and cue.end_ms > lcues[idx + 1].start_ms and lcues[idx + 1].start_ms > cue.start_ms:
            cue.end_ms = int(lcues[idx + 1].start_ms)


def _allocate_proportional_words(cue: LyricCue) -> None:
    """Allocate proportional word timings strictly inside [cue.start_ms, cue.end_ms] with start_ms < end_ms."""
    words = _tokenize_words(cue.text, lang=cue.lang or "und")
    duration = int(cue.end_ms) - int(cue.start_ms)
    n_words = len(words)
    if not words or duration < n_words:
        cue.words = []
        return

    weights = [max(1, len(w)) for w in words]
    total_weight = sum(weights)
    extra = duration - n_words
    durations = [1] * n_words
    if extra > 0:
        raw_extra = [extra * w / total_weight for w in weights]
        floors = [int(x) for x in raw_extra]
        for idx in range(n_words):
            durations[idx] += floors[idx]
        rem = extra - sum(floors)
        if rem > 0:
            order = sorted(
                range(n_words),
                key=lambda idx: (raw_extra[idx] - floors[idx], weights[idx]),
                reverse=True,
            )
            for idx in order[:rem]:
                durations[idx] += 1

    word_entries: list[dict[str, Any]] = []
    curr_ms = int(cue.start_ms)
    for w, w_dur in zip(words, durations):
        w_end = curr_ms + w_dur
        word_entries.append({
            "word": w,
            "start_ms": curr_ms,
            "end_ms": w_end,
        })
        curr_ms = w_end
    cue.words = word_entries


def align_cues_with_audio(
    cues: list[LyricCue],
    audio_16k: np.ndarray,
    *,
    sample_rate: int = 16000,
    window_pad_ms: int = 1000,
    max_drift_ms: int = 1200,
    is_isolated_vocals: bool = False,
    generate_fallback_words: bool = False,
) -> list[LyricCue]:
    """Refine cue start/end timestamps via acoustic onset detection and validate/generate word timings."""
    if not cues or audio_16k is None or len(audio_16k) == 0:
        return cues

    audio_len_ms = int(len(audio_16k) / sample_rate * 1000)
    pad_ms = min(max(0, int(window_pad_ms)), max(0, int(max_drift_ms)))

    # 1. Acoustic onset refinement (isolated vocals only, never shifting non-OCR or ASR-aligned cues)
    for cue in cues:
        has_asr_timing = "asr_aligned" in cue.qa_flags or "asr_word_aligned" in cue.qa_flags
        if is_isolated_vocals and cue.timing_source == "ocr" and not has_asr_timing and pad_ms > 0:
            search_start_ms = max(0, cue.start_ms - pad_ms)
            search_end_ms = min(audio_len_ms, cue.start_ms + pad_ms)

            start_samp = int(search_start_ms * sample_rate / 1000)
            end_samp = int(search_end_ms * sample_rate / 1000)
            search_audio = audio_16k[start_samp:end_samp]

            onset_refined_ms = cue.start_ms

            if len(search_audio) > sample_rate * 0.1:
                hop_ms = 10
                env = _compute_onset_envelope(search_audio, sample_rate=sample_rate, hop_ms=hop_ms)
                if len(env) > 0:
                    max_energy = np.max(env)
                    if max_energy > 0.01:
                        threshold = 0.25 * max_energy
                        candidate_frames = np.where(env >= threshold)[0]
                        if len(candidate_frames) > 0:
                            first_frame = int(candidate_frames[0])
                            # Ignore energy already active at the very start of the search
                            # window: that is usually the tail of the previous vocal line,
                            # not a fresh onset for this cue.
                            if first_frame > 0:
                                candidate_onset_ms = int(search_start_ms + first_frame * hop_ms)
                                drift = abs(candidate_onset_ms - cue.start_ms)
                                if drift <= max_drift_ms:
                                    onset_refined_ms = candidate_onset_ms

            if abs(onset_refined_ms - cue.start_ms) <= max_drift_ms:
                cue.start_ms = int(onset_refined_ms)

        if cue.end_ms <= cue.start_ms:
            cue.end_ms = int(cue.start_ms + 2500)

    # 2. Resolve monotonic non-overlapping cue boundaries per layer BEFORE word timing
    by_layer: dict[Any, list[LyricCue]] = {}
    for c in cues:
        by_layer.setdefault(c.layer_id, []).append(c)

    for lcues in by_layer.values():
        _resolve_layer_boundaries(lcues)

    # 3. Clamp/validate existing words or optionally allocate proportional fallback words
    for cue in cues:
        has_asr_timing = "asr_aligned" in cue.qa_flags or "asr_word_aligned" in cue.qa_flags
        if cue.words and has_asr_timing:
            _clamp_cue_words(cue)
        elif generate_fallback_words:
            _allocate_proportional_words(cue)
        elif cue.words:
            _clamp_cue_words(cue)

    return cues
