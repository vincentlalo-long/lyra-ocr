"""Windowed acoustic onset alignment and word-level timing generation."""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
from scipy import signal

from lyra_ocr.config import DEFAULT_TIMING_THRESHOLDS, TimingThresholds
from lyra_ocr.lang import get_language_profile
from lyra_ocr.lyric.models import LyricCue

logger = logging.getLogger(__name__)


def _nearest_vocal_onset(
    audio: np.ndarray, sample_rate: int, anchor_ms: int, limit_ms: int,
    cfg: TimingThresholds, *, matched_phrase: bool,
) -> int | None:
    """Find a sustained attack or verify speech at a text-matched ASR anchor."""
    hop = max(1, round(sample_rate * cfg.hop_ms / 1000))
    count = len(audio) // hop
    quiet_frames = max(1, round(cfg.quiet_ms / cfg.hop_ms))
    attack_frames = max(1, round(cfg.attack_ms / cfg.hop_ms))
    if count < attack_frames or sample_rate / 2 * 0.99 <= 300:
        return None

    nyq = sample_rate / 2
    sos = signal.butter(2, [300 / nyq, min(3400 / nyq, 0.99)], btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, audio)
    frames = filtered[:count * hop].reshape(count, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    # A peak alone can be a transient or bleed from the backing track.
    active = max(cfg.noise_floor, cfg.active_ratio * np.percentile(rms, cfg.peak_percentile))
    crossings = np.flatnonzero((rms[:-1] < active) & (rms[1:] >= active)) + 1
    candidates = []
    for index in crossings:
        onset_ms = round(int(index) * hop * 1000 / sample_rate)
        if abs(onset_ms - anchor_ms) > limit_ms:
            continue
        if index < quiet_frames or index + attack_frames > count:
            continue
        before = rms[index - quiet_frames:index]
        after = rms[index:index + attack_frames]
        if np.mean(after >= active) < cfg.sustained_ratio:
            continue
        if np.median(before) > min(active * cfg.quiet_ratio, np.median(after) * cfg.contrast_ratio):
            continue
        candidates.append(onset_ms)
    if candidates:
        return min(candidates, key=lambda ms: abs(ms - anchor_ms))
    if matched_phrase:
        # Legato and rap may have no silence between consecutive words.
        index = round(anchor_ms * sample_rate / (1000 * hop))
        attack = rms[index:index + attack_frames]
        if len(attack) == attack_frames and np.mean(attack >= active) >= cfg.sustained_ratio:
            return anchor_ms
    return None


def _resolve_vocal_start(
    cue: LyricCue, audio: np.ndarray, sample_rate: int, radius: int, cfg: TimingThresholds,
) -> None:
    if cue.timing_source not in ("ocr", "visual") or "asr_aligned" in cue.qa_flags:
        return
    start = cue.start_ms
    anchor = start
    matched = "asr_word_aligned" in cue.qa_flags
    if matched:
        if not cue.words or "asr_ms" not in cue.timing or cue.timing.get("asr_match_ratio", 0) < cfg.asr_match_ratio:
            return
        anchor = int(cue.timing["asr_ms"])
        if not start <= anchor < cue.end_ms or anchor - start > radius:
            return
        if anchor != cue.words[0]["start_ms"]:
            return
    tolerance = cfg.asr_tolerance_ms if matched else cfg.visual_drift_ms
    tolerance = min(tolerance, radius - abs(anchor - start))
    # Signal context is independent of the permitted timestamp displacement.
    # Use the same frame grid across layers even when their search radii differ.
    left = max(0, anchor - tolerance - cfg.quiet_ms)
    left -= left % cfg.hop_ms
    right = anchor + tolerance + cfg.attack_ms + cfg.hop_ms
    window = audio[left * sample_rate // 1000:right * sample_rate // 1000]
    onset = _nearest_vocal_onset(window, sample_rate, anchor - left, tolerance, cfg, matched_phrase=matched)
    if onset is None:
        return
    vocal_ms = left + onset
    cue.timing = {**cue.timing, "before_audio_ms": start, "vocal_ms": vocal_ms}
    cue.start_ms = anchor if matched else vocal_ms
    cue.timing_source = "asr_vocal" if matched else "vocal"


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
    """Resolve non-overlapping boundaries within a layer sorted by start time."""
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
    thresholds: TimingThresholds = DEFAULT_TIMING_THRESHOLDS,
) -> list[LyricCue]:
    """Refine cue start/end timestamps via acoustic onset detection and validate/generate word timings."""
    if not cues or audio_16k is None or len(audio_16k) == 0:
        return cues

    audio_len_ms = int(len(audio_16k) / sample_rate * 1000)
    pad_ms = min(max(0, int(window_pad_ms)), max(0, int(max_drift_ms)))

    by_layer: dict[Any, list[LyricCue]] = {}
    for cue in cues:
        by_layer.setdefault(cue.layer_id, []).append(cue)

    for lcues in by_layer.values():
        lcues.sort(key=lambda c: (c.start_ms, c.end_ms))
        starts = [c.start_ms for c in lcues]
        for index, cue in enumerate(lcues):
            start = starts[index]
            if is_isolated_vocals and pad_ms and 0 <= start < audio_len_ms:
                # Adjacent lines must not claim the same attack.
                radius = min(pad_ms, cue.end_ms - start - 1)
                if index:
                    radius = min(radius, (start - starts[index - 1]) // 2)
                if index + 1 < len(starts):
                    radius = min(radius, (starts[index + 1] - start - 1) // 2)
                if radius > 0:
                    _resolve_vocal_start(cue, audio_16k, sample_rate, radius, thresholds)

            if cue.end_ms <= cue.start_ms:
                cue.end_ms = int(cue.start_ms + 2500)

        _resolve_layer_boundaries(lcues)

    # Allocate or clamp words only after all line boundaries are final.
    for cue in cues:
        has_asr_timing = "asr_aligned" in cue.qa_flags or "asr_word_aligned" in cue.qa_flags
        if cue.words and has_asr_timing:
            _clamp_cue_words(cue)
        elif generate_fallback_words:
            _allocate_proportional_words(cue)
        elif cue.words:
            _clamp_cue_words(cue)

    return cues
