"""Top-K plain-reference candidate ranking, whole-song rollback, and untimed gap filling."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from copy import deepcopy
from typing import Any

from lyra_ocr.audio.asr import is_asr_compatible_layer
from lyra_ocr.config import DEFAULT_VOCAL_ISOLATION_THRESHOLDS
from lyra_ocr.lyric.models import CorrectionInfo, LyricCue, ReferenceConfig
from lyra_ocr.lyric.ref_models import (
    AlignmentResult,
    ReferenceBundle,
    ReferenceLine,
    _WORD_RE,
    line_similarity,
    select_best_ref_bundle,
)


def _infer_layer_lang(cues: Sequence[LyricCue], bundle: ReferenceBundle) -> str:
    counts: dict[str, int] = defaultdict(int)
    for cue in cues:
        lang = (cue.lang or "").strip()
        if lang and lang != "und":
            counts[lang] += 1
    if counts:
        return max(counts.items(), key=lambda item: item[1])[0]
    return (bundle.language or "und").strip() or "und"


def _select_cross_layer_gap_cues(
    other_layer_cues: Sequence[LyricCue] | None,
    window_start: int,
    window_end: int,
    needed: int,
) -> list[tuple[int, int]]:
    if not other_layer_cues or needed <= 0:
        return []

    by_layer: dict[int | None, list[LyricCue]] = defaultdict(list)
    for cue in other_layer_cues:
        if cue.end_ms <= window_start or cue.start_ms >= window_end:
            continue
        mid = (cue.start_ms + cue.end_ms) / 2.0
        if window_start <= mid <= window_end:
            by_layer[cue.layer_id].append(cue)

    if not by_layer:
        return []

    best_group = max(
        by_layer.values(),
        key=lambda grp: (1 if len(grp) == needed else 0, -abs(len(grp) - needed), len(grp)),
    )
    best_group.sort(key=lambda c: (c.start_ms, c.end_ms))

    if len(best_group) == needed:
        spans: list[tuple[int, int]] = []
        for cue in best_group:
            s = max(window_start, cue.start_ms)
            e = min(window_end, cue.end_ms)
            if e <= s:
                return []
            spans.append((s, e))
        return spans

    if len(best_group) > needed:
        # Pick the ``needed`` longest-duration cues (preserving chronological order)
        # rather than blindly truncating the tail of the gap.
        chosen_ids = {
            id(c)
            for c in sorted(
                best_group,
                key=lambda c: (-(c.end_ms - c.start_ms), c.start_ms),
            )[:needed]
        }
        spans = []
        for cue in best_group:
            if id(cue) not in chosen_ids:
                continue
            s = max(window_start, cue.start_ms)
            e = min(window_end, cue.end_ms)
            if e <= s:
                return []
            spans.append((s, e))
        return spans

    return []


def _select_asr_gap_timings(
    missing_refs: Sequence[ReferenceLine],
    asr_transcript: Any,
    layer_lang: str,
    vocal_lang: str | None,
    window_start: int,
    window_end: int,
) -> list[tuple[int, int]] | None:
    if asr_transcript is None or not getattr(asr_transcript, "segments", None):
        return None
    raw_vocal = (vocal_lang or "").strip()
    eff_vocal_lang = (
        getattr(asr_transcript, "language", None)
        if not raw_vocal or raw_vocal.lower() == "auto"
        else raw_vocal
    )
    if not is_asr_compatible_layer(layer_lang, eff_vocal_lang):
        return None

    gap_segs = [
        seg
        for seg in asr_transcript.segments
        if seg.end_ms > window_start
        and seg.start_ms < window_end
        and window_start <= (seg.start_ms + seg.end_ms) / 2.0 <= window_end
        and (seg.text or "").strip()
    ]
    if not gap_segs:
        return None
    gap_segs.sort(key=lambda s: (s.start_ms, s.end_ms))

    m_refs = len(missing_refs)
    n_segs = len(gap_segs)
    if n_segs < m_refs:
        return None
    min_sim = 0.35 if (m_refs == 1 and n_segs == 1) else 0.45

    # Exact monotonic DP matching missing_refs[0..m-1] strictly increasing onto gap_segs[0..n-1]
    # so a later repeated chorus cannot greedily steal an earlier reference line.
    neg_inf = -1e9
    dp = [[neg_inf] * (n_segs + 1) for _ in range(m_refs + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (n_segs + 1) for _ in range(m_refs + 1)]
    for j in range(n_segs + 1):
        dp[0][j] = 0.0

    for i in range(1, m_refs + 1):
        ref_txt = missing_refs[i - 1].text
        for j in range(i, n_segs + 1):
            # Option 1: skip gap_segs[j - 1]
            best_val = dp[i][j - 1]
            best_prev = back[i][j - 1]
            # Option 2: match missing_refs[i - 1] to gap_segs[j - 1]
            if dp[i - 1][j - 1] > neg_inf / 2:
                seg = gap_segs[j - 1]
                s = max(window_start, int(seg.start_ms))
                e = min(window_end, int(seg.end_ms))
                if e > s:
                    sim = line_similarity(ref_txt, seg.text)
                    if sim >= min_sim:
                        cand_val = dp[i - 1][j - 1] + sim
                        if cand_val > best_val + 1e-9:
                            best_val = cand_val
                            best_prev = (i - 1, j - 1)
            dp[i][j] = best_val
            back[i][j] = best_prev

    if dp[m_refs][n_segs] <= neg_inf / 2:
        return None

    matched_indices: list[int] = []
    cur_i, cur_j = m_refs, n_segs
    while cur_i > 0:
        step = back[cur_i][cur_j]
        if step is None:
            return None
        prev_i, matched_seg_idx = step
        matched_indices.append(matched_seg_idx)
        cur_i, cur_j = prev_i, matched_seg_idx
    matched_indices.reverse()

    spans: list[tuple[int, int]] = []
    for seg_idx in matched_indices:
        seg = gap_segs[seg_idx]
        s = max(window_start, int(seg.start_ms))
        e = min(window_end, int(seg.end_ms))
        if e <= s:
            return None
        spans.append((s, e))

    return spans


def _partition_span(start_ms: int, end_ms: int, count: int) -> list[tuple[int, int]]:
    if count <= 0 or end_ms <= start_ms:
        return []
    slot = (end_ms - start_ms) / count
    out: list[tuple[int, int]] = []
    for idx in range(count):
        s = start_ms + int(round(idx * slot))
        e = start_ms + int(round((idx + 1) * slot))
        if e <= s:
            e = min(end_ms, s + 1)
        out.append((s, e))
    return out


def _select_vad_gap_timings(
    vocal_profile: Any,
    window_start: int,
    window_end: int,
    needed: int,
    hop_ms: int = 50,
) -> tuple[list[tuple[int, int]] | None, bool]:
    """Return (spans, is_silent) from vocal_profile over [window_start, window_end]."""
    if vocal_profile is None or len(vocal_profile) == 0:
        return None, False

    start_frame = max(0, int(window_start // hop_ms))
    end_frame = min(len(vocal_profile), int((window_end + hop_ms - 1) // hop_ms))
    if start_frame >= end_frame:
        return None, True

    threshold = DEFAULT_VOCAL_ISOLATION_THRESHOLDS.vad_active_frame_threshold
    active_indices = [
        idx for idx in range(start_frame, end_frame) if float(vocal_profile[idx]) >= threshold
    ]
    if not active_indices:
        return None, True

    active_ratio = len(active_indices) / max(1, end_frame - start_frame)
    if active_ratio < 0.08:
        return None, True

    vad_start = max(window_start, active_indices[0] * hop_ms)
    vad_end = min(window_end, (active_indices[-1] + 1) * hop_ms)
    if vad_end <= vad_start:
        return None, True
    return _partition_span(vad_start, vad_end, needed), False


def align_and_fill_plain_reference(
    layer_cues: Sequence[LyricCue],
    ref_candidates: Sequence[ReferenceBundle],
    *,
    other_layer_cues: Sequence[LyricCue] | None = None,
    asr_transcript: Any = None,
    vocal_profile: Any = None,
    vocal_lang: str | None = None,
    config: ReferenceConfig | None = None,
) -> tuple[list[LyricCue], AlignmentResult]:
    """Rank top-K reference candidates, validate whole-song OCR coverage, align, and fill plain gaps."""
    from lyra_ocr.lyric.ref_align import align_reference

    cfg = config or ReferenceConfig()
    if not layer_cues or not ref_candidates:
        return deepcopy(list(layer_cues)), AlignmentResult()

    ocr_texts = [c.text for c in layer_cues]
    best_bundle, best_cov = select_best_ref_bundle(ocr_texts, list(ref_candidates))

    if best_bundle is None or (
        best_bundle.source != "manual" and best_cov < cfg.min_whole_song_ocr_coverage
    ):
        return deepcopy(list(layer_cues)), AlignmentResult()

    working_cues = deepcopy(list(layer_cues))
    align_res = align_reference(working_cues, best_bundle, config=cfg)

    if not cfg.enable_gap_fill:
        return working_cues, align_res

    layer_lang = _infer_layer_lang(working_cues, best_bundle)
    if (layer_lang == "ja-Latn" or best_bundle.language == "ja-Latn") and not cfg.repair_romaji:
        return working_cues, align_res

    cue_to_refs: dict[int, list[int]] = defaultdict(list)
    for ci, ri in align_res.matched_pairs:
        if 0 <= ci < len(working_cues) and 0 <= ri < len(best_bundle.lines):
            cue_to_refs[ci].append(ri)

    anchors = sorted(
        (ci, min(r_idxs), max(r_idxs)) for ci, r_idxs in cue_to_refs.items()
    )
    if len(anchors) < 2:
        return working_cues, align_res

    inserted_cues: list[LyricCue] = []
    for (prev_ci, _prev_min, prev_max), (next_ci, next_min, _next_max) in zip(anchors, anchors[1:]):
        if next_min <= prev_max + 1:
            continue
        window_start = working_cues[prev_ci].end_ms
        window_end = working_cues[next_ci].start_ms
        if window_end <= window_start:
            continue

        missing_refs = [
            best_bundle.lines[r]
            for r in range(prev_max + 1, next_min)
            if best_bundle.lines[r].text.strip() and _WORD_RE.search(best_bundle.lines[r].text)
        ]
        if not missing_refs:
            continue

        needed = len(missing_refs)
        timing_source = "interpolated"
        audio_evidence = "missing"
        spans: list[tuple[int, int]] | None = None

        cross_spans = _select_cross_layer_gap_cues(other_layer_cues, window_start, window_end, needed)
        if cross_spans:
            spans = cross_spans
            timing_source = "cross_layer"
            audio_evidence = "missing"
        else:
            asr_spans = _select_asr_gap_timings(
                missing_refs, asr_transcript, layer_lang, vocal_lang, window_start, window_end
            )
            if asr_spans:
                spans = asr_spans
                timing_source = "asr"
                audio_evidence = "asr"
            else:
                vad_spans, is_silent = _select_vad_gap_timings(
                    vocal_profile, window_start, window_end, needed
                )
                if is_silent:
                    continue
                if vad_spans:
                    spans = vad_spans
                    timing_source = "vad"
                    audio_evidence = "vad"
                else:
                    spans = _partition_span(window_start, window_end, needed)
                    timing_source = "interpolated"
                    audio_evidence = "missing"

        if not spans or len(spans) != needed:
            continue

        template_cue = working_cues[prev_ci]
        for ref_line, (s_ms, e_ms) in zip(missing_refs, spans):
            if e_ms <= s_ms:
                continue
            if any(
                max(existing.start_ms, s_ms) < min(existing.end_ms, e_ms)
                for existing in (*working_cues, *inserted_cues)
            ):
                continue
            ref_text = ref_line.text.strip()
            inserted_cues.append(
                LyricCue(
                    start_ms=s_ms,
                    end_ms=e_ms,
                    text=ref_text,
                    raw_text=ref_text,
                    confidence=0.85,
                    decision="accept",
                    review_required=True,
                    layer_id=template_cue.layer_id,
                    lang=template_cue.lang if template_cue.lang != "und" else layer_lang,
                    correction=CorrectionInfo(
                        method="reference_gap_fill",
                        changed=True,
                        confidence=0.85,
                        diff=f"gap_fill: '{ref_text}'",
                    ),
                    text_source="reference",
                    timing_source=timing_source,
                    audio_evidence=audio_evidence,
                    review_reasons=[f"plain_reference_gap_fill_{timing_source}"],
                )
            )

    if inserted_cues:
        working_cues.extend(inserted_cues)
        working_cues.sort(key=lambda c: (c.start_ms, c.end_ms))

    return working_cues, align_res
