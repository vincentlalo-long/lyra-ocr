"""Within-layer cue deduplication and simultaneous multi-line grouping."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace
from typing import Any

from lyra_ocr.classify import is_credit_or_staff_text
from lyra_ocr.config import DEFAULT_GROUPING_THRESHOLDS, GroupingThresholds
from lyra_ocr.lang import get_language_profile
from lyra_ocr.lyric.layer_consolidation import (
    _cue_sort_key,
    _detect_parallel_bilingual_langs,
    _layer_lang,
    _layer_spanish_rate,
    _normalize_text,
    _text_in,
    _texts_match,
    _track_sort_key,
    consolidate_language_layers,
    merge_duplicate_layers,
    share_solitary_cross_layer_cues,
    synchronize_parallel_layer_timestamps,
)
from lyra_ocr.lyric.models import LyricCue, _word_timing_fits_span
from lyra_ocr.track import (
    _canonical_alnum,
    _is_ocr_confusable_delta,
    _levenshtein,
    bbox_iou,
    string_similarity,
)

__all__ = [
    "consolidate_language_layers",
    "dedupe_and_group",
    "merge_duplicate_layers",
    "resolve_simultaneous_multiline_cues",
    "share_solitary_cross_layer_cues",
    "synchronize_parallel_layer_timestamps",
]


def _merge_cue_words(
    words_a: list[dict[str, Any]] | None,
    words_b: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Merge word timing dictionaries, deduplicating identical spans and sorting chronologically."""
    if not words_a and not words_b:
        return []
    if not words_a:
        merged = [dict(w) for w in (words_b or [])]
    elif not words_b:
        merged = [dict(w) for w in (words_a or [])]
    else:
        merged = [dict(w) for w in words_a]
        existing_spans = {(w.get("start_ms"), w.get("end_ms"), w.get("word")) for w in merged}
        for cw in words_b:
            span_key = (cw.get("start_ms"), cw.get("end_ms"), cw.get("word"))
            if span_key not in existing_spans:
                merged.append(dict(cw))
                existing_spans.add(span_key)
    merged.sort(key=lambda w: (w.get("start_ms", 0), w.get("end_ms", 0)))
    return merged


def _is_cjk_heavy(text: str) -> bool:
    no_space = re.sub(r"\s+", "", text)
    if not no_space:
        return False
    # Exclude Hangul (\uac00-\ud7af), which is spaced; require dominant Kana/CJK ideographs
    # so mixed Latin/Spanish lines with occasional CJK symbols stay in spaced word-count mode.
    cjk_unspaced_chars = len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", no_space))
    if cjk_unspaced_chars == 0:
        return False
    latin_words = len(re.findall(r"[A-Za-z]+", text))
    if latin_words > 0 and cjk_unspaced_chars / len(no_space) <= 0.5:
        return False
    return (cjk_unspaced_chars / len(no_space)) >= 0.5


def _is_unspaced_cjk_cue(lang: str | None, text: str) -> bool:
    lang_norm = lang or "und"
    if get_language_profile(lang_norm).is_cjk_unspaced:
        return True
    return lang_norm in ("", "und") and _is_cjk_heavy(text)


def _join_horizontal_same_y_fragments(band: list[LyricCue], cfg: GroupingThresholds) -> list[LyricCue]:
    """Join horizontally adjacent same-Y fragments of one line before flicker collapse.

    When DBNet splits a single subtitle line at a wide/fullwidth space into two
    side-by-side boxes on the same baseline, collapsing the y-band by picking one
    cue discards half of the line. Concatenate side-by-side non-duplicate halves
    left-to-right instead.
    """
    if len(band) < 2:
        return band

    with_bbox = [c for c in band if isinstance(c.bbox, list) and len(c.bbox) == 4 and c.bbox[2] > c.bbox[0] and c.bbox[3] > c.bbox[1]]
    without_bbox = [c for c in band if c not in with_bbox]
    if len(with_bbox) < 2:
        return band

    ordered = sorted(with_bbox, key=lambda c: (c.bbox[0], c.start_ms))
    used = [False] * len(ordered)
    out: list[LyricCue] = []

    def _can_join_cues(left: LyricCue, right: LyricCue) -> tuple[bool, float, float]:
        if is_credit_or_staff_text(left.text) or is_credit_or_staff_text(right.text):
            return False, 0.0, 1.0
        # Require substantial temporal overlap (or identical 1-frame timestamp)
        l_dur = max(1, left.end_ms - left.start_ms)
        r_dur = max(1, right.end_ms - right.start_ms)
        t_ov = min(left.end_ms, right.end_ms) - max(left.start_ms, right.start_ms)
        if t_ov <= 0 or (t_ov / min(l_dur, r_dur)) < 0.50:
            return False, 0.0, 1.0

        lx1, ly1, lx2, ly2 = left.bbox
        rx1, ry1, rx2, ry2 = right.bbox
        lh, rh = max(1, ly2 - ly1), max(1, ry2 - ry1)
        lw, rw = max(1, lx2 - lx1), max(1, rx2 - rx1)
        if 0.05 < left.y_center < 0.95:
            frame_h = (ly1 + ly2) / (2.0 * left.y_center)
            if frame_h > 0 and max(lh, rh) > 0.15 * frame_h:
                return False, 0.0, 1.0
        y_ov = min(ly2, ry2) - max(ly1, ry1)
        if y_ov < 0.50 * min(lh, rh) or (min(lh, rh) / max(lh, rh)) < 0.65:
            return False, 0.0, 1.0
        x_gap = rx1 - lx2
        x_ov = max(0, lx2 - rx1)
        avg_h = 0.5 * (lh + rh)
        if x_ov > 0.25 * min(lw, rw) or x_gap > 0.65 * avg_h:
            return False, 0.0, avg_h

        lc = re.sub(r"\s+", "", left.text.strip().lower())
        rc = re.sub(r"\s+", "", right.text.strip().lower())
        if not lc or not rc or lc in rc or rc in lc or string_similarity(lc, rc) >= 0.85:
            return False, 0.0, avg_h
        return True, float(x_gap), avg_h

    for i, cue in enumerate(ordered):
        if used[i]:
            continue
        used[i] = True
        cur = cue
        changed = True
        while changed:
            changed = False
            for j in range(i + 1, len(ordered)):
                if used[j]:
                    continue
                ok, x_gap, avg_h = _can_join_cues(cur, ordered[j])
                if not ok:
                    continue
                nxt = ordered[j]
                used[j] = True
                lang = cur.lang if cur.lang and cur.lang != "und" else nxt.lang
                is_unspaced = _is_unspaced_cjk_cue(lang, f"{cur.text}{nxt.text}")
                sep = "" if (is_unspaced and x_gap <= 0.15 * avg_h) else " "
                raw_l = (cur.raw_text or cur.text).strip()
                raw_r = (nxt.raw_text or nxt.text).strip()
                new_bbox = [
                    min(cur.bbox[0], nxt.bbox[0]),
                    min(cur.bbox[1], nxt.bbox[1]),
                    max(cur.bbox[2], nxt.bbox[2]),
                    max(cur.bbox[3], nxt.bbox[3]),
                ]
                w_l = max(1, cur.bbox[2] - cur.bbox[0])
                w_r = max(1, nxt.bbox[2] - nxt.bbox[0])
                new_xc = (cur.x_center * w_l + nxt.x_center * w_r) / (w_l + w_r)
                new_yc = (cur.y_center * w_l + nxt.y_center * w_r) / (w_l + w_r)
                tids = sorted(set(cur.source_track_ids + nxt.source_track_ids), key=_track_sort_key)
                sids = sorted(set(cur.source_segment_ids + nxt.source_segment_ids), key=_track_sort_key)
                qa = list(dict.fromkeys(list(cur.qa_flags) + list(nxt.qa_flags)))
                review_reasons = list(dict.fromkeys(list(cur.review_reasons) + list(nxt.review_reasons)))
                cur = replace(
                    cur,
                    start_ms=min(cur.start_ms, nxt.start_ms),
                    end_ms=max(cur.end_ms, nxt.end_ms),
                    text=f"{cur.text.strip()}{sep}{nxt.text.strip()}",
                    raw_text=f"{raw_l}{sep}{raw_r}",
                    source_track_ids=tids,
                    source_segment_ids=sids,
                    confidence=round((cur.confidence + nxt.confidence) / 2.0, 4),
                    review_required=cur.review_required or nxt.review_required,
                    bbox=new_bbox,
                    x_center=round(new_xc, 4),
                    y_center=round(new_yc, 4),
                    qa_flags=qa,
                    review_reasons=review_reasons,
                    lang=lang,
                    words=_merge_cue_words(cur.words, nxt.words),
                )
                changed = True
                break
        out.append(cur)

    return out + without_bbox


def _join_horizontal_fragments_in_layers(cues: list[LyricCue], cfg: GroupingThresholds) -> list[LyricCue]:
    """Pre-join horizontally split same-Y fragments within each layer before duplicate merging."""
    if len(cues) < 2:
        return cues

    by_layer: dict[Any, list[LyricCue]] = defaultdict(list)
    for cue in cues:
        by_layer[cue.layer_id].append(cue)

    out: list[LyricCue] = []
    for lcues in by_layer.values():
        if len(lcues) < 2:
            out.extend(lcues)
            continue
        ordered = sorted(lcues, key=lambda c: (c.start_ms, c.y_center, c.bbox[0] if len(c.bbox) == 4 else 0))
        clusters: list[list[LyricCue]] = []
        for cue in ordered:
            placed = False
            c_dur = max(1, cue.end_ms - cue.start_ms)
            for grp in clusters:
                if any(
                    abs(cue.y_center - gc.y_center) < cfg.same_y_band_tolerance
                    and (min(cue.end_ms, gc.end_ms) - max(cue.start_ms, gc.start_ms))
                    / max(1, min(c_dur, max(1, gc.end_ms - gc.start_ms)))
                    >= 0.50
                    for gc in grp
                ):
                    grp.append(cue)
                    placed = True
                    break
            if not placed:
                clusters.append([cue])
        for grp in clusters:
            out.extend(_join_horizontal_same_y_fragments(grp, cfg) if len(grp) >= 2 else grp)

    return out


def _collapse_same_y_band(band: list[LyricCue], cfg: GroupingThresholds) -> LyricCue:
    """Collapse overlapping flicker cues at the same vertical band into one cue."""
    if len(band) == 1:
        return band[0]
    band = _join_horizontal_same_y_fragments(band, cfg)
    if len(band) == 1:
        return band[0]
    best = max(
        band,
        key=lambda c: (
            len(c.text.strip()) >= cfg.flicker_min_meaningful_chars,
            c.confidence * len(c.text.strip()),
            c.confidence,
            len(c.text.strip()),
        ),
    )
    tids = sorted({tid for c in band for tid in c.source_track_ids}, key=_track_sort_key)
    sids = sorted({sid for c in band for sid in c.source_segment_ids}, key=_track_sort_key)
    merged_words: list[dict[str, Any]] = []
    for bc in band:
        if bc.words:
            merged_words = _merge_cue_words(merged_words, bc.words)
    lang = best.lang if best.lang and best.lang != "und" else next(
        (c.lang for c in band if c.lang and c.lang != "und"), "und"
    )
    layer_id = best.layer_id if best.layer_id is not None else next(
        (c.layer_id for c in band if c.layer_id is not None), None
    )
    return replace(
        best,
        start_ms=min(c.start_ms for c in band),
        end_ms=max(c.end_ms for c in band),
        source_track_ids=tids,
        source_segment_ids=sids,
        qa_flags=list(best.qa_flags),
        words=merged_words,
        lang=lang,
        layer_id=layer_id,
    )


_CONTINUATION_TAIL_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "my", "your", "our", "his", "her", "their", "its",
    "this", "that", "these", "those", "every", "no", "some", "any", "to",
    "of", "in", "on", "at", "for", "with", "from", "into", "onto", "upon",
    "by", "as", "like", "than", "and", "or", "but", "nor", "so", "yet",
    "if", "when", "while", "until", "because", "since", "though", "although",
    "be", "being", "been", "is", "are", "was", "were", "will", "would",
    "shall", "should", "can", "could", "may", "might", "must", "do", "does",
    "did", "have", "has", "had", "let", "anyone", "someone",
    "con", "de", "del", "al", "el", "la", "los", "las", "un", "una",
    "mi", "tu", "su", "mis", "tus", "sus", "por", "para", "sin", "sobre",
    "entre", "hacia", "hasta", "como", "que", "y", "o", "pero", "ni", "en",
    "se", "me", "te", "le", "nos",
})

_TERMINAL_PUNCTUATION = (".", "!", "?", "。", "！", "？")


def _is_sentence_continuation_wrap(
    l1: LyricCue,
    l2: LyricCue,
    cfg: GroupingThresholds,
) -> bool:
    """Return True when two vertically adjacent cues form a wrapped single sentence."""
    if _is_distinct_dual_vocal_pair(l1, l2):
        return False
    if (
        abs(l1.start_ms - l2.start_ms) > cfg.continuation_wrap_start_delta_ms
        or abs(l1.end_ms - l2.end_ms) > cfg.continuation_wrap_end_delta_ms
    ):
        return False

    t1 = l1.text.strip()
    t2 = l2.text.strip()
    if not t1 or not t2:
        return False
    t1_core = t1.rstrip("\"'”’)]}»」』】 ")
    if t1.endswith(_TERMINAL_PUNCTUATION) or (t1_core and t1_core.endswith(_TERMINAL_PUNCTUATION)):
        return False

    lang = l1.lang if l1.lang and l1.lang != "und" else l2.lang
    is_unspaced = _is_unspaced_cjk_cue(lang, f"{t1}{t2}")

    # 1. Short spillover tail (word-based for spaced scripts, char-based for unspaced CJK)
    if is_unspaced:
        t1_compact = re.sub(r"\s+", "", t1)
        t2_compact = re.sub(r"\s+", "", t2)
        if (
            len(t2_compact) <= cfg.continuation_spillover_max_words
            or len(t2_compact) <= len(t1_compact) * cfg.continuation_spillover_max_len_ratio
        ):
            return True
    elif (
        len(t2.split()) <= cfg.continuation_spillover_max_words
        or len(t2) <= len(t1) * cfg.continuation_spillover_max_len_ratio
    ):
        return True

    # 2. Line 1 ends with comma, hyphen, or open continuation connector/preposition
    if t1.endswith((",", "、", "-")):
        return True
    last_word = t1.split()[-1].strip("\"'()[].,!?;:¡¿«»").lower()
    if last_word in _CONTINUATION_TAIL_WORDS:
        return True

    # 3. Line 2 starts with lowercase while line 1 has no terminal punctuation
    if t2[0].islower():
        return True

    return False


def _resolve_continuation_limit(
    base_limit: int,
    default_base: int,
    cont_limit: int,
    default_cont: int,
    is_continuation: bool,
) -> int:
    if not is_continuation:
        return base_limit
    if cont_limit != default_cont:
        return cont_limit
    if base_limit < default_base:
        return base_limit
    return max(base_limit, cont_limit)


def _merge_two_wrap_cues(
    l1: LyricCue,
    l2: LyricCue,
    t_start: int,
    t_end: int,
) -> LyricCue:
    """Merge two vertically stacked simultaneous cues into a single combined cue."""
    combined = f"{l1.text.strip()} {l2.text.strip()}"
    lang = l1.lang if l1.lang and l1.lang != "und" else l2.lang
    is_unspaced = _is_unspaced_cjk_cue(lang, combined)
    sep = "" if is_unspaced else " "
    raw_1 = (l1.raw_text or l1.text).strip()
    raw_2 = (l2.raw_text or l2.text).strip()
    tids = sorted(set(l1.source_track_ids + l2.source_track_ids), key=_track_sort_key)
    sids = sorted(set(l1.source_segment_ids + l2.source_segment_ids), key=_track_sort_key)
    qa = list(dict.fromkeys(list(l1.qa_flags) + list(l2.qa_flags) + ["multiline_merged"]))
    review_reasons = list(dict.fromkeys(list(l1.review_reasons) + list(l2.review_reasons)))
    return replace(
        l1,
        start_ms=t_start,
        end_ms=t_end,
        text=f"{l1.text.strip()}{sep}{l2.text.strip()}",
        raw_text=f"{raw_1}{sep}{raw_2}",
        source_track_ids=tids,
        source_segment_ids=sids,
        confidence=round((l1.confidence + l2.confidence) / 2.0, 4),
        review_required=l1.review_required or l2.review_required,
        x_center=round((l1.x_center + l2.x_center) / 2.0, 4),
        y_center=round((l1.y_center + l2.y_center) / 2.0, 4),
        qa_flags=qa,
        review_reasons=review_reasons,
        lang=lang,
        words=_merge_cue_words(l1.words, l2.words),
    )


def _is_parenthesized_harmony(text: str) -> bool:
    """Return True when a line is wrapped in backing-vocal parentheses ``(...)`` / ``（...）``."""
    s = (text or "").strip()
    if len(s) < 3:
        return False
    return s[0] in ("(", "（") and s[-1] in (")", "）")


def _horizontally_related_same_y(a: LyricCue, b: LyricCue) -> bool:
    """Return True when two same-Y cues overlap, are split halves, or are short wipe flashes.

    Returns False only for sustained, widely separated dual-vocal blocks (e.g. left lead
    vs right harmony) so same-Y flicker collapse does not discard one of two voices while
    still collapsing single-frame crossfade wipe halves on a single line.
    """
    min_dur = min(max(0, a.end_ms - a.start_ms), max(0, b.end_ms - b.start_ms))
    if min_dur < 1000:
        return True
    a_ok = isinstance(a.bbox, list) and len(a.bbox) == 4 and a.bbox[2] > a.bbox[0] and a.bbox[3] > a.bbox[1]
    b_ok = isinstance(b.bbox, list) and len(b.bbox) == 4 and b.bbox[2] > b.bbox[0] and b.bbox[3] > b.bbox[1]
    if a_ok and b_ok:
        x_ov = min(a.bbox[2], b.bbox[2]) - max(a.bbox[0], b.bbox[0])
        if x_ov > 0:
            return True
        if _is_parenthesized_harmony(a.text) != _is_parenthesized_harmony(b.text):
            return False
        x_gap = max(a.bbox[0], b.bbox[0]) - min(a.bbox[2], b.bbox[2])
        avg_h = 0.5 * ((a.bbox[3] - a.bbox[1]) + (b.bbox[3] - b.bbox[1]))
        if x_gap <= 1.5 * max(1.0, avg_h):
            return True
        return abs(a.x_center - b.x_center) < 0.30
    if _is_parenthesized_harmony(a.text) != _is_parenthesized_harmony(b.text) and abs(a.x_center - b.x_center) >= 0.25:
        return False
    return abs(a.x_center - b.x_center) <= 0.25


def _is_distinct_dual_vocal_pair(l1: LyricCue, l2: LyricCue) -> bool:
    """Return True when two simultaneous cues represent separate voices rather than a wrapped line."""
    if _is_parenthesized_harmony(l1.text) != _is_parenthesized_harmony(l2.text):
        return True
    a_ok = isinstance(l1.bbox, list) and len(l1.bbox) == 4 and l1.bbox[2] > l1.bbox[0]
    b_ok = isinstance(l2.bbox, list) and len(l2.bbox) == 4 and l2.bbox[2] > l2.bbox[0]
    if a_ok and b_ok:
        x_ov = min(l1.bbox[2], l2.bbox[2]) - max(l1.bbox[0], l2.bbox[0])
        if x_ov <= 0 and abs(l1.x_center - l2.x_center) >= 0.30:
            return True
    return False


def _try_merge_short_wrap(
    grp: list[LyricCue],
    t_start: int,
    t_end: int,
    max_dur_ms: int,
    max_words: int,
    cfg: GroupingThresholds,
) -> LyricCue | None:
    """Merge a 2-line wrapped sentence in adjacent vertical bands if within bounds."""
    if len(grp) != 2:
        return None
    l1, l2 = grp[0], grp[1]
    if _is_distinct_dual_vocal_pair(l1, l2):
        return None
    y_diff = abs(l2.y_center - l1.y_center)
    if not (cfg.wrap_y_diff_min <= y_diff <= cfg.wrap_y_diff_max):
        return None

    is_continuation = _is_sentence_continuation_wrap(l1, l2, cfg)
    eff_dur_limit = _resolve_continuation_limit(
        max_dur_ms,
        DEFAULT_GROUPING_THRESHOLDS.short_wrap_max_dur_ms,
        cfg.continuation_wrap_max_dur_ms,
        DEFAULT_GROUPING_THRESHOLDS.continuation_wrap_max_dur_ms,
        is_continuation,
    )
    if max(0, t_end - t_start) > eff_dur_limit:
        return None

    combined = f"{l1.text.strip()} {l2.text.strip()}"
    lang = l1.lang if l1.lang and l1.lang != "und" else l2.lang
    is_unspaced = _is_unspaced_cjk_cue(lang, combined)
    if is_unspaced:
        cjk_limit = _resolve_continuation_limit(
            cfg.short_wrap_max_cjk_chars,
            DEFAULT_GROUPING_THRESHOLDS.short_wrap_max_cjk_chars,
            cfg.continuation_wrap_max_cjk_chars,
            DEFAULT_GROUPING_THRESHOLDS.continuation_wrap_max_cjk_chars,
            is_continuation,
        )
        if len(re.sub(r"\s+", "", combined)) > cjk_limit:
            return None
    else:
        word_limit = _resolve_continuation_limit(
            max_words,
            DEFAULT_GROUPING_THRESHOLDS.short_wrap_max_words,
            cfg.continuation_wrap_max_words,
            DEFAULT_GROUPING_THRESHOLDS.continuation_wrap_max_words,
            is_continuation,
        )
        if len(combined.split()) > word_limit:
            return None

    return _merge_two_wrap_cues(l1, l2, t_start, t_end)


def _resolve_primary_guided_pair(
    grp: list[LyricCue],
    t_start: int,
    t_end: int,
    primary_layer_cues: list[LyricCue] | None,
    primary_lids: set[Any],
    primary_ids: set[int],
) -> list[LyricCue] | None:
    """Resolve 2 simultaneous translation lines using primary-layer cue count in the same span."""
    if len(grp) != 2 or not primary_layer_cues:
        return None
    l1, l2 = grp[0], grp[1]
    if id(l1) in primary_ids or id(l2) in primary_ids:
        return None
    if l1.layer_id is not None and l1.layer_id in primary_lids:
        return None
    if abs(l1.start_ms - l2.start_ms) > 500 or abs(l1.end_ms - l2.end_ms) > 500:
        return None

    span_dur = max(1, t_end - t_start)
    overlapping = [
        pc
        for pc in primary_layer_cues
        if (ov := min(pc.end_ms, t_end) - max(pc.start_ms, t_start)) > 0
        and (ov >= 0.4 * max(1, pc.end_ms - pc.start_ms) or ov >= 0.4 * span_dur)
    ]
    overlapping.sort(key=lambda c: (c.start_ms, c.end_ms))

    if len(overlapping) == 1:
        if _is_distinct_dual_vocal_pair(l1, l2):
            return None
        return [_merge_two_wrap_cues(l1, l2, t_start, t_end)]

    if len(overlapping) == 2:
        for cue, pc in zip((l1, l2), overlapping):
            cue.start_ms = pc.start_ms
            cue.end_ms = pc.end_ms
            cue.timing_source = "primary_layer"
            if cue.words and not all(
                _word_timing_fits_span(word, pc.start_ms, pc.end_ms) for word in cue.words
            ):
                cue.words = []
                cue.qa_flags = [f for f in cue.qa_flags if f not in {"asr_aligned", "asr_word_aligned"}]
            if "primary_layer_timed" not in cue.qa_flags:
                cue.qa_flags = list(cue.qa_flags) + ["primary_layer_timed"]
        return [l1, l2]

    return None


def _merge_stacked_wraps_in_group(
    grp: list[LyricCue],
    max_dur_ms: int,
    max_words: int,
    cfg: GroupingThresholds,
) -> list[LyricCue]:
    """Merge vertically stacked continuation-wrap pairs inside a 3+ cue simultaneous group.

    Handles cases where one voice wraps across 2 stacked lines while a second distinct
    voice (e.g. parenthesized backing harmony on the other side) appears simultaneously.
    """
    if len(grp) < 3:
        return grp
    if not any(
        _is_distinct_dual_vocal_pair(grp[a], grp[b])
        for a in range(len(grp))
        for b in range(a + 1, len(grp))
    ):
        return grp

    items = list(grp)
    changed = True
    while changed and len(items) >= 3:
        changed = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                pair = sorted([items[i], items[j]], key=lambda c: (c.y_center, c.start_ms))
                l1, l2 = pair[0], pair[1]
                if _is_distinct_dual_vocal_pair(l1, l2):
                    continue
                if not _is_sentence_continuation_wrap(l1, l2, cfg):
                    continue
                merged = _try_merge_short_wrap(
                    pair,
                    min(l1.start_ms, l2.start_ms),
                    max(l1.end_ms, l2.end_ms),
                    max_dur_ms,
                    max_words,
                    cfg,
                )
                if merged is not None:
                    items[i] = merged
                    items.pop(j)
                    changed = True
                    break
            if changed:
                break
    return items


def resolve_simultaneous_multiline_cues(
    cues: list[LyricCue],
    *,
    asr_transcript: Any = None,
    primary_layer_cues: list[LyricCue] | None = None,
    short_wrap_max_dur_ms: int | None = None,
    short_wrap_max_words: int | None = None,
    min_stagger_gap_ms: int | None = None,
    thresholds: GroupingThresholds | None = None,
) -> list[LyricCue]:
    """Resolve simultaneous multi-line cues inside each layer via wrap-merging or de-colliding."""
    if not cues:
        return []

    cfg = thresholds or DEFAULT_GROUPING_THRESHOLDS
    eff_max_dur = cfg.short_wrap_max_dur_ms if short_wrap_max_dur_ms is None else short_wrap_max_dur_ms
    eff_max_words = cfg.short_wrap_max_words if short_wrap_max_words is None else short_wrap_max_words
    eff_stagger_gap = cfg.min_stagger_gap_ms if min_stagger_gap_ms is None else min_stagger_gap_ms
    primary_lids = {pc.layer_id for pc in (primary_layer_cues or []) if pc.layer_id is not None}
    primary_ids = {id(pc) for pc in (primary_layer_cues or [])}

    by_layer: dict[Any, list[LyricCue]] = defaultdict(list)
    for cue in cues:
        by_layer[cue.layer_id].append(cue)

    resolved: list[LyricCue] = []
    for lcues in by_layer.values():
        ordered = sorted(lcues, key=lambda c: (c.start_ms, c.y_center, c.end_ms))
        groups: list[list[LyricCue]] = []
        for cue in ordered:
            placed = False
            c_dur = max(1, cue.end_ms - cue.start_ms)
            for grp in groups:
                g_start = min(c.start_ms for c in grp)
                g_end = max(c.end_ms for c in grp)
                ov = min(cue.end_ms, g_end) - max(cue.start_ms, g_start)
                union = max(1, g_end - g_start) + c_dur - ov if ov > 0 else 0
                iou = ov / union if union > 0 else 0.0
                same_y_contained = any(
                    abs(cue.y_center - gc.y_center) < cfg.same_y_band_tolerance
                    and _horizontally_related_same_y(cue, gc)
                    and (min(cue.end_ms, gc.end_ms) - max(cue.start_ms, gc.start_ms))
                    / max(1, min(c_dur, max(1, gc.end_ms - gc.start_ms)))
                    >= cfg.same_y_min_containment
                    for gc in grp
                )
                if (
                    abs(cue.start_ms - g_start) <= cfg.simultaneous_start_delta_ms
                    and iou >= cfg.simultaneous_min_iou
                ) or same_y_contained:
                    grp.append(cue)
                    placed = True
                    break
                if (
                    len(grp) == 1
                    and abs(cue.start_ms - g_start) <= cfg.continuation_wrap_start_delta_ms
                    and iou >= cfg.simultaneous_min_iou
                    and cfg.wrap_y_diff_min <= abs(cue.y_center - grp[0].y_center) <= cfg.wrap_y_diff_max
                ):
                    pair = sorted([grp[0], cue], key=lambda c: (c.y_center, c.start_ms))
                    if _is_sentence_continuation_wrap(pair[0], pair[1], cfg):
                        grp.append(cue)
                        placed = True
                        break
            if not placed:
                groups.append([cue])

        for grp in groups:
            if len(grp) < 2:
                resolved.extend(grp)
                continue

            grp.sort(key=lambda c: (round(c.y_center, 2), c.x_center, c.start_ms))
            y_bands: list[list[LyricCue]] = []
            for cue in grp:
                placed_band = False
                for band in y_bands:
                    if (
                        abs(cue.y_center - band[0].y_center) < cfg.same_y_band_tolerance
                        and _horizontally_related_same_y(cue, band[0])
                    ):
                        band.append(cue)
                        placed_band = True
                        break
                if not placed_band:
                    y_bands.append([cue])

            grp = [_collapse_same_y_band(band, cfg) for band in y_bands]
            if len(grp) >= 3:
                grp = _merge_stacked_wraps_in_group(grp, eff_max_dur, eff_max_words, cfg)
            if len(grp) < 2:
                resolved.extend(grp)
                continue

            t_start = min(c.start_ms for c in grp)
            t_end = max(c.end_ms for c in grp)
            primary_resolved = _resolve_primary_guided_pair(
                grp, t_start, t_end, primary_layer_cues, primary_lids, primary_ids
            )
            if primary_resolved is not None:
                resolved.extend(primary_resolved)
                continue

            merged_wrap = _try_merge_short_wrap(grp, t_start, t_end, eff_max_dur, eff_max_words, cfg)
            if merged_wrap is not None:
                resolved.append(merged_wrap)
                continue

            asr_ok = False
            if asr_transcript is not None:
                try:
                    from lyra_ocr.audio.asr import align_multiline_cues_with_asr

                    asr_ok = bool(align_multiline_cues_with_asr(grp, asr_transcript))
                except ImportError:
                    asr_ok = False

            if not asr_ok:
                weights = [max(1, len(re.sub(r"\s+", "", c.text))) for c in grp]
                total_w = sum(weights)
                raw_span = max(0, t_end - t_start)
                # Keep staggered cues inside [t_start, t_end] whenever the span fits;
                # only extend past t_end if raw_span < len(grp).
                delta_eff = raw_span if raw_span >= len(grp) else len(grp) * eff_stagger_gap
                n_grp = len(grp)
                timings: list[tuple[int, int]] = []
                start_ms = t_start
                cum_w = 0
                for idx_g, weight in enumerate(weights):
                    cum_w += weight
                    if idx_g == n_grp - 1:
                        end_ms = t_start + delta_eff
                    else:
                        max_end = t_start + delta_eff - (n_grp - 1 - idx_g)
                        prop_end = t_start + (delta_eff * cum_w) // total_w
                        end_ms = max(start_ms + 1, min(max_end, prop_end))
                    timings.append((start_ms, end_ms))
                    start_ms = end_ms

                # Stagger only if every cue can keep its existing word timings.
                if all(
                    _word_timing_fits_span(word, start_ms, end_ms)
                    for cue, (start_ms, end_ms) in zip(grp, timings)
                    for word in cue.words
                ):
                    for cue, (start_ms, end_ms) in zip(grp, timings):
                        cue.start_ms = start_ms
                        cue.end_ms = end_ms
                        if "multiline_staggered" not in cue.qa_flags:
                            cue.qa_flags = list(cue.qa_flags) + ["multiline_staggered"]

            resolved.extend(grp)

    resolved.sort(key=_cue_sort_key)
    return resolved


def _shared_affix_len(a: str, b: str, *, from_end: bool = False) -> int:
    limit = min(len(a), len(b))
    count = 0
    for i in range(limit):
        ca = a[-1 - i] if from_end else a[i]
        cb = b[-1 - i] if from_end else b[i]
        if ca != cb:
            break
        count += 1
    return count


def _is_compact_affix(a: str, b: str) -> bool:
    """Return True when the shorter compact text is an exact prefix or suffix of the longer."""
    a_compact = re.sub(r"\s+", "", (a or "").lower())
    b_compact = re.sub(r"\s+", "", (b or "").lower())
    if not a_compact or not b_compact or a_compact == b_compact:
        return False
    shorter, longer = (
        (a_compact, b_compact) if len(a_compact) <= len(b_compact) else (b_compact, a_compact)
    )
    min_len = 2 if _is_cjk_heavy(shorter) else 4
    if len(shorter) < min_len:
        return False
    return longer.startswith(shorter) or longer.endswith(shorter)


def _single_frame_max_dur_ms(sample_interval_ms: int) -> int:
    """Scale single-frame glitch duration cutoff with video sampling interval."""
    return (
        min(500, max(200, int(round(sample_interval_ms * 0.6))))
        if sample_interval_ms > 0
        else 500
    )


def _bbox_horizontally_contained(short_bbox: list[int], long_bbox: list[int]) -> bool:
    """Return True when ``short_bbox`` sits horizontally inside ``long_bbox`` (split/wipe fragment)."""
    if (
        not short_bbox
        or not long_bbox
        or len(short_bbox) < 4
        or len(long_bbox) < 4
        or short_bbox[2] <= short_bbox[0]
        or long_bbox[2] <= long_bbox[0]
    ):
        return False
    avg_h = 0.5 * (max(1, short_bbox[3] - short_bbox[1]) + max(1, long_bbox[3] - long_bbox[1]))
    pad = max(4.0, 0.5 * avg_h)
    return short_bbox[0] >= long_bbox[0] - pad and short_bbox[2] <= long_bbox[2] + pad


def _is_crossfade_blend(a_compact: str, b_compact: str) -> bool:
    """Return True when two compact texts share a long prefix/suffix blend of one line."""
    if not a_compact or not b_compact:
        return False
    shorter = a_compact if len(a_compact) <= len(b_compact) else b_compact
    best_affix = max(
        _shared_affix_len(a_compact, b_compact, from_end=False),
        _shared_affix_len(a_compact, b_compact, from_end=True),
    )
    min_blend_affix = 5 if _is_cjk_heavy(shorter) else 8
    return best_affix >= min_blend_affix and (best_affix / len(shorter)) >= 0.50


def _is_distinct_high_conf_line_change(
    existing: LyricCue,
    cue: LyricCue,
    *,
    min_dur: int,
    sample_interval_ms: int,
) -> bool:
    """Return True when two sustained, high-confidence cues are distinct consecutive lines.

    Prevents ``fade_strong_similarity`` (0.75) from merging clean multi-frame lyric changes
    that share most of a short template (e.g. "I Am Falling" -> "I Am Fading", sim=0.87).
    """
    if min_dur < max(800, sample_interval_ms):
        return False
    if existing.confidence < 0.92 or cue.confidence < 0.92:
        return False
    a_compact = re.sub(r"\s+", "", (existing.text or "").lower())
    b_compact = re.sub(r"\s+", "", (cue.text or "").lower())
    if not a_compact or not b_compact:
        return False
    if a_compact in b_compact or b_compact in a_compact:
        return False
    ka = _canonical_alnum(existing.text)
    kb = _canonical_alnum(cue.text)
    if not ka or not kb:
        return False
    return _levenshtein(ka, kb) >= 2 and not _is_ocr_confusable_delta(ka, kb)


def _is_single_frame_substring_fade(shorter: str, longer: str) -> bool:
    """Return True when a 1-frame fragment is an exact substring or 1-typo prefix/suffix of ``longer``."""
    min_len = 2 if _is_cjk_heavy(shorter) else 4
    if len(shorter) < min_len or len(longer) <= len(shorter):
        return False
    if shorter in longer:
        return True
    # Tolerate a 1-character OCR typo inside a wipe-in/wipe-out prefix or suffix
    # (e.g. "of our memorties are" vs "...all of our memories are").
    s_len = len(shorter)
    for delta in (0, -1, 1):
        w_len = s_len + delta
        if w_len < min_len or w_len >= len(longer):
            continue
        if (
            string_similarity(shorter, longer[:w_len]) >= 0.85
            or string_similarity(shorter, longer[-w_len:]) >= 0.85
        ):
            return True
    # Interior CJK remnant with a 1-char edge typo (e.g. "奇那些重要場" inside "...那些重要場景...").
    if _is_cjk_heavy(shorter) and s_len >= 4:
        from difflib import SequenceMatcher

        match = SequenceMatcher(None, shorter, longer).find_longest_match(0, s_len, 0, len(longer))
        if match.size >= 4 and (match.size / s_len) >= 0.70:
            return True
    return False


def _fade_text_matches(
    a: str,
    b: str,
    sim: float,
    cfg: GroupingThresholds,
    *,
    is_single_frame: bool = False,
) -> bool:
    """Return True when two same-Y cues are strong or affix/substring fade-transition variants."""
    a_compact = re.sub(r"\s+", "", (a or "").lower())
    b_compact = re.sub(r"\s+", "", (b or "").lower())
    if not a_compact or not b_compact:
        return False
    shorter, longer = (
        (a_compact, b_compact) if len(a_compact) <= len(b_compact) else (b_compact, a_compact)
    )
    # Exact prefix/suffix wipe-in or horizontal-split fragment (e.g. "machi wa hisoyaka" ->
    # "machi wa hisoyaka ni kimi wo kakushiteta", or "あの日" -> "あの日託した...") can have
    # SequenceMatcher sim < fade_min_similarity when the fragment is <45% of the full line.
    if _is_compact_affix(a_compact, b_compact):
        return True
    if is_single_frame and _is_single_frame_substring_fade(shorter, longer):
        return True
    if sim >= cfg.fade_strong_similarity:
        return True
    prefix_len = _shared_affix_len(a_compact, b_compact, from_end=False)
    suffix_len = _shared_affix_len(a_compact, b_compact, from_end=True)
    best_affix = max(prefix_len, suffix_len)
    if (
        best_affix >= cfg.fade_affix_min_chars
        and len(shorter) >= cfg.fade_affix_min_chars
        and best_affix >= len(shorter) - 1
    ):
        return True
    if is_single_frame and _is_crossfade_blend(a_compact, b_compact):
        return True
    if sim < cfg.fade_min_similarity:
        return False
    if len(shorter) <= cfg.fade_short_text_max_chars or shorter in longer:
        return True
    return best_affix >= cfg.fade_affix_min_chars and (
        best_affix >= len(shorter) - 1 or (best_affix / len(shorter)) >= 0.75
    )


def _compact_lower(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").lower())


def _is_karaoke_tail_remnant(
    existing: LyricCue,
    cue: LyricCue,
    a_compact: str,
    b_compact: str,
    *,
    y_diff: float,
    gap_ms: int,
    cue_dur: int,
    eff_fade_max_gap_ms: int,
    cfg: GroupingThresholds,
) -> bool:
    """Return True when ``cue`` is a short wipe-out tail suffix remaining on the same Y row."""
    if not (
        y_diff < cfg.same_y_band_tolerance
        and 0 <= gap_ms <= max(eff_fade_max_gap_ms, 2000)
        and len(b_compact) >= 2
        and len(a_compact) >= max(8, 2 * len(b_compact))
        and a_compact.endswith(b_compact)
    ):
        return False
    if cue_dur <= eff_fade_max_gap_ms and _bbox_horizontally_contained(cue.bbox, existing.bbox):
        return True
    same_x_overlap = (
        isinstance(existing.bbox, list)
        and isinstance(cue.bbox, list)
        and len(existing.bbox) == 4
        and len(cue.bbox) == 4
        and (min(existing.bbox[2], cue.bbox[2]) - max(existing.bbox[0], cue.bbox[0])) > 0
    )
    return len(b_compact) <= 3 and cue_dur <= 2500 and y_diff < 0.015 and same_x_overlap


def _is_same_track_sweep_in(
    existing: LyricCue,
    cue: LyricCue,
    a_compact: str,
    b_compact: str,
    *,
    y_diff: float,
    gap_ms: int,
    existing_dur: int,
    cue_dur: int,
    single_frame_max_dur: int,
    eff_fade_max_gap_ms: int,
    cfg: GroupingThresholds,
) -> bool:
    """Return True when ``existing`` is a 1-frame same-track karaoke sweep-in before ``cue``."""
    return (
        bool(set(existing.source_track_ids) & set(cue.source_track_ids))
        and existing_dur <= single_frame_max_dur < cue_dur
        and y_diff < cfg.same_y_band_tolerance
        and 0 <= gap_ms <= eff_fade_max_gap_ms
        and len(a_compact) >= 6
        and len(b_compact) >= 6
        and any(
            b_compact.startswith(a_compact[k : k + 3])
            for k in range(max(0, len(a_compact) - 6), len(a_compact) - 2)
        )
    )


def _should_merge_duplicate_cue(
    existing: LyricCue,
    cue: LyricCue,
    asr_transcript: Any,
    cfg: GroupingThresholds,
    *,
    has_intervening_same_layer_cue: bool = False,
    sample_interval_ms: int = 0,
) -> bool:
    """Return True if ``cue`` is a temporal/fade duplicate of ``existing`` in the same layer."""
    if existing.layer_id is not None and cue.layer_id is not None and existing.layer_id != cue.layer_id:
        return False

    y_diff = abs(existing.y_center - cue.y_center)
    iou = bbox_iou(existing.bbox, cue.bbox)
    if y_diff > cfg.dedupe_max_y_diff and iou < cfg.dedupe_min_bbox_iou:
        return False

    sim = string_similarity(existing.text, cue.text)
    text_match = sim >= cfg.dedupe_text_similarity
    if not text_match:
        e_clean = existing.text.strip().lower()
        c_clean = cue.text.strip().lower()
        if (len(e_clean) >= cfg.dedupe_affix_min_chars or len(c_clean) >= cfg.dedupe_affix_min_chars) and sim >= cfg.dedupe_affix_similarity:
            text_match = (
                e_clean.startswith(c_clean)
                or e_clean.endswith(c_clean)
                or c_clean.startswith(e_clean)
                or c_clean.endswith(e_clean)
            )

    start_delta = abs(existing.start_ms - cue.start_ms)
    gap_ms = cue.start_ms - existing.end_ms
    existing_dur = max(0, existing.end_ms - existing.start_ms)
    cue_dur = max(0, cue.end_ms - cue.start_ms)
    min_dur = min(existing_dur, cue_dur)
    eff_fade_max_gap_ms = (
        max(cfg.fade_max_gap_ms, int(round(sample_interval_ms * 1.25)))
        if sample_interval_ms > 0
        else cfg.fade_max_gap_ms
    )
    single_frame_max_dur = _single_frame_max_dur_ms(sample_interval_ms)
    a_compact = _compact_lower(existing.text)
    b_compact = _compact_lower(cue.text)
    shorter_cue, longer_cue = (existing, cue) if len(a_compact) <= len(b_compact) else (cue, existing)

    spatial_partial_fragment = (
        y_diff < cfg.same_y_band_tolerance
        and gap_ms <= eff_fade_max_gap_ms
        and _is_compact_affix(a_compact, b_compact)
        and _bbox_horizontally_contained(shorter_cue.bbox, longer_cue.bbox)
    )
    karaoke_short_tail_fragment = _is_karaoke_tail_remnant(
        existing,
        cue,
        a_compact,
        b_compact,
        y_diff=y_diff,
        gap_ms=gap_ms,
        cue_dur=cue_dur,
        eff_fade_max_gap_ms=eff_fade_max_gap_ms,
        cfg=cfg,
    )
    same_track_sweep_in = _is_same_track_sweep_in(
        existing,
        cue,
        a_compact,
        b_compact,
        y_diff=y_diff,
        gap_ms=gap_ms,
        existing_dur=existing_dur,
        cue_dur=cue_dur,
        single_frame_max_dur=single_frame_max_dur,
        eff_fade_max_gap_ms=eff_fade_max_gap_ms,
        cfg=cfg,
    )
    fade_transition_match = (
        y_diff < cfg.same_y_band_tolerance
        and (gap_ms <= eff_fade_max_gap_ms or karaoke_short_tail_fragment)
        and not _is_distinct_high_conf_line_change(
            existing,
            cue,
            min_dur=min_dur,
            sample_interval_ms=sample_interval_ms,
        )
        and (
            (
                min_dur <= cfg.fade_max_dur_ms
                and _fade_text_matches(
                    existing.text,
                    cue.text,
                    sim,
                    cfg,
                    is_single_frame=(min_dur <= single_frame_max_dur),
                )
            )
            or spatial_partial_fragment
            or karaoke_short_tail_fragment
            or same_track_sweep_in
        )
    )
    # The onset comparison spans both cues and needs a common explicit language.
    cue_lang = cue.lang if cue.lang == existing.lang else ""
    is_single_frame_lead_in = (
        existing_dur <= single_frame_max_dur < cue_dur
        and (
            _is_compact_affix(a_compact, b_compact)
            or _is_crossfade_blend(a_compact, b_compact)
            or same_track_sweep_in
        )
    )
    if (
        fade_transition_match
        and asr_transcript is not None
        and gap_ms > 0
        and not is_single_frame_lead_in
        and not karaoke_short_tail_fragment
    ):
        from lyra_ocr.audio.asr import asr_has_new_prefix_onset

        if asr_has_new_prefix_onset(
            cue.text,
            cue.start_ms,
            asr_transcript,
            cue_lang=cue_lang,
            first_start_ms=existing.start_ms,
        ):
            fade_transition_match = False
    if not text_match and not fade_transition_match:
        return False
    if has_intervening_same_layer_cue and (
        gap_ms > cfg.merge_overlap_gap_ms or start_delta > cfg.merge_max_start_delta_ms
    ):
        return False
    if fade_transition_match:
        return True
    same_track_or_band = (
        bool(set(existing.source_track_ids) & set(cue.source_track_ids))
        or y_diff < cfg.same_y_band_tolerance
    )
    max_gap = (
        cfg.same_track_max_gap_ms
        if (not has_intervening_same_layer_cue and same_track_or_band)
        else cfg.merge_split_max_gap_ms
    )
    in_merge_window = (
        start_delta <= cfg.merge_max_start_delta_ms
        or gap_ms <= max_gap
    )
    if not in_merge_window:
        return False
    if gap_ms <= 0:
        return True

    from lyra_ocr.audio.asr import asr_has_new_prefix_onset

    return not asr_has_new_prefix_onset(
        cue.text,
        cue.start_ms,
        asr_transcript,
        cue_lang=cue_lang,
        first_start_ms=existing.start_ms,
    )


def _merge_cue_into_target(target: LyricCue, cue: LyricCue, cfg: GroupingThresholds) -> None:
    """Merge ``cue`` metadata, text, timing, and words into ``target`` in-place."""
    target_dur = max(0, target.end_ms - target.start_ms)
    cue_dur = max(0, cue.end_ms - cue.start_ms)
    target_compact = re.sub(r"\s+", "", target.text.strip().lower())
    cue_compact = re.sub(r"\s+", "", cue.text.strip().lower())
    prefer_longer_superset = (
        bool(target_compact)
        and len(cue_compact) > len(target_compact)
        and target_compact in cue_compact
        and cue.confidence >= target.confidence - 0.10
    )
    avoid_shorter_substring = (
        bool(cue_compact)
        and len(cue_compact) < len(target_compact)
        and cue_compact in target_compact
        and target.confidence >= cue.confidence - 0.10
    )
    prefer_longer_stable = (
        target_dur <= cfg.fade_max_dur_ms < cue_dur
        and len(cue.text.strip()) >= len(target.text.strip())
    )
    avoid_shorter_fade = (
        cue_dur <= cfg.fade_max_dur_ms < target_dur
        and len(cue.text.strip()) < len(target.text.strip())
    )
    if prefer_longer_superset or prefer_longer_stable or (
        not avoid_shorter_substring
        and not avoid_shorter_fade
        and (
            cue.confidence > target.confidence
            or (
                len(cue.text) >= len(target.text) + cfg.upgrade_min_extra_chars
                and cue.confidence >= target.confidence - cfg.upgrade_max_conf_drop
            )
        )
    ):
        target.text = cue.text
        target.raw_text = cue.raw_text
        target.confidence = cue.confidence
        if cue.ocr_confidence is not None:
            target.ocr_confidence = cue.ocr_confidence
        if cue.text_quality is not None:
            target.text_quality = cue.text_quality
        if cue.text_source:
            target.text_source = cue.text_source
        target.bbox = cue.bbox
        target.x_center = cue.x_center
        target.y_center = cue.y_center
        target.correction = cue.correction

    target.source_track_ids = sorted(
        set(target.source_track_ids + cue.source_track_ids), key=_track_sort_key
    )
    target.source_segment_ids = sorted(
        set(target.source_segment_ids + cue.source_segment_ids), key=_track_sort_key
    )
    target.qa_flags = list(dict.fromkeys(list(target.qa_flags) + list(cue.qa_flags)))
    target.review_reasons = list(dict.fromkeys(list(target.review_reasons) + list(cue.review_reasons)))
    target.review_required = target.review_required or cue.review_required
    target.end_ms = max(target.end_ms, cue.end_ms)
    if target.layer_id is None and cue.layer_id is not None:
        target.layer_id = cue.layer_id
    if (not target.lang or target.lang == "und") and cue.lang and cue.lang != "und":
        target.lang = cue.lang
    if cue.words:
        target.words = _merge_cue_words(target.words, cue.words)


def _merge_duplicate_cues_pass(
    cues: list[LyricCue],
    asr_transcript: Any,
    cfg: GroupingThresholds,
    *,
    sample_interval_ms: int = 0,
    max_gap_ms: int | None = None,
) -> list[LyricCue]:
    sorted_cues = sorted(cues, key=_cue_sort_key)
    merged: list[LyricCue] = []
    merged_by_layer: dict[Any, list[LyricCue]] = defaultdict(list)

    for cue in sorted_cues:
        # Collect candidate layer buckets that can legally merge with cue.
        if cue.layer_id is None:
            candidate_lids = list(merged_by_layer.keys())
        else:
            candidate_lids = [cue.layer_id]
            if None in merged_by_layer:
                candidate_lids.append(None)

        # Single O(len(bucket)) backward pass per candidate layer computes intervening
        # dissimilar-cue flags in O(N^2) overall time instead of O(N^3).
        intervening_by_id: dict[int, bool] = {}
        for lid in candidate_lids:
            layer_cues = merged_by_layer.get(lid)
            if not layer_cues:
                continue
            max_dissimilar_start = -1
            for existing in reversed(layer_cues):
                intervening_by_id[id(existing)] = max_dissimilar_start > existing.start_ms
                y_close = abs(existing.y_center - cue.y_center) <= cfg.dedupe_max_y_diff
                same_voice_band = y_close and (
                    abs(existing.y_center - cue.y_center) >= cfg.same_y_band_tolerance
                    or _horizontally_related_same_y(existing, cue)
                )
                if (
                    same_voice_band
                    and existing.start_ms < cue.start_ms
                    and string_similarity(existing.text, cue.text) < cfg.dedupe_text_similarity
                ):
                    if existing.start_ms > max_dissimilar_start:
                        max_dissimilar_start = existing.start_ms

        matched_target: LyricCue | None = None
        for existing in reversed(merged):
            if id(existing) not in intervening_by_id:
                continue
            if max_gap_ms is not None and (cue.start_ms - existing.end_ms) > max_gap_ms:
                continue
            if _should_merge_duplicate_cue(
                existing,
                cue,
                asr_transcript,
                cfg,
                has_intervening_same_layer_cue=intervening_by_id[id(existing)],
                sample_interval_ms=sample_interval_ms,
            ):
                matched_target = existing
                break
        if matched_target is not None:
            prev_lid = matched_target.layer_id
            _merge_cue_into_target(matched_target, cue, cfg)
            if matched_target.layer_id != prev_lid:
                merged_by_layer[prev_lid].remove(matched_target)
                merged_by_layer[matched_target.layer_id].append(matched_target)
                merged_by_layer[matched_target.layer_id].sort(key=_cue_sort_key)
        else:
            merged.append(cue)
            merged_by_layer[cue.layer_id].append(cue)

    return merged


def dedupe_and_group(
    cues: list[LyricCue],
    *,
    asr_transcript: Any = None,
    primary_layer_cues: list[LyricCue] | None = None,
    thresholds: GroupingThresholds | None = None,
    sample_interval_ms: int = 0,
) -> list[LyricCue]:
    """Deduplicate repeated OCR cues within each layer, resolve multiline cues, and clamp overlaps."""
    if not cues:
        return []

    cfg = thresholds or DEFAULT_GROUPING_THRESHOLDS
    for cue in cues:
        cue.start_ms = max(0, cue.start_ms)

    cues = _join_horizontal_fragments_in_layers(cues, cfg)
    merged = _merge_duplicate_cues_pass(
        cues,
        asr_transcript,
        cfg,
        sample_interval_ms=sample_interval_ms,
    )
    before_multiline = len(merged)
    merged = resolve_simultaneous_multiline_cues(
        merged,
        asr_transcript=asr_transcript,
        primary_layer_cues=primary_layer_cues,
        thresholds=cfg,
    )
    # If simultaneous same-Y horizontal fragments were joined into full lines, run one
    # more duplicate-merge pass so the newly assembled line merges with adjacent full cues.
    if len(merged) < before_multiline:
        merged = _merge_duplicate_cues_pass(
            merged,
            asr_transcript,
            cfg,
            sample_interval_ms=sample_interval_ms,
        )

    by_layer: dict[Any, list[LyricCue]] = defaultdict(list)
    for cue in merged:
        by_layer[cue.layer_id].append(cue)
    for lcues in by_layer.values():
        lcues_sorted = sorted(lcues, key=lambda c: (c.start_ms, c.end_ms))
        for idx in range(len(lcues_sorted) - 1):
            curr, next_cue = lcues_sorted[idx], lcues_sorted[idx + 1]
            if next_cue.start_ms > curr.start_ms and curr.end_ms > next_cue.start_ms:
                end_ms = next_cue.start_ms
                if curr.words and not all(
                    _word_timing_fits_span(word, curr.start_ms, end_ms) for word in curr.words
                ):
                    curr.words = []
                    curr.qa_flags = [flag for flag in curr.qa_flags if flag not in {"asr_aligned", "asr_word_aligned"}]
                curr.end_ms = end_ms

    return sorted(merged, key=_cue_sort_key)
