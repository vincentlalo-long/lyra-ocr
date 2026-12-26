"""Layer-level consolidation: duplicate band merging, bilingual separation, and cross-layer sharing."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any

from lyra_ocr.audio.vad import vocal_active_ratio
from lyra_ocr.classify import is_boundary_distractor_text, is_credit_or_staff_text
from lyra_ocr.config import DEFAULT_GROUPING_THRESHOLDS, GroupingThresholds
from lyra_ocr.lang import (
    detect_line_lang,
    get_lang_lm,
    predict_layer_lang,
    predict_line_lang,
    romaji_score,
    vote_layer_lang,
)
from lyra_ocr.lang_lm import TARGET_LATIN_LANGS, compute_script_stats, normalize_latin_for_lm
from lyra_ocr.lyric.models import LyricCue, _word_timing_fits_span
from lyra_ocr.track import string_similarity

__all__ = [
    "consolidate_language_layers",
    "merge_duplicate_layers",
    "share_solitary_cross_layer_cues",
    "synchronize_parallel_layer_timestamps",
]


def _track_sort_key(tid: Any) -> tuple[int, int | str]:
    s = str(tid)
    return (0, int(s)) if s.isdigit() else (1, s)


def _cue_sort_key(cue: LyricCue) -> tuple[int, float, tuple[int, int | str]]:
    first_tid = _track_sort_key(cue.source_track_ids[0]) if cue.source_track_ids else (0, -1)
    return (cue.start_ms, cue.y_center, first_tid)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _texts_match(
    a: str,
    b: str,
    thresholds: GroupingThresholds = DEFAULT_GROUPING_THRESHOLDS,
) -> bool:
    if a == b:
        return True
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    # OCR often drops the tail of a line on one of two duplicate bands.
    if len(shorter) >= thresholds.substring_match_min_len and shorter in longer:
        return True
    return string_similarity(a, b) >= thresholds.layer_text_similarity


def _text_in(
    texts: list[str],
    needle: str,
    thresholds: GroupingThresholds = DEFAULT_GROUPING_THRESHOLDS,
) -> bool:
    return any(_texts_match(needle, t, thresholds) for t in texts)


def _layer_lang(cues: list[LyricCue]) -> str:
    counts = Counter(c.lang for c in cues if c.lang and c.lang != "und")
    return counts.most_common(1)[0][0] if counts else "und"


def _group_by_layer(cues: list[LyricCue]) -> dict[Any, list[LyricCue]]:
    by_layer: dict[Any, list[LyricCue]] = defaultdict(list)
    for cue in cues:
        if cue.layer_id is not None:
            by_layer[cue.layer_id].append(cue)
    return by_layer


def merge_duplicate_layers(
    cues: list[LyricCue],
    *,
    min_containment: float | None = None,
    max_y_gap: float | None = None,
    thresholds: GroupingThresholds | None = None,
) -> list[LyricCue]:
    """Collapse spatial bands rendering the same lyric stream into one layer before export."""
    if not cues:
        return []

    cfg = thresholds or DEFAULT_GROUPING_THRESHOLDS
    eff_min_containment = cfg.duplicate_min_containment if min_containment is None else min_containment
    eff_max_y_gap = cfg.duplicate_max_y_gap if max_y_gap is None else max_y_gap

    by_layer = _group_by_layer(cues)
    layer_ids = list(by_layer.keys())
    if len(layer_ids) < 2:
        return cues

    profiles: dict[Any, dict[str, Any]] = {}
    for lid, lcues in by_layer.items():
        texts: list[str] = []
        for cue in lcues:
            norm = _normalize_text(cue.text)
            if norm and norm not in texts:
                texts.append(norm)
        profiles[lid] = {
            "texts": texts,
            "lang": _layer_lang(lcues),
            "y": sum(c.y_center for c in lcues) / len(lcues),
        }

    parent = {lid: lid for lid in layer_ids}

    def find(lid: Any) -> Any:
        while parent[lid] != lid:
            parent[lid] = parent[parent[lid]]
            lid = parent[lid]
        return lid

    for i, a in enumerate(layer_ids):
        for b in layer_ids[i + 1 :]:
            pa, pb = profiles[a], profiles[b]
            if not pa["texts"] or not pb["texts"]:
                continue
            if (
                pa["lang"] != pb["lang"]
                and pa["lang"] not in ("und", "und-Latn")
                and pb["lang"] not in ("und", "und-Latn")
            ):
                continue
            if abs(pa["y"] - pb["y"]) > eff_max_y_gap:
                continue
            smaller, larger = (pa, pb) if len(pa["texts"]) <= len(pb["texts"]) else (pb, pa)
            matched = sum(1 for t in smaller["texts"] if _text_in(larger["texts"], t, cfg))
            if matched / len(smaller["texts"]) >= eff_min_containment:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

    components: dict[Any, list[Any]] = defaultdict(list)
    for lid in layer_ids:
        components[find(lid)].append(lid)

    dropped: set[int] = set()
    for members in components.values():
        if len(members) < 2:
            continue
        keeper = max(
            members,
            key=lambda lid: (len(profiles[lid]["texts"]), len(by_layer[lid]), -profiles[lid]["y"]),
        )
        keeper_cues = by_layer[keeper]
        keeper_lang = profiles[keeper]["lang"]
        for lid in members:
            if lid == keeper:
                continue
            for cue in by_layer[lid]:
                norm = _normalize_text(cue.text)
                if norm and any(
                    _padded_overlap(cue, kc, 1500) and _texts_match(norm, _normalize_text(kc.text), cfg)
                    for kc in keeper_cues
                ):
                    dropped.add(id(cue))
                    continue
                cue.layer_id = keeper
                if not cue.lang or cue.lang == "und":
                    cue.lang = keeper_lang

    return [c for c in cues if id(c) not in dropped] if dropped else cues


def _layer_token_share(lcues: list[LyricCue], target_lang: str) -> float:
    """Estimate mean per-token language share across a layer via the char n-gram LM."""
    if not lcues:
        return 0.0
    lm = get_lang_lm()
    return sum(lm.token_lang_share(cue.text, target_lang) for cue in lcues) / len(lcues)


def _layer_spanish_rate(lcues: list[LyricCue]) -> float:
    """Estimate Spanish lexical share across a layer's cues via the char n-gram LM."""
    return _layer_token_share(lcues, "es")


def _detect_parallel_bilingual_langs(
    dom_cues: list[LyricCue],
    sec_cues: list[LyricCue],
    dom_y: float,
    sec_y: float,
    overlap_ratio: float,
    thresholds: GroupingThresholds = DEFAULT_GROUPING_THRESHOLDS,
) -> tuple[str, str] | None:
    """Return distinct (dom_lang, sec_lang) when two overlapping bands are bilingual streams."""
    if (
        overlap_ratio < thresholds.bilingual_min_overlap_ratio
        or len(dom_cues) < thresholds.bilingual_min_cues
        or len(sec_cues) < thresholds.bilingual_min_cues
    ):
        return None
    min_len = min(len(dom_cues), len(sec_cues))
    max_len = max(len(dom_cues), len(sec_cues))
    if (
        min_len / max_len < thresholds.bilingual_min_len_ratio
        or abs(sec_y - dom_y) < thresholds.bilingual_min_y_separation
    ):
        return None

    ratio = thresholds.bilingual_dominant_ratio
    min_ro = thresholds.bilingual_min_romaji_score
    min_es = thresholds.bilingual_min_spanish_rate

    dom_pred = predict_layer_lang([c.text for c in dom_cues])
    sec_pred = predict_layer_lang([c.text for c in sec_cues])
    if (
        dom_pred.lang not in ("", "und", "und-Latn")
        and sec_pred.lang not in ("", "und", "und-Latn")
        and dom_pred.lang != sec_pred.lang
    ):
        def _is_dominant(target_cues: list[LyricCue], other_cues: list[LyricCue], pred: Any) -> bool:
            if pred.lang in TARGET_LATIN_LANGS:
                own_share = _layer_token_share(target_cues, pred.lang)
                other_share = _layer_token_share(other_cues, pred.lang)
                return own_share >= min_es and own_share >= ratio * other_share
            return float(pred.probs.get(pred.lang, 0.0)) >= 0.70

        if _is_dominant(dom_cues, sec_cues, dom_pred) and _is_dominant(sec_cues, dom_cues, sec_pred):
            return (dom_pred.lang, sec_pred.lang)

    # Legacy Romaji/Spanish ratio fallback when generic LM pooling is inconclusive
    # (e.g. noisy OCR returning und-Latn or collapsing both layers to 'en').
    dom_ro = max(
        sum(romaji_score(c.text) for c in dom_cues) / len(dom_cues),
        _layer_token_share(dom_cues, "ja-Latn"),
    )
    sec_ro = max(
        sum(romaji_score(c.text) for c in sec_cues) / len(sec_cues),
        _layer_token_share(sec_cues, "ja-Latn"),
    )
    dom_es = _layer_spanish_rate(dom_cues)
    sec_es = _layer_spanish_rate(sec_cues)

    if dom_ro >= min_ro and dom_ro >= ratio * sec_ro:
        other_lang = "es" if (sec_es >= min_es and sec_es >= ratio * dom_es) else "en"
        return ("ja-Latn", other_lang)
    if sec_ro >= min_ro and sec_ro >= ratio * dom_ro:
        other_lang = "es" if (dom_es >= min_es and dom_es >= ratio * sec_es) else "en"
        return (other_lang, "ja-Latn")
    if dom_es >= min_es and dom_es >= ratio * sec_es:
        return ("es", "en")
    if sec_es >= min_es and sec_es >= ratio * dom_es:
        return ("en", "es")
    return None


def _revote_layer_languages(by_layer: dict[Any, list[LyricCue]]) -> dict[str, list[Any]]:
    """Re-vote each layer's language from fresh line detection without downgrading non-English layers."""
    layers_by_lang: dict[str, list[Any]] = defaultdict(list)
    for lid, lcues in by_layer.items():
        stored_lang = _layer_lang(lcues)
        texts = [c.text for c in lcues if c.text and c.text.strip()]
        pred = predict_layer_lang(texts) if texts else None
        fresh_lang = (
            pred.lang
            if pred is not None
            else vote_layer_lang([detect_line_lang(c.text) for c in lcues])
        )
        if fresh_lang == "und":
            lang = stored_lang
        elif fresh_lang == "zh" and stored_lang == "ja":
            lang = "ja"
        elif fresh_lang in ("en", "und-Latn") and stored_lang not in ("und", "en", "und-Latn"):
            # 'en' and 'und-Latn' are generic Latin fallbacks; preserve already-classified non-English layers.
            lang = stored_lang
        elif (
            fresh_lang == "und-Latn"
            and stored_lang == "en"
            and pred is not None
            and pred.probs.get("und-Latn", 1.0) < 0.25
            and pred.probs.get("en", 0.0) >= 0.25
        ):
            # In-domain low-margin ambiguity (not true OOD): keep stored 'en' to avoid splitting layers.
            lang = stored_lang
        else:
            lang = fresh_lang
        if lang != "und" and lang != stored_lang:
            for cue in lcues:
                if (
                    lang in ("ja", "zh", "ko", "vi")
                    and cue.lang == "en"
                    and detect_line_lang(cue.text) == "en"
                ):
                    continue
                cue.lang = lang
        layers_by_lang[lang].append(lid)
    return layers_by_lang


def _merge_or_filter_secondary_layer(
    dominant_lid: Any,
    dom_cues: list[LyricCue],
    sec_cues: list[LyricCue],
    lang: str,
    eff_overlap_threshold: float,
    cfg: GroupingThresholds,
    dropped_cues: set[int],
) -> None:
    """Separate parallel bilingual layers, merge complementary ad-libs, or filter noisy overlays."""
    n_overlapping = sum(
        1
        for sc in sec_cues
        if any(
            max(sc.start_ms, dc.start_ms) < min(sc.end_ms, dc.end_ms) - cfg.consolidate_overlap_margin_ms
            for dc in dom_cues
        )
    )
    overlap_ratio = n_overlapping / len(sec_cues)
    sec_y = sum(c.y_center for c in sec_cues) / len(sec_cues)
    dom_y = sum(c.y_center for c in dom_cues) / len(dom_cues)

    bilingual_langs = _detect_parallel_bilingual_langs(
        dom_cues, sec_cues, dom_y, sec_y, overlap_ratio, cfg
    )
    if bilingual_langs is not None:
        dom_lang, sec_lang = bilingual_langs
        for dc in dom_cues:
            dc.lang = dom_lang
        for sc in sec_cues:
            sc.lang = sec_lang
        return

    if overlap_ratio <= eff_overlap_threshold:
        has_lockstep_cue = any(
            "multilingual_lockstep_verified" in (sc.qa_flags or ()) for sc in sec_cues
        )
        if (
            not has_lockstep_cue
            and len(sec_cues) == 1
            and abs(sec_y - dom_y) > 0.35
        ):
            for sc in sec_cues:
                dropped_cues.add(id(sc))
            return
        for sc in sec_cues:
            sc.layer_id = dominant_lid
            sc.lang = lang
        dom_cues.extend(sec_cues)
        return

    orig_dom_cues = list(dom_cues)
    sec_x = sum(c.x_center for c in sec_cues) / len(sec_cues)
    is_companion_band = (
        cfg.companion_band_y_min <= abs(sec_y - dom_y) <= cfg.companion_band_y_max
        and cfg.companion_band_x_min <= sec_x <= cfg.companion_band_x_max
    )
    for sc in sec_cues:
        norm = _normalize_text(sc.text)
        overlapping_doms = [
            dc
            for dc in orig_dom_cues
            if max(sc.start_ms, dc.start_ms) < min(sc.end_ms, dc.end_ms) - cfg.consolidate_overlap_margin_ms
        ]
        sc_overlaps_dom = bool(overlapping_doms)
        is_lockstep_verified = "multilingual_lockstep_verified" in (sc.qa_flags or ())
        if is_lockstep_verified:
            if norm and any(_texts_match(norm, _normalize_text(dc.text), cfg) for dc in overlapping_doms):
                dropped_cues.add(id(sc))
            else:
                sc.layer_id = dominant_lid
                sc.lang = lang
                dom_cues.append(sc)
            continue

        sc_detected_lang = detect_line_lang(sc.text)
        is_gap_filler = (
            not sc_overlaps_dom
            and (
                sc_detected_lang in (lang, "en", "und", "und-Latn")
                or (lang == "ja" and sc_detected_lang == "zh")
            )
            and abs(sc.y_center - dom_y) <= cfg.gap_cue_max_y_diff
        )
        if is_gap_filler:
            sc.layer_id = dominant_lid
            sc.lang = lang
            dom_cues.append(sc)
        elif norm and any(
            _padded_overlap(sc, dc, 1500) and _texts_match(norm, _normalize_text(dc.text), cfg)
            for dc in dom_cues
        ):
            dropped_cues.add(id(sc))
        elif (not is_companion_band) and (
            len(sec_cues) < cfg.noisy_layer_min_dom_ratio * len(orig_dom_cues)
            or len(sec_cues) < cfg.noisy_layer_min_cues
        ):
            dropped_cues.add(id(sc))
        else:
            sc.layer_id = dominant_lid
            sc.lang = lang
            dom_cues.append(sc)


def consolidate_language_layers(
    cues: list[LyricCue],
    *,
    overlap_threshold: float | None = None,
    asr_transcript: Any = None,
    thresholds: GroupingThresholds | None = None,
    resolve_multiline: bool = True,
) -> list[LyricCue]:
    """Consolidate layers so each distinct language keeps one primary stream unless parallel bilingual."""
    if not cues:
        return []

    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    cfg = thresholds or DEFAULT_GROUPING_THRESHOLDS
    eff_overlap_threshold = (
        cfg.consolidate_overlap_threshold if overlap_threshold is None else overlap_threshold
    )
    cues = merge_duplicate_layers(cues, thresholds=cfg)

    by_layer = _group_by_layer(cues)
    if len(by_layer) < 2:
        if resolve_multiline:
            return resolve_simultaneous_multiline_cues(cues, asr_transcript=asr_transcript, thresholds=cfg)
        return sorted(cues, key=lambda c: (c.start_ms, c.end_ms))

    layers_by_lang = _revote_layer_languages(by_layer)
    dropped_cues: set[int] = set()

    for lang, lids in layers_by_lang.items():
        if len(lids) < 2 or lang == "und":
            continue
        sorted_lids = sorted(lids, key=lambda lid: len(by_layer[lid]), reverse=True)
        dominant_lid = sorted_lids[0]
        dom_cues = by_layer[dominant_lid]
        for sec_lid in sorted_lids[1:]:
            sec_cues = by_layer[sec_lid]
            if sec_cues:
                cur_dom_lang = _layer_lang(dom_cues) or lang
                _merge_or_filter_secondary_layer(
                    dominant_lid, dom_cues, sec_cues, cur_dom_lang, eff_overlap_threshold, cfg, dropped_cues
                )

    if dropped_cues:
        cues = [c for c in cues if id(c) not in dropped_cues]

    if resolve_multiline:
        cues = resolve_simultaneous_multiline_cues(cues, asr_transcript=asr_transcript, thresholds=cfg)
    cues.sort(key=lambda c: (c.start_ms, c.end_ms))
    return cues


def _padded_overlap(a: LyricCue, b: LyricCue, pad: int) -> bool:
    return a.start_ms < (b.end_ms + pad) and a.end_ms > (b.start_ms - pad)


def share_solitary_cross_layer_cues(
    cues: list[LyricCue],
    *,
    min_gap_ms: int | None = None,
    min_cue_dur_ms: int | None = None,
    thresholds: GroupingThresholds | None = None,
    vocal_profile: Any = None,
    title: str = "",
    artist: str = "",
    channel: str = "",
) -> list[LyricCue]:
    """Clone shared confident-language hooks into missing gaps of other major layers, preserving detected lang."""
    if not cues:
        return []

    cfg = thresholds or DEFAULT_GROUPING_THRESHOLDS
    eff_min_gap_ms = cfg.share_min_gap_ms if min_gap_ms is None else min_gap_ms
    eff_min_cue_dur_ms = cfg.share_min_cue_dur_ms if min_cue_dur_ms is None else min_cue_dur_ms

    by_layer = _group_by_layer(cues)
    if len(by_layer) < 2:
        return cues

    max_count = max(len(lc) for lc in by_layer.values())
    major_lids = [
        lid for lid, lc in by_layer.items()
        if len(lc) >= cfg.share_major_layer_min_cues
        or (len(lc) >= cfg.share_major_layer_min_small_cues and len(lc) >= cfg.share_major_layer_min_ratio * max_count)
    ]
    if len(major_lids) < 2:
        return cues

    pad, slack = cfg.share_solitary_pad_ms, cfg.share_neighbor_slack_ms
    added: list[LyricCue] = []

    def _substantive_overlap(a: LyricCue, b: LyricCue) -> bool:
        ov = min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms)
        return ov > 200

    for src_lid in major_lids:
        for cue in by_layer[src_lid]:
            if (
                (cue.end_ms - cue.start_ms) < eff_min_cue_dur_ms
                or "cross_layer_inherited" in cue.qa_flags
                or "asr_unvoiced" in cue.qa_flags
                or is_credit_or_staff_text(cue.text)
            ):
                continue
            cue_lang_pred = predict_line_lang(cue.text)
            cue_share_lang = cue_lang_pred.lang
            if cue_share_lang in ("", "und", "und-Latn"):
                cue_share_lang = detect_line_lang(cue.text)
            if cue_share_lang in ("", "und", "und-Latn"):
                continue

            # Count major layers showing this hook's language at this timestamp.
            # Two valid sharing modes:
            # 1) Solitary hook: NO other major layer has a different-language cue
            #    overlapping here. Native-language solitary hooks share only for 'en'
            #    (so untranslated native lines are not cloned across OCR misses);
            #    foreign-language hooks inside another layer's spatial band (e.g. an
            #    English hook in ja-Latn or a Spanish hook in ja) require intrinsic
            #    confidence, length floor, and vocal activity.
            # 2) Parallel shared hook: >= 2 major layers already render the SAME lyric
            #    (e.g., EN + JA-Latn or JA + JA-Latn), even if a translation layer
            #    renders another language at that timestamp.
            present_layers = {src_lid}
            matching_shared_layers = {src_lid}
            has_other_lang_overlap = False
            for lid in major_lids:
                if lid == src_lid:
                    continue
                for oc in by_layer[lid]:
                    if _padded_overlap(oc, cue, pad):
                        oc_matches_lang = detect_line_lang(oc.text) == cue_share_lang
                        if oc_matches_lang and (
                            oc.lang == cue_share_lang or string_similarity(oc.text, cue.text) >= 0.80
                        ):
                            present_layers.add(lid)
                            if string_similarity(oc.text, cue.text) >= 0.80:
                                matching_shared_layers.add(lid)
                        else:
                            has_other_lang_overlap = True
                            if _substantive_overlap(oc, cue):
                                present_layers.add(lid)
            is_parallel_shared = len(matching_shared_layers) >= 2
            if not is_parallel_shared:
                if has_other_lang_overlap:
                    continue
                is_native_layer_lang = (
                    cue.lang == cue_share_lang
                    # Pure-Kanji lines (0 Kana) are classified as 'zh' by script rules,
                    # so treat them as native inside a 'ja' layer unless parallel-shared.
                    or (cue.lang == "ja" and cue_share_lang == "zh")
                )
                if is_native_layer_lang and cue_share_lang != "en":
                    continue
                if not is_native_layer_lang:
                    if cue_share_lang in ("ja", "zh", "ko"):
                        st = compute_script_stats(cue.text)
                        script_chars = (
                            (st.kana + st.cjk)
                            if cue_share_lang == "ja"
                            else st.cjk
                            if cue_share_lang == "zh"
                            else st.hangul
                        )
                        if cue_lang_pred.source != "script" or script_chars < 4:
                            continue
                    else:
                        lang_prob = float(cue_lang_pred.probs.get(cue_share_lang, 0.0))
                        n_words = len(normalize_latin_for_lm(cue.text).split())
                        if (
                            lang_prob < cfg.share_non_en_layer_min_en_prob
                            or n_words < cfg.share_non_en_layer_min_words
                        ):
                            continue
                    if (
                        vocal_profile is not None
                        and vocal_active_ratio(vocal_profile, cue.start_ms, cue.end_ms)
                        < cfg.share_min_vocal_ratio
                    ):
                        continue
            n_present_layers = len(matching_shared_layers) if is_parallel_shared else len(present_layers)

            for dst_lid in major_lids:
                if dst_lid in present_layers:
                    continue
                dst_cues = by_layer[dst_lid]
                overlap_fn = _substantive_overlap if is_parallel_shared else (lambda a, b: _padded_overlap(a, b, pad))
                if any(overlap_fn(dc, cue) for dc in dst_cues):
                    continue
                if any(ac.layer_id == dst_lid and _padded_overlap(ac, cue, pad) for ac in added):
                    continue

                prev_ends = [dc.end_ms for dc in dst_cues if dc.end_ms <= cue.start_ms + slack]
                next_starts = [dc.start_ms for dc in dst_cues if dc.start_ms >= cue.end_ms - slack]
                is_edge_gap = (not prev_ends) or (not next_starts)
                if is_edge_gap:
                    if len(major_lids) >= 3:
                        if n_present_layers < 2:
                            continue
                    else:
                        if is_boundary_distractor_text(
                            cue.text,
                            title=title,
                            artist=artist,
                            channel=channel,
                            in_lyric_layer=True,
                        ):
                            continue
                        if (
                            vocal_profile is not None
                            and vocal_active_ratio(vocal_profile, cue.start_ms, cue.end_ms)
                            < cfg.share_min_vocal_ratio
                        ):
                            continue
                else:
                    left_bound = max(prev_ends)
                    right_bound = min(next_starts)
                    if (right_bound - left_bound) < eff_min_gap_ms:
                        continue

                added.append(
                    replace(
                        cue,
                        source_track_ids=list(cue.source_track_ids),
                        source_segment_ids=list(cue.source_segment_ids),
                        bbox=list(cue.bbox),
                        qa_flags=list(cue.qa_flags) + ["cross_layer_inherited"],
                        review_reasons=list(cue.review_reasons),
                        words=[dict(w) for w in cue.words],
                        layer_id=dst_lid,
                        lang=cue_share_lang,
                    )
                )

    if not added:
        return cues
    combined = list(cues) + added
    combined.sort(key=_cue_sort_key)
    return combined


def synchronize_parallel_layer_timestamps(
    cues: list[LyricCue],
    *,
    max_delta_ms: int = 3000,
    min_overlap_ratio: float = 0.35,
    preferred_lang: str | None = None,
    allow_word_realign: bool = False,
) -> list[LyricCue]:
    """Snap strictly 1-to-1 parallel cues across layers to a shared timestamp.

    Uses unique mutual temporal overlap between distinct layers to form connected
    components. Only components with at most 1 cue per layer and at least 2 cues
    total are synchronized, so 1-to-many or asymmetric cues stay untouched.
    For 3+ layers, snaps to the exact median start_ms/end_ms; for 2 layers,
    prefers ``preferred_lang`` when present, otherwise uses the earlier start_ms.
    """
    if not cues:
        return cues

    by_layer: dict[Any, list[int]] = defaultdict(list)
    for idx, cue in enumerate(cues):
        if cue.layer_id is not None:
            by_layer[cue.layer_id].append(idx)

    layer_ids = list(by_layer.keys())
    if len(layer_ids) < 2:
        return cues

    for lid in layer_ids:
        by_layer[lid].sort(key=lambda i: (cues[i].start_ms, cues[i].end_ms, i))

    def _pick_target_span(result: list[LyricCue], group: list[int], pref: str) -> tuple[int, int]:
        # Text-matched vocal evidence takes precedence over a visual translation.
        anchors = [result[i] for i in group if result[i].timing_source in ("asr", "asr_vocal")]
        if len(anchors) == 1:
            return anchors[0].start_ms, anchors[0].end_ms
        if pref:
            pref_matches = [
                i for i in group if (result[i].lang or "").lower() == pref
            ]
            if len(pref_matches) == 1:
                anchor = result[pref_matches[0]]
                return anchor.start_ms, max(anchor.start_ms + 300, anchor.end_ms)
        starts = sorted(result[i].start_ms for i in group)
        ends = sorted(result[i].end_ms for i in group)
        if len(group) >= 3:
            target_start = starts[len(starts) // 2]
            target_end = ends[len(ends) // 2]
        else:
            target_start = starts[0]
            target_end = max(target_start + 300, ends[0])
        return target_start, max(target_start + 300, target_end)

    # Build neighbor index map for monotonic ordering safety checks
    neighbors: dict[int, tuple[int | None, int | None]] = {}
    for lid in layer_ids:
        idxs = by_layer[lid]
        for pos, idx in enumerate(idxs):
            prev_idx = idxs[pos - 1] if pos > 0 else None
            next_idx = idxs[pos + 1] if pos + 1 < len(idxs) else None
            neighbors[idx] = (prev_idx, next_idx)

    def _overlaps(i: int, j: int) -> bool:
        a = cues[i]
        b = cues[j]
        if abs(a.start_ms - b.start_ms) > max_delta_ms:
            return False
        overlap = min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms)
        if overlap <= 0:
            return False
        min_dur = max(1, min(a.end_ms - a.start_ms, b.end_ms - b.start_ms))
        return overlap / min_dur >= min_overlap_ratio

    # A one-to-many overlap is ambiguous even when one match is longer.
    unique_match: dict[tuple[int, Any], int] = {}
    for pos, lid_a in enumerate(layer_ids):
        for lid_b in layer_ids[pos + 1:]:
            matches: dict[int, list[int]] = defaultdict(list)
            for i in by_layer[lid_a]:
                for j in by_layer[lid_b]:
                    if _overlaps(i, j):
                        matches[i].append(j)
                        matches[j].append(i)
            for i, candidates in matches.items():
                if len(candidates) == 1:
                    j = candidates[0]
                    unique_match[i, cues[j].layer_id] = j

    # Union-Find over mutual unique matches only
    parent = {i: i for i in range(len(cues))}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for (i, lid_b), j in unique_match.items():
        lid_a = cues[i].layer_id
        if unique_match.get((j, lid_a)) == i:
            union(i, j)

    components: dict[int, list[int]] = defaultdict(list)
    for lid in layer_ids:
        for i in by_layer[lid]:
            components[find(i)].append(i)

    # Filter strictly 1-to-1 components and sort chronologically
    valid_comps: list[list[int]] = []
    for comp in components.values():
        if len(comp) < 2:
            continue
        seen_layers = {cues[i].layer_id for i in comp}
        if len(seen_layers) != len(comp):
            continue
        # A chain A-B-C does not imply that A and C describe the same line.
        if any(unique_match.get((i, cues[j].layer_id)) != j for i in comp for j in comp if i != j):
            continue
        valid_comps.append(comp)

    valid_comps.sort(key=lambda comp: min(cues[i].start_ms for i in comp))

    pref = (preferred_lang or "").strip().lower()
    if pref == "auto":
        pref = ""

    result = [c for c in cues]
    for comp in valid_comps:
        target_start, target_end = _pick_target_span(result, comp, pref)

        # Ensure snapping does not invert order with neighbors in any layer
        safe = True
        for i in comp:
            if not allow_word_realign and any(
                not _word_timing_fits_span(w, target_start, target_end) for w in result[i].words
            ):
                safe = False
                break
            prev_idx, next_idx = neighbors.get(i, (None, None))
            if prev_idx is not None and result[prev_idx].end_ms > target_start:
                safe = False
                break
            if next_idx is not None and result[next_idx].start_ms < target_end:
                safe = False
                break
        if not safe:
            continue

        for i in comp:
            c = result[i]
            if c.start_ms != target_start or c.end_ms != target_end:
                words_ok = all(
                    _word_timing_fits_span(w, target_start, target_end) for w in c.words
                )
                new_words = c.words if words_ok else []
                new_flags = (
                    c.qa_flags
                    if words_ok
                    else [f for f in c.qa_flags if f != "asr_word_aligned"]
                )
                result[i] = replace(
                    c,
                    start_ms=target_start,
                    end_ms=target_end,
                    words=new_words,
                    qa_flags=new_flags,
                    timing_source="cross_layer",
                    timing={**c.timing, "before_sync_ms": c.start_ms, "before_sync_end_ms": c.end_ms},
                )

    result.sort(key=_cue_sort_key)
    return result
