from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from lyra_ocr.audio import (
    ASRTranscript,
    align_cues_with_audio,
    align_cues_words_with_asr,
    asr_to_reference_bundle,
    asr_vocal_gate_score,
    compute_vocal_activity_profile,
    load_asr_transcript,
    transcribe_audio_words,
    vocal_active_ratio,
)
from lyra_ocr.audio.asr import (
    is_asr_compatible_layer,
    load_cached_asr_language,
    resolve_vocal_language,
)
from lyra_ocr.audio.extract import extract_audio_for_vad_and_asr
from lyra_ocr.classify import (
    HARD_REJECT_QA_FLAGS,
    is_boundary_distractor_text,
    is_split_title_fragment,
    matches_supplementary_keyword,
)
from lyra_ocr.config import (
    DEFAULT_ASR_ALIGNMENT_THRESHOLDS,
    DEFAULT_CLASSIFICATION_THRESHOLDS,
    DEFAULT_GROUPING_THRESHOLDS,
    ASRAlignmentThresholds,
    ClassificationThresholds,
    GroupingThresholds,
)
from lyra_ocr.lang import detect_line_lang, get_language_profile, vote_layer_lang
from lyra_ocr.layers import refresh_dict_tracks_layers
from lyra_ocr.ml_layers import (
    reclassify_dict_tracks_after_ml_layers,
    refresh_dict_tracks_layers_ml,
)
from lyra_ocr.lyric.event_graph import verify_multilingual_lyric_events
from lyra_ocr.lyric.export import write_cues_json, write_lrc_layers
from lyra_ocr.lyric.grouping import (
    _merge_duplicate_cues_pass,
    consolidate_language_layers,
    dedupe_and_group,
    share_solitary_cross_layer_cues,
    synchronize_parallel_layer_timestamps,
)
from lyra_ocr.lyric.multicut_grouping import (
    MulticutStats,
    multicut_dedupe_and_group_with_stats,
)

from lyra_ocr.lyric.models import CorrectionConfig, LrcMetadata, LyricCue, ReferenceConfig
from lyra_ocr.lyric.reference import (
    ReferenceBundle,
    ReferenceLine,
    ReferenceQuery,
    align_and_fill_plain_reference,
    align_reference,
    compute_ocr_reference_coverage,
    fetch_reference_candidates,
    fill_reference_gaps,
    load_cached_reference_bundle,
    parse_reference_query,
    parse_reference_text,
    reconcile_reference_overlaps,
    reference_cache_dir,
    reference_cache_key,
    save_cached_reference_bundle,
    select_best_ref_bundle,
    select_reference_lines,
)

from lyra_ocr.lyric.select import (
    _quality_gate,
    _segment_confidence,
    build_corpus_vocab,
    consolidate_track_segments,
    load_artifacts,
    select_cues,
)
from lyra_ocr.lyric.text_repair import oov_ratio, text_quality

logger = logging.getLogger(__name__)
CAPTION_CACHE_TTL_SECONDS = 3600.0
BUILD_CACHE_VERSION = 17

# Defaults for keys added to the config signature without a cache version change.
_LEGACY_CACHE_CONFIG_DEFAULTS = {
    "correction_config": {
        "enable_nlp_on_primary": CorrectionConfig.enable_nlp_on_primary,
        "enable_nlp_on_secondary_en": CorrectionConfig.enable_nlp_on_secondary_en,
    },
    "reference_config": {
        "enable_asr_text_replacement": ReferenceConfig.enable_asr_text_replacement,
        "vocal_lang": ReferenceConfig.vocal_lang,
        "enable_vocal_gap_audit": ReferenceConfig.enable_vocal_gap_audit,
        "min_whole_song_ocr_coverage": ReferenceConfig.min_whole_song_ocr_coverage,
    },
}

_HARD_REJECT_SKIP_REASONS = frozenset({
    "tracking_error",
    "boundary_unvoiced_or_credit",
    "asr_unvoiced",
    "low_ocr_confidence",
    "low_text_quality",
    "empty_text",
    "human_reject",
})


def _is_track_in_boundary_window(
    track: dict[str, Any],
    *,
    duration_ms: int = 0,
    cfg: ClassificationThresholds = DEFAULT_CLASSIFICATION_THRESHOLDS,
) -> bool:
    features = track.get("features") if isinstance(track.get("features"), dict) else {}
    start_ratio = features.get("start_time_ratio")
    end_ratio = features.get("end_time_ratio")
    if start_ratio is None or end_ratio is None:
        if duration_ms <= 0:
            return False
        t_start = float(track.get("start_ms", 0))
        t_end = float(track.get("end_ms", t_start))
        start_ratio = t_start / duration_ms
        end_ratio = t_end / duration_ms
    return (
        float(start_ratio) <= cfg.intro_signoff_window_ratio
        or float(start_ratio) >= (1.0 - cfg.outro_signoff_window_ratio)
        or float(end_ratio) >= (1.0 - cfg.outro_signoff_window_ratio)
    )


def _is_hard_rejected_track(
    track: dict[str, Any],
    dom_text: str,
    skipped_reasons: set[str],
    skipped_items: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    *,
    duration_ms: int = 0,
) -> bool:
    """Return True if a track was blocked by metadata, credit, watermark, human-reject, or quality-gate rules."""
    features = track.get("features") or {}
    if isinstance(features, dict) and features.get("layer_kind") == "overlay":
        return True
    if track.get("decision") == "reject" or track.get("human_decision") == "reject":
        return True
    if track.get("human_label") == "non_lyric":
        return True

    qa_flags = set(track.get("qa_flags") or [])
    for item in skipped_items:
        if item.get("decision") == "reject" or item.get("human_decision") == "reject":
            return True
        if item.get("human_label") == "non_lyric":
            return True
        qa_flags.update(item.get("qa_flags") or [])

    if qa_flags & HARD_REJECT_QA_FLAGS:
        return True
    if skipped_reasons & _HARD_REJECT_SKIP_REASONS:
        return True
    if "supplementary/social/credit" in str(track.get("reason", "")).lower():
        return True
    stripped = dom_text.strip()
    if stripped.startswith("@"):
        return True
    in_lyric_layer = isinstance(features, dict) and features.get("layer_kind") == "lyric"
    in_boundary_window = _is_track_in_boundary_window(track, duration_ms=duration_ms)
    if (
        matches_supplementary_keyword(
            stripped,
            in_lyric_layer=in_lyric_layer,
            in_boundary_window=in_boundary_window,
        )
        is not None
    ):
        return True
    return False


def _track_centroid(
    track: dict[str, Any],
    frame_width: int,
    frame_height: int,
) -> tuple[float, float]:
    features = track.get("features") or {}
    mean_centroid = features.get("mean_centroid") if isinstance(features, dict) else None
    if mean_centroid and len(mean_centroid) >= 2:
        return float(mean_centroid[0]), float(mean_centroid[1])
    bbox = track.get("bbox") or []
    if len(bbox) >= 4:
        return (
            float((bbox[0] + bbox[2]) / 2.0 / max(1, frame_width)),
            float((bbox[1] + bbox[3]) / 2.0 / max(1, frame_height)),
        )
    return 0.0, 0.0


def _pick_track_span_and_text(
    track: dict[str, Any],
    anchor_start_ms: int,
    anchor_end_ms: int,
    pad_ms: int,
) -> tuple[int, int, str, float | None, int | None]:
    """Return (start_ms, end_ms, text, confidence, segment_id) for the best overlapping segment or track."""
    features = track.get("features") or {}
    dom_text = str(features.get("dominant_text") or "").strip() if isinstance(features, dict) else ""
    segments = consolidate_track_segments(
        [s for s in (track.get("segments") or []) if isinstance(s, dict)]
    )

    best_seg: dict[str, Any] | None = None
    best_overlap = -1
    for seg in segments:
        s_start = int(seg.get("start_ms", track.get("start_ms", 0)))
        s_end = int(seg.get("end_ms", s_start))
        s_text = str(seg.get("text") or "").strip()
        if not s_text:
            continue
        overlap = min(s_end, anchor_end_ms + pad_ms) - max(s_start, anchor_start_ms - pad_ms)
        if overlap > best_overlap:
            best_overlap = overlap
            best_seg = seg

    if best_seg is not None and (best_overlap > 0 or not dom_text):
        seg_start = int(best_seg.get("start_ms", track.get("start_ms", 0)))
        seg_end = int(best_seg.get("end_ms", seg_start))
        if seg_end <= seg_start:
            seg_end = seg_start + 300
        seg_text = str(best_seg.get("text") or "").strip() or dom_text
        seg_conf = _segment_confidence(best_seg, track)
        return seg_start, seg_end, seg_text, seg_conf, best_seg.get("segment_id")

    tr_start = int(track.get("start_ms", 0))
    tr_end = int(track.get("end_ms", tr_start))
    if tr_end <= tr_start:
        tr_end = tr_start + 300
    tr_conf = _segment_confidence({}, track)
    return tr_start, tr_end, dom_text, tr_conf, None


def _merge_covered_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching [start_ms, end_ms] intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _find_empty_spans(
    cues: list[LyricCue],
    *,
    profile_dur_ms: int,
    min_gap_ms: int,
) -> list[tuple[int, int]]:
    """Return [start_ms, end_ms] empty spans of length >= min_gap_ms across cues."""
    covered = _merge_covered_intervals([(max(0, c.start_ms), max(c.start_ms, c.end_ms)) for c in cues])
    if not covered:
        return [(0, profile_dur_ms)] if profile_dur_ms >= min_gap_ms else []

    spans: list[tuple[int, int]] = []
    if covered[0][0] >= min_gap_ms:
        spans.append((0, covered[0][0]))
    for idx in range(len(covered) - 1):
        gap_s = covered[idx][1]
        gap_e = covered[idx + 1][0]
        if gap_e - gap_s >= min_gap_ms:
            spans.append((gap_s, gap_e))
    if profile_dur_ms - covered[-1][1] >= min_gap_ms:
        spans.append((covered[-1][1], profile_dur_ms))
    return spans


def _is_candidate_used(
    tid_str: str,
    seg_id: Any,
    used_whole_track_ids: set[str],
    used_segment_keys: set[tuple[str, str]],
) -> bool:
    if not tid_str:
        return False
    if tid_str in used_whole_track_ids:
        return True
    if seg_id is not None and (tid_str, str(seg_id)) in used_segment_keys:
        return True
    return False


def _record_rescued_key(
    tid_str: str,
    seg_id: Any,
    used_whole_track_ids: set[str],
    used_segment_keys: set[tuple[str, str]],
    rescued_track_id_strs: set[str],
    rescued_whole_track_ids: set[str],
    rescued_segment_keys: set[tuple[str, str]],
) -> None:
    if not tid_str:
        return
    rescued_track_id_strs.add(tid_str)
    if seg_id is not None:
        used_segment_keys.add((tid_str, str(seg_id)))
        rescued_segment_keys.add((tid_str, str(seg_id)))
    else:
        used_whole_track_ids.add(tid_str)
        rescued_whole_track_ids.add(tid_str)


def _passes_rescue_quality_gate(
    cand_text: str,
    cand_conf: float | None,
    tr_layer_kind: Any,
    corpus_vocab: dict[str, int],
    corr_cfg: CorrectionConfig,
) -> tuple[bool, str]:
    det_lang = detect_line_lang(cand_text)
    if cand_conf is not None and cand_conf < corr_cfg.min_ocr_confidence:
        return False, det_lang
    quality = text_quality(cand_text, corpus_vocab)
    n_words = len(cand_text.split())
    oov = oov_ratio(cand_text, corpus_vocab)
    is_non_en = bool(
        det_lang
        and det_lang != "und"
        and get_language_profile(det_lang).bypass_en_oov_gate
    )
    is_trusted_lyric_layer = (
        tr_layer_kind == "lyric"
        and (cand_conf is None or cand_conf >= 0.70)
        and quality >= corr_cfg.min_text_quality_hard
    )
    if not (is_non_en or is_trusted_lyric_layer):
        if _quality_gate(cand_conf, quality, n_words, oov, corr_cfg):
            return False, det_lang
    return True, det_lang


def audit_and_recover_missing_lyrics(
    cues: list[LyricCue],
    tracks: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
    *,
    frame_width: int = 1280,
    frame_height: int = 720,
    thresholds: GroupingThresholds | None = None,
    correction_config: CorrectionConfig | None = None,
    vocal_profile: np.ndarray | None = None,
    asr_transcript: ASRTranscript | None = None,
    include_review: bool = False,
    min_vocal_gap_ms: int = 8000,
    min_vocal_gap_ratio: float = 0.35,
    duration_ms: int = 0,
) -> tuple[list[LyricCue], list[str]]:
    """Audit parallel major layers and long vocal gaps, rescue dropped tracks, and flag remaining gaps."""
    has_vocal_profile = vocal_profile is not None and len(vocal_profile) > 0
    if not cues and not has_vocal_profile:
        return cues, []

    cfg = thresholds or DEFAULT_GROUPING_THRESHOLDS
    corr_cfg = correction_config or CorrectionConfig()
    corpus_vocab = build_corpus_vocab(tracks)
    by_layer_id: dict[Any, list[LyricCue]] = defaultdict(list)
    for cue in cues:
        if cue.layer_id is not None:
            by_layer_id[cue.layer_id].append(cue)

    major_keys: list[tuple[Any, str]] = []
    for lid, lcues in by_layer_id.items():
        if len(lcues) < cfg.audit_major_layer_min_cues:
            continue
        voted_lang = vote_layer_lang([c.lang for c in lcues if c.lang])
        if voted_lang == "und":
            voted_lang = next((c.lang for c in lcues if c.lang and c.lang != "und"), "und")
        major_keys.append((lid, voted_lang))

    if len(major_keys) < 2 and not has_vocal_profile:
        return cues, []

    used_whole_track_ids: set[str] = set()
    used_segment_keys: set[tuple[str, str]] = set()
    for cue in cues:
        tids = [str(tid) for tid in cue.source_track_ids if tid is not None]
        sids = [str(sid) for sid in cue.source_segment_ids if sid is not None]
        if sids:
            for tid_s in tids:
                for sid_s in sids:
                    used_segment_keys.add((tid_s, sid_s))
        else:
            used_whole_track_ids.update(tids)

    skipped_reasons_by_tid: dict[str, set[str]] = defaultdict(set)
    skipped_items_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in skipped:
        if isinstance(item, dict) and item.get("track_id") is not None:
            tid_key = str(item["track_id"])
            skipped_reasons_by_tid[tid_key].add(str(item.get("reason", "")))
            skipped_items_by_tid[tid_key].append(item)

    warnings: list[str] = []
    rescued_cues: list[LyricCue] = []
    rescued_track_id_strs: set[str] = set()
    rescued_whole_track_ids: set[str] = set()
    rescued_segment_keys: set[tuple[str, str]] = set()

    # 1. Parallel-layer coverage audit (requires >= 2 major layers)
    if len(major_keys) >= 2:
        target_mean_y = {
            key: sum(c.y_center for c in by_layer_id[key[0]]) / len(by_layer_id[key[0]])
            for key in major_keys
        }
        anchor_entries: list[tuple[tuple[Any, str], LyricCue]] = []
        for key in major_keys:
            for cue in by_layer_id[key[0]]:
                anchor_entries.append((key, cue))
        anchor_entries.sort(key=lambda item: (item[1].start_ms, item[1].end_ms, str(item[0][0])))

        flagged_intervals: dict[tuple[Any, str], list[tuple[int, int]]] = defaultdict(list)
        cue_pad = cfg.audit_cue_overlap_pad_ms
        track_pad = cfg.audit_track_overlap_pad_ms

        for src_key, anchor in anchor_entries:
            for target_key in major_keys:
                if target_key == src_key:
                    continue
                target_lid, target_lang = target_key

                has_target_cue = any(
                    dc.start_ms < anchor.end_ms + cue_pad and dc.end_ms > anchor.start_ms - cue_pad
                    for dc in by_layer_id[target_lid]
                )
                if has_target_cue:
                    continue

                already_flagged = any(
                    fs < anchor.end_ms + cue_pad and fe > anchor.start_ms - cue_pad
                    for fs, fe in flagged_intervals[target_key]
                )
                if already_flagged:
                    continue

                best_candidate: tuple[tuple[int, int, float], dict[str, Any], tuple[int, int, str, float | None, int | None], float, float] | None = None
                for track in tracks:
                    if not isinstance(track, dict):
                        continue
                    tid = track.get("track_id")
                    tid_str = str(tid) if tid is not None else ""
                    if tid_str and tid_str in used_whole_track_ids:
                        continue

                    tr_start, tr_end, cand_text, cand_conf, seg_id = _pick_track_span_and_text(
                        track, anchor.start_ms, anchor.end_ms, track_pad
                    )
                    if not cand_text or _is_candidate_used(tid_str, seg_id, used_whole_track_ids, used_segment_keys):
                        continue
                    overlap_ms = min(tr_end, anchor.end_ms + track_pad) - max(tr_start, anchor.start_ms - track_pad)
                    if overlap_ms <= 0:
                        continue
                    if _is_hard_rejected_track(
                        track,
                        cand_text,
                        skipped_reasons_by_tid.get(tid_str, set()),
                        skipped_items=skipped_items_by_tid.get(tid_str, ()),
                        duration_ms=duration_ms,
                    ):
                        continue
                    tr_decision = str(track.get("decision") or "review")
                    if not include_review and tr_decision == "review":
                        continue

                    features = track.get("features") or {}
                    tr_lid = features.get("layer_id") if isinstance(features, dict) else None
                    tr_layer_kind = features.get("layer_kind") if isinstance(features, dict) else None
                    tr_x, tr_y = _track_centroid(track, frame_width, frame_height)
                    ok, det_lang = _passes_rescue_quality_gate(
                        cand_text, cand_conf, tr_layer_kind, corpus_vocab, corr_cfg
                    )
                    if not ok:
                        continue
                    lang_matches = (det_lang == target_lang) or (target_lang == "ja" and det_lang == "zh")
                    matches_layer = (tr_lid == target_lid) or (
                        lang_matches and abs(tr_y - target_mean_y[target_key]) <= cfg.audit_max_y_dist
                    )
                    if not matches_layer:
                        continue

                    score = (1 if tr_lid == target_lid else 0, overlap_ms, float(cand_conf or 0.0))
                    if best_candidate is None or score > best_candidate[0]:
                        best_candidate = (score, track, (tr_start, tr_end, cand_text, cand_conf, seg_id), tr_x, tr_y)

                if best_candidate is not None:
                    _, track, (tr_start, tr_end, cand_text, cand_conf, seg_id), tr_x, tr_y = best_candidate
                    tid = track.get("track_id")
                    tid_str = str(tid) if tid is not None else ""
                    tr_decision = str(track.get("decision") or "review")
                    rescued_cue = LyricCue(
                        start_ms=tr_start,
                        end_ms=tr_end,
                        text=cand_text,
                        raw_text=cand_text,
                        source_track_ids=[tid] if tid is not None else [],
                        source_segment_ids=[seg_id] if seg_id is not None else [],
                        confidence=float(cand_conf if cand_conf is not None else 0.0),
                        decision=tr_decision,
                        review_required=(tr_decision == "review"),
                        bbox=list(track.get("bbox") or []),
                        x_center=tr_x,
                        y_center=tr_y,
                        qa_flags=["cross_layer_gap_rescued"],
                        ocr_confidence=cand_conf,
                        layer_id=target_lid,
                        lang=target_lang,
                    )
                    rescued_cues.append(rescued_cue)
                    by_layer_id[target_lid].append(rescued_cue)
                    _record_rescued_key(
                        tid_str,
                        seg_id,
                        used_whole_track_ids,
                        used_segment_keys,
                        rescued_track_id_strs,
                        rescued_whole_track_ids,
                        rescued_segment_keys,
                    )
                else:
                    warnings.append(
                        f"missing_parallel_cue: lang={target_lang} at {anchor.start_ms / 1000:.1f}s..{anchor.end_ms / 1000:.1f}s"
                    )
                    flagged_intervals[target_key].append((anchor.start_ms, anchor.end_ms))

    # 2. Vocal-gap audit for long empty spans (works on 1-layer and multi-layer videos)
    if has_vocal_profile and vocal_profile is not None:
        profile_dur_ms = len(vocal_profile) * 50
        default_lid = next(iter(by_layer_id.keys())) if len(by_layer_id) == 1 else None
        default_lang = (
            vote_layer_lang([c.lang for c in by_layer_id[default_lid] if c.lang])
            if default_lid is not None
            else "und"
        )
        current_cues = list(cues) + rescued_cues
        empty_spans = _find_empty_spans(
            current_cues, profile_dur_ms=profile_dur_ms, min_gap_ms=min_vocal_gap_ms
        )
        for gap_s, gap_e in empty_spans:
            v_ratio = vocal_active_ratio(vocal_profile, gap_s, gap_e)
            if v_ratio < min_vocal_gap_ratio:
                continue

            gap_rescued_spans: list[tuple[int, int]] = []
            if include_review:
                for track in tracks:
                    if not isinstance(track, dict):
                        continue
                    tid = track.get("track_id")
                    tid_str = str(tid) if tid is not None else ""
                    if tid_str and tid_str in used_whole_track_ids:
                        continue
                    tr_start, tr_end, cand_text, cand_conf, seg_id = _pick_track_span_and_text(
                        track, gap_s, gap_e, 0
                    )
                    if not cand_text or _is_candidate_used(tid_str, seg_id, used_whole_track_ids, used_segment_keys):
                        continue
                    overlap_ms = min(tr_end, gap_e) - max(tr_start, gap_s)
                    if overlap_ms <= 0:
                        continue
                    if _is_hard_rejected_track(
                        track,
                        cand_text,
                        skipped_reasons_by_tid.get(tid_str, set()),
                        skipped_items=skipped_items_by_tid.get(tid_str, ()),
                        duration_ms=duration_ms,
                    ):
                        continue
                    features = track.get("features") or {}
                    tr_lid = features.get("layer_id") if isinstance(features, dict) else None
                    tr_layer_kind = features.get("layer_kind") if isinstance(features, dict) else None
                    ok, det_lang = _passes_rescue_quality_gate(
                        cand_text, cand_conf, tr_layer_kind, corpus_vocab, corr_cfg
                    )
                    if not ok:
                        continue
                    tr_x, tr_y = _track_centroid(track, frame_width, frame_height)
                    cue_lid = tr_lid if tr_lid is not None else default_lid
                    cue_lang = det_lang if det_lang != "und" else default_lang
                    rescued_cue = LyricCue(
                        start_ms=tr_start,
                        end_ms=tr_end,
                        text=cand_text,
                        raw_text=cand_text,
                        source_track_ids=[tid] if tid is not None else [],
                        source_segment_ids=[seg_id] if seg_id is not None else [],
                        confidence=float(cand_conf if cand_conf is not None else 0.0),
                        decision="review",
                        review_required=True,
                        bbox=list(track.get("bbox") or []),
                        x_center=tr_x,
                        y_center=tr_y,
                        qa_flags=["vocal_gap_rescued"],
                        ocr_confidence=cand_conf,
                        layer_id=cue_lid,
                        lang=cue_lang,
                        audio_evidence="voiced",
                        review_reasons=["vocal_gap_rescued"],
                    )
                    rescued_cues.append(rescued_cue)
                    if cue_lid is not None:
                        by_layer_id[cue_lid].append(rescued_cue)
                    gap_rescued_spans.append((tr_start, tr_end))
                    _record_rescued_key(
                        tid_str,
                        seg_id,
                        used_whole_track_ids,
                        used_segment_keys,
                        rescued_track_id_strs,
                        rescued_whole_track_ids,
                        rescued_segment_keys,
                    )

            # Check whether any uncovered sub-span still has active vocals >= min_vocal_gap_ms;
            # emit diagnostic warning without ever inserting Whisper/ASR text as cues.
            if not gap_rescued_spans:
                warnings.append(
                    f"suspected_missing_lyrics: {gap_s / 1000:.1f}s..{gap_e / 1000:.1f}s (vocal_ratio={v_ratio:.2f})"
                )
            else:
                merged_res = _merge_covered_intervals(
                    [(max(gap_s, rs), min(gap_e, re)) for rs, re in gap_rescued_spans]
                )
                sub_gaps: list[tuple[int, int]] = []
                cursor = gap_s
                for rs, re in merged_res:
                    if rs - cursor >= min_vocal_gap_ms:
                        sub_gaps.append((cursor, rs))
                    cursor = max(cursor, re)
                if gap_e - cursor >= min_vocal_gap_ms:
                    sub_gaps.append((cursor, gap_e))
                for sub_s, sub_e in sub_gaps:
                    sub_ratio = vocal_active_ratio(vocal_profile, sub_s, sub_e)
                    if sub_ratio >= min_vocal_gap_ratio:
                        warnings.append(
                            f"suspected_missing_lyrics: {sub_s / 1000:.1f}s..{sub_e / 1000:.1f}s (vocal_ratio={sub_ratio:.2f})"
                        )

    if rescued_track_id_strs:
        def _is_skipped_rescued(item: Any) -> bool:
            if not isinstance(item, dict) or item.get("track_id") is None:
                return False
            tid_s = str(item["track_id"])
            seg_val = item.get("segment_id")
            if seg_val is None:
                return tid_s in rescued_track_id_strs
            return (tid_s, str(seg_val)) in rescued_segment_keys or tid_s in rescued_whole_track_ids

        skipped[:] = [s for s in skipped if not _is_skipped_rescued(s)]

    if rescued_cues:
        combined = list(cues) + rescued_cues
        combined.sort(key=lambda c: (c.start_ms, c.y_center))
        return combined, warnings

    return cues, warnings


def filter_boundary_unvoiced_and_distractor_cues(
    cues: list[LyricCue],
    skipped: list[dict[str, Any]],
    *,
    duration_ms: int,
    title: str,
    artist: str,
    asr_transcript: ASRTranscript | None,
    vocal_profile: np.ndarray | None,
    include_review: bool = False,
    channel: str = "",
    thresholds: ClassificationThresholds | None = None,
    asr_thresholds: ASRAlignmentThresholds | None = None,
) -> list[LyricCue]:
    """Strip unvoiced intro/outro cues and boundary credit/sign-off/title fragments."""
    if not cues:
        return cues

    cfg = thresholds or DEFAULT_CLASSIFICATION_THRESHOLDS
    asr_cfg = asr_thresholds or DEFAULT_ASR_ALIGNMENT_THRESHOLDS

    intro_cutoff_ms = (
        max(
            int(round(cfg.boundary_intro_ratio * duration_ms)),
            min(cfg.boundary_intro_min_ms, int(round(0.20 * duration_ms))),
        )
        if duration_ms > 0
        else cfg.boundary_intro_min_ms
    )
    outro_window_ms = (
        max(
            int(round(cfg.boundary_outro_ratio * duration_ms)),
            min(cfg.boundary_outro_min_ms, int(round(0.15 * duration_ms))),
        )
        if duration_ms > 0
        else 0
    )
    outro_cutoff_ms = (duration_ms - outro_window_ms) if duration_ms > 0 else None

    first_asr_ms: int | None = None
    last_asr_ms: int | None = None
    has_dense_asr = (
        asr_transcript is not None
        and len(asr_transcript.segments) >= asr_cfg.boundary_gate_min_asr_segments
    )
    if has_dense_asr and asr_transcript is not None:
        word_starts: list[int] = []
        word_ends: list[int] = []
        for seg in asr_transcript.segments:
            if seg.words:
                for w in seg.words:
                    word_starts.append(int(w.start_ms))
                    word_ends.append(int(w.end_ms))
            else:
                word_starts.append(int(seg.start_ms))
                word_ends.append(int(seg.end_ms))
        if word_starts and word_ends:
            first_asr_ms = min(word_starts)
            last_asr_ms = max(word_ends)

    kept: list[LyricCue] = []
    for cue in cues:
        if cue.decision == "human_accept":
            kept.append(cue)
            continue

        in_intro = cue.start_ms <= intro_cutoff_ms
        in_outro = outro_cutoff_ms is not None and cue.end_ms >= outro_cutoff_ms
        # Also treat cues well past the end of dense ASR in the trailing quarter
        # of the video as outro boundary candidates (e.g., an outro credit card
        # followed by a long silent anime ED), while still requiring VAD silence
        # or distractor text before dropping.
        after_song_end = (
            duration_ms > 0
            and has_dense_asr
            and last_asr_ms is not None
            and cue.start_ms > last_asr_ms + asr_cfg.boundary_gate_asr_margin_ms
            and cue.start_ms >= int(round(0.75 * duration_ms))
        )
        in_boundary = (in_intro or in_outro or after_song_end) if duration_ms > 0 else in_intro
        if not in_boundary:
            kept.append(cue)
            continue

        is_credit_distractor = is_boundary_distractor_text(
            cue.text,
            title=title,
            artist=artist,
            channel=channel,
            thresholds=cfg,
        )
        is_title_frag = is_split_title_fragment(cue.text, title)

        has_vocal_check = (
            duration_ms > 0
            and vocal_profile is not None
            and len(vocal_profile) > 0
            and len(vocal_profile) * 50 > cue.start_ms
        )
        vad_active = False
        is_vad_unvoiced = False
        if has_vocal_check:
            vad_active = (
                vocal_active_ratio(vocal_profile, cue.start_ms, cue.end_ms)
                >= cfg.boundary_gate_vocal_ratio_min
            )
            is_vad_unvoiced = not vad_active

        has_asr_check = (
            duration_ms > 0
            and has_dense_asr
            and first_asr_ms is not None
            and last_asr_ms is not None
        )
        asr_active = False
        is_asr_unvoiced = False
        if has_asr_check:
            outside_asr = (
                cue.end_ms < first_asr_ms - asr_cfg.boundary_gate_asr_margin_ms
                or cue.start_ms > last_asr_ms + asr_cfg.boundary_gate_asr_margin_ms
            )
            asr_score = asr_vocal_gate_score(cue, asr_transcript)
            if outside_asr and asr_score < asr_cfg.boundary_gate_asr_score_min:
                is_asr_unvoiced = True
            elif asr_score >= asr_cfg.boundary_gate_asr_score_min:
                asr_active = True

        is_title_frag_rejected = is_title_frag and not (vad_active or asr_active)
        is_distractor = is_credit_distractor or is_title_frag_rejected

        # ASR alone never deletes OCR lyrics (even when vocal_profile is absent);
        # only distractors or VAD-confirmed silence drop cues. ASR-only boundary
        # misses are flagged for review and kept.
        if is_distractor or is_vad_unvoiced:
            if "boundary_unvoiced_or_credit" not in cue.qa_flags:
                cue.qa_flags = list(cue.qa_flags) + ["boundary_unvoiced_or_credit"]
            if include_review and not is_distractor:
                cue.review_required = True
                kept.append(cue)
            else:
                skipped.append(
                    {
                        "track_id": cue.source_track_ids[0] if cue.source_track_ids else None,
                        "segment_id": cue.source_segment_ids[0] if cue.source_segment_ids else None,
                        "reason": "boundary_unvoiced_or_credit",
                        "label": "non_lyric" if is_distractor else "lyric",
                        "decision": cue.decision,
                        "text": cue.text,
                    }
                )
            continue

        if is_asr_unvoiced and not has_vocal_check:
            if "boundary_unvoiced_or_credit" not in cue.qa_flags:
                cue.qa_flags = list(cue.qa_flags) + ["boundary_unvoiced_or_credit"]
            cue.review_required = True
            if "boundary_unvoiced_or_credit" not in cue.review_reasons:
                cue.review_reasons = list(cue.review_reasons) + ["boundary_unvoiced_or_credit"]

        kept.append(cue)

    return kept


def _reference_signature(
    text: str | None,
    online: bool,
    title: str | None = None,
    artist: str | None = None,
    no_caption_fallback: bool = False,
) -> dict[str, Any]:
    """Cache key for the reference-text option (content-addressed)."""
    cleaned = (text or "").strip()
    if cleaned:
        return {"mode": "manual", "sha1": hashlib.sha1(cleaned.encode("utf-8")).hexdigest()}
    if online:
        q_str = f"title={title or ''}&artist={artist or ''}&no_caption={no_caption_fallback}"
        return {"mode": "online", "sha1": hashlib.sha1(q_str.encode("utf-8")).hexdigest()}
    return {"mode": "off", "sha1": ""}


def _asr_transcript_digest(art_path: Path, *, enable_asr: bool) -> str:
    """Return SHA-1 digest of asr_transcript.json when ASR is enabled, else ''."""
    if not enable_asr:
        return ""
    asr_path = art_path / "asr_transcript.json"
    if not asr_path.is_file():
        return ""
    try:
        return hashlib.sha1(asr_path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _extract_preliminary_ocr_lines_and_langs(
    tracks: list[dict[str, Any]],
    human_labels: dict[str, dict[str, Any]],
) -> tuple[list[tuple[str, str]], list[str]]:
    """Return ordered (lang, text) pairs and language codes from non-rejected lyric tracks."""
    lang_text_pairs: list[tuple[int, str, str]] = []
    tracks_langs: list[str] = []
    for track in tracks:
        if not isinstance(track, dict):
            continue
        tid = str(track.get("track_id", ""))
        h = human_labels.get(tid) or {}
        if not isinstance(h, dict):
            h = {}
        features = track.get("features") or {}
        if not isinstance(features, dict):
            features = {}
        if features.get("layer_kind") == "overlay":
            continue
        h_label = h.get("human_label")
        h_decision = h.get("human_decision")
        if h_decision == "reject" or h_label == "non_lyric":
            continue
        eff_label = h_label or track.get("label", "non_lyric")
        eff_decision = h_decision or track.get("decision", "review")
        if eff_label != "lyric" or eff_decision == "reject":
            continue
        t_lang = str(features.get("lang") or features.get("line_lang") or "und")
        segments = consolidate_track_segments(
            [s for s in (track.get("segments") or []) if isinstance(s, dict)]
        )
        if segments:
            for seg in segments:
                seg_id = seg.get("segment_id")
                h_seg = human_labels.get(f"{tid}.{seg_id}") if seg_id is not None else None
                if isinstance(h_seg, dict) and (
                    h_seg.get("human_decision") == "reject"
                    or h_seg.get("human_label") == "non_lyric"
                ):
                    continue
                txt = str(seg.get("text") or features.get("dominant_text") or "").strip()
                if txt:
                    lang_text_pairs.append(
                        (int(seg.get("start_ms", track.get("start_ms", 0))), t_lang, txt)
                    )
                    if t_lang and t_lang != "und":
                        tracks_langs.append(t_lang)
        else:
            txt = str(features.get("dominant_text") or "").strip()
            if txt:
                lang_text_pairs.append((int(track.get("start_ms", 0)), t_lang, txt))
                if t_lang and t_lang != "und":
                    tracks_langs.append(t_lang)
    lang_text_pairs.sort(key=lambda item: item[0])
    return [(lang, txt) for _, lang, txt in lang_text_pairs], tracks_langs


def _select_primary_layer_cues(
    cues: list[LyricCue],
    vocal_lang: str | None,
) -> list[LyricCue] | None:
    """Return cues belonging to the primary sung layer when >= 2 layers exist."""
    by_layer: dict[Any, list[LyricCue]] = defaultdict(list)
    for cue in cues:
        by_layer[cue.layer_id].append(cue)
    if len(by_layer) < 2:
        return None
    norm_vocal = (vocal_lang or "").strip().lower()
    ranked: list[tuple[int, int, int, list[LyricCue]]] = []
    for lcues in by_layer.values():
        llang = vote_layer_lang([c.lang for c in lcues if c.lang]) or "und"
        lang_match = 0 if (norm_vocal and llang.lower() == norm_vocal) else 1
        known_lang = 0 if llang != "und" else 1
        ranked.append((lang_match, known_lang, -len(lcues), lcues))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return ranked[0][3]


def _evaluate_audio_evidence_and_gate(
    cues: list[LyricCue],
    skipped: list[dict[str, Any]],
    *,
    vocal_profile: np.ndarray | None,
    asr_transcript: ASRTranscript | None,
    include_review: bool,
) -> list[LyricCue]:
    """Tag cue.audio_evidence and drop only low-conf cues confirmed silent by both VAD and dense ASR."""
    if not cues:
        return cues
    asr_cfg = DEFAULT_ASR_ALIGNMENT_THRESHOLDS
    cls_cfg = DEFAULT_CLASSIFICATION_THRESHOLDS
    has_dense_asr = (
        asr_transcript is not None
        and len(asr_transcript.segments) >= asr_cfg.boundary_gate_min_asr_segments
    )
    gated: list[LyricCue] = []
    for cue in cues:
        has_vocal_check = (
            vocal_profile is not None
            and len(vocal_profile) > 0
            and len(vocal_profile) * 50 > cue.start_ms
        )
        vad_ratio = (
            vocal_active_ratio(vocal_profile, cue.start_ms, cue.end_ms)
            if has_vocal_check
            else None
        )
        vad_voiced = (
            vad_ratio is not None and vad_ratio >= cls_cfg.boundary_gate_vocal_ratio_min
        )
        vad_silent = (
            vad_ratio is not None and vad_ratio < cls_cfg.boundary_gate_vocal_ratio_min
        )
        vscore = asr_vocal_gate_score(cue, asr_transcript) if has_dense_asr else None
        asr_voiced = vscore is not None and vscore >= 0.20
        asr_silent = vscore is not None and vscore < 0.20

        if vad_voiced or asr_voiced:
            cue.audio_evidence = "voiced"
        elif vad_silent and asr_silent:
            cue.audio_evidence = "unvoiced"
        else:
            cue.audio_evidence = "missing"

        if cue.decision == "human_accept" or cue.audio_evidence != "unvoiced":
            gated.append(cue)
            continue

        if "asr_unvoiced" not in cue.qa_flags:
            cue.qa_flags = list(cue.qa_flags) + ["asr_unvoiced"]
        line_lang_now = detect_line_lang(cue.text)
        cue_lang_now = (cue.lang or "").strip()
        is_unvoiced_script_mismatch = (
            line_lang_now not in ("", "und", "und-Latn")
            and cue_lang_now not in ("", "und")
            and ((line_lang_now in ("ja", "zh", "ko")) != (cue_lang_now in ("ja", "zh", "ko")))
        )
        if (cue.ocr_confidence is not None and cue.ocr_confidence < 0.65) or is_unvoiced_script_mismatch:
            if include_review:
                cue.review_required = True
                if "asr_unvoiced" not in cue.review_reasons:
                    cue.review_reasons = list(cue.review_reasons) + ["asr_unvoiced"]
                gated.append(cue)
            else:
                skipped.append({
                    "track_id": cue.source_track_ids[0] if cue.source_track_ids else None,
                    "segment_id": cue.source_segment_ids[0] if cue.source_segment_ids else None,
                    "reason": "asr_unvoiced",
                    "label": "lyric",
                    "decision": cue.decision,
                    "text": cue.text,
                })
            continue
        gated.append(cue)
    return gated


def _reexport_cached_lrc(
    cached_cues: dict[str, Any],
    out_path: Path,
    cues_json_path: Path,
    *,
    eff_enhanced: bool,
    preferred_lang: str | None = None,
) -> dict[str, Any]:
    """Rewrite LRC files from cached .cues.json when only the enhanced export flag toggled."""
    cue_objs = [
        LyricCue.from_dict(cd)
        for cd in cached_cues.get("cues", [])
        if isinstance(cd, dict)
    ]
    meta_dict = cached_cues.get("metadata") if isinstance(cached_cues.get("metadata"), dict) else {}
    cached_meta = LrcMetadata(
        title=str(meta_dict.get("title", "")),
        artist=str(meta_dict.get("artist", "")),
        album=str(meta_dict.get("album", "")),
        by=str(meta_dict.get("by", "Lyra OCR")),
        offset_ms=int(meta_dict.get("offset_ms", 0)),
    )
    eff_preferred_lang = (preferred_lang or "").strip()
    if not eff_preferred_lang:
        eff_preferred_lang = str(cached_cues.get("preferred_lang") or "").strip()
    if not eff_preferred_lang and isinstance(cached_cues.get("options"), dict):
        cached_rc = cached_cues["options"].get("reference_config")
        if isinstance(cached_rc, dict):
            eff_preferred_lang = str(cached_rc.get("vocal_lang") or "").strip()
    eff_preferred_lang = eff_preferred_lang or "auto"
    export_res = write_lrc_layers(
        out_path,
        cue_objs,
        cached_meta,
        enhanced=eff_enhanced,
        preferred_lang=eff_preferred_lang,
        consolidate=False,
    )
    layers_meta = export_res.get("layers", cached_cues.get("layers", []))
    primary_lang = export_res.get("primary", {}).get("lang", cached_cues.get("primary_lang", ""))
    cached_cues["enhanced"] = eff_enhanced
    cached_cues["preferred_lang"] = eff_preferred_lang
    if isinstance(cached_cues.get("options"), dict) and "enhanced" in cached_cues["options"]:
        cached_cues["options"]["enhanced"] = eff_enhanced
    cached_cues["layers"] = layers_meta
    cached_cues["primary_lang"] = primary_lang
    cues_json_path.write_text(
        json.dumps(cached_cues, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "video_id": cached_cues.get("video_id", out_path.stem),
        "out_lrc": str(out_path),
        "out_cues_json": str(cues_json_path),
        "n_cues": len(cached_cues.get("cues", [])),
        "n_skipped": len(cached_cues.get("skipped", [])),
        "review_required": sum(1 for c in cached_cues.get("cues", []) if c.get("review_required")),
        "skipped": cached_cues.get("skipped", []),
        "video_path": cached_cues.get("video_path", ""),
        "n_reference_matches": cached_cues.get("n_reference_matches", 0),
        "n_reference_gap_fills": cached_cues.get("n_reference_gap_fills", 0),
        "reference_source": cached_cues.get("reference_source", ""),
        "reference_warnings": cached_cues.get("reference_warnings", []),
        "layers": layers_meta,
        "primary_lang": primary_lang,
        "cached": True,
    }


def _canonical_lang_bucket(lang: str) -> str:
    raw = (lang or "").strip()
    if not raw:
        return "und"
    if raw.lower() == "ja-latn":
        return "ja-Latn"
    return raw.lower()


def _group_ocr_lines_by_lang(prelim_pairs: list[tuple[str, str]]) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = defaultdict(list)
    for lang, txt in prelim_pairs:
        cleaned = (txt or "").strip()
        if cleaned:
            buckets[_canonical_lang_bucket(lang)].append(cleaned)
    return dict(buckets)


def _eligible_ocr_buckets(ocr_buckets: dict[str, list[str]]) -> dict[str, list[str]]:
    if not ocr_buckets:
        return {}
    known_large = {k: v for k, v in ocr_buckets.items() if k != "und" and len(v) >= 5}
    if known_large:
        return known_large
    any_large = {k: v for k, v in ocr_buckets.items() if len(v) >= 5}
    if any_large:
        return any_large
    return dict(ocr_buckets)


def _pick_fetch_ocr_lines(
    ocr_buckets: dict[str, list[str]],
    vocal_lang: str | None,
    *,
    repair_romaji: bool,
) -> list[str]:
    if not ocr_buckets:
        return []
    # Avoid letting LRCLIB's 0.15 raw-script overlap filter kill ja candidates
    # before pykakasi romanization when only ja-Latn OCR is available.
    if repair_romaji and "ja-Latn" in _eligible_ocr_buckets(ocr_buckets) and len(ocr_buckets.get("ja", [])) < 5:
        if vocal_lang is None or _canonical_lang_bucket(vocal_lang) in ("ja", "ja-Latn"):
            return []
    if vocal_lang:
        vl = _canonical_lang_bucket(vocal_lang)
        if vl != "ja-Latn" and len(ocr_buckets.get(vl, [])) >= 5:
            return list(ocr_buckets[vl])
    known = sorted(
        ((k, v) for k, v in ocr_buckets.items() if k != "und" and len(v) >= 5),
        key=lambda item: len(item[1]),
        reverse=True,
    )
    if len(known) == 1:
        return list(known[0][1])
    if len(known) >= 2:
        if len(known[0][1]) > len(known[1][1]):
            return list(known[0][1])
        return []
    if len(ocr_buckets) == 1:
        only_lang, only_lines = next(iter(ocr_buckets.items()))
        if only_lang == "ja-Latn" and repair_romaji:
            return []
        return list(only_lines)
    return [line for lines in ocr_buckets.values() for line in lines]


def _select_best_ref_bundle_for_buckets(
    ocr_buckets: dict[str, list[str]],
    candidates: list[ReferenceBundle],
    *,
    repair_romaji: bool = False,
) -> tuple[ReferenceBundle | None, float]:
    """Rank candidates using the best compatible OCR language bucket (romanizing ja for ja-Latn)."""
    if not candidates:
        return None, 0.0
    if not ocr_buckets:
        return select_best_ref_bundle([], candidates)

    best_bundle: ReferenceBundle | None = None
    best_rank: tuple[float, int, int] = (-1.0, -1, -1)
    best_cov = 0.0
    for cand in candidates:
        if not cand or not cand.lines:
            continue
        cand_cov = 0.0
        for bucket_lang, bucket_texts in ocr_buckets.items():
            if not bucket_texts:
                continue
            if bucket_lang == "und":
                cov = compute_ocr_reference_coverage(
                    bucket_texts, [line.text for line in cand.lines]
                )
            else:
                selected = select_reference_lines(
                    cand,
                    bucket_lang,
                    repair_romaji=repair_romaji,
                )
                if not selected or not selected.lines:
                    continue
                cov = compute_ocr_reference_coverage(
                    bucket_texts, [line.text for line in selected.lines]
                )
            if cov > cand_cov:
                cand_cov = cov
        rank = (cand_cov, 1 if cand.synced else 0, len(cand.lines))
        if rank > best_rank:
            best_rank = rank
            best_cov = cand_cov
            best_bundle = cand
    return best_bundle, best_cov


def _try_load_cached_build(
    art_path: Path,
    out_path: Path,
    cues_json_path: Path,
    target_options: dict[str, Any],
    *,
    video_path: str | Path | None,
    use_online_reference: bool,
    ref_cache: Path | None,
    eff_enhanced: bool,
    vocal_lang_opt: str,
) -> dict[str, Any] | None:
    """Return a cached build result (or re-export on enhanced toggle) when valid."""
    if not (out_path.exists() and cues_json_path.exists()):
        return None
    try:
        cached_cues = json.loads(cues_json_path.read_text(encoding="utf-8"))
        raw_cached_opts = cached_cues.get("options")
        cached_opts: dict[str, Any] | None = None
        if isinstance(raw_cached_opts, dict):
            cached_opts = dict(raw_cached_opts)
            cached_opts.pop("enhanced", None)
            for key, defaults in _LEGACY_CACHE_CONFIG_DEFAULTS.items():
                cached_config = cached_opts.get(key)
                if isinstance(cached_config, dict):
                    cached_opts[key] = defaults | cached_config
            if isinstance(cached_opts.get("reference_config"), dict):
                cached_ref_cfg = dict(cached_opts["reference_config"])
                cached_ref_cfg.pop("enhanced_lrc", None)
                cached_opts["reference_config"] = cached_ref_cfg
        is_valid = (cached_opts == target_options)
        if video_path and cached_cues.get("video_path"):
            if str(video_path) != str(cached_cues.get("video_path")):
                is_valid = False

        cues_mtime = cues_json_path.stat().st_mtime
        tracks_file = art_path / "tracks.json"
        if tracks_file.exists() and tracks_file.stat().st_mtime > cues_mtime:
            is_valid = False
        labels_file = art_path / "labels.jsonl"
        cached_had_labels = bool(cached_cues.get("has_labels", False))
        current_has_labels = labels_file.is_file()
        if cached_had_labels != current_has_labels:
            is_valid = False
        elif labels_file.exists() and labels_file.stat().st_mtime > cues_mtime:
            is_valid = False

        # If the user cleared reference_cache, do not silently reuse an LRC
        # that was derived from the now-deleted provider result.
        if (
            is_valid
            and use_online_reference
            and ref_cache is not None
            and not any(ref_cache.glob("*.json"))
        ):
            is_valid = False

        if not is_valid:
            return None

        cached_enhanced = cached_cues.get("enhanced")
        if cached_enhanced is None and isinstance(raw_cached_opts, dict):
            cached_enhanced = raw_cached_opts.get("enhanced")
        if cached_enhanced is None and isinstance(raw_cached_opts, dict):
            cached_rc = raw_cached_opts.get("reference_config")
            if isinstance(cached_rc, dict):
                cached_enhanced = cached_rc.get("enhanced_lrc")
        cached_enhanced_bool = bool(cached_enhanced) if cached_enhanced is not None else False
        if cached_enhanced_bool != eff_enhanced:
            cached_pref_lang = str(cached_cues.get("preferred_lang") or "").strip()
            if (
                not cached_pref_lang
                and vocal_lang_opt
                and vocal_lang_opt.strip().lower() != "auto"
            ):
                cached_pref_lang = vocal_lang_opt.strip()
            return _reexport_cached_lrc(
                cached_cues,
                out_path,
                cues_json_path,
                eff_enhanced=eff_enhanced,
                preferred_lang=cached_pref_lang or "auto",
            )
        return {
            "video_id": cached_cues.get("video_id", out_path.stem),
            "out_lrc": str(out_path),
            "out_cues_json": str(cues_json_path),
            "n_cues": len(cached_cues.get("cues", [])),
            "n_skipped": len(cached_cues.get("skipped", [])),
            "review_required": sum(1 for c in cached_cues.get("cues", []) if c.get("review_required")),
            "skipped": cached_cues.get("skipped", []),
            "video_path": cached_cues.get("video_path", ""),
            "n_reference_matches": cached_cues.get("n_reference_matches", 0),
            "n_reference_gap_fills": cached_cues.get("n_reference_gap_fills", 0),
            "reference_source": cached_cues.get("reference_source", ""),
            "reference_warnings": cached_cues.get("reference_warnings", []),
            "layers": cached_cues.get("layers", []),
            "primary_lang": cached_cues.get("primary_lang", ""),
            "cached": True,
        }
    except Exception:
        return None


def _prepare_audio_and_events(
    art_path: Path,
    eff_video_path: str,
    manifest: dict[str, Any],
    tracks: list[dict[str, Any]],
    human_labels: dict[str, dict[str, Any]],
    prelim_pairs: list[tuple[str, str]],
    tracks_langs: list[str],
    *,
    meta: dict[str, Any],
    m_title: str,
    m_artist: str,
    m_channel: str,
    frame_width: int,
    frame_height: int,
    duration_ms: int,
    reference_cfg: ReferenceConfig,
) -> tuple[Any, Any, str | None, str | None, np.ndarray | None, int, Any, str | None, list[tuple[str, str]]]:
    """Extract VAD/ASR audio, verify lockstep multilingual events, and resolve sung vocal language."""
    vad_audio = None
    asr_audio = None
    vad_source: str | None = None
    asr_source: str | None = None
    vocal_profile = None
    need_audio = bool(reference_cfg.enable_asr or reference_cfg.enable_audio_align)
    if need_audio and eff_video_path and Path(eff_video_path).is_file():
        try:
            audio_res = extract_audio_for_vad_and_asr(eff_video_path, cache_dir=art_path)
            vad_audio = audio_res.get("vad_audio")
            asr_audio = audio_res.get("asr_audio")
            vad_source = audio_res.get("vad_source")
            asr_source = audio_res.get("asr_source")
            if vad_audio is not None and np.any(vad_audio != 0):
                vocal_profile = compute_vocal_activity_profile(
                    vad_audio,
                    is_isolated_vocals=(vad_source in ("demucs", "midside_hpss")),
                )
        except Exception as exc:
            logger.warning("Audio processing failed for %s: %s", eff_video_path, exc)

    cached_asr_lang: str | None = None
    if (
        reference_cfg.enable_asr
        and asr_audio is not None
        and reference_cfg.vocal_lang.strip().lower() == "auto"
    ):
        cached_asr_lang = load_cached_asr_language(
            asr_audio,
            art_path,
            audio_source_label=asr_source or "",
        )
    cfg_meta = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    try:
        sample_fps = float(cfg_meta.get("sample_fps") or 0.0)
    except (TypeError, ValueError):
        sample_fps = 0.0
    sample_interval_ms = int(1000 / max(0.1, sample_fps)) if sample_fps > 0 else 1000

    # Position-invariant multilingual lockstep verification (rescues left/right/mid/harmony lyrics)
    event_verif = verify_multilingual_lyric_events(
        tracks,
        frame_width=frame_width,
        frame_height=frame_height,
        duration_ms=duration_ms,
        vocal_profile=vocal_profile,
        human_labels=human_labels,
        title=m_title,
        artist=m_artist,
        channel=m_channel,
        sample_interval_ms=sample_interval_ms,
    )
    updated_pairs = list(prelim_pairs)
    updated_langs = list(tracks_langs)
    if event_verif.verified_track_ids:
        existing_pairs = set(updated_pairs)
        for tr in tracks:
            if not isinstance(tr, dict):
                continue
            tid = str(tr.get("track_id", ""))
            if tid not in event_verif.verified_track_ids:
                continue
            feats = tr.get("features") or {}
            t_lang = event_verif.lang_overrides.get(tid) or (
                feats.get("lang") or feats.get("line_lang") or "und"
                if isinstance(feats, dict)
                else "und"
            )
            segs = [s for s in (tr.get("segments") or []) if isinstance(s, dict) and str(s.get("text") or "").strip()]
            texts = [str(s["text"]).strip() for s in segs] if segs else (
                [str(feats.get("dominant_text") or "").strip()] if isinstance(feats, dict) else []
            )
            for txt in texts:
                if txt and (t_lang, txt) not in existing_pairs:
                    updated_pairs.append((t_lang, txt))
                    existing_pairs.add((t_lang, txt))
                    if t_lang and t_lang != "und":
                        updated_langs.append(t_lang)

    vocal_lang = resolve_vocal_language(
        updated_langs,
        explicit_lang=reference_cfg.vocal_lang,
        audio_16k=asr_audio if reference_cfg.enable_asr else None,
        vocal_profile=vocal_profile,
        metadata=meta,
        detected_audio_lang=cached_asr_lang,
    )
    return (
        vad_audio,
        asr_audio,
        vad_source,
        asr_source,
        vocal_profile,
        sample_interval_ms,
        event_verif,
        vocal_lang,
        updated_pairs,
    )


def _load_reference_candidates(
    art_path: Path,
    video_id: str,
    manifest: dict[str, Any],
    prelim_pairs: list[tuple[str, str]],
    vocal_lang: str | None,
    *,
    m_title: str,
    m_artist: str,
    m_channel: str,
    duration_ms: int,
    title: str | None,
    artist: str | None,
    reference_text: str | None,
    use_online_reference: bool,
    no_caption_fallback: bool,
    source_url: str | None,
    ref_cache: Path | None,
    reference_cfg: ReferenceConfig,
) -> tuple[list[ReferenceBundle], list[str], str, list[str], ReferenceBundle | None]:
    """Resolve manual, LRCLIB, or cached YouTube caption reference candidates and preselect primary."""
    ocr_buckets = _group_ocr_lines_by_lang(prelim_pairs)
    eligible_buckets = _eligible_ocr_buckets(ocr_buckets)
    ref_ocr_lines = _pick_fetch_ocr_lines(
        ocr_buckets,
        vocal_lang,
        repair_romaji=reference_cfg.repair_romaji,
    )

    reference_lines: list[str] = []
    reference_source = ""
    reference_warnings: list[str] = []
    ref_candidates: list[ReferenceBundle] = []
    preselected: tuple[ReferenceBundle | None, float] | None = None
    if reference_text and reference_text.strip():
        lines = parse_reference_text(reference_text, source="manual")
        manual_bundle = ReferenceBundle(lines=lines, source="manual", provider="manual")
        ref_candidates = [manual_bundle]
        reference_lines = [l.text for l in lines]
        reference_source = "manual"
    elif use_online_reference:
        ref_q = parse_reference_query(
            title=m_title,
            channel=m_channel,
            duration_ms=duration_ms,
        )
        lookup_title = m_title if (title and title.strip()) else ref_q.track
        lookup_artist = m_artist if (artist and artist.strip()) else ref_q.artist
        ref_q.track = lookup_title
        ref_q.artist = lookup_artist
        ref_cache = ref_cache or reference_cache_dir(art_path)
        ref_candidates = [
            b for b in fetch_reference_candidates(
                ref_q,
                ocr_lines=ref_ocr_lines or None,
                max_candidates=5,
                cache_dir=ref_cache,
            )
            if b and b.lines
        ]
        if ref_candidates and eligible_buckets:
            preselected = _select_best_ref_bundle_for_buckets(
                eligible_buckets,
                ref_candidates,
                repair_romaji=reference_cfg.repair_romaji,
            )
            if preselected[1] < reference_cfg.min_whole_song_ocr_coverage:
                ref_candidates = []
                preselected = None
                if "reference_low_ocr_coverage" not in reference_warnings:
                    reference_warnings.append("reference_low_ocr_coverage")
        if not ref_candidates and not no_caption_fallback:
            from lyra_ocr.lyric.captions import (
                fetch_youtube_caption_bundle,
                resolve_caption_video_ref,
            )

            caption_ref = resolve_caption_video_ref(
                source_url or "",
                video_id,
                manifest,
            )
            if caption_ref:
                caption_query = ReferenceQuery(
                    track=caption_ref,
                    duration_ms=duration_ms,
                    raw_title=caption_ref,
                )
                caption_key = reference_cache_key(
                    caption_query,
                    provider="youtube_captions",
                )
                caption_bundle = load_cached_reference_bundle(
                    ref_cache,
                    caption_key,
                    max_age_seconds=CAPTION_CACHE_TTL_SECONDS,
                )
                if caption_bundle is None:
                    caption_bundle = fetch_youtube_caption_bundle(
                        caption_ref,
                        ocr_lines=ref_ocr_lines or None,
                    )
                    if caption_bundle is None:
                        caption_bundle = ReferenceBundle(
                            provider="youtube",
                            warnings=["caption_lookup_empty"],
                        )
                    save_cached_reference_bundle(
                        ref_cache,
                        caption_key,
                        caption_bundle,
                        caption_query,
                    )
                if caption_bundle.lines:
                    ref_candidates = [caption_bundle]
                    preselected = None
                else:
                    reference_warnings.extend(caption_bundle.warnings)
            else:
                reference_warnings.append("caption_source_unresolved")
        if ref_candidates:
            reference_lines = [l.text for l in ref_candidates[0].lines]

    # Validate online reference candidates against preliminary OCR language buckets before
    # letting select_cues use a candidate to rescue non_lyric tracks.
    primary_ref_bundle: ReferenceBundle | None = None
    if ref_candidates:
        if preselected is None:
            preselected = _select_best_ref_bundle_for_buckets(
                eligible_buckets,
                ref_candidates,
                repair_romaji=reference_cfg.repair_romaji,
            )
        best_pre, best_pre_cov = preselected
        if best_pre is not None and (
            best_pre.source == "manual"
            or not eligible_buckets
            or best_pre_cov >= reference_cfg.min_whole_song_ocr_coverage
        ):
            primary_ref_bundle = best_pre
    return ref_candidates, reference_lines, reference_source, reference_warnings, primary_ref_bundle


def _align_layers_with_references(
    cues: list[LyricCue],
    ref_candidates: list[ReferenceBundle],
    reference_lines: list[str],
    reference_source: str,
    reference_warnings: list[str],
    *,
    vocal_lang: str | None,
    asr_transcript: ASRTranscript | None,
    asr_for_lang_ops: ASRTranscript | None,
    vocal_profile: np.ndarray | None,
    duration_ms: int,
    sample_interval_ms: int,
    reference_cfg: ReferenceConfig,
    use_ml_structured: bool = False,
    color_by_track: dict[Any, tuple[float, float, float]] | None = None,
    multicut_stats_acc: MulticutStats | None = None,
) -> tuple[list[LyricCue], str, int, int, list[str], list[str]]:
    """Run Step 5 per-layer pre-dedupe, reference selection, synced/plain alignment, and gap fill."""
    n_reference_matches = 0
    n_reference_gap_fills = 0
    out_warnings = list(reference_warnings)
    ref_bundle_warnings: list[str] = []
    candidates = list(ref_candidates)

    if cues and not candidates and reference_lines:
        candidates = [
            ReferenceBundle(
                lines=[ReferenceLine(text=t) for t in reference_lines],
                source=reference_source,
                provider="manual" if reference_source == "manual" else "",
            )
        ]

    if not (cues and (candidates or (asr_transcript is not None and reference_cfg.enable_asr_text_replacement))):
        return cues, reference_source, n_reference_matches, n_reference_gap_fills, out_warnings, ref_bundle_warnings

    layer_groups: dict[Any, list[LyricCue]] = defaultdict(list)
    for c in cues:
        layer_groups[c.layer_id].append(c)
    grp_cfg = DEFAULT_GROUPING_THRESHOLDS
    eff_fade_gap = (
        max(grp_cfg.fade_max_gap_ms, int(round(sample_interval_ms * 1.25)))
        if sample_interval_ms > 0
        else grp_cfg.fade_max_gap_ms
    )
    max_flicker_gap = max(grp_cfg.merge_overlap_gap_ms, eff_fade_gap)
    for lid in list(layer_groups.keys()):
        layer_groups[lid] = sorted(
            _merge_duplicate_cues_pass(
                layer_groups[lid],
                asr_for_lang_ops,
                grp_cfg,
                sample_interval_ms=sample_interval_ms,
                max_gap_ms=max_flicker_gap,
            ),
            key=lambda c: (c.start_ms, c.end_ms),
        )

    norm_vocal = (vocal_lang or "").strip().lower()
    ordered_layer_ids = sorted(
        layer_groups.keys(),
        key=lambda lid: (
            0
            if (norm_vocal and (vote_layer_lang([c.lang for c in layer_groups[lid] if c.lang]) or "").lower() == norm_vocal)
            else 1,
            -len(layer_groups[lid]),
        ),
    )
    primary_layer_cues = _select_primary_layer_cues(
        [c for lc in layer_groups.values() for c in lc],
        vocal_lang,
    )

    processed_cues: list[LyricCue] = []
    for layer_id in ordered_layer_ids:
        layer_cues = layer_groups[layer_id]
        layer_lang = vote_layer_lang([c.lang for c in layer_cues if c.lang])
        layer_ref_candidates: list[ReferenceBundle] = []
        for cand in candidates:
            selected = select_reference_lines(
                cand,
                layer_lang,
                repair_romaji=reference_cfg.repair_romaji,
            )
            if selected and selected.lines:
                layer_ref_candidates.append(selected)

        if (
            not layer_ref_candidates
            and asr_transcript is not None
            and reference_cfg.enable_asr_text_replacement
            and is_asr_compatible_layer(layer_lang, vocal_lang)
        ):
            asr_ref = asr_to_reference_bundle(asr_transcript, target_lang=layer_lang)
            if asr_ref and asr_ref.lines:
                layer_ref_candidates = [asr_ref]

        if layer_ref_candidates:
            best_bundle, best_cov = select_best_ref_bundle(
                [c.text for c in layer_cues], layer_ref_candidates
            )
            is_manual_bundle = best_bundle is not None and best_bundle.source == "manual"
            if best_bundle is not None and (
                is_manual_bundle or best_cov >= reference_cfg.min_whole_song_ocr_coverage
            ):
                layer_ref_source = best_bundle.source or reference_source
                ref_bundle_warnings.extend(best_bundle.warnings)
                layer_changed = False
                pre_align_sig = _cue_group_signature(layer_cues)
                if best_bundle.synced:
                    align_res = align_reference(
                        layer_cues,
                        best_bundle,
                        source=layer_ref_source,
                        config=reference_cfg,
                    )
                    n_reference_matches += int(align_res.replaced_count)
                    if not reference_source and align_res.replaced_count:
                        reference_source = layer_ref_source
                    layer_cues, overlap_warnings = reconcile_reference_overlaps(
                        layer_cues,
                        best_bundle,
                        matched_pairs=align_res.matched_pairs,
                        config=reference_cfg,
                    )
                    layer_cues, gap_res = fill_reference_gaps(
                        layer_cues,
                        best_bundle,
                        config=reference_cfg,
                        source=layer_ref_source,
                        duration_ms=duration_ms,
                        matched_pairs=align_res.matched_pairs,
                        vocal_profile=vocal_profile,
                    )
                    n_reference_gap_fills += int(gap_res.n_filled)
                    if not reference_source and gap_res.n_filled:
                        reference_source = layer_ref_source
                    out_warnings.extend(overlap_warnings)
                    out_warnings.extend(gap_res.warnings)
                    layer_changed = (
                        bool(align_res.replaced_count or gap_res.n_filled)
                        or _cue_group_signature(layer_cues) != pre_align_sig
                    )
                else:
                    other_layer_cues = [
                        c for other_lid, lc in layer_groups.items() if other_lid != layer_id for c in lc
                    ]
                    prev_len = len(layer_cues)
                    layer_cues, align_res = align_and_fill_plain_reference(
                        layer_cues,
                        [best_bundle],
                        other_layer_cues=other_layer_cues or None,
                        asr_transcript=asr_for_lang_ops,
                        vocal_profile=vocal_profile,
                        vocal_lang=vocal_lang,
                        config=reference_cfg,
                    )
                    filled_delta = max(0, len(layer_cues) - prev_len)
                    n_reference_matches += int(align_res.replaced_count)
                    n_reference_gap_fills += filled_delta
                    if not reference_source and (align_res.replaced_count or filled_delta):
                        reference_source = layer_ref_source
                    layer_changed = (
                        bool(align_res.replaced_count or filled_delta)
                        or _cue_group_signature(layer_cues) != pre_align_sig
                    )

                for gc in layer_cues:
                    if gc.layer_id is None and layer_id is not None:
                        gc.layer_id = layer_id
                    if not gc.lang or gc.lang == "und":
                        gc.lang = layer_lang

                if layer_changed:
                    if use_ml_structured:
                        layer_cues, mc_stats = multicut_dedupe_and_group_with_stats(
                            layer_cues,
                            asr_transcript=asr_for_lang_ops,
                            primary_layer_cues=primary_layer_cues,
                            sample_interval_ms=sample_interval_ms,
                            color_by_track=color_by_track,
                        )
                        if multicut_stats_acc is not None:
                            _accumulate_multicut_stats(multicut_stats_acc, mc_stats)
                    else:
                        layer_cues = dedupe_and_group(
                            layer_cues,
                            asr_transcript=asr_for_lang_ops,
                            primary_layer_cues=primary_layer_cues,
                            sample_interval_ms=sample_interval_ms,
                        )
                layer_groups[layer_id] = layer_cues
                if layer_changed and ordered_layer_ids and layer_id == ordered_layer_ids[0]:
                    primary_layer_cues = _select_primary_layer_cues(
                        [c for lc in layer_groups.values() for c in lc],
                        vocal_lang,
                    )
            elif best_bundle is not None and not is_manual_bundle:
                if "reference_low_ocr_coverage" not in out_warnings:
                    out_warnings.append("reference_low_ocr_coverage")

        processed_cues.extend(layer_cues)

    return (
        processed_cues,
        reference_source,
        n_reference_matches,
        n_reference_gap_fills,
        out_warnings,
        ref_bundle_warnings,
    )


def _cue_group_signature(
    cues: list[LyricCue],
) -> tuple[tuple[int, int, str, str, str, float], ...]:
    return tuple(
        sorted(
            (c.start_ms, c.end_ms, c.text, str(c.layer_id), c.lang, c.y_center)
            for c in cues
        )
    )


def _accumulate_multicut_stats(acc: MulticutStats, delta: MulticutStats) -> None:
    acc.n_input_cues += delta.n_input_cues
    acc.n_output_cues += delta.n_output_cues
    acc.n_components += delta.n_components
    acc.max_component_size = max(acc.max_component_size, delta.max_component_size)
    acc.n_ilp_solves += delta.n_ilp_solves
    acc.solver_time_ms += delta.solver_time_ms
    acc.total_time_ms += delta.total_time_ms


def _refine_and_sync_cues(
    cues: list[LyricCue],
    tracks: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
    *,
    did_pre_consolidate: bool,
    vocal_lang: str | None,
    asr_transcript: ASRTranscript | None,
    asr_for_lang_ops: ASRTranscript | None,
    vocal_profile: np.ndarray | None,
    vad_audio: Any,
    asr_audio: Any,
    vad_source: str | None,
    duration_ms: int,
    frame_width: int,
    frame_height: int,
    m_title: str,
    m_artist: str,
    m_channel: str,
    sample_interval_ms: int,
    include_review: bool,
    correction_cfg: CorrectionConfig,
    reference_cfg: ReferenceConfig,
    post_step4_sig: tuple[tuple[int, int, str, str, str, float], ...] | None = None,
    use_ml_structured: bool = False,
    color_by_track: dict[Any, tuple[float, float, float]] | None = None,
    multicut_stats_acc: MulticutStats | None = None,
) -> tuple[list[LyricCue], list[str]]:
    """Run Step 6 consolidation/grouping/sharing/audit/ASR-align/forced-align and parallel sync."""
    def _run_grouping(
        cur_cues: list[LyricCue],
        primary_cues: list[LyricCue] | None,
    ) -> list[LyricCue]:
        if use_ml_structured:
            grouped, mc_stats = multicut_dedupe_and_group_with_stats(
                cur_cues,
                asr_transcript=asr_for_lang_ops,
                primary_layer_cues=primary_cues,
                sample_interval_ms=sample_interval_ms,
                color_by_track=color_by_track,
            )
            if multicut_stats_acc is not None:
                _accumulate_multicut_stats(multicut_stats_acc, mc_stats)
            return grouped
        return dedupe_and_group(
            cur_cues,
            asr_transcript=asr_for_lang_ops,
            primary_layer_cues=primary_cues,
            sample_interval_ms=sample_interval_ms,
        )

    if not did_pre_consolidate:
        primary_layer_cues = _select_primary_layer_cues(cues, vocal_lang)
        if primary_layer_cues is not None:
            cues = _run_grouping(cues, primary_layer_cues)
        pre_consol_sig = _cue_group_signature(cues)
        cues = consolidate_language_layers(
            cues,
            asr_transcript=asr_for_lang_ops,
            resolve_multiline=False,
        )
        need_post_dedupe = (
            primary_layer_cues is None or _cue_group_signature(cues) != pre_consol_sig
        )
    else:
        need_post_dedupe = True

    if need_post_dedupe:
        primary_layer_cues = _select_primary_layer_cues(cues, vocal_lang)
        cues = _run_grouping(cues, primary_layer_cues)

    cues = share_solitary_cross_layer_cues(
        cues,
        vocal_profile=vocal_profile,
        title=m_title,
        artist=m_artist,
        channel=m_channel,
    )
    if post_step4_sig is None or _cue_group_signature(cues) != post_step4_sig:
        cues = filter_boundary_unvoiced_and_distractor_cues(
            cues,
            skipped,
            duration_ms=duration_ms,
            title=m_title,
            artist=m_artist,
            channel=m_channel,
            asr_transcript=asr_transcript,
            vocal_profile=vocal_profile,
            include_review=include_review,
        )

    cues, audit_warnings = audit_and_recover_missing_lyrics(
        cues,
        tracks,
        skipped,
        frame_width=frame_width,
        frame_height=frame_height,
        correction_config=correction_cfg,
        vocal_profile=vocal_profile if reference_cfg.enable_vocal_gap_audit else None,
        asr_transcript=asr_transcript,
        include_review=include_review,
        duration_ms=duration_ms,
    )

    # Refresh audio_evidence on cues added after Step 4 (e.g. reference gap-fills or audit rescues)
    if vocal_profile is not None or asr_transcript is not None:
        cls_cfg = DEFAULT_CLASSIFICATION_THRESHOLDS
        for cue in cues:
            if cue.audio_evidence != "missing":
                continue
            vr = (
                vocal_active_ratio(vocal_profile, cue.start_ms, cue.end_ms)
                if vocal_profile is not None
                else None
            )
            asr_sc = (
                asr_vocal_gate_score(cue, asr_transcript)
                if asr_transcript is not None
                else 0.0
            )
            if (vr is not None and vr >= cls_cfg.boundary_gate_vocal_ratio_min) or asr_sc > 0.0:
                cue.audio_evidence = "voiced"
            elif vr is not None:
                cue.audio_evidence = "unvoiced"

    if asr_transcript is not None and reference_cfg.enable_asr:
        asr_target_cues = [
            c for c in cues if is_asr_compatible_layer(c.lang, vocal_lang)
        ]
        if asr_target_cues:
            try:
                align_cues_words_with_asr(asr_target_cues, asr_transcript)
            except Exception as exc:
                logger.warning("ASR word alignment failed: %s", exc)
            else:
                for cue in cues:
                    if "asr_word_aligned" in cue.qa_flags:
                        cue.audio_evidence = "voiced"
                        had_asr_unvoiced = (
                            "asr_unvoiced" in cue.qa_flags
                            or "asr_unvoiced" in cue.review_reasons
                        )
                        if "asr_unvoiced" in cue.qa_flags:
                            cue.qa_flags = [f for f in cue.qa_flags if f != "asr_unvoiced"]
                        if "asr_unvoiced" in cue.review_reasons:
                            cue.review_reasons = [r for r in cue.review_reasons if r != "asr_unvoiced"]
                        if (
                            had_asr_unvoiced
                            and not cue.review_reasons
                            and "reference_uncertain" not in cue.qa_flags
                            and cue.decision != "review"
                        ):
                            cue.review_required = False

    align_audio = vad_audio if vad_source in ("demucs", "midside_hpss") else asr_audio
    align_is_isolated = vad_source in ("demucs", "midside_hpss")
    if align_audio is not None and getattr(reference_cfg, "enable_audio_align", True):
        try:
            cues = align_cues_with_audio(
                cues,
                align_audio,
                is_isolated_vocals=align_is_isolated,
                generate_fallback_words=False,
            )
        except Exception as exc:
            logger.warning("Forced alignment failed: %s", exc)

    cues = synchronize_parallel_layer_timestamps(
        cues,
        preferred_lang=vocal_lang,
        allow_word_realign=True,
    )
    if asr_transcript is not None and reference_cfg.enable_asr:
        realign_targets = [
            c
            for c in cues
            if is_asr_compatible_layer(c.lang, vocal_lang)
            and not c.words
            and "asr_word_aligned" not in c.qa_flags
            and c.timing_source == "cross_layer"
        ]
        if realign_targets:
            try:
                align_cues_words_with_asr(realign_targets, asr_transcript)
            except Exception as exc:
                logger.warning("Post-sync ASR word re-alignment failed: %s", exc)
    return cues, audit_warnings


def _export_lrc_and_cues(
    out_path: Path,
    cues_json_path: Path,
    art_path: Path,
    cues: list[LyricCue],
    metadata: LrcMetadata,
    *,
    video_id: str,
    eff_video_path: str,
    duration_ms: int,
    tracker_name: str,
    skipped: list[dict[str, Any]],
    target_options: dict[str, Any],
    reference_source: str,
    n_reference_matches: int,
    n_reference_gap_fills: int,
    reference_warnings: list[str],
    ref_bundle_warnings: list[str],
    primary_ref_bundle: ReferenceBundle | None,
    eff_enhanced: bool,
    vocal_lang: str | None,
    enable_asr: bool,
) -> dict[str, Any]:
    """Export per-layer LRC files, record count parity warnings, and write .cues.json."""
    eff_preferred_lang = vocal_lang or "auto"
    export_res = write_lrc_layers(
        out_path,
        cues,
        metadata,
        enhanced=eff_enhanced,
        preferred_lang=eff_preferred_lang,
        consolidate=False,
    )
    exported_cues = export_res.get("cues", cues)
    for dropped in export_res.get("dropped_cues", []):
        skipped.append({
            "track_id": dropped.source_track_ids[0] if dropped.source_track_ids else None,
            "segment_id": dropped.source_segment_ids[0] if dropped.source_segment_ids else None,
            "reason": "ghost_layer_dropped",
            "label": "non_lyric",
            "decision": "reject",
            "text": dropped.text,
        })
    layers_meta = export_res.get("layers", [])
    primary_lang = export_res.get("primary", {}).get("lang", "")

    ref_warnings = list(reference_warnings)
    if len(layers_meta) >= 2:
        layer_counts = {
            str(lm.get("lang") or lm.get("layer_id")): int(lm.get("n_cues", 0))
            for lm in layers_meta
            if int(lm.get("n_cues", 0)) >= DEFAULT_GROUPING_THRESHOLDS.audit_major_layer_min_cues
        }
        if len(layer_counts) >= 2 and len(set(layer_counts.values())) > 1:
            summary = ", ".join(f"{k}={v}" for k, v in layer_counts.items())
            ref_warnings.append(f"layer_cue_count_mismatch: {summary}")

    if ref_bundle_warnings:
        ref_warnings.extend(ref_bundle_warnings)
    elif primary_ref_bundle is not None:
        ref_warnings.extend(primary_ref_bundle.warnings)

    target_options["asr_transcript_sha1"] = _asr_transcript_digest(
        art_path, enable_asr=enable_asr
    )
    write_cues_json(
        cues_json_path,
        exported_cues,
        metadata,
        video_id=video_id,
        video_path=eff_video_path,
        duration_ms=duration_ms,
        tracker=tracker_name,
        skipped=skipped,
        options=target_options,
        has_labels=(art_path / "labels.jsonl").is_file(),
        reference_source=reference_source,
        n_reference_matches=n_reference_matches,
        n_reference_gap_fills=n_reference_gap_fills,
        reference_warnings=ref_warnings,
        layers=layers_meta,
        primary_lang=primary_lang,
        enhanced=eff_enhanced,
        preferred_lang=eff_preferred_lang,
    )

    return {
        "video_id": video_id,
        "out_lrc": str(out_path),
        "out_cues_json": str(cues_json_path),
        "n_cues": len(exported_cues),
        "n_skipped": len(skipped),
        "review_required": sum(1 for c in exported_cues if c.review_required),
        "skipped": skipped,
        "video_path": eff_video_path,
        "reference_source": reference_source,
        "n_reference_matches": n_reference_matches,
        "n_reference_gap_fills": n_reference_gap_fills,
        "reference_warnings": ref_warnings,
        "layers": layers_meta,
        "primary_lang": primary_lang,
        "cached": False,
    }


def _run_asr_and_gates(
    art_path: Path,
    eff_video_path: str,
    cues: list[LyricCue],
    skipped: list[dict[str, Any]],
    *,
    asr_audio: Any,
    asr_source: str | None,
    vocal_lang: str | None,
    vocal_profile: np.ndarray | None,
    duration_ms: int,
    m_title: str,
    m_artist: str,
    m_channel: str,
    include_review: bool,
    reference_cfg: ReferenceConfig,
) -> tuple[list[LyricCue], ASRTranscript | None, ASRTranscript | None, bool]:
    """Run Step 4 ASR transcription, boundary/audio-evidence gates, and optional pre-ref consolidation."""
    asr_transcript = None
    if reference_cfg.enable_asr:
        cached_asr_path = art_path / "asr_transcript.json"
        if asr_audio is not None:
            try:
                asr_transcript = transcribe_audio_words(
                    asr_audio,
                    cache_dir=art_path,
                    language=vocal_lang,
                    audio_source_label=asr_source or "",
                )
            except Exception as exc:
                logger.warning("Word-level ASR failed for %s: %s", eff_video_path, exc)
        elif cached_asr_path.is_file():
            asr_transcript = load_asr_transcript(cached_asr_path, expected_language=vocal_lang)

    cues = filter_boundary_unvoiced_and_distractor_cues(
        cues, skipped, duration_ms=duration_ms, title=m_title, artist=m_artist, channel=m_channel,
        asr_transcript=asr_transcript, vocal_profile=vocal_profile, include_review=include_review,
    )
    cues = _evaluate_audio_evidence_and_gate(
        cues, skipped, vocal_profile=vocal_profile, asr_transcript=asr_transcript, include_review=include_review,
    )
    # Language-scoped ASR text/word ops require a resolved vocal_lang; keep full
    # asr_transcript strictly for language-agnostic vocal/boundary gating above.
    asr_for_lang_ops = asr_transcript if vocal_lang is not None else None

    did_pre_consolidate = False
    if cues:
        lids_by_lang: dict[str, set[Any]] = defaultdict(set)
        for c in cues:
            if c.layer_id is not None and c.lang and c.lang != "und":
                lids_by_lang[c.lang].add(c.layer_id)
        if any(len(lids) >= 2 for lids in lids_by_lang.values()):
            cues = consolidate_language_layers(
                cues,
                asr_transcript=asr_for_lang_ops,
                resolve_multiline=False,
            )
            did_pre_consolidate = True
    return cues, asr_transcript, asr_for_lang_ops, did_pre_consolidate


def build_lrc_from_artifacts(
    artifacts_dir: str | Path,
    out_lrc: str | Path,
    *,
    video_path: str | Path | None = None,
    include_review: bool = False,
    correct_method: str = "dictionary",
    refine: bool = False,
    offset_ms: int = 0,
    title: str | None = None,
    artist: str | None = None,
    force: bool = False,
    correction_config: CorrectionConfig | None = None,
    reference_text: str | None = None,
    use_online_reference: bool = False,
    no_caption_fallback: bool = False,
    reference_config: ReferenceConfig | None = None,
    source_url: str | None = None,
    enhanced: bool | None = None,
    use_ml_structured: bool = False,
    use_vlm_hybrid: bool = False,
    vlm_client: Any = None,
    vlm_config: Any = None,
    vlm_cache_dir: str | Path | None = None,
    vlm_dry_run: bool = False,
    vlm_preview_dir: str | Path | None = None,
) -> dict[str, Any]:
    art_path = Path(artifacts_dir)
    out_path = Path(out_lrc)
    correction_cfg = correction_config or CorrectionConfig(
        method=correct_method,
        repair_romaji=reference_config.repair_romaji if reference_config is not None else CorrectionConfig.repair_romaji,
    )
    reference_cfg = reference_config or ReferenceConfig(
        repair_romaji=correction_config.repair_romaji if correction_config is not None else ReferenceConfig.repair_romaji,
    )
    eff_enhanced = bool(reference_cfg.enhanced_lrc) if enhanced is None else bool(enhanced)
    ref_cfg_cache = asdict(reference_cfg)
    ref_cfg_cache.pop("enhanced_lrc", None)

    target_options = {
        "cache_version": BUILD_CACHE_VERSION,
        "include_review": bool(include_review),
        "correct_method": str(correction_cfg.method),
        "refine": bool(refine),
        "offset_ms": int(offset_ms),
        "title": title or "",
        "artist": artist or "",
        # Gate/repair thresholds and ASR digest are part of the analysis cache
        # signature; `enhanced` / `enhanced_lrc` are excluded so toggling export format re-exports.
        "correction_config": asdict(correction_cfg),
        "reference_config": ref_cfg_cache,
        "source_url": source_url or "",
        "reference": _reference_signature(
            reference_text,
            use_online_reference,
            title,
            artist,
            no_caption_fallback,
        ),
        "no_caption_fallback": bool(no_caption_fallback),
        "asr_transcript_sha1": _asr_transcript_digest(
            art_path, enable_asr=bool(reference_cfg.enable_asr)
        ),
    }
    if use_ml_structured:
        target_options["use_ml_structured"] = True
    if use_vlm_hybrid:
        target_options["use_vlm_hybrid"] = True

    ref_cache = reference_cache_dir(art_path) if use_online_reference else None
    cues_json_path = out_path.with_suffix(".cues.json")
    if not force:
        cached = _try_load_cached_build(
            art_path, out_path, cues_json_path, target_options,
            video_path=video_path, use_online_reference=use_online_reference,
            ref_cache=ref_cache, eff_enhanced=eff_enhanced, vocal_lang_opt=reference_cfg.vocal_lang,
        )
        if cached is not None:
            return cached

    manifest, tracks, human_labels = load_artifacts(art_path)
    if not tracks:
        raise ValueError(
            f"No tracks found in artifacts directory '{art_path}'. "
            "Please run the Lyra OCR pipeline first or provide valid artifacts."
        )

    video_id = manifest.get("video_id") or art_path.name
    eff_video_path = str(video_path) if video_path else (manifest.get("video_path") or "")
    probe = manifest.get("probe") if isinstance(manifest.get("probe"), dict) else {}
    try:
        duration_ms = int(float(probe.get("duration") or 0.0) * 1000)
    except (TypeError, ValueError):
        duration_ms = 0
    frame_width = probe.get("width") or 1280
    frame_height = probe.get("height") or 720
    manifest_cfg = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    try:
        manifest_fps = float(manifest_cfg.get("sample_fps") or 0.0)
    except (TypeError, ValueError):
        manifest_fps = 0.0
    init_sample_interval_ms = int(round(1000.0 / manifest_fps)) if manifest_fps > 0 else 0
    color_by_track: dict[Any, tuple[float, float, float]] = {}
    ml_layer_summary: dict[str, Any] = {}
    multicut_stats_acc = MulticutStats()
    if use_ml_structured:
        ml_layers = refresh_dict_tracks_layers_ml(
            tracks,
            frame_width,
            frame_height,
            duration_ms,
            sample_interval_ms=init_sample_interval_ms,
            artifact_dir=art_path,
        )
        ml_layer_summary = {
            "total_layers": len(ml_layers),
            "lyric_layers": sum(1 for l in ml_layers if l.kind == "lyric"),
            "overlay_layers": sum(1 for l in ml_layers if l.kind == "overlay"),
            "sparse_layers": sum(1 for l in ml_layers if l.kind == "sparse"),
            "lyric_langs": [l.lang for l in ml_layers if l.kind == "lyric"],
        }
        for tr in tracks:
            if not isinstance(tr, dict):
                continue
            feats = tr.get("features") or {}
            clab = feats.get("color_lab") if isinstance(feats, dict) else None
            tid = tr.get("track_id")
            if tid is not None and isinstance(clab, list) and len(clab) == 3:
                color_by_track[tid] = (float(clab[0]), float(clab[1]), float(clab[2]))
    else:
        refresh_dict_tracks_layers(
            tracks,
            frame_width,
            frame_height,
            duration_ms,
            sample_interval_ms=init_sample_interval_ms,
        )

    tracker_raw = manifest.get("tracker")
    tracker_name = tracker_raw.get("name", "bytetrack") if isinstance(tracker_raw, dict) else (tracker_raw or "bytetrack")
    meta = manifest.get("metadata") if isinstance(manifest.get("metadata"), dict) else {}
    m_channel = str(meta.get("channel", "") or manifest.get("channel", "") or "")
    m_title = title if title is not None else (meta.get("title") or "")
    if artist is not None and str(artist).strip():
        m_artist = str(artist).strip()
    elif meta.get("artist") and str(meta.get("artist")).strip():
        m_artist = str(meta.get("artist")).strip()
    else:
        # Do not blindly copy channel into artist unless parsed from "Artist - Title" in video title
        parsed_q = parse_reference_query(m_title, channel="")
        m_artist = parsed_q.artist if parsed_q.artist else ""
    metadata = LrcMetadata(title=m_title or "", artist=m_artist or "", offset_ms=offset_ms)

    if use_ml_structured:
        reclassify_meta = dict(meta)
        if m_title:
            reclassify_meta["title"] = m_title
        if m_artist:
            reclassify_meta["artist"] = m_artist
        if m_channel:
            reclassify_meta["channel"] = m_channel
        n_reclassified = reclassify_dict_tracks_after_ml_layers(
            tracks,
            metadata=reclassify_meta,
            video_duration_ms=duration_ms,
            frame_width=frame_width,
            frame_height=frame_height,
            sample_interval_ms=init_sample_interval_ms,
            human_labels=human_labels,
        )
        ml_layer_summary["n_tracks_reclassified"] = n_reclassified

    vlm_report = None
    if use_vlm_hybrid:
        from lyra_ocr.vlm.pipeline import run_vlm_hybrid_stage

        vlm_report = run_vlm_hybrid_stage(
            art_path,
            tracks,
            frame_width=frame_width,
            frame_height=frame_height,
            client=vlm_client,
            config=vlm_config,
            cache_dir=vlm_cache_dir,
            dry_run=vlm_dry_run,
            preview_dir=vlm_preview_dir,
        )
        if (
            vlm_report.strip_result.n_vlm_repairs_accepted > 0
            or vlm_report.strip_result.n_review_rescued > 0
        ):
            if use_ml_structured:
                ml_layers = refresh_dict_tracks_layers_ml(
                    tracks,
                    frame_width,
                    frame_height,
                    duration_ms,
                    sample_interval_ms=init_sample_interval_ms,
                    artifact_dir=art_path,
                )
                prev_reclassified = ml_layer_summary.get("n_tracks_reclassified", 0)
                ml_layer_summary = {
                    "total_layers": len(ml_layers),
                    "lyric_layers": sum(1 for l in ml_layers if l.kind == "lyric"),
                    "overlay_layers": sum(1 for l in ml_layers if l.kind == "overlay"),
                    "sparse_layers": sum(1 for l in ml_layers if l.kind == "sparse"),
                    "lyric_langs": [l.lang for l in ml_layers if l.kind == "lyric"],
                    "n_tracks_reclassified": prev_reclassified,
                }
                color_by_track = {}
                for tr in tracks:
                    if not isinstance(tr, dict):
                        continue
                    feats = tr.get("features") or {}
                    clab = feats.get("color_lab") if isinstance(feats, dict) else None
                    tid = tr.get("track_id")
                    if tid is not None and isinstance(clab, (list, tuple)) and len(clab) == 3:
                        color_by_track[tid] = (float(clab[0]), float(clab[1]), float(clab[2]))
            else:
                refresh_dict_tracks_layers(
                    tracks,
                    frame_width,
                    frame_height,
                    duration_ms,
                    sample_interval_ms=init_sample_interval_ms,
                )

    # 1-2. Preliminary OCR lines, decoupled VAD/ASR audio extraction, lockstep verification, vocal LID
    prelim_pairs, tracks_langs = _extract_preliminary_ocr_lines_and_langs(tracks, human_labels)
    (
        vad_audio, asr_audio, vad_source, asr_source, vocal_profile,
        sample_interval_ms, event_verif, vocal_lang, prelim_pairs,
    ) = _prepare_audio_and_events(
        art_path, eff_video_path, manifest, tracks, human_labels, prelim_pairs, tracks_langs,
        meta=meta, m_title=m_title, m_artist=m_artist, m_channel=m_channel,
        frame_width=frame_width, frame_height=frame_height, duration_ms=duration_ms,
        reference_cfg=reference_cfg,
    )

    ref_candidates, reference_lines, reference_source, reference_warnings, primary_ref_bundle = (
        _load_reference_candidates(
            art_path, video_id, manifest, prelim_pairs, vocal_lang,
            m_title=m_title, m_artist=m_artist, m_channel=m_channel, duration_ms=duration_ms,
            title=title, artist=artist, reference_text=reference_text,
            use_online_reference=use_online_reference, no_caption_fallback=no_caption_fallback,
            source_url=source_url, ref_cache=ref_cache, reference_cfg=reference_cfg,
        )
    )
    select_ref_lines = [l.text for l in primary_ref_bundle.lines] if primary_ref_bundle else None
    select_ref_source = (
        (primary_ref_bundle.source or ("lrclib" if select_ref_lines else ""))
        if primary_ref_bundle
        else ""
    )

    # 3. Cue selection and optional visual timing refinement
    cues, skipped = select_cues(
        tracks, human_labels, include_review=include_review, video_id=video_id,
        correct_method=correct_method, frame_width=frame_width, frame_height=frame_height,
        sample_interval_ms=sample_interval_ms, config=correction_cfg,
        reference_lines=select_ref_lines, reference_bundle=primary_ref_bundle,
        reference_source=select_ref_source, reference_config=reference_cfg,
        vocal_lang=vocal_lang, verified_lockstep_track_ids=event_verif.verified_track_ids,
        track_lang_overrides=event_verif.lang_overrides,
    )
    for cue in cues:
        if cue.timing_source == "ocr":
            cue.timing = {"ocr_ms": cue.start_ms, "ocr_end_ms": cue.end_ms, "sample_interval_ms": sample_interval_ms}
    if refine:
        try:
            from lyra_ocr.lyric.timing import refine_timings
            cues = refine_timings(cues, eff_video_path, manifest, str(art_path), enabled=True)
        except Exception as e:
            logger.warning("Refine timings failed, falling back to coarse: %s", e)

    # 4. ASR transcription, boundary/audio-evidence gates, and optional pre-reference consolidation
    cues, asr_transcript, asr_for_lang_ops, did_pre_consolidate = _run_asr_and_gates(
        art_path, eff_video_path, cues, skipped,
        asr_audio=asr_audio, asr_source=asr_source, vocal_lang=vocal_lang, vocal_profile=vocal_profile,
        duration_ms=duration_ms, m_title=m_title, m_artist=m_artist, m_channel=m_channel,
        include_review=include_review, reference_cfg=reference_cfg,
    )
    post_step4_sig = _cue_group_signature(cues)

    # 5. Per-layer reference alignment
    cues, reference_source, n_reference_matches, n_reference_gap_fills, reference_warnings, ref_bundle_warnings = (
        _align_layers_with_references(
            cues, ref_candidates, reference_lines, reference_source, reference_warnings,
            vocal_lang=vocal_lang, asr_transcript=asr_transcript, asr_for_lang_ops=asr_for_lang_ops,
            vocal_profile=vocal_profile, duration_ms=duration_ms, sample_interval_ms=sample_interval_ms,
            reference_cfg=reference_cfg,
            use_ml_structured=use_ml_structured,
            color_by_track=color_by_track or None,
            multicut_stats_acc=multicut_stats_acc if use_ml_structured else None,
        )
    )
    if not n_reference_matches and not n_reference_gap_fills:
        reference_source = ""

    # 6. Consolidation, grouping, sharing, audit, ASR word alignment, forced alignment, parallel sync
    cues, audit_warnings = _refine_and_sync_cues(
        cues, tracks, skipped, did_pre_consolidate=did_pre_consolidate, vocal_lang=vocal_lang,
        asr_transcript=asr_transcript, asr_for_lang_ops=asr_for_lang_ops, vocal_profile=vocal_profile,
        vad_audio=vad_audio, asr_audio=asr_audio, vad_source=vad_source, duration_ms=duration_ms,
        frame_width=frame_width, frame_height=frame_height, m_title=m_title, m_artist=m_artist,
        m_channel=m_channel, sample_interval_ms=sample_interval_ms, include_review=include_review,
        correction_cfg=correction_cfg, reference_cfg=reference_cfg, post_step4_sig=post_step4_sig,
        use_ml_structured=use_ml_structured,
        color_by_track=color_by_track or None,
        multicut_stats_acc=multicut_stats_acc if use_ml_structured else None,
    )
    reference_warnings.extend(audit_warnings)

    # 7. Export LRC layers and .cues.json
    res = _export_lrc_and_cues(
        out_path, cues_json_path, art_path, cues, metadata,
        video_id=video_id, eff_video_path=eff_video_path, duration_ms=duration_ms,
        tracker_name=tracker_name, skipped=skipped, target_options=target_options,
        reference_source=reference_source, n_reference_matches=n_reference_matches,
        n_reference_gap_fills=n_reference_gap_fills, reference_warnings=reference_warnings,
        ref_bundle_warnings=ref_bundle_warnings, primary_ref_bundle=primary_ref_bundle,
        eff_enhanced=eff_enhanced, vocal_lang=vocal_lang, enable_asr=bool(reference_cfg.enable_asr),
    )
    if use_ml_structured:
        ctc_diag: dict[str, Any] = {}
        if vocal_profile is not None or asr_transcript is not None:
            from lyra_ocr.audio.ctc_align import select_best_ctc_backend

            ctc_backend = select_best_ctc_backend(
                vocal_profile=vocal_profile,
                asr_transcript=asr_transcript,
            )
            primary_cues = _select_primary_layer_cues(cues, vocal_lang) or cues
            llrs: list[float] = []
            svocals: list[float] = []
            for c in primary_cues:
                sc = ctc_backend.score_text_window(c.text, c.start_ms, c.end_ms)
                if np.isfinite(sc.llr_sung):
                    llrs.append(float(sc.llr_sung))
                svocals.append(float(sc.s_vocal))
            ctc_diag = {
                "backend": ctc_backend.name,
                "n_scored": len(llrs),
                "mean_llr_sung": round(float(np.mean(llrs)), 4) if llrs else None,
                "mean_s_vocal": round(float(np.mean(svocals)), 4) if svocals else None,
            }
        res["ml_structured_metrics"] = {
            "layers": ml_layer_summary,
            "n_tracks_with_color": len(color_by_track),
            "multicut": {
                "n_components": multicut_stats_acc.n_components,
                "max_component_size": multicut_stats_acc.max_component_size,
                "n_ilp_solves": multicut_stats_acc.n_ilp_solves,
                "solver_time_ms": round(multicut_stats_acc.solver_time_ms, 3),
                "total_time_ms": round(multicut_stats_acc.total_time_ms, 3),
            },
            "ctc": ctc_diag,
        }
    if vlm_report is not None:
        res["vlm_hybrid"] = vlm_report.to_dict()
    return res


def build_lrc_from_video(
    video_path: str | Path,
    out_lrc: str | Path,
    *,
    artifacts_dir: str | Path | None = None,
    tracker: str = "bytetrack",
    fps: float = 2.0,
    start_sec: float = 0.0,
    source_url: str = "",
    max_frames: int | None = None,
    title: str = "",
    channel: str = "",
    device: str = "auto",
    rec_batch_size: int = 8,
    dedup: bool = False,
    frame_source: str = "pipe",
    force: bool = False,
    **build_kwargs: Any,
) -> dict[str, Any]:
    v_path = Path(video_path)
    if artifacts_dir is None:
        art_dir = Path("./lyra_output") / v_path.stem
    else:
        art_dir = Path(artifacts_dir)

    tracks_json_path = art_dir / "tracks.json"
    manifest_json_path = art_dir / "manifest.json"

    needs_pipeline = force or not (tracks_json_path.exists() and manifest_json_path.exists())

    if not needs_pipeline:
        try:
            manifest_data = json.loads(manifest_json_path.read_text(encoding="utf-8"))
            if not isinstance(manifest_data, dict):
                manifest_data = {}
            # 1. Tracker check
            tracker_raw = manifest_data.get("tracker")
            manifest_tracker = tracker_raw.get("name") if isinstance(tracker_raw, dict) else None
            if manifest_tracker is not None and manifest_tracker != tracker:
                needs_pipeline = True

            # 2. Config check
            manifest_cfg = manifest_data.get("config")
            if not isinstance(manifest_cfg, dict):
                manifest_cfg = {}
            if "sample_fps" in manifest_cfg and abs(float(manifest_cfg["sample_fps"]) - float(fps)) > 1e-4:
                needs_pipeline = True
            if "start_sec" in manifest_cfg and abs(float(manifest_cfg.get("start_sec", 0.0)) - float(start_sec)) > 1e-4:
                needs_pipeline = True
            if "sample_frames" in manifest_cfg and manifest_cfg.get("sample_frames") != max_frames:
                needs_pipeline = True
            if "dedup" in manifest_cfg and bool(manifest_cfg.get("dedup")) != dedup:
                needs_pipeline = True

            # 3. Config hash check if available
            manifest_hash = manifest_data.get("config_hash")
            if manifest_hash and not needs_pipeline:
                try:
                    from lyra_ocr.pipeline import _config_hash, resolve_runtime
                    runtime = resolve_runtime(device, rec_batch_size)
                    expected_hash = _config_hash(
                        fps=fps,
                        start_sec=start_sec,
                        max_frames=max_frames,
                        tracker=tracker,
                        title=title,
                        channel=channel,
                        device=runtime.device,
                        rec_batch_size=runtime.rec_batch_size,
                        dedup=dedup,
                        frame_source=frame_source,
                    )
                    if manifest_hash != expected_hash:
                        needs_pipeline = True
                except Exception:
                    pass

            # 4. Video identity check
            manifest_vpath = manifest_data.get("video_path")
            if manifest_vpath and v_path.exists():
                try:
                    if Path(manifest_vpath).resolve() != v_path.resolve():
                        needs_pipeline = True
                except Exception:
                    pass
        except Exception as e:
            logger.warning("Manifest config check failed: %s", e)
            needs_pipeline = True

    if needs_pipeline:
        if not v_path.exists():
            raise FileNotFoundError(f"Video file not found: {v_path}")

        from lyra_ocr.pipeline import run_phase1_pipeline

        run_phase1_pipeline(
            video_path=str(v_path),
            out_dir=str(art_dir),
            fps=fps,
            start_sec=start_sec,
            max_frames=max_frames,
            device=device,
            rec_batch_size=rec_batch_size,
            tracker=tracker,
            title=title,
            channel=channel,
            dedup=dedup,
            frame_source=frame_source,
            source_url=source_url,
            force=force,
        )

    effective_force = force or needs_pipeline
    eff_artist = (build_kwargs.pop("artist", None) or "").strip() or None
    eff_title = title or build_kwargs.pop("title", None)
    build_kwargs.pop("force", None)
    return build_lrc_from_artifacts(
        artifacts_dir=art_dir,
        out_lrc=out_lrc,
        video_path=v_path,
        title=eff_title or None,
        artist=eff_artist or None,
        source_url=source_url,
        force=effective_force,
        **build_kwargs,
    )
