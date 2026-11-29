from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from lyra_ocr.config import DEFAULT_GROUPING_THRESHOLDS
from lyra_ocr.labels import load_labels_jsonl
from lyra_ocr.lang import get_language_profile
from lyra_ocr.lyric.correct import build_corpus_vocab, correct_text
from lyra_ocr.lyric.models import CorrectionConfig, CorrectionInfo, LyricCue, ReferenceConfig
from lyra_ocr.lyric.reference import best_reference_similarity, line_similarity
from lyra_ocr.lyric.text_repair import oov_ratio, text_quality
from lyra_ocr.track import string_similarity


def load_artifacts(artifacts_dir: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return (manifest, tracks, human_labels) with human_labels keyed by str(track_id)."""
    p = Path(artifacts_dir)

    # 1. Manifest
    manifest_path = p / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded_manifest, dict):
                manifest = loaded_manifest
        except Exception:
            manifest = {}

    # 2. Tracks
    tracks_path = p / "tracks.json"
    tracks: list[dict[str, Any]] = []
    if tracks_path.exists():
        try:
            raw_tracks = json.loads(tracks_path.read_text(encoding="utf-8"))
            if isinstance(raw_tracks, dict) and "tracks" in raw_tracks:
                raw_list = raw_tracks["tracks"]
            elif isinstance(raw_tracks, list):
                raw_list = raw_tracks
            else:
                raw_list = []
            tracks = [t for t in raw_list if isinstance(t, dict)] if isinstance(raw_list, list) else []
        except Exception:
            tracks = []

    # 3. Human labels
    labels_path = p / "labels.jsonl"
    human_labels: dict[str, dict[str, Any]] = {}
    if labels_path.exists():
        records = load_labels_jsonl(labels_path)
        for (_, tid), row in records.items():
            if not isinstance(row, dict):
                continue
            if row.get("annotator") == "silver_lyrics_alignment":
                continue
            human_labels[str(tid)] = row

    return manifest, tracks, human_labels


def _segment_confidence(seg: dict[str, Any], track: dict[str, Any]) -> float | None:
    """Return the segment OCR confidence, or None when it was never recorded.

    Older artifacts (and hand-written fixtures) omit confidence. Treating a
    missing value as 0.0 would gate every such cue, so unknown stays unknown and
    the confidence gate is skipped for that cue.
    """
    features = track.get("features") or {}
    if not isinstance(features, dict):
        features = {}
    for container, key in (
        (seg, "confidence"),
        (track, "confidence"),
        (features, "avg_confidence"),
    ):
        if key in container and container.get(key) is not None:
            try:
                return float(container[key])
            except (TypeError, ValueError):
                continue
    return None


def _seg_occ_count(seg: dict[str, Any]) -> int:
    n = seg.get("num_occurrences")
    if n is not None:
        return int(n)
    s = int(seg.get("start_ms", 0))
    e = int(seg.get("end_ms", s))
    return 1 if e <= s else 2


def _segments_text_overlap_score(text_a: str, text_b: str) -> float:
    """Return positive overlap length when two segment texts share substring/affix fade text."""
    a = re.sub(r"\s+", "", (text_a or "").lower())
    b = re.sub(r"\s+", "", (text_b or "").lower())
    if not a or not b:
        return 0.0
    min_len = min(len(a), len(b))
    if a in b or b in a:
        return float(min_len)
    pref = 0
    while pref < min_len and a[pref] == b[pref]:
        pref += 1
    suff = 0
    while suff < min_len and a[-1 - suff] == b[-1 - suff]:
        suff += 1
    best_affix = max(pref, suff)
    is_cjk = bool(re.search(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]", a + b))
    sim = string_similarity(a, b)
    sim_threshold = (
        DEFAULT_GROUPING_THRESHOLDS.segment_cjk_min_similarity
        if is_cjk
        else DEFAULT_GROUPING_THRESHOLDS.segment_non_cjk_min_similarity
    )
    if sim >= sim_threshold:
        return max(float(best_affix), sim * min_len)
    min_ratio = 0.35 if is_cjk else 0.70
    if best_affix >= 10 or best_affix >= min_ratio * min_len:
        return float(best_affix)
    return 0.0


def _merge_single_occ_jitter_segments(
    work: list[dict[str, Any]],
    max_boundary_gap_ms: int,
) -> list[dict[str, Any]]:
    """Collapse adjacent 1-occurrence OCR jitter segments into a single highest-confidence segment."""
    merged: list[dict[str, Any]] = [dict(work[0])]
    for nxt in work[1:]:
        cur = merged[-1]
        cur_start = int(cur.get("start_ms", 0))
        cur_end = int(cur.get("end_ms", cur_start))
        nxt_start = int(nxt.get("start_ms", 0))
        nxt_end = int(nxt.get("end_ms", nxt_start))
        gap = max(0, nxt_start - cur_end, cur_start - nxt_end)
        if (
            gap <= max_boundary_gap_ms
            and _segments_text_overlap_score(str(cur.get("text", "")), str(nxt.get("text", ""))) > 0.0
        ):
            cur_conf = float(cur.get("confidence") or 0.0)
            nxt_conf = float(nxt.get("confidence") or 0.0)
            cur_text = str(cur.get("text", ""))
            nxt_text = str(nxt.get("text", ""))
            if (nxt_conf, len(nxt_text.strip())) > (cur_conf, len(cur_text.strip())):
                cur["text"] = nxt_text
                if nxt.get("confidence") is not None:
                    cur["confidence"] = nxt["confidence"]
            cur["start_ms"] = min(cur_start, nxt_start)
            cur["end_ms"] = max(cur_end, nxt_end)
            cur["num_occurrences"] = _seg_occ_count(cur) + _seg_occ_count(nxt)
        else:
            merged.append(dict(nxt))
    return merged


def consolidate_track_segments(
    segments: list[dict[str, Any]],
    max_boundary_gap_ms: int = 1500,
) -> list[dict[str, Any]]:
    """Absorb 1-occurrence boundary fade/crossfade segments into adjacent dominant segments."""
    if len(segments) <= 1:
        return [dict(s) for s in segments]

    work = sorted(
        (dict(s) for s in segments),
        key=lambda s: (int(s.get("start_ms", 0)), int(s.get("end_ms", 0))),
    )

    if all(_seg_occ_count(s) <= 1 for s in work):
        return _merge_single_occ_jitter_segments(work, max_boundary_gap_ms)

    changed = True
    while changed and len(work) > 1:
        changed = False
        for i, seg in enumerate(work):
            s_start = int(seg.get("start_ms", 0))
            s_end = int(seg.get("end_ms", s_start))
            s_occ = _seg_occ_count(seg)
            if not (s_occ <= 1 or s_end <= s_start):
                continue

            seg_text = str(seg.get("text", ""))
            seg_compact_len = max(1, len(re.sub(r"\s+", "", seg_text)))

            best_candidate: tuple[float, int, int] | None = None
            for nb_idx in (i - 1, i + 1):
                if nb_idx < 0 or nb_idx >= len(work):
                    continue
                nb = work[nb_idx]
                nb_start = int(nb.get("start_ms", 0))
                nb_end = int(nb.get("end_ms", nb_start))
                nb_occ = _seg_occ_count(nb)
                if nb_occ < 2 or nb_end <= nb_start:
                    continue
                gap = max(0, s_start - nb_end, nb_start - s_end)
                if gap > max_boundary_gap_ms:
                    continue
                overlap = _segments_text_overlap_score(seg_text, str(nb.get("text", "")))
                if overlap <= 0.0:
                    continue
                cand = (overlap / seg_compact_len, -gap, nb_idx)
                if best_candidate is None or cand > best_candidate:
                    best_candidate = cand

            if best_candidate is not None:
                target = work[best_candidate[2]]
                target_start = int(target.get("start_ms", 0))
                target_end = int(target.get("end_ms", target_start))
                target["start_ms"] = min(target_start, s_start)
                target["end_ms"] = max(target_end, s_end)
                target["num_occurrences"] = _seg_occ_count(target) + s_occ
                work.pop(i)
                changed = True
                break

    return work


def _quality_gate(
    conf: float | None,
    quality: float,
    n_words: int,
    oov: float,
    config: CorrectionConfig,
) -> str:
    """Return a review reason for unreadable text, or an empty string."""
    if conf is not None and conf < config.min_ocr_confidence:
        return "low_ocr_confidence"
    if (
        conf is not None
        and conf < config.review_ocr_confidence
        and quality < config.min_text_quality
    ):
        return "low_text_quality"
    if quality < config.min_text_quality_hard:
        return "low_text_quality"
    # High OCR confidence can still be attached to unreadable text (blurred or
    # stylized 360p lines). Multi-word lines below this floor are not lyrics.
    if n_words >= config.min_gate_words and quality < config.min_text_quality_multiword:
        return "low_text_quality"
    if n_words >= config.min_gate_words and oov >= config.max_oov_ratio:
        return "low_text_quality"
    return ""


def select_cues(
    tracks: list[dict[str, Any]],
    human_labels: dict[str, dict[str, Any]],
    *,
    include_review: bool = False,
    video_id: str = "",
    correct_method: str = "dictionary",
    frame_width: int = 1280,
    frame_height: int = 720,
    config: CorrectionConfig | None = None,
    reference_lines: list[str] | None = None,
    reference_bundle: Any = None,
    reference_source: str = "",
    reference_config: ReferenceConfig | None = None,
    sample_interval_ms: int = 1000,
) -> tuple[list[LyricCue], list[dict[str, Any]]]:
    accepted_cues: list[LyricCue] = []
    skipped_records: list[dict[str, Any]] = []
    cfg = config if config is not None else CorrectionConfig(method=correct_method)
    ref_cfg = reference_config if reference_config is not None else ReferenceConfig()
    # Quality/OOV scoring and medoid clustering both need corpus frequencies.
    corpus_vocab: dict[str, int] = build_corpus_vocab(tracks, human_labels=human_labels)

    eff_ref_source = reference_source
    eff_ref_lines: list[str] = []
    if reference_bundle is not None:
        eff_ref_source = eff_ref_source or getattr(reference_bundle, "source", "")
        eff_ref_lines = [getattr(l, "text", str(l)) for l in getattr(reference_bundle, "lines", [])]
    elif reference_lines:
        eff_ref_lines = list(reference_lines)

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
        layer_id = features.get("layer_id")
        track_lang = features.get("lang") or features.get("line_lang") or "und"

        # Spatial info
        bbox = track.get("bbox", [])
        mean_centroid = features.get("mean_centroid")
        if mean_centroid and len(mean_centroid) >= 2:
            x_center = float(mean_centroid[0])
            y_center = float(mean_centroid[1])
        elif bbox and len(bbox) >= 4:
            x_center = float((bbox[0] + bbox[2]) / 2.0 / max(1, frame_width))
            y_center = float((bbox[1] + bbox[3]) / 2.0 / max(1, frame_height))
        else:
            x_center = 0.0
            y_center = 0.0

        # Segment-level evaluation
        segments = track.get("segments") or []
        if not isinstance(segments, list):
            segments = []
        segments = consolidate_track_segments([seg for seg in segments if isinstance(seg, dict)])
        if not segments:
            fallback_seg: dict[str, Any] = {
                "segment_id": None,
                "start_ms": track.get("start_ms", 0),
                "end_ms": track.get("end_ms", 0),
                "text": features.get("dominant_text", ""),
            }
            fallback_conf = _segment_confidence({}, track)
            if fallback_conf is not None:
                fallback_seg["confidence"] = fallback_conf
            segments = [fallback_seg]

        for seg in segments:
            seg_id = seg.get("segment_id")
            h_seg = human_labels.get(f"{tid}.{seg_id}") if seg_id is not None else None
            seg_h = h_seg if (h_seg and (h_seg.get("human_label") or h_seg.get("human_decision") or "tracking_error" in h_seg)) else h

            # 1. Label and decision determination (segment preferred, fallback to track)
            if seg_h.get("human_label"):
                seg_label = seg_h["human_label"]
                seg_decision = seg_h.get("human_decision") or ("accept" if seg_label == "lyric" else "reject")
            elif seg_h.get("human_decision"):
                seg_label = track.get("label", "non_lyric")
                seg_decision = seg_h["human_decision"]
            else:
                seg_label = track.get("label", "non_lyric")
                seg_decision = track.get("decision", "review")

            # 2. Tracking error check (segment-specific takes precedence, else track-level)
            is_tracking_error = bool(h_seg.get("tracking_error")) if (h_seg and "tracking_error" in h_seg) else bool(h.get("tracking_error"))
            if is_tracking_error:
                skipped_records.append({
                    "track_id": track.get("track_id"),
                    "segment_id": seg_id,
                    "reason": "tracking_error",
                    "label": seg_label,
                    "decision": seg_decision,
                    "text": seg.get("text", "") or features.get("dominant_text", ""),
                })
                continue

            # 3. Acceptance condition per segment
            is_ref_rescued = False
            seg_text_raw = seg.get("text", "") or features.get("dominant_text", "")
            seg_dur = (seg.get("end_ms", 0) - seg.get("start_ms", 0)) or (track.get("end_ms", 0) - track.get("start_ms", 0))
            eff_seg_dur = seg_dur if seg_dur > 0 else sample_interval_ms
            qa_flags = list(track.get("qa_flags") or [])

            # Conservative rescue:
            # Trusted manual or LRCLIB reference can rescue a non_lyric track.
            # Human labels always win, and known card/credit/overlay subtypes
            # remain rejected even when their text happens to match a lyric.
            has_human_label = bool(seg_h.get("human_label") or seg_h.get("human_decision"))
            blocked_rescue_flags = {
                "intro_bounded_card",
                "intro_credit_pattern",
                "intro_outro_signoff",
                "metadata_title_match",
                "metadata_channel_match",
                "metadata_artist_match",
                "only_intro_outro",
                "social_handle_tag",
                "split_title_card_fragment",
                "boundary_credit_or_signoff",
                "boundary_unvoiced_or_credit",
            }
            valid_rescue_source = eff_ref_source in (
                "manual",
                "lrclib_synced",
                "lrclib_plain",
                "lrclib_romanized",
            )
            if (
                seg_label != "lyric"
                and not has_human_label
                and ref_cfg.rescue_non_lyric
                and valid_rescue_source
                and eff_seg_dur >= 1000
                and not any(f in qa_flags for f in blocked_rescue_flags)
                and (len(seg_text_raw.split()) >= 2 or any("\u4e00" <= ch <= "\u9fff" for ch in seg_text_raw))
                and eff_ref_lines
            ):
                # For Romaji or Romanized references, compare space-stripped strings to tolerate word boundary variations
                if track_lang == "ja-Latn" or eff_ref_source == "lrclib_romanized":
                    raw_no_space = re.sub(r"\s+", "", seg_text_raw.lower())
                    best_sim = max(
                        (line_similarity(raw_no_space, re.sub(r"\s+", "", rl.lower())) for rl in eff_ref_lines),
                        default=0.0,
                    )
                    threshold = min(0.75, ref_cfg.replace_similarity)
                else:
                    best_sim = best_reference_similarity(seg_text_raw, eff_ref_lines)
                    threshold = ref_cfg.replace_similarity

                if best_sim >= threshold:
                    seg_label = "lyric"
                    seg_decision = "accept"
                    is_ref_rescued = True
                    qa_flags.append("reference_rescue")

            if seg_decision == "reject":
                is_accepted = False
            else:
                is_chorus_rescue = (
                    "potential_chorus" in qa_flags
                    or (seg_label == "lyric" and "title_match_outside_intro" in qa_flags)
                )
                is_accepted = (seg_label == "lyric") and (
                    seg_decision == "accept"
                    or (include_review and seg_decision == "review")
                    or is_chorus_rescue
                )

            if not is_accepted:
                reason = "non_lyric" if seg_label != "lyric" else "review"
                rec: dict[str, Any] = {
                    "track_id": track.get("track_id"),
                    "segment_id": seg_id,
                    "reason": reason,
                    "label": seg_label,
                    "decision": seg_decision,
                    "text": seg_text_raw,
                }
                if has_human_label:
                    if seg_h.get("human_label"):
                        rec["human_label"] = seg_h["human_label"]
                    rec["human_decision"] = seg_h.get("human_decision") or seg_decision
                skipped_records.append(rec)
                continue

            # 4. Text resolution & corrected_text
            # If multi-segment track, ONLY use segment-specific corrected text.
            # If single-segment or no segments, track-level corrected text is allowed.
            if h_seg and (h_seg.get("corrected_text") or "").strip():
                seg_human_text = h_seg["corrected_text"].strip()
            elif len(segments) <= 1 and (h.get("corrected_text") or "").strip():
                seg_human_text = h["corrected_text"].strip()
            else:
                seg_human_text = ""

            if seg_human_text:
                final_text = seg_human_text
                raw_text = seg.get("text") or features.get("dominant_text") or seg_human_text
                corr_info = CorrectionInfo(method="human", changed=True, confidence=1.0)
            else:
                final_text, raw_text, corr_info = correct_text(
                    track, tracks, cfg, vocab=corpus_vocab, segment=seg if seg_id is not None else None
                )

            if not final_text.strip():
                skipped_records.append({
                    "track_id": track.get("track_id"),
                    "segment_id": seg_id,
                    "reason": "empty_text",
                    "label": seg_label,
                    "decision": seg_decision,
                    "text": raw_text,
                })
                continue

            # 5. OCR-confidence / text-quality gate. Human corrections bypass it.
            seg_conf = _segment_confidence(seg, track)
            quality = text_quality(final_text, corpus_vocab)
            n_words = len(final_text.split())
            oov = oov_ratio(final_text, corpus_vocab)
            # A trusted reference line proves the OCR text is real lyrics even
            # when the garbled spelling trips the quality gate.
            reference_match = best_reference_similarity(final_text, eff_ref_lines)
            lang_profile = get_language_profile(track_lang)
            is_non_en = bool(track_lang and track_lang != "und" and lang_profile.bypass_en_oov_gate)
            is_trusted_lyric_layer = (
                features.get("layer_kind") == "lyric"
                and (seg_conf is None or seg_conf >= 0.70)
                and quality >= cfg.min_text_quality_hard
            )
            if seg_human_text or reference_match >= 0.55:
                gate_reason = ""
            elif is_non_en:
                gate_reason = (
                    "low_ocr_confidence"
                    if (seg_conf is not None and seg_conf < cfg.min_ocr_confidence)
                    else ""
                )
            elif is_trusted_lyric_layer:
                gate_reason = ""
            else:
                gate_reason = _quality_gate(seg_conf, quality, n_words, oov, cfg)
            if gate_reason and not include_review:
                skipped_records.append({
                    "track_id": track.get("track_id"),
                    "segment_id": seg_id,
                    "reason": gate_reason,
                    "label": seg_label,
                    "decision": "review",
                    "text": final_text,
                    "ocr_confidence": seg_conf,
                    "text_quality": round(float(quality), 4),
                    "qa_flags": [gate_reason],
                })
                continue

            cue_decision = "review" if gate_reason else seg_decision
            cue_flags = [gate_reason] if gate_reason else []
            if is_ref_rescued and "reference_rescue" not in cue_flags:
                cue_flags.append("reference_rescue")

            seg_start_ms = int(seg.get("start_ms", track.get("start_ms", 0)))
            seg_end_ms = int(seg.get("end_ms", seg_start_ms))
            if seg_end_ms <= seg_start_ms:
                seg_end_ms = seg_start_ms + 300

            cue = LyricCue(
                start_ms=seg_start_ms,
                end_ms=seg_end_ms,
                text=final_text,
                raw_text=raw_text,
                source_track_ids=[track.get("track_id")] if track.get("track_id") is not None else [],
                source_segment_ids=[seg_id] if seg_id is not None else [],
                confidence=float(seg_conf if seg_conf is not None else 0.0),
                decision=cue_decision,
                review_required=(cue_decision == "review"),
                bbox=bbox,
                x_center=x_center,
                y_center=y_center,
                correction=corr_info,
                qa_flags=cue_flags,
                ocr_confidence=seg_conf,
                text_quality=round(float(quality), 4),
                layer_id=layer_id,
                lang=track_lang,
            )
            accepted_cues.append(cue)

    return accepted_cues, skipped_records
