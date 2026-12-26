from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from lyra_ocr.classify import (
    BLOCKED_RESCUE_QA_FLAGS,
    is_credit_or_staff_text,
    strip_trailing_staff_credit,
)
from lyra_ocr.config import DEFAULT_GROUPING_THRESHOLDS
from lyra_ocr.labels import load_labels_jsonl
from lyra_ocr.lang import detect_line_lang, get_language_profile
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
        (features, "avg_confidence"),
    ):
        if key in container and container.get(key) is not None:
            try:
                return float(container[key])
            except (TypeError, ValueError):
                continue
    return None


from lyra_ocr.track import (
    _merge_single_occ_jitter_segments,
    _seg_occ_count,
    _segments_text_overlap_score,
    consolidate_track_segments,
    split_sustained_segment_transitions,
)


def _segment_spatial_info(
    seg: dict[str, Any],
    occurrences: list[dict[str, Any]],
    fallback_bbox: list[int],
    fallback_x: float,
    fallback_y: float,
    frame_width: int,
    frame_height: int,
) -> tuple[list[int], float, float]:
    """Return segment-local median bbox and normalized center when occurrence boxes exist."""
    if not occurrences:
        return list(fallback_bbox), fallback_x, fallback_y
    s_start = int(seg.get("start_ms", 0))
    s_end = int(seg.get("end_ms", s_start))
    boxes = [
        o["bbox"]
        for o in occurrences
        if isinstance(o, dict)
        and s_start <= int(o.get("timestamp_ms", -1)) <= s_end
        and isinstance(o.get("bbox"), list)
        and len(o["bbox"]) == 4
    ]
    if not boxes:
        return list(fallback_bbox), fallback_x, fallback_y
    mid = len(boxes) // 2
    med_bbox = [int(sorted(b[k] for b in boxes)[mid]) for k in range(4)]
    cx = float((med_bbox[0] + med_bbox[2]) / 2.0 / max(1, frame_width))
    cy = float((med_bbox[1] + med_bbox[3]) / 2.0 / max(1, frame_height))
    return med_bbox, cx, cy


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
    vocal_lang: str | None = None,
    verified_lockstep_track_ids: set[str] | None = None,
    track_lang_overrides: dict[str, str] | None = None,
) -> tuple[list[LyricCue], list[dict[str, Any]]]:
    accepted_cues: list[LyricCue] = []
    skipped_records: list[dict[str, Any]] = []
    cfg = config if config is not None else CorrectionConfig(method=correct_method)
    ref_cfg = reference_config if reference_config is not None else ReferenceConfig()
    norm_vocal_lang = (vocal_lang or "").strip().lower()
    # Quality/OOV scoring and medoid clustering both need corpus frequencies.
    corpus_vocab: dict[str, int] = build_corpus_vocab(tracks, human_labels=human_labels)

    # Identify spatial layers dominated by explicit staff/production credits so garbled
    # residue rows from a credit cluster (e.g. '下里 5') do not leak into lyrics.
    layer_totals: dict[Any, int] = {}
    layer_credits: dict[Any, int] = {}
    for tr in tracks:
        if not isinstance(tr, dict):
            continue
        feats = tr.get("features") or {}
        lid = feats.get("layer_id") if isinstance(feats, dict) else None
        if lid is None:
            continue
        txt = str(feats.get("dominant_text") or "").strip() if isinstance(feats, dict) else ""
        if not txt and tr.get("segments"):
            txt = str(tr["segments"][0].get("text") or "").strip()
        if not txt:
            continue
        layer_totals[lid] = layer_totals.get(lid, 0) + 1
        if is_credit_or_staff_text(txt):
            layer_credits[lid] = layer_credits.get(lid, 0) + 1
    credit_layer_ids = {
        lid
        for lid, total in layer_totals.items()
        if total >= 2 and (layer_credits.get(lid, 0) / total) >= 0.40
    }
    # Tracks that must never be absorbed as a preceding rejected opening half during
    # sliding-karaoke stitching (credit layers, human rejects, and already-accepted tracks).
    excluded_prev_track_ids: set[str] = set()
    for tr in tracks:
        if not isinstance(tr, dict):
            continue
        t_id = str(tr.get("track_id", ""))
        if not t_id:
            continue
        feats = tr.get("features") if isinstance(tr.get("features"), dict) else {}
        h_tr = human_labels.get(t_id) if isinstance(human_labels.get(t_id), dict) else {}
        is_human_any = bool(h_tr.get("human_label") or h_tr.get("human_decision") or h_tr.get("tracking_error"))
        is_accepted_other = (
            (verified_lockstep_track_ids and t_id in verified_lockstep_track_ids)
            or (tr.get("label") == "lyric" and (tr.get("decision") == "accept" or (include_review and tr.get("decision") == "review")))
        )
        if feats.get("layer_id") in credit_layer_ids or is_human_any or is_accepted_other:
            excluded_prev_track_ids.add(t_id)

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
        is_lockstep_verified = bool(
            verified_lockstep_track_ids and tid in verified_lockstep_track_ids
        )
        if track_lang_overrides and tid in track_lang_overrides:
            track_lang = track_lang_overrides[tid]
            layer_id = f"lang_override:{track_lang}"
        if not norm_vocal_lang or norm_vocal_lang in ("auto", "und"):
            is_primary_sung_lang = True
        else:
            is_primary_sung_lang = (
                not track_lang
                or track_lang == "und"
                or track_lang.strip().lower() == norm_vocal_lang
            )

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
        raw_segments = track.get("segments") or []
        if not isinstance(raw_segments, list):
            raw_segments = []
        segments = [seg for seg in raw_segments if isinstance(seg, dict)]
        track_occs = track.get("occurrences") or []
        if not isinstance(track_occs, list):
            track_occs = []
        has_seg_human_labels = any(
            f"{tid}.{seg.get('segment_id')}" in human_labels
            for seg in segments
            if seg.get("segment_id") is not None
        )
        if segments and track_occs and not has_seg_human_labels:
            segments = split_sustained_segment_transitions(segments, track_occs)
        if not has_seg_human_labels:
            segments = consolidate_track_segments(segments)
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
            if seg.get("start_ms") is not None and seg.get("end_ms") is not None:
                seg_dur = max(0, int(seg["end_ms"]) - int(seg["start_ms"]))
            else:
                seg_dur = max(0, int(track.get("end_ms", 0)) - int(track.get("start_ms", 0)))
            eff_seg_dur = seg_dur if seg_dur > 0 else sample_interval_ms
            qa_flags = list(track.get("qa_flags") or [])
            has_human_label = bool(seg_h.get("human_label") or seg_h.get("human_decision"))

            if (
                not has_human_label
                and not is_lockstep_verified
                and layer_id in credit_layer_ids
            ):
                skipped_records.append({
                    "track_id": track.get("track_id"),
                    "segment_id": seg_id,
                    "reason": "credit_layer_residue",
                    "label": "non_lyric",
                    "decision": "reject",
                    "text": seg_text_raw,
                })
                continue

            if not has_human_label and is_credit_or_staff_text(seg_text_raw):
                # If a confirmed non-credit lyric layer accidentally concatenated a trailing
                # CJK credit onto a long Latin/Romaji lyric (from older tracker output), strip
                # the credit suffix instead of dropping the entire lyric line.
                stripped = strip_trailing_staff_credit(seg_text_raw, min_latin_chars=15)
                if (
                    features.get("layer_kind") == "lyric"
                    and layer_id not in credit_layer_ids
                    and stripped != seg_text_raw.strip()
                ):
                    seg = dict(seg)
                    seg["text"] = stripped
                    seg_text_raw = stripped
                else:
                    skipped_records.append({
                        "track_id": track.get("track_id"),
                        "segment_id": seg_id,
                        "reason": "credit_or_staff_text",
                        "label": "non_lyric",
                        "decision": "reject",
                        "text": seg_text_raw,
                    })
                    continue

            # Guard against 1-frame cross-script flashes (e.g. Katakana scene text in EN band)
            # even when loading older tracks.json artifacts classified before this check existed.
            is_single_frame_raw = (
                len(track_occs) == 1
                and int(track.get("end_ms") or 0) <= int(track.get("start_ms") or 0)
            )
            seg_line_lang = str(features.get("line_lang") or "").strip().lower()
            track_lang_l = str(track_lang or "").strip().lower()
            if (
                not has_human_label
                and not is_lockstep_verified
                and is_single_frame_raw
                and seg_line_lang not in ("", "und", "und-latn")
                and track_lang_l not in ("", "und", "und-latn")
                and ((seg_line_lang in ("ja", "zh", "ko")) != (track_lang_l in ("ja", "zh", "ko")))
            ):
                skipped_records.append({
                    "track_id": track.get("track_id"),
                    "segment_id": seg_id,
                    "reason": "single_frame_cross_script",
                    "label": "non_lyric",
                    "decision": "reject",
                    "text": seg_text_raw,
                })
                continue

            # Conservative rescue:
            # Trusted manual or LRCLIB reference can rescue a non_lyric track.
            # Human labels always win, and known card/credit/overlay subtypes
            # remain rejected even when their text happens to match a lyric.
            seg_lockstep_verified = False
            if (
                is_lockstep_verified
                and not has_human_label
                and not any(f in qa_flags for f in BLOCKED_RESCUE_QA_FLAGS)
            ):
                seg_label = "lyric"
                seg_decision = "accept"
                seg_lockstep_verified = True
                if "multilingual_lockstep_verified" not in qa_flags:
                    qa_flags.append("multilingual_lockstep_verified")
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
                and not any(f in qa_flags for f in BLOCKED_RESCUE_QA_FLAGS)
                and (
                    len(seg_text_raw.split()) >= 2
                    or any(
                        ("\u3040" <= ch <= "\u30ff")
                        or ("\u3400" <= ch <= "\u4dbf")
                        or ("\u4e00" <= ch <= "\u9fff")
                        or ("\uac00" <= ch <= "\ud7af")
                        for ch in seg_text_raw
                    )
                )
                and eff_ref_lines
            ):
                # For Romaji or Romanized references, compare space-stripped strings to tolerate word boundary variations
                if track_lang == "ja-Latn" or eff_ref_source == "lrclib_romanized":
                    raw_no_space = re.sub(r"\s+", "", seg_text_raw.lower())
                    best_sim = max(
                        (line_similarity(raw_no_space, re.sub(r"\s+", "", rl.lower())) for rl in eff_ref_lines),
                        default=0.0,
                    )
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
            elif (
                (seg.get("vlm_repaired") or (features.get("vlm_repaired") and len(segments) <= 1))
                and (seg.get("text") or features.get("dominant_text"))
            ):
                final_text = str(seg.get("text") or features.get("dominant_text") or "").strip()
                raw_text = str(features.get("ctc_dominant_text") or final_text)
                corr_info = CorrectionInfo(
                    method="vlm_strip",
                    changed=(final_text != raw_text),
                    confidence=float(features.get("vlm_confidence") or seg.get("confidence") or 0.9),
                )
            else:
                final_text, raw_text, corr_info = correct_text(
                    track,
                    tracks,
                    cfg,
                    vocab=corpus_vocab,
                    segment=seg if seg_id is not None else None,
                    is_primary_sung_lang=is_primary_sung_lang,
                    frame_height=frame_height,
                    sample_interval_ms=sample_interval_ms,
                    excluded_prev_track_ids=excluded_prev_track_ids,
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
            effective_gate_lang = track_lang
            if (not effective_gate_lang or effective_gate_lang == "und") and corr_info.changed:
                detected_after_corr = detect_line_lang(final_text)
                if detected_after_corr and detected_after_corr != "und":
                    effective_gate_lang = detected_after_corr
            lang_profile = get_language_profile(effective_gate_lang)
            is_non_en = bool(effective_gate_lang and effective_gate_lang != "und" and lang_profile.bypass_en_oov_gate)
            is_trusted_lyric_layer = (
                (features.get("layer_kind") == "lyric" or seg_lockstep_verified)
                and (seg_conf is None or seg_conf >= 0.70)
                and quality >= cfg.min_text_quality_hard
            )
            is_human_accept = has_human_label and seg_label == "lyric" and seg_decision == "accept"
            if seg_human_text or is_human_accept:
                gate_reason = ""
            elif reference_match >= 0.55:
                gate_reason = (
                    "low_ocr_confidence"
                    if (
                        not valid_rescue_source
                        and seg_conf is not None
                        and seg_conf < cfg.min_ocr_confidence
                    )
                    else ""
                )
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

            cue_decision = (
                "review"
                if gate_reason
                else ("human_accept" if is_human_accept else seg_decision)
            )
            cue_flags = [gate_reason] if gate_reason else []
            if is_ref_rescued and "reference_rescue" not in cue_flags:
                cue_flags.append("reference_rescue")
            if seg_lockstep_verified and "multilingual_lockstep_verified" not in cue_flags:
                cue_flags.append("multilingual_lockstep_verified")
            for vlm_flag in (
                "vlm_hallucination_guarded",
                "vlm_strip_repaired",
                "vlm_strip_verified",
                "vlm_lyric_layer_support",
            ):
                if vlm_flag in qa_flags and vlm_flag not in cue_flags:
                    cue_flags.append(vlm_flag)

            seg_start_ms = int(seg.get("start_ms", track.get("start_ms", 0)))
            seg_end_ms = int(seg.get("end_ms", seg_start_ms))
            if seg_end_ms <= seg_start_ms:
                single_pad = (
                    min(300, max(100, sample_interval_ms // 2))
                    if sample_interval_ms > 0
                    else 300
                )
                seg_end_ms = seg_start_ms + single_pad

            seg_bbox, seg_x_center, seg_y_center = _segment_spatial_info(
                seg,
                track_occs,
                bbox,
                x_center,
                y_center,
                frame_width,
                frame_height,
            )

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
                bbox=seg_bbox,
                x_center=seg_x_center,
                y_center=seg_y_center,
                correction=corr_info,
                qa_flags=cue_flags,
                ocr_confidence=seg_conf,
                text_quality=round(float(quality), 4),
                layer_id=layer_id,
                lang=track_lang,
                text_source="ocr_repaired" if corr_info.changed else "ocr",
            )
            accepted_cues.append(cue)

    return accepted_cues, skipped_records
