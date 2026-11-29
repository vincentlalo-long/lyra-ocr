"""Two-pass sharpest-keyframe re-OCR with confidence-weighted multi-frame aggregation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import cv2
import numpy as np

from lyra_ocr.config import DEFAULT_OCR_PREPROCESS_THRESHOLDS, OcrPreprocessThresholds
from lyra_ocr.lang import detect_line_lang, get_language_profile
from lyra_ocr.ocr.detect import crop_quad
from lyra_ocr.ocr.engine import OCREngine, has_multicolor_strokes, normalize_text
from lyra_ocr.video.dedup import DEDUP_SIGNATURE_SIZE, frame_signature

_SPECIALIST_LATIN_LANGS = frozenset({"es", "vi", "ja-Latn", "und-Latn"})


def crop_sharpness_score(
    crop: np.ndarray | None,
    *,
    thresholds: OcrPreprocessThresholds | None = None,
) -> float:
    """Compute Laplacian-variance sharpness score, penalizing multicolor karaoke crops."""
    if crop is None or getattr(crop, "size", 0) == 0:
        return 0.0

    if crop.ndim == 3 and crop.shape[2] == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    elif crop.ndim == 3 and crop.shape[2] == 4:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGRA2GRAY)
    elif crop.ndim == 2:
        gray = crop
    else:
        return 0.0

    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if has_multicolor_strokes(crop, thresholds=thresholds):
        score *= 0.5
    return score


def _frame_sig_key(frame: np.ndarray) -> bytes:
    """Return a compact grayscale signature byte key for exact frame deduplication."""
    if frame.ndim == 3 and frame.shape[2] == 3:
        sig = frame_signature(frame)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        sig = cv2.resize(gray, DEDUP_SIGNATURE_SIZE, interpolation=cv2.INTER_AREA)
    elif frame.ndim == 2:
        sig = cv2.resize(frame, DEDUP_SIGNATURE_SIZE, interpolation=cv2.INTER_AREA)
    else:
        sig = frame
    return sig.tobytes()


def _occurrence_polygon(occ: dict[str, Any]) -> list[list[int | float]] | None:
    poly = occ.get("polygon")
    if poly is not None and len(poly) == 4:
        return poly
    bbox = occ.get("bbox")
    if bbox is not None and len(bbox) == 4:
        x1, y1, x2, y2 = bbox
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return None


def select_track_keyframes(
    track: dict[str, Any],
    frame_loader: Callable[[int], np.ndarray | None],
    *,
    max_k: int = 3,
    thresholds: OcrPreprocessThresholds | None = None,
) -> list[tuple[dict[str, Any], np.ndarray, float]]:
    """Select up to ``max_k`` sharpest, deduplicated interior keyframes for a track."""
    if max_k <= 0:
        return []

    occurrences = list(track.get("occurrences") or [])
    if not occurrences:
        return []

    cfg = thresholds or DEFAULT_OCR_PREPROCESS_THRESHOLDS
    ordered = sorted(
        occurrences,
        key=lambda occ: (
            int(occ.get("timestamp_ms") if occ.get("timestamp_ms") is not None else 0),
            int(occ.get("frame_id") if occ.get("frame_id") is not None else 0),
        ),
    )
    candidates = ordered[1:-1] if len(ordered) >= 4 else ordered

    seen_frame_ids: set[int] = set()
    seen_timestamps: set[int] = set()
    seen_sigs: set[bytes] = set()
    scored: list[tuple[int, dict[str, Any], np.ndarray, float]] = []

    for idx, occ in enumerate(candidates):
        fid = occ.get("frame_id")
        if fid is None:
            continue
        fid_int = int(fid)
        if fid_int in seen_frame_ids:
            continue

        ts = occ.get("timestamp_ms")
        if ts is not None and int(ts) in seen_timestamps:
            continue

        frame = frame_loader(fid_int)
        if frame is None or getattr(frame, "size", 0) == 0:
            continue

        sig_key = _frame_sig_key(frame)
        if sig_key in seen_sigs:
            continue

        poly = _occurrence_polygon(occ)
        if poly is None:
            continue

        crop = crop_quad(frame, poly, margin_px=cfg.crop_margin_px)
        if crop is None or getattr(crop, "size", 0) == 0:
            continue

        seen_frame_ids.add(fid_int)
        if ts is not None:
            seen_timestamps.add(int(ts))
        seen_sigs.add(sig_key)

        sharpness = crop_sharpness_score(crop, thresholds=cfg)
        scored.append((idx, occ, crop, sharpness))

    scored.sort(key=lambda item: (-item[3], item[0]))
    return [(occ, crop, sharpness) for _, occ, crop, sharpness in scored[:max_k]]


def _select_pass2_model(lang: str, cfg: OcrPreprocessThresholds) -> tuple[str, bool]:
    """Return ``(model_id, requires_specialist)`` for a track's language."""
    profile = get_language_profile(lang)
    if profile.code == "ko":
        return (profile.fallback_ocr_model_id or "korean_PP-OCRv5_rec_mobile", True)
    if profile.code in _SPECIALIST_LATIN_LANGS:
        return (cfg.pass2_default_model_id, True)
    return (cfg.pass2_default_model_id, False)


def _should_accept_reocr(
    best_text: str,
    best_mean_conf: float,
    best_vote_count: int,
    dominant_text: str,
    p1_dom_conf: float,
    cfg: OcrPreprocessThresholds,
) -> bool:
    """Guard high-confidence Pass-1 consensus from lower-confidence overwrites."""
    if not best_text or best_text == dominant_text:
        return False
    if not dominant_text:
        return True
    if p1_dom_conf >= cfg.pass2_trigger_confidence and best_mean_conf <= p1_dom_conf:
        return False
    if best_vote_count == 1 and best_mean_conf < p1_dom_conf:
        return False
    if best_mean_conf < p1_dom_conf - 0.05:
        return False
    return True


def reocr_track_keyframes(
    tracks: list[dict[str, Any]],
    engine: OCREngine,
    frame_loader: Callable[[int], np.ndarray | None],
    *,
    thresholds: OcrPreprocessThresholds | None = None,
) -> dict[int, dict[str, Any]]:
    """Run targeted Pass-2 re-OCR on sharpest track keyframes.

    Returns a diagnostic mapping ``{track_id: {"text", "confidence", "model_id",
    "keyframe_ids", "changed"}}`` without mutating ``tracks`` in place.
    """
    cfg = thresholds or DEFAULT_OCR_PREPROCESS_THRESHOLDS
    if not cfg.enable_pass2_reocr:
        return {}

    results: dict[int, dict[str, Any]] = {}

    for track in tracks:
        track_id = track.get("track_id")
        if track_id is None:
            continue

        features = track.get("features") or {}
        occurrences = track.get("occurrences") or []

        occ_texts: list[str] = []
        occ_confs: list[float] = []
        confs_for_text: dict[str, list[float]] = defaultdict(list)
        for occ in occurrences:
            t_norm = normalize_text(
                str(occ.get("text_norm") or occ.get("text_raw") or ""),
                form="NFC",
            )
            c_val = float(occ.get("confidence", 0.0) or 0.0)
            if t_norm:
                occ_texts.append(t_norm)
                confs_for_text[t_norm].append(c_val)
            occ_confs.append(c_val)

        dominant_text = normalize_text(str(features.get("dominant_text") or ""), form="NFC")
        if not dominant_text and confs_for_text:
            dominant_text = max(confs_for_text, key=lambda t: sum(confs_for_text[t]))

        if features.get("avg_confidence") is not None:
            avg_confidence = float(features["avg_confidence"])
        elif occ_confs:
            avg_confidence = sum(occ_confs) / len(occ_confs)
        else:
            avg_confidence = 0.0

        distinct_texts = {t for t in occ_texts if t}
        lang = str(features.get("lang") or "").strip()
        if not lang:
            lang = detect_line_lang(dominant_text) if dominant_text else "und"

        target_model, needs_specialist = _select_pass2_model(lang, cfg)
        should_run = (
            avg_confidence < cfg.pass2_trigger_confidence
            or len(distinct_texts) > 1
            or needs_specialist
        )
        if not should_run:
            continue

        keyframes = select_track_keyframes(
            track,
            frame_loader,
            max_k=cfg.pass2_max_keyframes_per_track,
            thresholds=cfg,
        )
        if not keyframes:
            continue

        keyframe_ids = [int(occ["frame_id"]) for occ, _, _ in keyframes]
        weight_by_text: dict[str, float] = defaultdict(float)
        confs_by_text: dict[str, list[float]] = defaultdict(list)
        model_by_text: dict[str, str] = {}

        for _occ, crop, _sharpness in keyframes:
            raw_text, conf, actual_model = engine.recognize_crop(
                crop,
                model_id=target_model,
                skip_preprocess=False,
            )
            text_norm = normalize_text(str(raw_text or ""), form="NFC")
            if not text_norm:
                continue
            c_val = float(conf)
            weight_by_text[text_norm] += c_val
            confs_by_text[text_norm].append(c_val)
            model_by_text[text_norm] = str(actual_model or target_model)

        dom_confs = confs_for_text.get(dominant_text)
        p1_dom_conf = (sum(dom_confs) / len(dom_confs)) if dom_confs else avg_confidence

        if not weight_by_text:
            results[int(track_id)] = {
                "text": dominant_text,
                "confidence": round(p1_dom_conf, 4),
                "model_id": target_model,
                "keyframe_ids": keyframe_ids,
                "changed": False,
            }
            continue

        best_text = max(
            weight_by_text,
            key=lambda t: (weight_by_text[t], max(confs_by_text[t])),
        )
        best_confs = confs_by_text[best_text]
        best_mean_conf = sum(best_confs) / len(best_confs)
        best_model = model_by_text[best_text]

        if _should_accept_reocr(
            best_text=best_text,
            best_mean_conf=best_mean_conf,
            best_vote_count=len(best_confs),
            dominant_text=dominant_text,
            p1_dom_conf=p1_dom_conf,
            cfg=cfg,
        ):
            results[int(track_id)] = {
                "text": best_text,
                "confidence": round(best_mean_conf, 4),
                "model_id": best_model,
                "keyframe_ids": keyframe_ids,
                "changed": True,
            }
        elif best_text == dominant_text:
            results[int(track_id)] = {
                "text": dominant_text,
                "confidence": round(max(p1_dom_conf, best_mean_conf), 4),
                "model_id": best_model,
                "keyframe_ids": keyframe_ids,
                "changed": False,
            }
        else:
            orig_model = next(
                (str(o.get("model_id")) for o in occurrences if o.get("model_id")),
                target_model,
            )
            results[int(track_id)] = {
                "text": dominant_text,
                "confidence": round(p1_dom_conf, 4),
                "model_id": orig_model,
                "keyframe_ids": keyframe_ids,
                "changed": False,
            }

    return results
