"""Stage 2B: Event-triggered native-res vertical strip batching + OCRAssistor guard."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from lyra_ocr.classify import BLOCKED_RESCUE_QA_FLAGS, is_credit_or_staff_text
from lyra_ocr.config import DEFAULT_VLM_HYBRID_CONFIG, VLMHybridConfig
from lyra_ocr.lang import detect_line_lang
from lyra_ocr.ocr.reocr import crop_sharpness_score
from lyra_ocr.track import string_similarity
from lyra_ocr.vlm.client import GeminiVLMClient
from lyra_ocr.vlm.contact_sheet import ContactSheetProfile, load_frame_index

_VALID_ROLES = frozenset({"lyric", "credit", "watermark", "title", "scene_text"})

_HARD_SKIP_QA_FLAGS: frozenset[str] = BLOCKED_RESCUE_QA_FLAGS | frozenset({
    "static_overlay_layer",
    "high_spatial_variance",
    "vad_silent_overlay",
    "vlm_non_lyric_match",
})

# Patterns indicative of OCR diacritic/stroke corruption or mixed-script credit bleed.
_BROKEN_DIACRITIC_RE = re.compile(
    r"(?:[A-Za-zÀ-ỹ]['`´^~][a-zà-ỹ]{1,2}\b(?<!n't)(?<!'re)(?<!'ve)(?<!'ll)(?<!'s)(?<!'m)(?<!'d))"
    r"|(?:[aeiouyà-ỹ][̀-ͯ])",
    re.IGNORECASE,
)
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ỹ]{3,}")

_STRIP_BATCH_PROMPT = """\
You are a precision OCR verification and role-classification specialist for music/lyric video crops.
The image contains {n_strips} native-resolution text crops stacked vertically, separated by horizontal dividers.
Each row is labeled on the left with a yellow index tag: [01], [02], ..., [{n_strips:02d}].

For EACH row [01]..[{n_strips:02d}]:
1. Read ONLY the exact characters physically visible inside that crop. NEVER guess, autocomplete, or hallucinate words that are not visibly rendered in the pixels.
2. Preserve exact Vietnamese stacked diacritics (ă, â, đ, ê, ô, ơ, ư and all tone marks), Japanese Kanji/Kana, Romaji, or English punctuation.
3. If a crop shows BOTH a lyric line and an unrelated overlapping staff credit (e.g. director/staff name), transcribe ONLY the lyric part if role is "lyric".
4. Classify each row's `role` strictly as one of: "lyric", "credit", "watermark", "title", "scene_text".
5. Set `is_dual_vocal` to true if the row shows a parenthesized harmony/backing vocal or dual-singer line.

Return ONLY valid JSON:
{{
  "items": [
    {{
      "index": 1,
      "role": "lyric",
      "text": "exact visible text",
      "lang": "ja|ja-Latn|en|vi|es|zh|ko|und",
      "is_dual_vocal": false,
      "confidence": 0.95
    }}
  ]
}}
"""

_STRIP_BATCH_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "index": {"type": "INTEGER"},
                    "role": {"type": "STRING"},
                    "text": {"type": "STRING"},
                    "lang": {"type": "STRING"},
                    "is_dual_vocal": {"type": "BOOLEAN"},
                    "confidence": {"type": "NUMBER"},
                },
                "required": ["index", "role", "text", "lang", "confidence"],
            },
        }
    },
    "required": ["items"],
}


@dataclass
class StripCandidate:
    """A track gated into Stage 2B native-res strip VLM verification."""

    track_id: Any
    track_index: int
    reason_tags: list[str]
    ctc_text: str
    ctc_confidence: float
    lang: str
    bbox: list[int]
    priority: int = 1


@dataclass
class StripBatchItem:
    """Cropped peak frame attached to a candidate inside a vertical strip batch."""

    index: int  # 1-based [01]..[K]
    candidate: StripCandidate
    frame_id: int
    timestamp_ms: int
    crop_bbox: list[int]
    crop_bgr: np.ndarray
    sharpness: float


@dataclass
class StripBatchArtifact:
    """Stitched vertical batch image ready for a single Gemini API call."""

    batch_index: int
    image_bgr: np.ndarray
    jpeg_bytes: bytes
    items: list[StripBatchItem]
    width: int
    height: int

    @property
    def size_kb(self) -> float:
        return len(self.jpeg_bytes) / 1024.0


@dataclass
class GuardDecision:
    """Output of the OCRAssistor anti-hallucination guard."""

    accepted: bool
    final_text: str
    qa_flag: str = ""
    reason: str = ""
    raw_similarity: float = 0.0
    folded_similarity: float = 0.0
    length_ratio: float = 1.0
    max_plausible_chars: float = 0.0


@dataclass
class StripOCRResult:
    """Summary of Stage 2B candidate gating, batching, guard decisions, and track updates."""

    n_total_tracks: int = 0
    n_candidates_selected: int = 0
    n_strips_cropped: int = 0
    n_batches: int = 0
    total_strip_bytes: int = 0
    n_vlm_repairs_accepted: int = 0
    n_hallucinations_guarded: int = 0
    n_roles_rejected: int = 0
    n_review_rescued: int = 0
    batches: list[StripBatchArtifact] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_total_tracks": self.n_total_tracks,
            "n_candidates_selected": self.n_candidates_selected,
            "n_strips_cropped": self.n_strips_cropped,
            "n_batches": self.n_batches,
            "total_strip_kb": round(self.total_strip_bytes / 1024.0, 2),
            "n_vlm_repairs_accepted": self.n_vlm_repairs_accepted,
            "n_hallucinations_guarded": self.n_hallucinations_guarded,
            "n_roles_rejected": self.n_roles_rejected,
            "n_review_rescued": self.n_review_rescued,
        }


def _strip_diacritics(text: str) -> str:
    """Fold Latin/Vietnamese diacritics for structural similarity comparison."""
    decomposed = unicodedata.normalize("NFKD", text)
    folded = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return folded.replace("đ", "d").replace("Đ", "D")


def _normalize_for_guard(text: str) -> str:
    s = unicodedata.normalize("NFC", (text or "").strip())
    return re.sub(r"\s+", " ", s)


def _track_dominant_text(track: dict[str, Any]) -> str:
    feats = track.get("features") if isinstance(track.get("features"), dict) else {}
    txt = str(feats.get("dominant_text") or "").strip()
    if txt:
        return txt
    segs = track.get("segments") or []
    if isinstance(segs, list) and segs and isinstance(segs[0], dict):
        return str(segs[0].get("text") or "").strip()
    occs = track.get("occurrences") or []
    if isinstance(occs, list) and occs and isinstance(occs[0], dict):
        return str(occs[0].get("text_norm") or occs[0].get("text_raw") or "").strip()
    return ""


def _track_avg_confidence(track: dict[str, Any]) -> float:
    feats = track.get("features") if isinstance(track.get("features"), dict) else {}
    if feats.get("avg_confidence") is not None:
        try:
            return float(feats["avg_confidence"])
        except (TypeError, ValueError):
            pass
    occs = track.get("occurrences") or []
    confs = [float(o["confidence"]) for o in occs if isinstance(o, dict) and o.get("confidence") is not None]
    if confs:
        return sum(confs) / len(confs)
    if track.get("confidence") is not None:
        try:
            return float(track["confidence"])
        except (TypeError, ValueError):
            pass
    return 1.0


def _has_diacritic_or_garble_signal(text: str, lang: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    # Broken Vietnamese/Latin tone artifact such as "nưó'c", "cho't", "co'n"
    if _BROKEN_DIACRITIC_RE.search(s):
        return True
    # Garbled consonant clusters in Vietnamese layer (e.g. "khc", "lng", "nhng")
    if lang == "vi" and re.search(r"\b(?:khc|lng|nhng|chng|trng|giura|curòi|ngưò)\b", s.lower()):
        return True
    return False


def _has_mixed_script_credit_bleed(text: str) -> bool:
    """Detect Latin lyric lines with concatenated trailing CJK staff credits."""
    s = (text or "").strip()
    if not s:
        return False
    return bool(
        _LATIN_WORD_RE.search(s)
        and _CJK_CHAR_RE.search(s)
        and is_credit_or_staff_text(s)
    )


def _has_unstable_occurrences(track: dict[str, Any], cfg: VLMHybridConfig) -> bool:
    segs = track.get("segments") or []
    if isinstance(segs, list) and len(segs) > 1:
        return False
    occs = track.get("occurrences") or []
    if not isinstance(occs, list) or len(occs) < cfg.candidate_min_fluctuation_distinct:
        return False
    dom = _track_dominant_text(track)
    distinct = {
        str(o.get("text_norm") or o.get("text_raw") or "").strip()
        for o in occs
        if isinstance(o, dict) and str(o.get("text_norm") or o.get("text_raw") or "").strip()
    }
    if len(distinct) < cfg.candidate_min_fluctuation_distinct:
        return False
    sims = [string_similarity(dom.lower(), t.lower()) for t in distinct if t != dom]
    if not sims:
        return False
    return (sum(sims) / len(sims)) < cfg.candidate_max_fluctuation_sim


def select_vlm_candidate_tracks(
    tracks: Sequence[dict[str, Any]],
    *,
    config: VLMHybridConfig | None = None,
    profile: ContactSheetProfile | None = None,
) -> list[StripCandidate]:
    """Select ONLY ambiguous, review, low-confidence, or stylized/garbled tracks.

    Clean high-confidence tracks (decision=='accept', avg_conf>=threshold, stable text)
    and hard-rejected overlays/watermarks are never sent to the VLM.
    """
    cfg = config or DEFAULT_VLM_HYBRID_CONFIG
    candidates: list[StripCandidate] = []

    for idx, tr in enumerate(tracks):
        if not isinstance(tr, dict):
            continue
        feats = tr.get("features") if isinstance(tr.get("features"), dict) else {}
        qa_flags = set(tr.get("qa_flags") or [])
        decision = str(tr.get("decision") or "review")
        layer_kind = str(feats.get("layer_kind") or "sparse")
        conf = _track_avg_confidence(tr)
        text = _track_dominant_text(tr)
        lang = str(feats.get("lang") or feats.get("line_lang") or "und")
        bbox = tr.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) >= 4 and bbox[2] > bbox[0] and bbox[3] > bbox[1]):
            continue

        # Never waste VLM calls on hard-rejected overlays, watermarks, or Stage 2A rejections.
        if qa_flags & _HARD_SKIP_QA_FLAGS:
            continue
        if decision == "reject" and layer_kind == "overlay":
            continue

        reasons: list[str] = []
        priority = 3

        if decision == "review":
            reasons.append("decision_review")
            priority = min(priority, 0)
        if conf < cfg.candidate_conf_threshold and (
            decision != "reject"
            or "low_ocr_confidence" in qa_flags
            or "low_text_quality" in qa_flags
        ):
            reasons.append("low_ocr_conf")
            priority = min(priority, 0)
        if decision != "reject" and "ocr_fluctuation_lyric_line" in qa_flags:
            reasons.append("ocr_fluctuation")
            priority = min(priority, 1)
        if decision != "reject" and _has_diacritic_or_garble_signal(text, lang):
            reasons.append("diacritic_or_garble")
            priority = min(priority, 1)
        if decision != "reject" and _has_mixed_script_credit_bleed(text):
            reasons.append("mixed_script_credit_bleed")
            priority = min(priority, 1)
        if decision != "reject" and _has_unstable_occurrences(tr, cfg):
            reasons.append("unstable_ocr_readings")
            priority = min(priority, 2)

        if not reasons:
            continue

        candidates.append(
            StripCandidate(
                track_id=tr.get("track_id", idx),
                track_index=idx,
                reason_tags=reasons,
                ctc_text=text,
                ctc_confidence=conf,
                lang=lang,
                bbox=[int(v) for v in bbox[:4]],
                priority=priority,
            )
        )

    # Sort by priority (review & low_conf first, then lowest confidence) and bound API budget.
    candidates.sort(key=lambda c: (c.priority, c.ctc_confidence, c.track_index))
    return candidates[: max(0, int(cfg.candidate_max_tracks_per_video))]


def crop_native_strip(
    frame_bgr: np.ndarray,
    bbox: Sequence[int | float],
    *,
    config: VLMHybridConfig | None = None,
) -> np.ndarray | None:
    """Crop a tight native-resolution box with diacritic-safe asymmetric padding.

    Upscales strips shorter than ``strip_min_height_px`` (48px) so stacked Vietnamese
    diacritics and fine CJK strokes remain crisp for VLM inspection.
    """
    cfg = config or DEFAULT_VLM_HYBRID_CONFIG
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0 or len(bbox) < 4:
        return None

    fh, fw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox[:4])
    if x2 <= x1 or y2 <= y1:
        return None

    w = x2 - x1
    h = y2 - y1
    pad_x = max(cfg.strip_pad_x_min_px, int(round(w * cfg.strip_pad_x_ratio)))
    pad_top = max(cfg.strip_pad_y_top_min_px, int(round(h * cfg.strip_pad_y_top_ratio)))
    pad_bot = max(cfg.strip_pad_y_bottom_min_px, int(round(h * cfg.strip_pad_y_bottom_ratio)))

    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_top)
    cx2 = min(fw, x2 + pad_x)
    cy2 = min(fh, y2 + pad_bot)
    if cx2 <= cx1 or cy2 <= cy1:
        return None

    crop = frame_bgr[cy1:cy2, cx1:cx2].copy()
    ch, cw = crop.shape[:2]
    if ch < cfg.strip_min_height_px:
        scale = cfg.strip_min_height_px / float(max(1, ch))
        new_w = max(1, int(round(cw * scale)))
        new_h = int(cfg.strip_min_height_px)
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        ch, cw = crop.shape[:2]

    if cw > cfg.strip_max_width_px:
        scale = cfg.strip_max_width_px / float(cw)
        new_w = int(cfg.strip_max_width_px)
        new_h = max(cfg.strip_min_height_px // 2, int(round(ch * scale)))
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return crop


def select_peak_crop_for_track(
    track: dict[str, Any],
    frame_loader: Callable[[int], np.ndarray | None],
    *,
    config: VLMHybridConfig | None = None,
    max_probe_frames: int = 5,
) -> tuple[int, int, list[int], np.ndarray, float] | None:
    """Pick the sharpest interior frame crop for a track."""
    cfg = config or DEFAULT_VLM_HYBRID_CONFIG
    occs = [o for o in (track.get("occurrences") or []) if isinstance(o, dict)]
    if not occs:
        return None

    ordered = sorted(
        occs,
        key=lambda o: (int(o.get("timestamp_ms") or 0), int(o.get("frame_id") or 0)),
    )
    interior = ordered[1:-1] if len(ordered) >= 4 else ordered
    if len(interior) > max_probe_frames:
        step = (len(interior) - 1) / float(max(1, max_probe_frames - 1))
        sampled = [interior[int(round(i * step))] for i in range(max_probe_frames)]
    else:
        sampled = interior

    best: tuple[float, int, int, list[int], np.ndarray] | None = None
    seen_fids: set[int] = set()
    fallback_bbox = track.get("bbox") or [0, 0, 0, 0]

    for occ in sampled:
        fid_raw = occ.get("frame_id")
        if fid_raw is None:
            continue
        fid = int(fid_raw)
        if fid in seen_fids:
            continue
        seen_fids.add(fid)

        frame = frame_loader(fid)
        if frame is None or getattr(frame, "size", 0) == 0:
            continue

        occ_bbox = occ.get("bbox")
        use_bbox = occ_bbox if (isinstance(occ_bbox, list) and len(occ_bbox) >= 4) else fallback_bbox
        crop = crop_native_strip(frame, use_bbox, config=cfg)
        if crop is None:
            continue

        sharpness = crop_sharpness_score(crop)
        ts = int(occ.get("timestamp_ms") or track.get("start_ms") or 0)
        if best is None or sharpness > best[0]:
            best = (sharpness, fid, ts, [int(v) for v in use_bbox[:4]], crop)

    if best is None:
        return None
    sharpness, fid, ts, bbox, crop = best
    return (fid, ts, bbox, crop, sharpness)


def stitch_vertical_strip_batch(
    items: Sequence[StripBatchItem],
    *,
    batch_index: int = 0,
    config: VLMHybridConfig | None = None,
) -> StripBatchArtifact | None:
    """Stitch 1..K native-resolution crops vertically with [01]..[K] labels and separators."""
    cfg = config or DEFAULT_VLM_HYBRID_CONFIG
    if not items:
        return None

    label_w = int(cfg.strip_label_width_px)
    sep_h = int(cfg.strip_separator_px)
    max_crop_w = max(int(it.crop_bgr.shape[1]) for it in items)
    total_w = label_w + max_crop_w + 8
    total_h = sum(int(it.crop_bgr.shape[0]) for it in items) + sep_h * (len(items) + 1)

    canvas = np.full((total_h, total_w, 3), (20, 22, 28), dtype=np.uint8)
    y_cursor = sep_h

    for row_idx, item in enumerate(items):
        ch, cw = item.crop_bgr.shape[:2]
        # Top separator rule
        cv2.line(canvas, (0, max(0, y_cursor - sep_h // 2)), (total_w - 1, max(0, y_cursor - sep_h // 2)), (85, 95, 115), 1)

        # Left label badge column
        cv2.rectangle(canvas, (0, y_cursor), (label_w - 2, y_cursor + ch - 1), (26, 28, 36), -1)
        label = f"[{item.index:02d}]"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.62 if ch >= 48 else 0.50
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, 2)
        tx = max(4, (label_w - tw) // 2)
        ty = y_cursor + max(th + 2, (ch + th) // 2)
        cv2.putText(canvas, label, (tx, ty), font, font_scale, (0, 225, 255), 2, cv2.LINE_AA)

        # Vertical divider between label badge and native crop
        cv2.line(canvas, (label_w - 1, y_cursor), (label_w - 1, y_cursor + ch - 1), (95, 105, 125), 1)

        # Paste native crop without any horizontal stretching
        canvas[y_cursor : y_cursor + ch, label_w + 4 : label_w + 4 + cw] = item.crop_bgr
        y_cursor += ch + sep_h

    cv2.line(canvas, (0, total_h - max(1, sep_h // 2)), (total_w - 1, total_h - max(1, sep_h // 2)), (85, 95, 115), 1)

    ok_enc, buf = cv2.imencode(
        ".jpg",
        canvas,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.strip_jpeg_quality)],
    )
    if not ok_enc:
        return None

    return StripBatchArtifact(
        batch_index=batch_index,
        image_bgr=canvas,
        jpeg_bytes=buf.tobytes(),
        items=list(items),
        width=total_w,
        height=total_h,
    )


def apply_ctc_hallucination_guard(
    *,
    ctc_text: str,
    ctc_confidence: float,
    vlm_text: str,
    vlm_confidence: float,
    crop_width: int,
    crop_height: int,
    lang: str = "und",
    config: VLMHybridConfig | None = None,
) -> GuardDecision:
    """OCRAssistor anti-hallucination guard comparing VLM text vs physical CTC draft.

    Blocks memorized-lyric completions on high-confidence CTC text (>= 0.85) and rejects
    physically impossible character counts for the crop's aspect ratio, while allowing
    genuine stylized/diacritic repairs on low-confidence CTC drafts (< 0.75).
    """
    cfg = config or DEFAULT_VLM_HYBRID_CONFIG
    ctc_norm = _normalize_for_guard(ctc_text)
    vlm_norm = _normalize_for_guard(vlm_text)

    if not vlm_norm:
        return GuardDecision(
            accepted=False,
            final_text=ctc_norm,
            qa_flag="vlm_hallucination_guarded" if ctc_confidence >= cfg.guard_high_conf_threshold else "",
            reason="empty_vlm_text",
        )

    if not ctc_norm:
        # Empty CTC draft: accept if VLM confidence and crop capacity are plausible.
        aspect = float(max(1, crop_width)) / float(max(1, crop_height))
        is_cjk = bool(_CJK_CHAR_RE.search(vlm_norm))
        per_unit = cfg.guard_cjk_chars_per_aspect if is_cjk else cfg.guard_latin_chars_per_aspect
        max_chars = max(8.0 if is_cjk else 14.0, aspect * per_unit * cfg.guard_capacity_slack)
        if vlm_confidence >= cfg.guard_min_vlm_confidence and len(vlm_norm) <= max_chars:
            return GuardDecision(
                accepted=True,
                final_text=vlm_norm,
                reason="empty_ctc_filled",
                max_plausible_chars=round(max_chars, 2),
            )
        return GuardDecision(
            accepted=False,
            final_text=ctc_norm,
            qa_flag="vlm_hallucination_guarded",
            reason="crop_capacity_or_low_vlm_conf",
            max_plausible_chars=round(max_chars, 2),
        )

    raw_sim = string_similarity(ctc_norm.lower(), vlm_norm.lower())
    folded_sim = string_similarity(_strip_diacritics(ctc_norm).lower(), _strip_diacritics(vlm_norm).lower())
    len_ratio = len(vlm_norm) / float(max(1, len(ctc_norm)))

    aspect = float(max(1, crop_width)) / float(max(1, crop_height))
    is_cjk = bool(_CJK_CHAR_RE.search(vlm_norm)) and len(_CJK_CHAR_RE.findall(vlm_norm)) >= len(vlm_norm) * 0.4
    per_unit = cfg.guard_cjk_chars_per_aspect if is_cjk else cfg.guard_latin_chars_per_aspect
    max_chars = max(8.0 if is_cjk else 14.0, aspect * per_unit * cfg.guard_capacity_slack)

    # Hard physical crop-capacity guard: cannot fit 60 chars into a 150x50px box.
    if len(vlm_norm) > max_chars and len_ratio > 1.5:
        return GuardDecision(
            accepted=False,
            final_text=ctc_norm,
            qa_flag="vlm_hallucination_guarded",
            reason=f"crop_capacity_exceeded ({len(vlm_norm)}>{max_chars:.1f})",
            raw_similarity=round(raw_sim, 4),
            folded_similarity=round(folded_sim, 4),
            length_ratio=round(len_ratio, 3),
            max_plausible_chars=round(max_chars, 2),
        )

    if vlm_confidence < cfg.guard_min_vlm_confidence:
        return GuardDecision(
            accepted=False,
            final_text=ctc_norm,
            reason=f"low_vlm_confidence ({vlm_confidence:.2f})",
            raw_similarity=round(raw_sim, 4),
            folded_similarity=round(folded_sim, 4),
            length_ratio=round(len_ratio, 3),
            max_plausible_chars=round(max_chars, 2),
        )

    # High-confidence physical CTC (>= 0.85): strictly guard against memorized lyric expansion
    # or radical divergence while still allowing diacritic fixes and trailing credit stripping.
    if ctc_confidence >= cfg.guard_high_conf_threshold:
        if len_ratio > cfg.guard_max_expansion_ratio:
            return GuardDecision(
                accepted=False,
                final_text=ctc_norm,
                qa_flag="vlm_hallucination_guarded",
                reason=f"high_conf_expansion ({len_ratio:.2f}x)",
                raw_similarity=round(raw_sim, 4),
                folded_similarity=round(folded_sim, 4),
                length_ratio=round(len_ratio, 3),
                max_plausible_chars=round(max_chars, 2),
            )
        if (
            raw_sim < cfg.guard_min_similarity_high_conf
            and folded_sim < cfg.guard_min_folded_similarity_high_conf
        ):
            return GuardDecision(
                accepted=False,
                final_text=ctc_norm,
                qa_flag="vlm_hallucination_guarded",
                reason=f"high_conf_divergence (sim={raw_sim:.2f}, folded={folded_sim:.2f})",
                raw_similarity=round(raw_sim, 4),
                folded_similarity=round(folded_sim, 4),
                length_ratio=round(len_ratio, 3),
                max_plausible_chars=round(max_chars, 2),
            )
        is_proper_substring_trunc = (
            len_ratio < 0.85
            and len(vlm_norm) >= 6
            and vlm_norm.lower() in ctc_norm.lower()
            and not _has_mixed_script_credit_bleed(ctc_norm)
        )
        if (
            (len_ratio < max(0.75, cfg.guard_min_shrink_ratio_high_conf) and not _has_mixed_script_credit_bleed(ctc_norm))
            or is_proper_substring_trunc
        ):
            return GuardDecision(
                accepted=False,
                final_text=ctc_norm,
                qa_flag="vlm_hallucination_guarded",
                reason=f"high_conf_truncation ({len_ratio:.2f}x)",
                raw_similarity=round(raw_sim, 4),
                folded_similarity=round(folded_sim, 4),
                length_ratio=round(len_ratio, 3),
                max_plausible_chars=round(max_chars, 2),
            )
        return GuardDecision(
            accepted=True,
            final_text=vlm_norm,
            reason="high_conf_consistent_repair",
            raw_similarity=round(raw_sim, 4),
            folded_similarity=round(folded_sim, 4),
            length_ratio=round(len_ratio, 3),
            max_plausible_chars=round(max_chars, 2),
        )

    # Low-confidence stylized/outlined CTC (< 0.75): trust VLM when crop capacity is plausible.
    if ctc_confidence < cfg.guard_low_conf_threshold:
        if len(vlm_norm) <= max_chars:
            return GuardDecision(
                accepted=True,
                final_text=vlm_norm,
                reason="low_conf_stylized_repair",
                raw_similarity=round(raw_sim, 4),
                folded_similarity=round(folded_sim, 4),
                length_ratio=round(len_ratio, 3),
                max_plausible_chars=round(max_chars, 2),
            )
        return GuardDecision(
            accepted=False,
            final_text=ctc_norm,
            qa_flag="vlm_hallucination_guarded",
            reason=f"low_conf_capacity_exceeded ({len(vlm_norm)}>{max_chars:.1f})",
            raw_similarity=round(raw_sim, 4),
            folded_similarity=round(folded_sim, 4),
            length_ratio=round(len_ratio, 3),
            max_plausible_chars=round(max_chars, 2),
        )

    # Mid-confidence CTC [0.75, 0.85): moderate similarity & expansion gate.
    if (
        len_ratio <= cfg.guard_max_expansion_ratio * 1.15
        and max(raw_sim, folded_sim) >= cfg.guard_min_similarity_mid_conf
    ):
        return GuardDecision(
            accepted=True,
            final_text=vlm_norm,
            reason="mid_conf_verified_repair",
            raw_similarity=round(raw_sim, 4),
            folded_similarity=round(folded_sim, 4),
            length_ratio=round(len_ratio, 3),
            max_plausible_chars=round(max_chars, 2),
        )

    return GuardDecision(
        accepted=False,
        final_text=ctc_norm,
        qa_flag="vlm_hallucination_guarded",
        reason=f"mid_conf_divergence (sim={raw_sim:.2f}, ratio={len_ratio:.2f})",
        raw_similarity=round(raw_sim, 4),
        folded_similarity=round(folded_sim, 4),
        length_ratio=round(len_ratio, 3),
        max_plausible_chars=round(max_chars, 2),
    )


def _default_frame_loader(artifact_dir: Path) -> Callable[[int], np.ndarray | None]:
    fi = load_frame_index(artifact_dir)
    path_by_fid: dict[int, Path] = {}
    for entry in fi:
        fid = entry.get("frame_id")
        rel = entry.get("image_path")
        if fid is not None and rel:
            path_by_fid[int(fid)] = artifact_dir / str(rel)
    cache: dict[int, np.ndarray | None] = {}

    def _load(frame_id: int) -> np.ndarray | None:
        if frame_id in cache:
            return cache[frame_id]
        p = path_by_fid.get(frame_id)
        if p is None:
            p = artifact_dir / "frames" / f"frame_{frame_id + 1:06d}.jpg"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR) if p.is_file() else None
        # Keep small bounded cache so memory stays flat across long videos.
        if len(cache) >= 16:
            cache.clear()
        cache[frame_id] = img
        return img

    return _load


def _apply_track_text_update(
    track: dict[str, Any],
    new_text: str,
    new_lang: str,
    vlm_conf: float,
    *,
    peak_timestamp_ms: int | None = None,
) -> None:
    """Update track dominant text and matching segment text cleanly."""
    feats = track.get("features")
    if not isinstance(feats, dict):
        feats = {}
        track["features"] = feats
    feats["ctc_dominant_text"] = feats.get("dominant_text", "")
    feats["dominant_text"] = new_text
    feats["vlm_repaired"] = True
    feats["vlm_confidence"] = round(float(vlm_conf), 4)
    if new_lang and new_lang != "und":
        feats["line_lang"] = new_lang
        if not feats.get("lang") or feats.get("lang") in ("und", "und-Latn"):
            feats["lang"] = new_lang
    else:
        det = detect_line_lang(new_text)
        if det and det != "und":
            feats["line_lang"] = det

    segs = track.get("segments")
    if isinstance(segs, list) and segs:
        target_seg: dict[str, Any] | None = None
        if len(segs) == 1 and isinstance(segs[0], dict):
            target_seg = segs[0]
        elif peak_timestamp_ms is not None:
            for s in segs:
                if not isinstance(s, dict):
                    continue
                s0 = int(s.get("start_ms") or 0)
                s1 = int(s.get("end_ms") or s0)
                if s0 <= peak_timestamp_ms <= s1:
                    target_seg = s
                    break
        if target_seg is not None:
            target_seg["text"] = new_text
            target_seg["vlm_repaired"] = True
            if target_seg.get("confidence") is not None:
                target_seg["confidence"] = max(float(target_seg["confidence"]), float(vlm_conf))
    if feats.get("avg_confidence") is not None:
        feats["avg_confidence"] = max(float(feats["avg_confidence"]), float(vlm_conf))


def run_vlm_strip_ocr(
    artifact_dir: str | Path,
    tracks: list[dict[str, Any]],
    client: GeminiVLMClient,
    *,
    config: VLMHybridConfig | None = None,
    profile: ContactSheetProfile | None = None,
    frame_loader: Callable[[int], np.ndarray | None] | None = None,
    save_preview_dir: str | Path | None = None,
) -> StripOCRResult:
    """Run Stage 2B candidate gating, native-res strip batching, VLM OCR, and guard."""
    cfg = config or DEFAULT_VLM_HYBRID_CONFIG
    art = Path(artifact_dir)
    result = StripOCRResult(n_total_tracks=len(tracks))

    candidates = select_vlm_candidate_tracks(tracks, config=cfg, profile=profile)
    result.n_candidates_selected = len(candidates)
    if not candidates:
        return result

    loader = frame_loader or _default_frame_loader(art)

    cropped_items: list[StripBatchItem] = []
    for cand in candidates:
        track = tracks[cand.track_index]
        peak = select_peak_crop_for_track(track, loader, config=cfg)
        if peak is None:
            continue
        fid, ts, crop_bbox, crop_bgr, sharpness = peak
        cropped_items.append(
            StripBatchItem(
                index=0,
                candidate=cand,
                frame_id=fid,
                timestamp_ms=ts,
                crop_bbox=crop_bbox,
                crop_bgr=crop_bgr,
                sharpness=sharpness,
            )
        )

    result.n_strips_cropped = len(cropped_items)
    if not cropped_items:
        return result

    batch_size = max(1, int(cfg.strip_batch_size))
    preview_root = Path(save_preview_dir) if save_preview_dir is not None else None
    if preview_root is not None:
        preview_root.mkdir(parents=True, exist_ok=True)

    for b_idx, start in enumerate(range(0, len(cropped_items), batch_size), start=1):
        chunk = cropped_items[start : start + batch_size]
        for local_idx, item in enumerate(chunk, start=1):
            item.index = local_idx

        batch = stitch_vertical_strip_batch(chunk, batch_index=b_idx, config=cfg)
        if batch is None:
            continue
        result.batches.append(batch)
        result.n_batches += 1
        result.total_strip_bytes += len(batch.jpeg_bytes)

        if preview_root is not None:
            (preview_root / f"strip_batch_{b_idx:02d}.jpg").write_bytes(batch.jpeg_bytes)

        prompt = _STRIP_BATCH_PROMPT.format(n_strips=len(chunk))
        resp = client.generate_json(
            prompt,
            batch.jpeg_bytes,
            mime_type="image/jpeg",
            response_schema=_STRIP_BATCH_SCHEMA,
            max_output_tokens=2048,
        )
        if not resp.ok or not isinstance(resp.parsed, dict):
            continue

        raw_items = resp.parsed.get("items") or []
        by_idx: dict[int, dict[str, Any]] = {}
        for row in raw_items:
            if isinstance(row, dict) and row.get("index") is not None:
                try:
                    by_idx[int(row["index"])] = row
                except (TypeError, ValueError):
                    continue

        for item in chunk:
            vlm_row = by_idx.get(item.index)
            if vlm_row is None:
                continue
            track = tracks[item.candidate.track_index]
            qa_flags = list(track.get("qa_flags") or [])
            role = str(vlm_row.get("role") or "lyric").strip().lower()
            if role not in _VALID_ROLES:
                role = "lyric"
            vlm_text = str(vlm_row.get("text") or "").strip()
            vlm_lang = str(vlm_row.get("lang") or "und").strip()
            is_dual = bool(vlm_row.get("is_dual_vocal", False))
            try:
                vlm_conf = float(vlm_row.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                vlm_conf = 0.0
            vlm_conf = max(0.0, min(1.0, vlm_conf))

            feats = track.get("features")
            if not isinstance(feats, dict):
                feats = {}
                track["features"] = feats
            feats["vlm_role"] = role
            if is_dual:
                feats["vlm_is_dual_vocal"] = True

            # Non-lyric role rejection from native crop visual inspection.
            if role in ("credit", "watermark", "title", "scene_text") and vlm_conf >= cfg.guard_min_vlm_confidence:
                track["label"] = "non_lyric"
                track["decision"] = "reject"
                track["reason"] = f"VLM strip role rejected ({role})"
                flag = f"vlm_role_{role}"
                if flag not in qa_flags:
                    qa_flags.append(flag)
                track["qa_flags"] = qa_flags
                result.n_roles_rejected += 1
                result.decisions.append({
                    "track_id": item.candidate.track_id,
                    "role": role,
                    "action": "rejected_non_lyric",
                    "ctc_text": item.candidate.ctc_text,
                    "vlm_text": vlm_text,
                    "vlm_confidence": vlm_conf,
                })
                continue

            # Lyric role: pass through mandatory OCRAssistor anti-hallucination guard.
            crop_h, crop_w = item.crop_bgr.shape[:2]
            guard = apply_ctc_hallucination_guard(
                ctc_text=item.candidate.ctc_text,
                ctc_confidence=item.candidate.ctc_confidence,
                vlm_text=vlm_text,
                vlm_confidence=vlm_conf,
                crop_width=crop_w,
                crop_height=crop_h,
                lang=vlm_lang or item.candidate.lang,
                config=cfg,
            )

            if guard.qa_flag and guard.qa_flag not in qa_flags:
                qa_flags.append(guard.qa_flag)

            if guard.accepted:
                changed = guard.final_text != _normalize_for_guard(item.candidate.ctc_text)
                if changed:
                    _apply_track_text_update(
                        track,
                        guard.final_text,
                        vlm_lang,
                        vlm_conf,
                        peak_timestamp_ms=item.timestamp_ms,
                    )
                    if "vlm_strip_repaired" not in qa_flags:
                        qa_flags.append("vlm_strip_repaired")
                    result.n_vlm_repairs_accepted += 1
                # Rescue review/low-conf stylized lyric tracks verified as lyric by VLM.
                if track.get("decision") in ("review", "reject") and vlm_conf >= 0.70:
                    track["label"] = "lyric"
                    track["decision"] = "accept"
                    track["reason"] = "VLM strip verified stylized lyric"
                    if "vlm_strip_verified" not in qa_flags:
                        qa_flags.append("vlm_strip_verified")
                    result.n_review_rescued += 1
            else:
                if guard.qa_flag == "vlm_hallucination_guarded":
                    result.n_hallucinations_guarded += 1

            track["qa_flags"] = qa_flags
            result.decisions.append({
                "track_id": item.candidate.track_id,
                "role": role,
                "action": "accepted_repair" if guard.accepted else "guarded",
                "guard_reason": guard.reason,
                "qa_flag": guard.qa_flag,
                "ctc_text": item.candidate.ctc_text,
                "vlm_text": vlm_text,
                "final_text": guard.final_text,
                "ctc_confidence": round(item.candidate.ctc_confidence, 4),
                "vlm_confidence": round(vlm_conf, 4),
            })

    return result
