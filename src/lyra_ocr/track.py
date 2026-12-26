"""Temporal text tracking across sampled video frames.

Groups spatial detections across time into continuous TextTrack streams,
calculates track-level features, and segments text transitions.
"""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

from lyra_ocr.config import DEFAULT_GROUPING_THRESHOLDS

#: Text similarity at or above which a detection continues the current segment.
SAME_TEXT_SIMILARITY = 0.85


def bbox_iou(boxA: list[int] | list[float], boxB: list[int] | list[float]) -> float:
    """Calculate Intersection over Union (IoU) of two [xmin, ymin, xmax, ymax] boxes."""
    if not boxA or not boxB or len(boxA) < 4 or len(boxB) < 4:
        return 0.0
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
    boxAArea = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
    boxBArea = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])

    unionArea = boxAArea + boxBArea - interArea
    if unionArea <= 0.0:
        return 0.0
    return interArea / unionArea


def centroid_distance(
    boxA: list[int] | list[float],
    boxB: list[int] | list[float],
    frame_width: int,
    frame_height: int,
) -> float:
    """Calculate normalized Euclidean distance between box centroids [0.0, 1.0]."""
    cA_x = (boxA[0] + boxA[2]) / 2.0
    cA_y = (boxA[1] + boxA[3]) / 2.0
    cB_x = (boxB[0] + boxB[2]) / 2.0
    cB_y = (boxB[1] + boxB[3]) / 2.0

    diag = math.sqrt(frame_width**2 + frame_height**2)
    if diag <= 0.0:
        return 0.0
    dist = math.sqrt((cA_x - cB_x) ** 2 + (cA_y - cB_y) ** 2)
    return dist / diag


def string_similarity(a: str, b: str) -> float:
    """Calculate normalized character similarity ratio using SequenceMatcher."""
    s1 = a.strip().lower()
    s2 = b.strip().lower()
    if s1 == s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    return difflib.SequenceMatcher(None, s1, s2).ratio()


@dataclass
class DetectionOccurrence:
    frame_id: int
    timestamp_ms: int
    polygon: list[list[int]]
    bbox: list[int]
    text_raw: str
    text_norm: str
    confidence: float
    model_id: str
    script: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "timestamp_ms": self.timestamp_ms,
            "polygon": self.polygon,
            "bbox": self.bbox,
            "text_raw": self.text_raw,
            "text_norm": self.text_norm,
            "confidence": round(self.confidence, 4),
            "model_id": self.model_id,
            "script": self.script,
        }


@dataclass
class TextSegment:
    segment_id: int
    start_ms: int
    end_ms: int
    text: str
    confidence: float
    num_occurrences: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "num_occurrences": self.num_occurrences,
        }


def effective_duration_ms(start_ms: int, end_ms: int, sample_interval_ms: int = 0) -> int:
    """Compute effective duration taking sampling interval into account (fencepost fix).

    When text is sampled at discrete frame intervals, an occurrence in k frames
    persists across approximately k intervals. For a single frame observation
    (start_ms == end_ms), effective duration is at least sample_interval_ms.
    """
    return max(0, end_ms - start_ms) + max(0, sample_interval_ms)


@dataclass
class TextTrack:
    track_id: int
    start_ms: int = 0
    end_ms: int = 0
    bbox: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    occurrences: list[DetectionOccurrence] = field(default_factory=list)
    segments: list[TextSegment] = field(default_factory=list)
    n_text_changes: int = 0
    features: dict[str, Any] = field(default_factory=dict)
    classification: Optional[Any] = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "track_id": self.track_id,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "duration_ms": max(0, self.end_ms - self.start_ms),
            "bbox": self.bbox,
            "n_text_changes": self.n_text_changes,
            "features": self.features,
            "segments": [s.to_dict() for s in self.segments],
            "occurrences": [occ.to_dict() for occ in self.occurrences],
            "num_occurrences": len(self.occurrences),
        }
        if self.classification:
            d["label"] = self.classification.label
            d["confidence"] = round(self.classification.confidence, 4)
            d["reason"] = self.classification.reason
            d["decision"] = self.classification.decision
            d["qa_flags"] = self.classification.qa_flags
        return d


def compute_track_features(
    track: TextTrack,
    video_duration_ms: int,
    frame_width: int,
    frame_height: int,
) -> dict[str, Any]:
    """Compute temporal, spatial, and textual statistical metrics for a track."""
    lifetime_ms = max(0, track.end_ms - track.start_ms)
    if video_duration_ms > 0:
        lifetime_ratio = lifetime_ms / video_duration_ms
        start_time_ratio = track.start_ms / video_duration_ms
    else:
        lifetime_ratio = 0.0
        start_time_ratio = 0.0

    # Spatial statistics
    centroids = []
    aspect_ratios = []
    area_ratios = []
    frame_area = max(1, frame_width * frame_height)

    for occ in track.occurrences:
        b = occ.bbox
        cx = (b[0] + b[2]) / 2.0
        cy = (b[1] + b[3]) / 2.0
        centroids.append((cx / max(1, frame_width), cy / max(1, frame_height)))

        w = max(1, b[2] - b[0])
        h = max(1, b[3] - b[1])
        aspect_ratios.append(w / h)
        area_ratios.append((w * h) / frame_area)

    if centroids:
        mean_cx = sum(c[0] for c in centroids) / len(centroids)
        mean_cy = sum(c[1] for c in centroids) / len(centroids)
        spatial_variance = sum(
            (c[0] - mean_cx) ** 2 + (c[1] - mean_cy) ** 2 for c in centroids
        ) / len(centroids)
    else:
        mean_cx, mean_cy, spatial_variance = 0.5, 0.5, 0.0

    mean_aspect_ratio = (
        sum(aspect_ratios) / len(aspect_ratios) if aspect_ratios else 1.0
    )
    mean_area_ratio = sum(area_ratios) / len(area_ratios) if area_ratios else 0.0

    # Corner check (strictly in top/bottom corners, not horizontal center)
    is_corner = (
        (mean_cx < 0.20 or mean_cx > 0.80)
        and (mean_cy < 0.18 or mean_cy > 0.85)
    )

    # Dominant text
    if track.segments:
        # Segment with most occurrences
        best_seg = max(track.segments, key=lambda s: s.num_occurrences)
        dominant_text = best_seg.text
    elif track.occurrences:
        dominant_text = track.occurrences[0].text_norm
    else:
        dominant_text = ""

    avg_conf = (
        sum(o.confidence for o in track.occurrences) / len(track.occurrences)
        if track.occurrences
        else 0.0
    )

    distinct_changes = 0
    if len(track.segments) >= 2:
        for idx in range(1, len(track.segments)):
            prev_t = track.segments[idx - 1].text
            curr_t = track.segments[idx].text
            if string_similarity(prev_t, curr_t) < 0.65:
                distinct_changes += 1

    features = {
        "lifetime_ms": lifetime_ms,
        "lifetime_ratio": round(lifetime_ratio, 4),
        "start_time_ratio": round(start_time_ratio, 4),
        "n_text_changes": track.n_text_changes,
        "distinct_text_changes": distinct_changes,
        "spatial_variance": round(spatial_variance, 6),
        "mean_centroid": [round(mean_cx, 4), round(mean_cy, 4)],
        "aspect_ratio": round(mean_aspect_ratio, 3),
        "area_ratio": round(mean_area_ratio, 5),
        "is_corner": is_corner,
        "dominant_text": dominant_text,
        "avg_confidence": round(avg_conf, 4),
    }
    track.features = features
    return features


def _track_dominant_text(track: TextTrack) -> str:
    if track.segments:
        return max(track.segments, key=lambda s: s.num_occurrences).text
    feat_text = (track.features or {}).get("dominant_text", "")
    if feat_text:
        return feat_text
    if track.occurrences:
        return track.occurrences[0].text_norm
    return ""


def resolve_segment_consensus_texts(
    segments: list[dict[str, Any]],
    occurrences: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Set each segment's text to the frequency/confidence consensus of its occurrences.

    Prevents a single fade-in first frame from freezing ``segment.text`` and
    ``dominant_text`` permanently when later frames in the same segment hold
    the clean reading.
    """
    if not segments or not occurrences:
        return segments

    out: list[dict[str, Any]] = []
    for seg in segments:
        s_start = int(seg.get("start_ms", 0))
        s_end = int(seg.get("end_ms", s_start))
        in_span = [
            o
            for o in occurrences
            if isinstance(o, dict) and s_start <= int(o.get("timestamp_ms", -1)) <= s_end
        ]
        texts = [
            str(o.get("text_norm") or o.get("text_raw") or "").strip()
            for o in in_span
        ]
        non_empty = [t for t in texts if t]
        if non_empty:
            counts = Counter(non_empty)
            conf_by_text: dict[str, list[float]] = {}
            for o, t in zip(in_span, texts):
                if t:
                    conf_by_text.setdefault(t, []).append(float(o.get("confidence", 0.0) or 0.0))
            best_text = max(
                counts.keys(),
                key=lambda t: (counts[t], sum(conf_by_text[t]) / len(conf_by_text[t]), len(t)),
            )
            seg_copy = dict(seg)
            seg_copy["text"] = best_text
            out.append(seg_copy)
        else:
            out.append(seg)
    return out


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
                    seg_conf = float(seg.get("confidence") or 0.0)
                    nb_conf = float(nb.get("confidence") or 0.0)
                    sim = string_similarity(seg_text, str(nb.get("text", "")))
                    if seg_conf < nb_conf and sim >= DEFAULT_GROUPING_THRESHOLDS.fade_glitch_min_similarity:
                        overlap = sim * seg_compact_len
                    else:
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


def _canonical_alnum(text: str) -> str:
    """Accent-stripped, lowercase alphanumeric/CJK key for distinguishing real text changes from jitter."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return "".join(ch.lower() for ch in stripped if ch.isalnum())


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def _is_ocr_confusable_delta(a: str, b: str) -> bool:
    """Return True when two canonical keys only differ by <=1 edit after common 2-char OCR confusables."""
    def _fold(s: str) -> str:
        return s.replace("rn", "m").replace("cl", "d").replace("vv", "w").replace("ii", "u")

    return _levenshtein(_fold(a), _fold(b)) <= 1


def split_sustained_segment_transitions(
    segments: list[dict[str, Any]],
    occurrences: list[dict[str, Any]],
    *,
    min_run_occurrences: int = 2,
    min_run_confidence: float = 0.90,
    min_edit_distance: int = 2,
) -> list[dict[str, Any]]:
    """Split segments that absorbed a clean, sustained transition between similar distinct lines.

    Example: "I Am Falling" (3 frames, conf 0.97) -> "I Am Fading" (3 frames, conf 0.97)
    scores SequenceMatcher similarity 0.87 >= 0.85, so raw tracking keeps both in one
    segment. Single-char jitter, whitespace/diacritic drift, confusables (rn/m), and
    alternating A->B->A flickers stay merged.
    """
    if not segments or not occurrences:
        return [dict(s) for s in segments]

    sorted_occs = sorted(
        (o for o in occurrences if isinstance(o, dict)),
        key=lambda o: (int(o.get("timestamp_ms", 0)), int(o.get("frame_id", 0))),
    )
    if len(sorted_occs) < 2 * min_run_occurrences:
        return [dict(s) for s in segments]

    out: list[dict[str, Any]] = []
    for seg in segments:
        s_start = int(seg.get("start_ms", 0))
        s_end = int(seg.get("end_ms", s_start))
        seg_occs = [
            o for o in sorted_occs
            if s_start <= int(o.get("timestamp_ms", -1)) <= s_end
        ]
        if len(seg_occs) < 2 * min_run_occurrences:
            out.append(dict(seg))
            continue

        runs: list[dict[str, Any]] = []
        for o in seg_occs:
            text = str(o.get("text_norm") or o.get("text_raw") or "")
            key = _canonical_alnum(text)
            if runs and runs[-1]["key"] == key:
                runs[-1]["occs"].append(o)
            else:
                runs.append({"key": key, "occs": [o]})

        sustained_indices: list[int] = []
        for idx, run in enumerate(runs):
            if not run["key"] or len(run["occs"]) < min_run_occurrences:
                continue
            avg_c = sum(float(o.get("confidence", 0.0) or 0.0) for o in run["occs"]) / len(run["occs"])
            if avg_c >= min_run_confidence:
                sustained_indices.append(idx)

        if len(sustained_indices) < 2:
            out.append(dict(seg))
            continue

        split_run_indices: list[int] = []
        cur_key = runs[sustained_indices[0]]["key"]
        for pos, r_idx in enumerate(sustained_indices[1:], start=1):
            nxt_key = runs[r_idx]["key"]
            if nxt_key == cur_key:
                continue
            if _levenshtein(cur_key, nxt_key) < min_edit_distance or _is_ocr_confusable_delta(cur_key, nxt_key):
                continue
            # Reject flickering A -> B -> A overlays where the previous key reappears later.
            later_keys = {runs[j]["key"] for j in sustained_indices[pos + 1 :]}
            if cur_key in later_keys:
                continue
            split_run_indices.append(r_idx)
            cur_key = nxt_key

        if not split_run_indices:
            out.append(dict(seg))
            continue

        boundaries = [0] + split_run_indices + [len(runs)]
        for b_start, b_end in zip(boundaries, boundaries[1:]):
            sub_occs = [o for r in runs[b_start:b_end] for o in r["occs"]]
            if not sub_occs:
                continue
            texts = [str(o.get("text_norm") or o.get("text_raw") or "").strip() for o in sub_occs]
            non_empty = [t for t in texts if t]
            if non_empty:
                counts = Counter(non_empty)
                conf_by_text: dict[str, list[float]] = {}
                for o, t in zip(sub_occs, texts):
                    if t:
                        conf_by_text.setdefault(t, []).append(float(o.get("confidence", 0.0) or 0.0))
                best_text = max(
                    counts.keys(),
                    key=lambda t: (counts[t], sum(conf_by_text[t]) / len(conf_by_text[t]), len(t)),
                )
            else:
                best_text = str(seg.get("text", ""))
            avg_conf = sum(float(o.get("confidence", 0.0) or 0.0) for o in sub_occs) / len(sub_occs)
            out.append({
                "segment_id": len(out),
                "start_ms": int(sub_occs[0].get("timestamp_ms", s_start)),
                "end_ms": int(sub_occs[-1].get("timestamp_ms", s_end)),
                "text": best_text,
                "confidence": round(avg_conf, 4),
                "num_occurrences": len(sub_occs),
            })

    if len(out) != len(segments):
        for idx, s in enumerate(out):
            s["segment_id"] = idx
    return out


def _merge_occurrences(dst: TextTrack, src: TextTrack) -> None:
    combined = sorted(
        dst.occurrences + src.occurrences,
        key=lambda o: (o.timestamp_ms, o.frame_id),
    )
    # Deduplicate by frame_id, keeping the highest-confidence observation per frame.
    by_frame: dict[int, DetectionOccurrence] = {}
    for occ in combined:
        prev = by_frame.get(occ.frame_id)
        if prev is None or (occ.confidence, len(occ.text_norm.strip())) > (
            prev.confidence,
            len(prev.text_norm.strip()),
        ):
            by_frame[occ.frame_id] = occ
    occurrences = sorted(by_frame.values(), key=lambda o: (o.timestamp_ms, o.frame_id))

    dst.occurrences = occurrences
    dst.start_ms = min(o.timestamp_ms for o in occurrences)
    dst.end_ms = max(o.timestamp_ms for o in occurrences)
    # Recompute EMA bbox across merged occurrences instead of snapping to the last frame
    ema_bbox = list(occurrences[0].bbox)
    for occ in occurrences[1:]:
        ema_bbox = [int(round(0.7 * ema_bbox[k] + 0.3 * occ.bbox[k])) for k in range(4)]
    dst.bbox = ema_bbox
    dst.segments = []
    dst.n_text_changes = 0

    for occ in occurrences:
        if not dst.segments:
            dst.segments.append(
                TextSegment(
                    segment_id=0,
                    start_ms=occ.timestamp_ms,
                    end_ms=occ.timestamp_ms,
                    text=occ.text_norm,
                    confidence=occ.confidence,
                    num_occurrences=1,
                )
            )
            continue

        latest = dst.segments[-1]
        if string_similarity(occ.text_norm, latest.text) >= SAME_TEXT_SIMILARITY:
            latest.end_ms = occ.timestamp_ms
            latest.num_occurrences += 1
            latest.confidence = (
                latest.confidence * (latest.num_occurrences - 1) + occ.confidence
            ) / latest.num_occurrences
        else:
            dst.n_text_changes += 1
            dst.segments.append(
                TextSegment(
                    segment_id=len(dst.segments),
                    start_ms=occ.timestamp_ms,
                    end_ms=occ.timestamp_ms,
                    text=occ.text_norm,
                    confidence=occ.confidence,
                    num_occurrences=1,
                )
            )

    if dst.segments:
        occ_dicts = [o.to_dict() for o in dst.occurrences]
        seg_dicts = [s.to_dict() for s in dst.segments]
        seg_dicts = split_sustained_segment_transitions(seg_dicts, occ_dicts)
        if len(seg_dicts) >= 2:
            seg_dicts = consolidate_track_segments(seg_dicts)
        seg_dicts = resolve_segment_consensus_texts(seg_dicts, occ_dicts)
        if len(seg_dicts) != len(dst.segments) or any(
            seg_dicts[i]["text"] != dst.segments[i].text
            or int(seg_dicts[i]["start_ms"]) != dst.segments[i].start_ms
            or int(seg_dicts[i]["end_ms"]) != dst.segments[i].end_ms
            for i in range(len(seg_dicts))
        ):
            dst.segments = [
                TextSegment(
                    segment_id=idx,
                    start_ms=int(s["start_ms"]),
                    end_ms=int(s["end_ms"]),
                    text=str(s["text"]),
                    confidence=float(s["confidence"]),
                    num_occurrences=int(s["num_occurrences"]),
                )
                for idx, s in enumerate(seg_dicts)
            ]
            dst.n_text_changes = max(0, len(dst.segments) - 1)
    if isinstance(dst.features, dict):
        dst.features.pop("dominant_text", None)


def _track_avg_confidence(track: TextTrack) -> float:
    if track.occurrences:
        return sum(o.confidence for o in track.occurrences) / len(track.occurrences)
    return float((track.features or {}).get("avg_confidence", 0.0) or 0.0)


def merge_fragmented_tracks(
    tracks: list[TextTrack],
    video_duration_ms: int = 0,
    frame_width: int = 1280,
    frame_height: int = 720,
    max_gap_ms: int = 800,
    iou_threshold: float = 0.35,
    centroid_threshold: float = 0.04,
    text_similarity_threshold: float = 0.90,
    sample_interval_ms: int = 0,
) -> list[TextTrack]:
    """Conservatively merge track fragments caused by short detection gaps.

    A merge requires the same spatial region *and* either near-identical text,
    a tiny OCR fragment, or a single-frame fade-in/fade-out OCR glitch adjacent
    to a higher-confidence multi-frame track at the same bounding box.
    """
    if not tracks:
        return []

    eff_max_gap_ms = max(max_gap_ms, int(round(sample_interval_ms * 1.25))) if sample_interval_ms > 0 else max_gap_ms
    ordered = sorted(tracks, key=lambda t: (t.start_ms, t.track_id))
    groups: list[TextTrack] = []

    for track in ordered:
        if not track.occurrences:
            continue

        track_text = _track_dominant_text(track)
        merged = False

        for group in reversed(groups):
            gap = track.start_ms - group.end_ms
            if gap > eff_max_gap_ms or gap < -eff_max_gap_ms:
                continue

            iou = bbox_iou(track.bbox, group.bbox)
            spatial_match = (
                iou >= iou_threshold
                or centroid_distance(track.bbox, group.bbox, frame_width, frame_height)
                <= centroid_threshold
            )
            group_text = _track_dominant_text(group)
            text_sim = string_similarity(track_text, group_text)
            t1 = track_text.strip().lower()
            t2 = group_text.strip().lower()
            # Only treat as tiny fragment if text is similar or one is a substring of the other
            # (e.g. OCR single-char drop), never merge distinct short words like "Oh" and "Yeah".
            tiny_fragment = (
                min(len(t1), len(t2)) <= 2
                and (text_sim >= 0.70 or (bool(t1) and bool(t2) and (t1 in t2 or t2 in t1)))
            )

            # Single-frame boundary fade/crossfade OCR glitch adjacent to a higher-confidence
            # multi-frame track at the exact same subtitle box.
            is_fade_glitch = False
            if gap >= 0 and iou >= 0.70 and text_sim >= DEFAULT_GROUPING_THRESHOLDS.fade_glitch_min_similarity:
                n_group = len(group.occurrences)
                n_track = len(track.occurrences)
                if (n_group == 1 and n_track >= 2) or (n_track == 1 and n_group >= 2):
                    single_tr, multi_tr = (group, track) if n_group == 1 else (track, group)
                    if _track_avg_confidence(single_tr) < _track_avg_confidence(multi_tr):
                        is_fade_glitch = True

            if (spatial_match and (text_sim >= text_similarity_threshold or tiny_fragment)) or is_fade_glitch:
                _merge_occurrences(group, track)
                merged = True
                break

        if not merged:
            groups.append(track)

    groups.sort(key=lambda t: t.start_ms)
    for track in groups:
        compute_track_features(
            track,
            video_duration_ms=video_duration_ms,
            frame_width=frame_width,
            frame_height=frame_height,
        )
    return groups


class Tracker:
    """Frame-by-frame tracker associating bounding geometries across temporal samples.

    Maintained for backward compatibility. Instantiates GreedyTracker.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        from lyra_ocr.trackers.greedy import GreedyTracker

        return GreedyTracker(*args, **kwargs)


def track_ocr_results(
    frames_ocr_data: list[dict[str, Any]] | dict[str, Any],
    video_duration_ms: int = 0,
    frame_width: int = 1280,
    frame_height: int = 720,
    iou_threshold: float = 0.30,
    max_gap_ms: int = 2000,
    tracker_name: str = "greedy",
    **kwargs: Any,
) -> list[TextTrack]:
    """Convenience helper to run a tracker over frame OCR data (list or ocr_raw dict)."""
    from lyra_ocr.trackers import get_tracker

    if isinstance(frames_ocr_data, dict):
        frames = frames_ocr_data.get("frames", [])
        if not video_duration_ms and "probe" in frames_ocr_data:
            dur_sec = frames_ocr_data["probe"].get("duration", 0)
            video_duration_ms = int(dur_sec * 1000)
    else:
        frames = frames_ocr_data

    tracker = get_tracker(
        name=tracker_name,
        frame_width=frame_width,
        frame_height=frame_height,
        iou_threshold=iou_threshold,
        max_gap_ms=max_gap_ms,
        **kwargs,
    )
    for frame in frames:
        tracker.update(frame)
    return tracker.finalize(video_duration_ms=video_duration_ms)
