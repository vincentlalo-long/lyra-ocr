"""Base class and common interfaces for video text tracking strategies."""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from typing import Any

from lyra_ocr.track import (
    SAME_TEXT_SIMILARITY,
    DetectionOccurrence,
    TextSegment,
    TextTrack,
    compute_track_features,
    consolidate_track_segments,
    resolve_segment_consensus_texts,
    split_sustained_segment_transitions,
    string_similarity,
)

#: Text similarity below which a spatially stable region is treated as hosting a
#: new text object rather than OCR jitter of the previous one. Measured on lyric
#: fixtures: consecutive lines score 0.27-0.43, single-character OCR jitter 0.96+.
TURNOVER_SPLIT_SIMILARITY = 0.60


class BaseTracker(ABC):
    """Abstract base class for all text tracking strategies."""

    def __init__(
        self,
        frame_width: int = 1280,
        frame_height: int = 720,
        max_gap_ms: int = 2000,
        turnover_split_similarity: float = TURNOVER_SPLIT_SIMILARITY,
        **kwargs: Any,
    ) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.max_gap_ms = max_gap_ms
        self.turnover_split_similarity = turnover_split_similarity
        self.next_track_id = 1
        self.active_tracks: list[TextTrack] = []
        self.finished_tracks: list[TextTrack] = []

    def _merge_same_line_detections(
        self,
        detections: list[DetectionOccurrence],
    ) -> list[DetectionOccurrence]:
        """Join horizontally split OCR boxes that belong to the same single subtitle line.

        DBNet often splits a Japanese/CJK subtitle at a fullwidth space into two adjacent
        boxes at the same vertical band (gap <= 0.65 * line height, or slight box overlap).
        Joining them left-to-right before tracking prevents split tracks and half-line cues.
        """
        if len(detections) < 2:
            return detections

        max_line_h = 0.15 * max(1, self.frame_height)
        ordered = sorted(detections, key=lambda d: (d.bbox[0], d.bbox[1]) if len(d.bbox) == 4 else (0, 0))
        used = [False] * len(ordered)
        merged: list[DetectionOccurrence] = []

        def _is_cjk_text(s: str) -> bool:
            compact = re.sub(r"\s+", "", s)
            if not compact:
                return False
            cjk = len(re.findall(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]", compact))
            return cjk > 0 and (cjk / len(compact)) >= 0.5

        from lyra_ocr.classify import is_credit_or_staff_text

        def _can_join(a: DetectionOccurrence, b: DetectionOccurrence) -> tuple[bool, float, float]:
            if len(a.bbox) != 4 or len(b.bbox) != 4:
                return False, 0.0, 1.0
            ta = a.text_norm.strip()
            tb = b.text_norm.strip()
            if not ta or not tb:
                return False, 0.0, 1.0
            if is_credit_or_staff_text(ta) or is_credit_or_staff_text(tb):
                return False, 0.0, 1.0
            ax1, ay1, ax2, ay2 = a.bbox
            bx1, by1, bx2, by2 = b.bbox
            ha, hb = max(1, ay2 - ay1), max(1, by2 - by1)
            wa, wb = max(1, ax2 - ax1), max(1, bx2 - bx1)
            if max(ha, hb) > max_line_h:
                return False, 0.0, 1.0
            y_ov = min(ay2, by2) - max(ay1, by1)
            if y_ov < 0.50 * min(ha, hb):
                return False, 0.0, 1.0
            if min(ha, hb) / max(ha, hb) < 0.65:
                return False, 0.0, 1.0
            x_gap = bx1 - ax2
            x_ov = max(0, ax2 - bx1)
            avg_h = 0.5 * (ha + hb)
            if x_ov > 0.25 * min(wa, wb) or x_gap > 0.65 * avg_h:
                return False, 0.0, avg_h
            # Never double-concatenate duplicate/substring detections.
            ca = re.sub(r"\s+", "", ta.lower())
            cb = re.sub(r"\s+", "", tb.lower())
            if not ca or not cb or ca in cb or cb in ca or string_similarity(ca, cb) >= 0.85:
                return False, 0.0, avg_h
            return True, float(x_gap), avg_h

        for i, det in enumerate(ordered):
            if used[i]:
                continue
            used[i] = True
            cur = det
            changed = True
            while changed:
                changed = False
                for j in range(i + 1, len(ordered)):
                    if used[j]:
                        continue
                    ok, x_gap, avg_h = _can_join(cur, ordered[j])
                    if not ok:
                        continue
                    nxt = ordered[j]
                    used[j] = True
                    both_cjk = _is_cjk_text(cur.text_norm) and _is_cjk_text(nxt.text_norm)
                    sep = "" if (both_cjk and x_gap <= 0.15 * avg_h) else " "
                    x1 = min(cur.bbox[0], nxt.bbox[0])
                    y1 = min(cur.bbox[1], nxt.bbox[1])
                    x2 = max(cur.bbox[2], nxt.bbox[2])
                    y2 = max(cur.bbox[3], nxt.bbox[3])
                    w_cur = max(1, len(cur.text_norm.strip()))
                    w_nxt = max(1, len(nxt.text_norm.strip()))
                    conf = (cur.confidence * w_cur + nxt.confidence * w_nxt) / (w_cur + w_nxt)
                    cur = DetectionOccurrence(
                        frame_id=cur.frame_id,
                        timestamp_ms=cur.timestamp_ms,
                        polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                        bbox=[x1, y1, x2, y2],
                        text_raw=f"{cur.text_raw.strip()}{sep}{nxt.text_raw.strip()}",
                        text_norm=f"{cur.text_norm.strip()}{sep}{nxt.text_norm.strip()}",
                        confidence=conf,
                        model_id=cur.model_id,
                        script=cur.script,
                    )
                    changed = True
                    break
            merged.append(cur)

        return merged

    def parse_detections(self, frame_data: dict[str, Any]) -> list[DetectionOccurrence]:
        """Extract and normalize DetectionOccurrence instances from raw frame data."""
        frame_id = frame_data.get("frame_id", 0)
        timestamp_ms = frame_data.get("timestamp_ms", 0)
        raw_boxes = frame_data.get("boxes", [])

        detections: list[DetectionOccurrence] = []
        for b in raw_boxes:
            if "text_raw" not in b and "text" not in b:
                raise ValueError(
                    f"Invalid detection schema in frame {frame_id}: missing 'text' or 'text_raw' in {b}"
                )
            raw_text = b.get("text_raw") or b.get("text") or ""
            norm_text = b.get("text_norm") or unicodedata.normalize("NFC", raw_text)
            model_id = b.get("model_id", "unknown")

            detections.append(
                DetectionOccurrence(
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    polygon=b.get("polygon", []),
                    bbox=b.get("bbox", [0, 0, 0, 0]),
                    text_raw=raw_text,
                    text_norm=norm_text,
                    confidence=float(b.get("confidence", 0.0)),
                    model_id=model_id,
                    script=b.get("script", "latin"),
                )
            )
        return self._merge_same_line_detections(detections)

    def add_occurrence_to_track(
        self,
        track: TextTrack,
        det: DetectionOccurrence,
        smooth_box: bool = True,
    ) -> None:
        """Add a detection occurrence to a track and update text continuity segments."""
        track.end_ms = det.timestamp_ms
        if smooth_box:
            # Weighted average smoothing of bounding box [xmin, ymin, xmax, ymax]
            track.bbox = [
                int(0.7 * track.bbox[0] + 0.3 * det.bbox[0]),
                int(0.7 * track.bbox[1] + 0.3 * det.bbox[1]),
                int(0.7 * track.bbox[2] + 0.3 * det.bbox[2]),
                int(0.7 * track.bbox[3] + 0.3 * det.bbox[3]),
            ]
        else:
            track.bbox = det.bbox
        track.occurrences.append(det)

        # Check text continuity with latest segment
        if track.segments:
            latest_seg = track.segments[-1]
            sim = string_similarity(det.text_norm, latest_seg.text)

            # Same text continuing (allow minor OCR character jitter >= 0.85)
            if sim >= SAME_TEXT_SIMILARITY or det.text_norm == latest_seg.text:
                latest_seg.end_ms = det.timestamp_ms
                latest_seg.num_occurrences += 1
                latest_seg.confidence = (
                    latest_seg.confidence * (latest_seg.num_occurrences - 1)
                    + det.confidence
                ) / latest_seg.num_occurrences
            else:
                # Text content changed within this spatial region!
                track.n_text_changes += 1
                new_seg = TextSegment(
                    segment_id=len(track.segments),
                    start_ms=det.timestamp_ms,
                    end_ms=det.timestamp_ms,
                    text=det.text_norm,
                    confidence=det.confidence,
                    num_occurrences=1,
                )
                track.segments.append(new_seg)

    def is_text_turnover(self, track: TextTrack, det: DetectionOccurrence) -> bool:
        """True when det is different text occupying the track's region."""
        latest_text = track.segments[-1].text if track.segments else ""
        if not latest_text:
            return False
        return string_similarity(det.text_norm, latest_text) < self.turnover_split_similarity

    def associate(self, track: TextTrack, det: DetectionOccurrence) -> TextTrack:
        """Attach det to track, starting a new track when the text identity changed.

        A stable region that swaps its text holds two different text objects (the
        classic karaoke case: consecutive lines share one position). Keeping them
        in one track would give both lines a single span, a single dominant text
        and a single human label. Returns the track that now owns det.
        """
        if self.is_text_turnover(track, det):
            return self._retire_and_replace(track, det)
        self.add_occurrence_to_track(track, det)
        return track

    def _retire_and_replace(self, track: TextTrack, det: DetectionOccurrence) -> TextTrack:
        """Close track at its last observation and put a fresh track in its place."""
        new_track = self.create_new_track(det)
        for idx, candidate in enumerate(self.active_tracks):
            if candidate is track:
                self.active_tracks[idx] = new_track
                break
        self.finished_tracks.append(track)
        return new_track

    def create_new_track(self, det: DetectionOccurrence) -> TextTrack:
        """Create and return a new TextTrack instance for an unmatched detection."""
        new_track = TextTrack(
            track_id=self.next_track_id,
            start_ms=det.timestamp_ms,
            end_ms=det.timestamp_ms,
            bbox=det.bbox,
            occurrences=[det],
            segments=[
                TextSegment(
                    segment_id=0,
                    start_ms=det.timestamp_ms,
                    end_ms=det.timestamp_ms,
                    text=det.text_norm,
                    confidence=det.confidence,
                    num_occurrences=1,
                )
            ],
            n_text_changes=0,
        )
        self.next_track_id += 1
        return new_track

    @abstractmethod
    def update(self, frame_data: dict[str, Any]) -> None:
        """Process a single frame OCR result and associate boxes to tracks."""
        pass

    def finalize(self, video_duration_ms: int = 0) -> list[TextTrack]:
        """Close active tracks, sort chronologically, and compute statistical features."""
        for tr in self.active_tracks:
            self.finished_tracks.append(tr)
        self.active_tracks = []

        self.finished_tracks.sort(key=lambda t: t.start_ms)

        for tr in self.finished_tracks:
            if tr.segments:
                seg_dicts = [s.to_dict() for s in tr.segments]
                occ_dicts = [o.to_dict() for o in tr.occurrences] if tr.occurrences else []
                if occ_dicts:
                    seg_dicts = split_sustained_segment_transitions(seg_dicts, occ_dicts)
                if len(seg_dicts) >= 2:
                    seg_dicts = consolidate_track_segments(seg_dicts)
                if occ_dicts:
                    seg_dicts = resolve_segment_consensus_texts(seg_dicts, occ_dicts)
                if len(seg_dicts) != len(tr.segments) or any(
                    seg_dicts[i]["text"] != tr.segments[i].text
                    or int(seg_dicts[i]["start_ms"]) != tr.segments[i].start_ms
                    or int(seg_dicts[i]["end_ms"]) != tr.segments[i].end_ms
                    for i in range(len(seg_dicts))
                ):
                    tr.segments = [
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
                    tr.n_text_changes = max(0, len(tr.segments) - 1)
            compute_track_features(
                tr,
                video_duration_ms=video_duration_ms,
                frame_width=self.frame_width,
                frame_height=self.frame_height,
            )

        return self.finished_tracks

    @property
    def all_tracks(self) -> list[TextTrack]:
        return self.finished_tracks + self.active_tracks
