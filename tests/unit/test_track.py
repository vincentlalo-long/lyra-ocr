"""Unit tests for temporal text tracking (track.py)."""

import pytest
from lyra_ocr.ocr import TextLine


def make_box(xmin, ymin, xmax, ymax, text, conf=0.98, script="latin"):
    return {
        "polygon": [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]],
        "bbox": [xmin, ymin, xmax, ymax],
        "text_raw": text,
        "text_norm": text,
        "confidence": conf,
        "model_id": "PP-OCRv6_rec_small",
        "script": script,
    }


def test_iou_and_centroid():
    from lyra_ocr.track import bbox_iou, centroid_distance

    box1 = [100, 100, 200, 150]
    box2 = [100, 100, 200, 150]
    assert bbox_iou(box1, box2) == 1.0

    # Non-overlapping
    box3 = [300, 300, 400, 350]
    assert bbox_iou(box1, box3) == 0.0

    # 50% overlap approx
    box4 = [150, 100, 250, 150]
    iou = bbox_iou(box1, box4)
    assert 0.3 < iou < 0.4

    # Centroid distance
    dist = centroid_distance(box1, box2, 1280, 720)
    assert dist == 0.0


def test_tracker_associates_same_text_across_frames():
    from lyra_ocr.track import Tracker

    tracker = Tracker(frame_width=1280, frame_height=720, iou_threshold=0.3, max_gap_ms=1000)

    # Frame 0 (t = 1000ms)
    f0 = {
        "frame_id": 0,
        "timestamp_ms": 1000,
        "boxes": [
            make_box(500, 600, 800, 650, "Hello World"),
            make_box(50, 50, 200, 80, "CHANNEL LOGO"),
        ],
    }
    tracker.update(f0)
    assert len(tracker.active_tracks) == 2

    # Frame 1 (t = 1500ms) with slight box jitter
    f1 = {
        "frame_id": 1,
        "timestamp_ms": 1500,
        "boxes": [
            make_box(502, 601, 801, 652, "Hello World"),
            make_box(50, 50, 200, 80, "CHANNEL LOGO"),
        ],
    }
    tracker.update(f1)
    assert len(tracker.active_tracks) == 2

    # Both tracks should have 2 occurrences and 0 text changes
    for tr in tracker.active_tracks:
        assert len(tr.occurrences) == 2
        assert tr.n_text_changes == 0


def test_tracker_detects_text_change_in_same_region():
    from lyra_ocr.track import Tracker

    tracker = Tracker(frame_width=1280, frame_height=720, iou_threshold=0.3, max_gap_ms=1000)

    # Frame 0: Line 1
    tracker.update({
        "frame_id": 0,
        "timestamp_ms": 1000,
        "boxes": [make_box(500, 600, 800, 650, "First lyric line")],
    })

    # Frame 1: Still Line 1
    tracker.update({
        "frame_id": 1,
        "timestamp_ms": 1500,
        "boxes": [make_box(500, 600, 800, 650, "First lyric line")],
    })

    # Frame 2: Singer changes to Line 2 at the same position
    tracker.update({
        "frame_id": 2,
        "timestamp_ms": 2000,
        "boxes": [make_box(505, 598, 805, 649, "Second lyric line")],
    })

    tracker.finalize(video_duration_ms=5000)
    all_tracks = tracker.all_tracks
    assert len(all_tracks) == 1
    tr = all_tracks[0]
    assert len(tr.occurrences) == 3
    assert tr.n_text_changes == 1
    assert len(tr.segments) == 2
    assert tr.segments[0].text == "First lyric line"
    assert tr.segments[1].text == "Second lyric line"


def test_track_features_computation():
    from lyra_ocr.track import Tracker, compute_track_features

    tracker = Tracker(frame_width=1280, frame_height=720)
    tracker.update({
        "frame_id": 0,
        "timestamp_ms": 0,
        "boxes": [make_box(50, 50, 200, 80, "MY_CHANNEL")],
    })
    tracker.update({
        "frame_id": 1,
        "timestamp_ms": 10000,
        "boxes": [make_box(50, 50, 200, 80, "MY_CHANNEL")],
    })
    tracker.finalize(video_duration_ms=10000)

    tr = tracker.all_tracks[0]
    feat = compute_track_features(tr, video_duration_ms=10000, frame_width=1280, frame_height=720)

    assert feat["lifetime_ratio"] == 1.0
    assert feat["start_time_ratio"] == 0.0
    assert feat["n_text_changes"] == 0
    assert feat["is_corner"] is True
    assert feat["spatial_variance"] == 0.0


def test_tracker_legacy_schema_compatibility():
    from lyra_ocr.track import Tracker

    tracker = Tracker(frame_width=1280, frame_height=720)
    # Legacy schema has "text", no "text_raw" or "text_norm" or "model_id"
    legacy_frame = {
        "frame_id": 0,
        "timestamp_ms": 20000,
        "boxes": [
            {
                "polygon": [[48, 534], [460, 539], [459, 632], [46, 627]],
                "bbox": [46, 534, 460, 632],
                "text": "SUGARTiMe",
                "confidence": 0.8507,
                "script": "latin",
            }
        ],
    }
    tracker.update(legacy_frame)
    tracker.finalize(video_duration_ms=25000)

    assert len(tracker.all_tracks) == 1
    tr = tracker.all_tracks[0]
    occ = tr.occurrences[0]
    assert occ.text_raw == "SUGARTiMe"
    assert occ.text_norm == "SUGARTiMe"
    assert occ.model_id == "unknown"
    assert tr.segments[0].text == "SUGARTiMe"


def test_tracker_invalid_schema_missing_text():
    from lyra_ocr.track import Tracker

    tracker = Tracker(frame_width=1280, frame_height=720)
    invalid_frame = {
        "frame_id": 0,
        "timestamp_ms": 1000,
        "boxes": [
            {
                "polygon": [[10, 10], [50, 10], [50, 50], [10, 50]],
                "bbox": [10, 10, 50, 50],
                "confidence": 0.9,
            }
        ],
    }
    with pytest.raises(ValueError, match="missing 'text' or 'text_raw'"):
        tracker.update(invalid_frame)


def make_occurrence(frame_id, timestamp_ms, text, bbox=(100, 100, 400, 150), confidence=0.95):
    from lyra_ocr.track import DetectionOccurrence

    return DetectionOccurrence(
        frame_id=frame_id,
        timestamp_ms=timestamp_ms,
        polygon=[[bbox[0], bbox[1]], [bbox[2], bbox[1]], [bbox[2], bbox[3]], [bbox[0], bbox[3]]],
        bbox=list(bbox),
        text_raw=text,
        text_norm=text,
        confidence=confidence,
        model_id="PP-OCRv6_rec_small",
        script="latin",
    )


def test_merge_fragmented_tracks_merges_short_gap_same_text():
    from lyra_ocr.track import TextTrack, merge_fragmented_tracks

    t1 = TextTrack(
        track_id=1,
        start_ms=1000,
        end_ms=2000,
        bbox=[100, 100, 400, 150],
        occurrences=[
            make_occurrence(0, 1000, "Hello world"),
            make_occurrence(1, 2000, "Hello world"),
        ],
    )
    t2 = TextTrack(
        track_id=2,
        start_ms=2500,
        end_ms=3000,
        bbox=[102, 101, 401, 151],
        occurrences=[
            make_occurrence(2, 2500, "Hello world"),
            make_occurrence(3, 3000, "Hello world"),
        ],
    )

    merged = merge_fragmented_tracks([t1, t2], video_duration_ms=60000)

    assert len(merged) == 1
    assert len(merged[0].occurrences) == 4
    assert merged[0].start_ms == 1000
    assert merged[0].end_ms == 3000


def test_merge_fragmented_tracks_keeps_distinct_text_and_large_gaps():
    from lyra_ocr.track import TextTrack, merge_fragmented_tracks

    t1 = TextTrack(
        track_id=1,
        start_ms=1000,
        end_ms=2000,
        bbox=[100, 100, 400, 150],
        occurrences=[make_occurrence(0, 1000, "Line one")],
    )
    t2 = TextTrack(
        track_id=2,
        start_ms=2500,
        end_ms=3000,
        bbox=[100, 100, 400, 150],
        occurrences=[make_occurrence(2, 2500, "Totally different words")],
    )
    t3 = TextTrack(
        track_id=3,
        start_ms=5000,
        end_ms=6000,
        bbox=[100, 100, 400, 150],
        occurrences=[make_occurrence(3, 5000, "Line one")],
    )

    merged = merge_fragmented_tracks([t1, t2, t3], video_duration_ms=60000)

    assert len(merged) == 3


def test_merge_fragmented_tracks_preserves_short_adlibs():
    from lyra_ocr.track import TextTrack, merge_fragmented_tracks

    # t1 is "Oh", t2 is "Yeah" 500ms later at the same spatial position
    t1 = TextTrack(
        track_id=1,
        start_ms=1000,
        end_ms=1500,
        bbox=[100, 100, 400, 150],
        occurrences=[make_occurrence(0, 1000, "Oh")],
    )
    t2 = TextTrack(
        track_id=2,
        start_ms=2000,
        end_ms=2500,
        bbox=[100, 100, 400, 150],
        occurrences=[make_occurrence(1, 2000, "Yeah")],
    )

    merged = merge_fragmented_tracks([t1, t2], video_duration_ms=60000)
    assert len(merged) == 2
    assert merged[0].occurrences[0].text_norm == "Oh"
    assert merged[1].occurrences[0].text_norm == "Yeah"


def test_text_track_to_dict_includes_occurrences():
    from lyra_ocr.track import TextTrack, DetectionOccurrence

    tr = TextTrack(track_id=1, start_ms=1000, end_ms=2000, bbox=[10, 20, 30, 40])
    tr.occurrences = [
        DetectionOccurrence(
            frame_id=1,
            timestamp_ms=1000,
            polygon=[[10, 20], [30, 20], [30, 40], [10, 40]],
            bbox=[10, 20, 30, 40],
            text_raw="Hello",
            text_norm="Hello",
            confidence=0.95,
            model_id="PP-OCRv6_rec_small",
            script="latin",
        )
    ]
    d = tr.to_dict()
    assert "occurrences" in d
    assert len(d["occurrences"]) == 1
    assert d["occurrences"][0]["frame_id"] == 1
    assert d["occurrences"][0]["text_raw"] == "Hello"
    assert d["num_occurrences"] == 1


def test_merge_fragmented_tracks_absorbs_single_frame_fade_in_and_fade_out_glitches():
    from lyra_ocr.track import TextTrack, merge_fragmented_tracks

    # Fade-in glitch at 1fps (1000ms apart) at exact same bbox, lower confidence
    fade_in = TextTrack(
        track_id=1,
        start_ms=59000,
        end_ms=59000,
        bbox=[268, 0, 373, 16],
        occurrences=[make_occurrence(59, 59000, "Hel1o w0rld!", bbox=[268, 0, 373, 16], confidence=0.72)],
    )
    main_tr = TextTrack(
        track_id=2,
        start_ms=60000,
        end_ms=61000,
        bbox=[268, 0, 372, 15],
        occurrences=[
            make_occurrence(60, 60000, "Hello world!", bbox=[268, 0, 372, 15], confidence=0.95),
            make_occurrence(61, 61000, "Hello world!", bbox=[268, 0, 372, 15], confidence=0.93),
        ],
    )
    fade_out = TextTrack(
        track_id=3,
        start_ms=62000,
        end_ms=62000,
        bbox=[268, 0, 372, 15],
        occurrences=[make_occurrence(62, 62000, "He1lo wor1d", bbox=[268, 0, 372, 15], confidence=0.70)],
    )

    merged = merge_fragmented_tracks(
        [fade_in, main_tr, fade_out],
        video_duration_ms=120000,
        sample_interval_ms=1000,
    )
    assert len(merged) == 1
    assert merged[0].start_ms == 59000
    assert merged[0].end_ms == 62000
    assert merged[0].features["dominant_text"] == "Hello world!"


def test_merge_fragmented_tracks_does_not_absorb_distinct_single_frame_lyric():
    from lyra_ocr.track import TextTrack, merge_fragmented_tracks

    distinct_1f = TextTrack(
        track_id=1,
        start_ms=10000,
        end_ms=10000,
        bbox=[100, 100, 400, 150],
        occurrences=[make_occurrence(10, 10000, "Wake up now", bbox=[100, 100, 400, 150], confidence=0.80)],
    )
    next_2f = TextTrack(
        track_id=2,
        start_ms=11000,
        end_ms=12000,
        bbox=[100, 100, 400, 150],
        occurrences=[
            make_occurrence(11, 11000, "Dancing through the night", bbox=[100, 100, 400, 150], confidence=0.95),
            make_occurrence(12, 12000, "Dancing through the night", bbox=[100, 100, 400, 150], confidence=0.94),
        ],
    )

    merged = merge_fragmented_tracks(
        [distinct_1f, next_2f],
        video_duration_ms=120000,
        sample_interval_ms=1000,
    )
    assert len(merged) == 2


def test_merge_fragmented_tracks_absorbs_interspersed_glyph_error_fade_into_single_segment():
    from lyra_ocr.track import TextTrack, merge_fragmented_tracks

    # Similarity ~0.50 with interspersed OCR errors (no >=3-char prefix/suffix match)
    fade_in = TextTrack(
        track_id=1,
        start_ms=59000,
        end_ms=59000,
        bbox=[268, 0, 373, 16],
        occurrences=[make_occurrence(59, 59000, "axbxcxd", bbox=[268, 0, 373, 16], confidence=0.78)],
    )
    main_tr = TextTrack(
        track_id=2,
        start_ms=60000,
        end_ms=61000,
        bbox=[268, 0, 372, 15],
        occurrences=[
            make_occurrence(60, 60000, "a1b2c3d4e", bbox=[268, 0, 372, 15], confidence=0.94),
            make_occurrence(61, 61000, "a1b2c3d4e", bbox=[268, 0, 372, 15], confidence=0.92),
        ],
    )

    merged = merge_fragmented_tracks(
        [fade_in, main_tr],
        video_duration_ms=120000,
        sample_interval_ms=1000,
    )
    assert len(merged) == 1
    assert len(merged[0].segments) == 1
    assert merged[0].features["dominant_text"] == "a1b2c3d4e"


def test_split_sustained_segment_transitions_splits_similar_lines_and_skips_jitter():
    from lyra_ocr.track import Tracker, split_sustained_segment_transitions

    # Real sustained line transition with sim=0.87 >= 0.85 ("I Am Falling" -> "I Am Fading")
    tracker = Tracker(frame_width=1920, frame_height=1080, iou_threshold=0.3, max_gap_ms=2000)
    frames = [
        (31000, "I Am Falling", 0.97),
        (32000, "I Am Falling", 0.96),
        (33000, "I Am Falling", 0.98),
        (34000, "I Am Fading", 0.97),
        (35000, "I Am Fading", 0.97),
        (36000, "I Am Fading", 0.98),
    ]
    for fid, (ts, text, conf) in enumerate(frames):
        tracker.update({
            "frame_id": fid,
            "timestamp_ms": ts,
            "boxes": [make_box(605, 215, 1290, 420, text, conf=conf)],
        })
    tracks = tracker.finalize(video_duration_ms=60000)
    assert len(tracks) == 1
    assert [(s.start_ms, s.end_ms, s.text) for s in tracks[0].segments] == [
        (31000, 33000, "I Am Falling"),
        (34000, 36000, "I Am Fading"),
    ]

    # Whitespace/diacritic drift, 2-char OCR confusable (rn/m), and A->B->A flicker must stay merged.
    seg = [{"segment_id": 0, "start_ms": 0, "end_ms": 5000, "text": "Something", "confidence": 0.96, "num_occurrences": 6}]
    confusable_occs = [
        {"frame_id": i, "timestamp_ms": i * 1000, "text_norm": "Something" if i < 3 else "Sornething", "confidence": 0.96}
        for i in range(6)
    ]
    assert len(split_sustained_segment_transitions(seg, confusable_occs)) == 1

    flicker_occs = [
        {"frame_id": 0, "timestamp_ms": 0, "text_norm": "I Am Falling", "confidence": 0.97},
        {"frame_id": 1, "timestamp_ms": 1000, "text_norm": "I Am Falling", "confidence": 0.97},
        {"frame_id": 2, "timestamp_ms": 2000, "text_norm": "I Am Fading", "confidence": 0.97},
        {"frame_id": 3, "timestamp_ms": 3000, "text_norm": "I Am Fading", "confidence": 0.97},
        {"frame_id": 4, "timestamp_ms": 4000, "text_norm": "I Am Falling", "confidence": 0.97},
        {"frame_id": 5, "timestamp_ms": 5000, "text_norm": "I Am Falling", "confidence": 0.97},
    ]
    assert len(split_sustained_segment_transitions(seg, flicker_occs)) == 1


def test_tracker_merges_horizontally_split_same_line_detections():
    from lyra_ocr.track import Tracker

    tracker = Tracker(frame_width=1920, frame_height=1080, iou_threshold=0.3, max_gap_ms=2000)
    # Two halves of a Japanese line separated by a 10px fullwidth space (h=48px)
    tracker.update({
        "frame_id": 0,
        "timestamp_ms": 50000,
        "boxes": [
            make_box(704, 938, 970, 989, "辿り着いた場所", conf=0.99, script="cjk"),
            make_box(980, 941, 1208, 988, "蘇るあの記憶", conf=1.00, script="cjk"),
            # Far away on the same baseline (gap=430px >> 0.65*h): must stay separate
            make_box(1640, 941, 1700, 988, "ま", conf=0.99, script="cjk"),
        ],
    })
    tracks = tracker.finalize(video_duration_ms=100000)
    texts = sorted(t.segments[0].text for t in tracks)
    assert texts == ["ま", "辿り着いた場所 蘇るあの記憶"]
