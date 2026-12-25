import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from lyra_ocr.lyric.models import LyricCue
from lyra_ocr.lyric.timing import refine_timings
from lyra_ocr.video.frames import FramePacket


def test_refine_timings_disabled():
    cues = [LyricCue(start_ms=1000, end_ms=3000, text="TEST")]
    res = refine_timings(cues, "video.mp4", {}, "/tmp/nonexistent", enabled=False)
    assert res == cues
    assert res[0].start_ms == 1000


def test_refine_timings_missing_files(tmp_path: Path):
    cues = [LyricCue(start_ms=1000, end_ms=3000, text="TEST")]
    # Video exists but artifacts dir has no frame_index.json
    video_path = tmp_path / "vid.mp4"
    video_path.write_bytes(b"data")
    res = refine_timings(cues, str(video_path), {}, str(tmp_path), enabled=True)
    assert res == cues


@pytest.mark.parametrize("config, expected_end", [({}, 2840), ({"sample_fps": 1}, 3000)])
def test_refine_timings_with_mock_scan(tmp_path: Path, config, expected_end):
    video_path = tmp_path / "vid.mp4"
    video_path.write_bytes(b"data")

    # Create dummy frame and frame_index.json
    import cv2

    frame_img = np.zeros((100, 200, 3), dtype=np.uint8)
    # Put a white rectangle at [20, 20, 40, 40]
    frame_img[20:40, 20:40] = 255
    cv2.imwrite(str(tmp_path / "frame_0.jpg"), frame_img)

    frame_index = {
        "0": {"image_path": "frame_0.jpg", "timestamp_ms": 1000}
    }
    (tmp_path / "frame_index.json").write_text(json.dumps(frame_index), encoding="utf-8")

    tracks_data = {
        "tracks": [
            {
                "track_id": 1,
                "occurrences": [
                    {"frame_id": 0, "confidence": 0.99, "bbox": [20, 20, 40, 40]}
                ],
            }
        ]
    }
    (tmp_path / "tracks.json").write_text(json.dumps(tracks_data), encoding="utf-8")

    cue = LyricCue(
        start_ms=1000,
        end_ms=3000,
        text="TEST",
        source_track_ids=[1],
        bbox=[20, 20, 40, 40],
    )

    # Mock frames returned during dense scan
    # Let frame at 800ms have no match (zeros)
    # Let frame at 900ms have match (white box)
    # Let frame at 2800ms have match (white box)
    # Let frame at 3100ms have no match (zeros)
    match_frame = np.zeros((100, 200, 3), dtype=np.uint8)
    match_frame[20:40, 20:40] = 255

    no_match_frame = np.zeros((100, 200, 3), dtype=np.uint8)

    mock_packets = [
        FramePacket(frame_id=1, timestamp_ms=800, pts_time=0.8, image_path="", image_bgr=no_match_frame, jpeg_bytes=b"", pts_source=""),
        FramePacket(frame_id=2, timestamp_ms=900, pts_time=0.9, image_path="", image_bgr=match_frame, jpeg_bytes=b"", pts_source=""),
        FramePacket(frame_id=3, timestamp_ms=2800, pts_time=2.8, image_path="", image_bgr=match_frame, jpeg_bytes=b"", pts_source=""),
        FramePacket(frame_id=4, timestamp_ms=3100, pts_time=3.1, image_path="", image_bgr=no_match_frame, jpeg_bytes=b"", pts_source=""),
    ]

    with patch("lyra_ocr.lyric.timing.iter_sampled_frames", return_value=iter(mock_packets)):
        refined = refine_timings(
            [cue],
            str(video_path),
            {"probe": {"duration": 10.0, "width": 200, "height": 100}, "config": config},
            str(tmp_path),
            fps=25.0,
            window_ms=500,
            enabled=True,
        )

    assert len(refined) == 1
    # 900ms is the first matching frame, so start_ms should be 900
    assert refined[0].start_ms == 900
    assert refined[0].end_ms == expected_end
    assert refined[0].timing["ocr_ms"] == 1000
    assert refined[0].timing_source == "visual"


def test_refine_timings_uses_contiguous_run_around_peak(tmp_path: Path):
    import cv2

    video_path = tmp_path / "vid.mp4"
    video_path.write_bytes(b"data")

    match_frame = np.zeros((100, 200, 3), dtype=np.uint8)
    match_frame[20:40, 20:40] = 255
    no_match_frame = np.zeros((100, 200, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "frame_0.jpg"), match_frame)

    (tmp_path / "frame_index.json").write_text(
        json.dumps({"0": {"image_path": "frame_0.jpg", "timestamp_ms": 2000}}),
        encoding="utf-8",
    )
    (tmp_path / "tracks.json").write_text(
        json.dumps({"tracks": [{"track_id": 1, "occurrences": [{"frame_id": 0, "confidence": 0.99, "bbox": [20, 20, 40, 40]}]}]}),
        encoding="utf-8",
    )
    cue = LyricCue(start_ms=2000, end_ms=4000, text="TEST", source_track_ids=[1], bbox=[20, 20, 40, 40])

    # A stray matching frame at 600ms separated by a gap must NOT pull start_ms back to 600ms.
    mock_packets = [
        FramePacket(frame_id=1, timestamp_ms=600, pts_time=0.6, image_path="", image_bgr=match_frame, jpeg_bytes=b"", pts_source=""),
        FramePacket(frame_id=2, timestamp_ms=1000, pts_time=1.0, image_path="", image_bgr=no_match_frame, jpeg_bytes=b"", pts_source=""),
        FramePacket(frame_id=3, timestamp_ms=1900, pts_time=1.9, image_path="", image_bgr=match_frame, jpeg_bytes=b"", pts_source=""),
        FramePacket(frame_id=4, timestamp_ms=3800, pts_time=3.8, image_path="", image_bgr=match_frame, jpeg_bytes=b"", pts_source=""),
        FramePacket(frame_id=5, timestamp_ms=4100, pts_time=4.1, image_path="", image_bgr=no_match_frame, jpeg_bytes=b"", pts_source=""),
    ]
    with patch("lyra_ocr.lyric.timing.iter_sampled_frames", return_value=iter(mock_packets)):
        refined = refine_timings(
            [cue],
            str(video_path),
            {"probe": {"duration": 10.0, "width": 200, "height": 100}},
            str(tmp_path),
            fps=25.0,
            window_ms=1500,
            enabled=True,
        )
    assert refined[0].start_ms == 1900
    assert refined[0].end_ms == 3840


@pytest.mark.parametrize("config, expected_start", [({}, 2200), ({"sample_fps": 1.0}, 1000)])
def test_refine_timings_scopes_occurrence_window_and_clamps_inward_shrinkage(tmp_path: Path, config, expected_start):
    import cv2

    video_path = tmp_path / "vid.mp4"
    video_path.write_bytes(b"data")

    # Frame 0 (in cue window, at y=20..40) vs Frame 1 (outside cue window, higher conf, at y=60..80)
    frame_in = np.zeros((100, 200, 3), dtype=np.uint8)
    frame_in[20:40, 20:40] = 255
    cv2.imwrite(str(tmp_path / "frame_in.jpg"), frame_in)

    frame_out = np.zeros((100, 200, 3), dtype=np.uint8)
    frame_out[60:80, 20:40] = 255
    cv2.imwrite(str(tmp_path / "frame_out.jpg"), frame_out)

    frame_index = {
        "0": {"image_path": "frame_in.jpg", "timestamp_ms": 2000},
        "1": {"image_path": "frame_out.jpg", "timestamp_ms": 9000},
    }
    (tmp_path / "frame_index.json").write_text(json.dumps(frame_index), encoding="utf-8")

    tracks_data = {
        "tracks": [
            {
                "track_id": 1,
                "occurrences": [
                    # Inside [1000-500, 5000+500] = [500, 5500]
                    {"frame_id": 0, "timestamp_ms": 2000, "confidence": 0.90, "bbox": [20, 20, 40, 40]},
                    # Outside cue window, higher confidence -> MUST NOT be used as template!
                    {"frame_id": 1, "timestamp_ms": 9000, "confidence": 0.99, "bbox": [20, 60, 40, 80]},
                ],
            }
        ]
    }
    (tmp_path / "tracks.json").write_text(json.dumps(tracks_data), encoding="utf-8")

    cue = LyricCue(
        start_ms=1000,
        end_ms=5000,  # 4000ms span (> 2000ms)
        text="LONG CUE",
        source_track_ids=[1],
        bbox=[20, 20, 40, 40],
    )

    # Scan frames only match the in-window template (y=20..40) at 2800..3000ms
    # Without inward clamp, cue would shrink from [1000, 5000] to [2800, 3040].
    # Legacy manifests clamp the shift. At 1 FPS this match is outside the
    # first sample interval, so the original OCR span should survive intact.
    match_in = np.zeros((100, 200, 3), dtype=np.uint8)
    match_in[20:40, 20:40] = 255
    no_match = np.zeros((100, 200, 3), dtype=np.uint8)

    mock_packets = [
        FramePacket(frame_id=10, timestamp_ms=1000, pts_time=1.0, image_path="", image_bgr=no_match, jpeg_bytes=b"", pts_source=""),
        FramePacket(frame_id=11, timestamp_ms=2800, pts_time=2.8, image_path="", image_bgr=match_in, jpeg_bytes=b"", pts_source=""),
        FramePacket(frame_id=12, timestamp_ms=3000, pts_time=3.0, image_path="", image_bgr=match_in, jpeg_bytes=b"", pts_source=""),
        FramePacket(frame_id=13, timestamp_ms=5000, pts_time=5.0, image_path="", image_bgr=no_match, jpeg_bytes=b"", pts_source=""),
    ]

    with patch("lyra_ocr.lyric.timing.iter_sampled_frames", return_value=iter(mock_packets)):
        refined = refine_timings(
            [cue],
            str(video_path),
            {"probe": {"duration": 10.0, "width": 200, "height": 100}, "config": config},
            str(tmp_path),
            fps=25.0,
            window_ms=500,
            enabled=True,
        )

    assert len(refined) == 1
    assert refined[0].start_ms == expected_start
    assert refined[0].end_ms == (5000 if config else 3840)

