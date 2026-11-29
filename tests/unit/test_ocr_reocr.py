"""Unit tests for two-pass sharpest-keyframe re-OCR and CTC character confidence hook."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from lyra_ocr.config import DEFAULT_OCR_PREPROCESS_THRESHOLDS, OcrPreprocessThresholds
from lyra_ocr.ocr.engine import OCREngine
from lyra_ocr.ocr.reocr import (
    crop_sharpness_score,
    reocr_track_keyframes,
    select_track_keyframes,
)


def _make_text_frame(text: str = "hikari", *, blur_ksize: int = 0) -> np.ndarray:
    img = np.zeros((100, 300, 3), dtype=np.uint8)
    cv2.putText(img, text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3)
    if blur_ksize > 0:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)
    return img


def test_pass2_config_defaults():
    cfg = DEFAULT_OCR_PREPROCESS_THRESHOLDS
    assert cfg.enable_pass2_reocr is False
    assert cfg.pass2_max_keyframes_per_track == 3
    assert cfg.pass2_trigger_confidence == 0.90
    assert cfg.pass2_default_model_id == "multi_PP-OCRv6_rec_medium"


def test_crop_sharpness_score_penalizes_multicolor_karaoke_crops():
    mono = _make_text_frame("hikari")
    # Build a multicolor karaoke crop with same spatial edges: left half cyan, right half magenta
    multi = np.zeros_like(mono)
    cv2.putText(multi, "hikari", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 0), 3)
    right_mask = mono[:, 140:, 0] > 0
    multi[:, 140:][right_mask] = (255, 0, 255)

    # Same luminance/edge pattern in grayscale, except multicolor triggers 0.5x penalty
    mono_score = crop_sharpness_score(mono)
    multi_score = crop_sharpness_score(multi)
    assert mono_score > 0.0
    assert multi_score > 0.0
    assert multi_score < mono_score * 0.75
    assert crop_sharpness_score(np.array([], dtype=np.uint8)) == 0.0


def test_select_track_keyframes_prefers_sharp_interior_frame_over_blurry_boundary():
    sharp = _make_text_frame("hikari")
    blurry = _make_text_frame("hikari", blur_ksize=15)

    frames = {0: blurry, 1: blurry, 2: sharp, 3: blurry, 4: blurry}
    poly = [[10, 20], [250, 20], [250, 85], [10, 85]]
    track = {
        "track_id": 7,
        "occurrences": [
            {"frame_id": fid, "timestamp_ms": fid * 500, "polygon": poly, "text_norm": "hikan", "confidence": 0.80}
            for fid in range(5)
        ],
    }
    assert crop_sharpness_score(sharp) > crop_sharpness_score(blurry)
    selected = select_track_keyframes(track, frames.get, max_k=1)
    assert len(selected) == 1
    assert selected[0][0]["frame_id"] == 2


def test_select_track_keyframes_skips_boundary_frames_when_at_least_4_occurrences():
    sharp_boundary = _make_text_frame("hikari")
    # Interior frames are slightly softer than boundary frame 0, yet boundary 0 & 3 must be skipped
    soft_interior = _make_text_frame("hikari", blur_ksize=5)
    frames = {0: sharp_boundary, 1: soft_interior, 2: soft_interior, 3: sharp_boundary}
    poly = [[10, 20], [250, 20], [250, 85], [10, 85]]
    track = {
        "track_id": 1,
        "occurrences": [
            {"frame_id": fid, "timestamp_ms": fid * 500, "polygon": poly, "text_norm": "hikari", "confidence": 0.85}
            for fid in range(4)
        ],
    }
    selected = select_track_keyframes(track, frames.get, max_k=3)
    selected_ids = [occ["frame_id"] for occ, _, _ in selected]
    assert 0 not in selected_ids
    assert 3 not in selected_ids
    assert set(selected_ids) <= {1, 2}


def test_select_track_keyframes_deduplicates_identical_frames_and_timestamps():
    frame_a = _make_text_frame("hikari")
    frame_b = _make_text_frame("sora")
    frames = {
        0: frame_b,  # boundary
        1: frame_a.copy(),
        2: frame_a.copy(),  # duplicate image of frame 1
        3: frame_b.copy(),  # distinct interior frame
        4: frame_a.copy(),  # duplicate timestamp of frame 1
        5: frame_b,  # boundary
    }
    poly = [[10, 20], [250, 20], [250, 85], [10, 85]]
    track = {
        "track_id": 2,
        "occurrences": [
            {"frame_id": 0, "timestamp_ms": 0, "polygon": poly},
            {"frame_id": 1, "timestamp_ms": 500, "polygon": poly},
            {"frame_id": 2, "timestamp_ms": 1000, "polygon": poly},
            {"frame_id": 3, "timestamp_ms": 1500, "polygon": poly},
            {"frame_id": 4, "timestamp_ms": 500, "polygon": poly},  # same timestamp as fid=1
            {"frame_id": 5, "timestamp_ms": 2500, "polygon": poly},
        ],
    }
    selected = select_track_keyframes(track, frames.get, max_k=3)
    selected_ids = [occ["frame_id"] for occ, _, _ in selected]
    assert len(selected_ids) == 2
    assert 3 in selected_ids
    assert (1 in selected_ids) and (2 not in selected_ids) and (4 not in selected_ids)


def test_reocr_track_keyframes_uses_language_model_and_records_provenance():
    sharp = _make_text_frame("hikari")
    frames = {0: sharp, 1: sharp, 2: sharp, 3: sharp}
    poly = [[10, 20], [250, 20], [250, 85], [10, 85]]
    track = {
        "track_id": 7,
        "features": {"lang": "ja-Latn", "avg_confidence": 0.78, "dominant_text": "hikan"},
        "occurrences": [
            {"frame_id": fid, "timestamp_ms": fid * 500, "polygon": poly, "text_norm": "hikan", "confidence": 0.78}
            for fid in range(4)
        ],
    }

    class _StubEngine:
        def recognize_crop(self, crop, model_id=None, *, skip_preprocess=False):
            return ("hikari", 0.96, model_id or "multi_PP-OCRv6_rec_medium")

    res = reocr_track_keyframes([track], _StubEngine(), frames.get, thresholds=OcrPreprocessThresholds(enable_pass2_reocr=True))
    assert res[7]["text"] == "hikari"
    assert res[7]["model_id"] == "multi_PP-OCRv6_rec_medium"
    assert res[7]["changed"] is True
    assert len(res[7]["keyframe_ids"]) >= 1


def test_reocr_track_keyframes_disabled_by_default_and_skips_high_conf_english():
    sharp = _make_text_frame("hello")
    frames = {0: sharp, 1: sharp, 2: sharp}
    poly = [[10, 20], [250, 20], [250, 85], [10, 85]]
    en_high = {
        "track_id": 10,
        "features": {"lang": "en", "avg_confidence": 0.96, "dominant_text": "hello"},
        "occurrences": [
            {"frame_id": fid, "timestamp_ms": fid * 500, "polygon": poly, "text_norm": "hello", "confidence": 0.96}
            for fid in range(3)
        ],
    }
    ko_track = {
        "track_id": 11,
        "features": {"lang": "ko", "avg_confidence": 0.93, "dominant_text": "안녕"},
        "occurrences": [
            {"frame_id": fid, "timestamp_ms": fid * 500, "polygon": poly, "text_norm": "안녕", "confidence": 0.93}
            for fid in range(3)
        ],
    }

    calls: list[str | None] = []

    class _RecordingEngine:
        def recognize_crop(self, crop, model_id=None, *, skip_preprocess=False):
            calls.append(model_id)
            return ("안녕하세요", 0.97, model_id or "default")

    # Disabled by default
    assert reocr_track_keyframes([en_high, ko_track], _RecordingEngine(), frames.get) == {}
    assert calls == []

    # Enabled: high-conf consistent English is skipped; Korean routes to korean_PP-OCRv5_rec_mobile
    res = reocr_track_keyframes(
        [en_high, ko_track],
        _RecordingEngine(),
        frames.get,
        thresholds=OcrPreprocessThresholds(enable_pass2_reocr=True),
    )
    assert 10 not in res
    assert 11 in res
    assert res[11]["model_id"] == "korean_PP-OCRv5_rec_mobile"
    assert res[11]["text"] == "안녕하세요"
    assert res[11]["changed"] is True


def test_reocr_track_keyframes_confidence_weighted_aggregation_and_consensus_guard():
    f1 = _make_text_frame("hikari")
    f2 = _make_text_frame("hikari ")
    f3 = _make_text_frame("hikan")
    frames = {0: f1, 1: f2, 2: f3}
    poly = [[10, 20], [250, 20], [250, 85], [10, 85]]

    # Track 20: 2 agreeing keyframes (0.88 + 0.90 = 1.78) beat 1 higher-conf outlier (0.91)
    disagree_track = {
        "track_id": 20,
        "features": {"lang": "ja-Latn", "avg_confidence": 0.75, "dominant_text": "hikan"},
        "occurrences": [
            {"frame_id": 0, "timestamp_ms": 0, "polygon": poly, "text_norm": "hikan", "confidence": 0.70},
            {"frame_id": 1, "timestamp_ms": 500, "polygon": poly, "text_norm": "hikam", "confidence": 0.80},
            {"frame_id": 2, "timestamp_ms": 1000, "polygon": poly, "text_norm": "hikan", "confidence": 0.75},
        ],
    }

    # Track 21: High-confidence consensus (0.94) must NOT be overwritten by lower-confidence reading (0.76)
    consensus_track = {
        "track_id": 21,
        "features": {"lang": "es", "avg_confidence": 0.94, "dominant_text": "corazón"},
        "occurrences": [
            {"frame_id": 0, "timestamp_ms": 0, "polygon": poly, "text_norm": "corazón", "confidence": 0.94},
            {"frame_id": 1, "timestamp_ms": 500, "polygon": poly, "text_norm": "corazón", "confidence": 0.94},
        ],
    }

    class _MultiEngine:
        def __init__(self) -> None:
            self.idx = 0

        def recognize_crop(self, crop, model_id=None, *, skip_preprocess=False):
            seq = [
                ("hikari", 0.88, model_id),
                ("hikari", 0.90, model_id),
                ("hikam", 0.91, model_id),
                ("corazon", 0.76, model_id),
                ("corazon", 0.76, model_id),
            ]
            item = seq[self.idx]
            self.idx += 1
            return item

    res = reocr_track_keyframes(
        [disagree_track, consensus_track],
        _MultiEngine(),
        frames.get,
        thresholds=OcrPreprocessThresholds(enable_pass2_reocr=True),
    )
    assert res[20]["text"] == "hikari"
    assert res[20]["changed"] is True
    assert res[21]["text"] == "corazón"
    assert res[21]["changed"] is False


def test_recognize_crop_with_char_confs_populates_and_falls_back_gracefully():
    @dataclass
    class _WordInfo:
        confs: list[float]

    class _StubRapidWithWords:
        def __init__(self, params=None, **kwargs):
            self.return_word_box = False
            self.calls: list[bool] = []

        def __call__(self, img, return_word_box=False):
            self.calls.append(return_word_box)
            self.return_word_box = return_word_box
            return SimpleNamespace(
                txts=("hikari",),
                scores=(0.95,),
                word_results=(_WordInfo(confs=[0.99, 0.98, 0.97, 0.96, 0.95, 0.90]),),
            )

    with patch("rapidocr.RapidOCR", _StubRapidWithWords):
        engine = OCREngine()

    crop = _make_text_frame("hikari")
    text, score, char_confs, model_id = engine.recognize_crop_with_char_confs(crop, skip_preprocess=True)
    assert text == "hikari"
    assert score == 0.95
    assert model_id == engine.DEFAULT_MODEL
    assert char_confs == [
        ("h", 0.99),
        ("i", 0.98),
        ("k", 0.97),
        ("a", 0.96),
        ("r", 0.95),
        ("i", 0.90),
    ]
    # RapidOCR return_word_box flag must be restored after the call
    assert engine._models[engine.DEFAULT_MODEL].return_word_box is False

    # Stub without word_results populated -> returns [] gracefully
    class _StubRapidNoWords:
        def __init__(self, params=None, **kwargs):
            pass

        def __call__(self, img, return_word_box=False):
            return SimpleNamespace(txts=("sora",), scores=(0.88,))

    with patch("rapidocr.RapidOCR", _StubRapidNoWords):
        engine_no_words = OCREngine()

    text2, score2, char_confs2, _ = engine_no_words.recognize_crop_with_char_confs(crop)
    assert text2 == "sora"
    assert score2 == 0.88
    assert char_confs2 == []

    # Empty crop returns empty tuple
    assert engine_no_words.recognize_crop_with_char_confs(np.array([], dtype=np.uint8)) == (
        "",
        0.0,
        [],
        engine_no_words.DEFAULT_MODEL,
    )
