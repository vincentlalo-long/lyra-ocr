"""Unit tests for small-text crop preprocessing and tall 2-line quad splitting."""

import cv2
import numpy as np

from lyra_ocr.config import OcrPreprocessThresholds
from lyra_ocr.ocr.detect import Detection, crop_quad, split_multiline_crop_quads
from lyra_ocr.ocr.engine import OCREngine, preprocess_crop_for_recognition


def test_preprocess_crop_upscales_small_text_with_padding():
    # 14px tall x 120px wide synthetic crop with white text strokes on dark background
    crop = np.zeros((14, 120, 3), dtype=np.uint8)
    for x in range(10, 110, 6):
        crop[3:11, x : x + 2] = 240

    out = preprocess_crop_for_recognition(crop)

    # Upscaled height >= 56px + 4px top/bottom border padding => >= 64px
    assert out.shape[0] >= 64
    assert out.shape[1] >= 480 + 8
    assert out.dtype == np.uint8


def test_preprocess_crop_handles_empty_or_none():
    assert preprocess_crop_for_recognition(None) is None
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    res = preprocess_crop_for_recognition(empty)
    assert res.size == 0


def test_split_multiline_crop_quads_splits_two_line_box():
    # 90x260 frame containing a 72px tall 2-line text block at y=[8..80]
    frame = np.zeros((90, 260, 3), dtype=np.uint8)
    # Draw crisp vertical stroke patterns simulating 2 text lines separated by a gap around y=44
    for x in range(20, 220, 8):
        frame[16:34, x : x + 3] = 255  # Top line (y = 16..34)
        frame[54:72, x : x + 3] = 255  # Bottom line (y = 54..72)

    quad = np.array([[10, 8], [230, 8], [230, 80], [10, 80]], dtype=np.float32)
    out_quads, out_scores = split_multiline_crop_quads(frame, [quad], [0.95])

    assert len(out_quads) == 2
    assert out_scores == [0.95, 0.95]

    y_center_0 = float(np.mean(out_quads[0][:, 1]))
    y_center_1 = float(np.mean(out_quads[1][:, 1]))
    assert y_center_0 < 40.0
    assert y_center_1 > 45.0
    assert abs(y_center_1 - y_center_0) >= 24.0


def test_split_multiline_crop_quads_keeps_single_tall_line():
    frame = np.zeros((90, 260, 3), dtype=np.uint8)
    # Continuous strokes across the whole middle (no clear horizontal valley)
    for x in range(20, 220, 8):
        frame[16:72, x : x + 3] = 255

    quad = np.array([[10, 8], [230, 8], [230, 80], [10, 80]], dtype=np.float32)
    out_quads, out_scores = split_multiline_crop_quads(frame, [quad], [0.90])

    assert len(out_quads) == 1
    assert out_scores == [0.90]


def test_preprocess_crop_respects_enable_clahe_false():
    # Gradient crop with std >= clahe_min_std: enable_clahe=False must not alter interior pixels
    crop = np.tile(np.linspace(20, 220, 80, dtype=np.uint8), (40, 1))
    crop_bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    out = preprocess_crop_for_recognition(
        crop_bgr,
        thresholds=OcrPreprocessThresholds(enable_clahe=False, border_pad_px=0),
    )
    assert np.array_equal(out, crop_bgr)


def test_crop_quad_margin_px_expands_warped_dimensions():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    poly = [[20, 30], [120, 30], [120, 50], [20, 50]]
    tight = crop_quad(img, poly, margin_px=0)
    padded = crop_quad(img, poly, margin_px=3)
    assert padded.shape[0] == tight.shape[0] + 6
    assert padded.shape[1] == tight.shape[1] + 6

    # Edge polygon clamps outward expansion to image bounds without failing
    edge_poly = [[0, 0], [50, 0], [50, 20], [0, 20]]
    edge_padded = crop_quad(img, edge_poly, margin_px=5)
    assert edge_padded.shape[0] == 25
    assert edge_padded.shape[1] == 55


def test_soft_bw_retry_skips_double_preprocessing(monkeypatch):
    calls = []
    orig = preprocess_crop_for_recognition

    def spy(crop, *, thresholds=None):
        calls.append(crop.shape)
        return orig(crop, thresholds=thresholds)

    monkeypatch.setattr("lyra_ocr.ocr.engine.preprocess_crop_for_recognition", spy)

    class _StubRec:
        def __init__(self, txt, score):
            self.txts = [txt]
            self.scores = [score]

    engine = OCREngine.__new__(OCREngine)
    engine._default_model = OCREngine.DEFAULT_MODEL
    engine._preprocess_thresholds = OcrPreprocessThresholds(soft_bw_skip_repreprocess=True)
    engine._models = {
        OCREngine.DEFAULT_MODEL: lambda img: _StubRec("hikan", 0.70),
        "latin_PP-OCRv5_rec_mobile": lambda img: _StubRec("hikan", 0.70),
    }
    engine.recognize_crops = lambda crops, model_id=None: [("hikan", 0.70, OCREngine.DEFAULT_MODEL)]

    frame = np.zeros((60, 200, 3), dtype=np.uint8)
    frame[15:45, 20:180] = 240
    det = Detection(polygon=[[10, 10], [190, 10], [190, 50], [10, 50]], bbox=[10, 10, 190, 50], score=0.95)
    engine.process_detections(frame, [det])
    # Latin fallback calls preprocess once; soft B&W retry must skip preprocess (still 1 call)
    assert len(calls) == 1

    # A/B toggle soft_bw_skip_repreprocess=False restores old behavior (2 calls)
    calls.clear()
    engine._preprocess_thresholds = OcrPreprocessThresholds(soft_bw_skip_repreprocess=False)
    engine.process_detections(frame, [det])
    assert len(calls) == 2
