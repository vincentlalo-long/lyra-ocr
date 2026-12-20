from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from lyra_ocr.config import OcrPreprocessThresholds
from lyra_ocr.ocr.detect import Detection
from lyra_ocr.ocr.engine import (
    OCREngine,
    has_multicolor_strokes,
    reconstruct_visual_word_spaces,
    to_soft_bw_stroke_crop,
)


def test_reconstruct_visual_word_spaces_splits_collapsed_romaji():
    # 32px x 240px image with 3 white word blocks on black background
    crop = np.zeros((32, 240), dtype=np.uint8)
    # "sono" (4 chars -> 40px)
    crop[6:26, 20:60] = 255
    # 12px black gap (60:72)
    # "kodou" (5 chars -> 50px)
    crop[6:26, 72:122] = 255
    # 12px black gap (122:134)
    # "wa" (2 chars -> 20px)
    crop[6:26, 134:154] = 255

    reconstructed = reconstruct_visual_word_spaces(crop, "sonokodouwa")
    assert reconstructed == "sono kodou wa"


def test_reconstruct_visual_word_spaces_preserves_continuous_word_with_kerning():
    # 32px x 240px image with single word "shinjita" with 2px kerning gaps
    crop = np.zeros((32, 240), dtype=np.uint8)
    x = 20
    # 7 letters, each 10px wide with 2px gaps
    for _ in range(7):
        crop[6:26, x : x + 10] = 255
        x += 12  # 10px letter + 2px gap

    reconstructed = reconstruct_visual_word_spaces(crop, "shinjita")
    assert reconstructed == "shinjita"


def test_reconstruct_visual_word_spaces_inserts_missing_space_in_partially_spaced_romaji():
    # 4 word blocks: "kimi" (40px), gap (12px), "nomonogatari" (120px), gap (12px), "na" (20px), gap (12px), "wa" (20px)
    # Collapsed token "kiminomonogatari" has length 16 >= 15.
    crop = np.zeros((32, 300), dtype=np.uint8)
    crop[6:26, 20:60] = 255    # "kimi" (40px)
    crop[6:26, 72:192] = 255   # "nomonogatari" (120px)
    crop[6:26, 204:224] = 255  # "na" (20px)
    crop[6:26, 236:256] = 255  # "wa" (20px)

    # OCR missed the space between "kimi" and "nomonogatari"
    reconstructed = reconstruct_visual_word_spaces(crop, "kiminomonogatari na wa")
    assert reconstructed == "kimi nomonogatari na wa"


def test_reconstruct_visual_word_spaces_dark_on_bright():
    # White background with dark text
    crop = np.full((32, 240), 255, dtype=np.uint8)
    crop[6:26, 20:60] = 0    # "sono"
    crop[6:26, 72:122] = 0   # "kodou"
    crop[6:26, 134:154] = 0  # "wa"

    reconstructed = reconstruct_visual_word_spaces(crop, "sonokodouwa")
    assert reconstructed == "sono kodou wa"


def test_reconstruct_visual_word_spaces_skips_cjk():
    crop = np.zeros((32, 240), dtype=np.uint8)
    crop[6:26, 20:60] = 255
    crop[6:26, 72:122] = 255

    reconstructed = reconstruct_visual_word_spaces(crop, "千本桜夜ニ紛レ")
    assert reconstructed == "千本桜夜ニ紛レ"


def test_process_detections_single_model_no_latin_fallback_and_keeps_high_conf():
    engine = OCREngine(default_model="PP-OCRv6_rec_small")
    img = np.zeros((100, 300, 3), dtype=np.uint8)
    det = Detection(
        polygon=[[10, 10], [200, 10], [200, 50], [10, 50]],
        bbox=[10, 10, 190, 40],
        score=0.9,
    )

    # High-confidence unspaced Latin word must stay on the single default model
    # without invoking any secondary recognizer.
    with patch.object(
        engine,
        "recognize_crops",
        return_value=[("Senbonzakura", 0.98, "PP-OCRv6_rec_small")],
    ), patch.object(engine, "recognize_crop") as mock_rec_crop:
        lines = engine.process_detections(img, [det])

        assert len(lines) == 1
        line = lines[0]
        assert not mock_rec_crop.called
        assert line.text_norm == "Senbonzakura"
        assert line.confidence == 0.98
        assert line.model_id == "PP-OCRv6_rec_small"


def test_get_model_offline_fallback_cooldown_does_not_poison_cache():
    engine = OCREngine(default_model="PP-OCRv6_rec_small")
    assert "latin_PP-OCRv5_rec_mobile" not in engine._models

    with patch("rapidocr.RapidOCR", side_effect=RuntimeError("weights unavailable")) as mock_rapid:
        model1 = engine._get_model("latin_PP-OCRv5_rec_mobile")
        assert model1 is engine._models[engine.DEFAULT_MODEL]
        assert mock_rapid.call_count == 1
        # Must NOT poison self._models permanently
        assert "latin_PP-OCRv5_rec_mobile" not in engine._models

        # Second immediate call within cooldown reuses fallback without retrying RapidOCR
        model2 = engine._get_model("latin_PP-OCRv5_rec_mobile")
        assert model2 is engine._models[engine.DEFAULT_MODEL]
        assert mock_rapid.call_count == 1

    # Once cooldown expires, a subsequent call can load the model cleanly
    engine._failed_models["latin_PP-OCRv5_rec_mobile"] = 0.0
    sentinel = object()
    with patch("rapidocr.RapidOCR", return_value=sentinel) as mock_rapid_ok:
        model3 = engine._get_model("latin_PP-OCRv5_rec_mobile")
        assert model3 is sentinel
        assert mock_rapid_ok.call_count == 1


def test_reconstruct_visual_word_spaces_splits_one_letter_boundary_word():
    # 1. 1-letter word at line end (len >= 9): "tokimade o" collapsed as "tokimadeo"
    crop_end = np.zeros((32, 240), dtype=np.uint8)
    crop_end[6:26, 20:100] = 255  # "tokimade" (80px)
    # 12px gap (100:112)
    crop_end[6:26, 112:122] = 255  # "o" (10px)

    reconstructed_end = reconstruct_visual_word_spaces(crop_end, "tokimadeo")
    assert reconstructed_end == "tokimade o"

    # 2. 1-letter word at line start (len >= 9): "I remember" collapsed as "Iremember"
    crop_start = np.zeros((32, 240), dtype=np.uint8)
    crop_start[6:26, 20:30] = 255  # "I" (10px)
    # 12px gap (30:42)
    crop_start[6:26, 42:122] = 255  # "remember" (80px)

    reconstructed_start = reconstruct_visual_word_spaces(crop_start, "Iremember")
    assert reconstructed_start == "I remember"


def test_reconstruct_visual_word_spaces_skips_already_spaced_lines_with_short_tokens():
    # Even when crop contains wide visual valleys (12px+), lines that already have
    # spaces and max token length <= 14 must be returned unmodified.
    crop = np.zeros((32, 240), dtype=np.uint8)
    crop[6:26, 20:60] = 255
    crop[6:26, 75:115] = 255
    crop[6:26, 130:170] = 255

    assert reconstruct_visual_word_spaces(crop, "mabataki kara") == "mabataki kara"
    assert reconstruct_visual_word_spaces(crop, "kimi no na wa") == "kimi no na wa"
    assert reconstruct_visual_word_spaces(crop, "abcdefghijklmn op") == "abcdefghijklmn op"


def test_reconstruct_visual_word_spaces_skips_short_single_tokens():
    # Single tokens shorter than 9 chars must never be split even with wide gaps.
    crop = np.zeros((32, 240), dtype=np.uint8)
    crop[6:26, 20:60] = 255
    crop[6:26, 75:115] = 255

    assert reconstruct_visual_word_spaces(crop, "mabataki") == "mabataki"
    assert reconstruct_visual_word_spaces(crop, "hirogaru") == "hirogaru"
    assert reconstruct_visual_word_spaces(crop, "tokio") == "tokio"


def test_reconstruct_visual_word_spaces_preserves_thin_colored_intra_word_strokes():
    # "torawarete" (len=10 >= 9) with a 6px intra-word gap (< min_gap = 9 for h_ink=20)
    # and isoluminant colored strokes must NOT be split.
    crop = np.full((32, 240, 3), (30, 110, 30), dtype=np.uint8)  # green bg (luma ~85)
    # Red letters (luma ~85 in BGR) with a 6px gap at 60:66
    crop[6:26, 20:60] = (30, 30, 220)
    crop[6:26, 66:126] = (30, 30, 220)

    assert reconstruct_visual_word_spaces(crop, "torawarete") == "torawarete"


def test_reconstruct_visual_word_spaces_color_invariant_isoluminant_words():
    # Red text (BGR: 30, 30, 220, luma ~85) on green background (BGR: 30, 110, 30, luma ~85)
    # Grayscale luminance has near-zero contrast, but color distance cleanly detects word valleys.
    crop = np.full((32, 240, 3), (30, 110, 30), dtype=np.uint8)
    crop[6:26, 20:60] = (30, 30, 220)    # "sono"
    crop[6:26, 72:122] = (30, 30, 220)   # "kodou"
    crop[6:26, 134:154] = (30, 30, 220)  # "wa"

    reconstructed = reconstruct_visual_word_spaces(crop, "sonokodouwa")
    assert reconstructed == "sono kodou wa"


def test_to_soft_bw_stroke_crop_upscales_normalizes_and_preserves_antialiasing():
    import cv2

    # 24px tall (< 48px) isoluminant colored crop with anti-aliased blurred edges
    crop = np.full((24, 100, 3), (30, 110, 30), dtype=np.uint8)
    crop[6:18, 20:80] = (30, 30, 220)
    crop = cv2.GaussianBlur(crop, (3, 3), 0.8)

    out = to_soft_bw_stroke_crop(crop)

    # Upscaled from H=24 to >=48, plus 4px top/bottom/left/right padding => H >= 56
    assert out.ndim == 3
    assert out.shape[2] == 3
    assert out.shape[0] >= 56
    assert out.dtype == np.uint8

    # Background maps near 0, stroke core maps near 255, anti-aliased edges stay intermediate
    assert int(out.min()) <= 5
    assert int(out.max()) >= 250
    gray = out[:, :, 0]
    intermediate = gray[(gray > 15) & (gray < 240)]
    assert intermediate.size > 0

    # Empty/None crops return safely
    assert to_soft_bw_stroke_crop(None) is None
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    assert to_soft_bw_stroke_crop(empty).size == 0


def test_process_detections_retries_soft_bw_when_conf_below_threshold():
    engine = OCREngine(default_model="PP-OCRv6_rec_small")
    img = np.full((80, 240, 3), (30, 110, 30), dtype=np.uint8)
    img[20:50, 20:180] = (30, 30, 220)
    det = Detection(
        polygon=[[10, 10], [200, 10], [200, 60], [10, 60]],
        bbox=[10, 10, 190, 50],
        score=0.95,
    )

    # Case 1: Low-conf Latin line -> single Soft B&W retry with same default model wins
    seen_crops: list[np.ndarray] = []
    seen_skip_flags: list[bool] = []
    seen_models: list[str | None] = []

    def fake_rec_crop(crop, model_id=None, *, skip_preprocess: bool = False):
        seen_crops.append(crop)
        seen_skip_flags.append(skip_preprocess)
        seen_models.append(model_id)
        return ("mabataki", 0.93, "PP-OCRv6_rec_small")

    with patch.object(
        engine,
        "recognize_crops",
        return_value=[("mobarak", 0.65, "PP-OCRv6_rec_small")],
    ), patch.object(engine, "recognize_crop", side_effect=fake_rec_crop):
        lines = engine.process_detections(img, [det])

    assert len(lines) == 1
    assert len(seen_crops) == 1
    assert seen_skip_flags == [True]
    assert seen_models == ["PP-OCRv6_rec_small"]
    # Soft B&W call received the 3-channel soft B&W crop (upscaled/padded, dark bg)
    assert seen_crops[0].shape[2] == 3
    assert int(seen_crops[0][0, 0, 0]) <= 5
    assert lines[0].text_norm == "mabataki"
    assert lines[0].confidence == 0.93


def test_process_detections_retries_soft_bw_for_non_latin_low_conf():
    engine = OCREngine(default_model="PP-OCRv6_rec_small")
    img = np.full((80, 240, 3), 20, dtype=np.uint8)
    img[20:50, 20:180] = 220
    det = Detection(
        polygon=[[10, 10], [200, 10], [200, 60], [10, 60]],
        bbox=[10, 10, 190, 50],
        score=0.95,
    )

    # Non-Latin line with conf < 0.88 must still retry Soft B&W and keep higher-conf result
    with patch.object(
        engine,
        "recognize_crops",
        return_value=[("千本", 0.71, "PP-OCRv6_rec_small")],
    ), patch.object(
        engine,
        "recognize_crop",
        return_value=("千本桜", 0.91, "PP-OCRv6_rec_small"),
    ) as mock_rec_crop:
        lines = engine.process_detections(img, [det])

    assert mock_rec_crop.call_count == 1
    assert lines[0].text_norm == "千本桜"
    assert lines[0].confidence == 0.91
    assert lines[0].script == "japan"


def test_process_detections_skips_soft_bw_when_conf_already_high_or_bw_worse():
    engine = OCREngine(default_model="PP-OCRv6_rec_small")
    img = np.full((80, 240, 3), 20, dtype=np.uint8)
    img[20:50, 20:180] = 220
    det = Detection(
        polygon=[[10, 10], [200, 10], [200, 60], [10, 60]],
        bbox=[10, 10, 190, 50],
        score=0.95,
    )

    # High confidence (>= 0.88): no Soft B&W retry
    with patch.object(
        engine,
        "recognize_crops",
        return_value=[("千本桜", 0.90, "PP-OCRv6_rec_small")],
    ), patch.object(engine, "recognize_crop") as mock_rec_crop:
        lines = engine.process_detections(img, [det])
    assert mock_rec_crop.call_count == 0
    assert lines[0].text_norm == "千本桜"

    # Low confidence where Soft B&W produces lower confidence: keep original
    with patch.object(
        engine,
        "recognize_crops",
        return_value=[("千本桜", 0.82, "PP-OCRv6_rec_small")],
    ), patch.object(
        engine,
        "recognize_crop",
        return_value=("wrong", 0.60, "PP-OCRv6_rec_small"),
    ) as mock_rec_crop:
        lines = engine.process_detections(img, [det])
    assert mock_rec_crop.call_count == 1
    assert lines[0].text_norm == "千本桜"
    assert lines[0].confidence == 0.82
    assert lines[0].script == "japan"


def test_to_soft_bw_stroke_crop_peels_dark_outline_on_bright_background():
    # 48x160 BGR crop with bright gray background (180,180,180),
    # 3px black outline (10,10,10), and white inner stroke (250,250,250).
    crop = np.full((48, 160, 3), (180, 180, 180), dtype=np.uint8)
    crop[10:38, 20:140] = (10, 10, 10)
    crop[13:35, 23:137] = (250, 250, 250)

    out = to_soft_bw_stroke_crop(crop)
    assert out is not None
    assert out.shape == (56, 168, 3)  # 4px padding on all sides

    pad = 4
    gray = out[:, :, 0]
    # Bright gray background maps to dark values (<= 45)
    assert int(gray[pad + 2, pad + 2]) <= 45
    assert int(gray[pad + 42, pad + 150]) <= 45
    # 3px black outline maps to dark values (<= 45)
    assert int(gray[pad + 11, pad + 25 : pad + 135].max()) <= 45
    assert int(gray[pad + 36, pad + 25 : pad + 135].max()) <= 45
    assert int(gray[pad + 14 : pad + 34, pad + 21].max()) <= 45
    # White inner glyph stroke maps to bright values (>= 200)
    assert int(gray[pad + 15 : pad + 33, pad + 25 : pad + 135].min()) >= 200


def test_has_multicolor_strokes_detects_dual_color_karaoke_line():
    # Dual-color karaoke stroke on black background: cyan left half, white right half
    crop_cyan_white = np.zeros((48, 160, 3), dtype=np.uint8)
    crop_cyan_white[14:34, 20:80] = (255, 180, 0)
    crop_cyan_white[14:34, 80:140] = (255, 255, 255)

    assert has_multicolor_strokes(crop_cyan_white) is True
    out = to_soft_bw_stroke_crop(crop_cyan_white)
    assert out is not None
    pad = 4
    assert int(out[pad + 16 : pad + 32, pad + 22 : pad + 78, 0].min()) >= 200
    assert int(out[pad + 16 : pad + 32, pad + 82 : pad + 138, 0].min()) >= 200

    # Dual-color karaoke stroke: cyan left half, red right half
    crop_cyan_red = np.zeros((48, 160, 3), dtype=np.uint8)
    crop_cyan_red[14:34, 20:80] = (255, 180, 0)
    crop_cyan_red[14:34, 80:140] = (0, 0, 255)
    assert has_multicolor_strokes(crop_cyan_red) is True

    # Monocolor stroke must return False
    crop_mono = np.zeros((48, 160, 3), dtype=np.uint8)
    crop_mono[14:34, 20:140] = (255, 180, 0)
    assert has_multicolor_strokes(crop_mono) is False
    assert has_multicolor_strokes(None) is False


def test_process_detections_triggers_soft_bw_proactively_on_multicolor_strokes():
    engine = OCREngine(default_model="PP-OCRv6_rec_small")
    img = np.zeros((80, 240, 3), dtype=np.uint8)
    # Dual-color karaoke stroke inside the detection bbox [10, 10, 190, 60]
    img[22:48, 20:100] = (255, 180, 0)
    img[22:48, 100:180] = (255, 255, 255)
    det = Detection(
        polygon=[[10, 10], [190, 10], [190, 60], [10, 60]],
        bbox=[10, 10, 190, 60],
        score=0.95,
    )

    # Raw pass has high confidence (>= 0.88) so normal fallback would NOT fire,
    # but it dropped 5 chars ("桜夜ニ紛レ"). Soft B&W triggers proactively and recovers >= 4 extra chars at bw_conf >= 0.78.
    with patch.object(
        engine,
        "recognize_crops",
        return_value=[("千本", 0.92, "PP-OCRv6_rec_small")],
    ), patch.object(
        engine,
        "recognize_crop",
        return_value=("千本桜夜ニ紛レ", 0.81, "PP-OCRv6_rec_small"),
    ) as mock_rec_crop:
        lines = engine.process_detections(img, [det])

    assert mock_rec_crop.call_count == 1
    assert len(lines) == 1
    assert lines[0].text_norm == "千本桜夜ニ紛レ"
    assert lines[0].confidence == 0.81


def test_to_soft_bw_stroke_crop_preserves_dark_text_on_bright_neutral_and_colored_bg():
    pad = 4
    for bg_bgr in ((220, 220, 220), (0, 220, 220)):
        crop = np.full((48, 160, 3), bg_bgr, dtype=np.uint8)
        crop[14:34, 20:140] = (10, 10, 10)

        out = to_soft_bw_stroke_crop(crop)
        assert out is not None
        gray = out[:, :, 0]
        # Background maps to dark values (<= 45)
        assert int(gray[pad + 2, pad + 2]) <= 45
        assert int(gray[pad + 42, pad + 150]) <= 45
        # Plain dark strokes (10, 10, 10) map to bright values (>= 200), not erased
        assert int(gray[pad + 16 : pad + 32, pad + 24 : pad + 136].min()) >= 200


def test_to_soft_bw_stroke_crop_realistic_puttext_and_chromatic_fills():
    import cv2

    pad = 4

    # 1. Realistic < 10% fill area cv2.putText with dilated black outline on gray (180,180,180)
    h, w = 64, 380
    text_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(text_mask, "HELLO WORLD", (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 2, cv2.LINE_AA)
    fill_px = text_mask > 180
    assert 0.01 < (np.count_nonzero(fill_px) / (h * w)) < 0.10
    outline_dilated = cv2.dilate(text_mask, np.ones((5, 5), dtype=np.uint8))
    outline_px = (outline_dilated > 128) & (text_mask < 30)

    crop_gray = np.full((h, w, 3), (180, 180, 180), dtype=np.uint8)
    crop_gray[outline_px] = (10, 10, 10)
    crop_gray[fill_px] = (250, 250, 250)

    out_gray = to_soft_bw_stroke_crop(crop_gray)
    assert out_gray is not None
    inner_gray = out_gray[pad:-pad, pad:-pad, 0]
    assert float(np.median(inner_gray[fill_px])) >= 200.0
    assert float(np.median(inner_gray[outline_px])) <= 45.0

    # 2. Saturated dark-luminance red (0,0,255) and blue (255,0,0) fills on bright white (220,220,220)
    for fill_bgr in ((0, 0, 255), (255, 0, 0)):
        crop_chr = np.full((h, w, 3), (220, 220, 220), dtype=np.uint8)
        crop_chr[outline_px] = (10, 10, 10)
        crop_chr[fill_px] = fill_bgr

        out_chr = to_soft_bw_stroke_crop(crop_chr)
        assert out_chr is not None
        inner_chr = out_chr[pad:-pad, pad:-pad, 0]
        assert float(np.median(inner_chr[fill_px])) >= 180.0
        assert float(np.median(inner_chr[outline_px])) <= 45.0

    # 3. Half-cyan / half-white fill with dark outline on gray (180,180,180)
    crop_half = np.full((h, w, 3), (180, 180, 180), dtype=np.uint8)
    crop_half[outline_px] = (10, 10, 10)
    left_fill = fill_px.copy()
    left_fill[:, w // 2 :] = False
    right_fill = fill_px.copy()
    right_fill[:, : w // 2] = False
    crop_half[left_fill] = (255, 220, 0)
    crop_half[right_fill] = (250, 250, 250)
    out_half = to_soft_bw_stroke_crop(crop_half)
    assert out_half is not None
    inner_half = out_half[pad:-pad, pad:-pad, 0]
    assert float(np.median(inner_half[left_fill])) >= 180.0
    assert float(np.median(inner_half[right_fill])) >= 180.0
    assert float(np.median(inner_half[outline_px])) <= 45.0

    # 4. Plain dark cv2.putText on bright neutral (220,220,220) and bright colored (0,220,220)
    for bg_bgr in ((220, 220, 220), (0, 220, 220)):
        crop_dark = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
        crop_dark[fill_px] = (10, 10, 10)
        out_dark = to_soft_bw_stroke_crop(crop_dark)
        assert out_dark is not None
        inner_dark = out_dark[pad:-pad, pad:-pad, 0]
        assert float(np.median(inner_dark[fill_px])) >= 200.0


def test_process_detections_recovers_extra_chars_requires_multicolor():
    engine = OCREngine(default_model="PP-OCRv6_rec_small")
    det = Detection(
        polygon=[[10, 10], [190, 10], [190, 60], [10, 60]],
        bbox=[10, 10, 190, 60],
        score=0.95,
    )

    # Single-color crop (non-multicolor) at conf=0.84 (< 0.88): must NOT accept lower-conf BW with +4 extra chars
    img_mono = np.zeros((80, 240, 3), dtype=np.uint8)
    img_mono[22:48, 20:180] = (255, 255, 255)
    with patch.object(
        engine,
        "recognize_crops",
        return_value=[("千本", 0.84, "PP-OCRv6_rec_small")],
    ), patch.object(
        engine,
        "recognize_crop",
        return_value=("千本桜夜ニ紛レ", 0.80, "PP-OCRv6_rec_small"),
    ):
        lines_mono = engine.process_detections(img_mono, [det])
    assert lines_mono[0].text_norm == "千本"
    assert lines_mono[0].confidence == 0.84

    # Multicolor crop at conf=0.84: DOES accept BW reading with +4 extra chars at bw_conf=0.80 (>= 0.78)
    img_multi = np.zeros((80, 240, 3), dtype=np.uint8)
    img_multi[22:48, 20:100] = (255, 180, 0)
    img_multi[22:48, 100:180] = (255, 255, 255)
    with patch.object(
        engine,
        "recognize_crops",
        return_value=[("千本", 0.84, "PP-OCRv6_rec_small")],
    ), patch.object(
        engine,
        "recognize_crop",
        return_value=("千本桜夜ニ紛レ", 0.80, "PP-OCRv6_rec_small"),
    ):
        lines_multi = engine.process_detections(img_multi, [det])
    assert lines_multi[0].text_norm == "千本桜夜ニ紛レ"
    assert lines_multi[0].confidence == 0.80


def test_to_soft_bw_stroke_crop_antialiased_dark_and_outlined_on_saturated_colored_bg():
    import cv2

    # 1. Anti-aliased plain dark text (10,10,10) on bright yellow (0,220,220) must preserve dark cores
    crop_dark_aa = np.full((64, 380, 3), (0, 220, 220), dtype=np.uint8)
    cv2.putText(crop_dark_aa, "Castle in the sky", (18, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2, cv2.LINE_AA)
    dark_core = crop_dark_aa.max(axis=2) < 40
    bg_pure = (crop_dark_aa[:, :, 0] < 10) & (crop_dark_aa[:, :, 1] > 200) & (crop_dark_aa[:, :, 2] > 200)
    out_dark = to_soft_bw_stroke_crop(crop_dark_aa)
    assert out_dark is not None
    pad_y = (out_dark.shape[0] - crop_dark_aa.shape[0]) // 2
    pad_x = (out_dark.shape[1] - crop_dark_aa.shape[1]) // 2
    inner_dark = out_dark[pad_y : pad_y + 64, pad_x : pad_x + 380, 0]
    assert float(np.median(inner_dark[dark_core])) >= 200.0
    assert float(np.median(inner_dark[bg_pure])) <= 45.0

    # 2. Anti-aliased white text + thick black outline on bright yellow (0,220,220) must peel BOTH
    #    pure black outline AND its yellow-tinted anti-aliased outer edge while keeping white fill bright
    fill_hi = np.zeros((128, 760), dtype=np.uint8)
    cv2.putText(fill_hi, "Castle in the sky", (36, 88), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 4, cv2.LINE_AA)
    out_hi = cv2.dilate(fill_hi, np.ones((9, 9), dtype=np.uint8))
    hi_img = np.full((128, 760, 3), (0, 220, 220), dtype=np.uint8)
    hi_img[out_hi > 128] = (10, 10, 10)
    hi_img[fill_hi > 128] = (250, 250, 250)
    crop_outlined = cv2.resize(hi_img, (380, 64), interpolation=cv2.INTER_AREA)

    lab_out = cv2.cvtColor(crop_outlined, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma_out = np.hypot(lab_out[:, :, 1] - 128.0, lab_out[:, :, 2] - 128.0)
    white_core = (crop_outlined[:, :, 0] > 230) & (crop_outlined[:, :, 1] > 230) & (crop_outlined[:, :, 2] > 230)
    outline_dark = crop_outlined.max(axis=2) < 45
    outline_aa_rim = (
        (crop_outlined[:, :, 0] < 30)
        & (crop_outlined[:, :, 1] >= 30)
        & (crop_outlined[:, :, 1] <= 190)
        & (chroma_out >= 28.0)
    )
    assert int(outline_aa_rim.sum()) >= 20
    out_outlined = to_soft_bw_stroke_crop(crop_outlined)
    assert out_outlined is not None
    inner_outlined = out_outlined[pad_y : pad_y + 64, pad_x : pad_x + 380, 0]
    assert float(np.median(inner_outlined[white_core])) >= 200.0
    assert float(np.median(inner_outlined[outline_dark])) <= 45.0
    assert float(np.median(inner_outlined[outline_aa_rim])) <= 45.0


def test_process_detections_preserves_text_raw_when_visual_spaces_inserted(monkeypatch):
    engine = OCREngine.__new__(OCREngine)
    engine._default_model = OCREngine.DEFAULT_MODEL
    engine._preprocess_thresholds = OcrPreprocessThresholds()
    engine._models = {}
    engine.recognize_crops = lambda crops, model_id=None: [("hikarinosora", 0.96, OCREngine.DEFAULT_MODEL)]
    monkeypatch.setattr(
        "lyra_ocr.ocr.engine.reconstruct_visual_word_spaces",
        lambda crop, text, thresholds=None: "hikari no sora",
    )
    frame = np.zeros((60, 220, 3), dtype=np.uint8)
    det = Detection(polygon=[[10, 10], [210, 10], [210, 50], [10, 50]], bbox=[10, 10, 210, 50], score=0.95)
    lines = engine.process_detections(frame, [det])
    assert lines[0].text_norm == "hikari no sora"
    assert lines[0].text_raw == "hikarinosora"
