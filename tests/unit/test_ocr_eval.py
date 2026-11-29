import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lyra_ocr.eval.lrc_eval import evaluate_text_selection, normalize_text_for_eval
from lyra_ocr.eval.ocr_eval import (
    OcrSample,
    align_char_edits,
    evaluate_ocr_samples,
    extract_span_confusions,
    load_ocr_manifest,
    normalize_unicode_eval,
    save_ocr_manifest,
)
from lyra_ocr.lyric.models import LyricCue
from scripts.benchmark_ocr_accuracy import (
    build_preprocess_config,
    export_manifest_from_artifacts,
    run_benchmark_matrix,
)


def test_normalize_unicode_eval_preserves_diacritics_and_non_latin():
    # NFD Vietnamese must normalize to NFC and retain all diacritics
    nfd_vi = "Đu\u031bo\u031b\u0300ng ve\u0302\u0300 nha\u0300!"
    assert normalize_unicode_eval(nfd_vi) == "đường về nhà"
    assert normalize_unicode_eval("¡Corazón, siempre!") == "corazón siempre"
    assert normalize_unicode_eval("안녕하세요!") == "안녕하세요"
    assert normalize_unicode_eval("Привет мир") == "привет мир"


def test_extract_span_confusions_captures_ri_to_n_and_rn_to_m():
    spans = extract_span_confusions("hikari", "hikan")
    assert ("ri", "n") in spans
    assert ("rn", "m") in extract_span_confusions("morning", "moming")


def test_align_char_edits_emits_expected_ops():
    ops = align_char_edits("abc", "axc")
    assert ops == [("equal", "a", "a"), ("sub", "b", "x"), ("equal", "c", "c")]
    assert align_char_edits("", "") == []
    assert align_char_edits("ab", "") == [("del", "a", ""), ("del", "b", "")]
    assert align_char_edits("", "ab") == [("ins", "", "a"), ("ins", "", "b")]


def test_evaluate_ocr_samples_separates_splits_and_languages_with_denominators():
    samples = [
        OcrSample("s1", "v1", 1, "ja-Latn", "latin", "stratified_test", "a.png", "hikari no sora"),
        OcrSample("s2", "v1", 2, "vi", "latin", "stratified_test", "b.png", "đường về nhà"),
        OcrSample("s3", "v1", 3, "ja-Latn", "latin", "diagnostic_slice", "c.png", "hikari"),
        OcrSample("s4", "v1", 4, "en", "latin", "diagnostic_slice", "d.png", "ring and night"),
    ]
    preds = {
        "s1": "hikari no sora",
        "s2": "duong ve nha",
        "s3": "hikan",
        "s4": "ring and night",
    }
    report = evaluate_ocr_samples(samples, preds)

    # Diagnostic slice must NOT pollute stratified_test CER
    assert report["by_split"]["stratified_test"]["by_lang"]["ja-Latn"]["cer"] == 0.0
    assert report["by_split"]["stratified_test"]["by_lang"]["vi"]["cer"] > 0.0
    assert report["by_split"]["stratified_test"]["by_lang"]["vi"]["ref_chars"] == len("đường về nhà")
    assert report["by_split"]["diagnostic_slice"]["tracked_spans"]["ri->n"] == 1
    assert report["by_split"]["diagnostic_slice"]["tracked_spans"]["n->ri"] == 0


def test_evaluate_ocr_samples_marks_unspaced_scripts_and_top_confusions():
    samples = [
        OcrSample("j1", "v1", 1, "ja", "japan", "stratified_val", "j1.png", "「君の声」"),
        OcrSample("z1", "v1", 2, "zh", "cjk", "stratified_val", "z1.png", "明天你好。"),
        OcrSample("e1", "v1", 3, "en", "latin", "stratified_val", "e1.png", "clear sky"),
    ]
    preds = {
        "j1": "君の星",
        "z1": "明天你好",
        "e1": "dear sky",
    }
    report = evaluate_ocr_samples(samples, preds)
    assert report["by_lang"]["ja"]["wer_applicable"] is False
    assert report["by_lang"]["zh"]["wer_applicable"] is False
    assert report["by_lang"]["en"]["wer_applicable"] is True
    assert report["overall"]["char_edits"] > 0
    assert report["overall"]["ref_chars"] > 0
    assert report["overall"]["top_span_confusions"]


def test_manifest_jsonl_roundtrip(tmp_path: Path):
    manifest_path = tmp_path / "manifest.jsonl"
    samples = [
        OcrSample(
            sample_id="v1_0001_0",
            video_id="v1",
            frame_id=1,
            lang="vi",
            script="latin",
            split="stratified_val",
            crop_path="crops/v1_0001_0.png",
            gt_text="đường về nhà",
            text_height_px=24,
            tags=("diacritic",),
            polygon=[[0, 0], [10, 0], [10, 24], [0, 24]],
            bbox=[0, 0, 10, 24],
        )
    ]
    save_ocr_manifest(samples, manifest_path)
    loaded = load_ocr_manifest(manifest_path)
    assert loaded == samples


def test_lrc_eval_strips_unicode_punct_and_exposes_denominators_and_confusions():
    assert normalize_text_for_eval("¡Corazón, «siempre»! 「愛」。") == "corazón siempre 愛"
    cues = [
        LyricCue(start_ms=0, end_ms=1000, text="hikan no sora"),
    ]
    res = evaluate_text_selection(cues, ["hikari no sora"])
    assert res["total_char_dist"] == 2
    assert res["total_ref_chars"] == len("hikari no sora")
    assert res["total_word_dist"] == 1
    assert res["total_ref_words"] == 3
    assert any(item["ref"] == "ri" and item["hyp"] == "n" for item in res["top_span_confusions"])


def test_build_preprocess_config_filters_deferred_fields():
    thresholds, extra = build_preprocess_config("target_h48_no_clahe_margin2")
    assert thresholds.upscale_target_height_px == 48.0
    assert extra["crop_margin_px"] == 2


def test_export_manifest_and_run_matrix_end_to_end(tmp_path: Path):
    art_dir = tmp_path / "artifacts" / "vid_vi"
    frames_dir = art_dir / "frames"
    frames_dir.mkdir(parents=True)

    img = np.full((80, 240, 3), 255, dtype=np.uint8)
    cv2.putText(img, "hikari", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    frame_file = frames_dir / "frame_000001.jpg"
    cv2.imwrite(str(frame_file), img)

    (art_dir / "manifest.json").write_text(json.dumps({"video_id": "vid_vi"}), encoding="utf-8")
    (art_dir / "ocr_raw.json").write_text(
        json.dumps(
            {
                "frames": [
                    {
                        "frame_id": 1,
                        "image_path": "frames/frame_000001.jpg",
                        "boxes": [
                            {
                                "polygon": [[10, 15], [200, 15], [200, 55], [10, 55]],
                                "bbox": [10, 15, 200, 55],
                                "text_raw": "hikari no sora",
                                "text_norm": "hikari no sora",
                                "confidence": 0.92,
                                "script": "latin",
                            },
                            {
                                "polygon": [[10, 58], [150, 58], [150, 76], [10, 76]],
                                "bbox": [10, 58, 150, 76],
                                "text_raw": "Watermark",
                                "text_norm": "Watermark",
                                "confidence": 0.99,
                                "script": "latin",
                            },
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (art_dir / "tracks.json").write_text(
        json.dumps(
            {
                "tracks": [
                    {
                        "track_id": 1,
                        "label": "lyric",
                        "decision": "accept",
                        "features": {"lang": "ja-Latn"},
                        "occurrences": [{"frame_id": 1, "bbox": [10, 15, 200, 55]}],
                    },
                    {
                        "track_id": 2,
                        "label": "non_lyric",
                        "decision": "reject",
                        "features": {"lang": "en"},
                        "occurrences": [{"frame_id": 1, "bbox": [10, 58, 150, 76]}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    manifest_path = tmp_path / "bench" / "manifest.jsonl"
    crops_dir = tmp_path / "bench" / "crops"
    exported = export_manifest_from_artifacts(
        artifacts_dir=tmp_path / "artifacts",
        out_manifest=manifest_path,
        crops_dir=crops_dir,
        max_per_lang=10,
    )
    assert len(exported) == 1
    assert exported[0].lang == "ja-Latn"
    assert exported[0].gt_text == "hikari no sora"
    assert (manifest_path.parent / exported[0].crop_path).is_file()

    class _FakeOCREngine:
        def __init__(self, default_model="PP-OCRv6_rec_small", runtime=None, preprocess_thresholds=None):
            self.default_model = default_model

        def recognize_crop(self, crop, model_id=None):
            return ("hikan no sora", 0.85, model_id or self.default_model)

    out_dir = tmp_path / "reports"
    report, json_path, md_path = run_benchmark_matrix(
        manifest_path=manifest_path,
        models=["PP-OCRv6_rec_small"],
        preprocess_presets=["baseline", "target_h48"],
        post_ocr_modes=["none", "repair"],
        reocr_modes=[False, True],
        out_dir=out_dir,
        engine_factory=_FakeOCREngine,
    )
    assert json_path.is_file()
    assert md_path.is_file()
    assert len(report["runs"]) == 8
    first = report["runs"][0]
    assert first["metrics"]["overall"]["tracked_spans"]["ri->n"] == 1
    assert first["latency_ms"]["median_ms_per_crop"] >= 0.0
    assert first["resources"]["peak_rss_mb"] > 0.0
    md_text = md_path.read_text(encoding="utf-8")
    assert "PP-OCRv6_rec_small" in md_text
    assert "ri->n" in md_text

