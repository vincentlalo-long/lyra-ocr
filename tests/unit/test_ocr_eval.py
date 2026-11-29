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


def test_evaluate_ocr_samples_excludes_unspaced_scripts_from_aggregate_wer():
    samples = [
        OcrSample("j1", "v1", 1, "ja", "japan", "stratified_val", "j1.png", "君の声"),
        OcrSample("e1", "v1", 2, "en", "latin", "stratified_val", "e1.png", "clear sky"),
    ]
    preds = {
        "j1": "別の歌",
        "e1": "dear sky",
    }
    report = evaluate_ocr_samples(samples, preds)

    assert report["by_lang"]["ja"]["wer_applicable"] is False
    assert report["by_lang"]["ja"]["word_edits"] == 0
    assert report["by_lang"]["ja"]["ref_words"] == 0
    assert report["by_lang"]["ja"]["wer"] == 0.0
    assert report["by_script"]["japan"]["wer_applicable"] is False
    assert report["by_script"]["japan"]["word_edits"] == 0
    assert report["by_script"]["japan"]["ref_words"] == 0

    # Aggregate WER must reflect spaced-script samples only ("clear sky" vs "dear sky" -> 1/2 = 0.5)
    assert report["overall"]["wer_applicable"] is True
    assert report["overall"]["word_edits"] == 1
    assert report["overall"]["ref_words"] == 2
    assert report["overall"]["wer"] == 0.5
    assert report["by_split"]["stratified_val"]["word_edits"] == 1
    assert report["by_split"]["stratified_val"]["ref_words"] == 2
    assert report["by_split"]["stratified_val"]["wer"] == 0.5

    # Aggregate CER must still include both ja (2 char edits / 3 ref chars) and en (2 char edits / 9 ref chars)
    assert report["overall"]["char_edits"] == 4
    assert report["overall"]["ref_chars"] == 12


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
    assert exported[0].frame_path is not None
    assert Path(exported[0].frame_path).is_file()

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


def test_run_matrix_recrops_from_frame_with_margin_and_warns_when_missing(tmp_path: Path):
    frame_dir = tmp_path / "artifacts" / "vid1" / "frames"
    frame_dir.mkdir(parents=True)
    # Build a frame with black border outside the tight bbox and white interior,
    # or distinct pixel values in the 4px margin ring around [20, 20, 100, 40].
    frame = np.zeros((80, 140, 3), dtype=np.uint8)
    frame[16:44, 16:104] = 128  # 4px margin ring = 128
    frame[20:40, 20:100] = 255  # tight bbox interior = 255
    frame_path = frame_dir / "frame_000001.jpg"
    cv2.imwrite(str(frame_path), frame)

    tight_crop = frame[20:40, 20:100]
    crop_path = tmp_path / "bench" / "crops" / "s1.png"
    crop_path.parent.mkdir(parents=True)
    cv2.imwrite(str(crop_path), tight_crop)

    manifest_path = tmp_path / "bench" / "manifest.jsonl"
    samples = [
        OcrSample(
            sample_id="s1",
            video_id="vid1",
            frame_id=1,
            lang="en",
            script="latin",
            split="stratified_val",
            crop_path="crops/s1.png",
            gt_text="hello",
            text_height_px=20,
            polygon=[[20, 20], [100, 20], [100, 40], [20, 40]],
            bbox=[20, 20, 100, 40],
            frame_path=str(frame_path),
        ),
        OcrSample(
            sample_id="s2",
            video_id="vid1",
            frame_id=2,
            lang="en",
            script="latin",
            split="stratified_val",
            crop_path="crops/s1.png",
            gt_text="hello",
            text_height_px=20,
            polygon=[[20, 20], [100, 20], [100, 40], [20, 40]],
            bbox=[20, 20, 100, 40],
            frame_path=None,  # Missing frame_path -> should be counted as skipped & warn
        ),
    ]
    save_ocr_manifest(samples, manifest_path)
    loaded = load_ocr_manifest(manifest_path)
    assert loaded[0].frame_path == str(frame_path)
    assert loaded[1].frame_path is None

    seen_shapes: dict[str, tuple[int, ...]] = {}

    class _ShapeCapturingEngine:
        def __init__(self, default_model="PP-OCRv6_rec_small", runtime=None, preprocess_thresholds=None):
            self.default_model = default_model

        def recognize_crop(self, crop, model_id=None):
            key = f"{crop.shape[0]}x{crop.shape[1]}"
            seen_shapes[key] = seen_shapes.get(key, ()) + (crop.shape[0],)
            return ("hello", 0.99, model_id or self.default_model)

    report, _, _ = run_benchmark_matrix(
        manifest_path=manifest_path,
        models=["PP-OCRv6_rec_small"],
        preprocess_presets=["baseline", "margin4"],
        out_dir=tmp_path / "reports",
        engine_factory=_ShapeCapturingEngine,
    )
    baseline_run, margin4_run = report["runs"]
    assert baseline_run["margin_samples_recropped"] == 0
    assert margin4_run["margin_samples_recropped"] == 1
    assert margin4_run["margin_samples_skipped"] == 1
    assert margin4_run["warnings"]
    # s1 recropped with margin=4 expands 80x20 -> 88x28
    assert "28x88" in seen_shapes


def test_run_matrix_detects_ocr_engine_fallback_in_actual_models_used(tmp_path: Path):
    crop = np.full((24, 80, 3), 255, dtype=np.uint8)
    crop_path = tmp_path / "crops" / "s1.png"
    crop_path.parent.mkdir(parents=True)
    cv2.imwrite(str(crop_path), crop)

    manifest_path = tmp_path / "manifest.jsonl"
    save_ocr_manifest(
        [
            OcrSample(
                sample_id="s1",
                video_id="v1",
                frame_id=1,
                lang="vi",
                script="latin",
                split="stratified_val",
                crop_path="crops/s1.png",
                gt_text="nhà",
            )
        ],
        manifest_path,
    )

    shared_default_instance = object()

    class _FallbackLikeEngine:
        DEFAULT_MODEL = "PP-OCRv6_rec_small"

        def __init__(self, default_model=DEFAULT_MODEL, runtime=None, preprocess_thresholds=None):
            self._default_model = default_model
            self._models = {
                self.DEFAULT_MODEL: shared_default_instance,
                # Simulate aliased fallback for failed optional model
                "latin_PP-OCRv5_rec_mobile": shared_default_instance,
            }

        def recognize_crop(self, crop, model_id=None):
            chosen = model_id or self._default_model
            # Mirrors OCREngine.recognize_crop returning chosen_model even on fallback
            return ("nha", 0.90, chosen)

    report, _, _ = run_benchmark_matrix(
        manifest_path=manifest_path,
        models=["multi_PP-OCRv6_rec_medium", "latin_PP-OCRv5_rec_mobile"],
        preprocess_presets=["baseline"],
        out_dir=tmp_path / "reports",
        engine_factory=_FallbackLikeEngine,
    )
    unregistered_run, aliased_run = report["runs"]
    assert unregistered_run["fallback_to_default"] is True
    assert unregistered_run["actual_models_used"] == {"PP-OCRv6_rec_small": 1}
    assert aliased_run["fallback_to_default"] is True
    assert aliased_run["actual_models_used"] == {"PP-OCRv6_rec_small": 1}


def test_observed_real_ri_n_and_negative_controls_regression():
    """Pin observed real ri->n / rn->m failures and valid ri/n negative controls from benchmark."""
    from lyra_ocr.lang import detect_line_lang
    from lyra_ocr.lyric.text_repair import repair_text

    diag_samples = [
        OcrSample("Mqps4anhz0Q_tr041_f00040", "Mqps4anhz0Q", 40, "ja-Latn", "latin", "diagnostic_slice", "a.png", "hinomaru jirushi no nirinsha korogashi"),
        OcrSample("Mqps4anhz0Q_tr053_f00044", "Mqps4anhz0Q", 44, "ja-Latn", "latin", "diagnostic_slice", "b.png", "kanjousen o hashirinukete"),
        OcrSample("Mqps4anhz0Q_tr090_f00062", "Mqps4anhz0Q", 62, "ja-Latn", "latin", "diagnostic_slice", "c.png", "koko wa utage hagane no ori"),
        OcrSample("Mqps4anhz0Q_tr139_f00097", "Mqps4anhz0Q", 97, "ja-Latn", "latin", "diagnostic_slice", "d.png", "ittari kitari no oiran douchuu"),
        OcrSample("Mqps4anhz0Q_tr100_f00070", "Mqps4anhz0Q", 70, "en", "latin", "diagnostic_slice", "e.png", "Darkness of Eternal World, Buddhist Cosmology"),
    ]
    diag_preds = {
        "Mqps4anhz0Q_tr041_f00040": "hinomaru jirushi no ninnsha korogashi",
        "Mqps4anhz0Q_tr053_f00044": "kanjousen o hashinnukete",
        "Mqps4anhz0Q_tr090_f00062": "koko wa utage hagane no on",
        "Mqps4anhz0Q_tr139_f00097": "ittari kitan no oiran douchuu",
        "Mqps4anhz0Q_tr100_f00070": "Darkness of Etemal World, Buddhist Cosmology",
    }
    diag_report = evaluate_ocr_samples(diag_samples, diag_preds)
    assert diag_report["by_split"]["diagnostic_slice"]["tracked_spans"]["ri->n"] == 4
    assert diag_report["by_split"]["diagnostic_slice"]["tracked_spans"]["rn->m"] == 1
    assert diag_report["by_split"]["diagnostic_slice"]["tracked_spans"]["n->ri"] == 0

    # Negative controls: valid 'ri' and 'n' across ja-Latn, en, es, und-Latn (Tagalog), and vi
    neg_controls = [
        ("oP6LapS0NCc_tr009_f00080", "ja-Latn", "Itsuka bokura ga mirai furikaeru toki ni wa"),
        ("_jyZZD3Yq4I_t030_b4", "ja-Latn", "kono chikara ga hikari chirasu sono sakini harukana omoi wo"),
        ("LUv-W1WEBbQ_t144_b0", "es", "¿POR QUÉ UNO SE RETUERCE ENTRE RINCONES"),
        ("56HAIJ-HJQA_t025_b1", "und-Latn", "WALA RING MAHAWAKAN SA MUNDO, HMM"),
        ("56HAIJ-HJQA_t147_b0", "und-Latn", "NGUNIT KAYA 'PAG IKAW LANG KASAMA (HA)"),
        ("AiHD_d8rTQ0_t108_b0", "und-Latn", "KUNG PWEDE LANG NAMANG MAIBALIK"),
        ("zG9gd-k2Kbg_t041_b1", "en", "AIN'T NO REASON TO RUSH IN"),
        ("OMj2UFXa3G0_t080_b1", "vi", "Nếu mai này chúng ta ngoảnh mặt với tương lai"),
    ]
    for _sid, lang, text in neg_controls:
        repaired = repair_text(text, lang=lang)
        assert repaired == text
        if lang == "und-Latn":
            assert detect_line_lang(text) in ("und-Latn", "ja-Latn")
        assert extract_span_confusions(normalize_unicode_eval(text), normalize_unicode_eval(repaired)) == []



