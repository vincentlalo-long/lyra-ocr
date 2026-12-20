"""Unit tests for batched recognition (fake RapidOCR, no models loaded)."""

from unittest.mock import patch

import numpy as np
import pytest

from lyra_ocr.config import OcrPreprocessThresholds
from lyra_ocr.ocr import runtime as runtime_mod
from lyra_ocr.ocr.detect import Detection, crop_quad
from lyra_ocr.ocr.engine import OCREngine, preprocess_crop_for_recognition


class FakeOut:
    def __init__(self, txts, scores):
        self.txts = txts
        self.scores = scores


class EmptyOut:
    txts = ()
    scores = ()


class FakeRapidOCR:
    """Records batch calls; encodes each crop's mean pixel value as its text."""

    instances: list["FakeRapidOCR"] = []

    def __init__(self, params=None, **kwargs):
        self.params = params or {}
        self.rec_calls: list[int] = []
        FakeRapidOCR.instances.append(self)

    def __call__(self, img):
        return FakeOut(("single",), (0.5,))

    def recognize_txt(self, imgs):
        self.rec_calls.append(len(imgs))
        txts = tuple(f"t{int(round(float(np.asarray(c).mean())))}" for c in imgs)
        return FakeOut(txts, tuple(0.9 for _ in imgs))


@pytest.fixture(autouse=True)
def _cpu_runtime(monkeypatch):
    monkeypatch.setattr(runtime_mod, "available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.delenv("LYRA_OCR_DEVICE", raising=False)
    FakeRapidOCR.instances.clear()


def _make_engine(**kwargs) -> OCREngine:
    with patch("rapidocr.RapidOCR", FakeRapidOCR):
        return OCREngine(**kwargs)


def test_recognize_crops_preserves_order_in_one_call():
    engine = _make_engine()
    crops = [
        np.full((8, 8, 3), 10, np.uint8),
        np.full((8, 8, 3), 20, np.uint8),
        np.full((8, 8, 3), 30, np.uint8),
    ]

    results = engine.recognize_crops(crops)

    assert [text for text, _score, _model in results] == ["t10", "t20", "t30"]
    assert FakeRapidOCR.instances[0].rec_calls == [3]
    assert all(model == OCREngine.DEFAULT_MODEL for _t, _s, model in results)
    assert results[0][1] == 0.9


def test_recognize_crops_empty_list():
    engine = _make_engine()
    assert engine.recognize_crops([]) == []


def test_recognize_crops_skips_empty_crops():
    engine = _make_engine()
    crops = [
        np.full((8, 8, 3), 10, np.uint8),
        np.zeros((0, 0, 3), np.uint8),
    ]

    results = engine.recognize_crops(crops)

    assert results[0][0] == "t10"
    assert results[1] == ("", 0.0, OCREngine.DEFAULT_MODEL)
    assert FakeRapidOCR.instances[0].rec_calls == [1]


def test_recognize_crops_handles_missing_txts():
    engine = _make_engine()
    FakeRapidOCR.instances[0].recognize_txt = lambda imgs: EmptyOut()

    results = engine.recognize_crops([np.full((8, 8, 3), 10, np.uint8)])

    assert results == [("", 0.0, OCREngine.DEFAULT_MODEL)]


def test_process_detections_batches_all_crops_in_detection_order():
    engine = _make_engine()
    image = np.zeros((40, 200, 3), np.uint8)
    image[:, :100] = 30
    image[:, 100:] = 60
    detections = [
        Detection(polygon=[[0, 0], [100, 0], [100, 40], [0, 40]], bbox=[0, 0, 100, 40], score=0.9),
        Detection(
            polygon=[[100, 0], [200, 0], [200, 40], [100, 40]],
            bbox=[100, 0, 200, 40],
            score=0.9,
        ),
    ]
    expected = [
        f"t{int(round(float(preprocess_crop_for_recognition(crop_quad(image, det.polygon)).mean())))}"
        for det in detections
    ]

    lines = engine.process_detections(image, detections)

    assert [line.text_raw for line in lines] == expected
    assert FakeRapidOCR.instances[0].rec_calls == [2]
    assert [line.bbox for line in lines] == [det.bbox for det in detections]


def test_rec_batch_size_and_runtime_reach_rapidocr_params():
    runtime = runtime_mod.resolve_runtime("cpu", 16)
    engine = _make_engine(runtime=runtime)

    assert FakeRapidOCR.instances[0].params["Rec.rec_batch_num"] == 16
    assert FakeRapidOCR.instances[0].params["EngineConfig.onnxruntime.use_cuda"] is False
    assert engine.runtime_info()["rec_batch_size"] == 16


def test_process_detections_hangul_does_not_call_latin_fallback_or_visual_spacing(monkeypatch):
    requested_models = []
    spacing_called = False

    def spy_spacing(crop, text, thresholds=None):
        nonlocal spacing_called
        spacing_called = True
        return text

    monkeypatch.setattr("lyra_ocr.ocr.engine.reconstruct_visual_word_spaces", spy_spacing)
    engine = OCREngine.__new__(OCREngine)
    engine._default_model = OCREngine.DEFAULT_MODEL
    engine._preprocess_thresholds = OcrPreprocessThresholds()
    engine._models = {}
    engine.recognize_crops = lambda crops, model_id=None: [("안녕하세요", 0.72, OCREngine.DEFAULT_MODEL)]

    def fake_rec_crop(crop, model_id=None, *, skip_preprocess=False):
        requested_models.append(model_id)
        return ("안녕하세요", 0.94, model_id or OCREngine.DEFAULT_MODEL)

    engine.recognize_crop = fake_rec_crop
    frame = np.zeros((60, 200, 3), dtype=np.uint8)
    det = Detection(polygon=[[10, 10], [190, 10], [190, 50], [10, 50]], bbox=[10, 10, 190, 50], score=0.95)
    lines = engine.process_detections(frame, [det])
    assert lines[0].script == "hangul"
    assert requested_models == [OCREngine.DEFAULT_MODEL]
    assert "latin_PP-OCRv5_rec_mobile" not in requested_models
    assert spacing_called is False


@pytest.mark.parametrize(
    ("text", "expected_script"),
    [
        ("สวัสดีครับ", "thai"),
        ("Привет мир", "cyrillic"),
        ("مرحبا بالعالم", "arabic"),
    ],
)
def test_process_detections_non_latin_keeps_single_model_and_skips_visual_spacing(
    monkeypatch, text, expected_script
):
    requested_models = []
    monkeypatch.setattr(
        "lyra_ocr.ocr.engine.reconstruct_visual_word_spaces",
        lambda crop, txt, thresholds=None: (_ for _ in ()).throw(
            AssertionError("visual spacing must not run for non-Latin")
        ),
    )

    engine = OCREngine.__new__(OCREngine)
    engine._default_model = OCREngine.DEFAULT_MODEL
    engine._preprocess_thresholds = OcrPreprocessThresholds()
    engine._models = {}
    engine.recognize_crops = lambda crops, model_id=None: [(text, 0.70, OCREngine.DEFAULT_MODEL)]

    def fake_rec_crop(crop, model_id=None, *, skip_preprocess=False):
        requested_models.append(model_id)
        return (text, 0.93, model_id or OCREngine.DEFAULT_MODEL)

    engine.recognize_crop = fake_rec_crop
    frame = np.zeros((60, 200, 3), dtype=np.uint8)
    det = Detection(polygon=[[10, 10], [190, 10], [190, 50], [10, 50]], bbox=[10, 10, 190, 50], score=0.95)
    lines = engine.process_detections(frame, [det])
    assert lines[0].script == expected_script
    assert lines[0].model_id == OCREngine.DEFAULT_MODEL
    # Only the single unified model is used (Soft B&W retry), no secondary fallback models
    assert requested_models == [OCREngine.DEFAULT_MODEL]


def test_numpy_array_scores_and_txts_handled_without_value_error():
    from lyra_ocr.ocr.detect import TextDetector

    class _ArrayRecOut:
        txts = np.array(["hello", "world"])
        scores = np.array([0.91, 0.88])

    engine = _make_engine()
    stub = engine._models[OCREngine.DEFAULT_MODEL]
    stub.recognize_txt = lambda crops: _ArrayRecOut()
    engine._models[OCREngine.DEFAULT_MODEL] = lambda crop: _ArrayRecOut()

    crop = np.full((24, 80, 3), 200, dtype=np.uint8)
    txt, score, _ = engine.recognize_crop(crop)
    assert txt == "hello"
    assert score == 0.91

    # Also verify TextDetector.detect with numpy array scores
    det = TextDetector.__new__(TextDetector)
    class _ArrayDetOut:
        boxes = np.array([[[10, 10], [100, 10], [100, 40], [10, 40]], [[10, 50], [100, 50], [100, 80], [10, 80]]])
        scores = np.array([0.95, 0.87])
    det._engine = lambda img: _ArrayDetOut()
    dets = det.detect(np.zeros((100, 120, 3), dtype=np.uint8))
    assert len(dets) == 2
    assert [d.score for d in dets] == [0.95, 0.87]


def test_cuda_init_failure_falls_back_to_cpu(monkeypatch):
    from unittest.mock import MagicMock
    from lyra_ocr.ocr.detect import TextDetector
    from lyra_ocr.ocr.runtime import RuntimeConfig

    cuda_rt = RuntimeConfig(request="cuda", device="cuda", use_cuda=True, providers=("CUDAExecutionProvider", "CPUExecutionProvider"))
    calls = []

    def fake_rapidocr(params=None, **kwargs):
        calls.append(bool((params or {}).get("EngineConfig.onnxruntime.use_cuda")))
        if (params or {}).get("EngineConfig.onnxruntime.use_cuda"):
            raise RuntimeError("cuDNN init failed")
        return MagicMock()

    monkeypatch.setattr("rapidocr.RapidOCR", fake_rapidocr)
    det = TextDetector(runtime=cuda_rt)
    assert det._runtime.use_cuda is False
    assert det._runtime.device == "cpu"
    assert calls == [True, False]

    calls.clear()
    eng = OCREngine(runtime=cuda_rt)
    assert eng._runtime.use_cuda is False
    assert eng._runtime.device == "cpu"
    assert calls == [True, False]


def test_recognize_crop_and_crops_report_default_model_on_fallback():
    engine = _make_engine()
    crop = np.full((8, 8, 3), 10, np.uint8)

    # Unregistered model falls back to DEFAULT_MODEL
    _txt, _score, actual_unreg = engine.recognize_crop(crop, model_id="nonexistent_model")
    assert actual_unreg == OCREngine.DEFAULT_MODEL
    batch_unreg = engine.recognize_crops([crop], model_id="nonexistent_model")
    assert batch_unreg[0][2] == OCREngine.DEFAULT_MODEL

    # Registered model whose RapidOCR init fails also falls back and reports DEFAULT_MODEL
    with patch("rapidocr.RapidOCR", side_effect=RuntimeError("offline")):
        _txt2, _score2, actual_failed = engine.recognize_crop(crop, model_id="korean_PP-OCRv5_rec_mobile")
        assert actual_failed == OCREngine.DEFAULT_MODEL
        batch_failed = engine.recognize_crops([crop], model_id="korean_PP-OCRv5_rec_mobile")
        assert batch_failed[0][2] == OCREngine.DEFAULT_MODEL

