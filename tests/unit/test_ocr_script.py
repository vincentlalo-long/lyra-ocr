"""Unit tests for script classification in ocr.py."""

from lyra_ocr.ocr import detect_script


def test_detect_script_latin():
    assert detect_script("Castle in the sky") == "latin"
    assert detect_script("Đường thì tối chơi vơi") == "latin"
    assert detect_script("12345!@#") == "latin"


def test_detect_script_japan():
    # Hiragana
    assert detect_script("あいうえお") == "japan"
    # Katakana
    assert detect_script("アイウエオ") == "japan"
    # Kanji only
    assert detect_script("雨降夜") == "japan"
    # Kanji + Kana
    assert detect_script("雨が降っている夜に") == "japan"


def test_detect_script_mixed():
    assert detect_script("J-POP 音楽") == "mixed"
    assert detect_script("Track 1: 桜") == "mixed"


def test_detect_script_empty():
    assert detect_script("") == "empty"
    assert detect_script("    ") == "empty"


def test_detect_script_non_latin_scripts_not_classified_as_latin():
    assert detect_script("안녕하세요 반갑습니다") == "hangul"
    assert detect_script("สวัสดีครับ") == "thai"
    assert detect_script("Привет мир") == "cyrillic"
    assert detect_script("مرحبا بالعالم") == "arabic"
    assert detect_script("नमस्ते दुनिया") == "devanagari"
    assert detect_script("Καλημέρα κόσμε") == "greek"


def test_supported_model_registry_contains_native_rapidocr_models():
    from rapidocr import LangRec, ModelType, OCRVersion

    from lyra_ocr.lang import LANGUAGE_PROFILES
    from lyra_ocr.ocr.engine import SUPPORTED_REC_MODELS

    for mid in (
        "PP-OCRv6_rec_small",
        "multi_PP-OCRv6_rec_medium",
        "ch_PP-OCRv5_rec_server",
        "en_PP-OCRv5_rec_mobile",
        "latin_PP-OCRv5_rec_mobile",
        "korean_PP-OCRv5_rec_mobile",
        "th_PP-OCRv5_rec_mobile",
        "cyrillic_PP-OCRv5_rec_mobile",
        "arabic_PP-OCRv5_rec_mobile",
    ):
        assert mid in SUPPORTED_REC_MODELS

    for ver_attr, lang_attr, mtype_attr in SUPPORTED_REC_MODELS.values():
        assert hasattr(OCRVersion, ver_attr)
        assert hasattr(LangRec, lang_attr)
        assert hasattr(ModelType, mtype_attr)

    assert LANGUAGE_PROFILES["ko"].fallback_ocr_model_id == "korean_PP-OCRv5_rec_mobile"
