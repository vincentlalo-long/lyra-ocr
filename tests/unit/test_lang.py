import pytest

from lyra_ocr.lang import (
    LANGUAGE_PROFILES,
    LanguageProfile,
    detect_line_lang,
    get_language_profile,
    register_language_profile,
    romaji_score,
    vote_layer_lang,
)


def test_detect_line_lang_japanese_kana():
    assert detect_line_lang("嘆ク唄モ 聞コエナイヨ") == "ja"
    assert detect_line_lang("その光線銃で打ち抜いて") == "ja"
    assert detect_line_lang("千本桜 夜ニ紛レ") == "ja"
    assert detect_line_lang("安楽净土厄払い") == "ja"


def test_detect_line_lang_korean_hangul():
    assert detect_line_lang("안녕하세요 반갑습니다") == "ko"
    assert detect_line_lang("보고 싶다 이렇게 말하니까") == "ko"


def test_detect_line_lang_vietnamese():
    assert detect_line_lang("Xin chào các bạn đã đến với chúng tôi") == "vi"
    assert detect_line_lang("Đường về nhà là vào tim ta") == "vi"


def test_detect_line_lang_pure_cjk():
    assert detect_line_lang("天地玄黄 宇宙洪荒") == "zh"
    assert detect_line_lang("百戦錬磨") == "zh"


def test_romaji_score_and_detection():
    # Romaji lyrics
    r1 = "nageku uta mo kikoe nai yo"
    r2 = "seiran no sora haruka kanata"
    r3 = "daitan futeki ni haikara kakumei"
    assert romaji_score(r1) >= 0.6
    assert romaji_score(r2) >= 0.6
    assert romaji_score(r3) >= 0.6
    assert detect_line_lang(r1) == "ja-Latn"
    assert detect_line_lang(r2) == "ja-Latn"
    assert detect_line_lang(r3) == "ja-Latn"

    # English lyrics and short ambiguous words
    e1 = "A wailing song cannot even be heard"
    e2 = "Won't you take me home"
    e3 = "Give me wings to fly"
    e4 = "Castle in the sky"
    e5 = "go to me so"
    assert romaji_score(e1) < 0.4
    assert romaji_score(e2) < 0.4
    assert romaji_score(e3) < 0.4
    assert romaji_score(e4) < 0.4
    assert romaji_score(e5) < 0.5
    assert detect_line_lang(e1) == "en"
    assert detect_line_lang(e2) == "en"
    assert detect_line_lang(e3) == "en"
    assert detect_line_lang(e4) == "en"
    assert detect_line_lang(e5) == "en"


def test_detect_line_lang_empty_and_noise():
    assert detect_line_lang("") == "und"
    assert detect_line_lang("   ") == "und"
    assert detect_line_lang("12345 !@#$%") == "und"


def test_vote_layer_lang():
    assert vote_layer_lang([]) == "und"
    assert vote_layer_lang(["ja-Latn", "ja-Latn", "en"]) == "ja-Latn"
    assert vote_layer_lang(["en", "en", "ja"]) == "en"
    # Promotion: pure CJK (zh) promoted to ja when layer contains Japanese kana lines
    assert vote_layer_lang(["zh", "zh", "ja"]) == "ja"
    # Pure Chinese layer remains zh
    assert vote_layer_lang(["zh", "zh", "zh"]) == "zh"


def test_detect_line_lang_spanish():
    assert detect_line_lang("Ese latido que va más allá del tiempo") == "es"
    assert detect_line_lang("por siempre con mi corazón y vida") == "es"
    assert detect_line_lang("todo el mundo bajo la luz") == "es"
    # Regular English with one stopword must not be mistaken for Spanish
    assert detect_line_lang("this is the day we wait for") == "en"


def test_detect_line_lang_english_silent_e_not_romaji():
    assert detect_line_lang("one more time") == "en"
    assert detect_line_lang("take me home") == "en"
    assert detect_line_lang("open your eyes") == "en"
    assert detect_line_lang("before I go alone") == "en"


def test_detect_line_lang_romaji_positive_indicators():
    assert detect_line_lang("kimi no kokoro wa") == "ja-Latn"
    assert detect_line_lang("sono kodou wa toki wo koete") == "ja-Latn"


def test_dare_romaji_and_english():
    # Japanese Romaji phrases containing "dare" (誰)
    assert detect_line_lang("dare ga tame ni") == "ja-Latn"
    assert detect_line_lang("dare mo") == "ja-Latn"
    assert romaji_score("dare da") >= 0.5
    # English phrase containing "dare"
    assert detect_line_lang("I dare you") == "en"


def test_romaji_score_tolerates_ocr_confusables():
    # Common Latin OCR confusables: ll->tt, vowel-l-vowel->t, trailing l->i, ck/c->o
    assert detect_line_lang("ille kcko ni nal kaze wo kanjite") == "ja-Latn"
    assert detect_line_lang("walashi no kolae wo kikoe nal yo") == "ja-Latn"
    assert detect_line_lang("fulari de tckiakasu ycake no sora") == "ja-Latn"
    assert detect_line_lang("ital hodo dckedo kokoro wa hitotsu") == "ja-Latn"
    assert romaji_score("walashi no kokoro") >= 0.6


def test_romaji_score_tolerates_single_english_loanword():
    # Mixed English loanword + strong Romaji morphology must not collapse to 0.0
    line = "Believe in starlight unmei sae uchinuite"
    assert romaji_score(line) >= 0.6
    assert detect_line_lang(line) == "ja-Latn"

    # Predominantly English lines with one non-romaji word or contractions must still stay English
    assert detect_line_lang("Running through the darkness tonight") == "en"
    assert romaji_score("Running through the darkness tonight") < 0.5
    assert detect_line_lang("You've been runnin' round") == "en"
    assert romaji_score("You've been runnin' round") < 0.5


def test_detect_line_lang_unaccented_spanish_and_romaji_disambiguation():
    # Unaccented Spanish (including common OCR typo "aumque")
    assert detect_line_lang("Aumque llore ya nada volvera a ser como antes") == "es"
    assert detect_line_lang("el futuro contigo siempre sera mejor") == "es"
    assert detect_line_lang("solo quiero olvidar este dolor") == "es"

    # Romaji lines containing particles that overlap _SPANISH_AMBIGUOUS_SHORT
    # (mi, te, se, ya, no, ni, de, o, a) must NOT be misclassified as Spanish
    assert detect_line_lang("mi te ya no ni de a kimi no sora") == "ja-Latn"
    assert detect_line_lang("kimi ni todoke yo kono omoi no mama de") == "ja-Latn"
    assert detect_line_lang("se no ni de koete yuku mirai e") == "ja-Latn"

    # Additional unaccented Spanish lines
    assert detect_line_lang("Aunque llore ya nada volvera a ser como antes") == "es"
    assert detect_line_lang("para siempre contigo") == "es"
    assert detect_line_lang("tu amor sera mi luz") == "es"


def test_detect_line_lang_english_vl_and_en_es_homographs():
    from lyra_ocr.lang import _normalize_romaji_ocr_token

    # English -Vl words must NOT rewrite trailing l->i
    for word in ("feel", "real", "soul", "heal", "deal", "goal", "fail", "sail"):
        assert _normalize_romaji_ocr_token(word) == word
    assert _normalize_romaji_ocr_token("nal") == "nai"
    assert _normalize_romaji_ocr_token("ital") == "itai"
    assert _normalize_romaji_ocr_token("ille") == "itte"
    assert _normalize_romaji_ocr_token("kcko") == "koko"

    # English -Vl lines must stay English with romaji_score == 0.0
    for en_vl in (
        "I feel my soul",
        "feel my soul",
        "you feel so real",
        "heal my soul",
        "real deal",
    ):
        assert romaji_score(en_vl) == 0.0
        assert detect_line_lang(en_vl) == "en"

    # Common English words hello/hero/zero and EN/ES homographs must stay English
    for en_line in (
        "a solo for me",
        "son of a gun",
        "hello my hero",
        "zero to hero",
        "the era of light",
        "my fatal angel",
    ):
        assert detect_line_lang(en_line) == "en"


def test_language_profile_registry_and_unaccented_vietnamese_detection():
    for code in ("en", "ja", "ja-Latn", "es", "vi", "zh", "ko", "und"):
        assert code in LANGUAGE_PROFILES

    vi_profile = get_language_profile("vi")
    assert vi_profile.code == "vi"
    assert vi_profile.bypass_en_oov_gate is True
    assert get_language_profile("en").bypass_en_oov_gate is False
    assert get_language_profile("en").allow_symspell_repair is True
    assert get_language_profile("ja").is_cjk_unspaced is True

    custom = LanguageProfile(
        code="fr",
        name="French",
        ocr_model_id="latin_PP-OCRv5_rec_mobile",
        whisper_lang="fr",
        bypass_en_oov_gate=True,
    )
    try:
        register_language_profile(custom)
        assert get_language_profile("fr") == custom
    finally:
        LANGUAGE_PROFILES.pop("fr", None)

    assert detect_line_lang("Nhung ngay thang khong co anh trong tim") == "vi"


def test_language_profile_registry_controls_pipeline_consumers():
    from lyra_ocr.audio.asr import _normalize_whisper_lang
    from lyra_ocr.audio.forced_align import _tokenize_words
    from lyra_ocr.lyric.select import select_cues
    from lyra_ocr.lyric.text_repair import repair_text

    gibberish_track = {
        "track_id": 1,
        "start_ms": 1000,
        "end_ms": 4000,
        "label": "lyric",
        "decision": "accept",
        "confidence": 0.92,
        "features": {
            "dominant_text": "xqzv plmkr bndfgh",
            "lang": "x-test",
            "layer_id": 1,
        },
        "segments": [
            {
                "segment_id": 0,
                "start_ms": 1000,
                "end_ms": 4000,
                "text": "xqzv plmkr bndfgh",
                "confidence": 0.92,
            }
        ],
    }

    try:
        # 1. Register profile with whisper_lang="tl", bypass_en_oov_gate=False, allow_symspell_repair=False
        register_language_profile(
            LanguageProfile(
                code="x-test",
                name="TestLang",
                whisper_lang="tl",
                bypass_en_oov_gate=False,
                allow_symspell_repair=False,
                is_cjk_unspaced=False,
            )
        )
        assert _normalize_whisper_lang("x-test") == "tl"
        cues_gated, skipped = select_cues([gibberish_track], human_labels={})
        assert len(cues_gated) == 0
        assert skipped[0]["reason"] == "low_text_quality"
        assert repair_text("Iwalk in like thunder", lang="x-test") == "Iwalk in like thunder"
        assert _tokenize_words("あいう えお", lang="x-test") == ["あいう", "えお"]

        # 2. Override profile via register_language_profile and verify consumers obey
        register_language_profile(
            LanguageProfile(
                code="x-test",
                name="TestLangOverride",
                whisper_lang="id",
                bypass_en_oov_gate=True,
                allow_symspell_repair=True,
                is_cjk_unspaced=True,
            )
        )
        assert _normalize_whisper_lang("x-test") == "id"
        cues_bypassed, _ = select_cues([gibberish_track], human_labels={})
        assert len(cues_bypassed) == 1
        assert repair_text("Iwalk in like thunder", lang="x-test") == "I walk in like thunder"
        assert _tokenize_words("あいう えお", lang="x-test") == ["あ", "い", "う", "え", "お"]
    finally:
        LANGUAGE_PROFILES.pop("x-test", None)


def test_detect_line_lang_routes_unknown_latin_to_und_latn_not_en():
    # Tagalog & Indonesian lines without Spanish/Vietnamese markers
    assert detect_line_lang("Palayo sa mundo nang hindi nalalaman") == "und-Latn"
    assert detect_line_lang("Aku ingin selalu bersama kamu di sini") == "und-Latn"
    assert detect_line_lang("Palayo sa mundo") == "und-Latn"
    assert detect_line_lang("hindi ko alam") == "und-Latn"
    # Unaccented German & Italian lines
    assert detect_line_lang("Ich liebe dich sehr mein Schatz") == "und-Latn"
    assert detect_line_lang("Ti amo per sempre nel cuore") == "und-Latn"

    # True English lines (including 3-token and short lines) must remain "en"
    assert detect_line_lang("I walk in like thunder through the night") == "en"
    assert detect_line_lang("When I say so baby") == "en"
    assert detect_line_lang("When I say") == "en"
    assert detect_line_lang("Castle in the sky") == "en"
    assert detect_line_lang("the xqzv blorp") == "en"
    assert detect_line_lang("Yeah baby") == "en"

    prof = get_language_profile("und-Latn")
    assert prof.code == "und-Latn"
    assert prof.fallback_ocr_model_id == "latin_PP-OCRv5_rec_mobile"
    assert prof.whisper_lang is None
    assert prof.allow_symspell_repair is False
    assert prof.bypass_en_oov_gate is True
    assert prof.is_cjk_unspaced is False


def test_vote_layer_lang_und_latn_tie_breaking():
    assert vote_layer_lang(["en", "und-Latn"]) == "und-Latn"
    assert vote_layer_lang(["und-Latn", "en"]) == "und-Latn"
    assert vote_layer_lang(["und", "en", "und-Latn"]) == "und-Latn"
    assert vote_layer_lang(["en", "en", "und-Latn"]) == "en"
    assert vote_layer_lang(["und-Latn", "und-Latn", "en"]) == "und-Latn"





