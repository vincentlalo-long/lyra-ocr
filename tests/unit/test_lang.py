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


def test_romaji_score_tolerates_ocr_typos_and_rejects_heavy_corruption_safely():
    # Single-character OCR typos in Romaji still resolve cleanly via Witten-Bell backoff
    assert detect_line_lang("watashi no kokore wo kikoenai yo") == "ja-Latn"
    assert detect_line_lang("futari de tokiakasu yoake no sora") == "ja-Latn"
    assert detect_line_lang("itai hodo dakedo kokoro wa hitotsu") == "ja-Latn"
    # Heavily corrupted Latin OCR noise is safely rejected to und-Latn (never misrouted to 'en')
    for noisy in (
        "ille kcko ni nal kaze wo kanjite",
        "walashi no kolae wo kikoe nal yo",
        "fulari de tckiakasu ycake no sora",
    ):
        assert detect_line_lang(noisy) in ("ja-Latn", "und-Latn")


def test_code_switched_line_rejects_to_und_latn_and_reports_token_share():
    from lyra_ocr.lang import get_lang_lm

    # 50/50 English + Romaji code-switching must NOT be misclassified as 'en' (which would let
    # English SymSpell mangle Romaji tokens), while token_lang_share still detects Romaji mass.
    line = "Believe in starlight unmei sae uchinuite"
    assert detect_line_lang(line) in ("und-Latn", "ja-Latn")
    assert get_lang_lm().token_lang_share(line, "ja-Latn") >= 0.30

    # Predominantly English lines with contractions must still stay English
    assert detect_line_lang("Running through the darkness tonight") == "en"
    assert romaji_score("Running through the darkness tonight") < 0.5
    assert detect_line_lang("You've been runnin' round") == "en"
    assert romaji_score("You've been runnin' round") < 0.5


def test_detect_line_lang_unaccented_spanish_and_romaji_disambiguation():
    # Unaccented Spanish (including common OCR typo "aumque")
    assert detect_line_lang("Aumque llore ya nada volvera a ser como antes") == "es"
    assert detect_line_lang("el futuro contigo siempre sera mejor") == "es"
    assert detect_line_lang("solo quiero olvidar este dolor") == "es"

    # Romaji lines containing particles that overlap Spanish (mi, te, se, ya, no, ni, de, o, a)
    # must NOT be misclassified as Spanish or English; heavily overlapping particle-only strings
    # safely fall back to und-Latn while normal Romaji lines resolve to ja-Latn.
    assert detect_line_lang("mi te ya no ni de a kimi no sora") in ("ja-Latn", "und-Latn")
    assert detect_line_lang("kimi ni todoke yo kono omoi no mama de") == "ja-Latn"
    assert detect_line_lang("se no ni de koete yuku mirai e") == "ja-Latn"

    # Additional unaccented Spanish lines
    assert detect_line_lang("Aunque llore ya nada volvera a ser como antes") == "es"
    assert detect_line_lang("para siempre contigo") == "es"
    assert detect_line_lang("tu amor sera mi luz") == "es"


def test_detect_line_lang_english_vl_and_en_es_homographs():
    # English -Vl lines must stay English with low romaji posterior
    for en_vl in (
        "I feel my soul",
        "feel my soul",
        "you feel so real",
        "heal my soul",
        "real deal",
    ):
        assert romaji_score(en_vl) < 0.05
        assert detect_line_lang(en_vl) == "en"

    # Common English words hello/hero/zero and EN/ES homographs must stay English
    for en_line in (
        "son of a gun",
        "hello my hero",
        "the era of light",
        "my fatal angel",
    ):
        assert detect_line_lang(en_line) == "en"

    # Short phrases dominated by EN/ES or EN/Romaji homographs ("a solo for me", "zero to hero")
    # are inherently ambiguous at line level, but resolve cleanly to English at layer level.
    from lyra_ocr.lang import predict_layer_lang

    assert predict_layer_lang(
        [
            "a solo for me",
            "zero to hero",
            "hello my hero",
            "the era of light",
        ]
    ).lang == "en"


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
    assert detect_line_lang("Yeah baby") == "en"
    # OCR gibberish with a single English stopword must be rejected to und-Latn, NOT forced to en
    assert detect_line_lang("the xqzv blorp") == "und-Latn"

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


def test_detect_line_lang_non_latin_french_and_mixed_cjk():
    # Non-Latin alphabets must not fall back to English
    assert detect_line_lang("Привет мир как дела") == "und"
    assert detect_line_lang("สวัสดีชาวโลก") == "und"
    assert detect_line_lang("مرحبا بالعالم") == "und"

    # European accented Latin without Vietnamese-unique chars must not be tagged Vietnamese
    assert detect_line_lang("C'est à moi pour toujours") != "vi"
    assert detect_line_lang("Amélie et déjà vu") != "vi"

    # Predominantly CJK with stray Latin letter or English word stays Chinese ("zh")
    assert detect_line_lang("我爱你永远不变 l") == "zh"
    assert detect_line_lang("星河滚烫你是人间理想 ok") == "zh"


def test_probabilistic_prediction_stray_kana_symspell_gate_and_layer_pooling():
    from lyra_ocr.lang import LangPrediction, predict_layer_lang, predict_line_lang

    # 1. Ratio-based script gate: a single stray OCR Kana char in a Latin line must NOT flip to 'ja'
    stray_en = predict_line_lang("Castle in the sky あ")
    assert isinstance(stray_en, LangPrediction)
    assert stray_en.lang == "en"
    assert stray_en.probs["en"] >= 0.85
    assert stray_en.allow_symspell is True

    # 2. Cost-sensitive SymSpell gating: non-English and OOD never enable English SymSpell
    assert predict_line_lang("Palayo sa mundo nang hindi nalalaman").allow_symspell is False
    assert predict_line_lang("kimi no kokoro wa").allow_symspell is False
    assert predict_line_lang("Nhung ngay thang khong co anh").lang == "vi"
    assert predict_line_lang("Nhung ngay thang khong co anh").allow_symspell is False

    # 3. Layer-level log-likelihood pooling resolves noisy/short lines cleanly
    layer_ro = predict_layer_lang(
        [
            "kaze wo kanjite yoru ni magirete",
            "kimi no koe ga kikoeru kara",
            "dare mo",
            "kono mune ni hikari wo tomoshite",
        ],
        parallel_langs=["ja"],
        asr_lang="ja",
    )
    assert layer_ro.lang == "ja-Latn"
    assert layer_ro.source == "layer_pool"
    assert layer_ro.probs["ja-Latn"] >= 0.90

    # 4. Layer-level OOD rejection: Tagalog/French layers stay und-Latn even with multiple lines
    layer_ood = predict_layer_lang(
        [
            "Palayo sa mundo nang hindi nalalaman",
            "Hindi ko alam kung saan pupunta",
            "Mahal kita nang sobra sa buhay ko",
            "Laging iniisip ang iyong ngiti",
        ]
    )
    assert layer_ood.lang == "und-Latn"
    assert layer_ood.allow_symspell is False


def test_review_edge_cases_ood_probs_other_scripts_punctuation_and_single_letter():
    from lyra_ocr.lang import predict_layer_lang, predict_line_lang
    from lyra_ocr.ocr.engine import detect_script

    # 1. OOD posterior must dominate (>0.80) on gibberish and OOD Indonesian (not capped at <=0.50)
    gib = predict_line_lang("xqzv plmkr bndfgh wqztx")
    assert gib.lang == "und-Latn"
    assert gib.probs["und-Latn"] >= 0.90
    indo = predict_line_lang("Aku ingin selalu bersama kamu di sini")
    assert indo.lang == "und-Latn"
    assert indo.probs["und-Latn"] >= 0.80
    assert romaji_score("Aku ingin selalu bersama kamu di sini") < 0.15

    # 2. Dominant non-Latin non-CJK scripts (Cyrillic/Thai) must NOT be hijacked by 1 stray English line
    ru_layer = predict_layer_lang(["Привет мир как дела"] * 19 + ["Yeah baby take me home"])
    assert ru_layer.lang == "und"
    assert ru_layer.source == "script"
    assert ru_layer.allow_symspell is False

    th_layer = predict_layer_lang(["สวัสดีชาวโลก"] * 19 + ["Yeah baby take me home"])
    assert th_layer.lang == "und"
    assert th_layer.source == "script"

    # Non-empty Cyrillic line reports source="script", not "empty"
    ru_line = predict_line_lang("Привет мир")
    assert ru_line.lang == "und"
    assert ru_line.source == "script"

    # 3. Single-letter Latin strings must not be assigned a language with high confidence
    assert predict_line_lang("1i").lang == "und-Latn"
    assert predict_line_lang("o").lang == "und-Latn"

    # 4. Non-Latin punctuation/currency symbols must not be miscounted as letters
    assert detect_line_lang("・") == "und"
    assert detect_script("Hello ・ world") == "latin"
    assert detect_script("฿100") == "latin"
    assert detect_script("Castle in the sky あ") == "latin"
    assert detect_script("J-POP 音楽") == "mixed"
    assert detect_script("Track 1: 桜") == "mixed"





