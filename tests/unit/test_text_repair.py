"""Unit tests for text repair and reference-free Hepburn Romaji confusable repair."""

from lyra_ocr.lyric.text_repair import repair_romaji_confusables, repair_text


def test_repair_romaji_confusables_fixes_rn_vv_cl_and_digits():
    assert repair_romaji_confusables("kimi rno narnida vva t0maranai") == "kimi mo namida wa tomaranai"
    assert repair_romaji_confusables("sono koclou wo k1mi he") == "sono kodou wo kimi he"
    assert repair_romaji_confusables("ovvari no nai yume") == "owari no nai yume"


def test_repair_romaji_confusables_preserves_standalone_numbers_and_normal_words():
    assert repair_romaji_confusables("Track 01 and 1000 dreams") == "Track 01 and 1000 dreams"
    assert repair_romaji_confusables("senbonzakura yoru ni magire") == "senbonzakura yoru ni magire"


def test_repair_romaji_confusables_preserves_english_loanwords():
    out = repair_romaji_confusables("clear sky in the morning close your eyes and rnirai")
    assert out == "clear sky in the morning close your eyes and mirai"


def test_repair_romaji_confusables_preserves_title_case():
    assert repair_romaji_confusables("Rnirai wo Cloko he Vvatashi") == "Mirai wo Doko he Watashi"
    assert repair_romaji_confusables("RNIRAI CLOKO VVATASHI") == "MIRAI DOKO WATASHI"


def test_repair_text_preserves_trailing_apostrophe_colloquialisms():
    assert repair_text("LOOKIN' for NOTHIN' GOIN' home", lang="en") == "LOOKIN' for NOTHIN' GOIN' home"
