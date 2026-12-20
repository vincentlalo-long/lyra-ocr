"""Probabilistic language and script identification for Lyra OCR.

Delegates script distribution, character 1-4 gram Witten-Bell scoring, open-set
rejection (``und-Latn``), and layer-level log-likelihood pooling to ``lang_lm``.
"""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from lyra_ocr.lang_lm import (
    DEFAULT_LM_PATH,
    CharNgramLangModel,
    LangPrediction,
    ScriptStats,
    compute_script_stats,
    detect_coarse_script as detect_script,
)


@dataclass(frozen=True)
class LanguageProfile:
    """Declarative per-language OCR, ASR, and post-processing profile."""

    code: str
    name: str
    ocr_model_id: str = "PP-OCRv6_rec_small"
    fallback_ocr_model_id: str | None = None
    whisper_lang: str | None = None
    allow_symspell_repair: bool = False
    bypass_en_oov_gate: bool = True
    is_cjk_unspaced: bool = False


LANGUAGE_PROFILES: dict[str, LanguageProfile] = {
    "en": LanguageProfile(
        code="en",
        name="English",
        fallback_ocr_model_id="latin_PP-OCRv5_rec_mobile",
        whisper_lang="en",
        allow_symspell_repair=True,
        bypass_en_oov_gate=False,
        is_cjk_unspaced=False,
    ),
    "ja": LanguageProfile(
        code="ja",
        name="Japanese",
        whisper_lang="ja",
        is_cjk_unspaced=True,
    ),
    "ja-Latn": LanguageProfile(
        code="ja-Latn",
        name="Japanese (Romaji)",
        fallback_ocr_model_id="latin_PP-OCRv5_rec_mobile",
        whisper_lang="ja",
    ),
    "es": LanguageProfile(
        code="es",
        name="Spanish",
        fallback_ocr_model_id="latin_PP-OCRv5_rec_mobile",
        whisper_lang="es",
    ),
    "vi": LanguageProfile(
        code="vi",
        name="Vietnamese",
        fallback_ocr_model_id="latin_PP-OCRv5_rec_mobile",
        whisper_lang="vi",
    ),
    "zh": LanguageProfile(
        code="zh",
        name="Chinese",
        whisper_lang="zh",
        is_cjk_unspaced=True,
    ),
    "ko": LanguageProfile(
        code="ko",
        name="Korean",
        fallback_ocr_model_id="korean_PP-OCRv5_rec_mobile",
        whisper_lang="ko",
    ),
    "und-Latn": LanguageProfile(
        code="und-Latn",
        name="Undetermined Latin",
        fallback_ocr_model_id="latin_PP-OCRv5_rec_mobile",
        whisper_lang=None,
        allow_symspell_repair=False,
        bypass_en_oov_gate=True,
        is_cjk_unspaced=False,
    ),
    "und": LanguageProfile(
        code="und",
        name="Undetermined",
        bypass_en_oov_gate=False,
    ),
}


def get_language_profile(code: str) -> LanguageProfile:
    """Look up a registered LanguageProfile by code, falling back to base tag or 'und'."""
    if code in LANGUAGE_PROFILES:
        return LANGUAGE_PROFILES[code]
    if "-" in code:
        base = code.split("-", 1)[0]
        if base in LANGUAGE_PROFILES:
            return LANGUAGE_PROFILES[base]
    return LANGUAGE_PROFILES["und"]


def register_language_profile(profile: LanguageProfile) -> None:
    """Register or override a LanguageProfile in the global registry."""
    LANGUAGE_PROFILES[profile.code] = profile


_LM_INSTANCE: CharNgramLangModel | None = None
_LM_LOCK = threading.Lock()


def get_lang_lm() -> CharNgramLangModel:
    """Return the process-wide singleton character 1-4 gram language model."""
    global _LM_INSTANCE
    if _LM_INSTANCE is not None:
        return _LM_INSTANCE
    with _LM_LOCK:
        if _LM_INSTANCE is None:
            _LM_INSTANCE = CharNgramLangModel.load(DEFAULT_LM_PATH)
    return _LM_INSTANCE


def predict_line_lang(text: str) -> LangPrediction:
    """Predict line language with calibrated probabilities, BPC, margin, and SymSpell gate."""
    return get_lang_lm().predict_line(text)


def predict_layer_lang(
    lines: Sequence[str],
    *,
    confidences: Sequence[float] | None = None,
    parallel_langs: Sequence[str] | None = None,
    asr_lang: str | None = None,
) -> LangPrediction:
    """Predict layer language via length-capped, confidence-weighted log-likelihood pooling."""
    return get_lang_lm().predict_layer(
        lines,
        confidences=confidences,
        parallel_langs=parallel_langs,
        asr_lang=asr_lang,
    )


def detect_line_lang(text: str) -> str:
    """Classify the language/script of a single line of text.

    Returns one of: ``ja``, ``ko``, ``zh``, ``en``, ``ja-Latn``, ``es``, ``vi``,
    ``und-Latn``, ``und``.
    """
    return predict_line_lang(text).lang


def romaji_score(text: str) -> float:
    """Calibrated posterior probability in ``[0.0, 1.0]`` that ``text`` is Japanese Romaji."""
    pred = predict_line_lang(text)
    if pred.source in ("script", "empty"):
        return 0.0
    return float(pred.probs.get("ja-Latn", 0.0))


def vote_layer_lang(line_langs: Sequence[str]) -> str:
    """Aggregate pre-classified per-line language tags for a spatial text layer.

    Promotes pure CJK lines (``zh``) to Japanese (``ja``) when the layer contains
    Japanese Kana lines, and preserves ``und-Latn`` over ``en`` on ties.
    For raw line texts, prefer ``predict_layer_lang(texts)`` which pools log-likelihoods.
    """
    valid = [l for l in line_langs if l and l != "und"]
    if not valid:
        return "und"

    has_ja = any(l == "ja" for l in valid)
    normalized = ["ja" if (l == "zh" and has_ja) else l for l in valid]
    counts = Counter(normalized)
    top_lang, top_count = counts.most_common(1)[0]
    if top_lang == "en" and counts.get("und-Latn", 0) >= top_count:
        return "und-Latn"
    return top_lang


__all__ = [
    "CharNgramLangModel",
    "LANGUAGE_PROFILES",
    "LangPrediction",
    "LanguageProfile",
    "ScriptStats",
    "compute_script_stats",
    "detect_line_lang",
    "detect_script",
    "get_lang_lm",
    "get_language_profile",
    "predict_layer_lang",
    "predict_line_lang",
    "register_language_profile",
    "romaji_score",
    "vote_layer_lang",
]
