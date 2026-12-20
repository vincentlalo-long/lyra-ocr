"""Probabilistic character n-gram language identification and script distribution.

Four-tier architecture:
1. Unified ratio-based script distribution (shared by ``lang.py`` and ``ocr/engine.py``)
   so a single stray OCR character (e.g. Kana in an English line) cannot flip a line.
2. Interpolated Witten-Bell character 1-4 gram language model over Latin languages
   ``{en, ja-Latn, es, vi}`` (with ``vi`` modeled as a 50/50 generative mixture of
   accented ``vi_acc`` and unaccented ``vi_plain``).
3. Open-set rejection to ``und-Latn`` via per-language BPC ceiling ``tau_bpc(L)`` and
   top-1 vs top-2 margin ``tau_margin``, plus temperature-calibrated posteriors and
   cost-sensitive ``allow_symspell`` gating.
4. Layer-level confidence/length-capped log-likelihood pooling with optional soft
   multimodal priors (parallel layers, Whisper ASR language).
"""

from __future__ import annotations

import gzip
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

TARGET_LATIN_LANGS: tuple[str, ...] = ("en", "ja-Latn", "es", "vi")
DEFAULT_LM_PATH = Path(__file__).resolve().parent / "data" / "lang_ngram_lm.json.gz"

_WORD_RE = re.compile(r"[a-z\u00c0-\u024f\u1e00-\u1eff]+(?:'[a-z\u00c0-\u024f\u1e00-\u1eff]+)*")


@dataclass(frozen=True)
class ScriptStats:
    """Character-level script distribution for a single normalized string."""

    kana: int = 0
    hangul: int = 0
    cjk: int = 0
    latin: int = 0
    thai: int = 0
    cyrillic: int = 0
    arabic: int = 0
    devanagari: int = 0
    greek: int = 0
    other_alpha: int = 0

    @property
    def total_alpha(self) -> int:
        return (
            self.kana
            + self.hangul
            + self.cjk
            + self.latin
            + self.thai
            + self.cyrillic
            + self.arabic
            + self.devanagari
            + self.greek
            + self.other_alpha
        )


def compute_script_stats(text: str) -> ScriptStats:
    """Count alphabetic characters per script family on NFC-normalized text."""
    if not text or not text.strip():
        return ScriptStats()
    norm = unicodedata.normalize("NFC", text)
    kana = hangul = cjk = latin = thai = cyrillic = arabic = devanagari = greek = other = 0
    for ch in norm:
        if not ch.isalpha():
            continue
        code = ord(ch)
        if (0x3040 <= code <= 0x309F) or (0x30A0 <= code <= 0x30FF) or (0x31F0 <= code <= 0x31FF):
            kana += 1
        elif (0xAC00 <= code <= 0xD7AF) or (0x1100 <= code <= 0x11FF) or (0x3130 <= code <= 0x318F):
            hangul += 1
        elif (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF):
            cjk += 1
        elif 0x0E00 <= code <= 0x0E7F:
            thai += 1
        elif 0x0400 <= code <= 0x052F:
            cyrillic += 1
        elif (0x0600 <= code <= 0x06FF) or (0x0750 <= code <= 0x077F) or (0x08A0 <= code <= 0x08FF):
            arabic += 1
        elif 0x0900 <= code <= 0x097F:
            devanagari += 1
        elif (0x0370 <= code <= 0x03FF) or (0x1F00 <= code <= 0x1FFF):
            greek += 1
        elif (
            (0x0041 <= code <= 0x024F)
            or (0x1E00 <= code <= 0x1EFF)
            or (0xFF21 <= code <= 0xFF3A)
            or (0xFF41 <= code <= 0xFF5A)
        ):
            latin += 1
        else:
            other += 1
    return ScriptStats(
        kana=kana,
        hangul=hangul,
        cjk=cjk,
        latin=latin,
        thai=thai,
        cyrillic=cyrillic,
        arabic=arabic,
        devanagari=devanagari,
        greek=greek,
        other_alpha=other,
    )


def detect_coarse_script(text: str) -> str:
    """Unified coarse script label for OCR & language routing.

    Returns one of: ``empty``, ``japan``, ``mixed``, ``hangul``, ``thai``,
    ``cyrillic``, ``arabic``, ``devanagari``, ``greek``, ``latin``.
    """
    if not text or not text.strip():
        return "empty"
    st = compute_script_stats(text)
    if st.total_alpha == 0:
        # Digits/punctuation only: preserve existing OCR contract ("latin")
        return "latin"

    cjk_kana = st.kana + st.cjk
    if cjk_kana > 0:
        if st.latin == 0:
            return "japan"
        # Require meaningful Kana/CJK share so a single stray OCR Kana char in a long
        # Latin line stays "latin" (preserving word-space reconstruction).
        if cjk_kana >= 2 or (cjk_kana / st.total_alpha) >= 0.15:
            return "mixed"
    if st.hangul > 0 and st.hangul >= st.latin:
        return "hangul"
    if st.thai > 0 and st.thai >= st.latin:
        return "thai"
    if st.cyrillic > 0 and st.cyrillic >= st.latin:
        return "cyrillic"
    if st.arabic > 0 and st.arabic >= st.latin:
        return "arabic"
    if st.devanagari > 0 and st.devanagari >= st.latin:
        return "devanagari"
    if st.greek > 0 and st.greek >= st.latin:
        return "greek"
    return "latin"


def _classify_non_latin_script(st: ScriptStats) -> str | None:
    """Return a hard non-Latin language tag based on character ratios, or None if Latin."""
    total = st.total_alpha
    if total == 0:
        return "und"

    ja_chars = st.kana + st.cjk
    if st.kana > 0 and (ja_chars / total >= 0.25 or (st.kana >= 2 and st.kana / total >= 0.15)):
        return "ja"
    if st.hangul > 0 and (st.hangul / total >= 0.25 or (st.hangul >= 2 and st.hangul >= st.latin)):
        return "ko"
    if st.cjk > 0 and (st.cjk / total >= 0.35 or (st.cjk >= 2 and st.cjk >= st.latin)):
        return "zh"

    other_non_latin = st.thai + st.cyrillic + st.arabic + st.devanagari + st.greek + st.other_alpha
    if other_non_latin > 0 and st.latin / total < 0.50:
        return "und"

    return None


@dataclass(frozen=True)
class LangPrediction:
    """Structured probabilistic language identification result."""

    lang: str
    probs: dict[str, float] = field(default_factory=dict)
    bpc: dict[str, float] = field(default_factory=dict)
    margin: float = 0.0
    source: str = "ngram"  # "script" | "ngram" | "layer_pool" | "empty" | "ood_reject"
    allow_symspell: bool = False


def normalize_latin_for_lm(text: str) -> str:
    """Normalize text to space-joined ``<word>`` tokens for character n-gram scoring."""
    norm = unicodedata.normalize("NFC", text or "").replace("\u2019", "'").lower()
    words = _WORD_RE.findall(norm)
    if not words:
        return ""
    return " ".join(f"<{w}>" for w in words)


def _log2_add(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    diff = b - a
    if diff < -50.0:
        return a
    return a + math.log2(1.0 + math.pow(2.0, diff))


class _SubNgramLM:
    """Compact interpolated Witten-Bell backoff character LM for one sub-language."""

    __slots__ = ("order", "prob", "bo", "unk_log2_p")

    def __init__(
        self,
        order: int,
        prob: dict[str, float],
        bo: dict[str, float],
        unk_log2_p: float,
    ) -> None:
        self.order = order
        self.prob = prob
        self.bo = bo
        self.unk_log2_p = float(unk_log2_p)

    def score_total_log2p(self, encoded: str) -> tuple[float, int]:
        """Return ``(sum_log2_p, n_scored_chars)`` for an encoded ``<word> <word>`` string."""
        n = len(encoded)
        if n == 0:
            return 0.0, 0
        prob = self.prob
        bo = self.bo
        unk = self.unk_log2_p
        max_order = self.order
        total = 0.0
        for i in range(n):
            ch = encoded[i]
            # Try longest available context down to unigram, accumulating backoff weights
            # whenever a seen history backs off to a shorter suffix.
            start = max(0, i - max_order + 1)
            acc_bo = 0.0
            found = False
            for s in range(start, i):
                gram = encoded[s : i + 1]
                p = prob.get(gram)
                if p is not None:
                    total += acc_bo + p
                    found = True
                    break
                bw = bo.get(encoded[s:i])
                if bw is not None:
                    acc_bo += bw
            if not found:
                p1 = prob.get(ch)
                if p1 is not None:
                    total += acc_bo + p1
                else:
                    total += acc_bo + unk
        return total, n


class CharNgramLangModel:
    """Unified 4-language Latin char n-gram scorer with open-set rejection and layer pooling."""

    def __init__(
        self,
        submodels: Mapping[str, _SubNgramLM],
        *,
        tau_bpc: Mapping[str, float] | None = None,
        tau_margin: float = 0.45,
        noisy_bpc_slack: float = 1.35,
        noisy_tau_margin: float = 0.75,
        ood_background_bpc: float = 3.35,
        temperature: float = 0.45,
        symspell_en_min_prob: float = 0.85,
        short_len_chars: int = 10,
        short_margin_scale: float = 1.25,
        layer_len_cap: int = 40,
        layer_tau_bpc_pad: float = 0.35,
        layer_tau_margin: float = 0.30,
    ) -> None:
        self.submodels = dict(submodels)
        self.tau_bpc: dict[str, float] = {
            "en": 3.20,
            "ja-Latn": 3.30,
            "es": 3.05,
            "vi": 3.15,
            **(dict(tau_bpc) if tau_bpc else {}),
        }
        self.tau_margin = float(tau_margin)
        self.noisy_bpc_slack = float(noisy_bpc_slack)
        self.noisy_tau_margin = float(noisy_tau_margin)
        self.ood_background_bpc = float(ood_background_bpc)
        self.temperature = max(0.05, float(temperature))
        self.symspell_en_min_prob = float(symspell_en_min_prob)
        self.short_len_chars = int(short_len_chars)
        self.short_margin_scale = float(short_margin_scale)
        self.layer_len_cap = int(layer_len_cap)
        self.layer_tau_bpc_pad = float(layer_tau_bpc_pad)
        self.layer_tau_margin = float(layer_tau_margin)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_LM_PATH) -> "CharNgramLangModel":
        p = Path(path)
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        order = int(data.get("order", 4))
        submodels: dict[str, _SubNgramLM] = {}
        for name, block in data["submodels"].items():
            submodels[name] = _SubNgramLM(
                order=order,
                prob=block["prob"],
                bo=block["bo"],
                unk_log2_p=float(block["unk_log2_p"]),
            )
        cal = data.get("calibration") or {}
        return cls(
            submodels,
            tau_bpc=cal.get("tau_bpc"),
            tau_margin=float(cal.get("tau_margin", 0.45)),
            noisy_bpc_slack=float(cal.get("noisy_bpc_slack", 1.35)),
            noisy_tau_margin=float(cal.get("noisy_tau_margin", 0.75)),
            ood_background_bpc=float(cal.get("ood_background_bpc", 3.35)),
            temperature=float(cal.get("temperature", 0.45)),
            symspell_en_min_prob=float(cal.get("symspell_en_min_prob", 0.85)),
            short_len_chars=int(cal.get("short_len_chars", 10)),
            short_margin_scale=float(cal.get("short_margin_scale", 1.25)),
            layer_len_cap=int(cal.get("layer_len_cap", 40)),
            layer_tau_bpc_pad=float(cal.get("layer_tau_bpc_pad", 0.35)),
            layer_tau_margin=float(cal.get("layer_tau_margin", 0.30)),
        )

    def score_encoded(self, encoded: str) -> tuple[dict[str, float], dict[str, float], int]:
        """Return ``(total_log2p_by_lang, bpc_by_lang, n_chars)`` for the 4 target Latin langs."""
        if not encoded:
            return {}, {}, 0
        raw_totals: dict[str, float] = {}
        n_chars = 0
        for name, sub in self.submodels.items():
            tot, n = sub.score_total_log2p(encoded)
            raw_totals[name] = tot
            n_chars = n
        if n_chars == 0:
            return {}, {}, 0

        totals: dict[str, float] = {
            "en": raw_totals["en"],
            "ja-Latn": raw_totals["ja-Latn"],
            "es": raw_totals["es"],
        }
        if "vi_acc" in raw_totals and "vi_plain" in raw_totals:
            # 50/50 generative mixture over accented and unaccented Vietnamese
            totals["vi"] = _log2_add(raw_totals["vi_acc"] - 1.0, raw_totals["vi_plain"] - 1.0)
        else:
            totals["vi"] = raw_totals.get("vi", raw_totals.get("vi_acc", -100.0 * n_chars))

        bpcs = {lang: -tot / n_chars for lang, tot in totals.items()}
        return totals, bpcs, n_chars

    def _bpc_to_probs(self, bpcs: Mapping[str, float]) -> dict[str, float]:
        if not bpcs:
            return {}
        temp = self.temperature
        # Include an explicit generative open-set OOD background class ("und-Latn")
        # whose effective BPC is capped just above the second-best language when margin is huge
        # (so noisy OCR lines with massive margin still produce high in-domain posterior).
        ranked = sorted(bpcs.items(), key=lambda kv: kv[1])
        top1_bpc = ranked[0][1]
        top2_bpc = ranked[1][1] if len(ranked) > 1 else top1_bpc + 5.0
        margin = top2_bpc - top1_bpc
        eff_ood_bpc = (
            max(self.ood_background_bpc, top1_bpc + (margin - self.noisy_tau_margin))
            if margin > self.noisy_tau_margin
            else self.ood_background_bpc
        )
        all_bpcs = {**bpcs, "und-Latn": eff_ood_bpc}
        logits = {lang: -val / temp for lang, val in all_bpcs.items()}
        max_l = max(logits.values())
        exps = {lang: math.exp(val - max_l) for lang, val in logits.items()}
        denom = sum(exps.values()) or 1.0
        return {lang: round(v / denom, 4) for lang, v in exps.items()}

    def _is_ood_rejected(
        self,
        top1_lang: str,
        top1_bpc: float,
        margin: float,
        *,
        n_chars: int,
        is_layer: bool = False,
    ) -> bool:
        bpc_ceiling = self.tau_bpc.get(top1_lang, 3.20)
        base_margin = self.layer_tau_margin if is_layer else self.tau_margin
        if is_layer:
            bpc_ceiling += self.layer_tau_bpc_pad
        elif n_chars < self.short_len_chars:
            base_margin *= self.short_margin_scale

        # 1. Clean in-domain region
        if top1_bpc <= bpc_ceiling and margin >= base_margin:
            return False
        # 2. Noisy-OCR / rare-word region: shared OCR noise raises all languages' BPC equally
        # while preserving a large margin between the true language and all alternatives.
        if (
            top1_bpc <= bpc_ceiling + self.noisy_bpc_slack
            and margin >= max(base_margin, self.noisy_tau_margin)
        ):
            return False
        return True

    def predict_line(self, text: str) -> LangPrediction:
        """Predict language for a single line with calibrated probabilities and OOD rejection."""
        if not text or not text.strip():
            return LangPrediction(lang="und", source="empty")

        st = compute_script_stats(text)
        hard_lang = _classify_non_latin_script(st)
        if hard_lang is not None:
            return LangPrediction(
                lang=hard_lang,
                probs={hard_lang: 1.0},
                source="script" if st.total_alpha > 0 else "empty",
                allow_symspell=False,
            )

        if st.latin < 2:
            return LangPrediction(
                lang="und-Latn",
                probs={"und-Latn": 1.0},
                source="ood_reject",
                allow_symspell=False,
            )

        encoded = normalize_latin_for_lm(text)
        if not encoded:
            return LangPrediction(lang="und", source="empty")

        _, bpcs, n_chars = self.score_encoded(encoded)
        if not bpcs:
            return LangPrediction(lang="und", source="empty")

        ranked = sorted(bpcs.items(), key=lambda kv: kv[1])
        top1_lang, top1_bpc = ranked[0]
        top2_bpc = ranked[1][1] if len(ranked) > 1 else top1_bpc + 10.0
        margin = top2_bpc - top1_bpc
        probs = self._bpc_to_probs(bpcs)

        if self._is_ood_rejected(top1_lang, top1_bpc, margin, n_chars=n_chars, is_layer=False):
            return LangPrediction(
                lang="und-Latn",
                probs=probs,
                bpc={k: round(v, 4) for k, v in bpcs.items()},
                margin=round(margin, 4),
                source="ood_reject",
                allow_symspell=False,
            )

        allow_symspell = top1_lang == "en" and probs.get("en", 0.0) >= self.symspell_en_min_prob
        return LangPrediction(
            lang=top1_lang,
            probs=probs,
            bpc={k: round(v, 4) for k, v in bpcs.items()},
            margin=round(margin, 4),
            source="ngram",
            allow_symspell=allow_symspell,
        )

    def token_lang_share(
        self,
        text: str,
        target_lang: str,
        *,
        temperature: float = 0.5,
    ) -> float:
        """Compute length-weighted mean per-token posterior for ``target_lang``.

        Unlike whole-line BPC (where a single out-of-inventory loanword can dominate),
        per-token scoring measures the fraction of lexical mass belonging to
        ``target_lang`` in mixed-language / code-switched lines.
        """
        norm = normalize_latin_for_lm(text)
        if not norm:
            return 0.0
        tokens = [t for t in norm.split(" ") if t]
        if not tokens:
            return 0.0
        temp = max(0.05, float(temperature))
        total_w = 0.0
        weighted_p = 0.0
        for tok in tokens:
            _, bpcs, n_chars = self.score_encoded(tok)
            if not bpcs:
                continue
            all_bpcs = {**bpcs, "und-Latn": self.ood_background_bpc + 0.8}
            logits = {lang: -val / temp for lang, val in all_bpcs.items()}
            max_l = max(logits.values())
            exps = {lang: math.exp(val - max_l) for lang, val in logits.items()}
            denom = sum(exps.values()) or 1.0
            p = exps.get(target_lang, 0.0) / denom
            w = max(1.0, float(n_chars))
            weighted_p += w * p
            total_w += w
        return round(weighted_p / total_w, 4) if total_w > 0.0 else 0.0

    def predict_layer(
        self,
        lines: Sequence[str],
        *,
        confidences: Sequence[float] | None = None,
        parallel_langs: Sequence[str] | None = None,
        asr_lang: str | None = None,
    ) -> LangPrediction:
        """Aggregate language evidence across all lines in a spatial text layer.

        Combines script-level majority for non-Latin layers with length-capped,
        confidence-weighted log-likelihood pooling and optional soft multimodal priors
        for Latin layers.
        """
        if not lines:
            return LangPrediction(lang="und", source="empty")

        script_counts: dict[str, int] = {"ja": 0, "ko": 0, "zh": 0, "other": 0, "latin": 0}
        latin_entries: list[tuple[str, float]] = []

        for idx, text in enumerate(lines):
            if not text or not text.strip():
                continue
            conf = 1.0
            if confidences is not None and idx < len(confidences):
                try:
                    c_val = float(confidences[idx])
                    conf = max(0.2, min(1.0, c_val)) if math.isfinite(c_val) else 1.0
                except (TypeError, ValueError):
                    conf = 1.0
            st = compute_script_stats(text)
            hard = _classify_non_latin_script(st)
            if hard in ("ja", "ko", "zh"):
                script_counts[hard] += 1
            elif hard == "und" and st.total_alpha > 0:
                script_counts["other"] += 1
            elif hard is None:
                enc = normalize_latin_for_lm(text)
                if enc:
                    script_counts["latin"] += 1
                    latin_entries.append((enc, conf))

        total_scripted = sum(script_counts.values())
        if total_scripted == 0:
            return LangPrediction(lang="und", source="empty")

        # Non-Latin layer check (promote pure CJK lines to 'ja' if Kana appears in the layer)
        ja_zh = script_counts["ja"] + script_counts["zh"]
        if script_counts["ja"] > 0 and ja_zh / total_scripted >= 0.30:
            return LangPrediction(lang="ja", probs={"ja": 1.0}, source="script")
        if script_counts["ko"] / total_scripted >= 0.30:
            return LangPrediction(lang="ko", probs={"ko": 1.0}, source="script")
        if script_counts["zh"] / total_scripted >= 0.40:
            return LangPrediction(lang="zh", probs={"zh": 1.0}, source="script")
        if script_counts["other"] / total_scripted >= 0.40:
            return LangPrediction(lang="und", probs={"und": 1.0}, source="script")

        if not latin_entries:
            return LangPrediction(lang="und", source="empty")

        # Confidence & length-capped log-likelihood pooling across all Latin lines
        pooled_log2p: dict[str, float] = {lang: 0.0 for lang in TARGET_LATIN_LANGS}
        pooled_weight_chars = 0.0
        for enc, conf in latin_entries:
            totals, _, n_chars = self.score_encoded(enc)
            if not totals or n_chars == 0:
                continue
            # Cap effective contribution per line so 1 very long line cannot drown 20 normal lines
            scale = conf * min(1.0, self.layer_len_cap / float(n_chars))
            for lang in TARGET_LATIN_LANGS:
                pooled_log2p[lang] += scale * totals[lang]
            pooled_weight_chars += scale * n_chars

        if pooled_weight_chars <= 0.0:
            return LangPrediction(lang="und", source="empty")

        layer_bpcs: dict[str, float] = {
            lang: -pooled_log2p[lang] / pooled_weight_chars for lang in TARGET_LATIN_LANGS
        }

        # Soft multimodal priors (gentle BPC adjustment, never forces over strong lexical evidence)
        if parallel_langs and "ja" in parallel_langs:
            layer_bpcs["ja-Latn"] -= 0.08
        if asr_lang in ("ja", "ja-Latn"):
            layer_bpcs["ja-Latn"] -= 0.05
        elif asr_lang in ("en", "es", "vi"):
            layer_bpcs[asr_lang] -= 0.05

        ranked = sorted(layer_bpcs.items(), key=lambda kv: kv[1])
        top1_lang, top1_bpc = ranked[0]
        top2_bpc = ranked[1][1] if len(ranked) > 1 else top1_bpc + 10.0
        margin = top2_bpc - top1_bpc
        probs = self._bpc_to_probs(layer_bpcs)

        if self._is_ood_rejected(
            top1_lang,
            top1_bpc,
            margin,
            n_chars=int(pooled_weight_chars),
            is_layer=True,
        ):
            return LangPrediction(
                lang="und-Latn",
                probs=probs,
                bpc={k: round(v, 4) for k, v in layer_bpcs.items()},
                margin=round(margin, 4),
                source="ood_reject",
                allow_symspell=False,
            )

        allow_symspell = top1_lang == "en" and probs.get("en", 0.0) >= self.symspell_en_min_prob
        return LangPrediction(
            lang=top1_lang,
            probs=probs,
            bpc={k: round(v, 4) for k, v in layer_bpcs.items()},
            margin=round(margin, 4),
            source="layer_pool",
            allow_symspell=allow_symspell,
        )
