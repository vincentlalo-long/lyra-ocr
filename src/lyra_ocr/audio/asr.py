"""Word-level Automatic Speech Recognition (ASR) engine using faster-whisper."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lyra_ocr.audio.forced_align import _tokenize_words
from lyra_ocr.config import ASRAlignmentThresholds, DEFAULT_ASR_ALIGNMENT_THRESHOLDS
from lyra_ocr.lang import LANGUAGE_PROFILES, get_language_profile

if TYPE_CHECKING:
    from lyra_ocr.lyric.models import LyricCue
    from lyra_ocr.lyric.reference import ReferenceBundle

logger = logging.getLogger(__name__)

_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]+")
_HALLUCINATION_TRIM_RE = re.compile(
    r"^[\s\[\]()（）「」『』【】♪♫*~_\-.,!?。！？]+|[\s\[\]()（）「」『』【】♪♫*~_\-.,!?。！？]+$"
)
_WHISPER_HALLUCINATION_RE = re.compile(
    r"^(?:bgm|music|instrumental|applause|字幕|エンディング|オープニング|thanks for watching|thank you for watching)$",
    re.IGNORECASE,
)


@dataclass
class ASRWord:
    word: str
    start_ms: int
    end_ms: int
    probability: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ASRWord:
        return cls(
            word=str(d.get("word", "")),
            start_ms=int(d.get("start_ms", 0)),
            end_ms=int(d.get("end_ms", 0)),
            probability=float(d.get("probability", 1.0)),
        )


@dataclass
class ASRSegment:
    text: str
    start_ms: int
    end_ms: int
    words: list[ASRWord] = field(default_factory=list)
    language: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "language": self.language,
            "words": [w.to_dict() for w in self.words],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ASRSegment:
        return cls(
            text=str(d.get("text", "")),
            start_ms=int(d.get("start_ms", 0)),
            end_ms=int(d.get("end_ms", 0)),
            language=str(d.get("language", "")),
            words=[ASRWord.from_dict(w) for w in d.get("words", [])],
        )


@dataclass
class ASRTranscript:
    segments: list[ASRSegment] = field(default_factory=list)
    language: str = ""
    model_size: str = "small"

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "model_size": self.model_size,
            "segments": [s.to_dict() for s in self.segments],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ASRTranscript:
        return cls(
            language=str(d.get("language", "")),
            model_size=str(d.get("model_size", "small")),
            segments=[ASRSegment.from_dict(s) for s in d.get("segments", [])],
        )


def save_asr_transcript(transcript: ASRTranscript, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(transcript.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def _normalize_whisper_lang(language: str | None) -> str | None:
    if not language:
        return None
    raw = language.strip()
    lang = raw.lower()
    if lang in ("", "und", "auto", "unknown"):
        return None
    profile = get_language_profile(raw)
    if profile.code != "und":
        return profile.whisper_lang
    for code, prof in LANGUAGE_PROFILES.items():
        if code.lower() == lang:
            return prof.whisper_lang
    if "-" in lang:
        base = lang.split("-", 1)[0]
        if base in ("", "und", "auto", "unknown"):
            return None
        base_prof = get_language_profile(base)
        if base_prof.code != "und" and base_prof.whisper_lang:
            return base_prof.whisper_lang
        return base
    return lang


def _asr_cache_matches_language(cached: ASRTranscript, language: str | None) -> bool:
    """Return True if a cached ASR transcript's language is compatible with the requested language."""
    whisper_lang = _normalize_whisper_lang(language)
    cached_lang = _normalize_whisper_lang(cached.language) if cached.language else None
    if whisper_lang is not None and cached_lang is not None and cached_lang != whisper_lang:
        return False
    return True


def infer_vocal_language_from_cues(
    cues: list[LyricCue],
    *,
    thresholds: ASRAlignmentThresholds | None = None,
) -> str | None:
    """Infer the dominant sung vocal language from lyric cues for Whisper ASR routing."""
    if not cues:
        return None
    if any(get_language_profile((c.lang or "").strip()).whisper_lang == "ja" for c in cues):
        return "ja"

    cfg = thresholds or DEFAULT_ASR_ALIGNMENT_THRESHOLDS
    counts = Counter(
        c.lang.strip()
        for c in cues
        if (c.lang or "").strip() and c.lang.strip() != "und"
    )
    if not counts:
        return None

    for lang, cnt in counts.most_common():
        if lang != "en" and cnt >= cfg.non_en_min_cues:
            return lang

    return counts.most_common(1)[0][0]


def load_asr_transcript(
    path: str | Path,
    *,
    expected_language: str | None = None,
) -> ASRTranscript | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        loaded = ASRTranscript.from_dict(data)
    except Exception as exc:
        logger.warning("Failed to load ASR transcript cache %s: %s", p, exc)
        return None
    if expected_language is not None and not _asr_cache_matches_language(loaded, expected_language):
        logger.info(
            "Ignoring stale ASR cache %s (cached language=%r != requested=%r)",
            p,
            loaded.language,
            _normalize_whisper_lang(expected_language),
        )
        return None
    return loaded


def _run_whisper_transcribe(
    model: Any,
    audio_input: str | np.ndarray,
    whisper_lang: str | None,
    *,
    vad_filter: bool,
    condition_on_previous_text: bool = True,
    thresholds: ASRAlignmentThresholds | None = None,
) -> tuple[list[ASRSegment], str, float]:
    """Run one faster-whisper pass and filter out non-speech / hallucination segments."""
    cfg = thresholds or DEFAULT_ASR_ALIGNMENT_THRESHOLDS
    kwargs: dict[str, Any] = {
        "language": whisper_lang,
        "word_timestamps": True,
        "vad_filter": vad_filter,
    }
    if not condition_on_previous_text:
        kwargs["condition_on_previous_text"] = False

    segments_iter, info = model.transcribe(audio_input, **kwargs)
    detected_lang = getattr(info, "language", "") or whisper_lang or ""
    info_duration = float(getattr(info, "duration", 0.0) or 0.0)

    segments: list[ASRSegment] = []
    for seg in segments_iter:
        seg_text = str(getattr(seg, "text", "") or "").strip()
        if not seg_text:
            continue
        no_speech_prob = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        if no_speech_prob > cfg.whisper_no_speech_prob_max:
            continue
        seg_clean = _HALLUCINATION_TRIM_RE.sub("", seg_text)
        if not seg_clean or _WHISPER_HALLUCINATION_RE.match(seg_clean):
            continue

        words: list[ASRWord] = []
        for w in getattr(seg, "words", None) or ():
            w_text = str(getattr(w, "word", "") or "").strip()
            if not w_text:
                continue
            w_start = int(round(float(getattr(w, "start", 0.0)) * 1000))
            w_end = int(round(float(getattr(w, "end", 0.0)) * 1000))
            w_prob = float(getattr(w, "probability", 1.0))
            words.append(
                ASRWord(word=w_text, start_ms=w_start, end_ms=max(w_start, w_end), probability=w_prob)
            )

        seg_start = int(round(float(getattr(seg, "start", 0.0)) * 1000))
        seg_end = int(round(float(getattr(seg, "end", 0.0)) * 1000))
        segments.append(
            ASRSegment(
                text=seg_text,
                start_ms=seg_start,
                end_ms=max(seg_start, seg_end),
                words=words,
                language=detected_lang,
            )
        )

    return segments, detected_lang, info_duration


def transcribe_audio_words(
    audio_source: str | Path | np.ndarray,
    *,
    cache_dir: str | Path | None = None,
    language: str | None = None,
    model_size: str = "small",
    thresholds: ASRAlignmentThresholds | None = None,
) -> ASRTranscript | None:
    """Transcribe audio into word-level timestamps using faster-whisper, with disk caching."""
    cfg = thresholds or DEFAULT_ASR_ALIGNMENT_THRESHOLDS
    whisper_lang = _normalize_whisper_lang(language)

    audio_dur_sec: float | None = None
    if isinstance(audio_source, np.ndarray):
        audio_input: str | np.ndarray = np.asarray(audio_source, dtype=np.float32).reshape(-1)
        if audio_input.size == 0:
            return None
        audio_dur_sec = float(audio_input.size) / 16000.0
    else:
        p = Path(audio_source)
        if not p.is_file():
            logger.warning("ASR audio source does not exist: %s", p)
            return None
        audio_input = str(p)

    cache_file = Path(cache_dir) / "asr_transcript.json" if cache_dir else None
    if cache_file is not None and cache_file.is_file():
        cached = load_asr_transcript(cache_file)
        if cached is not None:
            if not _asr_cache_matches_language(cached, language):
                logger.info(
                    "Ignoring stale ASR cache %s (cached language=%r != requested=%r)",
                    cache_file,
                    cached.language,
                    whisper_lang,
                )
            elif (
                audio_dur_sec is not None
                and audio_dur_sec >= cfg.whisper_cache_long_audio_min_sec
                and len(cached.segments) <= cfg.whisper_cache_min_segments_long_audio
            ):
                logger.info(
                    "Invalidating starved ASR cache %s (%d segments on %.1fs audio)",
                    cache_file,
                    len(cached.segments),
                    audio_dur_sec,
                )
            else:
                return cached

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        logger.info("faster-whisper not installed; skipping word-level ASR")
        return None

    def _transcribe_with_music_fallback(model: Any) -> tuple[list[ASRSegment], str]:
        segments, detected_lang, info_dur = _run_whisper_transcribe(
            model,
            audio_input,
            whisper_lang,
            vad_filter=True,
            thresholds=cfg,
        )
        eff_dur = audio_dur_sec if audio_dur_sec is not None else info_dur
        total_words = sum(len(s.words) for s in segments)
        if eff_dur >= cfg.whisper_fallback_min_duration_sec and (
            len(segments) < cfg.whisper_fallback_min_segments
            or total_words < cfg.whisper_fallback_min_words
        ):
            logger.info(
                "Whisper vad_filter=True returned %d segments / %d words on %.1fs audio; retrying without VAD",
                len(segments),
                total_words,
                eff_dur,
            )
            retry_segs, retry_lang, _ = _run_whisper_transcribe(
                model,
                audio_input,
                whisper_lang,
                vad_filter=False,
                condition_on_previous_text=False,
                thresholds=cfg,
            )
            retry_words = sum(len(s.words) for s in retry_segs)
            if len(retry_segs) > len(segments) or retry_words > total_words:
                return retry_segs, (retry_lang or detected_lang)
        return segments, detected_lang

    try:
        model = WhisperModel(model_size, device="auto", compute_type="default")
        segments, detected_lang = _transcribe_with_music_fallback(model)
    except Exception as exc:
        logger.warning("faster-whisper failed (%s); trying CPU int8 fallback", exc)
        try:
            model = WhisperModel(model_size, device="cpu", compute_type="int8")
            segments, detected_lang = _transcribe_with_music_fallback(model)
        except Exception as exc_cpu:
            logger.warning("ASR transcription unavailable: %s", exc_cpu)
            return None

    transcript = ASRTranscript(segments=segments, language=detected_lang, model_size=model_size)
    if cache_file is not None:
        save_asr_transcript(transcript, cache_file)
    return transcript


_kakasi_instance: Any | None = None


def _get_kakasi() -> Any | None:
    """Return a cached pykakasi instance or None if pykakasi is unavailable."""
    global _kakasi_instance
    if _kakasi_instance is None:
        try:
            import pykakasi

            _kakasi_instance = pykakasi.kakasi()
        except ImportError:
            return None
    return _kakasi_instance


def _romanize_ja_text(text: str) -> str:
    """Convert Japanese Kanji/Kana text to Hepburn Romaji with particle normalization."""
    if not text or not text.strip():
        return ""
    kks = _get_kakasi()
    if kks is None:
        return text

    try:
        import jaconv
        text_norm = jaconv.kata2hira(text)
    except ImportError:
        text_norm = text

    items = kks.convert(text_norm)
    tokens: list[str] = []
    for idx, item in enumerate(items):
        orig = str(item.get("orig", ""))
        hira = str(item.get("hira", ""))
        hep = str(item.get("hepburn", "")).strip()
        if orig == "は" or (hira == "は" and idx > 0 and orig == "は"):
            hep = "wa"
        elif orig == "へ":
            hep = "e"
        elif orig == "を":
            hep = "o"
        if hep:
            cleaned = _CJK_RE.sub("", hep).strip()
            if cleaned:
                tokens.append(cleaned)

    out = " ".join(tokens).strip()
    out = _CJK_RE.sub("", out).strip()
    return re.sub(r"\s+", " ", out) if out else ""


def asr_to_reference_bundle(
    transcript: ASRTranscript | None,
    target_lang: str = "",
) -> ReferenceBundle | None:
    """Convert an ASRTranscript into a ReferenceBundle, optionally romanizing ja -> ja-Latn."""
    if not transcript or not transcript.segments:
        return None

    from lyra_ocr.lyric.reference import ReferenceBundle, ReferenceLine, romanize_bundle

    ref_lines: list[ReferenceLine] = []
    for seg in transcript.segments:
        txt = (seg.text or "").strip()
        if not txt:
            continue
        ref_lines.append(
            ReferenceLine(
                text=txt,
                start_ms=int(seg.start_ms),
                end_ms=int(seg.end_ms),
                source="asr_whisper",
                language=transcript.language or seg.language or "und",
            )
        )

    if not ref_lines:
        return None

    bundle = ReferenceBundle(
        lines=ref_lines,
        source="asr_whisper",
        provider="faster_whisper",
        language=transcript.language or "und",
    )

    if target_lang == "ja-Latn" and (transcript.language == "ja" or any(_CJK_RE.search(l.text) for l in ref_lines)):
        rom_bundle = romanize_bundle(bundle)
        if rom_bundle is not None:
            rom_lines = []
            for orig_line, rom_line in zip(ref_lines, rom_bundle.lines):
                # Ensure particle normalization and strict zero-CJK safety
                norm_text = _romanize_ja_text(orig_line.text) or _CJK_RE.sub("", rom_line.text).strip()
                if norm_text:
                    rom_lines.append(
                        ReferenceLine(
                            text=norm_text,
                            start_ms=orig_line.start_ms,
                            end_ms=orig_line.end_ms,
                            source="asr_romanized",
                            language="ja-Latn",
                        )
                    )
            if rom_lines:
                return ReferenceBundle(
                    lines=rom_lines,
                    source="asr_romanized",
                    provider="faster_whisper",
                    language="ja-Latn",
                )

    return bundle


def _clean_match_str(text: str) -> str:
    return re.sub(r"[^a-z0-9\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+", " ", (text or "").lower()).strip()


def align_multiline_cues_with_asr(
    cues_group: list[LyricCue],
    transcript: ASRTranscript | None,
) -> bool:
    """Partition ASR word spans monotonically across simultaneous multi-line cues."""
    if not cues_group or not transcript or not transcript.segments:
        return False

    t_start = min(c.start_ms for c in cues_group)
    t_end = max(c.end_ms for c in cues_group)
    win_start = t_start - 500
    win_end = t_end + 500

    need_romanize = (cues_group[0].lang == "ja-Latn") and (transcript.language == "ja")
    words_in_win: list[ASRWord] = []

    for seg in transcript.segments:
        if seg.end_ms < win_start or seg.start_ms > win_end:
            continue
        if seg.words:
            for w in seg.words:
                if w.end_ms >= win_start and w.start_ms <= win_end and w.word.strip():
                    w_txt = _romanize_ja_text(w.word) if need_romanize else w.word.strip()
                    if not w_txt:
                        w_txt = w.word.strip()
                    words_in_win.append(
                        ASRWord(word=w_txt, start_ms=int(w.start_ms), end_ms=int(w.end_ms), probability=w.probability)
                    )

    words_in_win.sort(key=lambda w: (w.start_ms, w.end_ms))
    k = len(cues_group)
    n = len(words_in_win)
    if n < k:
        return False

    cue_norms = [_clean_match_str(c.text) for c in cues_group]
    if any(not cn for cn in cue_norms):
        return False

    def span_score(cue_idx: int, s: int, e: int) -> float:
        span_txt = _clean_match_str(" ".join(w.word for w in words_in_win[s:e]))
        target = cue_norms[cue_idx]
        if not span_txt or not target:
            return 0.0
        la, lb = len(target), len(span_txt)
        if (2.0 * min(la, lb) / max(1, la + lb)) < 0.30:
            return 0.0
        seq_r = SequenceMatcher(None, target, span_txt).ratio()
        t_toks = set(target.split())
        s_toks = set(span_txt.split())
        tok_r = len(t_toks & s_toks) / max(1, len(t_toks | s_toks))
        return 0.65 * seq_r + 0.35 * tok_r

    # DP[i][j] = best cumulative score aligning cues 0..i-1 using prefixes ending at <= j
    neg_inf = -1e9
    dp = [[neg_inf] * (n + 1) for _ in range(k + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (n + 1) for _ in range(k + 1)]
    for j in range(n + 1):
        dp[0][j] = 0.0

    for i in range(1, k + 1):
        max_span_w = max(6, len(cue_norms[i - 1].split()) * 3 + 4)
        for e in range(i, n + 1):
            # Allow skipping gaps before this line: carry best from earlier s <= prev_e
            s_min = max(i - 1, e - max_span_w)
            best_val = neg_inf
            best_pair: tuple[int, int] | None = None
            for s in range(s_min, e):
                prev_best = dp[i - 1][s]
                if prev_best <= neg_inf / 2:
                    continue
                sc = span_score(i - 1, s, e)
                val = prev_best + sc
                if val > best_val:
                    best_val = val
                    best_pair = (s, e)
            # Also allow advancing e without changing previous choice? No, we propagate max prefix below
            dp[i][e] = best_val
            back[i][e] = best_pair

        # Propagate running prefix max only when we don't overwrite exact spans:
        # Actually compute prefix_max array so dp[i-1][s] already includes skipping noise words!
        # Let's keep track cleanly:
        for e in range(1, n + 1):
            if dp[i][e - 1] > dp[i][e]:
                dp[i][e] = dp[i][e - 1]
                back[i][e] = back[i][e - 1]

    if dp[k][n] <= neg_inf / 2:
        return False

    avg_score = dp[k][n] / k
    if avg_score < 0.50:
        return False

    # Traceback exact assigned spans (s, e)
    spans: list[tuple[int, int]] = []
    curr_e = n
    for i in range(k, 0, -1):
        pair = back[i][curr_e]
        if pair is None:
            return False
        s, e = pair
        spans.append((s, e))
        curr_e = s
    spans.reverse()

    for cue, (s, e) in zip(cues_group, spans):
        span_words = words_in_win[s:e]
        if not span_words:
            return False
        cue.start_ms = int(span_words[0].start_ms)
        cue.end_ms = int(span_words[-1].end_ms)
        cue.words = [
            {
                "word": w.word,
                "start_ms": int(w.start_ms),
                "end_ms": int(w.end_ms),
            }
            for w in span_words
        ]
        if "asr_aligned" not in cue.qa_flags:
            cue.qa_flags = list(cue.qa_flags) + ["asr_aligned"]

    return True


def asr_vocal_gate_score(
    cue: LyricCue,
    transcript: ASRTranscript | None,
) -> float:
    """Return [0.0, 1.0] vocal confidence score from ASR word overlaps around cue window."""
    if not transcript or not transcript.segments:
        return 0.0

    win_start = cue.start_ms - 600
    win_end = cue.end_ms + 600
    cue_dur = max(1, cue.end_ms - cue.start_ms)

    direct_overlap_ms = 0
    window_overlap = False
    probs: list[float] = []

    for seg in transcript.segments:
        if seg.end_ms < win_start or seg.start_ms > win_end:
            continue
        if seg.words:
            for w in seg.words:
                if w.end_ms >= win_start and w.start_ms <= win_end:
                    window_overlap = True
                    probs.append(w.probability)
                    ov = min(cue.end_ms, w.end_ms) - max(cue.start_ms, w.start_ms)
                    if ov > 0:
                        direct_overlap_ms += ov
        else:
            window_overlap = True
            probs.append(0.85)
            ov = min(cue.end_ms, seg.end_ms) - max(cue.start_ms, seg.start_ms)
            if ov > 0:
                direct_overlap_ms += ov

    if not window_overlap:
        return 0.0

    mean_prob = sum(probs) / len(probs) if probs else 0.85
    if direct_overlap_ms > 0:
        ratio = min(1.0, float(direct_overlap_ms) / float(cue_dur))
        return round(min(1.0, max(0.5 * mean_prob, ratio * mean_prob)), 4)

    return round(min(0.5, 0.5 * mean_prob), 4)


def asr_has_new_prefix_onset(
    cue_text: str,
    second_start_ms: int,
    transcript: ASRTranscript | None,
    *,
    first_start_ms: int | None = None,
    window_before_ms: int = 450,
    window_after_ms: int = 1100,
) -> bool:
    """Quickly check whether ASR confirms a new vocal onset for cue_text prefix at second_start_ms."""
    if not cue_text or not cue_text.strip() or transcript is None or not transcript.segments:
        return False

    win_start = second_start_ms - window_before_ms
    if first_start_ms is not None:
        win_start = max(win_start, first_start_ms + 300)
    win_end = second_start_ms + window_after_ms

    if win_start > win_end:
        return False

    need_romanize = (transcript.language == "ja") and not bool(_CJK_RE.search(cue_text))

    words_in_win: list[ASRWord] = []
    for seg in transcript.segments:
        if seg.end_ms < win_start or seg.start_ms > win_end:
            continue
        if seg.words:
            for w in seg.words:
                if win_start <= w.start_ms <= win_end and w.word.strip():
                    w_txt = _romanize_ja_text(w.word) if need_romanize else w.word.strip()
                    if not w_txt:
                        w_txt = w.word.strip()
                    words_in_win.append(
                        ASRWord(word=w_txt, start_ms=int(w.start_ms), end_ms=int(w.end_ms), probability=w.probability)
                    )
        elif win_start <= seg.start_ms <= win_end and seg.text.strip():
            for sw in seg.text.strip().split():
                sw_txt = _romanize_ja_text(sw) if need_romanize else sw
                words_in_win.append(ASRWord(word=sw_txt or sw, start_ms=int(seg.start_ms), end_ms=int(seg.end_ms)))

    if not words_in_win:
        return False

    words_in_win.sort(key=lambda w: (w.start_ms, w.end_ms))

    cue_clean = _clean_match_str(cue_text)
    if not cue_clean:
        return False

    is_cjk = bool(_CJK_RE.search(cue_clean))

    # Candidate ASR prefixes from consecutive 1-2 words starting at each index in onset window
    asr_candidates: list[str] = []
    for k in range(len(words_in_win)):
        wk_clean = _clean_match_str(words_in_win[k].word)
        if wk_clean:
            asr_candidates.append(wk_clean)
        if k + 1 < len(words_in_win):
            wk1_clean = _clean_match_str(words_in_win[k + 1].word)
            if wk_clean and wk1_clean:
                asr_candidates.append(f"{wk_clean} {wk1_clean}")
                if is_cjk or _CJK_RE.search(wk_clean) or _CJK_RE.search(wk1_clean):
                    asr_candidates.append(f"{wk_clean}{wk1_clean}")
        if is_cjk and k + 2 < len(words_in_win):
            wk1_clean = _clean_match_str(words_in_win[k + 1].word)
            wk2_clean = _clean_match_str(words_in_win[k + 2].word)
            if wk_clean and wk1_clean and wk2_clean:
                asr_candidates.append(f"{wk_clean}{wk1_clean}{wk2_clean}")

    if is_cjk:
        joined_cjk = "".join(_clean_match_str(w.word) for w in words_in_win if _CJK_RE.search(w.word))
        if len(joined_cjk) >= 3:
            for sz in (3, 4):
                for i in range(len(joined_cjk) - sz + 1):
                    asr_candidates.append(joined_cjk[i : i + sz])

    if not asr_candidates:
        return False

    def _append_word_continuations(
        words: list[str],
        *,
        min_single_len: int = 3,
        include_joined: bool = False,
    ) -> None:
        if len(words) < 2:
            return
        tail = words[len(words) // 2 :]
        cue_continuations.append(" ".join(tail))
        for j in range(len(tail) - 1):
            cue_continuations.append(f"{tail[j]} {tail[j + 1]}")
            if include_joined:
                cue_continuations.append(f"{tail[j]}{tail[j + 1]}")
        for tw in tail:
            if len(tw) >= min_single_len or len(tail) == 1:
                cue_continuations.append(tw)

    cue_prefixes: list[str] = []
    cue_continuations: list[str] = []
    if is_cjk:
        cjk_chars = re.sub(r"\s+", "", cue_clean)
        if len(cjk_chars) >= 4:
            cue_prefixes.append(cjk_chars[:4])
        if len(cjk_chars) >= 3:
            cue_prefixes.append(cjk_chars[:3])
        cue_prefixes.append(cjk_chars)
        if len(cjk_chars) >= 4:
            tail_chars = cjk_chars[len(cjk_chars) // 2 :]
            cue_continuations.append(tail_chars)
            if len(tail_chars) >= 4:
                cue_continuations.append(tail_chars[:4])
                cue_continuations.append(tail_chars[-4:])
            if len(tail_chars) >= 3:
                cue_continuations.append(tail_chars[:3])
                cue_continuations.append(tail_chars[-3:])
        c_words = cue_clean.split()
        if c_words:
            cue_prefixes.append(c_words[0])
            if len(c_words) >= 2:
                cue_prefixes.append(f"{c_words[0]} {c_words[1]}")
                cue_prefixes.append(f"{c_words[0]}{c_words[1]}")
                _append_word_continuations(c_words, min_single_len=2, include_joined=True)
        # Also support romanized Japanese prefix and continuation if available
        kks_text = _romanize_ja_text(cue_clean)
        if kks_text:
            kks_clean = _clean_match_str(kks_text)
            kks_words = kks_clean.split()
            if kks_words:
                cue_prefixes.append(kks_words[0])
                if len(kks_words) >= 2:
                    cue_prefixes.append(f"{kks_words[0]} {kks_words[1]}")
                    _append_word_continuations(kks_words)
    else:
        cue_words = cue_clean.split()
        if cue_words:
            cue_prefixes.append(cue_words[0])
            if len(cue_words) >= 2:
                cue_prefixes.append(f"{cue_words[0]} {cue_words[1]}")
                _append_word_continuations(cue_words)

    from lyra_ocr.lyric.reference import line_similarity

    def _best_target_sim(targets: list[str]) -> float:
        best = 0.0
        for asr_cand in asr_candidates:
            for target in targets:
                sim = line_similarity(asr_cand, target)
                if sim < 0.65:
                    sim = max(sim, SequenceMatcher(None, asr_cand, target).ratio())
                if sim > best:
                    best = sim
        return best

    best_prefix_sim = _best_target_sim(cue_prefixes)
    best_cont_sim = _best_target_sim(cue_continuations) if cue_continuations else 0.0
    if best_cont_sim > best_prefix_sim + 0.08:
        return False

    return best_prefix_sim >= 0.65


def _norm_word_token(tok: str) -> str:
    """Normalize a word token for sequence matching while preserving Unicode letters."""
    norm = unicodedata.normalize("NFC", (tok or "").lower())
    return re.sub(r"[\W_]+", "", norm)


def _split_asr_word_tokens(
    w: ASRWord,
    *,
    need_romanize: bool,
) -> list[tuple[str, int, int]]:
    """Expand an ASRWord into token-level (text, start_ms, end_ms) tuples."""
    raw = (w.word or "").strip()
    if not raw:
        return []
    if need_romanize:
        rom = _romanize_ja_text(raw)
        sub_tokens = rom.split() if rom else [raw]
    elif _CJK_RE.search(raw):
        sub_tokens = _tokenize_words(raw)
    else:
        sub_tokens = raw.split()

    if not sub_tokens:
        return []
    ws = int(w.start_ms)
    we = max(ws, int(w.end_ms))
    if len(sub_tokens) == 1:
        return [(sub_tokens[0], ws, we)]

    total_chars = sum(max(1, len(t)) for t in sub_tokens)
    dur = we - ws
    out: list[tuple[str, int, int]] = []
    acc = 0
    for idx, sub in enumerate(sub_tokens):
        w_len = max(1, len(sub))
        t0 = ws + int(round(dur * acc / total_chars))
        acc += w_len
        t1 = we if idx == len(sub_tokens) - 1 else ws + int(round(dur * acc / total_chars))
        out.append((sub, t0, max(t0, t1)))
    return out


def align_cues_words_with_asr(
    cues: list[LyricCue],
    transcript: ASRTranscript | None,
    *,
    thresholds: ASRAlignmentThresholds | None = None,
) -> int:
    """Populate cue.words with real ASR word timings (interpolating unmatched words)."""
    if not cues or transcript is None or not transcript.segments:
        return 0

    cfg = thresholds or DEFAULT_ASR_ALIGNMENT_THRESHOLDS
    transcript_lang = _normalize_whisper_lang(transcript.language)
    aligned_count = 0

    for cue in cues:
        if "asr_aligned" in cue.qa_flags:
            continue
        cue_tokens = _tokenize_words(cue.text, lang=cue.lang or "und")
        if not cue_tokens:
            continue

        win_start = int(cue.start_ms) - cfg.word_window_pad_ms
        win_end = int(cue.end_ms) + cfg.word_window_pad_ms
        need_romanize = (cue.lang == "ja-Latn") and (transcript_lang == "ja")

        asr_tokens: list[tuple[str, int, int]] = []
        for seg in transcript.segments:
            if seg.end_ms < win_start or seg.start_ms > win_end:
                continue
            for w in seg.words or ():
                if w.end_ms >= win_start and w.start_ms <= win_end and w.word.strip():
                    asr_tokens.extend(_split_asr_word_tokens(w, need_romanize=need_romanize))

        if not asr_tokens:
            continue

        asr_tokens.sort(key=lambda item: (item[1], item[2]))
        cue_norms = [_norm_word_token(t) for t in cue_tokens]
        asr_norms = [_norm_word_token(item[0]) for item in asr_tokens]

        matcher = SequenceMatcher(None, cue_norms, asr_norms, autojunk=False)
        matched_spans: list[tuple[int, int] | None] = [None] * len(cue_tokens)

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for offset in range(i2 - i1):
                    ci = i1 + offset
                    aj = j1 + offset
                    matched_spans[ci] = (asr_tokens[aj][1], asr_tokens[aj][2])
            elif tag == "replace":
                j_cursor = j1
                for ci in range(i1, i2):
                    if not cue_norms[ci]:
                        continue
                    for aj in range(j_cursor, j2):
                        if not asr_norms[aj]:
                            continue
                        if SequenceMatcher(None, cue_norms[ci], asr_norms[aj]).ratio() >= cfg.fuzzy_token_similarity_min:
                            matched_spans[ci] = (asr_tokens[aj][1], asr_tokens[aj][2])
                            j_cursor = aj + 1
                            break

        n_matched = sum(1 for span in matched_spans if span is not None)
        match_ratio = n_matched / len(cue_tokens)
        cue_str = " ".join(t for t in cue_norms if t)
        asr_str = " ".join(t for t in asr_norms if t)
        str_sim = SequenceMatcher(None, cue_str, asr_str).ratio() if (cue_str and asr_str) else 0.0
        total_sim = max(matcher.ratio(), str_sim)

        if match_ratio < cfg.word_match_ratio_min and total_sim < cfg.total_similarity_min:
            continue

        cue_start = int(cue.start_ms)
        cue_end = max(cue_start, int(cue.end_ms))

        # Clamp matched spans into [cue_start, cue_end]
        clamped_spans: list[tuple[int, int] | None] = []
        for span in matched_spans:
            if span is None:
                clamped_spans.append(None)
            else:
                cs = max(cue_start, min(cue_end, int(span[0])))
                ce = min(cue_end, max(cs, int(span[1])))
                clamped_spans.append((cs, ce))

        # Normalize matched spans monotonically before interpolating gaps
        prev_matched_idx: int | None = None
        for i, span in enumerate(clamped_spans):
            if span is None:
                continue
            cs, ce = span
            if prev_matched_idx is not None:
                ps, pe = clamped_spans[prev_matched_idx]  # type: ignore[misc]
                if cs < pe:
                    if cs >= ps:
                        mid = (cs + min(pe, ce)) // 2
                        clamped_spans[prev_matched_idx] = (ps, mid)
                        cs = mid
                    else:
                        cs = pe
                        ce = max(cs, ce)
            clamped_spans[i] = (cs, ce)
            prev_matched_idx = i

        # Linearly interpolate contiguous runs of unmatched tokens between neighbors
        n_toks = len(cue_tokens)
        idx = 0
        while idx < n_toks:
            if clamped_spans[idx] is not None:
                idx += 1
                continue
            run_start = idx
            while idx < n_toks and clamped_spans[idx] is None:
                idx += 1
            run_end = idx - 1

            left_ms = clamped_spans[run_start - 1][1] if run_start > 0 and clamped_spans[run_start - 1] is not None else cue_start
            right_ms = cue_end
            for next_i in range(run_end + 1, n_toks):
                next_span = clamped_spans[next_i]
                if next_span is not None:
                    right_ms = next_span[0]
                    break
            right_ms = max(left_ms, right_ms)

            cnt = run_end - run_start + 1
            span_ms = right_ms - left_ms
            for k in range(cnt):
                t0 = left_ms + int(round(span_ms * k / cnt))
                t1 = right_ms if k == cnt - 1 else left_ms + int(round(span_ms * (k + 1) / cnt))
                clamped_spans[run_start + k] = (t0, max(t0, t1))

        # Final monotonic non-decreasing enforcement within [cue_start, cue_end]
        prev_end = cue_start
        for i, span in enumerate(clamped_spans):
            if span is None:
                continue
            cs = max(prev_end, min(cue_end, span[0]))
            ce = min(cue_end, max(cs, span[1]))
            clamped_spans[i] = (cs, ce)
            prev_end = ce

        cue.words = [
            {
                "word": tok,
                "start_ms": int(span[0]),
                "end_ms": int(span[1]),
            }
            for tok, span in zip(cue_tokens, clamped_spans)
            if span is not None
        ]
        if "asr_word_aligned" not in cue.qa_flags:
            cue.qa_flags = list(cue.qa_flags) + ["asr_word_aligned"]
        aligned_count += 1

    return aligned_count


