"""Multilingual OCR evaluation, Unicode normalization, and span-confusion alignment."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_TRACKED_SPANS: tuple[tuple[str, str], ...] = (
    ("ri", "n"),
    ("n", "ri"),
    ("rn", "m"),
    ("cl", "d"),
    ("vv", "w"),
)

UNSPACED_LANGS: frozenset[str] = frozenset({"ja", "zh", "th"})
_ZERO_WIDTH_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff")


@dataclass
class OcrSample:
    """One labeled OCR crop sample for multilingual evaluation."""

    sample_id: str
    video_id: str
    frame_id: int
    lang: str
    script: str
    split: str
    crop_path: str
    gt_text: str
    text_height_px: int = 0
    tags: tuple[str, ...] = ()
    polygon: list[list[int]] | None = None
    bbox: list[int] | None = None
    frame_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["tags"] = list(self.tags)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OcrSample:
        raw_tags = data.get("tags") or ()
        raw_poly = data.get("polygon")
        raw_bbox = data.get("bbox")
        raw_frame_path = data.get("frame_path")
        return cls(
            sample_id=str(data["sample_id"]),
            video_id=str(data.get("video_id", "")),
            frame_id=int(data.get("frame_id", 0)),
            lang=str(data.get("lang", "und")),
            script=str(data.get("script", "latin")),
            split=str(data.get("split", "stratified_val")),
            crop_path=str(data.get("crop_path", "")),
            gt_text=str(data.get("gt_text", "")),
            text_height_px=int(data.get("text_height_px", 0)),
            tags=tuple(str(t) for t in raw_tags),
            polygon=[[int(x), int(y)] for x, y in raw_poly] if raw_poly is not None else None,
            bbox=[int(v) for v in raw_bbox] if raw_bbox is not None else None,
            frame_path=str(raw_frame_path) if raw_frame_path is not None else None,
        )


def normalize_unicode_eval(
    text: str,
    *,
    casefold: bool = True,
    strip_punct: bool = True,
    preserve_chars: str = "",
) -> str:
    """Normalize Unicode text to NFC while preserving all script letters and diacritics.

    Unlike ASCII-stripping normalizers, this retains all Unicode letters (``L*``),
    combining marks (``M*``), and numbers (``N*``) across Latin diacritics
    (Vietnamese, Spanish, etc.), Kana, CJK, Hangul, Cyrillic, Thai, and Arabic.
    """
    if not text:
        return ""

    cleaned = text
    for zw in _ZERO_WIDTH_CHARS:
        cleaned = cleaned.replace(zw, "")

    norm = unicodedata.normalize("NFC", cleaned)
    if casefold:
        norm = unicodedata.normalize("NFC", norm.casefold())

    preserved = set(preserve_chars)
    out_chars: list[str] = []
    for ch in norm:
        if ch.isspace():
            out_chars.append(" ")
            continue
        if ch in preserved:
            out_chars.append(ch)
            continue
        cat = unicodedata.category(ch)
        if strip_punct and cat[0] in ("P", "S"):
            out_chars.append(" ")
            continue
        if cat[0] in ("L", "M", "N") or (not strip_punct and cat[0] in ("P", "S")):
            out_chars.append(ch)

    return re.sub(r"\s+", " ", "".join(out_chars)).strip()


def _levenshtein_seq(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    if seq_a == seq_b:
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a):
        curr = [i + 1] + [0] * len(seq_b)
        for j, item_b in enumerate(seq_b):
            cost = 0 if item_a == item_b else 1
            curr[j + 1] = min(
                curr[j] + 1,
                prev[j + 1] + 1,
                prev[j] + cost,
            )
        prev = curr
    return prev[-1]


def align_char_edits(ref: str, hyp: str) -> list[tuple[str, str, str]]:
    """Compute character-level Levenshtein alignment ops between ``ref`` and ``hyp``.

    Returns a list of ``(op, ref_span, hyp_span)`` tuples where ``op`` is one of
    ``"equal"``, ``"sub"``, ``"del"``, or ``"ins"``.
    """
    n = len(ref)
    m = len(hyp)
    if n == 0 and m == 0:
        return []
    if n == 0:
        return [("ins", "", ch) for ch in hyp]
    if m == 0:
        return [("del", ch, "") for ch in ref]

    dp: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        r_ch = ref[i - 1]
        row_curr = dp[i]
        row_prev = dp[i - 1]
        for j in range(1, m + 1):
            sub_cost = row_prev[j - 1] + (0 if r_ch == hyp[j - 1] else 1)
            del_cost = row_prev[j] + 1
            ins_cost = row_curr[j - 1] + 1
            row_curr[j] = min(sub_cost, del_cost, ins_cost)

    ops: list[tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            is_match = ref[i - 1] == hyp[j - 1]
            diag_cost = dp[i - 1][j - 1] + (0 if is_match else 1)
            if dp[i][j] == diag_cost:
                ops.append(("equal" if is_match else "sub", ref[i - 1], hyp[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1

    ops.reverse()
    return ops


def extract_span_confusions(ref: str, hyp: str) -> list[tuple[str, str]]:
    """Coalesce adjacent non-equal character edits into contiguous ``(ref_span, hyp_span)`` pairs."""
    spans: list[tuple[str, str]] = []
    ref_buf: list[str] = []
    hyp_buf: list[str] = []

    for op, r_seg, h_seg in align_char_edits(ref, hyp):
        if op == "equal":
            if ref_buf or hyp_buf:
                spans.append(("".join(ref_buf), "".join(hyp_buf)))
                ref_buf.clear()
                hyp_buf.clear()
        else:
            ref_buf.append(r_seg)
            hyp_buf.append(h_seg)

    if ref_buf or hyp_buf:
        spans.append(("".join(ref_buf), "".join(hyp_buf)))

    return spans


def is_wer_applicable(lang: str, script: str = "") -> bool:
    """Return True when whitespace-delimited WER is meaningful for the language/script."""
    base_lang = (lang or "").split("-", 1)[0].lower()
    if (lang or "").lower() == "ja-latn":
        return True
    if base_lang in UNSPACED_LANGS:
        return False
    if base_lang in ("", "und") and script.lower() in ("japan", "cjk", "thai"):
        return False
    return True


def _format_span_key(ref_span: str, hyp_span: str) -> str:
    return f"{ref_span}->{hyp_span}"


class _MetricsAccumulator:
    def __init__(self, tracked_spans: tuple[tuple[str, str], ...]) -> None:
        self.tracked_spans = tracked_spans
        self.n_samples = 0
        self.n_predicted = 0
        self.char_edits = 0
        self.ref_chars = 0
        self.word_edits = 0
        self.ref_words = 0
        self.exact_matches = 0
        self.wer_applicable_any = False
        self.span_counts: Counter[tuple[str, str]] = Counter()
        self.tracked_counts: dict[str, int] = {
            _format_span_key(r, h): 0 for r, h in tracked_spans
        }

    def add(
        self,
        *,
        ref_norm: str,
        hyp_norm: str,
        has_pred: bool,
        wer_applicable: bool,
    ) -> None:
        self.n_samples += 1
        if has_pred:
            self.n_predicted += 1
        if wer_applicable:
            self.wer_applicable_any = True

        c_edits = _levenshtein_seq(list(ref_norm), list(hyp_norm))
        self.char_edits += c_edits
        self.ref_chars += len(ref_norm)
        if wer_applicable:
            ref_words_list = ref_norm.split()
            hyp_words_list = hyp_norm.split()
            w_edits = _levenshtein_seq(ref_words_list, hyp_words_list)
            self.word_edits += w_edits
            self.ref_words += len(ref_words_list)
        if ref_norm == hyp_norm:
            self.exact_matches += 1

        spans = extract_span_confusions(ref_norm, hyp_norm)
        for span in spans:
            self.span_counts[span] += 1
            key = _format_span_key(span[0], span[1])
            if key in self.tracked_counts:
                self.tracked_counts[key] += 1

    def to_dict(self) -> dict[str, Any]:
        cer = self.char_edits / max(1, self.ref_chars) if self.ref_chars > 0 else (
            0.0 if self.char_edits == 0 else 1.0
        )
        wer = self.word_edits / max(1, self.ref_words) if self.ref_words > 0 else (
            0.0 if self.word_edits == 0 else 1.0
        )
        top_confusions = [
            {"ref": r, "hyp": h, "count": count}
            for (r, h), count in sorted(
                self.span_counts.items(),
                key=lambda item: (-item[1], item[0][0], item[0][1]),
            )[:20]
        ]
        return {
            "n_samples": self.n_samples,
            "n_predicted": self.n_predicted,
            "cer": round(cer, 4),
            "wer": round(wer, 4),
            "wer_applicable": self.wer_applicable_any,
            "char_edits": self.char_edits,
            "ref_chars": self.ref_chars,
            "word_edits": self.word_edits,
            "ref_words": self.ref_words,
            "exact_matches": self.exact_matches,
            "exact_match_rate": round(self.exact_matches / max(1, self.n_samples), 4),
            "tracked_spans": dict(self.tracked_counts),
            "top_span_confusions": top_confusions,
        }


def evaluate_ocr_samples(
    samples: Sequence[OcrSample],
    predictions: Mapping[str, str],
    *,
    tracked_spans: tuple[tuple[str, str], ...] = DEFAULT_TRACKED_SPANS,
) -> dict[str, Any]:
    """Evaluate OCR predictions against labeled ``OcrSample`` ground truth.

    Keeps splits (``stratified_val``, ``stratified_test``, ``diagnostic_slice``)
    strictly isolated while aggregating per-language and per-script CER/WER with
    explicit numerator/denominator counts and span confusions.
    """
    overall = _MetricsAccumulator(tracked_spans)
    by_lang: dict[str, _MetricsAccumulator] = defaultdict(lambda: _MetricsAccumulator(tracked_spans))
    by_script: dict[str, _MetricsAccumulator] = defaultdict(lambda: _MetricsAccumulator(tracked_spans))
    by_split: dict[str, _MetricsAccumulator] = defaultdict(lambda: _MetricsAccumulator(tracked_spans))
    split_by_lang: dict[str, dict[str, _MetricsAccumulator]] = defaultdict(
        lambda: defaultdict(lambda: _MetricsAccumulator(tracked_spans))
    )
    split_by_script: dict[str, dict[str, _MetricsAccumulator]] = defaultdict(
        lambda: defaultdict(lambda: _MetricsAccumulator(tracked_spans))
    )

    for sample in samples:
        has_pred = sample.sample_id in predictions
        raw_pred = predictions.get(sample.sample_id, "")
        ref_norm = normalize_unicode_eval(sample.gt_text)
        hyp_norm = normalize_unicode_eval(raw_pred)
        wer_ok = is_wer_applicable(sample.lang, sample.script)

        entry_kwargs = {
            "ref_norm": ref_norm,
            "hyp_norm": hyp_norm,
            "has_pred": has_pred,
            "wer_applicable": wer_ok,
        }
        overall.add(**entry_kwargs)
        by_lang[sample.lang].add(**entry_kwargs)
        by_script[sample.script].add(**entry_kwargs)
        by_split[sample.split].add(**entry_kwargs)
        split_by_lang[sample.split][sample.lang].add(**entry_kwargs)
        split_by_script[sample.split][sample.script].add(**entry_kwargs)

    split_report: dict[str, Any] = {}
    for split_name, acc in sorted(by_split.items()):
        split_dict = acc.to_dict()
        split_dict["by_lang"] = {
            lang: lang_acc.to_dict()
            for lang, lang_acc in sorted(split_by_lang[split_name].items())
        }
        split_dict["by_script"] = {
            script: script_acc.to_dict()
            for script, script_acc in sorted(split_by_script[split_name].items())
        }
        split_report[split_name] = split_dict

    return {
        "overall": overall.to_dict(),
        "by_split": split_report,
        "by_lang": {lang: acc.to_dict() for lang, acc in sorted(by_lang.items())},
        "by_script": {script: acc.to_dict() for script, acc in sorted(by_script.items())},
    }


def save_ocr_manifest(samples: Sequence[OcrSample], path: str | Path) -> None:
    """Write OCR evaluation samples to a UTF-8 JSONL manifest file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(sample.to_dict(), ensure_ascii=False)
        for sample in samples
    ]
    content = "\n".join(lines) + ("\n" if lines else "")
    out_path.write_text(content, encoding="utf-8")


def load_ocr_manifest(path: str | Path) -> list[OcrSample]:
    """Load OCR evaluation samples from a UTF-8 JSONL manifest file."""
    in_path = Path(path)
    samples: list[OcrSample] = []
    for raw_line in in_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        samples.append(OcrSample.from_dict(json.loads(stripped)))
    return samples
