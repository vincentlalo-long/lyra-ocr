#!/usr/bin/env python3
"""Compare raw mix, Mid-Side HPSS, and optional Demucs with word-level Whisper.

Run with --outputs-dir to find videos via *.cues.json, or with --videos to
benchmark media directly. Place <video stem>.reference.lrc or .reference.txt
beside the cue sidecar or media to supply a same-edit, native-language reference.
Without a reference file, an unambiguous native-language cue layer is a proxy.
Use --language for bilingual sidecars and supply pre-fetched Demucs weights for
steady-state timings. Run with --help for arguments.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
import re
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from lyra_ocr.audio import asr, extract
from lyra_ocr.eval.ocr_eval import _levenshtein_seq, is_wer_applicable, normalize_unicode_eval
from lyra_ocr.lang import get_language_profile
from lyra_ocr.lyric.models import LyricCue
from lyra_ocr.lyric.ref_models import ReferenceLine, _tokenize, parse_reference_text

MODES = ("raw_mix", "midside_hpss", "demucs")
ASR_UNVOICED_THRESHOLD = 0.20
LINE_START_MAX_DISTANCE_MS = 2500
LINE_START_PREFIX_TOKENS = 3
METRIC_DEFINITIONS = {
    "segment_count": "Number of segments returned by the production ASR engine.",
    "word_count": "Number of ASR word records returned by the engine, regardless of timestamp validity.",
    "asr_duration_coverage": (
        "Union of positive ASR segment spans divided by raw 16 kHz decoded media duration. "
        "Every mode uses the same raw duration and spans are clipped to it. Null if raw duration is unavailable."
    ),
    "vocal_duration_coverage": (
        "Fraction of the union of native cue windows covered by the union of ASR segment spans. "
        "Cue windows are a proxy for vocal activity. Null without cue windows."
    ),
    "asr_unvoiced_rate": (
        f"Fraction of native cue windows scoring below {ASR_UNVOICED_THRESHOLD:.2f} on asr_vocal_gate_score. "
        "Diagnostic for the legacy flag threshold. Null without cues or ASR segments."
    ),
    "cer": "Character edit distance divided by reference characters, excluding spaces after normalization.",
    "wer": (
        "Whitespace-token edit distance divided by reference tokens. CER and WER use Unicode NFC, case folding, "
        "punctuation removal except apostrophes, and the same reference across modes. "
        "Both are null without reference text. WER requires a known, space-tokenized project language. "
        "An external reference file requires an explicit --language for WER. Cue proxies use the cue layer's language."
    ),
    "timing": (
        f"Mean absolute line-start error in ms. Exact opening sequences of up to {LINE_START_PREFIX_TOKENS} tokens "
        f"(character tokens for CJK) match genuine ASR word starts within {LINE_START_MAX_DISTANCE_MS} ms. "
        "An opening sequence must fit within one ASR segment. "
        "Only mutual nearest pairs are scored, with ties omitted. Shared line counts and error use the same "
        "reference lines matched by every successful mode. "
        "Matched and eligible line counts show coverage. Null without reference or cue timestamps."
    ),
    "wall_time_seconds": (
        "Extraction/separation plus ASR model load and transcription in a fresh process. Excludes process "
        "startup, Whisper weight download, and scoring. A first Demucs run may include weight download."
    ),
    "extraction_seconds": "Wall time to decode audio and separate vocals for the selected mode.",
    "asr_seconds": "Wall time for ASR model loading and transcription using the same settings in each mode.",
    "peak_rss_mib": "Worker peak resident memory in MiB for this mode (Linux/macOS). Excludes child processes.",
    "peak_child_rss_mib": (
        "Largest peak resident memory among reaped worker subprocesses (e.g. FFmpeg or Demucs) on Linux. "
        "Separate from worker RSS. Neither field measures concurrent total process-tree memory or GPU memory."
    ),
}


@dataclass
class VideoCase:
    video: Path
    cues_path: Path | None
    cues: list[LyricCue]


def _load_case(cues_path: Path, video: Path | None = None, outputs_dir: Path | None = None) -> VideoCase:
    data = json.loads(cues_path.read_text(encoding="utf-8"))
    if video is None:
        if not data.get("video_path"):
            raise ValueError(f"No video_path in {cues_path}")
        path = Path(data["video_path"])
        candidates = [path, cues_path.parent / path, cues_path.parent / path.name]
        if outputs_dir is not None:
            candidates.extend([outputs_dir / path, outputs_dir / "downloads" / path.name])
        video = next((candidate for candidate in candidates if candidate.is_file()), path)
    return VideoCase(video.resolve(), cues_path, [LyricCue.from_dict(cue) for cue in data.get("cues", [])])


def _native_cues(cues: list[LyricCue], language: str | None) -> tuple[str | None, list[LyricCue]]:
    cue_languages = {cue.lang.lower() for cue in cues} - {"", "und", "und-latn"}
    base_languages = {code.removesuffix("-latn") for code in cue_languages}
    if language is None and len(base_languages) == 1:
        candidate = next(iter(base_languages))
        if candidate in cue_languages:
            language = candidate
    eligible = [cue for cue in cues if cue.lang.lower() == language and cue.text]
    if not eligible:
        return language, []
    layer_id = Counter(cue.layer_id for cue in eligible).most_common(1)[0][0]
    return language, sorted((cue for cue in eligible if cue.layer_id == layer_id), key=lambda cue: cue.start_ms)


def _get_reference(case: VideoCase, cues: list[LyricCue]) -> tuple[list[ReferenceLine], str | None, Path | None]:
    stems = [case.video.with_suffix("")]
    if case.cues_path is not None:
        stems.insert(0, case.cues_path.with_name(case.cues_path.name.removesuffix(".cues.json")))
    for stem in stems:
        for extension in (".reference.lrc", ".reference.txt"):
            path = stem.with_name(stem.name + extension)
            if path.is_file():
                text = path.read_text(encoding="utf-8-sig")
                text = re.sub(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>", "", text)
                lines = parse_reference_text(text)
                if lines and all(line.start_ms is not None for line in lines):
                    lines.sort(key=lambda line: line.start_ms)
                return lines, "reference_file", path
    if cues:
        return [ReferenceLine(cue.text, cue.start_ms, cue.end_ms) for cue in cues], "cues_proxy", case.cues_path
    return [], None, None


def _normalize(text: str) -> str:
    return normalize_unicode_eval(text.replace("’", "'"), preserve_chars="'")


def _unique_nearest(candidates: list[tuple[int, int]]) -> tuple[int, int] | None:
    ordered = sorted(candidates)
    if not ordered or (len(ordered) > 1 and ordered[0][0] == ordered[1][0]):
        return None
    return ordered[0]


def _line_start_errors(lines: list[ReferenceLine], segments: list[asr.ASRSegment]) -> tuple[int, dict[int, int]]:
    """Match reference line onsets to genuine word starts using text and proximity."""
    onsets: list[tuple[int, list[str]]] = []
    for segment in segments:
        segment_tokens: list[str] = []
        word_starts: list[tuple[int, int]] = []
        for word in sorted(segment.words, key=lambda word: word.start_ms):
            tokens = _tokenize(_normalize(word.word))
            if tokens and 0 <= word.start_ms < word.end_ms:
                word_starts.append((word.start_ms, len(segment_tokens)))
            segment_tokens.extend(tokens)
        for start_ms, token_index in word_starts:
            onsets.append((start_ms, segment_tokens[token_index : token_index + LINE_START_PREFIX_TOKENS]))
    onsets.sort(key=lambda onset: onset[0])
    onset_times = [start_ms for start_ms, _ in onsets]

    eligible = 0
    nearest_onsets: dict[int, tuple[int, int]] = {}
    lines_by_onset: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for line_index, line in enumerate(lines):
        prefix = _tokenize(_normalize(line.text))[:LINE_START_PREFIX_TOKENS]
        if not prefix or line.start_ms is None:
            continue
        eligible += 1
        first = bisect_left(onset_times, line.start_ms - LINE_START_MAX_DISTANCE_MS)
        last = bisect_right(onset_times, line.start_ms + LINE_START_MAX_DISTANCE_MS)
        candidates = []
        for word_index in range(first, last):
            start_ms, hyp_prefix = onsets[word_index]
            if hyp_prefix[:len(prefix)] == prefix:
                distance = abs(start_ms - line.start_ms)
                candidates.append((distance, word_index))
                lines_by_onset[word_index].append((distance, line_index))
        closest = _unique_nearest(candidates)
        if closest is not None:
            nearest_onsets[line_index] = closest

    errors = {
        line_index: distance
        for line_index, (distance, word_index) in nearest_onsets.items()
        if _unique_nearest(lines_by_onset[word_index]) == (distance, line_index)
    }
    return eligible, errors


def _union(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _score(
    transcript: asr.ASRTranscript, duration_ms: int | None, cues: list[LyricCue],
    lines: list[ReferenceLine], reference_language: str | None,
) -> dict:
    segments = sorted(transcript.segments, key=lambda segment: segment.start_ms)
    asr_spans = _union([
        (max(0, segment.start_ms), min(segment.end_ms, duration_ms) if duration_ms else segment.end_ms)
        for segment in segments
    ])
    cue_spans = _union([(cue.start_ms, cue.end_ms) for cue in cues])
    cue_duration_ms = sum(end - start for start, end in cue_spans)
    overlap_ms = sum(
        max(0, min(cue_end, asr_end) - max(cue_start, asr_start))
        for cue_start, cue_end in cue_spans for asr_start, asr_end in asr_spans
    )
    ref = _normalize(" ".join(line.text for line in lines))
    hyp = _normalize(" ".join(segment.text for segment in segments))
    ref_chars, hyp_chars = ref.replace(" ", ""), hyp.replace(" ", "")
    ref_words, hyp_words = ref.split(), hyp.split()
    profile = get_language_profile(reference_language or "und")
    wer_applicable = profile.whisper_lang is not None and not profile.is_cjk_unspaced and is_wer_applicable(profile.code)
    unvoiced_rate = None
    if cues and segments:
        unvoiced_count = sum(asr.asr_vocal_gate_score(cue, transcript) < ASR_UNVOICED_THRESHOLD for cue in cues)
        unvoiced_rate = unvoiced_count / len(cues)
    return {
        "language": transcript.language,
        "segment_count": len(segments),
        "word_count": sum(len(segment.words) for segment in segments),
        "asr_duration_coverage": sum(end - start for start, end in asr_spans) / duration_ms if duration_ms else None,
        "vocal_duration_coverage": overlap_ms / cue_duration_ms if cue_duration_ms else None,
        "asr_unvoiced_rate": unvoiced_rate,
        "cer": _levenshtein_seq(ref_chars, hyp_chars) / len(ref_chars) if ref_chars else None,
        "wer": _levenshtein_seq(ref_words, hyp_words) / len(ref_words) if ref_words and wer_applicable else None,
    }


def _peak_memory() -> dict:
    worker_peak = child_peak = None
    if sys.platform in ("linux", "darwin"):
        import resource

        unit_mib = 1024 if sys.platform == "linux" else 1024 * 1024
        worker_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit_mib
        if sys.platform == "linux":
            child_peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / unit_mib or None
    return {"peak_rss_mib": worker_peak, "peak_child_rss_mib": child_peak}


def _run_mode(video: Path, mode: str, model: str, language: str | None) -> tuple[dict, asr.ASRTranscript | None]:
    start = perf_counter()
    if mode == "raw_mix":
        audio = extract.extract_audio_16k(video)
    elif mode == "midside_hpss":
        audio = extract.extract_midside_vocals_16k(video)
    else:
        with TemporaryDirectory() as cache_dir:
            stem = extract.separate_vocals_demucs(video, cache_dir)
            audio = extract.extract_audio_16k(stem) if stem is not None else None

    extracted_at = perf_counter()
    extraction_seconds = extracted_at - start
    if audio is None or audio.size == 0:
        return {"status": "error", "reason": "audio extraction unavailable", "extraction_seconds": extraction_seconds}, None

    transcript = asr.transcribe_audio_words(audio, language=language, model_size=model, cache_dir=None)
    end = perf_counter()
    result = {
        "audio_duration_ms": round(audio.size / 16),
        "extraction_seconds": extraction_seconds,
        "asr_seconds": end - extracted_at,
        "wall_time_seconds": end - start,
        **_peak_memory(),
    }
    if transcript is None:
        return {**result, "status": "error", "reason": "ASR transcription unavailable"}, None
    return {**result, "status": "ok"}, transcript


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--outputs-dir", type=Path, help="Find media from *.cues.json under this directory")
    source.add_argument("--videos", type=Path, nargs="+", help="Media paths with optional neighboring cue sidecars")
    parser.add_argument("--out-json", type=Path, required=True, help="Write comparison and metric definitions to this path")
    parser.add_argument("--model", default="small", help="Faster-Whisper model name or local model directory")
    parser.add_argument("--language", help="Known sung language shared by inputs (e.g. en or ja)")
    args = parser.parse_args(argv)
    language_override = args.language.strip().lower() if args.language else None
    if language_override and language_override.endswith("-latn"):
        parser.error("--language must be a sung language code")
    if language_override == "auto":
        language_override = None

    try:
        if args.outputs_dir is not None:
            cases = [_load_case(path, outputs_dir=args.outputs_dir) for path in sorted(args.outputs_dir.rglob("*.cues.json"))]
        else:
            cases = []
            for path in args.videos:
                sidecar = path.with_suffix(".cues.json")
                cases.append(_load_case(sidecar, video=path) if sidecar.is_file() else VideoCase(path.resolve(), None, []))
        if not cases:
            parser.error("No *.cues.json found under --outputs-dir")
        demucs_available = importlib.util.find_spec("demucs") is not None
        if not demucs_available:
            print("demucs: skipped (not installed)")

        model_path = Path(args.model)
        if not model_path.is_dir():
            from faster_whisper.utils import download_model

            model_path = Path(download_model(args.model))
        model = str(model_path.resolve())
    except (ImportError, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    report = {
        "model": args.model,
        "model_path": model,
        "metric_definitions": METRIC_DEFINITIONS,
        "method": (
            "Identical model and requested language for all modes per video. Auto detection can vary when no "
            "language is set. Each mode runs sequentially in a fresh worker with audio and ASR caches disabled. "
            "Cue metrics use one native-language layer. Use --language for multilingual inputs. Reference files "
            "supply text and any literal line timestamps. Existing cues may include OCR and prior ASR timing. "
            "Each mode runs once per video in the listed order with operating-system file caches left in place."
        ),
        "videos": [],
    }
    had_error = False
    for case in cases:
        language, native_cues = _native_cues(case.cues, language_override)
        windows = [cue for cue in native_cues if 0 <= cue.start_ms < cue.end_ms]
        lines, reference_kind, reference_path = _get_reference(case, native_cues)
        reference_language = None
        if lines:
            reference_language = language_override if reference_kind == "reference_file" else language
        print(str(case.video))
        modes: dict[str, dict] = {}
        line_start_errors: dict[str, dict[int, int]] = {}
        raw_duration_ms = None
        for mode in MODES:
            if mode == "demucs" and not demucs_available:
                modes[mode] = {"status": "skipped", "reason": "not installed"}
                continue
            try:
                with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
                    result, transcript = pool.submit(_run_mode, case.video, mode, model, language).result()
            except Exception as exc:
                result, transcript = {"status": "error", "reason": str(exc)}, None
            if mode == "raw_mix":
                raw_duration_ms = result.get("audio_duration_ms")
            if transcript is not None:
                result.update(_score(transcript, raw_duration_ms, windows, lines, reference_language))
                eligible, errors = _line_start_errors(lines, transcript.segments)
                result["timing"] = None
                if eligible:
                    line_start_errors[mode] = errors
                    result["timing"] = {
                        "eligible_lines": eligible,
                        "matched_lines": len(errors),
                        "line_start_mae_ms": mean(errors.values()) if errors else None,
                    }
            else:
                had_error = True
            modes[mode] = result
            print(f"  {mode}: {result['status']}" + (f" ({result['reason']})" if "reason" in result else ""))
        if len(line_start_errors) > 1:
            shared_lines = set.intersection(*(set(errors) for errors in line_start_errors.values()))
            for mode, errors in line_start_errors.items():
                modes[mode]["timing"].update({
                    "shared_matched_lines": len(shared_lines),
                    "shared_line_start_mae_ms": mean(errors[line] for line in shared_lines) if shared_lines else None,
                })
        report["videos"].append({
            "video": str(case.video),
            "requested_language": language or "auto",
            "cue_path": str(case.cues_path) if case.cues_path else None,
            "cue_window_count": len(windows),
            "reference_kind": reference_kind,
            "reference_language": reference_language,
            "reference_path": str(reference_path) if reference_path else None,
            "modes": modes,
        })

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Report written to {args.out_json}")
    return int(had_error)


if __name__ == "__main__":
    raise SystemExit(main())
