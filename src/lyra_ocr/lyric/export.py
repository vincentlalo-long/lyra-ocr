from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path
from typing import Any

from lyra_ocr.lang import vote_layer_lang
from lyra_ocr.lyric.grouping import consolidate_language_layers
from lyra_ocr.lyric.models import LyricCue, LrcMetadata

_WORD_CHAR_RE = re.compile(r"[\w\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", re.UNICODE)


def _is_valid_int(val: object) -> bool:
    return isinstance(val, Integral) and not isinstance(val, bool)


def format_enhanced_line(
    text: str,
    words: list[dict[str, Any]],
    *,
    min_start_ms: int = 0,
) -> str | None:
    """Attach <mm:ss.xx> tags onto verbatim text spans without injecting spaces.

    Returns None when words are empty, have invalid timings (start_ms >= end_ms),
    or do not sequentially match the lexical content of text.
    """
    cleaned_text = text.replace("\r", " ").replace("\n", " ").strip()
    if not cleaned_text or not words:
        return None

    parts: list[str] = []
    pos = 0
    prev_w_start = -1

    for w in words:
        if not isinstance(w, Mapping):
            return None
        w_text = str(w.get("word", "")).strip()
        if not w_text:
            return None
        w_start = w.get("start_ms")
        w_end = w.get("end_ms")
        if not (_is_valid_int(w_start) and _is_valid_int(w_end)):
            return None
        w_start_i = int(w_start)
        w_end_i = int(w_end)
        if w_start_i < 0 or w_start_i >= w_end_i or w_start_i < prev_w_start:
            return None
        prev_w_start = w_start_i

        w_len = len(w_text)
        w_low = w_text.lower()
        match_pos = -1
        scan = pos
        while scan + w_len <= len(cleaned_text):
            cand = cleaned_text[scan : scan + w_len]
            if cand == w_text or cand.lower() == w_low:
                match_pos = scan
                break
            if _WORD_CHAR_RE.match(cleaned_text[scan]):
                return None
            scan += 1
        if match_pos < 0:
            return None

        if match_pos > pos:
            parts.append(cleaned_text[pos:match_pos])
        tag_ms = max(min_start_ms, w_start_i)
        parts.append(f"{format_enhanced_tag(tag_ms)}{cleaned_text[match_pos : match_pos + w_len]}")
        pos = match_pos + w_len

    tail = cleaned_text[pos:]
    if tail:
        if _WORD_CHAR_RE.search(tail):
            return None
        parts.append(tail)

    return "".join(parts)


def cue_words_match_text(text: str, words: list[dict[str, Any]]) -> bool:
    """Return True iff words have valid positive timings and match text verbatim."""
    return format_enhanced_line(text, words) is not None



def format_lrc_timestamp(ms: int) -> str:
    cs = max(0, int(round(ms / 10.0)))
    minutes = cs // 6000
    rem = cs % 6000
    seconds = rem // 100
    centi = rem % 100
    return f"[{minutes:02d}:{seconds:02d}.{centi:02d}]"


def format_enhanced_tag(ms: int) -> str:
    return format_lrc_timestamp(ms).replace("[", "<").replace("]", ">")


def _sanitize_tag_value(val: str) -> str:
    cleaned = val.replace("[", " ").replace("]", " ")
    return re.sub(r"[\x00-\x1f\x7f]", "", cleaned)


def write_lrc(
    out_path: str | Path,
    cues: list[LyricCue],
    metadata: LrcMetadata,
    *,
    enhanced: bool = False,
) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    header_lines: list[str] = []
    if metadata.title.strip():
        header_lines.append(f"[ti:{_sanitize_tag_value(metadata.title)}]")
    if metadata.artist.strip():
        header_lines.append(f"[ar:{_sanitize_tag_value(metadata.artist)}]")
    if metadata.album.strip():
        header_lines.append(f"[al:{_sanitize_tag_value(metadata.album)}]")
    if metadata.by.strip():
        header_lines.append(f"[by:{_sanitize_tag_value(metadata.by)}]")
    header_lines.append(f"[offset:{metadata.offset_ms}]")

    # Sort cues by (start_ms, y_center)
    sorted_cues = sorted(cues, key=lambda c: (c.start_ms, c.y_center))

    cue_lines: list[str] = []
    seen: set[tuple[int, str]] = set()
    prev_start_ms = 0

    for cue in sorted_cues:
        cleaned_text = cue.text.replace("\r", " ").replace("\n", " ").strip()
        if not cleaned_text:
            continue

        # Monotonic timestamp: ensure start_ms does not decrease
        current_start_ms = max(cue.start_ms, prev_start_ms)
        prev_start_ms = current_start_ms

        cs = max(0, int(round(current_start_ms / 10.0)))
        key = (cs, cleaned_text)
        if key in seen:
            continue
        seen.add(key)

        line_content = cleaned_text
        if enhanced and cue.words and cue.words_fit_span():
            formatted = format_enhanced_line(cleaned_text, cue.words, min_start_ms=current_start_ms)
            if formatted is not None:
                line_content = formatted

        cue_lines.append(f"{format_lrc_timestamp(current_start_ms)}{line_content}")

    content = "\n".join(header_lines + cue_lines) + "\n"
    out.write_text(content, encoding="utf-8")


def _layer_priority_key(
    lang: str,
    n_cues: int,
    preferred_lang: str = "auto",
    max_cues: int = 0,
) -> tuple[int, int, int, str]:
    """Sort key for choosing primary layer. Lower tuple is higher priority:

    If preferred_lang not in ("", "auto"):
        Priority 0: lang == preferred_lang
        Priority 1: other known languages (lang != "und")
        Priority 2: 'und'

    When preferred_lang == "auto":
        Priority 0: Any known language (lang != "und") whose n_cues >= 0.7 * max_cues
        Priority 1: Other known languages with fewer cues
        Priority 2: 'und'

    Tie-breaker across all tiers: (-n_cues, 0 if lang not in ("en", "und") else 1, lang)
    """
    effective_max = max(max_cues, n_cues, 1)
    lang_pref = 0 if lang not in ("en", "und") else 1

    if preferred_lang not in ("", "auto"):
        tier = 0 if lang == preferred_lang else (1 if lang != "und" else 2)
        return (tier, -n_cues, lang_pref, lang)

    # preferred_lang == "auto"
    if lang != "und" and n_cues >= 0.7 * effective_max:
        tier = 0
    elif lang != "und":
        tier = 1
    else:
        tier = 2

    return (tier, -n_cues, lang_pref, lang)


def _prepare_export_cues(cues: list[LyricCue]) -> list[LyricCue]:
    """Filter empty lines and duplicate (centisecond, text) entries so .lrc and .cues.json counts match."""
    sorted_cues = sorted(cues, key=lambda c: (c.start_ms, c.y_center))
    out: list[LyricCue] = []
    seen: set[tuple[int, str]] = set()
    prev_start_ms = 0
    for cue in sorted_cues:
        cleaned_text = cue.text.replace("\r", " ").replace("\n", " ").strip()
        if not cleaned_text:
            continue
        current_start_ms = max(cue.start_ms, prev_start_ms)
        prev_start_ms = current_start_ms
        cs = max(0, int(round(current_start_ms / 10.0)))
        key = (cs, cleaned_text)
        if key in seen:
            continue
        seen.add(key)
        out.append(cue)
    return out


def write_lrc_layers(
    out_path: str | Path,
    cues: list[LyricCue],
    metadata: LrcMetadata,
    *,
    enhanced: bool = False,
    preferred_lang: str = "auto",
    consolidate: bool = True,
) -> dict[str, Any]:
    """Write name.lrc (primary) + name.<lang>.lrc per lyric layer.

    Returns:
    {
        "primary": {"lang": ..., "path": ...},
        "layers": [{"layer_id": ..., "lang": ..., "path": ..., "n_cues": ...}],
        "cues": [...],  # exact consolidated/filtered cue list exported
    }
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not cues:
        write_lrc(out, [], metadata, enhanced=enhanced)
        return {
            "primary": {"lang": "und", "path": str(out)},
            "layers": [
                {
                    "layer_id": 0,
                    "lang": "und",
                    "path": str(out),
                    "n_cues": 0,
                }
            ],
            "cues": [],
        }

    if consolidate:
        cues = consolidate_language_layers(cues)

    # Group cues by layer_id
    by_layer: dict[Any, list[LyricCue]] = defaultdict(list)
    for c in cues:
        by_layer[c.layer_id].append(c)

    # Filter out trivial/ghost layers when major lyric layers exist
    dropped_ghost_cues: list[LyricCue] = []
    max_cues_in_layer = max(len(c) for c in by_layer.values()) if by_layer else 0
    if max_cues_in_layer >= 8:
        significant_layers = {
            lid: lcues
            for lid, lcues in by_layer.items()
            if len(lcues) >= 4 or len(lcues) >= 0.15 * max_cues_in_layer
        }
        if significant_layers:
            for lid, lcues in by_layer.items():
                if lid not in significant_layers:
                    dropped_ghost_cues.extend(lcues)
            by_layer = significant_layers

    # If only 1 layer, write single name.lrc without .<lang>.lrc
    if len(by_layer) <= 1:
        single_layer_id = next(iter(by_layer)) if by_layer else 0
        single_cues = _prepare_export_cues(list(by_layer[single_layer_id])) if by_layer else []
        single_lang = vote_layer_lang([c.lang for c in single_cues if c.lang]) or "und"
        write_lrc(out, single_cues, metadata, enhanced=enhanced)
        return {
            "primary": {"lang": single_lang, "path": str(out)},
            "layers": [
                {
                    "layer_id": single_layer_id if single_layer_id is not None else 0,
                    "lang": single_lang,
                    "path": str(out),
                    "n_cues": len(single_cues),
                }
            ],
            "cues": single_cues,
            "dropped_cues": dropped_ghost_cues,
        }

    # Consolidate by language so each language produces exactly 1 .<lang>.lrc file (no -2, -3 suffixes)
    by_lang_cues: dict[str, list[LyricCue]] = defaultdict(list)
    lang_to_layer_id: dict[str, Any] = {}
    for lid in sorted(by_layer.keys(), key=lambda x: (0, x) if isinstance(x, int) else (1, str(x))):
        lcues = by_layer[lid]
        llang = vote_layer_lang([c.lang for c in lcues if c.lang]) or "und"
        if llang not in lang_to_layer_id:
            lang_to_layer_id[llang] = lid
        target_lid = lang_to_layer_id[llang]
        for c in lcues:
            c.layer_id = target_lid
        by_lang_cues[llang].extend(lcues)

    layer_items: list[dict[str, Any]] = []
    for llang, raw_lcues in by_lang_cues.items():
        lcues = _prepare_export_cues(raw_lcues)
        layer_file = out.parent / f"{out.stem}.{llang}.lrc"
        write_lrc(layer_file, lcues, metadata, enhanced=enhanced)
        layer_items.append({
            "layer_id": lang_to_layer_id[llang],
            "lang": llang,
            "path": str(layer_file),
            "n_cues": len(lcues),
            "cues": lcues,
        })

    # 2. Select primary layer according to priority
    max_layer_cues = max((it["n_cues"] for it in layer_items), default=0)
    sorted_by_priority = sorted(
        layer_items,
        key=lambda it: _layer_priority_key(
            it["lang"],
            it["n_cues"],
            preferred_lang=preferred_lang,
            max_cues=max_layer_cues,
        ),
    )
    primary_layer = sorted_by_priority[0]

    # 3. Write primary name.lrc
    write_lrc(out, primary_layer["cues"], metadata, enhanced=enhanced)

    exported_cues = sorted(
        [c for it in layer_items for c in it["cues"]],
        key=lambda c: (c.start_ms, c.end_ms),
    )

    return {
        "primary": {"lang": primary_layer["lang"], "path": str(out)},
        "layers": [
            {
                "layer_id": it["layer_id"],
                "lang": it["lang"],
                "path": it["path"],
                "n_cues": it["n_cues"],
            }
            for it in layer_items
        ],
        "cues": exported_cues,
        "dropped_cues": dropped_ghost_cues,
    }


def write_cues_json(
    out_path: str | Path,
    cues: list[LyricCue],
    metadata: LrcMetadata,
    *,
    video_id: str,
    video_path: str,
    duration_ms: int,
    tracker: str,
    skipped: list[dict[str, Any]],
    options: dict[str, Any] | None = None,
    has_labels: bool = False,
    reference_source: str = "",
    n_reference_matches: int = 0,
    n_reference_gap_fills: int = 0,
    reference_warnings: list[str] | None = None,
    layers: list[dict[str, Any]] | None = None,
    primary_lang: str = "",
    enhanced: bool | None = None,
    preferred_lang: str | None = None,
) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    eff_options = dict(options or {})
    if enhanced is not None:
        eff_options["enhanced"] = bool(enhanced)
    elif "enhanced" in eff_options:
        enhanced = bool(eff_options["enhanced"])
    else:
        enhanced = False

    data = {
        "video_id": video_id,
        "video_path": video_path,
        "duration_ms": duration_ms,
        "tracker": tracker,
        "enhanced": bool(enhanced),
        "options": eff_options,
        "has_labels": has_labels,

        "reference_source": reference_source,
        "n_reference_matches": n_reference_matches,
        "n_reference_gap_fills": n_reference_gap_fills,
        "reference_warnings": reference_warnings or [],
        "primary_lang": primary_lang,
        "layers": layers or [],
        "metadata": {
            "title": metadata.title,
            "artist": metadata.artist,
            "album": metadata.album,
            "by": metadata.by,
            "offset_ms": metadata.offset_ms,
        },
        "n_cues": len(cues),
        "n_skipped": len(skipped),
        "review_required": sum(1 for c in cues if c.review_required),
        "cues": [c.to_dict() for c in cues],
        "skipped": skipped,
    }
    if preferred_lang is not None:
        data["preferred_lang"] = preferred_lang

    def _json_default(obj: Any) -> Any:
        if hasattr(obj, "item"):
            return obj.item()
        return str(obj)

    out.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")

