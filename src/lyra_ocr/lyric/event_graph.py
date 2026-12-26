"""Position-invariant multilingual lockstep event graph for lyric verification.

Verifies subtitle/lyric tracks independently of screen position (left, center,
right, mid-screen, dual-vocal harmony) by identifying temporally synchronized
multilingual translation stacks backed by active singing vocals, while rejecting
simultaneous credit/cast walls, persistent watermarks, and unvoiced cards.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from lyra_ocr.audio.vad import vocal_active_ratio
from lyra_ocr.classify import (
    BLOCKED_RESCUE_QA_FLAGS,
    is_boundary_distractor_text,
    is_credit_or_staff_text,
    matches_supplementary_keyword,
)
from lyra_ocr.config import (
    DEFAULT_CLASSIFICATION_THRESHOLDS,
    DEFAULT_LAYER_DISCOVERY_THRESHOLDS,
)
from lyra_ocr.lang import detect_line_lang, romaji_score
from lyra_ocr.lang_lm import _classify_non_latin_script, compute_script_stats
from lyra_ocr.layers import (
    _count_distinct_texts,
    _script_family,
    detect_credit_wall_indices,
    is_in_recurring_lyric_band,
)
from lyra_ocr.track import string_similarity

_CJK_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_CREDIT_CARD_HEADER_RE = re.compile(
    r"(?:[オォ][ー一][プフブ]ニングテーマ|エンディングテーマ|主題歌|^\s*(?:CAST|STAFF)\s*$)",
    re.IGNORECASE,
)

_CJK_LANGS: frozenset[str] = frozenset({"ja", "zh", "ko"})
_UNKNOWN_LANGS: frozenset[str] = frozenset({"", "und", "und-Latn"})


@dataclass
class MultilingualEventVerification:
    """Result of position-invariant multilingual lockstep verification."""

    verified_track_ids: set[str] = field(default_factory=set)
    lang_overrides: dict[str, str] = field(default_factory=dict)
    n_events: int = 0


def _track_dominant_text(track: dict[str, Any]) -> str:
    features = track.get("features") or {}
    if isinstance(features, dict):
        dom = str(features.get("dominant_text") or "").strip()
        if dom:
            return dom
    for seg in track.get("segments") or []:
        if isinstance(seg, dict) and str(seg.get("text") or "").strip():
            return str(seg["text"]).strip()
    for occ in track.get("occurrences") or []:
        if isinstance(occ, dict):
            txt = str(occ.get("text_norm") or occ.get("text_raw") or "").strip()
            if txt:
                return txt
    return ""


def _effective_track_lang(text: str, layer_lang: str, line_lang: str) -> tuple[str, bool]:
    """Return ``(effective_lang, is_script_mismatch)`` for a track.

    Uses ratio-gated script classification from ``lang_lm`` so a single stray
    OCR glyph cannot flip a Latin line to CJK, while preventing pure-Latin
    tracks in a CJK Y-band from inheriting a CJK layer language.
    """
    stats = compute_script_stats(text)
    non_latin = _classify_non_latin_script(stats)

    if non_latin in ("ja", "zh"):
        if layer_lang in ("ja", "zh"):
            return layer_lang, False
        if non_latin == "ja":
            return "ja", False
        return (line_lang if line_lang in ("ja", "zh") else "ja"), False

    if non_latin == "ko":
        return "ko", False

    if non_latin is None and stats.latin > 0:
        if layer_lang in _CJK_LANGS:
            # Pure Latin text placed in a CJK spatial cluster: resolve by text itself
            if line_lang not in _UNKNOWN_LANGS and line_lang not in _CJK_LANGS:
                return line_lang, True
            if romaji_score(text) >= 0.45:
                return "ja-Latn", True
            return "en", True
        if layer_lang not in _UNKNOWN_LANGS:
            return layer_lang, False
        if line_lang not in _UNKNOWN_LANGS:
            return line_lang, False
        if romaji_score(text) >= 0.50:
            return "ja-Latn", False
        return "und-Latn", False

    return (layer_lang if layer_lang not in _UNKNOWN_LANGS else line_lang), False


def _is_short_ui_token(text: str) -> bool:
    """Return True for 1-word Latin or <=3-char CJK UI labels (e.g. 'Amadeus', '着信中')."""
    s = (text or "").strip()
    if not s:
        return True
    if _CJK_SCRIPT_RE.search(s):
        return len(re.sub(r"\s+", "", s)) <= 3
    return len(re.findall(r"[A-Za-z0-9']+", s)) <= 1


def _matches_metadata_entity(text: str, entity: str) -> bool:
    """Return True when ``text`` is an artist/channel name card (e.g. ``fripSide``)."""
    t = re.sub(r"[\W_]+", "", (text or "").lower())
    e = re.sub(r"[\W_]+", "", (entity or "").lower())
    if len(t) < 4 or len(e) < 4:
        return False
    return t == e or string_similarity(t, e) >= 0.85


def _detect_static_overlay_ids(nodes: list[dict[str, Any]]) -> set[str]:
    """Identify tracks belonging to repetitive static watermark/logo bands (e.g. 'Project')."""
    by_group: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        lid = node["features"].get("layer_id")
        key = ("lid", lid) if lid is not None else ("xy", round(node["cy"] * 20), round(node["cx"] * 10))
        by_group[key].append(node)

    flagged: set[str] = set()
    cfg = DEFAULT_LAYER_DISCOVERY_THRESHOLDS
    for grp in by_group.values():
        if len(grp) < cfg.overlay_min_tracks:
            continue
        if all(n["features"].get("layer_kind") == "lyric" for n in grp):
            continue
        texts = [n["text"] for n in grp if n["text"]]
        if not texts:
            continue
        n_distinct = _count_distinct_texts(texts, sim_threshold=cfg.text_similarity_threshold)
        if n_distinct <= cfg.overlay_max_distinct_texts or (
            len(grp) >= cfg.lyric_min_tracks
            and (n_distinct / len(grp)) < cfg.lyric_min_distinct_ratio
        ):
            for n in grp:
                flagged.add(n["tid"])
    return flagged


def _temporal_lockstep(
    a: dict[str, Any],
    b: dict[str, Any],
    *,
    min_lockstep_dur_ms: int = 600,
) -> bool:
    """Return True when two tracks are temporally synchronized subtitle counterparts."""
    a_start, a_end = a["start_ms"], a["end_ms"]
    b_start, b_end = b["start_ms"], b["end_ms"]
    ov = min(a_end, b_end) - max(a_start, b_start)
    if ov <= 0:
        return False
    a_dur = max(1, a_end - a_start)
    b_dur = max(1, b_end - b_start)
    min_dur = min(a_dur, b_dur)
    max_dur = max(a_dur, b_dur)
    union = a_dur + b_dur - ov
    iou = ov / union if union > 0 else 0.0
    if iou >= 0.55 and min_dur >= min_lockstep_dur_ms:
        return True
    # Allow a sustained multi-segment container track (e.g. 1 combined 2-line translation track)
    # tightly containing a sustained counterpart line with aligned onset or offset.
    if (
        min_dur >= 1200
        and (min_dur / max_dur) >= 0.35
        and (ov / min_dur) >= 0.75
        and (abs(a_start - b_start) <= 1500 or abs(a_end - b_end) <= 1500)
    ):
        return True
    return False


def _spatial_coherence(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Return True when two tracks belong to a coherent subtitle stack anywhere on screen."""
    y_diff = abs(a["cy"] - b["cy"])
    # Case 1: Compact vertical stack sharing a true typographic alignment axis:
    # - left-aligned stack (both centers left of midpoint, matching x1)
    # - right-aligned stack (both centers right of midpoint, matching x2)
    # - center-aligned stack (matching cx)
    left_aligned = a["cx"] < 0.45 and b["cx"] < 0.45 and abs(a["x1"] - b["x1"]) <= 0.04
    right_aligned = a["cx"] > 0.55 and b["cx"] > 0.55 and abs(a["x2"] - b["x2"]) <= 0.04
    center_aligned = abs(a["cx"] - b["cx"]) <= 0.08
    if y_diff <= 0.25 and (left_aligned or right_aligned or center_aligned):
        return True
    # Case 2: Centered top-margin <-> bottom-margin split-band parallel subtitles
    # (e.g. top Kanji at y<=0.22 + bottom English/Romaji at y>=0.75).
    is_top_bottom_pair = (a["cy"] <= 0.22 and b["cy"] >= 0.75) or (b["cy"] <= 0.22 and a["cy"] >= 0.75)
    if (
        is_top_bottom_pair
        and abs(a["cx"] - b["cx"]) <= 0.08
        and 0.38 <= a["cx"] <= 0.62
        and 0.38 <= b["cx"] <= 0.62
    ):
        return True
    return False


def verify_multilingual_lyric_events(
    tracks: list[dict[str, Any]],
    *,
    frame_width: int = 1280,
    frame_height: int = 720,
    duration_ms: int = 0,
    vocal_profile: Any = None,
    human_labels: dict[str, dict[str, Any]] | None = None,
    title: str = "",
    artist: str = "",
    channel: str = "",
    sample_interval_ms: int = 0,
) -> MultilingualEventVerification:
    """Identify tracks verified by cross-language temporal lockstep + vocal activity.

    Works regardless of whether lyrics are left-aligned, right-aligned, centered,
    mid-screen, or split into simultaneous dual-vocal harmony blocks.
    """
    if not tracks:
        return MultilingualEventVerification()

    eff_w = max(1, int(frame_width or 1280))
    eff_h = max(1, int(frame_height or 720))
    eff_dur = max(0, int(duration_ms or 0))
    h_labels = human_labels or {}
    single_pad = (
        min(300, max(100, sample_interval_ms // 2))
        if sample_interval_ms > 0
        else 300
    )
    min_non_lyric_dur = (
        min(600, max(250, int(round(sample_interval_ms * 0.6))))
        if sample_interval_ms > 0
        else 600
    )

    # 1. Extract lightweight spatial/temporal/text nodes for all tracks (needed for credit-wall check)
    all_nodes: list[dict[str, Any]] = []
    for tr in tracks:
        if not isinstance(tr, dict):
            continue
        tid = str(tr.get("track_id", ""))
        if not tid:
            continue
        start_ms = int(tr.get("start_ms") or 0)
        end_ms = int(tr.get("end_ms") or start_ms)
        if end_ms <= start_ms:
            end_ms = start_ms + single_pad
        text = _track_dominant_text(tr)
        features = tr.get("features") or {}
        if not isinstance(features, dict):
            features = {}

        bbox = tr.get("bbox")
        has_bbox = isinstance(bbox, list) and len(bbox) >= 4 and bbox[2] > bbox[0]
        mc = features.get("mean_centroid")
        if isinstance(mc, (list, tuple)) and len(mc) >= 2:
            cx, cy = float(mc[0]), float(mc[1])
        elif has_bbox:
            cx = float((bbox[0] + bbox[2]) / 2.0) / eff_w
            cy = float((bbox[1] + bbox[3]) / 2.0) / eff_h
        else:
            cx, cy = 0.5, 0.5
        if has_bbox:
            x1 = max(0.0, min(1.0, float(bbox[0]) / eff_w))
            x2 = max(0.0, min(1.0, float(bbox[2]) / eff_w))
        else:
            x1, x2 = cx, cx

        all_nodes.append({
            "tid": tid,
            "track": tr,
            "features": features,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "dur_ms": end_ms - start_ms,
            "x1": x1,
            "cx": cx,
            "x2": x2,
            "cy": cy,
            "text": text,
            "script_family": _script_family(text),
        })

    layer_cfg = DEFAULT_LAYER_DISCOVERY_THRESHOLDS
    credit_wall_ids = {
        all_nodes[i]["tid"]
        for i in detect_credit_wall_indices(all_nodes, layer_cfg)
    }
    static_overlay_ids = _detect_static_overlay_ids(all_nodes)

    # Identify explicit credit/staff label nodes and exclude same-row value counterparts
    # (e.g. "作詞・作曲・編曲" on the left + composer name on the same row to its right).
    explicit_credit_nodes = [
        node
        for node in all_nodes
        if is_credit_or_staff_text(node["text"])
        or _matches_metadata_entity(node["text"], artist)
        or _matches_metadata_entity(node["text"], channel)
    ]
    credit_row_partner_ids: set[str] = set()
    for cnode in explicit_credit_nodes:
        c_start, c_end = cnode["start_ms"], cnode["end_ms"]
        c_dur = max(1, c_end - c_start)
        is_card_header = bool(_CREDIT_CARD_HEADER_RE.search(cnode["text"]))
        for other in all_nodes:
            if other["tid"] == cnode["tid"]:
                continue
            y_diff = abs(other["cy"] - cnode["cy"])
            same_row = y_diff <= 0.03
            stacked_card_row = (
                is_card_header
                and y_diff <= 0.18
                and abs(other["cx"] - cnode["cx"]) <= 0.12
            )
            if not (same_row or stacked_card_row):
                continue
            ov = min(c_end, other["end_ms"]) - max(c_start, other["start_ms"])
            if ov <= 0:
                continue
            union = c_dur + other["dur_ms"] - ov
            min_iou = 0.70 if stacked_card_row and not same_row else 0.50
            if union > 0 and (ov / union) >= min_iou:
                credit_row_partner_ids.add(other["tid"])

    # 2. Filter to eligible lyric candidate nodes
    recurring_band_ids = {
        all_nodes[i]["tid"]
        for i in range(len(all_nodes))
        if is_in_recurring_lyric_band(i, all_nodes, layer_cfg)
    }
    candidates: list[dict[str, Any]] = []
    for node in all_nodes:
        tid = node["tid"]
        tr = node["track"]
        features = node["features"]
        text = node["text"]

        if (
            tid in credit_wall_ids
            or tid in static_overlay_ids
            or tid in credit_row_partner_ids
        ):
            continue

        # Reject ultra-short single-frame flashes (scene text / wipe glitches) when not already lyric
        raw_dur = int(tr.get("end_ms") or 0) - int(tr.get("start_ms") or 0)
        n_occ = len(tr.get("occurrences") or [])
        if tr.get("label") != "lyric" and (
            (n_occ == 1 and raw_dur <= 0) or raw_dur < min_non_lyric_dur
        ):
            continue

        # Respect human labels
        h = h_labels.get(tid) or {}
        if isinstance(h, dict):
            if h.get("tracking_error"):
                continue
            if h.get("human_decision") == "reject" or h.get("human_label") == "non_lyric":
                continue

        qa_flags = set(tr.get("qa_flags") or [])
        if qa_flags & BLOCKED_RESCUE_QA_FLAGS:
            continue

        compact = re.sub(r"\s+", "", text)
        if len(compact) < 2 or not re.search(r"[^\W\d_]", compact, re.UNICODE):
            continue

        # Reject persistent overlays / logos / long static credits
        if node["dur_ms"] >= 35_000:
            continue
        if eff_dur > 0 and (node["dur_ms"] / eff_dur) >= 0.30:
            continue

        # Reject explicit credit/distractor/metadata-entity text
        if is_credit_or_staff_text(text):
            continue
        if _matches_metadata_entity(text, artist) or _matches_metadata_entity(text, channel):
            continue
        in_lyric_layer = features.get("layer_kind") == "lyric"
        cls_cfg = DEFAULT_CLASSIFICATION_THRESHOLDS
        in_boundary = False
        if eff_dur > 0:
            s_ratio = node["start_ms"] / eff_dur
            e_ratio = node["end_ms"] / eff_dur
            in_boundary = (
                s_ratio <= cls_cfg.intro_signoff_window_ratio
                or s_ratio >= (1.0 - cls_cfg.outro_signoff_window_ratio)
                or e_ratio >= (1.0 - cls_cfg.outro_signoff_window_ratio)
            )
        if in_boundary:
            if is_boundary_distractor_text(
                text,
                title=title,
                artist=artist,
                channel=channel,
                in_lyric_layer=in_lyric_layer,
            ):
                continue
        elif matches_supplementary_keyword(
            text,
            in_lyric_layer=in_lyric_layer,
            in_boundary_window=False,
        ) is not None:
            continue

        # Reject unvoiced tracks when vocal activity profile is available
        vr: float | None = None
        if vocal_profile is not None:
            vr = float(vocal_active_ratio(vocal_profile, node["start_ms"], node["end_ms"]))
            if vr < 0.15:
                continue

        layer_lang = str(features.get("lang") or "").strip()
        line_lang = detect_line_lang(text)
        eff_lang, is_script_mismatch = _effective_track_lang(text, layer_lang, line_lang)
        if eff_lang in _UNKNOWN_LANGS:
            continue

        node["layer_lang"] = layer_lang
        node["eff_lang"] = eff_lang
        node["is_script_mismatch"] = is_script_mismatch
        node["vocal_ratio"] = vr
        candidates.append(node)

    if len(candidates) < 2:
        return MultilingualEventVerification()

    # 3. Build multilingual lockstep graph (Union-Find connected components)
    n = len(candidates)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    # Sort by start_ms for efficient sweep-line pruning
    candidates.sort(key=lambda c: (c["start_ms"], c["end_ms"]))
    for i in range(n):
        a = candidates[i]
        for j in range(i + 1, n):
            b = candidates[j]
            if b["start_ms"] >= a["end_ms"]:
                break
            if a["eff_lang"] == b["eff_lang"]:
                continue
            if _temporal_lockstep(a, b, min_lockstep_dur_ms=min_non_lyric_dur) and _spatial_coherence(a, b):
                union(i, j)

    components: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, node in enumerate(candidates):
        components[find(idx)].append(node)

    # 4. Verify components (>=2 distinct languages + vocal/lyric confirmation)
    result = MultilingualEventVerification()
    for comp in components.values():
        langs = {node["eff_lang"] for node in comp}
        if len(langs) < 2:
            continue

        has_confirmed_lyric_layer_member = any(
            node["features"].get("layer_kind") == "lyric"
            and node["track"].get("label") == "lyric"
            and node["track"].get("decision") == "accept"
            for node in comp
        )
        has_recurring_or_lyric_anchor = has_confirmed_lyric_layer_member or any(
            node["tid"] in recurring_band_ids for node in comp
        )
        # Pure-Kanji Japanese staff/UI text often detects as 'zh' while Kana detects as 'ja';
        # reject isolated overlay/sparse ja+zh-only pairs with no recurring lyric anchor.
        if langs == {"ja", "zh"} and not has_recurring_or_lyric_anchor:
            continue
        # Reject isolated in-scene UI pairs where every member is a single short token
        # (e.g. phone screen 'Amadeus' + '着信中') with no confirmed lyric layer anchor.
        if not has_confirmed_lyric_layer_member and all(_is_short_ui_token(node["text"]) for node in comp):
            continue

        if vocal_profile is not None:
            mean_vr = sum(node["vocal_ratio"] for node in comp) / len(comp)
            if mean_vr < 0.22:
                continue
        else:
            # Without audio, require at least one member already accepted as lyric
            # or belonging to a discovered lyric layer to avoid promoting overlays.
            has_lyric_anchor = any(
                (
                    node["track"].get("label") == "lyric"
                    and node["track"].get("decision") == "accept"
                )
                or node["features"].get("layer_kind") == "lyric"
                for node in comp
            )
            if not has_lyric_anchor:
                continue

        result.n_events += 1
        for node in comp:
            # In audio-less mode, leave single non_lyric/review gaps inside an already
            # confirmed lyric layer for cross-layer audit recovery (preserving audit QA flags).
            if (
                vocal_profile is None
                and node["features"].get("layer_kind") == "lyric"
                and node["track"].get("label") != "lyric"
            ):
                continue
            result.verified_track_ids.add(node["tid"])
            if (
                node["is_script_mismatch"]
                and node["layer_lang"] in langs
                and node["eff_lang"] != node["layer_lang"]
            ):
                result.lang_overrides[node["tid"]] = node["eff_lang"]

    return result
