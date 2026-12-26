"""Global Min-Cost Multicut ILP cue grouping using SciPy HiGHS (``scipy.optimize.milp``).

Replaces order-dependent multi-pass greedy grouping (dedupe -> horizontal join ->
multiline wrap -> re-dedupe) and 107-word stopword heuristics with a permutation-invariant
global combinatorial optimization:
1. Partition temporally adjacent/overlapping cues per layer into connected components
   (recursively chunking components with ``|V| > max_component_size`` at widest gaps).
2. Extract scale-invariant ``em``-normalized geometric, temporal, textual, and optional
   CIELAB color features per pair and compute calibrated 4-class probabilities
   ``(p_same, p_wrap, p_dual, p_distinct)`` via a compact log-odds model (zero stopword lists).
3. Solve the exact Min-Cost Multicut ILP (triangle-inequality polytope) via HiGHS with
   exact cutting-plane verification for larger components.
4. Decode each optimal cluster into a merged duplicate medoid, horizontally joined line,
   or vertically concatenated wrap line while preserving dual-vocal tracks cleanly.
"""

from __future__ import annotations

import math
import re
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from lyra_ocr.classify import is_credit_or_staff_text
from lyra_ocr.config import DEFAULT_GROUPING_THRESHOLDS, GroupingThresholds
from lyra_ocr.layers import _script_family
from lyra_ocr.lyric.grouping import (
    _bbox_horizontally_contained,
    _is_cjk_heavy,
    _is_compact_affix,
    _is_crossfade_blend,
    _is_distinct_high_conf_line_change,
    _is_parenthesized_harmony,
    _is_single_frame_substring_fade,
    _is_unspaced_cjk_cue,
    _merge_cue_words,
    _single_frame_max_dur_ms,
)
from lyra_ocr.lyric.layer_consolidation import _cue_sort_key, _track_sort_key
from lyra_ocr.lyric.models import LyricCue, _word_timing_fits_span
from lyra_ocr.ml_layers import ColorDescriptor, lab_color_distance
from lyra_ocr.track import bbox_iou, string_similarity

_TERMINAL_PUNCTUATION = (".", "!", "?", "。", "！", "？")
_CONT_PUNCTUATION = (",", "、", "-", "–", "—", ";", ":")


@dataclass(frozen=True)
class MulticutGroupingConfig:
    """Configuration for HiGHS Min-Cost Multicut ILP cue grouping."""

    max_component_gap_ms: int = 2500
    max_component_size: int = 22
    direct_triangle_max_nodes: int = 10
    max_cutting_plane_iters: int = 20
    weight_clip: float = 12.0
    same_y_band_em: float = 0.65
    wrap_dy_em_min: float = 0.55
    wrap_dy_em_max: float = 3.50
    horiz_split_max_gap_em: float = 0.70
    dual_color_de_min: float = 32.0
    dual_disjoint_dx_em_min: float = 3.00
    default_h_norm: float = 0.045
    default_cadence_ms: float = 2500.0


DEFAULT_MULTICUT_CONFIG = MulticutGroupingConfig()


@dataclass
class MulticutStats:
    """Diagnostic timing and solver statistics from a multicut grouping pass."""

    n_input_cues: int = 0
    n_output_cues: int = 0
    n_components: int = 0
    max_component_size: int = 0
    n_ilp_solves: int = 0
    solver_time_ms: float = 0.0
    total_time_ms: float = 0.0


@dataclass(frozen=True)
class PairwiseEdgeProbs:
    """Calibrated 4-class pairwise relation probabilities and signed multicut edge weight."""

    p_same: float
    p_wrap: float
    p_dual: float
    p_distinct: float
    edge_weight: float  # log((p_same + p_wrap) / (p_dual + p_distinct)); >0 prefers JOIN
    is_horiz_split: bool = False
    primary_guided_split: bool = False


def _canonical_cue_key(cue: LyricCue) -> tuple[Any, ...]:
    """Deterministic key independent of input list permutation."""
    tids = tuple(sorted((str(t) for t in cue.source_track_ids)))
    sids = tuple(sorted((str(s) for s in cue.source_segment_ids)))
    bb = tuple(int(x) for x in cue.bbox[:4]) if isinstance(cue.bbox, list) and len(cue.bbox) >= 4 else ()
    return (
        int(cue.start_ms),
        int(cue.end_ms),
        round(float(cue.y_center), 5),
        round(float(cue.x_center), 5),
        bb,
        cue.text,
        cue.raw_text,
        tids,
        sids,
    )


def _cue_box_metrics(cue: LyricCue, default_h_norm: float) -> dict[str, float]:
    """Extract normalized/pixel-consistent geometry for a cue."""
    has_bbox = (
        isinstance(cue.bbox, list)
        and len(cue.bbox) >= 4
        and cue.bbox[2] > cue.bbox[0]
        and cue.bbox[3] > cue.bbox[1]
    )
    if has_bbox:
        x1, y1, x2, y2 = (float(cue.bbox[k]) for k in range(4))
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        return {
            "has_bbox": 1.0,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "w": w,
            "h": h,
            "cx": cx,
            "cy": cy,
        }
    h = max(0.01, default_h_norm)
    w = max(0.05, h * max(2.0, 0.5 * len((cue.text or "").strip())))
    cx = float(cue.x_center)
    cy = float(cue.y_center)
    return {
        "has_bbox": 0.0,
        "x1": cx - 0.5 * w,
        "y1": cy - 0.5 * h,
        "x2": cx + 0.5 * w,
        "y2": cy + 0.5 * h,
        "w": w,
        "h": h,
        "cx": cx,
        "cy": cy,
    }


def _cue_color(
    cue: LyricCue,
    color_by_track: Mapping[Any, ColorDescriptor | tuple[float, float, float]] | None,
) -> ColorDescriptor | tuple[float, float, float] | None:
    if not color_by_track:
        return None
    for tid in cue.source_track_ids:
        if tid in color_by_track:
            return color_by_track[tid]
        st = str(tid)
        if st in color_by_track:
            return color_by_track[st]
    return None


def _softmax4(z0: float, z1: float, z2: float, z3: float) -> tuple[float, float, float, float]:
    m = max(z0, z1, z2, z3)
    e0 = math.exp(max(-60.0, z0 - m))
    e1 = math.exp(max(-60.0, z1 - m))
    e2 = math.exp(max(-60.0, z2 - m))
    e3 = math.exp(max(-60.0, z3 - m))
    s = e0 + e1 + e2 + e3
    return (e0 / s, e1 / s, e2 / s, e3 / s)


def _primary_overlapping_for_pair(
    a: LyricCue,
    b: LyricCue,
    t_start: int,
    t_end: int,
    primary_layer_cues: Sequence[LyricCue] | None,
    primary_lids: set[Any],
) -> list[LyricCue]:
    """Return same-voice primary-layer cues overlapping ``[t_start, t_end]`` for a secondary pair."""
    if not primary_layer_cues:
        return []
    if a.layer_id is not None and a.layer_id in primary_lids:
        return []
    pair_is_paren = _is_parenthesized_harmony(a.text) and _is_parenthesized_harmony(b.text)
    span_dur = max(1, t_end - t_start)
    overlapping: list[LyricCue] = []
    for pc in primary_layer_cues:
        # Never count a backing parenthesized harmony cue in the primary layer against
        # a non-parenthesized lead wrap pair (or vice versa).
        if _is_parenthesized_harmony(pc.text) != pair_is_paren:
            continue
        ov = min(pc.end_ms, t_end) - max(pc.start_ms, t_start)
        if ov > 0 and (ov >= 0.4 * max(1, pc.end_ms - pc.start_ms) or ov >= 0.4 * span_dur):
            overlapping.append(pc)
    overlapping.sort(key=lambda c: (c.start_ms, c.end_ms))
    return overlapping


def _cues_are_dual_vocal_pair(p1: LyricCue, p2: LyricCue) -> bool:
    """Return True if two cues are simultaneous distinct voices (harmony or disjoint X)."""
    if _is_parenthesized_harmony(p1.text) != _is_parenthesized_harmony(p2.text):
        return True
    ov = min(p1.end_ms, p2.end_ms) - max(p1.start_ms, p2.start_ms)
    if ov <= 0:
        return False
    min_d = max(1, min(p1.end_ms - p1.start_ms, p2.end_ms - p2.start_ms))
    if (ov / min_d) < 0.40:
        return False
    if len(p1.bbox) >= 4 and len(p2.bbox) >= 4:
        x_ov = min(p1.bbox[2], p2.bbox[2]) - max(p1.bbox[0], p2.bbox[0])
        if x_ov <= 0 and abs(p1.x_center - p2.x_center) >= 0.30:
            return True
    return abs(p1.x_center - p2.x_center) >= 0.35


def _count_primary_overlapping(
    a: LyricCue,
    b: LyricCue,
    t_start: int,
    t_end: int,
    primary_layer_cues: Sequence[LyricCue] | None,
    primary_lids: set[Any],
) -> int | None:
    """Count same-voice sequential primary-layer cues overlapping a simultaneous secondary pair."""
    if not primary_layer_cues:
        return None
    if a.layer_id is not None and a.layer_id in primary_lids:
        return None
    overlapping = _primary_overlapping_for_pair(a, b, t_start, t_end, primary_layer_cues, primary_lids)
    # If the 2 overlapping primary cues are themselves a simultaneous dual-vocal pair
    # rather than 2 sequential lines, do not force a split on a wrapped single voice.
    if len(overlapping) == 2 and _cues_are_dual_vocal_pair(overlapping[0], overlapping[1]):
        return 1
    return len(overlapping)


def _suffix_prefix_overlap(a: str, b: str, min_overlap: int = 5) -> int:
    """Return longest exact overlap length where suffix of ``a`` equals prefix of ``b``."""
    max_k = min(len(a), len(b))
    for k in range(max_k, min_overlap - 1, -1):
        if a.endswith(b[:k]):
            return k
    return 0


def _shared_affix_ratio(a: str, b: str) -> tuple[int, float]:
    """Return (max shared prefix/suffix length, ratio to shorter string)."""
    if not a or not b:
        return 0, 0.0
    lim = min(len(a), len(b))
    pref = 0
    while pref < lim and a[pref] == b[pref]:
        pref += 1
    suff = 0
    while suff < lim and a[-1 - suff] == b[-1 - suff]:
        suff += 1
    best = max(pref, suff)
    return best, best / lim


def compute_pairwise_edge_probs(
    cue_a: LyricCue,
    cue_b: LyricCue,
    *,
    median_cadence_ms: float = 2500.0,
    sample_interval_ms: int = 0,
    asr_transcript: Any = None,
    primary_layer_cues: Sequence[LyricCue] | None = None,
    primary_lids: set[Any] | None = None,
    color_by_track: Mapping[Any, ColorDescriptor | tuple[float, float, float]] | None = None,
    cfg: GroupingThresholds = DEFAULT_GROUPING_THRESHOLDS,
    mcfg: MulticutGroupingConfig = DEFAULT_MULTICUT_CONFIG,
) -> PairwiseEdgeProbs:
    """Compute symmetric, scale-invariant pairwise class probabilities and multicut weight."""
    # Canonical chronological ordering inside the pair guarantees strict symmetry.
    if _canonical_cue_key(cue_a) <= _canonical_cue_key(cue_b):
        a, b = cue_a, cue_b
    else:
        a, b = cue_b, cue_a

    # Temporal features
    dur_a = max(1, int(a.end_ms) - int(a.start_ms))
    dur_b = max(1, int(b.end_ms) - int(b.start_ms))
    min_dur = min(dur_a, dur_b)
    max_dur = max(dur_a, dur_b)
    ov_ms = min(int(a.end_ms), int(b.end_ms)) - max(int(a.start_ms), int(b.start_ms))
    union_ms = max(1, dur_a + dur_b - max(0, ov_ms))
    time_iou = max(0.0, ov_ms / union_ms) if ov_ms > 0 else 0.0
    time_contain = max(0.0, ov_ms / min_dur) if ov_ms > 0 else 0.0
    gap_ms = max(0, int(b.start_ms) - int(a.end_ms)) if ov_ms <= 0 else -ov_ms
    pos_gap_ms = max(0, gap_ms)
    cadence = max(600.0, float(median_cadence_ms))
    gap_norm = pos_gap_ms / cadence
    start_delta = abs(int(a.start_ms) - int(b.start_ms))
    end_delta = abs(int(a.end_ms) - int(b.end_ms))

    # Scale-invariant em-normalized spatial features
    ma = _cue_box_metrics(a, mcfg.default_h_norm)
    mb = _cue_box_metrics(b, mcfg.default_h_norm)
    both_bbox = bool(ma["has_bbox"] and mb["has_bbox"])
    if both_bbox:
        h_em = math.sqrt(max(1.0, ma["h"]) * max(1.0, mb["h"]))
        dy_em = abs(ma["cy"] - mb["cy"]) / h_em
        x_ov = min(ma["x2"], mb["x2"]) - max(ma["x1"], mb["x1"])
        x_gap = max(0.0, max(ma["x1"], mb["x1"]) - min(ma["x2"], mb["x2"]))
        dx_gap_em = x_gap / h_em
        dx_edge_em = min(
            abs(ma["x1"] - mb["x1"]),
            abs(ma["cx"] - mb["cx"]),
            abs(ma["x2"] - mb["x2"]),
        ) / h_em
        x_ov_ratio = max(0.0, x_ov / max(1.0, min(ma["w"], mb["w"])))
        height_ratio = min(ma["h"], mb["h"]) / max(ma["h"], mb["h"])
        biou = bbox_iou(a.bbox, b.bbox)
    else:
        h_em = max(0.01, mcfg.default_h_norm)
        dy_em = abs(float(a.y_center) - float(b.y_center)) / h_em
        dx_norm = abs(float(a.x_center) - float(b.x_center))
        dx_gap_em = max(0.0, dx_norm - 0.12) / h_em
        dx_edge_em = dx_norm / h_em
        x_ov_ratio = max(0.0, 1.0 - dx_norm / 0.25)
        height_ratio = 1.0
        biou = 0.0

    # Color separation (0 when unavailable)
    color_de = lab_color_distance(_cue_color(a, color_by_track), _cue_color(b, color_by_track))

    # Textual & script features (zero language-specific word lists)
    ta = (a.text or "").strip()
    tb = (b.text or "").strip()
    a_compact = re.sub(r"\s+", "", ta.lower())
    b_compact = re.sub(r"\s+", "", tb.lower())
    shorter_c, longer_c = (
        (a_compact, b_compact) if len(a_compact) <= len(b_compact) else (b_compact, a_compact)
    )
    shorter_cue, longer_cue = (a, b) if len(a_compact) <= len(b_compact) else (b, a)

    text_sim = string_similarity(ta, tb) if (ta and tb) else 0.0
    fam_a = _script_family(ta)
    fam_b = _script_family(tb)
    same_script = (fam_a == fam_b) or fam_a == "other" or fam_b == "other"

    single_frame_max_dur = _single_frame_max_dur_ms(sample_interval_ms)
    eff_fade_gap = (
        max(cfg.fade_max_gap_ms, int(round(sample_interval_ms * 1.25)))
        if sample_interval_ms > 0
        else cfg.fade_max_gap_ms
    )
    is_single_frame = min_dur <= single_frame_max_dur
    is_fade_dur = min_dur <= cfg.fade_max_dur_ms

    is_affix = _is_compact_affix(a_compact, b_compact)
    is_sub_fade = is_single_frame and _is_single_frame_substring_fade(shorter_c, longer_c)
    is_blend_fade = is_single_frame and _is_crossfade_blend(a_compact, b_compact)
    horiz_contained = (
        both_bbox and _bbox_horizontally_contained(shorter_cue.bbox, longer_cue.bbox)
    )
    # Language-agnostic sliding-karaoke sweep-in: 1-frame left window whose tail overlaps the
    # head of the immediately following sustained line on the exact same baseline.
    sp_ov = _suffix_prefix_overlap(a_compact, b_compact, min_overlap=5) if (a_compact and b_compact) else 0
    is_sweep_overlap = (
        dy_em <= mcfg.same_y_band_em
        and pos_gap_ms <= max(eff_fade_gap, 1500)
        and is_single_frame
        and len(shorter_c) >= 6
        and sp_ov >= max(5, int(math.ceil(0.40 * len(shorter_c))))
    )
    # Language-agnostic sliding-karaoke wipe-out remnant: a shorter cue horizontally contained
    # inside a longer cue on the same baseline sharing >=70% exact prefix/suffix (>=8 chars).
    best_affix_len, best_affix_ratio = _shared_affix_ratio(a_compact, b_compact)
    is_contained_wipe_remnant = (
        dy_em <= mcfg.same_y_band_em
        and pos_gap_ms <= max(eff_fade_gap, 1500)
        and horiz_contained
        and len(shorter_c) >= 8
        and len(shorter_c) <= 0.85 * len(longer_c)
        and best_affix_len >= 8
        and best_affix_ratio >= 0.70
    )
    # Language-agnostic single-frame wipe-in/wipe-out affix remnant.
    # Tight 2+ chars on the exact same baseline, or 4+ chars across slightly shifted consolidated rows.
    min_affix_len = 2 if dy_em <= mcfg.same_y_band_em else 4
    is_short_fade_affix = (
        is_single_frame
        and dy_em <= 1.50
        and pos_gap_ms <= max(eff_fade_gap, 1500)
        and len(shorter_c) >= min_affix_len
        and len(longer_c) >= max(4, 2 * len(shorter_c))
        and (longer_c.endswith(shorter_c) or longer_c.startswith(shorter_c))
        and (
            (not both_bbox)
            or x_ov_ratio > 0.0
            or horiz_contained
        )
    )
    is_substring = bool(
        is_affix or is_sub_fade or is_short_fade_affix or is_sweep_overlap or is_contained_wipe_remnant
    )
    same_track = bool(set(a.source_track_ids) & set(b.source_track_ids))

    distinct_high_conf = (
        not is_contained_wipe_remnant
        and _is_distinct_high_conf_line_change(
            a, b, min_dur=min_dur, sample_interval_ms=sample_interval_ms
        )
    )

    # Dual-vocal structural signal (parenthesized harmony, horizontally disjoint sustained voices, or distinct color)
    paren_mismatch = _is_parenthesized_harmony(ta) != _is_parenthesized_harmony(tb)
    horiz_disjoint_sustained = (
        min_dur >= 1000
        and time_contain >= 0.35
        and (
            (both_bbox and x_ov_ratio <= 0.0 and (dx_gap_em >= mcfg.dual_disjoint_dx_em_min or abs(a.x_center - b.x_center) >= 0.28))
            or ((not both_bbox) and abs(a.x_center - b.x_center) >= 0.30)
        )
    )
    # Color-coded dual-vocal distinction applies ONLY to simultaneous sustained voices
    # (never to a 1-frame non-overlapping fade-in/fade-out fragment over a changing background).
    color_dual = (
        min_dur >= 1000
        and time_contain >= 0.35
        and color_de >= mcfg.dual_color_de_min
    )
    is_dual_signal = bool(paren_mismatch or horiz_disjoint_sustained or color_dual)

    # Same-Y horizontal split fragment signal (DBNet splitting one wide line into left+right boxes)
    is_horiz_split = False
    if (
        both_bbox
        and not is_dual_signal
        and not is_credit_or_staff_text(ta)
        and not is_credit_or_staff_text(tb)
        and time_contain >= 0.50
        and dy_em <= mcfg.same_y_band_em
        and height_ratio >= 0.65
        and x_ov_ratio <= 0.25
        and dx_gap_em <= mcfg.horiz_split_max_gap_em
        and bool(a_compact and b_compact)
        and not is_affix
        and text_sim < 0.85
    ):
        y_ov = min(ma["y2"], mb["y2"]) - max(ma["y1"], mb["y1"])
        if y_ov >= 0.50 * min(ma["h"], mb["h"]):
            is_horiz_split = True

    # ASR new-prefix onset guard for positive gaps (keeps consecutive repeated lines separate)
    asr_new_onset = False
    if asr_transcript is not None and pos_gap_ms > 0 and not is_single_frame:
        cue_lang = a.lang if a.lang == b.lang else ""
        try:
            from lyra_ocr.audio.asr import asr_has_new_prefix_onset

            asr_new_onset = bool(
                asr_has_new_prefix_onset(
                    b.text,
                    b.start_ms,
                    asr_transcript,
                    cue_lang=cue_lang,
                    first_start_ms=a.start_ms,
                )
            )
        except Exception:
            asr_new_onset = False

    # Purely structural/typographic wrap signal (ZERO stopword lists!)
    top, bot = (a, b) if (a.y_center, a.start_ms) <= (b.y_center, b.start_ms) else (b, a)
    top_t = (top.text or "").strip()
    bot_t = (bot.text or "").strip()
    top_core = top_t.rstrip("\"'”’)]}»」』】 ")
    top_ends_terminal = bool(
        top_t.endswith(_TERMINAL_PUNCTUATION) or (top_core and top_core.endswith(_TERMINAL_PUNCTUATION))
    )
    top_ends_cont_punct = bool(top_t.endswith(_CONT_PUNCTUATION))
    bot_starts_lower = bool(bot_t and bot_t[0].islower())

    combined_text = f"{top_t} {bot_t}".strip()
    wrap_lang = top.lang if top.lang and top.lang != "und" else bot.lang
    is_unspaced = _is_unspaced_cjk_cue(wrap_lang, combined_text)
    if is_unspaced:
        top_units = len(re.sub(r"\s+", "", top_t))
        bot_units = len(re.sub(r"\s+", "", bot_t))
        comb_units = top_units + bot_units
        short_len_ok = comb_units <= cfg.short_wrap_max_cjk_chars
        cont_len_ok = comb_units <= cfg.continuation_wrap_max_cjk_chars
        spillover_ok = bot_units <= cfg.continuation_spillover_max_words or (
            top_units > 0 and (bot_units / top_units) <= 0.35
        )
    else:
        top_units = len(top_t.split())
        bot_units = len(bot_t.split())
        comb_units = top_units + bot_units
        short_len_ok = comb_units <= cfg.short_wrap_max_words
        cont_len_ok = comb_units <= cfg.continuation_wrap_max_words
        spillover_ok = bot_units <= cfg.continuation_spillover_max_words or (
            len(top_t) > 0 and (len(bot_t) / len(top_t)) <= 0.35
        )

    span_dur_ms = max(0, max(a.end_ms, b.end_ms) - min(a.start_ms, b.start_ms))
    structural_continuation = (
        not top_ends_terminal
        and (spillover_ok or top_ends_cont_punct or bot_starts_lower)
        and start_delta <= cfg.continuation_wrap_start_delta_ms
        and end_delta <= cfg.continuation_wrap_end_delta_ms
        and span_dur_ms <= cfg.continuation_wrap_max_dur_ms
        and cont_len_ok
    )
    short_wrap_fit = (
        not top_ends_terminal
        and start_delta <= cfg.simultaneous_start_delta_ms
        and span_dur_ms <= cfg.short_wrap_max_dur_ms
        and short_len_ok
    )
    # Punctuation-signaled continuation wrap can also bridge a brief <=600ms visual stagger
    # (e.g., top line ending with comma ','/'、' followed immediately by lowercase continuation).
    short_gap_punct_wrap = (
        top_ends_cont_punct
        and not top_ends_terminal
        and (bot_starts_lower or is_unspaced)
        and pos_gap_ms <= 600
        and start_delta <= cfg.continuation_wrap_start_delta_ms
        and span_dur_ms <= cfg.continuation_wrap_max_dur_ms
        and cont_len_ok
    )
    wrap_geom_ok = (
        same_script
        and not is_dual_signal
        and mcfg.wrap_dy_em_min <= dy_em <= mcfg.wrap_dy_em_max
        and height_ratio >= 0.65
        and (x_ov_ratio >= 0.15 or dx_edge_em <= 2.2)
        and (time_iou >= 0.50 or short_gap_punct_wrap)
        and text_sim < 0.75
        and not is_substring
        and bool(top_t and bot_t)
    )

    primary_ov_count = (
        _count_primary_overlapping(
            a,
            b,
            min(a.start_ms, b.start_ms),
            max(a.end_ms, b.end_ms),
            primary_layer_cues,
            primary_lids or set(),
        )
        if (wrap_geom_ok and time_iou >= 0.50 and start_delta <= 500 and end_delta <= 500)
        else None
    )
    primary_guided_merge = primary_ov_count == 1
    primary_guided_split = primary_ov_count == 2

    # --- Compact calibrated 4-class linear log-odds model ---
    z_distinct = 1.60
    z_same = -4.20
    z_wrap = -5.40
    z_dual = -6.00

    # 1. Same-line duplicate / fade / horizontal split logits
    same_y_close = dy_em <= 1.25 or biou >= cfg.dedupe_min_bbox_iou or is_short_fade_affix
    if same_y_close and same_script and not is_dual_signal:
        if is_horiz_split:
            z_same += 9.00
        else:
            # High text similarity duplicate
            if text_sim >= cfg.dedupe_text_similarity:
                z_same += 7.50
            elif text_sim >= 0.80 and (is_affix or is_fade_dur or time_contain >= 0.50):
                z_same += 6.20
            elif text_sim >= cfg.fade_strong_similarity and is_fade_dur and dy_em <= mcfg.same_y_band_em:
                z_same += 5.40
            elif text_sim >= cfg.fade_min_similarity and is_fade_dur and dy_em <= mcfg.same_y_band_em:
                z_same += 2.60

            # Substring / affix / crossfade / sliding-karaoke fade-transition evidence
            if is_short_fade_affix or is_sweep_overlap or is_contained_wipe_remnant:
                z_same += 7.40
            elif dy_em <= mcfg.same_y_band_em:
                if is_sub_fade or (is_affix and (is_fade_dur or horiz_contained)):
                    z_same += 7.20
                elif is_blend_fade:
                    z_same += 6.20
                elif (
                    time_contain >= cfg.same_y_min_containment
                    and x_ov_ratio > 0.0
                    and (is_single_frame or text_sim >= 0.55)
                ):
                    z_same += 5.50

            # Temporal proximity bonus/penalty
            if ov_ms > 0:
                z_same += 1.80 * time_contain
            elif pos_gap_ms <= eff_fade_gap:
                z_same += 1.20
            elif pos_gap_ms <= cfg.merge_split_max_gap_ms and text_sim >= cfg.dedupe_text_similarity:
                z_same += 0.60
            elif same_track and text_sim >= cfg.dedupe_text_similarity and gap_norm <= 2.5:
                z_same += 0.50
            else:
                z_same -= 2.50 * min(gap_norm, 3.0)

            # Anti-false-positive guards
            # High-confidence distinct consecutive line guard applies only to same-baseline
            # sequential lines (never to vertically stacked simultaneous wrap pairs).
            if distinct_high_conf and not wrap_geom_ok:
                z_same -= 9.50
                z_distinct += 4.00
            if asr_new_onset and not is_single_frame:
                z_same -= 8.00
                z_distinct += 3.00
            if dy_em > mcfg.same_y_band_em and text_sim < cfg.dedupe_text_similarity and not is_short_fade_affix:
                z_same -= 4.50
    else:
        z_same -= 6.00

    # 2. Wrap-merge logits (purely typographic + structural + optional primary-layer guidance)
    if wrap_geom_ok:
        if primary_guided_merge:
            z_wrap += 10.50
        elif primary_guided_split:
            z_wrap -= 5.00
            z_distinct += 5.50
        else:
            if structural_continuation or short_gap_punct_wrap:
                z_wrap += 8.40
            elif short_wrap_fit:
                z_wrap += 7.80
            else:
                # Simultaneous stacked independent lines (e.g. stanza or long non-continuation)
                z_distinct += 3.00
            if top_ends_terminal:
                z_wrap -= 6.00
                z_distinct += 2.50

    # 3. Dual-vocal preservation logits
    if paren_mismatch:
        z_dual += 12.50
    if horiz_disjoint_sustained:
        z_dual += 11.50
    if color_dual:
        z_dual += 11.00

    # 4. Distinct-line reinforcement
    if not same_script:
        z_distinct += 6.00
    if dy_em > mcfg.wrap_dy_em_max:
        z_distinct += 4.00
    if pos_gap_ms > eff_fade_gap and text_sim < 0.75:
        z_distinct += 2.50

    p_same, p_wrap, p_dual, p_distinct = _softmax4(z_same, z_wrap, z_dual, z_distinct)
    p_join = min(1.0 - 1e-5, max(1e-5, p_same + p_wrap))
    w_e = max(-mcfg.weight_clip, min(mcfg.weight_clip, math.log(p_join / (1.0 - p_join))))

    # Sparse correlation-clustering invariant: when at least one cue is a single-frame
    # fade fragment and the pair is non-adjacent beyond the local adjacency window
    # (e.g. a lead-in fade and tail-out fade bracketing a 4s full line), emit a neutral
    # absent edge (0.0) so distant single-frame fades do not block merging with the
    # intervening full line, while sustained distinct lines retain full repulsion.
    eff_adj_gap = max(mcfg.max_component_gap_ms, eff_fade_gap)
    if (
        is_single_frame
        and pos_gap_ms > eff_adj_gap
        and not is_dual_signal
        and same_script
        and w_e < 0.0
    ):
        w_e = 0.0

    return PairwiseEdgeProbs(
        p_same=p_same,
        p_wrap=p_wrap,
        p_dual=p_dual,
        p_distinct=p_distinct,
        edge_weight=w_e,
        is_horiz_split=is_horiz_split,
        primary_guided_split=primary_guided_split,
    )


def _extract_clusters_from_edge_cuts(n_nodes: int, cut_solution: np.ndarray, edge_list: list[tuple[int, int]]) -> list[list[int]]:
    """Decode binary cut variables x_e (0=join, 1=cut) into connected component clusters."""
    parent = list(range(n_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for idx, (u, v) in enumerate(edge_list):
        if cut_solution[idx] < 0.5:
            ru, rv = find(u), find(v)
            if ru != rv:
                if ru < rv:
                    parent[rv] = ru
                else:
                    parent[ru] = rv

    groups: dict[int, list[int]] = defaultdict(list)
    for node in range(n_nodes):
        groups[find(node)].append(node)
    return [sorted(members) for _, members in sorted(groups.items())]


def solve_multicut_ilp(
    edge_weights: Mapping[tuple[int, int], float],
    n_nodes: int,
    *,
    config: MulticutGroupingConfig = DEFAULT_MULTICUT_CONFIG,
) -> tuple[list[list[int]], int, float]:
    """Solve the exact Min-Cost Multicut ILP via SciPy HiGHS (``scipy.optimize.milp``).

    Minimizes ``sum_{u<v} w_{uv} * x_{uv}`` with ``x_{uv} in {0, 1}`` (0 = join, 1 = cut)
    subject to all triangle inequalities ``x_{ik} <= x_{ij} + x_{jk}``.

    Returns ``(clusters, n_ilp_solves, solver_time_ms)``.
    """
    if n_nodes <= 0:
        return [], 0, 0.0
    if n_nodes == 1:
        return [[0]], 0, 0.0

    edge_list: list[tuple[int, int]] = []
    edge_idx: dict[tuple[int, int], int] = {}
    c_vec: list[float] = []
    for u in range(n_nodes):
        for v in range(u + 1, n_nodes):
            idx = len(edge_list)
            edge_list.append((u, v))
            edge_idx[(u, v)] = idx
            w = edge_weights.get((u, v), edge_weights.get((v, u), -config.weight_clip))
            c_vec.append(float(w))

    m = len(edge_list)
    c = np.asarray(c_vec, dtype=np.float64)

    # Fast exact check: if unconstrained rounding already satisfies all triangle inequalities,
    # it is provably globally optimal (0 ILP calls needed!).
    x_unconstrained = (c < 0.0).astype(np.float64)

    def _find_violated_triangles(x_arr: np.ndarray) -> list[tuple[int, int, int]]:
        violated: list[tuple[int, int, int]] = []
        tol = 1e-5
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                e_ij = edge_idx[(i, j)]
                x_ij = x_arr[e_ij]
                for k in range(j + 1, n_nodes):
                    e_ik = edge_idx[(i, k)]
                    e_jk = edge_idx[(j, k)]
                    x_ik = x_arr[e_ik]
                    x_jk = x_arr[e_jk]
                    if x_ik > x_ij + x_jk + tol:
                        violated.append((e_ik, e_ij, e_jk))
                    if x_ij > x_ik + x_jk + tol:
                        violated.append((e_ij, e_ik, e_jk))
                    if x_jk > x_ij + x_ik + tol:
                        violated.append((e_jk, e_ij, e_ik))
        return violated

    initial_violations = _find_violated_triangles(x_unconstrained)
    if not initial_violations:
        return _extract_clusters_from_edge_cuts(n_nodes, x_unconstrained, edge_list), 0, 0.0

    t0 = time.perf_counter()
    integrality = np.ones(m, dtype=np.int8)
    bounds = Bounds(lb=np.zeros(m, dtype=np.float64), ub=np.ones(m, dtype=np.float64))

    active_constraints: list[tuple[int, int, int]] = []
    seen_constraints: set[tuple[int, int, int]] = set()

    if n_nodes <= config.direct_triangle_max_nodes:
        # Enumerate the full triangle polytope directly in a single HiGHS call.
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                e_ij = edge_idx[(i, j)]
                for k in range(j + 1, n_nodes):
                    e_ik = edge_idx[(i, k)]
                    e_jk = edge_idx[(j, k)]
                    active_constraints.append((e_ik, e_ij, e_jk))
                    active_constraints.append((e_ij, e_ik, e_jk))
                    active_constraints.append((e_jk, e_ij, e_ik))
        seen_constraints.update(active_constraints)
    else:
        for tri in initial_violations:
            if tri not in seen_constraints:
                seen_constraints.add(tri)
                active_constraints.append(tri)

    n_solves = 0
    x_best = x_unconstrained
    max_iters = 1 if n_nodes <= config.direct_triangle_max_nodes else config.max_cutting_plane_iters

    for _ in range(max_iters):
        n_rows = len(active_constraints)
        rows = np.repeat(np.arange(n_rows, dtype=np.int32), 3)
        cols = np.empty(3 * n_rows, dtype=np.int32)
        vals = np.empty(3 * n_rows, dtype=np.float64)
        for r, (e_pos, e_neg1, e_neg2) in enumerate(active_constraints):
            base = 3 * r
            cols[base] = e_pos
            cols[base + 1] = e_neg1
            cols[base + 2] = e_neg2
            vals[base] = 1.0
            vals[base + 1] = -1.0
            vals[base + 2] = -1.0

        A = csc_matrix((vals, (rows, cols)), shape=(n_rows, m))
        lc = LinearConstraint(A, lb=np.full(n_rows, -np.inf), ub=np.zeros(n_rows, dtype=np.float64))
        res = milp(c=c, integrality=integrality, bounds=bounds, constraints=lc)
        n_solves += 1
        if res.x is None:
            break
        x_best = np.rint(np.clip(res.x, 0.0, 1.0))

        if n_nodes <= config.direct_triangle_max_nodes:
            break
        new_violations = _find_violated_triangles(x_best)
        if not new_violations:
            break
        added = 0
        for tri in new_violations:
            if tri not in seen_constraints:
                seen_constraints.add(tri)
                active_constraints.append(tri)
                added += 1
        if added == 0:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _extract_clusters_from_edge_cuts(n_nodes, x_best, edge_list), n_solves, elapsed_ms


def _partition_layer_components(
    cues: list[LyricCue],
    max_gap_ms: int,
    max_size: int,
) -> list[list[LyricCue]]:
    """Partition canonically sorted cues into temporal connected components (chunked if > max_size)."""
    if not cues:
        return []

    n = len(cues)
    # Build connected components via sweep-line max_end (O(n) on start-sorted cues!)
    raw_comps: list[list[LyricCue]] = [[cues[0]]]
    comp_max_end = int(cues[0].end_ms)
    for cue in cues[1:]:
        if int(cue.start_ms) <= comp_max_end + max_gap_ms:
            raw_comps[-1].append(cue)
            comp_max_end = max(comp_max_end, int(cue.end_ms))
        else:
            raw_comps.append([cue])
            comp_max_end = int(cue.end_ms)

    # Deterministically split oversized components at the widest chronological temporal gap.
    def _split_if_large(comp: list[LyricCue]) -> list[list[LyricCue]]:
        if len(comp) <= max_size:
            return [comp]
        best_cut = len(comp) // 2
        best_score = (-10**9, -1.0, 0)
        prefix_max_end = int(comp[0].end_ms)
        # Keep split reasonably balanced (at least 25% on each side) while preferring largest gap.
        lo = max(1, len(comp) // 4)
        hi = min(len(comp) - 1, len(comp) - max(1, len(comp) // 4))
        for k in range(1, len(comp)):
            gap = int(comp[k].start_ms) - prefix_max_end
            if lo <= k <= hi:
                sim = string_similarity(comp[k - 1].text, comp[k].text)
                score = (gap, -sim, -abs(k - len(comp) // 2))
                if score > best_score:
                    best_score = score
                    best_cut = k
            prefix_max_end = max(prefix_max_end, int(comp[k].end_ms))
        return _split_if_large(comp[:best_cut]) + _split_if_large(comp[best_cut:])

    final_comps: list[list[LyricCue]] = []
    for comp in raw_comps:
        final_comps.extend(_split_if_large(comp))
    return final_comps


def _select_duplicate_medoid(band: list[LyricCue], cfg: GroupingThresholds) -> LyricCue:
    """Select the cleanest representative cue from a duplicate/fade cluster (permutation-invariant)."""
    if len(band) == 1:
        return replace(band[0])

    def _medoid_key(c: LyricCue) -> tuple[Any, ...]:
        dur = max(0, int(c.end_ms) - int(c.start_ms))
        compact = re.sub(r"\s+", "", (c.text or "").lower())
        is_sustained = 1 if dur > cfg.fade_max_dur_ms else 0
        # Superset score: count how many other cues in this cluster are compact substrings of c
        sub_count = sum(
            1
            for other in band
            if other is not c
            and (oc := re.sub(r"\s+", "", (other.text or "").lower()))
            and len(oc) < len(compact)
            and oc in compact
        )
        is_meaningful = 1 if len(c.text.strip()) >= cfg.flicker_min_meaningful_chars else 0
        return (
            is_meaningful,
            sub_count > 0 and c.confidence >= 0.70,
            is_sustained,
            round(c.confidence * max(1, len(compact)), 3),
            round(c.confidence, 4),
            len(compact),
            dur,
            c.text,
        )

    best = max(band, key=_medoid_key)
    tids = sorted({tid for c in band for tid in c.source_track_ids}, key=_track_sort_key)
    sids = sorted({sid for c in band for sid in c.source_segment_ids}, key=_track_sort_key)
    qa = list(dict.fromkeys(flag for c in band for flag in c.qa_flags))
    review_reasons = list(dict.fromkeys(r for c in band for r in c.review_reasons))
    merged_words: list[dict[str, Any]] = []
    for c in sorted(band, key=_canonical_cue_key):
        if c.words:
            merged_words = _merge_cue_words(merged_words, c.words)
    lang = best.lang if best.lang and best.lang != "und" else next(
        (c.lang for c in band if c.lang and c.lang != "und"), "und"
    )
    layer_id = best.layer_id if best.layer_id is not None else next(
        (c.layer_id for c in band if c.layer_id is not None), None
    )
    return replace(
        best,
        start_ms=min(int(c.start_ms) for c in band),
        end_ms=max(int(c.end_ms) for c in band),
        source_track_ids=tids,
        source_segment_ids=sids,
        qa_flags=qa,
        review_reasons=review_reasons,
        review_required=any(c.review_required for c in band),
        words=merged_words,
        lang=lang,
        layer_id=layer_id,
    )


def _join_horizontal_pair_left_to_right(left: LyricCue, right: LyricCue) -> LyricCue:
    """Concatenate two horizontally split same-Y cues left-to-right."""
    lang = left.lang if left.lang and left.lang != "und" else right.lang
    is_unspaced = _is_unspaced_cjk_cue(lang, f"{left.text}{right.text}")
    lh = max(1, left.bbox[3] - left.bbox[1]) if len(left.bbox) >= 4 else 20
    rh = max(1, right.bbox[3] - right.bbox[1]) if len(right.bbox) >= 4 else 20
    avg_h = 0.5 * (lh + rh)
    x_gap = (right.bbox[0] - left.bbox[2]) if (len(left.bbox) >= 4 and len(right.bbox) >= 4) else avg_h
    sep = "" if (is_unspaced and x_gap <= 0.15 * avg_h) else " "
    raw_l = (left.raw_text or left.text).strip()
    raw_r = (right.raw_text or right.text).strip()
    if len(left.bbox) >= 4 and len(right.bbox) >= 4:
        new_bbox = [
            min(left.bbox[0], right.bbox[0]),
            min(left.bbox[1], right.bbox[1]),
            max(left.bbox[2], right.bbox[2]),
            max(left.bbox[3], right.bbox[3]),
        ]
        wl = max(1, left.bbox[2] - left.bbox[0])
        wr = max(1, right.bbox[2] - right.bbox[0])
        new_xc = (left.x_center * wl + right.x_center * wr) / (wl + wr)
        new_yc = (left.y_center * wl + right.y_center * wr) / (wl + wr)
    else:
        new_bbox = list(left.bbox)
        new_xc = 0.5 * (left.x_center + right.x_center)
        new_yc = 0.5 * (left.y_center + right.y_center)

    tids = sorted(set(left.source_track_ids + right.source_track_ids), key=_track_sort_key)
    sids = sorted(set(left.source_segment_ids + right.source_segment_ids), key=_track_sort_key)
    qa = list(dict.fromkeys(list(left.qa_flags) + list(right.qa_flags)))
    rr = list(dict.fromkeys(list(left.review_reasons) + list(right.review_reasons)))
    return replace(
        left,
        start_ms=min(left.start_ms, right.start_ms),
        end_ms=max(left.end_ms, right.end_ms),
        text=f"{left.text.strip()}{sep}{right.text.strip()}",
        raw_text=f"{raw_l}{sep}{raw_r}",
        source_track_ids=tids,
        source_segment_ids=sids,
        confidence=round(0.5 * (left.confidence + right.confidence), 4),
        review_required=left.review_required or right.review_required,
        bbox=new_bbox,
        x_center=round(new_xc, 4),
        y_center=round(new_yc, 4),
        qa_flags=qa,
        review_reasons=rr,
        lang=lang,
        words=_merge_cue_words(left.words, right.words),
    )


def _decode_multicut_cluster(
    cluster_cues: list[LyricCue],
    horiz_split_pairs: set[tuple[int, int]],
    node_ids: list[int],
    cfg: GroupingThresholds,
    mcfg: MulticutGroupingConfig,
) -> LyricCue:
    """Decode one optimal Multicut cluster into a single merged/joined/wrapped LyricCue."""
    if len(cluster_cues) == 1:
        return replace(cluster_cues[0])

    # 1. Partition cluster into vertical sub-bands in em units (top-to-bottom).
    indexed = sorted(
        zip(node_ids, cluster_cues),
        key=lambda item: (round(item[1].y_center, 4), item[1].x_center, _canonical_cue_key(item[1])),
    )
    y_bands: list[list[tuple[int, LyricCue]]] = []
    for nid, cue in indexed:
        mc = _cue_box_metrics(cue, mcfg.default_h_norm)
        placed = False
        for band in y_bands:
            m0 = _cue_box_metrics(band[0][1], mcfg.default_h_norm)
            if mc["has_bbox"] and m0["has_bbox"]:
                h_em = math.sqrt(max(1.0, mc["h"]) * max(1.0, m0["h"]))
                dy_em = abs(mc["cy"] - m0["cy"]) / h_em
            else:
                dy_em = abs(cue.y_center - band[0][1].y_center) / mcfg.default_h_norm
            if dy_em <= mcfg.same_y_band_em:
                band.append((nid, cue))
                placed = True
                break
        if not placed:
            y_bands.append([(nid, cue)])

    # 2. Within each vertical sub-band, first join horizontal split pairs, then select medoid.
    band_reps: list[LyricCue] = []
    for band in y_bands:
        has_hsplit = any(
            ((band[a][0], band[b][0]) in horiz_split_pairs or (band[b][0], band[a][0]) in horiz_split_pairs)
            for a in range(len(band))
            for b in range(a + 1, len(band))
        )
        if has_hsplit:
            ordered_x = sorted(
                band,
                key=lambda item: (item[1].bbox[0] if len(item[1].bbox) >= 4 else item[1].x_center, item[1].start_ms),
            )
            # Group temporally overlapping duplicates at same X before joining left-to-right
            x_slots: list[list[LyricCue]] = []
            for nid, cue in ordered_x:
                merged_slot = False
                for slot in x_slots:
                    s0 = slot[0]
                    if (
                        len(cue.bbox) >= 4
                        and len(s0.bbox) >= 4
                        and (min(cue.bbox[2], s0.bbox[2]) - max(cue.bbox[0], s0.bbox[0]))
                        > 0.35 * max(1, min(cue.bbox[2] - cue.bbox[0], s0.bbox[2] - s0.bbox[0]))
                    ):
                        slot.append(cue)
                        merged_slot = True
                        break
                if not merged_slot:
                    x_slots.append([cue])
            slot_reps = [_select_duplicate_medoid(slot, cfg) for slot in x_slots]
            cur = slot_reps[0]
            for nxt in slot_reps[1:]:
                cur = _join_horizontal_pair_left_to_right(cur, nxt)
            band_reps.append(cur)
        else:
            band_reps.append(_select_duplicate_medoid([c for _, c in band], cfg))

    if len(band_reps) == 1:
        return band_reps[0]

    # Prune redundant fade/duplicate sub-bands whose text is a compact substring or near-duplicate
    # of a longer/stronger sub-band in the same cluster (prevents concatenating fade remnants
    # onto a full line across slightly shifted consolidated rows).
    def _compact(s: str) -> str:
        return re.sub(r"\s+", "", (s or "").lower())

    pruned_reps: list[LyricCue] = []
    dropped_reps: list[LyricCue] = []
    for idx_r, rep in enumerate(band_reps):
        rc = _compact(rep.text)
        absorbed_by_other = False
        for idx_o, other in enumerate(band_reps):
            if idx_o == idx_r:
                continue
            oc = _compact(other.text)
            if not rc or not oc:
                continue
            if (len(rc) < len(oc) and rc in oc) or (
                string_similarity(rep.text, other.text) >= 0.80
                and (len(oc), other.confidence, idx_o) > (len(rc), rep.confidence, idx_r)
            ):
                absorbed_by_other = True
                break
        if absorbed_by_other:
            dropped_reps.append(rep)
        else:
            pruned_reps.append(rep)

    if pruned_reps and dropped_reps:
        # Absorb timing/track provenance from dropped duplicate/fade sub-bands into primary rep
        anchor = pruned_reps[0]
        all_absorbed = [anchor] + dropped_reps
        tids = sorted({tid for c in all_absorbed for tid in c.source_track_ids}, key=_track_sort_key)
        sids = sorted({sid for c in all_absorbed for sid in c.source_segment_ids}, key=_track_sort_key)
        qa = list(dict.fromkeys(flag for c in all_absorbed for flag in c.qa_flags))
        rr = list(dict.fromkeys(r for c in all_absorbed for r in c.review_reasons))
        merged_words: list[dict[str, Any]] = list(anchor.words)
        for dc in dropped_reps:
            if dc.words:
                merged_words = _merge_cue_words(merged_words, dc.words)
        pruned_reps[0] = replace(
            anchor,
            start_ms=min(int(c.start_ms) for c in all_absorbed),
            end_ms=max(int(c.end_ms) for c in all_absorbed),
            source_track_ids=tids,
            source_segment_ids=sids,
            qa_flags=qa,
            review_reasons=rr,
            review_required=any(c.review_required for c in all_absorbed),
            words=merged_words,
        )
        band_reps = pruned_reps

    if len(band_reps) == 1:
        return band_reps[0]

    # 3. Concatenate vertically stacked wrap sub-bands top-to-bottom.
    band_reps.sort(key=lambda c: (c.y_center, c.start_ms))
    combined = band_reps[0]
    for nxt in band_reps[1:]:
        lang = combined.lang if combined.lang and combined.lang != "und" else nxt.lang
        is_unspaced = _is_unspaced_cjk_cue(lang, f"{combined.text} {nxt.text}")
        sep = "" if is_unspaced else " "
        raw_1 = (combined.raw_text or combined.text).strip()
        raw_2 = (nxt.raw_text or nxt.text).strip()
        tids = sorted(set(combined.source_track_ids + nxt.source_track_ids), key=_track_sort_key)
        sids = sorted(set(combined.source_segment_ids + nxt.source_segment_ids), key=_track_sort_key)
        qa = list(dict.fromkeys(list(combined.qa_flags) + list(nxt.qa_flags) + ["multiline_merged"]))
        rr = list(dict.fromkeys(list(combined.review_reasons) + list(nxt.review_reasons)))
        combined = replace(
            combined,
            start_ms=min(combined.start_ms, nxt.start_ms),
            end_ms=max(combined.end_ms, nxt.end_ms),
            text=f"{combined.text.strip()}{sep}{nxt.text.strip()}",
            raw_text=f"{raw_1}{sep}{raw_2}",
            source_track_ids=tids,
            source_segment_ids=sids,
            confidence=round(0.5 * (combined.confidence + nxt.confidence), 4),
            review_required=combined.review_required or nxt.review_required,
            x_center=round(0.5 * (combined.x_center + nxt.x_center), 4),
            y_center=round(0.5 * (combined.y_center + nxt.y_center), 4),
            qa_flags=qa,
            review_reasons=rr,
            lang=lang,
            words=_merge_cue_words(combined.words, nxt.words),
        )
    return combined


def _apply_primary_or_stagger_for_simultaneous(
    lcues: list[LyricCue],
    *,
    asr_transcript: Any,
    primary_layer_cues: list[LyricCue] | None,
    primary_lids: set[Any],
    cfg: GroupingThresholds,
) -> list[LyricCue]:
    """Align or stagger remaining non-merged simultaneous non-dual-vocal cues within a layer."""
    if len(lcues) < 2:
        return lcues

    ordered = sorted(lcues, key=lambda c: (c.start_ms, round(c.y_center, 3), c.end_ms))
    groups: list[list[LyricCue]] = []
    for cue in ordered:
        c_dur = max(1, cue.end_ms - cue.start_ms)
        placed = False
        for grp in groups:
            g_start = min(c.start_ms for c in grp)
            g_end = max(c.end_ms for c in grp)
            ov = min(cue.end_ms, g_end) - max(cue.start_ms, g_start)
            union = max(1, g_end - g_start) + c_dur - ov if ov > 0 else 0
            iou = ov / union if union > 0 else 0.0
            if abs(cue.start_ms - g_start) <= cfg.simultaneous_start_delta_ms and iou >= cfg.simultaneous_min_iou:
                grp.append(cue)
                placed = True
                break
        if not placed:
            groups.append([cue])

    out: list[LyricCue] = []
    for grp in groups:
        if len(grp) < 2:
            out.extend(grp)
            continue

        # Never stagger distinct dual-vocal pairs (e.g. parenthesized harmony or disjoint side-by-side voices)
        has_dual = any(
            (_is_parenthesized_harmony(grp[i].text) != _is_parenthesized_harmony(grp[j].text))
            or (
                len(grp[i].bbox) >= 4
                and len(grp[j].bbox) >= 4
                and (min(grp[i].bbox[2], grp[j].bbox[2]) - max(grp[i].bbox[0], grp[j].bbox[0])) <= 0
                and abs(grp[i].x_center - grp[j].x_center) >= 0.30
            )
            for i in range(len(grp))
            for j in range(i + 1, len(grp))
        )
        if has_dual:
            out.extend(grp)
            continue

        grp.sort(key=lambda c: (round(c.y_center, 3), c.x_center, c.start_ms))
        t_start = min(c.start_ms for c in grp)
        t_end = max(c.end_ms for c in grp)

        # Primary-layer 2-for-2 timestamp projection when secondary layer shows 2 simultaneous lines
        if (
            len(grp) == 2
            and primary_layer_cues
            and (grp[0].layer_id is None or grp[0].layer_id not in primary_lids)
            and abs(grp[0].start_ms - grp[1].start_ms) <= 500
            and abs(grp[0].end_ms - grp[1].end_ms) <= 500
        ):
            overlapping = _primary_overlapping_for_pair(
                grp[0], grp[1], t_start, t_end, primary_layer_cues, primary_lids
            )
            if len(overlapping) == 2 and not _cues_are_dual_vocal_pair(overlapping[0], overlapping[1]):
                for cue, pc in zip(grp, overlapping):
                    cue.start_ms = pc.start_ms
                    cue.end_ms = pc.end_ms
                    cue.timing_source = "primary_layer"
                    if cue.words and not all(
                        _word_timing_fits_span(word, pc.start_ms, pc.end_ms) for word in cue.words
                    ):
                        cue.words = []
                        cue.qa_flags = [f for f in cue.qa_flags if f not in {"asr_aligned", "asr_word_aligned"}]
                    if "primary_layer_timed" not in cue.qa_flags:
                        cue.qa_flags = list(cue.qa_flags) + ["primary_layer_timed"]
                out.extend(grp)
                continue

        asr_ok = False
        if asr_transcript is not None:
            try:
                from lyra_ocr.audio.asr import align_multiline_cues_with_asr

                asr_ok = bool(align_multiline_cues_with_asr(grp, asr_transcript))
            except ImportError:
                asr_ok = False

        if not asr_ok:
            weights = [max(1, len(re.sub(r"\s+", "", c.text))) for c in grp]
            total_w = sum(weights)
            raw_span = max(0, t_end - t_start)
            delta_eff = raw_span if raw_span >= len(grp) else len(grp) * cfg.min_stagger_gap_ms
            n_grp = len(grp)
            timings: list[tuple[int, int]] = []
            start_ms = t_start
            cum_w = 0
            for idx_g, weight in enumerate(weights):
                cum_w += weight
                if idx_g == n_grp - 1:
                    end_ms = t_start + delta_eff
                else:
                    max_end = t_start + delta_eff - (n_grp - 1 - idx_g)
                    prop_end = t_start + (delta_eff * cum_w) // total_w
                    end_ms = max(start_ms + 1, min(max_end, prop_end))
                timings.append((start_ms, end_ms))
                start_ms = end_ms

            if all(
                _word_timing_fits_span(word, s_ms, e_ms)
                for cue, (s_ms, e_ms) in zip(grp, timings)
                for word in cue.words
            ):
                for cue, (s_ms, e_ms) in zip(grp, timings):
                    cue.start_ms = s_ms
                    cue.end_ms = e_ms
                    if "multiline_staggered" not in cue.qa_flags:
                        cue.qa_flags = list(cue.qa_flags) + ["multiline_staggered"]

        out.extend(grp)
    return out


def multicut_dedupe_and_group_with_stats(
    cues: list[LyricCue],
    *,
    asr_transcript: Any = None,
    primary_layer_cues: list[LyricCue] | None = None,
    thresholds: GroupingThresholds | None = None,
    sample_interval_ms: int = 0,
    color_by_track: Mapping[Any, ColorDescriptor | tuple[float, float, float]] | None = None,
    config: MulticutGroupingConfig | None = None,
) -> tuple[list[LyricCue], MulticutStats]:
    """Run global Min-Cost Multicut ILP cue grouping and return ``(cues, stats)``."""
    t_total = time.perf_counter()
    stats = MulticutStats(n_input_cues=len(cues))
    if not cues:
        return [], stats

    cfg = thresholds or DEFAULT_GROUPING_THRESHOLDS
    mcfg = config or DEFAULT_MULTICUT_CONFIG
    primary_lids = {pc.layer_id for pc in (primary_layer_cues or []) if pc.layer_id is not None}

    by_layer: dict[Any, list[LyricCue]] = defaultdict(list)
    for cue in cues:
        c_copy = replace(cue, start_ms=max(0, int(cue.start_ms)))
        by_layer[c_copy.layer_id].append(c_copy)

    eff_comp_gap = max(
        mcfg.max_component_gap_ms,
        int(round(sample_interval_ms * 1.5)) if sample_interval_ms > 0 else 0,
    )

    resolved: list[LyricCue] = []
    for lid in sorted(by_layer.keys(), key=lambda x: (x is None, str(x))):
        lcues = sorted(by_layer[lid], key=_canonical_cue_key)
        durs = [max(100, int(c.end_ms) - int(c.start_ms)) for c in lcues]
        med_cadence = (
            max(800.0, min(6000.0, float(statistics.median(durs))))
            if durs
            else mcfg.default_cadence_ms
        )

        components = _partition_layer_components(lcues, eff_comp_gap, mcfg.max_component_size)
        layer_out: list[LyricCue] = []

        for comp in components:
            n = len(comp)
            stats.n_components += 1
            stats.max_component_size = max(stats.max_component_size, n)
            if n == 1:
                layer_out.append(comp[0])
                continue

            edge_weights: dict[tuple[int, int], float] = {}
            horiz_split_pairs: set[tuple[int, int]] = set()
            for i in range(n):
                for j in range(i + 1, n):
                    probs = compute_pairwise_edge_probs(
                        comp[i],
                        comp[j],
                        median_cadence_ms=med_cadence,
                        sample_interval_ms=sample_interval_ms,
                        asr_transcript=asr_transcript,
                        primary_layer_cues=primary_layer_cues,
                        primary_lids=primary_lids,
                        color_by_track=color_by_track,
                        cfg=cfg,
                        mcfg=mcfg,
                    )
                    edge_weights[(i, j)] = probs.edge_weight
                    if probs.is_horiz_split:
                        horiz_split_pairs.add((i, j))

            clusters, n_solves, solve_ms = solve_multicut_ilp(edge_weights, n, config=mcfg)
            stats.n_ilp_solves += n_solves
            stats.solver_time_ms += solve_ms

            for cl_nodes in clusters:
                cl_cues = [comp[idx] for idx in cl_nodes]
                layer_out.append(
                    _decode_multicut_cluster(cl_cues, horiz_split_pairs, cl_nodes, cfg, mcfg)
                )

        # Post-multicut simultaneous non-merged alignment/staggering and safe overlap clamping
        layer_out = _apply_primary_or_stagger_for_simultaneous(
            layer_out,
            asr_transcript=asr_transcript,
            primary_layer_cues=primary_layer_cues,
            primary_lids=primary_lids,
            cfg=cfg,
        )

        layer_out.sort(key=lambda c: (c.start_ms, c.end_ms, round(c.y_center, 4)))
        for idx in range(len(layer_out) - 1):
            curr, nxt = layer_out[idx], layer_out[idx + 1]
            # Preserve overlap for distinct dual-vocal cues (parenthesized or widely disjoint)
            if (
                _is_parenthesized_harmony(curr.text) != _is_parenthesized_harmony(nxt.text)
                or (
                    len(curr.bbox) >= 4
                    and len(nxt.bbox) >= 4
                    and (min(curr.bbox[2], nxt.bbox[2]) - max(curr.bbox[0], nxt.bbox[0])) <= 0
                    and abs(curr.x_center - nxt.x_center) >= 0.30
                )
            ):
                continue
            if nxt.start_ms > curr.start_ms and curr.end_ms > nxt.start_ms:
                end_ms = nxt.start_ms
                if curr.words and not all(
                    _word_timing_fits_span(word, curr.start_ms, end_ms) for word in curr.words
                ):
                    curr.words = []
                    curr.qa_flags = [
                        flag for flag in curr.qa_flags if flag not in {"asr_aligned", "asr_word_aligned"}
                    ]
                curr.end_ms = end_ms

        resolved.extend(layer_out)

    resolved.sort(key=_cue_sort_key)
    stats.n_output_cues = len(resolved)
    stats.total_time_ms = (time.perf_counter() - t_total) * 1000.0
    return resolved, stats


def multicut_dedupe_and_group(
    cues: list[LyricCue],
    *,
    asr_transcript: Any = None,
    primary_layer_cues: list[LyricCue] | None = None,
    thresholds: GroupingThresholds | None = None,
    sample_interval_ms: int = 0,
    color_by_track: Mapping[Any, ColorDescriptor | tuple[float, float, float]] | None = None,
    config: MulticutGroupingConfig | None = None,
) -> list[LyricCue]:
    """Drop-in replacement for ``dedupe_and_group`` backed by HiGHS Min-Cost Multicut ILP."""
    resolved, _ = multicut_dedupe_and_group_with_stats(
        cues,
        asr_transcript=asr_transcript,
        primary_layer_cues=primary_layer_cues,
        thresholds=thresholds,
        sample_interval_ms=sample_interval_ms,
        color_by_track=color_by_track,
        config=config,
    )
    return resolved
