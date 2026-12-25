from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import re
import unicodedata
from typing import Any, Mapping

from lyra_ocr.classify import _STAFF_CREDIT_RE, is_credit_or_staff_text
from lyra_ocr.config import DEFAULT_SLIDING_KARAOKE_THRESHOLDS, SlidingKaraokeThresholds
from lyra_ocr.lang import get_language_profile
from lyra_ocr.lyric.models import CorrectionConfig, CorrectionInfo
from lyra_ocr.lyric.text_repair import RepairConfig, repair_romaji_confusables, repair_text, text_quality
from lyra_ocr.track import string_similarity


def _levenshtein(s1: str, s2: str) -> int:
    if s1 == s2:
        return 0
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)

    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1] + [0] * len(s2)
        for j, c2 in enumerate(s2):
            cost = 0 if c1 == c2 else 1
            curr_row[j + 1] = min(
                curr_row[j] + 1,
                prev_row[j + 1] + 1,
                prev_row[j] + cost,
            )
        prev_row = curr_row
    return prev_row[-1]


def _normalize_string(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _is_cjk(s: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]", s))


def _match_casing(candidate: str, original: str) -> str:
    if original.isupper():
        return candidate.upper()
    if original.istitle():
        return candidate.capitalize()
    if original.islower():
        return candidate.lower()
    return candidate


def _spacing_insensitive(s: str) -> str:
    """Case- and whitespace-insensitive key used for variant clustering.

    Missing-space variants such as ``nothinginmy`` must land in the same
    cluster as ``nothing in my`` so the quality-weighted representative can
    choose the better one.
    """
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", s)).casefold()


def build_corpus_vocab(
    all_tracks: list[dict[str, Any]],
    *,
    only_accepted: bool = True,
    human_labels: dict[str, Any] | None = None,
) -> Counter[str]:
    vocab: Counter[str] = Counter()
    for tr in all_tracks:
        if not isinstance(tr, dict):
            continue
        tid = str(tr.get("track_id", ""))
        if human_labels:
            hl = human_labels.get(tid)
            if hl:
                h_decision = hl.get("decision") or hl.get("human_decision")
                h_label = hl.get("human_label") or hl.get("label")
                if h_decision == "reject" or h_label == "non_lyric":
                    continue

        if only_accepted:
            label = tr.get("label")
            decision = tr.get("decision")
            # If classification info is present, exclude rejected and non-lyric tracks
            if label == "non_lyric" or decision == "reject":
                continue

        texts: list[str] = []
        tr_features = tr.get("features") or {}
        if not isinstance(tr_features, dict):
            tr_features = {}
        dom = tr_features.get("dominant_text")
        if dom:
            texts.append(dom)
        for seg in tr.get("segments") or []:
            if isinstance(seg, dict) and seg.get("text"):
                texts.append(seg["text"])
        for occ in tr.get("occurrences") or []:
            if isinstance(occ, dict) and occ.get("text_norm"):
                texts.append(occ["text_norm"])

        # The same line appears as dominant_text and as segment text; count it
        # once per track so a single noisy line cannot look corpus-frequent.
        for t in dict.fromkeys(texts):
            cleaned = _normalize_string(t)
            tokens = re.findall(r"\b\w+\b", cleaned)
            for tok in tokens:
                if not _is_cjk(tok) and not re.search(r"\d", tok):
                    vocab[tok.lower()] += 1
    return vocab


def _variant_quality(
    text: str,
    vocab: Mapping[str, int] | None,
    cache: dict[str, float],
    *,
    lang: str = "en",
) -> float:
    cache_key = text if lang == "en" else f"{lang}\0{text}"
    if cache_key not in cache:
        if lang == "en":
            cache[cache_key] = text_quality(text, vocab)
        else:
            raw = (text or "").strip()
            if not raw:
                cache[cache_key] = 0.0
            else:
                non_space = sum(1 for ch in raw if not ch.isspace())
                alpha = sum(1 for ch in raw if ch.isalpha())
                alpha_ratio = alpha / max(1, non_space)
                if _is_cjk(raw) or get_language_profile(lang).is_cjk_unspaced:
                    long_merged_ratio = 0.0
                else:
                    latin_tokens = re.findall(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff]+", raw)
                    long_merged_ratio = (
                        sum(1 for tok in latin_tokens if len(tok) >= 14) / len(latin_tokens)
                        if latin_tokens
                        else 0.0
                    )
                cache[cache_key] = max(0.0, min(1.0, alpha_ratio - 0.45 * long_merged_ratio))
    return cache[cache_key]


def _cluster_variants(
    variants: list[tuple[str, float]],
    vocab: Mapping[str, int] | None,
    quality_cache: dict[str, float],
    *,
    lang: str = "en",
) -> list[list[tuple[str, float]]]:
    clusters: list[list[tuple[str, float]]] = []
    keys: list[str] = []
    for var, conf in variants:
        key = _spacing_insensitive(var)
        assigned = False
        for idx, cluster in enumerate(clusters):
            if string_similarity(key, keys[idx]) >= 0.85:
                cluster.append((var, conf))
                assigned = True
                break
        if not assigned:
            clusters.append([(var, conf)])
            keys.append(key)
    return clusters


def _representative(
    cluster: list[tuple[str, float]],
    vocab: Mapping[str, int] | None,
    quality_cache: dict[str, float],
    *,
    lang: str = "en",
) -> tuple[str, float]:
    # Prevent a rare truncated fade-in/fade-out frame (e.g. 1 frame at conf=0.9994)
    # from outvoting a full-length majority variant (e.g. 6 frames at conf=0.998).
    counts = Counter(text for text, _ in cluster)
    if len(counts) > 1:
        compact_by_text = {t: _spacing_insensitive(t) for t in counts}
        filtered: list[tuple[str, float]] = []
        for text, conf in cluster:
            ct = compact_by_text[text]
            is_rare_truncated = (
                counts[text] == 1
                and any(
                    other != text
                    and counts[other] >= 2
                    and len(compact_by_text[other]) >= len(ct) + 3
                    and ct in compact_by_text[other]
                    for other in counts
                )
            )
            if not is_rare_truncated:
                filtered.append((text, conf))
        if filtered:
            cluster = filtered

    def _score(item: tuple[str, float]) -> tuple[float, int]:
        text, conf = item
        quality = _variant_quality(text, vocab, quality_cache, lang=lang)
        # Confidence dominates, lexical quality breaks OCR ties. Word count is
        # a final tie-break so a spaced variant wins over a merged one.
        return (0.55 * conf + 0.45 * quality, len(text.split()))

    return max(cluster, key=_score)


_BLOCKED_PREV_STITCH_FLAGS: frozenset[str] = frozenset({
    "intro_bounded_card",
    "intro_credit_pattern",
    "intro_outro_signoff",
    "metadata_title_match",
    "metadata_artist_match",
    "metadata_channel_match",
    "only_intro_outro",
    "social_handle_tag",
    "split_title_card_fragment",
    "boundary_credit_or_signoff",
    "boundary_unvoiced_or_credit",
    "persistent_overlay",
    "long_lifetime_invariant",
})

_ASCII_PREFER_LANGS: frozenset[str] = frozenset({"en", "ja-Latn", "und-Latn"})


def _valid_bbox(b: Any) -> bool:
    return (
        isinstance(b, (list, tuple))
        and len(b) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in b)
        and b[2] > b[0]
        and b[3] > b[1]
    )


def _occ_confidence(occ: dict[str, Any]) -> float:
    raw = occ.get("confidence")
    if raw is None:
        return 1.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def _same_baseline(
    ba: list[int] | tuple[int, ...],
    bb: list[int] | tuple[int, ...],
    eff_h: int,
    cfg: SlidingKaraokeThresholds = DEFAULT_SLIDING_KARAOKE_THRESHOLDS,
    *,
    require_overlap: bool = True,
) -> tuple[bool, float]:
    """Return ``(matches, avg_h)`` for two bounding boxes on the same horizontal subtitle baseline."""
    ha = max(1.0, float(ba[3] - ba[1]))
    hb = max(1.0, float(bb[3] - bb[1]))
    avg_h = 0.5 * (ha + hb)
    if (min(ha, hb) / max(ha, hb)) < cfg.min_height_ratio:
        return False, avg_h
    cy_diff = abs(((ba[1] + ba[3]) - (bb[1] + bb[3])) / (2.0 * eff_h))
    if cy_diff >= cfg.same_baseline_cy_tol:
        return False, avg_h
    if require_overlap and (min(ba[2], bb[2]) - max(ba[0], bb[0])) <= 0:
        return False, avg_h
    return True, avg_h


def _fold_alnum_with_map(text: str) -> tuple[str, list[int]]:
    """Return ``(folded_compact_alnum, orig_char_indices)`` for anchor matching.

    Only NFKD-folds Latin characters (< U+3000) so Japanese Kana dakuten/handakuten
    and Korean Hangul syllables stay intact in NFC.
    """
    chars: list[str] = []
    idx_map: list[int] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        if ord(ch) < 0x3000:
            decomposed = unicodedata.normalize("NFKD", ch)
            for fc in decomposed:
                if unicodedata.combining(fc):
                    continue
                if fc.isalnum():
                    chars.append(fc.lower())
                    idx_map.append(i)
        elif ch.isalnum():
            chars.append(ch.lower())
            idx_map.append(i)
    return "".join(chars), idx_map


def _strip_trailing_staff_credit(text: str) -> str:
    """Strip an accidentally concatenated trailing CJK credit suffix from a long Latin line."""
    s = _normalize_string(text)
    if not s:
        return ""
    m = _STAFF_CREDIT_RE.search(s)
    if (
        m
        and _is_cjk(s[m.start() : m.end()])
        and len(re.findall(r"[A-Za-z]", s[: m.start()])) >= 12
    ):
        return s[: m.start()].strip()
    return s


def _stray_non_ascii_count(text: str) -> int:
    """Count accented Latin characters (often OCR glitches like ``í``/``á`` in Romaji/EN)."""
    return sum(1 for ch in text if ch.isalpha() and ord(ch) > 127 and not _is_cjk(ch))


def _stitch_sliding_text_pair(
    prev_text: str,
    next_text: str,
    *,
    lang: str = "ja-Latn",
    cfg: SlidingKaraokeThresholds = DEFAULT_SLIDING_KARAOKE_THRESHOLDS,
) -> str | None:
    """Stitch an earlier left-side text and a later right-side text across a shared anchor.

    Used only when bounding boxes confirm monotonic left-to-right disappearing karaoke.
    """
    left = _strip_trailing_staff_credit(prev_text)
    right = _strip_trailing_staff_credit(next_text)
    if not left or not right:
        return None
    pa, pmap = _fold_alnum_with_map(left)
    nb, nmap = _fold_alnum_with_map(right)
    if not pa or not nb:
        return None

    min_anchor = cfg.min_anchor_chars
    is_cjk_pair = _is_cjk(left) or _is_cjk(right)
    max_prev_trailing = cfg.cjk_max_prev_trailing_noise if is_cjk_pair else cfg.latin_max_prev_trailing_noise
    max_next_leading = cfg.cjk_max_next_leading_noise if is_cjk_pair else cfg.latin_max_next_leading_noise

    # If left already contains right near its tail (with sufficient anchor length), keep left.
    if len(pa) > len(nb) and len(nb) >= min_anchor and nb in pa:
        pos = pa.rfind(nb)
        if len(pa) - (pos + len(nb)) <= 2:
            return left

    match = SequenceMatcher(None, pa, nb, autojunk=False).find_longest_match(
        0, len(pa), 0, len(nb)
    )
    if match.size < min_anchor:
        return None

    prev_trailing_noise = len(pa) - (match.a + match.size)
    next_leading_noise = match.b
    if prev_trailing_noise > max_prev_trailing or next_leading_noise > max_next_leading:
        return None
    right_tail_len = len(nb) - (match.b + match.size)
    if match.a == 0 and right_tail_len == 0:
        return None

    p_start = pmap[match.a]
    p_end = pmap[match.a + match.size - 1] + 1
    n_start = nmap[match.b]
    n_end = nmap[match.b + match.size - 1] + 1

    prev_anchor = left[p_start:p_end]
    next_anchor = right[n_start:n_end]

    # Inside the shared anchor:
    # - For ASCII-expected scripts (EN / Romaji), prefer fewer stray non-ASCII OCR glitches.
    # - For accented Latin scripts (vi, es, fr, ...), prefer MORE valid diacritics over dropped ones.
    # - Break ties by better word spacing.
    if lang in _ASCII_PREFER_LANGS:
        p_err = _stray_non_ascii_count(prev_anchor)
        n_err = _stray_non_ascii_count(next_anchor)
        prefer_prev_anchor = (p_err < n_err) or (
            p_err == n_err and prev_anchor.count(" ") > next_anchor.count(" ")
        )
    elif not is_cjk_pair:
        p_acc = _stray_non_ascii_count(prev_anchor)
        n_acc = _stray_non_ascii_count(next_anchor)
        prefer_prev_anchor = (p_acc > n_acc) or (
            p_acc == n_acc and prev_anchor.count(" ") > next_anchor.count(" ")
        )
    else:
        prefer_prev_anchor = prev_anchor.count(" ") > next_anchor.count(" ")

    if prefer_prev_anchor:
        head = left[:p_end]
        tail = right[n_end:]
        need_space = (
            bool(head)
            and bool(tail)
            and not head[-1].isspace()
            and not tail[0].isspace()
            and (
                (p_end < len(left) and left[p_end].isspace())
                or (n_end < len(right) and right[n_end].isspace())
            )
        )
        stitched = f"{head}{' ' if need_space else ''}{tail}"
    else:
        head = left[:p_start]
        tail = right[n_start:]
        need_space = (
            bool(head)
            and bool(tail)
            and not head[-1].isspace()
            and not tail[0].isspace()
            and (
                (p_start > 0 and left[p_start - 1].isspace())
                or (n_start > 0 and right[n_start - 1].isspace())
            )
        )
        stitched = f"{head}{' ' if need_space else ''}{tail}"

    stitched = _normalize_string(stitched)
    if not stitched or stitched == right:
        return None
    return stitched


def _find_preceding_opening_occs(
    first: dict[str, Any],
    track_id: Any,
    all_tracks: list[dict[str, Any]],
    *,
    eff_h: int,
    max_step_gap_ms: int,
    lang: str,
    excluded_track_ids: set[str] | None,
    cfg: SlidingKaraokeThresholds,
) -> list[dict[str, Any]]:
    """Find an immediately preceding non-accepted opening-half track that anchors onto ``first``."""
    fb = first["bbox"]
    fh = max(1.0, float(fb[3] - fb[1]))
    f_ts = int(first.get("timestamp_ms") or 0)
    first_txt = str(first.get("text_norm") or first.get("text_raw") or "")
    if not first_txt.strip():
        return []

    best_occs: list[dict[str, Any]] = []
    best_gap = max_step_gap_ms + 1
    for ot in all_tracks:
        if not isinstance(ot, dict):
            continue
        otid = ot.get("track_id")
        if otid == track_id:
            continue
        if excluded_track_ids and str(otid) in excluded_track_ids:
            continue
        if ot.get("label") == "lyric" and ot.get("decision") == "accept":
            continue
        if set(ot.get("qa_flags") or ()) & _BLOCKED_PREV_STITCH_FLAGS:
            continue

        ot_end = int(ot.get("end_ms") or 0)
        gap = f_ts - ot_end
        if not (0 < gap <= max_step_gap_ms) or gap >= best_gap:
            continue

        o_occs = [
            o
            for o in (ot.get("occurrences") or [])
            if isinstance(o, dict)
            and _valid_bbox(o.get("bbox"))
            and _occ_confidence(o) >= cfg.min_occ_confidence
            and str(o.get("text_norm") or o.get("text_raw") or "").strip()
        ]
        if not o_occs:
            continue
        o_occs.sort(key=lambda o: int(o.get("timestamp_ms") or 0))
        cand = o_occs[-1]
        cb = cand["bbox"]
        ok_base, avg_h = _same_baseline(cb, fb, eff_h, cfg, require_overlap=True)
        if not ok_base:
            continue
        if cb[0] >= fb[0] - cfg.span_gain_margin_h * avg_h or cb[2] > fb[2] + cfg.span_gain_margin_h * avg_h:
            continue
        cand_txt = str(cand.get("text_norm") or cand.get("text_raw") or "")
        if is_credit_or_staff_text(cand_txt):
            continue
        if _stitch_sliding_text_pair(cand_txt, first_txt, lang=lang, cfg=cfg) is None:
            continue

        matching_o_occs = [
            o
            for o in o_occs
            if _same_baseline(o["bbox"], fb, eff_h, cfg, require_overlap=False)[0]
            and not is_credit_or_staff_text(str(o.get("text_norm") or o.get("text_raw") or ""))
        ]
        if matching_o_occs:
            best_occs = matching_o_occs
            best_gap = gap

    return best_occs


def _assemble_sliding_sequence(
    seq: list[dict[str, Any]],
    *,
    eff_h: int,
    lang: str,
    cfg: SlidingKaraokeThresholds,
) -> tuple[str, list[int] | None]:
    """Walk ``seq`` chronologically and stitch rightward-expanding frames on the same baseline."""
    cur_text = ""
    cur_bbox: list[int] | None = None
    for idx, occ in enumerate(seq):
        if _occ_confidence(occ) < cfg.min_occ_confidence:
            continue
        txt = _strip_trailing_staff_credit(str(occ.get("text_norm") or occ.get("text_raw") or ""))
        if not txt or is_credit_or_staff_text(txt):
            continue
        nb = occ["bbox"]
        if cur_bbox is None:
            cur_text = txt
            cur_bbox = list(nb)
            continue
        ok_base, avg_h = _same_baseline(cur_bbox, nb, eff_h, cfg, require_overlap=False)
        if not ok_base:
            continue
        # Pure right-anchored shrink: cur_text already spans full horizontal width
        if nb[2] <= cur_bbox[2] + cfg.right_expand_tol_h * avg_h and nb[0] >= cur_bbox[0] - cfg.right_expand_tol_h * avg_h:
            continue
        stitched = _stitch_sliding_text_pair(cur_text, txt, lang=lang, cfg=cfg)
        if stitched:
            if stitched != cur_text:
                cur_text = stitched
                cur_bbox = [
                    min(cur_bbox[0], nb[0]),
                    min(cur_bbox[1], nb[1]),
                    max(cur_bbox[2], nb[2]),
                    max(cur_bbox[3], nb[3]),
                ]
        elif idx == 1 and len(seq) >= 3:
            # First frame was an unrelated/garbled opener; recover cleanly from seq[1]
            cur_text = txt
            cur_bbox = list(nb)
    return cur_text, cur_bbox


def reconstruct_sliding_karaoke_text(
    track: dict[str, Any],
    all_tracks: list[dict[str, Any]],
    medoid: str,
    *,
    segment: dict[str, Any] | None = None,
    lang: str = "ja-Latn",
    frame_height: int = 720,
    sample_interval_ms: int = 1000,
    excluded_track_ids: set[str] | None = None,
    thresholds: SlidingKaraokeThresholds | None = None,
) -> str | None:
    """Reconstruct a full lyric line from geometry-confirmed disappearing/sliding karaoke.

    Triggers ONLY when timestamped occurrence bounding boxes exhibit strictly monotonic
    rightward left-edge retreats with changing text on the same baseline, and the
    stitched span strictly extends beyond the medoid's horizontal pixel footprint.
    Static subtitles, oscillating flicker, and rigid-body pans never trigger.
    """
    cfg = thresholds or DEFAULT_SLIDING_KARAOKE_THRESHOLDS
    eff_h = max(1, int(frame_height or 720))
    raw_occs = [
        o
        for o in (track.get("occurrences") or [])
        if isinstance(o, dict)
        and _valid_bbox(o.get("bbox"))
        and str(o.get("text_norm") or o.get("text_raw") or "").strip()
    ]
    if len(raw_occs) < 2:
        return None

    max_step_gap_ms = max(cfg.min_step_gap_ms, int(round(cfg.step_gap_interval_mult * sample_interval_ms)))

    # Scope strictly to the active segment (matching correct_text's if/elif logic)
    prior_in_track: list[dict[str, Any]] = []
    if segment is not None:
        seg_start = segment.get("start_ms")
        seg_end = segment.get("end_ms")
        target_seg_id = segment.get("segment_id")
        scoped: list[dict[str, Any]] = []
        for o in raw_occs:
            o_sid = o.get("segment_id")
            o_ts = int(o.get("timestamp_ms") or 0)
            if target_seg_id is not None and o_sid is not None:
                in_seg = o_sid == target_seg_id
            elif seg_start is not None and seg_end is not None:
                in_seg = int(seg_start) <= o_ts <= int(seg_end)
            else:
                in_seg = True
            if in_seg:
                scoped.append(o)
            elif (
                seg_start is not None
                and 0 < int(seg_start) - o_ts <= max_step_gap_ms
                and _occ_confidence(o) >= cfg.min_occ_confidence
            ):
                prior_in_track.append(o)
        occs = scoped
    else:
        occs = raw_occs

    if len(occs) < 2:
        return None
    occs.sort(key=lambda o: int(o.get("timestamp_ms") or 0))

    # 1. Strict monotonic rightward-retreat geometry gate (velocity-normalized for any FPS)
    max_monotonic_retreat = 0
    cur_retreat = 0
    saw_text_change_during_retreat = False
    for a, b in zip(occs, occs[1:]):
        dt = int(b.get("timestamp_ms") or 0) - int(a.get("timestamp_ms") or 0)
        if dt <= 0 or dt > max_step_gap_ms:
            cur_retreat = 0
            continue
        ba, bb = a["bbox"], b["bbox"]
        ok_base, avg_h = _same_baseline(ba, bb, eff_h, cfg, require_overlap=True)
        if not ok_base:
            cur_retreat = 0
            continue
        dx1 = bb[0] - ba[0]
        dx2 = bb[2] - ba[2]
        # Any leftward left-edge jump disqualifies oscillating static flicker
        if dx1 < -cfg.monotonic_left_reset_h * avg_h:
            cur_retreat = 0
            continue
        min_dx1 = max(cfg.retreat_dx1_floor_h * avg_h, cfg.retreat_dx1_per_sec_h * avg_h * min(1.0, dt / 1000.0))
        if dx1 >= min_dx1 and dx2 >= -cfg.retreat_max_dx2_shrink_h * avg_h:
            ta_f, _ = _fold_alnum_with_map(str(a.get("text_norm") or a.get("text_raw") or ""))
            tb_f, _ = _fold_alnum_with_map(str(b.get("text_norm") or b.get("text_raw") or ""))
            if ta_f != tb_f:
                cur_retreat += 1
                saw_text_change_during_retreat = True
                if cur_retreat > max_monotonic_retreat:
                    max_monotonic_retreat = cur_retreat

    # Allow 1 retreat inside segment + 1 monotonic high-conf prior lead-in retreat in same track
    if max_monotonic_retreat == 1 and prior_in_track:
        p0 = sorted(prior_in_track, key=lambda o: int(o.get("timestamp_ms") or 0))[-1]
        ba, bb = p0["bbox"], occs[0]["bbox"]
        ok_base, avg_h = _same_baseline(ba, bb, eff_h, cfg, require_overlap=True)
        if ok_base and (bb[0] - ba[0]) >= cfg.span_gain_margin_h * avg_h and (bb[2] - ba[2]) >= cfg.span_gain_margin_h * avg_h:
            ta_f, _ = _fold_alnum_with_map(str(p0.get("text_norm") or p0.get("text_raw") or ""))
            tb_f, _ = _fold_alnum_with_map(str(occs[0].get("text_norm") or occs[0].get("text_raw") or ""))
            if ta_f != tb_f:
                max_monotonic_retreat = 2
                saw_text_change_during_retreat = True

    if max_monotonic_retreat < cfg.min_retreat_steps or not saw_text_change_during_retreat:
        return None

    # 2. Optional backward walk through contiguous monotonic sliding frames in the same track
    seq = list(occs)
    if segment is not None:
        earlier = sorted(
            [
                o
                for o in raw_occs
                if int(o.get("timestamp_ms") or 0) < int(seq[0].get("timestamp_ms") or 0)
                and _occ_confidence(o) >= cfg.min_occ_confidence
            ],
            key=lambda o: int(o.get("timestamp_ms") or 0),
            reverse=True,
        )
        chain_prefix: list[dict[str, Any]] = []
        anchor_occ = seq[0]
        for prev_o in earlier:
            dt = int(anchor_occ.get("timestamp_ms") or 0) - int(prev_o.get("timestamp_ms") or 0)
            if dt <= 0 or dt > max_step_gap_ms:
                break
            ba, bb = prev_o["bbox"], anchor_occ["bbox"]
            ok_base, avg_h = _same_baseline(ba, bb, eff_h, cfg, require_overlap=True)
            if not ok_base:
                break
            min_dx1 = max(cfg.retreat_dx1_floor_h * avg_h, cfg.retreat_dx1_per_sec_h * avg_h * min(1.0, dt / 1000.0))
            if (bb[0] - ba[0]) < min_dx1 or (bb[2] - ba[2]) < -cfg.retreat_max_dx2_shrink_h * avg_h:
                break
            p_txt = str(prev_o.get("text_norm") or prev_o.get("text_raw") or "")
            a_txt = str(anchor_occ.get("text_norm") or anchor_occ.get("text_raw") or "")
            if _stitch_sliding_text_pair(p_txt, a_txt, lang=lang, cfg=cfg) is None:
                break
            chain_prefix.append(prev_o)
            anchor_occ = prev_o
        if chain_prefix:
            chain_prefix.reverse()
            seq = chain_prefix + seq

    # 3. Optional preceding non-accepted opening-half track split by IoU drop
    is_first_segment = (
        segment is None
        or int(segment.get("start_ms") or 0) <= int(track.get("start_ms") or 0) + sample_interval_ms
    )
    prev_track_occs: list[dict[str, Any]] = []
    if is_first_segment and all_tracks:
        prev_track_occs = _find_preceding_opening_occs(
            seq[0],
            track.get("track_id"),
            all_tracks,
            eff_h=eff_h,
            max_step_gap_ms=max_step_gap_ms,
            lang=lang,
            excluded_track_ids=excluded_track_ids,
            cfg=cfg,
        )

    med_clean = _strip_trailing_staff_credit(medoid)
    m_fold, _ = _fold_alnum_with_map(med_clean)
    if not m_fold:
        return None

    # Compute the horizontal pixel footprint already covered by the medoid itself.
    # Reject stitching unless the reconstructed span genuinely covers missing left/right pixels
    # (prevents 1-frame leading glitches on static/panning/2fps wipe-out subtitles from replacing medoid).
    medoid_boxes = [
        o["bbox"]
        for o in occs
        if _fold_alnum_with_map(_strip_trailing_staff_credit(str(o.get("text_norm") or o.get("text_raw") or "")))[0] == m_fold
    ]
    if not medoid_boxes:
        medoid_boxes = [
            o["bbox"]
            for o in occs
            if string_similarity(
                _fold_alnum_with_map(_strip_trailing_staff_credit(str(o.get("text_norm") or o.get("text_raw") or "")))[0],
                m_fold,
            )
            >= 0.85
        ]
    med_min_x1 = min(b[0] for b in medoid_boxes) if medoid_boxes else min(o["bbox"][0] for o in occs)
    med_max_x2 = max(b[2] for b in medoid_boxes) if medoid_boxes else max(o["bbox"][2] for o in occs)
    med_avg_h = (
        sum(max(1.0, float(b[3] - b[1])) for b in medoid_boxes) / len(medoid_boxes)
        if medoid_boxes
        else max(1.0, float(occs[0]["bbox"][3] - occs[0]["bbox"][1]))
    )

    def _validate(candidate_text: str, candidate_bbox: list[int] | None) -> str | None:
        if not candidate_text or candidate_bbox is None or len(candidate_text) <= len(med_clean):
            return None
        # Pixel-span gain check: stitched bbox must extend strictly left or right of medoid's bbox
        gained_left = med_min_x1 > candidate_bbox[0] + cfg.span_gain_margin_h * med_avg_h
        gained_right = med_max_x2 < candidate_bbox[2] - cfg.span_gain_margin_h * med_avg_h
        if not (gained_left or gained_right):
            return None
        s_fold, _ = _fold_alnum_with_map(candidate_text)
        if not s_fold:
            return None
        m_ov = SequenceMatcher(None, m_fold, s_fold, autojunk=False).find_longest_match(
            0, len(m_fold), 0, len(s_fold)
        )
        if (m_ov.size / len(m_fold)) < cfg.medoid_min_overlap_ratio:
            return None
        return candidate_text

    # Try with preceding track first, falling back cleanly to track-local sequence if needed
    if prev_track_occs:
        cand_txt, cand_bbox = _assemble_sliding_sequence(prev_track_occs + seq, eff_h=eff_h, lang=lang, cfg=cfg)
        validated = _validate(cand_txt, cand_bbox)
        if validated is not None:
            return validated

    cand_txt, cand_bbox = _assemble_sliding_sequence(seq, eff_h=eff_h, lang=lang, cfg=cfg)
    return _validate(cand_txt, cand_bbox)


def correct_text(
    track: dict[str, Any],
    all_tracks: list[dict[str, Any]],
    config: CorrectionConfig,
    *,
    vocab: Counter[str] | None = None,
    segment: dict[str, Any] | None = None,
    is_primary_sung_lang: bool = True,
    frame_height: int = 720,
    sample_interval_ms: int = 1000,
    excluded_prev_track_ids: set[str] | None = None,
) -> tuple[str, str, CorrectionInfo]:
    variants: list[tuple[str, float]] = []

    if segment is not None:
        seg_text = (
            segment.get("text")
            or segment.get("corrected_text")
            or (segment.get("text_variants", [""])[0] if segment.get("text_variants") else "")
        )
        seg_conf = float(segment.get("confidence", 0.0))
        if seg_text:
            norm_seg = _normalize_string(seg_text)
            if norm_seg:
                variants.append((norm_seg, seg_conf))

        target_seg_id = segment.get("segment_id")
        seg_start = segment.get("start_ms")
        seg_end = segment.get("end_ms")
        for occ in track.get("occurrences") or []:
            if not isinstance(occ, dict):
                continue
            occ_seg_id = occ.get("segment_id")
            if target_seg_id is not None and occ_seg_id is not None:
                if occ_seg_id != target_seg_id:
                    continue
            elif seg_start is not None and seg_end is not None:
                occ_ts = occ.get("timestamp_ms", -1)
                if occ_ts is None:
                    occ_ts = -1
                if not (int(seg_start) <= int(occ_ts) <= int(seg_end)):
                    continue
            t = occ.get("text_norm") or occ.get("text_raw") or occ.get("text", "")
            c = float(occ.get("confidence", 0.0))
            norm_t = _normalize_string(t)
            if norm_t:
                variants.append((norm_t, c))
    else:
        features = track.get("features") or {}
        if not isinstance(features, dict):
            features = {}
        dom = features.get("dominant_text", "")
        dom_conf = float(features.get("avg_confidence", track.get("confidence", 0.0)))
        if dom:
            norm_dom = _normalize_string(dom)
            if norm_dom:
                variants.append((norm_dom, dom_conf))

        for seg in track.get("segments") or []:
            if not isinstance(seg, dict):
                continue
            t = (
                seg.get("text")
                or seg.get("corrected_text")
                or (seg.get("text_variants", [""])[0] if seg.get("text_variants") else "")
            )
            c = float(seg.get("confidence", 0.0))
            norm_t = _normalize_string(t)
            if norm_t:
                variants.append((norm_t, c))

        for occ in track.get("occurrences") or []:
            if not isinstance(occ, dict):
                continue
            t = occ.get("text_norm") or occ.get("text_raw") or occ.get("text", "")
            c = float(occ.get("confidence", 0.0))
            norm_t = _normalize_string(t)
            if norm_t:
                variants.append((norm_t, c))

    if not variants:
        return "", "", CorrectionInfo(method="none", changed=False)

    raw_text, raw_conf = variants[0]

    # Method: none
    if config.method == "none":
        return raw_text, raw_text, CorrectionInfo(
            method="none",
            changed=False,
            confidence=raw_conf,
        )

    t_feat = track.get("features") if isinstance(track, dict) else getattr(track, "features", {})
    if not isinstance(t_feat, dict):
        t_feat = {}
    track_lang = t_feat.get("lang") or t_feat.get("line_lang") or "en"

    # Clustering, quality weighting and repair all need lexical frequencies,
    # regardless of whether the caller selected dictionary or medoid correction.
    effective_vocab: Mapping[str, int] = (
        vocab if vocab is not None else build_corpus_vocab(all_tracks)
    )

    quality_cache: dict[str, float] = {}
    clusters = _cluster_variants(variants, effective_vocab, quality_cache, lang=track_lang)

    # Weight cluster support by confidence and lexical quality so a repeated
    # merged/garbled variant cannot outvote a single clean variant.
    def _cluster_weight(cluster: list[tuple[str, float]]) -> float:
        return sum(
            conf * (0.5 + 0.5 * _variant_quality(text, effective_vocab, quality_cache, lang=track_lang))
            for text, conf in cluster
        )

    best_cluster = max(clusters, key=_cluster_weight)
    medoid, medoid_conf = _representative(best_cluster, effective_vocab, quality_cache, lang=track_lang)

    stitched = reconstruct_sliding_karaoke_text(
        track,
        all_tracks,
        medoid,
        segment=segment,
        lang=track_lang,
        frame_height=frame_height,
        sample_interval_ms=sample_interval_ms,
        excluded_track_ids=excluded_prev_track_ids,
    )
    if stitched is not None:
        medoid = stitched

    if config.method == "consensus":
        return medoid, raw_text, CorrectionInfo(
            method="consensus",
            changed=(medoid != raw_text),
            confidence=medoid_conf,
        )

    # Suspend destructive Romaji mutation unless explicitly enabled
    if track_lang == "ja-Latn" and not config.repair_romaji:
        cleaned_final = _normalize_string(medoid)
        if not cleaned_final:
            cleaned_final = medoid
        diff_str = f"'{raw_text}' -> '{cleaned_final}'" if cleaned_final != raw_text else ""
        return cleaned_final, raw_text, CorrectionInfo(
            method="consensus",
            changed=(cleaned_final != raw_text),
            confidence=medoid_conf,
            diff=diff_str,
        )

    # Method: dictionary (corpus-derived) + optional conservative NLP repair
    # Pattern for ordinals, short alphanumeric codes, or decade specs (e.g. 1st, 2nd, 3D, 4K, 2U, V8, 90s)
    # that should be preserved as-is rather than being coerced into dictionary words.
    ordinal_or_code_re = re.compile(
        r"^(?:\d+(?:st|nd|rd|th)|\d{1,4}[a-zA-Z]{1,2}|[a-zA-Z]\d{1,4}|\d{2,4}s)$",
        re.IGNORECASE,
    )

    def _replace_token(match: re.Match) -> str:
        tok = match.group(0)
        if _is_cjk(tok) or tok.isdigit() or ordinal_or_code_re.match(tok):
            return tok
        if len(tok) < config.min_token_len:
            return tok

        tok_lower = tok.lower()
        tok_freq = effective_vocab.get(tok_lower, 0)
        if tok_freq >= config.min_vocab_freq:
            return tok

        max_dist = max(1, int(len(tok) * config.max_edit_ratio))
        candidates: list[tuple[str, int]] = []
        min_multiplier = 4 if tok_freq > 0 else 3

        for cand, cand_freq in effective_vocab.items():
            if cand_freq >= min_multiplier * max(1, tok_freq):
                if abs(len(cand) - len(tok_lower)) <= max_dist:
                    dist = _levenshtein(tok_lower, cand)
                    if dist <= max_dist:
                        candidates.append((cand, cand_freq))

        if len(candidates) == 1:
            best_cand = candidates[0][0]
            return _match_casing(best_cand, tok)

        return tok

    if track_lang == "en":
        corrected = re.sub(r"\b\w+\b", _replace_token, medoid)
    else:
        corrected = medoid
    cleaned_final = _normalize_string(corrected)
    if not cleaned_final:
        cleaned_final = medoid

    track_feats = track.get("features") if isinstance(track.get("features"), dict) else {}
    symspell_allowed = get_language_profile(track_lang).allow_symspell_repair
    if symspell_allowed and track_lang == "en" and "allow_symspell" in track_feats:
        symspell_allowed = bool(track_feats["allow_symspell"])

    nlp_policy_allowed = (
        (not is_primary_sung_lang and track_lang == "en" and config.enable_nlp_on_secondary_en)
        or (is_primary_sung_lang and config.enable_nlp_on_primary)
    )

    if config.enable_nlp and symspell_allowed and nlp_policy_allowed and not _is_cjk(cleaned_final):
        repaired = repair_text(
            cleaned_final,
            config=RepairConfig(
                min_token_len=config.nlp_min_token_len,
                max_edit=config.nlp_max_edit,
                split_penalty=config.nlp_split_penalty,
            ),
            vocab=effective_vocab,
            lang=track_lang,
        )
        repaired = _normalize_string(repaired)
        if repaired:
            cleaned_final = repaired
    elif config.enable_nlp and track_lang == "ja-Latn" and not _is_cjk(cleaned_final):
        repaired = _normalize_string(repair_romaji_confusables(cleaned_final))
        if repaired:
            cleaned_final = repaired

    diff_str = f"'{raw_text}' -> '{cleaned_final}'" if cleaned_final != raw_text else ""

    return cleaned_final, raw_text, CorrectionInfo(
        method="dictionary",
        changed=(cleaned_final != raw_text),
        confidence=medoid_conf,
        diff=diff_str,
    )
