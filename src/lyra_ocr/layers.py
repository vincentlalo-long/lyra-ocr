"""Spatial text layer discovery and dynamic lyric stream vs static overlay classification."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

from lyra_ocr.classify import is_credit_or_staff_text
from lyra_ocr.config import DEFAULT_LAYER_DISCOVERY_THRESHOLDS, LayerDiscoveryThresholds
from lyra_ocr.lang import detect_line_lang, predict_layer_lang, vote_layer_lang
from lyra_ocr.track import DetectionOccurrence, TextSegment, TextTrack, string_similarity


@dataclass
class TextLayer:
    """Represents a spatially coherent text band across the video timeline."""

    layer_id: int
    kind: str  # "lyric", "overlay", "sparse"
    lang: str  # e.g. "en", "ja", "ja-Latn", "zh", "und"
    cy_range: tuple[float, float]
    track_ids: list[int]
    n_distinct_texts: int


def _count_distinct_texts(
    texts: Sequence[str],
    sim_threshold: float = DEFAULT_LAYER_DISCOVERY_THRESHOLDS.text_similarity_threshold,
) -> int:
    """Count distinct texts using string similarity clustering."""
    cleaned = [re.sub(r"\s+", " ", t.lower().strip()) for t in texts if t and t.strip()]
    if not cleaned:
        return 0

    clusters: list[str] = []
    for txt in cleaned:
        matched = False
        for rep in clusters:
            if string_similarity(txt, rep) >= sim_threshold:
                matched = True
                break
        if not matched:
            clusters.append(txt)
    return len(clusters)


def _script_family(text: str) -> str:
    """Coarse script bucket for simultaneous credit-wall detection."""
    if not text:
        return "other"
    cjk = sum(
        1
        for ch in text
        if ("\u3040" <= ch <= "\u30ff")
        or ("\u3400" <= ch <= "\u4dbf")
        or ("\u4e00" <= ch <= "\u9fff")
    )
    hangul = sum(1 for ch in text if "\uac00" <= ch <= "\ud7af")
    latin = sum(1 for ch in text if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("\u00c0" <= ch <= "\u024f") or ("\u1e00" <= ch <= "\u1eff"))
    cyrillic = sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")
    best_count, best_name = max(
        ((cjk, "cjk"), (hangul, "hangul"), (latin, "latin"), (cyrillic, "cyrillic")),
        key=lambda kv: kv[0],
    )
    return best_name if best_count > 0 else "other"


def is_in_recurring_lyric_band(
    idx: int,
    items: Sequence[dict[str, Any]],
    cfg: LayerDiscoveryThresholds,
) -> bool:
    """Return True when item ``idx`` sits in a recurring non-simultaneous subtitle band."""
    a = items[idx]
    texts: list[str] = []
    for j, b in enumerate(items):
        if b["script_family"] != a["script_family"]:
            continue
        if abs(b["cy"] - a["cy"]) > cfg.cluster_cy_tolerance:
            continue
        aligned = (
            (0.38 <= a["cx"] <= 0.62 and 0.38 <= b["cx"] <= 0.62 and abs(b["cx"] - a["cx"]) <= 0.08)
            or (a["cx"] < 0.45 and b["cx"] < 0.45 and abs(b["x1"] - a["x1"]) <= 0.03)
            or (a["cx"] > 0.55 and b["cx"] > 0.55 and abs(b["x2"] - a["x2"]) <= 0.03)
        )
        if not aligned:
            continue
        if j != idx:
            ov = min(int(a["end_ms"]), int(b["end_ms"])) - max(int(a["start_ms"]), int(b["start_ms"]))
            if ov > 0:
                continue
        if b["text"] and not is_credit_or_staff_text(b["text"]):
            texts.append(b["text"])
    if len(texts) < cfg.credit_wall_recurring_band_min_distinct:
        return False
    return _count_distinct_texts(texts, sim_threshold=cfg.text_similarity_threshold) >= cfg.credit_wall_recurring_band_min_distinct


def _credit_wall_co_aligned(a: dict[str, Any], b: dict[str, Any], cfg: LayerDiscoveryThresholds) -> bool:
    """Return True when two tracks belong to the same vertical credit-wall column."""
    min_edge = min(abs(a["x1"] - b["x1"]), abs(a["cx"] - b["cx"]), abs(a["x2"] - b["x2"]))
    if min_edge <= cfg.credit_wall_max_edge_diff:
        return True
    horiz_overlap = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]) > 0.0
    return horiz_overlap and abs(a["cx"] - b["cx"]) <= cfg.credit_wall_max_overlap_cx_diff


def detect_credit_wall_indices(
    items: Sequence[dict[str, Any]],
    cfg: LayerDiscoveryThresholds,
) -> set[int]:
    """Identify items appearing inside a simultaneous multi-row credit/cast wall.

    A credit wall renders >= ``credit_wall_min_simultaneous`` contiguous distinct vertical
    rows (max adjacent row gap <= ``credit_wall_max_adj_y_gap``) of the same script family
    simultaneously in the same aligned column spanning at least ``credit_wall_min_y_span``.
    Items sitting inside an established recurring lyric band are protected from contagion.
    """
    n = len(items)
    if n < cfg.credit_wall_min_simultaneous:
        return set()

    flagged: set[int] = set()
    for i, a in enumerate(items):
        a_start, a_end = int(a["start_ms"]), int(a["end_ms"])
        a_dur = max(1, a_end - a_start)
        fam_a = a["script_family"]
        if fam_a == "other":
            continue
        if is_in_recurring_lyric_band(i, items, cfg):
            continue

        co_cys: list[float] = [a["cy"]]
        for j, b in enumerate(items):
            if i == j or b["script_family"] != fam_a:
                continue
            if not _credit_wall_co_aligned(a, b, cfg):
                continue
            b_start, b_end = int(b["start_ms"]), int(b["end_ms"])
            ov = min(a_end, b_end) - max(a_start, b_start)
            if ov <= 0:
                continue
            b_dur = max(1, b_end - b_start)
            union = a_dur + b_dur - ov
            if union > 0 and (ov / union) >= cfg.credit_wall_min_overlap_ratio:
                co_cys.append(b["cy"])

        if len(co_cys) < cfg.credit_wall_min_simultaneous:
            continue
        co_cys.sort()
        # Extract the maximal contiguous vertical chain containing a["cy"] so a distant
        # top/bottom lyric cannot bridge across empty screen space into a credit block.
        chains: list[list[float]] = [[co_cys[0]]]
        for cy_val in co_cys[1:]:
            if (cy_val - chains[-1][-1]) <= cfg.credit_wall_max_adj_y_gap:
                chains[-1].append(cy_val)
            else:
                chains.append([cy_val])
        target_chain = next((ch for ch in chains if a["cy"] in ch), chains[0])
        if len(target_chain) < cfg.credit_wall_min_simultaneous:
            continue
        distinct_rows = 1
        last_cy = target_chain[0]
        for cy_val in target_chain[1:]:
            if (cy_val - last_cy) >= cfg.credit_wall_min_y_sep:
                distinct_rows += 1
                last_cy = cy_val
        y_span = target_chain[-1] - target_chain[0]
        if distinct_rows >= cfg.credit_wall_min_simultaneous and y_span >= cfg.credit_wall_min_y_span:
            flagged.add(i)

    return flagged


def discover_layers(
    tracks: list[TextTrack],
    frame_w: int = 1280,
    frame_h: int = 720,
    video_duration_ms: int = 0,
    *,
    thresholds: LayerDiscoveryThresholds | None = None,
) -> list[TextLayer]:
    """Discover spatial text layers and classify them into dynamic lyrics vs overlays.

    Mutates each track's ``features`` dict with:
    - ``layer_id``: int
    - ``layer_kind``: "lyric" | "overlay" | "sparse"
    - ``lang``: layer-voted dominant language code
    - ``line_lang``: individual line language code
    """
    if not tracks:
        return []

    cfg = thresholds or DEFAULT_LAYER_DISCOVERY_THRESHOLDS
    eff_w = max(1, frame_w)
    eff_h = max(1, frame_h)

    # 1. Extract 3-edge spatial anchors (x1, cx, x2, cy) and dominant text per track
    track_info = []
    for tr in tracks:
        feat = tr.features or {}
        has_bbox = bool(tr.bbox and len(tr.bbox) >= 4 and tr.bbox[2] > tr.bbox[0])
        mc = feat.get("mean_centroid")
        if mc and len(mc) >= 2:
            cx, cy = float(mc[0]), float(mc[1])
        elif has_bbox:
            cx = ((tr.bbox[0] + tr.bbox[2]) / 2.0) / eff_w
            cy = ((tr.bbox[1] + tr.bbox[3]) / 2.0) / eff_h
        else:
            cx, cy = 0.5, 0.5

        if has_bbox:
            x1 = max(0.0, min(1.0, float(tr.bbox[0]) / eff_w))
            x2 = max(0.0, min(1.0, float(tr.bbox[2]) / eff_w))
            h_norm = max(0.0, float(tr.bbox[3] - tr.bbox[1]) / eff_h)
        else:
            x1, x2 = cx, cx
            h_norm = 0.0

        dom_text = feat.get("dominant_text", "")
        if not dom_text:
            if tr.segments and tr.segments[0].text:
                dom_text = tr.segments[0].text
            elif tr.occurrences and tr.occurrences[0].text_norm:
                dom_text = tr.occurrences[0].text_norm
            else:
                dom_text = ""

        line_lang = detect_line_lang(dom_text)
        if tr.features is None:
            tr.features = {}
        tr.features["line_lang"] = line_lang
        track_info.append({
            "track": tr,
            "start_ms": int(tr.start_ms),
            "end_ms": int(tr.end_ms),
            "x1": x1,
            "cx": cx,
            "x2": x2,
            "cy": cy,
            "h_norm": h_norm,
            "has_bbox": has_bbox,
            "text": dom_text,
            "line_lang": line_lang,
            "script_family": _script_family(dom_text),
            "is_credit_wall": False,
        })

    # Detect simultaneous multi-row credit/cast walls before clustering so cast rows
    # never contaminate same-Y lyric streams from earlier in the video.
    credit_wall_indices = detect_credit_wall_indices(track_info, cfg)
    for idx in credit_wall_indices:
        track_info[idx]["is_credit_wall"] = True

    # 2. Cluster tracks into 2D spatial groups (Y band + 3-edge horizontal coherence)
    clusters: list[list[dict]] = []
    for info in track_info:
        best_cluster = None
        best_dist = float("inf")
        for cl in clusters:
            if cl[0]["is_credit_wall"] != info["is_credit_wall"]:
                continue
            avg_cy = sum(item["cy"] for item in cl) / len(cl)
            cy_diff = abs(info["cy"] - avg_cy)
            if cy_diff > cfg.cluster_cy_tolerance:
                continue

            # Never merge vastly different font sizes (e.g. a 22px caption and a 144px title logo)
            if info["h_norm"] > 0.0:
                cl_hs = [item["h_norm"] for item in cl if item["h_norm"] > 0.0]
                if cl_hs:
                    avg_h = sum(cl_hs) / len(cl_hs)
                    if min(info["h_norm"], avg_h) / max(info["h_norm"], avg_h) < 0.45:
                        continue

            avg_cx = sum(item["cx"] for item in cl) / len(cl)
            cx_diff = abs(info["cx"] - avg_cx)
            edge_match = False
            horiz_dist = cx_diff
            if info["has_bbox"] and any(item["has_bbox"] for item in cl):
                bbox_items = [item for item in cl if item["has_bbox"]]
                avg_x1 = sum(item["x1"] for item in bbox_items) / len(bbox_items)
                avg_x2 = sum(item["x2"] for item in bbox_items) / len(bbox_items)
                x1_diff = abs(info["x1"] - avg_x1)
                x2_diff = abs(info["x2"] - avg_x2)
                min_edge_diff = min(x1_diff, x2_diff)
                if min_edge_diff <= cfg.aligned_edge_cluster_tol:
                    edge_match = True
                    horiz_dist = min(cx_diff, min_edge_diff)
                elif (
                    cy_diff <= cfg.karaoke_same_y_tol
                    and cx_diff <= 0.32
                    and info["script_family"] == cl[0]["script_family"]
                    and (
                        min_edge_diff <= 0.05
                        or (
                            (min(info["x2"], avg_x2) - max(info["x1"], avg_x1))
                            >= 0.25 * max(0.01, min(info["x2"] - info["x1"], avg_x2 - avg_x1))
                        )
                    )
                ):
                    edge_match = True
                    horiz_dist = min(cx_diff, min_edge_diff)

            if cx_diff <= cfg.cluster_cx_tolerance or edge_match:
                dist = cy_diff * cfg.cluster_cy_weight + horiz_dist
                if dist < best_dist:
                    best_dist = dist
                    best_cluster = cl

        if best_cluster is not None:
            best_cluster.append(info)
        else:
            clusters.append([info])

    # 3. Analyze each cluster to determine layer kind and dominant language
    from lyra_ocr.classify import is_credit_or_staff_text

    layers: list[TextLayer] = []
    cluster_meta: list[dict[str, Any]] = []
    # Sort clusters by mean Y from top to bottom
    clusters.sort(key=lambda cl: sum(item["cy"] for item in cl) / len(cl))

    import statistics

    for layer_id, cl in enumerate(clusters, start=1):
        cys = [item["cy"] for item in cl]
        cxs = [item["cx"] for item in cl]
        x1s = [item["x1"] for item in cl]
        x2s = [item["x2"] for item in cl]
        cy_min, cy_max = min(cys), max(cys)
        avg_cx = sum(cxs) / len(cxs)
        avg_cy = sum(cys) / len(cys)
        avg_x1 = sum(x1s) / len(x1s)
        avg_x2 = sum(x2s) / len(x2s)

        durs = [item["track"].end_ms - item["track"].start_ms for item in cl]
        med_dur = statistics.median(durs) if durs else 0
        std_cx = statistics.pstdev(cxs) if len(cxs) > 1 else 0.0
        bbox_items = [item for item in cl if item["has_bbox"]]
        if len(bbox_items) >= max(2, len(cl) // 2):
            std_x1 = statistics.pstdev([item["x1"] for item in bbox_items])
            std_x2 = statistics.pstdev([item["x2"] for item in bbox_items])
            best_align_std = min(std_cx, std_x1, std_x2)
        else:
            std_x1 = std_cx
            std_x2 = std_cx
            best_align_std = std_cx

        is_credit_wall_cluster = any(item["is_credit_wall"] for item in cl)
        texts = [item["text"] for item in cl if item["text"]]
        n_distinct = _count_distinct_texts(texts, sim_threshold=cfg.text_similarity_threshold)
        total_tracks = len(cl)

        # Position-invariant 3-edge typography alignment check:
        # Accept centered streams [center_cx_min, center_cx_max] OR any tightly aligned
        # left-edge (x1), center (cx), or right-edge (x2) dynamic lyric stream that is
        # neither credit-formatted nor part of a simultaneous credit wall.
        n_credit_like = sum(
            1
            for t in texts
            if ":" in t
            or bool(re.search(r"\b(?:by|staff|director|produced|music)\b", t, re.IGNORECASE))
            or is_credit_or_staff_text(t)
        )
        is_credit_dominated = len(texts) > 0 and (n_credit_like / len(texts)) >= cfg.side_lyric_max_credit_ratio
        credit_ratio_ok = not is_credit_dominated
        is_aligned_side_lyric = (
            not is_credit_wall_cluster
            and credit_ratio_ok
            and (
                (
                    cfg.side_lyric_cx_min <= avg_cx <= cfg.side_lyric_cx_max
                    and std_cx <= cfg.side_lyric_max_cx_stddev
                    and total_tracks >= cfg.side_lyric_min_tracks
                    and n_distinct >= cfg.side_lyric_min_distinct_texts
                )
                or (
                    best_align_std <= cfg.aligned_edge_max_stddev
                    and total_tracks >= cfg.aligned_edge_min_tracks
                    and n_distinct >= cfg.aligned_edge_min_distinct_texts
                )
            )
        )
        is_off_center = (
            is_credit_wall_cluster
            or (not is_aligned_side_lyric and (avg_cx < cfg.center_cx_min or avg_cx > cfg.center_cx_max))
            or best_align_std > cfg.max_cx_stddev
        )

        # Reject clusters dominated by short uppercase/digit HUD codes (e.g. '00A01', 'CODE-3')
        n_code_noise = sum(
            1
            for t in texts
            if len(t) <= cfg.hud_code_max_len and bool(re.match(r"^[A-Z0-9_\-\.:# ]+$", t))
        )
        is_code_dominated = len(texts) > 0 and (n_code_noise / len(texts)) >= cfg.hud_code_min_ratio

        # Distinguish dynamic lyric stream vs static watermark / credit-wall overlay
        if is_credit_wall_cluster or is_credit_dominated:
            kind = "overlay"
        elif (
            total_tracks >= cfg.lyric_min_tracks
            and not is_off_center
            and not is_code_dominated
            and (n_distinct >= cfg.lyric_min_distinct_texts or total_tracks >= cfg.lyric_alt_min_tracks)
            and (n_distinct / max(1, total_tracks)) >= cfg.lyric_min_distinct_ratio
            and med_dur >= cfg.lyric_min_median_dur_ms
        ):
            kind = "lyric"
        elif total_tracks >= cfg.overlay_min_tracks and (
            n_distinct <= cfg.overlay_max_distinct_texts
            or (
                total_tracks >= cfg.lyric_min_tracks
                and (n_distinct / max(1, total_tracks)) < cfg.lyric_min_distinct_ratio
            )
            or is_off_center
            or is_code_dominated
            or med_dur < cfg.lyric_min_median_dur_ms
        ):
            kind = "overlay"
        else:
            kind = "sparse"

        layer_pred = predict_layer_lang(texts) if texts else None
        layer_lang = (
            layer_pred.lang
            if layer_pred is not None
            else vote_layer_lang([item["line_lang"] for item in cl])
        )
        layer_allow_symspell = layer_pred.allow_symspell if layer_pred is not None else False

        layer = TextLayer(
            layer_id=layer_id,
            kind=kind,
            lang=layer_lang,
            cy_range=(round(cy_min, 4), round(cy_max, 4)),
            track_ids=[item["track"].track_id for item in cl],
            n_distinct_texts=n_distinct,
        )
        layers.append(layer)
        cl_tracks = [item["track"] for item in cl]
        cluster_meta.append(
            {
                "layer": layer,
                "avg_x1": avg_x1,
                "avg_cx": avg_cx,
                "avg_x2": avg_x2,
                "avg_cy": avg_cy,
                "is_code_dominated": is_code_dominated,
                "is_credit_wall": is_credit_wall_cluster,
                "tracks": cl_tracks,
            }
        )

        # Assign layer metadata back to each track
        for t in cl_tracks:
            t.features["layer_id"] = layer_id
            t.features["layer_kind"] = kind
            t.features["lang"] = layer_lang
            t.features["allow_symspell"] = layer_allow_symspell
            if is_credit_wall_cluster:
                t.features["is_credit_wall"] = True

    # 4. Rescue sparse companion multi-line wrap bands adjacent to confirmed lyric layers
    from lyra_ocr.classify import is_credit_or_staff_text

    lyric_metas = [m for m in cluster_meta if m["layer"].kind == "lyric"]
    for s_meta in cluster_meta:
        s_layer = s_meta["layer"]
        if s_layer.kind != "sparse" or s_meta["is_code_dominated"] or s_meta["is_credit_wall"]:
            continue
        s_texts = [
            str((t.features or {}).get("dominant_text") or "")
            for t in s_meta["tracks"]
            if (t.features or {}).get("dominant_text")
        ]
        if s_texts:
            n_staff = sum(1 for txt in s_texts if is_credit_or_staff_text(txt))
            if (n_staff / len(s_texts)) >= cfg.side_lyric_max_credit_ratio:
                continue

        for l_meta in lyric_metas:
            l_layer = l_meta["layer"]
            if (
                s_layer.lang != l_layer.lang
                and s_layer.lang not in ("und", "und-Latn")
                and l_layer.lang not in ("und", "und-Latn")
            ):
                continue
            y_dist = abs(s_meta["avg_cy"] - l_meta["avg_cy"])
            if not (cfg.companion_y_dist_min <= y_dist <= cfg.companion_y_dist_max):
                continue
            aligned_with_parent = (
                (
                    cfg.center_cx_min <= s_meta["avg_cx"] <= cfg.center_cx_max
                    and cfg.center_cx_min <= l_meta["avg_cx"] <= cfg.center_cx_max
                    and abs(s_meta["avg_cx"] - l_meta["avg_cx"]) <= 0.15
                )
                or (
                    s_meta["avg_cx"] < 0.45
                    and l_meta["avg_cx"] < 0.45
                    and abs(s_meta["avg_x1"] - l_meta["avg_x1"]) <= 0.06
                )
                or (
                    s_meta["avg_cx"] > 0.55
                    and l_meta["avg_cx"] > 0.55
                    and abs(s_meta["avg_x2"] - l_meta["avg_x2"]) <= 0.06
                )
            )
            if not aligned_with_parent:
                continue

            has_overlap = False
            for ts in s_meta["tracks"]:
                s_dur = max(1, ts.end_ms - ts.start_ms)
                for tl in l_meta["tracks"]:
                    l_dur = max(1, tl.end_ms - tl.start_ms)
                    ov = min(ts.end_ms, tl.end_ms) - max(ts.start_ms, tl.start_ms)
                    if ov > 0 and (ov / min(s_dur, l_dur)) >= cfg.companion_min_time_overlap_ratio:
                        has_overlap = True
                        break
                if has_overlap:
                    break

            if has_overlap:
                s_layer.kind = "lyric"
                if s_layer.lang in ("und", "und-Latn") and l_layer.lang not in ("und", "und-Latn"):
                    s_layer.lang = l_layer.lang
                inherited_symspell = (
                    l_meta["tracks"][0].features.get("allow_symspell", False)
                    if l_meta["tracks"]
                    else False
                )
                for t in s_meta["tracks"]:
                    t.features["layer_kind"] = "lyric"
                    t.features["lang"] = s_layer.lang
                    if s_layer.lang == l_layer.lang:
                        t.features["allow_symspell"] = inherited_symspell
                break

    return layers


def refresh_dict_tracks_layers(
    tracks: list[dict[str, Any]],
    frame_w: int = 1280,
    frame_h: int = 720,
    duration_ms: int = 0,
    *,
    thresholds: LayerDiscoveryThresholds | None = None,
) -> None:
    """Re-run line language detection and spatial layer voting on dict tracks in-place.

    Updates ``layer_id``, ``layer_kind``, ``lang``, and ``line_lang`` inside each
    track's ``features`` dict without dropping any existing feature keys.
    When every track already carries an explicit ``layer_id`` (e.g. from prior
    layering or hand-crafted fixtures), existing ``layer_id`` values are preserved
    and ``lang`` is re-voted per existing layer.
    """
    if not tracks:
        return

    valid_pairs: list[tuple[dict[str, Any], TextTrack]] = []
    for idx, d in enumerate(tracks):
        if not isinstance(d, dict):
            continue
        features = d.get("features")
        if not isinstance(features, dict):
            features = {}
            d["features"] = features

        raw_bbox = d.get("bbox")
        bbox = (
            [int(x) for x in raw_bbox[:4]]
            if isinstance(raw_bbox, list) and len(raw_bbox) >= 4
            else [0, 0, 0, 0]
        )

        segments: list[TextSegment] = []
        for s_idx, seg in enumerate(d.get("segments") or []):
            if not isinstance(seg, dict):
                continue
            seg_text = str(seg.get("text") or "")
            if seg_text:
                segments.append(
                    TextSegment(
                        segment_id=int(seg.get("segment_id") if seg.get("segment_id") is not None else s_idx),
                        start_ms=int(seg.get("start_ms") or d.get("start_ms") or 0),
                        end_ms=int(seg.get("end_ms") or d.get("end_ms") or 0),
                        text=seg_text,
                        confidence=float(seg.get("confidence") or 0.0),
                        num_occurrences=int(seg.get("num_occurrences") or 1),
                    )
                )
                break

        occurrences: list[DetectionOccurrence] = []
        for occ in d.get("occurrences") or []:
            if not isinstance(occ, dict):
                continue
            occ_text = str(occ.get("text_norm") or occ.get("text_raw") or "")
            if occ_text:
                occurrences.append(
                    DetectionOccurrence(
                        frame_id=int(occ.get("frame_id") or 0),
                        timestamp_ms=int(occ.get("timestamp_ms") or 0),
                        polygon=occ.get("polygon") or [],
                        bbox=occ.get("bbox") or bbox,
                        text_raw=str(occ.get("text_raw") or occ_text),
                        text_norm=occ_text,
                        confidence=float(occ.get("confidence") or 0.0),
                        model_id=str(occ.get("model_id") or ""),
                        script=str(occ.get("script") or ""),
                    )
                )
                break

        tid = d.get("track_id") if d.get("track_id") is not None else idx
        proxy = TextTrack(
            track_id=tid,
            start_ms=int(d.get("start_ms") or 0),
            end_ms=int(d.get("end_ms") or 0),
            bbox=bbox,
            occurrences=occurrences,
            segments=segments,
            features=dict(features),
        )
        valid_pairs.append((d, proxy))

    if not valid_pairs:
        return

    eff_w = max(1, int(frame_w or 1280))
    eff_h = max(1, int(frame_h or 720))
    eff_dur = max(0, int(duration_ms or 0))
    all_have_layer_id = all(d["features"].get("layer_id") is not None for d, _ in valid_pairs)
    needs_layer_discovery = (not all_have_layer_id) or any(
        d["features"].get("layer_kind") in (None, "sparse") for d, _ in valid_pairs
    )

    if needs_layer_discovery:
        discover_layers(
            [proxy for _, proxy in valid_pairs],
            frame_w=eff_w,
            frame_h=eff_h,
            video_duration_ms=eff_dur,
            thresholds=thresholds,
        )
    else:
        for _, proxy in valid_pairs:
            dom_text = (proxy.features or {}).get("dominant_text", "")
            if not dom_text:
                if proxy.segments and proxy.segments[0].text:
                    dom_text = proxy.segments[0].text
                elif proxy.occurrences and proxy.occurrences[0].text_norm:
                    dom_text = proxy.occurrences[0].text_norm
            proxy.features["line_lang"] = detect_line_lang(dom_text)

    if not all_have_layer_id:
        for d, proxy in valid_pairs:
            feat = d["features"]
            for key in ("layer_id", "layer_kind", "lang", "line_lang"):
                if key in proxy.features:
                    feat[key] = proxy.features[key]
        return

    by_layer: dict[Any, list[tuple[dict[str, Any], TextTrack]]] = defaultdict(list)
    for d, proxy in valid_pairs:
        feat = d["features"]
        feat["line_lang"] = proxy.features.get("line_lang", "und")
        if feat.get("layer_kind") is None and "layer_kind" in proxy.features:
            feat["layer_kind"] = proxy.features["layer_kind"]
        elif feat.get("layer_kind") == "sparse" and proxy.features.get("layer_kind") == "lyric":
            feat["layer_kind"] = "lyric"
        by_layer[feat["layer_id"]].append((d, proxy))

    for items in by_layer.values():
        layer_texts: list[str] = []
        for d, proxy in items:
            txt = d["features"].get("dominant_text") or ""
            if not txt and proxy.segments:
                txt = proxy.segments[0].text
            if not txt and proxy.occurrences:
                txt = proxy.occurrences[0].text_norm or ""
            if txt and txt.strip():
                layer_texts.append(txt)
        layer_pred = predict_layer_lang(layer_texts) if layer_texts else None
        voted_lang = (
            layer_pred.lang
            if layer_pred is not None
            else vote_layer_lang([d["features"]["line_lang"] for d, _ in items])
        )
        voted_allow_symspell = layer_pred.allow_symspell if layer_pred is not None else False
        for d, _ in items:
            d["features"]["lang"] = voted_lang
            d["features"]["allow_symspell"] = voted_allow_symspell
