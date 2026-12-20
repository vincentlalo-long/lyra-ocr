"""Spatial text layer discovery and dynamic lyric stream vs static overlay classification."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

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

    # 1. Extract spatial centroids and dominant text per track
    track_info = []
    for tr in tracks:
        feat = tr.features or {}
        mc = feat.get("mean_centroid")
        if mc and len(mc) >= 2:
            cx, cy = float(mc[0]), float(mc[1])
        elif tr.bbox and len(tr.bbox) >= 4:
            cx = ((tr.bbox[0] + tr.bbox[2]) / 2.0) / max(1, frame_w)
            cy = ((tr.bbox[1] + tr.bbox[3]) / 2.0) / max(1, frame_h)
        else:
            cx, cy = 0.5, 0.5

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
        track_info.append({"track": tr, "cx": cx, "cy": cy, "text": dom_text, "line_lang": line_lang})

    # 2. Cluster tracks into 2D spatial groups (primarily by Y band, secondarily by horizontal span)
    clusters: list[list[dict]] = []
    for info in track_info:
        best_cluster = None
        best_dist = float("inf")
        for cl in clusters:
            avg_cy = sum(item["cy"] for item in cl) / len(cl)
            avg_cx = sum(item["cx"] for item in cl) / len(cl)
            cy_diff = abs(info["cy"] - avg_cy)
            cx_diff = abs(info["cx"] - avg_cx)
            if cy_diff <= cfg.cluster_cy_tolerance and cx_diff <= cfg.cluster_cx_tolerance:
                dist = cy_diff * cfg.cluster_cy_weight + cx_diff
                if dist < best_dist:
                    best_dist = dist
                    best_cluster = cl

        if best_cluster is not None:
            best_cluster.append(info)
        else:
            clusters.append([info])

    # 3. Analyze each cluster to determine layer kind and dominant language
    layers: list[TextLayer] = []
    cluster_meta: list[dict[str, Any]] = []
    # Sort clusters by mean Y from top to bottom
    clusters.sort(key=lambda cl: sum(item["cy"] for item in cl) / len(cl))

    for layer_id, cl in enumerate(clusters, start=1):
        cys = [item["cy"] for item in cl]
        cxs = [item["cx"] for item in cl]
        cy_min, cy_max = min(cys), max(cys)
        avg_cx = sum(cxs) / len(cxs)
        avg_cy = sum(cys) / len(cys)

        durs = [item["track"].end_ms - item["track"].start_ms for item in cl]
        import statistics

        med_dur = statistics.median(durs) if durs else 0
        std_cx = statistics.pstdev(cxs) if len(cxs) > 1 else 0.0

        texts = [item["text"] for item in cl if item["text"]]
        n_distinct = _count_distinct_texts(texts, sim_threshold=cfg.text_similarity_threshold)
        total_tracks = len(cl)

        # Off-center check: centered lyrics sit in [center_cx_min, center_cx_max].
        # Left/right anime staff credits are sparse/colon-formatted; however, a laser-aligned
        # side lyric column (e.g. MV lyrics right-aligned at cx≈0.74, std_cx≈0.001, >=12 lines)
        # is a genuine dynamic lyric stream and must not be hard-rejected.
        n_credit_like = sum(
            1
            for t in texts
            if ":" in t or bool(re.search(r"\b(?:by|staff|director|produced|music)\b", t, re.IGNORECASE))
        )
        is_aligned_side_lyric = (
            cfg.side_lyric_cx_min <= avg_cx <= cfg.side_lyric_cx_max
            and std_cx <= cfg.side_lyric_max_cx_stddev
            and total_tracks >= cfg.side_lyric_min_tracks
            and n_distinct >= cfg.side_lyric_min_distinct_texts
            and (n_credit_like / max(1, len(texts))) < cfg.side_lyric_max_credit_ratio
        )
        is_off_center = (
            (not is_aligned_side_lyric and (avg_cx < cfg.center_cx_min or avg_cx > cfg.center_cx_max))
            or std_cx > cfg.max_cx_stddev
        )

        # Reject clusters dominated by short uppercase/digit HUD codes (e.g. '00A01', 'CODE-3')
        n_code_noise = sum(
            1
            for t in texts
            if len(t) <= cfg.hud_code_max_len and bool(re.match(r"^[A-Z0-9_\-\.:# ]+$", t))
        )
        is_code_dominated = len(texts) > 0 and (n_code_noise / len(texts)) >= cfg.hud_code_min_ratio

        # Distinguish dynamic lyric stream vs static watermark overlay
        # Dynamic lyric: multiple distinct lines appearing over time, centered, reasonable duration
        if (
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
                "avg_cx": avg_cx,
                "avg_cy": avg_cy,
                "is_code_dominated": is_code_dominated,
                "tracks": cl_tracks,
            }
        )

        # Assign layer metadata back to each track
        for t in cl_tracks:
            t.features["layer_id"] = layer_id
            t.features["layer_kind"] = kind
            t.features["lang"] = layer_lang
            t.features["allow_symspell"] = layer_allow_symspell

    # 4. Rescue sparse companion multi-line wrap bands adjacent to confirmed lyric layers
    lyric_metas = [m for m in cluster_meta if m["layer"].kind == "lyric"]
    for s_meta in cluster_meta:
        s_layer = s_meta["layer"]
        if s_layer.kind != "sparse":
            continue
        if not (cfg.center_cx_min <= s_meta["avg_cx"] <= cfg.center_cx_max) or s_meta["is_code_dominated"]:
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
