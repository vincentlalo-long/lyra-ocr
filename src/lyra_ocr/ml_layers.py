"""Scale-invariant em-normalized, CIELAB color/stroke, temporal-exclusivity HDBSCAN layer discovery.

Replaces fixed screen-fraction spatial thresholds (``cy_tol=0.030``, ``center_cx``) with:
1. Typographic ``em``-normalized vertical, size, and 3-edge horizontal distances invariant
   to resolution scaling and aspect ratio (9:16 vertical vs 16:9 horizontal).
2. Foreground CIELAB ``(L*, a*, b*)`` + stroke-contrast descriptors sampled from frame crops
   via border-background Otsu + 2-means outline peeling so color-coded dual-vocal singers
   at identical ``(cx, cy)`` separate cleanly (with graceful geometry-only fallback).
3. Must-not-link temporal-exclusivity repulsion + ``sklearn.cluster.HDBSCAN(metric="precomputed")``
   with strict post-verification so stacked bilingual/dual-vocal layers never collapse.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from sklearn.cluster import HDBSCAN

from lyra_ocr.classify import (
    classify_track,
    is_credit_or_staff_text,
    strip_trailing_staff_credit,
)
from lyra_ocr.config import DEFAULT_LAYER_DISCOVERY_THRESHOLDS, LayerDiscoveryThresholds
from lyra_ocr.lang import detect_line_lang, predict_layer_lang, vote_layer_lang
from lyra_ocr.layers import (
    TextLayer,
    _count_distinct_texts,
    _script_family,
    detect_credit_wall_indices,
)
from lyra_ocr.track import (
    DetectionOccurrence,
    TextSegment,
    TextTrack,
    bbox_iou,
    string_similarity,
)


@dataclass(frozen=True)
class MLLayerConfig:
    """Hyperparameters for em-normalized CIELAB HDBSCAN layer discovery."""

    # Geometry distance weights (in typographic em units)
    w_y_em: float = 1.65
    w_h_log: float = 2.20
    w_x_near: float = 0.10
    w_x_mid: float = 0.25
    w_x_far: float = 0.55
    x_near_em: float = 1.50
    x_mid_em: float = 4.00
    same_baseline_dy_em: float = 0.50
    same_baseline_x_cap: float = 0.35

    # CIELAB foreground color separation (chromatic hue-focused to ignore AMV luminance shifts)
    use_color: bool = True
    max_color_samples_per_track: int = 3
    color_l_weight: float = 0.25
    color_chroma_weight: float = 1.25
    color_min_chroma: float = 26.0
    color_min_contrast: float = 0.22
    color_deadzone_de: float = 24.0
    color_scale_de: float = 18.0
    color_must_not_link_de: float = 46.0

    # Temporal-exclusivity & script repulsion
    temporal_overlap_repulsion_ratio: float = 0.50
    must_not_link_penalty: float = 8.50
    credit_wall_penalty: float = 10.00
    script_mismatch_penalty: float = 2.00

    # HDBSCAN & epsilon condensation
    min_cluster_size: int = 3
    min_samples: int = 2
    cluster_selection_epsilon: float = 1.15
    attach_max_dist: float = 1.15
    fallback_merge_dist: float = 1.15

    # Scale-invariant layer-kind classification
    max_edge_std_em: float = 2.60
    tight_baseline_cy_std_em: float = 0.40
    tight_baseline_max_edge_std_em: float = 4.50
    max_cy_std_em: float = 1.35
    credit_wall_cluster_min_rows: int = 5
    credit_wall_cluster_min_span_em: float = 5.0
    credit_wall_cluster_min_track_frac: float = 0.45
    sparse_giant_scale_ratio: float = 2.40
    companion_dy_em_min: float = 0.70
    companion_dy_em_max: float = 2.30
    companion_edge_diff_em_max: float = 2.50


DEFAULT_ML_LAYER_CONFIG = MLLayerConfig()


@dataclass(frozen=True)
class ColorDescriptor:
    """Foreground stroke CIELAB descriptor extracted from track crops."""

    l_star: float
    a_star: float
    b_star: float
    stroke_contrast: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.l_star, self.a_star, self.b_star)


def _deterministic_2means_lab(pixels: np.ndarray, n_iter: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 2-means clustering on Nx3 CIELAB pixels without RNG."""
    # Initialize centers at extreme luminance/chroma projections for full determinism.
    chroma = np.sqrt(pixels[:, 1] ** 2 + pixels[:, 2] ** 2)
    proj = pixels[:, 0] + 0.5 * chroma
    c0 = pixels[int(np.argmin(proj))].copy()
    c1 = pixels[int(np.argmax(proj))].copy()
    labels = np.zeros(len(pixels), dtype=np.int32)
    for _ in range(n_iter):
        d0 = np.sum((pixels - c0) ** 2, axis=1)
        d1 = np.sum((pixels - c1) ** 2, axis=1)
        new_labels = (d1 < d0).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        m0 = labels == 0
        m1 = labels == 1
        if np.any(m0):
            c0 = np.mean(pixels[m0], axis=0)
        if np.any(m1):
            c1 = np.mean(pixels[m1], axis=0)
    return c0, c1, labels


def extract_crop_lab_descriptor(crop_bgr: np.ndarray) -> ColorDescriptor | None:
    """Extract foreground text CIELAB (L*, a*, b*) and stroke contrast from a BGR crop.

    Separates text strokes from the local border background using Otsu thresholding on
    LAB distance from the border median, then peels dark outlines from bright/colored
    interior fills via deterministic 2-means when foreground variance is bimodal.
    """
    if crop_bgr is None or crop_bgr.ndim != 3 or crop_bgr.shape[2] < 3:
        return None
    h, w = crop_bgr.shape[:2]
    if h < 4 or w < 4:
        return None

    lab_u8 = cv2.cvtColor(crop_bgr[:, :, :3], cv2.COLOR_BGR2LAB)
    lab = np.empty((h, w, 3), dtype=np.float32)
    lab[:, :, 0] = lab_u8[:, :, 0].astype(np.float32) * (100.0 / 255.0)
    lab[:, :, 1] = lab_u8[:, :, 1].astype(np.float32) - 128.0
    lab[:, :, 2] = lab_u8[:, :, 2].astype(np.float32) - 128.0

    by = max(1, min(h // 6, 3))
    bx = max(1, min(w // 10, 3))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:by, :] = True
    border_mask[-by:, :] = True
    border_mask[:, :bx] = True
    border_mask[:, -bx:] = True
    border_pixels = lab[border_mask]
    if len(border_pixels) == 0:
        return None
    bg_lab = np.median(border_pixels, axis=0)

    d_bg = np.linalg.norm(lab - bg_lab, axis=-1)
    max_d = float(np.max(d_bg))
    if max_d < 3.0:
        # Low-contrast or uniform patch: still report median LAB with near-zero contrast.
        med = np.median(lab.reshape(-1, 3), axis=0)
        return ColorDescriptor(
            l_star=float(med[0]),
            a_star=float(med[1]),
            b_star=float(med[2]),
            stroke_contrast=round(max_d / 100.0, 4),
        )

    d_u8 = np.clip((d_bg / max_d) * 255.0, 0, 255).astype(np.uint8)
    otsu_t, _ = cv2.threshold(d_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg_mask = d_u8 >= max(1, int(otsu_t))

    total_px = h * w
    fg_count = int(np.sum(fg_mask))
    if fg_count < 4 or fg_count > int(0.85 * total_px):
        thresh = float(np.percentile(d_bg, 75.0))
        fg_mask = d_bg >= max(thresh, 1e-3)
        fg_count = int(np.sum(fg_mask))
        if fg_count < 4:
            return None

    fg_pixels = lab[fg_mask]
    fg_dists = d_bg[fg_mask]
    stroke_contrast = float(np.median(fg_dists)) / 100.0

    # Outline peeling: colored/white karaoke text often carries a dark outline stroke.
    if len(fg_pixels) >= 16:
        fg_chroma = np.sqrt(fg_pixels[:, 1] ** 2 + fg_pixels[:, 2] ** 2)
        if float(np.std(fg_pixels[:, 0])) > 16.0 or float(np.std(fg_chroma)) > 14.0:
            c0, c1, labels = _deterministic_2means_lab(fg_pixels)
            center_sep = float(np.linalg.norm(c0 - c1))
            n0 = int(np.sum(labels == 0))
            n1 = int(np.sum(labels == 1))
            if center_sep >= 22.0 and n0 >= 4 and n1 >= 4:
                c0_chroma = float(math.hypot(c0[1], c0[2]))
                c1_chroma = float(math.hypot(c1[1], c1[2]))
                # Prefer bright/chromatic fill over dark achromatic outline.
                c0_dark_outline = c0[0] < 28.0 and c0_chroma < 18.0
                c1_dark_outline = c1[0] < 28.0 and c1_chroma < 18.0
                if c0_dark_outline and not c1_dark_outline:
                    chosen = fg_pixels[labels == 1]
                elif c1_dark_outline and not c0_dark_outline:
                    chosen = fg_pixels[labels == 0]
                else:
                    # Otherwise prefer cluster with stronger chroma/distance from bg.
                    s0 = float(np.linalg.norm(c0 - bg_lab)) + 0.5 * c0_chroma
                    s1 = float(np.linalg.norm(c1 - bg_lab)) + 0.5 * c1_chroma
                    chosen = fg_pixels[labels == (0 if s0 >= s1 else 1)]
                fg_pixels = chosen

    med_fg = np.median(fg_pixels, axis=0)
    return ColorDescriptor(
        l_star=round(float(med_fg[0]), 2),
        a_star=round(float(med_fg[1]), 2),
        b_star=round(float(med_fg[2]), 2),
        stroke_contrast=round(stroke_contrast, 4),
    )


def _load_frame_index_map(artifact_dir: Path) -> dict[int, Path]:
    """Load frame_id -> image Path mapping from frame_index.json if available."""
    mapping: dict[int, Path] = {}
    idx_path = artifact_dir / "frame_index.json"
    if idx_path.is_file():
        try:
            raw = json.loads(idx_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for entry in raw:
                    if not isinstance(entry, dict):
                        continue
                    fid = entry.get("frame_id")
                    img_rel = entry.get("image_path")
                    if fid is not None and img_rel:
                        p = Path(img_rel)
                        if not p.is_absolute():
                            p = artifact_dir / p
                        mapping[int(fid)] = p
        except Exception:
            pass
    return mapping


def _select_representative_occurrences(
    track: TextTrack,
    max_samples: int = 3,
) -> list[tuple[int, list[int]]]:
    """Pick up to ``max_samples`` (frame_id, bbox) samples per track for color extraction."""
    valid: list[tuple[int, float, list[int]]] = []
    for occ in track.occurrences or []:
        bb = occ.bbox
        if isinstance(bb, list) and len(bb) >= 4 and bb[2] > bb[0] and bb[3] > bb[1]:
            valid.append((int(occ.frame_id), float(occ.confidence), [int(x) for x in bb[:4]]))
    if not valid:
        return []
    if len(valid) <= max_samples:
        return [(fid, bb) for fid, _, bb in valid]

    # Sample evenly across track lifespan, prioritizing higher confidence in each slice.
    n = len(valid)
    chosen: list[tuple[int, list[int]]] = []
    seen_fids: set[int] = set()
    for k in range(max_samples):
        lo = (k * n) // max_samples
        hi = max(lo + 1, ((k + 1) * n) // max_samples)
        best = max(valid[lo:hi], key=lambda item: (item[1], -item[0]))
        if best[0] not in seen_fids:
            chosen.append((best[0], best[2]))
            seen_fids.add(best[0])
    return chosen


def extract_tracks_color_descriptors(
    tracks: Sequence[TextTrack],
    *,
    artifact_dir: str | Path | None = None,
    frame_images: Mapping[int, np.ndarray] | None = None,
    max_samples_per_track: int = 3,
) -> dict[int, ColorDescriptor]:
    """Batch-extract foreground CIELAB descriptors keyed by index in ``tracks``.

    Groups crop requests by ``frame_id`` so each JPEG frame is decoded at most once.
    Returns an empty dict cleanly when neither ``frame_images`` nor on-disk frames exist.
    """
    if not tracks:
        return {}

    art_path = Path(artifact_dir) if artifact_dir is not None else None
    frames_dir = (art_path / "frames") if art_path is not None else None
    has_disk_frames = frames_dir is not None and frames_dir.is_dir()
    if frame_images is None and not has_disk_frames:
        return {}

    frame_map = _load_frame_index_map(art_path) if (art_path is not None and has_disk_frames) else {}
    requests_by_fid: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
    for idx, tr in enumerate(tracks):
        for fid, bb in _select_representative_occurrences(tr, max_samples=max_samples_per_track):
            requests_by_fid[fid].append((idx, bb))

    if not requests_by_fid:
        return {}

    per_track_samples: dict[int, list[ColorDescriptor]] = defaultdict(list)
    for fid in sorted(requests_by_fid.keys()):
        img: np.ndarray | None = None
        if frame_images is not None and fid in frame_images:
            img = frame_images[fid]
        elif has_disk_frames and frames_dir is not None:
            img_path = frame_map.get(fid)
            if img_path is None:
                cand = frames_dir / f"frame_{fid + 1:06d}.jpg"
                if cand.is_file():
                    img_path = cand
            if img_path is not None and img_path.is_file():
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        ih, iw = img.shape[:2]
        for idx, bb in requests_by_fid[fid]:
            x1 = max(0, min(iw - 1, int(bb[0])))
            y1 = max(0, min(ih - 1, int(bb[1])))
            x2 = max(x1 + 1, min(iw, int(bb[2])))
            y2 = max(y1 + 1, min(ih, int(bb[3])))
            crop = img[y1:y2, x1:x2]
            desc = extract_crop_lab_descriptor(crop)
            if desc is not None:
                per_track_samples[idx].append(desc)

    result: dict[int, ColorDescriptor] = {}
    for idx, descs in per_track_samples.items():
        if not descs:
            continue
        result[idx] = ColorDescriptor(
            l_star=round(float(statistics.median(d.l_star for d in descs)), 2),
            a_star=round(float(statistics.median(d.a_star for d in descs)), 2),
            b_star=round(float(statistics.median(d.b_star for d in descs)), 2),
            stroke_contrast=round(float(statistics.median(d.stroke_contrast for d in descs)), 4),
        )
    return result


def lab_color_distance(
    c1: ColorDescriptor | tuple[float, float, float] | None,
    c2: ColorDescriptor | tuple[float, float, float] | None,
    *,
    l_weight: float = 0.25,
    chroma_weight: float = 1.25,
    min_chroma: float = 26.0,
    min_contrast: float = 0.22,
) -> float:
    """Chromaticity-gated CIELAB distance (separates color-coded singers, ignores AMV luminance bleed)."""
    if c1 is None or c2 is None:
        return 0.0
    if isinstance(c1, ColorDescriptor) and isinstance(c2, ColorDescriptor):
        if min(c1.stroke_contrast, c2.stroke_contrast) < min_contrast:
            return 0.0
    l1, a1, b1 = c1.as_tuple() if isinstance(c1, ColorDescriptor) else c1
    l2, a2, b2 = c2.as_tuple() if isinstance(c2, ColorDescriptor) else c2
    chroma1 = math.hypot(a1, b1)
    chroma2 = math.hypot(a2, b2)
    if max(chroma1, chroma2) < min_chroma:
        return 0.0
    dl = l1 - l2
    da = a1 - a2
    db = b1 - b2
    return float(math.sqrt(l_weight * dl * dl + chroma_weight * (da * da + db * db)))


def _soft_x_distance_em(dx_em: float, cfg: MLLayerConfig) -> float:
    """Piecewise-linear em-normalized horizontal alignment distance."""
    if dx_em <= cfg.x_near_em:
        return cfg.w_x_near * dx_em
    base1 = cfg.w_x_near * cfg.x_near_em
    if dx_em <= cfg.x_mid_em:
        return base1 + cfg.w_x_mid * (dx_em - cfg.x_near_em)
    base2 = base1 + cfg.w_x_mid * (cfg.x_mid_em - cfg.x_near_em)
    return base2 + cfg.w_x_far * (dx_em - cfg.x_mid_em)


def _extract_track_geometry(
    tr: TextTrack,
    eff_w: int,
    eff_h: int,
) -> dict[str, Any]:
    """Compute robust median pixel and normalized bbox geometry for a track."""
    occ_boxes = [
        o.bbox
        for o in (tr.occurrences or [])
        if isinstance(o.bbox, list) and len(o.bbox) >= 4 and o.bbox[2] > o.bbox[0] and o.bbox[3] > o.bbox[1]
    ]
    has_bbox = False
    if occ_boxes:
        has_bbox = True
        x1_px = float(statistics.median(b[0] for b in occ_boxes))
        y1_px = float(statistics.median(b[1] for b in occ_boxes))
        x2_px = float(statistics.median(b[2] for b in occ_boxes))
        y2_px = float(statistics.median(b[3] for b in occ_boxes))
    elif tr.bbox and len(tr.bbox) >= 4 and tr.bbox[2] > tr.bbox[0] and tr.bbox[3] > tr.bbox[1]:
        has_bbox = True
        x1_px, y1_px, x2_px, y2_px = (float(tr.bbox[k]) for k in range(4))
    else:
        feat = tr.features or {}
        mc = feat.get("mean_centroid")
        cx = float(mc[0]) if (mc and len(mc) >= 2) else 0.5
        cy = float(mc[1]) if (mc and len(mc) >= 2) else 0.5
        default_h = max(4.0, 0.045 * eff_h)
        cx_px = cx * eff_w
        cy_px = cy * eff_h
        x1_px = cx_px - default_h
        x2_px = cx_px + default_h
        y1_px = cy_px - 0.5 * default_h
        y2_px = cy_px + 0.5 * default_h

    h_px = max(2.0, y2_px - y1_px)
    w_px = max(2.0, x2_px - x1_px)
    cx_px = 0.5 * (x1_px + x2_px)
    cy_px = 0.5 * (y1_px + y2_px)

    return {
        "has_bbox": has_bbox,
        "bbox_px": [x1_px, y1_px, x2_px, y2_px],
        "x1_px": x1_px,
        "x2_px": x2_px,
        "cx_px": cx_px,
        "cy_px": cy_px,
        "h_px": h_px,
        "w_px": w_px,
        "x1": max(0.0, min(1.0, x1_px / eff_w)),
        "cx": max(0.0, min(1.0, cx_px / eff_w)),
        "x2": max(0.0, min(1.0, x2_px / eff_w)),
        "cy": max(0.0, min(1.0, cy_px / eff_h)),
        "h_norm": h_px / eff_h,
    }


def compute_pairwise_distance_matrix(
    items: Sequence[dict[str, Any]],
    cfg: MLLayerConfig = DEFAULT_ML_LAYER_CONFIG,
) -> tuple[np.ndarray, set[tuple[int, int]]]:
    """Build symmetric ``em``-normalized + CIELAB + temporal-exclusivity distance matrix."""
    n = len(items)
    dist = np.zeros((n, n), dtype=np.float64)
    must_not_link: set[tuple[int, int]] = set()

    for i in range(n):
        a = items[i]
        sa, ea = int(a["start_ms"]), int(a["eff_end_ms"])
        da_ms = max(1, ea - sa)
        for j in range(i + 1, n):
            b = items[j]
            sb, eb = int(b["start_ms"]), int(b["eff_end_ms"])
            db_ms = max(1, eb - sb)

            h_em_px = math.sqrt(max(1.0, a["h_px"]) * max(1.0, b["h_px"]))
            dy_em = abs(a["cy_px"] - b["cy_px"]) / h_em_px
            dh_log = abs(math.log(max(1.0, a["h_px"]) / max(1.0, b["h_px"])))

            dx1_em = abs(a["x1_px"] - b["x1_px"]) / h_em_px
            dcx_em = abs(a["cx_px"] - b["cx_px"]) / h_em_px
            dx2_em = abs(a["x2_px"] - b["x2_px"]) / h_em_px
            dx_edge_em = min(dx1_em, dcx_em, dx2_em)

            x_ov_px = min(a["x2_px"], b["x2_px"]) - max(a["x1_px"], b["x1_px"])
            min_w_px = max(1.0, min(a["w_px"], b["w_px"]))
            x_ov_ratio = x_ov_px / min_w_px

            # CIELAB foreground distance (gracefully 0 when frames unavailable or achromatic)
            delta_e = lab_color_distance(
                a.get("color_desc"),
                b.get("color_desc"),
                l_weight=cfg.color_l_weight,
                chroma_weight=cfg.color_chroma_weight,
                min_chroma=cfg.color_min_chroma,
                min_contrast=cfg.color_min_contrast,
            )
            d_color = (
                max(0.0, (delta_e - cfg.color_deadzone_de) / max(1e-6, cfg.color_scale_de))
                if delta_e > 0.0
                else 0.0
            )

            # Same-baseline variable-width lyric lines (including right/left-aligned wipe tails)
            if (
                dy_em <= cfg.same_baseline_dy_em
                and (x_ov_ratio >= 0.25 or dx_edge_em <= 1.2)
                and d_color == 0.0
            ):
                d_x = min(_soft_x_distance_em(dx_edge_em, cfg), cfg.same_baseline_x_cap)
            else:
                d_x = _soft_x_distance_em(dx_edge_em, cfg)

            d_val = cfg.w_y_em * dy_em + cfg.w_h_log * dh_log + d_x + d_color

            # Credit-wall isolation invariant
            if a["is_credit_wall"] != b["is_credit_wall"]:
                d_val += cfg.credit_wall_penalty
                must_not_link.add((i, j))

            # Color-coded duet separation invariant
            if delta_e >= cfg.color_must_not_link_de:
                d_val += cfg.must_not_link_penalty * 0.5
                must_not_link.add((i, j))

            # Temporal exclusivity repulsion (stacked bilingual / simultaneous dual-vocal)
            ov_ms = min(ea, eb) - max(sa, sb)
            temp_ov_ratio = (ov_ms / max(1, min(da_ms, db_ms))) if ov_ms > 0 else 0.0

            fam_a, fam_b = a["script_family"], b["script_family"]
            diff_script = fam_a != fam_b and fam_a != "other" and fam_b != "other"
            if diff_script:
                d_val += cfg.script_mismatch_penalty
                if dy_em > 0.55 or temp_ov_ratio > 0.15:
                    d_val += cfg.must_not_link_penalty
                    must_not_link.add((i, j))

            if temp_ov_ratio > cfg.temporal_overlap_repulsion_ratio:
                iou = bbox_iou(a["bbox_px"], b["bbox_px"]) if (a["has_bbox"] and b["has_bbox"]) else 0.0
                tsim = string_similarity(a["text"], b["text"]) if (a["text"] and b["text"]) else 0.0
                # Same-baseline, same-color, same-script tracks overlapping >=50% horizontally
                # occupy the exact same text slot (e.g. a karaoke wipe-out tail overlapping the
                # last frame of its parent line) and must not tear the layer apart.
                same_line_dup = (
                    dy_em <= cfg.same_baseline_dy_em
                    and d_color == 0.0
                    and not diff_script
                    and (
                        iou >= 0.30
                        or x_ov_ratio >= 0.50
                        or (x_ov_ratio > 0.0 and tsim >= 0.70)
                    )
                )
                if not same_line_dup:
                    d_val += cfg.must_not_link_penalty
                    must_not_link.add((i, j))

            # Guard against exact 0.0 off-diagonal distances triggering 1/0 lambda edge cases
            # in scikit-learn's HDBSCAN epsilon_search Cython traversal.
            d_safe = max(1e-5, float(d_val))
            dist[i, j] = d_safe
            dist[j, i] = d_safe

    return dist, must_not_link


def _complete_linkage_cluster_indices(
    indices: list[int],
    dist: np.ndarray,
    must_not_link: set[tuple[int, int]],
    max_dist: float,
) -> list[list[int]]:
    """Deterministic complete-linkage clustering respecting strict must-not-link constraints."""
    if not indices:
        return []
    clusters: list[list[int]] = [[idx] for idx in sorted(indices)]
    while len(clusters) > 1:
        best_pair: tuple[int, int] | None = None
        best_d = max_dist
        for ci in range(len(clusters)):
            ca = clusters[ci]
            for cj in range(ci + 1, len(clusters)):
                cb = clusters[cj]
                conflict = False
                max_pair_d = 0.0
                for u in ca:
                    for v in cb:
                        key = (u, v) if u < v else (v, u)
                        if key in must_not_link:
                            conflict = True
                            break
                        d_uv = float(dist[u, v])
                        if d_uv > max_pair_d:
                            max_pair_d = d_uv
                    if conflict:
                        break
                if conflict:
                    continue
                if max_pair_d <= best_d:
                    if best_pair is None or max_pair_d < best_d - 1e-12:
                        best_d = max_pair_d
                        best_pair = (ci, cj)
        if best_pair is None:
            break
        ci, cj = best_pair
        clusters[ci] = sorted(clusters[ci] + clusters[cj])
        clusters.pop(cj)
    return clusters


def _has_mnl_conflict(cluster: Sequence[int], must_not_link: set[tuple[int, int]]) -> bool:
    for a_i in range(len(cluster)):
        u = cluster[a_i]
        for b_i in range(a_i + 1, len(cluster)):
            v = cluster[b_i]
            key = (u, v) if u < v else (v, u)
            if key in must_not_link:
                return True
    return False


def _condense_clusters_by_epsilon(
    clusters: list[list[int]],
    dist: np.ndarray,
    must_not_link: set[tuple[int, int]],
    epsilon: float,
) -> list[list[int]]:
    """Deterministic average-linkage epsilon condensation of HDBSCAN micro-clusters.

    Provides exact ``cluster_selection_epsilon`` consolidation while bypassing the
    scikit-learn 1.9.1 + NumPy 2.x ``traverse_upwards`` TypeError and strictly
    enforcing must-not-link constraints (never merging conflicting clusters).
    """
    if len(clusters) <= 1 or epsilon <= 0.0:
        return clusters

    active: list[list[int]] = [sorted(cl) for cl in clusters if cl]
    while len(active) > 1:
        best_pair: tuple[int, int] | None = None
        best_d = epsilon
        for ci in range(len(active)):
            ca = active[ci]
            for cj in range(ci + 1, len(active)):
                cb = active[cj]
                if any(
                    ((u, v) if u < v else (v, u)) in must_not_link
                    for u in ca
                    for v in cb
                ):
                    continue
                sub = dist[np.ix_(ca, cb)]
                mean_d = float(np.mean(sub))
                if mean_d <= best_d:
                    if best_pair is None or mean_d < best_d - 1e-12:
                        best_d = mean_d
                        best_pair = (ci, cj)
        if best_pair is None:
            break
        ci, cj = best_pair
        active[ci] = sorted(active[ci] + active[cj])
        active.pop(cj)
    return active


def _cluster_tracks_hdbscan(
    items: Sequence[dict[str, Any]],
    dist: np.ndarray,
    must_not_link: set[tuple[int, int]],
    cfg: MLLayerConfig,
) -> list[list[int]]:
    """Cluster items with sklearn.cluster.HDBSCAN(metric='precomputed') + epsilon condensation."""
    n = len(items)
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    if n < cfg.min_cluster_size:
        return _complete_linkage_cluster_indices(
            list(range(n)), dist, must_not_link, cfg.fallback_merge_dist
        )

    eff_min_samples = min(cfg.min_samples, cfg.min_cluster_size)
    # Run HDBSCAN density core discovery with epsilon=0.0 to avoid sklearn 1.9.1 + NumPy 2.x
    # Cython bug in epsilon_search/traverse_upwards, then apply exact MNL-safe epsilon condensation.
    clusterer = HDBSCAN(
        min_cluster_size=cfg.min_cluster_size,
        min_samples=eff_min_samples,
        metric="precomputed",
        cluster_selection_epsilon=0.0,
        cluster_selection_method="eom",
        copy=True,
    )
    labels = clusterer.fit_predict(dist)

    raw_clusters: dict[int, list[int]] = defaultdict(list)
    noise: list[int] = []
    for idx, lbl in enumerate(labels):
        if int(lbl) < 0:
            noise.append(idx)
        else:
            raw_clusters[int(lbl)].append(idx)

    # Strictly enforce must-not-link invariants if HDBSCAN single-linkage bridged two layers.
    verified_clusters: list[list[int]] = []
    for lbl in sorted(raw_clusters.keys()):
        members = sorted(raw_clusters[lbl])
        if _has_mnl_conflict(members, must_not_link):
            verified_clusters.extend(
                _complete_linkage_cluster_indices(
                    members, dist, must_not_link, cfg.cluster_selection_epsilon
                )
            )
        else:
            verified_clusters.append(members)

    # Merge pixel-quantized HDBSCAN micro-clusters within cluster_selection_epsilon (MNL-safe).
    verified_clusters = _condense_clusters_by_epsilon(
        verified_clusters, dist, must_not_link, cfg.cluster_selection_epsilon
    )

    # Attach noise points to compatible verified clusters when within attach_max_dist.
    remaining_noise: list[int] = []
    for idx in sorted(noise):
        best_ci: int | None = None
        best_mean_d = cfg.attach_max_dist
        for ci, members in enumerate(verified_clusters):
            if any(((idx, m) if idx < m else (m, idx)) in must_not_link for m in members):
                continue
            mean_d = float(np.mean(dist[idx, members]))
            if mean_d <= best_mean_d:
                if best_ci is None or mean_d < best_mean_d - 1e-12:
                    best_mean_d = mean_d
                    best_ci = ci
        if best_ci is not None:
            verified_clusters[best_ci].append(idx)
        else:
            remaining_noise.append(idx)

    # Group leftover noise points via deterministic complete-linkage (preserves small 1-2 track bands).
    if remaining_noise:
        verified_clusters.extend(
            _complete_linkage_cluster_indices(
                remaining_noise, dist, must_not_link, cfg.fallback_merge_dist
            )
        )

    return [sorted(cl) for cl in verified_clusters if cl]


def discover_layers_ml(
    tracks: list[TextTrack],
    frame_w: int = 1280,
    frame_h: int = 720,
    video_duration_ms: int = 0,
    *,
    sample_interval_ms: int = 0,
    artifact_dir: str | Path | None = None,
    frame_images: Mapping[int, np.ndarray] | None = None,
    thresholds: LayerDiscoveryThresholds | None = None,
    ml_config: MLLayerConfig | None = None,
) -> list[TextLayer]:
    """Discover spatial/visual text layers via em-normalized CIELAB HDBSCAN clustering.

    Mutates each track's ``features`` dict with ``layer_id``, ``layer_kind``, ``lang``,
    ``line_lang``, ``allow_symspell``, and (when frames are available) ``color_lab`` and
    ``stroke_contrast``.
    """
    if not tracks:
        return []

    cfg = thresholds or DEFAULT_LAYER_DISCOVERY_THRESHOLDS
    mcfg = ml_config or DEFAULT_ML_LAYER_CONFIG
    eff_w = max(1, int(frame_w or 1280))
    eff_h = max(1, int(frame_h or 720))

    color_map: dict[int, ColorDescriptor] = {}
    if mcfg.use_color and (artifact_dir is not None or frame_images is not None):
        color_map = extract_tracks_color_descriptors(
            tracks,
            artifact_dir=artifact_dir,
            frame_images=frame_images,
            max_samples_per_track=mcfg.max_color_samples_per_track,
        )

    raw_items: list[dict[str, Any]] = []
    for orig_idx, tr in enumerate(tracks):
        feat = tr.features or {}
        geom = _extract_track_geometry(tr, eff_w, eff_h)

        dom_text = str(feat.get("dominant_text") or "")
        if not dom_text:
            if tr.segments and tr.segments[0].text:
                dom_text = tr.segments[0].text
            elif tr.occurrences and tr.occurrences[0].text_norm:
                dom_text = tr.occurrences[0].text_norm
        line_lang = detect_line_lang(dom_text)
        if tr.features is None:
            tr.features = {}
        tr.features["line_lang"] = line_lang

        t_start = int(tr.start_ms)
        t_end = int(tr.end_ms)
        single_pad = (
            min(300, max(100, sample_interval_ms // 2))
            if sample_interval_ms > 0
            else 100
        )
        eff_end = t_end if t_end > t_start else t_start + single_pad

        color_desc = color_map.get(orig_idx)
        if color_desc is not None:
            tr.features["color_lab"] = [color_desc.l_star, color_desc.a_star, color_desc.b_star]
            tr.features["stroke_contrast"] = color_desc.stroke_contrast

        raw_items.append({
            "track": tr,
            "orig_idx": orig_idx,
            "start_ms": t_start,
            "end_ms": eff_end,
            "raw_end_ms": t_end,
            "eff_end_ms": eff_end,
            "text": dom_text,
            "line_lang": line_lang,
            "script_family": _script_family(dom_text),
            "is_credit_wall": False,
            "color_desc": color_desc,
            **geom,
        })

    # Canonical sort ensures 100% permutation invariance regardless of input track order.
    items = sorted(
        raw_items,
        key=lambda it: (
            round(float(it["cy"]), 6),
            round(float(it["cx"]), 6),
            int(it["start_ms"]),
            int(it["eff_end_ms"]),
            str(it["text"]),
            str(it["track"].track_id),
        ),
    )

    credit_wall_indices = detect_credit_wall_indices(items, cfg)
    for idx in credit_wall_indices:
        items[idx]["is_credit_wall"] = True

    dist, must_not_link = compute_pairwise_distance_matrix(items, mcfg)
    cluster_index_lists = _cluster_tracks_hdbscan(items, dist, must_not_link, mcfg)
    clusters = [[items[i] for i in cl_idx] for cl_idx in cluster_index_lists]

    # Sort clusters top-to-bottom, then left-to-right, then earliest start for deterministic IDs.
    clusters.sort(
        key=lambda cl: (
            round(sum(it["cy"] for it in cl) / len(cl), 6),
            round(sum(it["cx"] for it in cl) / len(cl), 6),
            min(int(it["start_ms"]) for it in cl),
        )
    )

    layers: list[TextLayer] = []
    cluster_meta: list[dict[str, Any]] = []

    for layer_id, cl in enumerate(clusters, start=1):
        cys = [it["cy"] for it in cl]
        cxs = [it["cx"] for it in cl]
        x1_pxs = [it["x1_px"] for it in cl]
        cx_pxs = [it["cx_px"] for it in cl]
        x2_pxs = [it["x2_px"] for it in cl]
        cy_pxs = [it["cy_px"] for it in cl]
        h_pxs = [it["h_px"] for it in cl]

        cy_min, cy_max = min(cys), max(cys)
        avg_cy = sum(cys) / len(cys)
        avg_cx = sum(cxs) / len(cxs)
        avg_cy_px = sum(cy_pxs) / len(cy_pxs)
        avg_x1_px = sum(x1_pxs) / len(x1_pxs)
        avg_cx_px = sum(cx_pxs) / len(cx_pxs)
        avg_x2_px = sum(x2_pxs) / len(x2_pxs)
        med_h_px = max(2.0, float(statistics.median(h_pxs)))

        raw_durs = [max(0, it["track"].end_ms - it["track"].start_ms) for it in cl]
        med_raw_dur = statistics.median(raw_durs) if raw_durs else 0.0
        durs = [
            max(
                it["track"].end_ms - it["track"].start_ms,
                sample_interval_ms if sample_interval_ms > 0 else 0,
            )
            for it in cl
        ]
        med_dur = statistics.median(durs) if durs else 0.0
        is_single_frame_glitch_cluster = len(raw_durs) >= 3 and med_raw_dur <= 0.0

        if len(cl) > 1:
            std_x1_em = statistics.pstdev(x1_pxs) / med_h_px
            std_cx_em = statistics.pstdev(cx_pxs) / med_h_px
            std_x2_em = statistics.pstdev(x2_pxs) / med_h_px
            best_edge_std_em = min(std_x1_em, std_cx_em, std_x2_em)
            cy_std_em = statistics.pstdev(cy_pxs) / med_h_px
        else:
            best_edge_std_em = 0.0
            cy_std_em = 0.0

        is_credit_wall_cluster = any(it["is_credit_wall"] for it in cl)
        texts = [it["text"] for it in cl if it["text"]]
        n_distinct = _count_distinct_texts(texts, sim_threshold=cfg.text_similarity_threshold)
        total_tracks = len(cl)

        n_credit_like = sum(
            1
            for t in texts
            if is_credit_or_staff_text(t)
            or bool(re.match(r"^[A-Z][A-Z0-9\s/&-]{2,28}:\s*\S", t))
        )
        is_credit_dominated = (
            len(texts) > 0 and (n_credit_like / len(texts)) >= cfg.side_lyric_max_credit_ratio
        )

        n_code_noise = sum(
            1
            for t in texts
            if len(t) <= cfg.hud_code_max_len and bool(re.match(r"^[A-Z0-9_\-\.:# ]+$", t))
        )
        is_code_dominated = len(texts) > 0 and (n_code_noise / len(texts)) >= cfg.hud_code_min_ratio

        # Scale- & position-invariant 3-edge alignment consistency (no fixed center_cx box!)
        eff_max_edge_std_em = (
            mcfg.tight_baseline_max_edge_std_em
            if cy_std_em <= mcfg.tight_baseline_cy_std_em
            else mcfg.max_edge_std_em
        )
        is_spatially_coherent = (
            not is_credit_wall_cluster
            and best_edge_std_em <= eff_max_edge_std_em
            and cy_std_em <= mcfg.max_cy_std_em
        )

        if is_credit_wall_cluster or is_credit_dominated or is_single_frame_glitch_cluster:
            kind = "overlay"
        elif (
            total_tracks >= cfg.lyric_min_tracks
            and is_spatially_coherent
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
            or not is_spatially_coherent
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
            else vote_layer_lang([it["line_lang"] for it in cl])
        )
        layer_allow_symspell = layer_pred.allow_symspell if layer_pred is not None else False

        color_samples = [it["color_desc"] for it in cl if it.get("color_desc") is not None]
        layer_color = (
            ColorDescriptor(
                l_star=float(statistics.median(c.l_star for c in color_samples)),
                a_star=float(statistics.median(c.a_star for c in color_samples)),
                b_star=float(statistics.median(c.b_star for c in color_samples)),
                stroke_contrast=float(statistics.median(c.stroke_contrast for c in color_samples)),
            )
            if color_samples
            else None
        )

        layer = TextLayer(
            layer_id=layer_id,
            kind=kind,
            lang=layer_lang,
            cy_range=(round(cy_min, 4), round(cy_max, 4)),
            track_ids=[it["track"].track_id for it in cl],
            n_distinct_texts=n_distinct,
        )
        layers.append(layer)
        cl_tracks = [it["track"] for it in cl]
        cluster_meta.append({
            "layer": layer,
            "avg_cy": avg_cy,
            "avg_cx": avg_cx,
            "avg_cy_px": avg_cy_px,
            "avg_x1_px": avg_x1_px,
            "avg_cx_px": avg_cx_px,
            "avg_x2_px": avg_x2_px,
            "med_h_px": med_h_px,
            "script_family": Counter(it["script_family"] for it in cl).most_common(1)[0][0],
            "color_desc": layer_color,
            "is_code_dominated": is_code_dominated,
            "is_credit_wall": is_credit_wall_cluster,
            "tracks": cl_tracks,
        })

        for t in cl_tracks:
            t.features["layer_id"] = layer_id
            t.features["layer_kind"] = kind
            t.features["lang"] = layer_lang
            t.features["allow_symspell"] = layer_allow_symspell
            if is_credit_wall_cluster:
                t.features["is_credit_wall"] = True

    # Cluster-level simultaneous multi-row credit-wall isolation (catches multi-page
    # OP/ED cast rolls that fool track-level recurring-band protection).
    if len(cluster_meta) >= mcfg.credit_wall_cluster_min_rows:
        for i_m, m_a in enumerate(cluster_meta):
            if m_a["is_credit_wall"] or m_a["script_family"] == "other":
                continue
            tr_a_list = m_a["tracks"]
            if not tr_a_list:
                continue
            in_wall_tracks = 0
            for ta in tr_a_list:
                sa, ea = int(ta.start_ms), int(ta.end_ms)
                da = max(1, ea - sa)
                co_rows_cy_px: list[float] = [m_a["avg_cy_px"]]
                for j_m, m_b in enumerate(cluster_meta):
                    if j_m == i_m or m_b["script_family"] != m_a["script_family"]:
                        continue
                    h_em = math.sqrt(max(1.0, m_a["med_h_px"]) * max(1.0, m_b["med_h_px"]))
                    min_edge_em = min(
                        abs(m_a["avg_x1_px"] - m_b["avg_x1_px"]),
                        abs(m_a["avg_cx_px"] - m_b["avg_cx_px"]),
                        abs(m_a["avg_x2_px"] - m_b["avg_x2_px"]),
                    ) / h_em
                    x_ov = min(m_a["avg_x2_px"], m_b["avg_x2_px"]) - max(m_a["avg_x1_px"], m_b["avg_x1_px"])
                    if min_edge_em > 4.0 and x_ov <= 0.0:
                        continue
                    # Check if any track in m_b overlaps ta with IoU >= 0.40
                    for tb in m_b["tracks"]:
                        sb, eb = int(tb.start_ms), int(tb.end_ms)
                        ov = min(ea, eb) - max(sa, sb)
                        if ov <= 0:
                            continue
                        db = max(1, eb - sb)
                        if (ov / (da + db - ov)) >= 0.40:
                            co_rows_cy_px.append(m_b["avg_cy_px"])
                            break
                if len(co_rows_cy_px) >= mcfg.credit_wall_cluster_min_rows:
                    co_rows_cy_px.sort()
                    span_em = (co_rows_cy_px[-1] - co_rows_cy_px[0]) / max(1.0, m_a["med_h_px"])
                    if span_em >= mcfg.credit_wall_cluster_min_span_em:
                        in_wall_tracks += 1
            if (in_wall_tracks / len(tr_a_list)) >= mcfg.credit_wall_cluster_min_track_frac:
                m_a["is_credit_wall"] = True
                m_a["layer"].kind = "overlay"
                for t in tr_a_list:
                    t.features["layer_kind"] = "overlay"
                    t.features["is_credit_wall"] = True

    # Typographic scale-outlier isolation: a tiny sparse cluster (1-3 tracks) whose font
    # height is >= sparse_giant_scale_ratio (2.4x) larger than the video's confirmed lyric
    # layers is giant scene/signage/UI graphic text (e.g. phone banners, title splashes), not a subtitle.
    confirmed_lyric_hs = [
        m["med_h_px"]
        for m in cluster_meta
        if m["layer"].kind == "lyric" and m["med_h_px"] > 0.0
    ]
    if confirmed_lyric_hs:
        ref_lyric_h_px = float(statistics.median(confirmed_lyric_hs))
        for m in cluster_meta:
            if (
                m["layer"].kind == "sparse"
                and m["med_h_px"] >= mcfg.sparse_giant_scale_ratio * ref_lyric_h_px
            ):
                m["layer"].kind = "overlay"
                for t in m["tracks"]:
                    t.features["layer_kind"] = "overlay"

    # Rescue sparse companion multi-line wrap bands using em-normalized spacing & 3-edge alignment.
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
            h_em = math.sqrt(s_meta["med_h_px"] * l_meta["med_h_px"])
            dy_em = abs(s_meta["avg_cy_px"] - l_meta["avg_cy_px"]) / max(1.0, h_em)
            if not (mcfg.companion_dy_em_min <= dy_em <= mcfg.companion_dy_em_max):
                continue

            min_edge_em = min(
                abs(s_meta["avg_x1_px"] - l_meta["avg_x1_px"]),
                abs(s_meta["avg_cx_px"] - l_meta["avg_cx_px"]),
                abs(s_meta["avg_x2_px"] - l_meta["avg_x2_px"]),
            ) / max(1.0, h_em)
            if min_edge_em > mcfg.companion_edge_diff_em_max:
                continue

            # Do not attach a different color-coded singer as a wrap companion
            if (
                s_meta.get("color_desc") is not None
                and l_meta.get("color_desc") is not None
                and lab_color_distance(
                    s_meta["color_desc"],
                    l_meta["color_desc"],
                    l_weight=mcfg.color_l_weight,
                    chroma_weight=mcfg.color_chroma_weight,
                    min_chroma=mcfg.color_min_chroma,
                    min_contrast=mcfg.color_min_contrast,
                )
                >= mcfg.color_must_not_link_de
            ):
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


def reclassify_dict_tracks_after_ml_layers(
    tracks: list[dict[str, Any]],
    *,
    metadata: dict[str, Any] | None = None,
    video_duration_ms: int = 0,
    frame_width: int = 1280,
    frame_height: int = 720,
    sample_interval_ms: int = 0,
    human_labels: Mapping[str, dict[str, Any]] | None = None,
) -> int:
    """Re-evaluate track classification in-place using freshly discovered ML layer metadata.

    Ensures stale ``label`` / ``decision`` / ``qa_flags`` stored in ``tracks.json`` from an
    earlier legacy run do not override fresh HDBSCAN ``overlay`` / ``sparse`` / ``lyric``
    layer assignments. Tracks with explicit human labels are never altered.

    Returns the number of tracks whose ``(label, decision)`` changed.
    """
    if not tracks:
        return 0

    h_labels = human_labels or {}
    pairs: list[tuple[dict[str, Any], TextTrack]] = []
    for idx, d in enumerate(tracks):
        if not isinstance(d, dict):
            continue
        features = d.get("features") if isinstance(d.get("features"), dict) else {}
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
            segments.append(
                TextSegment(
                    segment_id=int(seg.get("segment_id") if seg.get("segment_id") is not None else s_idx),
                    start_ms=int(seg.get("start_ms") or d.get("start_ms") or 0),
                    end_ms=int(seg.get("end_ms") or d.get("end_ms") or 0),
                    text=str(seg.get("text") or ""),
                    confidence=float(seg.get("confidence") or 0.0),
                    num_occurrences=int(seg.get("num_occurrences") or 1),
                )
            )
        occurrences: list[DetectionOccurrence] = []
        for occ in d.get("occurrences") or []:
            if not isinstance(occ, dict):
                continue
            occ_bbox = occ.get("bbox")
            clean_bb = (
                [int(x) for x in occ_bbox[:4]]
                if isinstance(occ_bbox, list) and len(occ_bbox) >= 4
                else bbox
            )
            occ_txt = str(occ.get("text_norm") or occ.get("text_raw") or "")
            occurrences.append(
                DetectionOccurrence(
                    frame_id=int(occ.get("frame_id") or 0),
                    timestamp_ms=int(occ.get("timestamp_ms") or 0),
                    polygon=occ.get("polygon") or [],
                    bbox=clean_bb,
                    text_raw=str(occ.get("text_raw") or occ_txt),
                    text_norm=occ_txt,
                    confidence=float(occ.get("confidence") or 0.0),
                    model_id=str(occ.get("model_id") or ""),
                    script=str(occ.get("script") or ""),
                )
            )
        tid = d.get("track_id") if d.get("track_id") is not None else idx
        proxy_features = dict(features)
        # Mirror select_cues' confirmed-lyric trailing CJK credit stripping so a long
        # Latin/Romaji lyric with an accidentally joined trailing CJK credit is not rejected.
        if proxy_features.get("layer_kind") == "lyric":
            raw_dom = str(proxy_features.get("dominant_text") or "")
            cleaned_dom = strip_trailing_staff_credit(raw_dom, min_latin_chars=15)
            if cleaned_dom != raw_dom.strip():
                proxy_features["dominant_text"] = cleaned_dom
                for seg_obj in segments:
                    seg_obj.text = strip_trailing_staff_credit(seg_obj.text, min_latin_chars=15)
        proxy = TextTrack(
            track_id=tid,
            start_ms=int(d.get("start_ms") or 0),
            end_ms=int(d.get("end_ms") or 0),
            bbox=bbox,
            occurrences=occurrences,
            segments=segments,
            features=proxy_features,
        )
        pairs.append((d, proxy))

    all_proxies = [p for _, p in pairs]
    n_changed = 0
    for d, proxy in pairs:
        tid_str = str(d.get("track_id", ""))
        h = h_labels.get(tid_str)
        if isinstance(h, dict) and (h.get("human_label") or h.get("human_decision")):
            continue

        res = classify_track(
            proxy,
            metadata=metadata,
            video_duration_ms=video_duration_ms,
            frame_width=frame_width,
            frame_height=frame_height,
            sample_interval_ms=sample_interval_ms,
            all_tracks=all_proxies,
        )
        prev = (d.get("label"), d.get("decision"))
        d["label"] = res.label
        d["decision"] = res.decision
        d["confidence"] = round(float(res.confidence), 4)
        d["reason"] = res.reason
        d["qa_flags"] = list(res.qa_flags)
        if (res.label, res.decision) != prev:
            n_changed += 1

    return n_changed


def refresh_dict_tracks_layers_ml(
    tracks: list[dict[str, Any]],
    frame_w: int = 1280,
    frame_h: int = 720,
    duration_ms: int = 0,
    *,
    sample_interval_ms: int = 0,
    artifact_dir: str | Path | None = None,
    frame_images: Mapping[int, np.ndarray] | None = None,
    thresholds: LayerDiscoveryThresholds | None = None,
    ml_config: MLLayerConfig | None = None,
) -> list[TextLayer]:
    """Run fresh ML HDBSCAN layer discovery on dict tracks in-place.

    Unlike legacy ``refresh_dict_tracks_layers``, this always recomputes ``layer_id``,
    ``layer_kind``, ``lang``, ``line_lang``, ``allow_symspell``, and optional
    ``color_lab`` / ``stroke_contrast`` from raw track geometry + frame crops.
    """
    if not tracks:
        return []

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
            occ_bbox = occ.get("bbox")
            if isinstance(occ_bbox, list) and len(occ_bbox) >= 4:
                clean_occ_bbox = [int(x) for x in occ_bbox[:4]]
            else:
                clean_occ_bbox = bbox
            occurrences.append(
                DetectionOccurrence(
                    frame_id=int(occ.get("frame_id") or 0),
                    timestamp_ms=int(occ.get("timestamp_ms") or 0),
                    polygon=occ.get("polygon") or [],
                    bbox=clean_occ_bbox,
                    text_raw=str(occ.get("text_raw") or occ_text),
                    text_norm=occ_text,
                    confidence=float(occ.get("confidence") or 0.0),
                    model_id=str(occ.get("model_id") or ""),
                    script=str(occ.get("script") or ""),
                )
            )

        tid = d.get("track_id") if d.get("track_id") is not None else idx
        proxy_features = dict(features)
        # Mirror select_cues' confirmed-lyric trailing CJK credit stripping so a long
        # Latin/Romaji lyric with an accidentally joined trailing CJK credit is not rejected.
        if proxy_features.get("layer_kind") == "lyric":
            raw_dom = str(proxy_features.get("dominant_text") or "")
            cleaned_dom = strip_trailing_staff_credit(raw_dom, min_latin_chars=15)
            if cleaned_dom != raw_dom.strip():
                proxy_features["dominant_text"] = cleaned_dom
                for seg_obj in segments:
                    seg_obj.text = strip_trailing_staff_credit(seg_obj.text, min_latin_chars=15)
        proxy = TextTrack(
            track_id=tid,
            start_ms=int(d.get("start_ms") or 0),
            end_ms=int(d.get("end_ms") or 0),
            bbox=bbox,
            occurrences=occurrences,
            segments=segments,
            features=proxy_features,
        )
        valid_pairs.append((d, proxy))

    if not valid_pairs:
        return []

    layers = discover_layers_ml(
        [proxy for _, proxy in valid_pairs],
        frame_w=max(1, int(frame_w or 1280)),
        frame_h=max(1, int(frame_h or 720)),
        video_duration_ms=max(0, int(duration_ms or 0)),
        sample_interval_ms=sample_interval_ms,
        artifact_dir=artifact_dir,
        frame_images=frame_images,
        thresholds=thresholds,
        ml_config=ml_config,
    )

    for d, proxy in valid_pairs:
        feat = d["features"]
        # Clear stale credit-wall flag before writing fresh ML layer attributes
        feat.pop("is_credit_wall", None)
        for key in (
            "layer_id",
            "layer_kind",
            "lang",
            "line_lang",
            "allow_symspell",
            "is_credit_wall",
            "color_lab",
            "stroke_contrast",
        ):
            if key in proxy.features:
                feat[key] = proxy.features[key]

    return layers


def reclassify_dict_tracks_after_ml_layers(
    tracks: list[dict[str, Any]],
    *,
    metadata: dict[str, Any] | None = None,
    video_duration_ms: int = 0,
    frame_width: int = 1280,
    frame_height: int = 720,
    sample_interval_ms: int = 0,
    human_labels: Mapping[str, dict[str, Any]] | None = None,
) -> int:
    """Re-evaluate track classification in-place using freshly discovered ML layer metadata.

    Ensures stale ``label`` / ``decision`` / ``qa_flags`` stored in ``tracks.json`` from an
    earlier legacy run do not override fresh HDBSCAN ``overlay`` / ``sparse`` / ``lyric``
    layer assignments. Tracks with explicit human labels are never altered.

    Returns the number of tracks whose ``(label, decision)`` changed.
    """
    if not tracks:
        return 0

    h_labels = human_labels or {}
    pairs: list[tuple[dict[str, Any], TextTrack]] = []
    for idx, d in enumerate(tracks):
        if not isinstance(d, dict):
            continue
        features = d.get("features") if isinstance(d.get("features"), dict) else {}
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
            segments.append(
                TextSegment(
                    segment_id=int(seg.get("segment_id") if seg.get("segment_id") is not None else s_idx),
                    start_ms=int(seg.get("start_ms") or d.get("start_ms") or 0),
                    end_ms=int(seg.get("end_ms") or d.get("end_ms") or 0),
                    text=str(seg.get("text") or ""),
                    confidence=float(seg.get("confidence") or 0.0),
                    num_occurrences=int(seg.get("num_occurrences") or 1),
                )
            )
        occurrences: list[DetectionOccurrence] = []
        for occ in d.get("occurrences") or []:
            if not isinstance(occ, dict):
                continue
            occ_bbox = occ.get("bbox")
            clean_bb = (
                [int(x) for x in occ_bbox[:4]]
                if isinstance(occ_bbox, list) and len(occ_bbox) >= 4
                else bbox
            )
            occ_txt = str(occ.get("text_norm") or occ.get("text_raw") or "")
            occurrences.append(
                DetectionOccurrence(
                    frame_id=int(occ.get("frame_id") or 0),
                    timestamp_ms=int(occ.get("timestamp_ms") or 0),
                    polygon=occ.get("polygon") or [],
                    bbox=clean_bb,
                    text_raw=str(occ.get("text_raw") or occ_txt),
                    text_norm=occ_txt,
                    confidence=float(occ.get("confidence") or 0.0),
                    model_id=str(occ.get("model_id") or ""),
                    script=str(occ.get("script") or ""),
                )
            )
        tid = d.get("track_id") if d.get("track_id") is not None else idx
        proxy_features = dict(features)
        # Mirror select_cues' confirmed-lyric trailing CJK credit stripping so a long
        # Latin/Romaji lyric with an accidentally joined trailing CJK credit is not rejected.
        if proxy_features.get("layer_kind") == "lyric":
            raw_dom = str(proxy_features.get("dominant_text") or "")
            cleaned_dom = strip_trailing_staff_credit(raw_dom, min_latin_chars=15)
            if cleaned_dom != raw_dom.strip():
                proxy_features["dominant_text"] = cleaned_dom
                for seg_obj in segments:
                    seg_obj.text = strip_trailing_staff_credit(seg_obj.text, min_latin_chars=15)
        proxy = TextTrack(
            track_id=tid,
            start_ms=int(d.get("start_ms") or 0),
            end_ms=int(d.get("end_ms") or 0),
            bbox=bbox,
            occurrences=occurrences,
            segments=segments,
            features=proxy_features,
        )
        pairs.append((d, proxy))

    all_proxies = [p for _, p in pairs]
    n_changed = 0
    for d, proxy in pairs:
        tid_str = str(d.get("track_id", ""))
        h = h_labels.get(tid_str)
        if isinstance(h, dict) and (h.get("human_label") or h.get("human_decision")):
            continue

        res = classify_track(
            proxy,
            metadata=metadata,
            video_duration_ms=video_duration_ms,
            frame_width=frame_width,
            frame_height=frame_height,
            sample_interval_ms=sample_interval_ms,
            all_tracks=all_proxies,
        )
        prev = (d.get("label"), d.get("decision"))
        d["label"] = res.label
        d["decision"] = res.decision
        d["confidence"] = round(float(res.confidence), 4)
        d["reason"] = res.reason
        d["qa_flags"] = list(res.qa_flags)
        if (res.label, res.decision) != prev:
            n_changed += 1

    return n_changed
