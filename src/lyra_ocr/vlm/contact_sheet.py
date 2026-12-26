"""Stage 2A: Video-level contact-sheet layout and semantic role profiler."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from lyra_ocr.config import DEFAULT_VLM_HYBRID_CONFIG, VLMHybridConfig
from lyra_ocr.track import string_similarity
from lyra_ocr.vlm.client import GeminiVLMClient

_CONTACT_SHEET_PROMPT = """\
You are analyzing a 4x4 (or 4x3) chronological contact sheet of keyframes from a single music/lyric video.
Each tile has a header showing its cell index [01], [02], ... and timestamp MM:SS.d.

Inspect the visual typography, screen layout, colors, and recurring positions across the whole video and identify:
1. `lyric_layers`: Every distinct sung lyric or lyric-translation text stream (e.g., Japanese Kanji/Kana, Romaji, English, Vietnamese, Spanish). Note if dual-vocal or parenthesized harmony lines appear.
2. `non_lyric_patterns`: All persistent watermarks, channel logos, recurring staff/production credits, intro/outro title cards, "Thanks for watching" sign-offs, or decorative scene text.

Return ONLY valid JSON with this exact structure:
{
  "lyric_layers": [
    {
      "description": "short visual description of font/style/placement",
      "y_region": [0.75, 0.90],
      "color": "white with dark outline",
      "languages": ["ja"],
      "is_dual_vocal": false
    }
  ],
  "non_lyric_patterns": [
    {
      "role": "watermark|credit|title|logo|signoff|scene_text",
      "text_pattern": "visible recurring text if readable, else empty string",
      "y_region": [0.0, 0.10],
      "x_region": [0.70, 1.0],
      "description": "short visual reason why this is non-lyric"
    }
  ],
  "confidence": 0.9,
  "notes": "brief summary of layout observations"
}
Use normalized coordinates in [0.0, 1.0] (y=0 top, y=1 bottom; x=0 left, x=1 right).
"""

_CONTACT_SHEET_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "lyric_layers": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "description": {"type": "STRING"},
                    "y_region": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                    "color": {"type": "STRING"},
                    "languages": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "is_dual_vocal": {"type": "BOOLEAN"},
                },
                "required": ["description", "y_region", "languages"],
            },
        },
        "non_lyric_patterns": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "role": {"type": "STRING"},
                    "text_pattern": {"type": "STRING"},
                    "y_region": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                    "x_region": {"type": "ARRAY", "items": {"type": "NUMBER"}},
                    "description": {"type": "STRING"},
                },
                "required": ["role", "text_pattern", "description"],
            },
        },
        "confidence": {"type": "NUMBER"},
        "notes": {"type": "STRING"},
    },
    "required": ["lyric_layers", "non_lyric_patterns", "confidence"],
}


@dataclass
class ContactSheetCell:
    """Metadata for a single tile inside the Stage 2A contact sheet."""

    index: int  # 1-based display index [01]..[16]
    frame_id: int
    timestamp_ms: int
    image_path: str
    active_track_ids: list[Any] = field(default_factory=list)
    active_layers: list[Any] = field(default_factory=list)
    section: str = "mid"


@dataclass
class ContactSheetArtifact:
    """Generated contact-sheet image and its cell mapping."""

    image_bgr: np.ndarray
    jpeg_bytes: bytes
    cells: list[ContactSheetCell]
    grid: tuple[int, int]  # (rows, cols)
    width: int
    height: int

    @property
    def size_kb(self) -> float:
        return len(self.jpeg_bytes) / 1024.0


@dataclass
class ContactSheetProfile:
    """Structured video-level semantic layout profile returned by Gemini."""

    lyric_layers: list[dict[str, Any]] = field(default_factory=list)
    non_lyric_patterns: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    notes: str = ""
    raw_response: dict[str, Any] = field(default_factory=dict)
    ok: bool = False
    error: str = ""
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "error": self.error,
            "cached": self.cached,
            "confidence": round(self.confidence, 4),
            "lyric_layers": self.lyric_layers,
            "non_lyric_patterns": self.non_lyric_patterns,
            "notes": self.notes,
        }


def format_timestamp_label(timestamp_ms: int) -> str:
    """Format milliseconds into compact ``MM:SS.d`` header label."""
    ms = max(0, int(timestamp_ms))
    total_tenths = int(round(ms / 100.0))
    mins, rem_tenths = divmod(total_tenths, 600)
    secs = rem_tenths // 10
    tenths = rem_tenths % 10
    return f"{mins:02d}:{secs:02d}.{tenths:d}"


def load_frame_index(artifact_dir: str | Path) -> list[dict[str, Any]]:
    """Load frame_index.json from an artifact dir, falling back to frames/*.jpg."""
    art = Path(artifact_dir)
    fi_path = art / "frame_index.json"
    if fi_path.is_file():
        try:
            raw = json.loads(fi_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                entries = [e for e in raw if isinstance(e, dict)]
                entries.sort(key=lambda e: (int(e.get("timestamp_ms") or 0), int(e.get("frame_id") or 0)))
                return entries
        except Exception:
            pass

    frames_dir = art / "frames"
    if not frames_dir.is_dir():
        return []
    files = sorted(
        p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    return [
        {
            "frame_id": idx,
            "timestamp_ms": idx * 1000,
            "image_path": f"frames/{p.name}",
        }
        for idx, p in enumerate(files)
    ]


def _timeline_section(ratio: float) -> str:
    if ratio < 0.12:
        return "intro"
    if ratio < 0.35:
        return "early"
    if ratio < 0.65:
        return "chorus"
    if ratio < 0.88:
        return "bridge"
    return "outro"


def select_contact_sheet_frames(
    frame_index: Sequence[dict[str, Any]],
    tracks: Sequence[dict[str, Any]],
    *,
    target_count: int = 16,
    min_count: int = 12,
) -> list[ContactSheetCell]:
    """Select 12–16 diverse keyframes spanning intro, early, chorus, bridge, and outro.

    Prioritizes frames displaying distinct active layers/tracks, and surfaces intro/outro
    cards/credits in boundary buckets so the VLM observes both lyrics and non-lyric overlays.
    """
    if not frame_index:
        return []

    n_frames = len(frame_index)
    desired = min(n_frames, max(1, int(target_count)))
    if n_frames <= desired:
        desired = n_frames
    elif desired < min_count:
        desired = min(n_frames, min_count)

    # Index active tracks and layers per frame_id and timestamp span.
    active_tracks_by_fid: dict[int, list[Any]] = {}
    active_layers_by_fid: dict[int, set[Any]] = {}
    has_non_lyric_by_fid: dict[int, bool] = {}

    frame_ids_ordered = [int(f.get("frame_id", idx)) for idx, f in enumerate(frame_index)]
    timestamps = [int(f.get("timestamp_ms", idx * 1000)) for idx, f in enumerate(frame_index)]
    max_ts = max(1, timestamps[-1])

    for tr in tracks:
        if not isinstance(tr, dict):
            continue
        tid = tr.get("track_id")
        feats = tr.get("features") if isinstance(tr.get("features"), dict) else {}
        lid = feats.get("layer_id")
        lkind = str(feats.get("layer_kind") or "")
        is_non_lyric_interest = (
            lkind in ("overlay", "sparse")
            or tr.get("decision") in ("review", "reject")
        )
        occs = tr.get("occurrences") or []
        fids: set[int] = set()
        if isinstance(occs, list) and occs:
            for occ in occs:
                if isinstance(occ, dict) and occ.get("frame_id") is not None:
                    fids.add(int(occ["frame_id"]))
        else:
            t_start = int(tr.get("start_ms") or 0)
            t_end = int(tr.get("end_ms") or t_start)
            for fid, ts in zip(frame_ids_ordered, timestamps):
                if t_start <= ts <= t_end:
                    fids.add(fid)

        for fid in fids:
            active_tracks_by_fid.setdefault(fid, []).append(tid)
            if lid is not None:
                active_layers_by_fid.setdefault(fid, set()).add(lid)
            if is_non_lyric_interest:
                has_non_lyric_by_fid[fid] = True

    # Partition frames into `desired` chronological buckets and pick the highest-diversity
    # frame from each bucket so every musical section (intro..outro) is represented.
    seen_layers: set[Any] = set()
    chosen_indices: list[int] = []

    for bucket_idx in range(desired):
        lo = int(math.floor(bucket_idx * n_frames / desired))
        hi = int(math.floor((bucket_idx + 1) * n_frames / desired))
        if hi <= lo:
            hi = min(n_frames, lo + 1)
        bucket_ratio = (bucket_idx + 0.5) / desired
        is_boundary_bucket = bucket_idx in (0, 1, desired - 2, desired - 1)

        best_pos = lo
        best_score = (-1e9, -1e9, -1e9)
        mid_pos = (lo + hi - 1) / 2.0

        for pos in range(lo, hi):
            fid = frame_ids_ordered[pos]
            layers_here = active_layers_by_fid.get(fid, set())
            tracks_here = active_tracks_by_fid.get(fid, [])
            unseen_layers = len(layers_here - seen_layers)
            n_layers = len(layers_here)
            n_tracks = len(tracks_here)
            boundary_bonus = 1.5 if (is_boundary_bucket and has_non_lyric_by_fid.get(fid)) else 0.0
            has_any_text = 1.0 if n_tracks > 0 else 0.0
            # Favor frames with unseen layers + rich layout + close to bucket center
            diversity_score = unseen_layers * 4.0 + n_layers * 1.5 + min(n_tracks, 6) * 0.4 + boundary_bonus + has_any_text * 2.0
            center_penalty = -abs(pos - mid_pos) / max(1.0, (hi - lo))
            score = (diversity_score, n_tracks, center_penalty)
            if score > best_score:
                best_score = score
                best_pos = pos

        chosen_indices.append(best_pos)
        chosen_fid = frame_ids_ordered[best_pos]
        seen_layers.update(active_layers_by_fid.get(chosen_fid, set()))

    chosen_indices = sorted(set(chosen_indices))
    cells: list[ContactSheetCell] = []
    for display_idx, pos in enumerate(chosen_indices, start=1):
        entry = frame_index[pos]
        fid = int(entry.get("frame_id", pos))
        ts = int(entry.get("timestamp_ms", pos * 1000))
        img_path = str(entry.get("image_path") or f"frames/frame_{fid + 1:06d}.jpg")
        ratio = ts / max_ts
        cells.append(
            ContactSheetCell(
                index=display_idx,
                frame_id=fid,
                timestamp_ms=ts,
                image_path=img_path,
                active_track_ids=list(active_tracks_by_fid.get(fid, [])),
                active_layers=sorted(active_layers_by_fid.get(fid, set()), key=str),
                section=_timeline_section(ratio),
            )
        )
    return cells


def _choose_grid(n_cells: int, max_rows: int, max_cols: int) -> tuple[int, int]:
    if n_cells <= 0:
        return (1, 1)
    cols = max(1, min(max_cols, n_cells))
    if n_cells <= 12 and max_cols >= 4:
        cols = min(4, n_cells)
    rows = max(1, min(max_rows, int(math.ceil(n_cells / cols))))
    return (rows, cols)


def _resize_letterbox(img_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize BGR image to fit target_w x target_h with dark letterboxing (no distortion)."""
    canvas = np.full((target_h, target_w, 3), (12, 12, 16), dtype=np.uint8)
    if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
        return canvas
    h, w = img_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return canvas
    scale = min(target_w / float(w), target_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=interp)
    y0 = (target_h - new_h) // 2
    x0 = (target_w - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def build_contact_sheet(
    artifact_dir: str | Path,
    tracks: Sequence[dict[str, Any]],
    *,
    config: VLMHybridConfig | None = None,
    frame_loader: Callable[[int, str], np.ndarray | None] | None = None,
    frame_index: Sequence[dict[str, Any]] | None = None,
) -> ContactSheetArtifact | None:
    """Build a crisp 4x4 (or 4x3) labeled JPEG contact sheet from artifact frames."""
    cfg = config or DEFAULT_VLM_HYBRID_CONFIG
    art = Path(artifact_dir)
    fi = list(frame_index) if frame_index is not None else load_frame_index(art)
    if not fi:
        return None

    cells = select_contact_sheet_frames(
        fi,
        tracks,
        target_count=cfg.contact_sheet_target_frames,
        min_count=cfg.contact_sheet_min_frames,
    )
    if not cells:
        return None

    rows, cols = _choose_grid(len(cells), cfg.contact_sheet_rows, cfg.contact_sheet_cols)
    out_w = int(cfg.contact_sheet_width)
    out_h = int(cfg.contact_sheet_height)
    border = 2
    header_h = max(18, int(cfg.contact_sheet_header_px))

    tile_w = max(64, (out_w - border * (cols + 1)) // cols)
    tile_h = max(48, (out_h - border * (rows + 1)) // rows)
    img_h = max(24, tile_h - header_h)

    canvas_w = tile_w * cols + border * (cols + 1)
    canvas_h = tile_h * rows + border * (rows + 1)
    canvas = np.full((canvas_h, canvas_w, 3), (28, 30, 36), dtype=np.uint8)

    loaded_count = 0
    for idx, cell in enumerate(cells):
        r, c = divmod(idx, cols)
        if r >= rows:
            break
        x0 = border + c * (tile_w + border)
        y0 = border + r * (tile_h + border)

        # Dark header bar with bright [01] index and MM:SS.d timestamp.
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + header_h - 1), (18, 20, 26), -1)
        idx_label = f"[{cell.index:02d}]"
        ts_label = format_timestamp_label(cell.timestamp_ms)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.50 if header_h >= 22 else 0.42
        text_y = y0 + header_h - 6
        cv2.putText(canvas, idx_label, (x0 + 6, text_y), font, font_scale, (0, 225, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, ts_label, (x0 + 52, text_y), font, font_scale, (240, 240, 245), 1, cv2.LINE_AA)
        sec_label = cell.section.upper()
        cv2.putText(
            canvas,
            sec_label,
            (x0 + max(130, tile_w - 72), text_y),
            font,
            0.38,
            (150, 165, 185),
            1,
            cv2.LINE_AA,
        )

        frame: np.ndarray | None = None
        if frame_loader is not None:
            frame = frame_loader(cell.frame_id, cell.image_path)
        else:
            img_file = art / cell.image_path
            if img_file.is_file():
                frame = cv2.imread(str(img_file), cv2.IMREAD_COLOR)

        if frame is not None and getattr(frame, "size", 0) > 0:
            loaded_count += 1
        tile_img = _resize_letterbox(frame, tile_w, img_h)
        canvas[y0 + header_h : y0 + tile_h, x0 : x0 + tile_w] = tile_img

    if loaded_count == 0:
        return None

    ok_enc, buf = cv2.imencode(
        ".jpg",
        canvas,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.contact_sheet_jpeg_quality)],
    )
    if not ok_enc:
        return None

    return ContactSheetArtifact(
        image_bgr=canvas,
        jpeg_bytes=buf.tobytes(),
        cells=cells[: rows * cols],
        grid=(rows, cols),
        width=canvas_w,
        height=canvas_h,
    )


def profile_video_layout(
    artifact_dir: str | Path,
    tracks: Sequence[dict[str, Any]],
    client: GeminiVLMClient,
    *,
    config: VLMHybridConfig | None = None,
    frame_loader: Callable[[int, str], np.ndarray | None] | None = None,
    save_preview_path: str | Path | None = None,
) -> tuple[ContactSheetArtifact | None, ContactSheetProfile]:
    """Generate Stage 2A contact sheet and query Gemini for layout/role semantics."""
    cfg = config or DEFAULT_VLM_HYBRID_CONFIG
    sheet = build_contact_sheet(artifact_dir, tracks, config=cfg, frame_loader=frame_loader)
    if sheet is None:
        return None, ContactSheetProfile(ok=False, error="no_frames_available")

    if save_preview_path is not None:
        p = Path(save_preview_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(sheet.jpeg_bytes)

    resp = client.generate_json(
        _CONTACT_SHEET_PROMPT,
        sheet.jpeg_bytes,
        mime_type="image/jpeg",
        response_schema=_CONTACT_SHEET_SCHEMA,
        max_output_tokens=1536,
    )
    if not resp.ok or not isinstance(resp.parsed, dict):
        return sheet, ContactSheetProfile(
            ok=False,
            error=resp.error or "invalid_profile_response",
            cached=resp.cached,
        )

    data = resp.parsed
    lyric_layers = [
        item for item in (data.get("lyric_layers") or []) if isinstance(item, dict)
    ]
    non_lyric_patterns = [
        item for item in (data.get("non_lyric_patterns") or []) if isinstance(item, dict)
    ]
    try:
        conf = float(data.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    conf = max(0.0, min(1.0, conf))

    return sheet, ContactSheetProfile(
        lyric_layers=lyric_layers,
        non_lyric_patterns=non_lyric_patterns,
        confidence=conf,
        notes=str(data.get("notes") or "").strip(),
        raw_response=data,
        ok=True,
        cached=resp.cached,
    )


def _norm_region(val: Any) -> tuple[float, float] | None:
    if not isinstance(val, (list, tuple)) or len(val) < 2:
        return None
    try:
        lo, hi = float(val[0]), float(val[1])
    except (TypeError, ValueError):
        return None
    if lo > hi:
        lo, hi = hi, lo
    return (max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi)))


def _track_center(track: dict[str, Any], frame_width: int, frame_height: int) -> tuple[float, float]:
    feats = track.get("features") if isinstance(track.get("features"), dict) else {}
    mc = feats.get("mean_centroid")
    if isinstance(mc, (list, tuple)) and len(mc) >= 2:
        return float(mc[0]), float(mc[1])
    bbox = track.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        return (
            float((bbox[0] + bbox[2]) / 2.0 / max(1, frame_width)),
            float((bbox[1] + bbox[3]) / 2.0 / max(1, frame_height)),
        )
    return 0.5, 0.5


def _matches_non_lyric_pattern(
    text: str,
    cx: float,
    cy: float,
    pattern: dict[str, Any],
) -> bool:
    pat_text = re.sub(r"\s+", " ", str(pattern.get("text_pattern") or "").strip().lower())
    trk_text = re.sub(r"\s+", " ", (text or "").strip().lower())
    y_reg = _norm_region(pattern.get("y_region"))
    x_reg = _norm_region(pattern.get("x_region"))

    spatial_ok = True
    if y_reg is not None:
        spatial_ok = (y_reg[0] - 0.05) <= cy <= (y_reg[1] + 0.05)
    if spatial_ok and x_reg is not None:
        spatial_ok = (x_reg[0] - 0.08) <= cx <= (x_reg[1] + 0.08)

    if pat_text and trk_text:
        sim = string_similarity(trk_text, pat_text)
        substr = (len(pat_text) >= 4 and pat_text in trk_text) or (
            len(trk_text) >= 4 and trk_text in pat_text and len(trk_text) / max(1, len(pat_text)) >= 0.55
        )
        if sim >= 0.72 or (substr and spatial_ok):
            return True
    return False


def apply_contact_sheet_profile_to_tracks(
    tracks: list[dict[str, Any]],
    profile: ContactSheetProfile,
    *,
    frame_width: int = 1280,
    frame_height: int = 720,
    config: VLMHybridConfig | None = None,
) -> dict[str, int]:
    """Apply Stage 2A semantic layout profile as soft/filtering evidence on tracks in-place."""
    cfg = config or DEFAULT_VLM_HYBRID_CONFIG
    stats = {"n_non_lyric_rejected": 0, "n_non_lyric_flagged": 0, "n_lyric_supported": 0}
    if not profile.ok or profile.confidence < cfg.contact_sheet_min_confidence:
        return stats

    lyric_y_regions = [
        reg
        for layer in profile.lyric_layers
        for reg in [_norm_region(layer.get("y_region"))]
        if reg is not None
    ]

    for tr in tracks:
        if not isinstance(tr, dict):
            continue
        feats = tr.get("features")
        if not isinstance(feats, dict):
            feats = {}
            tr["features"] = feats
        qa_flags = list(tr.get("qa_flags") or [])
        dom_text = str(feats.get("dominant_text") or "").strip()
        if not dom_text and tr.get("segments"):
            dom_text = str(tr["segments"][0].get("text") or "").strip()

        cx, cy = _track_center(tr, frame_width, frame_height)
        layer_kind = str(feats.get("layer_kind") or "sparse")

        matched_role = ""
        for pat in profile.non_lyric_patterns:
            if _matches_non_lyric_pattern(dom_text, cx, cy, pat):
                matched_role = str(pat.get("role") or "non_lyric").strip().lower()
                break

        if matched_role:
            feats["vlm_layout_role"] = matched_role
            if "vlm_non_lyric_match" not in qa_flags:
                qa_flags.append("vlm_non_lyric_match")
            stats["n_non_lyric_flagged"] += 1
            # Reject when track is not an established lyric layer, OR when it is an explicit
            # watermark/logo/credit/signoff pattern.
            if layer_kind != "lyric" or matched_role in ("watermark", "logo", "credit", "signoff"):
                if tr.get("decision") != "reject":
                    stats["n_non_lyric_rejected"] += 1
                tr["label"] = "non_lyric"
                tr["decision"] = "reject"
                tr["reason"] = f"VLM contact-sheet non-lyric role ({matched_role})"
            tr["qa_flags"] = qa_flags
            continue

        # Soft positive support for review/sparse tracks sitting inside a confirmed lyric band.
        if lyric_y_regions and any((lo - 0.04) <= cy <= (hi + 0.04) for lo, hi in lyric_y_regions):
            feats["vlm_layout_role"] = "lyric_band"
            if tr.get("decision") == "review" and "vlm_lyric_layer_support" not in qa_flags:
                qa_flags.append("vlm_lyric_layer_support")
                stats["n_lyric_supported"] += 1
            tr["qa_flags"] = qa_flags

    return stats
