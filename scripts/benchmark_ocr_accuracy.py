#!/usr/bin/env python3
"""Multilingual OCR accuracy & span-confusion benchmark harness.

Provides two workflows:
1. ``--export-manifest``: Sample crops from existing ``outputs/`` or ``datasets/``
   artifact directories (``frames/`` + ``ocr_raw.json`` + optional ``tracks.json``)
   into a reviewable JSONL manifest + PNG crop directory.
2. ``--run-matrix``: Evaluate combinations of recognition models, preprocessing
   presets, Pass-2 soft-B&W re-OCR, and post-OCR repair against a labeled manifest,
   reporting CER/WER, tracked span confusions, median/p95 ms/crop, and peak RSS/VRAM
   to JSON and Markdown under ``reports/bench/``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import logging
import random
import resource
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from lyra_ocr.config import DEFAULT_OCR_PREPROCESS_THRESHOLDS, OcrPreprocessThresholds
from lyra_ocr.eval.ocr_eval import (
    DEFAULT_TRACKED_SPANS,
    OcrSample,
    evaluate_ocr_samples,
    load_ocr_manifest,
    normalize_unicode_eval,
    save_ocr_manifest,
)
from lyra_ocr.lang import detect_line_lang
from lyra_ocr.lyric.text_repair import repair_text
from lyra_ocr.ocr.detect import crop_quad, polygon_to_bbox
from lyra_ocr.ocr.engine import (
    OCREngine,
    detect_script,
    has_multicolor_strokes,
    normalize_text,
    to_soft_bw_stroke_crop,
)
from lyra_ocr.ocr.runtime import resolve_runtime

DEFAULT_MODELS: tuple[str, ...] = (
    "PP-OCRv6_rec_small",
    "multi_PP-OCRv6_rec_medium",
    "latin_PP-OCRv5_rec_mobile",
    "ch_PP-OCRv5_rec_server",
    "en_PP-OCRv5_rec_mobile",
    "korean_PP-OCRv5_rec_mobile",
)

PREPROCESS_PRESETS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "no_double_bw": {"soft_bw_skip_repreprocess": True},
    "target_h48": {"upscale_target_height_px": 48.0},
    "no_clahe": {"enable_clahe": False},
    "margin2": {"crop_margin_px": 2},
    "margin4": {"crop_margin_px": 4},
    "target_h48_no_clahe_margin2": {
        "upscale_target_height_px": 48.0,
        "enable_clahe": False,
        "crop_margin_px": 2,
    },
}


def peak_rss_mb() -> float:
    """Peak resident set size of the current process in MiB."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def vram_used_mb() -> float | None:
    """Best-effort GPU VRAM usage in MiB via nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    try:
        return float(out.stdout.strip().splitlines()[0])
    except ValueError:
        return None


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def build_preprocess_config(preset_name: str) -> tuple[OcrPreprocessThresholds, dict[str, Any]]:
    """Build an ``OcrPreprocessThresholds`` filtered to currently supported fields.

    Returns ``(thresholds, extra_options)`` so presets mentioning fields added in
    later tasks (``enable_clahe``, ``crop_margin_px``, ``soft_bw_skip_repreprocess``)
    work safely both before and after those fields land.
    """
    if preset_name not in PREPROCESS_PRESETS:
        known = ", ".join(sorted(PREPROCESS_PRESETS))
        raise ValueError(f"Unknown preprocess preset {preset_name!r}; expected one of: {known}")

    raw_overrides = dict(PREPROCESS_PRESETS[preset_name])
    valid_fields = {f.name for f in dataclasses.fields(OcrPreprocessThresholds)}
    threshold_kwargs = {k: v for k, v in raw_overrides.items() if k in valid_fields}
    thresholds = dataclasses.replace(DEFAULT_OCR_PREPROCESS_THRESHOLDS, **threshold_kwargs)
    extra = {
        "crop_margin_px": int(raw_overrides.get("crop_margin_px", 0)),
        "soft_bw_skip_repreprocess": bool(raw_overrides.get("soft_bw_skip_repreprocess", False)),
        "applied_overrides": threshold_kwargs,
        "deferred_overrides": {k: v for k, v in raw_overrides.items() if k not in valid_fields},
    }
    return thresholds, extra


def _supports_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _unit_dir(vec: np.ndarray, fallback: tuple[float, float]) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return np.array(fallback, dtype=np.float32)
    return vec / norm


def _expand_polygon_for_margin(
    polygon: list[list[int]],
    margin_px: int,
    img_width: int,
    img_height: int,
) -> list[list[int]]:
    pts = np.array(polygon, dtype=np.float32)
    top_dir = _unit_dir(pts[1] - pts[0], (1.0, 0.0))
    bot_dir = _unit_dir(pts[2] - pts[3], (1.0, 0.0))
    left_dir = _unit_dir(pts[3] - pts[0], (0.0, 1.0))
    right_dir = _unit_dir(pts[2] - pts[1], (0.0, 1.0))

    m = float(margin_px)
    expanded = np.stack(
        [
            pts[0] - m * top_dir - m * left_dir,
            pts[1] + m * top_dir - m * right_dir,
            pts[2] + m * bot_dir + m * right_dir,
            pts[3] - m * bot_dir + m * left_dir,
        ]
    )
    expanded[:, 0] = np.clip(expanded[:, 0], 0.0, float(max(0, img_width - 1)))
    expanded[:, 1] = np.clip(expanded[:, 1], 0.0, float(max(0, img_height - 1)))
    return [[int(round(x)), int(round(y))] for x, y in expanded.tolist()]


def _safe_crop_quad(
    image: np.ndarray,
    polygon: list[list[int]] | None,
    bbox: list[int] | None,
    *,
    margin_px: int = 0,
) -> np.ndarray:
    if polygon:
        if margin_px > 0:
            if _supports_kwarg(crop_quad, "margin_px"):
                return crop_quad(image, polygon, margin_px=margin_px)
            if _supports_kwarg(crop_quad, "crop_margin_px"):
                return crop_quad(image, polygon, crop_margin_px=margin_px)
            if len(polygon) == 4:
                h, w = image.shape[:2]
                expanded = _expand_polygon_for_margin(polygon, margin_px, w, h)
                return crop_quad(image, expanded)
        return crop_quad(image, polygon)
    if bbox and len(bbox) == 4:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, int(x1) - margin_px)
        y1 = max(0, int(y1) - margin_px)
        x2 = min(w, int(x2) + margin_px)
        y2 = min(h, int(y2) + margin_px)
        return image[y1:y2, x1:x2]
    return np.empty((0, 0, 3), dtype=np.uint8)


def _discover_artifact_dirs(artifacts_root: Path) -> list[Path]:
    if (artifacts_root / "ocr_raw.json").is_file():
        return [artifacts_root]
    found = sorted(p.parent for p in artifacts_root.rglob("ocr_raw.json"))
    return found


def _video_id_from_artifact(art_dir: Path, ocr_raw: dict[str, Any]) -> str:
    manifest_file = art_dir / "manifest.json"
    if manifest_file.is_file():
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            if data.get("video_id"):
                return str(data["video_id"])
        except (OSError, json.JSONDecodeError):
            pass
    video_path = str(ocr_raw.get("video_path") or "")
    if video_path:
        return Path(video_path).stem
    return art_dir.name


def _track_context_index(
    art_dir: Path,
) -> tuple[dict[tuple[int, tuple[int, ...]], dict[str, Any]], bool]:
    """Index track label/lang metadata by (frame_id, bbox_tuple) from tracks.json."""
    tracks_file = art_dir / "tracks.json"
    if not tracks_file.is_file():
        return {}, False
    try:
        payload = json.loads(tracks_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, False

    index: dict[tuple[int, tuple[int, ...]], dict[str, Any]] = {}
    for track in payload.get("tracks", []):
        feats = track.get("features") or {}
        track_lang = str(feats.get("lang") or feats.get("line_lang") or "")
        label = str(track.get("label") or "")
        decision = str(track.get("decision") or "")
        for occ in track.get("occurrences", []):
            fid = int(occ.get("frame_id", -1))
            bbox = occ.get("bbox")
            if fid < 0 or not bbox:
                continue
            index[(fid, tuple(int(v) for v in bbox))] = {
                "lang": track_lang,
                "label": label,
                "decision": decision,
            }
    return index, True


def _sample_tags(text_norm: str, script: str, height_px: int, confidence: float) -> tuple[str, ...]:
    tags: list[str] = []
    if 0 < height_px < 24:
        tags.append("small_crop")
    if confidence < 0.88:
        tags.append("low_conf")
    if script == "latin" and len(text_norm) >= 10 and " " not in text_norm:
        tags.append("unspaced_latin")
    return tuple(tags)


def _deterministic_split(video_id: str, lang_videos: list[str], idx: int, val_ratio: float) -> str:
    if len(lang_videos) >= 2:
        digest = hashlib.sha256(video_id.encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) / 0xFFFFFFFF
        return "stratified_val" if bucket < val_ratio else "stratified_test"
    return "stratified_val" if (idx % 2 == 0) else "stratified_test"


def export_manifest_from_artifacts(
    *,
    artifacts_dir: str | Path,
    out_manifest: str | Path,
    crops_dir: str | Path,
    max_per_lang: int = 40,
    val_ratio: float = 0.5,
    seed: int = 42,
    include_non_lyric: bool = False,
) -> list[OcrSample]:
    """Sample diverse OCR line crops from pipeline artifact directories into JSONL + PNGs."""
    art_root = Path(artifacts_dir)
    out_path = Path(out_manifest)
    crops_root = Path(crops_dir)
    crops_root.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    artifact_dirs = _discover_artifact_dirs(art_root)
    candidates_by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for art_dir in artifact_dirs:
        ocr_raw = json.loads((art_dir / "ocr_raw.json").read_text(encoding="utf-8"))
        video_id = _video_id_from_artifact(art_dir, ocr_raw)
        track_idx, has_tracks = _track_context_index(art_dir)
        seen_video_texts: set[str] = set()

        for frame in ocr_raw.get("frames", []):
            fid = int(frame.get("frame_id", 0))
            rel_img = str(frame.get("image_path") or "")
            if not rel_img:
                continue
            frame_path = art_dir / rel_img
            if not frame_path.is_file():
                continue

            for box_idx, box in enumerate(frame.get("boxes", [])):
                text_norm = normalize_text(str(box.get("text_norm") or box.get("text_raw") or ""))
                if not text_norm:
                    continue
                bbox = box.get("bbox")
                polygon = box.get("polygon")
                if bbox is None and polygon:
                    bbox = polygon_to_bbox(polygon)
                if not bbox or len(bbox) != 4:
                    continue

                ctx = track_idx.get((fid, tuple(int(v) for v in bbox)), {})
                if has_tracks and not include_non_lyric and ctx:
                    if ctx.get("label") == "non_lyric" or ctx.get("decision") == "reject":
                        continue

                dedup_key = normalize_unicode_eval(text_norm)
                if not dedup_key or dedup_key in seen_video_texts:
                    continue
                seen_video_texts.add(dedup_key)

                lang = ctx.get("lang") or detect_line_lang(text_norm)
                if not lang or lang == "und":
                    lang = detect_line_lang(text_norm)
                script = str(box.get("script") or detect_script(text_norm))
                height_px = max(0, int(bbox[3]) - int(bbox[1]))
                conf = float(box.get("confidence") or 0.0)
                tags = _sample_tags(text_norm, script, height_px, conf)

                candidates_by_lang[lang].append(
                    {
                        "art_dir": art_dir,
                        "frame_path": frame_path,
                        "video_id": video_id,
                        "frame_id": fid,
                        "box_idx": box_idx,
                        "lang": lang,
                        "script": script,
                        "gt_text": text_norm,
                        "text_height_px": height_px,
                        "tags": tags,
                        "polygon": [[int(x), int(y)] for x, y in polygon] if polygon else None,
                        "bbox": [int(v) for v in bbox],
                    }
                )

    rng = random.Random(seed)
    exported: list[OcrSample] = []

    for lang in sorted(candidates_by_lang):
        pool = list(candidates_by_lang[lang])
        rng.shuffle(pool)
        selected = pool[: max(0, max_per_lang)]
        lang_videos = sorted({item["video_id"] for item in selected})

        for idx, item in enumerate(selected):
            img_bgr = cv2.imread(str(item["frame_path"]))
            if img_bgr is None:
                continue
            crop = _safe_crop_quad(img_bgr, item["polygon"], item["bbox"])
            if crop is None or getattr(crop, "size", 0) == 0:
                continue

            safe_vid = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in item["video_id"])
            sample_id = f"{safe_vid}_f{item['frame_id']:05d}_b{item['box_idx']}"
            crop_file = crops_root / f"{sample_id}.png"
            cv2.imwrite(str(crop_file), crop)

            try:
                stored_crop_path = str(crop_file.resolve().relative_to(out_path.parent.resolve()))
            except ValueError:
                stored_crop_path = str(crop_file)

            split = _deterministic_split(item["video_id"], lang_videos, idx, val_ratio)
            exported.append(
                OcrSample(
                    sample_id=sample_id,
                    video_id=item["video_id"],
                    frame_id=item["frame_id"],
                    lang=item["lang"],
                    script=item["script"],
                    split=split,
                    crop_path=stored_crop_path,
                    gt_text=item["gt_text"],
                    text_height_px=item["text_height_px"],
                    tags=item["tags"],
                    polygon=item["polygon"],
                    bbox=item["bbox"],
                    frame_path=str(item["frame_path"].resolve()),
                )
            )

    save_ocr_manifest(exported, out_path)
    return exported


def _resolve_manifest_path(path_str: str, manifest_dir: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.is_file():
        return p
    return manifest_dir / p


def _resolve_executed_model(engine: Any, requested_model: str) -> tuple[str, bool]:
    """Detect silent OCREngine fallback to DEFAULT_MODEL when _models is exposed."""
    models = getattr(engine, "_models", None)
    if not isinstance(models, Mapping):
        return requested_model, False
    default_model = getattr(engine, "DEFAULT_MODEL", None) or getattr(engine, "_default_model", None)
    if not default_model or requested_model == default_model:
        return requested_model, False
    default_instance = models.get(default_model)
    if requested_model not in models or (
        default_instance is not None and models.get(requested_model) is default_instance
    ):
        return str(default_model), True
    return requested_model, False


def _recognize_with_options(
    engine: OCREngine,
    crop: np.ndarray,
    *,
    model_id: str,
    skip_preprocess: bool = False,
) -> tuple[str, float, str]:
    kwargs: dict[str, Any] = {"model_id": model_id}
    if skip_preprocess and _supports_kwarg(engine.recognize_crop, "skip_preprocess"):
        kwargs["skip_preprocess"] = True
    return engine.recognize_crop(crop, **kwargs)


def apply_post_ocr_mode(text: str, lang: str, mode: str) -> str:
    """Apply optional post-OCR text processing ablation mode."""
    if mode == "none":
        return text
    if mode == "repair":
        return repair_text(text, lang=lang)
    raise ValueError(f"Unknown post-OCR mode {mode!r}; expected 'none' or 'repair'")


def run_single_config(
    samples: Sequence[OcrSample],
    *,
    manifest_dir: Path,
    model_id: str,
    preprocess_preset: str,
    post_ocr_mode: str = "none",
    include_reocr: bool = False,
    device: str = "auto",
    engine_factory: Callable[..., OCREngine] | None = None,
) -> dict[str, Any]:
    """Run one (model, preprocess, reocr, post_ocr) configuration over manifest samples."""
    thresholds, extra_opts = build_preprocess_config(preprocess_preset)
    runtime = resolve_runtime(device, rec_batch_size=1)
    factory = engine_factory or OCREngine
    engine = factory(
        default_model=model_id,
        runtime=runtime,
        preprocess_thresholds=thresholds,
    )

    predictions: dict[str, str] = {}
    latencies_ms: list[float] = []
    actual_models_used: dict[str, int] = defaultdict(int)
    fallback_to_default = False
    reocr_triggered = 0
    reocr_adopted = 0
    missing_crops = 0
    crop_margin_px = int(extra_opts.get("crop_margin_px", 0))
    margin_samples_recropped = 0
    margin_samples_skipped = 0
    warnings: list[str] = []

    for sample in samples:
        crop: np.ndarray | None = None
        if crop_margin_px > 0:
            if sample.frame_path and sample.polygon:
                frame_file = _resolve_manifest_path(sample.frame_path, manifest_dir)
                frame_img = cv2.imread(str(frame_file)) if frame_file.is_file() else None
                if frame_img is not None and getattr(frame_img, "size", 0) > 0:
                    recropped = _safe_crop_quad(
                        frame_img,
                        sample.polygon,
                        sample.bbox,
                        margin_px=crop_margin_px,
                    )
                    if recropped is not None and getattr(recropped, "size", 0) > 0:
                        crop = recropped
                        margin_samples_recropped += 1
                    else:
                        margin_samples_skipped += 1
                else:
                    margin_samples_skipped += 1
            else:
                margin_samples_skipped += 1

        if crop is None:
            crop_file = _resolve_manifest_path(sample.crop_path, manifest_dir)
            crop = cv2.imread(str(crop_file))
        if crop is None or getattr(crop, "size", 0) == 0:
            missing_crops += 1
            predictions[sample.sample_id] = ""
            continue

        t0 = time.perf_counter()
        raw_text, conf, used_model = _recognize_with_options(
            engine,
            crop,
            model_id=model_id,
            skip_preprocess=False,
        )
        used_model, fell_back = _resolve_executed_model(engine, used_model)
        if fell_back:
            fallback_to_default = True
        text_norm = normalize_text(raw_text, form="NFC")

        if include_reocr:
            is_multi = has_multicolor_strokes(crop, thresholds=thresholds)
            if conf < thresholds.fallback_min_confidence or is_multi:
                reocr_triggered += 1
                bw_crop = to_soft_bw_stroke_crop(crop, thresholds=thresholds)
                if bw_crop is not None and getattr(bw_crop, "size", 0) > 0:
                    bw_raw, bw_conf, bw_model = _recognize_with_options(
                        engine,
                        bw_crop,
                        model_id=used_model or model_id,
                        skip_preprocess=extra_opts["soft_bw_skip_repreprocess"],
                    )
                    bw_model, bw_fell_back = _resolve_executed_model(engine, bw_model)
                    if bw_fell_back:
                        fallback_to_default = True
                    bw_norm = normalize_text(bw_raw, form="NFC") if bw_raw else ""
                    recovers_extra = (
                        is_multi
                        and len(bw_norm.replace(" ", ""))
                        >= len(text_norm.replace(" ", "")) + thresholds.multicolor_min_extra_chars
                        and bw_conf >= thresholds.multicolor_min_bw_confidence
                    )
                    if bw_raw and (bw_conf > conf or recovers_extra):
                        text_norm = bw_norm
                        conf = bw_conf
                        used_model = bw_model
                        reocr_adopted += 1

        final_text = apply_post_ocr_mode(text_norm, sample.lang, post_ocr_mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        latencies_ms.append(elapsed_ms)
        actual_models_used[used_model] += 1
        predictions[sample.sample_id] = final_text

    if crop_margin_px > 0 and margin_samples_skipped > 0:
        msg = (
            f"crop_margin_px={crop_margin_px} skipped frame re-cropping for "
            f"{margin_samples_skipped}/{len(samples)} sample(s) missing frame_path/polygon or readable frame image; "
            "fell back to pre-cropped crop_path."
        )
        warnings.append(msg)
        logging.warning(msg)

    metrics = evaluate_ocr_samples(samples, predictions)
    median_ms = round(float(np.median(latencies_ms)), 2) if latencies_ms else 0.0
    p95_ms = round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0

    return {
        "model_id": model_id,
        "preprocess": preprocess_preset,
        "post_ocr": post_ocr_mode,
        "reocr": include_reocr,
        "actual_models_used": dict(sorted(actual_models_used.items())),
        "fallback_to_default": fallback_to_default,
        "deferred_preprocess_options": extra_opts["deferred_overrides"],
        "missing_crops": missing_crops,
        "margin_samples_recropped": margin_samples_recropped,
        "margin_samples_skipped": margin_samples_skipped,
        "warnings": warnings,
        "reocr_triggered": reocr_triggered,
        "reocr_adopted": reocr_adopted,
        "latency_ms": {
            "median_ms_per_crop": median_ms,
            "p95_ms_per_crop": p95_ms,
            "total_ms": round(sum(latencies_ms), 2),
        },
        "resources": {
            "peak_rss_mb": peak_rss_mb(),
            "vram_used_mb": vram_used_mb(),
        },
        "metrics": metrics,
    }


def _format_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Multilingual OCR Benchmark Report",
        "",
        f"- Generated at: `{report['generated_at']}`",
        f"- Manifest: `{report['manifest']}` ({report['total_samples']} samples)",
        f"- Device: `{report['device']}`",
        "",
        "## Matrix Summary",
        "",
        "| Model | Preprocess | Re-OCR | Post-OCR | Overall CER | Val CER | Test CER | ri->n | n->ri | Median ms | p95 ms | Peak RSS (MB) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for run in report.get("runs", []):
        m = run["metrics"]
        overall = m["overall"]
        splits = m["by_split"]
        val_cer = splits.get("stratified_val", {}).get("cer")
        test_cer = splits.get("stratified_test", {}).get("cer")
        tracked = overall.get("tracked_spans", {})
        lat = run["latency_ms"]
        res = run["resources"]
        lines.append(
            f"| {run['model_id']} | {run['preprocess']} | {run['reocr']} | {run['post_ocr']} "
            f"| {overall['cer'] * 100:.2f}% "
            f"| {f'{val_cer * 100:.2f}%' if val_cer is not None else 'n/a'} "
            f"| {f'{test_cer * 100:.2f}%' if test_cer is not None else 'n/a'} "
            f"| {tracked.get('ri->n', 0)} | {tracked.get('n->ri', 0)} "
            f"| {lat['median_ms_per_crop']:.2f} | {lat['p95_ms_per_crop']:.2f} "
            f"| {res['peak_rss_mb']:.1f} |"
        )

    lines.extend(["", "## Per-Language Breakdown", ""])
    for run in report.get("runs", []):
        lines.append(
            f"### `{run['model_id']}` / `{run['preprocess']}` "
            f"(reocr={run['reocr']}, post_ocr={run['post_ocr']})"
        )
        lines.append("")
        lines.append("| Split | Lang | Samples | CER | WER | WER Applicable | char_edits/ref_chars | ri->n | n->ri |")
        lines.append("|---|---|---:|---:|---:|---|---|---:|---:|")
        for split_name, split_data in sorted(run["metrics"]["by_split"].items()):
            for lang, lang_data in sorted(split_data.get("by_lang", {}).items()):
                tracked = lang_data.get("tracked_spans", {})
                wer_str = f"{lang_data['wer'] * 100:.2f}%" if lang_data.get("wer_applicable", True) else "n/a"
                lines.append(
                    f"| {split_name} | {lang} | {lang_data['n_samples']} "
                    f"| {lang_data['cer'] * 100:.2f}% | {wer_str} "
                    f"| {lang_data.get('wer_applicable', True)} "
                    f"| {lang_data['char_edits']}/{lang_data['ref_chars']} "
                    f"| {tracked.get('ri->n', 0)} | {tracked.get('n->ri', 0)} |"
                )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_benchmark_matrix(
    *,
    manifest_path: str | Path,
    models: Sequence[str],
    preprocess_presets: Sequence[str],
    out_dir: str | Path = "reports/bench",
    post_ocr_modes: Sequence[str] = ("none",),
    reocr_modes: Sequence[bool] = (False,),
    device: str = "auto",
    splits_filter: Sequence[str] | None = None,
    engine_factory: Callable[..., OCREngine] | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Execute the full model x preprocess x re-OCR x post-OCR benchmark matrix."""
    m_path = Path(manifest_path)
    samples = load_ocr_manifest(m_path)
    if splits_filter:
        allowed = set(splits_filter)
        samples = [s for s in samples if s.split in allowed]

    runs: list[dict[str, Any]] = []
    for model_id in models:
        for preset in preprocess_presets:
            for reocr in reocr_modes:
                for post_ocr in post_ocr_modes:
                    runs.append(
                        run_single_config(
                            samples,
                            manifest_dir=m_path.parent,
                            model_id=model_id,
                            preprocess_preset=preset,
                            post_ocr_mode=post_ocr,
                            include_reocr=reocr,
                            device=device,
                            engine_factory=engine_factory,
                        )
                    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(m_path),
        "total_samples": len(samples),
        "device": device,
        "tracked_spans": [f"{r}->{h}" for r, h in DEFAULT_TRACKED_SPANS],
        "runs": runs,
    }

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_root / f"ocr_bench_{stamp}.json"
    md_path = out_root / f"ocr_bench_{stamp}.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_format_markdown_report(report), encoding="utf-8")
    return report, json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--export-manifest", action="store_true", help="Sample crops into a JSONL manifest")
    mode_group.add_argument("--run-matrix", action="store_true", help="Run OCR model/preprocess benchmark matrix")

    # Export manifest options
    parser.add_argument("--artifacts-dir", default="outputs", help="Root dir with video artifacts / ocr_raw.json")
    parser.add_argument("--out", default="reports/bench/ocr_manifest.jsonl", help="Output JSONL manifest path")
    parser.add_argument("--crops-dir", default="reports/bench/crops", help="Directory for extracted crop PNGs")
    parser.add_argument("--max-per-lang", type=int, default=40, help="Max sampled crops per language")
    parser.add_argument("--val-ratio", type=float, default=0.5, help="Fraction assigned to stratified_val")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed")
    parser.add_argument("--include-non-lyric", action="store_true", help="Include non-lyric tracks when sampling")

    # Matrix options
    parser.add_argument("--manifest", default="reports/bench/ocr_manifest.jsonl", help="Input JSONL manifest path")
    parser.add_argument("--models", default="PP-OCRv6_rec_small", help=f"Comma-separated models ({', '.join(DEFAULT_MODELS)})")
    parser.add_argument("--preprocess", default="baseline", help=f"Comma-separated presets ({', '.join(PREPROCESS_PRESETS)})")
    parser.add_argument("--post-ocr", default="none", help="Comma-separated post-OCR modes: none,repair")
    parser.add_argument("--include-post-ocr", action="store_true", help="Evaluate both none and repair post-OCR modes")
    parser.add_argument("--include-reocr", action="store_true", help="Evaluate both reocr=False and reocr=True")
    parser.add_argument("--splits", default="", help="Optional comma-separated splits filter")
    parser.add_argument("--device", default="auto", help="Runtime device (auto, cpu, cuda)")
    parser.add_argument("--out-dir", default="reports/bench", help="Output directory for JSON + Markdown reports")

    args = parser.parse_args(argv)

    if args.export_manifest:
        samples = export_manifest_from_artifacts(
            artifacts_dir=args.artifacts_dir,
            out_manifest=args.out,
            crops_dir=args.crops_dir,
            max_per_lang=args.max_per_lang,
            val_ratio=args.val_ratio,
            seed=args.seed,
            include_non_lyric=args.include_non_lyric,
        )
        print(f"Exported {len(samples)} samples to {args.out}")
        return 0

    models = _parse_csv(args.models)
    presets = _parse_csv(args.preprocess)
    post_ocr_modes = _parse_csv(args.post_ocr)
    if args.include_post_ocr and "repair" not in post_ocr_modes:
        post_ocr_modes.append("repair")
    reocr_modes = (False, True) if args.include_reocr else (False,)
    splits_filter = _parse_csv(args.splits) if args.splits else None

    report, json_path, md_path = run_benchmark_matrix(
        manifest_path=args.manifest,
        models=models,
        preprocess_presets=presets,
        out_dir=args.out_dir,
        post_ocr_modes=post_ocr_modes,
        reocr_modes=reocr_modes,
        device=args.device,
        splits_filter=splits_filter,
    )
    print(f"Evaluated {len(report['runs'])} matrix configurations over {report['total_samples']} samples")
    print(f"JSON report    : {json_path}")
    print(f"Markdown report: {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
