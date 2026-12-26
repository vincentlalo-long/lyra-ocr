#!/usr/bin/env python3
"""Benchmark & visual preview generator for the Stage 2A/2B VLM Hybrid pipeline.

Runs across all real videos in outputs/ (never mutating outputs/), generates real
Stage 2A contact sheets and Stage 2B native-resolution vertical crop strips, and
measures exact gating counts, API call counts, image payload KB, token/cost budget,
and local preparation latency. Supports --live when GEMINI_API_KEY is configured.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from lyra_ocr.config import DEFAULT_VLM_HYBRID_CONFIG, VLMHybridConfig
from lyra_ocr.layers import refresh_dict_tracks_layers
from lyra_ocr.lyric.select import load_artifacts
from lyra_ocr.vlm.client import GeminiVLMClient, estimate_gemini_cost_usd, resolve_gemini_api_key
from lyra_ocr.vlm.pipeline import run_vlm_hybrid_stage
from lyra_ocr.vlm.strip_ocr import select_vlm_candidate_tracks

DEFAULT_PREVIEW_DIR = Path(
    "/home/danglong/.gemini/antigravity/brain/e2536121-84d0-46ce-9291-e60a1bbcde6d/vlm_hybrid_preview"
)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
    return slug[:48]


def _estimate_gemini_image_tokens(width: int, height: int) -> int:
    """Gemini 2.5 image tiling token budget: 258 tokens per 768x768 tile (min 258)."""
    if width <= 384 and height <= 384:
        return 258
    tiles_x = max(1, math.ceil(width / 768.0))
    tiles_y = max(1, math.ceil(height / 768.0))
    return tiles_x * tiles_y * 258


def benchmark_video(
    art_dir: Path,
    *,
    live: bool = False,
    preview_dir: Path | None = None,
    cache_dir: Path | None = None,
    config: VLMHybridConfig = DEFAULT_VLM_HYBRID_CONFIG,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    manifest, tracks, _ = load_artifacts(art_dir)
    probe = manifest.get("probe") if isinstance(manifest.get("probe"), dict) else {}
    frame_w = int(probe.get("width") or 1280)
    frame_h = int(probe.get("height") or 720)
    duration_ms = int(float(probe.get("duration") or 0.0) * 1000)
    cfg_meta = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    sample_fps = float(cfg_meta.get("sample_fps") or 0.0)
    sample_interval_ms = int(round(1000.0 / sample_fps)) if sample_fps > 0 else 0

    refresh_dict_tracks_layers(
        tracks,
        frame_w,
        frame_h,
        duration_ms,
        sample_interval_ms=sample_interval_ms,
    )

    pre_candidates = select_vlm_candidate_tracks(tracks, config=config)
    reason_counts = Counter(tag for c in pre_candidates for tag in c.reason_tags)

    client = GeminiVLMClient(
        cache_dir=cache_dir,
        config=config,
        dry_run=(not live),
    )
    report = run_vlm_hybrid_stage(
        art_dir,
        tracks,
        frame_width=frame_w,
        frame_height=frame_h,
        client=client,
        config=config,
        preview_dir=preview_dir,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Estimate Gemini 2.5 Flash token usage (exact tiling formula + prompt/output overhead)
    est_prompt_tokens = 0
    est_output_tokens = 0
    if report.contact_sheet_generated:
        est_prompt_tokens += _estimate_gemini_image_tokens(config.contact_sheet_width, config.contact_sheet_height) + 260
        est_output_tokens += 350
    for batch in report.strip_result.batches:
        est_prompt_tokens += _estimate_gemini_image_tokens(batch.width, batch.height) + 240
        est_output_tokens += 75 * len(batch.items) + 40

    obs_prompt = int(report.telemetry.get("prompt_tokens") or 0)
    obs_output = int(report.telemetry.get("output_tokens") or 0)
    use_prompt = obs_prompt if (live and obs_prompt > 0) else est_prompt_tokens
    use_output = obs_output if (live and obs_output > 0) else est_output_tokens
    est_cost_usd = estimate_gemini_cost_usd(use_prompt, use_output, client.model)

    stage2a_calls = 1 if report.contact_sheet_generated else 0
    stage2b_calls = report.strip_result.n_batches
    return {
        "video": art_dir.name,
        "resolution": f"{frame_w}x{frame_h}",
        "duration_s": round(duration_ms / 1000.0, 1),
        "total_tracks": len(tracks),
        "candidates_gated": report.strip_result.n_candidates_selected,
        "gating_pct": round(100.0 * report.strip_result.n_candidates_selected / max(1, len(tracks)), 1),
        "reason_breakdown": dict(reason_counts),
        "strips_cropped": report.strip_result.n_strips_cropped,
        "stage2a_calls": stage2a_calls,
        "stage2b_calls": stage2b_calls,
        "total_api_calls": stage2a_calls + stage2b_calls,
        "contact_sheet_kb": round(report.contact_sheet_kb, 1),
        "strip_payload_kb": round(report.strip_result.total_strip_bytes / 1024.0, 1),
        "total_payload_kb": round(report.total_payload_kb, 1),
        "est_prompt_tokens": use_prompt,
        "est_output_tokens": use_output,
        "est_cost_usd": round(est_cost_usd, 6),
        "prep_latency_ms": round(elapsed_ms, 1),
        "live_mode": live,
        "vlm_repairs": report.strip_result.n_vlm_repairs_accepted,
        "vlm_roles_rejected": report.strip_result.n_roles_rejected,
        "vlm_guarded": report.strip_result.n_hallucinations_guarded,
        "preview_dir": str(preview_dir) if preview_dir else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Stage 2A/2B VLM Hybrid pipeline across outputs/")
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=Path("/home/danglong/projects/lyra-ocr/outputs"),
        help="Path to outputs directory containing video artifact folders.",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=DEFAULT_PREVIEW_DIR,
        help="Directory to write visual preview JPEGs.",
    )
    parser.add_argument(
        "--preview-match",
        nargs="*",
        default=["Senbonzakura", "Lasting_Moment", "Fatima"],
        help="Substrings selecting which videos save preview contact sheets & strip batches.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute live Gemini REST API calls if GEMINI_API_KEY is available.",
    )
    args = parser.parse_args()

    has_key = resolve_gemini_api_key() is not None
    live_active = bool(args.live and has_key)
    cache_dir = Path(tempfile.gettempdir()) / "lyra_vlm_bench_cache"

    print(
        f"Mode: {'LIVE (Gemini REST)' if live_active else 'DRY-RUN (offline image+budget benchmark)'} | "
        f"model={DEFAULT_VLM_HYBRID_CONFIG.model} | api_key_present={has_key}"
    )

    art_dirs = sorted(
        d for d in args.outputs_dir.iterdir() if d.is_dir() and (d / "tracks.json").is_file()
    )
    rows: list[dict[str, Any]] = []
    for art_dir in art_dirs:
        save_prev = None
        if args.preview_dir and any(tok.lower() in art_dir.name.lower() for tok in args.preview_match):
            save_prev = args.preview_dir / _slugify(art_dir.name)
        row = benchmark_video(
            art_dir,
            live=live_active,
            preview_dir=save_prev,
            cache_dir=cache_dir,
        )
        rows.append(row)

    header = (
        f"{'Video':42s} | {'Trk':>3s} | {'Gated':>5s} | {'Calls':>5s} | "
        f"{'CS KB':>6s} | {'Str KB':>6s} | {'Tot KB':>6s} | {'Tok(In/Out)':>11s} | {'Est USD':>8s} | {'Prep ms':>7s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        calls_s = f"{r['stage2a_calls']}+{r['stage2b_calls']}={r['total_api_calls']}"
        tok_s = f"{r['est_prompt_tokens']}/{r['est_output_tokens']}"
        print(
            f"{r['video'][:42]:42s} | {r['total_tracks']:3d} | "
            f"{r['candidates_gated']:2d}({r['gating_pct']:4.1f}%) | {calls_s:>5s} | "
            f"{r['contact_sheet_kb']:6.1f} | {r['strip_payload_kb']:6.1f} | "
            f"{r['total_payload_kb']:6.1f} | {tok_s:>11s} | ${r['est_cost_usd']:.5f} | {r['prep_latency_ms']:7.1f}"
        )

    tot_tracks = sum(r["total_tracks"] for r in rows)
    tot_gated = sum(r["candidates_gated"] for r in rows)
    tot_calls = sum(r["total_api_calls"] for r in rows)
    tot_kb = sum(r["total_payload_kb"] for r in rows)
    tot_cost = sum(r["est_cost_usd"] for r in rows)
    print("-" * len(header))
    print(
        f"TOTAL ({len(rows)} videos): tracks={tot_tracks}, gated={tot_gated} "
        f"({100.0 * tot_gated / max(1, tot_tracks):.1f}%), api_calls={tot_calls}, "
        f"payload={tot_kb:.1f} KB, est_cost=${tot_cost:.5f}"
    )

    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        (args.preview_dir / "bench_summary.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
