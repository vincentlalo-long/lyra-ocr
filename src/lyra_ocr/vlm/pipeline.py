"""Orchestrator for the Event-Triggered VLM Hybrid stage (Stage 2A + Stage 2B)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from lyra_ocr.config import DEFAULT_VLM_HYBRID_CONFIG, VLMHybridConfig
from lyra_ocr.vlm.client import GeminiVLMClient
from lyra_ocr.vlm.contact_sheet import (
    ContactSheetArtifact,
    ContactSheetProfile,
    apply_contact_sheet_profile_to_tracks,
    profile_video_layout,
)
from lyra_ocr.vlm.strip_ocr import StripOCRResult, run_vlm_strip_ocr

logger = logging.getLogger(__name__)


@dataclass
class VLMHybridReport:
    """Combined Stage 2A + Stage 2B report and cost telemetry."""

    enabled: bool = True
    dry_run: bool = False
    contact_sheet_generated: bool = False
    contact_sheet_kb: float = 0.0
    contact_sheet_cells: int = 0
    profile: ContactSheetProfile = field(default_factory=ContactSheetProfile)
    profile_filter_stats: dict[str, int] = field(default_factory=dict)
    strip_result: StripOCRResult = field(default_factory=StripOCRResult)
    telemetry: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def total_planned_api_calls(self) -> int:
        return (1 if self.contact_sheet_generated else 0) + self.strip_result.n_batches

    @property
    def total_payload_kb(self) -> float:
        return self.contact_sheet_kb + (self.strip_result.total_strip_bytes / 1024.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "dry_run": self.dry_run,
            "total_planned_api_calls": self.total_planned_api_calls,
            "total_payload_kb": round(self.total_payload_kb, 2),
            "contact_sheet": {
                "generated": self.contact_sheet_generated,
                "cells": self.contact_sheet_cells,
                "size_kb": round(self.contact_sheet_kb, 2),
                "profile": self.profile.to_dict(),
                "filter_stats": self.profile_filter_stats,
            },
            "strip_ocr": self.strip_result.to_dict(),
            "telemetry": self.telemetry,
            "warnings": self.warnings,
        }


def run_vlm_hybrid_stage(
    artifact_dir: str | Path,
    tracks: list[dict[str, Any]],
    *,
    frame_width: int = 1280,
    frame_height: int = 720,
    client: GeminiVLMClient | None = None,
    config: VLMHybridConfig | None = None,
    cache_dir: str | Path | None = None,
    dry_run: bool = False,
    preview_dir: str | Path | None = None,
    contact_frame_loader: Callable[[int, str], np.ndarray | None] | None = None,
    strip_frame_loader: Callable[[int], np.ndarray | None] | None = None,
) -> VLMHybridReport:
    """Run Stage 2A contact-sheet layout profiling and Stage 2B strip-batch OCR."""
    cfg = config or DEFAULT_VLM_HYBRID_CONFIG
    vlm_client = client or GeminiVLMClient(
        cache_dir=cache_dir,
        config=cfg,
        dry_run=dry_run,
    )

    report = VLMHybridReport(enabled=True, dry_run=vlm_client.dry_run)
    prev_root = Path(preview_dir) if preview_dir is not None else None

    # Stage 2A: Video-level contact-sheet profiling
    cs_preview = (prev_root / "contact_sheet.jpg") if prev_root is not None else None
    sheet: ContactSheetArtifact | None = None
    try:
        sheet, profile = profile_video_layout(
            artifact_dir,
            tracks,
            vlm_client,
            config=cfg,
            frame_loader=contact_frame_loader,
            save_preview_path=cs_preview,
        )
    except Exception as exc:
        logger.warning("VLM Stage 2A contact-sheet profiling failed: %s", exc)
        profile = ContactSheetProfile(ok=False, error=str(exc))
        report.warnings.append(f"vlm_stage2a_error: {exc}")

    if sheet is not None:
        report.contact_sheet_generated = True
        report.contact_sheet_kb = sheet.size_kb
        report.contact_sheet_cells = len(sheet.cells)
    report.profile = profile

    if profile.ok:
        report.profile_filter_stats = apply_contact_sheet_profile_to_tracks(
            tracks,
            profile,
            frame_width=frame_width,
            frame_height=frame_height,
            config=cfg,
        )
    elif profile.error and profile.error not in ("dry_run",):
        report.warnings.append(f"vlm_stage2a_skipped: {profile.error}")

    # Stage 2B: Event-triggered native-res strip batching + OCRAssistor guard
    try:
        strip_res = run_vlm_strip_ocr(
            artifact_dir,
            tracks,
            vlm_client,
            config=cfg,
            profile=profile if profile.ok else None,
            frame_loader=strip_frame_loader,
            save_preview_dir=prev_root,
        )
        report.strip_result = strip_res
    except Exception as exc:
        logger.warning("VLM Stage 2B strip OCR failed: %s", exc)
        report.warnings.append(f"vlm_stage2b_error: {exc}")

    report.telemetry = vlm_client.telemetry.to_dict()
    return report
