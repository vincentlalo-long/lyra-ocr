"""Event-triggered VLM hybrid pipeline (Stage 2A contact-sheet + Stage 2B strip OCR)."""

from lyra_ocr.vlm.client import (
    GeminiVLMClient,
    VLMResponse,
    VLMTelemetry,
    estimate_gemini_cost_usd,
    parse_json_response,
    resolve_gemini_api_key,
)
from lyra_ocr.vlm.contact_sheet import (
    ContactSheetArtifact,
    ContactSheetCell,
    ContactSheetProfile,
    apply_contact_sheet_profile_to_tracks,
    build_contact_sheet,
    profile_video_layout,
    select_contact_sheet_frames,
)
from lyra_ocr.vlm.pipeline import VLMHybridReport, run_vlm_hybrid_stage
from lyra_ocr.vlm.strip_ocr import (
    GuardDecision,
    StripBatchArtifact,
    StripCandidate,
    StripOCRResult,
    apply_ctc_hallucination_guard,
    crop_native_strip,
    run_vlm_strip_ocr,
    select_peak_crop_for_track,
    select_vlm_candidate_tracks,
    stitch_vertical_strip_batch,
)

__all__ = [
    "GeminiVLMClient",
    "VLMResponse",
    "VLMTelemetry",
    "estimate_gemini_cost_usd",
    "parse_json_response",
    "resolve_gemini_api_key",
    "ContactSheetArtifact",
    "ContactSheetCell",
    "ContactSheetProfile",
    "select_contact_sheet_frames",
    "build_contact_sheet",
    "profile_video_layout",
    "apply_contact_sheet_profile_to_tracks",
    "StripCandidate",
    "StripBatchArtifact",
    "GuardDecision",
    "StripOCRResult",
    "select_vlm_candidate_tracks",
    "crop_native_strip",
    "select_peak_crop_for_track",
    "stitch_vertical_strip_batch",
    "apply_ctc_hallucination_guard",
    "run_vlm_strip_ocr",
    "VLMHybridReport",
    "run_vlm_hybrid_stage",
]
