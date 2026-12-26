"""Centralized, immutable threshold configurations for the Lyra OCR pipeline.

Each stage exposes a frozen dataclass whose defaults preserve the empirically
tuned production constants while allowing callers and experiments to inspect or
override thresholds in one place without touching algorithm code.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LayerDiscoveryThresholds:
    """Spatial clustering and layer-kind classification thresholds for ``layers.py``."""

    text_similarity_threshold: float = 0.70
    cluster_cy_tolerance: float = 0.030
    cluster_cx_tolerance: float = 0.25
    cluster_cy_weight: float = 4.0
    center_cx_min: float = 0.30
    center_cx_max: float = 0.70
    max_cx_stddev: float = 0.14
    side_lyric_cx_min: float = 0.20
    side_lyric_cx_max: float = 0.80
    side_lyric_max_cx_stddev: float = 0.05
    side_lyric_min_tracks: int = 12
    side_lyric_min_distinct_texts: int = 10
    side_lyric_max_credit_ratio: float = 0.35
    aligned_edge_max_stddev: float = 0.035
    aligned_edge_min_tracks: int = 8
    aligned_edge_min_distinct_texts: int = 6
    aligned_edge_cluster_tol: float = 0.04
    credit_wall_min_simultaneous: int = 5
    credit_wall_min_overlap_ratio: float = 0.50
    credit_wall_min_y_sep: float = 0.030
    credit_wall_max_edge_diff: float = 0.08
    credit_wall_max_overlap_cx_diff: float = 0.18
    credit_wall_max_adj_y_gap: float = 0.15
    credit_wall_recurring_band_min_distinct: int = 4
    credit_wall_min_y_span: float = 0.20
    karaoke_same_y_tol: float = 0.015
    hud_code_max_len: int = 6
    hud_code_min_ratio: float = 0.60
    lyric_min_tracks: int = 4
    lyric_min_distinct_texts: int = 4
    lyric_alt_min_tracks: int = 8
    lyric_min_distinct_ratio: float = 0.30
    lyric_min_median_dur_ms: int = 500
    overlay_min_tracks: int = 3
    overlay_max_distinct_texts: int = 2
    companion_y_dist_min: float = 0.025
    companion_y_dist_max: float = 0.16
    companion_min_time_overlap_ratio: float = 0.50


@dataclass(frozen=True)
class GroupingThresholds:
    """Layer consolidation, cue deduplication, and multiline grouping thresholds."""

    # Text matching and duplicate band merging
    substring_match_min_len: int = 8
    layer_text_similarity: float = 0.90
    duplicate_min_containment: float = 0.70
    duplicate_max_y_gap: float = 0.12

    # Parallel bilingual layer detection
    bilingual_min_overlap_ratio: float = 0.45
    bilingual_min_cues: int = 8
    bilingual_min_len_ratio: float = 0.45
    bilingual_min_y_separation: float = 0.035
    bilingual_min_romaji_score: float = 0.30
    bilingual_min_spanish_rate: float = 0.10
    bilingual_dominant_ratio: float = 2.0

    # Same-language layer consolidation
    consolidate_overlap_threshold: float = 0.25
    consolidate_overlap_margin_ms: int = 200
    companion_band_y_min: float = 0.02
    companion_band_y_max: float = 0.18
    companion_band_x_min: float = 0.15
    companion_band_x_max: float = 0.85
    noisy_layer_min_dom_ratio: float = 0.35
    noisy_layer_min_cues: int = 10
    gap_cue_max_y_diff: float = 0.22

    # Track segment jitter consolidation
    segment_cjk_min_similarity: float = 0.55
    segment_non_cjk_min_similarity: float = 0.72
    fade_glitch_min_similarity: float = 0.45

    # Cross-layer coverage audit & gap recovery
    audit_major_layer_min_cues: int = 8
    audit_cue_overlap_pad_ms: int = 600
    audit_track_overlap_pad_ms: int = 500
    audit_max_y_dist: float = 0.08

    # Simultaneous multi-line resolution & same-Y flicker collapse
    short_wrap_max_dur_ms: int = 4000
    short_wrap_max_words: int = 12
    short_wrap_max_cjk_chars: int = 22
    continuation_wrap_max_dur_ms: int = 12500
    continuation_wrap_max_words: int = 24
    continuation_wrap_max_cjk_chars: int = 38
    continuation_wrap_start_delta_ms: int = 1200
    continuation_wrap_end_delta_ms: int = 1500
    continuation_spillover_max_words: int = 3
    continuation_spillover_max_len_ratio: float = 0.28
    min_stagger_gap_ms: int = 350
    same_y_band_tolerance: float = 0.032
    same_y_min_containment: float = 0.70
    simultaneous_start_delta_ms: int = 600
    simultaneous_min_iou: float = 0.60
    flicker_min_meaningful_chars: int = 4
    wrap_y_diff_min: float = 0.015
    wrap_y_diff_max: float = 0.18

    # Cue deduplication & fade-transition merging
    dedupe_max_y_diff: float = 0.08
    dedupe_min_bbox_iou: float = 0.30
    dedupe_text_similarity: float = 0.88
    dedupe_affix_similarity: float = 0.80
    dedupe_affix_min_chars: int = 10
    fade_max_gap_ms: int = 800
    fade_max_dur_ms: int = 1400
    fade_min_similarity: float = 0.62
    fade_strong_similarity: float = 0.75
    fade_affix_min_chars: int = 4
    fade_short_text_max_chars: int = 3
    merge_max_start_delta_ms: int = 1500
    merge_overlap_gap_ms: int = 200
    merge_split_max_gap_ms: int = 2500
    same_track_max_gap_ms: int = 8000
    upgrade_min_extra_chars: int = 3
    upgrade_max_conf_drop: float = 0.05

    # Cross-layer solitary cue sharing
    share_min_gap_ms: int = 1200
    share_min_cue_dur_ms: int = 900
    share_major_layer_min_cues: int = 8
    share_major_layer_min_small_cues: int = 2
    share_major_layer_min_ratio: float = 0.25
    share_solitary_pad_ms: int = 800
    share_neighbor_slack_ms: int = 200
    share_non_en_layer_min_en_prob: float = 0.85
    share_non_en_layer_min_words: int = 2
    share_min_vocal_ratio: float = 0.30


@dataclass(frozen=True)
class ClassificationThresholds:
    """Rule-based lyric vs non-lyric track classification thresholds for ``classify.py``."""

    # Active reading zone & intro/outro card priors
    reading_zone_cx_min: float = 0.10
    reading_zone_cx_max: float = 0.90
    reading_zone_cy_min: float = 0.20
    reading_zone_cy_max: float = 0.95
    reading_zone_min_aspect_ratio: float = 1.0
    card_max_words: int = 4
    card_start_ratio_max: float = 0.01
    card_cy_max: float = 0.65
    card_min_area_ratio: float = 0.03
    card_max_aspect_ratio: float = 3.5
    intro_end_ratio_max: float = 0.08
    outro_start_ratio_min: float = 0.95

    # Trajectory drift & channel/chat/persistence filters
    max_spatial_variance_non_lyric: float = 0.04
    channel_token_min_len: int = 3
    channel_partial_max_dom_tokens: int = 5
    channel_min_similarity: float = 0.75
    channel_substring_min_len_ratio: float = 0.4
    chat_rail_min_cx: float = 0.78
    chat_rail_max_area_ratio: float = 0.02
    chat_rail_max_dur_ms: int = 5000
    chat_rail_min_aspect_ratio: float = 3.0
    persistent_min_lifetime_ratio: float = 0.45
    persistent_max_text_changes: int = 1
    hashtag_min_len: int = 4

    # Audio VAD & intro credit / title matching
    vad_silent_max_vocal_ratio: float = 0.05
    vad_intro_start_ratio_max: float = 0.20
    vad_outro_start_ratio_min: float = 0.80
    intro_credit_start_ratio_max: float = 0.15
    intro_signoff_window_ratio: float = 0.15
    outro_signoff_window_ratio: float = 0.12
    split_title_intro_ratio: float = 0.15
    split_title_outro_ratio: float = 0.12
    boundary_intro_min_ms: int = 15000
    boundary_intro_ratio: float = 0.15
    boundary_outro_min_ms: int = 18000
    boundary_outro_ratio: float = 0.12
    boundary_gate_vocal_ratio_min: float = 0.18
    title_token_min_len: int = 3
    title_token_max_dom_tokens: int = 4
    title_token_min_coverage: float = 0.50
    title_min_similarity: float = 0.75
    title_substring_min_len_ratio: float = 0.6
    chorus_prior_track_end_slack_ms: int = 500
    chorus_prior_track_min_dur_ms: int = 800
    chorus_min_prior_tracks: int = 2
    lyric_min_dur_ms: int = 500
    lyric_max_dur_ms: int = 16000
    title_intro_start_ratio_with_layers: float = 0.12
    title_intro_start_ratio_fallback: float = 0.25

    # Layer membership, intro cards, lyric streams & fallback rules
    lyric_min_chars: int = 2
    lyric_layer_min_dur_ms: int = 400
    intro_card_start_ratio_max: float = 0.05
    intro_card_end_ms_max: int = 15000
    intro_card_max_text_changes: int = 1
    intro_card_strict_min_dur_ms: int = 2000
    intro_card_strict_max_dur_ms: int = 9000
    lyric_stream_min_distinct_changes: int = 2
    lyric_stream_max_spatial_variance: float = 0.02
    fluctuation_lyric_min_words: int = 2
    corner_side_cx_min: float = 0.25
    corner_side_cx_max: float = 0.75
    single_frame_min_words: int = 2
    single_frame_min_aspect_ratio: float = 2.0


@dataclass(frozen=True)
class OcrPreprocessThresholds:
    """Crop preprocessing, soft B&W normalization, whitespace & fallback thresholds."""

    # Standard recognition preprocessing
    upscale_trigger_height_px: int = 36
    upscale_min_scale: float = 2.0
    upscale_target_height_px: float = 56.0
    enable_clahe: bool = True
    clahe_min_std: float = 8.0
    clahe_clip_limit: float = 1.8
    clahe_tile_grid_size: tuple[int, int] = (4, 4)
    border_pad_px: int = 4
    crop_margin_px: int = 0
    soft_bw_skip_repreprocess: bool = True

    # Border background distance & soft B&W stroke normalization
    border_y_fraction_div: int = 8
    border_x_fraction_div: int = 20
    soft_bw_min_height_px: int = 48
    soft_bw_low_percentile: float = 15.0
    soft_bw_high_percentile: float = 98.0

    # Visual word-space reconstruction
    spaced_max_token_len_guard: int = 14
    unspaced_min_len_guard: int = 9
    whitespace_min_crop_height_px: int = 4
    whitespace_min_crop_width_px: int = 8
    whitespace_min_fg_max: float = 18.0
    whitespace_fg_ref_percentile: float = 98.0
    whitespace_fg_ref_max_ratio: float = 0.5
    whitespace_ink_thresh_min: float = 18.0
    whitespace_ink_thresh_ratio: float = 0.25
    whitespace_smooth_kernel_px: int = 3
    whitespace_min_gap_px: int = 6
    whitespace_min_gap_height_ratio: float = 0.45
    whitespace_valley_density_max: float = 0.04
    whitespace_valley_rel_pos_min: float = 0.08
    whitespace_valley_rel_pos_max: float = 0.92
    whitespace_min_split_char_gap: int = 2

    # Fallback recognition routing
    fallback_min_confidence: float = 0.88

    # DecompST outline peeling & multicolor karaoke stroke detection
    outline_peel_min_bg_l: float = 85.0
    outline_peel_min_fill_pixels: int = 8
    outline_peel_min_fill_ratio: float = 0.005
    outline_peel_bright_fill_delta_l: float = 20.0
    outline_peel_dark_outline_delta_l: float = 35.0
    outline_peel_dark_pixel_delta_l: float = 20.0
    outline_peel_max_chroma: float = 25.0
    multicolor_fg_dist_min: float = 25.0
    multicolor_fg_percentile: float = 75.0
    multicolor_min_fg_pixels: int = 16
    multicolor_band_y_min: float = 0.20
    multicolor_band_y_max: float = 0.80
    multicolor_chroma_std_min: float = 10.0
    multicolor_min_extra_chars: int = 4
    multicolor_min_bw_confidence: float = 0.78

    # Two-pass sharpest-keyframe re-OCR (opt-in until benchmark gates pass)
    enable_pass2_reocr: bool = False
    pass2_max_keyframes_per_track: int = 3
    pass2_trigger_confidence: float = 0.90
    pass2_default_model_id: str = "multi_PP-OCRv6_rec_medium"


@dataclass(frozen=True)
class VocalIsolationThresholds:
    """Mid-Side HPSS vocal isolation and RMS-VAD thresholds for ``audio/extract.py`` and ``audio/vad.py``."""

    stft_nperseg: int = 1024
    stft_noverlap: int = 768
    side_suppression_weight: float = 1.2
    hpss_harmonic_kernel: int = 15
    hpss_percussive_kernel: int = 15
    vocal_band_low_hz: float = 180.0
    vocal_band_high_hz: float = 3800.0
    vad_band_low_hz: float = 300.0
    vad_band_high_hz: float = 3400.0
    isolated_vad_ref_percentile: float = 95.0
    isolated_vad_ref_min_rms: float = 1e-4
    isolated_vad_silence_floor: float = 0.002
    vad_active_frame_threshold: float = 0.35


@dataclass(frozen=True)
class ASRAlignmentThresholds:
    """Vocal language routing and word-level ASR alignment thresholds for ``asr.py``."""

    non_en_min_cues: int = 5
    word_window_pad_ms: int = 400
    fuzzy_token_similarity_min: float = 0.70
    word_match_ratio_min: float = 0.50
    total_similarity_min: float = 0.55
    whisper_no_speech_prob_max: float = 0.85
    whisper_fallback_min_segments: int = 3
    whisper_fallback_min_words: int = 5
    whisper_fallback_min_duration_sec: float = 20.0
    whisper_cache_min_segments_long_audio: int = 1
    whisper_cache_long_audio_min_sec: float = 30.0
    boundary_gate_asr_score_min: float = 0.15
    boundary_gate_min_asr_segments: int = 5
    boundary_gate_asr_margin_ms: int = 2500


@dataclass(frozen=True)
class TimingThresholds:
    """Acoustic evidence used to refine visual timestamps."""

    hop_ms: int = 10
    quiet_ms: int = 100
    attack_ms: int = 80
    sustained_ratio: float = 0.75
    quiet_ratio: float = 0.6
    contrast_ratio: float = 0.2
    noise_floor: float = 0.01
    active_ratio: float = 0.20
    peak_percentile: float = 95
    visual_drift_ms: int = 300
    asr_tolerance_ms: int = 120
    asr_match_ratio: float = 0.8


@dataclass(frozen=True)
class SlidingKaraokeThresholds:
    """Geometry-gated thresholds for disappearing/sliding karaoke text stitching."""

    min_occ_confidence: float = 0.85
    same_baseline_cy_tol: float = 0.015
    min_height_ratio: float = 0.65
    min_retreat_steps: int = 2
    retreat_dx1_per_sec_h: float = 0.35
    retreat_dx1_floor_h: float = 0.15
    retreat_max_dx2_shrink_h: float = 0.35
    monotonic_left_reset_h: float = 0.25
    span_gain_margin_h: float = 0.35
    right_expand_tol_h: float = 0.25
    min_anchor_chars: int = 4
    latin_max_prev_trailing_noise: int = 5
    latin_max_next_leading_noise: int = 3
    cjk_max_prev_trailing_noise: int = 2
    cjk_max_next_leading_noise: int = 1
    medoid_min_overlap_ratio: float = 0.75
    step_gap_interval_mult: float = 2.0
    min_step_gap_ms: int = 1200


@dataclass(frozen=True)
class TrackScoringWeights:
    """Calibrated log-odds weights for Tier-2 probabilistic track classification."""

    bias: float = -2.60
    in_lyric_layer: float = 3.20
    has_natural_text: float = 2.00
    temporal_lyric_fit: float = 0.90
    multi_occurrence: float = 0.40
    distinct_changes_signal: float = 3.00
    fluctuation_in_reading_zone: float = 0.80
    in_reading_zone: float = 1.60
    is_corner: float = -0.60
    only_intro_outro: float = -5.20
    outside_confirmed_lyric_band: float = -2.60
    single_frame_phrase: float = 1.40
    single_frame_noise: float = -2.20
    vocal_evidence: float = 0.60
    ocr_confidence_centered: float = 0.25
    tau_accept: float = 0.72
    tau_reject: float = 0.28


@dataclass(frozen=True)
class VLMHybridConfig:
    """Configuration for the event-triggered Stage 2A/2B VLM hybrid pipeline."""

    model: str = "gemini-3.5-flash-lite"
    api_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    timeout_s: float = 45.0
    max_retries: int = 3
    retry_backoff_base_s: float = 1.0

    # Stage 2A: Video-level contact-sheet profiling
    contact_sheet_target_frames: int = 16
    contact_sheet_min_frames: int = 12
    contact_sheet_cols: int = 4
    contact_sheet_rows: int = 4
    contact_sheet_width: int = 1600
    contact_sheet_height: int = 900
    contact_sheet_header_px: int = 24
    contact_sheet_jpeg_quality: int = 85
    contact_sheet_min_confidence: float = 0.65

    # Stage 2B: Event-triggered native-res vertical strip batching
    strip_batch_size: int = 6
    strip_min_height_px: int = 48
    strip_max_width_px: int = 1280
    strip_pad_x_ratio: float = 0.08
    strip_pad_x_min_px: int = 12
    strip_pad_y_top_ratio: float = 0.25
    strip_pad_y_top_min_px: int = 10
    strip_pad_y_bottom_ratio: float = 0.20
    strip_pad_y_bottom_min_px: int = 8
    strip_label_width_px: int = 64
    strip_separator_px: int = 6
    strip_jpeg_quality: int = 90
    candidate_conf_threshold: float = 0.85
    candidate_max_tracks_per_video: int = 48
    candidate_min_fluctuation_distinct: int = 5
    candidate_max_fluctuation_sim: float = 0.80

    # OCRAssistor anti-hallucination guard
    guard_high_conf_threshold: float = 0.85
    guard_low_conf_threshold: float = 0.75
    guard_max_expansion_ratio: float = 2.0
    guard_min_shrink_ratio_high_conf: float = 0.35
    guard_min_similarity_high_conf: float = 0.35
    guard_min_folded_similarity_high_conf: float = 0.45
    guard_min_similarity_mid_conf: float = 0.25
    guard_min_vlm_confidence: float = 0.55
    guard_cjk_chars_per_aspect: float = 2.4
    guard_latin_chars_per_aspect: float = 4.5
    guard_capacity_slack: float = 1.45


DEFAULT_TIMING_THRESHOLDS = TimingThresholds()
DEFAULT_SLIDING_KARAOKE_THRESHOLDS = SlidingKaraokeThresholds()
DEFAULT_LAYER_DISCOVERY_THRESHOLDS = LayerDiscoveryThresholds()
DEFAULT_GROUPING_THRESHOLDS = GroupingThresholds()
DEFAULT_CLASSIFICATION_THRESHOLDS = ClassificationThresholds()
DEFAULT_TRACK_SCORING_WEIGHTS = TrackScoringWeights()
DEFAULT_OCR_PREPROCESS_THRESHOLDS = OcrPreprocessThresholds()
DEFAULT_VOCAL_ISOLATION_THRESHOLDS = VocalIsolationThresholds()
DEFAULT_ASR_ALIGNMENT_THRESHOLDS = ASRAlignmentThresholds()
DEFAULT_VLM_HYBRID_CONFIG = VLMHybridConfig()

__all__ = [
    "TimingThresholds",
    "DEFAULT_TIMING_THRESHOLDS",
    "SlidingKaraokeThresholds",
    "DEFAULT_SLIDING_KARAOKE_THRESHOLDS",
    "ASRAlignmentThresholds",
    "ClassificationThresholds",
    "TrackScoringWeights",
    "VLMHybridConfig",
    "DEFAULT_ASR_ALIGNMENT_THRESHOLDS",
    "DEFAULT_CLASSIFICATION_THRESHOLDS",
    "DEFAULT_TRACK_SCORING_WEIGHTS",
    "DEFAULT_VLM_HYBRID_CONFIG",
    "DEFAULT_GROUPING_THRESHOLDS",
    "DEFAULT_LAYER_DISCOVERY_THRESHOLDS",
    "DEFAULT_OCR_PREPROCESS_THRESHOLDS",
    "DEFAULT_VOCAL_ISOLATION_THRESHOLDS",
    "GroupingThresholds",
    "LayerDiscoveryThresholds",
    "OcrPreprocessThresholds",
    "VocalIsolationThresholds",
]
