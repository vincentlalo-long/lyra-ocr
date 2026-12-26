"""Audio processing module: extraction, VAD, and forced alignment."""

from __future__ import annotations

from lyra_ocr.audio.asr import (
    ASRSegment,
    ASRTranscript,
    ASRWord,
    align_cues_words_with_asr,
    align_multiline_cues_with_asr,
    asr_to_reference_bundle,
    asr_vocal_gate_score,
    infer_vocal_language_from_cues,
    load_asr_transcript,
    save_asr_transcript,
    transcribe_audio_words,
)
from lyra_ocr.audio.extract import (
    extract_audio_16k,
    extract_isolated_vocals_16k,
    isolate_vocals_midside_hpss,
    separate_vocals_demucs,
)
from lyra_ocr.audio.ctc_align import (
    CTCAcousticBackend,
    CTCScoreResult,
    CTCTokenSpan,
    MMSFACtcBackend,
    WhisperPosteriorCTCBackend,
    build_acoustic_posterior_matrix,
    compute_ctc_llr_scores,
    ctc_forward_log_prob,
    ctc_viterbi_align,
    select_best_ctc_backend,
)
from lyra_ocr.audio.forced_align import align_cues_with_audio
from lyra_ocr.audio.vad import compute_vocal_activity_profile, vocal_active_ratio

__all__ = [
    "ASRWord",
    "ASRSegment",
    "ASRTranscript",
    "save_asr_transcript",
    "load_asr_transcript",
    "transcribe_audio_words",
    "infer_vocal_language_from_cues",
    "asr_to_reference_bundle",
    "align_cues_words_with_asr",
    "align_multiline_cues_with_asr",
    "asr_vocal_gate_score",
    "extract_audio_16k",
    "extract_isolated_vocals_16k",
    "isolate_vocals_midside_hpss",
    "separate_vocals_demucs",
    "compute_vocal_activity_profile",
    "vocal_active_ratio",
    "align_cues_with_audio",
    "CTCAcousticBackend",
    "CTCScoreResult",
    "CTCTokenSpan",
    "MMSFACtcBackend",
    "WhisperPosteriorCTCBackend",
    "build_acoustic_posterior_matrix",
    "compute_ctc_llr_scores",
    "ctc_forward_log_prob",
    "ctc_viterbi_align",
    "select_best_ctc_backend",
]
