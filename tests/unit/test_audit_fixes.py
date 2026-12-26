"""Regression tests for concrete bugs and rule-conflict fixes found during expert audit."""

from __future__ import annotations

import numpy as np
import pytest

from lyra_ocr.audio.asr import (
    ASRSegment,
    ASRTranscript,
    ASRWord,
    _clean_match_str,
    align_cues_words_with_asr,
)
from lyra_ocr.audio.vad import vocal_active_ratio
from lyra_ocr.classify import BLOCKED_RESCUE_QA_FLAGS, classify_track
from lyra_ocr.config import DEFAULT_GROUPING_THRESHOLDS
from lyra_ocr.layers import discover_layers, refresh_dict_tracks_layers
from lyra_ocr.lyric.correct import build_corpus_vocab, correct_text
from lyra_ocr.lyric.event_graph import (
    _detect_static_overlay_ids,
    _effective_track_lang,
    verify_multilingual_lyric_events,
)
from lyra_ocr.lyric.grouping import _merge_cue_into_target, dedupe_and_group
from lyra_ocr.lyric.layer_consolidation import (
    consolidate_language_layers,
    merge_duplicate_layers,
)
from lyra_ocr.lyric.models import CorrectionConfig, LyricCue
from lyra_ocr.lyric.ref_align import (
    _project_ref_onto_cues,
    fill_reference_gaps,
    reconcile_reference_overlaps,
)
from lyra_ocr.lyric.ref_models import ReferenceBundle, ReferenceLine
from lyra_ocr.lyric.select import _segment_confidence, select_cues
from lyra_ocr.lyric.text_repair import repair_romaji_confusables, repair_text
from lyra_ocr.track import (
    DetectionOccurrence,
    TextSegment,
    TextTrack,
    compute_track_features,
    merge_fragmented_tracks,
)
from lyra_ocr.trackers.greedy import GreedyTracker


def test_asr_word_alignment_preserves_touching_words_with_unmatched_gap():
    """Touching Whisper words around an unmatched token must not wipe valid alignment."""
    transcript = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(
                text="hello world today",
                start_ms=1000,
                end_ms=3000,
                language="en",
                words=[
                    ASRWord("hello", 1000, 1500),
                    ASRWord("world", 1500, 2200),
                    ASRWord("today", 2200, 3000),
                ],
            )
        ],
    )
    # "brave" sits between touching matched words "hello" (1000..1500) and "world" (1500..2200)
    cue = LyricCue(start_ms=1000, end_ms=3000, text="hello brave world today", lang="en")
    n = align_cues_words_with_asr([cue], transcript)
    assert n == 1
    assert "asr_word_aligned" in cue.qa_flags
    assert [w["word"] for w in cue.words] == ["hello", "brave", "world", "today"]
    for i, w in enumerate(cue.words):
        assert 1000 <= w["start_ms"] < w["end_ms"] <= 3000
        if i > 0:
            assert cue.words[i - 1]["end_ms"] <= w["start_ms"]


def test_asr_clean_match_str_preserves_accented_latin():
    assert _clean_match_str("Em đã đi rồi!") == "em đã đi rồi"
    assert _clean_match_str("¿Dónde estás corazón?") == "dónde estás corazón"


def test_vad_vocal_active_ratio_short_and_zero_dur_cues():
    prof = np.ones(100, dtype=np.float32)  # 5 seconds at hop=50ms
    assert vocal_active_ratio(prof, 1010, 1040) == pytest.approx(1.0)
    assert vocal_active_ratio(prof, 1000, 1000) == pytest.approx(1.0)
    assert vocal_active_ratio(prof, 99999, 100000) == pytest.approx(0.0)


def test_ref_overlap_and_gap_fill_handle_video_clock_offset():
    # Video has a +5000ms intro compared to LRCLIB timestamps
    ref_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="Anchor line one here", start_ms=5000, end_ms=8000),
            ReferenceLine(text="Missing middle chorus line", start_ms=10000, end_ms=13000),
            ReferenceLine(text="Anchor line two here", start_ms=15000, end_ms=18000),
            ReferenceLine(text="First overlap lyric line", start_ms=20000, end_ms=22500),
            ReferenceLine(text="Second overlap lyric line", start_ms=22500, end_ms=25000),
        ],
        source="lrclib_synced",
    )
    cues = [
        LyricCue(start_ms=10000, end_ms=13000, text="Anchor line one here"),
        LyricCue(start_ms=20000, end_ms=23000, text="Anchor line two here"),
        LyricCue(start_ms=25000, end_ms=30000, text="First overlap lyric line"),
        LyricCue(start_ms=25000, end_ms=30000, text="Second overlap lyric line"),
    ]
    pairs = [(0, 0), (1, 2), (2, 3), (3, 4)]

    reconciled, warnings = reconcile_reference_overlaps(cues, ref_bundle, matched_pairs=pairs)
    assert warnings == []
    assert reconciled[2].start_ms == 25000
    assert reconciled[2].end_ms == 27500
    assert reconciled[3].start_ms == 27500
    assert reconciled[3].end_ms == 30000

    filled, gap_res = fill_reference_gaps(
        reconciled, ref_bundle, source="lrclib_synced", matched_pairs=pairs
    )
    assert gap_res.n_filled == 1
    inserted = gap_res.filled_cues[0]
    assert inserted.text == "Missing middle chorus line"
    # Shifted by +5000ms to video clock
    assert inserted.start_ms == 15000
    assert inserted.end_ms == 18000


def test_project_ref_onto_cues_is_case_insensitive_and_monotonic():
    parts = _project_ref_onto_cues(
        ["HOLD ON", "TO", "THE NIGHT"],
        "Hold on to the night",
    )
    assert len(parts) == 3
    assert all(parts)
    assert " ".join(parts).lower() == "hold on to the night"


def test_tracker_finalize_votes_segment_consensus_not_frame0():
    tracker = GreedyTracker(frame_width=1280, frame_height=720)
    frames = [
        (0, 1000, "ation: Alice", 0.55),
        (1, 2000, "Translation: Alice", 0.96),
        (2, 3000, "Translation: Alice", 0.97),
    ]
    for fid, ts, txt, conf in frames:
        tracker.update({
            "frame_id": fid,
            "timestamp_ms": ts,
            "boxes": [{
                "bbox": [100, 600, 500, 640],
                "polygon": [[100, 600], [500, 600], [500, 640], [100, 640]],
                "text_raw": txt,
                "text_norm": txt,
                "confidence": conf,
            }],
        })
    tracks = tracker.finalize(video_duration_ms=60000)
    assert len(tracks) == 1
    assert tracks[0].segments[0].text == "Translation: Alice"
    assert tracks[0].features["dominant_text"] == "Translation: Alice"


def test_merge_fragmented_tracks_updates_dominant_text_for_3_fragment_chain():
    def _mk(tid: int, occs: list[tuple[int, int, str, float]]) -> TextTrack:
        det_list = [
            DetectionOccurrence(
                frame_id=f, timestamp_ms=ts, polygon=[], bbox=[300, 600, 900, 650],
                text_raw=txt, text_norm=txt, confidence=conf, model_id="m", script="latin",
            )
            for f, ts, txt, conf in occs
        ]
        tr = TextTrack(
            track_id=tid,
            start_ms=occs[0][1],
            end_ms=occs[-1][1],
            bbox=[300, 600, 900, 650],
            occurrences=det_list,
            segments=[
                TextSegment(
                    segment_id=0,
                    start_ms=occs[0][1],
                    end_ms=occs[-1][1],
                    text=occs[0][2],
                    confidence=sum(c for _, _, _, c in occs) / len(occs),
                    num_occurrences=len(occs),
                )
            ],
        )
        compute_track_features(tr, video_duration_ms=60000, frame_width=1280, frame_height=720)
        return tr

    t1 = _mk(1, [(0, 1000, "Hello worl", 0.50)])
    t2 = _mk(2, [(1, 2000, "Hello world tonight!", 0.99), (2, 3000, "Hello world tonight!", 0.99)])
    t3 = _mk(3, [(3, 4000, "Hello world tonight!", 0.98)])
    merged = merge_fragmented_tracks([t1, t2, t3], video_duration_ms=60000, sample_interval_ms=1000)
    assert len(merged) == 1
    assert merged[0].features["dominant_text"] == "Hello world tonight!"


def test_discover_layers_handles_1fps_single_frame_lyrics_and_non_credit_music_lyrics():
    tracks = []
    lines = [
        "Stand by me under the stars",
        "Play the music all night long",
        "Walking by the river side",
        "Music fills the quiet sky",
        "Holding onto dreams tonight",
    ]
    for i, txt in enumerate(lines):
        occ = DetectionOccurrence(
            frame_id=i, timestamp_ms=(i + 1) * 3000, polygon=[],
            bbox=[320, 600, 960, 645], text_raw=txt, text_norm=txt, confidence=0.95,
            model_id="m", script="latin",
        )
        tr = TextTrack(
            track_id=i + 1, start_ms=occ.timestamp_ms, end_ms=occ.timestamp_ms,
            bbox=occ.bbox, occurrences=[occ],
            segments=[TextSegment(0, occ.timestamp_ms, occ.timestamp_ms, txt, 0.95, 1)],
        )
        compute_track_features(tr, video_duration_ms=60000, frame_width=1280, frame_height=720)
        tracks.append(tr)

    layers = discover_layers(tracks, sample_interval_ms=1000)
    assert len(layers) == 1
    assert layers[0].kind == "lyric"


def test_refresh_dict_tracks_layers_propagates_allow_symspell():
    tracks = [
        {
            "track_id": i + 1,
            "start_ms": (i + 1) * 3000,
            "end_ms": (i + 1) * 3000 + 2000,
            "bbox": [320, 600, 960, 645],
            "features": {"dominant_text": txt, "mean_centroid": [0.5, 0.86]},
        }
        for i, txt in enumerate([
            "Walking down the empty street",
            "Looking at the morning light",
            "Waiting for the rain to stop",
            "Singing in the quiet night",
            "Running to the other side",
        ])
    ]
    refresh_dict_tracks_layers(tracks, 1280, 720, 60000, sample_interval_ms=1000)
    assert all("allow_symspell" in t["features"] for t in tracks)


def test_classify_zero_duration_rule1_qa_flag_rule4_sparse_and_rule6b_corner():
    # 1. video_duration_ms=0 with compute_track_features must NOT fire intro rules
    occ = DetectionOccurrence(0, 120000, [], [320, 600, 960, 645], "By morning light we run", "By morning light we run", 0.95, "m", "latin")
    tr_mid = TextTrack(1, 120000, 123000, occ.bbox, [occ, occ], [TextSegment(0, 120000, 123000, occ.text_norm, 0.95, 2)])
    compute_track_features(tr_mid, video_duration_ms=0, frame_width=1280, frame_height=720)
    res_mid = classify_track(tr_mid, video_duration_ms=0)
    assert "intro_credit_pattern" not in res_mid.qa_flags

    # 2. Rule 1 emits supplementary_keyword flag (which blocks downstream rescue)
    assert "supplementary_keyword" in BLOCKED_RESCUE_QA_FLAGS
    occ_sub = DetectionOccurrence(0, 1000, [], [320, 600, 960, 645], "Please subscribe now", "Please subscribe now", 0.95, "m", "latin")
    tr_sub = TextTrack(2, 1000, 4000, occ_sub.bbox, [occ_sub], [TextSegment(0, 1000, 4000, occ_sub.text_norm, 0.95, 1)])
    compute_track_features(tr_sub, video_duration_ms=120000, frame_width=1280, frame_height=720)
    res_sub = classify_track(tr_sub, video_duration_ms=120000)
    assert res_sub.decision == "reject"
    assert "supplementary_keyword" in res_sub.qa_flags

    # 3. Rule 4 mid-song sparse singleton title chorus goes to review, not hard reject
    occ_ch = DetectionOccurrence(0, 120000, [], [320, 600, 960, 645], "final phase", "final phase", 0.95, "m", "latin")
    tr_ch = TextTrack(3, 120000, 123000, occ_ch.bbox, [occ_ch, occ_ch], [TextSegment(0, 120000, 123000, "final phase", 0.95, 2)])
    compute_track_features(tr_ch, video_duration_ms=240000, frame_width=1280, frame_height=720)
    tr_ch.features["layer_id"] = 99
    tr_ch.features["layer_kind"] = "sparse"
    res_ch = classify_track(tr_ch, metadata={"title": "final phase"}, video_duration_ms=240000, all_tracks=[tr_ch])
    assert res_ch.label == "lyric"
    assert res_ch.decision == "review"
    assert "potential_chorus" in res_ch.qa_flags

    # 4. Rule 6b single-frame corner noise gets reject (single_frame_isolated), not review
    occ_c = DetectionOccurrence(0, 50000, [], [10, 10, 40, 40], "X", "X", 0.60, "m", "latin")
    tr_c = TextTrack(4, 50000, 50000, occ_c.bbox, [occ_c], [TextSegment(0, 50000, 50000, "X", 0.60, 1)])
    compute_track_features(tr_c, video_duration_ms=240000, frame_width=1280, frame_height=720)
    res_c = classify_track(tr_c, video_duration_ms=240000)
    assert res_c.decision == "reject"
    assert "single_frame_isolated" in res_c.qa_flags


def test_event_graph_boundary_window_stray_kana_and_lyric_layer_protection():
    # Stray single Kana char must not flip English line to "ja"
    eff_lang, mismatch = _effective_track_lang("I miss you so much ノ", "en", "en")
    assert eff_lang == "en"
    assert mismatch is False

    # Mid-song lyric with ambiguous boundary phrase ("out now") verifies lockstep
    tracks = [
        {
            "track_id": 1, "start_ms": 90000, "end_ms": 93000,
            "bbox": [300, 520, 980, 560], "label": "lyric", "decision": "accept",
            "features": {"dominant_text": "今すぐ走り出そう", "lang": "ja", "layer_id": 1, "layer_kind": "lyric", "mean_centroid": [0.5, 0.75]},
        },
        {
            "track_id": 2, "start_ms": 90000, "end_ms": 93000,
            "bbox": [300, 580, 980, 620], "label": "lyric", "decision": "accept",
            "features": {"dominant_text": "Get out now and run away", "lang": "en", "layer_id": 2, "layer_kind": "lyric", "mean_centroid": [0.5, 0.83]},
        },
    ]
    verif = verify_multilingual_lyric_events(tracks, duration_ms=240000)
    assert {"1", "2"} <= verif.verified_track_ids

    # Confirmed lyric layer companion band is not stripped by _detect_static_overlay_ids
    nodes = [
        {"tid": str(i), "text": "Chorus line", "cy": 0.80, "cx": 0.50, "features": {"layer_id": 5, "layer_kind": "lyric"}}
        for i in range(3)
    ]
    assert _detect_static_overlay_ids(nodes) == set()


def test_select_confidence_seg_dur_and_human_segment_preservation():
    # _segment_confidence ignores classifier track["confidence"] in favor of features["avg_confidence"]
    conf = _segment_confidence({}, {"confidence": 0.95, "features": {"avg_confidence": 0.28}})
    assert conf == pytest.approx(0.28)

    # Human-labeled 1-occurrence segment is NOT consolidated away
    tracks = [{
        "track_id": 10,
        "start_ms": 1000,
        "end_ms": 5000,
        "label": "lyric",
        "decision": "accept",
        "bbox": [300, 600, 980, 640],
        "features": {"dominant_text": "Main lyric line", "avg_confidence": 0.95, "layer_id": 1, "layer_kind": "lyric", "lang": "en"},
        "segments": [
            {"segment_id": 0, "start_ms": 1000, "end_ms": 1000, "text": "Human kept line", "confidence": 0.92, "num_occurrences": 1},
            {"segment_id": 1, "start_ms": 1500, "end_ms": 5000, "text": "Human kept line", "confidence": 0.95, "num_occurrences": 4},
        ],
    }]
    human_labels = {
        "10.0": {"human_label": "lyric", "human_decision": "accept", "corrected_text": "Custom human line"},
    }
    cues, _ = select_cues(tracks, human_labels=human_labels)
    assert any(c.text == "Custom human line" for c in cues)


def test_layer_consolidation_preserves_later_chorus_repeat():
    cues = [
        LyricCue(start_ms=10000, end_ms=13000, text="Chorus line one here", layer_id=0, lang="en", y_center=0.80),
        LyricCue(start_ms=20000, end_ms=23000, text="Verse line two here", layer_id=0, lang="en", y_center=0.80),
        LyricCue(start_ms=30000, end_ms=33000, text="Verse line three here", layer_id=0, lang="en", y_center=0.80),
        # Duplicate band repeats 10s (should drop) AND captures missed chorus at 120s (MUST keep!)
        LyricCue(start_ms=10000, end_ms=13000, text="Chorus line one here", layer_id=1, lang="en", y_center=0.81),
        LyricCue(start_ms=120000, end_ms=123000, text="Chorus line one here", layer_id=1, lang="en", y_center=0.81),
    ]
    out = merge_duplicate_layers(cues)
    chorus_starts = sorted(c.start_ms for c in out if c.text == "Chorus line one here")
    assert chorus_starts == [10000, 120000]


def test_grouping_merges_tail_into_most_recent_repetition_and_propagates_metadata():
    # Two distinct repetitions separated by ASR onset, followed by fade tail of the 2nd repetition
    transcript = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(
                text="la la la", start_ms=2500, end_ms=3400, language="en",
                words=[ASRWord("la", 2500, 2800), ASRWord("la", 2800, 3100), ASRWord("la", 3100, 3400)],
            )
        ],
    )
    c1 = LyricCue(start_ms=1000, end_ms=2000, text="La la la", layer_id=1, lang="en", y_center=0.8, confidence=0.95)
    c2 = LyricCue(start_ms=2500, end_ms=3500, text="La la la", layer_id=1, lang="en", y_center=0.8, confidence=0.95)
    c3 = LyricCue(start_ms=3600, end_ms=4500, text="La la la", layer_id=1, lang="en", y_center=0.8, confidence=0.90)
    grouped = dedupe_and_group([c1, c2, c3], asr_transcript=transcript)
    assert [(c.start_ms, c.end_ms) for c in grouped] == [(1000, 2000), (2500, 4500)]

    # _merge_cue_into_target propagates upgraded ocr_confidence and unions qa_flags
    low = LyricCue(start_ms=1000, end_ms=1500, text="Hel", confidence=0.55, ocr_confidence=0.55, qa_flags=["a"])
    high = LyricCue(start_ms=1500, end_ms=3000, text="Hello world", confidence=0.95, ocr_confidence=0.96, text_source="ocr", qa_flags=["b"])
    _merge_cue_into_target(low, high, DEFAULT_GROUPING_THRESHOLDS)
    assert low.ocr_confidence == pytest.approx(0.96)
    assert set(low.qa_flags) == {"a", "b"}


def test_correct_and_text_repair_contractions_vocab_ordinals_and_prev_word():
    # Contraction must NOT become "I done't know"
    tr = {
        "track_id": 1,
        "features": {"dominant_text": "I don't know", "lang": "en", "allow_symspell": False},
        "occurrences": [{"text_norm": "I don't know", "confidence": 0.95}],
    }
    res, _, _ = correct_text(tr, [tr], CorrectionConfig(enable_nlp=False), vocab={"don": 1, "done": 10})
    assert res == "I don't know"

    # build_corpus_vocab counts normalized token once per track despite punctuation jitter
    vocab = build_corpus_vocab([{
        "track_id": 1,
        "features": {"dominant_text": "morninq light"},
        "segments": [{"text": "morninq light."}],
        "occurrences": [
            {"text_norm": "morninq light!"},
            {"text_norm": "morninq  light"},
        ],
    }])
    assert vocab["morninq"] == 1
    assert vocab["light"] == 1

    # repair_romaji_confusables preserves ordinals/decades/units while still repairing OCR 0/1
    assert repair_romaji_confusables("1st 20s 1990s 100m") == "1st 20s 1990s 100m"
    assert repair_romaji_confusables("k0k0r0") == "kokoro"

    # repair_text splits merged tokens cleanly without corrupting subsequent tokens
    assert repair_text("inthe night") == "in the night"


def test_agglomerative_layers_permutation_invariant_and_script_separated():
    import random

    def _mk(tid: int, s: int, e: int, txt: str, cy_px: int) -> TextTrack:
        bbox = [300, cy_px - 18, 980, cy_px + 18]
        occ = DetectionOccurrence(0, s, [], bbox, txt, txt, 0.95, "m", "auto")
        tr = TextTrack(tid, s, e, bbox, [occ, occ], [TextSegment(0, s, e, txt, 0.95, 2)])
        compute_track_features(tr, video_duration_ms=60000, frame_width=1280, frame_height=720)
        return tr

    # Closely stacked simultaneous JA (y=560 -> cy=0.778) and EN (y=588 -> cy=0.817, dy=0.039 < 0.05)
    base_specs = [
        (1, 2000, 4500, "夜空の星を見上げて", 560),
        (2, 2000, 4500, "Looking up at the starry sky", 588),
        (3, 6000, 8500, "風が静かに吹いている", 560),
        (4, 6000, 8500, "The wind is blowing softly", 588),
        (5, 10000, 12500, "光の先へ歩いていく", 560),
        (6, 10000, 12500, "Walking toward the light", 588),
        (7, 14000, 16500, "明日を信じて歌おう", 560),
        (8, 14000, 16500, "Let us sing for tomorrow", 588),
        # Solitary English hook on exact same baseline as JA when JA is absent -> merges with JA
        (9, 18000, 20500, "sister's noise", 560),
    ]
    rng = random.Random(42)
    signatures = []
    for _ in range(5):
        shuffled = list(base_specs)
        rng.shuffle(shuffled)
        tracks = [_mk(*sp) for sp in shuffled]
        layers = discover_layers(tracks, frame_w=1280, frame_h=720, sample_interval_ms=1000)
        sig = sorted((l.lang, sorted(l.track_ids)) for l in layers)
        signatures.append(sig)

    # All 5 permutations produce the exact same partition
    assert all(s == signatures[0] for s in signatures[1:])
    assert signatures[0] == [("en", [2, 4, 6, 8]), ("ja", [1, 3, 5, 7, 9])]


def test_calibrated_classifier_logistic_fit_and_numeric_hud_guard():
    from lyra_ocr.classify import fit_track_scoring_weights, score_track_lyric_likelihood

    # Numeric-only changing HUD counter must NOT be auto-accepted as lyric
    occs = [
        DetectionOccurrence(i, 10000 + i * 1000, [], [320, 600, 500, 640], f"00{i}", f"00{i}", 0.95, "m", "latin")
        for i in range(4)
    ]
    segs = [TextSegment(i, 10000 + i * 1000, 10000 + i * 1000, f"00{i}", 0.95, 1) for i in range(4)]
    tr_hud = TextTrack(99, 10000, 13000, [320, 600, 500, 640], occs, segs, n_text_changes=3)
    compute_track_features(tr_hud, video_duration_ms=120000, frame_width=1280, frame_height=720)
    res_hud = classify_track(tr_hud, video_duration_ms=120000)
    assert res_hud.decision != "accept"
    assert 0.0 <= tr_hud.features["lyric_prob"] <= 1.0

    # Data-driven logistic regression fit cleanly separates positive vs negative samples
    pos = {"in_lyric_layer": 1.0, "has_natural_text": 1.0, "temporal_lyric_fit": 1.0, "in_reading_zone": 1.0}
    neg = {"single_frame_noise": 1.0, "is_corner": 1.0, "only_intro_outro": 1.0}
    fitted = fit_track_scoring_weights([(pos, 1)] * 10 + [(neg, 0)] * 10)
    p_pos, _, _ = score_track_lyric_likelihood(pos, fitted)
    p_neg, _, _ = score_track_lyric_likelihood(neg, fitted)
    assert p_pos > 0.90
    assert p_neg < 0.10


def test_ref_plain_asr_gap_dp_handles_repeated_chorus():
    from lyra_ocr.lyric.ref_plain import _select_asr_gap_timings

    # Without DP, greedy matches ref[0] ("shine bright tonight") to seg[2] (16s, exact)
    # and fails to find a subsequent segment for ref[1] ("hold on forever").
    transcript = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(text="shine bright tonite", start_ms=10000, end_ms=12500, language="en"),
            ASRSegment(text="hold on forever", start_ms=13000, end_ms=15500, language="en"),
            ASRSegment(text="shine bright tonight", start_ms=16000, end_ms=18500, language="en"),
        ],
    )
    missing = [
        ReferenceLine(text="shine bright tonight"),
        ReferenceLine(text="hold on forever"),
    ]
    spans = _select_asr_gap_timings(missing, transcript, "en", "en", 9000, 19000)
    assert spans == [(10000, 12500), (13000, 15500)]


def test_sync_allow_word_realign_and_export_count_parity(tmp_path):
    from lyra_ocr.lyric.export import write_lrc_layers
    from lyra_ocr.lyric.layer_consolidation import synchronize_parallel_layer_timestamps
    from lyra_ocr.lyric.models import LrcMetadata

    # allow_word_realign=True syncs clique even if words extend past target span, clearing stale words
    c_ja = LyricCue(
        start_ms=1000, end_ms=3000, text="空を見上げて", layer_id=1, lang="ja",
        timing_source="asr_vocal",
    )
    c_en = LyricCue(
        start_ms=1050, end_ms=3050, text="Look at the sky", layer_id=2, lang="en",
        words=[{"word": "Look", "start_ms": 1050, "end_ms": 3050}],
        qa_flags=["asr_word_aligned"],
    )
    synced = synchronize_parallel_layer_timestamps([c_ja, c_en], preferred_lang="ja", allow_word_realign=True)
    assert synced[1].start_ms == 1000
    assert synced[1].end_ms == 3000
    assert synced[1].words == []
    assert "asr_word_aligned" not in synced[1].qa_flags

    # Export deduplicates identical (cs, text) so n_cues matches exact .lrc line count
    out_lrc = tmp_path / "song.lrc"
    dup_cues = [
        LyricCue(start_ms=1000, end_ms=3000, text="Same line", layer_id=1, lang="en"),
        LyricCue(start_ms=1002, end_ms=3000, text="Same line", layer_id=1, lang="en"),
        LyricCue(start_ms=4000, end_ms=6000, text="Next line", layer_id=1, lang="en"),
    ]
    exp = write_lrc_layers(out_lrc, dup_cues, LrcMetadata(), consolidate=False)
    lrc_lyric_lines = [ln for ln in out_lrc.read_text(encoding="utf-8").splitlines() if ln.startswith("[0")]
    assert exp["layers"][0]["n_cues"] == len(lrc_lyric_lines) == 2
    assert len(exp["cues"]) == 2


def test_bytetrack_respects_explicit_iou_threshold():
    from lyra_ocr.trackers.bytetrack import ByteTextTracker

    assert ByteTextTracker().match_threshold_high == pytest.approx(0.20)
    assert ByteTextTracker(iou_threshold=0.42).match_threshold_high == pytest.approx(0.42)
