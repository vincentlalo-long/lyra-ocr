"""Unit tests for Branch A (exp/ml-structured):
1. Scale-invariant em-normalized + CIELAB + temporal-exclusivity HDBSCAN layer discovery.
2. Global Min-Cost Multicut ILP (HiGHS) cue grouping + permutation invariance.
3. Exact CTC Forward + Viterbi LLR_sung & S_vocal acoustic scoring.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace

import cv2
import numpy as np
import pytest

from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord
from lyra_ocr.audio.ctc_align import (
    DEFAULT_CHAR_TO_ID,
    DEFAULT_CTC_VOCAB,
    MMSFACtcBackend,
    WhisperPosteriorCTCBackend,
    build_acoustic_posterior_matrix,
    compute_ctc_llr_scores,
    ctc_forward_log_prob,
    ctc_viterbi_align,
    tokenize_text_for_ctc,
)
from lyra_ocr.lyric.models import LyricCue
from lyra_ocr.lyric.multicut_grouping import (
    compute_pairwise_edge_probs,
    multicut_dedupe_and_group,
    multicut_dedupe_and_group_with_stats,
    solve_multicut_ilp,
)
from lyra_ocr.ml_layers import (
    ColorDescriptor,
    discover_layers_ml,
    extract_crop_lab_descriptor,
    lab_color_distance,
)
from lyra_ocr.track import DetectionOccurrence, TextSegment, TextTrack


def _make_track(
    tid: int,
    text: str,
    start_ms: int,
    end_ms: int,
    bbox: list[int],
    frame_w: int,
    frame_h: int,
    *,
    frame_id: int = 0,
    conf: float = 0.95,
) -> TextTrack:
    cx = ((bbox[0] + bbox[2]) / 2.0) / frame_w
    cy = ((bbox[1] + bbox[3]) / 2.0) / frame_h
    occ = DetectionOccurrence(
        frame_id=frame_id,
        timestamp_ms=start_ms,
        polygon=[[bbox[0], bbox[1]], [bbox[2], bbox[1]], [bbox[2], bbox[3]], [bbox[0], bbox[3]]],
        bbox=list(bbox),
        text_raw=text,
        text_norm=text,
        confidence=conf,
        model_id="test",
        script="latin",
    )
    seg = TextSegment(
        segment_id=0,
        start_ms=start_ms,
        end_ms=end_ms,
        text=text,
        confidence=conf,
        num_occurrences=1,
    )
    return TextTrack(
        track_id=tid,
        start_ms=start_ms,
        end_ms=end_ms,
        bbox=list(bbox),
        occurrences=[occ],
        segments=[seg],
        features={"dominant_text": text, "mean_centroid": [cx, cy]},
    )


def _render_text_frame(
    h: int,
    w: int,
    bbox: list[int],
    fg_bgr: tuple[int, int, int],
    bg_bgr: tuple[int, int, int] = (30, 30, 30),
    outline_bgr: tuple[int, int, int] | None = (0, 0, 0),
) -> np.ndarray:
    img = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
    x1, y1, x2, y2 = bbox
    org = (x1 + 8, y2 - 10)
    if outline_bgr is not None:
        cv2.putText(img, "LYRIC", org, cv2.FONT_HERSHEY_SIMPLEX, 1.1, outline_bgr, 6, cv2.LINE_AA)
    cv2.putText(img, "LYRIC", org, cv2.FONT_HERSHEY_SIMPLEX, 1.1, fg_bgr, 3, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# 1. Scale-Invariant em-Normalized + CIELAB + Temporal-Exclusivity HDBSCAN
# ---------------------------------------------------------------------------

def test_em_normalized_clustering_invariance_9_16_vs_16_9() -> None:
    """Identical typographic layout in 16:9 horizontal vs 9:16 vertical produces identical layers."""
    lines_a = [
        "Walking down the quiet street",
        "Shadows dancing at my feet",
        "Waiting for the morning light",
        "Chasing echoes in the night",
        "Holding onto yesterday",
    ]
    lines_b = [
        "Caminando por la calle",
        "Sombras bailan sin parar",
        "Esperando el nuevo dia",
        "Persiguiendo ecos de ayer",
        "Guardando cada recuerdo",
    ]

    def _run_layout(fw: int, fh: int, scale: float) -> tuple[list[str], dict[int, int]]:
        tracks: list[TextTrack] = []
        font_h = int(round(40 * scale))
        y_top = int(round(fh * 0.72))
        # Stacked row 1.45 em below top row (so in 9:16 at 1080x1920, dy_norm = 0.030 could collide in legacy!)
        y_bot = y_top + int(round(1.45 * font_h))
        x1 = int(round(fw * 0.12))
        x2 = x1 + int(round(460 * scale))
        for i in range(5):
            s = i * 4000
            e = s + 3200
            tracks.append(_make_track(i * 2 + 1, lines_a[i], s, e, [x1, y_top, x2, y_top + font_h], fw, fh))
            tracks.append(_make_track(i * 2 + 2, lines_b[i], s, e, [x1, y_bot, x2, y_bot + font_h], fw, fh))
        layers = discover_layers_ml(tracks, frame_w=fw, frame_h=fh, video_duration_ms=22000)
        kinds = sorted(l.kind for l in layers)
        assignment = {tr.track_id: tr.features["layer_id"] for tr in tracks}
        return kinds, assignment

    kinds_16_9, assign_16_9 = _run_layout(1920, 1080, 1.0)
    kinds_9_16, assign_9_16 = _run_layout(1080, 1920, 1.0)
    kinds_scaled, assign_scaled = _run_layout(1080, 1920, 1.5)

    assert kinds_16_9 == ["lyric", "lyric"]
    assert kinds_9_16 == ["lyric", "lyric"]
    assert kinds_scaled == ["lyric", "lyric"]
    # Exact same partition of odd (row A) vs even (row B) tracks across aspect ratios & scales
    assert assign_16_9 == assign_9_16 == assign_scaled
    assert len({assign_9_16[i] for i in (1, 3, 5, 7, 9)}) == 1
    assert len({assign_9_16[i] for i in (2, 4, 6, 8, 10)}) == 1
    assert assign_9_16[1] != assign_9_16[2]


def test_cielab_separates_color_coded_duet_at_identical_position() -> None:
    """Two color-coded singers alternating at identical (cx, cy) separate via foreground CIELAB."""
    fw, fh = 1280, 720
    bbox = [400, 580, 880, 630]
    pink_bgr = (180, 80, 255)   # vibrant magenta/pink
    cyan_bgr = (255, 240, 60)   # vibrant cyan

    frame_images: dict[int, np.ndarray] = {}
    tracks: list[TextTrack] = []
    singer_a_lines = [
        "First voice opens the verse",
        "Singing softly in the rain",
        "Calling out across the dark",
        "Holding steady through the storm",
    ]
    singer_b_lines = [
        "Second voice replies in blue",
        "Answering the distant call",
        "Echoing beneath the stars",
        "Fading softly into dawn",
    ]
    for i in range(4):
        fid_a = i * 2
        fid_b = i * 2 + 1
        frame_images[fid_a] = _render_text_frame(fh, fw, bbox, pink_bgr)
        frame_images[fid_b] = _render_text_frame(fh, fw, bbox, cyan_bgr)
        tracks.append(
            _make_track(i * 2 + 1, singer_a_lines[i], i * 6000, i * 6000 + 2500, bbox, fw, fh, frame_id=fid_a)
        )
        tracks.append(
            _make_track(i * 2 + 2, singer_b_lines[i], i * 6000 + 3000, i * 6000 + 5500, bbox, fw, fh, frame_id=fid_b)
        )

    # Sanity-check foreground LAB separation directly on the crops
    d_pink = extract_crop_lab_descriptor(frame_images[0][bbox[1]:bbox[3], bbox[0]:bbox[2]])
    d_cyan = extract_crop_lab_descriptor(frame_images[1][bbox[1]:bbox[3], bbox[0]:bbox[2]])
    assert d_pink is not None and d_cyan is not None
    assert lab_color_distance(d_pink, d_cyan) > 45.0

    # With frame images: color-coded singers split into 2 clean lyric layers!
    layers_color = discover_layers_ml(tracks, frame_w=fw, frame_h=fh, frame_images=frame_images)
    lyric_layers = [l for l in layers_color if l.kind == "lyric"]
    assert len(lyric_layers) == 2
    ids_a = {tr.features["layer_id"] for tr in tracks if tr.track_id in (1, 3, 5, 7)}
    ids_b = {tr.features["layer_id"] for tr in tracks if tr.track_id in (2, 4, 6, 8)}
    assert len(ids_a) == 1 and len(ids_b) == 1 and ids_a != ids_b

    # Without frames: graceful geometry-only fallback merges same-position alternating tracks
    tracks_no_img = [
        _make_track(tr.track_id, tr.features["dominant_text"], tr.start_ms, tr.end_ms, tr.bbox, fw, fh)
        for tr in tracks
    ]
    layers_geom = discover_layers_ml(tracks_no_img, frame_w=fw, frame_h=fh)
    assert len([l for l in layers_geom if l.kind == "lyric"]) == 1


def test_temporal_exclusivity_prevents_stacked_bilingual_collapse() -> None:
    """Simultaneous stacked same-script bilingual tracks (EN + ES) never collapse into one layer."""
    fw, fh = 1280, 720
    # Very tight vertical separation (0.75 em: 30px height, 22px apart!) that fixed tolerances collapse
    en_lines = ["Never gonna let you go", "Running faster every day", "Look up at the open sky", "Dancing in the summer rain"]
    es_lines = ["Nunca te dejare partir", "Corriendo mas rapido hoy", "Mira hacia el cielo azul", "Bailando bajo la lluvia"]
    tracks: list[TextTrack] = []
    for i in range(4):
        s, e = i * 4000, i * 4000 + 3400
        tracks.append(_make_track(i * 2 + 1, en_lines[i], s, e, [320, 560, 960, 590], fw, fh))
        tracks.append(_make_track(i * 2 + 2, es_lines[i], s, e, [320, 584, 960, 614], fw, fh))

    layers = discover_layers_ml(tracks, frame_w=fw, frame_h=fh, video_duration_ms=18000)
    en_lids = {tr.features["layer_id"] for tr in tracks if tr.track_id % 2 == 1}
    es_lids = {tr.features["layer_id"] for tr in tracks if tr.track_id % 2 == 0}
    assert len(en_lids) == 1
    assert len(es_lids) == 1
    assert en_lids != es_lids


def test_ml_layers_tiny_track_fallback_and_permutation_invariance() -> None:
    """Handles N < min_cluster_size deterministically and is invariant to input track order."""
    fw, fh = 1280, 720
    tracks = [
        _make_track(1, "Alpha line one", 1000, 3000, [300, 600, 900, 640], fw, fh),
        _make_track(2, "Beta line two", 4000, 6000, [300, 602, 900, 642], fw, fh),
    ]
    layers = discover_layers_ml(tracks, frame_w=fw, frame_h=fh)
    assert len(layers) == 1
    assert sorted(layers[0].track_ids) == [1, 2]

    # Permutation invariance on a larger multi-layer set
    multi = [
        _make_track(10 + i, f"Top line number {i}", i * 3000, i * 3000 + 2500, [200, 100, 800, 140], fw, fh)
        for i in range(5)
    ] + [
        _make_track(20 + i, f"Bottom line number {i}", i * 3000, i * 3000 + 2500, [200, 600, 800, 640], fw, fh)
        for i in range(5)
    ]
    discover_layers_ml(multi, frame_w=fw, frame_h=fh)
    ref_map = {t.track_id: (t.features["layer_id"], t.features["layer_kind"]) for t in multi}

    shuffled = [
        _make_track(t.track_id, t.features["dominant_text"], t.start_ms, t.end_ms, t.bbox, fw, fh)
        for t in multi
    ]
    rng = random.Random(42)
    rng.shuffle(shuffled)
    discover_layers_ml(shuffled, frame_w=fw, frame_h=fh)
    shuf_map = {t.track_id: (t.features["layer_id"], t.features["layer_kind"]) for t in shuffled}
    assert shuf_map == ref_map


# ---------------------------------------------------------------------------
# 2. Global Min-Cost Multicut ILP (HiGHS) Cue Grouping
# ---------------------------------------------------------------------------

def test_solve_multicut_ilp_triangle_conflict_resolution() -> None:
    """Exact HiGHS Multicut resolves violated triangles globally (not greedily)."""
    # Triangle (0, 1, 2): w01=+5, w12=+5, w02=-2 -> global optimum joins all three (cost=0)
    # vs cutting one edge (min cut cost = 5 - 2 = 3 > 0).
    clusters, n_solves, _ = solve_multicut_ilp({(0, 1): 5.0, (1, 2): 5.0, (0, 2): -2.0}, 3)
    assert clusters == [[0, 1, 2]]
    assert n_solves >= 1

    # Triangle (0, 1, 2): w01=+3, w12=+2, w02=-8 -> joining all three costs 0,
    # cutting (1,2) and (0,2) costs 2 + (-8) = -6 (global optimum: {0, 1} and {2})!
    clusters2, _, _ = solve_multicut_ilp({(0, 1): 3.0, (1, 2): 2.0, (0, 2): -8.0}, 3)
    assert clusters2 == [[0, 1], [2]]


def test_multicut_resolves_fade_wrap_dual_vocal_and_is_permutation_invariant() -> None:
    """Multicut merges fade duplicate, merges continuation wrap, preserves dual vocal, and is order-invariant."""
    cues = [
        # 1. Duplicate + wipe-in fade glitch on same line
        LyricCue(
            start_ms=1000, end_ms=1300, text="Singing in the", raw_text="Singing in the",
            source_track_ids=[1], source_segment_ids=[0], confidence=0.80,
            bbox=[300, 600, 620, 640], x_center=0.36, y_center=0.861, layer_id=1, lang="en",
        ),
        LyricCue(
            start_ms=1400, end_ms=4200, text="Singing in the moonlight tonight", raw_text="Singing in the moonlight tonight",
            source_track_ids=[2], source_segment_ids=[0], confidence=0.96,
            bbox=[300, 600, 920, 640], x_center=0.476, y_center=0.861, layer_id=1, lang="en",
        ),
        # 2. Simultaneous 2-line wrapped continuation + simultaneous parenthesized harmony
        LyricCue(
            start_ms=6000, end_ms=9200, text="When the dawn breaks over,", raw_text="When the dawn breaks over,",
            source_track_ids=[3], source_segment_ids=[0], confidence=0.95,
            bbox=[260, 560, 740, 600], x_center=0.39, y_center=0.805, layer_id=1, lang="en",
        ),
        LyricCue(
            start_ms=6050, end_ms=9250, text="the silent sea", raw_text="the silent sea",
            source_track_ids=[4], source_segment_ids=[0], confidence=0.94,
            bbox=[260, 612, 540, 652], x_center=0.312, y_center=0.878, layer_id=1, lang="en",
        ),
        LyricCue(
            start_ms=6000, end_ms=9200, text="(breaking over the sea)", raw_text="(breaking over the sea)",
            source_track_ids=[5], source_segment_ids=[0], confidence=0.93,
            bbox=[820, 560, 1180, 600], x_center=0.781, y_center=0.805, layer_id=1, lang="en",
        ),
        # 3. Distinct high-confidence similar consecutive line (must NOT merge!)
        LyricCue(
            start_ms=11000, end_ms=13500, text="I Am Falling", raw_text="I Am Falling",
            source_track_ids=[6], source_segment_ids=[0], confidence=0.97,
            bbox=[450, 600, 800, 640], x_center=0.488, y_center=0.861, layer_id=1, lang="en",
        ),
        LyricCue(
            start_ms=13700, end_ms=16200, text="I Am Fading", raw_text="I Am Fading",
            source_track_ids=[7], source_segment_ids=[0], confidence=0.97,
            bbox=[450, 600, 800, 640], x_center=0.488, y_center=0.861, layer_id=1, lang="en",
        ),
    ]

    out, stats = multicut_dedupe_and_group_with_stats(cues, sample_interval_ms=500)
    texts = [c.text for c in out]
    assert "Singing in the moonlight tonight" in texts
    assert "Singing in the" not in texts
    assert "When the dawn breaks over, the silent sea" in texts
    assert "(breaking over the sea)" in texts
    assert "I Am Falling" in texts
    assert "I Am Fading" in texts
    assert len(out) == 5
    assert stats.n_output_cues == 5

    # Verify strict permutation invariance across 5 random shuffles!
    ref_sig = [(c.start_ms, c.end_ms, c.text, tuple(c.source_track_ids)) for c in out]
    rng = random.Random(12345)
    for _ in range(5):
        perm = [replace(c) for c in cues]
        rng.shuffle(perm)
        perm_out = multicut_dedupe_and_group(perm, sample_interval_ms=500)
        perm_sig = [(c.start_ms, c.end_ms, c.text, tuple(c.source_track_ids)) for c in perm_out]
        assert perm_sig == ref_sig


def test_multicut_color_dual_vocal_preservation() -> None:
    """Simultaneous cues with distinct CIELAB colors never merge even at overlapping X."""
    c_pink = LyricCue(
        start_ms=2000, end_ms=5000, text="Hold my hand,", raw_text="Hold my hand,",
        source_track_ids=[10], confidence=0.95,
        bbox=[350, 560, 750, 600], x_center=0.43, y_center=0.805, layer_id=1, lang="en",
    )
    c_cyan = LyricCue(
        start_ms=2000, end_ms=5000, text="never let go", raw_text="never let go",
        source_track_ids=[11], confidence=0.95,
        bbox=[350, 610, 750, 650], x_center=0.43, y_center=0.875, layer_id=1, lang="en",
    )
    colors = {10: ColorDescriptor(65.0, 60.0, -25.0, 0.5), 11: ColorDescriptor(75.0, -45.0, -25.0, 0.5)}
    probs = compute_pairwise_edge_probs(c_pink, c_cyan, color_by_track=colors)
    assert probs.p_dual > 0.90
    assert probs.edge_weight < -2.0

    out = multicut_dedupe_and_group([c_pink, c_cyan], color_by_track=colors)
    assert len(out) == 2


# ---------------------------------------------------------------------------
# 3. Exact CTC Forward + Viterbi LLR_sung & S_vocal
# ---------------------------------------------------------------------------

def _make_synthetic_ctc_matrix(
    text: str,
    n_frames: int = 80,
    peak_prob: float = 0.90,
    lead_blank: int = 10,
    tail_blank: int = 10,
) -> np.ndarray:
    """Create a synthetic (T, V) log-posterior matrix strongly emitting ``text``."""
    V = len(DEFAULT_CTC_VOCAB)
    toks = tokenize_text_for_ctc(text, DEFAULT_CHAR_TO_ID)
    probs = np.full((n_frames, V), (1.0 - peak_prob) / (V - 1), dtype=np.float64)
    active = n_frames - lead_blank - tail_blank
    for t in range(n_frames):
        if t < lead_blank or t >= n_frames - tail_blank or not toks:
            probs[t, 0] = peak_prob
        else:
            rel = t - lead_blank
            # Insert a 1-frame blank between repeated identical tokens so CTC topology is valid
            idx = min(len(toks) - 1, int(rel * len(toks) / max(1, active)))
            prev_idx = min(len(toks) - 1, int(max(0, rel - 1) * len(toks) / max(1, active)))
            if rel > 0 and idx != prev_idx and toks[idx] == toks[prev_idx]:
                probs[t, 0] = peak_prob
            else:
                probs[t, toks[idx]] = peak_prob
    probs /= np.sum(probs, axis=1, keepdims=True)
    return np.log(probs)


def test_ctc_forward_exactness_against_brute_force() -> None:
    """Verify log-space CTC Forward matches exact brute-force sum over all valid alignments."""
    rng = np.random.default_rng(7)
    T, V = 5, 4
    logits = rng.normal(size=(T, V))
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs /= np.sum(probs, axis=1, keepdims=True)
    lp = np.log(probs)
    target = [1, 1, 2]  # includes repeated token requiring blank between 1 and 1!

    def _collapse(path: tuple[int, ...]) -> list[int]:
        out: list[int] = []
        prev = -1
        for x in path:
            if x != prev and x != 0:
                out.append(x)
            prev = x
        return out

    from itertools import product

    total_p = 0.0
    for path in product(range(V), repeat=T):
        if _collapse(path) == target:
            p = 1.0
            for t, s in enumerate(path):
                p *= probs[t, s]
            total_p += p

    exact_log_p = math.log(total_p)
    fwd_log_p = ctc_forward_log_prob(lp, target, blank_id=0)
    assert math.isclose(fwd_log_p, exact_log_p, rel_tol=1e-9, abs_tol=1e-9)

    vit_lp, spans = ctc_viterbi_align(lp, target, blank_id=0, frame_dur_ms=20.0)
    assert vit_lp <= fwd_log_p + 1e-9
    assert len(spans) == len(target)


def test_ctc_llr_scores_sung_lyric_higher_than_wrong_and_credit_text() -> None:
    """CTC LLR_sung cleanly discriminates true sung lyrics vs wrong text and silent credits."""
    sung_text = "hacking to the gate"
    wrong_text = "directed by studio staff"
    lp_sung = _make_synthetic_ctc_matrix(sung_text, n_frames=90, peak_prob=0.92, lead_blank=12, tail_blank=12)

    tok_true = tokenize_text_for_ctc(sung_text)
    tok_wrong = tokenize_text_for_ctc(wrong_text)

    sc_true = compute_ctc_llr_scores(lp_sung, tok_true, frame_dur_ms=20.0, offset_ms=1000)
    sc_wrong = compute_ctc_llr_scores(lp_sung, tok_wrong, frame_dur_ms=20.0, offset_ms=1000)

    assert sc_true.llr_sung > 0.0
    assert sc_wrong.llr_sung < -1.0
    assert sc_true.llr_sung > sc_wrong.llr_sung + 2.0
    assert sc_true.llr_vs_blank > sc_wrong.llr_vs_blank + 2.0
    assert sc_true.s_vocal > 0.60
    # Viterbi alignment should recover the active vocal region [1000 + 12*20, 1000 + 78*20] = [1240, 2560]
    assert sc_true.aligned_start_ms is not None and abs(sc_true.aligned_start_ms - 1240) <= 60
    assert sc_true.aligned_end_ms is not None and abs(sc_true.aligned_end_ms - 2560) <= 60

    # Silent/instrumental credit card (98% blank)
    V = len(DEFAULT_CTC_VOCAB)
    p_sil = np.full((60, V), 0.02 / (V - 1), dtype=np.float64)
    p_sil[:, 0] = 0.98
    sc_sil = compute_ctc_llr_scores(np.log(p_sil), tok_wrong, frame_dur_ms=20.0)
    assert sc_sil.llr_sung < -2.0
    assert sc_sil.s_vocal < 0.05


def test_whisper_posterior_ctc_backend_and_mms_availability() -> None:
    """WhisperPosteriorCTCBackend scores matching ASR+VAD lyrics above silent/mismatched credits."""
    vad = np.zeros(200, dtype=np.float32)
    vad[40:100] = 0.90  # vocal active from 2000ms to 5000ms (hop=50ms)
    asr = ASRTranscript(
        language="ja",
        segments=[
            ASRSegment(
                text="senbonzakura yoru ni magire",
                start_ms=2100,
                end_ms=4800,
                words=[
                    ASRWord("senbonzakura", 2100, 3200, 0.92),
                    ASRWord("yoru", 3250, 3650, 0.90),
                    ASRWord("ni", 3700, 3950, 0.88),
                    ASRWord("magire", 4000, 4800, 0.93),
                ],
            )
        ],
    )
    backend = WhisperPosteriorCTCBackend(vocal_profile=vad, asr_transcript=asr)
    assert backend.is_available()

    sc_match = backend.score_text_window("千本桜 夜ニ紛レ", 2000, 5000)
    sc_mismatch = backend.score_text_window("SUBTITLE EDITING BY CHANNEL", 2000, 5000)
    sc_silent = backend.score_text_window("DIRECTOR CREDIT", 200, 1500)

    assert sc_match.llr_sung > sc_mismatch.llr_sung + 0.5
    assert sc_match.llr_sung > sc_silent.llr_sung + 1.0
    assert sc_match.s_vocal > sc_silent.s_vocal + 0.3

    # MMSFACtcBackend reports availability cleanly without raising
    mms = MMSFACtcBackend()
    assert isinstance(mms.is_available(), bool)
    if not mms.is_available():
        assert "torchaudio" in mms.unavailable_reason().lower()
