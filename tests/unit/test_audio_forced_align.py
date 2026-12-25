import math
import numpy as np
import pytest

from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord, align_cues_words_with_asr
from lyra_ocr.audio.forced_align import align_cues_with_audio
from lyra_ocr.lyric.models import LyricCue


def _generate_tone(freq: float, duration_sec: float, sr: int = 16000, amp: float = 0.5) -> np.ndarray:
    t = np.linspace(0, duration_sec, int(duration_sec * sr), endpoint=False)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_align_cues_with_audio_refines_onset_and_populates_words():
    sr = 16000
    # 6 seconds total
    audio = np.zeros(sr * 6, dtype=np.float32)
    # Vocal onset begins at 1000ms and lasts until 3000ms
    audio[16 * 1000 : 16 * 3000] = _generate_tone(800.0, 2.0, sr=sr, amp=0.5)

    # Visual OCR cue had slight lag: start_ms = 1250, end_ms = 3200
    cues = [LyricCue(start_ms=1250, end_ms=3200, text="hello world today", layer_id=1)]

    aligned = align_cues_with_audio(
        cues,
        audio,
        sample_rate=sr,
        max_drift_ms=1200,
        is_isolated_vocals=True,
        generate_fallback_words=True,
    )
    assert len(aligned) == 1
    cue = aligned[0]
    # Onset refined closer to 1000ms
    assert abs(cue.start_ms - 1000) <= 150
    # Word level timings generated
    assert len(cue.words) == 3
    words = [w["word"] for w in cue.words]
    assert words == ["hello", "world", "today"]
    assert cue.words[0]["start_ms"] >= cue.start_ms
    assert cue.words[-1]["end_ms"] <= cue.end_ms + 100


def test_align_cues_with_audio_drift_gate_rejects_distant_onset():
    sr = 16000
    audio = np.zeros(sr * 10, dtype=np.float32)
    # Burst at 1000ms
    audio[16 * 1000 : 16 * 2000] = _generate_tone(800.0, 1.0, sr=sr, amp=0.5)

    # Cue is at 6000ms (drift = 5000ms > 1200ms)
    cues = [LyricCue(start_ms=6000, end_ms=8000, text="distant phrase", layer_id=1)]

    aligned = align_cues_with_audio(
        cues, audio, sample_rate=sr, max_drift_ms=1200, is_isolated_vocals=True
    )
    # Drift gate blocks shifting start_ms
    assert aligned[0].start_ms == 6000


def test_align_cues_words_with_asr_and_forced_align_preserves_asr_words():
    sr = 16000
    audio = np.zeros(sr * 6, dtype=np.float32)
    # Vocal onset begins cleanly at 1000ms and lasts until 4000ms
    audio[16 * 1000 : 16 * 4000] = _generate_tone(800.0, 3.0, sr=sr, amp=0.5)

    # Non-uniform real ASR word timings: short first word "hi" (1050..1200),
    # long held middle word "beautiful" (1250..3600), short tail "world" (3650..3950)
    transcript = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(
                text="hi beautiful world",
                start_ms=1000,
                end_ms=4000,
                language="en",
                words=[
                    ASRWord("hi", 1050, 1200),
                    ASRWord("beautiful", 1250, 3600),
                    ASRWord("world", 3650, 3950),
                ],
            )
        ],
    )
    cue = LyricCue(start_ms=1050, end_ms=4000, text="hi beautiful world", layer_id=1, lang="en")
    n = align_cues_words_with_asr([cue], transcript)
    assert n == 1
    assert "asr_word_aligned" in cue.qa_flags
    assert cue.words == [
        {"word": "hi", "start_ms": 1050, "end_ms": 1200},
        {"word": "beautiful", "start_ms": 1250, "end_ms": 3600},
        {"word": "world", "start_ms": 3650, "end_ms": 3950},
    ]

    aligned = align_cues_with_audio([cue], audio, sample_rate=sr, max_drift_ms=1200)
    assert len(aligned) == 1
    out_words = aligned[0].words
    assert len(out_words) == 3
    # Relative ASR word boundaries (e.g. long "beautiful" starting at 1250 and ending at 3600)
    # must be preserved rather than overwritten by uniform character-length allocation
    # (which would place "beautiful" around 1369..3015 and "world" starting around 3015).
    assert out_words[1]["start_ms"] == 1250
    assert out_words[1]["end_ms"] == 3600
    assert out_words[2]["start_ms"] == 3650
    assert out_words[2]["end_ms"] == 3950
    assert out_words[0]["start_ms"] >= aligned[0].start_ms
    assert out_words[-1]["end_ms"] <= aligned[0].end_ms


def test_align_cues_with_audio_reclamps_asr_words_after_layer_monotonicity_trim():
    sr = 16000
    audio = np.zeros(sr * 6, dtype=np.float32)

    cue1 = LyricCue(
        start_ms=1000,
        end_ms=3500,
        text="first line",
        layer_id=1,
        qa_flags=["asr_word_aligned"],
        words=[
            {"word": "first", "start_ms": 1100, "end_ms": 1800},
            {"word": "line", "start_ms": 2200, "end_ms": 3400},
        ],
    )
    cue2 = LyricCue(
        start_ms=2600,
        end_ms=4800,
        text="second line",
        layer_id=1,
        qa_flags=["asr_word_aligned"],
        words=[
            {"word": "second", "start_ms": 2700, "end_ms": 3500},
            {"word": "line", "start_ms": 3600, "end_ms": 4700},
        ],
    )

    aligned = align_cues_with_audio([cue1, cue2], audio, sample_rate=sr)
    assert aligned[0].end_ms == 2600
    for w in aligned[0].words:
        assert aligned[0].start_ms <= w["start_ms"] <= w["end_ms"] <= aligned[0].end_ms
    assert aligned[0].words[1]["start_ms"] == 2200
    assert aligned[0].words[1]["end_ms"] == 2600


def test_forced_align_two_0_1000ms_cues_zero_audio_no_zero_ms_words():
    cues = [
        LyricCue(0, 1000, "hello dear friend", layer_id=1, lang="en"),
        LyricCue(0, 1000, "second line here", layer_id=1, lang="en"),
    ]
    align_cues_with_audio(cues, np.zeros(32000, dtype=np.float32), generate_fallback_words=True)
    assert cues[0].start_ms < cues[0].end_ms <= cues[1].start_ms < cues[1].end_ms
    for c in cues:
        assert len(c.words) == 3
        for w in c.words:
            assert c.start_ms <= w["start_ms"] < w["end_ms"] <= c.end_ms


def test_forced_align_skips_words_when_generate_fallback_false_and_preserves_asr_start():
    cue = LyricCue(
        5000,
        7000,
        "hello world",
        qa_flags=["asr_word_aligned"],
        words=[
            {"word": "hello", "start_ms": 5000, "end_ms": 6000},
            {"word": "world", "start_ms": 6000, "end_ms": 7000},
        ],
    )
    plain_cue = LyricCue(8000, 9500, "plain lyric line", layer_id=1, lang="en")
    align_cues_with_audio(
        [cue, plain_cue],
        np.ones(160000, dtype=np.float32) * 0.2,
        is_isolated_vocals=True,
        generate_fallback_words=False,
    )
    assert cue.start_ms == 5000
    assert plain_cue.words == []


def test_forced_align_skips_onset_shift_on_raw_mix_and_respects_window_pad_ms():
    sr = 16000
    audio = np.zeros(sr * 6, dtype=np.float32)
    # Vocal tone starts at 1000ms
    audio[16 * 1000 : 16 * 3000] = _generate_tone(800.0, 2.0, sr=sr, amp=0.5)

    # Raw mix (is_isolated_vocals=False): must NOT shift start_ms
    raw_cue = LyricCue(start_ms=1300, end_ms=3000, text="hello world", layer_id=1, lang="en")
    align_cues_with_audio([raw_cue], audio, sample_rate=sr, is_isolated_vocals=False)
    assert raw_cue.start_ms == 1300
    assert raw_cue.words == []

    # Isolated vocals with small window_pad_ms=100: cannot shift further back than 100ms
    narrow_cue = LyricCue(start_ms=1300, end_ms=3000, text="hello world", layer_id=1, lang="en")
    align_cues_with_audio(
        [narrow_cue],
        audio,
        sample_rate=sr,
        window_pad_ms=100,
        max_drift_ms=1200,
        is_isolated_vocals=True,
    )
    assert narrow_cue.start_ms >= 1200


def test_forced_align_drops_words_when_duration_insufficient():
    sr = 16000
    audio = np.zeros(sr * 2, dtype=np.float32)
    # 2ms span cannot hold 4 words with start_ms < end_ms
    cues = [
        LyricCue(start_ms=1000, end_ms=1002, text="one two three four", layer_id=1, lang="en"),
        LyricCue(start_ms=1002, end_ms=2000, text="next line", layer_id=1, lang="en"),
    ]
    align_cues_with_audio(cues, audio, sample_rate=sr, generate_fallback_words=True)
    assert cues[0].words == []
    assert len(cues[1].words) == 2


@pytest.mark.parametrize("timing_source", ["reference", "cross_layer", "primary_layer", "asr"])
def test_forced_align_skips_onset_shift_for_non_ocr_timing_source(timing_source: str):
    sr = 16000
    audio = np.zeros(sr * 6, dtype=np.float32)
    audio[16 * 1000 : 16 * 3000] = _generate_tone(800.0, 2.0, sr=sr, amp=0.5)

    non_ocr = LyricCue(
        start_ms=1250,
        end_ms=3200,
        text="hello world today",
        layer_id=1,
        timing_source=timing_source,
    )
    ocr = LyricCue(
        start_ms=1250,
        end_ms=3200,
        text="hello world today",
        layer_id=2,
        timing_source="ocr",
    )

    align_cues_with_audio([non_ocr, ocr], audio, sample_rate=sr, max_drift_ms=1200, is_isolated_vocals=True)
    assert non_ocr.start_ms == 1250
    assert abs(ocr.start_ms - 1000) <= 150


def test_clamp_cue_words_clears_asr_flags_when_dropping_words():
    sr = 16000
    audio = np.zeros(sr * 6, dtype=np.float32)

    # Insufficient span (2ms for 3 words)
    short_cue = LyricCue(
        start_ms=1000,
        end_ms=1002,
        text="one two three",
        layer_id=1,
        qa_flags=["asr_aligned", "asr_word_aligned", "primary_layer_timed"],
        words=[
            {"word": "one", "start_ms": 1000, "end_ms": 1100},
            {"word": "two", "start_ms": 1100, "end_ms": 1200},
            {"word": "three", "start_ms": 1200, "end_ms": 1300},
        ],
    )
    # Valid cue span, but word collapses to w_start >= w_end after clamping to end_ms=1500
    collapsed_cue = LyricCue(
        start_ms=2000,
        end_ms=2500,
        text="first second",
        layer_id=1,
        qa_flags=["asr_aligned", "asr_word_aligned", "custom_flag"],
        words=[
            {"word": "first", "start_ms": 2000, "end_ms": 2300},
            {"word": "second", "start_ms": 2600, "end_ms": 2900},
        ],
    )

    align_cues_with_audio([short_cue, collapsed_cue], audio, sample_rate=sr)
    assert short_cue.words == []
    assert short_cue.qa_flags == ["primary_layer_timed"]
    assert collapsed_cue.words == []
    assert collapsed_cue.qa_flags == ["custom_flag"]


def test_align_cues_with_audio_ignores_energy_already_active_at_window_start():
    sr = 16000
    audio = np.zeros(sr * 6, dtype=np.float32)
    # Previous vocal line tail is still active right at 1000ms..4000ms
    audio[sr * 1 : sr * 4] = _generate_tone(600.0, 3.0, sr=sr, amp=0.5)

    # Cue OCR start is 3000ms -> search window [2000ms, 4000ms] starts mid-energy (first_frame == 0)
    cue = LyricCue(start_ms=3000, end_ms=5000, text="next line", layer_id=1)
    aligned = align_cues_with_audio(
        [cue],
        audio,
        sample_rate=sr,
        window_pad_ms=1000,
        max_drift_ms=1200,
        is_isolated_vocals=True,
    )
    assert aligned[0].start_ms == 3000



@pytest.mark.parametrize("tail_start", [2000, 2010, 2150])
def test_previous_line_does_not_hide_new_attack(tail_start):
    audio = np.zeros(5 * 16000, dtype=np.float32)
    audio[tail_start * 16:2800 * 16] = _generate_tone(600, (2800 - tail_start) / 1000)
    audio[3100 * 16:3900 * 16] = _generate_tone(800, 0.8)
    cue = LyricCue(start_ms=3000, end_ms=4500, text="next line", layer_id=1)

    align_cues_with_audio([cue], audio, is_isolated_vocals=True)

    assert abs(cue.start_ms - 3100) <= 10


def test_ignore_distant_tail_and_brief_spike_without_new_attack():
    audio = np.zeros(5 * 16000, dtype=np.float32)
    audio[2010 * 16:2610 * 16] = _generate_tone(600, 0.6)
    audio[2900 * 16:2920 * 16] = _generate_tone(800, 0.02)
    cue = LyricCue(start_ms=3000, end_ms=4500, text="next line", layer_id=1)

    align_cues_with_audio([cue], audio, is_isolated_vocals=True)

    assert cue.start_ms == 3000


def test_nearest_sustained_attack_belongs_to_only_one_neighbor():
    audio = np.zeros(5 * 16000, dtype=np.float32)
    audio[2750 * 16:2850 * 16] = _generate_tone(600, 0.1)
    audio[3050 * 16:3650 * 16] = _generate_tone(800, 0.6)
    first = LyricCue(start_ms=3000, end_ms=3200, text="first", layer_id=1)
    second = LyricCue(start_ms=3200, end_ms=4500, text="second", layer_id=1)
    parallel = LyricCue(start_ms=3000, end_ms=4500, text="parallel", layer_id=2)

    align_cues_with_audio([second, first, parallel], audio, is_isolated_vocals=True)

    assert abs(first.start_ms - 3050) <= 10
    assert parallel.start_ms == first.start_ms
    assert second.start_ms == 3200


def test_short_search_window_still_has_signal_context():
    audio = np.zeros(32000, dtype=np.float32)
    audio[1080 * 16:] = np.random.default_rng(0).normal(0, 0.2, 920 * 16)
    cue = LyricCue(1000, 1800, "test")
    align_cues_with_audio([cue], audio, window_pad_ms=100, is_isolated_vocals=True)
    assert abs(cue.start_ms - 1080) <= 10
    assert cue.timing_source == "vocal"
    assert cue.timing["before_audio_ms"] == 1000


@pytest.mark.parametrize("continuous", [True, False])
def test_confirmed_opening_phrase_can_delay_early_visual_cue(continuous):
    audio = np.random.default_rng(0).normal(0, 0.2, 64000)
    if not continuous:
        audio[:1800 * 16] = 0
    cue = LyricCue(1000, 3500, "first phrase", lang="en")
    transcript = ASRTranscript(language="en", segments=[
        ASRSegment("first phrase", 1800, 3200, language="en",
                   words=[ASRWord("first", 1800, 2200), ASRWord("phrase", 2200, 3200)])
    ])
    assert align_cues_words_with_asr([cue], transcript) == 1
    align_cues_with_audio([cue], audio, is_isolated_vocals=True)
    assert cue.start_ms == 1800
    assert cue.timing_source == "asr_vocal"
    assert cue.words_fit_span()
    restored = LyricCue.from_dict(cue.to_dict())
    assert restored.timing["final_ms"] == restored.timing["asr_ms"] == 1800
    assert restored.timing["before_audio_ms"] == 1000
