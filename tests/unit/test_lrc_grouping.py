import pytest
from lyra_ocr.lyric.models import LyricCue
from lyra_ocr.lyric.grouping import dedupe_and_group, merge_duplicate_layers, consolidate_language_layers
from lyra_ocr.track import bbox_iou


def test_bbox_iou():
    box1 = [0, 0, 100, 100]
    box2 = [0, 0, 100, 100]
    assert bbox_iou(box1, box2) == 1.0

    box3 = [200, 200, 300, 300]
    assert bbox_iou(box1, box3) == 0.0

    box4 = [50, 0, 150, 100]
    iou = bbox_iou(box1, box4)
    assert 0.3 < iou < 0.4

    assert bbox_iou([], box1) == 0.0
    assert bbox_iou([0, 0, 10], box1) == 0.0


def test_dedupe_duplicate_tracks_within_window():
    cue1 = LyricCue(
        start_ms=1000,
        end_ms=3000,
        text="I FEEL THE NIGHT EXPLODE",
        source_track_ids=[1],
        confidence=0.95,
        y_center=0.5,
        bbox=[100, 300, 500, 350],
    )
    cue2 = LyricCue(
        start_ms=1200,
        end_ms=3200,
        text="I FEEL THE NIGHT EXPLODE",
        source_track_ids=[2],
        confidence=0.98,
        y_center=0.52,
        bbox=[105, 305, 505, 355],
    )

    result = dedupe_and_group([cue1, cue2])
    assert len(result) == 1
    # Kept cue with higher confidence (cue2) and merged track ids
    assert result[0].source_track_ids == [1, 2]
    assert result[0].confidence == 0.98


def test_dedupe_same_line_one_second_apart():
    cue1 = LyricCue(
        start_ms=17000,
        end_ms=18500,
        text="My heart does something strange",
        source_track_ids=[1],
        confidence=0.90,
        y_center=0.9,
        bbox=[200, 620, 900, 660],
    )
    cue2 = LyricCue(
        start_ms=18000,
        end_ms=19500,
        text="My heart does something strange",
        source_track_ids=[2],
        confidence=0.95,
        y_center=0.9,
        bbox=[202, 621, 902, 661],
    )

    result = dedupe_and_group([cue1, cue2])
    assert len(result) == 1
    assert result[0].source_track_ids == [1, 2]


def test_keep_distinct_lines_same_timestamp():
    # Two different lyrics at the same time at different vertical positions (multi-line)
    cue_top = LyricCue(
        start_ms=5000,
        end_ms=8000,
        text="LINE ONE TOP",
        y_center=0.2,
        source_track_ids=[10],
    )
    cue_bottom = LyricCue(
        start_ms=5000,
        end_ms=8000,
        text="LINE TWO BOTTOM",
        y_center=0.8,
        source_track_ids=[11],
    )

    result = dedupe_and_group([cue_bottom, cue_top])
    assert len(result) == 2
    # Sorted by y_center
    assert result[0].text == "LINE ONE TOP"
    assert result[1].text == "LINE TWO BOTTOM"


def test_clamp_negative_start_ms():
    cue = LyricCue(
        start_ms=-200,
        end_ms=1000,
        text="NEGATIVE START",
        source_track_ids=[1],
    )
    result = dedupe_and_group([cue])
    assert len(result) == 1
    assert result[0].start_ms == 0


def test_grouping_mixed_int_and_str_track_ids():
    cue1 = LyricCue(
        start_ms=1000,
        end_ms=2000,
        text="SAME TEXT",
        source_track_ids=[1],
        y_center=0.5,
    )
    cue2 = LyricCue(
        start_ms=1000,
        end_ms=2000,
        text="SAME TEXT",
        source_track_ids=["1"],
        y_center=0.5,
    )
    cue3 = LyricCue(
        start_ms=1000,
        end_ms=2000,
        text="OTHER TEXT",
        source_track_ids=[],
        y_center=0.8,
    )
    # Should not raise TypeError: '<' not supported between instances of 'int' and 'str'
    result = dedupe_and_group([cue1, cue2, cue3])
    assert len(result) == 2


def test_dedupe_does_not_merge_different_layers():
    cue1 = LyricCue(
        start_ms=1000,
        end_ms=3000,
        text="SAME TEXT",
        layer_id=0,
        confidence=0.95,
        y_center=0.2,
    )
    cue2 = LyricCue(
        start_ms=1000,
        end_ms=3000,
        text="SAME TEXT",
        layer_id=1,
        confidence=0.95,
        y_center=0.8,
    )
    result = dedupe_and_group([cue1, cue2])
    assert len(result) == 2
    assert {r.layer_id for r in result} == {0, 1}


def test_merge_duplicate_layers_collapses_shifted_band():
    # The same lyric stream captured twice: one band ~0.07 lower and shifted by
    # one line, as happens with a two-line lyric display split into tracks.
    top_texts = ["I was born this way", "Can't stop my fire", "I walk in like thunder", "But then I see you standing there", "Quiet smile, bright eyes"]
    bottom_texts = ["Can't stop my fire", "I walk in like thunder", "But then I see you standing there", "Quiet smile, bright eyes", "A line only the bottom shows"]
    top = [
        LyricCue(start_ms=1000 + i * 3000, end_ms=3800 + i * 3000, text=text, layer_id=9, lang="en", y_center=0.73)
        for i, text in enumerate(top_texts)
    ]
    bottom = [
        LyricCue(start_ms=1500 + i * 3000, end_ms=4300 + i * 3000, text=text, layer_id=10, lang="en", y_center=0.80)
        for i, text in enumerate(bottom_texts)
    ]

    result = merge_duplicate_layers(top + bottom)

    assert {c.layer_id for c in result} == {9}
    # Repeating lines from the duplicate band are dropped, not duplicated.
    texts = [c.text for c in result]
    assert texts.count("Can't stop my fire") == 1
    assert texts.count("I walk in like thunder") == 1
    # A line that only the duplicate band had is kept on the surviving layer.
    assert "A line only the bottom shows" in texts


def test_merge_duplicate_layers_keeps_distinct_bands():
    top = [LyricCue(start_ms=i * 2000, end_ms=i * 2000 + 1500, text=f"LINE {i}", layer_id=1, lang="en", y_center=0.3) for i in range(5)]
    bottom = [LyricCue(start_ms=i * 2000, end_ms=i * 2000 + 1500, text=f"OTHER {i}", layer_id=2, lang="en", y_center=0.75) for i in range(5)]

    result = merge_duplicate_layers(top + bottom)

    assert {c.layer_id for c in result} == {1, 2}
    assert len(result) == 10


def test_merge_duplicate_layers_allows_y_gap_between_rows():
    top = [LyricCue(start_ms=i * 2000, end_ms=i * 2000 + 1500, text=f"LINE {i}", layer_id=1, lang="en", y_center=0.72) for i in range(5)]
    stacked = [LyricCue(start_ms=i * 2000, end_ms=i * 2000 + 1500, text=f"LINE {i}", layer_id=2, lang="en", y_center=0.82) for i in range(5)]

    result = merge_duplicate_layers(top + stacked)

    assert len(result) == 5
    assert {c.layer_id for c in result} == {1}


def test_dedupe_clamps_end_ms_to_next_cue_start_within_same_layer():
    cue1 = LyricCue(
        start_ms=1000,
        end_ms=4000,  # overshoots cue2
        text="LINE ONE",
        layer_id=0,
    )
    cue2 = LyricCue(
        start_ms=2500,
        end_ms=5000,
        text="LINE TWO",
        layer_id=0,
    )
    # Different layer cue starting at 2000ms should NOT clamp cue1
    cue_diff_layer = LyricCue(
        start_ms=2000,
        end_ms=6000,
        text="DIFF LAYER LINE",
        layer_id=1,
    )
    result = dedupe_and_group([cue1, cue2, cue_diff_layer])
    cues_layer0 = [c for c in result if c.layer_id == 0]
    assert cues_layer0[0].end_ms == 2500  # clamped to next start_ms in same layer
    assert cues_layer0[1].end_ms == 5000
    cues_layer1 = [c for c in result if c.layer_id == 1]
    assert cues_layer1[0].end_ms == 6000


def test_consolidate_language_layers_complementary():
    main = [
        LyricCue(start_ms=10000, end_ms=14000, text="Main verse line one", layer_id=1, lang="en"),
        LyricCue(start_ms=20000, end_ms=24000, text="Main verse line two", layer_id=1, lang="en"),
        LyricCue(start_ms=30000, end_ms=34000, text="Main verse line three", layer_id=1, lang="en"),
    ]
    adlib = [
        LyricCue(start_ms=15000, end_ms=17000, text="(let's go)", layer_id=2, lang="en"),
        LyricCue(start_ms=25000, end_ms=27000, text="(yeah yeah)", layer_id=2, lang="en"),
    ]
    result = consolidate_language_layers(main + adlib)
    assert len(result) == 5
    assert {c.layer_id for c in result} == {1}
    assert [c.text for c in result] == [
        "Main verse line one",
        "(let's go)",
        "Main verse line two",
        "(yeah yeah)",
        "Main verse line three",
    ]


def test_consolidate_language_layers_overlapping_noise_filtered():
    dom = [
        LyricCue(start_ms=i * 3000, end_ms=i * 3000 + 2500, text=f"Dominant line {i}", layer_id=1, lang="en")
        for i in range(12)
    ]
    noise = [
        LyricCue(start_ms=1000, end_ms=2500, text="Noise overlay", layer_id=2, lang="en"),
        LyricCue(start_ms=4000, end_ms=5500, text="Noise overlay", layer_id=2, lang="en"),
    ]
    result = consolidate_language_layers(dom + noise)
    assert len(result) == 12
    assert {c.layer_id for c in result} == {1}


def test_consolidate_keeps_companion_multiline_band():
    dom = [
        LyricCue(
            start_ms=i * 3000 + 1000,
            end_ms=i * 3000 + 3500,
            text=f"Dominant first line number {i} extra words here",
            layer_id=1,
            lang="en",
            x_center=0.50,
            y_center=0.81,
        )
        for i in range(15)
    ]
    companion = [
        LyricCue(
            start_ms=1000,
            end_ms=3500,
            text="Companion second line continues here with more words",
            layer_id=2,
            lang="en",
            x_center=0.50,
            y_center=0.88,
        ),
        LyricCue(
            start_ms=4000,
            end_ms=6500,
            text="Another companion second line that must survive consolidation",
            layer_id=2,
            lang="en",
            x_center=0.50,
            y_center=0.88,
        ),
    ]
    result = consolidate_language_layers(dom + companion)
    texts = [c.text for c in result]
    assert {c.layer_id for c in result} == {1}
    assert "Companion second line continues here with more words" in texts
    assert "Another companion second line that must survive consolidation" in texts
    assert len(result) == 17


def test_resolve_simultaneous_multiline_cues_merges_short_two_line_wrap():
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    cues = [
        LyricCue(start_ms=1000, end_ms=3200, text="In the castle", y_center=0.81, layer_id=1, lang="en", source_track_ids=[1]),
        LyricCue(start_ms=1000, end_ms=3200, text="of the sky", y_center=0.88, layer_id=1, lang="en", source_track_ids=[2]),
    ]
    resolved = resolve_simultaneous_multiline_cues(cues)
    assert len(resolved) == 1
    assert resolved[0].text == "In the castle of the sky"
    assert resolved[0].start_ms == 1000
    assert resolved[0].end_ms == 3200
    assert resolved[0].source_track_ids == [1, 2]


def test_resolve_simultaneous_multiline_cues_merges_words():
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=3200,
            text="In the castle",
            y_center=0.81,
            layer_id=1,
            lang="en",
            source_track_ids=[1],
            words=[
                {"word": "In", "start_ms": 1000, "end_ms": 1400},
                {"word": "the", "start_ms": 1400, "end_ms": 1800},
                {"word": "castle", "start_ms": 1800, "end_ms": 2000},
            ],
        ),
        LyricCue(
            start_ms=1000,
            end_ms=3200,
            text="of the sky",
            y_center=0.88,
            layer_id=1,
            lang="en",
            source_track_ids=[2],
            words=[
                {"word": "of", "start_ms": 2000, "end_ms": 2400},
                {"word": "the", "start_ms": 2400, "end_ms": 2800},
                {"word": "sky", "start_ms": 2800, "end_ms": 3200},
            ],
        ),
    ]
    resolved = resolve_simultaneous_multiline_cues(cues)
    assert len(resolved) == 1
    assert resolved[0].text == "In the castle of the sky"
    assert len(resolved[0].words) == 6
    assert [w["word"] for w in resolved[0].words] == ["In", "the", "castle", "of", "the", "sky"]


def test_resolve_simultaneous_multiline_cues_dedupes_and_sorts_words():
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=3200,
            text="In the castle",
            y_center=0.81,
            layer_id=1,
            lang="en",
            source_track_ids=[1],
            words=[
                {"word": "the", "start_ms": 1400, "end_ms": 1800},
                {"word": "In", "start_ms": 1000, "end_ms": 1400},
                {"word": "castle", "start_ms": 1800, "end_ms": 2200},
                {"word": "overlap", "start_ms": 2200, "end_ms": 2500},
            ],
        ),
        LyricCue(
            start_ms=1000,
            end_ms=3200,
            text="of the sky",
            y_center=0.88,
            layer_id=1,
            lang="en",
            source_track_ids=[2],
            words=[
                {"word": "overlap", "start_ms": 2200, "end_ms": 2500},
                {"word": "sky", "start_ms": 2800, "end_ms": 3200},
                {"word": "of", "start_ms": 2500, "end_ms": 2800},
            ],
        ),
    ]
    resolved = resolve_simultaneous_multiline_cues(cues)
    assert len(resolved) == 1
    assert len(resolved[0].words) == 6
    assert [w["word"] for w in resolved[0].words] == ["In", "the", "castle", "overlap", "of", "sky"]
    assert [w["start_ms"] for w in resolved[0].words] == [1000, 1400, 1800, 2200, 2500, 2800]



def test_resolve_simultaneous_multiline_cues_staggers_three_line_stanza():
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    cues = [
        LyricCue(start_ms=10000, end_ms=19000, text="First stanza line here", y_center=0.72, layer_id=1, lang="en", source_track_ids=[1]),
        LyricCue(start_ms=10000, end_ms=19000, text="Second stanza line here", y_center=0.80, layer_id=1, lang="en", source_track_ids=[2]),
        LyricCue(start_ms=10000, end_ms=19000, text="Third stanza line here", y_center=0.88, layer_id=1, lang="en", source_track_ids=[3]),
    ]
    resolved = resolve_simultaneous_multiline_cues(cues)
    assert len(resolved) == 3
    assert [c.text for c in resolved] == [
        "First stanza line here",
        "Second stanza line here",
        "Third stanza line here",
    ]
    starts = [c.start_ms for c in resolved]
    assert starts[0] == 10000
    assert starts[0] < starts[1] < starts[2]
    assert len(set(starts)) == 3
    assert all("multiline_staggered" in c.qa_flags for c in resolved)


@pytest.mark.parametrize(("word_start", "word_end", "should_stagger"), [
    (0, 100, False), (400, 400, False), (350, 390, True),
])
def test_multiline_fallback_validates_retained_words_before_staggering(word_start, word_end, should_stagger):
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    cues = [
        LyricCue(0, 700, "hello", lang="en", layer_id=1, y_center=0.72, qa_flags=["review"]),
        LyricCue(0, 700, "world", lang="en", layer_id=1, y_center=0.80, qa_flags=["asr_aligned"],
                 words=[{"word": "world", "start_ms": word_start, "end_ms": word_end}]),
    ]
    transcript = ASRTranscript(language="en", segments=[
        ASRSegment("hello world", 200, 700, [ASRWord("hello", 200, 350), ASRWord("world", 400, 700)])
    ])
    before = [cue.to_dict() for cue in cues]

    resolved = resolve_simultaneous_multiline_cues(cues, asr_transcript=transcript, short_wrap_max_words=1)

    if should_stagger:
        assert [(cue.start_ms, cue.end_ms) for cue in resolved] == [(0, 350), (350, 700)]
        assert all("multiline_staggered" in cue.qa_flags for cue in resolved)
        assert resolved[1].words == before[1]["words"]
    else:
        assert [cue.to_dict() for cue in resolved] == before
        assert [cue.to_dict() for cue in cues] == before


def test_multiline_fallback_rejects_null_word_from_legacy_cue():
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    cues = [
        LyricCue(0, 700, "Hello.", lang="en", layer_id=1, y_center=0.72),
        LyricCue.from_dict({
            "start_ms": 0, "end_ms": 700, "text": "World.", "lang": "en",
            "layer_id": 1, "y_center": 0.80, "words": [None],
        }),
    ]
    before = [cue.to_dict() for cue in cues]

    resolved = resolve_simultaneous_multiline_cues(cues, short_wrap_max_words=1)

    assert [cue.to_dict() for cue in resolved] == before


@pytest.mark.parametrize(("keep_valid", "include_invalid"), [(False, True), (True, True), (True, False)])
def test_dedupe_overlap_trim_after_rejected_stagger_drops_all_words_on_invalidation(keep_valid, include_invalid):
    from lyra_ocr.config import GroupingThresholds

    valid_word = {"word": "Hello", "start_ms": 20, "end_ms": 70}
    outside_word = {"word": "again", "start_ms": 200, "end_ms": 250}
    asr_flags = ["asr_aligned", "asr_word_aligned"]
    words = ([valid_word] if keep_valid else []) + ([outside_word] if include_invalid else [])
    expected_words = [] if include_invalid else [valid_word]
    first = LyricCue(0, 700, "Hello.", lang="en", layer_id=1, y_center=0.72,
                    words=words,
                    qa_flags=["review", *asr_flags])
    # This word rules out the 350–700 ms proportional span for the second cue.
    second = LyricCue(100, 700, "World.", lang="en", layer_id=1, y_center=0.80,
                     words=[{"word": "World", "start_ms": 100, "end_ms": 150}])
    second_before = second.to_dict()

    resolved = dedupe_and_group([first, second], thresholds=GroupingThresholds(short_wrap_max_words=1))

    assert [(cue.start_ms, cue.end_ms) for cue in resolved] == [(0, 100), (100, 700)]
    assert resolved[0].words == expected_words
    assert resolved[0].qa_flags == (["review"] if include_invalid else ["review", *asr_flags])
    assert resolved[1].to_dict() == second_before


def test_share_solitary_cross_layer_cues_inherits_english_bridge():
    from lyra_ocr.lyric.grouping import share_solitary_cross_layer_cues

    cues: list[LyricCue] = []
    # Layers 1 (ja) and 2 (ja-Latn) each have 8 cues, with a 5-second gap [30000..35000]
    timestamps = [
        (5000, 8000),
        (10000, 13000),
        (15000, 18000),
        (25000, 30000),
        (35000, 38000),
        (40000, 43000),
        (45000, 48000),
        (50000, 53000),
    ]
    for idx, (s, e) in enumerate(timestamps):
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語ライン{idx}", layer_id=1, lang="ja"))
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"nihongo rain {idx}", layer_id=2, lang="ja-Latn"))
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"English line {idx}", layer_id=3, lang="en"))

    # Solitary shared cue only displayed on layer 3 (en) inside the 30000..35000ms gap
    cues.append(
        LyricCue(start_ms=31000, end_ms=34000, text="Fly to the sky", layer_id=3, lang="en")
    )

    result = share_solitary_cross_layer_cues(cues)

    ja_inherited = [c for c in result if c.layer_id == 1 and c.text == "Fly to the sky"]
    ro_inherited = [c for c in result if c.layer_id == 2 and c.text == "Fly to the sky"]
    assert len(ja_inherited) == 1
    assert len(ro_inherited) == 1
    assert ja_inherited[0].lang == "en"
    assert ro_inherited[0].lang == "en"
    assert "cross_layer_inherited" in ja_inherited[0].qa_flags
    assert "cross_layer_inherited" in ro_inherited[0].qa_flags
    assert ja_inherited[0].start_ms == 31000
    assert ja_inherited[0].end_ms == 34000


def test_resolve_simultaneous_multiline_cues_does_not_absorb_sequential_under_long_banner():
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    cues = [
        LyricCue(start_ms=1000, end_ms=20000, text="Long background banner", layer_id=1, lang="en", y_center=0.90),
        LyricCue(start_ms=1000, end_ms=4000, text="Line one", layer_id=1, lang="en", y_center=0.75),
        LyricCue(start_ms=5000, end_ms=9000, text="Line two", layer_id=1, lang="en", y_center=0.75),
        LyricCue(start_ms=10000, end_ms=14000, text="Line three", layer_id=1, lang="en", y_center=0.75),
    ]
    resolved = resolve_simultaneous_multiline_cues(cues)
    by_text = {c.text: (c.start_ms, c.end_ms) for c in resolved}
    assert by_text["Line one"] == (1000, 4000)
    assert by_text["Line two"] == (5000, 9000)
    assert by_text["Line three"] == (10000, 14000)
    assert by_text["Long background banner"] == (1000, 20000)


def test_dedupe_merges_long_held_line_split_across_frames():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord

    cue1 = LyricCue(
        start_ms=10000,
        end_ms=13500,
        text="I will always love you",
        source_track_ids=[1],
        confidence=0.92,
        y_center=0.8,
        bbox=[100, 600, 800, 650],
        layer_id=1,
    )
    cue2 = LyricCue(
        start_ms=14000,
        end_ms=17500,
        text="I will always love you",
        source_track_ids=[2],
        confidence=0.95,
        y_center=0.8,
        bbox=[100, 600, 800, 650],
        layer_id=1,
    )
    # ASR only hears "love you" around 14000ms (held continuation), no "I will" onset
    transcript = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(
                text="love you",
                start_ms=13800,
                end_ms=15000,
                words=[
                    ASRWord("love", 13800, 14200),
                    ASRWord("you", 14500, 15000),
                ],
            )
        ],
    )
    result = dedupe_and_group([cue1, cue2], asr_transcript=transcript)
    assert len(result) == 1
    assert result[0].start_ms == 10000
    assert result[0].end_ms == 17500
    assert sorted(result[0].source_track_ids) == [1, 2]


def test_dedupe_keeps_genuine_repeated_line_confirmed_by_asr():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord

    cue1 = LyricCue(
        start_ms=10000,
        end_ms=12500,
        text="Let it go",
        source_track_ids=[1],
        confidence=0.95,
        y_center=0.8,
        bbox=[100, 600, 600, 650],
        layer_id=1,
        lang="en",
    )
    cue2 = LyricCue(
        start_ms=13000,
        end_ms=15500,
        text="Let it go",
        source_track_ids=[2],
        confidence=0.95,
        y_center=0.8,
        bbox=[100, 600, 600, 650],
        layer_id=1,
        lang="en",
    )
    transcript = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(
                text="Let it go Let it go",
                start_ms=10000,
                end_ms=16000,
                words=[
                    ASRWord("Let", 10100, 10400),
                    ASRWord("it", 10400, 10600),
                    ASRWord("go", 10600, 11200),
                    ASRWord("Let", 13050, 13300),
                    ASRWord("it", 13300, 13500),
                    ASRWord("go", 13500, 14000),
                ],
            )
        ],
    )
    result = dedupe_and_group([cue1, cue2], asr_transcript=transcript)
    assert len(result) == 2
    assert result[0].start_ms == 10000
    assert result[1].start_ms == 13000


def test_dedupe_and_group_merges_dedupes_and_sorts_cue_words():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord

    cue1 = LyricCue(
        start_ms=10000,
        end_ms=13500,
        text="I will always love you",
        source_track_ids=[1],
        confidence=0.90,
        y_center=0.8,
        bbox=[100, 600, 800, 650],
        layer_id=1,
        words=[
            {"word": "I", "start_ms": 10000, "end_ms": 10500},
            {"word": "will", "start_ms": 10500, "end_ms": 11000},
            {"word": "always", "start_ms": 11000, "end_ms": 12000},
            {"word": "love", "start_ms": 12000, "end_ms": 13000},  # duplicate in cue2
        ],
    )
    cue2 = LyricCue(
        start_ms=14000,
        end_ms=17500,
        text="I will always love you",
        source_track_ids=[2],
        confidence=0.95,
        y_center=0.8,
        bbox=[100, 600, 800, 650],
        layer_id=1,
        words=[
            {"word": "love", "start_ms": 12000, "end_ms": 13000},  # duplicate
            {"word": "you", "start_ms": 13500, "end_ms": 17500},
        ],
    )
    transcript = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(
                text="love you",
                start_ms=13800,
                end_ms=15000,
                words=[
                    ASRWord("love", 13800, 14200),
                    ASRWord("you", 14500, 15000),
                ],
            )
        ],
    )
    res = dedupe_and_group([cue1, cue2], asr_transcript=transcript)
    assert len(res) == 1
    assert len(res[0].words) == 5
    assert [w["word"] for w in res[0].words] == ["I", "will", "always", "love", "you"]
    assert [w["start_ms"] for w in res[0].words] == [10000, 10500, 11000, 12000, 13500]


def test_consolidate_language_layers_separates_parallel_bilingual_misvoted_layers():
    # Case 1: Stale lang='en' on both Romaji and Spanish layers -> fresh detect_line_lang separates them
    ro_lines = [
        "Yoru ni magirete kaze wo kanjite",
        "Kimi no koe ga kikoeru kara",
        "Hikari no saki he hashiridasu yo",
        "Sono te wo tsuyoku nigirishimete",
        "Kawaranai yume wo mitsumete iru",
        "Ashita no sora he habataku tame ni",
        "Namida wo fuite waratte misete",
        "Bokura no mirai ga kagayaku made",
    ]
    es_lines = [
        "Aunque llore ya nada volvera como antes",
        "El futuro contigo siempre sera mejor",
        "Solo quiero olvidar este gran dolor",
        "Nunca voy a olvidar tu dulce voz",
        "Aunque pase el tiempo seguire aqui",
        "Buscando la luz en este mundo gris",
        "Siempre estaras dentro de mi corazon",
        "Hasta que podamos volver a vernos hoy",
    ]
    cues_case1 = [
        LyricCue(
            start_ms=i * 3000 + 1000,
            end_ms=i * 3000 + 3500,
            text=txt,
            layer_id=1,
            lang="en",
            y_center=0.85,
        )
        for i, txt in enumerate(ro_lines)
    ] + [
        LyricCue(
            start_ms=i * 3000 + 1000,
            end_ms=i * 3000 + 3500,
            text=txt,
            layer_id=2,
            lang="en",
            y_center=0.15,
        )
        for i, txt in enumerate(es_lines)
    ]
    res1 = consolidate_language_layers(cues_case1)
    assert {c.layer_id for c in res1} == {1, 2}
    assert {c.lang for c in res1 if c.layer_id == 1} == {"ja-Latn"}
    assert {c.lang for c in res1 if c.layer_id == 2} == {"es"}

    # Case 2: Borderline Romaji layer (both layers vote 'en' under detect_line_lang) vs English layer
    borderline_ro = [
        f"kaze no naka de we rise {i}" for i in range(8)
    ]
    en_lines = [
        f"Walking through the dark shadows tonight {i}" for i in range(8)
    ]
    cues_case2 = [
        LyricCue(
            start_ms=i * 3000 + 1000,
            end_ms=i * 3000 + 3500,
            text=txt,
            layer_id=1,
            lang="en",
            y_center=0.85,
        )
        for i, txt in enumerate(borderline_ro)
    ] + [
        LyricCue(
            start_ms=i * 3000 + 1000,
            end_ms=i * 3000 + 3500,
            text=txt,
            layer_id=2,
            lang="en",
            y_center=0.15,
        )
        for i, txt in enumerate(en_lines)
    ]
    res2 = consolidate_language_layers(cues_case2)
    assert {c.layer_id for c in res2} == {1, 2}
    assert {c.lang for c in res2 if c.layer_id == 1} == {"ja-Latn"}
    assert {c.lang for c in res2 if c.layer_id == 2} == {"en"}

    # Case 3: Borderline unaccented Spanish layer (both vote 'en' under detect_line_lang) vs English layer
    borderline_es = [
        f"el mundo fades away forever {i}" for i in range(8)
    ]
    cues_case3 = [
        LyricCue(
            start_ms=i * 3000 + 1000,
            end_ms=i * 3000 + 3500,
            text=txt,
            layer_id=1,
            lang="en",
            y_center=0.15,
        )
        for i, txt in enumerate(borderline_es)
    ] + [
        LyricCue(
            start_ms=i * 3000 + 1000,
            end_ms=i * 3000 + 3500,
            text=txt,
            layer_id=2,
            lang="en",
            y_center=0.85,
        )
        for i, txt in enumerate(en_lines)
    ]
    res3 = consolidate_language_layers(cues_case3)
    assert {c.layer_id for c in res3} == {1, 2}
    assert {c.lang for c in res3 if c.layer_id == 1} == {"es"}
    assert {c.lang for c in res3 if c.layer_id == 2} == {"en"}


def test_resolve_simultaneous_multiline_cues_collapses_same_y_flicker():
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=1600,
            text="Dai",
            y_center=0.85,
            confidence=0.99,
            layer_id=1,
            lang="ja-Latn",
            source_track_ids=[1],
            source_segment_ids=[0],
        ),
        LyricCue(
            start_ms=1000,
            end_ms=3200,
            text="Daitan futeki",
            y_center=0.86,
            confidence=0.88,
            layer_id=1,
            lang="ja-Latn",
            source_track_ids=[2],
            source_segment_ids=[1],
            words=[{"word": "Daitan", "start_ms": 1000, "end_ms": 2000}],
        ),
        LyricCue(
            start_ms=1100,
            end_ms=4000,
            text="Daitan futeki ni haikara",
            y_center=0.855,
            confidence=0.95,
            layer_id=1,
            lang="ja-Latn",
            source_track_ids=[3],
            source_segment_ids=[2],
            words=[{"word": "haikara", "start_ms": 2500, "end_ms": 4000}],
        ),
    ]
    resolved = resolve_simultaneous_multiline_cues(cues)
    assert len(resolved) == 1
    assert resolved[0].text == "Daitan futeki ni haikara"
    assert resolved[0].start_ms == 1000
    assert resolved[0].end_ms == 4000
    assert resolved[0].source_track_ids == [1, 2, 3]
    assert resolved[0].source_segment_ids == [0, 1, 2]
    assert "multiline_staggered" not in resolved[0].qa_flags
    assert [w["word"] for w in resolved[0].words] == ["Daitan", "haikara"]


def test_dedupe_and_group_merges_same_y_fade_transition():
    # Fade-in short partial read followed within 800ms by full stable line at same y_center
    fade_in = LyricCue(
        start_ms=1000,
        end_ms=1800,  # 800ms <= 1400ms
        text="Senbonzakura yoru",
        confidence=0.96,
        y_center=0.85,
        bbox=[100, 600, 500, 640],
        layer_id=1,
        source_track_ids=[1],
    )
    stable = LyricCue(
        start_ms=2200,  # gap_ms = 400 <= 800
        end_ms=6000,
        text="Senbonzakura yoru ni magire",
        confidence=0.90,
        y_center=0.86,  # |Δy| = 0.01 < 0.032
        bbox=[100, 600, 700, 640],
        layer_id=1,
        source_track_ids=[2],
    )
    res = dedupe_and_group([fade_in, stable])
    assert len(res) == 1
    assert res[0].text == "Senbonzakura yoru ni magire"
    assert res[0].start_ms == 1000
    assert res[0].end_ms == 6000
    assert res[0].source_track_ids == [1, 2]

    # Fade-out short read after stable line
    stable2 = LyricCue(
        start_ms=10000,
        end_ms=13800,
        text="Kimi no koe mo todokanai yo",
        confidence=0.92,
        y_center=0.85,
        layer_id=1,
        source_track_ids=[3],
    )
    fade_out = LyricCue(
        start_ms=14300,  # gap_ms = 500 <= 800
        end_ms=15200,  # 900ms <= 1400ms
        text="Kimi no koe mo todok",
        confidence=0.95,
        y_center=0.85,
        layer_id=1,
        source_track_ids=[4],
    )
    res2 = dedupe_and_group([stable2, fade_out])
    assert len(res2) == 1
    assert res2[0].text == "Kimi no koe mo todokanai yo"
    assert res2[0].start_ms == 10000
    assert res2[0].end_ms == 15200


def test_dedupe_and_group_fade_transition_preserves_distinct_short_lines_and_respects_asr():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord

    # Distinct short consecutive lines ("I see you" -> "I love you", sim=0.737, min_dur<=1400, gap=400)
    # must stay separate WITHOUT ASR and WITH ASR.
    c1 = LyricCue(
        start_ms=1000,
        end_ms=2200,
        text="I see you",
        confidence=0.92,
        y_center=0.85,
        layer_id=1,
        lang="en",
        source_track_ids=[1],
    )
    c2 = LyricCue(
        start_ms=2600,
        end_ms=3800,
        text="I love you",
        confidence=0.94,
        y_center=0.85,
        layer_id=1,
        lang="en",
        source_track_ids=[2],
    )
    res_no_asr = dedupe_and_group([c1, c2])
    assert [c.text for c in res_no_asr] == ["I see you", "I love you"]

    asr = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(
                text="I see you I love you",
                start_ms=1000,
                end_ms=3900,
                words=[
                    ASRWord("I", 1020, 1180),
                    ASRWord("see", 1200, 1500),
                    ASRWord("you", 1520, 1900),
                    ASRWord("I", 2600, 2750),
                    ASRWord("love", 2760, 3100),
                    ASRWord("you", 3120, 3600),
                ],
            )
        ],
    )
    c1_asr = LyricCue(
        start_ms=1000,
        end_ms=2200,
        text="I see you",
        confidence=0.92,
        y_center=0.85,
        layer_id=1,
        lang="en",
        source_track_ids=[1],
    )
    c2_asr = LyricCue(
        start_ms=2600,
        end_ms=3800,
        text="I love you",
        confidence=0.94,
        y_center=0.85,
        layer_id=1,
        lang="en",
        source_track_ids=[2],
    )
    res_with_asr = dedupe_and_group([c1_asr, c2_asr], asr_transcript=asr)
    assert [c.text for c in res_with_asr] == ["I see you", "I love you"]

    # Even when sim >= 0.75 ("I need you" -> "I feel you", sim=0.80), ASR new onset must block fade merge
    asr_need_feel = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(
                text="I need you I feel you",
                start_ms=1000,
                end_ms=3900,
                words=[
                    ASRWord("I", 1020, 1180),
                    ASRWord("need", 1200, 1500),
                    ASRWord("you", 1520, 1900),
                    ASRWord("I", 2600, 2750),
                    ASRWord("feel", 2760, 3100),
                    ASRWord("you", 3120, 3600),
                ],
            )
        ],
    )
    res_need_feel = dedupe_and_group(
        [
            LyricCue(start_ms=1000, end_ms=2200, text="I need you", confidence=0.92, y_center=0.85, layer_id=1, lang="en", source_track_ids=[1]),
            LyricCue(start_ms=2600, end_ms=3800, text="I feel you", confidence=0.94, y_center=0.85, layer_id=1, lang="en", source_track_ids=[2]),
        ],
        asr_transcript=asr_need_feel,
    )
    assert [c.text for c in res_need_feel] == ["I need you", "I feel you"]

    # True CJK/Latin fade-in/fade-out OCR flickers still collapse to 1 cue
    cjk_fade = dedupe_and_group([
        LyricCue(start_ms=1000, end_ms=1800, text="此処は宴の", confidence=0.85, y_center=0.85, layer_id=1, lang="ja", source_track_ids=[10]),
        LyricCue(start_ms=2100, end_ms=5500, text="此処は宴 鋼の檻", confidence=0.93, y_center=0.85, layer_id=1, lang="ja", source_track_ids=[11]),
    ])
    assert len(cjk_fade) == 1
    assert cjk_fade[0].text == "此処は宴 鋼の檻"

    cjk_variant_fade = dedupe_and_group([
        LyricCue(start_ms=6000, end_ms=6900, text="少年少女戦国無双", confidence=0.88, y_center=0.85, layer_id=1, lang="ja", source_track_ids=[12]),
        LyricCue(start_ms=7200, end_ms=10500, text="少年少女戰国無双", confidence=0.94, y_center=0.85, layer_id=1, lang="ja", source_track_ids=[13]),
    ])
    assert len(cjk_variant_fade) == 1

    # Substring containment / >=4-char prefix flicker with sim in [0.62, 0.75) still collapses
    suffix_fade = dedupe_and_group([
        LyricCue(start_ms=11000, end_ms=11800, text="鋼の檻だよ", confidence=0.85, y_center=0.85, layer_id=1, lang="ja", source_track_ids=[14]),
        LyricCue(start_ms=12100, end_ms=15500, text="此処は宴 鋼の檻だよ", confidence=0.94, y_center=0.85, layer_id=1, lang="ja", source_track_ids=[15]),
    ])
    assert len(suffix_fade) == 1
    assert suffix_fade[0].text == "此処は宴 鋼の檻だよ"

    # When ASR only has the first cue's onset (no new onset at second cue), fade-in still collapses
    asr_single_line = ASRTranscript(
        language="ja",
        segments=[
            ASRSegment(
                text="此処は宴鋼の檻",
                start_ms=1000,
                end_ms=4500,
                words=[ASRWord("此処", 1020, 1400), ASRWord("は", 1400, 1600)],
            )
        ],
    )
    cjk_fade_asr = dedupe_and_group(
        [
            LyricCue(start_ms=1000, end_ms=1500, text="此処は宴の", confidence=0.85, y_center=0.85, layer_id=1, lang="ja", source_track_ids=[16]),
            LyricCue(start_ms=1700, end_ms=5000, text="此処は宴 鋼の檻", confidence=0.93, y_center=0.85, layer_id=1, lang="ja", source_track_ids=[17]),
        ],
        asr_transcript=asr_single_line,
    )
    assert len(cjk_fade_asr) == 1
    assert cjk_fade_asr[0].text == "此処は宴 鋼の檻"



def test_share_solitary_cross_layer_cues_strict_global_check():
    from lyra_ocr.lyric.grouping import share_solitary_cross_layer_cues

    cues: list[LyricCue] = []
    # 3 major layers: ja (1), es (2), en (3)
    timestamps = [
        (5000, 8000),
        (10000, 13000),
        (15000, 18000),
        (25000, 29000),
        (35000, 38000),
        (40000, 43000),
        (45000, 48000),
        (50000, 53000),
    ]
    for idx, (s, e) in enumerate(timestamps):
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語ライン{idx}", layer_id=1, lang="ja"))
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"Linea en espanol {idx}", layer_id=2, lang="es"))
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"English line {idx}", layer_id=3, lang="en"))

    # 1. Offset English cue in layer 3 that overlaps layer 1 (ja) within +-800ms (even though es has a gap 19000..24000)
    cues.append(LyricCue(start_ms=20000, end_ms=22500, text="Offset translation line", layer_id=3, lang="en"))
    cues.append(LyricCue(start_ms=21500, end_ms=24500, text="日本語の重複ライン", layer_id=1, lang="ja"))

    # 2. Non-English (Spanish) solitary cue in layer 2 during global silence -> must NOT be shared
    cues.append(LyricCue(start_ms=55000, end_ms=57500, text="Aunque llore siempre", layer_id=2, lang="es"))

    # 3. Genuine 1.6s English hook during global silence [29000..35000] (no layer overlaps [31000-800, 32600+800] = [30200, 33400])
    cues.append(LyricCue(start_ms=31000, end_ms=32600, text="Hacking to the Gate", layer_id=3, lang="en"))

    # Extend spans past 58000 so 55000..57500 is inside span_min..span_max
    cues.append(LyricCue(start_ms=59000, end_ms=61000, text="日本語ラスト", layer_id=1, lang="ja"))
    cues.append(LyricCue(start_ms=59000, end_ms=61000, text="Ultima linea", layer_id=2, lang="es"))
    cues.append(LyricCue(start_ms=59000, end_ms=61000, text="Last English line", layer_id=3, lang="en"))

    res = share_solitary_cross_layer_cues(cues)

    # Offset English cue was NOT copied to es
    assert not any(c.layer_id == 2 and c.text == "Offset translation line" for c in res)
    # Spanish cue was NOT copied to ja or en
    assert not any(c.layer_id in (1, 3) and c.text == "Aunque llore siempre" for c in res)
    # 1.6s English hook WAS inherited into both ja (1) and es (2)
    assert any(c.layer_id == 1 and c.text == "Hacking to the Gate" and "cross_layer_inherited" in c.qa_flags for c in res)
    assert any(c.layer_id == 2 and c.text == "Hacking to the Gate" and "cross_layer_inherited" in c.qa_flags for c in res)


def test_layer_consolidation_exports_match_grouping_reexports():
    from lyra_ocr.lyric import grouping, layer_consolidation

    assert grouping.merge_duplicate_layers is layer_consolidation.merge_duplicate_layers
    assert grouping.consolidate_language_layers is layer_consolidation.consolidate_language_layers
    assert grouping.share_solitary_cross_layer_cues is layer_consolidation.share_solitary_cross_layer_cues
    assert callable(grouping.dedupe_and_group)
    assert callable(grouping.resolve_simultaneous_multiline_cues)


def test_grouping_thresholds_govern_dedupe_and_layer_consolidation():
    from lyra_ocr.config import GroupingThresholds
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues
    from lyra_ocr.lyric.layer_consolidation import (
        consolidate_language_layers,
        merge_duplicate_layers,
        share_solitary_cross_layer_cues,
    )

    # 1. dedupe_text_similarity governs dedupe_and_group merging
    cue_a = LyricCue(start_ms=1000, end_ms=3000, text="Walk through the night", y_center=0.82, layer_id=1, confidence=0.9)
    cue_b = LyricCue(start_ms=3050, end_ms=5050, text="Walk toward the night", y_center=0.86, layer_id=1, confidence=0.95)
    assert len(dedupe_and_group([cue_a, cue_b])) == 2
    merged = dedupe_and_group(
        [
            LyricCue(start_ms=1000, end_ms=3000, text="Walk through the night", y_center=0.82, layer_id=1, confidence=0.9),
            LyricCue(start_ms=3050, end_ms=5050, text="Walk toward the night", y_center=0.86, layer_id=1, confidence=0.95),
        ],
        thresholds=GroupingThresholds(dedupe_text_similarity=0.70),
    )
    assert len(merged) == 1

    # 2. duplicate_max_y_gap governs merge_duplicate_layers
    band1 = [LyricCue(start_ms=i * 2000, end_ms=i * 2000 + 1500, text=f"Line number {i}", layer_id=1, lang="en", y_center=0.75) for i in range(4)]
    band2 = [LyricCue(start_ms=i * 2000, end_ms=i * 2000 + 1500, text=f"Line number {i}", layer_id=2, lang="en", y_center=0.82) for i in range(4)]
    assert {c.layer_id for c in merge_duplicate_layers(band1 + band2)} == {1}
    kept_both = merge_duplicate_layers(
        band1 + band2,
        thresholds=GroupingThresholds(duplicate_max_y_gap=0.02),
    )
    assert {c.layer_id for c in kept_both} == {1, 2}

    # 3. short_wrap_max_dur_ms governs resolve_simultaneous_multiline_cues wrap merging
    wrap_pair = [
        LyricCue(start_ms=1000, end_ms=3200, text="In the castle", y_center=0.81, layer_id=1, lang="en"),
        LyricCue(start_ms=1000, end_ms=3200, text="of the sky", y_center=0.88, layer_id=1, lang="en"),
    ]
    assert len(resolve_simultaneous_multiline_cues(wrap_pair)) == 1
    staggered = resolve_simultaneous_multiline_cues(
        [
            LyricCue(start_ms=1000, end_ms=3200, text="In the castle", y_center=0.81, layer_id=1, lang="en"),
            LyricCue(start_ms=1000, end_ms=3200, text="of the sky", y_center=0.88, layer_id=1, lang="en"),
        ],
        thresholds=GroupingThresholds(short_wrap_max_dur_ms=1000),
    )
    assert len(staggered) == 2

    # 4. consolidate_overlap_threshold governs complementary vs overlapping merge in consolidate_language_layers
    dom_cues = [LyricCue(start_ms=i * 4000, end_ms=i * 4000 + 2000, text=f"Primary line {i}", layer_id=1, lang="en", y_center=0.80) for i in range(10)]
    sec_cues = [
        LyricCue(start_ms=500, end_ms=1800, text="Unique overlay alpha", layer_id=2, lang="en", y_center=0.20),
        LyricCue(start_ms=22500, end_ms=23500, text="Unique bridge beta", layer_id=2, lang="en", y_center=0.20),
    ]
    # 1 of 2 sec_cues overlaps (overlap_ratio=0.5): dropped under default 0.25, kept under 0.60
    assert len(consolidate_language_layers(dom_cues + sec_cues)) == 10
    kept_comp = consolidate_language_layers(
        [LyricCue(start_ms=i * 4000, end_ms=i * 4000 + 2000, text=f"Primary line {i}", layer_id=1, lang="en", y_center=0.80) for i in range(10)]
        + [
            LyricCue(start_ms=500, end_ms=1800, text="Unique overlay alpha", layer_id=2, lang="en", y_center=0.20),
            LyricCue(start_ms=22500, end_ms=23500, text="Unique bridge beta", layer_id=2, lang="en", y_center=0.20),
        ],
        thresholds=GroupingThresholds(consolidate_overlap_threshold=0.60),
    )
    assert len(kept_comp) == 12

    # 5. share_min_cue_dur_ms governs share_solitary_cross_layer_cues
    base = []
    for idx, (s, e) in enumerate([(5000, 8000), (10000, 13000), (15000, 18000), (25000, 29000), (35000, 38000), (40000, 43000), (45000, 48000), (50000, 53000)]):
        base.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語ライン{idx}", layer_id=1, lang="ja"))
        base.append(LyricCue(start_ms=s, end_ms=e, text=f"English line {idx}", layer_id=2, lang="en"))
    base.append(LyricCue(start_ms=31000, end_ms=33500, text="Fly high tonight", layer_id=2, lang="en"))
    assert any(c.layer_id == 1 and c.text == "Fly high tonight" for c in share_solitary_cross_layer_cues(base))
    assert not any(
        c.layer_id == 1 and c.text == "Fly high tonight"
        for c in share_solitary_cross_layer_cues(base, thresholds=GroupingThresholds(share_min_cue_dur_ms=4000))
    )


def test_dedupe_merges_same_track_long_gap_without_asr_for_romaji():
    line_text = "Zankoku ni sugi yuku toki no naka de sagashi motomete ita"
    cue1 = LyricCue(
        start_ms=30400,
        end_ms=31300,
        text=line_text,
        source_track_ids=[5],
        confidence=0.92,
        y_center=0.85,
        bbox=[100, 600, 900, 650],
        layer_id=1,
        lang="ja-Latn",
    )
    cue2 = LyricCue(
        start_ms=36440,
        end_ms=39760,
        text=line_text,
        source_track_ids=[5],
        confidence=0.95,
        y_center=0.85,
        bbox=[100, 600, 900, 650],
        layer_id=1,
        lang="ja-Latn",
    )
    result = dedupe_and_group([cue1, cue2])
    assert len(result) == 1
    assert result[0].start_ms == 30400
    assert result[0].end_ms == 39760
    assert result[0].source_track_ids == [5]


def test_dedupe_blocks_same_track_long_gap_on_intervening_cue_or_asr_restart():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord

    line_text = "残酷に過ぎゆく時の中で探し求めていた"
    cue1 = LyricCue(
        start_ms=30400,
        end_ms=31300,
        text=line_text,
        source_track_ids=[5],
        confidence=0.92,
        y_center=0.85,
        bbox=[100, 600, 900, 650],
        layer_id=1,
        lang="ja",
    )
    intervening_same_layer = LyricCue(
        start_ms=32000,
        end_ms=35000,
        text="Completely different middle line",
        source_track_ids=[6],
        confidence=0.94,
        y_center=0.85,
        bbox=[100, 600, 900, 650],
        layer_id=1,
        lang="ja",
    )
    cue2 = LyricCue(
        start_ms=36440,
        end_ms=39760,
        text=line_text,
        source_track_ids=[5],
        confidence=0.95,
        y_center=0.85,
        bbox=[100, 600, 900, 650],
        layer_id=1,
        lang="ja",
    )
    cont_transcript = ASRTranscript(
        language="ja",
        segments=[
            ASRSegment(
                text="探し求めていた",
                start_ms=36440,
                end_ms=39000,
                words=[
                    ASRWord("探し", 36500, 37200),
                    ASRWord("求めて", 37200, 38100),
                    ASRWord("いた", 38100, 38900),
                ],
            )
        ],
    )

    # 1. Intervening cue on the SAME layer blocks the long-gap (5140ms) merge
    res_intervening = dedupe_and_group(
        [cue1, intervening_same_layer, cue2],
        asr_transcript=cont_transcript,
    )
    assert len(res_intervening) == 3
    assert [c.start_ms for c in res_intervening] == [30400, 32000, 36440]

    # 2. Intervening cue on a DIFFERENT layer does NOT block the same-layer merge
    intervening_other_layer = LyricCue(
        start_ms=32000,
        end_ms=35000,
        text="Translation line on layer 2",
        source_track_ids=[7],
        confidence=0.94,
        y_center=0.15,
        bbox=[100, 100, 900, 150],
        layer_id=2,
        lang="en",
    )
    res_diff_layer = dedupe_and_group(
        [
            LyricCue(start_ms=30400, end_ms=31300, text=line_text, source_track_ids=[5], confidence=0.92, y_center=0.85, bbox=[100, 600, 900, 650], layer_id=1, lang="ja"),
            intervening_other_layer,
            LyricCue(start_ms=36440, end_ms=39760, text=line_text, source_track_ids=[5], confidence=0.95, y_center=0.85, bbox=[100, 600, 900, 650], layer_id=1, lang="ja"),
        ],
        asr_transcript=cont_transcript,
    )
    layer1_cues = [c for c in res_diff_layer if c.layer_id == 1]
    assert len(layer1_cues) == 1
    assert (layer1_cues[0].start_ms, layer1_cues[0].end_ms) == (30400, 39760)

    # 3. ASR prefix restart blocks the long-gap merge even with no intervening cue
    restart_transcript = ASRTranscript(
        language="ja",
        segments=[
            ASRSegment(
                text="残酷に過ぎ",
                start_ms=36400,
                end_ms=38000,
                words=[
                    ASRWord("残酷", 36450, 37000),
                    ASRWord("に", 37000, 37300),
                    ASRWord("過ぎ", 37300, 37800),
                ],
            )
        ],
    )
    res_restart = dedupe_and_group(
        [
            LyricCue(start_ms=30400, end_ms=31300, text=line_text, source_track_ids=[5], confidence=0.92, y_center=0.85, bbox=[100, 600, 900, 650], layer_id=1, lang="ja"),
            LyricCue(start_ms=36440, end_ms=39760, text=line_text, source_track_ids=[5], confidence=0.95, y_center=0.85, bbox=[100, 600, 900, 650], layer_id=1, lang="ja"),
        ],
        asr_transcript=restart_transcript,
    )
    assert len(res_restart) == 2
    assert [c.start_ms for c in res_restart] == [30400, 36440]


@pytest.mark.parametrize("first_lang, second_lang, vocal_lang, expected", [
    ("en", "en", "en", 2), ("und", "en", "en", 1), ("en", "und", "en", 1),
    ("und-Latn", "und-Latn", "en", 1), ("vi", "vi", "en", 1),
    ("ja-Latn", "ja-Latn", "ja", 1),
])
@pytest.mark.parametrize("first_end", [2400, 2500])
def test_dedupe_prefix_onset_requires_two_matching_cue_languages(first_lang, second_lang, vocal_lang, expected, first_end):
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord

    # The short and long first cues exercise the fade and ordinary duplicate paths.
    cues = [
        LyricCue(1000, first_end, "let it go", lang=first_lang, layer_id=1, y_center=0.8),
        LyricCue(3000, 5000, "let it go", lang=second_lang, layer_id=1, y_center=0.8),
    ]
    transcript = ASRTranscript(language=vocal_lang, segments=[
        ASRSegment("let it go", 3000, 4000, [ASRWord("let it go", 3000, 4000)])
    ])
    assert len(dedupe_and_group(cues, asr_transcript=transcript)) == expected


def test_dedupe_does_not_delete_cue_across_overlapping_intervening_cue():
    c1 = LyricCue(
        start_ms=1000,
        end_ms=5050,
        text="Hello world first verse",
        source_track_ids=[1],
        confidence=0.92,
        y_center=0.85,
        bbox=[100, 600, 900, 650],
        layer_id=1,
        lang="en",
    )
    c2 = LyricCue(
        start_ms=5000,
        end_ms=8000,
        text="Completely different middle line",
        source_track_ids=[2],
        confidence=0.95,
        y_center=0.85,
        bbox=[100, 600, 900, 650],
        layer_id=1,
        lang="en",
    )
    c3 = LyricCue(
        start_ms=9000,
        end_ms=12000,
        text="Hello world first verse",
        source_track_ids=[1],
        confidence=0.94,
        y_center=0.85,
        bbox=[100, 600, 900, 650],
        layer_id=1,
        lang="en",
    )

    res = dedupe_and_group([c1, c2, c3])
    assert len(res) == 3
    assert [(c.start_ms, c.end_ms) for c in res] == [(1000, 5000), (5000, 8000), (9000, 12000)]

    # Also verify smaller post-intervening gap (<= merge_split_max_gap_ms) does not merge & delete
    c1b = LyricCue(start_ms=1000, end_ms=5050, text="Hello world first verse", source_track_ids=[1], y_center=0.85, bbox=[100, 600, 900, 650], layer_id=1, lang="en")
    c2b = LyricCue(start_ms=5000, end_ms=6500, text="Completely different middle line", source_track_ids=[2], y_center=0.85, bbox=[100, 600, 900, 650], layer_id=1, lang="en")
    c3b = LyricCue(start_ms=7000, end_ms=10000, text="Hello world first verse", source_track_ids=[1], y_center=0.85, bbox=[100, 600, 900, 650], layer_id=1, lang="en")
    res_short = dedupe_and_group([c1b, c2b, c3b])
    assert len(res_short) == 3
    assert [(c.start_ms, c.end_ms) for c in res_short] == [(1000, 5000), (5000, 6500), (7000, 10000)]


def test_resolve_simultaneous_multiline_merges_long_duration_continuation_wraps():
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    en_cues = [
        LyricCue(
            start_ms=84410,
            end_ms=94000,
            text="Even the tears that shine from these eyes will turn into my",
            y_center=0.874,
            layer_id=1,
            lang="en",
            source_track_ids=[10],
        ),
        LyricCue(
            start_ms=84410,
            end_ms=94000,
            text="strength",
            y_center=0.936,
            layer_id=1,
            lang="en",
            source_track_ids=[11],
        ),
    ]
    en_resolved = resolve_simultaneous_multiline_cues(en_cues)
    assert len(en_resolved) == 1
    assert en_resolved[0].text == "Even the tears that shine from these eyes will turn into my strength"
    assert en_resolved[0].start_ms == 84410
    assert en_resolved[0].end_ms == 94000
    assert "multiline_merged" in en_resolved[0].qa_flags
    assert "multiline_staggered" not in en_resolved[0].qa_flags

    es_cues = [
        LyricCue(
            start_ms=17200,
            end_ms=28680,
            text="Un arco iris después de la lluvia,y una flor que floreció con",
            y_center=0.908,
            layer_id=2,
            lang="es",
            source_track_ids=[20],
        ),
        LyricCue(
            start_ms=17200,
            end_ms=28680,
            text="elfrio, están cambiando abundantemente de colores",
            y_center=0.963,
            layer_id=2,
            lang="es",
            source_track_ids=[21],
        ),
    ]
    es_resolved = resolve_simultaneous_multiline_cues(es_cues)
    assert len(es_resolved) == 1
    assert es_resolved[0].text == (
        "Un arco iris después de la lluvia,y una flor que floreció con "
        "elfrio, están cambiando abundantemente de colores"
    )
    assert es_resolved[0].start_ms == 17200
    assert es_resolved[0].end_ms == 28680
    assert "multiline_merged" in es_resolved[0].qa_flags
    assert "multiline_staggered" not in es_resolved[0].qa_flags


def test_resolve_simultaneous_multiline_still_staggers_distinct_stanza_lines():
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    two_line_stanza = [
        LyricCue(
            start_ms=10000,
            end_ms=19000,
            text="Stars are shining bright tonight",
            y_center=0.78,
            layer_id=1,
            lang="en",
            source_track_ids=[1],
        ),
        LyricCue(
            start_ms=10000,
            end_ms=19000,
            text="Shadows fade into the light",
            y_center=0.86,
            layer_id=1,
            lang="en",
            source_track_ids=[2],
        ),
    ]
    resolved_two = resolve_simultaneous_multiline_cues(two_line_stanza)
    assert len(resolved_two) == 2
    assert [c.text for c in resolved_two] == [
        "Stars are shining bright tonight",
        "Shadows fade into the light",
    ]
    assert resolved_two[0].start_ms < resolved_two[1].start_ms
    assert all("multiline_staggered" in c.qa_flags for c in resolved_two)
    assert all("multiline_merged" not in c.qa_flags for c in resolved_two)

    # Also verify K >= 3 lines still staggers even if one line ends with a continuation word
    three_line_stanza = [
        LyricCue(
            start_ms=20000,
            end_ms=29000,
            text="Walking slowly through the",
            y_center=0.72,
            layer_id=1,
            lang="en",
            source_track_ids=[3],
        ),
        LyricCue(
            start_ms=20000,
            end_ms=29000,
            text="evening mist tonight",
            y_center=0.80,
            layer_id=1,
            lang="en",
            source_track_ids=[4],
        ),
        LyricCue(
            start_ms=20000,
            end_ms=29000,
            text="Nothing else can hold us back",
            y_center=0.88,
            layer_id=1,
            lang="en",
            source_track_ids=[5],
        ),
    ]
    resolved_three = resolve_simultaneous_multiline_cues(three_line_stanza)
    assert len(resolved_three) == 3
    assert all("multiline_staggered" in c.qa_flags for c in resolved_three)

    # Terminal punctuation on line 1 blocks continuation merge even if line 2 is <= 3 words
    terminated_pair = [
        LyricCue(
            start_ms=30000,
            end_ms=38000,
            text="I walked away today.",
            y_center=0.78,
            layer_id=1,
            lang="en",
            source_track_ids=[6],
        ),
        LyricCue(
            start_ms=30000,
            end_ms=38000,
            text="Never looked back.",
            y_center=0.86,
            layer_id=1,
            lang="en",
            source_track_ids=[7],
        ),
    ]
    resolved_terminated = resolve_simultaneous_multiline_cues(terminated_pair)
    assert len(resolved_terminated) == 2
    assert all("multiline_staggered" in c.qa_flags for c in resolved_terminated)

    # Unspaced CJK two-line stanza of comparable lengths (> 4000ms) must stagger, not treat 1 unspaced token as spillover
    cjk_stanza = [
        LyricCue(
            start_ms=40000,
            end_ms=48000,
            text="静かな夜の森の中で夢を見ていた",
            y_center=0.78,
            layer_id=1,
            lang="ja",
            source_track_ids=[8],
        ),
        LyricCue(
            start_ms=40000,
            end_ms=48000,
            text="遠い空の星が静かに輝いている",
            y_center=0.86,
            layer_id=1,
            lang="ja",
            source_track_ids=[9],
        ),
    ]
    resolved_cjk_stanza = resolve_simultaneous_multiline_cues(cjk_stanza)
    assert len(resolved_cjk_stanza) == 2
    assert all("multiline_staggered" in c.qa_flags for c in resolved_cjk_stanza)


def test_resolve_simultaneous_multiline_keeps_korean_and_mixed_script_in_spaced_mode():
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    # 1. Korean (ko) 2-line wrap (<= 12 words, > 22 Hangul chars) must use spaced word count, not CJK char cap
    ko_short_wrap = [
        LyricCue(
            start_ms=1000,
            end_ms=3500,
            text="아름다웠던 그시절의 소중했던 기억들을",
            y_center=0.80,
            layer_id=1,
            lang="ko",
            source_track_ids=[1],
        ),
        LyricCue(
            start_ms=1000,
            end_ms=3500,
            text="우리들의 마음속에 영원토록 간직하며 살아갈게",
            y_center=0.87,
            layer_id=1,
            lang="ko",
            source_track_ids=[2],
        ),
    ]
    ko_res = resolve_simultaneous_multiline_cues(ko_short_wrap)
    assert len(ko_res) == 1
    assert ko_res[0].text == "아름다웠던 그시절의 소중했던 기억들을 우리들의 마음속에 영원토록 간직하며 살아갈게"
    assert "multiline_merged" in ko_res[0].qa_flags

    # 2. Korean (ko) continuation wrap (> 4000ms, spillover tail <= 3 words, > 38 Hangul chars, <= 24 words)
    ko_cont_wrap = [
        LyricCue(
            start_ms=10000,
            end_ms=16000,
            text="아름다웠던 그시절의 소중했던 기억들을 우리들의 마음속에",
            y_center=0.80,
            layer_id=1,
            lang="ko",
            source_track_ids=[3],
        ),
        LyricCue(
            start_ms=10000,
            end_ms=16000,
            text="영원토록 간직하며 살아갈게",
            y_center=0.87,
            layer_id=1,
            lang="ko",
            source_track_ids=[4],
        ),
    ]
    ko_cont_res = resolve_simultaneous_multiline_cues(ko_cont_wrap)
    assert len(ko_cont_res) == 1
    assert "multiline_merged" in ko_cont_res[0].qa_flags

    # 3. Mixed spaced Latin line containing a single CJK symbol (both lang="en" and lang="und") stays in spaced mode
    for mixed_lang in ("en", "und"):
        mixed_wrap = [
            LyricCue(
                start_ms=20000,
                end_ms=23000,
                text="Remembering constellations 桜 beneath midnight",
                y_center=0.80,
                layer_id=1,
                lang=mixed_lang,
                source_track_ids=[5],
            ),
            LyricCue(
                start_ms=20000,
                end_ms=23000,
                text="silhouettes drifting",
                y_center=0.87,
                layer_id=1,
                lang=mixed_lang,
                source_track_ids=[6],
            ),
        ]
        mixed_res = resolve_simultaneous_multiline_cues(mixed_wrap)
        assert len(mixed_res) == 1
        assert mixed_res[0].text == "Remembering constellations 桜 beneath midnight silhouettes drifting"
        assert "multiline_merged" in mixed_res[0].qa_flags


def test_continuation_wrap_max_dur_ms_threshold_respected_independently():
    from lyra_ocr.config import GroupingThresholds
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    def _make_pair(start_ms: int, end_ms: int) -> list[LyricCue]:
        return [
            LyricCue(
                start_ms=start_ms,
                end_ms=end_ms,
                text="Even the tears that shine from these eyes will turn into my",
                y_center=0.874,
                layer_id=1,
                lang="en",
                source_track_ids=[1],
            ),
            LyricCue(
                start_ms=start_ms,
                end_ms=end_ms,
                text="strength",
                y_center=0.936,
                layer_id=1,
                lang="en",
                source_track_ids=[2],
            ),
        ]

    # Lowering continuation_wrap_max_dur_ms=2500 rejects a 3000ms continuation wrap (not clamped up to 4000ms)
    rejected_lowered = resolve_simultaneous_multiline_cues(
        _make_pair(1000, 4000),
        thresholds=GroupingThresholds(continuation_wrap_max_dur_ms=2500),
    )
    assert len(rejected_lowered) == 2
    assert all("multiline_staggered" in c.qa_flags for c in rejected_lowered)

    # Tightening short_wrap_max_dur_ms=1000 alone still caps a 2200ms continuation wrap
    rejected_short_cap = resolve_simultaneous_multiline_cues(
        _make_pair(1000, 3200),
        thresholds=GroupingThresholds(short_wrap_max_dur_ms=1000),
    )
    assert len(rejected_short_cap) == 2

    # Explicitly setting both short_wrap_max_dur_ms=1000 and continuation_wrap_max_dur_ms=5000 honors 5000ms
    merged_explicit = resolve_simultaneous_multiline_cues(
        _make_pair(1000, 4000),
        thresholds=GroupingThresholds(short_wrap_max_dur_ms=1000, continuation_wrap_max_dur_ms=5000),
    )
    assert len(merged_explicit) == 1
    assert "multiline_merged" in merged_explicit[0].qa_flags


def test_consolidate_language_layers_keeps_non_overlapping_cues_from_small_secondary_band():
    # Primary ja-Latn layer with 30 cues (cy=0.84, cx=0.38), leaving gaps at 236..238s and 259..262s
    primary = [
        LyricCue(
            start_ms=i * 7000 + 1000,
            end_ms=i * 7000 + 5000,
            text=f"kaze no naka de utau yo {i}",
            layer_id=1,
            lang="ja-Latn",
            x_center=0.38,
            y_center=0.84,
            source_track_ids=[i + 1],
        )
        for i in range(30)
    ]
    # Secondary ja-Latn band (cy=0.81, cx=0.24, 4 cues): 2 overlap primary, 2 fill gaps
    secondary = [
        LyricCue(
            start_ms=1000,
            end_ms=5000,
            text="kaze no naka de utau yo 0",
            layer_id=2,
            lang="ja-Latn",
            x_center=0.24,
            y_center=0.81,
            source_track_ids=[101],
        ),
        LyricCue(
            start_ms=8000,
            end_ms=12000,
            text="kaze no naka de utau yo 1",
            layer_id=2,
            lang="ja-Latn",
            x_center=0.24,
            y_center=0.81,
            source_track_ids=[102],
        ),
        LyricCue(
            start_ms=236000,
            end_ms=238000,
            text="tatoe tooku hanarete mo",
            layer_id=2,
            lang="ja-Latn",
            x_center=0.24,
            y_center=0.81,
            source_track_ids=[103],
        ),
        LyricCue(
            start_ms=259000,
            end_ms=262000,
            text="kono omoi wa kienai kara",
            layer_id=2,
            lang="ja-Latn",
            x_center=0.24,
            y_center=0.81,
            source_track_ids=[104],
        ),
    ]
    result = consolidate_language_layers(primary + secondary)
    texts = [c.text for c in result]
    assert "tatoe tooku hanarete mo" in texts
    assert "kono omoi wa kienai kara" in texts
    assert {c.layer_id for c in result} == {1}
    assert len(result) == 32


def test_continuation_wrap_respects_trailing_closers_and_600_to_1200ms_start_delta():
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    # 1. Terminal punctuation inside quotes/parens must NOT merge even if next line starts lowercase
    #    (duration 5000ms > short_wrap_max_dur_ms=4000ms isolates the continuation-wrap rule)
    quoted_pair = [
        LyricCue(start_ms=1000, end_ms=6000, text="(Are you ready?)", layer_id=1, lang="en", y_center=0.84),
        LyricCue(start_ms=1000, end_ms=6000, text="yes we go", layer_id=1, lang="en", y_center=0.90),
    ]
    res_quoted = resolve_simultaneous_multiline_cues(quoted_pair)
    assert len(res_quoted) == 2

    exclaimed_pair = [
        LyricCue(start_ms=7000, end_ms=12000, text='"Stop!"', layer_id=1, lang="en", y_center=0.84),
        LyricCue(start_ms=7000, end_ms=12000, text="he shouted", layer_id=1, lang="en", y_center=0.90),
    ]
    res_exclaimed = resolve_simultaneous_multiline_cues(exclaimed_pair)
    assert len(res_exclaimed) == 2

    # 2. 600 < start_delta <= 1200ms continuation wrap must group and merge into 1 cue
    offset_wrap = [
        LyricCue(
            start_ms=10000,
            end_ms=16000,
            text="Even the tears will turn into my",
            layer_id=1,
            lang="en",
            y_center=0.84,
        ),
        LyricCue(
            start_ms=10900,
            end_ms=16000,
            text="strength",
            layer_id=1,
            lang="en",
            y_center=0.90,
        ),
    ]
    res_offset = resolve_simultaneous_multiline_cues(offset_wrap)
    assert len(res_offset) == 1
    assert res_offset[0].text == "Even the tears will turn into my strength"
    assert "multiline_merged" in res_offset[0].qa_flags


def test_revote_layer_languages_preserves_non_en_against_und_latn_and_keeps_gap_filler():
    from lyra_ocr.lyric.layer_consolidation import _revote_layer_languages

    # Unaccented Tagalog/Indonesian-like lines that detect_line_lang routes to "und-Latn"
    by_layer = {
        1: [
            LyricCue(start_ms=1000, end_ms=3000, text="Palayo sa mundo", layer_id=1, lang="es"),
            LyricCue(start_ms=4000, end_ms=6000, text="hindi ko alam", layer_id=1, lang="es"),
        ],
        2: [
            LyricCue(start_ms=1000, end_ms=3000, text="Palayo sa mundo", layer_id=2, lang="ja-Latn"),
            LyricCue(start_ms=4000, end_ms=6000, text="hindi ko alam", layer_id=2, lang="ja-Latn"),
        ],
        3: [
            LyricCue(start_ms=1000, end_ms=3000, text="Palayo sa mundo", layer_id=3, lang="en"),
            LyricCue(start_ms=4000, end_ms=6000, text="hindi ko alam", layer_id=3, lang="en"),
        ],
    }
    layers_by_lang = _revote_layer_languages(by_layer)
    assert 1 in layers_by_lang["es"]
    assert {c.lang for c in by_layer[1]} == {"es"}
    assert 2 in layers_by_lang["ja-Latn"]
    assert {c.lang for c in by_layer[2]} == {"ja-Latn"}
    assert 3 in layers_by_lang["und-Latn"]
    assert {c.lang for c in by_layer[3]} == {"und-Latn"}

    # Secondary layer with overlap > threshold plus a non-overlapping und-Latn gap-filler cue
    dom = [
        LyricCue(
            start_ms=i * 3000 + 1000,
            end_ms=i * 3000 + 2500,
            text=f"Aunque llore ya nada volvera {i}",
            layer_id=10,
            lang="es",
            x_center=0.50,
            y_center=0.84,
        )
        for i in range(10)
    ]
    sec = [
        LyricCue(
            start_ms=1000,
            end_ms=2500,
            text="Aunque llore ya nada volvera 0",
            layer_id=11,
            lang="es",
            x_center=0.50,
            y_center=0.85,
        ),
        LyricCue(
            start_ms=4000,
            end_ms=5500,
            text="Aunque llore ya nada volvera 1",
            layer_id=11,
            lang="es",
            x_center=0.50,
            y_center=0.85,
        ),
        LyricCue(
            start_ms=35000,
            end_ms=37000,
            text="Palayo sa mundo",
            layer_id=11,
            lang="es",
            x_center=0.50,
            y_center=0.85,
        ),
    ]
    consolidated = consolidate_language_layers(dom + sec)
    assert "Palayo sa mundo" in [c.text for c in consolidated]
    gap_cue = [c for c in consolidated if c.text == "Palayo sa mundo"][0]
    assert gap_cue.layer_id == 10
    assert gap_cue.lang == "es"


def test_share_solitary_cross_layer_cues_3_layers_edge_preserves_en_lang():
    from lyra_ocr.lyric.grouping import share_solitary_cross_layer_cues

    cues: list[LyricCue] = []
    # 3 major layers: ja (1), ja-Latn (2), vi (3); vi starts at 4000ms
    for idx in range(8):
        s = 4000 + idx * 4000
        e = s + 2500
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語ライン{idx}", layer_id=1, lang="ja"))
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"nihongo rain {idx}", layer_id=2, lang="ja-Latn"))
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"Dong loi tieng Viet {idx}", layer_id=3, lang="vi"))

    # Both ja and ja-Latn have an EN cue at the intro edge 0..2000ms (n_present_layers == 2)
    cues.append(LyricCue(start_ms=0, end_ms=2000, text="Ready steady go", layer_id=1, lang="en"))
    cues.append(LyricCue(start_ms=0, end_ms=2000, text="Ready steady go", layer_id=2, lang="en"))

    # Only ja has an EN cue at the outro edge 40000..42000ms (n_present_layers == 1 < 2 -> must NOT copy)
    cues.append(LyricCue(start_ms=40000, end_ms=42000, text="Single layer outro", layer_id=1, lang="en"))

    result = share_solitary_cross_layer_cues(cues)
    vi_copied = [c for c in result if c.layer_id == 3 and c.text == "Ready steady go"]
    assert len(vi_copied) == 1
    assert vi_copied[0].layer_id == 3
    assert vi_copied[0].lang == "en"
    assert "cross_layer_inherited" in vi_copied[0].qa_flags

    # Single-layer edge cue on 3-layer video must NOT be copied to vi or ja-Latn
    assert not any(c.layer_id in (2, 3) and c.text == "Single layer outro" for c in result)


def test_share_solitary_cross_layer_cues_2_layers_edge_distractor_and_vocal_gate():
    import numpy as np
    from lyra_ocr.lyric.grouping import share_solitary_cross_layer_cues

    def _base_two_layers() -> list[LyricCue]:
        out: list[LyricCue] = []
        for idx in range(8):
            s = 5000 + idx * 4000
            e = s + 2500
            out.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語ライン{idx}", layer_id=1, lang="ja"))
            out.append(LyricCue(start_ms=s, end_ms=e, text=f"Dong loi tieng Viet {idx}", layer_id=2, lang="vi"))
        return out

    # Active vocal profile everywhere (50ms hop -> 1000 frames = 50s)
    voiced = np.ones(1000, dtype=np.float32)
    unvoiced = np.zeros(1000, dtype=np.float32)

    # 1. Boundary distractor at edge -> rejected even when voiced
    cues_distractor = _base_two_layers() + [
        LyricCue(start_ms=0, end_ms=2000, text="Official Music Video", layer_id=1, lang="en"),
    ]
    res_distractor = share_solitary_cross_layer_cues(
        cues_distractor, vocal_profile=voiced, title="Test Song", artist="Test Artist", channel="Test Channel"
    )
    assert not any(c.layer_id == 2 and c.text == "Official Music Video" for c in res_distractor)

    # 2. Unvoiced edge EN cue -> rejected
    cues_unvoiced = _base_two_layers() + [
        LyricCue(start_ms=0, end_ms=2000, text="Fly to the sky", layer_id=1, lang="en"),
    ]
    res_unvoiced = share_solitary_cross_layer_cues(
        cues_unvoiced, vocal_profile=unvoiced, title="Test Song", artist="Test Artist", channel="Test Channel"
    )
    assert not any(c.layer_id == 2 and c.text == "Fly to the sky" for c in res_unvoiced)

    # 3. Voiced non-distractor edge EN cue -> copied with lang="en"
    cues_voiced = _base_two_layers() + [
        LyricCue(start_ms=0, end_ms=2000, text="Fly to the sky", layer_id=1, lang="en"),
    ]
    res_voiced = share_solitary_cross_layer_cues(
        cues_voiced, vocal_profile=voiced, title="Test Song", artist="Test Artist", channel="Test Channel"
    )
    vi_copied = [c for c in res_voiced if c.layer_id == 2 and c.text == "Fly to the sky"]
    assert len(vi_copied) == 1
    assert vi_copied[0].lang == "en"
    assert "cross_layer_inherited" in vi_copied[0].qa_flags


def test_translation_wrap_uses_primary_layer_cue_count():
    # Case 1: 2 simultaneous vi lines (10000..14000ms) + 1 ja cue (10000..14000ms) -> merged into 1 cue
    vi_pair_1 = [
        LyricCue(
            start_ms=10000,
            end_ms=14000,
            text="Mot dong dich tieng Viet dai hon binh thuong",
            y_center=0.78,
            layer_id=2,
            lang="vi",
            source_track_ids=[10],
        ),
        LyricCue(
            start_ms=10100,
            end_ms=14000,
            text="Va dong thu hai van thuoc cung mot cau nay.",
            y_center=0.86,
            layer_id=2,
            lang="vi",
            source_track_ids=[11],
        ),
    ]
    ja_single = [
        LyricCue(start_ms=10000, end_ms=14000, text="日本語の長い歌詞ライン", y_center=0.65, layer_id=1, lang="ja"),
    ]
    merged_res = dedupe_and_group(vi_pair_1, primary_layer_cues=ja_single)
    assert len(merged_res) == 1
    assert merged_res[0].text == "Mot dong dich tieng Viet dai hon binh thuong Va dong thu hai van thuoc cung mot cau nay."
    assert merged_res[0].start_ms == 10000
    assert merged_res[0].end_ms == 14000

    # Case 2: 2 simultaneous vi lines (10000..14000ms) + 2 ja cues (10000..12000, 12000..14000) -> 2 cues with ja timestamps
    vi_pair_2 = [
        LyricCue(
            start_ms=10000,
            end_ms=14000,
            text="Bau troi dem ruc sang",
            y_center=0.78,
            layer_id=2,
            lang="vi",
            source_track_ids=[20],
        ),
        LyricCue(
            start_ms=10000,
            end_ms=14000,
            text="Giac mo van con mai",
            y_center=0.86,
            layer_id=2,
            lang="vi",
            source_track_ids=[21],
        ),
    ]
    ja_double = [
        LyricCue(start_ms=10000, end_ms=12000, text="一行目の歌詞", y_center=0.65, layer_id=1, lang="ja"),
        LyricCue(start_ms=12000, end_ms=14000, text="二行目の歌詞", y_center=0.65, layer_id=1, lang="ja"),
    ]
    split_res = dedupe_and_group(vi_pair_2, primary_layer_cues=ja_double)
    assert len(split_res) == 2
    assert [(c.text, c.start_ms, c.end_ms) for c in split_res] == [
        ("Bau troi dem ruc sang", 10000, 12000),
        ("Giac mo van con mai", 12000, 14000),
    ]


def test_synchronize_parallel_layer_timestamps_three_layers_uses_preferred_or_median():
    from lyra_ocr.lyric.layer_consolidation import synchronize_parallel_layer_timestamps

    cues = [
        LyricCue(start_ms=58000, end_ms=63000, text="月がきれい", layer_id=1, lang="ja"),
        LyricCue(start_ms=57000, end_ms=62500, text="tsuki ga kirei", layer_id=2, lang="ja-Latn"),
        LyricCue(start_ms=57000, end_ms=62500, text="the moon is lovely", layer_id=3, lang="en"),
    ]
    res_median = synchronize_parallel_layer_timestamps(cues)
    assert [(c.lang, c.start_ms, c.end_ms) for c in res_median] == [
        ("ja", 57000, 62500),
        ("ja-Latn", 57000, 62500),
        ("en", 57000, 62500),
    ]

    res_pref = synchronize_parallel_layer_timestamps(cues, preferred_lang="ja")
    assert [(c.lang, c.start_ms, c.end_ms) for c in res_pref] == [
        ("ja", 58000, 63000),
        ("ja-Latn", 58000, 63000),
        ("en", 58000, 63000),
    ]


def test_synchronize_parallel_layer_timestamps_two_layers_uses_preferred_lang():
    from lyra_ocr.lyric.layer_consolidation import synchronize_parallel_layer_timestamps

    cues = [
        LyricCue(start_ms=10200, end_ms=14200, text="歌詞", layer_id=1, lang="ja"),
        LyricCue(start_ms=10000, end_ms=14000, text="lyrics", layer_id=2, lang="en"),
    ]
    res_pref = synchronize_parallel_layer_timestamps(cues, preferred_lang="ja")
    assert all((c.start_ms, c.end_ms) == (10200, 14200) for c in res_pref)

    res_no_pref = synchronize_parallel_layer_timestamps(cues)
    assert all((c.start_ms, c.end_ms) == (10000, 14000) for c in res_no_pref)


def test_synchronize_parallel_layer_timestamps_skips_asymmetric_and_far_cues():
    from lyra_ocr.lyric.layer_consolidation import synchronize_parallel_layer_timestamps

    # 1-to-2 overlap (ja overlaps both en1 and en2) -> must NOT collapse/shift
    asym = [
        LyricCue(start_ms=1000, end_ms=6000, text="長い歌詞", layer_id=1, lang="ja"),
        LyricCue(start_ms=1200, end_ms=3400, text="first half", layer_id=2, lang="en"),
        LyricCue(start_ms=3500, end_ms=5900, text="second half", layer_id=2, lang="en"),
    ]
    res_asym = synchronize_parallel_layer_timestamps(asym)
    assert [(c.text, c.start_ms, c.end_ms) for c in res_asym] == [
        ("長い歌詞", 1000, 6000),
        ("first half", 1200, 3400),
        ("second half", 3500, 5900),
    ]

    # Delta > max_delta_ms -> untouched
    far = [
        LyricCue(start_ms=1000, end_ms=8000, text="日本語", layer_id=1, lang="ja"),
        LyricCue(start_ms=4500, end_ms=9000, text="english", layer_id=2, lang="en"),
    ]
    res_far = synchronize_parallel_layer_timestamps(far, max_delta_ms=3000)
    assert [(c.text, c.start_ms) for c in res_far] == [("日本語", 1000), ("english", 4500)]


def test_synchronize_parallel_layer_timestamps_equal_count_no_overlap_preserves_independent_lines():
    from lyra_ocr.lyric.layer_consolidation import synchronize_parallel_layer_timestamps

    # Fast-scrolling line where OCR detected ja before en/ja-Latn with zero overlap
    cues = [
        LyricCue(start_ms=46480, end_ms=47780, text="千本桜", layer_id=1, lang="ja"),
        LyricCue(start_ms=48280, end_ms=49440, text="senbonzakura", layer_id=2, lang="ja-Latn"),
        LyricCue(start_ms=48280, end_ms=49440, text="a thousand cherry trees", layer_id=3, lang="en"),
    ]
    for preferred in (None, "ja"):
        result = synchronize_parallel_layer_timestamps(cues, preferred_lang=preferred)
        assert [(c.start_ms, c.end_ms) for c in result] == [(46480, 47780), (48280, 49440), (48280, 49440)]


def test_sync_protects_words_and_neighboring_lines():
    from lyra_ocr.lyric.layer_consolidation import synchronize_parallel_layer_timestamps

    anchor = LyricCue(1000, 3000, "A", lang="ja", layer_id=1)
    translation = LyricCue(1700, 3700, "B", lang="en", layer_id=2,
                           words=[{"word": "B", "start_ms": 2800, "end_ms": 3500}])
    result = synchronize_parallel_layer_timestamps([anchor, translation], preferred_lang="ja")
    assert result[1].end_ms == 3700
    assert all(c.words_fit_span() for c in result)
    translation.words = []
    previous = LyricCue(100, 1300, "before", lang="en", layer_id=2)
    result = synchronize_parallel_layer_timestamps([previous, anchor, translation], preferred_lang="ja")
    assert result[-1].start_ms == 1700


def test_dedupe_joins_horizontal_same_y_fragments_and_merges_partial_wipe_ins():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord

    # 1. Horizontally split same-Y boxes join left-to-right instead of dropping half
    left = LyricCue(50000, 56000, "辿り着いた場所", lang="ja", layer_id=30, confidence=0.99, y_center=0.892, x_center=0.435, bbox=[704, 938, 970, 989], source_track_ids=[51])
    right = LyricCue(50000, 56000, "蘇るあの記憶", lang="ja", layer_id=30, confidence=1.00, y_center=0.892, x_center=0.570, bbox=[980, 941, 1208, 988], source_track_ids=[53])
    joined = dedupe_and_group([left, right], sample_interval_ms=1000)
    assert len(joined) == 1
    assert joined[0].text == "辿り着いた場所 蘇るあの記憶"

    # 2. Short prefix wipe-in ("machi wa hisoyaka", sim=0.596 < 0.62) merges into full line
    wipe_ro = LyricCue(43000, 43300, "machi wa hisoyaka", lang="ja-Latn", layer_id=32, confidence=0.97, y_center=0.946, bbox=[553, 995, 924, 1050], source_track_ids=[45])
    full_ro = LyricCue(44000, 49000, "machi wa hisoyaka ni kimi wo kakushiteta", lang="ja-Latn", layer_id=32, confidence=1.00, y_center=0.946, bbox=[553, 992, 1365, 1050], source_track_ids=[47])
    res_ro = dedupe_and_group([wipe_ro, full_ro], sample_interval_ms=1000)
    assert len(res_ro) == 1
    assert res_ro[0].text == "machi wa hisoyaka ni kimi wo kakushiteta"
    assert (res_ro[0].start_ms, res_ro[0].end_ms) == (43000, 49000)

    # 3. Full line followed at 1fps (1000ms gap) by higher-conf suffix fragment never downgrades
    full_ja = LyricCue(152000, 153000, "何よりも守りたい希望が闇を貫くから", lang="ja", layer_id=30, confidence=0.98, y_center=0.893, bbox=[639, 942, 1272, 988], source_track_ids=[134])
    frag_ja = LyricCue(154000, 158000, "希望が闇を貫くから", lang="ja", layer_id=30, confidence=1.00, y_center=0.893, bbox=[949, 941, 1272, 987], source_track_ids=[135])
    res_ja = dedupe_and_group([full_ja, frag_ja], sample_interval_ms=1000)
    assert len(res_ja) == 1
    assert res_ja[0].text == "何よりも守りたい希望が闇を貫くから"
    assert (res_ja[0].start_ms, res_ja[0].end_ms) == (152000, 158000)

    # 4. 1-frame pre-vocal crossfade lead-in merges even when vocal starts at the full cue
    blend = LyricCue(63000, 63300, "君のその痛み気真実は遠く", lang="ja", layer_id=30, confidence=0.99, y_center=0.893, bbox=[710, 943, 1182, 986], source_track_ids=[61])
    target = LyricCue(64000, 68000, "君のその痛み 気づけないまま", lang="ja", layer_id=30, confidence=0.98, y_center=0.893, bbox=[707, 939, 1206, 989], source_track_ids=[62])
    asr = ASRTranscript(
        language="ja",
        segments=[
            ASRSegment(
                text="君のその痛み気付けないまま",
                start_ms=63640,
                end_ms=69000,
                words=[
                    ASRWord("君", 63640, 64300),
                    ASRWord("の", 64300, 65020),
                    ASRWord("その", 65020, 65460),
                    ASRWord("痛", 65460, 65860),
                    ASRWord("み", 65860, 66340),
                ],
            )
        ],
    )
    res_blend = dedupe_and_group([blend, target], asr_transcript=asr, sample_interval_ms=1000)
    assert len(res_blend) == 1
    assert res_blend[0].text == "君のその痛み 気づけないまま"

    # 5. Sustained high-confidence distinct similar lines ("I Am Falling" -> "I Am Fading",
    #    "すべてを失くして" -> "自分を失くして") stay separate at 1fps.
    c_fall = LyricCue(73000, 74000, "I Am Falling", lang="en", layer_id=1, confidence=0.99, y_center=0.30, bbox=[605, 209, 1291, 423], source_track_ids=[32])
    c_fade = LyricCue(75000, 77000, "I Am Fading", lang="en", layer_id=1, confidence=0.98, y_center=0.30, bbox=[612, 217, 1286, 406], source_track_ids=[32])
    assert [c.text for c in dedupe_and_group([c_fall, c_fade], sample_interval_ms=1000)] == ["I Am Falling", "I Am Fading"]

    c_ja1 = LyricCue(86000, 87000, "すべてを失くして", lang="ja", layer_id=6, confidence=0.99, y_center=0.72, bbox=[600, 715, 1300, 850], source_track_ids=[40])
    c_ja2 = LyricCue(88000, 90000, "自分を失くして", lang="ja", layer_id=6, confidence=0.99, y_center=0.72, bbox=[600, 715, 1300, 850], source_track_ids=[40])
    assert [c.text for c in dedupe_and_group([c_ja1, c_ja2], sample_interval_ms=1000)] == ["すべてを失くして", "自分を失くして"]

    # 6. 1-frame wipe-out substring ("inalphase,") and 1-typo suffix ("of our memorties are") collapse cleanly
    c_phase = LyricCue(117000, 120000, "This is our final phase, There's no way to retrace!", lang="ja-Latn", layer_id=47, confidence=0.98, y_center=0.93, bbox=[535, 975, 1463, 1041], source_track_ids=[124])
    c_mid = LyricCue(120000, 120300, "inalphase,", lang="ja-Latn", layer_id=47, confidence=0.99, y_center=0.93, bbox=[716, 987, 922, 1028], source_track_ids=[125])
    assert [c.text for c in dedupe_and_group([c_phase, c_mid], sample_interval_ms=1000)] == [
        "This is our final phase, There's no way to retrace!"
    ]

    c_mem = LyricCue(72000, 77000, "One day you will laugh that all of our memories are", lang="en", layer_id=2, confidence=0.99, y_center=0.037, bbox=[534, 14, 1388, 67], source_track_ids=[84])
    c_typo = LyricCue(78000, 78300, "of our memorties are", lang="en", layer_id=2, confidence=0.99, y_center=0.035, bbox=[1011, 15, 1386, 61], source_track_ids=[89])
    assert [c.text for c in dedupe_and_group([c_mem, c_typo], sample_interval_ms=1000)] == [
        "One day you will laugh that all of our memories are"
    ]


def test_share_parallel_english_hook_across_four_layer_amv_with_spanish_translation():
    from lyra_ocr.lyric.grouping import share_solitary_cross_layer_cues

    cues: list[LyricCue] = []
    for idx, (s, e) in enumerate([(10000, 15000), (20000, 25000), (30000, 35000), (40000, 45000), (50000, 55000), (60000, 65000), (70000, 75000), (80000, 85000)]):
        cues.append(LyricCue(s, e, f"日本語ライン{idx}", layer_id=45, lang="ja"))
        cues.append(LyricCue(s, e, f"nihongo rain {idx}", layer_id=47, lang="ja-Latn"))
        cues.append(LyricCue(s, e, f"English line {idx}", layer_id=2, lang="en"))
        cues.append(LyricCue(s, e, f"Linea espanol {idx}", layer_id=3, lang="es"))

    # At 56000..59000, EN + JA-Latn both show the English hook, ES translates it to Spanish,
    # and JA has a back-to-back gap before 60000. JA must inherit exactly one copy.
    cues.extend([
        LyricCue(56000, 59000, "This is our final phase, There's no way to retrace!", layer_id=2, lang="en"),
        LyricCue(56000, 59000, "Esta es nuestra fase final, que nadie puede reemplazar!", layer_id=3, lang="es"),
        LyricCue(56000, 59000, "This is our final phase, There's no way to retrace!", layer_id=47, lang="ja-Latn"),
    ])

    res = share_solitary_cross_layer_cues(cues)
    ja_hooks = [c for c in res if c.layer_id == 45 and "final phase" in c.text]
    assert len(ja_hooks) == 1
    assert "cross_layer_inherited" in ja_hooks[0].qa_flags


def test_consolidate_retains_lockstep_verified_distant_harmony_cues():
    from lyra_ocr.lyric.grouping import consolidate_language_layers

    # Dominant Japanese layer at y=0.81 (12 cues)
    cues = [
        LyricCue(
            start_ms=10000 + i * 5000,
            end_ms=14000 + i * 5000,
            text=f"日本語の歌詞ライン{i}",
            y_center=0.81,
            x_center=0.50,
            layer_id=24,
            lang="ja",
            source_track_ids=[i + 1],
        )
        for i in range(12)
    ]
    # Distant mid-screen verified harmony layer (y=0.60, |Δy|=0.21 > 0.18, n=2 < 10)
    cues.extend([
        LyricCue(
            start_ms=20000,
            end_ms=24000,
            text="（すまし顔の僕ら大切な瞬間が）",
            y_center=0.60,
            x_center=0.50,
            layer_id=16,
            lang="ja",
            qa_flags=["multilingual_lockstep_verified"],
            source_track_ids=[89],
        ),
        LyricCue(
            start_ms=25000,
            end_ms=29000,
            text="（始まりかけていた知らなかったメロディ）",
            y_center=0.60,
            x_center=0.50,
            layer_id=16,
            lang="ja",
            qa_flags=["multilingual_lockstep_verified"],
            source_track_ids=[98],
        ),
        # Unverified overlapping noise at distant y=0.20 must STILL be dropped
        LyricCue(
            start_ms=30000,
            end_ms=34000,
            text="ノイズ字幕",
            y_center=0.20,
            x_center=0.15,
            layer_id=99,
            lang="ja",
            source_track_ids=[999],
        ),
    ])

    res = consolidate_language_layers(cues)
    texts = [c.text for c in res]
    assert "（すまし顔の僕ら大切な瞬間が）" in texts
    assert "（始まりかけていた知らなかったメロディ）" in texts
    assert "ノイズ字幕" not in texts
    # All retained Japanese cues unify into layer_id=24
    assert all(c.layer_id == 24 for c in res)


def test_resolve_simultaneous_preserves_horizontal_dual_vocal_and_merges_stacked_wrap():
    from lyra_ocr.lyric.grouping import resolve_simultaneous_multiline_cues

    # 1. Left lead + right parenthesized harmony at nearly identical Y must BOTH survive
    dual_same_y = [
        LyricCue(
            start_ms=60000,
            end_ms=66000,
            text="Mijikai furezu riffurein shikaketa noni",
            y_center=0.86,
            x_center=0.24,
            bbox=[0, 905, 902, 955],
            layer_id=27,
            lang="ja-Latn",
            source_track_ids=[26],
        ),
        LyricCue(
            start_ms=60000,
            end_ms=66000,
            text="(warai nagara kimi ga namida kobosu shunkan)",
            y_center=0.88,
            x_center=0.75,
            bbox=[979, 925, 1920, 975],
            layer_id=27,
            lang="ja-Latn",
            source_track_ids=[28],
        ),
    ]
    res_dual = resolve_simultaneous_multiline_cues(dual_same_y)
    assert len(res_dual) == 2
    assert res_dual[0].text == "Mijikai furezu riffurein shikaketa noni"
    assert res_dual[1].text == "(warai nagara kimi ga namida kobosu shunkan)"

    # 2. 2-line stacked left wrap (68-76s) + simultaneous right parenthesized harmony (67-76s)
    # must merge ONLY the 2 stacked left lines while preserving the right harmony separately.
    wrap_plus_harmony = [
        LyricCue(
            start_ms=67000,
            end_ms=76000,
            text="(Chúng ta lặng lẽ ngân lên khúc ca ấy)",
            y_center=0.97,
            x_center=0.80,
            bbox=[1150, 1020, 1920, 1070],
            layer_id=31,
            lang="vi",
            source_track_ids=[32],
        ),
        LyricCue(
            start_ms=68000,
            end_ms=76000,
            text="Hòa vào cơn mưa chiều,",
            y_center=0.915,
            x_center=0.15,
            bbox=[0, 965, 576, 1010],
            layer_id=31,
            lang="vi",
            source_track_ids=[37],
        ),
        LyricCue(
            start_ms=68000,
            end_ms=76000,
            text="một giai điệu chẳng thể nhớ tên",
            y_center=0.97,
            x_center=0.19,
            bbox=[0, 1020, 748, 1070],
            layer_id=31,
            lang="vi",
            source_track_ids=[35],
        ),
    ]
    res_wrap = resolve_simultaneous_multiline_cues(wrap_plus_harmony)
    assert len(res_wrap) == 2
    assert res_wrap[0].text == "(Chúng ta lặng lẽ ngân lên khúc ca ấy)"
    assert res_wrap[1].text == "Hòa vào cơn mưa chiều, một giai điệu chẳng thể nhớ tên"


def test_dedupe_merges_same_band_segments_across_concurrent_other_band_voice():
    # Two jittered OCR segments of a mid-screen harmony track (y=0.71, same track_id=87)
    # with a concurrent lead vocal at y=0.97 starting in between them must still merge.
    cues = [
        LyricCue(
            start_ms=151000,
            end_ms=154000,
            text="(Khuon mt binh than ay mot khoanh khac quy gia)",
            y_center=0.71,
            x_center=0.50,
            confidence=0.94,
            layer_id=31,
            lang="vi",
            source_track_ids=[87],
        ),
        LyricCue(
            start_ms=152000,
            end_ms=158000,
            text="Hai ta cùng nhăn nhó nhìn lên trời âm u",
            y_center=0.97,
            x_center=0.50,
            confidence=0.96,
            layer_id=31,
            lang="vi",
            source_track_ids=[90],
        ),
        LyricCue(
            start_ms=155000,
            end_ms=158000,
            text="(Khuon mat binh than ay-mot khoanh khc quy gia)",
            y_center=0.71,
            x_center=0.50,
            confidence=0.95,
            layer_id=31,
            lang="vi",
            source_track_ids=[87],
        ),
    ]
    res = dedupe_and_group(cues, sample_interval_ms=1000)
    assert len(res) == 2
    assert any("Hai ta cùng nhăn nhó" in c.text for c in res)
    assert sum(1 for c in res if "Khuon" in c.text) == 1


def test_share_solitary_english_hook_from_non_en_layer_with_vocal_and_credit_guards():
    import numpy as np
    from lyra_ocr.lyric.grouping import share_solitary_cross_layer_cues

    cues: list[LyricCue] = []
    for idx in range(8):
        s = 10000 + idx * 10000
        e = s + 4000
        cues.append(LyricCue(s, e, f"日本語の歌詞ライン{idx}", layer_id=2, lang="ja"))
        cues.append(LyricCue(s, e, f"nihongo no kashi rain {idx}", layer_id=5, lang="ja-Latn"))
        cues.append(LyricCue(s, e, f"English lyric line {idx}", layer_id=7, lang="en"))

    # 1. Voiced solitary English hook landing in middle ja-Latn layer (55..58s) -> MUST clone to ja & en
    cues.append(LyricCue(55000, 58000, "Hacking to the gate!", layer_id=5, lang="ja-Latn"))
    # 2. Unvoiced English interlude card in ja-Latn layer (65..68s, VAD=0) -> MUST NOT clone
    cues.append(LyricCue(65000, 68000, "Opening Theme Instrumental", layer_id=5, lang="ja-Latn"))
    # 3. Single-word English exclamation in ja-Latn layer (75..77s, VAD=1) -> MUST NOT clone
    cues.append(LyricCue(75000, 77000, "Gate", layer_id=5, lang="ja-Latn"))
    # 4. Translator credit in en layer (45..48s, asr_unvoiced / credit pattern) -> MUST NOT clone
    cues.append(
        LyricCue(
            45000,
            48000,
            "英文翻譯 English:s07091012",
            layer_id=7,
            lang="en",
            qa_flags=["asr_unvoiced"],
        )
    )

    # Vocal profile: voiced 0..60s and 70..90s; silent 60..70s
    vp = np.ones(100 * 20, dtype=np.float32)
    vp[60 * 20 : 70 * 20] = 0.0

    res = share_solitary_cross_layer_cues(cues, vocal_profile=vp)
    hooks = [c for c in res if c.text == "Hacking to the gate!"]
    assert {c.layer_id for c in hooks} == {2, 5, 7}
    assert all(c.lang == "en" for c in hooks if c.layer_id != 5)
    assert len([c for c in res if c.text == "Opening Theme Instrumental"]) == 1
    assert len([c for c in res if c.text == "Gate"]) == 1
    assert len([c for c in res if "English:s07091012" in c.text]) == 1


def test_dedupe_absorbs_karaoke_short_tail_and_cjk_remnant():
    # 1. 2-char exact trailing karaoke syllable ('mu') on same Y-row with X overlap absorbs into line
    c_main = LyricCue(
        228000,
        230000,
        "ima zero wo umu",
        lang="ja-Latn",
        layer_id=58,
        confidence=0.98,
        y_center=0.927,
        bbox=[332, 432, 517, 457],
        source_track_ids=[251],
    )
    c_tail = LyricCue(
        231000,
        233000,
        "mu",
        lang="ja-Latn",
        layer_id=58,
        confidence=0.95,
        y_center=0.927,
        bbox=[496, 436, 550, 457],
        source_track_ids=[271],
    )
    res_tail = dedupe_and_group([c_main, c_tail], sample_interval_ms=1000)
    assert [c.text for c in res_tail] == ["ima zero wo umu"]

    # 2. 1-frame CJK interior remnant with 1-char edge typo ('奇那些重要場') absorbs into full line
    c_zh = LyricCue(
        223000,
        226000,
        "比起創傷帶來的痛苦那些重要場景在那之中的",
        lang="zh",
        layer_id=5,
        confidence=0.97,
        y_center=0.138,
        bbox=[120, 50, 730, 82],
        source_track_ids=[238],
    )
    c_zh_rem = LyricCue(
        227000,
        227300,
        "奇那些重要場",
        lang="zh",
        layer_id=5,
        confidence=0.92,
        y_center=0.138,
        bbox=[300, 50, 520, 82],
        source_track_ids=[242],
    )
    res_zh = dedupe_and_group([c_zh, c_zh_rem], sample_interval_ms=1000)
    assert [c.text for c in res_zh] == ["比起創傷帶來的痛苦那些重要場景在那之中的"]


def test_merge_duplicate_cues_pass_max_gap_preserves_dual_vocal_voice_band():
    from lyra_ocr.config import DEFAULT_GROUPING_THRESHOLDS
    from lyra_ocr.lyric.grouping import _merge_duplicate_cues_pass

    harmony_1 = LyricCue(
        start_ms=1000,
        end_ms=1500,
        text="Quiet harmony phrase",
        lang="en",
        layer_id=1,
        confidence=0.95,
        y_center=0.20,
        bbox=[100, 130, 500, 160],
        source_track_ids=[1],
    )
    lead = LyricCue(
        start_ms=1200,
        end_ms=2600,
        text="Completely different lead vocal line",
        lang="en",
        layer_id=1,
        confidence=0.98,
        y_center=0.80,
        bbox=[100, 560, 700, 595],
        source_track_ids=[2],
    )
    harmony_2 = LyricCue(
        start_ms=1600,
        end_ms=2500,
        text="Quiet harmony phrase",
        lang="en",
        layer_id=1,
        confidence=0.96,
        y_center=0.20,
        bbox=[100, 130, 500, 160],
        source_track_ids=[3],
    )

    merged = _merge_duplicate_cues_pass(
        [harmony_1, lead, harmony_2],
        None,
        DEFAULT_GROUPING_THRESHOLDS,
        max_gap_ms=1000,
    )
    assert len(merged) == 2
    harmony_out = [c for c in merged if c.y_center < 0.5]
    assert len(harmony_out) == 1
    assert harmony_out[0].start_ms == 1000
    assert harmony_out[0].end_ms == 2500
    assert harmony_out[0].source_track_ids == [1, 3]

    # Gap > merge_overlap_gap_ms (500 > 200) still merges across concurrent lead at y=0.80.
    harmony_gap = LyricCue(
        start_ms=2000,
        end_ms=3000,
        text="Quiet harmony phrase",
        lang="en",
        layer_id=1,
        confidence=0.96,
        y_center=0.20,
        bbox=[100, 130, 500, 160],
        source_track_ids=[4],
    )
    merged_gap = _merge_duplicate_cues_pass(
        [
            LyricCue(
                start_ms=1000,
                end_ms=1500,
                text="Quiet harmony phrase",
                lang="en",
                layer_id=1,
                confidence=0.95,
                y_center=0.20,
                bbox=[100, 130, 500, 160],
                source_track_ids=[1],
            ),
            LyricCue(
                start_ms=1200,
                end_ms=2800,
                text="Completely different lead vocal line",
                lang="en",
                layer_id=1,
                confidence=0.98,
                y_center=0.80,
                bbox=[100, 560, 700, 595],
                source_track_ids=[2],
            ),
            harmony_gap,
        ],
        None,
        DEFAULT_GROUPING_THRESHOLDS,
        max_gap_ms=1000,
    )
    assert len(merged_gap) == 2

    # Tight max_gap_ms=50 prevents merging across gap_ms=100.
    unmerged = _merge_duplicate_cues_pass(
        [
            LyricCue(
                start_ms=1000,
                end_ms=1500,
                text="Quiet harmony phrase",
                lang="en",
                layer_id=1,
                confidence=0.95,
                y_center=0.20,
                bbox=[100, 130, 500, 160],
                source_track_ids=[1],
            ),
            LyricCue(
                start_ms=1600,
                end_ms=2500,
                text="Quiet harmony phrase",
                lang="en",
                layer_id=1,
                confidence=0.96,
                y_center=0.20,
                bbox=[100, 130, 500, 160],
                source_track_ids=[3],
            ),
        ],
        None,
        DEFAULT_GROUPING_THRESHOLDS,
        max_gap_ms=50,
    )
    assert len(unmerged) == 2


def test_join_horizontal_same_y_fragments_skips_credit_and_oversized_boxes():
    from lyra_ocr.config import DEFAULT_GROUPING_THRESHOLDS
    from lyra_ocr.lyric.grouping import _join_horizontal_same_y_fragments

    # 1. Credit fragment must not be concatenated with adjacent same-Y cue.
    credit_left = LyricCue(
        start_ms=1000,
        end_ms=3000,
        text="監督: 山田太郎",
        lang="ja",
        layer_id=1,
        confidence=0.98,
        y_center=0.50,
        bbox=[100, 340, 300, 380],
        source_track_ids=[1],
    )
    lyric_right = LyricCue(
        start_ms=1000,
        end_ms=3000,
        text="光の世界へ",
        lang="ja",
        layer_id=1,
        confidence=0.98,
        y_center=0.50,
        bbox=[310, 340, 500, 380],
        source_track_ids=[2],
    )
    res_credit = _join_horizontal_same_y_fragments(
        [credit_left, lyric_right], DEFAULT_GROUPING_THRESHOLDS
    )
    assert len(res_credit) == 2

    # 2. Oversized boxes (h=140 at y_center=0.50 -> inferred frame_h=720, 140 > 0.15*720=108).
    big_left = LyricCue(
        start_ms=1000,
        end_ms=3000,
        text="Hello",
        lang="en",
        layer_id=1,
        confidence=0.98,
        y_center=0.50,
        bbox=[100, 290, 300, 430],
        source_track_ids=[3],
    )
    big_right = LyricCue(
        start_ms=1000,
        end_ms=3000,
        text="World",
        lang="en",
        layer_id=1,
        confidence=0.98,
        y_center=0.50,
        bbox=[315, 290, 515, 430],
        source_track_ids=[4],
    )
    res_big = _join_horizontal_same_y_fragments(
        [big_left, big_right], DEFAULT_GROUPING_THRESHOLDS
    )
    assert len(res_big) == 2


def test_share_solitary_uses_configured_share_min_vocal_ratio():
    import numpy as np
    from lyra_ocr.config import GroupingThresholds
    from lyra_ocr.lyric.grouping import share_solitary_cross_layer_cues

    cues: list[LyricCue] = []
    for idx in range(8):
        s = 5000 + idx * 4000
        e = s + 2500
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語ライン{idx}", layer_id=1, lang="ja"))
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"Dong loi tieng Viet {idx}", layer_id=2, lang="vi"))
    cues.append(LyricCue(start_ms=0, end_ms=2000, text="Fly to the sky", layer_id=1, lang="en"))

    # 2000ms = 40 frames at 50ms hop -> 10 active frames = 0.25 vocal ratio
    vp = np.zeros(1000, dtype=np.float32)
    vp[0:10] = 1.0

    res_allow = share_solitary_cross_layer_cues(
        cues,
        vocal_profile=vp,
        thresholds=GroupingThresholds(share_min_vocal_ratio=0.20),
    )
    assert any(c.layer_id == 2 and c.text == "Fly to the sky" for c in res_allow)

    res_block = share_solitary_cross_layer_cues(
        cues,
        vocal_profile=vp,
        thresholds=GroupingThresholds(share_min_vocal_ratio=0.35),
    )
    assert not any(c.layer_id == 2 and c.text == "Fly to the sky" for c in res_block)


def test_single_frame_max_dur_ms_scales_and_gates_merge():
    from lyra_ocr.config import DEFAULT_GROUPING_THRESHOLDS
    from lyra_ocr.lyric.grouping import (
        _should_merge_duplicate_cue,
        _single_frame_max_dur_ms,
    )

    assert _single_frame_max_dur_ms(0) == 500
    assert _single_frame_max_dur_ms(1000) == 500
    assert _single_frame_max_dur_ms(500) == 300
    assert _single_frame_max_dur_ms(200) == 200

    # 1) same_track_sweep_in: 400ms lead-in cue merges at 1fps (cutoff 500ms) but NOT at 2fps (cutoff 300ms)
    lead_in = LyricCue(
        start_ms=1000,
        end_ms=1400,
        text="hikariga imazo",
        lang="ja-Latn",
        layer_id=1,
        confidence=0.90,
        y_center=0.80,
        bbox=[200, 560, 600, 590],
        source_track_ids=[1],
    )
    full_cue = LyricCue(
        start_ms=1500,
        end_ms=3500,
        text="imazero woumu",
        lang="ja-Latn",
        layer_id=1,
        confidence=0.95,
        y_center=0.80,
        bbox=[200, 560, 600, 590],
        source_track_ids=[1],
    )
    assert not _should_merge_duplicate_cue(
        lead_in, full_cue, None, DEFAULT_GROUPING_THRESHOLDS, sample_interval_ms=500
    )
    assert _should_merge_duplicate_cue(
        lead_in, full_cue, None, DEFAULT_GROUPING_THRESHOLDS, sample_interval_ms=1000
    )

    # 2) is_single_frame crossfade blend (different tracks): 400ms cue merges at 1fps but NOT at 2fps
    fade_a = LyricCue(
        start_ms=1000,
        end_ms=1400,
        text="brightlights abcdefghijk",
        lang="en",
        layer_id=1,
        confidence=0.90,
        y_center=0.80,
        bbox=[200, 560, 600, 590],
        source_track_ids=[1],
    )
    fade_b = LyricCue(
        start_ms=1500,
        end_ms=3500,
        text="brightlights zyxwvutsrqpo",
        lang="en",
        layer_id=1,
        confidence=0.95,
        y_center=0.80,
        bbox=[200, 560, 600, 590],
        source_track_ids=[2],
    )
    assert not _should_merge_duplicate_cue(
        fade_a, fade_b, None, DEFAULT_GROUPING_THRESHOLDS, sample_interval_ms=500
    )
    assert _should_merge_duplicate_cue(
        fade_a, fade_b, None, DEFAULT_GROUPING_THRESHOLDS, sample_interval_ms=1000
    )


def test_bbox_horizontally_contained_scales_padding_with_height():
    from lyra_ocr.lyric.grouping import _bbox_horizontally_contained

    # Small font height: avg_h=8 -> pad=max(4.0, 0.5*8)=4.0 (previously floored at 12.0)
    small_parent = [100, 100, 300, 108]
    assert not _bbox_horizontally_contained([90, 100, 290, 108], small_parent)  # 10px outside
    assert _bbox_horizontally_contained([97, 100, 297, 108], small_parent)  # 3px outside

    # Normal 1080p height: avg_h=30 -> pad=max(4.0, 0.5*30)=15.0
    hd_parent = [100, 900, 500, 930]
    assert _bbox_horizontally_contained([86, 900, 486, 930], hd_parent)  # 14px outside
    assert not _bbox_horizontally_contained([84, 900, 484, 930], hd_parent)  # 16px outside


def test_detect_parallel_bilingual_langs_supports_vietnamese_and_english():
    from lyra_ocr.lyric.layer_consolidation import _detect_parallel_bilingual_langs

    vi_lines = [
        "Ánh nắng sớm nhẹ nhàng rơi trên phố",
        "Tôi bước đi giữa những giấc mơ dài",
        "Gió mùa thu thổi qua hàng cây xanh",
        "Kỷ niệm xưa vẫn còn mãi trong tim",
        "Đêm nay sao trời sáng rực trên cao",
        "Em mỉm cười dưới cơn mưa chiều nay",
        "Con đường về nhà nghe thật bình yên",
        "Chờ đợi ngày mai nắng ấm quay về",
        "Tiếng hát vang vọng khắp góc phố nhỏ",
        "Chúng ta sẽ mãi bên nhau suốt đời",
    ]
    en_lines = [
        "Morning sunlight gently falls on the street",
        "I walk right through these endless dreams",
        "The autumn wind blows past the green trees",
        "Old memories remain deep inside my heart",
        "Tonight the stars shine brightly above us",
        "You smile beneath the afternoon rain today",
        "The road back home feels so calm and quiet",
        "Waiting for tomorrow when warm light returns",
        "A gentle song echoes down the little lane",
        "We will stay together for all of our lives",
    ]
    dom_cues = [
        LyricCue(
            start_ms=i * 3000 + 1000,
            end_ms=i * 3000 + 3500,
            text=txt,
            layer_id=1,
            lang="vi",
            y_center=0.85,
        )
        for i, txt in enumerate(vi_lines)
    ]
    sec_cues = [
        LyricCue(
            start_ms=i * 3000 + 1000,
            end_ms=i * 3000 + 3500,
            text=txt,
            layer_id=2,
            lang="en",
            y_center=0.92,
        )
        for i, txt in enumerate(en_lines)
    ]

    assert _detect_parallel_bilingual_langs(dom_cues, sec_cues, 0.85, 0.92, 0.9) == ("vi", "en")


def test_share_solitary_cross_layer_cues_shares_non_english_hook_preserving_lang():
    import numpy as np
    from lyra_ocr.lang import predict_line_lang
    from lyra_ocr.lyric.layer_consolidation import share_solitary_cross_layer_cues

    hook_es = "Hasta mañana mi amor"
    es_pred = predict_line_lang(hook_es)
    assert es_pred.probs.get("es", 0.0) >= 0.85
    assert len(hook_es.split()) >= 2

    timestamps = [
        (2000, 5000),
        (6000, 9000),
        (10000, 13000),
        (13500, 15000),
        (20000, 23000),
        (24000, 27000),
        (28000, 31000),
        (32000, 35000),
    ]
    voiced = np.ones(1000, dtype=np.float32)

    # Case A: Solitary foreign-language Spanish hook originating inside layer 0 (ja)
    # during a clear gap (15000..20000ms) in layer 1 (vi).
    cues_a: list[LyricCue] = []
    for idx, (s, e) in enumerate(timestamps):
        cues_a.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語ライン{idx}", layer_id=0, lang="ja"))
        cues_a.append(LyricCue(start_ms=s, end_ms=e, text=f"Dòng lời tiếng Việt {idx}", layer_id=1, lang="vi"))
    cues_a.append(LyricCue(start_ms=16600, end_ms=18400, text=hook_es, layer_id=0, lang="ja"))

    res_a = share_solitary_cross_layer_cues(cues_a, vocal_profile=voiced)
    es_cloned = [c for c in res_a if c.layer_id == 1 and c.text == hook_es]
    assert len(es_cloned) == 1
    assert es_cloned[0].lang == "es"
    assert "cross_layer_inherited" in es_cloned[0].qa_flags

    # Case B: Parallel-shared non-English hook rendered by both layer 0 (ja) and
    # layer 2 (ja-Latn) during a clear gap in layer 1 (vi).
    hook_ja = "君の名前を呼んでいる"
    cues_b: list[LyricCue] = []
    for idx, (s, e) in enumerate(timestamps):
        cues_b.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語ライン{idx}", layer_id=0, lang="ja"))
        cues_b.append(LyricCue(start_ms=s, end_ms=e, text=f"Dòng lời tiếng Việt {idx}", layer_id=1, lang="vi"))
        cues_b.append(LyricCue(start_ms=s, end_ms=e, text=f"nihongo rain {idx}", layer_id=2, lang="ja-Latn"))
    cues_b.append(LyricCue(start_ms=16600, end_ms=18400, text=hook_ja, layer_id=0, lang="ja"))
    cues_b.append(LyricCue(start_ms=16600, end_ms=18400, text=hook_ja, layer_id=2, lang="ja-Latn"))

    res_b = share_solitary_cross_layer_cues(cues_b, vocal_profile=voiced)
    ja_cloned = [c for c in res_b if c.layer_id == 1 and c.text == hook_ja]
    assert len(ja_cloned) == 1
    assert ja_cloned[0].lang == "ja"
    assert "cross_layer_inherited" in ja_cloned[0].qa_flags


def test_share_solitary_cross_layer_cues_does_not_clone_normal_non_solitary_translation():
    import numpy as np
    from lyra_ocr.lyric.layer_consolidation import share_solitary_cross_layer_cues

    timestamps = [
        (2000, 5000),
        (6000, 9000),
        (10000, 13000),
        (13500, 15000),
        (20000, 23000),
        (24000, 27000),
        (28000, 31000),
        (32000, 35000),
    ]
    voiced = np.ones(1000, dtype=np.float32)

    # (i) Overlapping different-language translations at the same timestamp.
    cues_overlap: list[LyricCue] = []
    for idx, (s, e) in enumerate(timestamps):
        cues_overlap.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語ライン{idx}", layer_id=0, lang="ja"))
        cues_overlap.append(LyricCue(start_ms=s, end_ms=e, text=f"Dòng lời tiếng Việt {idx}", layer_id=1, lang="vi"))
    cues_overlap.append(LyricCue(start_ms=16600, end_ms=18400, text="君の名前を呼んでいる", layer_id=0, lang="ja"))
    cues_overlap.append(LyricCue(start_ms=16600, end_ms=18400, text="Tôi đang gọi tên bạn", layer_id=1, lang="vi"))

    res_overlap = share_solitary_cross_layer_cues(cues_overlap, vocal_profile=voiced)
    assert not any(c.layer_id == 1 and c.text == "君の名前を呼んでいる" for c in res_overlap)
    assert not any(c.layer_id == 0 and c.text == "Tôi đang gọi tên bạn" for c in res_overlap)
    assert not any("cross_layer_inherited" in c.qa_flags for c in res_overlap)

    # (ii) Normal single-layer ja cue during a gap in vi (not parallel-shared).
    cues_native_gap: list[LyricCue] = []
    for idx, (s, e) in enumerate(timestamps):
        cues_native_gap.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語ライン{idx}", layer_id=0, lang="ja"))
        cues_native_gap.append(LyricCue(start_ms=s, end_ms=e, text=f"Dòng lời tiếng Việt {idx}", layer_id=1, lang="vi"))
    cues_native_gap.append(LyricCue(start_ms=16600, end_ms=18400, text="君の名前を呼んでいる", layer_id=0, lang="ja"))

    res_native_gap = share_solitary_cross_layer_cues(cues_native_gap, vocal_profile=voiced)
    assert not any(c.layer_id == 1 and c.text == "君の名前を呼んでいる" for c in res_native_gap)
    assert not any("cross_layer_inherited" in c.qa_flags for c in res_native_gap)


def test_detect_parallel_bilingual_langs_supports_vi_ja_latn_and_es_vi():
    from lyra_ocr.lyric.layer_consolidation import _detect_parallel_bilingual_langs

    vi_lines = [
        "Ánh nắng sớm nhẹ nhàng rơi trên phố",
        "Tôi bước đi giữa những giấc mơ dài",
        "Gió mùa thu thổi qua hàng cây xanh",
        "Kỷ niệm xưa vẫn còn mãi trong tim",
        "Đêm nay sao trời sáng rực trên cao",
        "Em mỉm cười dưới cơn mưa chiều nay",
        "Con đường về nhà nghe thật bình yên",
        "Chờ đợi ngày mai nắng ấm quay về",
    ]
    ro_lines = [
        "Yoru ni magirete kaze wo kanjite",
        "Kimi no koe ga kikoeru kara",
        "Hikari no saki he hashiridasu yo",
        "Sono te wo tsuyoku nigirishimete",
        "Kawaranai yume wo mitsumete iru",
        "Ashita no sora he habataku tame ni",
        "Namida wo fuite waratte misete",
        "Bokura no mirai ga kagayaku made",
    ]
    es_lines = [
        "Aunque llore ya nada volvera como antes",
        "El futuro contigo siempre sera mejor",
        "Solo quiero olvidar este gran dolor",
        "Nunca voy a olvidar tu dulce voz",
        "Aunque pase el tiempo seguire aqui",
        "Buscando la luz en este mundo gris",
        "Siempre estaras dentro de mi corazon",
        "Hasta que podamos volver a vernos hoy",
    ]

    def _make_cues(lines: list[str], layer_id: int, lang: str, y: float) -> list[LyricCue]:
        return [
            LyricCue(
                start_ms=i * 3000 + 1000,
                end_ms=i * 3000 + 3500,
                text=txt,
                layer_id=layer_id,
                lang=lang,
                y_center=y,
            )
            for i, txt in enumerate(lines)
        ]

    vi_cues = _make_cues(vi_lines, 1, "vi", 0.85)
    ro_cues = _make_cues(ro_lines, 2, "ja-Latn", 0.92)
    es_cues = _make_cues(es_lines, 3, "es", 0.78)

    assert _detect_parallel_bilingual_langs(vi_cues, ro_cues, 0.85, 0.92, 0.9) == ("vi", "ja-Latn")
    assert _detect_parallel_bilingual_langs(es_cues, vi_cues, 0.78, 0.85, 0.9) == ("es", "vi")


def test_share_solitary_cross_layer_cues_guards_pure_kanji_in_ja_layer():
    import numpy as np
    from lyra_ocr.lyric.layer_consolidation import share_solitary_cross_layer_cues

    timestamps = [
        (2000, 5000),
        (6000, 9000),
        (10000, 13000),
        (13500, 15000),
        (20000, 23000),
        (24000, 27000),
        (28000, 31000),
        (32000, 35000),
    ]
    cues: list[LyricCue] = []
    for idx, (s, e) in enumerate(timestamps):
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語ライン{idx}", layer_id=0, lang="ja"))
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"Dòng lời tiếng Việt {idx}", layer_id=1, lang="vi"))
    # Pure-Kanji 4-char Japanese line inside a ja layer is ambiguous with zh and must NOT clone as zh.
    cues.append(LyricCue(start_ms=16600, end_ms=18400, text="約束場所", layer_id=0, lang="ja"))

    voiced = np.ones(1000, dtype=np.float32)
    res = share_solitary_cross_layer_cues(cues, vocal_profile=voiced)
    assert not any(c.layer_id == 1 and c.text == "約束場所" for c in res)
    assert not any("cross_layer_inherited" in c.qa_flags for c in res)


def test_share_solitary_cross_layer_cues_non_latin_and_latin_rejection_guards():
    import numpy as np
    from lyra_ocr.config import GroupingThresholds
    from lyra_ocr.lang import predict_line_lang
    from lyra_ocr.lyric.layer_consolidation import share_solitary_cross_layer_cues

    timestamps = [
        (2000, 5000),
        (6000, 9000),
        (10000, 13000),
        (13500, 15000),
        (20000, 23000),
        (24000, 27000),
        (28000, 31000),
        (32000, 35000),
    ]
    voiced = np.ones(1000, dtype=np.float32)
    unvoiced = np.zeros(1000, dtype=np.float32)

    def _two_layers() -> list[LyricCue]:
        out: list[LyricCue] = []
        for idx, (s, e) in enumerate(timestamps):
            out.append(LyricCue(start_ms=s, end_ms=e, text=f"Dòng lời tiếng Việt {idx}", layer_id=0, lang="vi"))
            out.append(LyricCue(start_ms=s, end_ms=e, text=f"English lyric line {idx}", layer_id=1, lang="en"))
        return out

    # 1. Non-Latin foreign hook (ja with Kana >= 4 chars) in vi layer -> cloned to en with lang="ja"
    cues_ja_ok = _two_layers() + [
        LyricCue(start_ms=16600, end_ms=18400, text="君の名は", layer_id=0, lang="vi"),
    ]
    res_ja_ok = share_solitary_cross_layer_cues(cues_ja_ok, vocal_profile=voiced)
    ja_cloned = [c for c in res_ja_ok if c.layer_id == 1 and c.text == "君の名は"]
    assert len(ja_cloned) == 1
    assert ja_cloned[0].lang == "ja"
    assert "cross_layer_inherited" in ja_cloned[0].qa_flags

    # 2. Short < 4-char CJK hook in vi layer -> rejected
    cues_cjk_short = _two_layers() + [
        LyricCue(start_ms=16600, end_ms=18400, text="夢愛", layer_id=0, lang="vi"),
    ]
    res_cjk_short = share_solitary_cross_layer_cues(cues_cjk_short, vocal_profile=voiced)
    assert not any(c.layer_id == 1 and c.text == "夢愛" for c in res_cjk_short)

    # 3. Single-word accented Latin foreign hook in vi layer -> rejected (< 2 words)
    cues_one_word = _two_layers() + [
        LyricCue(start_ms=16600, end_ms=18400, text="Mañana", layer_id=0, lang="vi"),
    ]
    res_one_word = share_solitary_cross_layer_cues(cues_one_word, vocal_profile=voiced)
    assert not any(c.layer_id == 1 and c.text == "Mañana" for c in res_one_word)

    # 4. Low-probability Latin foreign hook (below configured threshold) -> rejected
    es_low = "yo te amo"
    assert predict_line_lang(es_low).probs.get("es", 0.0) < 0.95
    cues_low_prob = _two_layers() + [
        LyricCue(start_ms=16600, end_ms=18400, text=es_low, layer_id=0, lang="vi"),
    ]
    res_low_prob = share_solitary_cross_layer_cues(
        cues_low_prob,
        vocal_profile=voiced,
        thresholds=GroupingThresholds(share_non_en_layer_min_en_prob=0.95),
    )
    assert not any(c.layer_id == 1 and c.text == es_low for c in res_low_prob)

    # 5. Unvoiced Latin foreign hook -> rejected
    cues_unvoiced = _two_layers() + [
        LyricCue(start_ms=16600, end_ms=18400, text="Hasta mañana mi amor", layer_id=0, lang="vi"),
    ]
    res_unvoiced = share_solitary_cross_layer_cues(cues_unvoiced, vocal_profile=unvoiced)
    assert not any(c.layer_id == 1 and c.text == "Hasta mañana mi amor" for c in res_unvoiced)
