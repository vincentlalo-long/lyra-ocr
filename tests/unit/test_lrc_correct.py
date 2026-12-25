import pytest
from lyra_ocr.lyric.models import CorrectionConfig
from lyra_ocr.lyric.correct import correct_text


def test_correct_text_none():
    track = {
        "features": {"dominant_text": "RAW TEXT"},
        "occurrences": [
            {"text_norm": "RAW TEXT", "confidence": 0.8},
            {"text_norm": "BETTER TEXT", "confidence": 0.99},
        ],
    }
    cfg = CorrectionConfig(method="none")
    final, raw, info = correct_text(track, [track], cfg)
    assert final == "RAW TEXT"
    assert raw == "RAW TEXT"
    assert info.method == "none"
    assert not info.changed


def test_correct_text_consensus():
    track = {
        "features": {"dominant_text": "I FEEL THE NIGHT EXPLODE"},
        "occurrences": [
            {"text_norm": "I FEEL THE NIGHT EXPL0DE", "confidence": 0.9},
            {"text_norm": "I FEEL THE NIGHT EXPLODE", "confidence": 0.98},
            {"text_norm": "I FEEL THE NIGHT EXPLODE", "confidence": 0.97},
            {"text_norm": "I FEEL THE NIGHT EXPLODE", "confidence": 0.99},
        ],
    }
    cfg = CorrectionConfig(method="consensus")
    final, raw, info = correct_text(track, [track], cfg)
    assert final == "I FEEL THE NIGHT EXPLODE"
    assert info.method == "consensus"


def test_correct_text_dictionary_corpus():
    # Vocab contains "NIGHT" 5 times across tracks
    all_tracks = [
        {"features": {"dominant_text": "I FEEL THE NIGHT EXPLODE"}},
        {"features": {"dominant_text": "DARK NIGHT IN THE CITY"}},
        {"features": {"dominant_text": "GOOD NIGHT MY LOVE"}},
        {"features": {"dominant_text": "ONE MORE NIGHT"}},
        {"features": {"dominant_text": "STARRY NIGHT"}},
    ]
    # Current track has typo "NIGTT" (len 5, edit dist 1 to NIGHT)
    track = {
        "features": {"dominant_text": "THE NIGTT IS YOUNG"},
        "occurrences": [
            {"text_norm": "THE NIGTT IS YOUNG", "confidence": 0.95},
        ],
    }
    cfg = CorrectionConfig(method="dictionary", min_vocab_freq=2)
    final, raw, info = correct_text(track, all_tracks, cfg)
    assert "NIGHT" in final
    assert "NIGTT" not in final
    assert info.changed is True


def test_correct_text_preserves_rare_proper_nouns():
    all_tracks = [
        {"features": {"dominant_text": "Hello world"}},
    ]
    track = {
        "features": {"dominant_text": "Xerath"},
        "occurrences": [{"text_norm": "Xerath", "confidence": 0.95}],
    }
    cfg = CorrectionConfig(method="dictionary")
    final, raw, info = correct_text(track, all_tracks, cfg)
    # Should not be changed because no strong candidate in vocab
    assert final == "Xerath"


def test_correct_text_recovers_ocr_digit_substitution():
    all_tracks = [
        {"features": {"dominant_text": "I FEEL THE NIGHT EXPLODE"}},
        {"features": {"dominant_text": "EXPLODE INTO THE NIGHT"}},
        {"features": {"dominant_text": "DON'T EXPLODE"}},
        {"features": {"dominant_text": "HEARTS EXPLODE"}},
    ]
    track = {
        "features": {"dominant_text": "I FEEL THE NIGHT EXPL0DE"},
        "occurrences": [{"text_norm": "I FEEL THE NIGHT EXPL0DE", "confidence": 0.9}],
    }
    cfg = CorrectionConfig(method="dictionary", min_vocab_freq=2)
    final, raw, info = correct_text(track, all_tracks, cfg)
    assert "EXPLODE" in final
    assert "EXPL0DE" not in final
    assert info.changed is True
    assert "EXPL0DE" in info.diff and "EXPLODE" in info.diff


def test_build_corpus_vocab_ignores_rejected_and_non_lyric():
    from lyra_ocr.lyric.correct import build_corpus_vocab

    tracks = [
        {
            "label": "non_lyric",
            "decision": "reject",
            "features": {"dominant_text": "SUBSCRIBE TO CHANNEL"},
        },
        {
            "label": "lyric",
            "decision": "accept",
            "features": {"dominant_text": "SINGING IN THE RAIN"},
        },
    ]
    vocab = build_corpus_vocab(tracks)
    assert "subscribe" not in vocab
    assert "singing" in vocab


def test_build_corpus_vocab_respects_human_labels():
    from lyra_ocr.lyric.correct import build_corpus_vocab

    tracks = [
        {
            "track_id": "1",
            "label": "lyric",
            "decision": "accept",
            "features": {"dominant_text": "BAD WATERMARK"},
        },
        {
            "track_id": "2",
            "label": "lyric",
            "decision": "accept",
            "features": {"dominant_text": "GENUINE LYRICS"},
        },
    ]
    human_labels = {
        "1": {"decision": "reject", "human_label": "non_lyric"},
    }
    vocab = build_corpus_vocab(tracks, human_labels=human_labels)
    assert "watermark" not in vocab
    assert "bad" not in vocab
    assert "genuine" in vocab


def test_correct_text_protects_ordinals_and_short_codes():
    all_tracks = [
        {"features": {"dominant_text": "FIRST TIME IN THE CITY"}},
        {"features": {"dominant_text": "SECOND TIME AROUND"}},
    ]
    track = {
        "features": {"dominant_text": "THE 1st AND 2nd IN 3D AND 4K FROM THE 90s"},
        "occurrences": [
            {"text_norm": "THE 1st AND 2nd IN 3D AND 4K FROM THE 90s", "confidence": 0.95}
        ],
    }
    cfg = CorrectionConfig(method="dictionary")
    final, raw, info = correct_text(track, all_tracks, cfg)
    assert "1st" in final
    assert "2nd" in final
    assert "3D" in final
    assert "4K" in final
    assert "90s" in final


def test_repair_text_splits_merged_words_and_fixes_ocr_chars():
    from lyra_ocr.lyric.text_repair import repair_text

    text = repair_text("Iwalk in like thunder, nothinginmy way")
    assert text == "I walk in like thunder, nothing in my way"

    for bad, good in [
        ("oniy", "only"),
        ("lhis", "this"),
        ("worid", "world"),
        ("timp", "time"),
        ("trom", "from"),
    ]:
        assert repair_text(bad) == good


def test_repair_text_protects_names_codes_urls_and_cjk():
    from lyra_ocr.lyric.text_repair import repair_text, text_quality

    text = "Xerath 1st 2nd 3D 4K 90s https://example.com/oniy 世界"
    assert repair_text(text) == text
    # Accented Latin (e.g. Vietnamese) must also be preserved untouched.
    vi = "Em ơi có biết oniy"
    assert repair_text(vi) == vi
    assert text_quality(vi) == 1.0


def test_repair_text_is_idempotent():
    from lyra_ocr.lyric.text_repair import repair_text

    once = repair_text("Iwalk in like thunder, nothinginmy way")
    assert repair_text(once) == once


def test_text_quality_separates_readable_from_garbage():
    from lyra_ocr.lyric.text_repair import text_quality

    assert text_quality("I walk in like thunder, nothing in my way") > 0.9
    assert text_quality("W.ihnit. warchme nowand") < 0.55
    assert text_quality("Myheartdoessomeihngstrange") < 0.4


def test_correct_text_repairs_concatenations_with_nlp():
    track = {
        "features": {"dominant_text": "Iwalk in like thunder, nothinginmy way"},
        "occurrences": [
            {"text_norm": "Iwalk in like thunder, nothinginmy way", "confidence": 0.96}
        ],
    }
    cfg = CorrectionConfig(method="dictionary", enable_nlp_on_primary=True)
    final, raw, info = correct_text(track, [], cfg)
    assert final == "I walk in like thunder, nothing in my way"
    assert raw == "Iwalk in like thunder, nothinginmy way"
    assert info.changed is True


def test_correct_text_selects_spaced_variant_over_repeated_merge():
    merged = "Myheartdoessomeihngstrange"
    good = "My heart does something strange"
    track = {
        "features": {"dominant_text": merged},
        "occurrences": [
            {"text_norm": merged, "confidence": 0.99},
            {"text_norm": merged, "confidence": 0.99},
            {"text_norm": good, "confidence": 0.80},
        ],
    }
    cfg = CorrectionConfig(method="consensus")
    final, raw, info = correct_text(track, [], cfg)
    assert final == good
    assert raw == merged


def test_consensus_method_does_not_apply_nlp_repair():
    track = {
        "features": {"dominant_text": "Iwalk in like thunder"},
        "occurrences": [{"text_norm": "Iwalk in like thunder", "confidence": 0.95}],
    }
    final, raw, info = correct_text(track, [], CorrectionConfig(method="consensus"))
    assert final == "Iwalk in like thunder"
    assert info.method == "consensus"


def test_correct_text_protects_romaji_from_english_nlp_repair():
    track = {
        "features": {
            "dominant_text": "nageku uta mo kikoe nai yo",
            "lang": "ja-Latn",
        },
        "occurrences": [{"text_norm": "nageku uta mo kikoe nai yo", "confidence": 0.95}],
    }
    cfg = CorrectionConfig(method="dictionary", enable_nlp=True)
    final, raw, info = correct_text(track, [], cfg)
    assert final == "nageku uta mo kikoe nai yo"


def test_correct_text_scopes_occurrences_to_segment_time_window():
    seg0 = {
        "segment_id": 0,
        "start_ms": 31000,
        "end_ms": 31000,
        "text": "toki no naka de",
        "confidence": 0.90,
        "num_occurrences": 1,
    }
    seg1 = {
        "segment_id": 1,
        "start_ms": 32000,
        "end_ms": 43000,
        "text": "Zankoku ni sugi yuku toki no naka de",
        "confidence": 0.96,
        "num_occurrences": 12,
    }
    occurrences = [{"timestamp_ms": 31000, "text_norm": "toki no naka de", "confidence": 0.90}]
    for i in range(12):
        occurrences.append(
            {
                "timestamp_ms": 32000 + i * 1000,
                "text_norm": "Zankoku ni sugi yuku toki no naka de",
                "confidence": 0.96,
            }
        )
    track = {
        "track_id": 1,
        "features": {"dominant_text": "Zankoku ni sugi yuku toki no naka de", "lang": "ja-Latn"},
        "segments": [seg0, seg1],
        "occurrences": occurrences,
    }
    cfg = CorrectionConfig(method="consensus")
    final, raw, info = correct_text(track, [track], cfg, segment=seg0)
    assert final == "toki no naka de"


def test_consolidate_track_segments_absorbs_1frame_fade_and_crossfade():
    from lyra_ocr.lyric.select import consolidate_track_segments

    segments = [
        # 1-occurrence prefix fade-in within 1500ms of dominant segment
        {
            "segment_id": 0,
            "start_ms": 31000,
            "end_ms": 31000,
            "text": "toki no naka de",
            "confidence": 0.85,
            "num_occurrences": 1,
        },
        # Dominant segment
        {
            "segment_id": 1,
            "start_ms": 32000,
            "end_ms": 43000,
            "text": "Zankoku ni sugi yuku toki no naka de",
            "confidence": 0.96,
            "num_occurrences": 12,
        },
        # 1-occurrence cross-fade suffix within 1500ms of dominant segment (>=10 shared chars)
        {
            "segment_id": 2,
            "start_ms": 43800,
            "end_ms": 43800,
            "text": "Zankoku ni sugi yuku xyz",
            "confidence": 0.80,
            "num_occurrences": 1,
        },
        # Distinct 1-occurrence segment (>1500ms away and unrelated) must NOT be absorbed
        {
            "segment_id": 3,
            "start_ms": 47000,
            "end_ms": 47000,
            "text": "Completely separate line",
            "confidence": 0.92,
            "num_occurrences": 1,
        },
    ]
    consolidated = consolidate_track_segments(segments)
    assert len(consolidated) == 2
    assert consolidated[0]["text"] == "Zankoku ni sugi yuku toki no naka de"
    assert consolidated[0]["start_ms"] == 31000
    assert consolidated[0]["end_ms"] == 43800
    assert consolidated[0]["num_occurrences"] == 14
    assert consolidated[1]["text"] == "Completely separate line"


def test_correct_text_und_latn_skips_english_symspell_and_english_medoid_bias():
    track = {
        "track_id": 1,
        "features": {"lang": "und-Latn", "dominant_text": "Palayo sa mundo"},
        "occurrences": [
            {"text_norm": "Palayo sa mundo", "confidence": 0.91},
            {"text_norm": "Palayo sa mundo", "confidence": 0.90},
            {"text_norm": "Play so mound", "confidence": 0.88},  # English-looking OCR glitch
        ],
    }
    text, _raw, _info = correct_text(track, [track], CorrectionConfig(method="dictionary", enable_nlp=True))
    assert text == "Palayo sa mundo"

    # Even in a 1-vs-1 competition with higher-confidence non-English text, an accidental
    # English-word OCR glitch must NOT outscore the non-English variant via English lexicon bias.
    tied_track = {
        "track_id": 2,
        "features": {"lang": "und-Latn"},
        "occurrences": [
            {"text_norm": "Palayo sa mundo", "confidence": 0.92},
            {"text_norm": "Play so mound", "confidence": 0.88},
        ],
    }
    tied_text, _raw2, _info2 = correct_text(
        tied_track, [tied_track], CorrectionConfig(method="dictionary", enable_nlp=True)
    )
    assert tied_text == "Palayo sa mundo"

    # English SymSpell split/spell repair must NOT mutate non-English tokens in und-Latn
    merged_track = {
        "track_id": 3,
        "features": {"lang": "und-Latn", "dominant_text": "oniy palayo"},
        "occurrences": [
            {"text_norm": "oniy palayo", "confidence": 0.95},
        ],
    }
    merged_text, _raw3, _info3 = correct_text(
        merged_track, [merged_track], CorrectionConfig(method="dictionary", enable_nlp=True)
    )
    assert merged_text == "oniy palayo"


def test_select_cues_und_latn_bypasses_english_oov_gate():
    from lyra_ocr.lyric.select import select_cues

    tracks = [
        {
            "track_id": 10,
            "start_ms": 1000,
            "end_ms": 4000,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.91,
            "features": {
                "dominant_text": "Palayo sa mundo nang hindi nalalaman",
                "lang": "und-Latn",
                "layer_id": 1,
                "layer_kind": "sparse",
            },
            "segments": [
                {
                    "segment_id": 0,
                    "start_ms": 1000,
                    "end_ms": 4000,
                    "text": "Palayo sa mundo nang hindi nalalaman",
                    "confidence": 0.91,
                }
            ],
        },
        {
            # Hard OCR confidence floor (< 0.55) must still gate catastrophically low-conf lines
            "track_id": 11,
            "start_ms": 5000,
            "end_ms": 8000,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.40,
            "features": {
                "dominant_text": "Aku ingin selalu bersama",
                "lang": "und-Latn",
                "layer_id": 1,
                "layer_kind": "sparse",
            },
            "segments": [
                {
                    "segment_id": 0,
                    "start_ms": 5000,
                    "end_ms": 8000,
                    "text": "Aku ingin selalu bersama",
                    "confidence": 0.40,
                }
            ],
        },
    ]

    cues, skipped = select_cues(tracks, human_labels={}, include_review=False)
    assert [c.source_track_ids[0] for c in cues] == [10]
    assert cues[0].lang == "und-Latn"
    assert cues[0].text == "Palayo sa mundo nang hindi nalalaman"
    assert len(skipped) == 1
    assert skipped[0]["track_id"] == 11
    assert skipped[0]["reason"] == "low_ocr_confidence"


def test_correct_text_none_does_not_swap_to_higher_conf_variant():
    track = {
        "features": {"dominant_text": "I love you", "avg_confidence": 0.85},
        "occurrences": [{"text_norm": "I lose you", "confidence": 0.99}],
    }
    text, raw, info = correct_text(track, [track], CorrectionConfig(method="none"))
    assert text == "I love you" and raw == "I love you" and info.changed is False


def test_correct_text_does_not_levenshtein_mutate_vietnamese():
    tr1 = {
        "features": {"dominant_text": "người trong tình đêm", "lang": "vi"},
        "occurrences": [{"text_norm": "người trong tình đêm", "confidence": 0.9}],
    }
    tr2 = {
        "features": {"dominant_text": "ngược dòng tĩnh đời", "lang": "vi"},
        "occurrences": [{"text_norm": "ngược dòng tĩnh đời", "confidence": 0.9}],
    }
    text, _, _ = correct_text(tr2, [tr1, tr1, tr1, tr1, tr2], CorrectionConfig(method="dictionary"))
    assert text == "ngược dòng tĩnh đời"


def test_correct_text_disables_symspell_on_primary_en_enables_on_secondary_en():
    tr = {
        "features": {"dominant_text": "goin rourd town", "lang": "en"},
        "occurrences": [{"text_norm": "goin rourd town", "confidence": 0.9}],
    }
    t_prim, _, _ = correct_text(tr, [tr], CorrectionConfig(method="dictionary"), is_primary_sung_lang=True)
    t_sec, _, _ = correct_text(tr, [tr], CorrectionConfig(method="dictionary"), is_primary_sung_lang=False)
    assert t_prim == "goin rourd town"
    assert "round" in t_sec


def test_correct_text_filters_occurrences_by_time_span_when_segment_id_is_none():
    seg = {
        "segment_id": None,
        "start_ms": 1000,
        "end_ms": 3000,
        "text": "first line",
        "confidence": 0.80,
    }
    track = {
        "track_id": 5,
        "features": {"dominant_text": "second line", "lang": "en"},
        "occurrences": [
            {"segment_id": 0, "timestamp_ms": 2000, "text_norm": "first line", "confidence": 0.85},
            {"segment_id": 1, "timestamp_ms": 5000, "text_norm": "second line", "confidence": 0.99},
            {"segment_id": 1, "timestamp_ms": 6000, "text_norm": "second line", "confidence": 0.99},
        ],
    }
    text, raw, _ = correct_text(track, [track], CorrectionConfig(method="consensus"), segment=seg)
    assert text == "first line"
    assert raw == "first line"


def test_consensus_does_not_pick_rare_truncated_fade_over_majority_full_line():
    full = "Solo buscamos la fuerza para que ese milagro brille en este mundo"
    truncated = "fuerza para que ese milagro brille en este mundo"
    track = {
        "track_id": 145,
        "features": {"dominant_text": full, "lang": "es"},
        "segments": [{"segment_id": 0, "start_ms": 137000, "end_ms": 143000, "text": full, "confidence": 0.9967}],
        "occurrences": [
            {"timestamp_ms": 137000 + i * 1000, "text_norm": full, "confidence": 0.998}
            for i in range(6)
        ]
        + [{"timestamp_ms": 143000, "text_norm": truncated, "confidence": 0.9994}],
    }
    text, _, _ = correct_text(track, [track], CorrectionConfig(method="consensus"), segment=track["segments"][0])
    assert text == full


def test_sliding_karaoke_stitching_recovers_missing_head_and_ignores_static_subtitles():
    # 1. Within-track sliding window: head vanishes before tail finishes appearing
    tr_slide = {
        "track_id": 29,
        "start_ms": 28000,
        "end_ms": 31000,
        "label": "lyric",
        "decision": "accept",
        "features": {"dominant_text": "enten kachikan wo ima", "lang": "ja-Latn"},
        "segments": [{"segment_id": 0, "start_ms": 28000, "end_ms": 31000, "text": "enten kachikan wo ima", "confidence": 0.98}],
        "occurrences": [
            {"timestamp_ms": 28000, "bbox": [287, 430, 496, 460], "text_norm": "mugen enten kachikano", "confidence": 0.93},
            {"timestamp_ms": 29000, "bbox": [351, 430, 563, 460], "text_norm": "enten kachikan wo ima", "confidence": 0.99},
            {"timestamp_ms": 30000, "bbox": [388, 430, 566, 460], "text_norm": "n kachikan wo ima", "confidence": 0.98},
            {"timestamp_ms": 31000, "bbox": [402, 430, 565, 460], "text_norm": "kachikan wo ima", "confidence": 0.99},
        ],
    }
    stitched, _, _ = correct_text(
        tr_slide, [tr_slide], CorrectionConfig(method="consensus"), segment=tr_slide["segments"][0], frame_height=480
    )
    assert stitched == "mugen enten kachikan wo ima"

    # method='none' must stay untouched
    raw_only, _, _ = correct_text(
        tr_slide, [tr_slide], CorrectionConfig(method="none"), segment=tr_slide["segments"][0], frame_height=480
    )
    assert raw_only == "enten kachikan wo ima"

    # 2. Space & ASCII cleanliness preserved inside shared anchor ('hikari ga' over 'riga')
    tr_space = {
        "track_id": 106,
        "start_ms": 78000,
        "end_ms": 81000,
        "label": "lyric",
        "decision": "accept",
        "features": {"dominant_text": "riga ima zero wo umu", "lang": "ja-Latn"},
        "segments": [{"segment_id": 0, "start_ms": 78000, "end_ms": 81000, "text": "riga ima zero wo umu", "confidence": 0.99}],
        "occurrences": [
            {"timestamp_ms": 78000, "bbox": [300, 430, 513, 460], "text_norm": "hikari ga ima zero wo", "confidence": 0.99},
            {"timestamp_ms": 79000, "bbox": [340, 430, 551, 460], "text_norm": "riga ima zero wo umu", "confidence": 0.99},
            {"timestamp_ms": 80000, "bbox": [398, 430, 550, 460], "text_norm": "ma zero wo umu", "confidence": 0.98},
            {"timestamp_ms": 81000, "bbox": [477, 430, 551, 460], "text_norm": "wo umu", "confidence": 0.94},
        ],
    }
    stitched_sp, _, _ = correct_text(
        tr_space, [tr_space], CorrectionConfig(method="consensus"), segment=tr_space["segments"][0], frame_height=480
    )
    assert stitched_sp == "hikari ga ima zero wo umu"

    # 3. Preceding non-accepted overlay opening-half track stitches into sliding lyric track
    tr_prev_overlay = {
        "track_id": 199,
        "start_ms": 169000,
        "end_ms": 169000,
        "label": "non_lyric",
        "decision": "reject",
        "features": {"dominant_text": "There is no god", "lang": "en"},
        "occurrences": [
            {"timestamp_ms": 169000, "bbox": [247, 430, 399, 460], "text_norm": "There is no god", "confidence": 0.98},
        ],
    }
    tr_main = {
        "track_id": 200,
        "start_ms": 170000,
        "end_ms": 174000,
        "label": "lyric",
        "decision": "accept",
        "features": {"dominant_text": "is no god Wonderful new world", "lang": "ja-Latn"},
        "segments": [{"segment_id": 0, "start_ms": 170000, "end_ms": 174000, "text": "is no god Wonderful new world", "confidence": 0.99}],
        "occurrences": [
            {"timestamp_ms": 170000, "bbox": [310, 430, 608, 460], "text_norm": "is no god Wonderful new world", "confidence": 0.99},
            {"timestamp_ms": 171000, "bbox": [355, 430, 608, 460], "text_norm": "god Wonderful new world", "confidence": 0.99},
            {"timestamp_ms": 172000, "bbox": [395, 430, 607, 460], "text_norm": "Wonderful new world", "confidence": 0.99},
            {"timestamp_ms": 173000, "bbox": [500, 430, 607, 460], "text_norm": "new world", "confidence": 0.99},
        ],
    }
    stitched_cross, _, _ = correct_text(
        tr_main, [tr_prev_overlay, tr_main], CorrectionConfig(method="consensus"), segment=tr_main["segments"][0], frame_height=480
    )
    assert stitched_cross == "There is no god Wonderful new world"

    # 4. Negative check: static subtitle with a single 1-frame wipe-out (n_retreat=1) NEVER triggers stitching
    tr_static = {
        "track_id": 500,
        "start_ms": 10000,
        "end_ms": 15000,
        "label": "lyric",
        "decision": "accept",
        "features": {"dominant_text": "Walking through the night", "lang": "en"},
        "segments": [{"segment_id": 0, "start_ms": 10000, "end_ms": 15000, "text": "Walking through the night", "confidence": 0.98}],
        "occurrences": [
            {"timestamp_ms": 10000, "bbox": [200, 430, 600, 460], "text_norm": "Noise prefix Walking through the night", "confidence": 0.90},
            {"timestamp_ms": 11000, "bbox": [200, 430, 600, 460], "text_norm": "Walking through the night", "confidence": 0.99},
            {"timestamp_ms": 12000, "bbox": [200, 430, 600, 460], "text_norm": "Walking through the night", "confidence": 0.99},
            {"timestamp_ms": 13000, "bbox": [200, 430, 600, 460], "text_norm": "Walking through the night", "confidence": 0.99},
            {"timestamp_ms": 14000, "bbox": [350, 430, 600, 460], "text_norm": "through the night", "confidence": 0.96},
        ],
    }
    static_out, _, _ = correct_text(
        tr_static, [tr_static], CorrectionConfig(method="consensus"), segment=tr_static["segments"][0], frame_height=480
    )
    assert static_out == "Walking through the night"


def test_sliding_karaoke_adversarial_guards_from_review():
    from lyra_ocr.lyric.correct import _stitch_sliding_text_pair, _strip_trailing_staff_credit

    # 1. confidence=0.0 must be rejected (not treated as 1.0 via `or 1.0`)
    tr_zero_conf = {
        "track_id": 601,
        "start_ms": 10000,
        "end_ms": 13000,
        "label": "lyric",
        "decision": "accept",
        "features": {"dominant_text": "enten kachikan wo ima", "lang": "ja-Latn"},
        "segments": [{"segment_id": 0, "start_ms": 10000, "end_ms": 13000, "text": "enten kachikan wo ima", "confidence": 0.98}],
        "occurrences": [
            {"timestamp_ms": 10000, "bbox": [240, 430, 496, 460], "text_norm": "GARBAGE enten kachikan", "confidence": 0.0},
            {"timestamp_ms": 11000, "bbox": [351, 430, 563, 460], "text_norm": "enten kachikan wo ima", "confidence": 0.99},
            {"timestamp_ms": 12000, "bbox": [395, 430, 565, 460], "text_norm": "kachikan wo ima", "confidence": 0.99},
            {"timestamp_ms": 13000, "bbox": [450, 430, 565, 460], "text_norm": "wo ima", "confidence": 0.99},
        ],
    }
    out_zero, _, _ = correct_text(
        tr_zero_conf, [tr_zero_conf], CorrectionConfig(method="dictionary"), segment=tr_zero_conf["segments"][0], frame_height=480
    )
    assert out_zero == "enten kachikan wo ima"

    # 2. Oscillating static flicker & 2fps static plateau + wipe-out must NEVER corrupt medoid
    tr_osc = {
        "track_id": 602,
        "start_ms": 10000,
        "end_ms": 13000,
        "label": "lyric",
        "decision": "accept",
        "features": {"dominant_text": "Walking through the night", "lang": "en"},
        "segments": [{"segment_id": 0, "start_ms": 10000, "end_ms": 13000, "text": "Walking through the night", "confidence": 0.98}],
        "occurrences": [
            {"timestamp_ms": 10000, "bbox": [180, 430, 600, 460], "text_norm": "Noise Walking through the night", "confidence": 0.95},
            {"timestamp_ms": 11000, "bbox": [220, 430, 600, 460], "text_norm": "Walking through the night", "confidence": 0.99},
            {"timestamp_ms": 12000, "bbox": [180, 430, 600, 460], "text_norm": "Walking through the night", "confidence": 0.99},
            {"timestamp_ms": 13000, "bbox": [220, 430, 600, 460], "text_norm": "through the night", "confidence": 0.99},
        ],
    }
    out_osc, _, _ = correct_text(
        tr_osc, [tr_osc], CorrectionConfig(method="consensus"), segment=tr_osc["segments"][0], frame_height=480
    )
    assert out_osc == "Walking through the night"

    tr_2fps_wipe = {
        "track_id": 603,
        "start_ms": 10000,
        "end_ms": 12500,
        "label": "lyric",
        "decision": "accept",
        "features": {"dominant_text": "Walking through the night", "lang": "en"},
        "segments": [{"segment_id": 0, "start_ms": 10000, "end_ms": 12500, "text": "Walking through the night", "confidence": 0.98}],
        "occurrences": [
            {"timestamp_ms": 10000, "bbox": [200, 430, 600, 460], "text_norm": "Glitch Walking through the night", "confidence": 0.95},
            {"timestamp_ms": 10500, "bbox": [200, 430, 600, 460], "text_norm": "Walking through the night", "confidence": 0.99},
            {"timestamp_ms": 11000, "bbox": [200, 430, 600, 460], "text_norm": "Walking through the night", "confidence": 0.99},
            {"timestamp_ms": 11500, "bbox": [200, 430, 600, 460], "text_norm": "Walking through the night", "confidence": 0.99},
            {"timestamp_ms": 12000, "bbox": [320, 430, 600, 460], "text_norm": "through the night", "confidence": 0.98},
            {"timestamp_ms": 12500, "bbox": [440, 430, 600, 460], "text_norm": "the night", "confidence": 0.98},
        ],
    }
    out_2fps, _, _ = correct_text(
        tr_2fps_wipe, [tr_2fps_wipe], CorrectionConfig(method="consensus"), segment=tr_2fps_wipe["segments"][0], frame_height=480, sample_interval_ms=500
    )
    assert out_2fps == "Walking through the night"

    # 3. Korean Hangul must NOT decompose into Jamo; Japanese Kana dakuten must NOT fold
    #    (preserves voiced 'が' instead of overwriting with 'か');
    #    Vietnamese/Spanish diacritics must be preserved (never stripped as glitches).
    assert _stitch_sliding_text_pair("우리 사랑", "사람이야", lang="ko") is None
    assert _stitch_sliding_text_pair("光が今ゼロを生む", "か今ゼロを生む世界", lang="ja") == "光が今ゼロを生む世界"
    assert _stitch_sliding_text_pair("Đêm nay ánh trăng sáng", "anh trang sang qua khung cửa", lang="vi") == "Đêm nay ánh trăng sáng qua khung cửa"
    assert _stitch_sliding_text_pair("En mi corazón siempre", "corazon siempre estarás", lang="es") == "En mi corazón siempre estarás"

    # 4. English lyrics with colons must not be truncated by CJK trailing-credit stripper
    assert _strip_trailing_staff_credit("She softly sang the song: Hallelujah") == "She softly sang the song: Hallelujah"

    # 5. Disjoint left-side overlay or blocked intro card must not hijack or disable stitching
    tr_live = {
        "track_id": 700,
        "start_ms": 169000,
        "end_ms": 170000,
        "label": "non_lyric",
        "decision": "reject",
        "features": {"dominant_text": "LIVE", "lang": "en"},
        "occurrences": [{"timestamp_ms": 170000, "bbox": [20, 430, 110, 460], "text_norm": "LIVE", "confidence": 0.99}],
    }
    tr_intro_card = {
        "track_id": 701,
        "start_ms": 169000,
        "end_ms": 169000,
        "label": "non_lyric",
        "decision": "reject",
        "qa_flags": ["intro_bounded_card", "metadata_title_match"],
        "features": {"dominant_text": "Steins Gate is no god", "lang": "en"},
        "occurrences": [{"timestamp_ms": 169000, "bbox": [240, 430, 400, 460], "text_norm": "Steins Gate is no god", "confidence": 0.99}],
    }
    tr_real = {
        "track_id": 702,
        "start_ms": 170000,
        "end_ms": 173000,
        "label": "lyric",
        "decision": "accept",
        "features": {"dominant_text": "is no god Wonderful new world", "lang": "ja-Latn"},
        "segments": [{"segment_id": 0, "start_ms": 170000, "end_ms": 173000, "text": "is no god Wonderful new world", "confidence": 0.99}],
        "occurrences": [
            {"timestamp_ms": 170000, "bbox": [310, 430, 608, 460], "text_norm": "is no god Wonderful new world", "confidence": 0.99},
            {"timestamp_ms": 171000, "bbox": [355, 430, 608, 460], "text_norm": "god Wonderful new world", "confidence": 0.99},
            {"timestamp_ms": 172000, "bbox": [395, 430, 607, 460], "text_norm": "Wonderful new world", "confidence": 0.99},
            {"timestamp_ms": 173000, "bbox": [500, 430, 607, 460], "text_norm": "new world", "confidence": 0.99},
        ],
    }
    out_guard, _, _ = correct_text(
        tr_real, [tr_live, tr_intro_card, tr_real], CorrectionConfig(method="consensus"), segment=tr_real["segments"][0], frame_height=480
    )
    assert out_guard == "is no god Wonderful new world"

    # 6. Multi-segment distinct sliding lines must NOT bleed across segments, and malformed bbox must not crash
    tr_multi = {
        "track_id": 703,
        "start_ms": 10000,
        "end_ms": 15000,
        "label": "lyric",
        "decision": "accept",
        "features": {"dominant_text": "see you in my dreams", "lang": "en"},
        "segments": [
            {"segment_id": 0, "start_ms": 10000, "end_ms": 12000, "text": "I can see you now", "confidence": 0.98},
            {"segment_id": 1, "start_ms": 13000, "end_ms": 15000, "text": "see you in my dreams", "confidence": 0.98},
        ],
        "occurrences": [
            {"segment_id": 0, "timestamp_ms": 10000, "bbox": [200, 430, 500, 460], "text_norm": "I can see you now", "confidence": 0.98},
            {"segment_id": 0, "timestamp_ms": 11000, "bbox": [270, 430, 500, 460], "text_norm": "see you now", "confidence": 0.98},
            {"segment_id": 0, "timestamp_ms": 12000, "bbox": [350, 430, 500, 460], "text_norm": "you now", "confidence": 0.98},
            {"segment_id": 1, "timestamp_ms": 13000, "bbox": [240, 430, 560, 460], "text_norm": "see you in my dreams", "confidence": 0.98},
            {"segment_id": 1, "timestamp_ms": 14000, "bbox": [320, 430, 560, 460], "text_norm": "in my dreams", "confidence": 0.98},
            {"segment_id": 1, "timestamp_ms": 15000, "bbox": [400, 430, 560, 460], "text_norm": "my dreams", "confidence": 0.98},
            {"segment_id": 1, "timestamp_ms": 15500, "bbox": [100, 430, None, 460], "text_norm": "malformed", "confidence": 0.99},
        ],
    }
    out_seg1, _, _ = correct_text(
        tr_multi, [tr_multi], CorrectionConfig(method="consensus"), segment=tr_multi["segments"][1], frame_height=480
    )
    assert out_seg1 == "see you in my dreams"






