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




