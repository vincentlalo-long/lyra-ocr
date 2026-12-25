import json
from pathlib import Path

from lyra_ocr.lyric.build import build_lrc_from_artifacts
from lyra_ocr.lyric.models import CorrectionInfo, LyricCue, ReferenceConfig
from lyra_ocr.lyric.reference import (
    AlignmentResult,
    GapFillResult,
    MatchStats,
    ReferenceBundle,
    ReferenceLine,
    ReferenceQuery,
    align_reference,
    fetch_reference_bundle,
    fill_reference_gaps,
    line_match_stats,
    load_cached_reference_bundle,
    parse_lyrics_text,
    parse_reference_query,
    parse_reference_text,
    reconcile_reference_overlaps,
    reference_cache_dir,
    reference_cache_key,
    save_cached_reference_bundle,
)


def _cue(start_ms: int, text: str) -> LyricCue:
    return LyricCue(start_ms=start_ms, end_ms=start_ms + 3000, text=text)


def test_parse_lyrics_text_strips_timestamps_and_metadata():
    text = "[ti:Song]\n[ar:Artist]\n[00:01.00]Hello world\n\n[00:05.50]Second line\n"
    assert parse_lyrics_text(text) == ["Hello world", "Second line"]


def test_parse_reference_query_castle_cleaning():
    q = parse_reference_query("Nightcore - Castle - (Lyrics)")
    assert q.track == "Castle"
    assert q.artist in ("Nightcore", "")

    q2 = parse_reference_query(
        "1080P Full Senbonzakura (One Thousand Cherry Trees) - Hatsune Miku DIVA English Romaji",
        channel="Hatsune Miku",
    )
    assert "Senbonzakura" in q2.track
    assert q2.artist == "Hatsune Miku DIVA"


def test_fetch_reference_bundle_multi_query_and_ocr_overlap(monkeypatch):
    queries_made = []

    class FakeUrlopen:
        def __init__(self, req, timeout=6.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            queries_made.append(url)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            # Candidate 1: same title but wrong song
            # Candidate 2: right song matching OCR
            items = [
                {
                    "id": 101,
                    "trackName": "Castle",
                    "artistName": "Wrong Artist",
                    "duration": 180.0,
                    "syncedLyrics": "[00:01.00]Completely unrelated line\n[00:05.00]No matching lyrics",
                },
                {
                    "id": 102,
                    "trackName": "Castle",
                    "artistName": "Clarx & Harddope",
                    "duration": 180.0,
                    "syncedLyrics": "[00:01.00]Won't you take me home\n[00:05.00]Give me wings to fly\n[00:09.00]Castle in the sky",
                },
            ]
            return json.dumps(items).encode("utf-8")

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen)

    ocr_lines = [
        "Won't you take me home",
        "Give me wings to fly",
        "Castle in the sky",
        "Higher than the sun",
        "Where the eagles cry",
    ]
    query = ReferenceQuery(track="Castle", artist="Nightcore", duration_ms=180000)
    bundle = fetch_reference_bundle(query, ocr_lines=ocr_lines)

    assert bundle.lines
    # Must have selected candidate 102
    assert any("Give me wings to fly" in l.text for l in bundle.lines)


def test_fetch_reference_bundle_rejects_wrong_song_by_ocr_overlap(monkeypatch):
    class FakeUrlopen:
        def __init__(self, req, timeout=6.0):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            items = [
                {
                    "id": 201,
                    "trackName": "Castle",
                    "artistName": "Wrong Artist",
                    "duration": 180.0,
                    "syncedLyrics": "[00:01.00]Nothing matches here\n[00:05.00]Totally different text",
                }
            ]
            return json.dumps(items).encode("utf-8")

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", FakeUrlopen)

    ocr_lines = [
        "Won't you take me home",
        "Give me wings to fly",
        "Castle in the sky",
        "Higher than the sun",
        "Where the eagles cry",
    ]
    query = ReferenceQuery(track="Castle", artist="Nightcore", duration_ms=180000)
    bundle = fetch_reference_bundle(query, ocr_lines=ocr_lines)

    assert not bundle.lines
    assert "reference_low_ocr_overlap" in bundle.warnings


def test_romanize_bundle_with_pykakasi():
    from lyra_ocr.lyric.reference import romanize_bundle, ReferenceBundle, ReferenceLine

    lines = [
        ReferenceLine(text="千本桜 夜ニ紛レ", start_ms=1000),
        ReferenceLine(text="嘆ク唄モ 聞コエナイヨ", start_ms=5000),
    ]
    bundle = ReferenceBundle(lines=lines, source="lrclib_synced", provider="lrclib", language="ja")
    rom_bundle = romanize_bundle(bundle)

    assert rom_bundle is not None
    assert rom_bundle.source == "lrclib_romanized"
    assert rom_bundle.language == "ja-Latn"
    assert len(rom_bundle.lines) == 2
    assert "senbonzakura" in rom_bundle.lines[0].text.lower()
    assert "nageku" in rom_bundle.lines[1].text.lower()




def test_align_reference_repairs_text_and_keeps_ocr_timing():
    cues = [
        _cue(1000, "I FEEL THE N1GHT"),
        _cue(5000, "WHEN WERE TOGETHER"),
    ]
    reference = ["I feel the night", "When we're together", "Unrelated outro"]

    replaced = align_reference(cues, reference)

    assert replaced == 2
    assert cues[0].text == "I feel the night"
    assert cues[0].start_ms == 1000
    assert cues[1].text == "When we're together"
    assert cues[1].start_ms == 5000
    assert cues[0].correction.method == "reference"


def test_align_reference_does_not_overwrite_human_correction():
    cue = _cue(1000, "You've been runnin' round")
    cue.correction = CorrectionInfo(method="human", changed=True, confidence=1.0)

    replaced = align_reference([cue], ["You've been running around"], source="lrclib_synced")

    assert replaced == 0
    assert cue.text == "You've been runnin' round"
    assert cue.correction.method == "human"


def test_align_reference_leaves_unrelated_line_untouched():
    cues = [_cue(0, "instrumental break")]
    replaced = align_reference(cues, ["a completely different lyric line"])
    assert replaced == 0
    assert cues[0].text == "instrumental break"


def test_align_reference_handles_empty_inputs():
    assert align_reference([], ["line"]) == 0
    cue = _cue(0, "line")
    assert align_reference([cue], []) == 0
    assert cue.text == "line"


def test_build_lrc_applies_manual_reference_text(tmp_path: Path):
    artifacts_dir = tmp_path / "ref_art"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "ref", "probe": {"duration": 10.0}}), encoding="utf-8"
    )
    tracks = {
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 4000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "I FEEL THE N1GHT", "mean_centroid": [0.5, 0.8]},
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": 1000,
                        "end_ms": 4000,
                        "text": "I FEEL THE N1GHT",
                        "confidence": 0.95,
                    }
                ],
            }
        ]
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "ref.lrc"
    res = build_lrc_from_artifacts(
        artifacts_dir,
        out_lrc,
        force=True,
        reference_text="[00:01.00]I feel the night\n",
    )

    assert res["n_reference_matches"] == 1
    assert res["reference_source"] == "manual"
    assert "[00:01.00]I feel the night" in out_lrc.read_text(encoding="utf-8")

    cues_data = json.loads((tmp_path / "ref.cues.json").read_text(encoding="utf-8"))
    assert cues_data["reference_source"] == "manual"
    assert cues_data["n_reference_matches"] == 1


def test_parse_reference_query_standard_formats():
    q1 = parse_reference_query("Charlie Puth - Attention (Lyrics)", "Charlie Puth", duration_ms=212000)
    assert q1.track.lower() == "attention"
    assert q1.artist.lower() == "charlie puth"
    assert q1.duration_ms == 212000
    assert q1.raw_title == "Charlie Puth - Attention (Lyrics)"

    q2 = parse_reference_query(
        "『Lyrics AMV』 Toaru Kagaku no Railgun S OP 1 Full 「sister's noise - fripSide」",
        "AnimeSongChannel",
        duration_ms=260000,
    )
    assert q2.track.lower() == "sister's noise"
    assert q2.artist.lower() == "fripside"

    q3 = parse_reference_query("Song Name (Official Video)", "My Band - Topic", duration_ms=180000)
    assert q3.track.lower() == "song name"
    assert q3.artist.lower() == "my band"

    q4 = parse_reference_query("Simple Song [Lyrics]", "Artist VEVO")
    assert q4.track.lower() == "simple song"
    assert q4.artist.lower() == "artist"

    q5 = parse_reference_query(
        'STEINS GATE- "Hacking to the gate" Itou Kanako, Color coded lyrics',
        "",
        duration_ms=253774,
    )
    assert q5.track.lower() == "hacking to the gate"
    assert q5.artist.lower() == "itou kanako"

    q6 = parse_reference_query(
        "『Lyrics AMV』 Steins;Gate 0 OP Full   Fatima ／ Kanako Itou",
        "",
        duration_ms=278114,
    )
    assert q6.track.lower() == "fatima"
    assert q6.artist.lower() == "kanako itou"


def test_parse_reference_text_preserves_lrc_timestamps():
    text = (
        "[ti:Attention]\n"
        "[ar:Charlie Puth]\n"
        "[00:04.00] You've been runnin' round\n"
        "[00:07.50] Throwin' that dirt on my name\n"
        "[Chorus]\n"
        "Plain line without timestamp\n"
    )
    lines = parse_reference_text(text, source="manual")
    assert len(lines) == 3
    assert lines[0].text == "You've been runnin' round"
    assert lines[0].start_ms == 4000
    assert lines[1].text == "Throwin' that dirt on my name"
    assert lines[1].start_ms == 7500
    assert lines[2].text == "Plain line without timestamp"
    assert lines[2].start_ms is None


def test_parse_reference_text_multiple_timestamps():
    text = "[00:02.00][00:08.00] Repeat chorus line"
    lines = parse_reference_text(text)
    assert len(lines) == 2
    assert lines[0].start_ms == 2000
    assert lines[0].text == "Repeat chorus line"
    assert lines[1].start_ms == 8000
    assert lines[1].text == "Repeat chorus line"


def test_fetch_reference_bundle_lrclib_synced(monkeypatch):
    fixture_path = Path(__file__).resolve().parents[1] / "fixtures" / "reference" / "lrclib_synced.json"
    fake_body = fixture_path.read_bytes()

    class FakeResponse:
        def read(self):
            return fake_body
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=6.0: FakeResponse())

    q = ReferenceQuery(track="Attention", artist="Charlie Puth", duration_ms=212000)
    bundle = fetch_reference_bundle(q)

    assert bundle.source == "lrclib_synced"
    assert bundle.provider == "lrclib"
    assert len(bundle.lines) == 3
    assert bundle.lines[0].text == "You've been runnin' round"
    assert bundle.lines[0].start_ms == 4000


def test_fetch_reference_bundle_rejects_unrelated_candidate(monkeypatch):
    import json
    import urllib.request

    body = json.dumps([
        {
            "trackName": "Completely Different Song",
            "artistName": "Another Artist",
            "duration": 100.0,
            "syncedLyrics": "[00:01.00] unrelated lyric",
        }
    ]).encode("utf-8")

    class FakeResponse:
        def read(self):
            return body
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=6.0: FakeResponse())
    q = ReferenceQuery(track="Attention", artist="Charlie Puth", duration_ms=212000)
    bundle = fetch_reference_bundle(q)

    assert bundle.source == ""
    assert bundle.lines == []
    assert "no_suitable_lrclib_match" in bundle.warnings


def test_fetch_reference_bundle_http_error(monkeypatch):
    import urllib.request
    import urllib.error

    def fake_error(*args, **kwargs):
        raise urllib.error.URLError("Network unreachable")

    monkeypatch.setattr(urllib.request, "urlopen", fake_error)
    q = ReferenceQuery(track="Unknown", artist="Unknown", duration_ms=100000)
    bundle = fetch_reference_bundle(q)

    assert bundle.source == ""
    assert len(bundle.lines) == 0


def test_reference_bundle_cache_roundtrip(tmp_path: Path):
    cache_dir = reference_cache_dir(tmp_path)
    q = ReferenceQuery(track="Attention", artist="Charlie Puth", duration_ms=212000)
    bundle = ReferenceBundle(
        lines=[ReferenceLine(text="You've been runnin' round", start_ms=4000, source="lrclib_synced")],
        source="lrclib_synced",
        provider="lrclib",
    )
    key = reference_cache_key(q, provider="lrclib")
    save_path = save_cached_reference_bundle(cache_dir, key, bundle, q)
    assert save_path.exists()

    loaded = load_cached_reference_bundle(cache_dir, key)
    assert loaded is not None
    assert loaded.source == "lrclib_synced"
    assert loaded.provider == "lrclib"
    assert len(loaded.lines) == 1
    assert loaded.lines[0].text == "You've been runnin' round"
    assert loaded.lines[0].start_ms == 4000


def test_fetch_reference_bundle_uses_cache(tmp_path: Path, monkeypatch):
    cache_dir = reference_cache_dir(tmp_path)
    q = ReferenceQuery(track="Attention", artist="Charlie Puth", duration_ms=212000)

    fixture_path = Path(__file__).resolve().parents[1] / "fixtures" / "reference" / "lrclib_synced.json"
    fake_body = fixture_path.read_bytes()

    network_calls = [0]
    class FakeResponse:
        def read(self):
            return fake_body
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

    import urllib.request
    def fake_urlopen(req, timeout=6.0):
        network_calls[0] += 1
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    # First call: hits network and writes to cache
    bundle1 = fetch_reference_bundle(q, cache_dir=cache_dir)
    assert network_calls[0] == 1
    assert bundle1.source == "lrclib_synced"

    # Second call: served from cache, no network call
    bundle2 = fetch_reference_bundle(q, cache_dir=cache_dir)
    assert network_calls[0] == 1
    assert bundle2.source == "lrclib_synced"
    assert len(bundle2.lines) == len(bundle1.lines)

    # Changing artist changes key -> cache miss, network call made
    q_diff = ReferenceQuery(track="Attention", artist="Different Artist", duration_ms=212000)
    fetch_reference_bundle(q_diff, cache_dir=cache_dir)
    assert network_calls[0] == 2


def test_line_match_stats_computation():
    stats = line_match_stats("I feel the night", "I feel the night")
    assert stats.similarity == 1.0
    assert stats.token_coverage == 1.0
    assert 0.99 <= stats.length_ratio <= 1.01

    stats_diff = line_match_stats("short", "A much longer sentence that cannot match well")
    assert stats_diff.similarity < 0.50
    assert stats_diff.length_ratio > 2.0


def test_align_reference_source_aware_thresholds():
    # OCR has slight typo giving ~0.87 similarity
    ocr_text = "Youve been roamin round"
    ref_text = "You've been runnin' round"

    # LRCLIB source: replace threshold is 0.85 -> replaces (sim 0.87 >= 0.85)
    cues_lrclib = [_cue(1000, ocr_text)]
    res1 = align_reference(cues_lrclib, [ref_text], source="lrclib_synced")
    assert res1.replaced_count == 1
    assert cues_lrclib[0].text == ref_text
    assert cues_lrclib[0].correction.method == "reference"

    # Captions source: replace threshold is 0.90 -> review only since sim < 0.90
    cues_caption = [_cue(1000, ocr_text)]
    res2 = align_reference(cues_caption, [ref_text], source="youtube_captions")
    assert res2.replaced_count == 0
    assert res2.review_count == 1
    assert cues_caption[0].text == ocr_text  # kept OCR
    assert cues_caption[0].review_required is True
    assert "reference_uncertain" in cues_caption[0].qa_flags


def test_align_reference_guards_against_short_fragment():
    cues = [_cue(1000, "I have been walking down this street for hours")]
    ref = ["street"]
    res = align_reference(cues, ref, source="lrclib_synced")
    assert res.replaced_count == 0
    assert cues[0].text == "I have been walking down this street for hours"


def test_reconcile_reference_overlaps_splits_consecutive_lines():
    cues = [
        _cue(9000, "YOUVE BEEN RUNNIN ROUND RUNNIN ROUND RUNNIN"),
        _cue(9000, "ROUND THROWIN THAT DIRT ALL ON MY NAME"),
    ]
    ref_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(
                text="You've been running 'round, running 'round",
                start_ms=10720,
                end_ms=12700,
            ),
            ReferenceLine(
                text="Running 'round, throwing that dirt all on my name",
                start_ms=12790,
                end_ms=15700,
            ),
        ],
        source="lrclib_synced",
    )
    align_res = align_reference(cues, ref_bundle, source="lrclib_synced")
    assert align_res.replaced_count == 2

    reconciled, warnings = reconcile_reference_overlaps(
        cues,
        ref_bundle,
        matched_pairs=align_res.matched_pairs,
    )
    assert warnings == []
    reconciled.sort(key=lambda c: (c.start_ms, c.end_ms))
    assert reconciled[0].start_ms == 9000
    assert reconciled[0].end_ms == reconciled[1].start_ms
    assert reconciled[1].end_ms == 12000
    assert all("reference_timing_split" in c.qa_flags for c in reconciled)


def test_fill_reference_gaps_inserts_missing_line():
    cues = [
        LyricCue(start_ms=1000, end_ms=4000, text="First line here"),
        LyricCue(start_ms=10000, end_ms=13000, text="Third line here"),
    ]
    ref_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="First line here", start_ms=1000, end_ms=4000),
            ReferenceLine(text="Recovered second line", start_ms=5500, end_ms=8500),
            ReferenceLine(text="Third line here", start_ms=10000, end_ms=13000),
        ],
        source="lrclib_synced",
    )
    merged, gap_res = fill_reference_gaps(cues, ref_bundle, duration_ms=15000)

    assert gap_res.n_filled == 1
    assert len(merged) == 3
    assert merged[1].text == "Recovered second line"
    assert merged[1].start_ms == 5500
    assert merged[1].end_ms == 8500
    assert merged[1].correction.method == "reference_gap_fill"


def test_fill_reference_gaps_skips_occupied_and_plain():
    # Gap overlap with an existing cue: skip and report a warning.
    cues = [
        LyricCue(start_ms=1000, end_ms=7000, text="First line here"),
        LyricCue(start_ms=10000, end_ms=13000, text="Third line here"),
    ]
    ref_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="First line here", start_ms=1000, end_ms=7000),
            ReferenceLine(text="Overlapping line", start_ms=5000, end_ms=8000),
            ReferenceLine(text="Third line here", start_ms=10000, end_ms=13000),
        ],
        source="lrclib_synced",
    )
    merged1, gap_res1 = fill_reference_gaps(cues, ref_bundle)
    assert gap_res1.n_filled == 0
    assert len(merged1) == 2
    assert gap_res1.warnings

    # Plain text reference (no timestamps) -> cannot gap fill
    ref_plain = ReferenceBundle(
        lines=[ReferenceLine(text="Plain text line", start_ms=None)],
        source="lrclib_plain",
    )
    merged2, gap_res2 = fill_reference_gaps(cues, ref_plain)
    assert gap_res2.n_filled == 0


def test_fill_reference_gaps_skips_edges_by_default():
    cues = [LyricCue(start_ms=1000, end_ms=3000, text="First line here")]
    ref_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="First line here", start_ms=1000, end_ms=3000),
            ReferenceLine(text="Edge caption line", start_ms=8000, end_ms=12000),
        ],
        source="youtube_captions",
    )

    merged, gap_res = fill_reference_gaps(cues, ref_bundle, duration_ms=10000)
    assert gap_res.n_filled == 0

    merged_edges, gap_edges = fill_reference_gaps(
        cues,
        ref_bundle,
        duration_ms=10000,
        allow_edge_gap_fill=True,
    )
    assert gap_edges.n_filled == 1
    assert merged_edges[1].end_ms == 10000  # clipped
    assert "caption_gap_fill" in merged_edges[1].qa_flags


def test_fill_reference_gaps_allows_repeated_chorus_between_anchors():
    cues = [
        LyricCue(start_ms=1000, end_ms=3000, text="First line here"),
        LyricCue(start_ms=9000, end_ms=11000, text="Third line here"),
        LyricCue(start_ms=20000, end_ms=22000, text="Fifth line here"),
    ]
    ref_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="First line here", start_ms=1000, end_ms=3000),
            ReferenceLine(text="Repeated chorus", start_ms=5000, end_ms=7000),
            ReferenceLine(text="Third line here", start_ms=9000, end_ms=11000),
            ReferenceLine(text="Repeated chorus", start_ms=15000, end_ms=17000),
            ReferenceLine(text="Fifth line here", start_ms=20000, end_ms=22000),
        ],
        source="lrclib_synced",
    )
    merged, gap_res = fill_reference_gaps(cues, ref_bundle, duration_ms=25000)
    assert gap_res.n_filled == 2
    assert [c.text for c in gap_res.filled_cues] == ["Repeated chorus", "Repeated chorus"]







def test_line_match_stats_tokenizes_spaced_and_unspaced_cjk_consistently():
    stats = line_match_stats(
        "刻み続けていた時の中でやっと君に達えたから",
        "刻み続けていた時の中で やっと君に逢えたから",
    )

    assert stats.similarity > 0.85
    assert stats.token_coverage > 0.85
    assert 0.9 <= stats.length_ratio <= 1.1


def test_line_similarity_phonetic_fallback():
    from lyra_ocr.lyric.reference import _phonetic_skeleton, line_similarity
    # Ph vs F, double letters
    assert _phonetic_skeleton("elephant") == _phonetic_skeleton("elefant")
    # Minor OCR homophone typo gets a boost
    sim = line_similarity("phoner call", "foner call")
    assert sim > 0.85


def test_align_reference_one_to_two_lines_consumes_both():
    # 1 OCR cue combining 2 lyric lines (like Railgun OP)
    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=4500,
            text="その鼓動は時を超えて壊れない絆信じた",
        )
    ]
    ref_lines = [
        ReferenceLine(text="その鼓動は時を超えて", start_ms=1000, end_ms=2500),
        ReferenceLine(text="壊れない絆信じた", start_ms=2500, end_ms=4500),
    ]
    res = align_reference(cues, ref_lines, source="lrclib_synced")
    assert res.matched_count == 1
    # Both ref line indices (0 and 1) must be in matched_pairs so gap fill won't duplicate them!
    matched_refs = {pair[1] for pair in res.matched_pairs}
    assert matched_refs == {0, 1}


def test_align_reference_two_to_one_projects_tokens():
    # 2 OCR cues splitting 1 long reference line
    cues = [
        LyricCue(start_ms=1000, end_ms=2500, text="I was born this way"),
        LyricCue(start_ms=2600, end_ms=4500, text="can't stop my fire"),
    ]
    ref_lines = [
        ReferenceLine(text="I was born this way, cannot stop my fire.", start_ms=1000, end_ms=4500),
    ]
    res = align_reference(cues, ref_lines, source="lrclib_synced")
    assert res.matched_count == 2
    assert "I was born this way" in cues[0].text
    assert "cannot stop my fire" in cues[1].text
    # Timings must be preserved
    assert cues[0].start_ms == 1000
    assert cues[1].start_ms == 2600


def test_cross_script_kanji_to_romaji_alignment_repairs_without_cjk():
    from lyra_ocr.lyric.models import ReferenceConfig
    from lyra_ocr.lyric.reference import (
        ReferenceBundle,
        ReferenceLine,
        align_reference,
        select_reference_lines,
    )

    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=4500,
            text="sono koclou wa t0ki wo koete",
            lang="ja-Latn",
            layer_id=0,
            ocr_confidence=0.80,
        )
    ]
    kanji_bundle = ReferenceBundle(
        lines=[ReferenceLine(text="その鼓動は時を超えて", start_ms=1000, end_ms=4500, language="ja")],
        source="lrclib_synced",
        provider="lrclib",
        language="ja",
    )

    # 1. By default (repair_romaji=False), ja-Latn selection returns None to protect screen Romaji
    assert select_reference_lines(kanji_bundle, "ja-Latn") is None
    assert select_reference_lines(kanji_bundle, "ja-Latn", repair_romaji=False) is None

    # 2. When opted in (repair_romaji=True), select_reference_lines romanizes Kanji to ja-Latn
    ref_for_romaji = select_reference_lines(kanji_bundle, "ja-Latn", repair_romaji=True)
    assert ref_for_romaji is not None
    assert ref_for_romaji.language == "ja-Latn"
    assert ref_for_romaji.source == "lrclib_romanized"
    # Zero CJK characters allowed in romanized reference
    assert not any("\u3040" <= ch <= "\u9fff" for line in ref_for_romaji.lines for ch in line.text)

    # 3. Default align_reference (repair_romaji=False) must NOT mutate screen Romaji text
    res_default = align_reference(cues, ref_for_romaji, config=ReferenceConfig(repair_romaji=False))
    assert res_default.replaced_count == 0
    assert cues[0].text == "sono koclou wa t0ki wo koete"

    # 4. Opted-in align_reference (repair_romaji=True) repairs OCR typos without CJK
    res_opt_in = align_reference(cues, ref_for_romaji, config=ReferenceConfig(repair_romaji=True))
    assert res_opt_in.replaced_count == 1
    assert cues[0].text.lower() == "sono kodou wa toki wo koete"
    assert not any("\u3040" <= ch <= "\u9fff" for ch in cues[0].text)


def test_repair_romaji_cue_text_preserves_ateji_for_high_confidence_ocr():
    from lyra_ocr.lyric.reference import repair_romaji_cue_text, romanize_bundle

    kanji_bundle = ReferenceBundle(
        lines=[ReferenceLine(text="青い宇宙へ", start_ms=1000, end_ms=3500, language="ja")],
        source="lrclib_synced",
        language="ja",
    )
    rom = romanize_bundle(kanji_bundle)
    assert rom is not None
    assert rom.lines[0].text.lower() == "aoi uchuu e"

    # High-confidence OCR read ateji 'sora' instead of literal 'uchuu' -> keep 'sora', fix 'he' -> 'e'
    repaired = repair_romaji_cue_text(
        "aoi sora he",
        rom.lines[0].text,
        ocr_confidence=0.92,
        is_asr=False,
    )
    assert repaired == "aoi sora e"
    assert "uchuu" not in repaired.lower()

    # Low-confidence OCR when ASR actually heard 'uchuu' -> use ASR word
    repaired_asr = repair_romaji_cue_text(
        "aoi sora he",
        "aoi uchuu e",
        ocr_confidence=0.65,
        is_asr=True,
    )
    assert repaired_asr == "aoi uchuu e"


def test_repair_romaji_cue_text_unmerges_glued_ocr_token():
    from lyra_ocr.lyric.reference import repair_romaji_cue_text

    repaired = repair_romaji_cue_text(
        "kimi wo shinjitakara",
        "kimi wo shinjita kara",
        ocr_confidence=0.80,
        is_asr=False,
    )
    assert repaired == "kimi wo shinjita kara"
    assert repair_romaji_cue_text("Shinjitakara", "shinjita kara", ocr_confidence=0.80) == "Shinjita kara"


def test_modularized_reference_submodules_and_facade():
    """Verify clean submodules exist, facade re-exports everything, and line counts meet limits."""
    # 1. Direct submodule imports
    from lyra_ocr.lyric import ref_align, ref_models, ref_providers, reference

    # Models / Parsers / Cache
    assert hasattr(ref_models, "ReferenceLine")
    assert hasattr(ref_models, "ReferenceBundle")
    assert hasattr(ref_models, "ReferenceQuery")
    assert hasattr(ref_models, "AlignmentResult")
    assert hasattr(ref_models, "GapFillResult")
    assert hasattr(ref_models, "MatchStats")
    assert hasattr(ref_models, "reference_cache_dir")
    assert hasattr(ref_models, "reference_cache_key")
    assert hasattr(ref_models, "save_cached_reference_bundle")
    assert hasattr(ref_models, "load_cached_reference_bundle")
    assert hasattr(ref_models, "parse_reference_query")
    assert hasattr(ref_models, "parse_reference_text")
    assert hasattr(ref_models, "parse_lyrics_text")
    assert hasattr(ref_models, "load_reference_file")

    # Providers
    assert hasattr(ref_providers, "fetch_reference_bundle")
    assert hasattr(ref_providers, "fetch_reference_lines")
    assert hasattr(ref_providers, "romanize_bundle")
    assert hasattr(ref_providers, "select_reference_lines")

    # Alignment / Similarity
    assert hasattr(ref_align, "line_similarity")
    assert hasattr(ref_align, "line_match_stats")
    assert hasattr(ref_align, "best_reference_similarity")
    assert hasattr(ref_align, "repair_romaji_cue_text")
    assert hasattr(ref_align, "align_reference")
    assert hasattr(ref_align, "reconcile_reference_overlaps")
    assert hasattr(ref_align, "fill_reference_gaps")

    # Facade re-exports all expected public / internal symbols
    expected_facade_symbols = [
        "AlignmentResult",
        "GapFillResult",
        "MatchStats",
        "ReferenceBundle",
        "ReferenceLine",
        "ReferenceQuery",
        "reference_cache_dir",
        "reference_cache_key",
        "save_cached_reference_bundle",
        "load_cached_reference_bundle",
        "parse_reference_query",
        "parse_reference_text",
        "parse_lyrics_text",
        "load_reference_file",
        "fetch_reference_bundle",
        "fetch_reference_lines",
        "romanize_bundle",
        "select_reference_lines",
        "line_similarity",
        "line_match_stats",
        "best_reference_similarity",
        "repair_romaji_cue_text",
        "align_reference",
        "reconcile_reference_overlaps",
        "fill_reference_gaps",
        "_phonetic_skeleton",
    ]
    for sym in expected_facade_symbols:
        assert hasattr(reference, sym), f"Facade missing {sym}"

    # Line count constraints
    pkg_dir = Path(reference.__file__).parent
    ref_lines = len((pkg_dir / "reference.py").read_text(encoding="utf-8").splitlines())
    models_lines = len((pkg_dir / "ref_models.py").read_text(encoding="utf-8").splitlines())
    providers_lines = len((pkg_dir / "ref_providers.py").read_text(encoding="utf-8").splitlines())
    align_lines = len((pkg_dir / "ref_align.py").read_text(encoding="utf-8").splitlines())

    assert ref_lines < 120, f"reference.py has {ref_lines} lines (must be < 120)"
    assert models_lines < 650, f"ref_models.py has {models_lines} lines (must be < 650)"
    assert providers_lines < 650, f"ref_providers.py has {providers_lines} lines (must be < 650)"
    assert align_lines < 650, f"ref_align.py has {align_lines} lines (must be < 650)"


def test_align_reference_multi_cue_to_one_ref_review_count():
    """Verify kc > 1 and kr == 1 match failing replace threshold increments review_count."""
    cues = [
        _cue(1000, "hello world"),
        _cue(2000, "foo bar"),
    ]
    ref = ["hello world foo baz"]
    res = align_reference(
        cues,
        ref,
        config=ReferenceConfig(review_similarity=0.70, replace_similarity=0.95),
    )
    assert res.matched_count == 2
    assert res.replaced_count == 0
    assert res.review_count == 2
    assert all(c.review_required for c in cues)
    assert all("reference_uncertain" in c.qa_flags for c in cues)


def test_select_reference_lines_ja_latn_bundle_respects_repair_romaji():
    from lyra_ocr.lyric.reference import ReferenceBundle, ReferenceLine, select_reference_lines

    romaji_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="Daitan-futeki ni haikara kakumei", start_ms=1000, language="ja-Latn"),
            ReferenceLine(text="Senbon-zakura yoru ni magire", start_ms=5000, language="ja-Latn"),
        ],
        source="lrclib_synced",
        provider="lrclib",
        language="ja-Latn",
    )
    unlabeled_romaji_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="Daitan-futeki ni haikara kakumei", start_ms=1000),
            ReferenceLine(text="Senbon-zakura yoru ni magire", start_ms=5000),
        ],
        source="lrclib_synced",
        provider="lrclib",
        language="",
    )

    assert select_reference_lines(romaji_bundle, "ja-Latn") is None
    assert select_reference_lines(romaji_bundle, "ja-Latn", repair_romaji=False) is None
    assert select_reference_lines(unlabeled_romaji_bundle, "ja-Latn", repair_romaji=False) is None

    selected = select_reference_lines(romaji_bundle, "ja-Latn", repair_romaji=True)
    assert selected is romaji_bundle


def test_tv_size_one_sided_coverage_accepts_full_song_reference():
    from lyra_ocr.lyric.ref_align import compute_ocr_reference_coverage

    ocr = [f"line {i}" for i in range(15)]
    ref = [f"line {i}" for i in range(45)]
    assert compute_ocr_reference_coverage(ocr, ref) >= 0.90

    # TV-size cut that skips verse 2 (takes lines 0..7 and chorus 30..37)
    tv_cut_ocr = [f"line {i}" for i in range(8)] + [f"line {i}" for i in range(30, 38)]
    assert compute_ocr_reference_coverage(tv_cut_ocr, ref) >= 0.90


def test_wrong_song_reference_rolls_back_completely():
    from lyra_ocr.lyric.ref_align import align_and_fill_plain_reference

    cues = [LyricCue(i * 2000, i * 2000 + 1500, f"actual lyric line {i}", lang="en") for i in range(6)]
    wrong_ref = ReferenceBundle(
        lines=[ReferenceLine(text=f"completely unrelated chorus {i}") for i in range(6)],
        source="lrclib_plain",
    )
    out_cues, res = align_and_fill_plain_reference(cues, [wrong_ref])
    assert [c.text for c in out_cues] == [c.text for c in cues]
    assert res.replaced_count == 0
    assert all(c.text_source == "ocr" for c in out_cues)


def test_untimed_gap_fill_prefers_cross_layer_timestamp_over_interpolation():
    from lyra_ocr.lyric.ref_align import align_and_fill_plain_reference

    cues = [
        LyricCue(0, 2000, "line 1", layer_id=1, lang="ja"),
        LyricCue(6000, 8000, "line 3", layer_id=1, lang="ja"),
    ]
    other = [LyricCue(2500, 5200, "dich dong 2", layer_id=2, lang="vi")]
    ref = ReferenceBundle(
        lines=[
            ReferenceLine(text="line 1"),
            ReferenceLine(text="line 2"),
            ReferenceLine(text="line 3"),
        ],
        source="lrclib_plain",
        language="ja",
    )
    out_cues, _ = align_and_fill_plain_reference(cues, [ref], other_layer_cues=other)
    inserted = [c for c in out_cues if c.text == "line 2"][0]
    assert inserted.start_ms == 2500 and inserted.end_ms == 5200
    assert inserted.timing_source == "cross_layer"
    assert inserted.text_source == "reference"
    assert inserted.review_required is True


def test_untimed_gap_fill_asr_restricted_to_sung_lang_and_falls_back():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript
    from lyra_ocr.lyric.ref_align import align_and_fill_plain_reference

    transcript = ASRTranscript(
        segments=[
            ASRSegment(text="千本桜 夜ニ紛レ", start_ms=0, end_ms=2000, language="ja"),
            ASRSegment(text="君ノ声モ 届カナイヨ", start_ms=2800, end_ms=5100, language="ja"),
            ASRSegment(text="此処ハ宴 鋼ノ檻", start_ms=6000, end_ms=8000, language="ja"),
        ],
        language="ja",
    )
    ref_ja = ReferenceBundle(
        lines=[
            ReferenceLine(text="千本桜 夜ニ紛レ"),
            ReferenceLine(text="君ノ声モ 届カナイヨ"),
            ReferenceLine(text="此処ハ宴 鋼ノ檻"),
        ],
        source="lrclib_plain",
        language="ja",
    )
    cues_ja = [
        LyricCue(0, 2000, "千本桜 夜ニ紛レ", layer_id=1, lang="ja"),
        LyricCue(6000, 8000, "此処ハ宴 鋼ノ檻", layer_id=1, lang="ja"),
    ]
    out_ja, _ = align_and_fill_plain_reference(
        cues_ja, [ref_ja], asr_transcript=transcript, vocal_lang="ja"
    )
    inserted_ja = [c for c in out_ja if c.text == "君ノ声モ 届カナイヨ"][0]
    assert inserted_ja.start_ms == 2800 and inserted_ja.end_ms == 5100
    assert inserted_ja.timing_source == "asr"
    assert inserted_ja.text_source == "reference"
    assert inserted_ja.review_required is True

    # Non-sung translation layer must NOT use ASR timing -> falls back to interpolated
    cues_vi = [
        LyricCue(0, 2000, "dong mot", layer_id=2, lang="vi"),
        LyricCue(6000, 8000, "dong ba", layer_id=2, lang="vi"),
    ]
    ref_vi = ReferenceBundle(
        lines=[
            ReferenceLine(text="dong mot"),
            ReferenceLine(text="dong hai"),
            ReferenceLine(text="dong ba"),
        ],
        source="lrclib_plain",
        language="vi",
    )
    out_vi, _ = align_and_fill_plain_reference(
        cues_vi, [ref_vi], asr_transcript=transcript, vocal_lang="ja"
    )
    inserted_vi = [c for c in out_vi if c.text == "dong hai"][0]
    assert inserted_vi.timing_source == "interpolated"
    assert inserted_vi.start_ms == 2000 and inserted_vi.end_ms == 6000


def test_untimed_gap_fill_uses_vad_when_active():
    import numpy as np
    from lyra_ocr.lyric.ref_align import align_and_fill_plain_reference

    # 200 frames at 50ms/frame = 10000ms. Active vocal region at 3000..4500ms (frames 60..90)
    profile = np.zeros(200, dtype=np.float32)
    profile[60:90] = 0.8

    cues = [
        LyricCue(0, 2000, "line 1", layer_id=1, lang="en"),
        LyricCue(6000, 8000, "line 3", layer_id=1, lang="en"),
    ]
    ref = ReferenceBundle(
        lines=[
            ReferenceLine(text="line 1"),
            ReferenceLine(text="line 2"),
            ReferenceLine(text="line 3"),
        ],
        source="lrclib_plain",
        language="en",
    )
    out_cues, _ = align_and_fill_plain_reference(cues, [ref], vocal_profile=profile)
    inserted = [c for c in out_cues if c.text == "line 2"][0]
    assert inserted.timing_source == "vad"
    assert 2900 <= inserted.start_ms <= 3100
    assert 4400 <= inserted.end_ms <= 4600
    assert inserted.text_source == "reference"
    assert inserted.review_required is True


def test_romanize_bundle_preserves_manual_source():
    from lyra_ocr.lyric.reference import romanize_bundle

    bundle = ReferenceBundle(
        lines=[ReferenceLine(text="千本桜 夜ニ紛レ", start_ms=1000, source="manual")],
        source="manual",
        provider="manual",
        language="ja",
    )
    rom = romanize_bundle(bundle)
    assert rom is not None
    assert rom.source == "manual"
    assert all(line.source == "manual" for line in rom.lines)


def test_align_reference_romaji_respects_configured_thresholds():
    # Similarity between "sono kodou wa toki" and "sono kodou wo toke" is ~0.83
    # With replace_similarity=0.90, Romaji must NOT bypass the threshold via a 0.78 ceiling.
    cues = [LyricCue(1000, 3000, "sono kodou wa toki", lang="ja-Latn")]
    ref = ReferenceBundle(
        lines=[ReferenceLine(text="sono kodou wo toke", start_ms=1000, language="ja-Latn")],
        source="lrclib_romanized",
        language="ja-Latn",
    )
    cfg = ReferenceConfig(
        replace_similarity=0.90,
        review_similarity=0.70,
        min_token_coverage=0.80,
        repair_romaji=True,
    )
    res = align_reference(cues, ref, config=cfg)
    assert res.replaced_count == 0
    assert res.review_count == 1
    assert cues[0].text == "sono kodou wa toki"


def test_fetch_reference_candidates_collects_across_strategies_and_fixes_q_filter(monkeypatch):
    from lyra_ocr.lyric.ref_providers import fetch_reference_candidates

    urls_called = []

    class FakeResp:
        def __init__(self, payload):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps(self._payload).encode("utf-8")

    def fake_urlopen(req, timeout=6.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        urls_called.append(url)
        if "track_name=" in url:
            return FakeResp([
                {
                    "id": 1,
                    "trackName": "Senbonzakura",
                    "artistName": "Wrong Cover",
                    "duration": 240.0,
                    "plainLyrics": "completely different words\nnothing here matches\nstill wrong\nno match\nwrong again",
                }
            ])
        # q= query returns Kanji-titled right song (track_sim against Romaji query is ~0.0)
        return FakeResp([
            {
                "id": 2,
                "trackName": "千本桜",
                "artistName": "黒うさP",
                "duration": 244.0,
                "plainLyrics": "千本桜 夜ニ紛レ\n君ノ声モ 届カナイヨ\n此処ハ宴 鋼ノ檻\n其ノ断頭台デ 見下ロシテ\n三千世界 常世之闇",
            }
        ])

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    ocr_lines = [
        "千本桜 夜ニ紛レ",
        "君ノ声モ 届カナイヨ",
        "此処ハ宴 鋼ノ檻",
        "其ノ断頭台デ 見下ロシテ",
        "三千世界 常世之闇",
    ]
    q = ReferenceQuery(track="Senbonzakura", artist="Hatsune Miku", duration_ms=244000)
    candidates = fetch_reference_candidates(q, ocr_lines=ocr_lines, max_candidates=5)

    assert len(urls_called) >= 3  # Did NOT break on first non-empty batch
    assert candidates
    assert any("千本桜" in l.text for l in candidates[0].lines)


def test_fetch_reference_candidates_keeps_high_overlap_candidate_over_metadata_mismatch(monkeypatch):
    from lyra_ocr.lyric.ref_providers import fetch_reference_candidates

    class FakeResp:
        def __init__(self, payload):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps(self._payload).encode("utf-8")

    def fake_urlopen(req, timeout=6.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "track_name=" in url:
            # Exact track+artist+duration+synced metadata match (score=6.0) but 0% OCR overlap
            return FakeResp([
                {
                    "id": 10,
                    "trackName": "Senbonzakura",
                    "artistName": "Hatsune Miku",
                    "duration": 244.0,
                    "syncedLyrics": "[00:01.00]unrelated line one\n[00:02.00]unrelated line two\n[00:03.00]unrelated line three\n[00:04.00]unrelated line four\n[00:05.00]unrelated line five",
                }
            ])
        # Lower metadata score (Kanji title, different artist string) but 100% OCR overlap
        return FakeResp([
            {
                "id": 11,
                "trackName": "千本桜",
                "artistName": "黒うさP",
                "duration": 244.0,
                "plainLyrics": "千本桜 夜ニ紛レ\n君ノ声モ 届カナイヨ\n此処ハ宴 鋼ノ檻\n其ノ断頭台デ 見下ロシテ\n三千世界 常世之闇",
            }
        ])

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    ocr_lines = [
        "千本桜 夜ニ紛レ",
        "君ノ声モ 届カナイヨ",
        "此処ハ宴 鋼ノ檻",
        "其ノ断頭台デ 見下ロシテ",
        "三千世界 常世之闇",
    ]
    q = ReferenceQuery(track="Senbonzakura", artist="Hatsune Miku", duration_ms=244000)
    candidates = fetch_reference_candidates(q, ocr_lines=ocr_lines, max_candidates=5)
    assert len(candidates) == 1
    assert any("千本桜" in l.text for l in candidates[0].lines)


def test_untimed_gap_fill_asr_handles_repeated_identical_lines_and_auto_vocal_lang():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript
    from lyra_ocr.lyric.ref_align import align_and_fill_plain_reference

    transcript = ASRTranscript(
        segments=[
            ASRSegment(text="line 1", start_ms=0, end_ms=1500, language="en"),
            ASRSegment(text="chorus repeat", start_ms=2000, end_ms=3500, language="en"),
            ASRSegment(text="chorus repeat", start_ms=4000, end_ms=5500, language="en"),
            ASRSegment(text="line 4", start_ms=6000, end_ms=7500, language="en"),
        ],
        language="en",
    )
    cues = [
        LyricCue(0, 1500, "line 1", layer_id=1, lang="en"),
        LyricCue(6000, 7500, "line 4", layer_id=1, lang="en"),
    ]
    ref = ReferenceBundle(
        lines=[
            ReferenceLine(text="line 1"),
            ReferenceLine(text="chorus repeat"),
            ReferenceLine(text="chorus repeat"),
            ReferenceLine(text="line 4"),
        ],
        source="lrclib_plain",
        language="en",
    )
    out_cues, _ = align_and_fill_plain_reference(
        cues, [ref], asr_transcript=transcript, vocal_lang="auto"
    )
    inserted = [c for c in out_cues if c.text == "chorus repeat"]
    assert len(inserted) == 2
    assert [(c.start_ms, c.end_ms) for c in inserted] == [(2000, 3500), (4000, 5500)]
    assert all(c.timing_source == "asr" for c in inserted)


def test_untimed_gap_fill_skips_overlapping_unmatched_interior_ocr_cue():
    from lyra_ocr.lyric.ref_align import align_and_fill_plain_reference

    cues = [
        LyricCue(0, 2000, "line 1", layer_id=1, lang="en"),
        # Unmatched OCR cue occupying 2500..5500 inside the gap between line 1 and line 3
        LyricCue(2500, 5500, "garbled unrecognized ocr text", layer_id=1, lang="en"),
        LyricCue(6000, 8000, "line 3", layer_id=1, lang="en"),
    ]
    ref = ReferenceBundle(
        lines=[
            ReferenceLine(text="line 1"),
            ReferenceLine(text="line 2"),
            ReferenceLine(text="line 3"),
        ],
        source="lrclib_plain",
        language="en",
    )
    out_cues, _ = align_and_fill_plain_reference(cues, [ref])
    # Must not insert "line 2" over [2000, 6000] because it overlaps the unmatched OCR cue
    assert [c.text for c in out_cues] == [
        "line 1",
        "garbled unrecognized ocr text",
        "line 3",
    ]


def test_plain_manual_reference_below_coverage_gate_still_aligns():
    from lyra_ocr.lyric.ref_align import align_and_fill_plain_reference

    cues = [
        LyricCue(1000, 3000, "hello darlng tonight", layer_id=1, lang="en"),
        LyricCue(5000, 7000, "I will stay right here", layer_id=1, lang="en"),
        LyricCue(9000, 11000, "waiting for the sunrise", layer_id=1, lang="en"),
        LyricCue(13000, 15000, "dancing in the moonlight", layer_id=1, lang="en"),
    ]
    # Plain (untimed) manual reference covering 1/4 = 0.25 < 0.35
    manual_ref = ReferenceBundle(
        lines=[ReferenceLine(text="hello darling tonight")],
        source="manual",
        provider="manual",
        language="en",
    )
    out_cues, align_res = align_and_fill_plain_reference(cues, [manual_ref])
    assert align_res.replaced_count == 1
    assert out_cues[0].text == "hello darling tonight"
    assert [c.text for c in out_cues[1:]] == [
        "I will stay right here",
        "waiting for the sunrise",
        "dancing in the moonlight",
    ]


def test_parse_reference_query_preserves_diva_and_full_in_titles():
    q_diva = parse_reference_query("Beyonce - DIVA (Official Video)", channel="Beyonce")
    assert q_diva.track == "DIVA"

    q_full_moon = parse_reference_query("Artist - Full Moon (Lyrics)", channel="Artist")
    assert q_full_moon.track == "Full Moon"

    q_full_house = parse_reference_query("Artist - Full House", channel="Artist")
    assert q_full_house.track == "Full House"

    q_proj = parse_reference_query("Song Name [Project DIVA] (Lyrics)", channel="Artist")
    assert q_proj.track == "Song Name"


def test_fetch_reference_candidates_allows_tv_size_duration_diff_with_ocr(monkeypatch):
    from lyra_ocr.lyric.ref_providers import fetch_reference_candidates

    class FakeResp:
        def __init__(self, payload):
            self._payload = payload
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self):
            return json.dumps(self._payload).encode("utf-8")

    payload = [
        {
            "id": 900,
            "trackName": "千本桜",
            "artistName": "黒うさP",
            "duration": 244.0,
            "syncedLyrics": (
                "[00:01.00]Line one opening\n"
                "[00:05.00]Line two verse\n"
                "[00:09.00]Line three bridge\n"
                "[00:13.00]Line four chorus\n"
                "[00:17.00]Line five ending\n"
            ),
        }
    ]
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=6.0: FakeResp(payload))

    ocr_lines = [
        "Line one opening",
        "Line two verse",
        "Line three bridge",
        "Line four chorus",
        "Line five ending",
    ]
    tv_query = ReferenceQuery(track="Senbonzakura", artist="TV Size", duration_ms=90000)

    # With OCR lines, 154s duration delta (TV-size vs full song) must NOT drop the match.
    cands_with_ocr = fetch_reference_candidates(tv_query, ocr_lines=ocr_lines, max_candidates=5)
    assert len(cands_with_ocr) == 1
    assert cands_with_ocr[0].lines[0].text == "Line one opening"

    # Without OCR lines, diff > 60s without strong metadata match still drops the candidate.
    cands_no_ocr = fetch_reference_candidates(tv_query, ocr_lines=None, max_candidates=5)
    assert cands_no_ocr == []


def test_fetch_reference_candidates_caches_top_k_and_upgrades_single_cache(tmp_path: Path, monkeypatch):
    from lyra_ocr.lyric.ref_providers import fetch_reference_candidates

    cache_dir = reference_cache_dir(tmp_path)
    network_calls = [0]

    class FakeResp:
        def __init__(self, payload):
            self._payload = payload
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self):
            return json.dumps(self._payload).encode("utf-8")

    payload = [
        {
            "id": 1,
            "trackName": "Test Song",
            "artistName": "Test Artist",
            "duration": 180.0,
            "syncedLyrics": "[00:01.00]First candidate line\n",
        },
        {
            "id": 2,
            "trackName": "Test Song",
            "artistName": "Test Artist",
            "duration": 181.0,
            "plainLyrics": "Second candidate line\n",
        },
    ]
    import urllib.request
    def fake_urlopen(req, timeout=6.0):
        network_calls[0] += 1
        return FakeResp(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    q1 = ReferenceQuery(track="Test Song", artist="Test Artist", duration_ms=180000)
    cands1 = fetch_reference_candidates(q1, max_candidates=5, cache_dir=cache_dir)
    assert len(cands1) == 2
    calls_after_first = network_calls[0]
    assert calls_after_first >= 1

    # Second call with max_candidates=5 must hit cache with 0 new network requests
    cands2 = fetch_reference_candidates(q1, max_candidates=5, cache_dir=cache_dir)
    assert network_calls[0] == calls_after_first
    assert len(cands2) == 2
    assert cands2[0].lines[0].text == "First candidate line"
    assert cands2[1].lines[0].text == "Second candidate line"

    # Smaller max_candidates=1 also hits the multi-candidate cache
    cands_one = fetch_reference_candidates(q1, max_candidates=1, cache_dir=cache_dir)
    assert network_calls[0] == calls_after_first
    assert len(cands_one) == 1

    # Upgrading from a single-bundle cache entry written by fetch_reference_bundle
    q2 = ReferenceQuery(track="Test Song", artist="Other Artist", duration_ms=180000)
    b_single = fetch_reference_bundle(q2, cache_dir=cache_dir)
    assert b_single.lines
    calls_after_single = network_calls[0]
    assert calls_after_single > calls_after_first

    cands_upgraded = fetch_reference_candidates(q2, max_candidates=5, cache_dir=cache_dir)
    assert len(cands_upgraded) == 2
    calls_after_upgrade = network_calls[0]
    assert calls_after_upgrade > calls_after_single

    cands_upgraded_cached = fetch_reference_candidates(q2, max_candidates=5, cache_dir=cache_dir)
    assert network_calls[0] == calls_after_upgrade
    assert len(cands_upgraded_cached) == 2


def test_fill_reference_gaps_sets_provenance_and_review_required():
    cues = [
        LyricCue(start_ms=1000, end_ms=4000, text="First line here"),
        LyricCue(start_ms=10000, end_ms=13000, text="Third line here"),
    ]
    ref_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="First line here", start_ms=1000, end_ms=4000),
            ReferenceLine(text="Recovered second line", start_ms=5500, end_ms=8500),
            ReferenceLine(text="Third line here", start_ms=10000, end_ms=13000),
        ],
        source="lrclib_synced",
    )
    merged, gap_res = fill_reference_gaps(cues, ref_bundle, duration_ms=15000)

    assert gap_res.n_filled == 1
    filled = merged[1]
    assert filled.text == "Recovered second line"
    assert filled.text_source == "reference"
    assert filled.timing_source == "reference"
    assert filled.review_required is True
    assert filled.review_reasons == ["reference_gap_fill"]









