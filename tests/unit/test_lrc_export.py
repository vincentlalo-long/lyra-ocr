from pathlib import Path
import json
import pytest

from lyra_ocr.lyric.models import LyricCue, LrcMetadata, CorrectionInfo
from lyra_ocr.lyric.export import (
    _sanitize_tag_value,
    format_lrc_timestamp,
    write_lrc,
    write_lrc_layers,
    write_cues_json,
)



def test_format_lrc_timestamp():
    assert format_lrc_timestamp(0) == "[00:00.00]"
    assert format_lrc_timestamp(61234) == "[01:01.23]"
    assert format_lrc_timestamp(3600000) == "[60:00.00]"
    assert format_lrc_timestamp(-500) == "[00:00.00]"


def test_write_lrc_basic(tmp_path: Path):
    out_file = tmp_path / "test.lrc"
    metadata = LrcMetadata(
        title="Tell It to My Heart",
        artist="Taylor Dayne",
        album="",  # Should be omitted because empty
        by="Lyra OCR",
        offset_ms=0,
    )
    cues = [
        LyricCue(
            start_ms=18000,
            end_ms=23000,
            text="I FEEL THE NIGHT EXPLODE\n",
            confidence=0.99,
        ),
        LyricCue(
            start_ms=26000,
            end_ms=32000,
            text="WHEN WE'RE TOGETHER\r\n",
            confidence=0.97,
        ),
    ]

    write_lrc(out_file, cues, metadata)

    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    lines = content.strip().splitlines()

    assert lines[0] == "[ti:Tell It to My Heart]"
    assert lines[1] == "[ar:Taylor Dayne]"
    assert lines[2] == "[by:Lyra OCR]"
    assert lines[3] == "[offset:0]"
    assert "[al:" not in content
    assert lines[4] == "[00:18.00]I FEEL THE NIGHT EXPLODE"
    assert lines[5] == "[00:26.00]WHEN WE'RE TOGETHER"


def test_write_lrc_sanitization_and_sorting(tmp_path: Path):
    out_file = tmp_path / "test_sort.lrc"
    metadata = LrcMetadata(title="Song [Remix]", artist="Artist [feat. B]")
    # Out of order and with brackets in metadata and non-decreasing timestamp check
    cues = [
        LyricCue(start_ms=30000, end_ms=35000, text="Line 2", y_center=0.5),
        LyricCue(start_ms=10000, end_ms=15000, text="Line 1b", y_center=0.6),
        LyricCue(start_ms=10000, end_ms=15000, text="Line 1a", y_center=0.2),
        LyricCue(start_ms=10000, end_ms=15000, text="Line 1a", y_center=0.2),  # exact duplicate
    ]

    write_lrc(out_file, cues, metadata)
    content = out_file.read_text(encoding="utf-8")
    lines = content.strip().splitlines()

    # Sanitized brackets
    assert "[ti:Song  Remix ]" in lines
    assert "[ar:Artist  feat. B ]" in lines

    # Sorted by start_ms, then y_center
    assert lines[-3] == "[00:10.00]Line 1a"
    assert lines[-2] == "[00:10.00]Line 1b"
    assert lines[-1] == "[00:30.00]Line 2"


def test_write_cues_json(tmp_path: Path):
    out_file = tmp_path / "test.cues.json"
    metadata = LrcMetadata(title="Song", artist="Artist")
    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="Hello world",
            raw_text="Hello world",
            source_track_ids=[1],
            confidence=0.95,
            correction=CorrectionInfo(method="none", changed=False),
        )
    ]
    skipped = [{"track_id": 2, "reason": "non_lyric", "text": "Watermark"}]

    write_cues_json(
        out_file,
        cues,
        metadata,
        video_id="vid_123",
        video_path="/path/to/vid.mp4",
        duration_ms=120000,
        tracker="bytetrack",
        skipped=skipped,
    )

    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["video_id"] == "vid_123"
    assert data["tracker"] == "bytetrack"
    assert data["n_cues"] == 1
    assert data["cues"][0]["text"] == "Hello world"
    assert data["cues"][0]["correction"]["method"] == "none"
    assert data["skipped"][0]["track_id"] == 2


def test_write_lrc_layers_single_layer(tmp_path: Path):
    out_file = tmp_path / "song.lrc"
    metadata = LrcMetadata(title="Song", artist="Artist")
    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="Single layer line",
            layer_id=0,
            lang="en",
        )
    ]
    res = write_lrc_layers(out_file, cues, metadata)

    assert out_file.exists()
    assert not (tmp_path / "song.en.lrc").exists()
    assert res["primary"]["lang"] == "en"
    assert res["primary"]["path"] == str(out_file)
    assert len(res["layers"]) == 1
    assert res["layers"][0]["path"] == str(out_file)


def test_write_lrc_layers_multi_layer_romaji_priority(tmp_path: Path):
    out_file = tmp_path / "song.lrc"
    metadata = LrcMetadata(title="Song", artist="Artist")
    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="senbonzakura yoru ni magire",
            layer_id=0,
            lang="ja-Latn",
        ),
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="千本桜 夜ニ紛レ",
            layer_id=1,
            lang="ja",
        ),
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="A thousand cherry trees",
            layer_id=2,
            lang="en",
        ),
    ]
    # By default ('auto'), original script ('ja') wins cleanly over Romaji and English when cue counts match
    res = write_lrc_layers(out_file, cues, metadata)

    assert out_file.exists()
    assert (tmp_path / "song.ja-Latn.lrc").exists()
    assert (tmp_path / "song.ja.lrc").exists()
    assert (tmp_path / "song.en.lrc").exists()

    assert res["primary"]["lang"] == "ja"
    assert res["primary"]["path"] == str(out_file)
    assert len(res["layers"]) == 3
    assert out_file.read_text(encoding="utf-8") == (tmp_path / "song.ja.lrc").read_text(encoding="utf-8")

    # When preferred_lang="ja-Latn" is specified, Romaji is chosen as primary
    out_romaji = tmp_path / "song_romaji.lrc"
    res_romaji = write_lrc_layers(out_romaji, cues, metadata, preferred_lang="ja-Latn")
    assert res_romaji["primary"]["lang"] == "ja-Latn"
    assert out_romaji.read_text(encoding="utf-8") == (tmp_path / "song_romaji.ja-Latn.lrc").read_text(encoding="utf-8")


def test_write_lrc_layers_strict_one_file_per_language(tmp_path: Path):
    out_file = tmp_path / "song.lrc"
    metadata = LrcMetadata(title="Song", artist="Artist")
    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="First English Layer",
            layer_id=0,
            lang="en",
        ),
        LyricCue(
            start_ms=4000,
            end_ms=6000,
            text="Second English Layer",
            layer_id=1,
            lang="en",
        ),
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="千本桜 夜ニ紛レ",
            layer_id=2,
            lang="ja",
        ),
    ]
    res = write_lrc_layers(out_file, cues, metadata)

    assert out_file.exists()
    assert (tmp_path / "song.en.lrc").exists()
    assert (tmp_path / "song.ja.lrc").exists()
    assert not (tmp_path / "song.en-2.lrc").exists()
    assert len(res["layers"]) == 2
    en_content = (tmp_path / "song.en.lrc").read_text(encoding="utf-8")
    assert "First English Layer" in en_content
    assert "Second English Layer" in en_content


def test_write_cues_json_with_layers_metadata(tmp_path: Path):
    out_file = tmp_path / "test.cues.json"
    metadata = LrcMetadata(title="Song", artist="Artist")
    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="Hello world",
            layer_id=0,
            lang="en",
        )
    ]
    layers = [
        {
            "layer_id": 0,
            "lang": "en",
            "path": "/tmp/test.lrc",
            "n_cues": 1,
        }
    ]
    write_cues_json(
        out_file,
        cues,
        metadata,
        video_id="vid_123",
        video_path="/path/to/vid.mp4",
        duration_ms=120000,
        tracker="bytetrack",
        skipped=[],
        layers=layers,
        primary_lang="en",
    )

    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["primary_lang"] == "en"
    assert len(data["layers"]) == 1
    assert data["layers"][0]["lang"] == "en"


def test_write_lrc_enhanced_karaoke_tags(tmp_path: Path):
    out_file = tmp_path / "enhanced.lrc"
    metadata = LrcMetadata(title="Song", artist="Artist")
    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="Hello beautiful world",
            words=[
                {"word": "Hello", "start_ms": 1000, "end_ms": 1500},
                {"word": "beautiful", "start_ms": 1500, "end_ms": 2300},
                {"word": "world", "start_ms": 2300, "end_ms": 3000},
            ],
        )
    ]

    write_lrc(out_file, cues, metadata, enhanced=True)
    content = out_file.read_text(encoding="utf-8")
    assert "[00:01.00]<00:01.00>Hello <00:01.50>beautiful <00:02.30>world" in content


def test_write_lrc_layers_coverage_primary_selection(tmp_path: Path):
    out_file = tmp_path / "song.lrc"
    metadata = LrcMetadata(title="English Song", artist="Artist")
    # 30 'en' cues and 2 stray 'ja-Latn' cues (verification step 2)
    en_cues = [
        LyricCue(
            start_ms=i * 2000,
            end_ms=i * 2000 + 1500,
            text=f"English line {i}",
            layer_id=0,
            lang="en",
        )
        for i in range(30)
    ]
    romaji_cues_2 = [
        LyricCue(
            start_ms=65000 + i * 2000,
            end_ms=65000 + i * 2000 + 1500,
            text=f"one more time {i}",
            layer_id=1,
            lang="ja-Latn",
        )
        for i in range(2)
    ]
    res_2 = write_lrc_layers(out_file, en_cues + romaji_cues_2, metadata)
    assert res_2["primary"]["lang"] == "en"

    # Multi-layer with 5 'ja-Latn' cues (>= 4 cues so both layers output .<lang>.lrc)
    out_multi = tmp_path / "multi.lrc"
    romaji_cues_5 = [
        LyricCue(
            start_ms=65000 + i * 2000,
            end_ms=65000 + i * 2000 + 1500,
            text=f"one more time {i}",
            layer_id=1,
            lang="ja-Latn",
        )
        for i in range(5)
    ]
    res_5 = write_lrc_layers(out_multi, en_cues + romaji_cues_5, metadata)
    assert res_5["primary"]["lang"] == "en"
    assert (tmp_path / "multi.en.lrc").exists()
    assert (tmp_path / "multi.ja-Latn.lrc").exists()
    assert out_multi.read_text(encoding="utf-8") == (tmp_path / "multi.en.lrc").read_text(encoding="utf-8")


def test_sanitize_tag_value_strips_control_characters_and_brackets():
    raw = "Artist\r\n\t\x00 [Feat. Singer] \x1f\x7f"
    sanitized = _sanitize_tag_value(raw)
    assert "[" not in sanitized
    assert "]" not in sanitized
    assert "\r" not in sanitized
    assert "\n" not in sanitized
    assert "\t" not in sanitized
    assert "\x00" not in sanitized
    assert "\x1f" not in sanitized
    assert "\x7f" not in sanitized
    assert sanitized == "Artist  Feat. Singer  "


def test_write_lrc_enhanced_tags(tmp_path: Path):
    out_file = tmp_path / "enhanced.lrc"
    metadata = LrcMetadata(title="Song", artist="Artist")
    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="Hello world",
            words=[
                {"word": "Hello", "start_ms": 1000, "end_ms": 1800},
                {"word": "world", "start_ms": 1900, "end_ms": 3000},
            ],
        )
    ]
    write_lrc(out_file, cues, metadata, enhanced=True)
    content = out_file.read_text(encoding="utf-8")
    assert "<00:01.00>Hello <00:01.90>world" in content


def test_write_lrc_layers_und_latn_export(tmp_path: Path):
    out_file = tmp_path / "song.lrc"
    metadata = LrcMetadata(title="Tagalog Song", artist="Artist")
    cues = [
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="Palayo sa mundo nang hindi nalalaman",
            layer_id=0,
            lang="und-Latn",
        ),
        LyricCue(
            start_ms=4000,
            end_ms=6000,
            text="Aku ingin selalu bersama kamu di sini",
            layer_id=0,
            lang="und-Latn",
        ),
    ]
    res = write_lrc_layers(out_file, cues, metadata)
    assert res["primary"]["lang"] == "und-Latn"
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "Palayo sa mundo nang hindi nalalaman" in content
    assert "Aku ingin selalu bersama kamu di sini" in content

    # Multi-layer: und-Latn + en must produce separate .und-Latn.lrc and .en.lrc files
    multi_file = tmp_path / "multi.lrc"
    multi_cues = [
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="Palayo sa mundo nang hindi nalalaman",
            layer_id=0,
            lang="und-Latn",
            y_center=0.80,
        ),
        LyricCue(
            start_ms=4000,
            end_ms=6000,
            text="Aku ingin selalu bersama kamu di sini",
            layer_id=0,
            lang="und-Latn",
            y_center=0.80,
        ),
        LyricCue(
            start_ms=1000,
            end_ms=3000,
            text="Away from the world without knowing",
            layer_id=1,
            lang="en",
            y_center=0.20,
        ),
        LyricCue(
            start_ms=4000,
            end_ms=6000,
            text="I always want to be with you here",
            layer_id=1,
            lang="en",
            y_center=0.20,
        ),
    ]
    multi_res = write_lrc_layers(multi_file, multi_cues, metadata)
    assert (tmp_path / "multi.und-Latn.lrc").exists()
    assert (tmp_path / "multi.en.lrc").exists()
    assert {layer["lang"] for layer in multi_res["layers"]} == {"und-Latn", "en"}


def test_enhanced_lrc_cjk_preserves_text_verbatim_without_spaces(tmp_path: Path):
    import re

    cue = LyricCue(
        1000,
        3000,
        "愛してる",
        lang="ja",
        words=[
            {"word": ch, "start_ms": 1000 + i * 400, "end_ms": 1400 + i * 400}
            for i, ch in enumerate("愛してる")
        ],
    )
    out = tmp_path / "ja.lrc"
    write_lrc(out, [cue], LrcMetadata(), enhanced=True)
    line = [l for l in out.read_text(encoding="utf-8").splitlines() if l.startswith("[00:01")][0]
    assert "<00:01.00>愛<00:01.40>し<00:01.80>て<00:02.20>る" in line
    stripped = re.sub(r"\[[^\]]+\]|<[^>]+>", "", line)
    assert stripped == "愛してる"


def test_enhanced_lrc_falls_back_to_line_level_on_mismatch_or_zero_ms_word(tmp_path: Path):
    cues = [
        LyricCue(
            1000,
            3000,
            "Goodbye world",
            lang="en",
            words=[
                {"word": "Hello", "start_ms": 1000, "end_ms": 1800},
                {"word": "world", "start_ms": 1900, "end_ms": 3000},
            ],
        ),
        LyricCue(
            4000,
            6000,
            "Zero duration word",
            lang="en",
            words=[
                {"word": "Zero", "start_ms": 4000, "end_ms": 4000},
                {"word": "duration", "start_ms": 4000, "end_ms": 5000},
                {"word": "word", "start_ms": 5000, "end_ms": 6000},
            ],
        ),
        LyricCue(7000, 8000, "outside", words=[{"word": "outside", "start_ms": 7100, "end_ms": 9000}]),
    ]
    assert cues[-1].to_dict()["words"] == []
    out = tmp_path / "fallback.lrc"
    write_lrc(out, cues, LrcMetadata(), enhanced=True)
    lines = [l for l in out.read_text(encoding="utf-8").splitlines() if l.startswith("[00:0")]
    assert lines == [
        "[00:01.00]Goodbye world",
        "[00:04.00]Zero duration word",
        "[00:07.00]outside",
    ]


def test_write_lrc_layers_returns_exported_cues_and_consolidate_flag(tmp_path: Path):
    out_file = tmp_path / "song.lrc"
    en_cues = [
        LyricCue(start_ms=i * 2000, end_ms=i * 2000 + 1500, text=f"English line {i}", layer_id=0, lang="en")
        for i in range(10)
    ]
    ghost_cues = [
        LyricCue(start_ms=50000, end_ms=52000, text="Ghost line", layer_id=1, lang="ja")
    ]
    res = write_lrc_layers(out_file, en_cues + ghost_cues, LrcMetadata(), consolidate=True)
    assert "cues" in res
    assert len(res["cues"]) == 10
    assert all(c.lang == "en" for c in res["cues"])

    out_no_cons = tmp_path / "no_cons.lrc"
    res2 = write_lrc_layers(out_no_cons, en_cues[:2], LrcMetadata(), consolidate=False)
    assert len(res2["cues"]) == 2


