"""Unit tests for web LRC API: lossless cue metadata saving and enhanced LRC export."""

import json
from pathlib import Path
import urllib.request

import pytest

from lyra_ocr.lyric.build import build_lrc_from_artifacts
from lyra_ocr.lyric.models import CorrectionConfig, CorrectionInfo, LyricCue, ReferenceConfig
from lyra_ocr.web.server import create_server


def http_request(url: str, data: dict | None = None, method: str | None = None):
    body = json.dumps(data).encode("utf-8") if data is not None else None
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method=method
    )
    with urllib.request.urlopen(req) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


@pytest.fixture
def lrc_api_url(tmp_path: Path):
    import threading

    server = create_server("127.0.0.1", 0, workspace_root=tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}/api/lrc"
    finally:
        server.shutdown()
        server.server_close()


def test_lyric_cue_from_dict_preserves_all_metadata():
    cue_dict = {
        "start_ms": 1500,
        "end_ms": 4200,
        "text": "  Sample Lyric Line  ",
        "raw_text": "Sample Lyric Line",
        "source_track_ids": [101, 102],
        "source_segment_ids": [1, 2],
        "confidence": 0.98,
        "decision": "accept",
        "review_required": False,
        "bbox": [10, 20, 300, 80],
        "x_center": 0.45,
        "y_center": 0.85,
        "correction": {
            "method": "dictionary",
            "changed": True,
            "confidence": 0.92,
            "diff": "-Line +Line",
        },
        "qa_flags": ["multiline_merged", "high_confidence"],
        "ocr_confidence": 0.96,
        "text_quality": 0.91,
        "layer_id": 1,
        "lang": "en",
        "text_source": "reference",
        "timing_source": "asr",
        "audio_evidence": "voiced",
        "review_reasons": ["reference_uncertain"],
        "words": [
            {"word": "Sample", "start_ms": 1500, "end_ms": 2200},
            {"word": "Lyric", "start_ms": 2300, "end_ms": 3100},
            {"word": "Line", "start_ms": 3200, "end_ms": 4200},
        ],
    }

    cue = LyricCue.from_dict(cue_dict)
    assert cue.start_ms == 1500
    assert cue.end_ms == 4200
    assert cue.text == "Sample Lyric Line"
    assert cue.raw_text == "Sample Lyric Line"
    assert cue.source_track_ids == [101, 102]
    assert cue.source_segment_ids == [1, 2]
    assert cue.confidence == 0.98
    assert cue.bbox == [10, 20, 300, 80]
    assert cue.x_center == 0.45
    assert cue.y_center == 0.85
    assert isinstance(cue.correction, CorrectionInfo)
    assert cue.correction.method == "dictionary"
    assert cue.correction.changed is True
    assert cue.qa_flags == ["multiline_merged", "high_confidence"]
    assert cue.ocr_confidence == 0.96
    assert cue.text_quality == 0.91
    assert cue.layer_id == 1
    assert cue.lang == "en"
    assert len(cue.words) == 3
    assert cue.words[0]["word"] == "Sample"
    assert cue.text_source == "reference"
    assert cue.timing_source == "asr"
    assert cue.audio_evidence == "voiced"
    assert cue.review_reasons == ["reference_uncertain"]
    assert LyricCue.from_dict(cue.to_dict()) == cue

    # Alias track_ids and segment_ids fallback
    cue2 = LyricCue.from_dict({
        "start_ms": 100,
        "end_ms": 200,
        "text": "test",
        "track_ids": [42],
        "segment_ids": [7],
    })
    assert cue2.source_track_ids == [42]
    assert cue2.source_segment_ids == [7]


def test_lyric_cue_legacy_defaults():
    cue = LyricCue.from_dict({"start_ms": 1000, "end_ms": 2000, "text": "hello"})
    assert cue.text_source == "ocr"
    assert cue.timing_source == "ocr"
    assert cue.audio_evidence == "missing"
    assert cue.review_reasons == []
    assert cue.ocr_confidence is None
    cue.review_reasons.append("uncertain")
    assert LyricCue(1000, 2000, "hello").review_reasons == []


def test_lyric_cue_from_dict_deep_copies_words():
    word = {"word": "hello", "start_ms": 1000, "end_ms": 2000, "metadata": {"scores": [0.9]}}
    cue = LyricCue.from_dict({"start_ms": 1000, "end_ms": 2000, "text": "hello", "words": [word]})
    cue.words[0]["start_ms"] = 1500
    cue.words[0]["metadata"]["scores"].append(0.5)
    assert word["start_ms"] == 1000
    assert word["metadata"]["scores"] == [0.9]


def test_lyric_enhancement_config_defaults():
    correction = CorrectionConfig()
    assert correction.enable_nlp_on_primary is False
    assert correction.enable_nlp_on_secondary_en is True
    reference = ReferenceConfig()
    assert reference.enable_asr_text_replacement is False
    assert reference.vocal_lang == "auto"
    assert reference.enable_vocal_gap_audit is True
    assert reference.min_whole_song_ocr_coverage == 0.35


def test_web_save_preserves_words_qa_flags_and_enhanced_lrc(tmp_path: Path):
    server = create_server("127.0.0.1", 0, workspace_root=tmp_path)
    import threading
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        host, port = server.server_address
        base_url = f"http://{host}:{port}"

        out_lrc = tmp_path / "song.lrc"
        out_cues = tmp_path / "song.cues.json"

        # Prepopulate existing cues.json
        cues_data = {
            "video_id": "vid_test",
            "video_path": "vid_test.mp4",
            "duration_ms": 60000,
            "tracker": "bytetrack",
            "enhanced": True,
            "cues": [
                {
                    "start_ms": 1000,
                    "end_ms": 3000,
                    "text": "Hello world",
                    "bbox": [10, 20, 100, 50],
                    "x_center": 0.5,
                    "y_center": 0.8,
                    "qa_flags": ["verified"],
                    "ocr_confidence": 0.95,
                    "text_quality": 0.92,
                    "words": [
                        {"word": "Hello", "start_ms": 1000, "end_ms": 1800},
                        {"word": "world", "start_ms": 1900, "end_ms": 3000},
                    ],
                }
            ],
            "metadata": {"title": "Test Title", "artist": "Test Artist"},
        }
        out_cues.write_text(json.dumps(cues_data), encoding="utf-8")
        out_lrc.write_text("[ti:Test Title]\n[00:01.00]Hello world\n", encoding="utf-8")

        save_payload = {
            "out_lrc": str(out_lrc),
            "cues": [
                {
                    "start_ms": 1000,
                    "end_ms": 3000,
                    "text": "Hello world EDITED",
                    "bbox": [10, 20, 100, 50],
                    "x_center": 0.5,
                    "y_center": 0.8,
                    "qa_flags": ["verified", "edited"],
                    "ocr_confidence": 0.95,
                    "text_quality": 0.92,
                    "text_source": "reference",
                    "timing_source": "asr",
                    "audio_evidence": "voiced",
                    "review_reasons": ["reference_uncertain"],
                    "words": [
                        {"word": "Hello", "start_ms": 1000, "end_ms": 1800},
                        {"word": "world", "start_ms": 1900, "end_ms": 2500},
                        {"word": "EDITED", "start_ms": 2600, "end_ms": 3000},
                    ],
                }
            ],
            "metadata": {"title": "Test Title", "artist": "Test Artist"},
            "enhanced": True,
        }

        status, resp = http_request(f"{base_url}/api/lrc/save", data=save_payload, method="POST")
        assert status == 200
        assert resp.get("ok") is True

        # Verify cues.json retained words, bbox, qa_flags
        saved_cues = json.loads(out_cues.read_text(encoding="utf-8"))
        saved_cue = saved_cues["cues"][0]
        assert saved_cue["text"] == "Hello world EDITED"
        assert saved_cue["bbox"] == [10, 20, 100, 50]
        assert saved_cue["qa_flags"] == ["verified", "edited"]
        assert saved_cue["ocr_confidence"] == 0.95
        assert saved_cue["text_quality"] == 0.92
        assert saved_cue["text_source"] == "reference"
        assert saved_cue["timing_source"] == "asr"
        assert saved_cue["audio_evidence"] == "voiced"
        assert saved_cue["review_reasons"] == ["reference_uncertain"]
        assert len(saved_cue["words"]) == 3
        assert saved_cue["words"][2]["word"] == "EDITED"

        # Verify enhanced LRC tags were written
        lrc_text = out_lrc.read_text(encoding="utf-8")
        assert "<00:01.00>Hello <00:01.90>world <00:02.60>EDITED" in lrc_text
    finally:
        server.shutdown()
        server.server_close()

def test_web_save_can_disable_enhanced_lrc(tmp_path: Path):
    server = create_server("127.0.0.1", 0, workspace_root=tmp_path)
    import threading
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        host, port = server.server_address
        base_url = f"http://{host}:{port}"

        out_lrc = tmp_path / "song2.lrc"
        out_cues = tmp_path / "song2.cues.json"

        # Prepopulate existing cues.json WITH ENHANCED=TRUE
        cues_data = {
            "video_id": "vid_test2",
            "video_path": "vid_test2.mp4",
            "duration_ms": 60000,
            "tracker": "bytetrack",
            "enhanced": True,
            "options": {"enhanced": True},
            "cues": [
                {
                    "start_ms": 1000,
                    "end_ms": 3000,
                    "text": "Hello world",
                    "words": [
                        {"word": "Hello", "start_ms": 1000, "end_ms": 1800},
                        {"word": "world", "start_ms": 1900, "end_ms": 3000},
                    ],
                }
            ],
            "metadata": {"title": "Test Title", "artist": "Test Artist"},
        }
        out_cues.write_text(json.dumps(cues_data), encoding="utf-8")
        out_lrc.write_text("[ti:Test Title]\n[00:01.00]<00:01.00>Hello <00:01.90>world\n", encoding="utf-8")

        # Explicitly pass enhanced: False in save_payload
        save_payload = {
            "out_lrc": str(out_lrc),
            "cues": [
                {
                    "start_ms": 1000,
                    "end_ms": 3000,
                    "text": "Hello world",
                    "words": [
                        {"word": "Hello", "start_ms": 1000, "end_ms": 1800},
                        {"word": "world", "start_ms": 1900, "end_ms": 3000},
                    ],
                }
            ],
            "metadata": {"title": "Test Title", "artist": "Test Artist"},
            "enhanced": False,
        }

        status, resp = http_request(f"{base_url}/api/lrc/save", data=save_payload, method="POST")
        assert status == 200
        assert resp.get("ok") is True

        # Verify enhanced LRC tags were NOT written because enhanced was explicitly False
        lrc_text = out_lrc.read_text(encoding="utf-8")
        assert "<00:01.00>" not in lrc_text
        assert "[00:01.00]Hello world" in lrc_text

        saved_cues2 = json.loads(out_cues.read_text(encoding="utf-8"))
        assert saved_cues2.get("enhanced") is False
        assert (saved_cues2.get("options") or {}).get("enhanced") is False

        # Third save: omit enhanced completely, editing only text
        save_payload3 = {
            "out_lrc": str(out_lrc),
            "cues": [
                {
                    "start_ms": 1000,
                    "end_ms": 3000,
                    "text": "Hello world THIRD",
                    "words": [
                        {"word": "Hello", "start_ms": 1000, "end_ms": 1800},
                        {"word": "world", "start_ms": 1900, "end_ms": 2500},
                        {"word": "THIRD", "start_ms": 2600, "end_ms": 3000},
                    ],
                }
            ],
            "metadata": {"title": "Test Title", "artist": "Test Artist"},
        }
        status3, resp3 = http_request(f"{base_url}/api/lrc/save", data=save_payload3, method="POST")
        assert status3 == 200
        assert resp3.get("ok") is True

        # Verify enhanced tags remain disabled
        lrc_text3 = out_lrc.read_text(encoding="utf-8")
        assert "<00:01.00>" not in lrc_text3
        assert "[00:01.00]Hello world THIRD" in lrc_text3
        saved_cues3 = json.loads(out_cues.read_text(encoding="utf-8"))
        assert saved_cues3.get("enhanced") is False
        assert (saved_cues3.get("options") or {}).get("enhanced") is False
    finally:
        server.shutdown()
        server.server_close()


def test_legacy_lrc_cache_preserves_web_edits(tmp_path: Path, lrc_api_url: str):
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    (art_dir / "manifest.json").write_text(json.dumps({"video_id": "song"}), encoding="utf-8")
    original_text = "Original lyric line"
    tracks = {"tracks": [{
        "track_id": 1,
        "start_ms": 1000,
        "end_ms": 3000,
        "label": "lyric",
        "decision": "accept",
        "confidence": 0.98,
        "features": {"dominant_text": original_text},
    }]}
    (art_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    out_lrc = tmp_path / "song.lrc"
    out_cues = out_lrc.with_suffix(".cues.json")
    assert build_lrc_from_artifacts(art_dir, out_lrc)["n_cues"] == 1

    legacy_cues = json.loads(out_cues.read_text(encoding="utf-8"))
    legacy_options = legacy_cues["options"]
    for field in ("enable_nlp_on_primary", "enable_nlp_on_secondary_en"):
        del legacy_options["correction_config"][field]
    for field in ("enable_asr_text_replacement", "vocal_lang", "enable_vocal_gap_audit", "min_whole_song_ocr_coverage"):
        del legacy_options["reference_config"][field]
    for field in ("text_source", "timing_source", "audio_evidence", "review_reasons"):
        del legacy_cues["cues"][0][field]
    out_cues.write_text(json.dumps(legacy_cues), encoding="utf-8")

    status, loaded = http_request(f"{lrc_api_url}?path=song.lrc")
    assert status == 200
    assert loaded["cues"][0]["text"] == original_text
    edited_text = "Edited lyric line"
    loaded["cues"][0]["text"] = edited_text
    status, response = http_request(f"{lrc_api_url}/save", data={
        "out_lrc": "song.lrc",
        "cues": loaded["cues"],
        "metadata": loaded["metadata"],
    })
    assert status == 200
    assert response["ok"] is True
    saved_lrc = out_lrc.read_bytes()
    saved_cues = out_cues.read_bytes()
    assert edited_text.encode("utf-8") in saved_lrc
    assert json.loads(saved_cues)["cues"][0]["text"] == edited_text
    assert json.loads(saved_cues)["options"] == legacy_options

    result = build_lrc_from_artifacts(art_dir, out_lrc)
    assert result["cached"] is True
    assert out_lrc.read_bytes() == saved_lrc
    assert out_cues.read_bytes() == saved_cues

    result = build_lrc_from_artifacts(art_dir, out_lrc, reference_config=ReferenceConfig(vocal_lang="ja"))
    assert result["cached"] is False
    assert original_text in out_lrc.read_text(encoding="utf-8")
    assert json.loads(out_cues.read_bytes())["cues"][0]["text"] == original_text


@pytest.mark.parametrize("from_artifacts", [True, False], ids=["artifacts", "video"])
@pytest.mark.parametrize(
    ("audio_options", "enable_asr", "enable_audio_align", "vocal_lang"),
    [
        pytest.param({}, True, True, "auto", id="defaults"),
        pytest.param(
            {"vocal_lang": "ja", "enable_asr": False, "enable_audio_align": False},
            False, False, "ja", id="explicit",
        ),
    ],
)
def test_web_generate_lrc_forwards_build_options(
    tmp_path: Path, from_artifacts, audio_options, enable_asr, enable_audio_align, vocal_lang
):
    from unittest.mock import patch

    server = create_server("127.0.0.1", 0, workspace_root=tmp_path)
    import threading
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        host, port = server.server_address
        base_url = f"http://{host}:{port}"

        if from_artifacts:
            art_dir = tmp_path / "artifacts"
            art_dir.mkdir()
            builder = "build_lrc_from_artifacts"
            source = {"artifact_dir": str(art_dir)}
        else:
            video_path = tmp_path / "song.mp4"
            video_path.touch()
            builder = "build_lrc_from_video"
            source = {"video_path": str(video_path)}

        with patch(f"lyra_ocr.web.lrc_api.{builder}", autospec=True) as mock_build:
            mock_build.return_value = {
                "ok": True,
                "out_lrc": str(tmp_path / "artifacts" / "test.lrc"),
                "out_cues_json": str(tmp_path / "artifacts" / "test.cues.json"),
                "lrc_text": "[00:01.00]<00:01.00>word",
                "cues": [],
                "n_cues": 0,
            }

            gen_payload = {**source, **audio_options, "enhanced": True}
            status, resp = http_request(f"{base_url}/api/lrc/generate", data=gen_payload, method="POST")
            assert status == 200
            assert resp.get("ok") is True
            mock_build.assert_called_once()
            _, kwargs = mock_build.call_args
            assert kwargs.get("enhanced") is True
            config = kwargs["reference_config"]
            assert isinstance(config, ReferenceConfig)
            assert config.enable_asr is enable_asr
            assert config.enable_audio_align is enable_audio_align
            assert config.vocal_lang == vocal_lang
            assert {"enable_asr", "enable_audio_align", "vocal_lang"}.isdisjoint(kwargs)

    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("option", ["enable_asr", "enable_audio_align"])
@pytest.mark.parametrize("invalid", ["false", 0, 1, None, [], {}])
def test_web_generate_lrc_rejects_nonboolean_audio_options(tmp_path: Path, lrc_api_url: str, option, invalid):
    from unittest.mock import patch
    from urllib.error import HTTPError

    with patch("lyra_ocr.web.lrc_api.build_lrc_from_artifacts") as mock_build:
        mock_build.return_value = {"out_lrc": str(tmp_path / "song.lrc"), "out_cues_json": str(tmp_path / "song.cues.json")}
        with pytest.raises(HTTPError) as error:
            http_request(f"{lrc_api_url}/generate", data={"artifact_dir": ".", option: invalid})
        assert error.value.code == 400
        assert option in json.load(error.value)["error"]
        mock_build.assert_not_called()


def test_web_security_path_traversal_cors_and_file_type_guards(tmp_path: Path):
    import threading
    import urllib.error

    server = create_server("127.0.0.1", 0, workspace_root=tmp_path)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        host, port = server.server_address
        base_url = f"http://{host}:{port}"

        outside = tmp_path.parent / f"lyra_escape_{tmp_path.name}.lrc"
        if outside.exists():
            outside.unlink()

        # 1. Path traversal in POST /api/lrc/save must be rejected with 400 and never write outside root
        with pytest.raises(urllib.error.HTTPError) as exc:
            http_request(
                f"{base_url}/api/lrc/save",
                data={"out_lrc": str(outside), "lrc_text": "[00:01.00]pwned"},
                method="POST",
            )
        assert exc.value.code == 400
        assert not outside.exists()

        # 2. CORS must NOT return wildcard '*' for untrusted origins, and MUST reflect local loopback
        evil_req = urllib.request.Request(
            f"{base_url}/api/artifacts",
            headers={"Origin": "https://evil.example"},
        )
        with urllib.request.urlopen(evil_req) as resp:
            assert resp.headers.get("Access-Control-Allow-Origin") is None

        local_req = urllib.request.Request(
            f"{base_url}/api/artifacts",
            headers={"Origin": f"http://127.0.0.1:{port}"},
        )
        with urllib.request.urlopen(local_req) as resp:
            assert resp.headers.get("Access-Control-Allow-Origin") == f"http://127.0.0.1:{port}"

        # 3. Non-media / non-image files (.env) must be rejected on /api/media and /api/frame
        (tmp_path / ".env").write_text("SECRET=123\n", encoding="utf-8")
        with pytest.raises(urllib.error.HTTPError) as exc_media:
            urllib.request.urlopen(f"{base_url}/api/media?path=.env")
        assert exc_media.value.code == 403

        with pytest.raises(urllib.error.HTTPError) as exc_frame:
            urllib.request.urlopen(f"{base_url}/api/frame?dir=.&file=.env")
        assert exc_frame.value.code == 403

        # 4. index.html #lrcCorrectSelect must send backend-supported values only
        with urllib.request.urlopen(f"{base_url}/") as resp:
            html = resp.read().decode("utf-8")
        assert 'value="dictionary"' in html
        assert 'value="consensus"' in html
        assert 'value="none"' in html
        assert 'value="frequency"' not in html
        assert 'value="levenshtein"' not in html
    finally:
        server.shutdown()
        server.server_close()


def test_web_save_clears_stale_words_and_syncs_cues_json(tmp_path: Path, lrc_api_url: str):
    out_lrc = tmp_path / "reconcile.lrc"
    out_cues = tmp_path / "reconcile.cues.json"

    # 10 English cues (one with edited text and stale words) + 1 ghost ja cue that write_lrc_layers filters out
    cues_payload = [
        {
            "start_ms": 1000,
            "end_ms": 3000,
            "text": "Edited lyric text",
            "layer_id": 0,
            "lang": "en",
            "words": [
                {"word": "Original", "start_ms": 1000, "end_ms": 1800},
                {"word": "lyric", "start_ms": 1900, "end_ms": 3000},
            ],
        }
    ] + [
        {
            "start_ms": (i + 2) * 2000,
            "end_ms": (i + 2) * 2000 + 1500,
            "text": f"Line number {i}",
            "layer_id": 0,
            "lang": "en",
        }
        for i in range(9)
    ] + [
        {
            "start_ms": 50000,
            "end_ms": 52000,
            "text": "ゴースト",
            "layer_id": 1,
            "lang": "ja",
        }
    ]

    status, resp = http_request(
        f"{lrc_api_url}/save",
        data={
            "out_lrc": str(out_lrc),
            "cues": cues_payload,
            "metadata": {"title": "Sync Test"},
            "enhanced": True,
        },
        method="POST",
    )
    assert status == 200
    assert resp.get("ok") is True

    # Stale words must be cleared and not written as enhanced tags
    lrc_text = out_lrc.read_text(encoding="utf-8")
    assert "[00:01.00]Edited lyric text" in lrc_text
    assert "<00:01.00>Original" not in lrc_text

    # .cues.json must have stale words cleared AND match the filtered/exported cues from write_lrc_layers
    saved = json.loads(out_cues.read_text(encoding="utf-8"))
    assert len(saved["cues"]) == 10
    assert saved["cues"][0]["text"] == "Edited lyric text"
    assert saved["cues"][0]["words"] == []


def test_web_save_no_consolidate_preserves_ref_metadata_and_keeps_lrc_consistent(tmp_path: Path, lrc_api_url: str):
    from unittest.mock import patch
    from lyra_ocr.lyric.export import write_lrc_layers as real_write_lrc_layers

    out_lrc = tmp_path / "keep_meta.lrc"
    out_cues = tmp_path / "keep_meta.cues.json"
    out_cues.write_text(
        json.dumps({
            "video_id": "vid_meta",
            "video_path": "vid_meta.mp4",
            "duration_ms": 60000,
            "tracker": "bytetrack",
            "enhanced": False,
            "has_labels": True,
            "reference_source": "lrclib_synced",
            "n_reference_matches": 12,
            "n_reference_gap_fills": 3,
            "reference_warnings": ["gap_overlap"],
            "cues": [],
            "metadata": {"title": "Meta Song"},
        }),
        encoding="utf-8",
    )

    with patch("lyra_ocr.web.lrc_api.write_lrc_layers", wraps=real_write_lrc_layers) as mock_write:
        status, resp = http_request(
            f"{lrc_api_url}/save",
            data={
                "out_lrc": str(out_lrc),
                "lrc_text": "[00:01.00]STALE RAW TEXT THAT MUST NOT WIN\n",
                "cues": [
                    {"start_ms": 1000, "end_ms": 3000, "text": "Fresh cue line", "layer_id": 0, "lang": "en"},
                ],
                "metadata": {"title": "Meta Song"},
            },
            method="POST",
        )
    assert status == 200
    assert resp["ok"] is True
    mock_write.assert_called_once()
    assert mock_write.call_args.kwargs.get("consolidate") is False

    lrc_text = out_lrc.read_text(encoding="utf-8")
    assert "Fresh cue line" in lrc_text
    assert "STALE RAW TEXT" not in lrc_text

    saved = json.loads(out_cues.read_text(encoding="utf-8"))
    assert saved["has_labels"] is True
    assert saved["reference_source"] == "lrclib_synced"
    assert saved["n_reference_matches"] == 12
    assert saved["n_reference_gap_fills"] == 3
    assert saved["reference_warnings"] == ["gap_overlap"]


def test_web_save_preserves_preferred_lang_from_existing_cues_and_payload(tmp_path: Path, lrc_api_url: str):
    out_lrc = tmp_path / "pref_save.lrc"
    out_cues = tmp_path / "pref_save.cues.json"
    out_cues.write_text(
        json.dumps({
            "video_id": "vid_pref",
            "preferred_lang": "en",
            "cues": [],
            "metadata": {"title": "Pref Song"},
        }),
        encoding="utf-8",
    )
    cues_payload = [
        {"start_ms": 1000, "end_ms": 3000, "text": "夜空の星", "layer_id": 1, "lang": "ja"},
        {"start_ms": 1000, "end_ms": 3000, "text": "Stars tonight", "layer_id": 2, "lang": "en"},
    ]
    status, resp = http_request(
        f"{lrc_api_url}/save",
        data={
            "out_lrc": str(out_lrc),
            "cues": cues_payload,
            "metadata": {"title": "Pref Song"},
        },
        method="POST",
    )
    assert status == 200
    assert resp["ok"] is True
    saved = json.loads(out_cues.read_text(encoding="utf-8"))
    assert saved["preferred_lang"] == "en"
    assert saved["primary_lang"] == "en"
    assert "Stars tonight" in out_lrc.read_text(encoding="utf-8")

    # Explicit payload preferred_lang overrides existing value
    status2, resp2 = http_request(
        f"{lrc_api_url}/save",
        data={
            "out_lrc": str(out_lrc),
            "cues": cues_payload,
            "preferred_lang": "ja",
            "metadata": {"title": "Pref Song"},
        },
        method="POST",
    )
    assert status2 == 200
    assert resp2["ok"] is True
    saved2 = json.loads(out_cues.read_text(encoding="utf-8"))
    assert saved2["preferred_lang"] == "ja"
    assert saved2["primary_lang"] == "ja"
    assert "夜空の星" in out_lrc.read_text(encoding="utf-8")


def test_web_save_writes_raw_lrc_text_when_cues_omitted(tmp_path: Path, lrc_api_url: str):
    out_lrc = tmp_path / "raw_only.lrc"
    raw = "[00:02.00]Manual raw lyric\n"
    status, resp = http_request(
        f"{lrc_api_url}/save",
        data={"out_lrc": str(out_lrc), "lrc_text": raw},
        method="POST",
    )
    assert status == 200
    assert resp["ok"] is True
    assert out_lrc.read_text(encoding="utf-8") == raw


@pytest.mark.parametrize(
    ("extra_payload", "expected_force"),
    [({}, False), ({"force": False}, False), ({"force": True}, True)],
)
def test_web_generate_lrc_from_artifacts_forwards_force_flag(
    tmp_path: Path, lrc_api_url: str, extra_payload: dict, expected_force: bool
):
    from unittest.mock import patch

    art_dir = tmp_path / "art"
    art_dir.mkdir()
    with patch("lyra_ocr.web.lrc_api.build_lrc_from_artifacts", autospec=True) as mock_build:
        mock_build.return_value = {
            "ok": True,
            "out_lrc": str(art_dir / "art.lrc"),
            "out_cues_json": str(art_dir / "art.cues.json"),
            "cues": [],
            "n_cues": 0,
        }
        status, resp = http_request(
            f"{lrc_api_url}/generate",
            data={"artifact_dir": str(art_dir), **extra_payload},
            method="POST",
        )
    assert status == 200
    assert resp["ok"] is True
    assert mock_build.call_args.kwargs.get("force") is expected_force


