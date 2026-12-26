import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
import numpy as np

from lyra_ocr.lyric.build import build_lrc_from_artifacts, build_lrc_from_video
from lyra_ocr.lyric.models import CorrectionConfig


def test_build_lrc_from_artifacts_success(tmp_path: Path):
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()

    manifest = {
        "video_id": "vid1",
        "video_path": "/tmp/vid1.mp4",
        "metadata": {"title": "Song", "artist": "Artist", "channel": "Channel"},
        "probe": {"duration": 120.0, "width": 1280, "height": 720},
        "config": {"sample_fps": 2.0},
        "tracker": {"name": "bytetrack"},
    }
    tracks = {
        "total_tracks": 3,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 0,
                "end_ms": 120000,
                "bbox": [10, 10, 100, 40],
                "features": {"dominant_text": "Vibelyusic", "mean_centroid": [0.03, 0.03]},
                "segments": [],
                "occurrences": [],
                "label": "non_lyric",
                "decision": "reject",
            },
            {
                "track_id": 2,
                "start_ms": 18000,
                "end_ms": 23000,
                "bbox": [165, 151, 473, 180],
                "features": {"dominant_text": "I FEEL THE NIGHT EXPLODE", "mean_centroid": [0.24, 0.22]},
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": 18000,
                        "end_ms": 23000,
                        "text": "I FEEL THE NIGHT EXPLODE",
                        "confidence": 0.99,
                        "num_occurrences": 10,
                    }
                ],
                "occurrences": [],
                "label": "lyric",
                "confidence": 0.98,
                "decision": "accept",
            },
            {
                "track_id": 3,
                "start_ms": 26000,
                "end_ms": 32000,
                "bbox": [180, 179, 458, 206],
                "features": {"dominant_text": "WHEN WE'RE TOGETHER", "mean_centroid": [0.25, 0.26]},
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": 26000,
                        "end_ms": 32000,
                        "text": "WHEN WE'RE TOGETHER",
                        "confidence": 0.97,
                        "num_occurrences": 8,
                    }
                ],
                "occurrences": [],
                "label": "lyric",
                "confidence": 0.95,
                "decision": "accept",
            },
        ],
    }

    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "song.lrc"
    res = build_lrc_from_artifacts(artifacts_dir, out_lrc)

    assert out_lrc.exists()
    assert (tmp_path / "song.cues.json").exists()
    assert res["n_cues"] == 2
    assert res["n_skipped"] == 1

    lrc_content = out_lrc.read_text(encoding="utf-8")
    expected_lines = [
        "[ti:Song]",
        "[ar:Artist]",
        "[by:Lyra OCR]",
        "[offset:0]",
        "[00:18.00]I FEEL THE NIGHT EXPLODE",
        "[00:26.00]WHEN WE'RE TOGETHER",
    ]
    for line in expected_lines:
        assert line in lrc_content


def test_build_lrc_from_artifacts_empty_tracks(tmp_path: Path):
    artifacts_dir = tmp_path / "empty_artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "tracks.json").write_text(json.dumps({"total_tracks": 0, "tracks": []}))

    with pytest.raises(ValueError, match="No tracks found"):
        build_lrc_from_artifacts(artifacts_dir, tmp_path / "song.lrc")


def test_build_lrc_from_video_reuse_existing_artifacts(tmp_path: Path):
    artifacts_dir = tmp_path / "existing_art"
    artifacts_dir.mkdir()
    manifest = {"video_id": "test_reuse", "probe": {"duration": 10.0}}
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "features": {"dominant_text": "EXISTING"},
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "reused.lrc"
    with patch("lyra_ocr.pipeline.run_phase1_pipeline") as mock_pipeline:
        res = build_lrc_from_video(
            video_path=tmp_path / "dummy.mp4",
            out_lrc=out_lrc,
            artifacts_dir=artifacts_dir,
            force=False,
        )
        assert mock_pipeline.call_count == 0
        assert res["n_cues"] == 1
        assert out_lrc.exists()


def test_build_lrc_from_video_runs_pipeline_when_missing(tmp_path: Path):
    artifacts_dir = tmp_path / "new_art"
    video_file = tmp_path / "test_vid.mp4"
    video_file.write_bytes(b"fake mp4 content")

    out_lrc = tmp_path / "new.lrc"

    def fake_pipeline(*args, **kwargs):
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        manifest = {"video_id": "new_vid", "probe": {"duration": 10.0}}
        tracks = {
            "total_tracks": 1,
            "tracks": [
                {
                    "track_id": 1,
                    "start_ms": 500,
                    "end_ms": 2500,
                    "label": "lyric",
                    "decision": "accept",
                    "features": {"dominant_text": "GENERATED BY PIPELINE"},
                }
            ],
        }
        (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    with patch("lyra_ocr.pipeline.run_phase1_pipeline", side_effect=fake_pipeline) as mock_pipeline:
        res = build_lrc_from_video(
            video_path=video_file,
            out_lrc=out_lrc,
            artifacts_dir=artifacts_dir,
            tracker="bytetrack",
            force=False,
        )
        assert mock_pipeline.call_count == 1
        assert res["n_cues"] == 1
        assert out_lrc.exists()


def test_build_lrc_from_video_reruns_pipeline_when_config_mismatch(tmp_path: Path):
    artifacts_dir = tmp_path / "existing_art_mismatch"
    artifacts_dir.mkdir()
    video_file = tmp_path / "vid.mp4"
    video_file.write_bytes(b"content")

    # Existing manifest was run with 1.0 fps and greedy tracker
    manifest = {
        "video_id": "vid",
        "probe": {"duration": 10.0},
        "tracker": {"name": "greedy"},
        "config": {"sample_fps": 1.0, "start_sec": 0.0},
    }
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "features": {"dominant_text": "OLD CONFIG"},
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "out.lrc"

    with patch("lyra_ocr.pipeline.run_phase1_pipeline") as mock_pipeline:
        # Requesting fps=4.0 should detect mismatch and call run_phase1_pipeline
        build_lrc_from_video(
            video_path=video_file,
            out_lrc=out_lrc,
            artifacts_dir=artifacts_dir,
            tracker="greedy",
            fps=4.0,
            force=False,
        )
        assert mock_pipeline.call_count == 1


def test_build_lrc_from_artifacts_invalidates_cache_on_option_change(tmp_path: Path):
    artifacts_dir = tmp_path / "art"
    artifacts_dir.mkdir()
    manifest = {"video_id": "v1", "probe": {"duration": 10.0}}
    tracks = {
        "total_tracks": 2,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "features": {"dominant_text": "ACCEPTED"},
                "segments": [],
            },
            {
                "track_id": 2,
                "start_ms": 4000,
                "end_ms": 6000,
                "label": "lyric",
                "decision": "review",
                "features": {"dominant_text": "UNDER REVIEW"},
                "segments": [],
            },
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "song.lrc"

    # Run 1: without include_review -> 1 cue
    res1 = build_lrc_from_artifacts(artifacts_dir, out_lrc, include_review=False)
    assert res1["n_cues"] == 1

    # Run 2: with include_review=True -> must NOT return cached 1 cue, must return 2 cues!
    res2 = build_lrc_from_artifacts(artifacts_dir, out_lrc, include_review=True)
    assert res2["n_cues"] == 2


def test_build_lrc_from_artifacts_cache_invalidates_on_labels_change(tmp_path: Path):
    artifacts_dir = tmp_path / "art_lbl"
    artifacts_dir.mkdir()
    manifest = {"video_id": "v1", "probe": {"duration": 10.0}}
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "features": {"dominant_text": "ORIGINAL TEXT"},
                "segments": [],
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "song.lrc"

    # 1. First build without labels.jsonl
    res1 = build_lrc_from_artifacts(artifacts_dir, out_lrc)
    assert res1["n_cues"] == 1
    assert "ORIGINAL TEXT" in out_lrc.read_text(encoding="utf-8")

    # 2. Add labels.jsonl with human correction
    labels_file = artifacts_dir / "labels.jsonl"
    labels_file.write_text(
        json.dumps({
            "video_id": "v1",
            "track_id": "1",
            "human_label": "lyric",
            "human_decision": "accept",
            "corrected_text": "CORRECTED BY HUMAN",
        }) + "\n",
        encoding="utf-8",
    )

    # 3. Second build: cache must invalidate because labels.jsonl was added
    res2 = build_lrc_from_artifacts(artifacts_dir, out_lrc)
    assert res2["n_cues"] == 1
    assert "CORRECTED BY HUMAN" in out_lrc.read_text(encoding="utf-8")

    # 4. Remove labels.jsonl
    labels_file.unlink()

    # 5. Third build: cache must invalidate because labels.jsonl was removed
    res3 = build_lrc_from_artifacts(artifacts_dir, out_lrc)
    assert res3["n_cues"] == 1
    assert "ORIGINAL TEXT" in out_lrc.read_text(encoding="utf-8")


def test_build_lrc_frequency_method_without_explicit_vocab(tmp_path: Path):
    artifacts_dir = tmp_path / "freq_art"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(json.dumps({"video_id": "freq"}), encoding="utf-8")
    tracks = {
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "HELLO WORLD", "avg_confidence": 0.95},
                "occurrences": [
                    {"timestamp_ms": 1000, "text_norm": "HELLO WORLD", "confidence": 0.95},
                    {"timestamp_ms": 2000, "text_norm": "HELLO WORD", "confidence": 0.90},
                ],
            }
        ]
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    res = build_lrc_from_artifacts(
        artifacts_dir, tmp_path / "freq.lrc", correct_method="frequency", force=True
    )
    assert res["n_cues"] == 1
    assert "HELLO WORLD" in (tmp_path / "freq.lrc").read_text(encoding="utf-8")


def test_build_lrc_tolerates_null_manifest_labels_and_features(tmp_path: Path):
    artifacts_dir = tmp_path / "null_art"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text("null", encoding="utf-8")
    (artifacts_dir / "labels.jsonl").write_text("null\n", encoding="utf-8")
    tracks = {
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": None,
                "segments": [
                    {"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "HELLO WORLD", "confidence": 0.95}
                ],
            }
        ]
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    res = build_lrc_from_artifacts(artifacts_dir, tmp_path / "null.lrc", force=True)
    assert res["n_cues"] == 1
    assert "HELLO WORLD" in (tmp_path / "null.lrc").read_text(encoding="utf-8")


def test_build_lrc_tolerates_list_manifest(tmp_path: Path):
    artifacts_dir = tmp_path / "list_manifest"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text("[]", encoding="utf-8")
    tracks = {
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "HELLO AGAIN", "mean_centroid": [0.5, 0.8]},
            }
        ]
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    res = build_lrc_from_artifacts(artifacts_dir, tmp_path / "list.lrc", force=True)
    assert res["n_cues"] == 1
    assert "HELLO AGAIN" in (tmp_path / "list.lrc").read_text(encoding="utf-8")


def test_build_lrc_cache_invalidates_on_gate_config_change(tmp_path: Path):
    artifacts_dir = tmp_path / "art_gate"
    artifacts_dir.mkdir()
    manifest = {"video_id": "v1", "probe": {"duration": 10.0}}
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.90,
                "features": {"dominant_text": "READABLE LYRIC LINE", "mean_centroid": [0.5, 0.8]},
                "segments": [
                    {"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "READABLE LYRIC LINE", "confidence": 0.90}
                ],
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    out_lrc = tmp_path / "gate.lrc"

    lenient = CorrectionConfig(method="dictionary", min_ocr_confidence=0.55)
    res1 = build_lrc_from_artifacts(artifacts_dir, out_lrc, correction_config=lenient)
    assert res1["n_cues"] == 1

    strict = CorrectionConfig(method="dictionary", min_ocr_confidence=0.95)
    res2 = build_lrc_from_artifacts(artifacts_dir, out_lrc, correction_config=strict)
    assert res2["n_cues"] == 0


def test_build_lrc_provider_priority_and_caption_fallback(tmp_path: Path):
    from lyra_ocr.lyric.reference import ReferenceLine, ReferenceBundle

    artifacts_dir = tmp_path / "art_prio"
    artifacts_dir.mkdir()
    manifest = {
        "video_id": "vid_priority",
        "source_url": "https://www.youtube.com/watch?v=mock123abc",
        "metadata": {"title": "Test Song", "channel": "Test Artist"},
        "probe": {"duration": 60.0},
    }
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 10000,
                "end_ms": 15000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "YOUVE BEEN ROAMIN ROUND", "mean_centroid": [0.5, 0.8]},
                "segments": [
                    {"segment_id": 0, "start_ms": 10000, "end_ms": 15000, "text": "YOUVE BEEN ROAMIN ROUND", "confidence": 0.95}
                ],
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    out_lrc = tmp_path / "prio.lrc"

    # 1. Manual reference overrides online
    with patch("lyra_ocr.lyric.build.fetch_reference_candidates") as mock_fetch_lrclib:
        res = build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            reference_text="[00:10.00]You've been runnin' round",
            use_online_reference=True,
            force=True,
        )
        assert mock_fetch_lrclib.call_count == 0
        assert res["reference_source"] == "manual"
        assert res["n_reference_matches"] == 1

    # 2. LRCLIB wins over captions
    lrclib_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="You've been runnin' round", start_ms=10000, end_ms=15000),
            ReferenceLine(text="I'm filling a gap line", start_ms=20000, end_ms=25000),
        ],
        source="lrclib_synced",
        provider="lrclib",
    )
    with patch("lyra_ocr.lyric.build.fetch_reference_candidates", return_value=[lrclib_bundle]) as mock_lrclib, \
         patch("lyra_ocr.lyric.captions.fetch_youtube_caption_bundle") as mock_captions:
        res2 = build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            use_online_reference=True,
            force=True,
        )
        assert mock_lrclib.call_count == 1
        assert mock_captions.call_count == 0
        assert res2["reference_source"] == "lrclib_synced"
        assert res2["n_reference_matches"] == 1
        # The extra reference line is after the last matched anchor; conservative
        # edge filling is disabled by default.
        assert res2["n_reference_gap_fills"] == 0
        assert res2["n_cues"] == 1

        # Check provenance written to .cues.json
        cues_json = json.loads((tmp_path / "prio.cues.json").read_text(encoding="utf-8"))
        assert cues_json["reference_source"] == "lrclib_synced"
        assert cues_json["n_reference_matches"] == 1
        assert cues_json["n_reference_gap_fills"] == 0

    # 3. Caption fallback when LRCLIB returns empty
    caption_bundle = ReferenceBundle(
        lines=[ReferenceLine(text="You've been runnin' round", start_ms=10000, end_ms=15000)],
        source="youtube_captions",
        provider="youtube_caption",
    )
    # Give the track a text with >= 0.90 similarity to satisfy the stricter caption threshold
    tracks_caption = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 10000,
                "end_ms": 15000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "YOUVE BEEN RUNING ROUND", "mean_centroid": [0.5, 0.8]},
                "segments": [
                    {"segment_id": 0, "start_ms": 10000, "end_ms": 15000, "text": "YOUVE BEEN RUNING ROUND", "confidence": 0.95}
                ],
            }
        ],
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks_caption), encoding="utf-8")

    with patch("lyra_ocr.lyric.build.fetch_reference_candidates", return_value=[]) as mock_lrclib, \
         patch("lyra_ocr.lyric.captions.fetch_youtube_caption_bundle", return_value=caption_bundle) as mock_captions:
        res3 = build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            use_online_reference=True,
            force=True,
        )
        assert mock_lrclib.call_count == 1
        assert mock_captions.call_count == 1
        assert res3["reference_source"] == "youtube_captions"
        assert res3["n_reference_matches"] == 1

    # 4. No-caption-fallback prevents caption fallback
    with patch("lyra_ocr.lyric.build.fetch_reference_candidates", return_value=[]) as mock_lrclib, \
         patch("lyra_ocr.lyric.captions.fetch_youtube_caption_bundle") as mock_captions:
        res4 = build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            use_online_reference=True,
            no_caption_fallback=True,
            force=True,
        )
        assert mock_lrclib.call_count == 1
        assert mock_captions.call_count == 0
        assert res4["reference_source"] == ""
        assert res4["n_reference_matches"] == 0






def test_caption_fallback_is_cached_between_builds(tmp_path: Path):
    from lyra_ocr.lyric.reference import ReferenceBundle, ReferenceLine

    artifacts_dir = tmp_path / "art_caption_cache"
    artifacts_dir.mkdir()
    manifest = {
        "video_id": "Attention [6QYcd7RggNU]",
        "metadata": {"title": "Charlie Puth - Attention", "channel": ""},
        "probe": {"duration": 30.0},
    }
    tracks = {
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 10000,
                "end_ms": 14000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "YOUVE BEEN RUNNIN ROUND", "mean_centroid": [0.5, 0.8]},
                "segments": [
                    {"segment_id": 0, "start_ms": 10000, "end_ms": 14000, "text": "YOUVE BEEN RUNNIN ROUND", "confidence": 0.95}
                ],
            }
        ]
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    out_lrc = tmp_path / "caption_cache.lrc"
    caption = ReferenceBundle(
        lines=[ReferenceLine(text="You've been runnin' round", start_ms=10000, end_ms=14000)],
        source="youtube_captions",
        provider="youtube",
    )

    with patch("lyra_ocr.lyric.build.fetch_reference_candidates", return_value=[]), \
         patch("lyra_ocr.lyric.captions.fetch_youtube_caption_bundle", return_value=caption) as mock_captions:
        first = build_lrc_from_artifacts(
            artifacts_dir, out_lrc, use_online_reference=True, force=True
        )
        assert first["reference_source"] == "youtube_captions"
        assert mock_captions.call_count == 1

        second = build_lrc_from_artifacts(
            artifacts_dir, out_lrc, use_online_reference=True, force=True
        )
        assert second["reference_source"] == "youtube_captions"
        assert mock_captions.call_count == 1


def test_build_lrc_per_layer_reference_alignment_protects_romaji(tmp_path: Path):
    from lyra_ocr.lyric.reference import ReferenceBundle, ReferenceLine

    artifacts_dir = tmp_path / "art_multilang"
    artifacts_dir.mkdir()
    manifest = {
        "video_id": "v_multi",
        "probe": {"duration": 30.0},
    }
    tracks = {
        "total_tracks": 2,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {
                    "dominant_text": "senbonzakura yoru ni magire",
                    "layer_id": 0,
                    "lang": "ja-Latn",
                    "mean_centroid": [0.5, 0.5],
                },
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": 1000,
                        "end_ms": 3000,
                        "text": "senbonzakura yoru ni magire",
                        "confidence": 0.95,
                    }
                ],
            },
            {
                "track_id": 2,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {
                    "dominant_text": "千本桜 夜ニ紛レ",
                    "layer_id": 1,
                    "lang": "ja",
                    "mean_centroid": [0.5, 0.8],
                },
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": 1000,
                        "end_ms": 3000,
                        "text": "千本桜 夜ニ紛レ",
                        "confidence": 0.95,
                    }
                ],
            },
            {
                "track_id": 3,
                "start_ms": 8000,
                "end_ms": 10000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {
                    "dominant_text": "此処ハ宴 鋼ノ檻",
                    "layer_id": 1,
                    "lang": "ja",
                    "mean_centroid": [0.5, 0.8],
                },
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": 8000,
                        "end_ms": 10000,
                        "text": "此処ハ宴 鋼ノ檻",
                        "confidence": 0.95,
                    }
                ],
            },
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    kanji_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="千本桜 夜ニ紛レ", start_ms=1000, end_ms=3000, language="ja"),
            ReferenceLine(text="君ノ声モ届カナイヨ", start_ms=4000, end_ms=6000, language="ja"),
            ReferenceLine(text="此処ハ宴 鋼ノ檻", start_ms=8000, end_ms=10000, language="ja"),
        ],
        source="lrclib_synced",
        provider="lrclib",
        language="ja",
    )

    out_lrc = tmp_path / "multi.lrc"
    with patch("lyra_ocr.lyric.build.fetch_reference_candidates", return_value=[kanji_bundle]):
        res = build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            use_online_reference=True,
            force=True,
        )

    cues_json = json.loads((tmp_path / "multi.cues.json").read_text(encoding="utf-8"))
    cues = cues_json["cues"]

    # Layer files generated
    assert (tmp_path / "multi.ja-Latn.lrc").exists()
    assert (tmp_path / "multi.ja.lrc").exists()
    # Primary layer is ja because ja has more cues (2) than ja-Latn (1)
    assert res["primary_lang"] == "ja"
    assert len(res["layers"]) == 2

    # Layer 0 (ja-Latn) must NEVER be replaced by Kanji reference

    romaji_cues = [c for c in cues if c.get("layer_id") == 0 or c.get("lang") == "ja-Latn"]
    assert len(romaji_cues) == 1
    assert romaji_cues[0]["text"] == "senbonzakura yoru ni magire"

    # Layer 1 (ja) was matched and gap filled
    ja_cues = [c for c in cues if c.get("layer_id") == 1]
    assert len(ja_cues) == 3
    # Gap fill line belongs to layer 1 and lang ja
    gap_cue = [c for c in ja_cues if "君ノ声モ届カナイヨ" in c["text"]][0]
    assert gap_cue["layer_id"] == 1
    assert gap_cue["lang"] == "ja"


def test_build_lrc_gates_low_conf_unvoiced_overlay_using_asr_vocal_gate(tmp_path: Path):
    artifacts_dir = tmp_path / "art_asr_gate"
    artifacts_dir.mkdir()
    manifest = {
        "video_id": "vid_asr_gate",
        "probe": {"duration": 30.0},
    }
    tracks = {
        "total_tracks": 2,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.90,
                "features": {"dominant_text": "hello singing world", "mean_centroid": [0.5, 0.8]},
                "segments": [
                    {"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "hello singing world", "confidence": 0.90}
                ],
            },
            {
                "track_id": 2,
                "start_ms": 20000,
                "end_ms": 23000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.58,
                "features": {"dominant_text": "subscribe channel watermark", "mean_centroid": [0.5, 0.8]},
                "segments": [
                    {"segment_id": 0, "start_ms": 20000, "end_ms": 23000, "text": "subscribe channel watermark", "confidence": 0.58}
                ],
            },
        ],
    }
    asr_payload = {
        "language": "en",
        "model_size": "small",
        "segments": [
            {
                "text": "hello singing world",
                "start_ms": 1000,
                "end_ms": 3000,
                "language": "en",
                "words": [
                    {"word": "hello", "start_ms": 1000, "end_ms": 1600, "probability": 0.95},
                    {"word": "singing", "start_ms": 1600, "end_ms": 2300, "probability": 0.95},
                    {"word": "world", "start_ms": 2300, "end_ms": 3000, "probability": 0.95},
                ],
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    (artifacts_dir / "asr_transcript.json").write_text(json.dumps(asr_payload), encoding="utf-8")

    out_lrc = tmp_path / "asr_gate.lrc"
    cfg = CorrectionConfig(method="dictionary", min_ocr_confidence=0.50)
    res = build_lrc_from_artifacts(
        artifacts_dir,
        out_lrc,
        include_review=False,
        correction_config=cfg,
        force=True,
    )
    # Sparse ASR (1 segment < boundary_gate_min_asr_segments) must NOT drop cues
    # or mark them unvoiced; audio_evidence remains "missing".
    assert res["n_cues"] == 2
    assert not any(s.get("reason") == "asr_unvoiced" for s in res["skipped"])
    cues_data = json.loads((tmp_path / "asr_gate.cues.json").read_text(encoding="utf-8"))
    by_tid = {c["source_track_ids"][0]: c for c in cues_data["cues"]}
    assert by_tid[2]["audio_evidence"] == "missing"
    assert "asr_unvoiced" not in by_tid[2]["qa_flags"]


def test_build_lrc_channel_not_blindly_copied_to_artist(tmp_path: Path):
    artifacts_dir = tmp_path / "artifacts_channel"
    artifacts_dir.mkdir()

    manifest = {
        "video_id": "vid_chan",
        "video_path": "/tmp/vid_chan.mp4",
        "metadata": {"title": "Castle", "channel": "Clarx & Harddope"},
        "probe": {"duration": 60.0},
        "tracker": {"name": "bytetrack"},
    }
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "bbox": [10, 800, 500, 850],
                "features": {"dominant_text": "In the castle", "mean_centroid": [0.5, 0.8]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "In the castle", "confidence": 0.95}],
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "channel.lrc"
    build_lrc_from_artifacts(artifacts_dir, out_lrc, force=True)

    content = out_lrc.read_text(encoding="utf-8")
    assert "[ti:Castle]" in content
    # Channel was NOT copied into artist
    assert "[ar:" not in content


def test_build_lrc_parses_artist_from_hyphenated_title(tmp_path: Path):
    artifacts_dir = tmp_path / "artifacts_hyphen"
    artifacts_dir.mkdir()

    manifest = {
        "video_id": "vid_hyphen",
        "video_path": "/tmp/vid_hyphen.mp4",
        "metadata": {"title": "Clarx & Harddope - Castle", "channel": "NCS Release"},
        "probe": {"duration": 60.0},
        "tracker": {"name": "bytetrack"},
    }
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "bbox": [10, 800, 500, 850],
                "features": {"dominant_text": "In the castle", "mean_centroid": [0.5, 0.8]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "In the castle", "confidence": 0.95}],
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "hyphen.lrc"
    build_lrc_from_artifacts(artifacts_dir, out_lrc, force=True)

    content = out_lrc.read_text(encoding="utf-8")
    assert "[ar:Clarx & Harddope]" in content


def test_build_lrc_enhanced_plumbing(tmp_path: Path):
    artifacts_dir = tmp_path / "artifacts_enhanced"
    artifacts_dir.mkdir()

    v_file = tmp_path / "vid_enh.mp4"
    v_file.touch()

    manifest = {
        "video_id": "vid_enh",
        "video_path": str(v_file),
        "metadata": {"title": "Song", "artist": "Artist"},
        "probe": {"duration": 60.0},
        "tracker": {"name": "bytetrack"},
    }
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "bbox": [10, 800, 500, 850],
                "features": {"dominant_text": "Hello world", "mean_centroid": [0.5, 0.8]},
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": 1000,
                        "end_ms": 3000,
                        "text": "Hello world",
                        "confidence": 0.95,
                    }
                ],
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "enhanced.lrc"
    from unittest.mock import patch
    from lyra_ocr.lyric.models import ReferenceConfig

    # Test passing enhanced=True
    with (
        patch("lyra_ocr.lyric.build.extract_audio_for_vad_and_asr") as mock_extract,
        patch("lyra_ocr.lyric.build.align_cues_with_audio") as mock_align,
    ):
        raw_audio = np.zeros(16000, dtype=np.float32)
        mock_extract.return_value = {
            "vad_audio": raw_audio,
            "asr_audio": raw_audio,
            "vad_source": "raw_mix",
            "asr_source": "raw_mix",
            "is_isolated_vocals": False,
        }
        def _add_words(cues, audio, **kwargs):
            for c in cues:
                c.words = [
                    {"word": "Hello", "start_ms": 1000, "end_ms": 1800},
                    {"word": "world", "start_ms": 1900, "end_ms": 3000},
                ]
            return cues
        mock_align.side_effect = _add_words
        build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            video_path=str(v_file),
            force=True,
            enhanced=True,
            reference_config=ReferenceConfig(enable_audio_align=True),
        )

    content = out_lrc.read_text(encoding="utf-8")
    assert "<00:01.00>Hello <00:01.90>world" in content


def test_build_lrc_from_video_channel_not_leaked_as_artist(tmp_path: Path):
    artifacts_dir = tmp_path / "vid_chan_art"
    artifacts_dir.mkdir()
    manifest = {
        "video_id": "test_chan",
        "probe": {"duration": 10.0},
        "tracker": {"name": "bytetrack"},
        "config": {"sample_fps": 2.0},
        "metadata": {"title": "Just Title", "channel": "MyChannel"},
    }
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "LINE ONE"},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "LINE ONE", "confidence": 0.95}],
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "vid_chan.lrc"
    with patch("lyra_ocr.pipeline.run_phase1_pipeline"):
        build_lrc_from_video(
            video_path=tmp_path / "dummy.mp4",
            out_lrc=out_lrc,
            artifacts_dir=artifacts_dir,
            title="Just Title",
            channel="MyChannel",
            force=False,
        )

    content = out_lrc.read_text(encoding="utf-8")
    assert "[ti:Just Title]" in content
    # Channel MUST NOT be leaked into artist tag
    assert "[ar:" not in content


def test_build_lrc_refreshes_stale_cached_layer_lang(tmp_path: Path):
    # Cached tracks.json from an older run with stale lang="en" on Romaji and unaccented Spanish
    # lines, plus missing layer_id/layer_kind on one track. build_lrc_from_artifacts() must
    # refresh layer discovery and language voting without dropping existing features.
    artifacts_dir = tmp_path / "stale_lang_art"
    artifacts_dir.mkdir()
    manifest = {
        "video_id": "vid_stale_lang",
        "probe": {"duration": 30.0, "width": 1280, "height": 720},
    }
    romaji_lines = [
        "kaze wo kanjite yoru ni magirete",
        "watashi no kokore wo kikoenai yo",
        "futari de tokiakasu yoake no sora",
        "kono mune ni hikari wo tomoshite",
    ]
    spanish_lines = [
        "Aumque llore ya nada volvera a ser como antes",
        "el futuro contigo siempre sera mejor",
        "solo quiero olvidar este dolor",
        "nunca voy a olvidar tu voz",
    ]
    raw_tracks = []
    for i, text in enumerate(romaji_lines):
        raw_tracks.append(
            {
                "track_id": i + 1,
                "start_ms": i * 3000 + 1000,
                "end_ms": i * 3000 + 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.90,
                "features": {
                    "dominant_text": text,
                    "mean_centroid": [0.5, 0.85],
                    "lang": "en",
                    "line_lang": "en",
                    "custom_tag": f"ro-{i}",
                },
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": i * 3000 + 1000,
                        "end_ms": i * 3000 + 3000,
                        "text": text,
                        "confidence": 0.90,
                    }
                ],
            }
        )
    for j, text in enumerate(spanish_lines):
        raw_tracks.append(
            {
                "track_id": 10 + j,
                "start_ms": j * 3000 + 1000,
                "end_ms": j * 3000 + 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.90,
                "features": {
                    "dominant_text": text,
                    "mean_centroid": [0.5, 0.12],
                    "lang": "en",
                    "line_lang": "en",
                },
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": j * 3000 + 1000,
                        "end_ms": j * 3000 + 3000,
                        "text": text,
                        "confidence": 0.90,
                    }
                ],
            }
        )

    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(
        json.dumps({"total_tracks": len(raw_tracks), "tracks": raw_tracks}),
        encoding="utf-8",
    )

    out_lrc = tmp_path / "stale_lang.lrc"
    res = build_lrc_from_artifacts(artifacts_dir, out_lrc, force=True)

    cues_data = json.loads((tmp_path / "stale_lang.cues.json").read_text(encoding="utf-8"))
    langs = {c["lang"] for c in cues_data["cues"]}
    assert "ja-Latn" in langs
    assert "es" in langs
    assert res["n_cues"] == 8
    assert res["n_skipped"] == 0

    from lyra_ocr.layers import refresh_dict_tracks_layers

    refresh_dict_tracks_layers(raw_tracks, frame_w=1280, frame_h=720, duration_ms=30000)
    assert raw_tracks[0]["features"]["custom_tag"] == "ro-0"
    assert raw_tracks[0]["features"]["lang"] == "ja-Latn"
    assert raw_tracks[0]["features"]["layer_kind"] == "lyric"
    assert raw_tracks[4]["features"]["lang"] == "es"
    assert raw_tracks[4]["features"]["layer_kind"] == "lyric"


def test_build_lrc_dedupes_per_layer_after_reference_alignment(tmp_path: Path):
    from unittest.mock import patch
    from lyra_ocr.lyric.models import ReferenceConfig

    artifacts_dir = tmp_path / "post_ref_dedupe"
    artifacts_dir.mkdir()
    manifest = {
        "video_id": "vid_post_ref",
        "probe": {"duration": 20.0, "width": 1280, "height": 720},
    }
    # Two adjacent tracks at the same Y; OCR texts differ enough that pre-reference dedupe keeps both,
    # then reference alignment repairs both to the identical text and per-layer dedupe collapses them
    # BEFORE consolidate_language_layers runs.
    tracks = {
        "total_tracks": 2,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 2600,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.90,
                "features": {"dominant_text": "I feel the night", "mean_centroid": [0.5, 0.85]},
                "segments": [
                    {"segment_id": 0, "start_ms": 1000, "end_ms": 2600, "text": "I feel the night", "confidence": 0.90}
                ],
            },
            {
                "track_id": 2,
                "start_ms": 2700,
                "end_ms": 4300,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.92,
                "features": {"dominant_text": "I feel the dark night", "mean_centroid": [0.5, 0.85]},
                "segments": [
                    {"segment_id": 0, "start_ms": 2700, "end_ms": 4300, "text": "I feel the dark night", "confidence": 0.92}
                ],
            },
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    observed_pre_consolidate_counts: list[int] = []
    from lyra_ocr.lyric import grouping as real_grouping

    def spy_consolidate(cues_in, **kwargs):
        observed_pre_consolidate_counts.append(len(cues_in))
        return real_grouping.consolidate_language_layers(cues_in, **kwargs)

    out_lrc = tmp_path / "post_ref.lrc"
    with patch("lyra_ocr.lyric.build.consolidate_language_layers", side_effect=spy_consolidate):
        res = build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            force=True,
            reference_text="[00:01.00]I feel the night\n[00:02.70]I feel the night\n",
            reference_config=ReferenceConfig(replace_similarity=0.85, enable_gap_fill=False),
        )

    assert res["n_cues"] == 1
    assert observed_pre_consolidate_counts == [1]


def test_refresh_dict_tracks_layers_when_all_have_layer_id(tmp_path: Path):
    from lyra_ocr.layers import refresh_dict_tracks_layers

    romaji_lines = [
        "kaze wo kanjite yoru ni magirete",
        "watashi no kokore wo kikoenai yo",
        "futari de tokiakasu yoake no sora",
        "kono mune ni hikari wo tomoshite",
    ]
    spanish_lines = [
        "Aunque llore ya nada volvera a ser como antes",
        "el futuro contigo siempre sera mejor",
        "solo quiero olvidar este dolor",
        "para siempre contigo",
    ]
    companion_lines = [
        "sono kodou wa toki wo koete",
        "mirai no hikari wo sagashite",
    ]

    raw_tracks: list[dict[str, object]] = []
    # Primary Romaji layer with custom pre-existing layer_id=42 and stale lang="en"
    for i, text in enumerate(romaji_lines):
        raw_tracks.append(
            {
                "track_id": i + 1,
                "start_ms": i * 3000 + 1000,
                "end_ms": i * 3000 + 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.92,
                "features": {
                    "dominant_text": text,
                    "mean_centroid": [0.5, 0.85],
                    "layer_id": 42,
                    "layer_kind": "lyric",
                    "lang": "en",
                    "line_lang": "en",
                    "custom_tag": f"primary-{i}",
                },
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": i * 3000 + 1000,
                        "end_ms": i * 3000 + 3000,
                        "text": text,
                        "confidence": 0.92,
                    }
                ],
            }
        )

    # Companion sparse band at y=0.78 (within [0.025, 0.16] of y=0.85) overlapping primary layer in time,
    # carrying pre-existing layer_id=99, layer_kind="sparse", and stale lang="en".
    for k, text in enumerate(companion_lines):
        raw_tracks.append(
            {
                "track_id": 20 + k,
                "start_ms": k * 3000 + 1000,
                "end_ms": k * 3000 + 2800,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.90,
                "features": {
                    "dominant_text": text,
                    "mean_centroid": [0.5, 0.78],
                    "layer_id": 99,
                    "layer_kind": "sparse",
                    "lang": "en",
                    "line_lang": "en",
                    "custom_tag": f"companion-{k}",
                },
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": k * 3000 + 1000,
                        "end_ms": k * 3000 + 2800,
                        "text": text,
                        "confidence": 0.90,
                    }
                ],
            }
        )

    # Spanish layer at y=0.12 with pre-existing layer_id=77 and stale lang="en"
    for j, text in enumerate(spanish_lines):
        raw_tracks.append(
            {
                "track_id": 40 + j,
                "start_ms": j * 3000 + 1000,
                "end_ms": j * 3000 + 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.91,
                "features": {
                    "dominant_text": text,
                    "mean_centroid": [0.5, 0.12],
                    "layer_id": 77,
                    "layer_kind": "lyric",
                    "lang": "en",
                    "line_lang": "en",
                },
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": j * 3000 + 1000,
                        "end_ms": j * 3000 + 3000,
                        "text": text,
                        "confidence": 0.91,
                    }
                ],
            }
        )

    # 1. Direct refresh_dict_tracks_layers() check when all_have_layer_id == True
    import copy

    tracks_copy = copy.deepcopy(raw_tracks)
    refresh_dict_tracks_layers(tracks_copy, frame_w=1280, frame_h=720, duration_ms=30000)

    # Existing layer_ids must be preserved (not overwritten with 1/2/3 from discover_layers)
    assert [t["features"]["layer_id"] for t in tracks_copy[:4]] == [42, 42, 42, 42]
    assert [t["features"]["layer_id"] for t in tracks_copy[4:6]] == [99, 99]
    assert [t["features"]["layer_id"] for t in tracks_copy[6:]] == [77, 77, 77, 77]

    # Stale lang="en" refreshed dynamically to "ja-Latn" / "es"
    assert all(t["features"]["lang"] == "ja-Latn" for t in tracks_copy[:6])
    assert all(t["features"]["lang"] == "es" for t in tracks_copy[6:])
    # Companion "sparse" band promoted to "lyric"
    assert all(t["features"]["layer_kind"] == "lyric" for t in tracks_copy[4:6])
    # Unrelated custom feature keys preserved
    assert tracks_copy[0]["features"]["custom_tag"] == "primary-0"
    assert tracks_copy[4]["features"]["custom_tag"] == "companion-0"

    # 2. End-to-end build_lrc_from_artifacts() check with all_have_layer_id == True
    artifacts_dir = tmp_path / "all_layer_id_art"
    artifacts_dir.mkdir()
    manifest = {
        "video_id": "vid_all_layer_id",
        "probe": {"duration": 30.0, "width": 1280, "height": 720},
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(
        json.dumps({"total_tracks": len(raw_tracks), "tracks": raw_tracks}),
        encoding="utf-8",
    )

    observed_select_layers: list[tuple[int, int, str, str]] = []
    from lyra_ocr.lyric import select as real_select

    def spy_select_cues(tracks_in, human_labels, **kwargs):
        for tr in tracks_in:
            f = tr.get("features") or {}
            observed_select_layers.append(
                (tr["track_id"], f.get("layer_id"), f.get("layer_kind"), f.get("lang"))
            )
        return real_select.select_cues(tracks_in, human_labels, **kwargs)

    out_lrc = tmp_path / "all_layer_id.lrc"
    with patch("lyra_ocr.lyric.build.select_cues", side_effect=spy_select_cues):
        build_lrc_from_artifacts(artifacts_dir, out_lrc, force=True)

    assert (20, 99, "lyric", "ja-Latn") in observed_select_layers
    assert (21, 99, "lyric", "ja-Latn") in observed_select_layers
    assert (1, 42, "lyric", "ja-Latn") in observed_select_layers
    assert (40, 77, "lyric", "es") in observed_select_layers

    cues_data = json.loads((tmp_path / "all_layer_id.cues.json").read_text(encoding="utf-8"))
    cue_langs = {c["lang"] for c in cues_data["cues"]}
    assert cue_langs == {"ja-Latn", "es"}


def test_build_lrc_routes_japanese_to_asr_without_using_it_for_romaji(tmp_path: Path):
    from unittest.mock import patch
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord
    from lyra_ocr.lyric.models import ReferenceConfig

    artifacts_dir = tmp_path / "art_asr_lang_words"
    artifacts_dir.mkdir()
    v_file = tmp_path / "vid_ja.mp4"
    v_file.touch()

    manifest = {
        "video_id": "vid_ja",
        "video_path": str(v_file),
        "probe": {"duration": 20.0, "width": 1280, "height": 720},
    }
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 4000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "sono kodou wa", "mean_centroid": [0.5, 0.85]},
                "segments": [
                    {
                        "segment_id": 0,
                        "start_ms": 1000,
                        "end_ms": 4000,
                        "text": "sono kodou wa",
                        "confidence": 0.95,
                    }
                ],
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    # Stale "en" cache on disk must not block calling transcribe_audio_words with language="ja"
    (artifacts_dir / "asr_transcript.json").write_text(
        json.dumps({"language": "en", "model_size": "small", "segments": []}),
        encoding="utf-8",
    )

    ja_transcript = ASRTranscript(
        language="ja",
        segments=[
            ASRSegment(
                text="その鼓動は",
                start_ms=1000,
                end_ms=4000,
                language="ja",
                words=[
                    ASRWord("その", 1050, 1300),
                    ASRWord("鼓動", 1350, 3200),
                    ASRWord("は", 3300, 3900),
                ],
            )
        ],
    )

    observed_asr_langs: list[str | None] = []

    def fake_transcribe(audio_source, *, cache_dir=None, language=None, model_size="small", audio_source_label="", force=False):
        observed_asr_langs.append(language)
        return ja_transcript

    audio = np.zeros(16000 * 6, dtype=np.float32)
    out_lrc = tmp_path / "ja_words.lrc"
    with (
        patch(
            "lyra_ocr.lyric.build.extract_audio_for_vad_and_asr",
            return_value={
                "vad_audio": audio,
                "asr_audio": audio,
                "vad_source": "raw_mix",
                "asr_source": "raw_mix",
                "is_isolated_vocals": False,
            },
        ),
        patch("lyra_ocr.lyric.build.transcribe_audio_words", side_effect=fake_transcribe),
    ):
        build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            video_path=str(v_file),
            force=True,
            enhanced=True,
            reference_config=ReferenceConfig(enable_audio_align=True, enable_asr=True, vocal_lang="ja"),
        )

    assert observed_asr_langs == ["ja"]
    cues_data = json.loads((tmp_path / "ja_words.cues.json").read_text(encoding="utf-8"))
    assert len(cues_data["cues"]) == 1
    cue = cues_data["cues"][0]
    assert cue["lang"] == "ja-Latn"
    assert cue["text"] == "sono kodou wa"
    assert "asr_word_aligned" not in cue["qa_flags"]
    assert "asr_aligned" not in cue["qa_flags"]
    assert cue["timing_source"] == "ocr"


def test_filter_boundary_unvoiced_and_distractor_cues_strips_silent_intro_outro_cues():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord
    from lyra_ocr.lyric.build import filter_boundary_unvoiced_and_distractor_cues
    from lyra_ocr.lyric.models import LyricCue

    duration_ms = 240000
    # 50ms hops for 240s = 4800 frames; silent in [0..20s] and [220..240s], voiced in [20..220s]
    vocal_profile = np.zeros(4800, dtype=np.float32)
    vocal_profile[400:4400] = 0.9

    asr_transcript = ASRTranscript(
        language="ja",
        segments=[
            ASRSegment("line1", 22000, 26000, words=[ASRWord("line1", 22000, 26000)]),
            ASRSegment("line2", 40000, 44000, words=[ASRWord("line2", 40000, 44000)]),
            ASRSegment("line3", 80000, 84000, words=[ASRWord("line3", 80000, 84000)]),
            ASRSegment("line4", 120000, 124000, words=[ASRWord("line4", 120000, 124000)]),
            ASRSegment("line5", 214000, 218000, words=[ASRWord("line5", 214000, 218000)]),
        ],
    )

    cues = [
        LyricCue(start_ms=2000, end_ms=6000, text="Silent intro line", ocr_confidence=0.98, source_track_ids=[1]),
        LyricCue(start_ms=4000, end_ms=8000, text="my", ocr_confidence=0.99, source_track_ids=[2]),
        LyricCue(start_ms=40000, end_ms=44000, text="Hanatsu hikari ima koko kara", ocr_confidence=0.97, source_track_ids=[3]),
        LyricCue(start_ms=226000, end_ms=230000, text="Silent outro lyric", ocr_confidence=0.96, source_track_ids=[4]),
        LyricCue(start_ms=232000, end_ms=236000, text="Thanks for watching", ocr_confidence=0.99, source_track_ids=[5]),
    ]
    skipped: list[dict] = []

    kept = filter_boundary_unvoiced_and_distractor_cues(
        cues,
        skipped,
        duration_ms=duration_ms,
        title="only my railgun",
        artist="fripSide",
        asr_transcript=asr_transcript,
        vocal_profile=vocal_profile,
        include_review=False,
    )

    assert [c.text for c in kept] == ["Hanatsu hikari ima koko kara"]
    assert len(skipped) == 4
    assert all(item["reason"] == "boundary_unvoiced_or_credit" for item in skipped)

    # Verify ASR-only boundary miss (when vocal_profile is None) flags review instead of deleting
    cues_asr_only = [
        LyricCue(start_ms=5000, end_ms=9000, text="Unvoiced by ASR gate", ocr_confidence=0.98, source_track_ids=[10]),
        LyricCue(start_ms=22000, end_ms=26000, text="Sung opening line", ocr_confidence=0.98, source_track_ids=[11]),
    ]
    skipped_asr: list[dict] = []
    kept_asr = filter_boundary_unvoiced_and_distractor_cues(
        cues_asr_only,
        skipped_asr,
        duration_ms=duration_ms,
        title="only my railgun",
        artist="fripSide",
        asr_transcript=asr_transcript,
        vocal_profile=None,
        include_review=False,
    )
    assert [c.text for c in kept_asr] == ["Unvoiced by ASR gate", "Sung opening line"]
    assert skipped_asr == []
    assert kept_asr[0].review_required is True
    assert "boundary_unvoiced_or_credit" in kept_asr[0].qa_flags
    assert kept_asr[1].review_required is False


def test_filter_boundary_keeps_outro_lyric_when_vad_active_even_if_asr_ends_early():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord
    from lyra_ocr.lyric.build import filter_boundary_unvoiced_and_distractor_cues
    from lyra_ocr.lyric.models import LyricCue

    duration_ms = 254000
    vocal_profile = np.zeros(5080, dtype=np.float32)
    vocal_profile[4640:4820] = 0.95  # 232000..241000ms active singing

    # Dense ASR stops early at 229000ms (missed the final chorus lines)
    asr_transcript = ASRTranscript(
        language="ja",
        segments=[
            ASRSegment(f"seg {i}", 30000 + i * 10000, 35000 + i * 10000, [ASRWord("a", 30000 + i * 10000, 31000 + i * 10000)])
            for i in range(10)
        ]
        + [ASRSegment("last", 220000, 229000, [ASRWord("last", 220000, 229000)])],
    )
    cues = [
        LyricCue(start_ms=232000, end_ms=234000, text="時間のループへと", ocr_confidence=0.98, source_track_ids=[120]),
        LyricCue(start_ms=238000, end_ms=241000, text="孤独の観測者", ocr_confidence=0.98, source_track_ids=[126]),
        LyricCue(start_ms=247000, end_ms=253000, text="Some Silent Credit", ocr_confidence=0.98, source_track_ids=[132]),
    ]
    skipped: list[dict] = []
    kept = filter_boundary_unvoiced_and_distractor_cues(
        cues,
        skipped,
        duration_ms=duration_ms,
        title="Hacking to the Gate",
        artist="Itou Kanako",
        asr_transcript=asr_transcript,
        vocal_profile=vocal_profile,
        include_review=False,
    )
    assert [c.text for c in kept] == ["時間のループへと", "孤独の観測者"]
    assert [s["text"] for s in skipped] == ["Some Silent Credit"]


def test_filter_boundary_drops_silent_post_song_outro_credit_before_12pct_window():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord
    from lyra_ocr.lyric.build import filter_boundary_unvoiced_and_distractor_cues
    from lyra_ocr.lyric.models import LyricCue

    # Song vocals end at 228s, followed by a credit card at 239-246s and a long ED until 282s
    # (12% outro cutoff would be 248.2s, missing the 239-246s credit card without after_song_end).
    duration_ms = 282094
    vocal_profile = np.zeros(5650, dtype=np.float32)
    vocal_profile[260:4560] = 0.9  # 13s..228s active singing

    asr_transcript = ASRTranscript(
        language="ja",
        segments=[
            ASRSegment(f"seg {i}", 14000 + i * 20000, 19000 + i * 20000, [ASRWord("a", 14000 + i * 20000, 19000 + i * 20000)])
            for i in range(10)
        ]
        + [ASRSegment("last", 224000, 227890, [ASRWord("last", 224000, 227890)])],
    )
    cues = [
        LyricCue(start_ms=222000, end_ms=228000, text="We only seek strength for that miracle shines in this world", ocr_confidence=0.98, source_track_ids=[200]),
        LyricCue(start_ms=239000, end_ms=246000, text="Subtitle languages: English, Japanese, Spanish", ocr_confidence=0.99, source_track_ids=[212]),
    ]
    skipped: list[dict] = []
    kept = filter_boundary_unvoiced_and_distractor_cues(
        cues,
        skipped,
        duration_ms=duration_ms,
        title="final phase",
        artist="fripSide",
        asr_transcript=asr_transcript,
        vocal_profile=vocal_profile,
        include_review=False,
    )
    assert [c.text for c in kept] == ["We only seek strength for that miracle shines in this world"]
    assert [s["text"] for s in skipped] == ["Subtitle languages: English, Japanese, Spanish"]


def test_filter_boundary_unvoiced_and_distractor_cues_preserves_sung_title_token():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord
    from lyra_ocr.lyric.build import filter_boundary_unvoiced_and_distractor_cues
    from lyra_ocr.lyric.models import LyricCue

    duration_ms = 240000
    vocal_profile = np.zeros(4800, dtype=np.float32)
    vocal_profile[100:160] = 0.9   # active singing at 5000..8000ms
    vocal_profile[4640:4720] = 0.9  # active at 232000..236000ms (sign-off still rejected!)

    asr_transcript = ASRTranscript(
        language="ja",
        segments=[
            ASRSegment("Railgun", 5000, 8000, words=[ASRWord("Railgun", 5000, 8000)]),
            ASRSegment("line2", 40000, 44000, words=[ASRWord("line2", 40000, 44000)]),
            ASRSegment("line3", 80000, 84000, words=[ASRWord("line3", 80000, 84000)]),
            ASRSegment("line4", 120000, 124000, words=[ASRWord("line4", 120000, 124000)]),
            ASRSegment("line5", 214000, 218000, words=[ASRWord("line5", 214000, 218000)]),
        ],
    )

    cues = [
        LyricCue(start_ms=5000, end_ms=8000, text="Railgun", ocr_confidence=0.98, source_track_ids=[1]),
        LyricCue(start_ms=232000, end_ms=236000, text="Thanks for watching", ocr_confidence=0.99, source_track_ids=[2]),
    ]
    skipped: list[dict] = []

    kept = filter_boundary_unvoiced_and_distractor_cues(
        cues,
        skipped,
        duration_ms=duration_ms,
        title="only my railgun",
        artist="fripSide",
        asr_transcript=asr_transcript,
        vocal_profile=vocal_profile,
        include_review=False,
    )
    assert [c.text for c in kept] == ["Railgun"]
    assert [s["text"] for s in skipped] == ["Thanks for watching"]

    # Also preserved when only vocal_profile confirms active singing (asr_transcript=None)
    kept_vad_only = filter_boundary_unvoiced_and_distractor_cues(
        [LyricCue(start_ms=5000, end_ms=8000, text="Railgun", ocr_confidence=0.98, source_track_ids=[1])],
        [],
        duration_ms=duration_ms,
        title="only my railgun",
        artist="fripSide",
        asr_transcript=None,
        vocal_profile=vocal_profile,
        include_review=False,
    )
    assert [c.text for c in kept_vad_only] == ["Railgun"]


def test_build_lrc_falls_back_to_extract_audio_when_isolated_vocals_all_zero(tmp_path: Path):
    from lyra_ocr.lyric.models import ReferenceConfig

    artifacts_dir = tmp_path / "art_zero_vocals"
    artifacts_dir.mkdir()
    v_file = tmp_path / "vid.mp4"
    v_file.touch()

    manifest = {
        "video_id": "vid_zero",
        "video_path": str(v_file),
        "probe": {"duration": 20.0, "width": 1280, "height": 720},
    }
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 5000,
                "end_ms": 8000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "singing line here", "mean_centroid": [0.5, 0.85]},
                "segments": [
                    {"segment_id": 0, "start_ms": 5000, "end_ms": 8000, "text": "singing line here", "confidence": 0.95}
                ],
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    t = np.linspace(0.0, 10.0, 16000 * 10, endpoint=False, dtype=np.float32)
    nonzero_raw = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    observed_asr_audio: list[np.ndarray] = []
    observed_asr_labels: list[str] = []
    observed_align_audio: list[np.ndarray] = []
    observed_align_isolated: list[bool] = []
    observed_align_fallback: list[bool] = []

    def fake_asr(audio_source, **kwargs):
        observed_asr_audio.append(audio_source)
        observed_asr_labels.append(kwargs.get("audio_source_label", ""))
        return None

    def fake_align(cues_in, audio_in, **kwargs):
        observed_align_audio.append(audio_in)
        observed_align_isolated.append(bool(kwargs.get("is_isolated_vocals", False)))
        observed_align_fallback.append(bool(kwargs.get("generate_fallback_words", False)))
        return cues_in

    out_lrc = tmp_path / "zero_fallback.lrc"
    with (
        patch(
            "lyra_ocr.lyric.build.extract_audio_for_vad_and_asr",
            return_value={
                "vad_audio": nonzero_raw,
                "asr_audio": nonzero_raw,
                "vad_source": "raw_mix",
                "asr_source": "raw_mix",
                "is_isolated_vocals": False,
            },
        ) as mock_split,
        patch("lyra_ocr.lyric.build.transcribe_audio_words", side_effect=fake_asr),
        patch("lyra_ocr.lyric.build.align_cues_with_audio", side_effect=fake_align),
    ):
        build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            video_path=str(v_file),
            force=True,
            reference_config=ReferenceConfig(enable_audio_align=True, enable_asr=True),
        )

    assert mock_split.call_count == 1
    assert len(observed_asr_audio) == 1
    assert np.array_equal(observed_asr_audio[0], nonzero_raw)
    assert observed_asr_labels == ["raw_mix"]
    assert len(observed_align_audio) == 1
    assert np.array_equal(observed_align_audio[0], nonzero_raw)
    assert observed_align_isolated == [False]
    assert observed_align_fallback == [False]


def test_audit_and_recover_missing_lyrics_rescues_dropped_parallel_track_and_flags_gaps():
    from lyra_ocr.lyric.build import audit_and_recover_missing_lyrics
    from lyra_ocr.lyric.models import LyricCue

    # Build 3 major layers (>= 8 cues each): ja (layer 1), ja-Latn (layer 2), en (layer 3)
    # Gap in en at 20000..23000ms (index 2) and 40000..43000ms (index 5)
    cues: list[LyricCue] = []
    for i in range(12):
        s = (i + 1) * 7000
        e = s + 3000
        if i == 2:
            s, e = 20000, 23000
        elif i == 5:
            s, e = 40000, 43000
        cues.append(
            LyricCue(
                start_ms=s,
                end_ms=e,
                text=f"日本語の歌詞ライン{i}",
                layer_id=1,
                lang="ja",
                y_center=0.72,
                source_track_ids=[100 + i],
            )
        )
        cues.append(
            LyricCue(
                start_ms=s,
                end_ms=e,
                text=f"nihongo no kashi rain {i}",
                layer_id=2,
                lang="ja-Latn",
                y_center=0.80,
                source_track_ids=[200 + i],
            )
        )
        if i not in (2, 5):
            cues.append(
                LyricCue(
                    start_ms=s,
                    end_ms=e,
                    text=f"English lyric line {i}",
                    layer_id=3,
                    lang="en",
                    y_center=0.88,
                    source_track_ids=[300 + i],
                )
            )

    # Case 1: An unused English track at 20000..23000ms skipped as review/sparse -> rescued!
    # Also include a hard-rejected channel watermark at 40000..43000ms -> must NOT be rescued!
    tracks = [
        {
            "track_id": 901,
            "start_ms": 20000,
            "end_ms": 23000,
            "label": "non_lyric",
            "decision": "review",
            "confidence": 0.88,
            "qa_flags": ["needs_human_audit"],
            "features": {
                "dominant_text": "Even if the night falls down",
                "layer_id": None,
                "layer_kind": "sparse",
                "mean_centroid": [0.5, 0.88],
            },
            "segments": [
                {
                    "segment_id": 0,
                    "start_ms": 20000,
                    "end_ms": 23000,
                    "text": "Even if the night falls down",
                    "confidence": 0.88,
                }
            ],
        },
        {
            "track_id": 902,
            "start_ms": 40000,
            "end_ms": 43000,
            "label": "non_lyric",
            "decision": "reject",
            "confidence": 0.99,
            "qa_flags": ["metadata_channel_match"],
            "features": {
                "dominant_text": "Official Channel Watermark",
                "layer_id": 3,
                "layer_kind": "overlay",
                "mean_centroid": [0.5, 0.88],
            },
        },
    ]
    skipped = [
        {"track_id": 901, "segment_id": 0, "reason": "review", "label": "non_lyric", "decision": "review", "text": "Even if the night falls down"},
        {"track_id": 902, "segment_id": None, "reason": "non_lyric", "label": "non_lyric", "decision": "reject", "text": "Official Channel Watermark"},
    ]

    recovered_cues, warnings = audit_and_recover_missing_lyrics(
        cues, tracks, skipped, include_review=True
    )

    rescued = [c for c in recovered_cues if c.source_track_ids == [901]]
    assert len(rescued) == 1
    assert rescued[0].text == "Even if the night falls down"
    assert rescued[0].layer_id == 3
    assert rescued[0].lang == "en"
    assert "cross_layer_gap_rescued" in rescued[0].qa_flags
    assert all(s["track_id"] != 901 for s in skipped)

    # Watermark 902 was NOT rescued, so 40.0s..43.0s remains unrecovered and records warning
    assert all(c.source_track_ids != [902] for c in recovered_cues)
    assert "missing_parallel_cue: lang=en at 40.0s..43.0s" in warnings

    # Case 2: No track on screen at 20000..23000ms -> records missing_parallel_cue warning
    recovered_no_track, warnings_no_track = audit_and_recover_missing_lyrics(cues, [], [])
    assert "missing_parallel_cue: lang=en at 20.0s..23.0s" in warnings_no_track
    assert warnings_no_track.count("missing_parallel_cue: lang=en at 20.0s..23.0s") == 1


def test_audit_and_recover_missing_lyrics_blocks_split_title_and_asr_unvoiced_and_respects_mixed_lang_layer():
    from lyra_ocr.lyric.build import audit_and_recover_missing_lyrics
    from lyra_ocr.lyric.models import LyricCue

    cues: list[LyricCue] = []
    for i in range(12):
        s = (i + 1) * 7000
        e = s + 3000
        if i == 2:
            s, e = 20000, 23000
        elif i == 3:
            s, e = 30000, 33000
        elif i == 5:
            s, e = 40000, 43000
        elif i == 6:
            s, e = 50000, 53000

        cues.append(
            LyricCue(
                start_ms=s,
                end_ms=e,
                text=f"日本語の歌詞ライン{i}",
                layer_id=1,
                lang="ja",
                y_center=0.72,
                source_track_ids=[100 + i],
            )
        )
        # Mixed-language "en" cue inside layer_id=2 (ja-Latn) at 30000..33000ms
        if i == 3:
            cues.append(
                LyricCue(
                    start_ms=s,
                    end_ms=e,
                    text="Fly away tonight",
                    layer_id=2,
                    lang="en",
                    y_center=0.80,
                    source_track_ids=[200 + i],
                )
            )
        else:
            cues.append(
                LyricCue(
                    start_ms=s,
                    end_ms=e,
                    text=f"nihongo no kashi rain {i}",
                    layer_id=2,
                    lang="ja-Latn",
                    y_center=0.80,
                    source_track_ids=[200 + i],
                )
            )
        # Leave gaps in en (layer 3) at indices 2 (20s), 5 (40s), 6 (50s)
        if i not in (2, 5, 6):
            cues.append(
                LyricCue(
                    start_ms=s,
                    end_ms=e,
                    text=f"English lyric line {i}",
                    layer_id=3,
                    lang="en",
                    y_center=0.88,
                    source_track_ids=[300 + i],
                )
            )

    tracks = [
        {
            "track_id": 910,
            "start_ms": 20000,
            "end_ms": 23000,
            "label": "non_lyric",
            "decision": "reject",
            "confidence": 0.90,
            "qa_flags": ["split_title_card_fragment"],
            "features": {"dominant_text": "Railgun", "layer_id": 3, "mean_centroid": [0.5, 0.88]},
        },
        {
            "track_id": 911,
            "start_ms": 40000,
            "end_ms": 43000,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.50,
            "qa_flags": [],
            "features": {"dominant_text": "Unvoiced instrumental text", "layer_id": 3, "mean_centroid": [0.5, 0.88]},
        },
        {
            "track_id": 912,
            "start_ms": 50000,
            "end_ms": 53000,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.55,
            "qa_flags": ["asr_unvoiced"],
            "features": {"dominant_text": "Another unvoiced caption", "layer_id": 3, "mean_centroid": [0.5, 0.88]},
        },
    ]
    skipped = [
        {"track_id": 910, "segment_id": None, "reason": "non_lyric", "label": "non_lyric", "decision": "reject", "text": "Railgun"},
        {"track_id": 911, "segment_id": None, "reason": "asr_unvoiced", "label": "lyric", "decision": "accept", "text": "Unvoiced instrumental text"},
        {"track_id": 912, "segment_id": None, "reason": "asr_unvoiced", "label": "lyric", "decision": "accept", "text": "Another unvoiced caption"},
    ]

    recovered, warnings = audit_and_recover_missing_lyrics(cues, tracks, skipped)
    rescued_tids = {tid for c in recovered for tid in c.source_track_ids}
    assert 910 not in rescued_tids
    assert 911 not in rescued_tids
    assert 912 not in rescued_tids
    assert "missing_parallel_cue: lang=en at 20.0s..23.0s" in warnings
    assert "missing_parallel_cue: lang=en at 40.0s..43.0s" in warnings
    assert "missing_parallel_cue: lang=en at 50.0s..53.0s" in warnings
    # Mixed-language "en" cue on layer 2 (ja-Latn) at 30.0s..33.0s must NOT trigger missing_parallel_cue
    assert all("30.0s..33.0s" not in w for w in warnings)


def test_build_lrc_from_artifacts_audits_and_recovers_parallel_lyrics(tmp_path: Path):
    artifacts_dir = tmp_path / "art_audit_integration"
    artifacts_dir.mkdir()
    manifest = {
        "video_id": "vid_audit",
        "probe": {"duration": 100.0, "width": 1280, "height": 720},
    }

    ja_lines = [
        "夜空の星を見上げて", "風が頬を撫でてゆく", "遠い記憶が蘇る", "夢の続きを追いかけ",
        "明日へ向かう旅路", "君の声が響いてる", "光が差し込む朝に", "涙を拭いて歩こう",
        "新しい世界が開く", "未来へ続くこの道",
    ]
    ro_lines = [
        "yozora no hoshi wo miagete", "kaze ga hoho wo nadete yuku", "tooi kioku ga yomigaeru", "yume no tsuzuki wo oikake",
        "ashita e mukau tabiji", "kimi no koe ga hibiiteru", "hikari ga sashikomu asa ni", "namida wo fuite arukou",
        "atarashii sekai ga hiraku", "mirai e tsuzuku kono michi",
    ]
    en_lines = [
        "Looking up at stars tonight", "Breeze is brushing past my face", "Even when the night is cold", "Chasing dreams beyond the sky",
        "Walking down tomorrow road", "", "Morning light breaks through the dark", "Wiping tears and moving on",
        "Brand new world is opening", "Pathway leading to the future",
    ]

    tracks_list: list[dict] = []
    for i in range(10):
        s = (i + 1) * 7000
        e = s + 3000
        if i == 2:
            s, e = 20000, 23000
        elif i == 5:
            s, e = 40000, 43000

        tracks_list.append({
            "track_id": 100 + i,
            "start_ms": s,
            "end_ms": e,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.96,
            "bbox": [300, 500, 980, 536],
            "features": {"dominant_text": ja_lines[i], "mean_centroid": [0.5, 0.72]},
            "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": ja_lines[i], "confidence": 0.96, "num_occurrences": 4}],
        })
        tracks_list.append({
            "track_id": 200 + i,
            "start_ms": s,
            "end_ms": e,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.95,
            "bbox": [300, 560, 980, 596],
            "features": {"dominant_text": ro_lines[i], "mean_centroid": [0.5, 0.80]},
            "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": ro_lines[i], "confidence": 0.95, "num_occurrences": 4}],
        })
        if i == 2:
            # Recoverable gap on en layer: skipped as non_lyric/review at 20000..23000ms
            tracks_list.append({
                "track_id": 300 + i,
                "start_ms": s,
                "end_ms": e,
                "label": "non_lyric",
                "decision": "review",
                "confidence": 0.91,
                "qa_flags": ["needs_human_audit"],
                "bbox": [300, 620, 980, 656],
                "features": {"dominant_text": en_lines[i], "mean_centroid": [0.5, 0.88]},
                "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": en_lines[i], "confidence": 0.91, "num_occurrences": 4}],
            })
        elif i != 5:
            tracks_list.append({
                "track_id": 300 + i,
                "start_ms": s,
                "end_ms": e,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.94,
                "bbox": [300, 620, 980, 656],
                "features": {"dominant_text": en_lines[i], "mean_centroid": [0.5, 0.88]},
                "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": en_lines[i], "confidence": 0.94, "num_occurrences": 4}],
            })
        # Note: i == 5 (40000..43000ms) has NO en track at all -> unrecoverable gap

    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps({"tracks": tracks_list}), encoding="utf-8")

    out_lrc = tmp_path / "audit_out.lrc"
    res = build_lrc_from_artifacts(artifacts_dir, out_lrc, include_review=True, force=True)

    cues_json = json.loads((tmp_path / "audit_out.cues.json").read_text(encoding="utf-8"))
    rescued_cues = [c for c in cues_json["cues"] if c["source_track_ids"] == [302]]
    assert len(rescued_cues) == 1
    assert rescued_cues[0]["text"] == "Even when the night is cold"
    assert "cross_layer_gap_rescued" in rescued_cues[0]["qa_flags"]
    assert all(s.get("track_id") != 302 for s in res["skipped"])

    expected_warning = "missing_parallel_cue: lang=en at 40.0s..43.0s"
    assert res["reference_warnings"].count(expected_warning) == 1
    assert cues_json["reference_warnings"].count(expected_warning) == 1


def test_filter_boundary_cues_preserves_lyrics_with_stopword_and_multiword_artists():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord
    from lyra_ocr.lyric.build import filter_boundary_unvoiced_and_distractor_cues
    from lyra_ocr.lyric.models import LyricCue

    duration_ms = 240000
    vocal_profile = np.zeros(4800, dtype=np.float32)
    vocal_profile[40:300] = 0.9  # active vocals at 2s..15s

    asr_transcript = ASRTranscript(
        language="en",
        segments=[
            ASRSegment("in the dark walker alone", 2000, 12000, words=[
                ASRWord("in", 2000, 2500),
                ASRWord("the", 2500, 3000),
                ASRWord("dark", 3000, 4000),
                ASRWord("walker", 6000, 7500),
                ASRWord("alone", 7500, 9000),
            ]),
            ASRSegment("line2", 40000, 44000, words=[ASRWord("line2", 40000, 44000)]),
            ASRSegment("line3", 80000, 84000, words=[ASRWord("line3", 80000, 84000)]),
            ASRSegment("line4", 120000, 124000, words=[ASRWord("line4", 120000, 124000)]),
            ASRSegment("line5", 200000, 204000, words=[ASRWord("line5", 200000, 204000)]),
        ],
    )

    cues_1 = [
        LyricCue(start_ms=2000, end_ms=4500, text="in the dark", ocr_confidence=0.98, source_track_ids=[1]),
        LyricCue(start_ms=5000, end_ms=7500, text="look at the sky", ocr_confidence=0.98, source_track_ids=[2]),
    ]
    skipped_1: list[dict] = []
    kept_1 = filter_boundary_unvoiced_and_distractor_cues(
        cues_1,
        skipped_1,
        duration_ms=duration_ms,
        title="Closer",
        artist="The Chainsmokers",
        channel="The Chainsmokers",
        asr_transcript=asr_transcript,
        vocal_profile=vocal_profile,
    )
    assert [c.text for c in kept_1] == ["in the dark", "look at the sky"]
    assert skipped_1 == []

    cues_2 = [
        LyricCue(start_ms=6000, end_ms=9000, text="walker alone", ocr_confidence=0.98, source_track_ids=[3]),
        LyricCue(start_ms=9500, end_ms=11500, text="walk alone", ocr_confidence=0.98, source_track_ids=[4]),
    ]
    skipped_2: list[dict] = []
    kept_2 = filter_boundary_unvoiced_and_distractor_cues(
        cues_2,
        skipped_2,
        duration_ms=duration_ms,
        title="Faded",
        artist="Alan Walker",
        channel="Alan Walker",
        asr_transcript=asr_transcript,
        vocal_profile=vocal_profile,
    )
    assert [c.text for c in kept_2] == ["walker alone", "walk alone"]
    assert skipped_2 == []


def test_audit_and_recover_missing_lyrics_blocks_human_reject_quality_gate_single_frame_and_reject_decision(tmp_path: Path):
    from lyra_ocr.lyric.build import audit_and_recover_missing_lyrics
    from lyra_ocr.lyric.models import LyricCue

    cues: list[LyricCue] = []
    for i in range(12):
        s = (i + 1) * 7000
        e = s + 3000
        if i == 2:
            s, e = 20000, 23000
        elif i == 3:
            s, e = 30000, 33000
        elif i == 5:
            s, e = 40000, 43000
        elif i == 6:
            s, e = 50000, 53000

        cues.append(
            LyricCue(
                start_ms=s,
                end_ms=e,
                text=f"日本語の歌詞ライン{i}",
                layer_id=1,
                lang="ja",
                y_center=0.72,
                source_track_ids=[100 + i],
            )
        )
        cues.append(
            LyricCue(
                start_ms=s,
                end_ms=e,
                text=f"nihongo no kashi rain {i}",
                layer_id=2,
                lang="ja-Latn",
                y_center=0.80,
                source_track_ids=[200 + i],
            )
        )
        if i not in (2, 3, 5, 6):
            cues.append(
                LyricCue(
                    start_ms=s,
                    end_ms=e,
                    text=f"English lyric line {i}",
                    layer_id=3,
                    lang="en",
                    y_center=0.88,
                    source_track_ids=[300 + i],
                )
            )

    tracks = [
        # decision="reject" with no qa_flags
        {
            "track_id": 920,
            "start_ms": 20000,
            "end_ms": 23000,
            "label": "non_lyric",
            "decision": "reject",
            "confidence": 0.90,
            "qa_flags": [],
            "features": {"dominant_text": "Rejected without flag", "layer_id": 3, "mean_centroid": [0.5, 0.88]},
        },
        # Quality-gated low_ocr_confidence in skipped (track itself has decision="accept")
        {
            "track_id": 921,
            "start_ms": 30000,
            "end_ms": 33000,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.40,
            "qa_flags": [],
            "features": {"dominant_text": "Garbled low conf ocr", "layer_id": 3, "mean_centroid": [0.5, 0.88]},
        },
        # Quality-gated low_text_quality in skipped
        {
            "track_id": 922,
            "start_ms": 40000,
            "end_ms": 43000,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.70,
            "qa_flags": [],
            "features": {"dominant_text": "xzqv blarg qwfp", "layer_id": 3, "mean_centroid": [0.5, 0.88]},
        },
        # single_frame_isolated qa_flag
        {
            "track_id": 923,
            "start_ms": 50000,
            "end_ms": 53000,
            "label": "non_lyric",
            "decision": "review",
            "confidence": 0.80,
            "qa_flags": ["single_frame_isolated"],
            "features": {"dominant_text": "Single frame noise", "layer_id": 3, "mean_centroid": [0.5, 0.88]},
        },
    ]
    skipped = [
        {"track_id": 920, "segment_id": None, "reason": "non_lyric", "label": "non_lyric", "decision": "reject", "text": "Rejected without flag"},
        {"track_id": 921, "segment_id": 0, "reason": "low_ocr_confidence", "label": "lyric", "decision": "review", "text": "Garbled low conf ocr", "qa_flags": ["low_ocr_confidence"]},
        {"track_id": 922, "segment_id": 0, "reason": "low_text_quality", "label": "lyric", "decision": "review", "text": "xzqv blarg qwfp", "qa_flags": ["low_text_quality"]},
        {"track_id": 923, "segment_id": None, "reason": "review", "label": "non_lyric", "decision": "review", "text": "Single frame noise"},
    ]

    recovered, warnings = audit_and_recover_missing_lyrics(cues, tracks, skipped)
    rescued_tids = {tid for c in recovered for tid in c.source_track_ids}
    assert 920 not in rescued_tids
    assert 921 not in rescued_tids
    assert 922 not in rescued_tids
    assert 923 not in rescued_tids

    # End-to-end check: human rejection in labels.jsonl + low_ocr_confidence must NOT be resurrected
    artifacts_dir = tmp_path / "art_human_reject"
    artifacts_dir.mkdir()
    manifest = {"video_id": "vid_hr", "probe": {"duration": 100.0, "width": 1280, "height": 720}}

    ja_lines = [
        "夜空の星を見上げて", "風が頬を撫でてゆく", "遠い記憶が蘇る", "夢の続きを追いかけ",
        "明日へ向かう旅路", "君の声が響いてる", "光が差し込む朝に", "涙を拭いて歩こう",
        "新しい世界が開く", "未来へ続くこの道",
    ]
    ro_lines = [
        "yozora no hoshi wo miagete", "kaze ga hoho wo nadete yuku", "tooi kioku ga yomigaeru", "yume no tsuzuki wo oikake",
        "ashita e mukau tabiji", "kimi no koe ga hibiiteru", "hikari ga sashikomu asa ni", "namida wo fuite arukou",
        "atarashii sekai ga hiraku", "mirai e tsuzuku kono michi",
    ]
    en_lines = [
        "Looking up at stars tonight", "Breeze is brushing past my face", "Even when the night is cold", "Chasing dreams beyond the sky",
        "Walking down tomorrow road", "Garbled unreadable line", "Morning light breaks through the dark", "Wiping tears and moving on",
        "Brand new world is opening", "Pathway leading to the future",
    ]
    e2e_tracks: list[dict] = []
    for i in range(10):
        s = (i + 1) * 7000
        e = s + 3000
        e2e_tracks.append({
            "track_id": 100 + i,
            "start_ms": s,
            "end_ms": e,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.96,
            "bbox": [300, 500, 980, 536],
            "features": {"dominant_text": ja_lines[i], "mean_centroid": [0.5, 0.72]},
            "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": ja_lines[i], "confidence": 0.96, "num_occurrences": 4}],
        })
        e2e_tracks.append({
            "track_id": 200 + i,
            "start_ms": s,
            "end_ms": e,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.95,
            "bbox": [300, 560, 980, 596],
            "features": {"dominant_text": ro_lines[i], "mean_centroid": [0.5, 0.80]},
            "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": ro_lines[i], "confidence": 0.95, "num_occurrences": 4}],
        })
        # i == 2 (track 302) will be human-rejected in labels.jsonl despite tracks.json having label="lyric", decision="accept"
        # i == 5 (track 305) will be quality-gated by low OCR confidence (0.35)
        conf = 0.35 if i == 5 else 0.94
        e2e_tracks.append({
            "track_id": 300 + i,
            "start_ms": s,
            "end_ms": e,
            "label": "lyric",
            "decision": "accept",
            "confidence": conf,
            "bbox": [300, 620, 980, 656],
            "features": {"dominant_text": en_lines[i], "mean_centroid": [0.5, 0.88]},
            "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": en_lines[i], "confidence": conf, "num_occurrences": 4}],
        })

    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps({"tracks": e2e_tracks}), encoding="utf-8")
    (artifacts_dir / "labels.jsonl").write_text(
        json.dumps({"video_id": "vid_hr", "track_id": "302", "human_label": "non_lyric", "human_decision": "reject", "annotator": "human"}) + "\n",
        encoding="utf-8",
    )

    out_lrc = tmp_path / "human_reject.lrc"
    build_lrc_from_artifacts(artifacts_dir, out_lrc, include_review=False, force=True)
    cues_json = json.loads((tmp_path / "human_reject.cues.json").read_text(encoding="utf-8"))
    final_tids = {tid for c in cues_json["cues"] for tid in c["source_track_ids"]}
    assert 302 not in final_tids
    assert 305 not in final_tids


def test_build_lrc_isolated_vocals_primary_path_flows_into_vad_asr_and_align(tmp_path: Path):
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord
    from lyra_ocr.lyric.models import ReferenceConfig

    artifacts_dir = tmp_path / "art_isolated_primary"
    artifacts_dir.mkdir()
    v_file = tmp_path / "vid_primary.mp4"
    v_file.touch()

    manifest = {
        "video_id": "vid_primary",
        "video_path": str(v_file),
        "probe": {"duration": 20.0, "width": 1280, "height": 720},
    }
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 2000,
                "end_ms": 5000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "singing out loud", "mean_centroid": [0.5, 0.85]},
                "segments": [
                    {"segment_id": 0, "start_ms": 2000, "end_ms": 5000, "text": "singing out loud", "confidence": 0.95}
                ],
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    t = np.linspace(0.0, 6.0, 16000 * 6, endpoint=False, dtype=np.float32)
    isolated_vocals = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    vad_calls: list[bool] = []
    asr_audio_inputs: list[np.ndarray] = []
    asr_source_labels: list[str] = []
    align_audio_inputs: list[np.ndarray] = []
    align_isolated_flags: list[bool] = []

    def fake_vad(audio_in, *, is_isolated_vocals=False, **kwargs):
        vad_calls.append(bool(is_isolated_vocals))
        return np.ones(120, dtype=np.float32)

    def fake_asr(audio_in, **kwargs):
        asr_audio_inputs.append(audio_in)
        asr_source_labels.append(kwargs.get("audio_source_label", ""))
        return ASRTranscript(
            language="en",
            segments=[
                ASRSegment(
                    text="singing out loud",
                    start_ms=2000,
                    end_ms=5000,
                    language="en",
                    words=[
                        ASRWord("singing", 2000, 3000),
                        ASRWord("out", 3000, 3800),
                        ASRWord("loud", 3800, 5000),
                    ],
                )
            ],
        )

    def fake_align(cues_in, audio_in, **kwargs):
        align_audio_inputs.append(audio_in)
        align_isolated_flags.append(bool(kwargs.get("is_isolated_vocals", False)))
        return cues_in

    out_lrc = tmp_path / "primary_isolated.lrc"
    with (
        patch(
            "lyra_ocr.lyric.build.extract_audio_for_vad_and_asr",
            return_value={
                "vad_audio": isolated_vocals,
                "asr_audio": isolated_vocals,
                "vad_source": "demucs",
                "asr_source": "demucs",
                "is_isolated_vocals": True,
            },
        ) as mock_split,
        patch("lyra_ocr.lyric.build.compute_vocal_activity_profile", side_effect=fake_vad),
        patch("lyra_ocr.lyric.build.transcribe_audio_words", side_effect=fake_asr),
        patch("lyra_ocr.lyric.build.align_cues_with_audio", side_effect=fake_align),
    ):
        build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            video_path=str(v_file),
            force=True,
            enhanced=True,
            reference_config=ReferenceConfig(enable_audio_align=True, enable_asr=True),
        )

    assert mock_split.call_count == 1
    assert vad_calls == [True]
    assert len(asr_audio_inputs) == 1
    assert np.array_equal(asr_audio_inputs[0], isolated_vocals)
    assert asr_source_labels == ["demucs"]
    assert len(align_audio_inputs) == 1
    assert np.array_equal(align_audio_inputs[0], isolated_vocals)
    assert align_isolated_flags == [True]


def test_audit_and_recover_missing_lyrics_runs_quality_gate_and_consolidates_segments():
    from lyra_ocr.lyric.build import audit_and_recover_missing_lyrics
    from lyra_ocr.lyric.models import LyricCue

    # 8-cue major ja layer (layer 1) and 8-cue major en layer (layer 2), gaps at 20..23s and 30..33s
    cues: list[LyricCue] = []
    for i in range(10):
        t0 = i * 5000 + 10000
        t1 = t0 + 3000
        cues.append(
            LyricCue(
                start_ms=t0,
                end_ms=t1,
                text=f"日本語の歌詞ライン {i}",
                layer_id=1,
                lang="ja",
                y_center=0.80,
                source_track_ids=[i + 1],
            )
        )
        if i not in (2, 4):  # gaps at 20..23s (i=2) and 30..33s (i=4)
            cues.append(
                LyricCue(
                    start_ms=t0,
                    end_ms=t1,
                    text=f"English lyric line {i}",
                    layer_id=2,
                    lang="en",
                    y_center=0.90,
                    source_track_ids=[100 + i],
                )
            )

    # Track 501 at 20..23s is OCR garbage ("~ * ~", low confidence 0.20) in review state -> MUST NOT rescue!
    # Track 502 at 30..33s is valid CJK jitter track on layer 1 (Wait: let's add a gap on layer 1 too at 40..43s!)
    cues = [c for c in cues if not (c.layer_id == 1 and c.start_ms == 40000)]

    tracks = [
        {
            "track_id": 501,
            "start_ms": 20000,
            "end_ms": 23000,
            "label": "lyric",
            "decision": "review",
            "confidence": 0.20,
            "features": {"dominant_text": "~ * ~", "layer_id": 2, "mean_centroid": [0.5, 0.90]},
            "segments": [
                {"segment_id": 0, "start_ms": 20000, "end_ms": 23000, "text": "~ * ~", "confidence": 0.20}
            ],
        },
        {
            "track_id": 502,
            "start_ms": 30000,
            "end_ms": 33000,
            "label": "lyric",
            "decision": "review",
            "confidence": 0.25,
            "features": {"dominant_text": "xqzwv btrmp klznp", "layer_id": 2, "mean_centroid": [0.5, 0.90]},
            "segments": [
                {"segment_id": 0, "start_ms": 30000, "end_ms": 33000, "text": "xqzwv btrmp klznp", "confidence": 0.25}
            ],
        },
        {
            "track_id": 503,
            "start_ms": 40000,
            "end_ms": 43000,
            "label": "lyric",
            "decision": "review",
            "confidence": 0.85,
            "features": {"dominant_text": "君ノ声モ 届カナイヨ", "layer_id": 1, "mean_centroid": [0.5, 0.80]},
            "segments": [
                {"segment_id": 0, "start_ms": 40000, "end_ms": 41000, "text": "君ノ声モ届力ナ但", "confidence": 0.78, "num_occurrences": 1},
                {"segment_id": 1, "start_ms": 41000, "end_ms": 43000, "text": "君ノ声モ 届カナイヨ", "confidence": 0.92, "num_occurrences": 1},
            ],
        },
    ]
    skipped = [
        {"track_id": 501, "reason": "review", "label": "lyric", "decision": "review", "text": "~ * ~"},
        {"track_id": 502, "reason": "review", "label": "lyric", "decision": "review", "text": "xqzwv btrmp klznp"},
        {"track_id": 503, "reason": "review", "label": "lyric", "decision": "review", "text": "君ノ声モ 届カナイヨ"},
    ]

    out_cues, warnings = audit_and_recover_missing_lyrics(
        cues, tracks, skipped, include_review=True
    )
    rescued_tids = {tid for c in out_cues for tid in c.source_track_ids}
    assert 501 not in rescued_tids
    assert 502 not in rescued_tids
    assert 503 in rescued_tids
    c503 = next(c for c in out_cues if 503 in c.source_track_ids)
    assert c503.start_ms == 40000
    assert c503.end_ms == 43000
    assert c503.text == "君ノ声モ 届カナイヨ"
    assert any("lang=en at 20.0s..23.0s" in w for w in warnings)
    assert any("lang=en at 30.0s..33.0s" in w for w in warnings)


def test_vocal_gap_audit_detects_missing_lyrics_on_single_layer():
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord
    from lyra_ocr.lyric.build import audit_and_recover_missing_lyrics
    from lyra_ocr.lyric.models import LyricCue

    # 1 layer with cues at 0..2000 and 20000..22000
    cues = [
        LyricCue(start_ms=0, end_ms=2000, text="First lyric line", layer_id=1, lang="en", y_center=0.85, source_track_ids=[1]),
        LyricCue(start_ms=20000, end_ms=22000, text="Second lyric line", layer_id=1, lang="en", y_center=0.85, source_track_ids=[2]),
    ]
    # 50ms hop -> 440 frames = 22000ms; active vocals in 5000..15000ms (frames 100..300)
    vocal_profile = np.zeros(440, dtype=np.float32)
    vocal_profile[100:300] = 0.9

    asr = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(
                text="Whisper hallucinated lyrics",
                start_ms=6000,
                end_ms=14000,
                words=[ASRWord("Whisper", 6000, 8000), ASRWord("lyrics", 10000, 14000)],
            )
        ],
    )

    out_cues, warnings = audit_and_recover_missing_lyrics(
        cues, [], [], vocal_profile=vocal_profile, asr_transcript=asr
    )
    assert any("suspected_missing_lyrics" in w for w in warnings)
    # Must NEVER insert Whisper text into cues
    assert len(out_cues) == 2
    assert all("Whisper" not in c.text for c in out_cues)

    # Instrumental break (unvoiced profile) -> no suspected_missing_lyrics warning
    silent_profile = np.zeros(440, dtype=np.float32)
    _, silent_warnings = audit_and_recover_missing_lyrics(
        cues, [], [], vocal_profile=silent_profile, asr_transcript=asr
    )
    assert not any("suspected_missing_lyrics" in w for w in silent_warnings)


def test_vocal_gap_audit_rescues_review_track_respecting_include_review():
    from lyra_ocr.lyric.build import audit_and_recover_missing_lyrics
    from lyra_ocr.lyric.models import LyricCue

    cues = [
        LyricCue(start_ms=0, end_ms=2000, text="First lyric line", layer_id=1, lang="en", y_center=0.85, source_track_ids=[1]),
        LyricCue(start_ms=20000, end_ms=22000, text="Second lyric line", layer_id=1, lang="en", y_center=0.85, source_track_ids=[2]),
    ]
    vocal_profile = np.zeros(440, dtype=np.float32)
    vocal_profile[100:300] = 0.9

    tracks = [
        {
            "track_id": 77,
            "start_ms": 8000,
            "end_ms": 14000,
            "label": "lyric",
            "decision": "review",
            "confidence": 0.85,
            "features": {"dominant_text": "Rescued chorus line here", "layer_id": 1, "mean_centroid": [0.5, 0.85]},
            "segments": [
                {"segment_id": 0, "start_ms": 8000, "end_ms": 14000, "text": "Rescued chorus line here", "confidence": 0.85},
            ],
        }
    ]
    skipped_no_review = [
        {"track_id": 77, "segment_id": 0, "reason": "review", "label": "lyric", "decision": "review", "text": "Rescued chorus line here"},
        {"track_id": 77, "segment_id": 1, "reason": "review", "label": "lyric", "decision": "review", "text": "Other segment"},
    ]

    # include_review=False -> must NOT insert review_required cue, emits warning
    out_no_rev, warn_no_rev = audit_and_recover_missing_lyrics(
        cues, tracks, skipped_no_review, vocal_profile=vocal_profile, include_review=False
    )
    assert len(out_no_rev) == 2
    assert any("suspected_missing_lyrics" in w for w in warn_no_rev)
    assert len(skipped_no_review) == 2

    # include_review=True -> rescues track with review_required=True and removes only (77, 0) from skipped
    skipped_with_review = [dict(s) for s in skipped_no_review]
    out_with_rev, _ = audit_and_recover_missing_lyrics(
        cues, tracks, skipped_with_review, vocal_profile=vocal_profile, include_review=True
    )
    rescued = [c for c in out_with_rev if 77 in c.source_track_ids]
    assert len(rescued) == 1
    assert rescued[0].review_required is True
    assert rescued[0].text == "Rescued chorus line here"
    assert [(s["track_id"], s["segment_id"]) for s in skipped_with_review] == [(77, 1)]


def test_audit_and_recover_missing_lyrics_cleans_skipped_per_segment_id():
    from lyra_ocr.lyric.build import audit_and_recover_missing_lyrics
    from lyra_ocr.lyric.models import LyricCue

    cues: list[LyricCue] = []
    for i in range(10):
        s = (i + 1) * 5000
        e = s + 2500
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語ライン{i}", layer_id=1, lang="ja", y_center=0.75, source_track_ids=[i + 1]))
        if i != 2:  # gap at 15000..17500
            cues.append(LyricCue(start_ms=s, end_ms=e, text=f"English line {i}", layer_id=2, lang="en", y_center=0.88, source_track_ids=[100 + i]))

    tracks = [
        {
            "track_id": 801,
            "start_ms": 15000,
            "end_ms": 17500,
            "label": "lyric",
            "decision": "review",
            "confidence": 0.90,
            "features": {"dominant_text": "Recovered segment zero", "layer_id": 2, "mean_centroid": [0.5, 0.88]},
            "segments": [
                {"segment_id": 0, "start_ms": 15000, "end_ms": 17500, "text": "Recovered segment zero", "confidence": 0.90},
            ],
        }
    ]
    skipped = [
        {"track_id": 801, "segment_id": 0, "reason": "review", "label": "lyric", "decision": "review", "text": "Recovered segment zero"},
        {"track_id": 801, "segment_id": 1, "reason": "review", "label": "lyric", "decision": "review", "text": "Unrescued segment one"},
    ]

    out_cues, _ = audit_and_recover_missing_lyrics(
        cues, tracks, skipped, include_review=True
    )
    assert any(801 in c.source_track_ids for c in out_cues)
    # Only segment 0 was rescued; segment 1 must remain in skipped
    assert [(s["track_id"], s["segment_id"]) for s in skipped] == [(801, 1)]


def test_sparse_asr_with_none_ocr_confidence_never_drops_cue(tmp_path: Path):
    artifacts_dir = tmp_path / "art_sparse_none"
    artifacts_dir.mkdir()
    manifest = {
        "video_id": "vid_sparse_none",
        "probe": {"duration": 120.0, "width": 1280, "height": 720},
    }
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 10000,
                "end_ms": 13000,
                "label": "lyric",
                "decision": "accept",
                "features": {"dominant_text": "hello mysterious line", "mean_centroid": [0.5, 0.85]},
                "segments": [
                    {"segment_id": 0, "start_ms": 10000, "end_ms": 13000, "text": "hello mysterious line"}
                ],
            }
        ],
    }
    asr_payload = {
        "language": "en",
        "model_size": "small",
        "segments": [
            {
                "text": "far away lyric",
                "start_ms": 90000,
                "end_ms": 93000,
                "language": "en",
                "words": [{"word": "far", "start_ms": 90000, "end_ms": 91000, "probability": 0.9}],
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    (artifacts_dir / "asr_transcript.json").write_text(json.dumps(asr_payload), encoding="utf-8")

    out_lrc = tmp_path / "sparse_none.lrc"
    res = build_lrc_from_artifacts(artifacts_dir, out_lrc, include_review=False, force=True)
    assert res["n_cues"] == 1
    assert not any(s.get("reason") == "asr_unvoiced" for s in res["skipped"])

    cues_data = json.loads((tmp_path / "sparse_none.cues.json").read_text(encoding="utf-8"))
    cues = cues_data["cues"]
    assert len(cues) == 1
    assert cues[0]["ocr_confidence"] is None
    assert cues[0]["audio_evidence"] == "missing"
    assert "asr_unvoiced" not in cues[0]["qa_flags"]


def test_dense_asr_and_silent_vad_gates_low_conf_only_and_keeps_none_conf(tmp_path: Path):
    artifacts_dir = tmp_path / "art_dense_silent"
    artifacts_dir.mkdir()
    v_file = tmp_path / "dense.mp4"
    v_file.touch()
    manifest = {
        "video_id": "vid_dense_silent",
        "video_path": str(v_file),
        "probe": {"duration": 120.0, "width": 1280, "height": 720},
    }
    tracks = {
        "total_tracks": 2,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 30000,
                "end_ms": 33000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.58,
                "features": {"dominant_text": "subscribe watermark line", "mean_centroid": [0.5, 0.85]},
                "segments": [
                    {"segment_id": 0, "start_ms": 30000, "end_ms": 33000, "text": "subscribe watermark line", "confidence": 0.58}
                ],
            },
            {
                "track_id": 2,
                "start_ms": 40000,
                "end_ms": 43000,
                "label": "lyric",
                "decision": "accept",
                "features": {"dominant_text": "unknown conf lyric line", "mean_centroid": [0.5, 0.85]},
                "segments": [
                    {"segment_id": 0, "start_ms": 40000, "end_ms": 43000, "text": "unknown conf lyric line"}
                ],
            },
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord

    dense_asr = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(f"sung line {i}", 60000 + i * 4000, 62000 + i * 4000, words=[ASRWord(f"sung{i}", 60000 + i * 4000, 62000 + i * 4000)])
            for i in range(6)
        ],
    )
    silent_profile = np.zeros(2400, dtype=np.float32)  # 120s at 50ms hop
    audio_arr = np.ones(16000 * 10, dtype=np.float32) * 0.01

    out_lrc = tmp_path / "dense_silent.lrc"
    cfg = CorrectionConfig(method="dictionary", min_ocr_confidence=0.50)
    with (
        patch(
            "lyra_ocr.lyric.build.extract_audio_for_vad_and_asr",
            return_value={
                "vad_audio": audio_arr,
                "asr_audio": audio_arr,
                "vad_source": "midside_hpss",
                "asr_source": "raw_mix",
                "is_isolated_vocals": False,
            },
        ),
        patch("lyra_ocr.lyric.build.compute_vocal_activity_profile", return_value=silent_profile),
        patch("lyra_ocr.lyric.build.transcribe_audio_words", return_value=dense_asr),
        patch("lyra_ocr.lyric.build.align_cues_with_audio", side_effect=lambda c, *a, **kw: c),
    ):
        res = build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            video_path=str(v_file),
            include_review=False,
            correction_config=cfg,
            force=True,
        )

    assert res["n_cues"] == 1
    assert any(s.get("track_id") == 1 and s.get("reason") == "asr_unvoiced" for s in res["skipped"])
    cues_data = json.loads((tmp_path / "dense_silent.cues.json").read_text(encoding="utf-8"))
    assert cues_data["cues"][0]["source_track_ids"] == [2]
    assert cues_data["cues"][0]["ocr_confidence"] is None
    assert cues_data["cues"][0]["audio_evidence"] == "unvoiced"
    assert "asr_unvoiced" in cues_data["cues"][0]["qa_flags"]


def test_lrc_cache_hit_reexports_when_enhanced_flag_toggles(tmp_path: Path):
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord

    artifacts_dir = tmp_path / "art_enh_cache"
    artifacts_dir.mkdir()
    manifest = {
        "video_id": "vid_enh_cache",
        "probe": {"duration": 20.0, "width": 1280, "height": 720},
    }
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "Hello world", "mean_centroid": [0.5, 0.85]},
                "segments": [
                    {"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "Hello world", "confidence": 0.95}
                ],
            }
        ],
    }
    asr_payload = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(
                text="Hello world",
                start_ms=1000,
                end_ms=3000,
                language="en",
                words=[
                    ASRWord("Hello", 1000, 1800, 0.95),
                    ASRWord("world", 1900, 2900, 0.95),
                ],
            )
        ],
    )
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    (artifacts_dir / "asr_transcript.json").write_text(json.dumps(asr_payload.to_dict()), encoding="utf-8")

    out_lrc = tmp_path / "enh_cache.lrc"
    out_cues = tmp_path / "enh_cache.cues.json"

    res1 = build_lrc_from_artifacts(artifacts_dir, out_lrc, enhanced=False)
    assert res1["cached"] is False
    assert "<00:01.00>" not in out_lrc.read_text(encoding="utf-8")
    assert json.loads(out_cues.read_text(encoding="utf-8"))["enhanced"] is False

    # Toggle enhanced=True without force: analysis cache must hit and rewrite .lrc
    with patch("lyra_ocr.lyric.build.select_cues") as mock_select:
        res2 = build_lrc_from_artifacts(artifacts_dir, out_lrc, enhanced=True)
    assert res2["cached"] is True
    assert mock_select.call_count == 0
    assert "<00:01.00>Hello <00:01.90>world" in out_lrc.read_text(encoding="utf-8")
    assert json.loads(out_cues.read_text(encoding="utf-8"))["enhanced"] is True

    # Toggle back to enhanced=False without force: cache hits and strips tags
    with patch("lyra_ocr.lyric.build.select_cues") as mock_select:
        res3 = build_lrc_from_artifacts(artifacts_dir, out_lrc, enhanced=False)
    assert res3["cached"] is True
    assert mock_select.call_count == 0
    assert "<00:01.00>" not in out_lrc.read_text(encoding="utf-8")
    assert "[00:01.00]Hello world" in out_lrc.read_text(encoding="utf-8")
    assert json.loads(out_cues.read_text(encoding="utf-8"))["enhanced"] is False


def test_lrc_cache_invalidates_on_asr_transcript_digest_change(tmp_path: Path):
    artifacts_dir = tmp_path / "art_asr_digest"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(json.dumps({"video_id": "v_dig", "probe": {"duration": 20.0}}), encoding="utf-8")
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "Hello world", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "Hello world", "confidence": 0.95}],
            }
        ],
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    asr_file = artifacts_dir / "asr_transcript.json"
    asr_file.write_text(json.dumps({"language": "en", "model_size": "small", "segments": []}), encoding="utf-8")

    out_lrc = tmp_path / "digest.lrc"
    assert build_lrc_from_artifacts(artifacts_dir, out_lrc)["cached"] is False
    assert build_lrc_from_artifacts(artifacts_dir, out_lrc)["cached"] is True

    asr_file.write_text(
        json.dumps({
            "language": "en",
            "model_size": "small",
            "segments": [{"text": "Hello world", "start_ms": 1000, "end_ms": 3000, "language": "en", "words": []}],
        }),
        encoding="utf-8",
    )
    assert build_lrc_from_artifacts(artifacts_dir, out_lrc)["cached"] is False


def test_asr_text_replacement_disabled_by_default(tmp_path: Path):
    from lyra_ocr.lyric.models import ReferenceConfig

    artifacts_dir = tmp_path / "art_no_asr_replace"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(json.dumps({"video_id": "v_asr_rep", "probe": {"duration": 20.0}}), encoding="utf-8")
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "hello world", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "hello world", "confidence": 0.95}],
            }
        ],
    }
    asr_payload = {
        "language": "en",
        "model_size": "small",
        "segments": [
            {
                "text": "helo world",
                "start_ms": 1000,
                "end_ms": 3000,
                "language": "en",
                "words": [
                    {"word": "helo", "start_ms": 1000, "end_ms": 1900, "probability": 0.9},
                    {"word": "world", "start_ms": 2000, "end_ms": 3000, "probability": 0.9},
                ],
            }
        ],
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    (artifacts_dir / "asr_transcript.json").write_text(json.dumps(asr_payload), encoding="utf-8")

    out_lrc = tmp_path / "no_asr_replace.lrc"
    with patch("lyra_ocr.lyric.build.asr_to_reference_bundle") as mock_asr_ref:
        build_lrc_from_artifacts(artifacts_dir, out_lrc, force=True)
    assert mock_asr_ref.call_count == 0
    cues_default = json.loads((tmp_path / "no_asr_replace.cues.json").read_text(encoding="utf-8"))
    assert cues_default["cues"][0]["text"] == "hello world"
    assert cues_default["cues"][0]["text_source"] == "ocr"

    # Opt-in replacement works strictly on matching vocal_lang
    build_lrc_from_artifacts(
        artifacts_dir,
        out_lrc,
        force=True,
        reference_config=ReferenceConfig(enable_asr_text_replacement=True, vocal_lang="en"),
    )
    cues_optin = json.loads((tmp_path / "no_asr_replace.cues.json").read_text(encoding="utf-8"))
    assert cues_optin["cues"][0]["text"] == "helo world"
    assert cues_optin["cues"][0]["text_source"] == "reference"

    # Non-matching vocal_lang blocks asr_to_reference_bundle even when opted in
    with patch("lyra_ocr.lyric.build.asr_to_reference_bundle") as mock_asr_ref_ja:
        build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            force=True,
            reference_config=ReferenceConfig(enable_asr_text_replacement=True, vocal_lang="ja"),
        )
    assert mock_asr_ref_ja.call_count == 0


def test_ocr_only_baseline_skips_audio_asr_and_reference(tmp_path: Path):
    from lyra_ocr.lyric.models import ReferenceConfig

    artifacts_dir = tmp_path / "art_ocr_only"
    artifacts_dir.mkdir()
    v_file = tmp_path / "ocr_only.mp4"
    v_file.touch()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "v_ocr", "video_path": str(v_file), "probe": {"duration": 20.0}}),
        encoding="utf-8",
    )
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "Pure OCR lyric", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "Pure OCR lyric", "confidence": 0.95}],
            }
        ],
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    (artifacts_dir / "asr_transcript.json").write_text(
        json.dumps({"language": "en", "model_size": "small", "segments": [{"text": "Ignored ASR", "start_ms": 1000, "end_ms": 3000, "language": "en", "words": []}]}),
        encoding="utf-8",
    )

    out_lrc = tmp_path / "ocr_only.lrc"
    with (
        patch("lyra_ocr.lyric.build.extract_audio_for_vad_and_asr") as mock_extract,
        patch("lyra_ocr.lyric.build.transcribe_audio_words") as mock_asr,
        patch("lyra_ocr.lyric.build.load_asr_transcript") as mock_load_asr,
        patch("lyra_ocr.lyric.build.align_cues_with_audio") as mock_align,
        patch("lyra_ocr.lyric.build.fetch_reference_candidates") as mock_ref,
    ):
        res = build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            video_path=str(v_file),
            use_online_reference=False,
            force=True,
            reference_config=ReferenceConfig(enable_asr=False, enable_audio_align=False),
        )

    assert res["n_cues"] == 1
    assert mock_extract.call_count == 0
    assert mock_asr.call_count == 0
    assert mock_load_asr.call_count == 0
    assert mock_align.call_count == 0
    assert mock_ref.call_count == 0


def test_build_lrc_passes_ocr_lines_to_ref_candidates_and_captions(tmp_path: Path):
    from lyra_ocr.lyric.reference import ReferenceBundle, ReferenceLine

    artifacts_dir = tmp_path / "art_ocr_lines"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({
            "video_id": "abc123def45",
            "source_url": "https://www.youtube.com/watch?v=abc123def45",
            "metadata": {"title": "Song Title", "artist": "Artist"},
            "probe": {"duration": 60.0},
        }),
        encoding="utf-8",
    )
    tracks = {
        "total_tracks": 2,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "first line here", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "first line here", "confidence": 0.95}],
            },
            {
                "track_id": 2,
                "start_ms": 7000,
                "end_ms": 9000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "third line here", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 7000, "end_ms": 9000, "text": "third line here", "confidence": 0.95}],
            },
        ],
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "ocr_lines.lrc"
    cap_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="first line here"),
            ReferenceLine(text="second missing line"),
            ReferenceLine(text="third line here"),
        ],
        source="lrclib_plain",
        provider="lrclib",
        language="en",
    )
    with (
        patch("lyra_ocr.lyric.build.fetch_reference_candidates", return_value=[]) as mock_cands,
        patch("lyra_ocr.lyric.captions.fetch_youtube_caption_bundle", return_value=cap_bundle) as mock_caps,
    ):
        res = build_lrc_from_artifacts(
            artifacts_dir, out_lrc, use_online_reference=True, force=True
        )

    assert mock_cands.call_count == 1
    assert mock_cands.call_args.kwargs.get("ocr_lines") == ["first line here", "third line here"]
    assert mock_caps.call_count == 1
    assert mock_caps.call_args.kwargs.get("ocr_lines") == ["first line here", "third line here"]
    assert res["n_cues"] == 3
    assert res["n_reference_gap_fills"] == 1
    cues_data = json.loads((tmp_path / "ocr_lines.cues.json").read_text(encoding="utf-8"))
    filled = [c for c in cues_data["cues"] if c["text"] == "second missing line"]
    assert len(filled) == 1
    assert filled[0]["text_source"] == "reference"
    assert filled[0]["review_required"] is True


def test_build_lrc_reconciles_asr_unvoiced_when_asr_word_aligned(tmp_path: Path):
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord

    artifacts_dir = tmp_path / "art_reconcile"
    artifacts_dir.mkdir()
    v_file = tmp_path / "rec.mp4"
    v_file.touch()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "v_rec", "video_path": str(v_file), "probe": {"duration": 120.0}}),
        encoding="utf-8",
    )
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 30000,
                "end_ms": 33000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.90,
                "features": {"dominant_text": "hello singing world", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 30000, "end_ms": 33000, "text": "hello singing world", "confidence": 0.90}],
            }
        ],
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    dense_asr = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(f"line {i}", 60000 + i * 4000, 62000 + i * 4000, words=[ASRWord(f"line{i}", 60000 + i * 4000, 62000 + i * 4000)])
            for i in range(6)
        ],
    )
    silent_profile = np.zeros(2400, dtype=np.float32)
    audio_arr = np.ones(16000 * 10, dtype=np.float32) * 0.01

    def fake_word_align(cues_in, tr):
        for c in cues_in:
            if "asr_unvoiced" in c.qa_flags:
                c.qa_flags = list(c.qa_flags) + ["asr_word_aligned"]
                c.words = [{"word": "hello", "start_ms": 30000, "end_ms": 31000}]
        return len(cues_in)

    out_lrc = tmp_path / "reconcile.lrc"
    with (
        patch(
            "lyra_ocr.lyric.build.extract_audio_for_vad_and_asr",
            return_value={
                "vad_audio": audio_arr,
                "asr_audio": audio_arr,
                "vad_source": "midside_hpss",
                "asr_source": "raw_mix",
                "is_isolated_vocals": False,
            },
        ),
        patch("lyra_ocr.lyric.build.compute_vocal_activity_profile", return_value=silent_profile),
        patch("lyra_ocr.lyric.build.transcribe_audio_words", return_value=dense_asr),
        patch("lyra_ocr.lyric.build.align_cues_words_with_asr", side_effect=fake_word_align),
        patch("lyra_ocr.lyric.build.align_cues_with_audio", side_effect=lambda c, *a, **kw: c),
    ):
        build_lrc_from_artifacts(artifacts_dir, out_lrc, video_path=str(v_file), force=True)

    cues_data = json.loads((tmp_path / "reconcile.cues.json").read_text(encoding="utf-8"))
    cue = cues_data["cues"][0]
    assert cue["audio_evidence"] == "voiced"
    assert "asr_word_aligned" in cue["qa_flags"]
    assert "asr_unvoiced" not in cue["qa_flags"]
    assert "asr_unvoiced" not in cue["review_reasons"]


def test_build_lrc_writes_exported_cues_single_source_of_truth(tmp_path: Path):
    artifacts_dir = tmp_path / "art_ssot"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(json.dumps({"video_id": "v_ssot", "probe": {"duration": 20.0}}), encoding="utf-8")
    tracks = {
        "total_tracks": 2,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "Kept line", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "Kept line", "confidence": 0.95}],
            },
            {
                "track_id": 2,
                "start_ms": 4000,
                "end_ms": 6000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "Dropped by export", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 4000, "end_ms": 6000, "text": "Dropped by export", "confidence": 0.95}],
            },
        ],
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "ssot.lrc"
    from lyra_ocr.lyric.export import write_lrc_layers as real_write_layers

    def fake_export(path, cues_in, meta, **kwargs):
        filtered = [c for c in cues_in if c.text == "Kept line"]
        return real_write_layers(path, filtered, meta, **kwargs)

    with patch("lyra_ocr.lyric.build.write_lrc_layers", side_effect=fake_export) as mock_exp:
        res = build_lrc_from_artifacts(artifacts_dir, out_lrc, force=True)

    assert mock_exp.call_args.kwargs.get("consolidate") is False
    assert res["n_cues"] == 1
    cues_data = json.loads((tmp_path / "ssot.cues.json").read_text(encoding="utf-8"))
    assert cues_data["n_cues"] == 1
    assert [c["text"] for c in cues_data["cues"]] == ["Kept line"]


def test_unresolved_vocal_lang_blocks_asr_word_alignment_and_lang_ops(tmp_path: Path):
    artifacts_dir = tmp_path / "art_ambig_lang"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "v_ambig", "probe": {"duration": 30.0}}),
        encoding="utf-8",
    )
    tracks = {
        "total_tracks": 2,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "hello world", "lang": "en", "mean_centroid": [0.5, 0.80]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "hello world", "confidence": 0.95}],
            },
            {
                "track_id": 2,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "xin chào bạn", "lang": "vi", "mean_centroid": [0.5, 0.90]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "xin chào bạn", "confidence": 0.95}],
            },
        ],
    }
    asr_payload = {
        "language": "en",
        "model_size": "small",
        "segments": [
            {
                "text": "hello world",
                "start_ms": 1000,
                "end_ms": 3000,
                "language": "en",
                "words": [
                    {"word": "hello", "start_ms": 1000, "end_ms": 1900, "probability": 0.95},
                    {"word": "world", "start_ms": 2000, "end_ms": 3000, "probability": 0.95},
                ],
            }
        ],
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    (artifacts_dir / "asr_transcript.json").write_text(json.dumps(asr_payload), encoding="utf-8")

    observed_consolidate_asr: list[object] = []
    observed_dedupe_asr: list[object] = []
    from lyra_ocr.lyric import grouping as real_grouping

    def spy_consolidate(cues_in, **kwargs):
        observed_consolidate_asr.append(kwargs.get("asr_transcript"))
        return real_grouping.consolidate_language_layers(cues_in, **kwargs)

    def spy_dedupe(cues_in, **kwargs):
        observed_dedupe_asr.append(kwargs.get("asr_transcript"))
        return real_grouping.dedupe_and_group(cues_in, **kwargs)

    out_lrc = tmp_path / "ambig.lrc"
    with (
        patch("lyra_ocr.lyric.build.resolve_vocal_language", return_value=None),
        patch("lyra_ocr.lyric.build.consolidate_language_layers", side_effect=spy_consolidate),
        patch("lyra_ocr.lyric.build.dedupe_and_group", side_effect=spy_dedupe),
        patch("lyra_ocr.lyric.build.align_cues_words_with_asr") as mock_word_align,
    ):
        build_lrc_from_artifacts(artifacts_dir, out_lrc, enhanced=True, force=True)

    assert mock_word_align.call_count == 0
    assert observed_consolidate_asr == [None]
    assert all(val is None for val in observed_dedupe_asr)
    cues_data = json.loads((tmp_path / "ambig.cues.json").read_text(encoding="utf-8"))
    for cue in cues_data["cues"]:
        assert cue["words"] == []
        assert "asr_word_aligned" not in cue["qa_flags"]


def test_lrc_cache_hit_reexports_when_reference_config_enhanced_lrc_toggles(tmp_path: Path):
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord
    from lyra_ocr.lyric.models import ReferenceConfig

    artifacts_dir = tmp_path / "art_rc_enh_cache"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "v_rc_enh", "probe": {"duration": 20.0}}),
        encoding="utf-8",
    )
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "Hello world", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "Hello world", "confidence": 0.95}],
            }
        ],
    }
    asr_payload = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(
                text="Hello world",
                start_ms=1000,
                end_ms=3000,
                language="en",
                words=[
                    ASRWord("Hello", 1000, 1800, 0.95),
                    ASRWord("world", 1900, 2900, 0.95),
                ],
            )
        ],
    )
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    (artifacts_dir / "asr_transcript.json").write_text(json.dumps(asr_payload.to_dict()), encoding="utf-8")

    out_lrc = tmp_path / "rc_enh.lrc"
    out_cues = tmp_path / "rc_enh.cues.json"

    res1 = build_lrc_from_artifacts(
        artifacts_dir,
        out_lrc,
        reference_config=ReferenceConfig(enhanced_lrc=False),
    )
    assert res1["cached"] is False
    assert "<00:01.00>" not in out_lrc.read_text(encoding="utf-8")

    with patch("lyra_ocr.lyric.build.select_cues") as mock_select:
        res2 = build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            reference_config=ReferenceConfig(enhanced_lrc=True),
        )
    assert res2["cached"] is True
    assert mock_select.call_count == 0
    assert "<00:01.00>Hello <00:01.90>world" in out_lrc.read_text(encoding="utf-8")
    assert json.loads(out_cues.read_text(encoding="utf-8"))["enhanced"] is True


def test_partial_manual_reference_bypasses_coverage_gate_and_online_warns(tmp_path: Path):
    from lyra_ocr.lyric.reference import ReferenceBundle, ReferenceLine

    artifacts_dir = tmp_path / "art_cov_gate"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "v_cov", "metadata": {"title": "Song", "artist": "Art"}, "probe": {"duration": 60.0}}),
        encoding="utf-8",
    )
    tracks = {
        "total_tracks": 5,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "hello darlng tonight", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "hello darlng tonight", "confidence": 0.95}],
            },
            {
                "track_id": 2,
                "start_ms": 5000,
                "end_ms": 7000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "I will stay right here", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 5000, "end_ms": 7000, "text": "I will stay right here", "confidence": 0.95}],
            },
            {
                "track_id": 3,
                "start_ms": 9000,
                "end_ms": 11000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "waiting for the sunrise", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 9000, "end_ms": 11000, "text": "waiting for the sunrise", "confidence": 0.95}],
            },
            {
                "track_id": 4,
                "start_ms": 13000,
                "end_ms": 15000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "dancing in the moonlight", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 13000, "end_ms": 15000, "text": "dancing in the moonlight", "confidence": 0.95}],
            },
            # Non-lyric track matching the wrong online candidate — must NOT be rescued
            {
                "track_id": 5,
                "start_ms": 20000,
                "end_ms": 23000,
                "label": "non_lyric",
                "decision": "review",
                "confidence": 0.90,
                "features": {"dominant_text": "wrong song chorus line", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 20000, "end_ms": 23000, "text": "wrong song chorus line", "confidence": 0.90}],
            },
        ],
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    # 1. Partial manual reference (1/4 = 0.25 < 0.35) is still applied
    out_manual = tmp_path / "manual_partial.lrc"
    res_manual = build_lrc_from_artifacts(
        artifacts_dir,
        out_manual,
        reference_text="[00:01.00]hello darling tonight\n",
        force=True,
    )
    assert res_manual["reference_source"] == "manual"
    assert res_manual["n_reference_matches"] == 1
    assert "hello darling tonight" in out_manual.read_text(encoding="utf-8")

    # 2. Wrong online reference rolls back, warns, and does NOT rescue track 5 in select_cues
    wrong_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="wrong song chorus line", start_ms=20000, end_ms=23000),
            ReferenceLine(text="completely unrelated lyrics", start_ms=25000, end_ms=28000),
        ],
        source="lrclib_synced",
        provider="lrclib",
        language="en",
    )
    out_online = tmp_path / "online_low_cov.lrc"
    with patch("lyra_ocr.lyric.build.fetch_reference_candidates", return_value=[wrong_bundle]):
        res_online = build_lrc_from_artifacts(
            artifacts_dir,
            out_online,
            use_online_reference=True,
            no_caption_fallback=True,
            force=True,
        )
    assert res_online["reference_source"] == ""
    assert res_online["n_reference_matches"] == 0
    assert "reference_low_ocr_coverage" in res_online["reference_warnings"]
    online_cues = json.loads((tmp_path / "online_low_cov.cues.json").read_text(encoding="utf-8"))["cues"]
    assert all(5 not in c["source_track_ids"] for c in online_cues)


def test_non_first_winning_reference_candidate_sets_reference_source(tmp_path: Path):
    from lyra_ocr.lyric.reference import ReferenceBundle, ReferenceLine

    artifacts_dir = tmp_path / "art_winner_src"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "v_win", "metadata": {"title": "Song", "artist": "Art"}, "probe": {"duration": 60.0}}),
        encoding="utf-8",
    )
    tracks = {
        "total_tracks": 2,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "first lyirc line", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "first lyirc line", "confidence": 0.95}],
            },
            {
                "track_id": 2,
                "start_ms": 5000,
                "end_ms": 7000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "second lyirc line", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 5000, "end_ms": 7000, "text": "second lyirc line", "confidence": 0.95}],
            },
        ],
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    cand_first = ReferenceBundle(
        lines=[ReferenceLine(text="first lyric line"), ReferenceLine(text="totally different text")],
        source="lrclib_plain",
        provider="lrclib",
        language="en",
    )
    cand_second = ReferenceBundle(
        lines=[
            ReferenceLine(text="first lyric line", start_ms=1000, end_ms=3000),
            ReferenceLine(text="second lyric line", start_ms=5000, end_ms=7000),
        ],
        source="lrclib_synced",
        provider="lrclib",
        language="en",
    )
    out_lrc = tmp_path / "winner_src.lrc"
    with patch("lyra_ocr.lyric.build.fetch_reference_candidates", return_value=[cand_first, cand_second]):
        res = build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            use_online_reference=True,
            no_caption_fallback=True,
            force=True,
        )
    assert res["n_reference_matches"] == 2
    assert res["reference_source"] == "lrclib_synced"


def test_build_lrc_reconciles_asr_unvoiced_and_clears_review_required(tmp_path: Path):
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, ASRWord

    artifacts_dir = tmp_path / "art_clear_rev"
    artifacts_dir.mkdir()
    v_file = tmp_path / "clear_rev.mp4"
    v_file.touch()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "v_clr", "video_path": str(v_file), "probe": {"duration": 120.0}}),
        encoding="utf-8",
    )
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 30000,
                "end_ms": 33000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.58,
                "features": {"dominant_text": "hello singing world", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 30000, "end_ms": 33000, "text": "hello singing world", "confidence": 0.58}],
            }
        ],
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    dense_asr = ASRTranscript(
        language="en",
        segments=[
            ASRSegment(f"line {i}", 60000 + i * 4000, 62000 + i * 4000, words=[ASRWord(f"line{i}", 60000 + i * 4000, 62000 + i * 4000)])
            for i in range(6)
        ],
    )
    silent_profile = np.zeros(2400, dtype=np.float32)
    audio_arr = np.ones(16000 * 10, dtype=np.float32) * 0.01

    def fake_word_align(cues_in, tr):
        for c in cues_in:
            if "asr_unvoiced" in c.qa_flags:
                c.qa_flags = list(c.qa_flags) + ["asr_word_aligned"]
                c.words = [{"word": "hello", "start_ms": 30000, "end_ms": 31000}]
        return len(cues_in)

    out_lrc = tmp_path / "clear_rev.lrc"
    cfg = CorrectionConfig(method="dictionary", min_ocr_confidence=0.50)
    with (
        patch(
            "lyra_ocr.lyric.build.extract_audio_for_vad_and_asr",
            return_value={
                "vad_audio": audio_arr,
                "asr_audio": audio_arr,
                "vad_source": "midside_hpss",
                "asr_source": "raw_mix",
                "is_isolated_vocals": False,
            },
        ),
        patch("lyra_ocr.lyric.build.compute_vocal_activity_profile", return_value=silent_profile),
        patch("lyra_ocr.lyric.build.transcribe_audio_words", return_value=dense_asr),
        patch("lyra_ocr.lyric.build.align_cues_words_with_asr", side_effect=fake_word_align),
        patch("lyra_ocr.lyric.build.align_cues_with_audio", side_effect=lambda c, *a, **kw: c),
    ):
        build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            video_path=str(v_file),
            include_review=True,
            correction_config=cfg,
            force=True,
        )

    cue = json.loads((tmp_path / "clear_rev.cues.json").read_text(encoding="utf-8"))["cues"][0]
    assert cue["audio_evidence"] == "voiced"
    assert "asr_word_aligned" in cue["qa_flags"]
    assert "asr_unvoiced" not in cue["qa_flags"]
    assert "asr_unvoiced" not in cue["review_reasons"]
    assert cue["review_required"] is False


def test_low_coverage_lrclib_triggers_youtube_caption_fallback(tmp_path: Path):
    from lyra_ocr.lyric.reference import ReferenceBundle, ReferenceLine

    artifacts_dir = tmp_path / "art_low_cov_cap"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps(
            {
                "video_id": "dQw4w9WgXcQ",
                "source_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "metadata": {"title": "Song", "artist": "Art"},
                "probe": {"duration": 60.0},
            }
        ),
        encoding="utf-8",
    )
    tracks = {
        "total_tracks": 4,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "hello darlng tonight", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 1000, "end_ms": 3000, "text": "hello darlng tonight", "confidence": 0.95}],
            },
            {
                "track_id": 2,
                "start_ms": 5000,
                "end_ms": 7000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "I will stay right here", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 5000, "end_ms": 7000, "text": "I will stay right here", "confidence": 0.95}],
            },
            {
                "track_id": 3,
                "start_ms": 9000,
                "end_ms": 11000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "waiting for the sunrise", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 9000, "end_ms": 11000, "text": "waiting for the sunrise", "confidence": 0.95}],
            },
            {
                "track_id": 4,
                "start_ms": 13000,
                "end_ms": 15000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "features": {"dominant_text": "dancing in the moonlight", "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 13000, "end_ms": 15000, "text": "dancing in the moonlight", "confidence": 0.95}],
            },
        ],
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    # LRCLIB returns only a low-coverage candidate (1/4 = 0.25 < 0.35)
    low_cov_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="hello darling tonight", start_ms=1000, end_ms=3000),
            ReferenceLine(text="completely unrelated verse", start_ms=5000, end_ms=7000),
            ReferenceLine(text="another wrong song line", start_ms=9000, end_ms=11000),
            ReferenceLine(text="final mismatched chorus", start_ms=13000, end_ms=15000),
        ],
        source="lrclib_synced",
        provider="lrclib",
        language="en",
    )
    caption_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text="hello darling tonight", start_ms=1000, end_ms=3000),
            ReferenceLine(text="I will stay right here", start_ms=5000, end_ms=7000),
            ReferenceLine(text="waiting for the sunrise", start_ms=9000, end_ms=11000),
            ReferenceLine(text="dancing in the moonlight", start_ms=13000, end_ms=15000),
        ],
        source="youtube_captions",
        provider="youtube",
        language="en",
    )

    out_lrc = tmp_path / "caption_fallback.lrc"
    with (
        patch("lyra_ocr.lyric.build.fetch_reference_candidates", return_value=[low_cov_bundle]),
        patch("lyra_ocr.lyric.captions.fetch_youtube_caption_bundle", return_value=caption_bundle) as mock_caption,
    ):
        res = build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            use_online_reference=True,
            no_caption_fallback=False,
            force=True,
        )

    mock_caption.assert_called_once()
    assert res["reference_source"] == "youtube_captions"
    assert res["n_reference_matches"] >= 1
    assert "reference_low_ocr_coverage" in res["reference_warnings"]
    assert "hello darling tonight" in out_lrc.read_text(encoding="utf-8")


def test_build_lrc_sorts_and_flicker_dedupes_before_monotonic_dp_reference_alignment(tmp_path: Path):
    from lyra_ocr.lyric.reference import ReferenceBundle, ReferenceLine, align_reference as real_align_ref

    artifacts_dir = tmp_path / "art_sort_dedupe"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "sort_dedupe", "probe": {"duration": 30.0, "width": 1280, "height": 720}}),
        encoding="utf-8",
    )
    # Intentionally out of order + overlapping flicker duplicate on the same band
    tracks = {
        "tracks": [
            {
                "track_id": 2,
                "start_ms": 8000,
                "end_ms": 11000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "bbox": [300, 600, 980, 640],
                "features": {"dominant_text": "Second line of the song", "layer_id": 1, "lang": "en", "mean_centroid": [0.5, 0.86]},
                "segments": [{"segment_id": 0, "start_ms": 8000, "end_ms": 11000, "text": "Second line of the song", "confidence": 0.95}],
            },
            {
                "track_id": 1,
                "start_ms": 2000,
                "end_ms": 5000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "bbox": [300, 600, 980, 640],
                "features": {"dominant_text": "First line of the song", "layer_id": 1, "lang": "en", "mean_centroid": [0.5, 0.86]},
                "segments": [{"segment_id": 0, "start_ms": 2000, "end_ms": 5000, "text": "First line of the song", "confidence": 0.95}],
            },
            {
                "track_id": 3,
                "start_ms": 2150,
                "end_ms": 4900,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.82,
                "bbox": [300, 600, 980, 640],
                "features": {"dominant_text": "First line of the song", "layer_id": 1, "lang": "en", "mean_centroid": [0.5, 0.86]},
                "segments": [{"segment_id": 0, "start_ms": 2150, "end_ms": 4900, "text": "First line of the song", "confidence": 0.82}],
            },
        ]
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    ref_text = "[00:02.00]First line of the song\n[00:08.00]Second line of the song\n"
    observed_inputs: list[list[tuple[int, str]]] = []

    def spy_align(cues_in, ref_in, **kwargs):
        observed_inputs.append([(c.start_ms, c.text) for c in cues_in])
        return real_align_ref(cues_in, ref_in, **kwargs)

    out_lrc = tmp_path / "sort_dedupe.lrc"
    with patch("lyra_ocr.lyric.build.align_reference", side_effect=spy_align):
        build_lrc_from_artifacts(artifacts_dir, out_lrc, reference_text=ref_text, force=True)

    assert len(observed_inputs) == 1
    assert observed_inputs[0] == [
        (2000, "First line of the song"),
        (8000, "Second line of the song"),
    ]


def test_build_lrc_romaji_and_bilingual_coverage_gating(tmp_path: Path):
    from lyra_ocr.lyric.models import ReferenceConfig
    from lyra_ocr.lyric.reference import ReferenceBundle, ReferenceLine

    # Case A: ja-Latn-only OCR with repair_romaji=True must not drop ja candidate before romanization
    art_rom = tmp_path / "art_romaji_cov"
    art_rom.mkdir()
    (art_rom / "manifest.json").write_text(
        json.dumps({"video_id": "rom_cov", "probe": {"duration": 60.0, "width": 1280, "height": 720}}),
        encoding="utf-8",
    )
    rom_lines = [
        "yozora no hoshi wo miagete",
        "kaze ga hoho wo nadete yuku",
        "tooi kioku ga yomigaeru",
        "yume no tsuzuki wo oikake",
        "ashita e mukau tabiji",
        "kimi no koe ga hibiiteru",
    ]
    ja_lines = [
        "夜空の星を見上げて",
        "風が頬を撫でてゆく",
        "遠い記憶が蘇る",
        "夢の続きを追いかけ",
        "明日へ向かう旅路",
        "君の声が響いてる",
    ]
    rom_tracks = [
        {
            "track_id": i + 1,
            "start_ms": (i + 1) * 4000,
            "end_ms": (i + 1) * 4000 + 3000,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.95,
            "bbox": [300, 560, 980, 600],
            "features": {"dominant_text": line, "layer_id": 1, "lang": "ja-Latn", "mean_centroid": [0.5, 0.80]},
            "segments": [{"segment_id": 0, "start_ms": (i + 1) * 4000, "end_ms": (i + 1) * 4000 + 3000, "text": line, "confidence": 0.95}],
        }
        for i, line in enumerate(rom_lines)
    ]
    (art_rom / "tracks.json").write_text(json.dumps({"tracks": rom_tracks}), encoding="utf-8")

    ja_bundle = ReferenceBundle(
        lines=[
            ReferenceLine(text=line, start_ms=(i + 1) * 4000, end_ms=(i + 1) * 4000 + 3000)
            for i, line in enumerate(ja_lines)
        ],
        source="lrclib_synced",
        provider="lrclib",
        language="ja",
    )
    out_rom = tmp_path / "rom_cov.lrc"
    with patch("lyra_ocr.lyric.build.fetch_reference_candidates", return_value=[ja_bundle]) as mock_fetch:
        res_rom = build_lrc_from_artifacts(
            art_rom,
            out_rom,
            use_online_reference=True,
            no_caption_fallback=True,
            reference_config=ReferenceConfig(repair_romaji=True, min_whole_song_ocr_coverage=0.50),
            force=True,
        )
    # Must NOT pass raw ja-Latn lines that would fail the 0.15 cross-script overlap gate
    assert mock_fetch.call_args.kwargs.get("ocr_lines") is None
    assert "reference_low_ocr_coverage" not in res_rom["reference_warnings"]
    assert res_rom["reference_source"] in ("lrclib_synced", "lrclib_romanized")

    # Case B: Bilingual ja + en OCR with vocal_lang=None evaluates coverage per bucket
    art_bi = tmp_path / "art_bi_cov"
    art_bi.mkdir()
    (art_bi / "manifest.json").write_text(
        json.dumps({"video_id": "bi_cov", "probe": {"duration": 60.0, "width": 1280, "height": 720}}),
        encoding="utf-8",
    )
    en_lines = [
        "Looking up at stars tonight",
        "Breeze is brushing past my face",
        "Distant memories return",
        "Chasing dreams beyond the sky",
        "Walking down tomorrow road",
        "Your voice echoes in my heart",
    ]
    ja_ocr_lines = list(ja_lines)
    ja_ocr_lines[0] = "夜空の星を見上けて"  # 1-char typo so reference alignment records a match
    bi_tracks = []
    for i in range(6):
        s, e = (i + 1) * 4000, (i + 1) * 4000 + 3000
        bi_tracks.append({
            "track_id": 10 + i,
            "start_ms": s,
            "end_ms": e,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.95,
            "bbox": [300, 500, 980, 540],
            "features": {"dominant_text": ja_ocr_lines[i], "layer_id": 1, "lang": "ja", "mean_centroid": [0.5, 0.72]},
            "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": ja_ocr_lines[i], "confidence": 0.95}],
        })
        bi_tracks.append({
            "track_id": 20 + i,
            "start_ms": s,
            "end_ms": e,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.95,
            "bbox": [300, 600, 980, 640],
            "features": {"dominant_text": en_lines[i], "layer_id": 2, "lang": "en", "mean_centroid": [0.5, 0.86]},
            "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": en_lines[i], "confidence": 0.95}],
        })
    (art_bi / "tracks.json").write_text(json.dumps({"tracks": bi_tracks}), encoding="utf-8")

    out_bi = tmp_path / "bi_cov.lrc"
    with (
        patch("lyra_ocr.lyric.build.resolve_vocal_language", return_value=None),
        patch("lyra_ocr.lyric.build.fetch_reference_candidates", return_value=[ja_bundle]),
    ):
        res_bi = build_lrc_from_artifacts(
            art_bi,
            out_bi,
            use_online_reference=True,
            no_caption_fallback=True,
            reference_config=ReferenceConfig(min_whole_song_ocr_coverage=0.75),
            force=True,
        )
    # ja bucket alone matches 1.0 >= 0.75 even though mixed ja+en would be 0.5 < 0.75
    assert "reference_low_ocr_coverage" not in res_bi["reference_warnings"]
    assert res_bi["reference_source"] == "lrclib_synced"


def test_is_hard_rejected_track_uses_word_bounded_keywords_and_allows_chat():
    from lyra_ocr.lyric.build import _is_hard_rejected_track

    # Mid-song lyric-layer ambiguous keyword ("out now") must NOT be hard-rejected
    mid_song_lyric = {
        "track_id": 1,
        "start_ms": 60000,
        "end_ms": 63000,
        "decision": "review",
        "features": {
            "layer_kind": "lyric",
            "start_time_ratio": 0.50,
            "end_time_ratio": 0.525,
        },
    }
    assert _is_hard_rejected_track(mid_song_lyric, "get out now into the night", set()) is False

    # Same ambiguous keyword inside intro/outro boundary window IS hard-rejected
    boundary_track = {
        "track_id": 2,
        "start_ms": 1000,
        "end_ms": 4000,
        "decision": "review",
        "features": {
            "layer_kind": "lyric",
            "start_time_ratio": 0.01,
            "end_time_ratio": 0.03,
        },
    }
    assert _is_hard_rejected_track(boundary_track, "album out now", set()) is True

    # Substring false positive must NOT match word-bounded keyword
    assert _is_hard_rejected_track(mid_song_lyric, "subscribes to the rhythm", set()) is False
    # Exact keyword still hard-rejected even mid-song in lyric layer
    assert _is_hard_rejected_track(mid_song_lyric, "please subscribe here", set()) is True

    # CHAT_CONTENT_RE matches route to review, NOT hard-reject
    assert _is_hard_rejected_track(mid_song_lyric, "wait for me!!", set()) is False
    assert _is_hard_rejected_track(mid_song_lyric, "cross the stream tonight", set()) is False
    assert _is_hard_rejected_track(mid_song_lyric, "hello :)", set()) is False


def test_audit_and_recover_missing_lyrics_branch1_respects_include_review():
    from lyra_ocr.lyric.build import audit_and_recover_missing_lyrics
    from lyra_ocr.lyric.models import LyricCue

    cues: list[LyricCue] = []
    for i in range(10):
        s = (i + 1) * 5000
        e = s + 2500
        cues.append(LyricCue(start_ms=s, end_ms=e, text=f"日本語の歌詞{i}", layer_id=1, lang="ja", y_center=0.72, source_track_ids=[i + 1]))
        if i not in (2, 4):  # gaps at 15000..17500 and 25000..27500; leaves 8 en cues (>= major_layer_min_cues)
            cues.append(LyricCue(start_ms=s, end_ms=e, text=f"English line {i}", layer_id=2, lang="en", y_center=0.88, source_track_ids=[100 + i]))

    tracks = [
        {
            "track_id": 701,
            "start_ms": 15000,
            "end_ms": 17500,
            "label": "lyric",
            "decision": "review",
            "confidence": 0.90,
            "features": {"dominant_text": "Review only line here", "layer_id": 2, "mean_centroid": [0.5, 0.88]},
            "segments": [{"segment_id": 0, "start_ms": 15000, "end_ms": 17500, "text": "Review only line here", "confidence": 0.90}],
        },
        {
            "track_id": 702,
            "start_ms": 25000,
            "end_ms": 27500,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.92,
            "features": {"dominant_text": "Accepted parallel line", "layer_id": 2, "mean_centroid": [0.5, 0.88]},
            "segments": [{"segment_id": 0, "start_ms": 25000, "end_ms": 27500, "text": "Accepted parallel line", "confidence": 0.92}],
        },
    ]
    skipped_no_rev = [
        {"track_id": 701, "segment_id": 0, "reason": "review", "label": "lyric", "decision": "review", "text": "Review only line here"},
        {"track_id": 702, "segment_id": 0, "reason": "sparse", "label": "lyric", "decision": "accept", "text": "Accepted parallel line"},
    ]

    out_no_rev, warn_no_rev = audit_and_recover_missing_lyrics(cues, tracks, skipped_no_rev, include_review=False)
    rescued_tids_no_rev = {tid for c in out_no_rev for tid in c.source_track_ids}
    assert 701 not in rescued_tids_no_rev
    assert 702 in rescued_tids_no_rev
    assert "missing_parallel_cue: lang=en at 15.0s..17.5s" in warn_no_rev

    skipped_with_rev = [dict(s) for s in skipped_no_rev]
    out_with_rev, _ = audit_and_recover_missing_lyrics(cues, tracks, skipped_with_rev, include_review=True)
    rescued_tids_with_rev = {tid for c in out_with_rev for tid in c.source_track_ids}
    assert 701 in rescued_tids_with_rev
    assert 702 in rescued_tids_with_rev


def test_build_lrc_respects_vocal_lang_in_primary_lrc_and_reexport(tmp_path: Path):
    from lyra_ocr.lyric.models import ReferenceConfig

    artifacts_dir = tmp_path / "art_pref_lang"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "pref_lang", "probe": {"duration": 80.0, "width": 1280, "height": 720}}),
        encoding="utf-8",
    )
    ja_lines = [
        "夜空の星を見上げて", "風が頬を撫でてゆく", "遠い記憶が蘇る", "夢の続きを追いかけ",
        "明日へ向かう旅路",
    ]
    en_lines = [
        "Looking up at stars tonight", "Breeze is brushing past my face", "Distant memories return",
        "Chasing dreams beyond the sky", "Walking down tomorrow road", "Your voice echoes in my heart",
        "Morning light breaks through dark", "Wiping tears and moving on", "Extra English line nine",
        "Extra English line ten",
    ]
    tracks = []
    for i, line in enumerate(ja_lines):
        s, e = (i + 1) * 5000, (i + 1) * 5000 + 3000
        tracks.append({
            "track_id": 100 + i,
            "start_ms": s,
            "end_ms": e,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.96,
            "bbox": [300, 500, 980, 540],
            "features": {"dominant_text": line, "layer_id": 1, "lang": "ja", "mean_centroid": [0.5, 0.72]},
            "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": line, "confidence": 0.96}],
        })
    for i, line in enumerate(en_lines):
        s, e = (i + 1) * 5000, (i + 1) * 5000 + 3000
        tracks.append({
            "track_id": 200 + i,
            "start_ms": s,
            "end_ms": e,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.96,
            "bbox": [300, 600, 980, 640],
            "features": {"dominant_text": line, "layer_id": 2, "lang": "en", "mean_centroid": [0.5, 0.86]},
            "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": line, "confidence": 0.96}],
        })
    (artifacts_dir / "tracks.json").write_text(json.dumps({"tracks": tracks}), encoding="utf-8")

    out_lrc = tmp_path / "pref.lrc"
    ref_cfg = ReferenceConfig(vocal_lang="en", enable_asr=False, enable_audio_align=False)
    res1 = build_lrc_from_artifacts(artifacts_dir, out_lrc, reference_config=ref_cfg, enhanced=False, force=True)
    assert res1["primary_lang"] == "en"
    assert "Looking up at stars tonight" in out_lrc.read_text(encoding="utf-8")

    # Toggling enhanced triggers _reexport_cached_lrc; primary_lang must stay "en"
    res2 = build_lrc_from_artifacts(artifacts_dir, out_lrc, reference_config=ref_cfg, enhanced=True, force=False)
    assert res2["cached"] is True
    assert res2["primary_lang"] == "en"
    assert "Looking up at stars tonight" in out_lrc.read_text(encoding="utf-8")


def test_build_lrc_reuses_cached_asr_lang_without_whisper_tiny_lid(tmp_path: Path):
    import hashlib
    from lyra_ocr.audio.asr import ASRSegment, ASRTranscript, save_asr_transcript
    from lyra_ocr.config import DEFAULT_ASR_ALIGNMENT_THRESHOLDS
    from lyra_ocr.lyric.models import ReferenceConfig

    artifacts_dir = tmp_path / "art_cached_lid"
    artifacts_dir.mkdir()
    v_file = tmp_path / "cached_lid.mp4"
    v_file.touch()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "cached_lid", "video_path": str(v_file), "probe": {"duration": 20.0, "width": 1280, "height": 720}}),
        encoding="utf-8",
    )
    tracks = {
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 2000,
                "end_ms": 5000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.96,
                "bbox": [300, 500, 980, 540],
                "features": {"dominant_text": "夜空の星を見上げて", "layer_id": 1, "lang": "ja", "mean_centroid": [0.5, 0.72]},
                "segments": [{"segment_id": 0, "start_ms": 2000, "end_ms": 5000, "text": "夜空の星を見上げて", "confidence": 0.96}],
            },
            {
                "track_id": 2,
                "start_ms": 2000,
                "end_ms": 5000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.96,
                "bbox": [300, 600, 980, 640],
                "features": {"dominant_text": "Looking at the stars", "layer_id": 2, "lang": "en", "mean_centroid": [0.5, 0.86]},
                "segments": [{"segment_id": 0, "start_ms": 2000, "end_ms": 5000, "text": "Looking at the stars", "confidence": 0.96}],
            },
        ]
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    asr_audio = np.ones(16000 * 2, dtype=np.float32) * 0.25
    digest = hashlib.sha256(b"pcm-f32\x00")
    digest.update(np.ascontiguousarray(asr_audio, dtype=np.float32).reshape(-1))
    cfg = DEFAULT_ASR_ALIGNMENT_THRESHOLDS
    cached_tr = ASRTranscript(
        segments=[ASRSegment(text="夜空の星を見上げて", start_ms=2000, end_ms=5000, language="ja")],
        language="ja",
        model_size="small",
        audio_hash=digest.hexdigest(),
        audio_source="demucs",
        requested_language="ja",
        transcription_settings={
            "whisper_no_speech_prob_max": cfg.whisper_no_speech_prob_max,
            "whisper_fallback_min_segments": cfg.whisper_fallback_min_segments,
            "whisper_fallback_min_words": cfg.whisper_fallback_min_words,
            "whisper_fallback_min_duration_sec": cfg.whisper_fallback_min_duration_sec,
        },
    )
    save_asr_transcript(cached_tr, artifacts_dir / "asr_transcript.json")

    out_lrc = tmp_path / "cached_lid.lrc"
    audio_res = {"vad_audio": None, "asr_audio": asr_audio, "vad_source": None, "asr_source": "demucs"}
    with (
        patch("lyra_ocr.lyric.build.extract_audio_for_vad_and_asr", return_value=audio_res),
        patch("lyra_ocr.audio.asr._detect_peak_vocal_language", side_effect=AssertionError("must not invoke tiny LID")) as mock_lid,
        patch("lyra_ocr.lyric.build.transcribe_audio_words", return_value=cached_tr),
    ):
        res = build_lrc_from_artifacts(
            artifacts_dir,
            out_lrc,
            video_path=v_file,
            reference_config=ReferenceConfig(vocal_lang="auto", enable_asr=True, enable_audio_align=False),
            force=True,
        )
    mock_lid.assert_not_called()
    assert res["primary_lang"] == "ja"


def test_build_lrc_primary_layer_cues_deduped_before_guided_wrap_merge(tmp_path: Path):
    artifacts_dir = tmp_path / "art_primary_dedupe_wrap"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "pdw", "probe": {"duration": 30.0, "width": 1280, "height": 720}}),
        encoding="utf-8",
    )
    tracks = {
        "tracks": [
            # Primary ja line + overlapping flicker duplicate on the same band
            {
                "track_id": 1,
                "start_ms": 2000,
                "end_ms": 5000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.96,
                "bbox": [300, 500, 980, 540],
                "features": {"dominant_text": "夜空の星を見上げて", "layer_id": 1, "lang": "ja", "mean_centroid": [0.5, 0.72]},
                "segments": [{"segment_id": 0, "start_ms": 2000, "end_ms": 5000, "text": "夜空の星を見上げて", "confidence": 0.96}],
            },
            {
                "track_id": 2,
                "start_ms": 2150,
                "end_ms": 4900,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.80,
                "bbox": [300, 500, 980, 540],
                "features": {"dominant_text": "夜空の星を見上げて", "layer_id": 1, "lang": "ja", "mean_centroid": [0.5, 0.72]},
                "segments": [{"segment_id": 0, "start_ms": 2150, "end_ms": 4900, "text": "夜空の星を見上げて", "confidence": 0.80}],
            },
            # Wrapped 2-line English translation corresponding to the single primary cue
            {
                "track_id": 3,
                "start_ms": 2000,
                "end_ms": 5000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "bbox": [300, 595, 980, 625],
                "features": {"dominant_text": "Looking up at", "layer_id": 2, "lang": "en", "mean_centroid": [0.5, 0.84]},
                "segments": [{"segment_id": 0, "start_ms": 2000, "end_ms": 5000, "text": "Looking up at", "confidence": 0.95}],
            },
            {
                "track_id": 4,
                "start_ms": 2000,
                "end_ms": 5000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
                "bbox": [300, 635, 980, 665],
                "features": {"dominant_text": "the stars tonight", "layer_id": 2, "lang": "en", "mean_centroid": [0.5, 0.90]},
                "segments": [{"segment_id": 0, "start_ms": 2000, "end_ms": 5000, "text": "the stars tonight", "confidence": 0.95}],
            },
        ]
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    # Provide bilingual manual ref so both ja and en enter step-5 dedupe_and_group;
    # flicker dup in primary must NOT cause _resolve_primary_guided_pair to split the wrapped en pair.
    ref_text = "[00:02.00]夜空の星を見上げて\n[00:02.00]Looking up at the stars tonight\n"
    out_lrc = tmp_path / "pdw.lrc"
    build_lrc_from_artifacts(artifacts_dir, out_lrc, reference_text=ref_text, force=True)

    cues_data = json.loads((tmp_path / "pdw.cues.json").read_text(encoding="utf-8"))
    en_cues = [c for c in cues_data["cues"] if c.get("lang") == "en"]
    assert len(en_cues) == 1
    assert en_cues[0]["text"] == "Looking up at the stars tonight"
    assert "primary_layer_timed" not in en_cues[0].get("qa_flags", [])


def test_pick_fetch_ocr_lines_ignores_stray_ja_latn_on_dominant_es_song():
    from lyra_ocr.lyric.build import _pick_fetch_ocr_lines

    es_lines = [f"Linea en espanol numero {i}" for i in range(30)]
    buckets = {"es": es_lines, "ja-Latn": ["kaze no uta"]}

    assert _pick_fetch_ocr_lines(buckets, None, repair_romaji=True) == es_lines
    assert _pick_fetch_ocr_lines(buckets, "es", repair_romaji=True) == es_lines


def test_build_cache_version_and_stage_helpers_exist():
    from lyra_ocr.lyric import build as build_mod

    assert build_mod.BUILD_CACHE_VERSION >= 15
    assert callable(build_mod._load_reference_candidates)
    assert callable(build_mod._align_layers_with_references)
    assert callable(build_mod._refine_and_sync_cues)


def test_build_lrc_skips_redundant_dedupe_and_boundary_filter_when_unchanged(tmp_path: Path):
    from lyra_ocr.lyric import build as build_mod
    from lyra_ocr.lyric import grouping as real_grouping

    artifacts_dir = tmp_path / "art_no_redundant_passes"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "nrp", "probe": {"duration": 60.0, "width": 1280, "height": 720}}),
        encoding="utf-8",
    )
    ja_lines = [
        "夜空の星を見上げて",
        "風が頬を撫でてゆく",
        "遠い記憶が蘇る",
        "夢の続きを追いかけ",
        "明日へ向かう旅路",
        "君の声が響いてる",
    ]
    en_lines = [
        "Looking up at stars tonight",
        "Breeze is brushing past my face",
        "Distant memories return",
        "Chasing dreams beyond the sky",
        "Walking down tomorrow road",
        "Your voice echoes in my heart",
    ]
    tracks = []
    for i in range(6):
        s, e = (i + 1) * 6000, (i + 1) * 6000 + 3000
        tracks.append({
            "track_id": 10 + i,
            "start_ms": s,
            "end_ms": e,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.96,
            "bbox": [300, 500, 980, 540],
            "features": {"dominant_text": ja_lines[i], "layer_id": 1, "lang": "ja", "mean_centroid": [0.5, 0.72]},
            "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": ja_lines[i], "confidence": 0.96}],
        })
        tracks.append({
            "track_id": 20 + i,
            "start_ms": s,
            "end_ms": e,
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.96,
            "bbox": [300, 600, 980, 640],
            "features": {"dominant_text": en_lines[i], "layer_id": 2, "lang": "en", "mean_centroid": [0.5, 0.86]},
            "segments": [{"segment_id": 0, "start_ms": s, "end_ms": e, "text": en_lines[i], "confidence": 0.96}],
        })
    (artifacts_dir / "tracks.json").write_text(json.dumps({"tracks": tracks}), encoding="utf-8")

    real_boundary = build_mod.filter_boundary_unvoiced_and_distractor_cues
    dedupe_calls = 0
    boundary_calls = 0

    def spy_dedupe(cues_in, **kwargs):
        nonlocal dedupe_calls
        dedupe_calls += 1
        return real_grouping.dedupe_and_group(cues_in, **kwargs)

    def spy_boundary(cues_in, skipped, **kwargs):
        nonlocal boundary_calls
        boundary_calls += 1
        return real_boundary(cues_in, skipped, **kwargs)

    with (
        patch("lyra_ocr.lyric.build.dedupe_and_group", side_effect=spy_dedupe),
        patch("lyra_ocr.lyric.build.filter_boundary_unvoiced_and_distractor_cues", side_effect=spy_boundary),
    ):
        res = build_lrc_from_artifacts(artifacts_dir, tmp_path / "nrp.lrc", force=True)

    counts = {layer["lang"]: layer["n_cues"] for layer in res["layers"]}
    assert counts == {"ja": 6, "en": 6}
    assert res["n_cues"] == 12
    assert dedupe_calls == 1
    assert boundary_calls == 1


def test_build_lrc_skips_inner_ref_dedupe_when_no_matches_or_fills(tmp_path: Path):
    from lyra_ocr.lyric import grouping as real_grouping

    artifacts_dir = tmp_path / "art_no_ref_change"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "nrc", "probe": {"duration": 30.0, "width": 1280, "height": 720}}),
        encoding="utf-8",
    )
    tracks = {
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 5000,
                "end_ms": 8000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.96,
                "bbox": [300, 600, 980, 640],
                "features": {"dominant_text": "Silver raindrops on glass", "layer_id": 1, "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 5000, "end_ms": 8000, "text": "Silver raindrops on glass", "confidence": 0.96}],
            },
            {
                "track_id": 2,
                "start_ms": 12000,
                "end_ms": 15000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.96,
                "bbox": [300, 600, 980, 640],
                "features": {"dominant_text": "Lanterns drift across harbor", "layer_id": 1, "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 12000, "end_ms": 15000, "text": "Lanterns drift across harbor", "confidence": 0.96}],
            },
        ]
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    unrelated_ref = "[00:05.00]Completely unrelated banana symphony\n[00:12.00]Quantum potato marching parade\n"
    dedupe_calls = 0

    def spy_dedupe(cues_in, **kwargs):
        nonlocal dedupe_calls
        dedupe_calls += 1
        return real_grouping.dedupe_and_group(cues_in, **kwargs)

    with patch("lyra_ocr.lyric.build.dedupe_and_group", side_effect=spy_dedupe):
        res = build_lrc_from_artifacts(
            artifacts_dir,
            tmp_path / "nrc.lrc",
            reference_text=unrelated_ref,
            force=True,
        )

    assert res["n_reference_matches"] == 0
    assert res["n_reference_gap_fills"] == 0
    assert res["n_cues"] == 2
    assert dedupe_calls == 1


def test_build_lrc_runs_inner_ref_dedupe_when_reconcile_mutates_in_place(tmp_path: Path):
    from lyra_ocr.lyric import grouping as real_grouping

    artifacts_dir = tmp_path / "art_reconcile_inplace"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "rip", "probe": {"duration": 30.0, "width": 1280, "height": 720}}),
        encoding="utf-8",
    )
    tracks = {
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 5000,
                "end_ms": 8000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.96,
                "bbox": [300, 600, 980, 640],
                "features": {"dominant_text": "Silver raindrops on glass", "layer_id": 1, "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 5000, "end_ms": 8000, "text": "Silver raindrops on glass", "confidence": 0.96}],
            },
            {
                "track_id": 2,
                "start_ms": 12000,
                "end_ms": 15000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.96,
                "bbox": [300, 600, 980, 640],
                "features": {"dominant_text": "Lanterns drift across harbor", "layer_id": 1, "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 12000, "end_ms": 15000, "text": "Lanterns drift across harbor", "confidence": 0.96}],
            },
        ]
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    # Mutate timestamp in place while replaced_count == 0 and n_filled == 0
    def mutating_reconcile(cues_in, bundle, **kwargs):
        cues_in[0].start_ms += 100
        return cues_in, []

    unrelated_ref = "[00:05.00]Completely unrelated banana symphony\n[00:12.00]Quantum potato marching parade\n"
    dedupe_calls = 0

    def spy_dedupe(cues_in, **kwargs):
        nonlocal dedupe_calls
        dedupe_calls += 1
        return real_grouping.dedupe_and_group(cues_in, **kwargs)

    with (
        patch("lyra_ocr.lyric.build.reconcile_reference_overlaps", side_effect=mutating_reconcile),
        patch("lyra_ocr.lyric.build.dedupe_and_group", side_effect=spy_dedupe),
    ):
        res = build_lrc_from_artifacts(
            artifacts_dir,
            tmp_path / "rip.lrc",
            reference_text=unrelated_ref,
            force=True,
        )

    assert res["n_reference_matches"] == 0
    assert res["n_reference_gap_fills"] == 0
    assert res["n_cues"] == 2
    assert dedupe_calls == 2


def test_build_lrc_reruns_boundary_filter_on_text_time_mutation_or_shared_cue(tmp_path: Path):
    from lyra_ocr.lyric import build as build_mod
    from lyra_ocr.lyric.models import LyricCue

    artifacts_dir = tmp_path / "art_step6_boundary_rerun"
    artifacts_dir.mkdir()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"video_id": "s6br", "probe": {"duration": 60.0, "width": 1280, "height": 720}}),
        encoding="utf-8",
    )
    tracks = {
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 10000,
                "end_ms": 13000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.96,
                "bbox": [300, 600, 980, 640],
                "features": {"dominant_text": "Silver raindrops on glass", "layer_id": 1, "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 10000, "end_ms": 13000, "text": "Silver raindrops on glass", "confidence": 0.96}],
            },
            {
                "track_id": 2,
                "start_ms": 20000,
                "end_ms": 23000,
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.96,
                "bbox": [300, 600, 980, 640],
                "features": {"dominant_text": "Lanterns drift across harbor", "layer_id": 1, "lang": "en", "mean_centroid": [0.5, 0.85]},
                "segments": [{"segment_id": 0, "start_ms": 20000, "end_ms": 23000, "text": "Lanterns drift across harbor", "confidence": 0.96}],
            },
        ]
    }
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    real_boundary = build_mod.filter_boundary_unvoiced_and_distractor_cues

    # Case A: Step 5/6 mutates a cue's text/timestamp while keeping len(cues) unchanged
    def mutating_share(cues_in, **kwargs):
        cues_in[0].text = "Silver raindrops on the window"
        cues_in[0].start_ms += 250
        return cues_in

    boundary_calls_a = 0

    def spy_boundary_a(cues_in, skipped, **kwargs):
        nonlocal boundary_calls_a
        boundary_calls_a += 1
        return real_boundary(cues_in, skipped, **kwargs)

    with (
        patch("lyra_ocr.lyric.build.share_solitary_cross_layer_cues", side_effect=mutating_share),
        patch("lyra_ocr.lyric.build.filter_boundary_unvoiced_and_distractor_cues", side_effect=spy_boundary_a),
    ):
        build_lrc_from_artifacts(artifacts_dir, tmp_path / "s6br_a.lrc", force=True)
    assert boundary_calls_a == 2

    # Case B: share_solitary_cross_layer_cues adds a cue
    def adding_share(cues_in, **kwargs):
        return list(cues_in) + [
            LyricCue(
                start_ms=30000,
                end_ms=33000,
                text="Shared echo across layer",
                layer_id=2,
                lang="en",
                y_center=0.72,
            )
        ]

    boundary_calls_b = 0

    def spy_boundary_b(cues_in, skipped, **kwargs):
        nonlocal boundary_calls_b
        boundary_calls_b += 1
        return real_boundary(cues_in, skipped, **kwargs)

    with (
        patch("lyra_ocr.lyric.build.share_solitary_cross_layer_cues", side_effect=adding_share),
        patch("lyra_ocr.lyric.build.filter_boundary_unvoiced_and_distractor_cues", side_effect=spy_boundary_b),
    ):
        build_lrc_from_artifacts(artifacts_dir, tmp_path / "s6br_b.lrc", force=True)
    assert boundary_calls_b == 2
