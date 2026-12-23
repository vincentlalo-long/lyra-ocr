import json
from pathlib import Path
import pytest

from lyra_ocr.cli import main
from lyra_ocr.lyric.models import ReferenceConfig


def test_cli_lrc_with_artifacts(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()

    manifest = {
        "video_id": "vid_cli",
        "video_path": "/tmp/vid_cli.mp4",
        "metadata": {"title": "Test Title", "channel": "Test Artist"},
        "probe": {"duration": 60.0, "width": 1280, "height": 720},
        "tracker": {"name": "bytetrack"},
    }
    tracks = {
        "total_tracks": 2,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "features": {"dominant_text": "FIRST LINE", "mean_centroid": [0.5, 0.8]},
                "label": "lyric",
                "decision": "accept",
                "confidence": 0.95,
            },
            {
                "track_id": 2,
                "start_ms": 5000,
                "end_ms": 7000,
                "features": {"dominant_text": "LOGO"},
                "label": "non_lyric",
                "decision": "reject",
                "confidence": 0.99,
            },
        ],
    }

    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "output.lrc"
    exit_code = main([
        "lrc",
        str(tmp_path / "vid_cli.mp4"),
        "--artifacts",
        str(artifacts_dir),
        "-o",
        str(out_lrc),
    ])

    assert exit_code == 0
    assert out_lrc.exists()
    out = capsys.readouterr().out
    assert "Wrote 1 cues to" in out
    assert "Skipped 1 tracks" in out


def test_cli_lrc_zero_cues(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    artifacts_dir = tmp_path / "artifacts_zero"
    artifacts_dir.mkdir()

    manifest = {"video_id": "vid_zero", "probe": {"duration": 30.0}}
    tracks = {
        "total_tracks": 1,
        "tracks": [
            {
                "track_id": 1,
                "start_ms": 1000,
                "end_ms": 3000,
                "features": {"dominant_text": "LOGO"},
                "label": "non_lyric",
                "decision": "reject",
            }
        ],
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (artifacts_dir / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

    out_lrc = tmp_path / "output_zero.lrc"
    exit_code = main([
        "lrc",
        "dummy.mp4",
        "--artifacts",
        str(artifacts_dir),
        "-o",
        str(out_lrc),
    ])

    assert exit_code == 2


def test_cli_lrc_use_reference_flags(tmp_path: Path, monkeypatch, capsys: pytest.CaptureFixture[str]):
    from unittest.mock import MagicMock

    mock_build = MagicMock(return_value={
        "out_lrc": str(tmp_path / "out.lrc"),
        "n_cues": 2,
        "n_skipped": 0,
        "review_required": 0,
        "reference_source": "lrclib_synced",
        "n_reference_matches": 1,
        "n_reference_gap_fills": 1,
        "reference_warnings": [],
    })
    monkeypatch.setattr("lyra_ocr.lyric.build.build_lrc_from_artifacts", mock_build)

    exit_code = main([
        "lrc",
        "--artifacts",
        str(tmp_path),
        "-o",
        str(tmp_path / "out.lrc"),
        "--use-reference",
        "--no-caption-fallback",
    ])
    assert exit_code == 0
    assert mock_build.call_count == 1
    call_kwargs = mock_build.call_args.kwargs
    assert call_kwargs["use_online_reference"] is True
    assert call_kwargs["no_caption_fallback"] is True
    out = capsys.readouterr().out
    assert "Reference: source=lrclib_synced, replaced=1, gap_fills=1" in out


def test_cli_lrc_enhanced_and_artist_flags(tmp_path: Path, monkeypatch):
    from unittest.mock import MagicMock

    mock_build = MagicMock(return_value={
        "out_lrc": str(tmp_path / "out.lrc"),
        "n_cues": 1,
        "n_skipped": 0,
        "review_required": 0,
    })
    monkeypatch.setattr("lyra_ocr.lyric.build.build_lrc_from_artifacts", mock_build)

    exit_code = main([
        "lrc",
        "--artifacts",
        str(tmp_path),
        "-o",
        str(tmp_path / "out.lrc"),
        "--artist",
        "Queen",
        "--enhanced",
    ])
    assert exit_code == 0
    assert mock_build.call_count == 1
    call_kwargs = mock_build.call_args.kwargs
    assert call_kwargs["artist"] == "Queen"
    assert call_kwargs["enhanced"] is True


@pytest.mark.parametrize("from_artifacts", [True, False], ids=["artifacts", "video"])
@pytest.mark.parametrize(
    ("flags", "enable_asr", "enable_audio_align", "vocal_lang", "use_reference"),
    [
        pytest.param([], True, True, "auto", False, id="defaults"),
        pytest.param(
            ["--ocr-only", "--asr", "--audio-align", "--use-reference"],
            False, False, "auto", False, id="ocr-only-overrides",
        ),
        pytest.param(
            ["--no-asr", "--no-audio-align", "--vocal-lang", "ja", "--use-reference"],
            False, False, "ja", True, id="disabled-audio-with-reference",
        ),
        pytest.param(["--no-asr"], False, True, "auto", False, id="asr-only-disabled"),
        pytest.param(["--no-audio-align"], True, False, "auto", False, id="align-only-disabled"),
    ],
)
def test_cli_lrc_forwards_reference_config(
    tmp_path, monkeypatch, from_artifacts, flags, enable_asr, enable_audio_align, vocal_lang, use_reference
):
    from unittest.mock import MagicMock

    out_lrc = tmp_path / "out.lrc"
    mock_build = MagicMock(return_value={
        "out_lrc": str(out_lrc), "n_cues": 1, "n_skipped": 0, "review_required": 0,
    })
    if from_artifacts:
        monkeypatch.setattr("lyra_ocr.lyric.build.build_lrc_from_artifacts", mock_build)
        source_args = ["--artifacts", str(tmp_path)]
    else:
        monkeypatch.setattr("lyra_ocr.lyric.build.build_lrc_from_video", mock_build)
        source_args = [str(tmp_path / "song.mp4")]

    assert main(["lrc", *source_args, "-o", str(out_lrc), *flags]) == 0
    mock_build.assert_called_once()
    kwargs = mock_build.call_args.kwargs
    config = kwargs["reference_config"]
    assert isinstance(config, ReferenceConfig)
    assert config.enable_asr is enable_asr
    assert config.enable_audio_align is enable_audio_align
    assert config.vocal_lang == vocal_lang
    assert kwargs["use_online_reference"] is use_reference
    assert {"enable_asr", "enable_audio_align", "vocal_lang"}.isdisjoint(kwargs)


def test_cli_lrc_requires_video_or_artifacts(capsys: pytest.CaptureFixture[str]):
    exit_code = main(["lrc"])
    assert exit_code == 2
    err = capsys.readouterr().err
    assert "Either a video positional argument or --artifacts must be provided." in err


def test_cli_identify_defaults_to_all_frames_and_build_lrc_from_video_respects_force_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from unittest.mock import MagicMock
    from lyra_ocr.lyric.build import build_lrc_from_video

    captured = {}

    def fake_run_smoke(args):
        captured["sample_frames"] = args.sample_frames
        return 0

    monkeypatch.setattr("lyra_ocr.cli.run_smoke", fake_run_smoke)
    assert main(["identify", str(tmp_path / "song.mp4")]) == 0
    assert captured["sample_frames"] == 0
    assert main(["smoke", str(tmp_path / "song.mp4")]) == 0
    assert captured["sample_frames"] == 5

    # build_lrc_from_video(..., force=False) must NOT override effective_force with force=True
    vid = tmp_path / "song.mp4"
    vid.write_bytes(b"fake")
    art = tmp_path / "art"
    art.mkdir()
    (art / "tracks.json").write_text("{}", encoding="utf-8")
    (art / "manifest.json").write_text("{}", encoding="utf-8")
    mock_from_art = MagicMock(return_value={"ok": True})
    monkeypatch.setattr("lyra_ocr.lyric.build.build_lrc_from_artifacts", mock_from_art)

    build_lrc_from_video(vid, tmp_path / "song.lrc", artifacts_dir=art, force=False)
    assert mock_from_art.call_args.kwargs["force"] is False

