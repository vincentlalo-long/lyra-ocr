from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from lyra_ocr.video.downloader import download_video


def test_download_video_format_string_unrestricted_ext(tmp_path: Path):
    captured_options = {}

    class FakeYoutubeDL:
        def __init__(self, options):
            captured_options.update(options)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

        def extract_info(self, url, download=True):
            return {
                "id": "abc123",
                "title": "Test Video",
                "duration": 180,
                "height": 720,
                "format_id": "247+140",
            }

        def prepare_filename(self, info):
            p = tmp_path / "Test_Video [abc123].mp4"
            p.write_bytes(b"dummy")
            return str(p)

    with patch("yt_dlp.YoutubeDL", FakeYoutubeDL), patch(
        "lyra_ocr.video.downloader.shutil.which",
        side_effect=lambda name: "/usr/bin/node" if name == "node" else None,
    ):
        res = download_video("https://youtube.com/watch?v=abc123", str(tmp_path), max_height=720)

    # 1. Format string must not restrict bestvideo to [ext=mp4], because merge_output_format converts
    fmt = captured_options.get("format", "")
    assert "[ext=mp4]" not in fmt
    assert "bestvideo[height<=720]+bestaudio/best[height<=720]/best" in fmt
    assert captured_options.get("merge_output_format") == "mp4"

    # 2. Result must record height and format_id, pass socket_timeout, use yt-dlp default clients,
    # and enable node JS runtime when deno is absent.
    assert res["height"] == 720
    assert res["format_id"] == "247+140"
    assert captured_options.get("socket_timeout") == 30
    assert "extractor_args" not in captured_options
    assert captured_options.get("js_runtimes") == {"node": {}}


def test_download_with_retry_does_not_retry_value_error_and_propagates_meta(tmp_path: Path):
    from lyra_ocr.web.runners import _download_with_retry

    calls = 0

    def fail_value_error(url, out_dir, progress=None, max_height=None):
        nonlocal calls
        calls += 1
        raise ValueError("YouTube URL is required")

    with patch("lyra_ocr.video.downloader.download_video", side_effect=fail_value_error):
        with pytest.raises(ValueError, match="URL is required"):
            _download_with_retry("", tmp_path, lambda *a: None, max_height=720, attempts=3)
    assert calls == 1

    meta_out = {}
    vid_file = tmp_path / "song [abc].mp4"
    vid_file.write_bytes(b"mp4")

    def ok_download(url, out_dir, progress=None, max_height=None):
        return {"video_path": str(vid_file), "title": "Song Title", "duration": 210}

    with patch("lyra_ocr.video.downloader.download_video", side_effect=ok_download):
        p = _download_with_retry(
            "https://youtu.be/abc",
            tmp_path,
            lambda *a: None,
            max_height=720,
            meta_out=meta_out,
        )
    assert p == vid_file
    assert meta_out["title"] == "Song Title"
    assert meta_out["duration"] == 210
