import json
import math
import multiprocessing
import shutil
import struct
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pytest

from lyra_ocr.audio import asr, extract
from lyra_ocr.audio.extract import extract_audio_16k, separate_vocals_demucs

requires_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _create_test_wav(path: Path, duration_sec: float = 1.0, freq: float = 440.0, sr: int = 16000) -> Path:
    n_samples = int(duration_sec * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        for i in range(n_samples):
            val = int(32767.0 * 0.5 * math.sin(2.0 * math.pi * freq * i / sr))
            wf.writeframesraw(struct.pack("<h", val))
    return path


@requires_ffmpeg
def test_extract_audio_16k_valid_audio(tmp_path: Path):
    audio_file = tmp_path / "test_16k.wav"
    _create_test_wav(audio_file, duration_sec=1.0, freq=440.0, sr=16000)

    audio = extract_audio_16k(audio_file)
    assert audio is not None
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert abs(len(audio) - 16000) < 100
    assert -1.0 <= np.min(audio) <= 0.0
    assert 0.0 <= np.max(audio) <= 1.0


@requires_ffmpeg
def test_extract_audio_16k_caching(tmp_path: Path):
    audio_file = tmp_path / "test_cache.wav"
    _create_test_wav(audio_file, duration_sec=0.5, freq=440.0, sr=16000)
    cache_dir = tmp_path / "audio_cache"

    # First call: creates cache
    audio1 = extract_audio_16k(audio_file, cache_dir=cache_dir)
    assert audio1 is not None
    cached_file = cache_dir / "audio_16k.npy"
    assert cached_file.exists()

    # Second call: reads from cache
    audio2 = extract_audio_16k(audio_file, cache_dir=cache_dir)
    assert audio2 is not None
    assert np.array_equal(audio1, audio2)


def test_extract_audio_16k_nonexistent_returns_none(tmp_path: Path):
    nonexistent = tmp_path / "does_not_exist.mp4"
    assert extract_audio_16k(nonexistent) is None


def test_separate_vocals_demucs_graceful_missing(tmp_path: Path, monkeypatch):
    import importlib.util
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    dummy_vid = tmp_path / "dummy.mp4"
    dummy_vid.write_bytes(b"dummy")
    res = separate_vocals_demucs(dummy_vid, cache_dir=tmp_path / "cache")
    assert res is None


def test_isolate_vocals_midside_hpss_suppresses_stereo_panned_instruments_and_percussion(
    tmp_path: Path, monkeypatch
):
    import importlib.util
    from lyra_ocr.audio.extract import extract_isolated_vocals_16k, isolate_vocals_midside_hpss

    sr = 16000
    t_half = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(42)

    # [0..1s]: hard-panned stereo accompaniment (L=+sin, R=-sin) + percussive noise bursts
    panned_tone = 0.5 * np.sin(2.0 * np.pi * 500.0 * t_half)
    perc_bursts = np.zeros_like(t_half)
    for idx in range(800, sr, 2000):
        perc_bursts[idx : idx + 120] = 0.4 * rng.standard_normal(120).astype(np.float32)
    left_0 = panned_tone + perc_bursts
    right_0 = -panned_tone - perc_bursts

    # [1..2s]: center-panned harmonic singing tone (L = R = 440Hz + 880Hz)
    vocal_tone = (
        0.4 * np.sin(2.0 * np.pi * 440.0 * t_half)
        + 0.25 * np.sin(2.0 * np.pi * 880.0 * t_half)
    ).astype(np.float32)

    stereo = np.vstack(
        [
            np.column_stack([left_0, right_0]),
            np.column_stack([vocal_tone, vocal_tone]),
        ]
    ).astype(np.float32)

    isolated = isolate_vocals_midside_hpss(stereo, sample_rate=sr)
    assert isolated.dtype == np.float32
    assert isolated.shape == (2 * sr,)

    in_rms_0_1 = float(np.sqrt(np.mean(stereo[:sr] ** 2)))
    iso_rms_0_1 = float(np.sqrt(np.mean(isolated[:sr] ** 2)))
    assert iso_rms_0_1 < 0.20 * in_rms_0_1

    in_rms_1_2 = float(np.sqrt(np.mean(vocal_tone ** 2)))
    iso_rms_1_2 = float(np.sqrt(np.mean(isolated[sr:] ** 2)))
    assert iso_rms_1_2 > 0.60 * in_rms_1_2

    if shutil.which("ffmpeg") is not None:
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        stereo_wav = tmp_path / "stereo.wav"
        pcm = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2")
        with wave.open(str(stereo_wav), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        cache_dir = tmp_path / "vocal_cache"
        vocals1 = extract_isolated_vocals_16k(stereo_wav, cache_dir=cache_dir)
        assert vocals1 is not None
        assert (cache_dir / "vocals_16k.npy").is_file()
        vocals2 = extract_isolated_vocals_16k(stereo_wav, cache_dir=cache_dir)
        assert vocals2 is not None
        assert np.array_equal(vocals1, vocals2)


@pytest.mark.parametrize(
    ("operation", "timeout"),
    [("mono", 120), ("stereo", 120), ("demucs", 600)],
)
def test_audio_subprocess_timeout_returns_none(monkeypatch, tmp_path, operation, timeout):
    video = tmp_path / "song.mp4"
    video.touch()
    calls = []

    def time_out(cmd, **kwargs):
        calls.append(kwargs.get("timeout"))
        if operation == "demucs":
            # Simulate a timeout while Demucs is still writing the vocal stem.
            out_dir = Path(cmd[cmd.index("-o") + 1])
            partial_stem = out_dir / "htdemucs" / video.stem / "vocals.wav"
            partial_stem.parent.mkdir(parents=True, exist_ok=True)
            partial_stem.write_bytes(b"partial")
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(extract.subprocess, "run", time_out)
    monkeypatch.setattr(extract.importlib.util, "find_spec", lambda name: object() if operation == "demucs" else None)
    cache_dir = tmp_path / "cache"
    if operation == "mono":
        assert extract_audio_16k(video, cache_dir) is None
    elif operation == "stereo":
        assert extract.extract_isolated_vocals_16k(video, cache_dir) is None
    else:
        assert separate_vocals_demucs(video, cache_dir) is None
        assert not list(cache_dir.rglob("vocals.wav"))
    assert calls == [timeout]


def test_separate_vocals_demucs_publishes_and_reuses_completed_stem(monkeypatch, tmp_path):
    video = tmp_path / "song.mp4"
    video.touch()
    calls = []

    def separate(cmd, **kwargs):
        out_dir = Path(cmd[cmd.index("-o") + 1])
        stem = out_dir / "htdemucs" / video.stem / "vocals.wav"
        stem.parent.mkdir(parents=True)
        stem.write_bytes(b"completed")
        calls.append(out_dir)

    monkeypatch.setattr(extract.subprocess, "run", separate)
    monkeypatch.setattr(extract.importlib.util, "find_spec", lambda name: object())
    cache_dir = tmp_path / "cache"

    expected = cache_dir / "demucs" / "htdemucs" / video.stem / "vocals.wav"
    assert separate_vocals_demucs(video, cache_dir) == expected
    assert expected.read_bytes() == b"completed"
    assert separate_vocals_demucs(video, cache_dir) == expected
    assert len(calls) == 1
    assert not calls[0].exists()


@pytest.mark.parametrize("fallback_mode", ["raw_mix", "midside_hpss"])
def test_extract_audio_for_vad_and_asr_keeps_fallback_roles(monkeypatch, tmp_path, fallback_mode):
    video = tmp_path / "song.mp4"
    video.touch()
    # The legacy cache lacks source provenance and could contain either stem.
    np.save(tmp_path / "vocals_16k.npy", np.array([0.9], dtype=np.float32))
    raw_mix = np.array([0.2], dtype=np.float32)
    hpss = np.array([0.1], dtype=np.float32)

    monkeypatch.setattr(extract, "separate_vocals_demucs", lambda *args: None)
    monkeypatch.setattr(extract, "extract_audio_16k", lambda *args, **kwargs: raw_mix)
    monkeypatch.setattr(extract, "extract_midside_vocals_16k", lambda *args: hpss, raising=False)

    result = extract.extract_audio_for_vad_and_asr(video, tmp_path, asr_fallback_mode=fallback_mode)

    assert result["vad_audio"] is hpss
    assert result["vad_source"] == "midside_hpss"
    assert result["asr_audio"] is (raw_mix if fallback_mode == "raw_mix" else hpss)
    assert result["asr_source"] == fallback_mode
    assert result["is_isolated_vocals"] is (fallback_mode == "midside_hpss")


def test_extract_audio_for_vad_and_asr_prefers_demucs_for_both_roles(monkeypatch, tmp_path):
    video = tmp_path / "song.mp4"
    video.touch()
    stem = tmp_path / "vocals.wav"
    stem.touch()
    vocals = np.array([0.1], dtype=np.float32)

    def mock_decode(path, cache_dir=None):
        assert path == stem
        assert cache_dir is None
        return vocals

    monkeypatch.setattr(extract, "separate_vocals_demucs", lambda *args: stem)
    monkeypatch.setattr(extract, "extract_audio_16k", mock_decode)
    result = extract.extract_audio_for_vad_and_asr(video, tmp_path)
    assert result == {
        "vad_audio": vocals,
        "asr_audio": vocals,
        "vad_source": "demucs",
        "asr_source": "demucs",
        "is_isolated_vocals": True,
    }


def test_extract_audio_for_vad_and_asr_falls_back_after_silent_hpss(monkeypatch, tmp_path):
    video = tmp_path / "song.mp4"
    video.touch()
    raw_mix = np.array([0.2], dtype=np.float32)
    monkeypatch.setattr(extract, "separate_vocals_demucs", lambda *args: None)
    monkeypatch.setattr(extract, "extract_audio_16k", lambda *args, **kwargs: raw_mix)
    monkeypatch.setattr(extract, "extract_midside_vocals_16k", lambda *args: np.zeros(1), raising=False)

    result = extract.extract_audio_for_vad_and_asr(video, tmp_path, asr_fallback_mode="midside_hpss")
    assert result["vad_audio"] is result["asr_audio"] is raw_mix
    assert result["vad_source"] == result["asr_source"] == "raw_mix"
    assert result["is_isolated_vocals"] is False


def test_extract_audio_for_vad_and_asr_preserves_vad_when_raw_mix_is_unavailable(monkeypatch, tmp_path):
    video = tmp_path / "song.mp4"
    video.touch()
    hpss = np.array([0.1], dtype=np.float32)
    monkeypatch.setattr(extract, "separate_vocals_demucs", lambda *args: None)
    monkeypatch.setattr(extract, "extract_audio_16k", lambda *args, **kwargs: None)
    monkeypatch.setattr(extract, "extract_midside_vocals_16k", lambda *args: hpss)

    result = extract.extract_audio_for_vad_and_asr(video, tmp_path)
    assert result["vad_audio"] is hpss
    assert result["vad_source"] == "midside_hpss"
    assert result["asr_audio"] is result["asr_source"] is None
    assert result["is_isolated_vocals"] is False


@pytest.mark.parametrize("demucs_available", [False, True])
def test_split_audio_cache_survives_video_override_and_replacement(monkeypatch, tmp_path, demucs_available):
    first = tmp_path / "first" / "song.mp4"
    second = tmp_path / "second" / "song.mp4"
    for video, sample in ((first, b"100"), (second, b"200")):
        video.parent.mkdir()
        video.write_bytes(sample)
    cache = tmp_path / "cache"
    decodes = []
    separations = []

    def decode(path, channels):
        decodes.append(path)
        return np.full(channels * 2, int(path.read_bytes()), dtype=np.int16)

    def separate(cmd, **kwargs):
        video = Path(cmd[-1])
        separations.append(video)
        out_dir = Path(cmd[cmd.index("-o") + 1])
        stem = out_dir / "htdemucs" / video.stem / "vocals.wav"
        stem.parent.mkdir(parents=True)
        stem.write_text(str(3 * int(video.read_bytes())), encoding="ascii")

    monkeypatch.setattr(extract, "_extract_pcm_16k", decode)
    monkeypatch.setattr(extract, "isolate_vocals_midside_hpss", lambda audio, **kwargs: audio[:, 0] * 2)
    monkeypatch.setattr(extract.importlib.util, "find_spec", lambda name: object() if demucs_available else None)
    monkeypatch.setattr(extract.subprocess, "run", separate)

    def check_waveforms(video, sample):
        result = extract.extract_audio_for_vad_and_asr(video, cache)
        vad_source, asr_source = ("demucs", "demucs") if demucs_available else ("midside_hpss", "raw_mix")
        assert (result["vad_source"], result["asr_source"]) == (vad_source, asr_source)
        assert result["vad_audio"] == pytest.approx(np.full(2, (3 if demucs_available else 2) * sample / 32768))
        assert result["asr_audio"] == pytest.approx(np.full(2, (3 if demucs_available else 1) * sample / 32768))

    check_waveforms(first, 100)
    check_waveforms(second, 200)
    before_reuse = len(decodes), len(separations)
    check_waveforms(first, 100)
    if demucs_available:
        assert len(separations) == before_reuse[1]
    else:
        assert len(decodes) == before_reuse[0]

    legacy_mix = np.array([0.8], dtype=np.float32)
    legacy_vocals = np.array([0.9], dtype=np.float32)
    np.save(cache / "audio_16k.npy", legacy_mix)
    np.save(cache / "vocals_16k.npy", legacy_vocals)
    np.save(cache / "vocals_midside_hpss_16k.npy", legacy_vocals)
    replacement = first.with_name("replacement.mp4")
    replacement.write_bytes(b"300")
    replacement.replace(first)
    check_waveforms(first, 300)
    np.testing.assert_array_equal(extract.extract_audio_16k(first, cache), legacy_mix)
    np.testing.assert_array_equal(extract.extract_isolated_vocals_16k(first, cache), legacy_vocals)


@pytest.mark.parametrize(("asr_start_ms", "expected_errors"), [(31000, [0]), (1500, []), (16000, [])])
def test_benchmark_timing_disambiguates_repeated_lines(monkeypatch, asr_start_ms, expected_errors):
    from lyra_ocr.lyric.ref_models import ReferenceLine

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts import benchmark_vocal_asr

    starts = (1000, 2000) if asr_start_ms == 1500 else (1000, 31000)
    lines = [ReferenceLine("Stay with me", start_ms=start) for start in starts]
    words = [
        asr.ASRWord(word, asr_start_ms + offset, asr_start_ms + offset + 100)
        for word, offset in [("Stay", 0), ("with", 100), ("me", 200)]
    ]
    segments = [asr.ASRSegment("Stay with me", asr_start_ms, asr_start_ms + 300, words)]

    eligible, errors = benchmark_vocal_asr._line_start_errors(lines, segments)

    assert eligible == 2
    assert list(errors.values()) == expected_errors
    if asr_start_ms == 31000:
        first_words = [asr.ASRWord(word.word, word.start_ms - 30000, word.end_ms - 30000) for word in words]
        first_segment = asr.ASRSegment("Stay with me", 1000, 1300, first_words)
        _, fully_matched = benchmark_vocal_asr._line_start_errors(lines, [first_segment, *segments])
        assert len(fully_matched) == 2
        assert set(errors) == {max(fully_matched)}


def test_benchmark_timing_does_not_join_words_from_separate_segments(monkeypatch):
    from lyra_ocr.lyric.ref_models import ReferenceLine

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts import benchmark_vocal_asr

    lines = [ReferenceLine("Stay with me", start_ms=1000), ReferenceLine("Stay with me", start_ms=31000)]
    segments = [
        asr.ASRSegment("Stay", 1500, 1600, [asr.ASRWord("Stay", 1500, 1600)]),
        asr.ASRSegment("with me", 31000, 31200, [
            asr.ASRWord("with", 31000, 31100), asr.ASRWord("me", 31100, 31200),
        ]),
    ]

    assert benchmark_vocal_asr._line_start_errors(lines, segments) == (2, {})


@pytest.mark.parametrize("detected_language", ["ja", "en"])
def test_benchmark_wer_uses_reference_language_instead_of_auto_detection(monkeypatch, detected_language):
    from lyra_ocr.lyric.ref_models import ReferenceLine

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts import benchmark_vocal_asr

    transcript = asr.ASRTranscript(segments=[asr.ASRSegment("愛してね", 100, 1000)], language=detected_language)
    lines = [ReferenceLine("愛してる")]
    for language in (None, "ja"):
        metrics = benchmark_vocal_asr._score(transcript, 1500, [], lines, language)
        assert metrics["cer"] == 0.25
        assert metrics["wer"] is None


def test_benchmark_auto_does_not_label_external_reference_with_cue_language(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts import benchmark_vocal_asr

    video = tmp_path / "song.mp4"
    video.touch()
    video.with_suffix(".cues.json").write_text(json.dumps({
        "cues": [{"text": "I love you", "start_ms": 100, "end_ms": 1000, "lang": "en"}],
    }), encoding="utf-8")
    video.with_suffix(".reference.txt").write_text("愛してる", encoding="utf-8")
    transcript = asr.ASRTranscript(segments=[asr.ASRSegment("愛してね", 100, 1000)], language="ja")
    monkeypatch.setattr(extract.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(benchmark_vocal_asr, "ProcessPoolExecutor", lambda **kwargs: ThreadPoolExecutor(max_workers=1))
    monkeypatch.setattr(benchmark_vocal_asr, "_run_mode", lambda *args: ({"status": "ok"}, transcript))

    out_json = tmp_path / "report.json"
    assert benchmark_vocal_asr.main([
        "--videos", str(video), "--language", "auto", "--model", str(tmp_path), "--out-json", str(out_json),
    ]) == 0
    case = json.loads(out_json.read_text(encoding="utf-8"))["videos"][0]
    assert case["reference_kind"] == "reference_file"
    for mode in ("raw_mix", "midside_hpss"):
        assert case["modes"][mode]["cer"] == 0.25
        assert case["modes"][mode]["wer"] is None
    assert case["reference_language"] is None


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="fork inherits mock audio and ASR")
@pytest.mark.parametrize("demucs_available", [False, True])
def test_benchmark_cli_runs_real_comparison_with_mock_audio_and_asr(monkeypatch, tmp_path, capsys, demucs_available):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts import benchmark_vocal_asr

    outputs = tmp_path / "outputs"
    artifact = outputs / "song"
    artifact.mkdir(parents=True)
    model = tmp_path / "mock-model"
    model.mkdir()
    video = outputs / "song.mp4"
    video.touch()
    (artifact / "song.cues.json").write_text(json.dumps({
        "video_path": str(video),
        "cues": [
            {"text": "Hello world", "start_ms": 100, "end_ms": 600, "lang": "en"},
            {"text": "Bye now", "start_ms": 1300, "end_ms": 1700, "lang": "en"},
            {"text": "Bonjour", "start_ms": 100, "end_ms": 600, "lang": "fr"},
        ],
    }), encoding="utf-8")
    (artifact / "song.reference.lrc").write_text("[00:00.10]Hello world\n[00:01.30]Bye now\n", encoding="utf-8")

    def mock_audio(path, cache_dir=None):
        assert cache_dir is None
        return np.full(32000, 0.3 if path.name == "vocals.wav" else 0.1, dtype=np.float32)

    def mock_demucs(path, cache_dir):
        assert path == video
        assert Path(cache_dir).is_dir()
        return Path(cache_dir) / "vocals.wav"

    def mock_asr(audio, *, cache_dir=None, language, model_size):
        assert cache_dir is None
        assert language == "en"
        assert model_size == str(model)
        shift = int(round(float(audio[0]) * 100))
        segments = [asr.ASRSegment("Hello world", 100 + shift, 600 + shift, [
            asr.ASRWord("Hello", 100 + shift, 320 + shift),
            asr.ASRWord("world", 320 + shift, 600 + shift),
        ])]
        if shift >= 20:
            segments.append(asr.ASRSegment("Bye now", 1300 + shift, 1700 + shift, [
                asr.ASRWord("Bye", 1300 + shift, 1500 + shift),
                asr.ASRWord("now", 1500 + shift, 1700 + shift),
            ]))
        return asr.ASRTranscript(segments=segments, language="en")

    fork_context = multiprocessing.get_context("fork")
    monkeypatch.setattr(multiprocessing, "get_context", lambda method=None: fork_context)
    monkeypatch.setattr(extract.importlib.util, "find_spec", lambda name: object() if demucs_available else None)
    monkeypatch.setattr(extract, "extract_audio_16k", mock_audio)
    monkeypatch.setattr(extract, "extract_midside_vocals_16k", lambda path: np.full(32000, 0.2), raising=False)
    monkeypatch.setattr(extract, "separate_vocals_demucs", mock_demucs)
    monkeypatch.setattr(asr, "transcribe_audio_words", mock_asr)

    out_json = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [
        "benchmark_vocal_asr.py", "--outputs-dir", str(outputs), "--language", "en",
        "--model", str(model), "--out-json", str(out_json),
    ])
    assert benchmark_vocal_asr.main() == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    modes = report["videos"][0]["modes"]
    raw, hpss, demucs = (modes[key] for key in ("raw_mix", "midside_hpss", "demucs"))
    assert raw["status"] == hpss["status"] == "ok"
    if demucs_available:
        assert demucs["status"] == "ok"
        assert demucs["timing"]["line_start_mae_ms"] == 30
    else:
        assert "demucs: skipped (not installed)" in capsys.readouterr().out
        assert demucs == {"status": "skipped", "reason": "not installed"}
    assert raw["segment_count"] == 1 and raw["word_count"] == 2
    assert hpss["segment_count"] == 2 and hpss["word_count"] == 4
    assert raw["asr_unvoiced_rate"] == 0.5 and hpss["asr_unvoiced_rate"] == 0.0
    assert hpss["vocal_duration_coverage"] == pytest.approx(860 / 900)
    assert hpss["asr_duration_coverage"] == pytest.approx(900 / 2000)
    assert raw["cer"] > 0 and raw["wer"] > 0
    assert hpss["cer"] == hpss["wer"] == 0.0
    assert raw["timing"]["matched_lines"] == 1
    assert hpss["timing"]["matched_lines"] == 2
    assert hpss["timing"]["line_start_mae_ms"] == 20
    assert raw["timing"]["shared_matched_lines"] == hpss["timing"]["shared_matched_lines"] == 1
    assert hpss["timing"]["shared_line_start_mae_ms"] == 20
    if sys.platform in ("linux", "darwin"):
        assert raw["peak_rss_mib"] > 0 and hpss["peak_rss_mib"] > 0
    for key in ("peak_rss_mib", "wall_time_seconds", "asr_unvoiced_rate", "timing"):
        assert key in report["metric_definitions"]

    # The direct media entry point also works with no cues or reference.
    assert benchmark_vocal_asr.main(["--videos", str(video), "--model", str(model),
                                     "--language", "en", "--out-json", str(out_json)]) == 0
    direct = json.loads(out_json.read_text(encoding="utf-8"))["videos"][0]["modes"]["raw_mix"]
    assert direct["status"] == "ok"
    assert direct["cer"] is direct["wer"] is direct["timing"] is None
    assert direct["asr_unvoiced_rate"] is direct["vocal_duration_coverage"] is None
