"""Audio extraction and source separation utilities.

References:
- Syed et al. (2025), "Exploiting Music Source Separation for Automatic Lyrics
  Transcription with Whisper", IEEE ICME 2025W, https://arxiv.org/abs/2506.15514
- Rouard et al. (2023), "Hybrid Transformers for Music Source Separation (HTDemucs)",
  IEEE ICASSP 2023, https://arxiv.org/abs/2211.08553
- Fitzgerald (2010), "Harmonic/Percussive Separation Using Median Filtering", DAFx-10
- CixiSVesper/dsh-soundtry, https://github.com/CixiSVesper/dsh-soundtry
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, signal

from lyra_ocr.config import DEFAULT_VOCAL_ISOLATION_THRESHOLDS, VocalIsolationThresholds

logger = logging.getLogger(__name__)


def _load_audio_cache(path: Path | None) -> np.ndarray | None:
    if path is not None and path.is_file():
        try:
            return np.load(path)
        except Exception as exc:
            logger.warning("Failed to load cached audio %s: %s", path, exc)
    return None


def _save_audio_cache(path: Path | None, audio: np.ndarray) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp_dir:
            temporary = Path(tmp_dir) / path.name
            np.save(temporary, audio)
            temporary.replace(path)
    except OSError as exc:
        logger.warning("Failed to save audio cache %s: %s", path, exc)


def _extract_pcm_16k(src: Path, channels: int) -> np.ndarray | None:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(src),
        "-vn",
        "-ac",
        str(channels),
        "-ar",
        "16000",
        "-f",
        "s16le",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("ffmpeg audio extraction failed for %s: %s", src, exc)
        return None
    return np.frombuffer(proc.stdout, dtype="<i2") if proc.stdout else None


def extract_audio_16k(
    video_path: str | Path,
    cache_dir: str | Path | None = None,
) -> np.ndarray | None:
    """Extract mono 16kHz float32 audio samples in [-1.0, 1.0] from a video or audio file."""
    src = Path(video_path)
    if not src.is_file():
        logger.warning("Media file not found: %s", src)
        return None

    cached_npy = Path(cache_dir) / "audio_16k.npy" if cache_dir is not None else None
    audio = _load_audio_cache(cached_npy)
    if audio is not None:
        return audio

    pcm16 = _extract_pcm_16k(src, channels=1)
    if pcm16 is None:
        return None
    audio = pcm16.astype(np.float32) / 32768.0
    _save_audio_cache(cached_npy, audio)
    return audio


def separate_vocals_demucs(
    video_path: str | Path,
    cache_dir: str | Path,
    model: str = "htdemucs",
) -> Path | None:
    """Extract isolated vocal track using Demucs if installed."""
    if importlib.util.find_spec("demucs") is None:
        logger.info("demucs package not installed; skipping neural vocal separation.")
        return None

    src = Path(video_path)
    if not src.is_file():
        return None

    out_dir = Path(cache_dir) / "demucs"
    relative_stem = Path(model) / src.stem / "vocals.wav"
    vocal_target = out_dir / relative_stem
    if vocal_target.is_file():
        return vocal_target

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Publish only a completed stem. A timeout can leave a partial WAV.
        with tempfile.TemporaryDirectory(dir=out_dir) as tmp_dir:
            cmd = [
                sys.executable, "-m", "demucs", "--two-stems", "vocals",
                "-n", model, "-o", tmp_dir, str(src),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=600)
            temporary_stem = Path(tmp_dir) / relative_stem
            if temporary_stem.is_file():
                vocal_target.parent.mkdir(parents=True, exist_ok=True)
                temporary_stem.replace(vocal_target)
                return vocal_target
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Demucs vocal separation failed: %s", exc)

    return None


def isolate_vocals_midside_hpss(
    stereo_16k: np.ndarray,
    sample_rate: int = 16000,
    *,
    thresholds: VocalIsolationThresholds | None = None,
) -> np.ndarray:
    """Isolate center-panned harmonic singing vocals via Mid-Side STFT masking and HPSS."""
    if stereo_16k is None:
        return np.zeros(0, dtype=np.float32)

    arr = np.asarray(stereo_16k, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)

    if arr.ndim == 1:
        mid = arr
        side = np.zeros_like(mid)
    elif arr.ndim == 2 and arr.shape[1] == 1:
        mid = arr[:, 0]
        side = np.zeros_like(mid)
    elif arr.ndim == 2 and arr.shape[1] >= 2:
        left = arr[:, 0]
        right = arr[:, 1]
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)
    else:
        mid = arr.reshape(-1)
        side = np.zeros_like(mid)

    n_samples = len(mid)
    if n_samples == 0:
        return np.zeros(0, dtype=np.float32)

    cfg = thresholds or DEFAULT_VOCAL_ISOLATION_THRESHOLDS
    nperseg = min(cfg.stft_nperseg, n_samples)
    noverlap = min(cfg.stft_noverlap, max(0, nperseg - 1))

    freqs, _, z_mid = signal.stft(mid, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
    mag_mid = np.abs(z_mid)

    if np.any(side):
        _, _, z_side = signal.stft(side, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
        mag_side = np.abs(z_side)
        center_mask = np.clip(
            (mag_mid - cfg.side_suppression_weight * mag_side) / (mag_mid + 1e-7),
            0.0,
            1.0,
        ) ** 2
    else:
        center_mask = np.ones_like(mag_mid, dtype=np.float32)

    center_mag = mag_mid * center_mask
    harm = ndimage.median_filter(center_mag, size=(1, cfg.hpss_harmonic_kernel))
    perc = ndimage.median_filter(mag_mid, size=(cfg.hpss_percussive_kernel, 1))
    hpss_mask = (harm ** 2) / (harm ** 2 + perc ** 2 + 1e-7)

    freq_mask = (
        (freqs >= cfg.vocal_band_low_hz) & (freqs <= cfg.vocal_band_high_hz)
    ).astype(np.float32)[:, None]

    z_vocals = z_mid * center_mask * hpss_mask * freq_mask
    _, vocals = signal.istft(z_vocals, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)

    if len(vocals) >= n_samples:
        return vocals[:n_samples].astype(np.float32)
    out = np.zeros(n_samples, dtype=np.float32)
    out[: len(vocals)] = vocals.astype(np.float32)
    return out


def extract_midside_vocals_16k(video_path: str | Path) -> np.ndarray | None:
    """Decode stereo audio and apply Mid-Side HPSS without trying Demucs."""
    pcm16 = _extract_pcm_16k(Path(video_path), channels=2)
    if pcm16 is None or len(pcm16) < 2:
        return None

    n_pairs = len(pcm16) // 2
    stereo_16k = pcm16[: n_pairs * 2].reshape(-1, 2).astype(np.float32) / 32768.0
    return isolate_vocals_midside_hpss(stereo_16k, sample_rate=16000)


def _extract_demucs_vocals_16k(src: Path, cache_dir: str | Path | None) -> np.ndarray | None:
    if cache_dir is None:
        if importlib.util.find_spec("demucs") is None:
            return None
        with tempfile.TemporaryDirectory() as tmp_dir:
            return _extract_demucs_vocals_16k(src, tmp_dir)
    vocals_wav = separate_vocals_demucs(src, cache_dir)
    return extract_audio_16k(vocals_wav) if vocals_wav is not None else None


def extract_isolated_vocals_16k(
    video_path: str | Path,
    cache_dir: str | Path | None = None,
) -> np.ndarray | None:
    """Extract a 16kHz mono isolated vocal waveform via Demucs or Mid-Side HPSS fallback."""
    src = Path(video_path)
    if not src.is_file():
        logger.warning("Media file not found: %s", src)
        return None

    cached_npy = Path(cache_dir) / "vocals_16k.npy" if cache_dir is not None else None
    vocals = _load_audio_cache(cached_npy)
    if vocals is not None:
        return vocals

    vocals = _extract_demucs_vocals_16k(src, cache_dir)
    if vocals is None or vocals.size == 0:
        vocals = extract_midside_vocals_16k(src)
    if vocals is not None and vocals.size > 0:
        _save_audio_cache(cached_npy, vocals)
    return vocals


def _split_cache_dir(src: Path, cache_dir: str | Path | None) -> Path | None:
    if cache_dir is None:
        return None
    try:
        resolved = src.resolve()
        stat = resolved.stat()
    except OSError:
        return None
    identity = (str(resolved), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    key = hashlib.sha256(repr(identity).encode("utf-8", errors="surrogatepass")).hexdigest()
    return Path(cache_dir) / "split_audio_16k" / key


def extract_audio_for_vad_and_asr(
    video_path: str | Path,
    cache_dir: str | Path | None = None,
    *,
    asr_fallback_mode: str = "raw_mix",
) -> dict[str, Any]:
    """Choose separate mono 16kHz inputs for VAD and ASR.

    Sources are ``demucs``, ``midside_hpss``, ``raw_mix``, or ``None`` when no
    waveform is available for that role. ``is_isolated_vocals`` describes the
    ASR waveform. VAD callers can use ``vad_source`` to choose RMS normalization.
    Cached waveforms are scoped to the media file and the extraction source.
    """
    if asr_fallback_mode not in ("raw_mix", "midside_hpss"):
        raise ValueError("asr_fallback_mode must be 'raw_mix' or 'midside_hpss'")

    src = Path(video_path)
    vad_audio = asr_audio = None
    vad_source = asr_source = None
    if src.is_file():
        split_cache = _split_cache_dir(src, cache_dir)
        demucs = _extract_demucs_vocals_16k(src, split_cache)
        if demucs is not None and np.any(demucs):
            vad_audio = asr_audio = demucs
            vad_source = asr_source = "demucs"
        else:
            hpss_cache = split_cache / "midside_hpss" / "audio_16k.npy" if split_cache is not None else None
            hpss = _load_audio_cache(hpss_cache)
            from_cache = hpss is not None
            if not from_cache:
                hpss = extract_midside_vocals_16k(src)
            if hpss is not None and np.any(hpss):
                vad_audio, vad_source = hpss, "midside_hpss"
                if not from_cache:
                    _save_audio_cache(hpss_cache, hpss)

            if vad_audio is not None and asr_fallback_mode == "midside_hpss":
                asr_audio, asr_source = vad_audio, vad_source
            else:
                raw_cache = split_cache / "raw_mix" if split_cache is not None else None
                mix = extract_audio_16k(src, cache_dir=raw_cache)
                if mix is not None and mix.size > 0:
                    asr_audio, asr_source = mix, "raw_mix"
                    if vad_audio is None:
                        vad_audio, vad_source = mix, "raw_mix"

    return {
        "vad_audio": vad_audio,
        "asr_audio": asr_audio,
        "vad_source": vad_source,
        "asr_source": asr_source,
        "is_isolated_vocals": asr_source in ("demucs", "midside_hpss"),
    }
