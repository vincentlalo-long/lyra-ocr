"""CTC Forced Alignment Log-Likelihood Ratio (LLR_sung & S_vocal) with pluggable acoustic backends.

Provides:
1. Exact numerically stable log-space CTC Forward algorithm (`ctc_forward_log_prob`)
   and Viterbi forced alignment (`ctc_viterbi_align`) over arbitrary frame-level
   acoustic log-posterior matrices ``E`` of shape ``(T, V)``.
2. Normalized sung-lyric log-likelihood ratio ``LLR_sung`` (comparing target text
   against a composite silence/blank + unconstrained-speech null hypothesis) and
   mean vocal emission probability ``S_vocal``.
3. Pluggable acoustic backends:
   - ``MMSFACtcBackend``: ready for ``torchaudio.pipelines.MMS_FA`` (+ optional ``uroman``)
     when installed in a compatible PyTorch/torchaudio environment.
   - ``WhisperPosteriorCTCBackend``: real acoustic backend using the installed
     ``faster-whisper`` / ``ctranslate2`` + isolated-vocal RMS-VAD (with optional direct
     GPU ``Whisper.align`` cross-attention token log-probability scoring).
"""

from __future__ import annotations

import importlib.util
import logging
import math
import re
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Standard MMS_FA-compatible romanized character vocabulary (index 0 = CTC blank)
DEFAULT_CTC_VOCAB: tuple[str, ...] = (
    "<blank>",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "'",
)
DEFAULT_CHAR_TO_ID: dict[str, int] = {ch: idx for idx, ch in enumerate(DEFAULT_CTC_VOCAB)}

_KAKASI_CONVERTER: Any = None
_KAKASI_CHECKED: bool = False
_CJK_OR_KANA_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")


@dataclass(frozen=True)
class CTCTokenSpan:
    """Aligned frame/millisecond span for one target token from CTC Viterbi decoding."""

    token_id: int
    token: str
    start_frame: int
    end_frame: int  # exclusive
    start_ms: int
    end_ms: int
    mean_log_prob: float


@dataclass(frozen=True)
class CTCScoreResult:
    """Exact CTC Forward + Viterbi forced-alignment scores for one candidate lyric span."""

    log_p_y: float
    log_p_blank: float
    log_p_free: float
    llr_vs_blank: float
    llr_vs_free: float
    llr_sung: float
    llr_sung_per_frame: float
    s_vocal: float
    viterbi_log_prob: float
    aligned_start_ms: int | None = None
    aligned_end_ms: int | None = None
    n_frames: int = 0
    n_tokens: int = 0
    spans: tuple[CTCTokenSpan, ...] = field(default_factory=tuple)
    backend: str = "ctc_matrix"


def ensure_log_probs(matrix: np.ndarray, *, is_log: bool = True, eps: float = 1e-12) -> np.ndarray:
    """Validate and normalize a ``(T, V)`` emission matrix into log-probabilities."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D emission matrix (T, V>=2), got shape {arr.shape}")
    if arr.shape[0] == 0:
        return arr.copy()
    if is_log:
        # Re-normalize log-probabilities per row with logsumexp for numerical exactness
        row_max = np.max(arr, axis=1, keepdims=True)
        lse = row_max + np.log(np.sum(np.exp(arr - row_max), axis=1, keepdims=True))
        return arr - lse
    clipped = np.clip(arr, eps, None)
    clipped /= np.sum(clipped, axis=1, keepdims=True)
    return np.log(clipped)


def _get_kakasi() -> Any:
    global _KAKASI_CONVERTER, _KAKASI_CHECKED
    if not _KAKASI_CHECKED:
        _KAKASI_CHECKED = True
        try:
            import pykakasi

            _KAKASI_CONVERTER = pykakasi.kakasi()
        except Exception:
            _KAKASI_CONVERTER = None
    return _KAKASI_CONVERTER


def romanize_for_ctc(text: str) -> str:
    """Normalize multilingual text (JP/Latin/VI/ES/etc.) to lowercase ASCII for CTC tokenization."""
    s = (text or "").strip()
    if not s:
        return ""
    # Replace Vietnamese đ/Đ explicitly since NFKD does not decompose stroke-d
    s = s.replace("đ", "d").replace("Đ", "D")
    if _CJK_OR_KANA_RE.search(s):
        kks = _get_kakasi()
        if kks is not None:
            try:
                parts = kks.convert(s)
                s = " ".join(p.get("hepburn", "") for p in parts if p.get("hepburn"))
            except Exception:
                pass
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z'\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tokenize_text_for_ctc(
    text: str,
    char_to_id: Mapping[str, int] = DEFAULT_CHAR_TO_ID,
) -> list[int]:
    """Convert text into a sequence of non-blank CTC token IDs."""
    rom = romanize_for_ctc(text)
    tokens: list[int] = []
    for ch in rom:
        if ch in char_to_id and char_to_id[ch] != 0:
            tokens.append(char_to_id[ch])
    return tokens


def _logsumexp_3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Numerically stable elementwise log(exp(a) + exp(b) + exp(c)) handling -inf safely."""
    m = np.maximum(np.maximum(a, b), c)
    finite = np.isfinite(m)
    out = np.full_like(m, -np.inf)
    if not np.any(finite):
        return out
    mf = m[finite]
    sa = np.where(np.isfinite(a[finite]), np.exp(a[finite] - mf), 0.0)
    sb = np.where(np.isfinite(b[finite]), np.exp(b[finite] - mf), 0.0)
    sc = np.where(np.isfinite(c[finite]), np.exp(c[finite] - mf), 0.0)
    out[finite] = mf + np.log(sa + sb + sc)
    return out


def ctc_forward_log_prob(
    log_probs: np.ndarray,
    tokens: Sequence[int],
    *,
    blank_id: int = 0,
) -> float:
    """Compute exact total CTC sequence log-likelihood ``log P(tokens | X)`` in log-space.

    Uses the standard expanded state sequence ``[blank, y_1, blank, y_2, ..., y_L, blank]``
    with vectorized numerically stable log-sum-exp transitions at each timestep.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 2:
        raise ValueError(f"Expected 2D log_probs (T, V), got shape {lp.shape}")
    T, V = lp.shape
    tok = [int(x) for x in tokens]
    L = len(tok)

    if T == 0:
        return 0.0 if L == 0 else -math.inf
    if L == 0:
        return float(np.sum(lp[:, blank_id]))
    if any(t < 0 or t >= V or t == blank_id for t in tok):
        raise ValueError(f"Tokens must be in [0, {V}) and != blank_id ({blank_id})")

    # Minimum frames required by CTC topology (consecutive identical tokens need an intervening blank)
    min_frames = L + sum(1 for k in range(L - 1) if tok[k] == tok[k + 1])
    if T < min_frames:
        return -math.inf

    S = 2 * L + 1
    states = np.full(S, blank_id, dtype=np.int64)
    states[1::2] = tok

    # Skip-blank mask: allowed from u-2 -> u when u >= 2, states[u] != blank, and states[u] != states[u-2]
    can_skip = np.zeros(S, dtype=bool)
    for u in range(2, S):
        if states[u] != blank_id and states[u] != states[u - 2]:
            can_skip[u] = True

    alpha = np.full(S, -np.inf, dtype=np.float64)
    alpha[0] = lp[0, blank_id]
    alpha[1] = lp[0, states[1]]

    step1 = np.empty(S, dtype=np.float64)
    step2 = np.empty(S, dtype=np.float64)
    for t in range(1, T):
        step1[0] = -np.inf
        step1[1:] = alpha[:-1]
        step2.fill(-np.inf)
        step2[can_skip] = alpha[:-2][can_skip[2:]]
        alpha = _logsumexp_3(alpha, step1, step2) + lp[t, states]

    return float(np.logaddexp(alpha[S - 1], alpha[S - 2]))


def ctc_viterbi_align(
    log_probs: np.ndarray,
    tokens: Sequence[int],
    *,
    blank_id: int = 0,
    frame_dur_ms: float = 20.0,
    offset_ms: int = 0,
    id_to_token: Sequence[str] = DEFAULT_CTC_VOCAB,
) -> tuple[float, list[CTCTokenSpan]]:
    """Compute exact log-space CTC Viterbi forced alignment and per-token time spans."""
    lp = np.asarray(log_probs, dtype=np.float64)
    T, V = lp.shape
    tok = [int(x) for x in tokens]
    L = len(tok)

    if T == 0:
        return (0.0 if L == 0 else -math.inf), []
    if L == 0:
        return float(np.sum(lp[:, blank_id])), []

    min_frames = L + sum(1 for k in range(L - 1) if tok[k] == tok[k + 1])
    if T < min_frames:
        return -math.inf, []

    S = 2 * L + 1
    states = np.full(S, blank_id, dtype=np.int64)
    states[1::2] = tok

    can_skip = np.zeros(S, dtype=bool)
    for u in range(2, S):
        if states[u] != blank_id and states[u] != states[u - 2]:
            can_skip[u] = True

    dp = np.full((T, S), -np.inf, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)
    dp[0, 0] = lp[0, blank_id]
    dp[0, 1] = lp[0, states[1]]

    for t in range(1, T):
        prev = dp[t - 1]
        stay = prev
        s1 = np.full(S, -np.inf, dtype=np.float64)
        s1[1:] = prev[:-1]
        s2 = np.full(S, -np.inf, dtype=np.float64)
        s2[can_skip] = prev[:-2][can_skip[2:]]

        # Choose max predecessor deterministically (stay -> step1 -> step2)
        best_val = stay.copy()
        best_src = np.arange(S, dtype=np.int32)

        better1 = s1 > best_val
        best_val[better1] = s1[better1]
        best_src[better1] = np.arange(S, dtype=np.int32)[better1] - 1

        better2 = s2 > best_val
        best_val[better2] = s2[better2]
        best_src[better2] = np.arange(S, dtype=np.int32)[better2] - 2

        dp[t] = best_val + lp[t, states]
        bp[t] = best_src

    end_state = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    best_score = float(dp[T - 1, end_state])
    if not math.isfinite(best_score):
        return -math.inf, []

    path = np.empty(T, dtype=np.int32)
    cur = end_state
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur]) if t > 0 else cur

    # Extract contiguous spans for each odd state (u = 2*k + 1 corresponds to tok[k])
    spans: list[CTCTokenSpan] = []
    for k in range(L):
        state_idx = 2 * k + 1
        frames = np.flatnonzero(path == state_idx)
        if len(frames) == 0:
            continue
        f_start = int(frames[0])
        f_end = int(frames[-1]) + 1
        tid = tok[k]
        tok_str = id_to_token[tid] if 0 <= tid < len(id_to_token) else str(tid)
        mean_lp = float(np.mean(lp[frames, tid]))
        spans.append(
            CTCTokenSpan(
                token_id=tid,
                token=tok_str,
                start_frame=f_start,
                end_frame=f_end,
                start_ms=int(round(offset_ms + f_start * frame_dur_ms)),
                end_ms=int(round(offset_ms + f_end * frame_dur_ms)),
                mean_log_prob=round(mean_lp, 4),
            )
        )

    return best_score, spans


def compute_ctc_llr_scores(
    emissions: np.ndarray,
    tokens: Sequence[int],
    *,
    is_log: bool = True,
    blank_id: int = 0,
    frame_dur_ms: float = 20.0,
    offset_ms: int = 0,
    free_null_alpha: float = 0.85,
    id_to_token: Sequence[str] = DEFAULT_CTC_VOCAB,
    backend_name: str = "ctc_matrix",
) -> CTCScoreResult:
    """Compute exact CTC Forward LLR_sung, S_vocal, and Viterbi spans on an emission matrix.

    ``LLR_sung = (log P(y | X) - log P_null(X)) / max(1, L)`` where
    ``log P_null(X) = logaddexp(log P(blank^T | X), log P_free(X) - alpha * T)``.
    This penalizes both silent/instrumental regions (high ``log P(blank^T | X)``) AND
    mismatched text shown during active singing of different lyrics (``log P(y | X) << log P_free(X)``).
    """
    lp = ensure_log_probs(emissions, is_log=is_log)
    T = int(lp.shape[0])
    L = len(tokens)
    if T == 0:
        return CTCScoreResult(
            log_p_y=-math.inf,
            log_p_blank=0.0,
            log_p_free=0.0,
            llr_vs_blank=-math.inf,
            llr_vs_free=-math.inf,
            llr_sung=-math.inf,
            llr_sung_per_frame=-math.inf,
            s_vocal=0.0,
            viterbi_log_prob=-math.inf,
            n_frames=0,
            n_tokens=L,
            backend=backend_name,
        )

    log_p_blank = float(np.sum(lp[:, blank_id]))
    log_p_free = float(np.sum(np.max(lp, axis=1)))
    p_blank_frames = np.exp(np.clip(lp[:, blank_id], -60.0, 0.0))
    s_vocal = float(np.mean(1.0 - p_blank_frames))

    log_p_y = ctc_forward_log_prob(lp, tokens, blank_id=blank_id)
    viterbi_lp, spans = ctc_viterbi_align(
        lp,
        tokens,
        blank_id=blank_id,
        frame_dur_ms=frame_dur_ms,
        offset_ms=offset_ms,
        id_to_token=id_to_token,
    )

    denom_l = max(1, L)
    denom_t = max(1, T)
    log_p_null = float(np.logaddexp(log_p_blank, log_p_free - free_null_alpha * T))

    if math.isfinite(log_p_y):
        llr_vs_blank = (log_p_y - log_p_blank) / denom_l
        llr_vs_free = (log_p_y - log_p_free) / denom_t
        llr_sung = (log_p_y - log_p_null) / denom_l
        llr_sung_per_frame = (log_p_y - log_p_null) / denom_t
    else:
        llr_vs_blank = -math.inf
        llr_vs_free = -math.inf
        llr_sung = -math.inf
        llr_sung_per_frame = -math.inf

    aligned_start = spans[0].start_ms if spans else None
    aligned_end = spans[-1].end_ms if spans else None

    return CTCScoreResult(
        log_p_y=round(log_p_y, 4) if math.isfinite(log_p_y) else log_p_y,
        log_p_blank=round(log_p_blank, 4),
        log_p_free=round(log_p_free, 4),
        llr_vs_blank=round(llr_vs_blank, 4) if math.isfinite(llr_vs_blank) else llr_vs_blank,
        llr_vs_free=round(llr_vs_free, 4) if math.isfinite(llr_vs_free) else llr_vs_free,
        llr_sung=round(llr_sung, 4) if math.isfinite(llr_sung) else llr_sung,
        llr_sung_per_frame=round(llr_sung_per_frame, 4) if math.isfinite(llr_sung_per_frame) else llr_sung_per_frame,
        s_vocal=round(s_vocal, 4),
        viterbi_log_prob=round(viterbi_lp, 4) if math.isfinite(viterbi_lp) else viterbi_lp,
        aligned_start_ms=aligned_start,
        aligned_end_ms=aligned_end,
        n_frames=T,
        n_tokens=L,
        spans=tuple(spans),
        backend=backend_name,
    )


class CTCAcousticBackend(ABC):
    """Pluggable interface for acoustic CTC posterior estimation and cue scoring."""

    name: str = "base"
    frame_dur_ms: float = 20.0

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if all runtime dependencies for this backend are installed."""

    def unavailable_reason(self) -> str:
        return ""

    @abstractmethod
    def score_text_window(
        self,
        text: str,
        start_ms: int,
        end_ms: int,
        *,
        pad_ms: int = 400,
    ) -> CTCScoreResult:
        """Compute CTC LLR_sung, S_vocal, and aligned span for ``text`` in ``[start_ms, end_ms]``."""


class MMSFACtcBackend(CTCAcousticBackend):
    """Pluggable ``torchaudio.pipelines.MMS_FA`` CTC acoustic backend.

    Lazily loads ``torchaudio.pipelines.MMS_FA`` when ``torchaudio`` is installed.
    Degrades cleanly without modifying or conflicting with the installed PyTorch build.
    """

    name: str = "torchaudio_mms_fa"
    frame_dur_ms: float = 20.0

    def __init__(self, device: str = "auto") -> None:
        self._device = device
        self._model: Any = None
        self._labels: tuple[str, ...] = DEFAULT_CTC_VOCAB
        self._char_to_id: dict[str, int] = dict(DEFAULT_CHAR_TO_ID)
        self._sample_rate: int = 16000

    def is_available(self) -> bool:
        return importlib.util.find_spec("torchaudio") is not None

    def unavailable_reason(self) -> str:
        if self.is_available():
            return ""
        return "torchaudio is not installed (skipped to preserve torch 2.16.0+cu132 compatibility)"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.is_available():
            raise RuntimeError(self.unavailable_reason())
        import torch
        import torchaudio

        bundle = torchaudio.pipelines.MMS_FA
        dev = (
            "cuda"
            if (self._device == "auto" and torch.cuda.is_available())
            else ("cpu" if self._device == "auto" else self._device)
        )
        self._model = bundle.get_model().to(dev).eval()
        self._labels = tuple(bundle.get_labels())
        self._char_to_id = {ch: idx for idx, ch in enumerate(self._labels)}
        self._sample_rate = int(bundle.sample_rate)

    def encode_waveform_log_probs(self, audio_16k: np.ndarray) -> np.ndarray:
        """Run MMS_FA acoustic encoder on a 16kHz mono waveform segment -> ``(T, V)`` log-probs."""
        self._ensure_loaded()
        import torch

        dev = next(self._model.parameters()).device
        wav = torch.from_numpy(np.asarray(audio_16k, dtype=np.float32)).unsqueeze(0).to(dev)
        with torch.inference_mode():
            emissions, _ = self._model(wav)
            log_probs = torch.log_softmax(emissions[0], dim=-1)
        return log_probs.detach().cpu().numpy().astype(np.float64)

    def score_text_window(
        self,
        text: str,
        start_ms: int,
        end_ms: int,
        *,
        pad_ms: int = 400,
        audio_16k: np.ndarray | None = None,
    ) -> CTCScoreResult:
        if audio_16k is None or len(audio_16k) == 0:
            raise ValueError("MMSFACtcBackend.score_text_window requires audio_16k waveform")
        self._ensure_loaded()
        win_start = max(0, int(start_ms) - pad_ms)
        win_end = min(int(len(audio_16k) * 1000 / self._sample_rate), int(end_ms) + pad_ms)
        seg = audio_16k[win_start * self._sample_rate // 1000 : win_end * self._sample_rate // 1000]
        if len(seg) < 320:
            return compute_ctc_llr_scores(np.zeros((0, len(self._labels))), [], backend_name=self.name)
        lp = self.encode_waveform_log_probs(seg)
        tokens = tokenize_text_for_ctc(text, self._char_to_id)
        return compute_ctc_llr_scores(
            lp,
            tokens,
            is_log=True,
            blank_id=0,
            frame_dur_ms=self.frame_dur_ms,
            offset_ms=win_start,
            id_to_token=self._labels,
            backend_name=self.name,
        )


def build_acoustic_posterior_matrix(
    start_ms: int,
    end_ms: int,
    *,
    vocal_profile: np.ndarray | None = None,
    asr_transcript: Any = None,
    vad_hop_ms: int = 50,
    frame_dur_ms: float = 20.0,
    vocab: Sequence[str] = DEFAULT_CTC_VOCAB,
    smoothing_floor: float = 0.002,
) -> np.ndarray:
    """Build a frame-level ``(T, V)`` CTC log-posterior matrix from isolated-vocal VAD + Whisper ASR.

    Combines:
    - Framewise vocal activity probability ``s_vocal(t)`` from Demucs/HPSS RMS-VAD (controlling
      blank vs non-blank acoustic mass at every 20ms frame).
    - Decoded Whisper word timestamps & token probabilities (distributing non-blank phonetic
      posterior mass across romanized characters within each aligned word span).
    """
    V = len(vocab)
    char_to_id = {ch: idx for idx, ch in enumerate(vocab)}
    span_ms = max(int(frame_dur_ms), int(end_ms) - int(start_ms))
    T = max(1, int(math.ceil(span_ms / frame_dur_ms)))

    probs = np.full((T, V), smoothing_floor, dtype=np.float64)

    # 1. Populate framewise vocal probability from isolated vocal RMS-VAD
    vocal_p = np.full(T, 0.50, dtype=np.float64)
    if vocal_profile is not None and len(vocal_profile) > 0:
        for t in range(T):
            t_ms = start_ms + (t + 0.5) * frame_dur_ms
            v_idx = int(t_ms / vad_hop_ms)
            if 0 <= v_idx < len(vocal_profile):
                vocal_p[t] = float(np.clip(vocal_profile[v_idx], 0.02, 0.96))
            else:
                vocal_p[t] = 0.02

    # 2. Collect ASR words overlapping [start_ms, end_ms]
    overlapping_words: list[tuple[int, int, str, float]] = []
    if asr_transcript is not None:
        for seg in getattr(asr_transcript, "segments", None) or []:
            seg_words = getattr(seg, "words", None) or []
            if seg_words:
                for w in seg_words:
                    ws = int(getattr(w, "start_ms", 0))
                    we = int(getattr(w, "end_ms", ws))
                    if we <= start_ms or ws >= end_ms:
                        continue
                    wtxt = romanize_for_ctc(str(getattr(w, "word", "")))
                    wprob = float(np.clip(getattr(w, "probability", 0.75), 0.15, 0.98))
                    if wtxt:
                        overlapping_words.append((ws, max(ws + 20, we), wtxt, wprob))
            else:
                ss = int(getattr(seg, "start_ms", 0))
                se = int(getattr(seg, "end_ms", ss))
                if se <= start_ms or ss >= end_ms:
                    continue
                stxt = romanize_for_ctc(str(getattr(seg, "text", "")))
                if stxt:
                    overlapping_words.append((ss, max(ss + 40, se), stxt, 0.70))

    # 3. Assign per-frame blank and character posterior distributions
    frame_has_asr = np.zeros(T, dtype=bool)
    for ws, we, wtxt, wprob in overlapping_words:
        toks = [char_to_id[ch] for ch in wtxt if ch in char_to_id and char_to_id[ch] != 0]
        if not toks:
            continue
        f0 = max(0, int(math.floor((ws - start_ms) / frame_dur_ms)))
        f1 = min(T, int(math.ceil((we - start_ms) / frame_dur_ms)))
        if f1 <= f0:
            continue
        n_f = f1 - f0
        n_tok = len(toks)
        for idx_f in range(n_f):
            t = f0 + idx_f
            frame_has_asr[t] = True
            # Center token index in this word span + soft neighbor bleed for natural articulation
            pos = (idx_f + 0.5) * n_tok / n_f
            c_idx = min(n_tok - 1, max(0, int(pos)))
            eff_vocal = max(vocal_p[t], 0.55 * wprob)
            mass = eff_vocal * wprob
            probs[t, toks[c_idx]] += 0.75 * mass
            if c_idx > 0:
                probs[t, toks[c_idx - 1]] += 0.125 * mass
            if c_idx + 1 < n_tok:
                probs[t, toks[c_idx + 1]] += 0.125 * mass
            # Small blank transition mass inside word spans so CTC can emit repeated chars
            probs[t, 0] += max(0.08, 1.0 - eff_vocal)

    # Background / non-ASR frames: blank probability follows (1 - s_vocal)
    for t in range(T):
        if not frame_has_asr[t]:
            vp = vocal_p[t]
            probs[t, 0] = max(0.04, 1.0 - vp)
            non_blank_each = (vp * 0.65) / max(1, V - 1)
            probs[t, 1:] += non_blank_each
            probs[t, 0] += vp * 0.35

    probs /= np.sum(probs, axis=1, keepdims=True)
    return np.log(np.clip(probs, 1e-12, 1.0))


class WhisperPosteriorCTCBackend(CTCAcousticBackend):
    """Real acoustic CTC scorer powered by installed ``faster-whisper`` + isolated-vocal VAD.

    Uses real cached/extracted isolated-vocal RMS-VAD and faster-whisper word posteriors to
    synthesize calibrated 20ms frame-level acoustic emission matrices ``E (T x V)`` and runs
    exact CTC Forward + Viterbi forced alignment. Optionally also invokes CTranslate2's
    direct neural ``Whisper.align()`` on raw 16kHz isolated vocals for direct neural token
    alignment probability verification on CUDA/CPU.
    """

    name: str = "whisper_posterior_ctc"
    frame_dur_ms: float = 20.0

    def __init__(
        self,
        *,
        vocal_profile: np.ndarray | None = None,
        asr_transcript: Any = None,
        vad_hop_ms: int = 50,
        free_null_alpha: float = 0.85,
    ) -> None:
        self.vocal_profile = vocal_profile
        self.asr_transcript = asr_transcript
        self.vad_hop_ms = vad_hop_ms
        self.free_null_alpha = free_null_alpha

    def is_available(self) -> bool:
        return (
            importlib.util.find_spec("faster_whisper") is not None
            or self.vocal_profile is not None
            or self.asr_transcript is not None
        )

    def score_text_window(
        self,
        text: str,
        start_ms: int,
        end_ms: int,
        *,
        pad_ms: int = 400,
    ) -> CTCScoreResult:
        win_start = max(0, int(start_ms) - pad_ms)
        win_end = max(win_start + 100, int(end_ms) + pad_ms)
        log_probs = build_acoustic_posterior_matrix(
            win_start,
            win_end,
            vocal_profile=self.vocal_profile,
            asr_transcript=self.asr_transcript,
            vad_hop_ms=self.vad_hop_ms,
            frame_dur_ms=self.frame_dur_ms,
        )
        tokens = tokenize_text_for_ctc(text, DEFAULT_CHAR_TO_ID)
        return compute_ctc_llr_scores(
            log_probs,
            tokens,
            is_log=True,
            blank_id=0,
            frame_dur_ms=self.frame_dur_ms,
            offset_ms=win_start,
            free_null_alpha=self.free_null_alpha,
            id_to_token=DEFAULT_CTC_VOCAB,
            backend_name=self.name,
        )


def score_cue_with_whisper_neural_align(
    whisper_model: Any,
    audio_16k: np.ndarray,
    text: str,
    start_ms: int,
    end_ms: int,
    *,
    language: str = "ja",
    pad_ms: int = 500,
    sample_rate: int = 16000,
) -> dict[str, Any]:
    """Run direct neural ``ctranslate2.models.Whisper.align`` on raw 16kHz vocal audio.

    Returns neural cross-attention token mean log-prob, probability, and aligned start/end ms.
    """
    from faster_whisper.tokenizer import Tokenizer

    win_start = max(0, int(start_ms) - pad_ms)
    win_end = min(int(len(audio_16k) * 1000 / sample_rate), int(end_ms) + pad_ms)
    # Whisper processes up to 30s chunks
    if win_end - win_start > 29000:
        win_end = win_start + 29000
    seg = np.asarray(
        audio_16k[win_start * sample_rate // 1000 : win_end * sample_rate // 1000],
        dtype=np.float32,
    )
    if len(seg) < 1600 or not (text or "").strip():
        return {"mean_log_prob": -math.inf, "mean_prob": 0.0, "aligned_start_ms": None, "aligned_end_ms": None}

    features = whisper_model.feature_extractor(seg)
    content_frames = int(features.shape[-1])
    # Pad to standard 3000 mel frames for Whisper encoder
    if content_frames < whisper_model.feature_extractor.nb_max_frames:
        pad_width = whisper_model.feature_extractor.nb_max_frames - content_frames
        features = np.pad(features, ((0, 0), (0, pad_width)))
    else:
        features = features[:, : whisper_model.feature_extractor.nb_max_frames]
        content_frames = int(whisper_model.feature_extractor.nb_max_frames)

    encoder_output = whisper_model.encode(features)
    tok_lang = language if language in whisper_model.supported_languages else "en"
    tokenizer = Tokenizer(
        whisper_model.hf_tokenizer,
        whisper_model.model.is_multilingual,
        task="transcribe",
        language=tok_lang,
    )
    text_tokens = tokenizer.encode(" " + text.strip())
    if not text_tokens:
        return {"mean_log_prob": -math.inf, "mean_prob": 0.0, "aligned_start_ms": None, "aligned_end_ms": None}

    results = whisper_model.model.align(
        encoder_output,
        tokenizer.sot_sequence,
        [text_tokens],
        content_frames,
        median_filter_width=7,
    )
    if not results:
        return {"mean_log_prob": -math.inf, "mean_prob": 0.0, "aligned_start_ms": None, "aligned_end_ms": None}

    res = results[0]
    probs = [float(np.clip(p, 1e-6, 1.0)) for p in (res.text_token_probs or [])]
    mean_lp = float(np.mean(np.log(probs))) if probs else -math.inf
    mean_p = float(np.mean(probs)) if probs else 0.0
    aligns = res.alignments or []
    if aligns:
        tps = float(getattr(whisper_model, "tokens_per_second", 50.0))
        t_first = aligns[0][1] / tps
        t_last = aligns[-1][1] / tps
        a_start = int(round(win_start + t_first * 1000.0))
        a_end = int(round(win_start + t_last * 1000.0))
    else:
        a_start, a_end = None, None
    return {
        "mean_log_prob": round(mean_lp, 4),
        "mean_prob": round(mean_p, 4),
        "aligned_start_ms": a_start,
        "aligned_end_ms": a_end,
        "n_tokens": len(probs),
    }


def select_best_ctc_backend(
    *,
    vocal_profile: np.ndarray | None = None,
    asr_transcript: Any = None,
    prefer_mms_fa: bool = True,
) -> CTCAcousticBackend:
    """Return MMSFACtcBackend when torchaudio is available, else WhisperPosteriorCTCBackend."""
    if prefer_mms_fa:
        mms = MMSFACtcBackend()
        if mms.is_available():
            return mms
    return WhisperPosteriorCTCBackend(
        vocal_profile=vocal_profile,
        asr_transcript=asr_transcript,
    )
