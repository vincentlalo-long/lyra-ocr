"""Hybrid track classifier (hard invariants + calibrated log-odds feature scorer).

Classifies TextTrack instances into the final binary schema:
- lyric: core song lyrics (decision: accept)
- non_lyric: every distractor subtype (decision: reject or review)

Tier 1 enforces minimal deterministic domain invariants (metadata cards, explicit
staff credits, social handles/CTAs, persistent watermarks, static overlay layers).
Tier 2 scores remaining candidate tracks with a calibrated linear log-odds model
over continuous spatial/temporal/text/audio features, emitting ``lyric_prob`` and
routing by two thresholds (``tau_reject``, ``tau_accept``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from lyra_ocr.config import (
    DEFAULT_CLASSIFICATION_THRESHOLDS,
    DEFAULT_TRACK_SCORING_WEIGHTS,
    ClassificationThresholds,
    TrackScoringWeights,
)
from lyra_ocr.track import (
    TextTrack,
    compute_track_features,
    effective_duration_ms,
    string_similarity,
)


@dataclass
class ClassificationResult:
    label: str  # lyric, non_lyric
    confidence: float
    reason: str
    decision: str  # accept, reject, review
    qa_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "decision": self.decision,
            "qa_flags": self.qa_flags,
        }


BLOCKED_RESCUE_QA_FLAGS: frozenset[str] = frozenset({
    "intro_bounded_card",
    "intro_credit_pattern",
    "intro_outro_signoff",
    "metadata_title_match",
    "metadata_channel_match",
    "metadata_artist_match",
    "only_intro_outro",
    "social_handle_tag",
    "split_title_card_fragment",
    "boundary_unvoiced_or_credit",
    "long_lifetime_invariant",
    "supplementary_keyword",
})

HARD_REJECT_QA_FLAGS: frozenset[str] = BLOCKED_RESCUE_QA_FLAGS | frozenset({
    "static_overlay_layer",
    "high_spatial_variance",
    "vad_silent_overlay",
    "isolated_fragment_word",
    "single_frame_isolated",
    "asr_unvoiced",
    "low_ocr_confidence",
    "low_text_quality",
})


CHAT_CONTENT_RE = re.compile(
    r"(?:"
    r"[:;=8][\-^o']?[)(\]\[DPpOo/\\|]"  # emoticons such as :) or :D
    r"|[oO0]\s*\(\s*['\u2019]?\^\s*\)\s*[oO0]"  # o('^)o style
    r"|!{2,}|\?!|!\?"  # excited chat punctuation
    r"|\bchat\b|\blivestream\b|\bstream\b"  # stream/chat vocabulary
    r")",
    re.IGNORECASE,
)

_INTRO_CREDIT_PREFIX_RE = re.compile(
    r"(?:^(?:anime|edition|music|lyrics?|vocal(?:s)?|illust(?:ration)?|movie|video(?:\s+(?:edition|editing|editor|by|credits?))?|animation|compilation|arranged?|arrangement|mix(?:ed)?|master(?:ing|ed)?|encoded|programs?|subtitles?(?:\s+(?:languages?|editing|editor|timing|by|credits?))?|translated|sub(?:bed)?|edit(?:ed)?)\s*[:\-]|(?:^|[\-\|/:]\s*)by\s+(?!(?:the|a|an|my|your|our|his|her|their|this|that|all|now|far)\b)[A-Za-z0-9_\-]+)",
    re.IGNORECASE,
)

# Shared production/staff/fansub credit pattern (safe to apply across full timeline).
_STAFF_CREDIT_RE = re.compile(
    r"(?:(?:^|\b)(?:director|produced(?:\s+by)?|producer|music|staff|cast|lyrics?|vocals?|vocal|song|artist|"
    r"subtitle\s+languages?|subtitle\s+editing|video\s+edition|programs?|encode|timing|typeset|"
    r"translation|translator|english|chinese|japanese|romaji|"
    r"âm\s*nh[ạa]c|l[ờò]i|th[ểe]\s*hi[ệe]n|ca\s*s[ĩi]|tr[ìi]nh\s*b[àa]y)\s*:)|"
    r"(?:作詞|作曲|編曲|プロデューサー|総作画監督|作画監督|音響監督|美術監督|撮影監督|"
    r"アニメーション制作|シリーズ構成|キャラクターデザイン|色彩設計|音楽制作協力|音楽制作|"
    r"美術設定|美術監修|特効監修|3D[デテ]ィレクター|CG[デテ]ィレクター|[デテ]ィレクター|モデリング|"
    r"[オォ][ー一][プフブ]ニングテーマ|エンディングテーマ|テーマ制作|主題歌|スタッフ|キャスト|"
    r"英文翻譯|中文翻譯|日文翻譯|翻譯)|"
    r"(?:^(?:監督|製作|制作|企画|原作|編集|協力|提供|撮影|音響|美術)\s*\S)|"
    r"(?:^曲\s+[A-Za-z])",
    re.IGNORECASE,
)


def is_credit_or_staff_text(text: str) -> bool:
    """Return True when ``text`` matches an explicit production, staff, or translator credit."""
    s = (text or "").strip()
    if not s:
        return False
    return bool(_STAFF_CREDIT_RE.search(s))

_SIGNOFF_WORD_RE = re.compile(r"^watching[!！.]*$", re.IGNORECASE)
_CJK_KANA_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")


def strip_trailing_staff_credit(text: str, *, min_latin_chars: int = 12) -> str:
    """Strip an accidentally concatenated trailing CJK credit suffix from a long Latin line."""
    s = (text or "").strip()
    if not s:
        return ""
    m = _STAFF_CREDIT_RE.search(s)
    if (
        m
        and _CJK_KANA_RE.search(s[m.start() : m.end()])
        and len(re.findall(r"[A-Za-z]", s[: m.start()])) >= min_latin_chars
    ):
        return s[: m.start()].strip()
    return s


def _effective_word_count(text: str) -> int:
    """Count word units so unspaced CJK/Kana lines (>=4 chars) aren't treated as 1 word."""
    stripped = (text or "").strip()
    if not stripped:
        return 0
    ws_tokens = stripped.split()
    cjk_chars = len(_CJK_KANA_RE.findall(stripped))
    if cjk_chars >= 4:
        non_cjk_words = sum(1 for tok in ws_tokens if not _CJK_KANA_RE.search(tok))
        return non_cjk_words + cjk_chars
    return len(ws_tokens)

_METADATA_ENTITY_STOPWORDS = frozenset({
    "the", "and", "for", "with", "this", "that", "from", "you", "are", "was",
    "not", "but", "all", "can", "one", "out", "her", "his", "our", "your",
})


def _is_intro_credit_text(text: str, *, in_lyric_layer: bool, word_count: int) -> bool:
    """Return True when ``text`` matches an intro/outro production-credit prefix or infix."""
    if not _INTRO_CREDIT_PREFIX_RE.search(text):
        return False
    if in_lyric_layer and word_count >= 5 and re.match(r"by\s+", text, re.IGNORECASE):
        return False
    return True


def _matches_metadata_entity(
    dom_lower: str,
    dom_tokens: set[str],
    entity: str,
    *,
    n_text_changes: int,
    cfg: ClassificationThresholds,
    require_full_entity_or_high_sim: bool = False,
) -> bool:
    """Return True when ``dom_lower`` matches channel or artist metadata."""
    if not entity:
        return False
    sim = string_similarity(dom_lower, entity)
    ent_tokens = set(re.findall(r"\w+", entity))
    sig_ent_tokens = {
        t
        for t in ent_tokens
        if len(t) >= cfg.channel_token_min_len and t not in _METADATA_ENTITY_STOPWORDS
    }
    partial_match = (
        not require_full_entity_or_high_sim
        and sig_ent_tokens.intersection(dom_tokens)
        and n_text_changes == 0
        and len(dom_tokens) <= cfg.channel_partial_max_dom_tokens
    )
    token_match = bool(
        sig_ent_tokens
        and (sig_ent_tokens.issubset(dom_tokens) or partial_match)
    )
    len_ratio = len(entity) / max(1, len(dom_lower))
    substring_match = (
        entity not in _METADATA_ENTITY_STOPWORDS
        and entity in dom_lower
        and len_ratio >= cfg.channel_substring_min_len_ratio
    )
    return (
        sim >= cfg.channel_min_similarity
        or token_match
        or substring_match
    )


def is_split_title_fragment(text: str, title: str) -> bool:
    """Return True when a 1-word cue/track is a split fragment of a multi-word video title."""
    stripped = (text or "").strip()
    if not title or not stripped or len(stripped.split()) != 1:
        return False
    clean_tokens = re.findall(r"\w+", stripped.lower())
    if len(clean_tokens) != 1 or len(clean_tokens[0]) < 2:
        return False
    title_tokens = set(re.findall(r"\w+", title.lower()))
    if len(title_tokens) < 2:
        return False
    return clean_tokens[0] in title_tokens


def is_boundary_distractor_text(
    text: str,
    *,
    title: str = "",
    artist: str = "",
    channel: str = "",
    in_lyric_layer: bool = False,
    n_text_changes: int = 0,
    thresholds: ClassificationThresholds | None = None,
) -> bool:
    """Return True when boundary text matches credit, sign-off, or artist/channel patterns."""
    cfg = thresholds or DEFAULT_CLASSIFICATION_THRESHOLDS
    stripped = (text or "").strip()
    if not stripped:
        return False
    dom_lower = stripped.lower()
    if matches_supplementary_keyword(stripped, in_lyric_layer=in_lyric_layer, in_boundary_window=True) is not None:
        return True
    word_count = _effective_word_count(stripped)
    if word_count == 1 and _SIGNOFF_WORD_RE.match(stripped):
        return True
    if _is_intro_credit_text(stripped, in_lyric_layer=in_lyric_layer, word_count=word_count):
        return True
    dom_tokens = set(re.findall(r"\w+", dom_lower))
    if _matches_metadata_entity(
        dom_lower,
        dom_tokens,
        channel.strip().lower(),
        n_text_changes=n_text_changes,
        cfg=cfg,
        require_full_entity_or_high_sim=True,
    ):
        return True
    if _matches_metadata_entity(
        dom_lower,
        dom_tokens,
        artist.strip().lower(),
        n_text_changes=n_text_changes,
        cfg=cfg,
        require_full_entity_or_high_sim=True,
    ):
        return True
    return False


SUPPLEMENTARY_KEYWORDS = [
    "subscribe",
    "subscribers",
    "subscriber",
    "follow us",
    "patreon",
    "instagram",
    "facebook",
    "twitter",
    "tiktok",
    "download",
    "stream now",
    "directed by",
    "produced by",
    "mixed by",
    "mastered by",
    "visualizer",
    "official video",
    "official audio",
    "official lyric video",
    "lyric video",
    "lyrics video",
    "music video",
    "new video",
    "video every",
    "link in bio",
    "link in description",
    "watch now",
    "out now",
    "presents",
    "sound only",
    "thanks for watching",
    "thank you for watching",
    "color coded lyrics",
    "kan/rom/eng",
    "rom/eng",
    "romaji/español",
    "sub. español",
]

# Keywords that can legitimately appear inside song lyrics mid-song (e.g. "get out now").
# When a track belongs to a confirmed lyric layer outside intro/outro, skip these.
_LYRIC_AMBIGUOUS_SUPPLEMENTARY = frozenset({
    "download",
    "out now",
    "watch now",
    "stream now",
    "presents",
})

_SUPPLEMENTARY_KW_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (kw, re.compile(rf"(?<!\w){re.escape(kw)}(?!\w)", re.IGNORECASE))
    for kw in SUPPLEMENTARY_KEYWORDS
]


def matches_supplementary_keyword(
    text: str,
    *,
    in_lyric_layer: bool = False,
    in_boundary_window: bool = False,
) -> str | None:
    """Return the first word-bounded SUPPLEMENTARY_KEYWORDS match, or None."""
    dom_lower = (text or "").strip().lower()
    if not dom_lower:
        return None
    for kw, kw_pat in _SUPPLEMENTARY_KW_PATTERNS:
        if in_lyric_layer and not in_boundary_window and kw in _LYRIC_AMBIGUOUS_SUPPLEMENTARY:
            continue
        if kw_pat.search(dom_lower):
            return kw
    return None


_SCORING_FEATURE_NAMES: tuple[str, ...] = (
    "in_lyric_layer",
    "has_natural_text",
    "temporal_lyric_fit",
    "multi_occurrence",
    "distinct_changes_signal",
    "fluctuation_in_reading_zone",
    "in_reading_zone",
    "is_corner",
    "only_intro_outro",
    "outside_confirmed_lyric_band",
    "single_frame_phrase",
    "single_frame_noise",
    "vocal_evidence",
    "ocr_confidence_centered",
)


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def score_track_lyric_likelihood(
    feature_vec: Mapping[str, float],
    weights: TrackScoringWeights = DEFAULT_TRACK_SCORING_WEIGHTS,
) -> tuple[float, float, dict[str, float]]:
    """Compute calibrated ``(p_lyric, logit, contributions)`` from continuous track features."""
    logit = float(weights.bias)
    contributions: dict[str, float] = {}
    for name in _SCORING_FEATURE_NAMES:
        val = float(feature_vec.get(name, 0.0))
        w = float(getattr(weights, name))
        contrib = w * val
        logit += contrib
        if abs(contrib) >= 1e-6:
            contributions[name] = round(contrib, 4)
    return _sigmoid(logit), logit, contributions


def fit_track_scoring_weights(
    samples: Sequence[tuple[Mapping[str, float], int]],
    *,
    l2_reg: float = 0.25,
    lr: float = 0.25,
    max_iter: int = 300,
    tau_accept: float = DEFAULT_TRACK_SCORING_WEIGHTS.tau_accept,
    tau_reject: float = DEFAULT_TRACK_SCORING_WEIGHTS.tau_reject,
) -> TrackScoringWeights:
    """Fit L2-regularized logistic regression weights from labeled ``(feature_vec, y)`` pairs.

    ``y`` is ``1`` for lyric and ``0`` for non_lyric. Uses pure Python/math gradient
    descent with zero external ML dependencies so human-labeled datasets can calibrate
    Tier-2 track scoring directly.
    """
    if not samples:
        return DEFAULT_TRACK_SCORING_WEIGHTS

    n = float(len(samples))
    bias = 0.0
    w_vec = [0.0] * len(_SCORING_FEATURE_NAMES)
    xs = [[float(feat.get(name, 0.0)) for name in _SCORING_FEATURE_NAMES] for feat, _ in samples]
    ys = [1.0 if y else 0.0 for _, y in samples]

    for _ in range(max_iter):
        grad_b = 0.0
        grad_w = [0.0] * len(_SCORING_FEATURE_NAMES)
        for row, y in zip(xs, ys):
            z = bias + sum(wj * xj for wj, xj in zip(w_vec, row))
            err = _sigmoid(z) - y
            grad_b += err
            for j, xj in enumerate(row):
                grad_w[j] += err * xj
        bias -= lr * (grad_b / n)
        for j in range(len(w_vec)):
            w_vec[j] -= lr * ((grad_w[j] / n) + l2_reg * w_vec[j] / n)

    kwargs: dict[str, float] = {"bias": round(bias, 4), "tau_accept": tau_accept, "tau_reject": tau_reject}
    for name, val in zip(_SCORING_FEATURE_NAMES, w_vec):
        kwargs[name] = round(val, 4)
    return TrackScoringWeights(**kwargs)


def _temporal_lyric_fit_score(
    duration_ms: int,
    *,
    is_single_frame_obs: bool,
    cfg: ClassificationThresholds,
) -> float:
    """Smooth [0, 1] compatibility score for typical lyric display duration."""
    if is_single_frame_obs or duration_ms <= 0:
        return 0.0
    if cfg.lyric_min_dur_ms <= duration_ms <= cfg.lyric_max_dur_ms:
        return 1.0
    if duration_ms < cfg.lyric_min_dur_ms:
        return max(0.0, float(duration_ms) / float(max(1, cfg.lyric_min_dur_ms)))
    if duration_ms <= cfg.lyric_max_dur_ms * 2:
        over = duration_ms - cfg.lyric_max_dur_ms
        return max(0.0, 1.0 - float(over) / float(max(1, cfg.lyric_max_dur_ms)))
    return 0.0


def classify_track(
    track: TextTrack,
    metadata: Optional[dict[str, Any]] = None,
    video_duration_ms: int = 0,
    frame_width: int = 1280,
    frame_height: int = 720,
    sample_interval_ms: int = 0,
    vocal_profile: Optional[Any] = None,
    all_tracks: Optional[list[TextTrack]] = None,
    *,
    thresholds: Optional[ClassificationThresholds] = None,
    scoring_weights: Optional[TrackScoringWeights] = None,
) -> ClassificationResult:
    """Classify a single TextTrack into lyric vs non-lyric using rule heuristics."""
    cfg = thresholds or DEFAULT_CLASSIFICATION_THRESHOLDS
    meta = metadata or {}
    v_channel = meta.get("channel", "").strip().lower()
    v_artist = meta.get("artist", "").strip().lower()
    v_title = meta.get("title", "").strip().lower()

    # Ensure features exist
    if not track.features:
        compute_track_features(
            track,
            video_duration_ms=video_duration_ms,
            frame_width=frame_width,
            frame_height=frame_height,
        )

    feat = track.features
    duration_ms = effective_duration_ms(track.start_ms, track.end_ms, sample_interval_ms)
    lifetime_ratio = feat.get("lifetime_ratio", 0.0)
    if sample_interval_ms > 0 and video_duration_ms > 0:
        lifetime_ratio = duration_ms / max(1, video_duration_ms)
    start_time_ratio = (
        track.start_ms / max(1, video_duration_ms)
        if video_duration_ms > 0
        else feat.get("start_time_ratio", 0.0)
    )
    n_text_changes = feat.get("n_text_changes", 0)
    spatial_variance = feat.get("spatial_variance", 0.0)
    aspect_ratio = feat.get("aspect_ratio", 1.0)
    area_ratio = feat.get("area_ratio")
    if area_ratio is None:
        _bb = track.bbox or [0, 0, 0, 0]
        area_ratio = (max(0, _bb[2] - _bb[0]) * max(0, _bb[3] - _bb[1])) / max(
            1, frame_width * frame_height
        )
    is_corner = feat.get("is_corner", False)
    dominant_text = feat.get("dominant_text", "").strip()
    dom_lower = dominant_text.lower()
    dom_tokens = set(re.findall(r"\w+", dom_lower))
    mean_centroid = feat.get("mean_centroid")
    if mean_centroid and len(mean_centroid) >= 2:
        mean_cx, mean_cy = float(mean_centroid[0]), float(mean_centroid[1])
    elif track.bbox and len(track.bbox) >= 4:
        mean_cx = ((track.bbox[0] + track.bbox[2]) / 2.0) / max(1, frame_width)
        mean_cy = ((track.bbox[1] + track.bbox[3]) / 2.0) / max(1, frame_height)
    else:
        mean_cx, mean_cy = 0.5, 0.5
    distinct_changes = feat.get("distinct_text_changes", n_text_changes)
    word_count = _effective_word_count(dominant_text)
    layer_kind = feat.get("layer_kind", "sparse")
    in_lyric_layer = (layer_kind == "lyric")
    # Spatial prior: active reading zone (center or lower-third), not in extreme corners
    in_reading_zone = in_lyric_layer or (
        not is_corner
        and cfg.reading_zone_cx_min <= mean_cx <= cfg.reading_zone_cx_max
        and cfg.reading_zone_cy_min <= mean_cy <= cfg.reading_zone_cy_max
        and aspect_ratio >= cfg.reading_zone_min_aspect_ratio
    )
    # Card-shaped text: short overlays strictly bounded to the intro/outro window
    # are typically title cards or credit slides. Casing (uppercase vs lowercase)
    # is never used to judge lyrics, as song lyrics are frequently styled in all-caps.
    looks_like_card = word_count <= cfg.card_max_words and (
        (start_time_ratio <= cfg.card_start_ratio_max and track.start_ms == 0)
        or mean_cy <= cfg.card_cy_max
        or (area_ratio >= cfg.card_min_area_ratio and aspect_ratio <= cfg.card_max_aspect_ratio)
    )
    end_time_ratio = start_time_ratio + lifetime_ratio
    if video_duration_ms > 0:
        feat["start_time_ratio"] = round(start_time_ratio, 4)
        feat["end_time_ratio"] = round(end_time_ratio, 4)
    only_intro_outro = (not in_lyric_layer) and (
        (end_time_ratio <= cfg.intro_end_ratio_max and looks_like_card)
        or (start_time_ratio >= cfg.outro_start_ratio_min and looks_like_card)
    ) and (video_duration_ms > 0 or lifetime_ratio > 0)

    has_timeline = video_duration_ms > 0 or (
        feat.get("start_time_ratio") is not None and float(feat["start_time_ratio"]) > 0.0
    )
    in_intro_signoff = has_timeline and start_time_ratio <= cfg.intro_signoff_window_ratio
    in_outro_signoff = (
        has_timeline
        and (
            start_time_ratio >= (1.0 - cfg.outro_signoff_window_ratio)
            or end_time_ratio >= (1.0 - cfg.outro_signoff_window_ratio)
        )
    )
    in_boundary_window = in_intro_signoff or in_outro_signoff

    track_vocal_ratio: float | None = None
    if vocal_profile is not None:
        from lyra_ocr.audio.vad import vocal_active_ratio

        track_vocal_ratio = vocal_active_ratio(vocal_profile, track.start_ms, track.end_ms)

    # Rule 0a: Split 1-word title-card fragment in intro/outro (e.g. "only" / "my")
    # Preserve sung 1-word title tokens inside an active lyric layer or backed by active vocals.
    if (
        not in_lyric_layer
        and has_timeline
        and (
            start_time_ratio <= cfg.split_title_intro_ratio
            or start_time_ratio >= (1.0 - cfg.split_title_outro_ratio)
            or end_time_ratio >= (1.0 - cfg.split_title_outro_ratio)
        )
        and is_split_title_fragment(dominant_text, v_title)
    ):
        has_active_vocals = (
            track_vocal_ratio is not None
            and track_vocal_ratio >= cfg.boundary_gate_vocal_ratio_min
        )
        if not has_active_vocals:
            res = ClassificationResult(
                label="non_lyric",
                confidence=0.95,
                reason=f"Split single-word title card fragment '{dominant_text}' in intro/outro",
                decision="reject",
                qa_flags=["split_title_card_fragment"],
            )
            track.classification = res
            return res

    # Rule 0b: Single-word intro/outro sign-off (e.g. "WATCHING!")
    if in_boundary_window and word_count == 1 and _SIGNOFF_WORD_RE.match(dominant_text):
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.95,
            reason=f"Intro/outro sign-off word '{dominant_text}'",
            decision="reject",
            qa_flags=["intro_outro_signoff"],
        )
        track.classification = res
        return res

    # Rule 0: Isolated single fragment or credit word (only outside confirmed lyric layers)
    if not in_lyric_layer and word_count == 1 and dom_lower in ("sound", "only", "presents"):
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.85,
            reason=f"Isolated fragment or title credit word '{dominant_text}'",
            decision="reject" if dom_lower == "presents" else "review",
            qa_flags=["isolated_fragment_word"],
        )
        track.classification = res
        return res

    # Rule 1: Supplementary / Social Keywords (word-bounded; skip lyric-ambiguous phrases mid-song)
    matched_kw = matches_supplementary_keyword(
        dom_lower,
        in_lyric_layer=in_lyric_layer,
        in_boundary_window=in_boundary_window,
    )
    if matched_kw is not None:
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.96,
            reason=f"Contains supplementary/social/credit keyword '{matched_kw}'",
            decision="reject",
            qa_flags=["supplementary_keyword"],
        )
        track.classification = res
        return res

    # Rule 2: Erratic Scene Text (High Spatial Variance)
    if spatial_variance > cfg.max_spatial_variance_non_lyric:
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.92,
            reason=f"High spatial variance ({spatial_variance:.4f}) indicating trajectory drift",
            decision="reject",
            qa_flags=["high_spatial_variance"],
        )
        track.classification = res
        return res

    # Rule 3: Channel Watermark / Artist Attribution
    if _matches_metadata_entity(
        dom_lower,
        dom_tokens,
        v_channel,
        n_text_changes=n_text_changes,
        cfg=cfg,
        require_full_entity_or_high_sim=in_lyric_layer,
    ):
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.98,
            reason=f"Matched video channel/artist metadata '{v_channel}'",
            decision="reject",
            qa_flags=["metadata_channel_match"],
        )
        track.classification = res
        return res

    if (
        in_boundary_window
        and v_artist
        and v_artist != v_channel
        and _matches_metadata_entity(
            dom_lower,
            dom_tokens,
            v_artist,
            n_text_changes=n_text_changes,
            cfg=cfg,
            require_full_entity_or_high_sim=in_lyric_layer,
        )
    ):
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.98,
            reason=f"Matched video artist metadata '{v_artist}' in intro/outro",
            decision="reject",
            qa_flags=["metadata_artist_match"],
        )
        track.classification = res
        return res

    # Rule 3b: Right-rail chat / stream overlay.
    # Live-stream comments occupy a narrow right-hand column, last only a few
    # seconds, and are much wider than they are tall. They are not lyrics even
    # though they can fall inside a naive reading-zone test.
    if (
        not in_lyric_layer
        and mean_cx >= cfg.chat_rail_min_cx
        and area_ratio <= cfg.chat_rail_max_area_ratio
        and duration_ms <= cfg.chat_rail_max_dur_ms
        and aspect_ratio >= cfg.chat_rail_min_aspect_ratio
    ):
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.72,
            reason="Right-rail short-lived wide overlay (chat/stream comment)",
            decision="review",
            qa_flags=["chat_overlay_suspect"],
        )
        track.classification = res
        return res

    # Rule 3c: Chat-like content cues anywhere on screen. Review, never reject:
    # words like "stream" can legitimately appear in a lyric, but emoticons and
    # repeated exclamation marks are strong chat signatures.
    if not in_lyric_layer and CHAT_CONTENT_RE.search(dominant_text):
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.62,
            reason="Chat/stream content cue in on-screen text",
            decision="review",
            qa_flags=["chat_like_content"],
        )
        track.classification = res
        return res

    # Persistent invariant text (> 45% of total video)
    if (
        lifetime_ratio >= cfg.persistent_min_lifetime_ratio
        and n_text_changes <= cfg.persistent_max_text_changes
    ):
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.95,
            reason=f"Persistent invariant text across {lifetime_ratio*100:.1f}% of video duration",
            decision="reject",
            qa_flags=["long_lifetime_invariant"],
        )
        track.classification = res
        return res

    # Channel handle symbols (@handle or #handle)
    if dominant_text.startswith("@") or (
        dominant_text.startswith("#") and len(dominant_text) >= cfg.hashtag_min_len
    ):
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.90,
            reason="Contains channel handle prefix (@ or #)",
            decision="reject",
            qa_flags=["social_handle_tag"],
        )
        track.classification = res
        return res

    # Vocal Activity Prior: in silent intro/outro sections without lyric layer, reject static overlay
    if track_vocal_ratio is not None and not in_lyric_layer:
        if track_vocal_ratio < cfg.vad_silent_max_vocal_ratio and (
            start_time_ratio < cfg.vad_intro_start_ratio_max
            or start_time_ratio > cfg.vad_outro_start_ratio_min
        ):
            res = ClassificationResult(
                label="non_lyric",
                confidence=0.88,
                reason=f"Silent section overlay (vocal active ratio {track_vocal_ratio:.2f})",
                decision="reject",
                qa_flags=["vad_silent_overlay"],
            )
            track.classification = res
            return res

    # Intro / Outro Production Credit Prefix & Infix Filter
    if (
        has_timeline
        and (start_time_ratio <= cfg.intro_credit_start_ratio_max or in_outro_signoff)
        and _is_intro_credit_text(dominant_text, in_lyric_layer=in_lyric_layer, word_count=word_count)
    ):
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.95,
            reason="Intro/outro production credit pattern",
            decision="reject",
            qa_flags=["intro_credit_pattern"],
        )
        track.classification = res
        return res

    # Rule 4: Intro Title Card / Song Title
    if v_title:
        sim_title = string_similarity(dom_lower, v_title)
        title_len_ratio = len(v_title) / max(1, len(dom_lower))
        title_tokens = set(re.findall(r"\w+", v_title))
        sig_title_tokens = {
            t for t in title_tokens if len(t) >= cfg.title_token_min_len and t not in {"the", "and", "for", "with", "this"}
        }
        split_frag_sung = is_split_title_fragment(dominant_text, v_title) and (
            in_lyric_layer
            or (
                track_vocal_ratio is not None
                and track_vocal_ratio >= cfg.boundary_gate_vocal_ratio_min
            )
        )
        token_title_match = bool(
            not split_frag_sung
            and sig_title_tokens
            and dom_tokens.issubset(sig_title_tokens)
            and n_text_changes == 0
            and len(dom_tokens) <= cfg.title_token_max_dom_tokens
            and (len(dom_tokens) / len(sig_title_tokens) >= cfg.title_token_min_coverage)
        )
        is_title_match = (
            sim_title >= cfg.title_min_similarity
            or token_title_match
            or (v_title in dom_lower and title_len_ratio >= cfg.title_substring_min_len_ratio)
        )
        if is_title_match:
            layer_id = feat.get("layer_id")
            if all_tracks is not None and layer_id is not None:
                n_prior_lyric_layer_tracks = sum(
                    1
                    for t in all_tracks
                    if t is not track
                    and (t.features or {}).get("layer_id") == layer_id
                    and t.end_ms <= track.start_ms + cfg.chorus_prior_track_end_slack_ms
                    and effective_duration_ms(t.start_ms, t.end_ms, sample_interval_ms)
                    >= cfg.chorus_prior_track_min_dur_ms
                )
                if (
                    layer_kind == "lyric"
                    and n_prior_lyric_layer_tracks >= cfg.chorus_min_prior_tracks
                    and cfg.lyric_min_dur_ms <= duration_ms <= cfg.lyric_max_dur_ms
                ):
                    res = ClassificationResult(
                        label="lyric",
                        confidence=0.88,
                        reason=(
                            f"Chorus/hook matching video title metadata '{v_title}' "
                            f"inside active lyric layer (id={layer_id}, prior={n_prior_lyric_layer_tracks})"
                        ),
                        decision="accept",
                        qa_flags=["title_hook_in_lyric_layer", "potential_chorus"],
                    )
                    track.classification = res
                    return res
                if in_lyric_layer:
                    reject_intro_title = (
                        start_time_ratio <= cfg.title_intro_start_ratio_with_layers
                        or n_prior_lyric_layer_tracks == 0
                    )
                else:
                    reject_intro_title = start_time_ratio <= cfg.title_intro_start_ratio_fallback
            else:
                reject_intro_title = start_time_ratio <= cfg.title_intro_start_ratio_fallback

            if reject_intro_title:
                res = ClassificationResult(
                    label="non_lyric",
                    confidence=0.98,
                    reason=f"Title text matching video title metadata '{v_title}'",
                    decision="reject",
                    qa_flags=["metadata_title_match"],
                )
                track.classification = res
                return res
            # Matching the title mid-video is often a repeated hook/chorus, not an
            # intro card: if in reading zone and transient, classify as lyric for review.
            if in_reading_zone and cfg.lyric_min_dur_ms <= duration_ms <= cfg.lyric_max_dur_ms and not only_intro_outro:
                res = ClassificationResult(
                    label="lyric",
                    confidence=0.75,
                    reason=(
                        f"Mid-video text matching video title metadata '{v_title}' "
                        "in reading zone (likely chorus/hook)"
                    ),
                    decision="review",
                    qa_flags=["title_match_outside_intro", "potential_chorus"],
                )
            else:
                res = ClassificationResult(
                    label="non_lyric",
                    confidence=0.55,
                    reason=(
                        f"Title text matching video title metadata '{v_title}' "
                        "outside the intro window"
                    ),
                    decision="review",
                    qa_flags=["metadata_title_match", "title_match_outside_intro"],
                )
            track.classification = res
            return res

    # Rule L2: Static Overlay / Watermark Layer
    if layer_kind == "overlay":
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.92,
            reason=f"Static overlay/watermark layer (id={feat.get('layer_id')})",
            decision="reject",
            qa_flags=["static_overlay_layer"],
        )
        track.classification = res
        return res

    # Check natural language characters (Python str.isalpha covers Latin, CJK, Kana, Hangul, etc.)
    has_text = any(ch.isalpha() for ch in dominant_text)

    # Explicit staff / production / translator credits anywhere in the timeline
    if is_credit_or_staff_text(dominant_text):
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.95,
            reason="Explicit staff/production/translator credit pattern",
            decision="reject",
            qa_flags=["intro_credit_pattern"],
        )
        track.classification = res
        return res

    # Static text strictly in intro (< 5% of duration and <= 15 seconds)
    if (
        not in_lyric_layer
        and start_time_ratio <= cfg.intro_card_start_ratio_max
        and track.end_ms <= cfg.intro_card_end_ms_max
        and n_text_changes <= cfg.intro_card_max_text_changes
        and cfg.intro_card_strict_min_dur_ms <= duration_ms <= cfg.intro_card_strict_max_dur_ms
        and not is_corner
        and looks_like_card
    ):
        res = ClassificationResult(
            label="non_lyric",
            confidence=0.88,
            reason="Static title card bounded strictly within video intro",
            decision="reject",
            qa_flags=["intro_bounded_card"],
        )
        track.classification = res
        return res

    # Tier 2: Calibrated Log-Odds Feature Scorer
    # Replaces sequential ad-hoc rules (L1 / 5 / 5a / 5b / 6 / 6b / 7) with one
    # transparent linear log-odds probability P(lyric | features) and two thresholds.
    is_single_frame_obs = len(track.occurrences) == 1 and track.end_ms <= track.start_ms
    layer_lang = str(feat.get("lang") or "").strip().lower()
    line_lang = str(feat.get("line_lang") or "").strip().lower()
    _cjk_langs = {"ja", "zh", "ko"}
    is_single_frame_cross_script = (
        is_single_frame_obs
        and layer_lang
        and line_lang
        and layer_lang != "und"
        and line_lang != "und"
        and ((layer_lang in _cjk_langs) != (line_lang in _cjk_langs))
    )
    has_natural_text = has_text and len(dominant_text.strip()) >= cfg.lyric_min_chars
    in_lyric_layer_valid = (
        in_lyric_layer
        and has_natural_text
        and not only_intro_outro
        and duration_ms >= cfg.lyric_layer_min_dur_ms
        and not is_single_frame_cross_script
    )

    confirmed_lyric_cys = [
        float((t.features or {}).get("mean_centroid", [0.5, 0.5])[1])
        for t in (all_tracks or ())
        if (t.features or {}).get("layer_kind") == "lyric"
        and isinstance((t.features or {}).get("mean_centroid"), (list, tuple))
        and len((t.features or {}).get("mean_centroid")) >= 2
    ]
    has_confirmed_lyric_layer = bool(confirmed_lyric_cys) or any(
        (t.features or {}).get("layer_kind") == "lyric" for t in (all_tracks or ())
    )

    is_single_obs_static = is_single_frame_obs and n_text_changes == 0
    is_single_frame_phrase = (
        is_single_obs_static
        and word_count >= cfg.single_frame_min_words
        and in_reading_zone
        and not is_corner
        and aspect_ratio >= cfg.single_frame_min_aspect_ratio
        and has_text
        and not only_intro_outro
    )
    is_single_frame_noise = is_single_obs_static and not is_single_frame_phrase and not in_lyric_layer_valid
    outside_confirmed_band = (
        not in_lyric_layer
        and (
            (is_single_frame_phrase and has_confirmed_lyric_layer)
            or (
                bool(confirmed_lyric_cys)
                and min(abs(mean_cy - ly) for ly in confirmed_lyric_cys) > 0.15
            )
        )
    )
    distinct_signal = (
        min(1.0, float(distinct_changes) / float(max(1, cfg.lyric_stream_min_distinct_changes)))
        if (
            distinct_changes >= cfg.lyric_stream_min_distinct_changes
            and spatial_variance <= cfg.lyric_stream_max_spatial_variance
            and has_text
            and not is_corner
        )
        else 0.0
    )
    fluct_in_reading = (
        1.0
        if (
            cfg.lyric_min_dur_ms <= duration_ms <= cfg.lyric_max_dur_ms
            and in_reading_zone
            and not is_corner
            and has_text
            and word_count >= cfg.fluctuation_lyric_min_words
            and n_text_changes >= 1
            and not only_intro_outro
        )
        else 0.0
    )
    avg_ocr_conf = float(feat.get("avg_confidence") or 0.0)
    score_features = {
        "in_lyric_layer": 1.0 if in_lyric_layer_valid else 0.0,
        "has_natural_text": 1.0 if has_natural_text else 0.0,
        "temporal_lyric_fit": _temporal_lyric_fit_score(
            duration_ms,
            is_single_frame_obs=is_single_frame_obs,
            cfg=cfg,
        ),
        "multi_occurrence": 1.0 if len(track.occurrences) >= 2 else 0.0,
        "distinct_changes_signal": distinct_signal,
        "fluctuation_in_reading_zone": fluct_in_reading,
        "in_reading_zone": 1.0 if (in_reading_zone and not is_corner) else 0.0,
        "is_corner": 1.0 if is_corner else 0.0,
        "only_intro_outro": 1.0 if only_intro_outro else 0.0,
        "outside_confirmed_lyric_band": 1.0 if outside_confirmed_band else 0.0,
        "single_frame_phrase": 1.0 if is_single_frame_phrase else 0.0,
        "single_frame_noise": 1.0 if is_single_frame_noise else 0.0,
        "vocal_evidence": (
            max(-1.0, min(1.0, (track_vocal_ratio - 0.5) * 2.0))
            if track_vocal_ratio is not None
            else 0.0
        ),
        "ocr_confidence_centered": (
            max(-1.0, min(1.0, (avg_ocr_conf - 0.5) * 2.0)) if avg_ocr_conf > 0.0 else 0.0
        ),
    }

    weights = scoring_weights or DEFAULT_TRACK_SCORING_WEIGHTS
    p_lyric, _logit, contribs = score_track_lyric_likelihood(score_features, weights)
    feat["lyric_prob"] = round(p_lyric, 4)

    diag_flags: list[str] = []
    if p_lyric >= weights.tau_accept:
        label = "lyric"
        decision = "accept"
        conf = p_lyric
        if in_lyric_layer_valid:
            diag_flags.append("lyric_layer_member")
        elif is_single_frame_phrase:
            diag_flags.append("single_frame_lyric_cue")
        elif fluct_in_reading > 0.0:
            diag_flags.append("ocr_fluctuation_lyric_line")
        elif distinct_signal == 0.0 and n_text_changes <= 1:
            diag_flags.append("single_cue_track")
    elif p_lyric <= weights.tau_reject:
        label = "non_lyric"
        decision = "reject"
        conf = 1.0 - p_lyric
        if is_single_frame_noise:
            diag_flags.append("single_frame_isolated")
        elif only_intro_outro:
            diag_flags.append("only_intro_outro")
    else:
        label = "non_lyric"
        decision = "review"
        conf = max(p_lyric, 1.0 - p_lyric)
        if only_intro_outro:
            diag_flags.append("only_intro_outro")
        elif is_single_frame_phrase and has_confirmed_lyric_layer and not in_lyric_layer:
            diag_flags.append("single_frame_outside_lyric_layer")
        elif outside_confirmed_band:
            diag_flags.append("sparse_outside_lyric_band")
        elif distinct_changes == 0 and n_text_changes >= 1 and not in_reading_zone:
            diag_flags.append("ocr_fluctuation_static")
        else:
            diag_flags.append("needs_human_audit")

    top_factors = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
    factor_str = ", ".join(f"{k}={v:+.2f}" for k, v in top_factors)
    res = ClassificationResult(
        label=label,
        confidence=round(conf, 4),
        reason=f"Calibrated lyric score p={p_lyric:.3f} ({factor_str})",
        decision=decision,
        qa_flags=diag_flags,
    )
    track.classification = res
    return res


def classify_all_tracks(
    tracks: list[TextTrack],
    metadata: Optional[dict[str, Any]] = None,
    video_duration_ms: int = 0,
    frame_width: int = 1280,
    frame_height: int = 720,
    sample_interval_ms: int = 0,
    vocal_profile: Optional[Any] = None,
    *,
    thresholds: Optional[ClassificationThresholds] = None,
) -> list[ClassificationResult]:
    """Run rule-based classification across all tracks in a pipeline."""
    # Discover spatial text layers across the video timeline if not already assigned
    from lyra_ocr.layers import discover_layers

    has_layers = any("layer_id" in (tr.features or {}) for tr in tracks)
    if not has_layers and tracks:
        discover_layers(
            tracks,
            frame_w=frame_width,
            frame_h=frame_height,
            video_duration_ms=video_duration_ms,
            sample_interval_ms=sample_interval_ms,
        )

    results = []
    for tr in tracks:
        res = classify_track(
            tr,
            metadata=metadata,
            video_duration_ms=video_duration_ms,
            frame_width=frame_width,
            frame_height=frame_height,
            sample_interval_ms=sample_interval_ms,
            vocal_profile=vocal_profile,
            all_tracks=tracks,
            thresholds=thresholds,
        )
        results.append(res)
    return results
