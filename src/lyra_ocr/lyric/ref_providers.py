"""Online lookup, LRCLIB integration, and language selection/romanization for reference lyrics."""

from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lyra_ocr.lyric.ref_models import (
    ReferenceBundle,
    ReferenceLine,
    ReferenceQuery,
    compute_ocr_reference_coverage,
    line_similarity,
    load_cached_reference_bundle,
    parse_reference_text,
    reference_cache_key,
    save_cached_reference_bundle,
)

logger = logging.getLogger(__name__)

LRCLIB_API = "https://lrclib.net/api"
DEFAULT_TIMEOUT = 6.0
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]+")


def _item_to_bundle(item: dict[str, Any]) -> ReferenceBundle:
    synced_lyrics = str(item.get("syncedLyrics") or "").strip()
    plain_lyrics = str(item.get("plainLyrics") or "").strip()
    if synced_lyrics:
        lines = parse_reference_text(synced_lyrics, source="lrclib_synced")
        if lines:
            return ReferenceBundle(lines=lines, source="lrclib_synced", provider="lrclib")
    if plain_lyrics:
        lines = parse_reference_text(plain_lyrics, source="lrclib_plain")
        if lines:
            return ReferenceBundle(lines=lines, source="lrclib_plain", provider="lrclib")
    return ReferenceBundle()


def _score_lrclib_item(
    item: dict[str, Any],
    query: ReferenceQuery,
    *,
    from_q: bool,
    ocr_lines: Sequence[str] | None,
) -> tuple[float, float] | None:
    synced = str(item.get("syncedLyrics") or "").strip()
    plain = str(item.get("plainLyrics") or "").strip()
    if not synced and not plain:
        return None

    track_sim = line_similarity(query.track, str(item.get("trackName") or ""))
    artist_sim = line_similarity(query.artist, str(item.get("artistName") or ""))
    if track_sim < 0.25 and not (from_q and bool(ocr_lines)):
        return None

    diff: float | None = None
    if query.duration_ms:
        try:
            diff = abs(float(item.get("duration") or 0.0) - query.duration_ms / 1000.0)
        except (TypeError, ValueError):
            diff = None
    has_ocr = bool(ocr_lines and any(line and line.strip() for line in ocr_lines))
    if (
        diff is not None
        and diff > 60.0
        and not has_ocr
        and not (track_sim >= 0.85 and artist_sim >= 0.70)
    ):
        return None

    score = 2.0 * track_sim + 1.5 * artist_sim
    if diff is not None:
        if diff <= 3.0:
            score += 2.0
        elif diff <= 10.0:
            score += 1.0
        elif diff > 30.0:
            score -= 2.0

    if synced:
        score += 0.5

    cand_overlap = 0.0
    if ocr_lines:
        cand_raw = synced if synced else plain
        cand_parsed = parse_reference_text(cand_raw)
        cand_texts = [line.text for line in cand_parsed]
        if cand_texts:
            cand_overlap = compute_ocr_reference_coverage(ocr_lines, cand_texts)
            score += 4.0 * cand_overlap

    return score, cand_overlap


def _fetch_and_rank_lrclib_candidates(
    query: ReferenceQuery,
    *,
    ocr_lines: Sequence[str] | None = None,
    max_candidates: int = 5,
    timeout: float = DEFAULT_TIMEOUT,
    stop_on_first_valid: bool = False,
) -> tuple[list[ReferenceBundle], list[str]]:
    if not (query.track or "").strip():
        return [], []

    search_strategies: list[dict[str, str]] = []
    if query.artist.strip():
        search_strategies.append({"track_name": query.track.strip(), "artist_name": query.artist.strip()})
    search_strategies.append({"track_name": query.track.strip()})
    if query.artist.strip():
        search_strategies.append({"q": f"{query.track.strip()} {query.artist.strip()}"})
    search_strategies.append({"q": query.track.strip()})

    valid_ocr = [line for line in ocr_lines if line and line.strip()] if ocr_lines else []

    all_items: list[tuple[dict[str, Any], bool]] = []
    seen_idx_by_id: dict[Any, int] = {}

    for params in search_strategies:
        from_q = "q" in params
        url = f"{LRCLIB_API}/search?{urllib.parse.urlencode(params)}"
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "LyraOCR/1.0 (local lyric alignment)"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw_bytes = response.read()
                data = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("LRCLIB lookup failed for %s: %s", params, exc)
            continue

        if isinstance(data, dict):
            data = [data]
        batch_has_valid = False
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                iid = item.get("id")
                if iid is not None:
                    if iid in seen_idx_by_id:
                        if from_q:
                            prev_idx = seen_idx_by_id[iid]
                            all_items[prev_idx] = (all_items[prev_idx][0], True)
                        continue
                    seen_idx_by_id[iid] = len(all_items)
                all_items.append((item, from_q))
                if stop_on_first_valid and not valid_ocr:
                    if _score_lrclib_item(item, query, from_q=from_q, ocr_lines=None) is not None:
                        batch_has_valid = True

        if stop_on_first_valid and batch_has_valid and not valid_ocr:
            break

    if not all_items:
        return [], ["no_lrclib_results"]

    scored: list[tuple[float, float, dict[str, Any]]] = []
    for item, from_q in all_items:
        res = _score_lrclib_item(item, query, from_q=from_q, ocr_lines=valid_ocr or None)
        if res is not None:
            score, overlap = res
            scored.append((score, overlap, item))

    if not scored:
        return [], ["no_suitable_lrclib_match"]

    if len(valid_ocr) >= 5:
        scored = [entry for entry in scored if entry[1] >= 0.15]
        if not scored:
            return [], ["reference_low_ocr_overlap"]

    scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)

    bundles: list[ReferenceBundle] = []
    for _score, _overlap, item in scored:
        bundle = _item_to_bundle(item)
        if bundle.lines:
            bundles.append(bundle)
            if len(bundles) >= max(1, max_candidates):
                break

    if not bundles:
        return [], ["no_suitable_lrclib_match"]
    return bundles, []


def _load_cached_reference_candidates(
    cache_dir: Path | str,
    key: str,
    *,
    max_candidates: int,
) -> list[ReferenceBundle] | None:
    """Load cached top-K candidate bundles when the entry satisfies ``max_candidates``."""
    target = Path(cache_dir) / f"{key}.json"
    if not target.is_file():
        return None
    try:
        with open(target, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    requested = max(1, max_candidates)
    raw_cands = data.get("candidates")
    cached_max = int(data.get("max_candidates") or 0)
    if isinstance(raw_cands, list) and cached_max >= requested:
        parsed = [
            ReferenceBundle.from_dict(item)
            for item in raw_cands
            if isinstance(item, dict)
        ]
        non_empty = [b for b in parsed if b.lines]
        if non_empty:
            return non_empty[:requested]
    if requested == 1:
        b_data = data.get("bundle")
        if isinstance(b_data, dict):
            bundle = ReferenceBundle.from_dict(b_data)
            if bundle.lines:
                return [bundle]
    return None


def fetch_reference_candidates(
    query: ReferenceQuery,
    *,
    ocr_lines: Sequence[str] | None = None,
    max_candidates: int = 5,
    timeout: float = DEFAULT_TIMEOUT,
    cache_dir: Path | str | None = None,
    force: bool = False,
) -> list[ReferenceBundle]:
    """Fetch and rank top-K reference lyric candidates from LRCLIB across search strategies."""
    if not (query.track or "").strip():
        return []

    requested = max(1, max_candidates)
    key = reference_cache_key(query, provider="lrclib") if cache_dir is not None else ""
    if cache_dir is not None and not force:
        cached = _load_cached_reference_candidates(cache_dir, key, max_candidates=requested)
        if cached is not None:
            return cached

    bundles, _warnings = _fetch_and_rank_lrclib_candidates(
        query,
        ocr_lines=ocr_lines,
        max_candidates=requested,
        timeout=timeout,
        stop_on_first_valid=False,
    )
    if cache_dir is not None and bundles and bundles[0].source:
        save_cached_reference_bundle(
            cache_dir,
            key,
            bundles[0],
            query,
            candidates=bundles,
            max_candidates=requested,
        )
    return bundles


def fetch_reference_bundle(
    query: ReferenceQuery,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    cache_dir: Path | str | None = None,
    force: bool = False,
    ocr_lines: Sequence[str] | None = None,
) -> ReferenceBundle:
    """Fetch reference lyrics bundle from LRCLIB. Never raises on failure."""
    if not (query.track or "").strip():
        return ReferenceBundle()

    key = ""
    if cache_dir is not None:
        key = reference_cache_key(query, provider="lrclib")
        if not force:
            cached = load_cached_reference_bundle(cache_dir, key)
            if cached is not None:
                return cached

    bundles, warnings = _fetch_and_rank_lrclib_candidates(
        query,
        ocr_lines=ocr_lines,
        max_candidates=1,
        timeout=timeout,
        stop_on_first_valid=True,
    )
    if not bundles:
        return ReferenceBundle(warnings=warnings)

    bundle = bundles[0]
    if cache_dir is not None and key and bundle.source:
        save_cached_reference_bundle(cache_dir, key, bundle, query)
    return bundle


def romanize_bundle(bundle: ReferenceBundle) -> ReferenceBundle | None:
    """Convert Japanese reference lines (Kanji/Kana) to Romanized (Hepburn) lyrics using pykakasi."""
    if not bundle or not bundle.lines:
        return None

    try:
        import pykakasi
    except ImportError:
        logger.info("pykakasi not installed; skipping reference romanization")
        return None

    try:
        import jaconv
    except ImportError:
        jaconv = None

    out_source = "manual" if bundle.source == "manual" else "lrclib_romanized"
    kks = pykakasi.kakasi()
    romanized_lines: list[ReferenceLine] = []
    suffixes_to_attach = {"て", "で", "た", "だ", "ない", "ます", "ました", "たい", "ず", "ぬ"}

    for l in bundle.lines:
        if not l.text.strip():
            continue
        # Convert Katakana okurigana to Hiragana for proper compound verb romanization
        text_norm = jaconv.kata2hira(l.text) if jaconv else l.text
        res = kks.convert(text_norm)
        hepburn_tokens: list[str] = []
        cursor = 0
        for idx, item in enumerate(res):
            orig = str(item.get("orig", ""))
            hira = str(item.get("hira", ""))
            hep = str(item.get("hepburn", "")).strip()

            found_at = text_norm.find(orig, cursor) if orig else -1
            preceded_by_space = False
            if found_at > cursor:
                preceded_by_space = bool(text_norm[cursor:found_at].strip() == "" and found_at > cursor)
            if found_at >= 0:
                cursor = found_at + len(orig)

            if orig == "は" and idx > 0:
                hep = "wa"
            elif orig == "へ" and idx > 0:
                hep = "e"

            hep_clean = _CJK_CHAR_RE.sub("", hep).strip()
            if not hep_clean:
                continue

            if (
                orig in suffixes_to_attach
                and not preceded_by_space
                and hepburn_tokens
                and hira == orig
            ):
                hepburn_tokens[-1] = f"{hepburn_tokens[-1]}{hep_clean}"
            else:
                hepburn_tokens.append(hep_clean)

        romaji_text = _CJK_CHAR_RE.sub("", " ".join(hepburn_tokens)).strip()
        romaji_text = re.sub(r"\s+", " ", romaji_text).strip()
        if not romaji_text:
            continue
        romanized_lines.append(
            ReferenceLine(
                text=romaji_text,
                start_ms=l.start_ms,
                end_ms=l.end_ms,
                source=out_source,
                language="ja-Latn",
            )
        )

    if not romanized_lines:
        return None

    return ReferenceBundle(
        lines=romanized_lines,
        source=out_source,
        provider=bundle.provider,
        language="ja-Latn",
        warnings=list(bundle.warnings),
    )


def select_reference_lines(
    bundle: ReferenceBundle | None,
    target_lang: str,
    *,
    repair_romaji: bool = False,
) -> ReferenceBundle | None:
    """Select reference lines matching a target layer language, romanizing ja -> ja-Latn."""
    if not bundle or not bundle.lines:
        return None

    if target_lang == "ja-Latn" and not repair_romaji:
        return None

    from lyra_ocr.lang import detect_line_lang, vote_layer_lang

    bundle_lang = bundle.language or vote_layer_lang(
        [l.language or detect_line_lang(l.text) for l in bundle.lines]
    )

    if target_lang == "ja-Latn":
        if bundle_lang == "ja-Latn":
            return bundle
        ja_lines = [
            l for l in bundle.lines if (l.language or detect_line_lang(l.text)) == "ja"
        ]
        if bundle_lang == "ja" or ja_lines:
            src_bundle = ReferenceBundle(
                lines=ja_lines or bundle.lines,
                source=bundle.source,
                provider=bundle.provider,
                language="ja",
                warnings=list(bundle.warnings),
            )
            return romanize_bundle(src_bundle)
        return None

    # If the bundle as a whole matches the target layer
    if bundle_lang == target_lang or (bundle_lang in ("en", "und") and target_lang in ("en", "und")):
        return bundle

    # Otherwise, check if individual lines match the target language
    matching_lines: list[ReferenceLine] = []
    for line in bundle.lines:
        line_lang = line.language or detect_line_lang(line.text)
        if line_lang == target_lang:
            matching_lines.append(line)

    if not matching_lines:
        return None

    return ReferenceBundle(
        lines=matching_lines,
        source=bundle.source,
        provider=bundle.provider,
        language=target_lang,
        warnings=list(bundle.warnings),
    )


def fetch_reference_lines(
    title: str,
    artist: str = "",
    duration_ms: int = 0,
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[str]:
    """Look lyrics up on LRCLIB. Returns [] on any failure (never raises)."""
    q = ReferenceQuery(track=title, artist=artist, duration_ms=duration_ms)
    bundle = fetch_reference_bundle(q, timeout=timeout)
    return [line.text for line in bundle.lines]
