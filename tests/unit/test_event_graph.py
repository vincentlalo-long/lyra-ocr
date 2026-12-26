"""Unit tests for position-invariant multilingual lockstep event verification."""

from __future__ import annotations

import numpy as np

from lyra_ocr.lyric.event_graph import verify_multilingual_lyric_events


def _track(
    tid: int,
    start_ms: int,
    end_ms: int,
    text: str,
    *,
    x1: float,
    x2: float,
    cy: float,
    lang: str,
    layer_id: int,
    layer_kind: str = "overlay",
    label: str = "non_lyric",
    decision: str = "reject",
    qa_flags: list[str] | None = None,
    frame_w: int = 1920,
    frame_h: int = 1080,
) -> dict:
    cx = (x1 + x2) / 2.0
    h = 0.04
    bbox = [
        int(x1 * frame_w),
        int((cy - h / 2) * frame_h),
        int(x2 * frame_w),
        int((cy + h / 2) * frame_h),
    ]
    return {
        "track_id": tid,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "label": label,
        "decision": decision,
        "qa_flags": qa_flags or [],
        "bbox": bbox,
        "features": {
            "dominant_text": text,
            "mean_centroid": [cx, cy],
            "layer_id": layer_id,
            "layer_kind": layer_kind,
            "lang": lang,
        },
        "segments": [
            {
                "segment_id": 0,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": text,
                "confidence": 0.96,
            }
        ],
    }


def _make_vocal_profile(duration_s: int, voiced_ranges: list[tuple[int, int]]) -> np.ndarray:
    # 50ms per frame -> 20 frames per second
    profile = np.zeros(duration_s * 20, dtype=np.float32)
    for s, e in voiced_ranges:
        profile[s * 20 : e * 20] = 1.0
    return profile


def test_verify_multilingual_events_rescues_any_position_and_rejects_noise():
    vp = _make_vocal_profile(360, [(30, 170)])
    tracks = [
        # 1. Left-aligned Verse 1 (marked overlay/reject by old spatial phase)
        _track(1, 30000, 34000, "雨の音が窓叩く", x1=0.00, x2=0.17, cy=0.81, lang="ja", layer_id=25),
        _track(2, 30000, 34000, "Ame no oto ga mado tataku", x1=0.00, x2=0.33, cy=0.86, lang="ja-Latn", layer_id=28),
        _track(3, 30000, 34000, "Nằm trên giường, em lắng nghe", x1=0.00, x2=0.39, cy=0.97, lang="vi", layer_id=32),
        # 2. Right-aligned cyan backing harmony (marked sparse/review)
        _track(10, 60000, 66000, "（笑いながら君が涙こぼす瞬間）", x1=0.68, x2=1.00, cy=0.83, lang="ja", layer_id=26, layer_kind="sparse", label="lyric", decision="accept"),
        _track(11, 60000, 66000, "(warai nagara kimi ga namida kobosu shunkan)", x1=0.51, x2=1.00, cy=0.88, lang="ja-Latn", layer_id=29, layer_kind="sparse", label="lyric", decision="accept"),
        _track(12, 60000, 66000, "(Khoảnh khắc anh cười giữa hàng nước mắt)", x1=0.52, x2=1.00, cy=0.97, lang="vi", layer_id=33, layer_kind="sparse", label="non_lyric", decision="review"),
        # 3. Mid-center cyan backing harmony
        _track(20, 151000, 158000, "（すまし顔の僕ら大切な瞬間が）", x1=0.32, x2=0.68, cy=0.60, lang="ja", layer_id=16, layer_kind="sparse"),
        _track(21, 151000, 158000, "(sumashi kao no bokura taisetsu na shunkan ga)", x1=0.28, x2=0.72, cy=0.63, lang="ja-Latn", layer_id=18, layer_kind="sparse"),
        _track(22, 151000, 158000, "(Khuôn mặt bình thản ấy một khoảnh khắc quý giá)", x1=0.27, x2=0.73, cy=0.71, lang="vi", layer_id=21, layer_kind="sparse"),
        # 4. Repetitive corner static logo ("Project") overlapping active lyrics -> MUST NOT verify
        _track(30, 30000, 33000, "Project", x1=0.92, x2=0.99, cy=0.12, lang="en", layer_id=90),
        _track(31, 60000, 63000, "Project", x1=0.92, x2=0.99, cy=0.12, lang="en", layer_id=90),
        _track(32, 90000, 93000, "Project", x1=0.92, x2=0.99, cy=0.12, lang="en", layer_id=90),
        # 5. Single-frame scene text ("POST") during vocals -> MUST NOT verify
        _track(40, 61000, 61300, "POST", x1=0.38, x2=0.44, cy=0.34, lang="en", layer_id=91, layer_kind="sparse"),
        # 6. Mid-song OP credit row (credit label + composer on same row + artist card) -> MUST NOT verify
        _track(50, 59000, 61000, "作詞・作曲・編曲", x1=0.08, x2=0.18, cy=0.32, lang="ja", layer_id=92),
        _track(51, 59000, 61000, "八木沼悟志", x1=0.22, x2=0.34, cy=0.32, lang="ja", layer_id=93),
        _track(52, 59000, 61000, "fripSide", x1=0.12, x2=0.22, cy=0.24, lang="en", layer_id=94),
        # 7. Silent outro cast/credit card (t=340..344s, VAD=0) -> MUST NOT verify
        _track(60, 340000, 344000, "ベル・クラネル", x1=0.07, x2=0.20, cy=0.20, lang="ja", layer_id=95),
        _track(61, 340000, 344000, "Bell Cranel", x1=0.07, x2=0.20, cy=0.25, lang="en", layer_id=96),
    ]

    res = verify_multilingual_lyric_events(
        tracks,
        frame_width=1920,
        frame_height=1080,
        duration_ms=360_000,
        vocal_profile=vp,
        artist="fripSide",
    )

    for tid in ("1", "2", "3", "10", "11", "12", "20", "21", "22"):
        assert tid in res.verified_track_ids
    for bad in ("30", "31", "32", "40", "50", "51", "52", "60", "61"):
        assert bad not in res.verified_track_ids


def test_verify_multilingual_events_overrides_cross_script_layer_collision_only_when_simultaneous():
    vp = _make_vocal_profile(120, [(10, 100)])
    tracks = [
        # Case A: Wrapped Vietnamese pushes Romaji up into the Kanji Y-band (layer_id=25, lang="ja"),
        # while the real Kanji line (track 36) appears simultaneously in the same left-aligned stack.
        _track(36, 68000, 76000, "夕立ちにまぎれて 思い出せないメロディ", x1=0.00, x2=0.44, cy=0.76, lang="ja", layer_id=23),
        _track(34, 68000, 76000, "Yudachi ni magirete omoidasenai merodi", x1=0.00, x2=0.49, cy=0.81, lang="ja", layer_id=25),
        _track(35, 68000, 76000, "Hòa vào cơn mưa chiều", x1=0.00, x2=0.39, cy=0.97, lang="vi", layer_id=32),
        # Case B: Solitary English hook inside a Japanese layer with NO simultaneous Kanji line.
        _track(70, 80000, 83000, "No one can stop this phase!", x1=0.25, x2=0.75, cy=0.90, lang="ja", layer_id=45, layer_kind="lyric", label="lyric", decision="accept"),
        _track(71, 80000, 83000, "Nadie puede detener esta fase!", x1=0.24, x2=0.76, cy=0.08, lang="es", layer_id=3, layer_kind="lyric", label="lyric", decision="accept"),
    ]

    res = verify_multilingual_lyric_events(
        tracks,
        frame_width=1920,
        frame_height=1080,
        duration_ms=120_000,
        vocal_profile=vp,
    )

    assert "34" in res.verified_track_ids
    assert res.lang_overrides.get("34") == "ja-Latn"
    # Track 70 has no simultaneous ja kanji counterpart -> must NOT be overridden out of ja
    assert "70" not in res.lang_overrides


def test_verify_multilingual_events_rejects_op_theme_card_and_short_phone_ui():
    vp = _make_vocal_profile(240, [(50, 225)])
    tracks = [
        # Real top/bottom subtitles at 61..67s
        _track(74, 61000, 67000, "I can fly high if that moment is special", x1=0.15, x2=0.85, cy=0.08, lang="en", layer_id=2, layer_kind="lyric", label="lyric", decision="accept"),
        _track(71, 61000, 67000, "I can fly high あの瞬間あの場面が", x1=0.15, x2=0.85, cy=0.86, lang="ja", layer_id=54, layer_kind="lyric", label="lyric", decision="accept"),
        # Centered OP theme card stacked vertically at 62..65s (OCR dropped handakuten: オーフニングテーマ)
        _track(79, 62000, 65000, "オーフニングテーマ", x1=0.42, x2=0.58, cy=0.37, lang="ja", layer_id=17),
        _track(77, 62000, 65000, "「ファティマ」", x1=0.42, x2=0.58, cy=0.43, lang="ja", layer_id=21),
        _track(80, 62000, 65000, "歌いとうかなこ", x1=0.44, x2=0.58, cy=0.51, lang="ja", layer_id=26),
        # Isolated phone-screen UI pair (both 1-token, neither in a confirmed lyric layer)
        _track(227, 212000, 213000, "Amadeus", x1=0.20, x2=0.44, cy=0.40, lang="zh", layer_id=18, layer_kind="sparse", label="lyric", decision="accept"),
        _track(228, 212000, 213000, "着信中", x1=0.24, x2=0.36, cy=0.27, lang="ja", layer_id=12, layer_kind="overlay", label="non_lyric", decision="reject"),
    ]

    res = verify_multilingual_lyric_events(
        tracks,
        frame_width=854,
        frame_height=480,
        duration_ms=240_000,
        vocal_profile=vp,
    )

    assert "74" in res.verified_track_ids
    assert "71" in res.verified_track_ids
    for bad in ("79", "77", "80", "227", "228"):
        assert bad not in res.verified_track_ids


def test_verify_multilingual_events_allows_potential_chorus_and_blocks_overlay_flags():
    vp = _make_vocal_profile(180, [(30, 150)])
    tracks = [
        # Mid-video title chorus (potential_chorus + title_match_outside_intro) with lockstep partner
        _track(
            1,
            60000,
            64000,
            "Echoes in the Rain",
            x1=0.20,
            x2=0.80,
            cy=0.82,
            lang="en",
            layer_id=1,
            layer_kind="sparse",
            label="lyric",
            decision="review",
            qa_flags=["title_match_outside_intro", "potential_chorus"],
        ),
        _track(
            2,
            60000,
            64000,
            "雨の中の残響",
            x1=0.20,
            x2=0.80,
            cy=0.88,
            lang="ja",
            layer_id=2,
            layer_kind="lyric",
            label="lyric",
            decision="accept",
        ),
        # Blocked by long_lifetime_invariant
        _track(
            3,
            90000,
            94000,
            "Channel Watermark Line",
            x1=0.20,
            x2=0.80,
            cy=0.82,
            lang="en",
            layer_id=3,
            layer_kind="sparse",
            qa_flags=["long_lifetime_invariant"],
        ),
        _track(
            4,
            90000,
            94000,
            "チャンネルの透かし",
            x1=0.20,
            x2=0.80,
            cy=0.88,
            lang="ja",
            layer_id=4,
            layer_kind="lyric",
            label="lyric",
            decision="accept",
        ),
        # Stale static_overlay_layer on a diverse non-repetitive lockstep pair is NOT blocked
        # by BLOCKED_RESCUE_QA_FLAGS (genuine static overlays are blocked by _detect_static_overlay_ids)
        _track(
            5,
            120000,
            124000,
            "Static Overlay Line",
            x1=0.20,
            x2=0.80,
            cy=0.82,
            lang="en",
            layer_id=5,
            layer_kind="sparse",
            qa_flags=["static_overlay_layer"],
        ),
        _track(
            6,
            120000,
            124000,
            "固定オーバーレイ行",
            x1=0.20,
            x2=0.80,
            cy=0.88,
            lang="ja",
            layer_id=6,
            layer_kind="lyric",
            label="lyric",
            decision="accept",
        ),
    ]

    res = verify_multilingual_lyric_events(
        tracks,
        frame_width=1920,
        frame_height=1080,
        duration_ms=180_000,
        vocal_profile=vp,
    )

    assert "1" in res.verified_track_ids
    assert "2" in res.verified_track_ids
    assert "3" not in res.verified_track_ids
    assert "5" in res.verified_track_ids
    assert "6" in res.verified_track_ids


def test_event_graph_2fps_two_frame_lyric_not_rejected_as_flash():
    vp = _make_vocal_profile(60, [(5, 30)])
    t1 = _track(
        1,
        10000,
        10500,
        "光を追う",
        x1=0.25,
        x2=0.75,
        cy=0.82,
        lang="ja",
        layer_id=1,
        layer_kind="sparse",
        label="non_lyric",
        decision="review",
    )
    t2 = _track(
        2,
        10000,
        10500,
        "Chasing the light",
        x1=0.25,
        x2=0.75,
        cy=0.88,
        lang="en",
        layer_id=2,
        layer_kind="sparse",
        label="non_lyric",
        decision="review",
    )
    t1["occurrences"] = [1, 2]
    t2["occurrences"] = [1, 2]

    flash_ja = _track(
        3,
        20000,
        20000,
        "閃光文字",
        x1=0.25,
        x2=0.75,
        cy=0.82,
        lang="ja",
        layer_id=1,
        layer_kind="sparse",
        label="non_lyric",
        decision="review",
    )
    flash_en = _track(
        4,
        20000,
        20000,
        "Flash word",
        x1=0.25,
        x2=0.75,
        cy=0.88,
        lang="en",
        layer_id=2,
        layer_kind="sparse",
        label="non_lyric",
        decision="review",
    )
    flash_ja["occurrences"] = [1]
    flash_en["occurrences"] = [1]

    res = verify_multilingual_lyric_events(
        [t1, t2, flash_ja, flash_en],
        frame_width=1920,
        frame_height=1080,
        duration_ms=60_000,
        vocal_profile=vp,
        sample_interval_ms=500,
    )

    assert "1" in res.verified_track_ids
    assert "2" in res.verified_track_ids
    assert "3" not in res.verified_track_ids
    assert "4" not in res.verified_track_ids

    # The same 500ms pair IS rejected as a flash under 1fps default (sample_interval_ms=1000)
    res_1fps = verify_multilingual_lyric_events(
        [t1, t2],
        frame_width=1920,
        frame_height=1080,
        duration_ms=60_000,
        vocal_profile=vp,
        sample_interval_ms=1000,
    )
    assert "1" not in res_1fps.verified_track_ids
    assert "2" not in res_1fps.verified_track_ids
