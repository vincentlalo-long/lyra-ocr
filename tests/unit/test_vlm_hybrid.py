"""Unit tests for the Event-Triggered VLM Hybrid pipeline (Stage 2A + Stage 2B)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from lyra_ocr.config import VLMHybridConfig
from lyra_ocr.lyric.build import build_lrc_from_artifacts
from lyra_ocr.vlm.client import (
    GeminiVLMClient,
    VLMResponse,
    estimate_gemini_cost_usd,
    parse_json_response,
    resolve_gemini_api_key,
)
from lyra_ocr.vlm.contact_sheet import (
    ContactSheetProfile,
    apply_contact_sheet_profile_to_tracks,
    build_contact_sheet,
    format_timestamp_label,
    select_contact_sheet_frames,
)
from lyra_ocr.vlm.strip_ocr import (
    StripBatchItem,
    StripCandidate,
    apply_ctc_hallucination_guard,
    crop_native_strip,
    run_vlm_strip_ocr,
    select_vlm_candidate_tracks,
    stitch_vertical_strip_batch,
)


def _make_synthetic_frame(w: int = 1280, h: int = 720, text: str = "SAMPLE LYRIC", y: int = 620) -> np.ndarray:
    img = np.full((h, w, 3), (24, 32, 48), dtype=np.uint8)
    cv2.putText(img, text, (160, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    return img


def _make_mock_http_response(status_code: int = 200, text_body: str = "{}", prompt_tokens: int = 512, out_tokens: int = 128):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": text_body}]}}],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": out_tokens,
        },
    }
    return resp


# ---------------------------------------------------------------------------
# 1. Gemini REST Client, JSON parsing, SHA-256 disk cache, retries & fallback
# ---------------------------------------------------------------------------


def test_parse_json_response_handles_raw_fenced_and_prose():
    assert parse_json_response('{"ok": true, "n": 2}') == {"ok": True, "n": 2}
    assert parse_json_response('```json\n{"items": [1, 2]}\n```') == {"items": [1, 2]}
    assert parse_json_response('Here is the JSON:\n{"role": "lyric"} trailing') == {"role": "lyric"}
    assert parse_json_response("not valid json at all") is None


def test_resolve_gemini_api_key_priority_and_yaml_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("api_key: 'yaml-secret-key'\n", encoding="utf-8")

    assert resolve_gemini_api_key(config_path=cfg) == "yaml-secret-key"
    monkeypatch.setenv("GOOGLE_API_KEY", "google-env-key")
    assert resolve_gemini_api_key(config_path=cfg) == "google-env-key"
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env-key")
    assert resolve_gemini_api_key(config_path=cfg) == "gemini-env-key"
    assert resolve_gemini_api_key("explicit-key", config_path=cfg) == "explicit-key"


def test_gemini_client_rest_call_cache_hit_and_retry(tmp_path: Path):
    session = MagicMock()
    # First call hits 429 then succeeds on retry with 200.
    session.post.side_effect = [
        _make_mock_http_response(status_code=429),
        _make_mock_http_response(status_code=200, text_body='{"items": [{"index": 1, "role": "lyric"}]}', prompt_tokens=600, out_tokens=90),
    ]
    sleeps: list[float] = []
    client = GeminiVLMClient(
        api_key="test-key",
        model="gemini-2.5-flash",
        cache_dir=tmp_path / "vlm_cache",
        session=session,
        sleep_fn=sleeps.append,
    )

    r1 = client.generate_json("extract json", b"fake-jpeg-bytes")
    assert r1.ok is True
    assert r1.cached is False
    assert r1.parsed == {"items": [{"index": 1, "role": "lyric"}]}
    assert len(sleeps) == 1
    assert session.post.call_count == 2
    # API key passed in header, never in URL query string
    _, kwargs = session.post.call_args
    assert kwargs["headers"]["x-goog-api-key"] == "test-key"
    assert kwargs["json"]["generationConfig"]["responseMimeType"] == "application/json"

    # Second identical call hits SHA-256 disk cache without HTTP request.
    r2 = client.generate_json("extract json", b"fake-jpeg-bytes")
    assert r2.ok is True
    assert r2.cached is True
    assert r2.parsed == r1.parsed
    assert session.post.call_count == 2
    assert client.telemetry.calls == 1
    assert client.telemetry.cache_hits == 1
    assert client.telemetry.prompt_tokens == 600
    assert client.telemetry.output_tokens == 90
    assert estimate_gemini_cost_usd(600, 90, "gemini-2.5-flash") > 0.0


def test_gemini_client_missing_key_and_dry_run_graceful_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    c_nokey = GeminiVLMClient(cache_dir=tmp_path / "c1", config_file_path=tmp_path / "nonexistent.yaml")
    assert not c_nokey.has_api_key
    r_nokey = c_nokey.generate_json("prompt", b"img")
    assert r_nokey.ok is False
    assert r_nokey.error == "missing_api_key"

    c_dry = GeminiVLMClient(cache_dir=tmp_path / "c2", dry_run=True, config_file_path=tmp_path / "nonexistent.yaml")
    r_dry = c_dry.generate_json("prompt", b"img12345")
    assert r_dry.ok is False
    assert r_dry.error == "dry_run"
    assert c_dry.telemetry.image_bytes_sent == 8


# ---------------------------------------------------------------------------
# 2. Stage 2A — Contact-sheet generation & semantic layout role filtering
# ---------------------------------------------------------------------------


def test_contact_sheet_generation_geometry_cells_and_jpeg(tmp_path: Path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frame_index = []
    for i in range(40):
        rel = f"frames/frame_{i + 1:06d}.jpg"
        img = _make_synthetic_frame(640, 360, f"LINE {i}", y=300)
        cv2.imwrite(str(tmp_path / rel), img)
        frame_index.append({"frame_id": i, "timestamp_ms": i * 3500, "image_path": rel})
    (tmp_path / "frame_index.json").write_text(json.dumps(frame_index), encoding="utf-8")

    tracks = [
        {
            "track_id": 1,
            "start_ms": 0,
            "end_ms": 10000,
            "decision": "reject",
            "features": {"layer_id": 1, "layer_kind": "overlay"},
            "occurrences": [{"frame_id": 0}, {"frame_id": 1}, {"frame_id": 2}],
        },
        {
            "track_id": 2,
            "start_ms": 14000,
            "end_ms": 90000,
            "decision": "accept",
            "features": {"layer_id": 2, "layer_kind": "lyric"},
            "occurrences": [{"frame_id": f} for f in range(4, 30)],
        },
    ]

    cells = select_contact_sheet_frames(frame_index, tracks, target_count=16, min_count=12)
    assert len(cells) == 16
    assert cells[0].index == 1
    assert cells[-1].index == 16
    assert cells[0].section == "intro"
    assert cells[-1].section == "outro"
    assert format_timestamp_label(35300) == "00:35.3"

    cfg = VLMHybridConfig(contact_sheet_width=1600, contact_sheet_height=900)
    sheet = build_contact_sheet(tmp_path, tracks, config=cfg)
    assert sheet is not None
    assert sheet.grid == (4, 4)
    assert len(sheet.cells) == 16
    assert sheet.jpeg_bytes[:2] == b"\xff\xd8"  # valid JPEG SOI marker
    assert 1500 <= sheet.width <= 1610
    assert 850 <= sheet.height <= 910


def test_apply_contact_sheet_profile_rejects_watermark_and_supports_review_lyric():
    profile = ContactSheetProfile(
        ok=True,
        confidence=0.92,
        lyric_layers=[
            {"description": "bottom white", "y_region": [0.78, 0.92], "languages": ["en"], "is_dual_vocal": False}
        ],
        non_lyric_patterns=[
            {
                "role": "watermark",
                "text_pattern": "CREDIT(S)",
                "y_region": [0.0, 0.10],
                "x_region": [0.70, 0.95],
                "description": "top right static credit header",
            }
        ],
    )
    tracks = [
        {
            "track_id": 10,
            "label": "lyric",
            "decision": "review",
            "bbox": [950, 20, 1180, 60],
            "features": {"dominant_text": "CREDIT(S)", "layer_kind": "sparse", "mean_centroid": [0.83, 0.05]},
            "qa_flags": [],
        },
        {
            "track_id": 11,
            "label": "lyric",
            "decision": "review",
            "bbox": [300, 580, 980, 640],
            "features": {"dominant_text": "Hold on to the light", "layer_kind": "sparse", "mean_centroid": [0.50, 0.85]},
            "qa_flags": [],
        },
    ]

    stats = apply_contact_sheet_profile_to_tracks(tracks, profile, frame_width=1280, frame_height=720)
    assert stats["n_non_lyric_rejected"] == 1
    assert stats["n_lyric_supported"] == 1
    assert tracks[0]["decision"] == "reject"
    assert tracks[0]["label"] == "non_lyric"
    assert "vlm_non_lyric_match" in tracks[0]["qa_flags"]
    assert "vlm_lyric_layer_support" in tracks[1]["qa_flags"]


# ---------------------------------------------------------------------------
# 3. Stage 2B — Candidate selection, native strip stitching & OCRAssistor guard
# ---------------------------------------------------------------------------


def test_select_vlm_candidate_tracks_gates_clean_and_overlay_and_bounds_budget():
    tracks = [
        # Clean high-conf accepted lyric -> MUST NOT be selected
        {
            "track_id": 1,
            "decision": "accept",
            "label": "lyric",
            "bbox": [100, 600, 900, 650],
            "features": {"dominant_text": "Clean accepted lyric", "avg_confidence": 0.97, "layer_kind": "lyric", "lang": "en"},
            "qa_flags": ["lyric_layer_member"],
        },
        # Hard-rejected static overlay -> MUST NOT be selected
        {
            "track_id": 2,
            "decision": "reject",
            "label": "non_lyric",
            "bbox": [10, 10, 180, 50],
            "features": {"dominant_text": "ChannelLogo", "avg_confidence": 0.65, "layer_kind": "overlay", "lang": "en"},
            "qa_flags": ["static_overlay_layer"],
        },
        # Ambiguous review track -> MUST be selected
        {
            "track_id": 3,
            "decision": "review",
            "label": "non_lyric",
            "bbox": [200, 550, 800, 600],
            "features": {"dominant_text": "原作 志倉千代丸", "avg_confidence": 0.96, "layer_kind": "sparse", "lang": "ja"},
            "qa_flags": ["needs_human_audit"],
        },
        # Low-conf stylized track -> MUST be selected
        {
            "track_id": 4,
            "decision": "accept",
            "label": "lyric",
            "bbox": [200, 620, 850, 670],
            "features": {"dominant_text": "S3nb0nzakura", "avg_confidence": 0.62, "layer_kind": "lyric", "lang": "ja-Latn"},
            "qa_flags": [],
        },
        # Broken Vietnamese diacritic track -> MUST be selected
        {
            "track_id": 5,
            "decision": "accept",
            "label": "lyric",
            "bbox": [200, 650, 950, 700],
            "features": {"dominant_text": "Hòa vào co'n mua chiu", "avg_confidence": 0.94, "layer_kind": "lyric", "lang": "vi"},
            "qa_flags": [],
        },
    ]

    cands = select_vlm_candidate_tracks(tracks)
    selected_ids = {c.track_id for c in cands}
    assert selected_ids == {3, 4, 5}
    assert 1 not in selected_ids
    assert 2 not in selected_ids

    # Verify strict call budget cap
    capped = select_vlm_candidate_tracks(tracks, config=VLMHybridConfig(candidate_max_tracks_per_video=2))
    assert len(capped) == 2


def test_native_strip_crop_padding_upscale_and_vertical_stitching():
    frame = _make_synthetic_frame(1280, 720, "Khoang khac", y=620)
    # Small 24px-tall box -> must pad asymmetrically (extra top for diacritics) and upscale >= 48px
    crop = crop_native_strip(frame, [150, 595, 500, 619])
    assert crop is not None
    ch, cw = crop.shape[:2]
    assert ch >= 48
    assert cw > 350  # preserved width + horizontal padding

    c1 = StripCandidate(track_id=1, track_index=0, reason_tags=["low_ocr_conf"], ctc_text="a", ctc_confidence=0.6, lang="vi", bbox=[150, 595, 500, 619])
    c2 = StripCandidate(track_id=2, track_index=1, reason_tags=["decision_review"], ctc_text="b", ctc_confidence=0.9, lang="ja", bbox=[150, 595, 700, 645])
    crop2 = crop_native_strip(frame, [150, 595, 700, 645])
    assert crop2 is not None

    items = [
        StripBatchItem(index=1, candidate=c1, frame_id=10, timestamp_ms=10000, crop_bbox=c1.bbox, crop_bgr=crop, sharpness=50.0),
        StripBatchItem(index=2, candidate=c2, frame_id=20, timestamp_ms=20000, crop_bbox=c2.bbox, crop_bgr=crop2, sharpness=60.0),
    ]
    batch = stitch_vertical_strip_batch(items, batch_index=1)
    assert batch is not None
    assert batch.jpeg_bytes[:2] == b"\xff\xd8"
    assert batch.height > crop.shape[0] + crop2.shape[0]
    assert batch.width >= max(crop.shape[1], crop2.shape[1]) + 64


def test_ocr_assistor_hallucination_guard_blocks_expansion_and_accepts_stylized_repair():
    # Case 1: High-conf CTC (0.94) + memorized lyric completion (>2x expansion) -> REJECTED & guarded!
    g_expand = apply_ctc_hallucination_guard(
        ctc_text="Senbonzakura",
        ctc_confidence=0.94,
        vlm_text="Senbonzakura yoru ni magire kimi no koe mo todokanai yo",
        vlm_confidence=0.98,
        crop_width=320,
        crop_height=60,
        lang="ja-Latn",
    )
    assert g_expand.accepted is False
    assert g_expand.final_text == "Senbonzakura"
    assert g_expand.qa_flag == "vlm_hallucination_guarded"

    # Case 2: High-conf CTC (0.91) + radically divergent rewrite (sim < 0.35) -> REJECTED & guarded!
    g_div = apply_ctc_hallucination_guard(
        ctc_text="Hold my hand tonight",
        ctc_confidence=0.91,
        vlm_text="Whispering cherry blossoms",
        vlm_confidence=0.95,
        crop_width=400,
        crop_height=56,
        lang="en",
    )
    assert g_div.accepted is False
    assert g_div.final_text == "Hold my hand tonight"
    assert g_div.qa_flag == "vlm_hallucination_guarded"

    # Case 3: Low-conf stylized CTC (0.61) + plausible VLM repair -> ACCEPTED!
    g_low = apply_ctc_hallucination_guard(
        ctc_text="K0n0 0m01 w@",
        ctc_confidence=0.61,
        vlm_text="Kono omoi wa",
        vlm_confidence=0.93,
        crop_width=340,
        crop_height=56,
        lang="ja-Latn",
    )
    assert g_low.accepted is True
    assert g_low.final_text == "Kono omoi wa"
    assert g_low.qa_flag == ""

    # Case 4: Vietnamese diacritic repair on high-conf CTC (folded similarity high) -> ACCEPTED!
    g_vi = apply_ctc_hallucination_guard(
        ctc_text="Hòa vào co'n mua chiu",
        ctc_confidence=0.93,
        vlm_text="Hòa vào cơn mưa chiều",
        vlm_confidence=0.96,
        crop_width=520,
        crop_height=58,
        lang="vi",
    )
    assert g_vi.accepted is True
    assert g_vi.final_text == "Hòa vào cơn mưa chiều"


# ---------------------------------------------------------------------------
# 4. End-to-End build_lrc_from_artifacts(..., use_vlm_hybrid=True)
# ---------------------------------------------------------------------------


def test_build_lrc_from_artifacts_vlm_hybrid_end_to_end(tmp_path: Path):
    art_dir = tmp_path / "art"
    frames_dir = art_dir / "frames"
    frames_dir.mkdir(parents=True)

    frame_index = []
    for i in range(16):
        rel = f"frames/frame_{i + 1:06d}.jpg"
        cv2.imwrite(str(art_dir / rel), _make_synthetic_frame(1280, 720, f"LYRIC FRAME {i}", y=620))
        frame_index.append({"frame_id": i, "timestamp_ms": i * 4000, "image_path": rel})
    (art_dir / "frame_index.json").write_text(json.dumps(frame_index), encoding="utf-8")

    manifest = {
        "video_id": "vlm_e2e_test",
        "probe": {"width": 1280, "height": 720, "duration": 64.0},
        "config": {"sample_fps": 1.0},
        "metadata": {"title": "Test Song", "artist": "Test Artist", "channel": "TestCh"},
    }
    (art_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Build 6 tracks:
    # - 1..4: clean high-conf lyric layer (never sent to Stage 2B)
    # - 5: review credit ("Director: Jane Doe") -> rejected by Stage 2B role="credit"
    # - 6: low-conf stylized Vietnamese review lyric -> rescued & repaired by Stage 2B
    # - 7: high-conf broken-diacritic lyric where VLM hallucinates >2x -> guarded by OCRAssistor!
    tracks: list[dict[str, Any]] = []
    for idx, line in enumerate(
        ["Ánh nắng chiều tà", "Gió khẽ lay hàng cây", "Kỷ niệm xưa còn đây", "Chờ em nơi cuối phố"],
        start=1,
    ):
        t0 = idx * 8000
        tracks.append({
            "track_id": idx,
            "start_ms": t0,
            "end_ms": t0 + 4000,
            "bbox": [240, 580, 1040, 640],
            "label": "lyric",
            "decision": "accept",
            "confidence": 0.96,
            "qa_flags": ["lyric_layer_member"],
            "features": {
                "dominant_text": line,
                "avg_confidence": 0.96,
                "mean_centroid": [0.5, 0.85],
                "layer_id": 1,
                "layer_kind": "lyric",
                "lang": "vi",
                "line_lang": "vi",
            },
            "segments": [{"segment_id": 0, "start_ms": t0, "end_ms": t0 + 4000, "text": line, "confidence": 0.96}],
            "occurrences": [{"frame_id": idx * 2, "timestamp_ms": t0, "bbox": [240, 580, 1040, 640], "text_norm": line, "confidence": 0.96}],
        })

    # Track 5: ambiguous review credit
    tracks.append({
        "track_id": 5,
        "start_ms": 2000,
        "end_ms": 5000,
        "bbox": [40, 60, 420, 110],
        "label": "non_lyric",
        "decision": "review",
        "confidence": 0.95,
        "qa_flags": ["needs_human_audit"],
        "features": {
            "dominant_text": "Illustrator Hanako",
            "avg_confidence": 0.95,
            "mean_centroid": [0.18, 0.12],
            "layer_id": 2,
            "layer_kind": "sparse",
            "lang": "en",
            "line_lang": "en",
        },
        "segments": [{"segment_id": 0, "start_ms": 2000, "end_ms": 5000, "text": "Illustrator Hanako", "confidence": 0.95}],
        "occurrences": [{"frame_id": 1, "timestamp_ms": 2000, "bbox": [40, 60, 420, 110], "text_norm": "Illustrator Hanako", "confidence": 0.95}],
    })

    # Track 6: low-conf stylized Vietnamese review lyric -> VLM repairs & rescues
    tracks.append({
        "track_id": 6,
        "start_ms": 40000,
        "end_ms": 44000,
        "bbox": [240, 580, 1040, 640],
        "label": "non_lyric",
        "decision": "review",
        "confidence": 0.62,
        "qa_flags": ["needs_human_audit"],
        "features": {
            "dominant_text": "Khoang khc anh curoi",
            "avg_confidence": 0.62,
            "mean_centroid": [0.5, 0.85],
            "layer_id": 1,
            "layer_kind": "lyric",
            "lang": "vi",
            "line_lang": "vi",
        },
        "segments": [{"segment_id": 0, "start_ms": 40000, "end_ms": 44000, "text": "Khoang khc anh curoi", "confidence": 0.62}],
        "occurrences": [
            {"frame_id": 10, "timestamp_ms": 40000, "bbox": [240, 580, 1040, 640], "text_norm": "Khoang khc anh curoi", "confidence": 0.62},
            {"frame_id": 11, "timestamp_ms": 42000, "bbox": [240, 580, 1040, 640], "text_norm": "Khoang khc anh curoi", "confidence": 0.62},
        ],
    })

    # Track 7: high-conf broken-diacritic lyric where mocked VLM tries a >2x hallucination -> MUST be guarded!
    tracks.append({
        "track_id": 7,
        "start_ms": 48000,
        "end_ms": 52000,
        "bbox": [240, 580, 700, 640],
        "label": "lyric",
        "decision": "accept",
        "confidence": 0.93,
        "qa_flags": ["lyric_layer_member"],
        "features": {
            "dominant_text": "Hòa vào co'n mua",
            "avg_confidence": 0.93,
            "mean_centroid": [0.5, 0.85],
            "layer_id": 1,
            "layer_kind": "lyric",
            "lang": "vi",
            "line_lang": "vi",
        },
        "segments": [{"segment_id": 0, "start_ms": 48000, "end_ms": 52000, "text": "Hòa vào co'n mua", "confidence": 0.93}],
        "occurrences": [{"frame_id": 12, "timestamp_ms": 48000, "bbox": [240, 580, 700, 640], "text_norm": "Hòa vào co'n mua", "confidence": 0.93}],
    })

    (art_dir / "tracks.json").write_text(json.dumps({"tracks": tracks}), encoding="utf-8")

    # Mock Gemini HTTP session: 1st call = Stage 2A contact sheet, 2nd call = Stage 2B strip batch
    # Candidate sort order by (priority, conf, track_index):
    #   [01] track 6 (priority 0, conf 0.62)
    #   [02] track 5 (priority 0, conf 0.95)
    #   [03] track 7 (priority 1, conf 0.93)
    stage2a_json = json.dumps({
        "lyric_layers": [{"description": "bottom vi", "y_region": [0.78, 0.92], "languages": ["vi"], "is_dual_vocal": False}],
        "non_lyric_patterns": [],
        "confidence": 0.92,
        "notes": "Single Vietnamese subtitle band",
    })
    stage2b_json = json.dumps({
        "items": [
            {"index": 1, "role": "lyric", "text": "Khoảnh khắc anh cười", "lang": "vi", "is_dual_vocal": False, "confidence": 0.95},
            {"index": 2, "role": "credit", "text": "Illustrator Hanako", "lang": "en", "is_dual_vocal": False, "confidence": 0.97},
            {
                "index": 3,
                "role": "lyric",
                "text": "Hòa vào cơn mưa chiều rơi mãi không ngừng trên con đường quen thuộc năm xưa",
                "lang": "vi",
                "is_dual_vocal": False,
                "confidence": 0.96,
            },
        ]
    })

    session = MagicMock()
    session.post.side_effect = [
        _make_mock_http_response(200, stage2a_json, prompt_tokens=1800, out_tokens=160),
        _make_mock_http_response(200, stage2b_json, prompt_tokens=950, out_tokens=190),
    ]
    mock_client = GeminiVLMClient(
        api_key="mock-key",
        cache_dir=tmp_path / "vlm_cache",
        session=session,
    )

    out_lrc = tmp_path / "out.lrc"
    res = build_lrc_from_artifacts(
        art_dir,
        out_lrc,
        use_vlm_hybrid=True,
        vlm_client=mock_client,
        force=True,
    )

    assert session.post.call_count == 2  # 1 contact-sheet call + 1 strip-batch call
    vlm_meta = res["vlm_hybrid"]
    assert vlm_meta["strip_ocr"]["n_candidates_selected"] == 3
    assert vlm_meta["strip_ocr"]["n_roles_rejected"] == 1
    assert vlm_meta["strip_ocr"]["n_review_rescued"] == 1
    assert vlm_meta["strip_ocr"]["n_vlm_repairs_accepted"] == 1
    assert vlm_meta["strip_ocr"]["n_hallucinations_guarded"] == 1

    cues_data = json.loads((tmp_path / "out.cues.json").read_text(encoding="utf-8"))
    cue_texts = [c["text"] for c in cues_data["cues"]]
    # Credit rejected
    assert not any("Illustrator" in t for t in cue_texts)
    # Stylized Vietnamese review lyric rescued and repaired
    assert "Khoảnh khắc anh cười" in cue_texts
    # Hallucinated >2x expansion blocked, CTC preserved, qa_flag emitted
    guarded_cues = [c for c in cues_data["cues"] if "vlm_hallucination_guarded" in (c.get("qa_flags") or [])]
    assert len(guarded_cues) == 1
    assert guarded_cues[0]["text"] == "Hòa vào co'n mua"
