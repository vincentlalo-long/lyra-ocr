#!/usr/bin/env python3
"""A/B Benchmark for Branch A (exp/ml-structured) vs Baseline across all 6 videos in outputs/.

Compares:
- use_ml_structured=False (Baseline) vs use_ml_structured=True (Branch A)
- Under BOTH use_online_reference=False AND use_online_reference=True
- Records exact per-language cue counts, parity warnings, HDBSCAN cluster counts vs legacy
  layers, HiGHS Min-Cost Multicut solver ms, and CTC Acoustic LLR discrimination (lyrics vs
  credits/watermarks + Viterbi/Whisper neural alignment timing error).
"""

from __future__ import annotations

import json
import shutil
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from lyra_ocr.audio.asr import _preload_ctranslate2_cuda_libs, load_asr_transcript
from lyra_ocr.audio.ctc_align import (
    MMSFACtcBackend,
    WhisperPosteriorCTCBackend,
    score_cue_with_whisper_neural_align,
)
from lyra_ocr.audio.extract import extract_audio_for_vad_and_asr
from lyra_ocr.audio.vad import compute_vocal_activity_profile
from lyra_ocr.classify import is_credit_or_staff_text
from lyra_ocr.lyric.build import build_lrc_from_artifacts

OUTPUTS_DIR = Path("/home/danglong/projects/lyra-ocr/outputs")


def _legacy_layer_counts(art_dir: Path) -> dict[str, Any]:
    raw = json.loads((art_dir / "tracks.json").read_text(encoding="utf-8"))
    tracks = raw["tracks"] if isinstance(raw, dict) else raw
    by_lid: dict[Any, str] = {}
    for tr in tracks:
        f = tr.get("features") or {}
        lid = f.get("layer_id")
        if lid is not None and lid not in by_lid:
            by_lid[lid] = str(f.get("layer_kind") or "sparse")
    c = Counter(by_lid.values())
    return {
        "total_layers": len(by_lid),
        "lyric_layers": c.get("lyric", 0),
        "overlay_layers": c.get("overlay", 0),
        "sparse_layers": c.get("sparse", 0),
    }


def _extract_parity_warnings(res: dict[str, Any]) -> list[str]:
    return [
        w
        for w in res.get("reference_warnings", [])
        if "mismatch" in w or "missing_parallel" in w
    ]


def _run_ab_for_mode(video_dirs: list[Path], *, use_online_reference: bool) -> list[dict[str, Any]]:
    mode_tag = "online" if use_online_reference else "offline"
    rows: list[dict[str, Any]] = []
    print(f"\n{'=' * 96}")
    print(f"A/B BENCHMARK: use_online_reference={use_online_reference}")
    print(f"{'=' * 96}")

    for idx, art_dir in enumerate(video_dirs):
        legacy_layers = _legacy_layer_counts(art_dir)
        tmp_base = Path(f"/tmp/ab_ml_{mode_tag}_{idx}_base")
        tmp_ml = Path(f"/tmp/ab_ml_{mode_tag}_{idx}_ml")
        tmp_base.mkdir(parents=True, exist_ok=True)
        tmp_ml.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        res_base = build_lrc_from_artifacts(
            art_dir,
            tmp_base / "out.lrc",
            use_online_reference=use_online_reference,
            force=True,
            use_ml_structured=False,
        )
        t_base_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        res_ml = build_lrc_from_artifacts(
            art_dir,
            tmp_ml / "out.lrc",
            use_online_reference=use_online_reference,
            force=True,
            use_ml_structured=True,
        )
        t_ml_ms = (time.perf_counter() - t1) * 1000.0

        base_counts = {l["lang"]: l["n_cues"] for l in res_base.get("layers", [])}
        ml_counts = {l["lang"]: l["n_cues"] for l in res_ml.get("layers", [])}
        base_parity = _extract_parity_warnings(res_base)
        ml_parity = _extract_parity_warnings(res_ml)
        ml_metrics = res_ml.get("ml_structured_metrics", {})

        short_name = art_dir.name[:56]
        print(f"\n[{idx + 1}] {short_name}")
        print(f"  Baseline : counts={base_counts} ref={res_base.get('reference_source')!r} parity={base_parity} ({t_base_ms:.0f}ms)")
        print(f"  Branch A : counts={ml_counts} ref={res_ml.get('reference_source')!r} parity={ml_parity} ({t_ml_ms:.0f}ms)")
        print(
            f"  Layers   : legacy={legacy_layers} vs HDBSCAN={ml_metrics.get('layers')} "
            f"(color_tracks={ml_metrics.get('n_tracks_with_color')})"
        )
        print(f"  Multicut : {ml_metrics.get('multicut')}")
        print(f"  CTC diag : {ml_metrics.get('ctc')}")

        rows.append({
            "video": art_dir.name,
            "mode": mode_tag,
            "base_counts": base_counts,
            "ml_counts": ml_counts,
            "base_parity": base_parity,
            "ml_parity": ml_parity,
            "base_ref": res_base.get("reference_source", ""),
            "ml_ref": res_ml.get("reference_source", ""),
            "legacy_layers": legacy_layers,
            "ml_metrics": ml_metrics,
            "t_base_ms": round(t_base_ms, 1),
            "t_ml_ms": round(t_ml_ms, 1),
        })

    return rows


def _run_ctc_discrimination_benchmark(video_dirs: list[Path]) -> dict[str, Any]:
    """Measure real acoustic LLR discrimination (lyrics vs credits/watermarks) across all 6 videos."""
    print(f"\n{'=' * 96}")
    print("CTC ACOUSTIC LLR DISCRIMINATION BENCHMARK (Lyrics vs Credits/Watermarks on 6 Videos)")
    print(f"{'=' * 96}")
    mms = MMSFACtcBackend()
    print(f"MMS_FA available: {mms.is_available()} ({mms.unavailable_reason()})")

    # Load faster-whisper-small on CUDA once for direct neural Whisper.align check
    whisper_model = None
    try:
        _preload_ctranslate2_cuda_libs()
        from faster_whisper import WhisperModel

        whisper_model = WhisperModel("small", device="cuda", compute_type="float16", local_files_only=True)
        print("Loaded faster-whisper-small (CUDA float16) for direct neural alignment verification.")
    except Exception as exc:
        print(f"Direct neural Whisper.align skipped: {exc}")

    all_lyric_llrs: list[float] = []
    all_credit_llrs: list[float] = []
    all_lyric_svocal: list[float] = []
    all_credit_svocal: list[float] = []
    all_viterbi_errs_ms: list[float] = []

    neural_lyric_lps: list[float] = []
    neural_credit_lps: list[float] = []
    neural_timing_errs_ms: list[float] = []

    per_video: list[dict[str, Any]] = []

    for art_dir in video_dirs:
        manifest = json.loads((art_dir / "manifest.json").read_text(encoding="utf-8"))
        raw_tracks = json.loads((art_dir / "tracks.json").read_text(encoding="utf-8"))
        tracks = raw_tracks["tracks"] if isinstance(raw_tracks, dict) else raw_tracks
        video_path = manifest.get("video_path", "")

        asr_path = art_dir / "asr_transcript.json"
        asr = load_asr_transcript(asr_path) if asr_path.is_file() else None
        vocal_profile = None
        vad_audio = None
        if video_path and Path(video_path).is_file():
            aud_res = extract_audio_for_vad_and_asr(video_path, cache_dir=art_dir)
            vad_audio = aud_res.get("vad_audio")
            vad_src = aud_res.get("vad_source")
            if vad_audio is not None and np.any(vad_audio != 0):
                vocal_profile = compute_vocal_activity_profile(
                    vad_audio, is_isolated_vocals=(vad_src in ("demucs", "midside_hpss"))
                )

        backend = WhisperPosteriorCTCBackend(vocal_profile=vocal_profile, asr_transcript=asr)

        # Pick exported primary-language lyric cues from existing .cues.json
        cues_files = sorted(art_dir.glob("*.cues.json"))
        lyric_samples: list[tuple[str, int, int]] = []
        primary_lang = "ja"
        if cues_files:
            cdata = json.loads(cues_files[0].read_text(encoding="utf-8"))
            primary_lang = str(cdata.get("primary_lang") or "ja")
            for c in cdata.get("cues", []):
                if c.get("lang") == primary_lang and c.get("text"):
                    lyric_samples.append((str(c["text"]), int(c["start_ms"]), int(c["end_ms"])))

        # Pick rejected credit / watermark / overlay tracks from tracks.json
        credit_samples: list[tuple[str, int, int]] = []
        for tr in tracks:
            f = tr.get("features") or {}
            txt = str(f.get("dominant_text") or "").strip()
            if not txt:
                continue
            is_non = tr.get("decision") == "reject" or f.get("layer_kind") == "overlay" or is_credit_or_staff_text(txt)
            if is_non:
                s = int(tr.get("start_ms") or 0)
                e = min(s + 6000, max(s + 1000, int(tr.get("end_ms") or s + 1000)))
                credit_samples.append((txt, s, e))

        v_lyric_llrs: list[float] = []
        v_credit_llrs: list[float] = []
        v_viterbi_errs: list[float] = []

        for txt, s, e in lyric_samples[:25]:
            sc = backend.score_text_window(txt, s, e)
            if np.isfinite(sc.llr_sung):
                v_lyric_llrs.append(sc.llr_sung)
                all_lyric_llrs.append(sc.llr_sung)
                all_lyric_svocal.append(sc.s_vocal)
            if sc.aligned_start_ms is not None:
                err = abs(sc.aligned_start_ms - s)
                v_viterbi_errs.append(err)
                all_viterbi_errs_ms.append(err)

        for txt, s, e in credit_samples[:25]:
            sc = backend.score_text_window(txt, s, e)
            if np.isfinite(sc.llr_sung):
                v_credit_llrs.append(sc.llr_sung)
                all_credit_llrs.append(sc.llr_sung)
                all_credit_svocal.append(sc.s_vocal)

        # Sample up to 6 lyrics and 6 credits per video for direct neural Whisper.align on GPU
        v_n_lyric: list[float] = []
        v_n_credit: list[float] = []
        if whisper_model is not None and vad_audio is not None:
            wlang = primary_lang.split("-")[0] if primary_lang else "ja"
            for txt, s, e in lyric_samples[:6]:
                nr = score_cue_with_whisper_neural_align(whisper_model, vad_audio, txt, s, e, language=wlang)
                if np.isfinite(nr["mean_log_prob"]):
                    v_n_lyric.append(nr["mean_log_prob"])
                    neural_lyric_lps.append(nr["mean_log_prob"])
                if nr["aligned_start_ms"] is not None:
                    neural_timing_errs_ms.append(abs(nr["aligned_start_ms"] - s))
            for txt, s, e in credit_samples[:6]:
                nr = score_cue_with_whisper_neural_align(whisper_model, vad_audio, txt, s, e, language=wlang)
                if np.isfinite(nr["mean_log_prob"]):
                    v_n_credit.append(nr["mean_log_prob"])
                    neural_credit_lps.append(nr["mean_log_prob"])

        m_l = round(statistics.mean(v_lyric_llrs), 3) if v_lyric_llrs else None
        m_c = round(statistics.mean(v_credit_llrs), 3) if v_credit_llrs else None
        med_err = round(statistics.median(v_viterbi_errs), 1) if v_viterbi_errs else None
        n_l = round(statistics.mean(v_n_lyric), 3) if v_n_lyric else None
        n_c = round(statistics.mean(v_n_credit), 3) if v_n_credit else None
        print(
            f"  {art_dir.name[:48]:48s} | CTC LLR lyric={m_l} vs credit={m_c} "
            f"| Viterbi med_err={med_err}ms | WhisperAlign lp lyric={n_l} vs credit={n_c}"
        )
        per_video.append({
            "video": art_dir.name,
            "ctc_lyric_llr": m_l,
            "ctc_credit_llr": m_c,
            "viterbi_med_err_ms": med_err,
            "neural_lyric_lp": n_l,
            "neural_credit_lp": n_c,
        })

    # Compute ROC-AUC cleanly in pure Python/NumPy
    def _roc_auc(pos: list[float], neg: list[float]) -> float | None:
        if not pos or not neg:
            return None
        wins = 0.0
        for p in pos:
            for n in neg:
                if p > n:
                    wins += 1.0
                elif p == n:
                    wins += 0.5
        return round(wins / (len(pos) * len(neg)), 4)

    summary = {
        "mms_fa_available": mms.is_available(),
        "ctc_n_lyrics": len(all_lyric_llrs),
        "ctc_n_credits": len(all_credit_llrs),
        "ctc_lyric_mean_llr": round(statistics.mean(all_lyric_llrs), 4) if all_lyric_llrs else None,
        "ctc_credit_mean_llr": round(statistics.mean(all_credit_llrs), 4) if all_credit_llrs else None,
        "ctc_lyric_mean_svocal": round(statistics.mean(all_lyric_svocal), 4) if all_lyric_svocal else None,
        "ctc_credit_mean_svocal": round(statistics.mean(all_credit_svocal), 4) if all_credit_svocal else None,
        "ctc_llr_roc_auc": _roc_auc(all_lyric_llrs, all_credit_llrs),
        "viterbi_median_start_err_ms": round(statistics.median(all_viterbi_errs_ms), 1) if all_viterbi_errs_ms else None,
        "neural_align_n_lyrics": len(neural_lyric_lps),
        "neural_align_n_credits": len(neural_credit_lps),
        "neural_lyric_mean_lp": round(statistics.mean(neural_lyric_lps), 4) if neural_lyric_lps else None,
        "neural_credit_mean_lp": round(statistics.mean(neural_credit_lps), 4) if neural_credit_lps else None,
        "neural_lp_roc_auc": _roc_auc(neural_lyric_lps, neural_credit_lps),
        "neural_median_start_err_ms": round(statistics.median(neural_timing_errs_ms), 1) if neural_timing_errs_ms else None,
        "per_video": per_video,
    }
    print(f"\nCTC Summary: {json.dumps({k: v for k, v in summary.items() if k != 'per_video'}, indent=2)}")
    return summary


def main() -> None:
    video_dirs = sorted(p for p in OUTPUTS_DIR.iterdir() if (p / "tracks.json").is_file())
    if not video_dirs:
        raise SystemExit(f"No output video directories found under {OUTPUTS_DIR}")

    try:
        offline_rows = _run_ab_for_mode(video_dirs, use_online_reference=False)
        online_rows = _run_ab_for_mode(video_dirs, use_online_reference=True)
        ctc_summary = _run_ctc_discrimination_benchmark(video_dirs)
        print("\n=== AGGREGATE TIMING SUMMARY ===")
        for label, rows in (("Offline", offline_rows), ("Online", online_rows)):
            tot_solver = sum(r["ml_metrics"].get("multicut", {}).get("solver_time_ms", 0.0) for r in rows)
            tot_ilps = sum(r["ml_metrics"].get("multicut", {}).get("n_ilp_solves", 0) for r in rows)
            tot_base_par = sum(len(r["base_parity"]) for r in rows)
            tot_ml_par = sum(len(r["ml_parity"]) for r in rows)
            print(
                f"  {label:7s}: base_parity_warns={tot_base_par}, ml_parity_warns={tot_ml_par}, "
                f"multicut_ilp_solves={tot_ilps}, multicut_solver_ms={tot_solver:.2f}ms"
            )
    finally:
        for tmp in Path("/tmp").glob("ab_ml_*"):
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
