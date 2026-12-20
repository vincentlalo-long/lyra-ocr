#!/usr/bin/env python3
"""Benchmark & evaluation harness for Lyra OCR language identification.

Evaluates line-level and layer-level language ID across:
1. Held-out ``datasets/ocr_benchmark/manifest.jsonl`` splits (stratified_val,
   stratified_test, diagnostic_slice).
2. Curated hard-case slices (short 1-3 word lines, OOD Latin languages + OCR
   gibberish, noisy OCR lines including dropped Vietnamese diacritics and stray
   non-Latin OCR chars, unaccented Vietnamese, and code-switching).
3. Optional large Tatoeba held-out OOD slice (when ``/tmp/lyra_tatoeba`` exists).
4. Layer-level voting / log-prob pooling on the 7 cached real videos in ``outputs/``
   plus ``ocr_benchmark`` grouped by ``(video_id, lang)``.

Usage:
    .venv/bin/python scripts/eval_lang_id.py --engine baseline
    .venv/bin/python scripts/eval_lang_id.py --engine lm --lm-path /tmp/lyra_lang_lm.json.gz
"""

from __future__ import annotations

import argparse
import bz2
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lyra_ocr.lang import detect_line_lang, vote_layer_lang


@dataclass(frozen=True)
class LangSample:
    text: str
    gt_lang: str
    slice_name: str
    note: str = ""


# Curated held-out hard-case test slices (NOT used for training)
HARD_CASES: list[LangSample] = [
    # --- Short 1-3 word lines ---
    LangSample("Take me home", "en", "short_1_3"),
    LangSample("I feel alive", "en", "short_1_3"),
    LangSample("Don't let go", "en", "short_1_3"),
    LangSample("Good night", "en", "short_1_3"),
    LangSample("Right now", "en", "short_1_3"),
    LangSample("kimi no na", "ja-Latn", "short_1_3"),
    LangSample("ai shiteru", "ja-Latn", "short_1_3"),
    LangSample("arigatou gozaimasu", "ja-Latn", "short_1_3"),
    LangSample("nakanu you ni", "ja-Latn", "short_1_3"),
    LangSample("sayonara mata ne", "ja-Latn", "short_1_3"),
    LangSample("mi corazón", "es", "short_1_3"),
    LangSample("para siempre", "es", "short_1_3"),
    LangSample("sin ti", "es", "short_1_3"),
    LangSample("te quiero mucho", "es", "short_1_3"),
    LangSample("noche oscura", "es", "short_1_3"),
    LangSample("Đường về nhà", "vi", "short_1_3"),
    LangSample("Yêu em nhiều", "vi", "short_1_3"),
    LangSample("Mãi bên nhau", "vi", "short_1_3"),
    LangSample("Không thể quên", "vi", "short_1_3"),
    LangSample("Em ơi đừng", "vi", "short_1_3"),
    LangSample("Mahal kita", "und-Latn", "short_1_3", "tl"),
    LangSample("Terima kasih", "und-Latn", "short_1_3", "id"),
    LangSample("Je t'aime", "und-Latn", "short_1_3", "fr"),
    LangSample("Ich liebe dich", "und-Latn", "short_1_3", "de"),
    LangSample("Ti amo", "und-Latn", "short_1_3", "it"),
    # --- OOD Latin controls (must NOT be classified as en/es/vi/ja-Latn) ---
    LangSample("Palayo sa mundo nang hindi nalalaman", "und-Latn", "ood_latin", "tl"),
    LangSample("Sana ay hindi ka na mawala sa piling ko", "und-Latn", "ood_latin", "tl"),
    LangSample("Aku ingin selalu bersama kamu di sini", "und-Latn", "ood_latin", "id"),
    LangSample("Jangan pernah menyerah menghadapi semua rintangan", "und-Latn", "ood_latin", "id"),
    LangSample("C'est à moi que tu penses cette nuit", "und-Latn", "ood_latin", "fr"),
    LangSample("Sous le ciel de Paris s'envole une chanson", "und-Latn", "ood_latin", "fr"),
    LangSample("Amélie et déjà vu dans la rue", "und-Latn", "ood_latin", "fr"),
    LangSample("Ich kann nicht schlafen wenn du nicht da bist", "und-Latn", "ood_latin", "de"),
    LangSample("Wir gehen zusammen durch die dunkle Nacht", "und-Latn", "ood_latin", "de"),
    LangSample("Ti amo per sempre nel profondo del cuore", "und-Latn", "ood_latin", "it"),
    LangSample("Nel blu dipinto di blu felice di stare lassù", "und-Latn", "ood_latin", "it"),
    LangSample("Nie mogę przestać o tobie myśleć każdej nocy", "und-Latn", "ood_latin", "pl"),
    LangSample("Minä rakastan sinua nyt ja ikuisesti", "und-Latn", "ood_latin", "fi"),
    LangSample("Szeretlek téged mindörökké az életemben", "und-Latn", "ood_latin", "hu"),
    LangSample("xqzv plmkr bndfgh wqztx", "und-Latn", "ood_latin", "gibberish"),
    LangSample("kzxq prtvl mnbgf", "und-Latn", "ood_latin", "gibberish"),
    # --- Noisy OCR lines ---
    LangSample("Nhūng mánh ghép thi gian vn đa", "vi", "ocr_noisy", "vi_dropped_diacritics"),
    LangSample("Còn em thì vn đang kim tim nhn", "vi", "ocr_noisy", "vi_dropped_diacritics"),
    LangSample("Thòi gian trōi qua, em hote ta", "vi", "ocr_noisy", "vi_dropped_diacritics"),
    LangSample("Rng. Đn khi nào em mi nhn đuc", "vi", "ocr_noisy", "vi_dropped_diacritics"),
    LangSample("ille kcko ni nal kaze wo kanjite", "ja-Latn", "ocr_noisy", "romaji_confusables"),
    LangSample("walashi no kolae wo kikoe nal yo", "ja-Latn", "ocr_noisy", "romaji_confusables"),
    LangSample("fte omoetara karuku nareru no kana", "ja-Latn", "ocr_noisy", "romaji_ocr_typo"),
    LangSample("Nai chau boku o kākusu tame ni warau", "ja-Latn", "ocr_noisy", "romaji_macron"),
    LangSample("I walk in like thurder through the nigt", "en", "ocr_noisy", "en_ocr_typo"),
    LangSample("Castle in the sky あ", "en", "ocr_noisy", "stray_kana_in_en"),
    LangSample("Never gonna give you up 漢", "en", "ocr_noisy", "stray_cjk_in_en"),
    LangSample("Aumque llore ya nada volvera a ser como antes", "es", "ocr_noisy", "es_noaccent_typo"),
    LangSample("Đường về nhà là vào tim ta の", "vi", "ocr_noisy", "stray_kana_in_vi"),
    LangSample("我爱你永远不变 l", "zh", "ocr_noisy", "stray_latin_in_zh"),
    # --- Unaccented Vietnamese ---
    LangSample("Nhung ngay thang khong co anh trong tim", "vi", "vi_noaccent"),
    LangSample("Duong ve nha la vao tim ta du nang mua", "vi", "vi_noaccent"),
    LangSample("Em van ngoi day cho doi mot nguoi khong quay lai", "vi", "vi_noaccent"),
    LangSample("Chang con gi de noi khi tinh yeu da phai nhat", "vi", "vi_noaccent"),
    LangSample("Minh thuong nhau tu nhung ngay mua ha", "vi", "vi_noaccent"),
    LangSample("Khong the tin duoc chung ta da xa nhau", "vi", "vi_noaccent"),
    # --- Code-switching (must NOT trigger confident English SymSpell) ---
    LangSample("I miss kimi no koe tonight", "und-Latn", "code_switching"),
    LangSample("Believe in starlight unmei sae uchinuite", "ja-Latn", "code_switching"),
    LangSample("Baby por siempre contigo en mi mente", "es", "code_switching"),
    LangSample("Please don't leave anh mot minh dem nay", "und-Latn", "code_switching"),
]


def load_ocr_benchmark_samples(manifest_path: Path) -> list[LangSample]:
    samples: list[LangSample] = []
    if not manifest_path.is_file():
        return samples
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        gt_text = str(row.get("gt_text", "")).strip()
        gt_lang = str(row.get("lang", "")).strip()
        split = str(row.get("split", "unknown")).strip()
        if gt_text and gt_lang:
            samples.append(LangSample(text=gt_text, gt_lang=gt_lang, slice_name=split, note=row.get("video_id", "")))
    return samples


def load_tatoeba_ood_samples(tatoeba_dir: Path, per_lang: int = 100) -> list[LangSample]:
    """Load held-out OOD Latin sentences from Tatoeba (tgl, ind, fra, ita, pol)."""
    samples: list[LangSample] = []
    for code in ("tgl", "ind", "fra", "ita", "pol"):
        archive = tatoeba_dir / f"{code}_sentences.tsv.bz2"
        if not archive.is_file():
            continue
        taken = 0
        with bz2.open(archive, "rt", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                # Deterministic stride to sample diverse sentences
                if idx % 7 != 0:
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                txt = parts[2].strip()
                words = txt.split()
                if not (3 <= len(words) <= 14) or len(txt) < 12:
                    continue
                samples.append(LangSample(text=txt, gt_lang="und-Latn", slice_name="tatoeba_ood", note=code))
                taken += 1
                if taken >= per_lang:
                    break
    return samples


def load_real_video_layers(outputs_dir: Path) -> list[dict[str, Any]]:
    """Build layer-level test cases from real cached videos in outputs/."""
    # Ground-truth layer languages observed directly on the 7 cached outputs
    # Identified by video folder prefix + dominant layer characteristics (not fragile layer_id).
    layer_cases: list[dict[str, Any]] = []
    if not outputs_dir.is_dir():
        return layer_cases

    # Also group held-out ocr_benchmark manifest splits (excluding stratified_val used for calibration)
    manifest = REPO_ROOT / "datasets" / "ocr_benchmark" / "manifest.jsonl"
    if manifest.is_file():
        grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("split") == "stratified_val":
                continue
            grouped[(row["video_id"], row["lang"])].append(row["gt_text"])
        for (vid, lang), texts in sorted(grouped.items()):
            if len(texts) >= 4:
                layer_cases.append({"name": f"bench:{vid}:{lang}", "gt_lang": lang, "texts": texts})

    # Real noisy OCR layers from Tada Koe Hitotsu (ja, ja-Latn, vi with dropped diacritics)
    tada_tracks = (
        outputs_dir
        / "Vietsub+Romaji_Thanh_am_Tada_Koe_Hitotsu_-_Rokudenashi [fso_Z4Rg_0U]"
        / "tracks.json"
    )
    if tada_tracks.is_file():
        data = json.loads(tada_tracks.read_text(encoding="utf-8"))
        by_lid: dict[Any, list[str]] = defaultdict(list)
        for tr in data.get("tracks", []):
            lid = (tr.get("features") or {}).get("layer_id")
            txt = (tr.get("features") or {}).get("dominant_text", "")
            if lid in (9, 11, 12) and txt:
                by_lid[lid].append(txt)
        expected = {9: "ja", 11: "ja-Latn", 12: "vi"}
        for lid, gt_lang in expected.items():
            if by_lid.get(lid):
                layer_cases.append({"name": f"real_ocr:TadaKoe:L{lid}", "gt_lang": gt_lang, "texts": by_lid[lid]})

    # Real noisy OCR layers from Senbonzakura (ja, en, ja-Latn)
    senbon_tracks = (
        outputs_dir
        / "1080P_Full_Senbonzakura_One_Thousand_Cherry_Trees-_Hatsune_Miku_DIVA_English_Romaji [Mqps4anhz0Q]"
        / "tracks.json"
    )
    if senbon_tracks.is_file():
        data = json.loads(senbon_tracks.read_text(encoding="utf-8"))
        by_lid = defaultdict(list)
        for tr in data.get("tracks", []):
            lid = (tr.get("features") or {}).get("layer_id")
            txt = (tr.get("features") or {}).get("dominant_text", "")
            if lid in (1, 24, 26) and txt:
                by_lid[lid].append(txt)
        for lid, gt_lang in {1: "ja", 24: "en", 26: "ja-Latn"}.items():
            if by_lid.get(lid):
                layer_cases.append({"name": f"real_ocr:Senbon:L{lid}", "gt_lang": gt_lang, "texts": by_lid[lid]})

    return layer_cases


def macro_f1(y_true: list[str], y_pred: list[str]) -> tuple[float, dict[str, dict[str, float]]]:
    labels = sorted(set(y_true))
    per_label: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp == lbl)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lbl and yp == lbl)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_label[lbl] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "support": tp + fn}
        f1s.append(f1)
    return (sum(f1s) / len(f1s) if f1s else 0.0), per_label


def compute_calibration(
    y_true: list[str],
    probs_list: list[dict[str, float] | None],
    y_pred: list[str],
    n_bins: int = 10,
) -> dict[str, float] | None:
    valid = [(yt, pr, yp) for yt, pr, yp in zip(y_true, probs_list, y_pred) if pr]
    if not valid:
        return None
    brier_sum = 0.0
    confs: list[float] = []
    corrects: list[float] = []
    for yt, pr, yp in valid:
        # Multiclass Brier over reported classes + truth
        classes = set(pr.keys()) | {yt}
        brier_sum += sum((pr.get(c, 0.0) - (1.0 if c == yt else 0.0)) ** 2 for c in classes)
        confs.append(float(pr.get(yp, 0.0)))
        corrects.append(1.0 if yp == yt else 0.0)
    brier = brier_sum / len(valid)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confs) if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)]
        if not idxs:
            continue
        avg_conf = sum(confs[i] for i in idxs) / len(idxs)
        avg_acc = sum(corrects[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / len(valid)) * abs(avg_conf - avg_acc)
    return {"brier": round(brier, 4), "ece": round(ece, 4), "n": len(valid)}


def evaluate_engine(
    name: str,
    predict_line_fn: Callable[[str], tuple[str, dict[str, float] | None]],
    predict_layer_fn: Callable[[list[str]], str],
    samples: list[LangSample],
    layer_cases: list[dict[str, Any]],
) -> dict[str, Any]:
    by_slice: dict[str, list[LangSample]] = defaultdict(list)
    for s in samples:
        by_slice[s.slice_name].append(s)

    latencies_us: list[float] = []
    slice_reports: dict[str, Any] = {}

    for sl_name, sl_samples in by_slice.items():
        y_true: list[str] = []
        y_pred: list[str] = []
        probs_list: list[dict[str, float] | None] = []
        confusions: Counter[tuple[str, str]] = Counter()
        errors: list[dict[str, str]] = []

        for s in sl_samples:
            t0 = time.perf_counter()
            pred_lang, probs = predict_line_fn(s.text)
            latencies_us.append((time.perf_counter() - t0) * 1e6)
            y_true.append(s.gt_lang)
            y_pred.append(pred_lang)
            probs_list.append(probs)
            if pred_lang != s.gt_lang:
                confusions[(s.gt_lang, pred_lang)] += 1
                if len(errors) < 12:
                    errors.append({"gt": s.gt_lang, "pred": pred_lang, "text": s.text[:60], "note": s.note})

        acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / max(1, len(y_true))
        mf1, per_lbl = macro_f1(y_true, y_pred)
        non_en_total = sum(1 for yt in y_true if yt != "en")
        non_en_to_en = sum(1 for yt, yp in zip(y_true, y_pred) if yt != "en" and yp == "en")
        cal = compute_calibration(y_true, probs_list, y_pred)

        slice_reports[sl_name] = {
            "n": len(y_true),
            "accuracy": round(acc, 4),
            "macro_f1": round(mf1, 4),
            "non_en_to_en_rate": round(non_en_to_en / max(1, non_en_total), 4),
            "non_en_to_en_count": f"{non_en_to_en}/{non_en_total}",
            "per_label": per_lbl,
            "top_confusions": {f"{a}->{b}": c for (a, b), c in confusions.most_common(8)},
            "calibration": cal,
            "sample_errors": errors,
        }

    # Layer-level evaluation
    layer_true: list[str] = []
    layer_pred: list[str] = []
    layer_errors: list[dict[str, Any]] = []
    for lc in layer_cases:
        pred = predict_layer_fn(lc["texts"])
        layer_true.append(lc["gt_lang"])
        layer_pred.append(pred)
        if pred != lc["gt_lang"]:
            layer_errors.append({"name": lc["name"], "gt": lc["gt_lang"], "pred": pred, "n": len(lc["texts"])})
    layer_acc = sum(1 for yt, yp in zip(layer_true, layer_pred) if yt == yp) / max(1, len(layer_true))
    layer_mf1, _ = macro_f1(layer_true, layer_pred)

    lat_sorted = sorted(latencies_us)
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else 0.0
    return {
        "engine": name,
        "latency_us": {
            "median": round(statistics.median(lat_sorted), 1) if lat_sorted else 0.0,
            "p95": round(p95, 1),
        },
        "slices": slice_reports,
        "layers": {
            "n": len(layer_true),
            "accuracy": round(layer_acc, 4),
            "macro_f1": round(layer_mf1, 4),
            "errors": layer_errors,
        },
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"\n=== Language ID Evaluation: {report['engine']} ===")
    lat = report["latency_us"]
    print(f"Latency: median={lat['median']} us/line | p95={lat['p95']} us/line")
    print(f"{'Slice':<18} {'N':>5} {'Acc':>7} {'MacF1':>7} {'NonEN->EN':>12} {'Top Confusions'}")
    print("-" * 92)
    for sl, r in report["slices"].items():
        confs = ", ".join(f"{k}:{v}" for k, v in list(r["top_confusions"].items())[:3])
        print(f"{sl:<18} {r['n']:>5} {r['accuracy']*100:>6.1f}% {r['macro_f1']*100:>6.1f}% {r['non_en_to_en_count']:>12}  {confs}")
        if r["calibration"]:
            cal = r["calibration"]
            print(f"  calibration: brier={cal['brier']} ece={cal['ece']}")
    lyr = report["layers"]
    print(f"\nLayer-level ({lyr['n']} layers): Acc={lyr['accuracy']*100:.1f}% | Macro-F1={lyr['macro_f1']*100:.1f}%")
    for err in lyr["errors"]:
        print("  LAYER ERR:", err)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate language ID engines")
    parser.add_argument("--engine", choices=["baseline", "lm"], default="baseline")
    parser.add_argument("--lm-path", type=Path, default=None, help="Path to trained char n-gram LM")
    parser.add_argument("--tatoeba-dir", type=Path, default=Path("/tmp/lyra_tatoeba"))
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--show-errors", action="store_true")
    args = parser.parse_args()

    samples = load_ocr_benchmark_samples(REPO_ROOT / "datasets" / "ocr_benchmark" / "manifest.jsonl")
    samples.extend(HARD_CASES)
    samples.extend(load_tatoeba_ood_samples(args.tatoeba_dir, per_lang=100))
    layer_cases = load_real_video_layers(REPO_ROOT / "outputs")

    if args.engine == "baseline":
        def pred_line(txt: str) -> tuple[str, dict[str, float] | None]:
            return detect_line_lang(txt), None

        def pred_layer(texts: list[str]) -> str:
            return vote_layer_lang([detect_line_lang(t) for t in texts])
    else:
        from lyra_ocr.lang_lm import CharNgramLangModel

        lm_path = args.lm_path or (REPO_ROOT / "src" / "lyra_ocr" / "data" / "lang_ngram_lm.json.gz")
        model = CharNgramLangModel.load(lm_path)

        def pred_line(txt: str) -> tuple[str, dict[str, float] | None]:
            res = model.predict_line(txt)
            return res.lang, res.probs

        def pred_layer(texts: list[str]) -> str:
            return model.predict_layer(texts).lang

    report = evaluate_engine(args.engine, pred_line, pred_layer, samples, layer_cases)
    print_summary(report)
    if args.show_errors:
        print("\n--- Sample Errors ---")
        for sl, r in report["slices"].items():
            if r["sample_errors"]:
                print(f"[{sl}]")
                for e in r["sample_errors"][:6]:
                    print(f"  gt={e['gt']:<8} pred={e['pred']:<8} ({e['note']}) {e['text']!r}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
