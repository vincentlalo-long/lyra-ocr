#!/usr/bin/env python3
"""Offline trainer & val-only calibrator for Lyra OCR's character 1-4 gram LM.

Trains an Interpolated Witten-Bell character 1-4 gram language model on balanced
open-license Tatoeba sentences (``eng``, ``spa``, ``vie``, ``jpn`` -> Romaji)
stored outside git (default ``/tmp/lyra_tatoeba``).

Strict anti-leakage policy:
- Training uses ONLY Tatoeba sentences (never ``datasets/ocr_benchmark`` or ``outputs/``).
- Calibration (temperature, per-language ``tau_bpc(L)``, ``tau_margin``) uses ONLY
  ``datasets/ocr_benchmark/manifest.jsonl`` split ``stratified_val`` + a disjoint
  Tatoeba validation slice (never ``stratified_test``, ``diagnostic_slice``, or ``tatoeba_ood``).

Usage:
    .venv/bin/python scripts/train_lang_lm.py \
        --tatoeba-dir /tmp/lyra_tatoeba \
        --out src/lyra_ocr/data/lang_ngram_lm.json.gz
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import json
import math
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lyra_ocr.lang_lm import (
    CharNgramLangModel,
    TARGET_LATIN_LANGS,
    _SubNgramLM,
    normalize_latin_for_lm,
)


def strip_diacritics_vi(text: str) -> str:
    """Strip Vietnamese diacritics cleanly (including đ -> d) for unaccented VI training."""
    t = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", t)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def strip_diacritics_es(text: str) -> str:
    """Strip acute/diaeresis accents on Spanish vowels while keeping ñ."""
    repl = str.maketrans("áéíóúüÁÉÍÓÚÜ", "aeiouuAEIOUU")
    return text.translate(repl)


def load_tatoeba_sentences(
    archive: Path,
    *,
    max_sentences: int = 40000,
    min_words: int = 2,
    max_words: int = 24,
    seed: int = 42,
    skip_mod: tuple[int, int] | None = None,
) -> list[str]:
    """Read filtered sentences from a Tatoeba ``*_sentences.tsv.bz2`` archive.

    ``skip_mod=(mod, rem)`` skips lines where ``idx % mod == rem`` so calibration
    or OOD eval slices stay strictly disjoint from training.
    """
    rows: list[str] = []
    with bz2.open(archive, "rt", encoding="utf-8", errors="replace") as fh:
        for idx, line in enumerate(fh):
            if skip_mod is not None and (idx % skip_mod[0] == skip_mod[1]):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            txt = parts[2].strip()
            if not txt:
                continue
            if min_words > 1:
                wc = len(txt.split())
                if wc < min_words or wc > max_words:
                    continue
            elif len(txt) < 4 or len(txt) > 120:
                continue
            rows.append(txt)
    rng = random.Random(seed)
    if len(rows) > max_sentences:
        rng.shuffle(rows)
        rows = rows[:max_sentences]
    return rows


def romanize_japanese_corpus(jpn_sentences: list[str], *, seed: int = 42) -> list[str]:
    """Convert Japanese Tatoeba sentences to diverse Romaji (Hepburn + common variants)."""
    import pykakasi

    kks = pykakasi.kakasi()
    rng = random.Random(seed)
    romaji_lines: list[str] = []

    for sent in jpn_sentences:
        items = kks.convert(sent)
        tokens: list[str] = []
        for idx, it in enumerate(items):
            orig = it.get("orig", "")
            hep = (it.get("hepburn") or "").strip().lower()
            kun = (it.get("kunrei") or "").strip().lower()
            if not hep:
                continue
            # Particle normalization: は -> wa, へ -> e, を -> o / wo
            if orig == "は" and idx > 0:
                tok = "wa"
            elif orig == "へ" and idx > 0:
                tok = "e"
            elif orig == "を":
                tok = "wo" if rng.random() < 0.45 else "o"
            else:
                # Mix Hepburn (85%) with occasional Kunrei / long-vowel variations (15%)
                if kun and kun != hep and rng.random() < 0.10:
                    tok = kun
                else:
                    tok = hep
                # Common lyric long-vowel spellings: ou <-> o <-> ō, uu <-> u <-> ū
                r = rng.random()
                if r < 0.25:
                    tok = tok.replace("ou", "o").replace("uu", "u")
                elif r < 0.35:
                    tok = tok.replace("ou", "ō").replace("uu", "ū")
            tok = re.sub(r"[^a-zāīūēōâîûêô']+", "", tok)
            if tok:
                tokens.append(tok)
        if len(tokens) >= 2:
            romaji_lines.append(" ".join(tokens))
    return romaji_lines


def train_witten_bell_submodel(
    texts: Iterable[str],
    *,
    order: int = 4,
    min_counts: tuple[int, ...] = (1, 2, 4, 6),
    unk_floor: float = 1e-5,
) -> dict[str, object]:
    """Train a pruned Interpolated Witten-Bell char 1..order LM."""
    ngram_counts: list[Counter[str]] = [Counter() for _ in range(order + 1)]
    context_totals: list[Counter[str]] = [Counter() for _ in range(order + 1)]
    context_types: list[dict[str, set[str]]] = [defaultdict(set) for _ in range(order + 1)]

    total_chars = 0
    for txt in texts:
        enc = normalize_latin_for_lm(txt)
        if not enc:
            continue
        n = len(enc)
        total_chars += n
        for i in range(n):
            ch = enc[i]
            ngram_counts[1][ch] += 1
            for k in range(2, min(order, i + 1) + 1):
                gram = enc[i - k + 1 : i + 1]
                hist = gram[:-1]
                ngram_counts[k][gram] += 1
                context_totals[k][hist] += 1
                context_types[k][hist].add(ch)

    vocab_size = max(1, len(ngram_counts[1]))
    # Reserve small probability mass for unseen OOV characters (e.g. Polish ł / Vietnamese ư in EN)
    unk_prob = max(1e-6, min(1e-4, unk_floor))
    mass_seen = 1.0 - unk_prob

    # Order 1 probabilities (Witten-Bell smoothed with unk floor)
    p_interp: dict[str, float] = {}
    for ch, cnt in ngram_counts[1].items():
        p_interp[ch] = mass_seen * (cnt / max(1, total_chars))

    bo_log2: dict[str, float] = {}
    prob_log2: dict[str, float] = {ch: round(math.log2(p), 3) for ch, p in p_interp.items()}

    # Recursive Witten-Bell interpolation for orders 2..order
    for k in range(2, order + 1):
        min_c = min_counts[k - 1] if (k - 1) < len(min_counts) else 4
        # Precompute backoff weights for all contexts with >= 1 retained n-gram
        retained_hists: set[str] = set()
        for gram, cnt in ngram_counts[k].items():
            if cnt >= min_c:
                retained_hists.add(gram[:-1])

        for hist in retained_hists:
            c_h = context_totals[k][hist]
            t_h = len(context_types[k][hist])
            lam = c_h / (c_h + t_h)
            bo_log2[hist] = round(math.log2(max(1e-9, 1.0 - lam)), 3)

        for gram, cnt in ngram_counts[k].items():
            if cnt < min_c:
                continue
            hist = gram[:-1]
            c_h = context_totals[k][hist]
            t_h = len(context_types[k][hist])
            lam = c_h / (c_h + t_h)
            # Lower-order probability lookup (recursive fallback)
            suffix = gram[1:]
            p_low = p_interp.get(suffix)
            if p_low is None:
                # Fall back along shorter suffixes
                sub_s = suffix
                while len(sub_s) > 1 and sub_s not in p_interp:
                    sub_s = sub_s[1:]
                p_low = p_interp.get(sub_s, unk_prob)
            p_wb = lam * (cnt / c_h) + (1.0 - lam) * p_low
            p_interp[gram] = p_wb
            prob_log2[gram] = round(math.log2(max(1e-12, p_wb)), 3)

    return {
        "prob": prob_log2,
        "bo": bo_log2,
        "unk_log2_p": round(math.log2(unk_prob), 3),
        "n_grams": len(prob_log2),
        "n_bo": len(bo_log2),
        "vocab_size": vocab_size,
    }


def calibrate_on_validation(
    submodels: dict[str, _SubNgramLM],
    val_samples: list[tuple[str, str]],
) -> dict[str, object]:
    """Fit temperature, per-language tau_bpc(L), and tau_margin STRICTLY on val_samples."""
    # Precompute encoded BPCs on val
    val_scored: list[tuple[str, dict[str, float], int]] = []
    temp_model = CharNgramLangModel(submodels)
    for text, gt_lang in val_samples:
        enc = normalize_latin_for_lm(text)
        if not enc:
            continue
        _, bpcs, n_chars = temp_model.score_encoded(enc)
        if bpcs:
            val_scored.append((gt_lang, bpcs, n_chars))

    # 1. Compute per-language BPC distribution on val (in-domain vs OOD)
    per_lang_bpcs: dict[str, list[float]] = {l: [] for l in TARGET_LATIN_LANGS}
    ood_top1_bpcs: list[float] = []
    ood_margins: list[float] = []
    for gt, bpcs, _ in val_scored:
        ranked = sorted(bpcs.items(), key=lambda kv: kv[1])
        if gt in per_lang_bpcs:
            per_lang_bpcs[gt].append(bpcs[gt])
        elif gt == "und-Latn":
            ood_top1_bpcs.append(ranked[0][1])
            ood_margins.append(ranked[1][1] - ranked[0][1])

    # Maximum-margin per-language BPC ceiling: midpoint between in-domain Q95 and OOD Q10
    ood_q10 = sorted(ood_top1_bpcs)[max(0, int(0.10 * len(ood_top1_bpcs)))] if ood_top1_bpcs else 3.40
    sorted_ood_margins = sorted(ood_margins)
    ood_margin_q90 = sorted_ood_margins[min(len(sorted_ood_margins) - 1, int(0.90 * len(sorted_ood_margins)))] if sorted_ood_margins else 0.50
    ood_margin_q95 = sorted_ood_margins[min(len(sorted_ood_margins) - 1, int(0.95 * len(sorted_ood_margins)))] if sorted_ood_margins else 1.40

    tau_bpc: dict[str, float] = {}
    for lang, vals in per_lang_bpcs.items():
        if vals:
            sv = sorted(vals)
            in_q95 = sv[min(len(sv) - 1, int(0.95 * len(sv)))]
            # Midpoint between in-domain upper tail and OOD lower tail, with safety headroom >= +0.45
            tau_bpc[lang] = round(max(in_q95 + 0.45, 0.5 * (in_q95 + ood_q10)), 3)
        else:
            tau_bpc[lang] = 3.20

    ood_bg_bpc = round(max(3.10, min(3.60, ood_q10)), 3)
    tau_margin = round(max(0.35, min(0.45, ood_margin_q90 * 0.85)), 3)
    noisy_bpc_slack = 1.15
    noisy_tau_margin = round(max(1.55, ood_margin_q95 + 0.15), 3)
    short_margin_scale = 1.15

    # 2. Fit softmax temperature via 5-class NLL minimization across BOTH in-domain AND OOD val samples
    best_temp = 0.45
    best_nll = float("inf")
    for t_int in range(15, 151, 5):
        temp = t_int / 100.0
        probe_m = CharNgramLangModel(
            submodels,
            tau_bpc=tau_bpc,
            tau_margin=tau_margin,
            noisy_bpc_slack=noisy_bpc_slack,
            noisy_tau_margin=noisy_tau_margin,
            ood_background_bpc=ood_bg_bpc,
            temperature=temp,
            short_margin_scale=short_margin_scale,
        )
        nll = 0.0
        for gt, bpcs, _ in val_scored:
            probs = probe_m._bpc_to_probs(bpcs)
            p_gt = probs.get(gt, 1e-6)
            nll -= math.log(max(1e-6, p_gt))
        if nll < best_nll:
            best_nll = nll
            best_temp = temp

    # Verify val macro-F1 at calibrated thresholds
    cal_m = CharNgramLangModel(
        submodels,
        tau_bpc=tau_bpc,
        tau_margin=tau_margin,
        noisy_bpc_slack=noisy_bpc_slack,
        noisy_tau_margin=noisy_tau_margin,
        ood_background_bpc=ood_bg_bpc,
        temperature=best_temp,
        short_margin_scale=short_margin_scale,
    )
    y_true = [gt for _, gt in val_samples]
    y_pred = [cal_m.predict_line(t).lang for t, _ in val_samples]
    labels = sorted(set(y_true))
    f1s = []
    for lbl in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp == lbl)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lbl and yp == lbl)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp != lbl)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append((2 * p * r / (p + r)) if (p + r) else 0.0)
    val_mf1 = sum(f1s) / max(1, len(f1s))

    return {
        "temperature": round(best_temp, 3),
        "tau_bpc": tau_bpc,
        "tau_margin": tau_margin,
        "noisy_bpc_slack": noisy_bpc_slack,
        "noisy_tau_margin": noisy_tau_margin,
        "ood_background_bpc": ood_bg_bpc,
        "symspell_en_min_prob": 0.85,
        "short_len_chars": 10,
        "short_margin_scale": short_margin_scale,
        "layer_tau_bpc_pad": 0.35,
        "layer_tau_margin": 0.30,
        "val_macro_f1": round(val_mf1, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Lyra OCR char 1-4 gram language LM")
    parser.add_argument("--tatoeba-dir", type=Path, default=Path("/tmp/lyra_tatoeba"))
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "src" / "lyra_ocr" / "data" / "lang_ngram_lm.json.gz",
    )
    parser.add_argument("--max-per-lang", type=int, default=35000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    tdir = args.tatoeba_dir
    for code in ("eng", "spa", "vie", "jpn"):
        if not (tdir / f"{code}_sentences.tsv.bz2").is_file():
            raise FileNotFoundError(f"Missing Tatoeba archive: {tdir / f'{code}_sentences.tsv.bz2'}")

    print("[1/4] Loading balanced Tatoeba training sentences...")
    # Skip idx % 7 == 0 (reserved for eval; val OOD uses separate languages at idx % 7 == 1)
    en_train = load_tatoeba_sentences(tdir / "eng_sentences.tsv.bz2", max_sentences=args.max_per_lang, skip_mod=(7, 0))
    es_raw = load_tatoeba_sentences(tdir / "spa_sentences.tsv.bz2", max_sentences=args.max_per_lang, skip_mod=(7, 0))
    vi_raw = load_tatoeba_sentences(tdir / "vie_sentences.tsv.bz2", max_sentences=args.max_per_lang, skip_mod=(7, 0))
    jpn_raw = load_tatoeba_sentences(
        tdir / "jpn_sentences.tsv.bz2",
        max_sentences=args.max_per_lang,
        min_words=1,
        skip_mod=(7, 0),
    )

    print(f"  Loaded: en={len(en_train)}, es={len(es_raw)}, vi={len(vi_raw)}, jpn={len(jpn_raw)}")
    print("[2/4] Romanizing Japanese corpus via pykakasi + generating accent variants...")
    ja_latn_train = romanize_japanese_corpus(jpn_raw)
    # Include 20% unaccented Spanish lines so ALL-CAPS / OCR-dropped Spanish accents score well
    rng = random.Random(42)
    es_train = list(es_raw) + [strip_diacritics_es(s) for s in rng.sample(es_raw, min(len(es_raw), len(es_raw) // 5))]
    vi_plain_train = [strip_diacritics_vi(s) for s in vi_raw]
    print(f"  Prepared: ja-Latn={len(ja_latn_train)}, es={len(es_train)}, vi_acc={len(vi_raw)}, vi_plain={len(vi_plain_train)}")

    print("[3/4] Training Interpolated Witten-Bell char 1-4 gram submodels...")
    # Balanced pruning keeps rich rare-word coverage while keeping file ~500-700 KB gzipped
    raw_submodels = {
        "en": train_witten_bell_submodel(en_train, order=4, min_counts=(1, 2, 4, 7)),
        "ja-Latn": train_witten_bell_submodel(ja_latn_train, order=4, min_counts=(1, 2, 4, 7)),
        "es": train_witten_bell_submodel(es_train, order=4, min_counts=(1, 2, 4, 7)),
        "vi_acc": train_witten_bell_submodel(vi_raw, order=4, min_counts=(1, 2, 3, 5)),
        "vi_plain": train_witten_bell_submodel(vi_plain_train, order=4, min_counts=(1, 2, 3, 5)),
    }
    for k, blk in raw_submodels.items():
        print(f"  {k:<8}: {blk['n_grams']:>6} n-grams, {blk['n_bo']:>5} backoff contexts, vocab={blk['vocab_size']}")

    # Build val-only calibration set: stratified_val from ocr_benchmark + disjoint Tatoeba val OOD (idx % 7 == 1)
    print("[4/4] Calibrating temperature, tau_bpc(L), and tau_margin on validation split...")
    val_samples: list[tuple[str, str]] = []
    manifest = REPO_ROOT / "datasets" / "ocr_benchmark" / "manifest.jsonl"
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("split") == "stratified_val" and row.get("lang") in (*TARGET_LATIN_LANGS, "und-Latn"):
                val_samples.append((row["gt_text"], row["lang"]))
    # Add small disjoint Tatoeba OOD validation slice (idx % 7 == 1, strictly disjoint from eval idx % 7 == 0)
    for ood_code in ("tgl", "ind", "fra", "ita", "pol"):
        arch = tdir / f"{ood_code}_sentences.tsv.bz2"
        if not arch.is_file():
            continue
        taken = 0
        with bz2.open(arch, "rt", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                if idx % 7 != 1:
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                txt = parts[2].strip()
                if 3 <= len(txt.split()) <= 14 and len(txt) >= 12:
                    val_samples.append((txt, "und-Latn"))
                    taken += 1
                    if taken >= 15:
                        break

    live_subs = {
        k: _SubNgramLM(4, blk["prob"], blk["bo"], blk["unk_log2_p"])  # type: ignore[arg-type]
        for k, blk in raw_submodels.items()
    }
    cal = calibrate_on_validation(live_subs, val_samples)
    print(f"  Calibration (val N={len(val_samples)}): {cal}")

    payload = {
        "version": 1,
        "order": 4,
        "source_corpus": "Tatoeba CC-BY 2.0 FR (eng, spa, vie, jpn->ja-Latn)",
        "calibration": cal,
        "submodels": {
            k: {
                "prob": blk["prob"],
                "bo": blk["bo"],
                "unk_log2_p": blk["unk_log2_p"],
            }
            for k, blk in raw_submodels.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8", compresslevel=9) as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
    size_kb = args.out.stat().st_size / 1024.0
    print(f"Saved LM to {args.out} ({size_kb:.1f} KB) in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
