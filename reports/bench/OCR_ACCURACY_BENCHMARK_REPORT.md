# Multilingual OCR Accuracy, Ablation & Promotion Gate Report

- **Date:** 2026-11-29
- **Branch / Commit Base:** `feat/phase9-multilingual-ocr` (at `d69f634` + Task 6 regression test)
- **Environment:** Linux CPU (`onnxruntime 1.31.1`, providers: `['AzureExecutionProvider', 'CPUExecutionProvider']`; CUDA GPU: unavailable)
- **Manifest:** `datasets/ocr_benchmark/manifest.jsonl` (`217` visually verified crops across `6` languages and `14` videos)
- **Raw JSON Artifacts:**
  - `reports/bench/matrix1_preprocess/ocr_bench_20261129_144625.json`
  - `reports/bench/matrix2_models/ocr_bench_20261129_144811.json`
  - `reports/bench/task6_matrices_2b_3_4.json`

---

## 1. Benchmark Dataset Composition (Disjoint & Visually Verified)

Every crop in `datasets/ocr_benchmark/manifest.jsonl` was visually inspected against crop PNGs and assigned verified `gt_text` (correcting raw OCR errors such as Tagalog `00` → `OO`, Vietnamese diacritic drops, Romaji `ri→n` / `t→f`, and English `rn→m` / `r→n`).

- **Strict Split Disjointness:**
  - `stratified_val` and `stratified_test` have **zero overlapping `(lang, video_id)` pairs** and **zero overlapping normalized `gt_text` strings**.
  - `diagnostic_slice` has **zero overlapping `sample_id`s or normalized `gt_text` strings** with `stratified_val` or `stratified_test`.
  - Every sample carries `frame_path` + `polygon` + `bbox` (`margin_samples_recropped = 217`, `margin_samples_skipped = 0`).

| Split | Total Crops | `en` | `ja-Latn` | `ja` | `es` | `vi` | `und-Latn` (Tagalog) | `ko` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stratified_val` | 86 (39.6%) | 15 | 16 | 11 | 15 | 14 | 15 | 0 |
| `stratified_test` | 87 (40.1%) | 15 | 16 | 12 | 15 | 14 | 15 | 0 |
| `diagnostic_slice` | 44 (20.3%) | 6 | 20 | 4 | 2 | 4 | 8 | 0 |
| **Total** | **217** | **36** | **52** | **27** | **32** | **32** | **38** | **0** |

> [!NOTE]
> `ko` (Korean) has `0` local samples in `outputs/` or `datasets/`; `korean_PP-OCRv5_rec_mobile` was verified to load and run cleanly (latency/RSS measured in Matrix 4), while Korean CER remains unmeasured (`Unknown`).

---

## 2. Matrix 1: Preprocessing A/B (`PP-OCRv6_rec_small`)

Evaluated on `CPU` across all `7` presets in `scripts/benchmark_ocr_accuracy.py` with `reocr=False` and `reocr=True` (soft-B&W retry). All presets ran with `fallback_to_default=False` and `margin_samples_skipped=0`.

| Preset | Soft-BW Re-OCR | Overall CER (edits/ref) | `stratified_val` CER / WER | `stratified_test` CER / WER | `diagnostic_slice` CER (`ri->n`, `rn->m`) | Median / p95 ms |
|---|---|---:|---:|---:|---:|---:|
| `baseline` (`h56, clahe=T, m=0`) | False | 3.74% (265/7078) | **2.99%** (91/3041) / 14.41% | **4.29%** (103/2403) / 18.80% | 4.35% (71/1634) (`3`, `1`) | 12.81 / 25.20 |
| `baseline` (`skip_preprocess=False`) | True | 3.74% (265/7078) | **2.99%** (91/3041) / 14.41% | **4.29%** (103/2403) / 18.80% | 4.35% (71/1634) (`3`, `1`) | 19.69 / 32.16 |
| `no_double_bw` (`skip_preprocess=True`) | False | 3.74% (265/7078) | **2.99%** (91/3041) / 14.41% | **4.29%** (103/2403) / 18.80% | 4.35% (71/1634) (`3`, `1`) | 17.28 / 27.42 |
| `no_double_bw` (`skip_preprocess=True`) | True | 3.74% (265/7078) | **2.99%** (91/3041) / 14.41% | **4.29%** (103/2403) / 18.80% | 4.35% (71/1634) (`3`, `1`) | 19.75 / 32.17 |
| `target_h48` | False | 3.84% (272/7078) | 3.06% (93/3041) / 14.76% | 4.37% (105/2403) / 18.80% | 4.53% (74/1634) (`4`, `1`) | 16.96 / 26.38 |
| `no_clahe` | False | 3.76% (266/7078) | 3.06% (93/3041) / 14.58% | 4.62% (111/2403) / 20.30% | **3.79%** (62/1634) (`0`, `1`) | 15.93 / 25.19 |
| `no_clahe` | True | 3.77% (267/7078) | 3.06% (93/3041) / 14.58% | 4.62% (111/2403) / 20.30% | 3.86% (63/1634) (`1`, `1`) | 18.20 / 30.31 |
| `margin2` (`crop_margin_px=2`) | False | 4.24% (300/7078) | 3.35% (102/3041) / 16.49% | 4.79% (115/2403) / 21.37% | 5.08% (83/1634) (`3`, `1`) | 15.24 / 23.27 |
| `margin4` (`crop_margin_px=4`) | False | 5.00% (354/7078) | 3.52% (107/3041) / 16.84% | 5.04% (121/2403) / 22.01% | 7.71% (126/1634) (`4`, `1`) | 13.59 / 20.80 |
| `target_h48_no_clahe_margin2` | False | 4.27% (302/7078) | 3.45% (105/3041) / 17.01% | 4.62% (111/2403) / 20.73% | 5.26% (86/1634) (`3`, `1`) | 10.50 / 17.16 |

**Selection on `stratified_val`:**
- `no_double_bw` / `baseline` (`upscale_target_height_px=56.0`, `enable_clahe=True`, `crop_margin_px=0`, `soft_bw_skip_repreprocess=True`) is the best configuration on `stratified_val` (`2.99%`) and `stratified_test` (`4.29%`). With `reocr=True`, `no_double_bw` increased soft-BW adoptions (`5/16` vs `2/16` on `baseline`) with `0.00 pp` CER regression.
- `no_clahe` reduced `diagnostic_slice` `ri->n` (`3 -> 0`), but regressed `stratified_val` (`2.99% -> 3.06%`, `ja` `4.46% -> 5.10%`) and `stratified_test` (`4.29% -> 4.62%`, `ja` `3.73% -> 5.22%`, `vi` `15.96% -> 16.84%`).
- `margin2` and `margin4` regressed across all splits because expanding tight multi-line lyric polygons pulls in adjacent stacked subtitle strokes and background edges.

---

## 3. Matrix 2: Model Comparison & Two-Pass Keyframe Re-OCR

### 3A. Single-Crop Model Comparison (Winning Preprocess: `no_double_bw`, `reocr=False`)

All four models executed natively (`fallback_to_default=False`, `actual_models_used` = 217/217 requested model).

| Model ID | Overall CER | `stratified_val` CER / WER | `stratified_test` CER / WER | `diagnostic_slice` CER (`ri->n`, `n->ri`) |
|---|---:|---:|---:|---:|
| `PP-OCRv6_rec_small` | **3.74%** (265/7078) | 2.99% (91/3041) / 14.41% | **4.29%** (103/2403) / **18.80%** | **4.35%** (71/1634) (`3`, `0`) |
| `multi_PP-OCRv6_rec_medium` | 4.97% (352/7078) | **2.83%** (86/3041) / **13.37%** | 4.49% (108/2403) / 19.66% | 9.67% (158/1634) (`4`, `0`) |
| `latin_PP-OCRv5_rec_mobile` | 9.45% (669/7078) | 8.65% (263/3041) / 16.15% | 11.03% (265/2403) / 21.37% | 8.63% (141/1634) (`0`, `0`) |
| `ch_PP-OCRv5_rec_server` | 19.84% (1404/7078) | 19.04% (579/3041) / 74.48% | 16.90% (406/2403) / 61.11% | 25.64% (419/1634) (`2`, `0`) |

#### Per-Language CER Breakdown on Held-Out `stratified_test` (and `stratified_val`)

| Model ID | `en` (val / test) | `es` (val / test) | `ja` (val / test) | `ja-Latn` (val / test) | `und-Latn` (val / test) | `vi` (val / test) |
|---|---|---|---|---|---|---|
| `PP-OCRv6_rec_small` | 0.00% / 0.00% | 0.19% / 0.00% | 4.46% / **3.73%** | 0.28% / 0.67% | 0.00% / 1.09% | 13.71% / **15.96%** |
| `multi_PP-OCRv6_rec_medium` | 0.00% / 0.00% | 0.19% / 0.00% | 4.46% / 5.97% | **0.14%** / **0.44%** | 0.18% / **0.82%** | **12.86%** / 16.67% |
| `latin_PP-OCRv5_rec_mobile` | 0.00% / 0.00% | 0.56% / 0.00% | 99.36% / 97.01% | 0.55% / 0.89% | 0.37% / 1.09% | 16.58% / 22.28% |
| `ch_PP-OCRv5_rec_server` | 13.55% / 10.48% | 44.71% / 7.21% | 5.73% / 11.94% | 9.67% / 1.33% | 9.58% / 9.54% | 23.86% / 46.84% |

Key observations:
- `PP-OCRv6_rec_small` has the lowest overall and `stratified_test` CER (`4.29%`) and is `~3.3x` faster than `medium`. Its main weakness across all models is Vietnamese diacritics (`13.71%` val / `15.96%` test) due to missing Vietnamese combining tones/vowels in the CH dictionary.
- `multi_PP-OCRv6_rec_medium` improved `stratified_val` by only `-0.16 pp` (`2.99% -> 2.83%`), **regressed `stratified_test` by `+0.20 pp`** (`4.29% -> 4.49%`; `ja` regressed `+2.24 pp` and `vi` regressed `+0.71 pp`), and regressed `diagnostic_slice` (`4.35% -> 9.67%`).
- `latin_PP-OCRv5_rec_mobile` cannot recognize Japanese (`97.01%` CER) and also underperformed `PP-OCRv6_rec_small` on `vi` (`22.28%` vs `15.96%` test) and `ja-Latn` (`0.89%` vs `0.67%` test).
- `ch_PP-OCRv5_rec_server` severely drops Latin word spaces and accented characters (`16.90%` test, `46.84%` `vi` test).

### 3B. Two-Pass Sharpest-Keyframe Re-OCR (`reocr_track_keyframes` on Multi-Frame Track Artifacts)

Evaluated on the `2` processed multi-frame videos in `outputs/` (`oP6LapS0NCc`: 38 tracks / 35 eligible lyric; `Mqps4anhz0Q`: 352 tracks / 134 eligible lyric) using `PP-OCRv6_rec_small` Pass 1 + `multi_PP-OCRv6_rec_medium` Pass 2 (`max_k=3`, `pass2_trigger_confidence=0.90`). Accuracy is scored on the `50` verified `manifest.jsonl` samples belonging to those track IDs (`val=10`, `test=20`, `diag=20`; covers `ja`, `ja-Latn`, `en` only).

| Mode (50 matched track samples) | Overall CER / WER | `stratified_val` CER | `stratified_test` CER | `diagnostic_slice` CER | Tracked Spans (`diag`) |
|---|---:|---:|---:|---:|---|
| Pass 1 Track Dominant (`PP-OCRv6_rec_small`) | 2.64% (43/1626) / 8.55% | 2.43% (12/493) | 2.07% (9/435) | 3.15% (22/698) | `ri->n=3`, `rn->m=0`, `n->ri=0` |
| **Pass 2 Keyframe Re-OCR (`small` + `medium`)** | **1.41%** (23/1626) / **3.72%** | **0.41%** (2/493) | **1.15%** (5/435) | **2.29%** (16/698) | `ri->n=1`, `rn->m=1`, `n->ri=0` |

- Pass-2 fixed real `ri->n` and clipping errors (`ninnsha -> nirinsha`, `hashinnukete -> hashirinukete`, `oshifa -> Sugoshita`, `waralte -> waratte`, `Ifsumo -> Itsumo`, `Intrepudly -> Intrepidly`), reducing overall matched-track CER by `46.6%` relative (`2.64% -> 1.41%`).
- One regression occurred on `Mqps4anhz0Q` track `100` (`Darkness of Eternal World` -> `Darkness.of Etemal World`, introducing `rn->m=1`).
- **Runtime overhead (CPU):**
  - `oP6LapS0NCc` (`35/35` lyric tracks triggered): Pass-2 `9.181 s` vs Pass-1 total OCR `87.927 s` = **`+10.44%`** (`+52.36%` vs rec-only `17.532 s`).
  - `Mqps4anhz0Q` (`102/134` lyric tracks triggered): Pass-2 `10.637 s` vs Pass-1 total OCR `65.582 s` = **`+16.22%`** (`+47.40%` vs rec-only `22.441 s`).
  - Aggregate across both videos: `19.818 s / 153.509 s = +12.91%`.

---

## 4. Matrix 3: Post-OCR Ablation & `screen-faithful` vs `reference-assisted`

### 4A. Post-OCR Stage Isolation on 217-Crop Benchmark (`PP-OCRv6_rec_small`)

| Stage | Overall CER (edits/ref) | `stratified_val` | `stratified_test` | `diagnostic_slice` | `und-Latn` (val / test / diag) | Edits on `und-Latn` |
|---|---:|---:|---:|---:|---|---|
| `raw_ocr` | 3.74% (265/7078) | 2.99% (91/3041) | 4.29% (103/2403) | 4.35% (71/1634) | 0.00% / 1.09% / 0.00% | 0 |
| `symspell_en_legacy` (`und-Latn -> en`) | 4.13% (292/7078) | 3.49% (106/3041) | 4.62% (111/2403) | 4.59% (75/1634) | 2.03% / 3.27% / 1.56% | **15 false corruptions** (e.g., `KAPIT`→`KAPUT`, `KASAMA`→`ASAMA`, `PWEDE`→`SWEDE`) |
| `und_latn_protected` (`repair_text` w/ `und-Latn`) | 3.80% (269/7078) | 3.12% (95/3041) | 4.29% (103/2403) | 4.35% (71/1634) | **0.00% / 1.09% / 0.00%** | **0** |

> [!NOTE]
> On `en`, `repair_text` fixed 1 char edit on `diagnostic_slice` (`rourd -> round` on `Mqps4anhz0Q_tr070_f00053`) while introducing 1 char edit on `diagnostic_slice` (`chery -> chevy` on `Mqps4anhz0Q_tr077_f00057`, net `0` on `diagnostic_slice`), and introduced 4 char edits across 2 `en` lines in `stratified_val` from colloquial contractions (`LOOKIN' -> LOOKING'` twice on `zG9gd-k2Kbg_t018_b1`, and `NOTHIN' -> NOTHING'` plus `GOIN' -> GO IN'` on `zG9gd-k2Kbg_t041_b0`, explaining the `91 -> 95` char-edit increase). Zero `ri->n` or `n->ri` conversions were introduced on negative controls.

### 4B. Cue-Retention & OOV-Gate Ablation on Tagalog `und-Latn` (`select_cues`, 38 verified tracks)

| Configuration | Accepted Cues | Dropped by OOV Gate | Effective CER (missing=empty) |
|---|---:|---:|---:|
| Legacy (`und-Latn` routed as `en`) | 3 / 38 (7.9%) | **35 / 38 (92.1%)** | 94.17% (1099/1167) |
| **`und_latn_protected` (Task 4)** | **38 / 38 (100.0%)** | **0 / 38 (0.0%)** | **0.86%** (10/1167) |

### 4C. Multi-Frame Track Pipeline & `screen-faithful` vs `reference-assisted` (`50` matched tracks)

Evaluated across all `5` sequential stages on `oP6LapS0NCc` + `Mqps4anhz0Q` (`1626` ref chars, `269` spaced ref words; aggregate WER excludes unspaced `ja` samples):

| Stage / Mode | Overall CER (edits/ref) | Overall WER (edits/ref) | Tracked Spans (`ri->n`, `n->ri`, `rn->m`) |
|---|---:|---:|---|
| `raw_ocr` (single-frame occ) | 1.41% (23/1626) | 3.72% (10/269) | `0`, `0`, `1` |
| `consensus` (`CorrectionConfig(method="consensus")`) | 1.29% (21/1626) | 3.72% (10/269) | `1`, `0`, `0` |
| `corpus_dict` (`method="dictionary", enable_nlp=False`) | 1.29% (21/1626) | 3.72% (10/269) | `1`, `0`, `0` |
| `symspell_en` (`method="dictionary", enable_nlp=True`) | 1.29% (21/1626) | 3.72% (10/269) | `1`, `0`, `0` |
| `und_latn_protected` (`method="dictionary", enable_nlp=True`) | 1.29% (21/1626) | 3.72% (10/269) | `1`, `0`, `0` |
| **`screen-faithful`** (`select_cues`, no reference) | **1.29%** (21/1626) | **3.72%** (10/269) | `1`, `0`, `0` |
| **`reference-assisted`** (`select_cues` + `align_reference`) | **1.29%** (21/1626) | **3.72%** (10/269) | `1`, `0`, `0` |

- `consensus` reduced CER vs single-frame `raw_ocr` (`1.41% -> 1.29%`).
- `reference-assisted` matched `28/28` cached LRCLIB lines on `oP6LapS0NCc` (romanized via `romanize_bundle`) with `replaced_count=0` (high-similarity screen-faithful Romaji preserved), and safely ignored noisy Thai YouTube auto-captions (`matched_count=0`, `replaced_count=0`) on `Mqps4anhz0Q`.

---

## 5. Matrix 4: Isolated Latency & Peak Memory Table (CPU)

Each model was benchmarked over all `217` crops in an **isolated fresh Python subprocess** (`device=cpu`, `rec_batch_size=1`). Per-video estimates use the observed mean across `oP6LapS0NCc` and `Mqps4anhz0Q` (`730` boxes/video, mean detector time `56.77 s`).

| Model ID | Init (ms) | Median ms/crop | p95 ms/crop | Mean ms/crop | Est. Rec s (730 boxes) | Est. Total OCR s (+56.77s det) | Isolated Peak RSS (MB) | CUDA |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `PP-OCRv6_rec_small` | 725.5 | 12.11 | 21.38 | 13.45 | 9.82 s | 66.59 s | 216.4 MB | n/a (CPU-only) |
| `multi_PP-OCRv6_rec_medium` | 962.0 | 39.42 | 68.31 | 42.18 | 30.79 s | 87.56 s (+31.5%) | 300.7 MB | n/a (CPU-only) |
| `latin_PP-OCRv5_rec_mobile` | 730.0 | 14.86 | 28.63 | 16.90 | 12.34 s | 69.11 s (+3.8%) | 191.1 MB | n/a (CPU-only) |
| `ch_PP-OCRv5_rec_server` | 1067.0 | 65.16 | 106.83 | 67.99 | 49.63 s | 106.40 s (+59.8%) | 375.2 MB | n/a (CPU-only) |
| `korean_PP-OCRv5_rec_mobile` | 732.9 | 13.58 | 25.75 | 15.85 | 11.57 s | 68.34 s (+2.6%) | 214.8 MB | n/a (CPU-only) |

---

## 6. Promotion Gate Decisions

| Candidate Change | Gate 1: `stratified_test` CER (`>=0.5pp` / `>=10%` rel, no lang `>0.3pp` regr.) | Gate 2: Neg-control safety (`0` false `ri`/`n` edits) | Gate 3: CPU Latency (`<=+25%`, or `<=+15%` Pass-2) | Gate 4: `pytest` green | **Final Decision** |
|---|---|---|---|---|---|
| `upscale_target_height_px=48.0` | **FAIL** (`4.29% -> 4.37%`, `+0.08 pp` regression) | PASS | PASS | PASS | **NOT PROMOTED** (keep `56.0`) |
| `enable_clahe=False` | **FAIL** (`4.29% -> 4.62%`, `ja` `+1.49 pp`, `vi` `+0.88 pp`) | PASS | PASS | PASS | **NOT PROMOTED** (keep `True`) |
| `crop_margin_px=2` / `4` | **FAIL** (`4.29% -> 4.79%` / `5.04%`) | PASS | PASS | PASS | **NOT PROMOTED** (keep `0`) |
| Default model → `multi_PP-OCRv6_rec_medium` | **FAIL** (`4.29% -> 4.49%`, `ja` `+2.24 pp`, `vi` `+0.71 pp`) | PASS | **FAIL** (`+31.5%` total OCR, `+214%` rec) | PASS | **NOT PROMOTED** (keep `PP-OCRv6_rec_small`) |
| Default model → `latin_PP-OCRv5_rec_mobile` | **FAIL** (`4.29% -> 11.03%`, `ja` `97.01%`) | PASS | PASS | PASS | **NOT PROMOTED** (keep fallback-only) |
| Default model → `ch_PP-OCRv5_rec_server` | **FAIL** (`4.29% -> 16.90%`) | PASS | **FAIL** (`+59.8%` total OCR) | PASS | **NOT PROMOTED** |
| Flip `enable_pass2_reocr=True` by default | **PARTIAL / INCONCLUSIVE** (`-0.92 pp` on 20 matched `test` tracks in `ja`/`ja-Latn`/`en`, 0 `es`/`vi`/`und-Latn` multi-frame tracks) | PASS (`0` post-proc false `ri<->n`, 1 `rn->m` from rec) | **FAIL** (`+16.22%` on `Mqps4anhz0Q`, exceeds `<= +15%`) | PASS | **KEEP OPT-IN** (`enable_pass2_reocr=False` in `config.py`) |

All bugfixes from Tasks 2–4 (`soft_bw_skip_repreprocess=True`, `text_raw` preservation, non-Latin `detect_script()`, `und-Latn` SymSpell/OOV protection) remain active and verified; no default model or preprocessing hyperparameters were flipped because none passed all 4 Promotion Gates on `stratified_test` and CPU latency.
