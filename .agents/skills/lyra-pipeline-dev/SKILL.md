---
name: lyra-pipeline-dev
description: Use when debugging, modifying, or extending the lyra-ocr video-to-LRC pipeline (OCR tracking, layer discovery, event graph, cue selection, reference alignment, ASR/VAD gating, grouping, timing, or export), especially when fixing LRC line-count mismatches, duplicated/split fragments, missed lyrics, or credit/watermark false positives.
---

# Lyra OCR Pipeline Development

## Overview

`lyra-ocr` is a multi-stage local video/audio/OCR pipeline (`ocr -> track -> layers -> event_graph -> select -> vad/asr -> pre-consolidate -> ref_align -> grouping -> share -> timing -> export`). Fixing one song with an ad-hoc patch routinely breaks other songs. Diagnose from real artifacts first, express fixes as position-invariant invariants, and verify parity across all benchmark videos with online reference enabled.

## Pipeline Stage Ownership

Always fix bugs at the **earliest stage that owns the defect**—never patch around an upstream bug in `grouping.py` or `export.py` if tracking or selection caused it:

| Stage | Primary Files | Owns |
|---|---|---|
| Detection & Tracking | `src/lyra_ocr/trackers/base.py`, `src/lyra_ocr/track.py` | Horizontal same-line box joining, sustained text transition splitting, segment consolidation |
| Spatial Layering | `src/lyra_ocr/layers.py`, `src/lyra_ocr/config.py` | 3-edge alignment (`x1`, `cx`, `x2`), simultaneous credit-wall isolation, layer language voting |
| Multilingual Verification | `src/lyra_ocr/lyric/event_graph.py` | Position-invariant lockstep events, vocal verification, cross-script collision overrides, credit/logo rejection |
| Selection & Repair | `src/lyra_ocr/lyric/select.py`, `src/lyra_ocr/lyric/correct.py`, `src/lyra_ocr/classify.py` | Segment-local bbox, rescue/gating, majority text voting, distractor/credit classification |
| Audio & Boundary Gates | `src/lyra_ocr/audio/asr.py`, `src/lyra_ocr/audio/vad.py`, `src/lyra_ocr/audio/forced_align.py` | Sung-language resolution, CJK-safe onset detection, VAD+ASR evidence gating, word alignment |
| Reference Alignment | `src/lyra_ocr/lyric/ref_align.py`, `src/lyra_ocr/lyric/ref_plain.py`, `src/lyra_ocr/lyric/build.py` | Synced/plain DP alignment, coverage rollback, gap filling (must see unified per-language streams) |
| Consolidation & Grouping | `src/lyra_ocr/lyric/layer_consolidation.py`, `src/lyra_ocr/lyric/grouping.py` | Language-first merging, dual-vocal preservation, wrap merging, fade dedupe, cross-layer sharing |
| Timing & Export | `src/lyra_ocr/lyric/timing.py`, `src/lyra_ocr/lyric/models.py`, `src/lyra_ocr/lyric/export.py` | Visual refinement bounds, `words_fit_span()` invariant, LRC / `.cues.json` serialization |

## Mandatory Workflow

### 1. Inspect Real Artifacts Before Hypothesizing
When investigating a broken song in `outputs/<video>/`:
- Inspect `tracks.json` (raw segments, bboxes, `layer_id`, `layer_kind`, `lang`, `label`, `decision`) and `<name>.cues.json` (`qa_flags`, `source_track_ids`, `y_center`, `x_center`).
- Identify the exact stage where the cue was dropped, split, misrouted, or falsely accepted.
- Distinguish `Observed` (from logs/artifacts) vs `Inferred`.

### 2. Design Invariants (Zero Hardcoding)
- **Never** hardcode song titles, artist names, channel names, or fixed screen regions (`cx in [0.3, 0.7]`, bottom-only Y bands).
- Express layout logic via **3-edge typography alignment** (`min(std_x1, std_cx, std_x2)`), **same-side margin matching** (left-edge only when both `cx < 0.45`; right-edge only when both `cx > 0.55`), **temporal IoU lockstep**, **script family compatibility**, and **vocal activity**.
- Keep new thresholds centralized in `src/lyra_ocr/config.py` with documented defaults.
- Bump `BUILD_CACHE_VERSION` in `src/lyra_ocr/lyric/build.py` whenever build output semantics change.

### 3. Hard-Won Invariants & Past Failure Traps

Check every change against these past regressions before writing code:

- **Credit walls vs. persistent logos**: Credit-wall detection MUST use temporal **IoU** (`ov / union`), never `ov / min_dur`—otherwise a 180s persistent corner logo overlaps 4 valid dual-vocal rows and flags lyrics as a credit wall.
- **Credit row value partners**: Rejecting a credit label (e.g., `作詞・作曲・編曲`, `DIRECTOR:`) must also exclude its same-row horizontal partner (composer/director name at `|Δy| <= 0.03`, `IoU >= 0.50`) and exact metadata artist/channel cards.
- **1-frame scene/wipe flashes vs. multi-segment containers**: Never let single-frame flashes (`< 600ms`, e.g. `POST`, `大霸星`) match multi-second lyrics via `ov / min_dur`; require sustained duration (`>= 1200ms`) and `min_dur / max_dur >= 0.35`.
- **Crossfade blends vs. distinct similar lines**: Crossfade/substring blend merging applies **only** to single-frame glitches (`min_dur <= 500ms`), never to sustained high-confidence distinct lines (e.g., `"I Am Falling"` vs `"I Am Fading"`, `"すべてを失くして"` vs `"自分を失くして"`). Always scale `fade_max_gap_ms` with `sample_interval_ms`.
- **Dual-vocal / harmony preservation**:
  - Never collapse two sustained (`>= 1000ms`) horizontally disjoint voices (or lead + parenthesized `(...)` / `（...）` harmony) in `_collapse_same_y_band` or wrap-merge them in `_try_merge_short_wrap` / `_is_sentence_continuation_wrap`.
  - Only run sub-pair wrap merging on `>= 3`-cue simultaneous groups when the group actually contains a distinct dual-vocal pair (single-voice 3-line stanzas must still stagger).
  - Scope `has_intervening_same_layer_cue` in `_merge_duplicate_cues_pass` to the same voice band (`|Δy| <= dedupe_max_y_diff`) so a concurrent lead vocal at another Y never blocks merging jittered segments of a harmony track.
- **Pre-reference consolidation**: Consolidate before Step 5 reference alignment **only** when a language spans `>= 2` spatial layers (`did_pre_consolidate`), and skip the Step 6 duplicate consolidation call so single-layer and distinct-language runs call `consolidate_language_layers` exactly once.
- **CJK / ASR / VAD rules**:
  - Never insert full CJK clauses (`c_words[0]`) into `cue_prefixes` in `asr_has_new_prefix_onset()`—only 3–4 char openings.
  - Keep Hangul (`ko`) and Latin-dominant mixed lines in spaced word-count mode, not unspaced CJK char mode.
  - Never drop a VAD-voiced lyric solely because ASR ended early; ASR-only silence without VAD silence or distractor text must only flag for review.
  - Only emit cross-script `lang_overrides` in `event_graph.py` when a simultaneous track of the original CJK layer language exists in the same verified event (so solitary English hooks in a `ja` layer stay intact).
- **Sharing & timing integrity**:
  - In `share_solitary_cross_layer_cues`, check `_padded_overlap` against `added` to avoid double-cloning hooks.
  - Enhanced word timings must satisfy `cue.words_fit_span()`; drop out-of-span word timings instead of exporting corrupt timestamps.

### 4. Mandatory Verification Before Claiming Done

Never claim a fix is complete without running **both** checks and inspecting exit code `0`:

1. **Unit tests** (including new positive + negative anti-false-positive unit tests for every invariant added):
   ```bash
   .venv/bin/pytest tests/unit/ -q
   ```
2. **Real-video regression check across ALL outputs in `outputs/` with `use_online_reference=True`** (write dry-runs to `/tmp` first; always test with online reference enabled because LRCLIB alignment and caching expose bugs invisible when `use_online_reference=False`):
   ```bash
   .venv/bin/python - << 'EOF'
   from pathlib import Path
   from lyra_ocr.lyric.build import build_lrc_from_artifacts

   for idx, art in enumerate(sorted(Path("outputs").iterdir())):
       if not (art / "tracks.json").is_file():
           continue
       out_dir = Path(f"/tmp/lyra_reg_{idx}")
       out_dir.mkdir(parents=True, exist_ok=True)
       res = build_lrc_from_artifacts(
           art, out_dir / "out.lrc", use_online_reference=True, force=True
       )
       counts = {l["lang"]: l["n_cues"] for l in res.get("layers", [])}
       parity = [w for w in res.get("reference_warnings", []) if "mismatch" in w or "missing_parallel" in w]
       print(f"{art.name}: {counts} ref={res.get('reference_source')} parity_warn={parity}")
   EOF
   rm -rf /tmp/lyra_reg_*
   ```
3. Only after every video shows expected counts and `parity_warn=[]`, rebuild the target video's in-place LRC if needed and report exact observed numbers.

## Anti-Patterns

- Testing only the one failing video without checking regression on other videos in `outputs/`.
- Dry-running `build_lrc_from_artifacts` with default `use_online_reference=False` and assuming CLI behavior (`use_online_reference=True`) matches.
- Tuning a single threshold to fix one song instead of separating the failure mode cleanly (e.g., credit wall vs. lyric, single-frame wipe vs. sustained dual-vocal).
- Committing `outputs/`, personal audit notes, or temporary media files.
