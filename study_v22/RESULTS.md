# Singrauli LULC V2.2 — Final Results (Honest Closeout)

> **Execution:** [`daneshselwal/singrauli-v22-eval-holdout`](https://www.kaggle.com/code/daneshselwal/singrauli-v22-eval-holdout) (public CPU, offline, `28.5 s`, SHA-256 `9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198`).
> **Lock committed *before* holdout scoring:** [`v22_lock/v22_lock.json`](v22_lock/v22_lock.json) (commit `19779fd`, chosen strictly on the 27 validation blocks).

> **Honest Verdict (Read First):**
> - **Spatial Test (`6,486` pts, `41` unseen 5 km blocks):** Locked V2.2 (`V22_ADD_A2`) scored **`85.80%` 10-class OA** vs **`85.68%`** for locked V2.1 (`V21_ENS_PRIMARY`). The paired 5,000-draw block-bootstrap 95% CI for the difference is **`[-0.14, +0.41 pp]`** — **no meaningful gain on Spatial Test.**
> - **Mixed AI Blind (`510` sites):** **`64.51%`** vs **`63.73%`** for V2.1 (95% CI **`[0.00, +1.76 pp]`**; area-weighted `68.46%` vs `68.00%`, CI `[0.00, +1.26 pp]`) — a **small gain**.
> - **The 90% 10-class accuracy target is NOT met.**
> - **Holdout reuse disclosure:** These exact same Spatial Test (`6,486` pts) and Blind (`510` AI sites) sets were previously used in V2 and V2.1; **this is the second time they have been reused after V2.1.** All comparisons below are descriptive, not independent evidence.
> - **No post-hoc switching:** `V22_ADD_A2` stays locked as the V2.2 primary ensemble. `V22_MIXED_ONLY` and single context-paste models (`v22_a2_winner_3s`, `v22_a1_winner_3s`) are **not** promoted based on blind scores — they are recorded below strictly as hypotheses to test on the fresh **400-site human-labelled** benchmark (Task C).

---

## 1. Context-Paste Finding & Multi-Seed Locks (Validation Only)

Both architectures confirmed the same context-shortcut finding on the seed-42 screen and across seeds `42, 43, 44` (`paste_sanity_gate` PASS `8/8` on both): without feathered context-pasting, models collapse to **~5% OA** on `val_pasted`.

Locked rule (`PLAN.md` commit `b560937`): gate `mean val macro F1 >= p00 baseline - 0.005`, then lowest per-seed `mean_3nll = mean_s[(val_NLL + val_gold_NLL + val_pasted_NLL) / 3]`.

### A2 Multi-Seed (`TerraMind v1 Base`, [`task_a_seeds/a2_lock/a2_lock.json`](task_a_seeds/a2_lock/a2_lock.json))
| Candidate | Mean 3s val OA / F1 / NLL | Mean 3s val_gold (84) OA / F1 / NLL | Mean 3s val_pasted OA / F1 / NLL | `mean_3nll` (cal) | 3s Logit-Ens `avg3_nll` |
|---|---|---|---|---:|---:|
| `p00_g1_base` | 0.8206 / 0.8012 / 0.5188 | 0.8016 / 0.7645 / 0.6732 | 0.0539 / 0.0353 / 4.9402 | 2.0441 (1.9794) | 2.0244 |
| **`p50_g1_base` ★** | 0.8202 / **0.8182** / 0.4905 | **0.8333** / **0.7999** / **0.4945** | **0.7727** / **0.7183** / 0.6283 | **0.5378 (0.5374)** | **0.5248** |
| `p30_g3_ctrmix` | **0.8282** / 0.8173 / **0.4883** | 0.8293 / 0.7896 / 0.5072 | 0.7616 / 0.6958 / 0.6505 | 0.5487 (0.5490) | 0.5391 |
| `p50_g3_ctrmix` | 0.8225 / 0.8113 / 0.4946 | 0.8333 / 0.7991 / 0.5062 | 0.7722 / 0.7103 / **0.6279** | 0.5429 (0.5430) | 0.5321 |

### A1 Multi-Seed (`CenterConvNeXtSE` 92 ch, [`task_a_seeds/a1_lock/a1_lock.json`](task_a_seeds/a1_lock/a1_lock.json))
| Candidate | Mean 3s val OA / F1 / NLL | Mean 3s val_gold (84) OA / F1 / NLL | Mean 3s val_pasted OA / F1 / NLL | `mean_3nll` (cal) | 3s Logit-Ens `avg3_nll` |
|---|---|---|---|---:|---:|
| `p00_g1` | 0.8089 / 0.7865 / 0.5432 | **0.7936** / 0.7587 / 0.6971 | 0.0542 / 0.0516 / 4.2720 | 1.8374 (1.8350) | 1.8219 |
| `p50_g1` | 0.8080 / 0.8009 / 0.5766 | 0.7659 / 0.7417 / 0.7250 | **0.7887** / **0.7531** / 0.6202 | 0.6406 (0.6314) | 0.6180 |
| `p30_g3` | **0.8110** / **0.8034** / 0.5858 | 0.7817 / **0.7607** / 0.6958 | 0.7865 / 0.7347 / **0.6167** | 0.6328 (0.6234) | 0.6115 |
| **`p50_g3` ★** | 0.7991 / 0.7840 / 0.5859 | 0.7857 / 0.7543 / **0.6751** | 0.7824 / 0.7382 / 0.6343 | **0.6318 (0.6232)** | **0.5853** |

*Note on A1:* `p50_g3` beat `p30_g3` on `mean_3nll` by `0.0010` (`s43` early-stopped at ep 8, pulling mean `val_f1` to `0.7840`, still within the `-0.005` gate), while its 3-seed logit average achieved the best NLL on `val` (`0.5414`), `val_gold` (`0.6129`), `val_pasted` (`0.6015`), and `avg3_nll` (`0.5853`, F1 `0.8045`).

---

## 2. Validation-Only V2.2 Ensemble Lock ([`v22_lock/v22_val_ensemble_strategies.csv`](v22_lock/v22_val_ensemble_strategies.csv))

9-fold whole-block CV across the **27 validation blocks** (`4,399` pts; `val_gold = 84`). Locked rule: require `val_blockcv_f1 >= V21_ENS_PRIMARY (0.8212) - 0.005`, then pick lowest `val_blockcv_nll`.

| Strategy | k | val_blockcv OA / F1 / NLL | val_gold (84) OA / F1 / NLL |
|---|---:|---|---|
| `V21_ENS_PRIMARY` (ref) | 5 | **0.8309** / 0.8212 / 0.4661 | 0.7619 / 0.7306 / 0.5954 |
| **`V22_ADD_A2` ★ (locked)** | **6** | 0.8302 / 0.8236 / **0.4627** | 0.7976 / 0.7627 / 0.5652 |
| `V22_ADD_A2_A1` | 7 | 0.8279 / 0.8259 / 0.4640 | 0.7976 / 0.7584 / 0.5614 |
| `V22_SWAP_A2` | 5 | 0.8286 / 0.8220 / 0.4640 | 0.7619 / 0.7247 / 0.5594 |
| `V22_SWAP_BOTH` | 5 | 0.8284 / **0.8317** / 0.4641 | 0.7857 / 0.7511 / 0.5416 |
| `V22_SWAP_A1` | 5 | 0.8302 / 0.8305 / 0.4654 | 0.7857 / 0.7511 / 0.5753 |
| `V22_SWAP_A2_ADD_A1` | 6 | 0.8266 / 0.8269 / 0.4663 | 0.7976 / 0.7698 / 0.5566 |
| `V22_ADD_A1` | 6 | 0.8272 / 0.8246 / 0.4669 | 0.7857 / 0.7511 / 0.5855 |
| `V22_MIXED_ONLY` (ref) | 2 | 0.8195 / 0.8241 / 0.4865 | **0.8333** / **0.8042** / **0.5160** |

Locked **`V22_ENS_PRIMARY` = `V22_ADD_A2`**: equal `1/6` logit weight on `[tm56_3s, prithvi56, dynlocal56_3s, tm_large56, catboost56, v22_a2_winner_3s]` (`T_ens = 0.983835`).

---

## 3. One-Shot Spatial Test (`6,486` pts, `41` blocks — 2nd Reuse After V2.1)

*Post-hoc merge disclosure:* The 8-class Level-1 merge (`Forest` = Dense + Open forest/Scrub; `Mine land` = Active mining + Overburden dump) was designed after viewing V2.1 Spatial Test errors. Always read **10-class** results first.

| Model | 10-cls OA | ΔOA vs V2.1 (95% CI) | 10-cls Macro F1 | ΔF1 vs V2.1 (95% CI) | NLL | ECE | 8-cls OA (post-hoc) |
|---|---:|---|---:|---|---:|---:|---:|
| `v2_dynlocal` (V2 Locked) | 82.99% | `[-4.99, -0.83 pp]` | 83.73% | `[-3.32, +1.07 pp]` | 0.5540 | 0.0388 | 93.28% |
| **`V21_ENS_PRIMARY` (V2.1 Locked)** | **85.68%** | — | **85.41%** | — | 0.3900 | 0.0246 | 94.68% |
| **`V22_ENS_PRIMARY` (`V22_ADD_A2`)** | **85.80%** | **`[-0.14, +0.41 pp]`** | **85.61%** | `[-0.39, +1.07 pp]` | **0.3867** | **0.0241** | **94.71%** |
| *`V22_MIXED_ONLY` (hyp. ref)* | 84.55% | `[-2.51, +0.00 pp]` | 85.02% | `[-1.62, +0.61 pp]` | 0.4213 | 0.0301 | 93.86% |
| *`v22_a2_winner_3s` (single ref)* | 85.34% | `[-1.71, +1.30 pp]` | **85.81%** | `[-1.60, +2.18 pp]` | 0.4039 | **0.0184** | 94.00% |
| *`v22_a1_winner_3s` (single ref)* | 83.23% | `[-3.97, -1.03 pp]` | 83.12% | `[-4.24, +0.05 pp]` | 0.4887 | 0.0371 | 93.34% |

*(Note: `v22_a2_winner_3s` individually raised Active mining F1 to `68.64%` and Overburden dump F1 to `75.48%` vs V2.1's `63.68%` / `69.66%`; full per-class table in [`v22_holdout_results/v22_test_leaderboard.csv`](v22_holdout_results/v22_test_leaderboard.csv).)*

![V2 vs V2.1 vs V2.2 10-class overall accuracy on Spatial Test and Mixed AI Blind](figures/fig1_v2_v21_v22_test_blind.png)

![Spatial Test per-class F1-score for V2, V2.1, and locked V2.2](figures/fig2_v22_per_class_f1_test.png)

### Selective Prediction (`V22_ENS_PRIMARY` vs `V21_ENS_PRIMARY`, Spatial Test)
| Max-Prob Threshold | V2.1 Cov / Acc / F1 | V2.2 Cov / Acc / F1 |
|---:|---|---|
| 0.00 | 100.0% / 85.68% / 85.41% | 100.0% / 85.80% / 85.61% |
| 0.70 | 86.4% / 90.68% / 89.73% | 86.2% / **90.91%** / **90.09%** |
| 0.80 | 78.8% / 93.04% / 91.79% | 78.8% / **93.08%** / **91.98%** |
| 0.90 | 64.8% / 96.03% / 94.77% | 64.7% / **96.24%** / **95.05%** |

![Clean Spatial Test selective curve and Mixed AI Blind accuracy by confidence tier](figures/fig3_selective_prediction_curve.png)

---

## 4. Separate Blind Shift Check (`510` AI Sites — 2nd Reuse After V2.1)

| Model | 10-cls OA | ΔOA vs V2.1 (95% CI) | Area-Wtd OA | Macro F1 | NLL | `conf=1` | `conf=2,3` | `conf=3` | Water→Fallow (/70) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `v2_dynlocal` (V2 Locked) | 62.94% | `[-3.91, +2.34 pp]` | 68.24% | 62.37% | 1.1998 | 48.25% | 81.70% | 98.41% | 29 |
| **`V21_ENS_PRIMARY`** | **63.73%** | — | 68.00% | **66.83%** | 1.1600 | 49.30% | 82.14% | 98.41% | 34 |
| **`V22_ENS_PRIMARY` (`V22_ADD_A2`)** | **64.51%** | **`[0.00, +1.76 pp]`** | **68.46%** | 66.63% | **1.1366** | 50.35% | 82.59% | 98.41% | 33 |
| *`V22_MIXED_ONLY` (hyp. ref)* | 66.27% | `[0.00, +5.08 pp]` | 70.84% | 64.37% | 1.0731 | 50.70% | 86.16% | 98.41% | 29 |
| *`v22_a2_winner_3s` (single ref)* | 65.69% | `[-0.93, +4.81 pp]` | 72.02% | 63.22% | 1.1225 | 50.70% | 84.82% | 96.83% | 27 |
| *`v22_a1_winner_3s` (single ref)* | 66.47% | `[-0.20, +5.73 pp]` | 69.60% | 64.29% | 1.0931 | 51.40% | 85.71% | 98.41% | 29 |

*Hypothesis for fresh human labels (Task C only):* `V22_MIXED_ONLY` and the individual context-paste winners (`v22_a2_winner_3s`, `v22_a1_winner_3s`) showed higher OA and fewer `Water → Fallow` errors (`27–29/70` vs `33–34/70`) on the reused AI blind set, at a trade-off on clean Spatial Test OA (`83.23%–85.34%`) and blind Macro F1 (`63.22%–64.37%`). **We do not switch models on blind.** This trade-off can be tested cleanly on the independent 400-site human-labelled Task C sample once labels are frozen.

![Mixed AI Blind Water to Fallow/Barren error count out of 70 Water sites](figures/fig5_blind_water_to_fallow.png)

---

## 5. Conformal Shortlist Coverage (`40` Calibration Blocks, `6,453` pts)

> **Shortlist coverage disclosure:** Thresholds are fitted strictly on the 40 untouched pure-cell calibration blocks. Calibration-block coverage is **NOT guaranteed** on mixed sites.

| Model | Method (95% nominal) | Clean Spatial Test Cov (Size / Single / Worst) | Mixed AI Blind Cov (Size / Single / Worst) |
|---|---|---|---|
| `v2_dynlocal` | `LAC` | 95.27% (`1.548` / 55.0% / 72.2%) | 86.67% (`2.082` / 36.1% / 70.6%) |
| `V21_ENS_PRIMARY` | `LAC` | 95.67% (`1.313` / 70.4% / 87.0%) | **80.20%** (`1.539` / 57.3% / 58.6%) |
| **`V22_ENS_PRIMARY`** | **`LAC`** | **95.81%** (`1.311` / 70.5% / **88.0%**) | **80.20%** (`1.537` / 57.5% / 58.6%) |
| `V21_ENS_PRIMARY` | `Block-LAC` | 98.21% (`1.619` / 50.8% / 92.3%) | 90.00% (`2.337` / 32.9% / 70.0%) |
| **`V22_ENS_PRIMARY`** | **`Block-LAC`** | **98.23%** (`1.611` / 51.1% / 91.7%) | **90.20%** (`2.310` / 32.6% / 70.0%) |
| `V21_ENS_PRIMARY` | `Block-APS` | 98.15% (`1.963` / 44.1% / 92.3%) | **92.75%** (`3.424` / 23.1% / 82.9%) |
| `V22_ENS_PRIMARY` | `Block-APS` | 98.18% (`1.969` / 43.9% / 92.0%) | 92.35% (`3.382` / 24.9% / 80.0%) |

![95% conformal shortlist coverage on clean Spatial Test vs Mixed AI Blind](figures/fig4_shortlist_coverage_clean_vs_blind.png)

---

## 6. Related Tasks & Open Items

- **Task B (Two-level 10→8 legend, done):** [`TASK_B_RESULTS.md`](TASK_B_RESULTS.md) — `V21_ENS_PRIMARY` conditional `t90` resolved `85.6%` of clean test pixels to L2 at `90.43%` acc (`91.61%` overall hierarchical).
- **Task C (400-site sample & sheets, done):** [`TASK_C_SUMMARY.md`](TASK_C_SUMMARY.md) — `99.98%` finite coverage, `400` single `1440×960` JPEG sheets (`51.2 MB`), `0` missing panels, `0` panels `>1%` no-data.
- **Task E scorer & extractor (synthetic-tested on Kaggle CPU, done):** [`code/task_e_score_human.py`](code/task_e_score_human.py), [`code/extract_task_c_features.py`](code/extract_task_c_features.py), [`task_e_selftest/`](task_e_selftest/).
- **Result figures (Kaggle CPU offline, zero re-scoring, done):** [`figures/`](figures/) ([`figures_manifest.json`](figures/figures_manifest.json), `npz_opened: false`, `holdout_rescored: false`) generated from [`v22_holdout_results/`](v22_holdout_results/) by [`code/make_v22_figures.py`](code/make_v22_figures.py) (`daneshselwal/singrauli-v22-make-figures` v2).
- **Task D tiled inference self-test (Kaggle CPU synthetic, done):** [`code/task_d_tiled_inference.py`](code/task_d_tiled_inference.py) passed [`task_d_selftest/tiled_selftest_summary.json`](task_d_selftest/tiled_selftest_summary.json) (`PASS`, `9` tiles, `160×192`, `20 m → 10 m` resampling, `0` seam diffs, `0.0` float diff, `186.8 MB` peak RSS, `4.01 s`, zero real data / no EE).

### Open Items (No More Training Planned)
1. **400 human labels (Task C):** Danesh completes labelling on the Orchestrator's labelling page; once frozen, run `extract_task_c_features.py` + `task_e_score_human.py` on Kaggle (and compare `V22_ENS_PRIMARY`, `V21_ENS_PRIMARY`, `v2_dynlocal`, plus `V22_MIXED_ONLY` as a pre-registered secondary test). Note `catboost56` requires a deterministic CPU refit verified to `<1e-4` parity on `val`/`cal` since `b3-gbdt56` did not save `.cbm` weights.
2. **Earth Engine sign-in:** Danesh signs in so `base33` windows for the 400 sites and the district `base33` GeoTIFF stack can be exported (no local script will be run without asking Danesh first).
3. **District map:** Run [`code/export_district_base33.py`](code/export_district_base33.py) (server-side EE export to Drive) followed by [`code/task_d_tiled_inference.py`](code/task_d_tiled_inference.py) on Kaggle GPU.

Raw machine-readable holdout tables: [`v22_holdout_results/`](v22_holdout_results/). Publication PNGs: [`figures/`](figures/).
