# Singrauli LULC V2.1 — Phase 3 Locked Evaluation & Conformal UQ Results

> **Execution:** [`daneshselwal/singrauli-v21-phase3-eval-uq`](https://www.kaggle.com/code/daneshselwal/singrauli-v21-phase3-eval-uq) (public CPU kernel, offline, `77.2 s`, `14` attached kernels, `roles.npz` SHA-256 `9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198` verified identically across all 14 kernels; `wave2` vs `locked` `DynamicLocal` parity `0.00e+00`).

> **Disclosures (Read First):**
> 1. Spatial `test` (6,486 pts / 41 blocks) and `blind` (510 sites) were previously viewed in V2 (December 2026). All V2.1 feature engineering, model selection, temperature scaling, and ensemble locking ran **strictly on `train` (163 blocks) and `validation` (27 blocks)** — `v21_lock.json` was written *before* `test` or `blind` were loaded in Phase 3 — but a fresh, human/field-verified sample is required for any independent superiority claim.
> 2. Extra bands (`rededge9`, `radar8`) came from public Microsoft Planetary Computer STAC rather than GEE originals (`S2 pm_B8 r=0.9391, bias=-0.0076`; `S1 VV r=0.8741, bias=+1.536 dB`, `gamma0` RTC vs `sigma0` GRD and 20 m compositing). Terrain (`terrain6`) came from AWS Copernicus DEM GLO-30.

---

## 1. Validation-Locked Ensemble (`v21_lock.json`)

Selected strictly by **lowest 9-fold whole-block CV NLL** across the 27 validation blocks (3 whole blocks per fold, 12 candidate strategies evaluated):

- **Strategy:** `TOP5_EQ_LOGIT` (equal `0.20` logit weight across top 5 distinct families by validation calibrated NLL; post-ensemble temperature `T = 0.9856`, zero class bias)
- **Members (`0.20` each):**
  1. `tm56_3s` — `TerraMind v1 Base` (10b S2 + 3s S1 + 27-ch aux CNN, 3 seeds)
  2. `tm_large56` — `TerraMind v1 Large` 300M (10b S2 + 3s S1 + 30-ch aux CNN, 2 seeds)
  3. `prithvi56` — `Prithvi-EO 2.0 300M` (6b `+B8A` + 30-ch aux CNN, 2 seeds)
  4. `dynlocal56_3s` — `DynamicLocalV21` (92 ch, 3 seeds)
  5. `catboost56` — `CatBoost` (508 multi-scale tabular features, 5-fold train-CV)
- **9-fold Validation Block-CV (OOF):** **`OA = 83.11%`**, **`Macro F1 = 82.13%`**, **`NLL = 0.4622`** (beat every single model and all 11 other ensemble strategies, including simplex-optimized and bias-tuned variants)

---

## 2. One-Shot Spatial Test Leaderboard (`6,486` pts, `41` unseen 5 km blocks)

Paired 95% CIs are **5,000-draw whole-block bootstrap** differences vs locked V2 `DynamicLocal` (`seed 44`).

| Model | Group | Test OA | ΔOA vs V2 (95% CI) | Test Macro F1 | ΔF1 vs V2 (95% CI) | Test NLL | Test ECE |
|---|---|---:|---|---:|---|---:|---:|
| `v2_dynlocal` (primary V2) | V2 Locked | 82.99% | — | 83.73% | — | 0.5635 | 0.0582 |
| `v2_hybrid` | V2 Locked | 82.41% | — | 83.56% | — | 0.5660 | 0.0591 |
| `v2_terramind` | V2 Locked | 83.80% | — | 83.10% | — | 0.5144 | 0.0444 |
| **`V21_ENS_PRIMARY` (`TOP5_EQ_LOGIT`)** | **V2.1 Locked** | **85.68%** | **`[+0.83, +4.99 pp]`** | **85.41%** | `[-1.07, +3.32 pp]` | **0.3900** | **0.0246** |
| `V21_ENS_EQ_ALL` (15 models) | V2.1 Ref | 84.91% | `[+0.47, +3.38 pp]` | 85.07% | `[-1.10, +3.22 pp]` | 0.4042 | 0.0355 |
| **`tm56_3s`** (TerraMind Base 3s) | V2.1 Single | **86.19%** | **`[+1.21, +5.35 pp]`** | **86.52%** | `[-0.95, +4.99 pp]` | 0.4131 | 0.0174 |
| `tm_large56` (TerraMind Large 2s) | V2.1 Single | 85.83% | `[+0.88, +5.47 pp]` | 85.86% | `[-0.63, +4.26 pp]` | 0.4515 | 0.0196 |
| `tm56_b4` (TerraMind Base 1s) | V2.1 Single | 85.43% | `[+0.31, +4.66 pp]` | 85.84% | `[-1.60, +4.18 pp]` | 0.5062 | 0.0231 |
| `lgbm56` (508 tabular feats) | V2.1 Single | 84.78% | `[+0.19, +3.40 pp]` | 84.65% | `[-2.42, +2.48 pp]` | 0.4106 | 0.0123 |
| `catboost56` (508 tabular feats) | V2.1 Single | 84.54% | `[+0.11, +3.00 pp]` | 84.22% | `[-1.98, +2.83 pp]` | **0.3896** | **0.0124** |
| `xgb56` (508 tabular feats) | V2.1 Single | 84.34% | `[-0.24, +3.04 pp]` | 84.11% | `[-2.79, +1.88 pp]` | 0.4062 | 0.0137 |
| `prithvi56` (Prithvi-EO 2.0 300M) | V2.1 Single | 84.32% | `[-1.14, +4.02 pp]` | 84.15% | `[-2.36, +2.36 pp]` | 0.4943 | 0.0360 |
| `centerconv39_3s` (GEE+DEM 60ch) | V2.1 Single | 83.49% | `[-1.48, +2.53 pp]` | 83.25% | `[-1.61, +1.66 pp]` | 0.4761 | 0.0250 |
| `dynlocal56_3s` (92ch) | V2.1 Single | 83.33% | `[-1.77, +2.28 pp]` | 83.37% | `[-2.42, +2.41 pp]` | 0.4581 | 0.0299 |
| `stvit39_3s` (GEE+DEM 60ch) | V2.1 Single | 83.32% | `[-1.65, +2.43 pp]` | 83.43% | `[-2.18, +1.64 pp]` | 0.4933 | 0.0331 |
| `stvit56_cv3` (92ch) | V2.1 Single | 83.21% | `[-1.31, +1.68 pp]` | 83.75% | `[-2.07, +2.34 pp]` | 0.4576 | 0.0394 |
| `conv56_3s` (92ch) | V2.1 Single | 82.79% | `[-2.79, +2.36 pp]` | 83.21% | `[-2.72, +3.38 pp]` | 0.5283 | 0.0332 |

### Per-Class Spatial Test F1 Comparison (Key Gains)

| Class | V2 `DynamicLocal` | V2.1 `ENS_PRIMARY` | V2.1 `tm56_3s` | Gain (best vs V2) |
|---|---:|---:|---:|---:|
| Water | 98.00% | 97.80% | 98.02% | +0.02 pp |
| Dense forest | 87.36% | **90.15%** | 89.84% | **+2.79 pp** |
| **Open forest/Scrub** | 66.26% | **74.20%** | 74.02% | **+7.95 pp** |
| Cropland | 91.30% | 92.20% | **92.50%** | +1.20 pp |
| Fallow/Barren | 83.65% | **86.53%** | 86.25% | **+2.88 pp** |
| Settlement | 82.85% | 86.59% | 85.07% (`prithvi56` **87.67%**) | **+4.82 pp** |
| Industrial | 95.08% | 93.26% | 94.24% (`centerconv39_3s` **97.30%**) | +2.22 pp |
| **Active mining** | 60.27% | 63.68% | **70.89%** | **+10.62 pp** |
| Overburden dump | 72.53% | 69.66% | 74.32% (`catboost56` **74.73%**) | +2.20 pp |
| Fly-ash pond | 100.00% | 100.00% | 100.00% | 0.00 pp |

---

## 3. Selective Prediction Curve (`V21_ENS_PRIMARY` on Spatial Test)

Directly quantifies what fraction of pixels achieve ≥90%, ≥92%, or ≥95% accuracy automatically when low-confidence predictions are flagged for review:

| Max-Prob Threshold | Accepted Pixels | Coverage | Accuracy | Macro F1 |
|---:|---:|---:|---:|---:|
| 0.00 (all pixels) | 6,486 | 100.0% | 85.68% | 85.41% |
| 0.50 | 6,339 | 97.7% | 86.70% | 86.57% |
| 0.60 | 5,992 | 92.4% | 88.60% | 88.18% |
| **0.70** | **5,601** | **86.4%** | **90.68%** | **89.73%** |
| **0.75** | **5,374** | **82.9%** | **91.85%** | **90.77%** |
| **0.80** | **5,114** | **78.8%** | **93.04%** | **91.79%** |
| **0.85** | **4,735** | **73.0%** | **94.61%** | **93.16%** |
| **0.90** | **4,205** | **64.8%** | **96.03%** | **94.77%** |
| 0.95 | 3,282 | 50.6% | 97.44% | 95.81% |

---

## 4. Separate Blind Shift Check (`510` AI-Interpreted Sites)

Blind labels are AI-interpreted with no field verification (`286/510` low confidence `conf=1`; `204` double-read at `74.5%` agreement; `Overburden dump` and `Fly-ash pond` have only 6 sites each).

| Model | Blind OA | ΔOA vs V2 (95% CI) | Area-Wtd OA | Blind Macro F1 | `conf=2,3` OA | `conf=3` OA |
|---|---:|---|---:|---:|---:|---:|
| `v2_dynlocal` | 62.94% | — | 68.24% | 62.37% | 81.70% | 98.41% |
| **`V21_ENS_PRIMARY`** | **63.73%** | `[-2.34, +3.91 pp]` | 68.00% | **66.83%** | **82.14%** | 98.41% |
| `conv56_3s` | **64.31%** | `[-1.82, +4.82 pp]` | 69.11% | **67.11%** | 83.48% | 98.41% |
| `xgb56` | 63.53% | `[-2.56, +3.93 pp]` | **70.02%** | 62.36% | **87.05%** | **100.00%** |

*Honest note:* All V2.1 models remain around 61–65% overall on the 510 mixed AI blind set because the dominant bottleneck there is mixed/low-confidence labels (`conf=1` = 286/510), not model capacity — on `conf=3` sites (n=63), `V21_ENS_PRIMARY` hits `98.4%` and `GBDT56` hits `100.0%`.

---

## 5. Conformal Prediction UQ (`40` Untouched Calibration Blocks, `6,453` pts)

Comparison of **`V21_ENS_PRIMARY`** vs locked V2 **`v2_dynlocal`** (`T_v2 = 1.1251`) on **Spatial Test** (5,000-draw whole-block bootstrap 95% CIs; 5-fold calibration CV in `phase3_results/stage6_uq_cal_block_cv.csv`):

| Method (Nominal) | Model | Point Coverage (95% CI) | Mean Set Size | Singleton Rate | Singleton Acc | Worst-Class Cov |
|---|---|---:|---:|---:|---:|---:|
| `LAC` (95%) | `v2_dynlocal` | 95.27% `[92.52, 97.65]` | 1.548 | 55.0% | 93.35% | 72.22% |
| **`LAC` (95%)** | **`V21_ENS_PRIMARY`** | **95.67% `[94.24, 97.19]`** | **1.313** | **70.4%** | **94.86%** | **87.04%** |
| `LAC` (90%) | `v2_dynlocal` | 89.45% `[85.39, 93.34]` | 1.175 | 83.0% | 88.18% | 63.27% |
| **`LAC` (90%)** | **`V21_ENS_PRIMARY`** | **89.93% `[86.36, 93.43]`** | **1.104** | **89.5%** | **89.17%** | **75.93%** |
| `APS` (95%) | `v2_dynlocal` | 94.48% `[90.95, 97.36]` | 1.815 | 40.9% | 90.80% | 65.74% |
| **`APS` (95%)** | **`V21_ENS_PRIMARY`** | **95.67% `[94.66, 96.74]`** | **1.529** | **58.8%** | **95.81%** | **89.51%** |
| `Block-LAC` (95%) | `v2_dynlocal` | 97.29% `[95.28, 98.88]` | 2.148 | 32.2% | 94.49% | 76.85% |
| **`Block-LAC` (95%)** | **`V21_ENS_PRIMARY`** | **98.21% `[97.48, 98.96]`** | **1.619** | **50.8%** | **97.42%** | **92.28%** |
| `Block-APS` (90%) | `v2_dynlocal` | 91.09% `[87.29, 94.44]` | 1.403 | 64.5% | 90.82% | 62.65% |
| **`Block-APS` (90%)** | **`V21_ENS_PRIMARY`** | **93.00% `[91.54, 94.49]`** | **1.359** | **67.0%** | **94.16%** | **85.49%** |

On the **510 AI Blind sites**, marginal `LAC` under-covers due to domain shift and label ambiguity (`V21_ENS_PRIMARY`: `80.20%` at nominal 95%), while **`Block-APS` at 95% achieves `92.75%`** (set size `3.424`) and **`Block-LAC` at 95% achieves `90.00%`** (set size `2.337`). On high-confidence **`conf=3` sites (`n=63`)**, `V21_ENS_PRIMARY` `LAC` achieves **`100.0%` coverage** at both 90% and 95% nominal (`1.048` / `1.143` set size; `95.2%` / `85.7%` singletons).

> *Raw machine-readable tables:* [`phase3_results/`](phase3_results/) (`v21_lock.json`, leaderboards, selective curve, full confusion matrices, conformal UQ summaries).
