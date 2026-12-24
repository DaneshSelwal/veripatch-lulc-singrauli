# Singrauli LULC V2.3 — Validation-Only Screening Results

> **Guardrails Verified:** All runs executed **exclusively on Kaggle** (zero local compute on Mac). **ZERO holdout touch:** Spatial Test (`6,486` pts), Mixed AI Blind (`510` sites), Calibration (`6,453` pts), and the 400 Task C sites were **never loaded, predicted, or scored**. V2.1 and V2.2 locks remain 100% untouched.
> **Split SHA-256:** `9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198` | **CV Protocol:** Exact V2.2 9-fold whole-block CV across the **27 validation blocks** (`4,399` pts; `val_gold = 84` pts) with 5,000-draw paired whole-block bootstrap 95% CIs.

> [!WARNING]
> **Multiple-Testing & Transfer Caveat:** A total of **46 distinct non-baseline ensemble candidates** were screened against `V22_ENS_PRIMARY` on only 27 validation blocks (`18` M1 `ADD`/`SWAP` from `9` seed-42 runs + `10` M2 stacking variants + `13` distinct M3 TTA variants beyond the `ALL5_TTA8_D4` parity check + `5` combined candidates; `47` including the parity row). **Validation gains (especially single-seed M1 swaps) suffer from winner's curse and may NOT transfer to held-out test or the fresh 400 human labels.**

---

## 1. Baseline Reference (Locked `V22_ENS_PRIMARY` = `V22_ADD_A2`)
- **9-fold val block-CV (`4,399` pts):** `OA = 0.83019` | `Macro F1 = 0.82356` | `NLL = 0.46267` | `ECE = 0.02843`
- **`val_gold` (`84` pts):** `OA = 0.79762` | `Macro F1 = 0.68646` | `NLL = 0.56515`
- **Confused-pair F1 (errors):** Forest (`1↔2`): `0.73864` (`312`) | Mining/OB (`7↔8`): `0.84313` (`55`) | Crop/Fallow (`3↔4`): `0.85616` (`103`).

---

## 2. Top Master Validation Leaderboard (`v23-screen-summary`, [`results/master/v23_master_val_leaderboard.csv`](results/master/v23_master_val_leaderboard.csv))

| Candidate | Group | OA | ΔOA (95% CI, pp) | Macro F1 | ΔF1 (95% CI, pp) | NLL | ΔNLL (95% CI) | `val_gold` OA / NLL | Err F / M / C |
|---|---|---:|---|---:|---|---:|---|---|---|
| **`M1_SWAP_BOTH_PLUS_M3_TTA8_D4_PROB`** | combined | **0.83496** | `+0.48 [+0.02, +1.01]` | **0.83238** | `+0.88 [-0.05, +3.12]` | **0.44103** | **`-0.0216 [-0.0381, -0.0074]`** | 0.7619 / **0.5486** | 303 / 54 / 95 |
| **`M1_SWAP_BOTH_dyn_focal_ohem_paste50_tm_cb_focal_g15`** | combined | **0.83564** | **`+0.55 [+0.06, +1.10]`** | **0.83333** | `+0.98 [-0.01, +3.31]` | **0.44246** | **`-0.0202 [-0.0356, -0.0070]`** | 0.7619 / 0.5502 | 302 / 54 / 95 |
| `M1_SWAP_BOTH_PLUS_M3_SHIFT5_WTD` | combined | 0.83428 | `+0.41 [-0.12, +1.00]` | 0.83179 | `+0.82 [-0.66, +2.78]` | 0.44261 | `-0.0201 [-0.0354, -0.0071]` | 0.7500 / 0.5507 | 304 / 54 / **94** |
| `M1_ADD_BOTH_PLUS_M3_TTA8_D4_PROB` | combined | 0.83133 | `+0.11 [-0.22, +0.51]` | 0.82616 | `+0.26 [-0.30, +0.85]` | 0.44482 | `-0.0179 [-0.0297, -0.0079]` | 0.7619 / 0.5602 | 316 / **53** / 99 |
| `M1B_SWAP_cb_focal_g15` | M1B | 0.82905 | `-0.11 [-0.38, +0.20]` | 0.82048 | `-0.31 [-1.12, +0.16]` | 0.45130 | **`-0.0114 [-0.0183, -0.0051]`** | 0.7857 / 0.5461 | 311 / 58 / 105 |
| `M1A_SWAP_focal_ohem_paste50` | M1A | 0.83246 | `+0.23 [-0.14, +0.61]` | 0.83022 | `+0.67 [-0.30, +2.30]` | 0.45205 | `-0.0106 [-0.0223, -0.0004]` | 0.7500 / 0.5679 | 307 / 54 / 98 |
| `M1A_SWAP_cb_focal_g15` | M1A | 0.83292 | `+0.27 [-0.05, +0.62]` | 0.82334 | `-0.02 [-0.76, +0.98]` | 0.45251 | **`-0.0102 [-0.0148, -0.0055]`** | 0.7857 / 0.5542 | **301** / 55 / 103 |
| `M1B_ADD_cb_focal_g15` | M1B | 0.83155 | `+0.14 [-0.10, +0.41]` | 0.82069 | `-0.29 [-1.66, +0.25]` | 0.45275 | **`-0.0099 [-0.0143, -0.0059]`** | **0.8095** / 0.5541 | 309 / 55 / 104 |
| `M3_ALL5_TTA8_D4_PROB` | M3 | 0.82951 | `-0.07 [-0.20, +0.06]` | 0.82264 | `-0.09 [-0.44, +0.06]` | 0.45858 | **`-0.0041 [-0.0064, -0.0021]`** | 0.7976 / 0.5577 | 315 / 55 / 103 |
| `M2_M6_EQ_LOGIT` (= `V22_ENS_PRIMARY`) | baseline | 0.83019 | `0.00` | 0.82356 | `0.00` | 0.46267 | `0.0000` | 0.7976 / 0.5652 | 312 / 55 / 103 |
| `M1A_SWAP_ce_base` (control) | M1A | 0.83019 | `0.00 [-0.18, +0.17]` | 0.82018 | `-0.34 [-1.57, +0.21]` | 0.46347 | `+0.0008 [-0.0012, +0.0026]` | 0.8095 / 0.5680 | 310 / 55 / 104 |

*Note:* `M1A_ADD_ce_base` (`0.46539` NLL) and `M1A_SWAP_ce_base` (`0.46347` NLL) did **not** beat V2.2, confirming the NLL reduction comes from the **CB-Focal / Focal+OHEM+Paste loss**, not from adding/swapping a seed-42 checkpoint.

---

## 3. Method-by-Method Findings

### Method 1 — CB-Focal, Confused-Pair Margin & Semi-Hard OHEM (Seed 42, `paste_sanity PASS 8/8`)
Full single-model tables: [`results/m1_dyn/m1_dynlocal_s42_table.csv`](results/m1_dyn/m1_dynlocal_s42_table.csv), [`results/m1_tm/m1_tm56_s42_table.csv`](results/m1_tm/m1_tm56_s42_table.csv), and 18-candidate block-CV: [`results/m1_blockcv/m1_blockcv_results.csv`](results/m1_blockcv/m1_blockcv_results.csv).
- **`cb_focal_g15` (`beta=0.999, gamma=1.5`)** was the most consistent winner across both architectures, significantly lowering ensemble NLL (`-0.010` to `-0.011`, CIs strictly `< 0`) while keeping `val_gold` strong (`M1B_ADD_cb_focal_g15`: `val_gold = 0.8095`).
- **`focal_ohem_paste50`** on `DynamicLocalV21` boosted single-model OA (`+0.95 pp`), F1 (`+0.65 pp`), `val_pasted` (`0.7840`), and reduced Crop↔Fallow errors (`111→83`), producing the highest combined OA/F1 (`0.8356 / 0.8333`), **but** lowered `val_gold` (`n=84`) to `0.6905` single-model / `0.7500–0.7619` ensemble.
- **`focal_pair_margin`** and **`ohem_pair_mine`** (without context paste) degraded NLL calibration and are **not** worth multi-seed runs.

### Method 2 — Stacking Meta-Learners vs Equal-Logit ([`results/m2/m2_stacking_results.csv`](results/m2/m2_stacking_results.csv))
Strict nested CV (outer 9-fold / inner 3-fold whole-block). Exact V2.2 parity verified (`0.83019 / 0.82356 / 0.46267`).
- **Clear negative result:** `M6_EQ_LOGIT` beat **every** learned stacker on OA and NLL (`M6_SIMPLEX_WTD` shrunk straight back to uniform `~1/6` at `lam=1–5`; `M6_CLASSWISE_WTD` `-0.59 pp OA`, `+0.0102 NLL`; `M6_LOGREG_RESIDUAL_L2` `-1.98 pp OA`, `+0.0470 NLL`; `M6_LOGREG_FULL_L2` `-3.21 pp OA`; `M6_LOGREG_PROB_UNC` `-3.36 pp OA`; `M6_GBDT_LGBM` `-3.46 pp OA`, `+0.2327 NLL`; `M6_GBDT_HIST` `-4.52 pp OA`, `+0.2852 NLL`).
- **Conclusion:** With only `24` training blocks per outer fold and correlated neural logits, learned stackers overfit block-specific noise. **Drop stacking.**

### Method 3 — Test-Time Augmentation ([`results/m3/m3_tta_ensemble_results.csv`](results/m3/m3_tta_ensemble_results.csv), [`results/m3/m3_tta_member_results.csv`](results/m3/m3_tta_member_results.csv))
- **Audit finding:** All 5 neural members of `V22_ENS_PRIMARY` **already used 8-view D4 TTA** (`+0.30 pp OA` over `TTA1_RAW`: `0.8272→0.8302`). Parity check vs saved `*_validation.npz` passed **5/5** (`r=1.0`, `pred_agree=1.0`, `max_abs_diff <= 0.0085`).
- **`ALL5_TTA8_D4_PROB`** (zero extra forward passes — probability-space aggregation instead of logit-space): significantly lowered NLL (`0.45858`, `-0.00409`, CI `[-0.00642, -0.00209]`), OA/F1 essentially unchanged (`-0.07/-0.09 pp`).
- **`ALL5_TTA_SHIFT4_ONLY`** (`±1 px` cardinal shifts × D4, 32 views; not in master table because `m3_best_tta_val_logits.npz` cached `TTA8_D4_PROB`, `SHIFT5_WTD`, `FULL_48`): significantly beat V2.2 on OA & F1 (**`0.83314 OA` [`+0.30 pp`, CI `[+0.05, +0.56 pp]`] / `0.82570 F1` [`+0.21 pp`, CI `[+0.05, +0.74 pp]`]**, NLL `0.46349`). Gains concentrated on ViTs (`tm_large56 +0.43 pp`, `v22_a2_winner_3s +0.30 pp`, `prithvi56 +0.18 pp`), consistent with patch-grid phase sensitivity.
- **`ALL5_TTA_ZOOM19_ONLY`** hurt badly (`-0.93 pp OA`, `+0.0303 NLL`). **Drop zoom TTA.**

---

## 4. Blocked Data-Side Levers (NOT Started)
Both require **Danesh's Earth Engine sign-in** and remain **BLOCKED**:
1. **Multi-season GEE re-extraction** (denser cloud-free temporal coverage / phenology).
2. **Full-scene semantic segmentation** (district-scale tiled `10 m` training & inference).

---

## 5. Recommended Next Step (Awaiting Approval — Zero Multi-Seed Launched)
- **Do NOT** promote single-seed M1 swaps directly. If Danesh wants to spend one focused GPU round before the 400 human labels arrive, only **two** candidates earned multi-seed (`42, 43, 44`) confirmation:
  1. **`cb_focal_g15`** on `DynamicLocalV21` + `TerraMind v1 Base` (most consistent NLL gain across both architectures while preserving `val_gold`).
  2. **`focal_ohem_paste50`** on `DynamicLocalV21` (strongest OA/F1/`val_pasted` gain, though monitor `val_gold`).
- **Free inference upgrade to test on the 400 human labels:** `TTA8_D4_PROB` (prob-space D4 averaging, zero extra compute) and `±1 px` shift TTA on ViTs (`+0.30 pp OA` on val, 4× inference cost).
- **Primary honest evaluator remains the fresh 400 human-labelled Task C sites.**
