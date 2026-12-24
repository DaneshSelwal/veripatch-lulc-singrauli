# Singrauli LULC V2.3 — Validation-Only Screening Plan

**Date:** 24 Dec 2026  
**Status:** Screening only (seed-42 / CPU-first — **zero multi-seed GPU training approved yet**).

## Strict Rules & Guardrails
- **Kaggle only, zero local compute on Mac:** All training, inference, CV, and verification run on Kaggle kernels.
- **ZERO holdout touch:** Neither Spatial Test (`6,486` pts), Mixed AI Blind (`510` sites), Calibration (`6,453` pts), nor the 400 Task C sites are loaded, predicted, or scored anywhere in V2.3. All kernels call `load_v2_21x21(root, load_blind=False)` and assert `EXPECTED_FP = 9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198`.
- **V2.1 and V2.2 remain 100% locked and untouched.** Baseline reference: `V22_ENS_PRIMARY` (`V22_ADD_A2`: 9-fold val block-CV `0.8302 OA / 0.8236 Macro F1 / 0.4627 NLL`, `val_gold = 0.7976 OA / 0.7627 F1 / 0.5652 NLL`).
- **Exact CV protocol:** Same 9-fold whole-block CV across the 27 validation blocks (`4,399` pts; `val_gold = 84` pts) with 5,000-draw paired whole-block bootstrap 95% CIs.
- **Transfer caveat:** Any validation gain is screening evidence only and **may not transfer** to held-out test or the fresh 400 human labels.

## Methods Screened (Existing 56-Band Patches)

### 1. Class-Balanced / Focal Loss + Confused-Pair Margin + Semi-Hard OHEM (Seed 42)
Targeted at the three dominant confused pairs: **Dense ↔ Open forest** (`1↔2`), **Cropland ↔ Fallow** (`3↔4`), and **Active mining ↔ Overburden** (`7↔8`).
- **1A — `DynamicLocalV21` (92 ch, `sujalml/singrauli-v23-m1-dynlocal-s42`, 2× T4):** `ce_base`, `cb_focal_g15` (`beta=0.999, gamma=1.5`), `focal_pair_margin` (`+0.35 * softplus(z_partner - z_y + 0.5)`), `ohem_pair_mine` (`gamma=1.0`, `+0.25 * pair_margin`, semi-hard guard `p_true >= 0.03`), and `focal_ohem_paste50` (`+ V2.2` feathered context-paste `p=0.5`, terrain `[75:81]` zeroed).
- **1B — `TerraMind v1 Base` (10b S2 + 3s S1 + 27-ch aux CNN, `daneshjangra/singrauli-v23-m1-tm56-s42`, 2× T4):** `cb_focal_g15`, `focal_pair_margin`, `ohem_pair_mine`, `focal_ohem_paste50`.

### 2. Stacking Meta-Learners vs Equal-Logit (`daneshselwal/singrauli-v23-m2-stacking-val`, CPU)
Strict nested whole-block CV (outer 9-fold = 24 train / 3 held-out blocks; inner 6-fold = 4 blocks/fold for hyperparameters / early stopping) on the locked 6-member `V22_ADD_A2` logits (plus a 7-member ablation adding `v22_a1_winner_3s`):
- `EQ_LOGIT` (parity assertion vs locked V2.2), `SIMPLEX_WTD`, `CLASSWISE_WTD`, `LOGREG_RESIDUAL_L2`, `LOGREG_FULL_L2`, `LOGREG_PROB_UNC`, `GBDT_LGBM`, `GBDT_CATBOOST`.

### 3. Test-Time Augmentation (`daneshselwal/singrauli-v23-m3-tta-val`, T4 GPU)
- **Important audit finding:** All 5 neural members of `V22_ENS_PRIMARY` (`tm56_3s`, `prithvi56`, `dynlocal56_3s`, `tm_large56`, `v22_a2_winner_3s`) **already use 8-view D4 dihedral TTA** (4 rotations × 2 flips), and `catboost56` concentric-ring features are D4-invariant.
- We verify exact D4-8 parity against saved `*_validation.npz` logits, quantify `TTA1_RAW` vs `TTA8_D4` (logit-avg) vs `TTA8_D4_PROB` (prob-avg), and screen **beyond-D4 TTA**: `±1 px` (`±10 m`) cardinal shifts × D4 (`32` views), central `19×19 → 21×21` zoom × D4 (`8` views), and weighted combinations (`TTA_SHIFT5_EQ`, `TTA_SHIFT5_WTD`, `TTA_ZOOM19_WTD`, `TTA_FULL_48`).

## Blocked Data-Side Levers (DO NOT START)
These require **Danesh's Earth Engine sign-in** and are strictly **BLOCKED**:
1. **Multi-season GEE re-extraction** (richer phenology / denser cloud-free time series).
2. **Full-scene semantic segmentation** (district-scale tiled training/inference on full `10 m` imagery).
