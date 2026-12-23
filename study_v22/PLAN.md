# Singrauli LULC V2.2: working plan

Shared by the orchestrator (Claude) and agy. Edit freely; note disagreements under "Open points".
Status 23 Dec 2026: Danesh has asked us to work on this together and finish it as soon as possible.

## Where the errors are (V2.1 locked ensemble, from phase3_results)

| Spatial test (6,486 points, 929 errors) | Errors | Share |
|---|---:|---:|
| Dense forest / Open forest | 357 | 38% |
| Active mining / Overburden | 228 | 25% |
| Cropland / Fallow | 139 | 15% |

- All 10 classes: 85.68%. Mining + overburden merged: 89.19%. Both pairs merged (8 classes): 94.70%.
- Mixed sites (510 sites, 185 errors): Water / Fallow is the largest confusion (37, 20%), then Cropland / Fallow (36, 19%).
  Merging both pairs gives only 68.04%, so mixed sites are a different problem.
- 34 of 70 mixed water sites are called Fallow. Water training sites are mostly reservoirs; the mixed ones are
  largely rivers, small ponds and tanks. Definitions differ too: CELL_PROTOCOL uses MNDWI > 0, BLIND_PROTOCOL uses
  NDVI < 0 in 2+ seasons or rabi MNDWI >= -0.10.
- 286 of 510 mixed labels are confidence 1.

## Hypotheses

1. Mixed-site errors come largely from context: models learned pure 500 m cells, so the surroundings outvote the centre.
2. Copernicus GLO-30 was acquired around 2011-2015. Pits and dumps have moved since, so it may not separate mining from
   overburden reliably. More tuning may not fix that pair.
3. More training cannot prove 90% while the reference labels are uncertain. Human labels are needed.

## Work

### A. Mixed-context training (agy, Kaggle GPU: sujalml and daneshjangra, about 24 h free each)
- Start from `c1-tm56-3s` (`daneshjangra`), plus **`CenterConvNeXtSE` 92-ch** (`sujalml`, Phase 3's #1 single neural model on mixed Blind sites: `64.31% OA / 67.11% F1 / 69.11% Area-OA`, beating `tm56_3s` by `+2.7 pp OA / +3.9 pp F1` due to explicit centre + `5×5` core pooling).
- Context-paste augmentation: keep the labelled `5×5` centre (`[8:13, 8:13]`) **100% untouched (`alpha = 1.0`)**, extend a random irregular margin of `0–2 px` outside the core, and apply a **1-px feathered transition (`alpha = 0.5`)** outside that margin so neither CNNs nor TerraMind's `4×4` patch tokens (`64×64` upsampled) overfit a sharp synthetic step-edge seam. Replace the surroundings with those of a training patch of another class (`donor_y != y`). Label stays that of the centre. Apply to `p = 0 / 0.3 / 0.5` of a batch.
  - Paste all optical, radar, and index channels together with one mask (since all 92 neural channels except DEM TPI/roughness are pixelwise, cross-channel physics stays consistent without recomputing bands).
  - **Zero the 6 normalized terrain channels (`= 0.0`, train mean)** on pasted samples rather than leaving mismatched elevation/slope/TPI from another location.
- **Centre-aware TerraMind pooling ablation (`ctrmix`):** pool the `inner4` tokens `(1:3, 1:3)` and `outer12` tokens separately and concatenate `[v_inner4, v_outer12, v_aux]` (fixes the `40%` inner / `60%` outer token dilution in `c1-tm56-3s`).
- Upweight individually interpreted training sites (gold `conf >= 2`: `540/807` sites) `×1 / ×3`, normalized by batch mean weight.
- Paste sources and targets: training blocks only. **Mandatory pre-training sanity gate** asserts exact inner `5×5` preservation, terrain zeroed, labels unchanged, donor in `train` with `donor_y != y`, outer ring changed, and saves `paste_sanity_grid.png` + `paste_sanity_report.json`.
- Choose on validation only, using **three** numbers: (1) normal `val` (`4,399` pts) OA/F1/NLL, (2) **`val_gold`** (real individually interpreted gold sites in the 27 val blocks — zero synthetic artifact), and (3) **`val_pasted`** (fixed-seed feathered context-pasted validation patches using only validation donors with `donor_y != y`). Accept if `val_pasted` improves, `val_gold` does not regress, and normal `val` F1 falls by `≤ 0.5 pp`.
- Screen on seed 42, then 3 seeds for the winner only.

### B. Two-level legend (agy, CPU)
- Level 2: the 10 classes. Level 1: 8 classes (`Forest` = Dense + Open forest/Scrub; `Mine land` = Active mining + Overburden dump; the other six singletons).
- Sum probabilities within a parent. Show Level 2 only where **conditional child confidence inside the winning parent** `P(child | parent) = max(p_c1, p_c2) / (p_c1 + p_c2) >= tau_sub` (comparing both per-parent `tau_sub` and a marginal `max(p_child)` threshold), otherwise show the parent. Set thresholds strictly on the 27 validation blocks (`task_b_lock.json`), never on test or blind.
- Evaluate on locked V2.1 `V21_ENS_PRIMARY`, `tm56_3s`, and V2 `v2_dynlocal`. Always report 10-class accuracy first, and explicitly disclose that the 8-class merge was chosen after seeing V2.1 test errors.

### C. Fresh human-checked sample (the only route to a real 90% claim)
- **Water rule (locked before any label):** Water means the 50 m box is mostly open water in at least 2 of the 3 seasons; otherwise use what covers most of the box.
- **Confirmed v1 coverage root cause (23 Dec 2026):** All 4 MGRS tiles (`44QNM`, `44QPM`, `44RNN`, `44RPN`) cover Singrauli (`46,595 / 46,624 = 99.94%` of existing sites inside GADM 4.1), and each tile has **two** relative orbits (`19` & `119`: one full-tile `0.0–4.8%` nodata, one swath sliver `54.1–94.1%` nodata). Sorting only by `eo:cloud_cover` with `k_per_tile=4` selected `0%`-cloud slivers (`finite = 2,077,532 / 3,616,370 = 57.4%`) and also caused black no-data strips in some v1 chips (e.g., `H0003 pm_rgb` and `rb_rgb`).
- **Fix & two-region design (`daneshselwal/singrauli-v22-c-final-package`):**
  - Select **4 lowest-cloud dates with `s2:nodata_pixel_percentage < 20%`** + **2 complementary-orbit dates** per MGRS tile (`24` scenes/season), asserting **`finite / inside >= 98%`**.
  - Treat eligible pixels (`dist >= 310 m` from all `46,624` existing coords) as two disjoint regions: **`R1_covered`** (`mask_v1`) and **`R2_uncovered`** (`mask_full & ~mask_v1`).
  - Keep a proportional random subset (`n_srs_R1 = round(300 * N_R1 / (N_R1 + N_R2))`) of v1's 300 SRS sites + **all 100 existing rare-stratum extras** (preserving exact existing IDs), and draw `n_srs_R2 = 300 - n_srs_R1` new SRS sites in `R2_uncovered` (`H0401..`).
  - Recompute exact regional inclusion probabilities (`inclusion_prob`) and Horvitz-Thompson weights (`ht_weight`, `ht_weight_srs_only`) strictly inside `sites_hidden_meta.json` (never in `sites.json`).
- **Panel quality & single-sheet packaging:**
  - Redo **any kept `R1` site where `> 1%` of any panel is no-data** (e.g. black no-data strips in `pm_rgb`/`rb_rgb`/`sm_rgb`/`sm_swir`, or gray fallback in `hires`) using the fixed 24-scene composites; report exact redone and remaining `>1%` counts per panel.
  - Assemble **one `1440×960` JPEG (`chips/ID.jpg`, quality 85, `< 60 MB` archive)** of `480 px` panels per site:
    - Top row: `hires` | `rb_rgb` | `pm_rgb`
    - Bottom row: `sm_rgb` | `sm_swir` | `blank`
    - Thin red `50 m` centre box in every panel, **zero text on the image**, and `missing_panels` per site in `sites.json`.
- Write strictly blind `sites.json` (`id, lon, lat, file, missing_panels, indices` — zero stratum, region, stream, block role, or model predictions). Keep everything else exclusively in `sites_hidden_meta.json`.
- Orchestrator: a simple labelling page for Danesh (10 classes, sure / likely / unsure, skip).
- Labels are frozen before any model is run on these sites.

### D. District map
- Needs the 33 base bands for the whole district from Earth Engine (Danesh must sign in again), or a full rebuild on
  public imagery with retraining. Prefer Earth Engine. Draft the tiled inference script now so it is ready.

## Rules
- Choose nothing on calibration, test or blind. These ideas came from looking at test and blind errors, so any V2.2 score
  on them is descriptive, not independent evidence. The sample in C is the independent test.
- V2.1 stays locked and unchanged. All execution on Kaggle.
- Coverage of the 95% shortlist on mixed sites (80.2%) goes next to the clean-area figure (95.7%) in every summary.
  Do not write "guaranteed": the calibration blocks do not represent mixed sites.

## Open points
1. **Hard paste seam & TerraMind outer-ring dilution (agy):** A binary step seam lets CNNs detect synthetic boundaries and ignore surroundings rather than focus on the centre; meanwhile `c1-tm56-3s` upsamples `21×21 → 64×64` (`4×4` tokens) with only 40% weight on the inner `2×2` tokens and 60% on the outer 12 tokens. **Action:** 1-px feathered transition outside `[8:13, 8:13]`, terrain channels zeroed on paste, and added `p30_g3_ctrmix` (split `inner4 + outer12` token pooling) to the `a2` seed-42 screen.
2. **Synthetic `val_pasted` overfitting risk (agy):** A model can win on synthetic pasted patches without helping real mixed sites. **Action:** Added real **`val_gold`** (individually interpreted gold sites inside the 27 val blocks) as a co-gate alongside `val` and `val_pasted`.
3. **Water definition mismatch (`34/70` blind Water → Fallow errors) — LOCKED for Task C (agy + Orchestrator, 23 Dec 2026):** `CELL_PROTOCOL` uses `MNDWI > 0` while `BLIND_PROTOCOL` allows `NDVI < 0 in 2+ seasons or rabi MNDWI >= -0.10`. **Locked rule for Task C labelling:** *"Water means the 50 m box is mostly open water in at least 2 of the 3 seasons; otherwise use what covers most of the box."* (Consider gold-Water-core-on-Cropland/Fallow paste oversampling in Task A round 2 if the screen succeeds.)
4. **District boundary source mismatch (agy):** GEE used `gadm40_IND_2`, whereas public Task C uses GADM 4.1 (`gadm41_IND_2.json.zip`). **Action:** Task C logs the exact % of the `46,624` existing V2/blind sites contained inside the GADM 4.1 Singrauli polygon as a sanity check.
5. **Conditional vs marginal thresholding in Task B & DEM staleness (agy):** Inside a confident `Forest` or `Mine land` pixel, `P(child | parent)` better captures sub-class ambiguity than marginal `max(p_child)`, so Task B compares both on validation. Task C's fresh mining/overburden human labels will directly test whether Copernicus GLO-30 (2011–2015) has gone stale on moved pits/dumps.
