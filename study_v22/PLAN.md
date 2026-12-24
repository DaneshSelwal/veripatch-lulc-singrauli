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
- Screen on seed 42, then 3 seeds for shortlisted candidates.

#### A2 Seed-42 Screen (`daneshjangra/singrauli-v22-a2-tm56-screen`, 5,690 s, `paste_sanity_gate` PASS 8/8)
| Config | p_paste | gold_w | pool | val OA / F1 / NLL (4,399) | val_gold OA / F1 / NLL (84) | val_pasted OA / F1 / NLL (4,399) | Mean 3-NLL |
|---|---:|---:|---|---|---|---:|---:|
| `p00_g1_base` | 0.0 | 1.0 | base | 0.8241 / 0.8015 / 0.5192 | 0.7738 / 0.7460 / 0.6610 | 0.0534 / 0.0335 / 5.0559 | 2.0787 |
| `p30_g1_base` | 0.3 | 1.0 | base | 0.8193 / 0.8112 / 0.5002 | 0.8333 / 0.7951 / 0.4910 | 0.7477 / 0.6732 / 0.7005 | 0.5639 |
| `p50_g1_base` | 0.5 | 1.0 | base | 0.8172 / 0.8215 / 0.5039 | 0.8095 / 0.7768 / 0.5315 | 0.7784 / 0.7239 / 0.6161 | 0.5505 |
| `p30_g3_base` | 0.3 | 3.0 | base | 0.8204 / 0.8135 / 0.4983 | 0.8214 / 0.7779 / 0.4705 | 0.7468 / 0.6702 / 0.7025 | 0.5571 |
| `p50_g3_base` | 0.5 | 3.0 | base | 0.8193 / 0.8183 / 0.5024 | 0.8095 / 0.7728 / 0.4939 | 0.7763 / 0.7198 / 0.6188 | 0.5384 |
| `p30_g3_ctrmix` | 0.3 | 3.0 | ctrmix | **0.8256** / **0.8245** / **0.4978** | **0.8333** / **0.8018** / 0.4764 | 0.7559 / 0.6873 / 0.6685 | 0.5476 |

- Key finding: without pasting (`p00_g1_base`), TerraMind collapses to **5.34% OA / 3.35% F1 / 5.0559 NLL** on `val_pasted` — confirming it was reading the surroundings rather than the labelled `5×5` centre.
- Orchestrator override (23 Dec 2026): rejected the original screen-rule winner `p50_g1_base` because `p30_g3_ctrmix` led on real `val` OA/F1/NLL and tied/led on `val_gold` (`n=84`, where 5 sites = `6 pp`), and all screen scores are single-seed.

#### Fixed Multi-Seed Final Selection Rule (LOCKED 23 Dec 2026, before multi-seed runs)
- **A2 candidates:** `p00_g1_base`, `p50_g1_base`, `p30_g3_ctrmix`, and untested `p50_g3_ctrmix` across **seeds `42, 43, 44`** (reusing verified seed-42 `.pt` checkpoints for the first three; 9 new training runs on `daneshjangra`, ~2.5–3.5 h).
- **Binding gate & ranking rule (applies to A2 now, and to A1 with the same rule when A1 finishes):**
  1. **Gate:** mean `val` macro F1 across seeds `42, 43, 44` must be **no more than `0.5 pp` (`0.005`) below** the `p00` baseline's mean `val` macro F1.
  2. **Ranking:** among passing candidates, select the **lowest mean of `(val_NLL + val_gold_NLL + val_pasted_NLL) / 3`**, averaged over seeds `42, 43, 44`.
  3. Also log 3-seed logit-averaged ensemble metrics (raw + val-temperature-scaled NLL) alongside per-seed means for transparency.
- **Validation-only V2.1 ensemble check:** on the 27 validation blocks (`val` 9-fold whole-block CV + `val_gold`, NEVER `test` or `blind`), test whether adding the winning 3-seed model (6-model equal logit) or swapping it in for `tm56_3s` improves `V21_ENS_PRIMARY` (`TOP5_EQ_LOGIT`).
- **Strict holdout rule:** Do **NOT** score the saved `a2_winner_test.npz` or `a2_winner_blind.npz` files yet.

#### A1 Seed-42 Screen (`sujalml/singrauli-v22-a1-conv56-screen`, `paste_sanity_gate` PASS 8/8)
| Config | p_paste | gold_w | val OA / F1 / NLL (4,399) | val_gold OA / F1 / NLL (84) | val_pasted OA / F1 / NLL (4,399) | Mean 3-NLL |
|---|---:|---:|---|---|---|---:|
| `p00_g1` | 0.0 | 1.0 | 0.8072 / 0.7877 / 0.5288 | 0.7976 / 0.7710 / 0.6789 | 0.0509 / 0.0411 / 4.2199 | 1.8092 |
| `p30_g1` | 0.3 | 1.0 | 0.8106 / 0.8008 / 0.5878 | 0.7619 / 0.6557 / 0.7422 | 0.7797 / 0.7334 / 0.6324 | 0.6541 |
| `p50_g1` | 0.5 | 1.0 | 0.8047 / 0.8046 / 0.5786 | 0.7619 / 0.7370 / 0.7292 | 0.7934 / 0.7577 / 0.6103 | 0.6394 |
| `p00_g3` | 0.0 | 3.0 | 0.7909 / 0.7959 / 0.6390 | 0.7619 / 0.7312 / 0.7689 | 0.0696 / 0.0767 / 4.2809 | 1.8963 |
| `p30_g3` | 0.3 | 3.0 | **0.8172** / **0.8068** / 0.5957 | **0.7976** / **0.7694** / **0.6964** | 0.7927 / 0.7445 / **0.6068** | **0.6330** |
| `p50_g3` | 0.5 | 3.0 | 0.8063 / 0.8054 / 0.5885 | 0.7857 / 0.7686 / 0.7344 | 0.7888 / 0.7498 / 0.6276 | 0.6502 |

- Same striking finding replicated on CNN: without pasting, `CenterConvNeXtSE` collapses to **5.09% / 6.96% OA** on `val_pasted`.
- Applying the **exact same locked 3-NLL rule** across seeds `42, 43, 44` for `p00_g1`, `p50_g1`, `p30_g3`, `p50_g3` on `daneshselwal/singrauli-v22-a1-conv56-seeds` (2× T4 parallel, reusing verified seed-42 `.pt` checkpoints; 8 new runs). Do NOT score `a1_winner_test.npz` or `a1_winner_blind.npz` yet.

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
  public imagery with retraining. Prefer Earth Engine.
- **Status (24 Dec 2026):** `task_d_tiled_inference.py` is upgraded to production quality (10-class, 8-class, two-level legend, max-prob, entropy uncertainty, LAC 95% set-size; tiled and memory-safe with halo alignment) and passed its synthetic Kaggle CPU self-test (`daneshselwal/singrauli-v22-d-tiled-selftest`: `PASS`, `9` tiles on `160×192`, `20 m -> 10 m` resampling, `0` seam pixel diffs across 4 uint8 layers, `0.0` float diff across 2 float32 layers, `phys21_helper: PASS`, `twolevel_invariants: PASS`, `186.8 MB` peak RSS, `4.01 s`; proof committed in [`task_d_selftest/tiled_selftest_summary.json`](task_d_selftest/tiled_selftest_summary.json)). Ready to run once Danesh signs in to Earth Engine and exports `base33`.

### E. Human-labelled Task C Scoring Protocol (locked before labelling ends)
- `task_e_score_human.py` (offline Kaggle CPU, deterministic `SEED=42`):
  - **Primary estimator:** 6-stratum Hájek ratio estimator merging `(region, stratum)` (`R1:S0`, `R1:S1`, `R1:S2`, `R1:S3` with FPC `1 - n_h/N_h`, `R1:S4` combining 1 SRS + 25 extra, `R2:SRS`).
  - **95% CIs:** stratified Taylor-linearization with FPC (primary), 5,000-draw design-stratified bootstrap (shared draws across models), and 5 km block-cluster bootstrap (spatial-correlation sensitivity), plus pure 300-site SRS cross-check and Kish `n_eff` warnings (`< 10`).
  - **Partial-labelling mode (`k < 400`):** conditional post-stratification within the 6 strata using `label_page/sites.json` order (`w_adj = w * n_h / k_h`), emitting explicit `NON_PREFIX_WARNING` / `MISSING_STRATA_WARNING` plus `400/k` diagnostic.
  - **Open `cannot-tell` (`label == 0`) accounting:** counts, weighted share, labelled-only accuracy, and Manski lower/upper sensitivity bounds (`all_wrong` / `all_right`).
  - **Outputs:** 10-class accuracy first, 8-class accuracy (post-hoc merge disclosed), per-class User's & Producer's accuracy, breakdowns by confidence (`conf=1,2,3`), region, and outside training blocks (`block_role != 'train'`), 95% conformal shortlist coverage (thresholds strictly frozen on 40 untouched calibration blocks; NOT guaranteed on mixed Task C sites), and paired model differences.
- `extract_task_c_features.py`: dry-run-default GEE `base33` extractor (`projects/lulc-467808/assets/singrauli_v2/features_2024_25`, exact `EXPECTED_BANDS_33` & `10 m` grid) + Kaggle CPU `terrain6` + `rededge9` + `radar8` extractor matching training bit-for-bit (with pre-fill STAC NaN and GEE boundary NaN audits). Neither script touches labels or runs any model on the 400 Task C sites before freeze.

### Final Status (24 Dec 2026 — Training Closed)
- **Results:** [`RESULTS.md`](RESULTS.md) | **Log:** [`EXPERIMENTS_LOG.md`](EXPERIMENTS_LOG.md) | **Lock:** [`v22_lock/v22_lock.json`](v22_lock/v22_lock.json) (`19779fd`).
- Locked `V22_ENS_PRIMARY` (`V22_ADD_A2`): Test **`85.80%`** vs V2.1 `85.68%` (`[-0.14, +0.41 pp]`, no meaningful gain); Blind **`64.51%`** vs `63.73%` (`[0.00, +1.76 pp]`, small gain). 90% 10-class target **not met**. Test and Blind were used for the **second time after V2.1**. No switch to `V22_MIXED_ONLY` or single models (kept only as hypotheses for the fresh 400 human labels).
- **Open items (no more training):** (1) 400 human labels (Task C / Task E scoring), (2) Earth Engine sign-in, (3) District map (`export_district_base33.py` + `task_d_tiled_inference.py`).

## Rules
- Choose nothing on calibration, test or blind. These ideas came from looking at test and blind errors, so any V2.2 score
  on them is descriptive, not independent evidence. The sample in C is the independent test.
- V2.1 stays locked and unchanged. All execution on Kaggle.
- **Firm Mac execution rule (Danesh, 23 Dec 2026):** Never run any work on this Mac: no training, no inference, no tests, no data processing, no map or patch extraction, no package installs, not even small checks with real data. All of that runs on Kaggle. On this Mac only edit files, use `git`, and use the Kaggle CLI to start jobs, check status, and fetch small result files. The Earth Engine step counts too: do not start `run_after_gee_signin.sh` or any other local script without asking Danesh first.
- Coverage of the 95% shortlist on mixed sites (80.2%) goes next to the clean-area figure (95.7%) in every summary.
  Do not write "guaranteed": the calibration blocks do not represent mixed sites.

## Open points
1. **Hard paste seam & TerraMind outer-ring dilution (agy):** A binary step seam lets CNNs detect synthetic boundaries and ignore surroundings rather than focus on the centre; meanwhile `c1-tm56-3s` upsamples `21×21 → 64×64` (`4×4` tokens) with only 40% weight on the inner `2×2` tokens and 60% on the outer 12 tokens. **Action:** 1-px feathered transition outside `[8:13, 8:13]`, terrain channels zeroed on paste, and added `p30_g3_ctrmix` (split `inner4 + outer12` token pooling) to the `a2` seed-42 screen.
2. **Synthetic `val_pasted` overfitting risk (agy):** A model can win on synthetic pasted patches without helping real mixed sites. **Action:** Added real **`val_gold`** (individually interpreted gold sites inside the 27 val blocks) as a co-gate alongside `val` and `val_pasted`.
3. **Water definition mismatch (`34/70` blind Water → Fallow errors) — LOCKED for Task C (agy + Orchestrator, 23 Dec 2026):** `CELL_PROTOCOL` uses `MNDWI > 0` while `BLIND_PROTOCOL` allows `NDVI < 0 in 2+ seasons or rabi MNDWI >= -0.10`. **Locked rule for Task C labelling:** *"Water means the 50 m box is mostly open water in at least 2 of the 3 seasons; otherwise use what covers most of the box."* (Consider gold-Water-core-on-Cropland/Fallow paste oversampling in Task A round 2 if the screen succeeds.)
4. **District boundary source mismatch (agy):** GEE used `gadm40_IND_2`, whereas public Task C uses GADM 4.1 (`gadm41_IND_2.json.zip`). **Action:** Task C logs the exact % of the `46,624` existing V2/blind sites contained inside the GADM 4.1 Singrauli polygon as a sanity check.
5. **Conditional vs marginal thresholding in Task B & DEM staleness (agy):** Inside a confident `Forest` or `Mine land` pixel, `P(child | parent)` better captures sub-class ambiguity than marginal `max(p_child)`, so Task B compares both on validation. Task C's fresh mining/overburden human labels will directly test whether Copernicus GLO-30 (2011–2015) has gone stale on moved pits/dumps.
6. **Subtle nuances in the fixed A2/A1 3-NLL multi-seed selection rule (agy, 23 Dec 2026):**
   - *Synthetic `val_pasted` leverage:* equal 1/3 weight on `val_pasted` NLL gives a synthetic, terrain-zeroed distribution the same weight as real `val` (`n=4,399`) and real `val_gold` (`n=84`). On seed 42, `p50_g3_base` beats `p30_g3_ctrmix` on raw 3-NLL (`0.5384` vs `0.5476`) purely via `val_pasted` NLL (`-0.0497`), despite losing on both real `val` and `val_gold`.
   - *`p=0.5` training-mix advantage:* higher `p_paste` matches the synthetic `val_pasted` test distribution more closely than `p=0.3`, so `p50_*` candidates are structurally favored on `val_pasted`.
   - *Raw vs temperature-scaled NLL:* raw NLL penalizes slight over/under-confidence; log val-temperature-scaled 3-NLL alongside raw 3-NLL to check whether rankings are calibration-sensitive.
   - *Per-seed mean vs 3-seed logit average:* ranking uses per-seed mean 3-NLL (as locked), whereas deployment uses the 3-seed logit average; we report both and keep `val_gold` (`n=84`) sample size uncertainty explicit.
   - *Missing `catboost56` model weights for Task E:* `b3-gbdt56` saved `.npz` predictions only (no `.cbm`), unlike all neural `TOP5_EQ_LOGIT` members and `v2_dynlocal`, so scoring `V21_ENS_PRIMARY` on the 400 Task C sites requires a deterministic CPU refit of `catboost56` verified to `<1e-4` parity on `validation`/`calibration`.
