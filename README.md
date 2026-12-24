> ### V2.2 Study Update — Training Closed (24 December 2026)
> - **Results & honest verdict:** [study_v22/RESULTS.md](study_v22/RESULTS.md) · **Experiment log:** [study_v22/EXPERIMENTS_LOG.md](study_v22/EXPERIMENTS_LOG.md) · **Plan & rules:** [study_v22/PLAN.md](study_v22/PLAN.md)
> - **Supporting tasks:** [Two-level legend (Task B)](study_v22/TASK_B_RESULTS.md) · [400-site sample summary (Task C)](study_v22/TASK_C_SUMMARY.md) · [`study_v22/code/`](study_v22/code/)
> - **Key outcome (reused test/blind — 2nd use after V2.1):** Locked `V22_ENS_PRIMARY` (`V22_ADD_A2`, 6 equal-logit models) scored **85.80%** Spatial Test 10-class OA vs **85.68%** for V2.1 (`95% CI [-0.14, +0.41 pp]`, no meaningful gain) and **64.51%** vs **63.73%** on mixed AI Blind (`95% CI [0.00, +1.76 pp]`, small gain). **The 90% 10-class accuracy target is not met.** 95% conformal shortlist (`LAC`) covers **95.81%** on clean Spatial Test vs **80.20%** on mixed Blind (not guaranteed on mixed sites).
> - **Open items (no more training):** (1) **400 human labels** (Task C / `task_e_score_human.py`), (2) **Earth Engine sign-in**, (3) **District map**.
>
> ### V2 & V2.1 Classification Study Update (22 December 2026)
> - **Study hub & V2 baselines:** [study_v21/README.md](study_v21/README.md)
> - **Live V2.1 experiment tracker:** [study_v21/EXPERIMENTS_LOG.md](study_v21/EXPERIMENTS_LOG.md)
> - **Reports:** [Technical Study PDF](study_v21/reports/Singrauli-LULC-Classification-Study.pdf) · [Plain-Language Visual Guide PDF](study_v21/reports/Singrauli-LULC-Complete-Guide.pdf)
> - **V2.1 code & locks:** [`study_v21/code/`](study_v21/code/) (original VeriPatch V2 files below remain unchanged)
> - **Strict firewall:** All feature/model tuning uses `train` (163 blocks) + `validation` (27 blocks) only; `calibration`, `test`, and `blind` remain untouched during development.

---

# VeriPatch — Visually Verified multi-scale Patch sampling for LULC (Singrauli, India)

**VeriPatch** is the method used to build a fully eye-checked training/validation set of Sentinel-1/2 image patches
for 10-class land-use/land-cover mapping of Singrauli district (MP, India), 2024-25.

**Data (patches):** Kaggle dataset [`daneshselwal/singrauli-lulc-v2-sites`](https://www.kaggle.com/datasets/daneshselwal/singrauli-lulc-v2-sites)
This repo holds the code, labelling protocols and all label tables needed to rebuild it.

## Method in 4 steps
1. **Zoom out (mark):** the district is cut into 5 km blocks, each a 10×10 grid of 500 m cells. Cells dominated
   (≥ ~60 %) by one class are marked on high-res basemap + Sentinel-2 views.
2. **Zoom in (verify):** each marked cell is opened with 25 sample points (100 m apart) plus seasonal NDVI/MNDWI;
   the cell class is confirmed or corrected, and points that are not that class are dropped.
3. **Patch extraction:** a 21×21-pixel (210 m, 10 m pixels) × 33-band window is cut from Google Earth Engine around
   every kept point and every gold site. Models train on the central 15×15 (150 m).
4. **Blind validation:** 510 stratified-random points, ≥250-300 m from any training cell/site, labelled blind by two
   labellers (Claude + agy agent) with adjudication; stratum areas kept for area-weighted accuracy.

No classifier output is ever used to make a label. Every label is visually checked.

## Patch counts
| # | Class | Training patches | Blind test |
|---|---|---|---|
| 1 | Water | 1,616 | 70 |
| 2 | Dense forest | 12,933 | 77 |
| 3 | Open forest/Scrub | 6,818 | 65 |
| 4 | Cropland | 11,689 | 118 |
| 5 | Fallow/Barren | 5,629 | 85 |
| 6 | Settlement | 1,479 | 20 |
| 7 | Industrial | 917 | 34 |
| 8 | Active mining | 2,602 | 29 |
| 9 | Overburden dump | 1,762 | 6 |
| 10 | Fly-ash pond | 669 | 6 |
| | **Total** | **46,114** | **510** |

Training = 807 gold sites (50 m, checked closely) + 45,307 points from 2,045 verified cells.
Split by `block_id` (5 km), never at random — patches in one cell overlap.

## Layout
- `protocols/` — CLASS_KEY, CELL_PROTOCOL (zoom-out/zoom-in rules), BLIND_PROTOCOL
- `scripts/` — GEE feature export, tile/sheet rendering, cell & patch extraction, blind sampling
- `labels/` — gold sites, cell marks/labels, cell sample metadata, blind labels (both labellers + final)
- `labelling_agent/` — teaching prompts and driver scripts for the agy labelling agent
- `training/` — patch-CNN with block-grouped spatial CV; `results/` — its CV results

## Known gaps
- Overburden dump and fly-ash have only 6 blind points each.
- agy second labels cover 204/510 blind points (quota); the rest are single-labelled.
