# V2.2 Task C — Final 400-Site Sample Package Summary

> **Execution:** [`daneshselwal/singrauli-v22-c-final-package`](https://www.kaggle.com/code/daneshselwal/singrauli-v22-c-final-package) (public CPU, online, `280.1 s`).
> **Firewall:** Danesh's labels stay private with the Orchestrator until explicitly frozen. **No model has been or will be run on these 400 sites** before the freeze. Per-site hidden metadata (`sites_hidden_meta.json` — regional weights, strata, block roles) is archived **locally only** and intentionally excluded from GitHub.

## Aggregate Verification

- **Root cause of v1 43% gap (fixed):** Sorting only by `eo:cloud_cover` picked partial-swath relative orbits (`19`/`119`: `54.1–94.1%` nodata) instead of full-tile orbits (`0.0–4.8%` nodata). Switching to 4 full-tile scenes (`s2:nodata_pixel_percentage < 20%`) + 2 complementary-orbit scenes per MGRS tile (`24` scenes/season) raised seasonal coverage to:
  - `pm`: `57.45% → 100.00%`
  - `rb`: `59.16% → 99.98%`
  - `sm`: `99.96% → 100.00%`
  - **Combined finite district coverage:** **`99.98%`** (`3,615,698 / 3,616,370` 40 m pixels inside GADM 4.1 Singrauli; `99.94%` of existing `46,624` sites contained)
- **Two-region proportional allocation (`dist >= 310 m` from all `46,624` existing coords):**
  - `N_R1` (`R1_covered`, exact match `diff_vs_v1 = 0`): `1,471,395` pixels → `n_srs_R1 = 177` kept SRS + `100` kept rare-stratum extras (existing IDs preserved)
  - `N_R2` (`R2_uncovered`): `1,025,113` pixels → `n_srs_R2 = 123` new SRS (`H0401..`)
  - **Total final sites:** **`400`** (`300` proportional SRS + `100` rare extras)
- **Panel quality & packaging:**
  - Kept `R1` audit (`277` sites): `6` sites flagged `>1%` no-data on S2 panels (including `H0003`: `pm_rgb 35.5%`, `rb_rgb 3.5%`), `0` flagged on `hires` → all `6` redone with fixed 24-scene composites alongside all `123` new `R2` sites.
  - **Remaining `>1%` no-data panels across all `400` sites:** **`0`** (`{}`).
  - **Missing panels:** **`0`**.
  - **Format:** `400` single `1440×960` JPEG sheets (`chips/ID.jpg`, `quality=85`, `480 px` panels: top `hires | rb_rgb | pm_rgb`, bottom `sm_rgb | sm_swir | blank`, thin red `50 m` box, zero text).
  - **Archive size:** **`51.2 MB`** (`< 60 MB`).
- **Locked Water rule (frozen before any label):** *"Water means the 50 m box is mostly open water in at least 2 of the 3 seasons; otherwise use what covers most of the box."*
