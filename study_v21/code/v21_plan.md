# Singrauli LULC V2.1 — Accuracy Improvement & Expanded-Stack Plan

> **Status: DRAFT — NOT APPROVED.**
> Do not run Earth Engine exports, Kaggle training jobs, or `uq.sh` until Danesh explicitly approves each step.

---

## 1. Goal & Scope

Expand the Oct 2024 – May 2025 Singrauli Sentinel feature stack from **33 bands (V2)** to **54 bands (V2.1)** while keeping the original 33 bands **identical** to V2 so old and new models remain strictly comparable on the same `EPSG:32644` 10 m grid and points.

**Current export scope (approved design; script drafted, NOT yet run):**
- Export **only the 21 extra `float32` bands** now to a new Google Drive folder: `Singrauli_V21_Stack_2024_25`.
- **Deferred:** `base33` export (saved for the later district-wide mapping step).
- **Skipped for now:** optional GEE asset (`extra21_2024_25`).
- Overwrite and delete nothing in Earth Engine or Google Drive.

**Target V2 errors addressed by the 21 extra bands:**
- `Active mining` ↔ `Overburden dump` (`40.4%` error in V2 DynamicLocal) → **DEM elevation, slope, and local relief (`TPI 150 m`, `TPI 500 m`)** + **seasonal Sentinel-1 radar & temporal variance**.
- `Dense forest` ↔ `Open forest/Scrub` (`66.26%` F1 in V2 DynamicLocal) → **Sentinel-2 Red-Edge (`B6`, `B7`) + Narrow NIR (`B8A`)** across all 3 seasons (also enabling full 6-band **Prithvi-EO 2.0 300M**).

---

## 2. Earth Engine Export Tasks (`export_v21_extra21.py`)

- **Script:** [export_v21_extra21.py](file:///Users/danesh/Desktop/LULC/classification/kaggle/export_v21_extra21.py) (dry-run by default; requires explicit `--start`).
- **Grid lock:** Reads `projects/lulc-467808/assets/singrauli_v2/features_2024_25`, verifies all 33 V2 band names/order and identical per-band `EPSG:32644` `10 m` grid, and stops on any mismatch.
- **Conflict guard:** Stops if any existing Earth Engine task matches any task name or if Drive already contains files matching any task prefix inside `Singrauli_V21_Stack_2024_25`.
- **Period:** `pm` (`2024-10-01`–`2024-12-31`), `rb` (`2025-01-01`–`2025-03-15`), `sm` (`2025-03-16`–`2025-05-31`).
- **Format:** `GeoTIFF`, `float32`, `cloudOptimized=True`, `maxPixels=1e11` (server-side only; zero heavy processing on this Mac).

| Task / File Prefix | Bands | Exact Contents | Raw BBox (`float32`, ~107.26M px) | Est. Drive COG |
|---|---:|---|---:|---:|
| `sg_v21_extra_rededge9_2024_25` | 9 | `pm/rb/sm` × (`B6, B7, B8A`), `S2_SR_HARMONIZED` + Cloud Score+ (`cs_cdf >= 0.6`), scaled `0–1` | ~3.9 GB | ~1.6 – 2.0 GB |
| `sg_v21_extra_radar8_2024_25` | 8 | `pm/rb/sm` × (`S1_VV, S1_VH` medians, dB) + Oct–May (`S1_VV_std, S1_VH_std`) | ~3.4 GB | ~1.5 – 1.8 GB |
| `sg_v21_extra_terrain4_2024_25` | 4 | `COPERNICUS/DEM/GLO30` (`DEM_elev`, `DEM_slope`, `DEM_tpi150`, `DEM_tpi500`, 1 km buffer, bilinear to 10 m) | ~1.7 GB | ~0.6 – 0.9 GB |
| **Total (21 extra bands)** | **21** | **Aligned to exact V2 `features_2024_25` grid** | **~9.0 GB** | **~3.7 – 4.7 GB** |

---

## 3. Leakage Firewall & Fixed Spatial Split

- **Authoritative partition fingerprint (`roles.npz` SHA-256):**
  `9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198`
  - `train`: 25,855 pts / 163 blocks
  - `validation`: 4,399 pts / 27 blocks
  - `calibration`: 6,453 pts / 40 blocks (reserved for uncertainty phase)
  - `test`: 6,486 pts / 41 blocks (already evaluated in V2 — **never tune on `test`**)
  - `blind`: 510 AI-interpreted sites (already evaluated in V2 — **never tune on `blind`**)
- **Model/feature selection rule:** Select **every** feature subset, crop size, architecture, loss, hyperparameter, and ensemble weight strictly on **train + validation blocks** (mean validation macro F1 across seeds `42, 43, 44`).
- Fit per-channel mean/std normalization strictly on `train` (163 blocks).
- All locked V2.1 runs must export `validation.npz`, `calibration.npz`, and `test.npz` (plus `blind.npz` where applicable) in one uniform schema so the uncertainty phase reads locked outputs directly.

---

## 4. Patch Extraction & Parity Gate (Kaggle Only)

1. Attach/upload the 3 exported `extra21` Drive GeoTIFFs into a **new private Kaggle dataset** (never modify `daneshselwal/singrauli-lulc-v2-sites`).
2. Inside Kaggle, extract `21 × 21 × 21` extra patches at the **exact** 46,114 V2 training centres and 510 blind centres using the exact `EPSG:32644` transform.
3. Verify zero coordinate drift, exact row alignment (`id`, `block_id`, `y`), finite-value fractions, and channel sanity (DEM elevation range, slope ≥ 0, S1 dB range, B6/B7/B8A reflectance `0–1`).
4. Keep `V2 (33 bands)` untouched so models concatenate `[base33, extra_subset]` dynamically.

---

## 5. Controlled Validation-Only Ablations (Kaggle T4 GPUs)

### Stage A — Context Size (33 V2 bands only)
- Compare `21 × 21` (210 m, fits inside the existing 115 m block margin) vs. `15 × 15` (150 m) on `DynamicLocal` and `HybridViT` (seed 42 screen).

### Stage B — Additive Feature Ablations (Seed 42 Screen → Seeds 42, 43, 44 for Winners)
| Experiment | Channels | Primary Hypothesis | Models |
|---|---:|---|---|
| B0 (V2 ref) | 33 | Baseline reference (existing V2 validation scores) | `DynamicLocal`, `HybridViT`, `TerraMind` |
| B1 | 37 (`33 + terrain4`) | Separate active coal pits vs. raised overburden dumps & flat ash ponds | `DynamicLocal`, `HybridViT` |
| B2 | 41 (`33 + radar8`) | Capture seasonal excavation/haulage & structural changes | `DynamicLocal`, `HybridViT` |
| B3 | 42 (`33 + rededge9`) | Improve Dense vs. Open Forest/Scrub & unlock **6-band Prithvi-EO 2.0 300M** (`B2,B3,B4,B8A,B11,B12`) | `DynamicLocal`, `HybridViT`, `Prithvi-EO 2.0` |
| B4 (full) | 54 (`33 + extra21`) | Combined terrain + seasonal radar + red-edge gains | `DynamicLocal`, `HybridViT`, `ConvNeXtV2`, `TerraMind` (late-fusion + 2-block fine-tune w/ augmentations) |

### Stage C — Loss & Ensembling (Validation Blocks Only)
- Test class-balanced focal / logit-adjusted cross-entropy vs. V2 inverse square-root weighted CE on the winning Stage B input stack.
- Evaluate probability/logit blending (equal weight and validation-NLL-weighted) across the top 2–3 diverse model families (e.g., `DynamicLocal` + `HybridViT` + `TerraMind`).

---

## 6. Selection Lock, Evaluation & Later District Mapping

1. **Freeze V2.1 selection** in a new `v21_lock.md` (model, seed/ensemble, feature stack, parameters, training/inference cost, and mining-class precision/recall on validation) **before** scoring `test`.
2. **One-shot evaluation** on `test` (6,486 pts / 41 blocks) with paired whole-block bootstrap CIs against locked V2 `DynamicLocal`, plus separate `blind` reporting with explicit disclosure that `test` and `blind` were already viewed in V2 (a fresh human-reviewed sample is required for any publication-grade superiority claim over V2).
3. **Uncertainty phase (`uq.sh`):** Remains paused until approved. Run on V2 first (as drafted in `uq_lock.md`) or extend cleanly to V2.1 once V2.1 locks.
4. **District-wide mapping (later):** Export `base33` to Drive only when ready for wall-to-wall 10 m tiled GPU inference on Kaggle over the aligned 54-band stack; verify sampled map pixels match patch predictions before publishing any area totals.

---

## Approvals Required Before Next Action
- [ ] Re-authenticate Earth Engine on this Mac (`uv run --with earthengine-api earthengine authenticate --project lulc-467808`).
- [ ] Run dry run of `export_v21_extra21.py` and confirm grid, sizes, Drive quota, and zero conflicts.
- [ ] Approve `--start` to launch the 3 server-side Drive exports.
- [ ] Approve Kaggle dataset creation & Stage A/B/C training runs (separately from `uq.sh`).
