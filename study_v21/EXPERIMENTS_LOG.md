# Singrauli LULC V2.1 — Live Experiments Log

> **Leakage rule:** Every Wave A / Wave B row reports **Validation-only** metrics (27 unseen 5 km blocks, 4,399 pts, split SHA-256 `9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198`). Spatial `test` and `blind` metrics are locked until final selection.

| Timestamp (UTC) | Wave | Kaggle Kernel (Public) | Features & Crop | Val Macro F1 | Val OA | Key Per-Class Val F1 (Min / OB / DF / OF / Set) | Status & Notes |
|---|---|---|---|---:|---:|---|---|
| 2026-12-17 | V2 Wave 1 | [singrauli-vision-spatial-trials](https://www.kaggle.com/code/daneshselwal/singrauli-vision-spatial-trials) | V2 33 ch, 15×15 (150 m) | 77.54% | 81.13% | — | Baseline `DynamicLocal` (seed 42) |
| 2026-12-17 | V2 Wave 1 | [singrauli-vision-spatial-trials](https://www.kaggle.com/code/daneshselwal/singrauli-vision-spatial-trials) | V2 33 ch, 15×15 (150 m) | 76.70% | 79.02% | — | Baseline `HybridViT` (seed 42) |
| 2026-12-17 | V2 Wave 1 | [singrauli-transfer-tm-fusion](https://www.kaggle.com/code/daneshselwal/singrauli-transfer-tm-fusion) | S2(7)+S1 annual, 15×15 | 76.26% | 79.59% | — | Frozen `TerraMind` + radar |
| 2026-12-17 | V2 Wave 1 | [singrauli-transfer-reference](https://www.kaggle.com/code/daneshselwal/singrauli-transfer-reference) | 33 ch centre pixel | 62.31% | 70.95% | — | `RandomForest` (300 trees) |
| 2026-12-18 | V2 Locked | [singrauli-locked-dynamic-44](https://www.kaggle.com/code/daneshjangra/singrauli-locked-dynamic-44) | V2 33 ch, 15×15 | 78.79% (3s avg 78.22%) | — | Test: 60.3 / 72.5 / 87.4 / 66.3 / 82.9 | Primary V2 model (Test OA 82.99%, F1 83.73%, Blind 62.94%) |
| 2026-12-18 | V2 Locked | [singrauli-locked-terra-adapt](https://www.kaggle.com/code/daneshselwal/singrauli-locked-terra-adapt) | S2(7)+S1 annual, 15×15 | 78.21% (3s avg 77.23%) | — | Test: 58.1 / 73.2 / 88.4 / 66.6 / 84.6 | V2 comparator (Test OA 83.80%, F1 83.10%, Blind 61.57%) |
| 2026-12-18 | V2 Locked | [singrauli-locked-hybrid-43](https://www.kaggle.com/code/sujalml/singrauli-locked-hybrid-43) | V2 33 ch, 15×15 | 76.86% (3s avg 76.33%) | — | Test: 63.1 / 74.9 / 86.6 / 64.6 / 86.5 | V2 comparator (Test OA 82.41%, F1 83.56%, Blind 61.96%) |
| 2026-12-22 | V2.1 Wave A (A1) | [singrauli-v21-extra-terrain](https://www.kaggle.com/code/daneshselwal/singrauli-v21-extra-terrain) | AWS Copernicus DEM GLO-30 (6 ch), 21×21 | — | — | Train means — Min: 407m/8.5°/TPI500 +1.0, OB: 385m/11.2°/TPI500 -2.8, DF: 420m/13.0°, OF: 373m/6.8° | **COMPLETE (197s)** — 0 NaNs, split SHA-256 verified, `(46114,21,21,6)` + `(510,21,21,6)` |
| 2026-12-22 | V2.1 Wave A (A2) | [singrauli-v21-extra-stac](https://www.kaggle.com/code/daneshjangra/singrauli-v21-extra-stac) | PC STAC S2 Red-Edge (9 ch) + S1 RTC (8 ch), 21×21 | — | — | Data extraction + parity gate | LAUNCHED (2026-12-22 12:03 UTC) |
| 2026-12-22 | V2.1 Wave A (A3) | [singrauli-v21-ms-models-33](https://www.kaggle.com/code/sujalml/singrauli-v21-ms-models-33) | V2 33 ch + 21 phys indices (54 ch), 21×21, TTA×8 | — | — | `CenterConvNeXtSE` & `STFactorViT` | LAUNCHED (2026-12-22 12:03 UTC) |
| 2026-12-22 | V2.1 Wave A (A4) | [singrauli-v21-gbdt-33](https://www.kaggle.com/code/daneshselwal/singrauli-v21-gbdt-33) | Multi-scale tabular (~360 feats), 21×21 | — | — | `LightGBM` & `CatBoost` | LAUNCHED (2026-12-22 12:03 UTC) |
