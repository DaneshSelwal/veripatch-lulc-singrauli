# Singrauli LULC — V2 Locked Baselines & V2.1 Improvement Campaign

This folder extends **VeriPatch** with the locked V2 classification study, plain-language guide, uncertainty protocol, and the live V2.1 accuracy-improvement campaign. All original V2 VeriPatch files (`labelling_agent/`, `labels/`, `protocols/`, `results/`, `scripts/`, `training/`) are preserved untouched.

## V2 Locked Baselines (33 Bands, 15×15 / 150 m Crop)

Authoritative spatial split (`roles.npz` SHA-256 `9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198`):
- **Train:** 25,855 points / 163 blocks (5 km × 5 km UTM 44N)
- **Validation:** 4,399 points / 27 blocks (ALL model/feature selection happens here only)
- **Calibration:** 6,453 points / 40 blocks (reserved for Uncertainty Phase / conformal prediction)
- **Spatial Test:** 6,486 points / 41 blocks (locked V2 evaluation)
- **Blind Reference:** 510 AI-interpreted mixed sites (locked V2 evaluation; 286/510 low confidence, 74.5% pre-adjudication agreement across 204 double-read sites)

| Model (Locked V2 Seed) | Val Mean F1 (3 seeds) | Spatial Test OA | Spatial Test Macro F1 | Blind OA | Blind Macro F1 | Area-Wtd OA |
|---|---:|---:|---:|---:|---:|---:|
| **DynamicLocal (seed 44)** | 78.22% | 82.99% | 83.73% | 62.94% | 62.37% | 68.24% |
| HybridViT (seed 43) | 76.33% | 82.41% | 83.56% | 61.96% | 60.85% | 69.45% |
| TerraMind adapted (seed 43) | 77.23% | 83.80% | 83.10% | 61.57% | 57.25% | 69.04% |

Key V2 error bottlenecks (Spatial Test, `DynamicLocal`):
- `Active mining` → `Overburden dump`: 131 / 324 (40.4%) — lacks DEM elevation/slope/TPI & seasonal radar
- `Open forest/Scrub` ↔ `Dense forest`: 210 / 953 (22.0%) and 239 / 1,830 (13.1%) — lacks Red-Edge `B6, B7, B8A`
- `Cropland` ↔ `Fallow/Barren` — benefits from explicit seasonal index deltas & multi-scale `21×21` context

## Strict Anti-Leakage Protocol

1. Exact V2 `roles.npz` SHA-256 verified inside every V2.1 Kaggle job before any training or extraction.
2. Development Waves A & B compute and log metrics **exclusively on `validation` (27 blocks, 4,399 pts)**.
3. `calibration`, `test`, and `blind` predictions (`.npz` logits + probabilities) are saved silently for one-shot locked evaluation only after V2.1 selection is frozen.
4. All feature scalers fit strictly on `train` (163 blocks).
5. Note on `≥90%` goal: Pushing clean Spatial Test toward `≥90%` is pursued via terrain, Red-Edge, seasonal radar, `21×21` full-resolution models, stronger foundation backbones, and diverse ensembling. On the 510 AI-interpreted blind set (`62.9%` in V2), human/field-verified labels and selective prediction (Uncertainty Phase) remain essential for operational claims.

## Reports & Documents

- [Singrauli-LULC-Classification-Study.pdf](reports/Singrauli-LULC-Classification-Study.pdf) — 15-page technical V2 report
- [Singrauli-LULC-Complete-Guide.pdf](reports/Singrauli-LULC-Complete-Guide.pdf) — 12-page plain-language visual guide
- [EXPERIMENTS_LOG.md](EXPERIMENTS_LOG.md) — Live experiment table updated as Kaggle runs finish
- [code/v21_plan.md](code/v21_plan.md) — Expanded-stack plan & GEE follow-up export design
- [code/uq_lock.md](code/uq_lock.md) — Locked Uncertainty Quantification (conformal prediction) protocol
