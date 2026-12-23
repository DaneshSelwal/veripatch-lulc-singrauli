# V2.2 Task B — Two-Level Hierarchical Legend Results

> **Execution:** [`daneshselwal/singrauli-v22-b-twolevel-legend`](https://www.kaggle.com/code/daneshselwal/singrauli-v22-b-twolevel-legend) (public CPU, offline, `7.7 s`, `roles.npz` SHA-256 verified).
> **Post-hoc merge disclosure:** The 8-class Level-1 merge (`Forest` = Dense + Open forest/Scrub; `Mine land` = Active mining + Overburden dump) was chosen after viewing V2.1 Spatial Test errors. All 8-class and two-level scores on Spatial Test and Blind are **descriptive, not independent evidence**. Thresholds were locked strictly on the **27 validation blocks** (`task_b_results/task_b_lock.json`) before loading `test` or `blind`.
> **Shortlist coverage context (V2.1 95% `LAC`):** clean Spatial Test = **`95.7%`** vs mixed Blind = **`80.2%`** (do not describe calibration-block coverage as guaranteed on mixed sites).

## Summary (`conditional` `P(child | parent)` Rule, 10-Class First)

| Model | Split | Rule (Val-Locked `τ_F / τ_M`) | 10-Class OA (95% CI) | 8-Class OA (95% CI) | Resolved to L2 | Acc on Resolved L2 | Overall Hierarchical Acc (95% CI) |
|---|---|---|---:|---:|---:|---:|---:|
| **`V21_ENS_PRIMARY`** | **Test** | `t90` (`0.84 / 0.90`) | **85.68%** `[80.49, 90.50]` | **94.68%** `[92.29, 96.85]` | **85.6%** | **90.43%** | **91.61%** `[89.15, 93.94]` |
| `V21_ENS_PRIMARY` | Test | `t95` (`0.98 / 0.98`) | 85.68% `[80.49, 90.50]` | 94.68% `[92.29, 96.85]` | 67.3% | **92.58%** | **94.02%** `[91.72, 96.13]` |
| `tm56_3s` | Test | `t90` (`0.87 / 0.97`) | **86.19%** `[82.26, 90.17]` | 94.59% `[92.15, 96.66]` | 82.8% | **90.71%** | **91.98%** `[89.57, 94.15]` |
| `v2_dynlocal` | Test | `t90` (`0.98 / 0.98`) | 82.99% `[78.25, 87.89]` | 93.29% `[90.59, 95.73]` | 75.7% | 88.72% | 90.55% `[88.00, 93.26]` |
| `V21_ENS_PRIMARY` | Blind | `t90` (`0.84 / 0.90`) | 63.73% `[58.94, 68.24]` | 68.04% `[63.33, 72.68]` | 91.4% | 63.95% | 65.88% `[61.05, 70.43]` |
| `v2_dynlocal` | Blind | `t90` (`0.98 / 0.98`) | 62.94% `[57.68, 67.75]` | 67.84% `[62.65, 72.56]` | 82.4% | 64.52% | 67.45% `[62.25, 72.18]` |

### Per-Parent Sub-Class Breakdown (`V21_ENS_PRIMARY`, `conditional_t90`)
- **Spatial Test:**
  - `Forest`: `78.7%` resolved to Dense/Open at **`90.38%`** accuracy (`21.3%` shown as `Forest`).
  - `Mine land`: `52.3%` resolved to Active mining/OB at **`84.01%`** accuracy (`47.7%` shown as `Mine land` — vs V2 `v2_dynlocal` `53.3%` resolved at only `70.53%`).
- **Mixed Blind (`510` AI sites):**
  - `Forest`: `77.3%` resolved at `74.51%` accuracy (`t95`: `27.3%` resolved at **`97.22%`**).
  - `Mine land`: `53.3%` resolved at **`87.50%`** accuracy.

Raw tables: [`task_b_results/`](task_b_results/) (`task_b_lock.json`, `task_b_summary.csv`, `task_b_summary.json`, `task_b_val_sweeps.csv`).
