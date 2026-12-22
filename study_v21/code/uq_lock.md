# Uncertainty Quantification Phase Lock • 22 December 2026

**Status:** Drafted and locked *before* running any uncertainty fitting or scoring on Kaggle.
**Execution:** Pure CPU on Kaggle (`daneshselwal/singrauli-uncertainty-phase2`, private kernel, no GPU, no internet).
**Firewall:** Never tune temperatures, conformal thresholds, hyperparameters, or method choices on `test` or `blind`.

---

## 1. Frozen Models, Seeds & Upstream Sources

| Role | Model | Seed / Checkpoint | Wave 2 source (validation, calibration, test) | Locked source (validation, test, blind) | Array schema |
|---|---|---|---|---|---|
| Primary | `DynamicLocal` | seed 44, epoch 17 | `daneshjangra/singrauli-wave2-dynamic-44` | `daneshjangra/singrauli-locked-dynamic-44` | `DynamicLocal_logits`, `DynamicLocal_probs`, `unit`, `id`, `y`, `block_id`, `xy` |
| Comparator | `HybridViT` | seed 43, epoch 14 | `sujalml/singrauli-wave2-hybrid-43` | `sujalml/singrauli-locked-hybrid-43` | `HybridViT_logits`, `HybridViT_probs`, `unit`, `id`, `y`, `block_id`, `xy` |
| Comparator | `TerraMind` adapted | seed 43, epoch 12 | `daneshselwal/singrauli-wave2-terra-adapt` (`seed43-*.npz`) | `daneshselwal/singrauli-locked-terra-adapt` | `logits`, `probs`, `id`, `y`, `block_id`, `xy` (no `unit`) |
| Baseline (`test` only) | `RF` (300 trees) | seed 42 | `daneshselwal/singrauli-transfer-reference` | — (no locked run or `blind.npz`) | `probs` only (no `logits`, no `unit`, no `blind.npz`) |

- **Metadata dataset:** `daneshselwal/singrauli-lulc-v2-sites` (supplies `blind_validation.csv` for blind `block_id`, `site_id`, `label`, `conf`, `stratum`).
- **Fixed partition fingerprint (`roles.npz` SHA-256):**
  `9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198`
- **Expected partition sizes (whole 5 km UTM 44N blocks, disjoint across roles):**
  - `train`: 25,855 points / 163 blocks (not used for UQ fitting)
  - `validation`: 4,399 points / 27 blocks (temperature scaling only)
  - `calibration`: 6,453 points / 40 blocks (conformal thresholds & internal 5-fold whole-block CV only)
  - `test`: 6,486 points / 41 blocks (held-out spatial evaluation only)
  - `blind`: 510 sites (reported completely separately as a shift / label-uncertainty check; neural models only)
- **Class order (0–9):** `Water`, `Dense forest`, `Open forest/Scrub`, `Cropland`, `Fallow/Barren`, `Settlement`, `Industrial`, `Active mining`, `Overburden dump`, `Fly-ash pond`.

---

## 2. Pre-Run Integrity Gate (Stage 1 — Mandatory Stop on Error)

Because Kaggle's `kernels files` size column is unreliable and direct downloads of `calibration.npz` previously failed, Stage 1 must pass on Kaggle before any fitting runs:

1. Every required archive opens cleanly with `numpy.load(..., allow_pickle=False)` and raises a clear error naming the kernel and filename on corruption or missing keys.
2. `roles.npz` exists and matches identically across all 7 attached kernels, with exact SHA-256 fingerprint, point counts `[25855, 4399, 6453, 6486]`, block counts `[163, 27, 40, 41]`, and zero shared 5 km blocks across roles `0..3`.
3. Every `validation`, `calibration`, and `test` archive has expected keys, shapes `(N, 10)` probabilities (and `(N, 10)` logits where present), finite values, probabilities in `[0, 1]` summing to `1` (`atol=1e-4`), `softmax(logits) ≈ probs` (`atol=1e-4`) for neural models, and exact `id`, `y`, and `block_id` equality with `roles.npz`.
4. Wave 2 `validation` and `test` probabilities match the corresponding Locked runs (`max |diff| < 1e-4`, identical `id`, `y`, `block_id`).
5. `blind.npz` matches identically across the 3 locked neural runs (`510` rows, `id`, `y`, `conf`, `weights`, finite values, `softmax(logits) ≈ probs`), and aligns row-for-row with `blind_validation.csv` (`site_id`, `label`, `conf`) to attach `block_id`.

---

## 3. Probability Calibration (Stage 2)

- **Method:** Scalar temperature scaling $T > 0$, fitted strictly on the **27 validation blocks (4,399 points)** by minimizing mean negative log-likelihood (cross-entropy) over $\log T \in [-3.0, 3.0]$ (`scipy.optimize.minimize_scalar`, bounded Brent).
- **Inputs:**
  - Neural models (`DynamicLocal`, `HybridViT`, `TerraMind`): raw logits scaled as $z / T$, then softmax.
  - `RF` (probabilities only): clipped log-probabilities $\log(\text{clip}(p, 10^{-12}, 1)) / T$, then softmax. Raw uncalibrated `RF` probabilities are also evaluated via `Raw-LAC`.
- **Rationale:** Keeps all **40 calibration blocks (6,453 points)** strictly untouched by temperature fitting.
- **Calibration metrics (pre- and post-temperature on `validation`, `calibration`, `test`, and `blind`):** NLL, multiclass Brier score, and 15-bin Expected Calibration Error (ECE).

---

## 4. Conformal Prediction Protocol (Stage 3)

- **Target error rates:** $\alpha \in \{0.05, 0.10\}$ (nominal 95% and 90% coverage).
- **Calibration data:** Strictly the **40 calibration blocks (6,453 points)** with frozen temperature-calibrated probabilities (except `Raw-LAC`, which uses uncalibrated probabilities as an ablation).
- **Whole-block rule:** Any split, CV fold, or bootstrap inside calibration or evaluation operates strictly on **whole 5 km blocks**, never by individual point.
- **Fixed randomization (`SEED = 42`):** Uniform tie-breaking / APS randomization draws $u \sim \text{Uniform}(0, 1)$ are generated once per split (`calibration`, `test`, `blind`) using deterministic split-specific seeds so every model receives the exact same $u$ vector.

### Nonconformity Scores & Methods

For probability vector $p(x)$ sorted descending with ranks $\pi(k) \in \{1, \dots, 10\}$ ($\pi=1$ is highest-probability class), define the cumulative mass strictly above class $k$ as $\rho(x, k) = \sum_{j:\, \pi(j) < \pi(k)} p_j(x)$:

| Method | Nonconformity score $s(x, k)$ | Threshold rule on 40 cal blocks ($n=6,453$, $B=40$) |
|---|---|---|
| `Raw-LAC` | $1 - p^{\text{raw}}_k(x)$ | Finite-sample quantile, level $\frac{\lceil (n+1)(1-\alpha) \rceil}{n}$ |
| `LAC` | $1 - p_k(x)$ | Finite-sample quantile, level $\frac{\lceil (n+1)(1-\alpha) \rceil}{n}$ |
| `APS` | $\rho(x, k) + u \cdot p_k(x)$ | Finite-sample quantile, level $\frac{\lceil (n+1)(1-\alpha) \rceil}{n}$ |
| `RAPS` | $\rho(x, k) + u \cdot p_k(x) + \lambda_{\text{reg}} \max(0, \pi(k) - k_{\text{reg}})$ | Finite-sample quantile; fixed **`k_reg = 1`, `lambda_reg = 0.05`** |
| `Mondrian-LAC` | Same as `LAC`, fitted per class $c$ | Per-class quantile **only** if `n_cal_blocks(c) >= 8` **and** `n_cal_points(c) >= ceil(1 / alpha)`; else fallback to marginal `LAC` threshold (`mondrian_eligible = false`) |
| `Mondrian-APS` | Same as `APS`, fitted per class $c$ | Per-class quantile **only** if `n_cal_blocks(c) >= 8` **and** `n_cal_points(c) >= ceil(1 / alpha)`; else fallback to marginal `APS` threshold (`mondrian_eligible = false`) |
| `Block-LAC` | Same as `LAC` | Equal-block-weight pooled CDF (citation & finite-sample guarantee to be confirmed) |
| `Block-APS` | Same as `APS` | Equal-block-weight pooled CDF |
| `Block-RAPS` | Same as `RAPS` (`k_reg=1, lambda_reg=0.05`) | Equal-block-weight pooled CDF |

- **Equal-block-weight pooled CDF (`Block-*`):** Assign each calibration point $i$ in block $b$ weight $w_i = \frac{1}{n_b (B + 1)}$, where $n_b$ is the number of calibration points in block $b$ and $B = 40$. The threshold is the smallest observed score $t$ where the right-continuous empirical CDF $\hat{F}_{\text{block}}(t) = \sum_{s_i \le t} w_i \ge 1 - \alpha$ (ties grouped before comparison; $\infty$ if unreachable). Because $B/(B+1) = 40/41 = 0.9756 \ge 0.95$, this threshold is finite for both $\alpha=0.10$ and $\alpha=0.05$. *(Note: Exact citation and finite-sample coverage guarantee for this equal-block-weight threshold are to be confirmed from the primary paper — candidate: hierarchical conformal prediction, Lee, Barber & Willett, arXiv:2306.06342; Dunn, Wasserman & Ramdas 2023 CDF pooling establishes asymptotic validity only.)*
- **Prediction set inclusion:** $\mathcal{C}(x) = \{k : s(x, k) \le \hat{q}\}$. For `APS`/`RAPS` at evaluation time, the exact same randomized score $s(x, k)$ is compared against $\hat{q}$ using the split's fixed $u$ draw.
- **No tuning on `test` or `blind`:** RAPS hyperparameters (`k_reg = 1`, `lambda_reg = 0.05`) are pre-registered constants. Internal diagnostics use deterministic **5-fold whole-block CV** across the 40 calibration blocks (8 blocks per fold; never split by point).

---

## 5. Evaluation Metrics & Reporting (Stages 4 & 5)

### Stage 4 — Spatial Test (`6,486` points, `41` blocks)
For every model (`DynamicLocal`, `HybridViT`, `TerraMind`, `RF`) × method × $\alpha \in \{0.05, 0.10\}$:
- **Coverage:** Point-level empirical coverage, equal-block-mean coverage, full per-block coverage distribution (`min`, `p10`, `p25`, `median`, `p75`, `max`, plus per-block CSV), and worst-class coverage.
- **Efficiency & abstention:** Mean set size, median set size, empty-set rate (`|C|=0`), singleton rate (`|C|=1`), singleton accuracy, and multi-label rate (`|C|>1`).
- **Per-class breakdown:** Coverage, mean set size, point support, and distinct block count for all 10 classes, explicitly flagging whether Mondrian used a class-specific threshold or marginal fallback.
- **Uncertainty intervals:** 5,000-draw **whole-block bootstrap** 95% percentile CIs (`SEED = 42`, resampling the 41 test blocks with replacement), using shared draws across models for paired differences vs. `DynamicLocal` (point coverage, block-mean coverage, mean set size).

### Stage 5 — Blind Shift Check (`510` sites, reported separately)
Evaluated for the 3 locked neural models (`DynamicLocal`, `HybridViT`, `TerraMind`) using frozen validation temperatures and calibration thresholds:
- Unweighted coverage, set size, empty/singleton rates, and singleton accuracy.
- Area-weighted coverage and set size using `weights` from `blind.npz`.
- Stratified by AI annotation confidence (`conf = 1` low, `2` medium, `3` high).
- Per-class coverage & set size (explicitly flagging the 6-site `Overburden dump` and `Fly-ash pond` classes).
- Per-block coverage across blind blocks (from `blind_validation.csv`), with 5,000-draw whole-block bootstrap 95% CIs.

---

## 6. Stated Limitations

1. **Spatial overlap within cells/blocks:** Cell points are spaced 100 m apart while model crops cover 150 m × 150 m (~33% pixel overlap between neighbours). Points within a cell or 5 km block are not exchangeable/independent. Point-level conformal methods assume exchangeability and can under-cover or over-state precision under spatial clustering; `Block-*` methods address within-block dependence at the block level but still rely on exchangeability across the 40 calibration and 41 test blocks.
2. **Validation reuse:** The 27 validation blocks were already used for architecture, seed, and checkpoint selection. Fitting scalar temperature scaling on those same blocks is not strictly independent of model selection, though it preserves all 40 calibration blocks as a clean conformal set.
3. **Class sparsity:** Rare classes (`Fly-ash pond`, `Industrial`, `Active mining`, `Overburden dump`) appear in a limited number of 5 km blocks. Class-conditional quantiles and per-class coverage estimates have high variance when block counts are small.
4. **Blind label uncertainty & overlap:** Blind labels come from AI image interpretation (no field verification; 286/510 low confidence; 204 double-read with 74.5% pre-adjudication agreement). Additionally, 132 of the 216 blind blocks also contain training points, and `Overburden dump` and `Fly-ash pond` have only 6 blind sites each. Blind results diagnose distribution shift and label ambiguity rather than physical ground-truth coverage.
5. **RF baseline scope:** `daneshselwal/singrauli-transfer-reference` exports `probs` only (no raw logits and no `blind.npz`), so `RF` temperature scaling operates on clipped log-probabilities and `RF` is evaluated on `test` only.
6. **File integrity pending Kaggle run:** Until Stage 1 runs inside Kaggle, the contents of the upstream Wave 2 and reference `.npz` archives remain unverified (Kaggle's `kernels files` size column is unreliable and earlier direct downloads failed).
