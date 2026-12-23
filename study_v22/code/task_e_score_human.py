#!/usr/bin/env python3
"""V2.2 Task E: Design-weighted scoring script for the fresh 400-site human-labelled benchmark.

Method LOCKED before labelling ends (see study_v22/PLAN.md).
Runs offline on Kaggle CPU (zero internet, zero model training).

Inputs:
  --labels      CSV or JSON with columns/keys: id, label (0..10; 0=cannot tell), conf (0..3)
  --hidden-meta sites_hidden_meta.json (kept local/private; never push per-site strata to GitHub)
  --page-order  classification/v22/label_page/sites.json (JSON list of dicts with "id", or dict{"sites": [...]})
  --models      One or more NAME=PRED_NPZ[:CAL_NPZ] specs.
                PRED_NPZ must contain 'id' (str) and 'probs' (N, 10) summing to 1.
                Optional CAL_NPZ must contain frozen 40-cal-block 'y', 'block_id', 'probs'.

Statistical design:
  - 6 fixed sampling strata merging (region, stratum) with identical inclusion probabilities:
      R1_covered::S0_background      (n=118, w~8313.0)
      R1_covered::S1_water_wet       (n=25,  w~297.7)
      R1_covered::S2_built_ind       (n=83,  w~5815.2; 58 srs + 25 extra)
      R1_covered::S3_dark_mine_ash   (n=25,  w~5.76;   f_h~0.1737, FPC applied!)
      R1_covered::S4_bright_bare_ob  (n=26,  w~527.4;  1 srs + 25 extra merged)
      R2_uncovered::R2_uncovered_srs (n=123, w~8334.3)
  - Hájek ratio estimator with:
      * Stratified Taylor-linearization 95% CI with finite-population correction (FPC) [primary]
      * 5,000-draw design-stratified bootstrap 95% CI (shared draws across models) [secondary]
      * 5,000-draw 5 km block-cluster bootstrap 95% CI [spatial-correlation sensitivity]
      * Pure 300-site SRS cross-check (ht_weight_srs_only, post-stratified to N_R1/N_R2 when k<400)
  - Partial-labelling prefix mode (k < 400): conditional post-stratification within the 6 strata
    (w_adj = w * n_h / k_h) + explicit NON_PREFIX_WARNING / MISSING_STRATA_WARNING + 400/k diagnostic.
  - Open cannot-tell (label==0) accounting + Manski lower/upper sensitivity bounds over all k sites.
  - 10-class headline FIRST, then 8-class (post-hoc merge disclosed), per-class User/Producer acc
    with Kish n_eff warnings, subgroups (conf, region, block_role!=train), 95% conformal shortlist
    coverage (thresholds fit STRICTLY on frozen 40 cal blocks), and paired model differences.
"""
import argparse
import csv
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
EPS = 1e-12
Z95 = 1.959963984540054
NUM_CLASSES_10 = 10
NUM_CLASSES_8 = 8
ALPHA_UQ = 0.05

NAMES_10 = [
    "Water", "Dense forest", "Open forest/Scrub", "Cropland", "Fallow/Barren",
    "Settlement", "Industrial", "Active mining", "Overburden dump", "Fly-ash pond",
]
NAMES_8 = [
    "Water", "Forest", "Cropland", "Fallow/Barren",
    "Settlement", "Industrial", "Mine land", "Fly-ash pond",
]
# Exact Level-2 (10-class) -> Level-1 (8-class) mapping from task_b_twolevel_legend.py
L2_TO_L1 = np.array([0, 1, 1, 2, 3, 4, 5, 6, 6, 7], dtype=int)

POSTHOC_8CLS_DISCLOSURE = (
    "POST-HOC MERGE DISCLOSURE: The 8-class Level-1 merge (Forest = Dense + Open forest/Scrub; "
    "Mine land = Active mining + Overburden dump) was designed after inspecting V2.1 Spatial Test errors. "
    "Always read the 10-class result as the primary benchmark."
)
SHORTLIST_NON_GUARANTEE_DISCLOSURE = (
    "SHORTLIST COVERAGE DISCLOSURE: Conformal thresholds q_95 are fitted strictly on the 40 untouched "
    "pure-cell calibration blocks (no refitting on Task C). Because Task C contains mixed sites and a "
    "different sampling design, nominal 95% coverage is NOT guaranteed on Task C."
)


def log(*args):
    print(*args, flush=True)


def stratum_key(site_rec):
    return f"{site_rec['region']}::{site_rec['stratum']}"


def load_page_order(path):
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict) and isinstance(raw.get("sites"), list):
        items = raw["sites"]
    else:
        raise ValueError(f"Unsupported page-order JSON format in {path}: expected list or dict with 'sites'")
    ids = [str(x["id"]) if isinstance(x, dict) else str(x) for x in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate IDs in page-order file {path}")
    return ids


def load_labels(path):
    p = Path(path)
    rows = []
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text())
        if isinstance(raw, dict):
            if "labels" in raw and isinstance(raw["labels"], list):
                items = raw["labels"]
            elif "sites" in raw and isinstance(raw["sites"], list):
                items = raw["sites"]
            else:
                # Mapping {id: {label, conf}} or {id: label}
                items = []
                for k, v in raw.items():
                    if isinstance(v, dict):
                        items.append({"id": k, "label": v["label"], "conf": v.get("conf", 0)})
                    else:
                        items.append({"id": k, "label": v, "conf": 0})
        elif isinstance(raw, list):
            items = raw
        else:
            raise ValueError(f"Unsupported JSON labels format: {p}")
        for x in items:
            rows.append({
                "id": str(x["id"]),
                "label": int(x["label"]),
                "conf": int(x.get("conf", 0)),
            })
    else:
        with p.open(newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append({
                    "id": str(r["id"]).strip(),
                    "label": int(float(r["label"])),
                    "conf": int(float(r.get("conf", 0) or 0)),
                })
    seen = set()
    for r in rows:
        if r["id"] in seen:
            raise ValueError(f"Duplicate label ID: {r['id']}")
        seen.add(r["id"])
        if not (0 <= r["label"] <= 10):
            raise ValueError(f"Invalid label {r['label']} for {r['id']} (expected 0..10)")
        if not (0 <= r["conf"] <= 3):
            raise ValueError(f"Invalid conf {r['conf']} for {r['id']} (expected 0..3)")
    return rows


def load_model_spec(spec):
    """Parse NAME=PRED_NPZ[:CAL_NPZ]."""
    if "=" not in spec:
        raise ValueError(f"Invalid --models spec '{spec}', expected NAME=PRED_NPZ[:CAL_NPZ]")
    name, rest = spec.split("=", 1)
    if ":" in rest:
        pred_path, cal_path = rest.split(":", 1)
    else:
        pred_path, cal_path = rest, None
    with np.load(pred_path, allow_pickle=False) as z:
        ids = np.array([str(x) for x in z["id"]])
        probs = np.array(z["probs"], dtype=np.float64)
    assert probs.ndim == 2 and probs.shape[1] == NUM_CLASSES_10, f"{name}: bad probs shape {probs.shape}"
    assert np.isfinite(probs).all(), f"{name}: non-finite probs"
    assert probs.min() >= -1e-4 and probs.max() <= 1.0 + 1e-4, f"{name}: probs out of [0,1]"
    assert np.max(np.abs(probs.sum(axis=1) - 1.0)) <= 1e-3, f"{name}: prob rows do not sum to 1"
    probs = np.clip(probs, 0.0, 1.0)
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), EPS)
    id_to_prob = {ids[i]: probs[i] for i in range(len(ids))}

    cal = None
    if cal_path:
        with np.load(cal_path, allow_pickle=False) as z:
            cy = np.array(z["y"], dtype=int)
            cb = np.array(z["block_id"], dtype=int)
            cp = np.array(z["probs"], dtype=np.float64)
        assert cp.shape == (len(cy), NUM_CLASSES_10)
        assert np.isfinite(cp).all() and np.max(np.abs(cp.sum(axis=1) - 1.0)) <= 1e-3
        cp = np.clip(cp, 0.0, 1.0)
        cp = cp / np.maximum(cp.sum(axis=1, keepdims=True), EPS)
        cal = {"y": cy, "block_id": cb, "probs": cp}
    return {"name": name, "probs_by_id": id_to_prob, "cal": cal}


def probs_10_to_8(p10):
    p8 = np.zeros((len(p10), NUM_CLASSES_8), dtype=np.float64)
    for c10, c8 in enumerate(L2_TO_L1):
        p8[:, c8] += p10[:, c10]
    return p8


# -----------------------------------------------------------------------------
# Exact conformal UQ helpers matching classification/v21/phase3_eval_and_uq.py
# -----------------------------------------------------------------------------
def score_matrix(probs, method, u):
    if method in ("LAC", "Block-LAC"):
        return 1.0 - probs
    n, k = probs.shape
    order = np.argsort(-probs, axis=1, kind="mergesort")
    ps = np.take_along_axis(probs, order, axis=1)
    cs_excl = np.cumsum(ps, axis=1) - ps
    ss = cs_excl + u[:, None] * ps
    out = np.empty_like(ss)
    out[np.arange(n)[:, None], order] = ss
    return out


def point_quantile(s_true, alpha):
    n = len(s_true)
    k = math.ceil((n + 1) * (1.0 - alpha))
    return math.inf if (n == 0 or k > n) else float(np.sort(s_true)[k - 1])


def block_cdf_quantile(s_true, blocks, alpha):
    ub, inv, cnt = np.unique(blocks, return_inverse=True, return_counts=True)
    B = len(ub)
    if B == 0:
        return math.inf
    w = 1.0 / (cnt[inv].astype(np.float64) * (B + 1.0))
    order = np.argsort(s_true, kind="mergesort")
    ss, ws = s_true[order], w[order]
    cw = np.cumsum(ws)
    last = np.empty(len(ss), dtype=bool)
    last[:-1] = ss[:-1] != ss[1:]
    last[-1] = True
    su, cu = ss[last], cw[last]
    idx = np.searchsorted(cu, (1.0 - alpha) - 1e-15, side="left")
    return math.inf if idx >= len(su) else float(su[idx])


# -----------------------------------------------------------------------------
# Design-weighted Hájek ratio estimator, Taylor FPC CI, and shared bootstrap draws
# -----------------------------------------------------------------------------
def build_strat_boot_indices(strata, n_boot, seed=SEED):
    """Pre-generate (n_boot, n_obs) index array by resampling within each stratum."""
    rng = np.random.default_rng(seed)
    n = len(strata)
    uniq_h = sorted(set(strata.tolist()))
    draws = np.empty((n_boot, n), dtype=np.int32)
    pos = 0
    for h in uniq_h:
        ix = np.flatnonzero(strata == h)
        mh = len(ix)
        pick = rng.integers(0, mh, size=(n_boot, mh))
        draws[:, pos:pos + mh] = ix[pick]
        pos += mh
    assert pos == n
    return draws


def build_block_boot_weights(blocks, n_boot, seed=SEED + 17):
    """Pre-generate (n_boot, n_blocks) multinomial block multiplicity matrix for 5 km cluster bootstrap."""
    rng = np.random.default_rng(seed)
    ub, inv = np.unique(blocks, return_inverse=True)
    nb = len(ub)
    mult = np.zeros((n_boot, nb), dtype=np.float64)
    picks = rng.integers(0, nb, size=(n_boot, nb))
    for b_i in range(n_boot):
        mult[b_i] = np.bincount(picks[b_i], minlength=nb)
    return ub, inv, mult


def kish_neff(w_dom):
    sw = float(w_dom.sum())
    sw2 = float((w_dom * w_dom).sum())
    if sw <= 0.0 or sw2 <= 0.0:
        return 0.0
    return float((sw * sw) / sw2)


def hajek_taylor_ratio(z, domain, w, strata, N_h_map, clip_01=True):
    """Hájek ratio sum(w*d*z)/sum(w*d) with stratified Taylor-linearization variance + FPC."""
    d = domain.astype(np.float64)
    wd = w * d
    W_d = float(wd.sum())
    n_dom = int(d.sum())
    if n_dom == 0 or W_d <= 0.0:
        return dict(est=None, se=None, ci_lo=None, ci_hi=None, n=n_dom, n_eff=0.0, low_neff_warning=True, w_sum=0.0)
    est = float((wd * z).sum() / W_d)
    neff = kish_neff(wd)
    e = d * (z - est) / W_d
    u = w * e
    var = 0.0
    for h in sorted(set(strata.tolist())):
        m = strata == h
        mh = int(m.sum())
        if mh < 2:
            continue
        uh = u[m]
        Nh = float(N_h_map.get(h, mh))
        fh = min(mh / max(Nh, float(mh)), 0.999)
        s2 = float(np.sum((uh - uh.mean()) ** 2))
        var += (1.0 - fh) * (mh / float(mh - 1)) * s2
    se = math.sqrt(max(var, 0.0))
    lo = est - Z95 * se
    hi = est + Z95 * se
    if clip_01:
        lo = max(0.0, min(1.0, lo))
        hi = max(0.0, min(1.0, hi))
        est_out = max(0.0, min(1.0, est))
    else:
        est_out = est
    return dict(
        est=est_out, se=se, ci_lo=lo, ci_hi=hi,
        n=n_dom, n_eff=round(neff, 2), low_neff_warning=bool(neff < 10.0), w_sum=round(W_d, 2),
    )


def strat_boot_ratio(z, domain, w, boot_draws, clip_01=True):
    """Evaluate Hájek ratio across pre-drawn stratified bootstrap replicates."""
    d = domain.astype(np.float64)
    wd = w * d
    wdz = wd * z
    # Sum in chunks to keep RAM modest even for large n_boot
    n_boot = boot_draws.shape[0]
    vals = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 1000):
        e = min(s + 1000, n_boot)
        idx = boot_draws[s:e]
        num = wdz[idx].sum(axis=1)
        den = wd[idx].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            vals[s:e] = np.where(den > 0.0, num / den, np.nan)
    valid = vals[np.isfinite(vals)]
    if len(valid) == 0:
        return None, None, vals
    lo, hi = float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))
    if clip_01:
        lo, hi = max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))
    return lo, hi, vals


def block_boot_ratio(z, domain, w, inv_blk, blk_mult, n_blocks, clip_01=True):
    d = domain.astype(np.float64)
    wd = w * d
    wdz = wd * z
    b_num = np.bincount(inv_blk, weights=wdz, minlength=n_blocks)
    b_den = np.bincount(inv_blk, weights=wd, minlength=n_blocks)
    num = blk_mult @ b_num
    den = blk_mult @ b_den
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = np.where(den > 0.0, num / den, np.nan)
    valid = vals[np.isfinite(vals)]
    if len(valid) == 0:
        return None, None
    lo, hi = float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))
    if clip_01:
        lo, hi = max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))
    return lo, hi


def full_metric(z, domain, w, strata, N_h_map, boot_draws, inv_blk=None, blk_mult=None, n_blocks=0, clip_01=True):
    res = hajek_taylor_ratio(z, domain, w, strata, N_h_map, clip_01=clip_01)
    blo, bhi, bvals = strat_boot_ratio(z, domain, w, boot_draws, clip_01=clip_01)
    res["boot_ci_lo"] = None if blo is None else round(blo, 5)
    res["boot_ci_hi"] = None if bhi is None else round(bhi, 5)
    if res["est"] is not None:
        res["est"] = round(res["est"], 5)
        res["se"] = round(res["se"], 5)
        res["ci_lo"] = round(res["ci_lo"], 5)
        res["ci_hi"] = round(res["ci_hi"], 5)
    if inv_blk is not None and n_blocks > 0:
        cklo, ckhi = block_boot_ratio(z, domain, w, inv_blk, blk_mult, n_blocks, clip_01=clip_01)
        res["blk_boot_ci_lo"] = None if cklo is None else round(cklo, 5)
        res["blk_boot_ci_hi"] = None if ckhi is None else round(ckhi, 5)
    return res, bvals


def paired_diff_metric(za, zb, domain, w, strata, N_h_map, boot_draws):
    """Exact paired Hájek difference (za - zb) with Taylor FPC CI and shared-draw bootstrap CI."""
    diff = za - zb
    res = hajek_taylor_ratio(diff, domain, w, strata, N_h_map, clip_01=False)
    blo, bhi, _ = strat_boot_ratio(diff, domain, w, boot_draws, clip_01=False)
    res["boot_ci_lo"] = None if blo is None else round(blo, 5)
    res["boot_ci_hi"] = None if bhi is None else round(bhi, 5)
    if res["est"] is not None:
        res["est"] = round(res["est"], 5)
        res["se"] = round(res["se"], 5)
        res["ci_lo"] = round(res["ci_lo"], 5)
        res["ci_hi"] = round(res["ci_hi"], 5)
    return res


def compute_per_class(y_true, y_pred, lab_mask, w, strata, N_h_map, boot_draws, names):
    """Design-weighted User's (precision) and Producer's (recall) accuracy per class + weighted macro F1."""
    k = len(names)
    W_lab = float(w[lab_mask].sum())
    rows = []
    f1s = []
    for c in range(k):
        d_user = lab_mask & (y_pred == c)
        z_user = (y_true == c).astype(np.float64)
        u_res, _ = full_metric(z_user, d_user, w, strata, N_h_map, boot_draws)

        d_prod = lab_mask & (y_true == c)
        z_prod = (y_pred == c).astype(np.float64)
        p_res, _ = full_metric(z_prod, d_prod, w, strata, N_h_map, boot_draws)

        area_share = float(w[d_prod].sum() / W_lab) if W_lab > 0 else 0.0
        ua, pa = u_res["est"], p_res["est"]
        if ua is not None and pa is not None and (ua + pa) > 0:
            f1 = 2.0 * ua * pa / (ua + pa)
            f1s.append(f1)
        elif d_prod.any() or d_user.any():
            f1 = 0.0
            f1s.append(0.0)
        else:
            f1 = None
        rows.append({
            "class_idx": c,
            "class_name": names[c],
            "n_true": p_res["n"],
            "n_pred": u_res["n"],
            "area_share_labelled": round(area_share, 5),
            "users_acc": ua,
            "users_ci_lo": u_res["ci_lo"],
            "users_ci_hi": u_res["ci_hi"],
            "users_neff": u_res["n_eff"],
            "users_low_neff": u_res["low_neff_warning"],
            "producers_acc": pa,
            "producers_ci_lo": p_res["ci_lo"],
            "producers_ci_hi": p_res["ci_hi"],
            "producers_neff": p_res["n_eff"],
            "producers_low_neff": p_res["low_neff_warning"],
            "f1_weighted": None if f1 is None else round(f1, 5),
        })
    macro_f1 = round(float(np.mean(f1s)), 5) if f1s else None
    return rows, macro_f1


def run_evaluation(labels_rows, hidden_meta, page_order, model_specs, out_dir, n_boot=5000):
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_sites = hidden_meta["sites"]
    n_total = len(full_sites)
    by_id = {str(s["id"]): s for s in full_sites}

    # Build full-frame stratum totals (N_h) and counts (n_h)
    n_h_full = Counter()
    N_h_map = defaultdict(float)
    n_srs_r_full = Counter()
    N_r_full = {"R1_covered": float(hidden_meta["N_R1_covered"]), "R2_uncovered": float(hidden_meta["N_R2_uncovered"])}
    for s in full_sites:
        hk = stratum_key(s)
        n_h_full[hk] += 1
        N_h_map[hk] += float(s["ht_weight"])
        if s["stream"] == "srs":
            n_srs_r_full[s["region"]] += 1

    # Check page order & partial-labelling prefix status
    labelled_ids = [r["id"] for r in labels_rows]
    unknown_ids = [i for i in labelled_ids if i not in by_id]
    if unknown_ids:
        raise ValueError(f"Unknown site IDs in labels not present in hidden_meta: {unknown_ids[:5]}")
    k_lab = len(labels_rows)
    expected_prefix = page_order[:k_lab]
    is_exact_prefix = (set(labelled_ids) == set(expected_prefix))
    warnings = []
    if k_lab < n_total and not is_exact_prefix:
        warnings.append(
            f"NON_PREFIX_WARNING: {k_lab}/{n_total} labels supplied, but IDs do NOT match page_order[:{k_lab}]. "
            "Selection bias cannot be ruled out; interpret post-stratified weights cautiously."
        )
        log("WARNING:", warnings[-1])

    # Align arrays in canonical labelled order
    sites_k = [by_id[r["id"]] for r in labels_rows]
    ids = np.array([r["id"] for r in labels_rows])
    y_raw = np.array([r["label"] for r in labels_rows], dtype=int)  # 0=cannot tell, 1..10=classes
    conf = np.array([r["conf"] for r in labels_rows], dtype=int)
    lab_mask = y_raw > 0
    ct_mask = y_raw == 0
    y10 = np.where(lab_mask, y_raw - 1, -1)
    y8 = np.where(lab_mask, L2_TO_L1[np.maximum(y10, 0)], -1)
    strata = np.array([stratum_key(s) for s in sites_k])
    regions = np.array([s["region"] for s in sites_k])
    streams = np.array([s["stream"] for s in sites_k])
    roles = np.array([s["block_role"] for s in sites_k])
    blocks = np.array([int(s["block_id"]) for s in sites_k], dtype=int)

    # Conditional post-stratification weights within the 6 strata for prefix k <= 400
    w_base = np.array([float(s["ht_weight"]) for s in sites_k], dtype=np.float64)
    k_h_obs = Counter(strata.tolist())
    w_adj = np.empty(k_lab, dtype=np.float64)
    missing_strata = []
    for hk, n_h in sorted(n_h_full.items()):
        if k_h_obs.get(hk, 0) == 0:
            missing_strata.append((hk, round(N_h_map[hk], 1)))
    if missing_strata:
        miss_w = sum(x[1] for x in missing_strata)
        tot_w = sum(N_h_map.values())
        warnings.append(
            f"MISSING_STRATA_WARNING: {len(missing_strata)} strata have 0 labelled sites "
            f"(missing weight {miss_w:.1f} / {tot_w:.1f} = {100.0 * miss_w / tot_w:.3f}%): "
            f"{[x[0] for x in missing_strata]}"
        )
        log("WARNING:", warnings[-1])
    for i, hk in enumerate(strata):
        w_adj[i] = w_base[i] * (n_h_full[hk] / float(k_h_obs[hk]))
    w_const_scaled = w_base * (float(n_total) / float(k_lab))

    # Pure SRS weights (post-stratified within R1 and R2 when k < 400)
    srs_mask = streams == "srs"
    w_srs_raw = np.array([
        float(s["ht_weight_srs_only"]) if s.get("ht_weight_srs_only") is not None else 0.0
        for s in sites_k
    ], dtype=np.float64)
    w_srs = np.zeros(k_lab, dtype=np.float64)
    k_srs_r = Counter(regions[srs_mask].tolist())
    for rname in ("R1_covered", "R2_uncovered"):
        rm = srs_mask & (regions == rname)
        if rm.any():
            w_srs[rm] = w_srs_raw[rm] * (n_srs_r_full[rname] / float(k_srs_r[rname]))

    # Shared bootstrap draws (identical across all models for paired differences!)
    boot_draws = build_strat_boot_indices(strata, n_boot=n_boot, seed=SEED)
    ub_blk, inv_blk, blk_mult = build_block_boot_weights(blocks, n_boot=n_boot, seed=SEED + 17)
    n_blk = len(ub_blk)

    # Pure SRS bootstrap draws (only over srs_mask subset)
    srs_idx_global = np.flatnonzero(srs_mask)
    srs_strata = regions[srs_idx_global]
    srs_Nh = {r: N_r_full[r] for r in ("R1_covered", "R2_uncovered")}
    srs_boot_draws = build_strat_boot_indices(srs_strata, n_boot=n_boot, seed=SEED + 31)

    # Open cannot-tell accounting
    W_all = float(w_adj.sum())
    W_ct = float(w_adj[ct_mask].sum())
    ct_by_stratum = {}
    for hk in sorted(n_h_full.keys()):
        hm = strata == hk
        ct_by_stratum[hk] = {
            "n_obs": int(hm.sum()),
            "n_cannot_tell": int((hm & ct_mask).sum()),
            "w_obs": round(float(w_adj[hm].sum()), 2),
            "w_cannot_tell": round(float(w_adj[hm & ct_mask].sum()), 2),
        }
    ct_accounting = {
        "n_total_frame": n_total,
        "k_supplied": k_lab,
        "is_exact_prefix": is_exact_prefix,
        "n_labelled": int(lab_mask.sum()),
        "n_cannot_tell": int(ct_mask.sum()),
        "cannot_tell_unweighted_frac": round(float(ct_mask.mean()), 5),
        "cannot_tell_weighted_share": round(W_ct / W_all, 5) if W_all > 0 else 0.0,
        "n_eff_all_adj": round(kish_neff(w_adj), 2),
        "n_eff_labelled_adj": round(kish_neff(w_adj[lab_mask]), 2),
        "n_eff_srs_only": round(kish_neff(w_srs[srs_mask]), 2),
        "sum_w_adj": round(W_all, 2),
        "sum_N_h_frame": round(float(sum(N_h_map.values())), 2),
        "by_stratum": ct_by_stratum,
    }

    # Evaluate each model
    main_rows = []
    per_class_rows = []
    subgroup_rows = []
    shortlist_rows = []
    model_arrays = {}

    u_cal_cache = {}
    u_eval = np.random.default_rng(SEED + 4004).random(k_lab, dtype=np.float64)

    for m in model_specs:
        mname = m["name"]
        probs10 = np.stack([m["probs_by_id"][sid] for sid in ids], axis=0)
        probs8 = probs_10_to_8(probs10)
        pred10 = probs10.argmax(axis=1)
        pred8 = probs8.argmax(axis=1)

        corr10 = (lab_mask & (pred10 == y10)).astype(np.float64)
        corr8 = (lab_mask & (pred8 == y8)).astype(np.float64)
        all_ones = np.ones(k_lab, dtype=bool)
        ct_f = ct_mask.astype(np.float64)

        oa10, _ = full_metric(corr10, lab_mask, w_adj, strata, N_h_map, boot_draws, inv_blk, blk_mult, n_blk)
        oa8, _ = full_metric(corr8, lab_mask, w_adj, strata, N_h_map, boot_draws, inv_blk, blk_mult, n_blk)
        oa10_low, _ = full_metric(corr10, all_ones, w_adj, strata, N_h_map, boot_draws)
        oa10_high, _ = full_metric(corr10 + ct_f, all_ones, w_adj, strata, N_h_map, boot_draws)
        oa8_low, _ = full_metric(corr8, all_ones, w_adj, strata, N_h_map, boot_draws)
        oa8_high, _ = full_metric(corr8 + ct_f, all_ones, w_adj, strata, N_h_map, boot_draws)

        # Constant 400/k diagnostic
        oa10_const = float((w_const_scaled * lab_mask * corr10).sum() / max((w_const_scaled * lab_mask).sum(), EPS))

        # Pure 300-SRS cross-check
        srs_lab = lab_mask[srs_idx_global]
        srs_corr10 = corr10[srs_idx_global]
        srs_corr8 = corr8[srs_idx_global]
        srs_w = w_srs[srs_idx_global]
        srs_oa10, _ = full_metric(srs_corr10, srs_lab, srs_w, srs_strata, srs_Nh, srs_boot_draws)
        srs_oa8, _ = full_metric(srs_corr8, srs_lab, srs_w, srs_strata, srs_Nh, srs_boot_draws)

        # Per-class User/Producer (10-class & 8-class)
        pc10, mf1_10 = compute_per_class(y10, pred10, lab_mask, w_adj, strata, N_h_map, boot_draws, NAMES_10)
        pc8, mf1_8 = compute_per_class(y8, pred8, lab_mask, w_adj, strata, N_h_map, boot_draws, NAMES_8)
        for r in pc10:
            per_class_rows.append({"model": mname, "legend": "10cls", **r})
        for r in pc8:
            per_class_rows.append({"model": mname, "legend": "8cls_posthoc", **r})

        main_rows.append({
            "model": mname,
            "k_supplied": k_lab,
            "n_labelled": int(lab_mask.sum()),
            "n_cannot_tell": int(ct_mask.sum()),
            "oa10_ht": oa10["est"],
            "oa10_taylor_lo": oa10["ci_lo"],
            "oa10_taylor_hi": oa10["ci_hi"],
            "oa10_boot_lo": oa10["boot_ci_lo"],
            "oa10_boot_hi": oa10["boot_ci_hi"],
            "oa10_blkboot_lo": oa10["blk_boot_ci_lo"],
            "oa10_blkboot_hi": oa10["blk_boot_ci_hi"],
            "oa10_manski_lo": oa10_low["est"],
            "oa10_manski_hi": oa10_high["est"],
            "oa10_unweighted": round(float(corr10[lab_mask].mean()), 5) if lab_mask.any() else None,
            "oa10_const_400_over_k": round(oa10_const, 5),
            "oa10_srs_only": srs_oa10["est"],
            "oa10_srs_lo": srs_oa10["ci_lo"],
            "oa10_srs_hi": srs_oa10["ci_hi"],
            "macro_f1_10_ht": mf1_10,
            "n_eff_labelled": oa10["n_eff"],
            "oa8_posthoc_ht": oa8["est"],
            "oa8_taylor_lo": oa8["ci_lo"],
            "oa8_taylor_hi": oa8["ci_hi"],
            "oa8_boot_lo": oa8["boot_ci_lo"],
            "oa8_boot_hi": oa8["boot_ci_hi"],
            "oa8_blkboot_lo": oa8["blk_boot_ci_lo"],
            "oa8_blkboot_hi": oa8["blk_boot_ci_hi"],
            "oa8_manski_lo": oa8_low["est"],
            "oa8_manski_hi": oa8_high["est"],
            "oa8_srs_only": srs_oa8["est"],
            "macro_f1_8_ht": mf1_8,
        })

        # Subgroups: confidence, region, outside training blocks, individual block roles
        sg_defs = [
            ("conf", "conf=1", lab_mask & (conf == 1)),
            ("conf", "conf=2", lab_mask & (conf == 2)),
            ("conf", "conf=3", lab_mask & (conf == 3)),
            ("conf", "conf>=2", lab_mask & (conf >= 2)),
            ("region", "R1_covered", lab_mask & (regions == "R1_covered")),
            ("region", "R2_uncovered", lab_mask & (regions == "R2_uncovered")),
            ("block_role", "outside_train", lab_mask & (roles != "train")),
            ("block_role", "train", lab_mask & (roles == "train")),
            ("block_role", "validation", lab_mask & (roles == "validation")),
            ("block_role", "calibration", lab_mask & (roles == "calibration")),
            ("block_role", "test", lab_mask & (roles == "test")),
            ("block_role", "new_block", lab_mask & (roles == "new_block")),
        ]
        for group, label_g, dom in sg_defs:
            r10, _ = full_metric(corr10, dom, w_adj, strata, N_h_map, boot_draws)
            r8, _ = full_metric(corr8, dom, w_adj, strata, N_h_map, boot_draws)
            subgroup_rows.append({
                "model": mname, "group": group, "subgroup": label_g,
                "n": r10["n"], "n_eff": r10["n_eff"], "low_neff_warning": r10["low_neff_warning"],
                "oa10_ht": r10["est"], "oa10_taylor_lo": r10["ci_lo"], "oa10_taylor_hi": r10["ci_hi"],
                "oa10_boot_lo": r10["boot_ci_lo"], "oa10_boot_hi": r10["boot_ci_hi"],
                "oa10_unweighted": round(float(corr10[dom].mean()), 5) if dom.any() else None,
                "oa8_posthoc_ht": r8["est"], "oa8_taylor_lo": r8["ci_lo"], "oa8_taylor_hi": r8["ci_hi"],
            })

        # 95% Conformal Shortlist Coverage (thresholds frozen strictly on 40 cal blocks!)
        uq_arrays = {}
        if m["cal"] is not None:
            cal = m["cal"]
            cy, cb, cp = cal["y"], cal["block_id"], cal["probs"]
            nc = len(cy)
            if nc not in u_cal_cache:
                u_cal_cache[nc] = np.random.default_rng(SEED + 1001).random(nc, dtype=np.float64)
            u_cal = u_cal_cache[nc]
            row_cal = np.arange(nc)
            for method in ("LAC", "APS", "Block-LAC", "Block-APS"):
                sm_cal = score_matrix(cp, method, u_cal)
                s_cal = sm_cal[row_cal, cy]
                q = point_quantile(s_cal, ALPHA_UQ) if method in ("LAC", "APS") else block_cdf_quantile(s_cal, cb, ALPHA_UQ)
                sm_ev = score_matrix(probs10, method, u_eval)
                cset = sm_ev <= q
                cov = np.where(lab_mask, cset[np.arange(k_lab), np.maximum(y10, 0)], 0.0).astype(np.float64)
                sz = cset.sum(axis=1).astype(np.float64)
                sing = (sz == 1) & lab_mask
                empt = (sz == 0) & lab_mask
                uq_arrays[method] = (cov, sz)

                mc, _ = full_metric(cov, lab_mask, w_adj, strata, N_h_map, boot_draws)
                ms, _ = full_metric(sz, lab_mask, w_adj, strata, N_h_map, boot_draws, clip_01=False)
                ms_acc, _ = full_metric(cov, sing, w_adj, strata, N_h_map, boot_draws)
                mr1, _ = full_metric(cov, lab_mask & (regions == "R1_covered"), w_adj, strata, N_h_map, boot_draws)
                mr2, _ = full_metric(cov, lab_mask & (regions == "R2_uncovered"), w_adj, strata, N_h_map, boot_draws)
                mc3, _ = full_metric(cov, lab_mask & (conf == 3), w_adj, strata, N_h_map, boot_draws)
                shortlist_rows.append({
                    "model": mname, "method": method, "alpha": ALPHA_UQ, "q_frozen": round(float(q), 6),
                    "n_labelled": int(lab_mask.sum()), "n_eff": mc["n_eff"],
                    "cov_ht": mc["est"], "cov_taylor_lo": mc["ci_lo"], "cov_taylor_hi": mc["ci_hi"],
                    "cov_boot_lo": mc["boot_ci_lo"], "cov_boot_hi": mc["boot_ci_hi"],
                    "cov_unweighted": round(float(cov[lab_mask].mean()), 5) if lab_mask.any() else None,
                    "mean_set_size_ht": ms["est"], "mean_set_size_unweighted": round(float(sz[lab_mask].mean()), 4) if lab_mask.any() else None,
                    "singleton_rate_unweighted": round(float(sing.sum() / max(lab_mask.sum(), 1)), 5),
                    "singleton_acc_ht": ms_acc["est"],
                    "empty_rate_unweighted": round(float(empt.sum() / max(lab_mask.sum(), 1)), 5),
                    "cov_R1_ht": mr1["est"], "cov_R2_ht": mr2["est"], "cov_conf3_ht": mc3["est"],
                })

        model_arrays[mname] = {"corr10": corr10, "corr8": corr8, "uq": uq_arrays}

    # Paired model differences
    paired_rows = []
    out_tr_dom = lab_mask & (roles != "train")
    for ma, mb in itertools.combinations([m["name"] for m in model_specs], 2):
        aa, bb = model_arrays[ma], model_arrays[mb]
        for metric_name, za, zb, dom in [
            ("oa10_ht", aa["corr10"], bb["corr10"], lab_mask),
            ("oa8_posthoc_ht", aa["corr8"], bb["corr8"], lab_mask),
            ("oa10_outside_train_ht", aa["corr10"], bb["corr10"], out_tr_dom),
        ]:
            d = paired_diff_metric(za, zb, dom, w_adj, strata, N_h_map, boot_draws)
            n_ab = int(((za == 1) & (zb == 0) & dom).sum())
            n_ba = int(((za == 0) & (zb == 1) & dom).sum())
            paired_rows.append({
                "model_a": ma, "model_b": mb, "metric": metric_name,
                "diff_a_minus_b": d["est"],
                "taylor_lo": d["ci_lo"], "taylor_hi": d["ci_hi"],
                "boot_lo": d["boot_ci_lo"], "boot_hi": d["boot_ci_hi"],
                "n_a_right_b_wrong": n_ab, "n_a_wrong_b_right": n_ba,
            })
        for uqm in ("LAC", "Block-LAC"):
            if uqm in aa["uq"] and uqm in bb["uq"]:
                dc = paired_diff_metric(aa["uq"][uqm][0], bb["uq"][uqm][0], lab_mask, w_adj, strata, N_h_map, boot_draws)
                ds = paired_diff_metric(aa["uq"][uqm][1], bb["uq"][uqm][1], lab_mask, w_adj, strata, N_h_map, boot_draws)
                paired_rows.append({
                    "model_a": ma, "model_b": mb, "metric": f"uq_{uqm}_cov_ht",
                    "diff_a_minus_b": dc["est"], "taylor_lo": dc["ci_lo"], "taylor_hi": dc["ci_hi"],
                    "boot_lo": dc["boot_ci_lo"], "boot_hi": dc["boot_ci_hi"],
                    "n_a_right_b_wrong": None, "n_a_wrong_b_right": None,
                })
                paired_rows.append({
                    "model_a": ma, "model_b": mb, "metric": f"uq_{uqm}_set_size_ht",
                    "diff_a_minus_b": ds["est"], "taylor_lo": ds["ci_lo"], "taylor_hi": ds["ci_hi"],
                    "boot_lo": ds["boot_ci_lo"], "boot_hi": ds["boot_ci_hi"],
                    "n_a_right_b_wrong": None, "n_a_wrong_b_right": None,
                })

    summary = {
        "protocol_version": "v22_task_e_locked_v1",
        "seed": SEED,
        "n_boot": n_boot,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "disclosures": [POSTHOC_8CLS_DISCLOSURE, SHORTLIST_NON_GUARANTEE_DISCLOSURE],
        "warnings": warnings,
        "accounting": ct_accounting,
        "main_table": main_rows,
        "paired_diffs": paired_rows,
        "shortlist_uq": shortlist_rows,
    }
    (out_dir / "task_e_summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(main_rows).to_csv(out_dir / "task_e_main_table.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(out_dir / "task_e_per_class.csv", index=False)
    pd.DataFrame(subgroup_rows).to_csv(out_dir / "task_e_subgroups.csv", index=False)
    pd.DataFrame(shortlist_rows).to_csv(out_dir / "task_e_shortlist_uq.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out_dir / "task_e_paired_diffs.csv", index=False)
    log(f"DONE task_e_score_human | k={k_lab}/{n_total} | models={len(model_specs)} | warnings={len(warnings)} | out={out_dir}")
    return summary


# -----------------------------------------------------------------------------
# Purely synthetic offline self-test (ZERO real Task C sites or labels!)
# -----------------------------------------------------------------------------
def build_synthetic_fixture(seed=12345):
    rng = np.random.default_rng(seed)
    cell_specs = [
        ("R1_covered", "rare_stratum", "S1_water_wet",      25, 297.6869, None),
        ("R1_covered", "rare_stratum", "S2_built_ind",      25, 5815.212, None),
        ("R1_covered", "rare_stratum", "S3_dark_mine_ash",  25, 5.7573,   None),
        ("R1_covered", "rare_stratum", "S4_bright_bare_ob", 25, 527.388,  None),
        ("R1_covered", "srs",          "S0_background",    118, 8312.966, 8312.966),
        ("R1_covered", "srs",          "S2_built_ind",      58, 5815.212, 8312.966),
        ("R1_covered", "srs",          "S4_bright_bare_ob",  1, 527.388,  8312.966),
        ("R2_uncovered", "srs",        "R2_uncovered_srs", 123, 8334.252, 8334.252),
    ]
    role_pool = (["train"] * 219 + ["test"] * 71 + ["calibration"] * 62 + ["validation"] * 46 + ["new_block"] * 2)
    rng.shuffle(role_pool)
    block_ids = rng.choice(np.arange(100000, 100196), size=400, replace=True)

    sites = []
    idx = 0
    for reg, stream, st, cnt, hw, hws in cell_specs:
        for _ in range(cnt):
            sid = f"SYN{idx + 1:04d}"
            sites.append({
                "id": sid, "region": reg, "stream": stream, "stratum": st,
                "ht_weight": hw, "ht_weight_srs_only": hws,
                "block_id": int(block_ids[idx]), "block_role": role_pool[idx],
            })
            idx += 1
    assert len(sites) == 400
    hidden_meta = {
        "N_R1_covered": 1471395,
        "N_R2_uncovered": 1025113,
        "sites": sites,
    }
    page_order = [s["id"] for s in sites]
    rng.shuffle(page_order)

    # Synthetic true labels (0=cannot tell ~4%, 1..10 classes skewed realistically)
    p_cls = np.array([0.05, 0.20, 0.14, 0.22, 0.14, 0.08, 0.04, 0.05, 0.06, 0.02])
    y_true_by_id = {}
    labels_all = []
    for sid in page_order:
        if rng.random() < 0.04:
            lab, cf = 0, 0
        else:
            lab = int(rng.choice(np.arange(1, 11), p=p_cls))
            cf = int(rng.choice([1, 2, 3], p=[0.25, 0.35, 0.40]))
        y_true_by_id[sid] = lab
        labels_all.append({"id": sid, "label": lab, "conf": cf})

    # Synthetic calibrated predictions for 3 models + 40-block synthetic calibration arrays
    def make_probs(y_arr, acc_target, seed_off):
        rr = np.random.default_rng(seed + seed_off)
        n = len(y_arr)
        logits = rr.normal(0.0, 0.8, size=(n, 10))
        for i, yi in enumerate(y_arr):
            cls_i = yi if yi >= 0 else int(rr.integers(0, 10))
            logits[i, cls_i] += acc_target
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        return ex / ex.sum(axis=1, keepdims=True)

    y_eval_vec = np.array([y_true_by_id[s["id"]] - 1 for s in sites])
    cal_blocks = np.repeat(np.arange(40), 50)
    cal_y = rng.integers(0, 10, size=2000)

    specs = []
    for mname, boost, soff in [
        ("v2_dynlocal", 1.7, 10),
        ("V21_ENS_PRIMARY", 2.2, 20),
        ("v22_winner", 2.5, 30),
    ]:
        pe = make_probs(y_eval_vec, boost, soff)
        pc = make_probs(cal_y, boost, soff + 100)
        specs.append({
            "name": mname,
            "probs_by_id": {sites[i]["id"]: pe[i] for i in range(400)},
            "cal": {"y": cal_y, "block_id": cal_blocks, "probs": pc},
        })
    return hidden_meta, page_order, labels_all, specs


def assert_summary_invariants(summary, expect_full=True, expect_non_prefix=False):
    acc = summary["accounting"]
    assert acc["n_eff_all_adj"] > 0 and math.isfinite(acc["n_eff_all_adj"])
    assert acc["n_cannot_tell"] + acc["n_labelled"] == acc["k_supplied"]
    assert 0.0 <= acc["cannot_tell_weighted_share"] <= 1.0
    if expect_full:
        assert abs(acc["sum_w_adj"] - acc["sum_N_h_frame"]) < 1.0, (acc["sum_w_adj"], acc["sum_N_h_frame"])
        assert acc["is_exact_prefix"] is True
    if expect_non_prefix:
        assert any("NON_PREFIX_WARNING" in w for w in summary["warnings"]), summary["warnings"]

    by_m = {r["model"]: r for r in summary["main_table"]}
    for mname, r in by_m.items():
        assert 0.0 <= r["oa10_taylor_lo"] <= r["oa10_ht"] <= r["oa10_taylor_hi"] <= 1.0, r
        assert 0.0 <= r["oa10_boot_lo"] <= r["oa10_boot_hi"] <= 1.0, r
        assert 0.0 <= r["oa10_manski_lo"] <= r["oa10_manski_hi"] <= 1.0, r
        if r["n_cannot_tell"] > 0:
            assert r["oa10_manski_lo"] - 1e-6 <= r["oa10_ht"] <= r["oa10_manski_hi"] + 1e-6, r
        assert 0.0 <= r["oa8_posthoc_ht"] <= 1.0, r
        assert r["oa10_srs_only"] is not None and 0.0 <= r["oa10_srs_only"] <= 1.0

    for d in summary["paired_diffs"]:
        if d["metric"] == "oa10_ht":
            exp_diff = by_m[d["model_a"]]["oa10_ht"] - by_m[d["model_b"]]["oa10_ht"]
            assert abs(d["diff_a_minus_b"] - exp_diff) < 1e-4, (d, exp_diff)
            assert d["taylor_lo"] <= d["diff_a_minus_b"] <= d["taylor_hi"], d

    for u in summary["shortlist_uq"]:
        assert 0.0 <= u["cov_ht"] <= 1.0 and 0.0 <= u["cov_unweighted"] <= 1.0
        assert u["mean_set_size_ht"] >= 0.0


def run_synthetic_tests(out_dir, n_boot=1000):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log("=== RUNNING TASK E SYNTHETIC OFFLINE SELF-TESTS (ZERO REAL TASK C DATA) ===")
    hidden_meta, page_order, labels_all, specs = build_synthetic_fixture()

    # 1. Full 400-site synthetic evaluation
    s_full = run_evaluation(labels_all, hidden_meta, page_order, specs, out_dir / "full_k400", n_boot=n_boot)
    assert_summary_invariants(s_full, expect_full=True, expect_non_prefix=False)
    log("PASS synthetic full k=400 invariants")

    # 2. Partial prefix k=150 in shuffled page order
    s_pref = run_evaluation(labels_all[:150], hidden_meta, page_order, specs, out_dir / "prefix_k150", n_boot=n_boot)
    assert_summary_invariants(s_pref, expect_full=False, expect_non_prefix=False)
    assert s_pref["accounting"]["is_exact_prefix"] is True
    log("PASS synthetic partial prefix k=150 invariants")

    # 3. Non-prefix subset warning check (last 150 IDs)
    s_nonp = run_evaluation(labels_all[-150:], hidden_meta, page_order, specs, out_dir / "nonprefix_k150", n_boot=n_boot)
    assert_summary_invariants(s_nonp, expect_full=False, expect_non_prefix=True)
    log("PASS synthetic non-prefix warning invariants")

    # 4. Assert synthetic model ordering works as expected
    by_m = {r["model"]: r["oa10_ht"] for r in s_full["main_table"]}
    assert by_m["v22_winner"] > by_m["V21_ENS_PRIMARY"] > by_m["v2_dynlocal"], by_m

    report = {
        "status": "PASS",
        "real_task_c_data_touched": False,
        "tests": {
            "full_k400": {
                "n_labelled": s_full["accounting"]["n_labelled"],
                "n_cannot_tell": s_full["accounting"]["n_cannot_tell"],
                "n_eff_labelled_adj": s_full["accounting"]["n_eff_labelled_adj"],
                "n_eff_srs_only": s_full["accounting"]["n_eff_srs_only"],
                "oa10_ht_by_model": by_m,
                "warnings": s_full["warnings"],
            },
            "prefix_k150": {
                "is_exact_prefix": s_pref["accounting"]["is_exact_prefix"],
                "n_labelled": s_pref["accounting"]["n_labelled"],
                "sum_w_adj": s_pref["accounting"]["sum_w_adj"],
                "sum_N_h_frame": s_pref["accounting"]["sum_N_h_frame"],
                "warnings": s_pref["warnings"],
            },
            "nonprefix_k150": {
                "is_exact_prefix": s_nonp["accounting"]["is_exact_prefix"],
                "warnings": s_nonp["warnings"],
            },
        },
    }
    (out_dir / "synthetic_test_report.json").write_text(json.dumps(report, indent=2))
    log("ALL TASK E SYNTHETIC SELF-TESTS PASSED ->", out_dir / "synthetic_test_report.json")


def main():
    ap = argparse.ArgumentParser(description="Singrauli V2.2 Task E: Design-weighted human-label scorer.")
    ap.add_argument("--labels", help="Frozen labels CSV or JSON (id, label 0..10, conf 0..3).")
    ap.add_argument("--hidden-meta", help="sites_hidden_meta.json with region/stream/stratum/ht_weight.")
    ap.add_argument("--page-order", help="label_page/sites.json (list of dicts with id, or dict with 'sites').")
    ap.add_argument("--models", action="append", default=[], help="NAME=PRED_NPZ[:CAL_NPZ] (repeatable).")
    ap.add_argument("--out-dir", default="/kaggle/working/task_e_out")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--synthetic-test", action="store_true", help="Run purely synthetic offline self-test.")
    args = ap.parse_args()

    if args.synthetic_test:
        run_synthetic_tests(args.out_dir, n_boot=min(args.n_boot, 1000))
        return

    if not (args.labels and args.hidden_meta and args.page_order and args.models):
        ap.error("--labels, --hidden-meta, --page-order, and at least one --models are required unless --synthetic-test is set.")

    hidden_meta = json.loads(Path(args.hidden_meta).read_text())
    page_order = load_page_order(args.page_order)
    labels_rows = load_labels(args.labels)
    model_specs = [load_model_spec(s) for s in args.models]
    run_evaluation(labels_rows, hidden_meta, page_order, model_specs, args.out_dir, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
