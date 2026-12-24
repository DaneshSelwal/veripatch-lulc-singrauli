"""V2.3 Method 2: Validation-only Stacking Meta-Learners vs Equal-Logit (CPU, offline).

ZERO test/blind/calibration access! Reads ONLY roles.npz and *_validation.npz across
the 27 validation blocks (4,399 pts; val_gold = 84 pts).
Uses strict nested whole-block CV:
  - Outer: exact lock_v22_ensemble_val.py 9-fold whole-block CV (24 train / 3 val blocks).
  - Inner: 6-fold whole-block CV inside the 24 train blocks (4 blocks/fold) to fit
    hyperparameters / early stopping strictly without touching outer held-out blocks.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import hashlib
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_FP = "9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198"
SEED = 42
NUM_CLASSES = 10
N_BOOT = 5000

V21_TOP5 = [
    ("tm56_3s",       "v21-c1-tm56-3s",    "tm56_3s_validation.npz"),
    ("prithvi56",     "v21-c2-prithvi56",  "prithvi56_validation.npz"),
    ("dynlocal56_3s", "v21-c3-full163-3s", "dynlocal56_3s_validation.npz"),
    ("tm_large56",    "v21-c4-tm-large56", "tm_large56_validation.npz"),
    ("catboost56",    "v21-b3-gbdt56",     "catboost56_validation.npz"),
]
V22_EXTRA = [
    ("v22_a2_winner_3s", "v22-a2-select-val",   "a2_final_winner_3s_validation.npz"),
    ("v22_a1_winner_3s", "v22-a1-conv56-seeds", "a1_final_winner_3s_validation.npz"),
]


def log(*args):
    print(*args, flush=True)


def scatter_scores(scores, classes, n_cls=NUM_CLASSES):
    out = np.full((scores.shape[0], n_cls), -20.0, dtype=np.float64)
    out[:, classes.astype(int)] = scores
    return out


def find_one(slug_frag, filename):
    assert "test" not in filename and "blind" not in filename and "calibration" not in filename, (
        f"FORBIDDEN holdout file access blocked: {filename}"
    )
    hits = [p for p in ROOT.rglob(filename) if slug_frag in str(p.parent)]
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 {filename} under *{slug_frag}*, got {len(hits)}: {hits}")
    return hits[0]


def fit_temp(logits_np, y_true):
    z = logits_np.astype(np.float64)
    idx = np.arange(len(y_true))
    def obj(lt):
        t = math.exp(lt)
        return float(-log_softmax(z / t, axis=1)[idx, y_true].mean())
    res = minimize_scalar(obj, bounds=(math.log(0.25), math.log(4.0)), method="bounded")
    return float(math.exp(res.x))


def make_ece(probs, y_true, n_bins=15):
    conf = probs.max(1)
    correct = (probs.argmax(1) == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def eval_metrics(logits_np, y_true, T=1.0):
    probs = softmax(logits_np.astype(np.float64) / T, axis=1)
    pred = probs.argmax(1)
    nll = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)).mean())
    f1c = f1_score(y_true, pred, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    cm = confusion_matrix(y_true, pred, labels=list(range(NUM_CLASSES)))
    return dict(
        n=int(len(y_true)),
        oa=float(accuracy_score(y_true, pred)),
        macro_f1=float(f1c.mean()),
        nll=nll,
        ece=make_ece(probs, y_true),
        pair_forest_f1=float(0.5 * (f1c[1] + f1c[2])),
        pair_mining_f1=float(0.5 * (f1c[7] + f1c[8])),
        pair_crop_f1=float(0.5 * (f1c[3] + f1c[4])),
        pair_err_forest=int(cm[1, 2] + cm[2, 1]),
        pair_err_mining=int(cm[7, 8] + cm[8, 7]),
        pair_err_crop=int(cm[3, 4] + cm[4, 3]),
    )


def make_boot_idx(blocks, n_boot=N_BOOT, seed=SEED):
    ub = np.unique(blocks)
    by_b = [np.flatnonzero(blocks == b) for b in ub]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ub), size=(n_boot, len(ub)))
    return ub, by_b, draws


def paired_block_boot(z_cand, z_ref, y_true, blocks, ub, by_b, draws):
    pc = softmax(z_cand.astype(np.float64), axis=1)
    pr = softmax(z_ref.astype(np.float64), axis=1)
    n = len(y_true)
    ar = np.arange(n)
    yc = pc.argmax(1)
    yr = pr.argmax(1)
    cor_c = (yc == y_true).astype(np.float64)
    cor_r = (yr == y_true).astype(np.float64)
    nll_c = -np.log(np.clip(pc[ar, y_true], 1e-12, 1.0))
    nll_r = -np.log(np.clip(pr[ar, y_true], 1e-12, 1.0))

    # Precompute block aggregates for fast exact 5,000-draw bootstrap
    nb = len(ub)
    b_n = np.array([len(ix) for ix in by_b], dtype=np.float64)
    b_dc = np.array([cor_c[ix].sum() - cor_r[ix].sum() for ix in by_b], dtype=np.float64)
    b_dn = np.array([nll_c[ix].sum() - nll_r[ix].sum() for ix in by_b], dtype=np.float64)

    # Confusion stats per block for macro F1: tp, pred_cnt, true_cnt
    b_tp_c = np.zeros((nb, NUM_CLASSES), dtype=np.float64)
    b_pp_c = np.zeros((nb, NUM_CLASSES), dtype=np.float64)
    b_tp_r = np.zeros((nb, NUM_CLASSES), dtype=np.float64)
    b_pp_r = np.zeros((nb, NUM_CLASSES), dtype=np.float64)
    b_tr = np.zeros((nb, NUM_CLASSES), dtype=np.float64)
    for bi, ix in enumerate(by_b):
        yt = y_true[ix]
        np.add.at(b_tr[bi], yt, 1.0)
        np.add.at(b_pp_c[bi], yc[ix], 1.0)
        np.add.at(b_pp_r[bi], yr[ix], 1.0)
        mc = yc[ix] == yt
        mr = yr[ix] == yt
        np.add.at(b_tp_c[bi], yt[mc], 1.0)
        np.add.at(b_tp_r[bi], yt[mr], 1.0)

    # Vectorize in chunks to keep RAM tiny
    doa = np.empty(len(draws), dtype=np.float64)
    dnll = np.empty(len(draws), dtype=np.float64)
    df1 = np.empty(len(draws), dtype=np.float64)
    for s in range(0, len(draws), 500):
        d = draws[s:s + 500]
        # Build weights (B, nb)
        w = np.zeros((len(d), nb), dtype=np.float64)
        for bi in range(len(d)):
            np.add.at(w[bi], d[bi], 1.0)
        tot_n = np.maximum(w @ b_n, 1.0)
        doa[s:s + 500] = (w @ b_dc) / tot_n
        dnll[s:s + 500] = (w @ b_dn) / tot_n
        tr_s = w @ b_tr
        tp_c = w @ b_tp_c
        pp_c = w @ b_pp_c
        tp_r = w @ b_tp_r
        pp_r = w @ b_pp_r
        f1_c = np.where((tr_s + pp_c) > 0, 2.0 * tp_c / np.maximum(tr_s + pp_c, 1e-12), 0.0)
        f1_r = np.where((tr_s + pp_r) > 0, 2.0 * tp_r / np.maximum(tr_s + pp_r, 1e-12), 0.0)
        present = tr_s > 0
        df1[s:s + 500] = np.nanmean(np.where(present, f1_c - f1_r, np.nan), axis=1)

    return dict(
        d_oa_lo=float(np.percentile(doa, 2.5)),
        d_oa_hi=float(np.percentile(doa, 97.5)),
        d_f1_lo=float(np.percentile(df1, 2.5)),
        d_f1_hi=float(np.percentile(df1, 97.5)),
        d_nll_lo=float(np.percentile(dnll, 2.5)),
        d_nll_hi=float(np.percentile(dnll, 97.5)),
    )


def make_inner_folds(blocks_tr, n_inner=6, seed=SEED):
    ub = np.unique(blocks_tr)
    perm = np.random.default_rng(seed).permutation(ub)
    return [perm[i::n_inner] for i in range(n_inner)]


def build_stack_features(z_list):
    """z_list: list of M arrays (N, 10) already temperature-scaled per member."""
    z_arr = np.stack(z_list, axis=1)  # (N, M, 10)
    n, m, c = z_arr.shape
    z_flat = z_arr.reshape(n, m * c)
    z_mean = z_arr.mean(axis=1)
    z_std = z_arr.std(axis=1)
    logp = log_softmax(z_arr, axis=2)
    probs = np.exp(logp)
    ent = -(probs * logp).sum(axis=2)  # (N, M)
    psort = np.sort(probs, axis=2)
    margin = psort[:, :, -1] - psort[:, :, -2]  # (N, M)
    return dict(
        z_arr=z_arr,
        z_flat=z_flat,
        z_mean=z_mean,
        logp_unc=np.concatenate([logp.reshape(n, m * c), ent, margin], axis=1),
        gbdt_feat=np.concatenate([z_flat, z_mean, z_std, ent, margin], axis=1),
    )


def fit_simplex_weights(z_arr, y_true, lam):
    n, m, c = z_arr.shape
    idx = np.arange(n)
    inv_n = 1.0 / n
    z_eq_w = 1.0 / m
    y_oh = np.eye(c, dtype=np.float64)[y_true]
    lt_lo, lt_hi = math.log(0.25), math.log(4.0)

    def obj_and_grad(theta):
        lw = theta[:m] - theta[:m].max()
        w = np.exp(lw)
        w /= w.sum()
        lt = float(theta[m])
        t = math.exp(lt)
        z_raw = np.tensordot(z_arr, w, axes=([1], [0]))  # (n, c)
        z_comb = z_raw / t
        lp = log_softmax(z_comb, axis=1)
        p = np.exp(lp)
        nll = -float(lp[idx, y_true].mean())
        diff_w = w - z_eq_w
        reg = lam * float(np.sum(diff_w * diff_w))
        dz = (p - y_oh) * (inv_n / t)  # (n, c)
        gw = np.einsum("nc,nmc->m", dz, z_arr) + 2.0 * lam * diff_w
        # Softmax Jacobian: dL/dlw = w * (gw - sum(w * gw))
        g_lw = w * (gw - float(np.dot(w, gw)))
        g_lt = -float(np.sum(dz * z_raw))
        return nll + reg, np.append(g_lw, g_lt)

    x0 = np.zeros(m + 1, dtype=np.float64)
    res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B", bounds=[(-6.0, 6.0)] * m + [(lt_lo, lt_hi)])
    lw = res.x[:m] - res.x[:m].max()
    w = np.exp(lw)
    w /= w.sum()
    t = float(math.exp(res.x[m]))
    return w, t


def fit_classwise_weights(z_arr, y_true, lam):
    """6x10 weights shrunk toward uniform 1/M, column-normalized via softmax (analytic gradient)."""
    n, m, c = z_arr.shape
    idx = np.arange(n)
    inv_n = 1.0 / n
    u = 1.0 / m
    y_oh = np.eye(c, dtype=np.float64)[y_true]
    lt_lo, lt_hi = math.log(0.25), math.log(4.0)

    def obj_and_grad(theta):
        lw = theta[:m * c].reshape(m, c)
        lw = lw - lw.max(axis=0, keepdims=True)
        w = np.exp(lw)
        w /= w.sum(axis=0, keepdims=True)
        lt = float(theta[m * c])
        t = math.exp(lt)
        z_raw = np.einsum("nmc,mc->nc", z_arr, w)
        z_comb = z_raw / t
        lp = log_softmax(z_comb, axis=1)
        p = np.exp(lp)
        nll = -float(lp[idx, y_true].mean())
        diff_w = w - u
        reg = lam * float(np.sum(diff_w * diff_w))
        dz = (p - y_oh) * (inv_n / t)
        gw = np.einsum("nc,nmc->mc", dz, z_arr) + 2.0 * lam * diff_w
        g_lw = w * (gw - np.sum(w * gw, axis=0, keepdims=True))
        g_lt = -float(np.sum(dz * z_raw))
        return nll + reg, np.append(g_lw.ravel(), g_lt)

    x0 = np.zeros(m * c + 1, dtype=np.float64)
    res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B", bounds=[(-4.0, 4.0)] * (m * c) + [(lt_lo, lt_hi)], options={"maxiter": 200})
    lw = res.x[:m * c].reshape(m, c)
    lw = lw - lw.max(axis=0, keepdims=True)
    w = np.exp(lw)
    w /= w.sum(axis=0, keepdims=True)
    t = float(math.exp(res.x[m * c]))
    return w, t


def fit_logreg_residual(z_flat, z_eq, y_true, lam):
    """Minimize CE(z_eq + z_flat @ W + b, y) + 0.5 * lam * ||W||_F^2 / N."""
    n, d = z_flat.shape
    c = NUM_CLASSES
    y_oh = np.eye(c, dtype=np.float64)[y_true]
    inv_n = 1.0 / n

    def obj_and_grad(theta):
        W = theta[:d * c].reshape(d, c)
        b = theta[d * c:]
        z = z_eq + z_flat @ W + b[None, :]
        lp = log_softmax(z, axis=1)
        p = np.exp(lp)
        nll = -np.sum(y_oh * lp) * inv_n
        reg = 0.5 * lam * np.sum(W * W) * inv_n
        dz = (p - y_oh) * inv_n
        gW = z_flat.T @ dz + (lam * inv_n) * W
        gb = dz.sum(axis=0)
        return float(nll + reg), np.concatenate([gW.ravel(), gb])

    x0 = np.zeros(d * c + c, dtype=np.float64)
    res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 250})
    W = res.x[:d * c].reshape(d, c)
    b = res.x[d * c:]
    return W, b


def run_pool(pool_name, members, val_logits, y_va, b_va, va_gold_mask, folds, ub, by_b, draws, full_methods=True):
    log(f"\n=== POOL {pool_name} (M={len(members)}): {members} ===")
    n = len(y_va)
    method_names = ["EQ_LOGIT", "SIMPLEX_WTD", "LOGREG_RESIDUAL_L2", "GBDT_LGBM"]
    if full_methods:
        method_names = [
            "EQ_LOGIT", "SIMPLEX_WTD", "CLASSWISE_WTD",
            "LOGREG_RESIDUAL_L2", "LOGREG_FULL_L2", "LOGREG_PROB_UNC",
            "GBDT_LGBM", "GBDT_HIST",
        ]

    import lightgbm as lgb

    oof = {mn: np.zeros((n, NUM_CLASSES), dtype=np.float64) for mn in method_names}
    meta_info = {mn: [] for mn in oof}

    for fi, hb in enumerate(folds):
        tf0 = time.monotonic()
        mv = np.isin(b_va, hb)
        mt = ~mv
        yt, bt = y_va[mt], b_va[mt]
        iflds = make_inner_folds(bt, n_inner=3, seed=SEED + fi)

        # Per-member temperature scaling fitted STRICTLY on outer 24 train blocks
        zt_list, zv_list, temps = [], [], {}
        for mname in members:
            Tm = fit_temp(val_logits[mname][mt], yt)
            temps[mname] = Tm
            zt_list.append(val_logits[mname][mt] / Tm)
            zv_list.append(val_logits[mname][mv] / Tm)

        ft = build_stack_features(zt_list)
        fv = build_stack_features(zv_list)

        # 1. Equal-logit baseline (+ T_ens on 24 train blocks)
        Te_eq = fit_temp(ft["z_mean"], yt)
        oof["EQ_LOGIT"][mv] = fv["z_mean"] / Te_eq
        meta_info["EQ_LOGIT"].append({"Te": round(Te_eq, 4)})

        # 2. Simplex-weighted logit (inner CV over lambda)
        lams_s = [0.0, 0.01, 0.05, 0.2, 1.0, 5.0]
        best_lam, best_nll = lams_s[0], np.inf
        for lam in lams_s:
            in_oof = np.zeros((len(yt), NUM_CLASSES), dtype=np.float64)
            for ihb in iflds:
                imv = np.isin(bt, ihb)
                imt = ~imv
                w, t = fit_simplex_weights(ft["z_arr"][imt], yt[imt], lam)
                in_oof[imv] = np.tensordot(ft["z_arr"][imv], w, axes=([1], [0])) / t
            nll = float(-log_softmax(in_oof, axis=1)[np.arange(len(yt)), yt].mean())
            if nll < best_nll:
                best_nll, best_lam = nll, lam
        w_s, t_s = fit_simplex_weights(ft["z_arr"], yt, best_lam)
        oof["SIMPLEX_WTD"][mv] = np.tensordot(fv["z_arr"], w_s, axes=([1], [0])) / t_s
        meta_info["SIMPLEX_WTD"].append({"lam": best_lam, "w": [round(float(x), 3) for x in w_s], "T": round(t_s, 3)})

        # 3. Class-wise weighted logit (inner CV over lambda)
        if "CLASSWISE_WTD" in oof:
            lams_c = [0.05, 0.2, 1.0, 5.0, 20.0]
            best_lam, best_nll = lams_c[0], np.inf
            for lam in lams_c:
                in_oof = np.zeros((len(yt), NUM_CLASSES), dtype=np.float64)
                for ihb in iflds:
                    imv = np.isin(bt, ihb)
                    imt = ~imv
                    wc, tc = fit_classwise_weights(ft["z_arr"][imt], yt[imt], lam)
                    in_oof[imv] = (ft["z_arr"][imv] * wc[None, :, :]).sum(axis=1) / tc
                nll = float(-log_softmax(in_oof, axis=1)[np.arange(len(yt)), yt].mean())
                if nll < best_nll:
                    best_nll, best_lam = nll, lam
            wc, tc = fit_classwise_weights(ft["z_arr"], yt, best_lam)
            oof["CLASSWISE_WTD"][mv] = (fv["z_arr"] * wc[None, :, :]).sum(axis=1) / tc
            meta_info["CLASSWISE_WTD"].append({"lam": best_lam, "T": round(tc, 3)})

        # 4. Residual L2 multinomial logistic regression over equal-logit offset
        lams_r = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
        sc_r = StandardScaler().fit(ft["z_flat"])
        xtr_r = sc_r.transform(ft["z_flat"])
        xva_r = sc_r.transform(fv["z_flat"])
        best_lam, best_nll = lams_r[-1], np.inf
        for lam in lams_r:
            in_oof = np.zeros((len(yt), NUM_CLASSES), dtype=np.float64)
            for ihb in iflds:
                imv = np.isin(bt, ihb)
                imt = ~imv
                W, b = fit_logreg_residual(xtr_r[imt], ft["z_mean"][imt], yt[imt], lam)
                in_oof[imv] = ft["z_mean"][imv] + xtr_r[imv] @ W + b[None, :]
            nll = float(-log_softmax(in_oof, axis=1)[np.arange(len(yt)), yt].mean())
            if nll < best_nll:
                best_nll, best_lam = nll, lam
        W_r, b_r = fit_logreg_residual(xtr_r, ft["z_mean"], yt, best_lam)
        zt_r = ft["z_mean"] + xtr_r @ W_r + b_r[None, :]
        Te_r = fit_temp(zt_r, yt)
        oof["LOGREG_RESIDUAL_L2"][mv] = (fv["z_mean"] + xva_r @ W_r + b_r[None, :]) / Te_r
        meta_info["LOGREG_RESIDUAL_L2"].append({"lam": best_lam, "Te": round(Te_r, 3)})

        # 5. Full multinomial LogisticRegression on standardized calibrated logits
        if "LOGREG_FULL_L2" in oof:
            cs = [3e-3, 1e-2, 3e-2, 0.1, 0.3]
            best_c, best_nll = cs[0], np.inf
            for C in cs:
                in_oof = np.zeros((len(yt), NUM_CLASSES), dtype=np.float64)
                for ihb in iflds:
                    imv = np.isin(bt, ihb)
                    imt = ~imv
                    clf = LogisticRegression(C=C, tol=1e-3, max_iter=200, random_state=SEED)
                    clf.fit(xtr_r[imt], yt[imt])
                    in_oof[imv] = scatter_scores(clf.decision_function(xtr_r[imv]), clf.classes_)
                nll = float(-log_softmax(in_oof, axis=1)[np.arange(len(yt)), yt].mean())
                if nll < best_nll:
                    best_nll, best_c = nll, C
            clf = LogisticRegression(C=best_c, tol=1e-3, max_iter=200, random_state=SEED).fit(xtr_r, yt)
            Te_lr = fit_temp(scatter_scores(clf.decision_function(xtr_r), clf.classes_), yt)
            oof["LOGREG_FULL_L2"][mv] = scatter_scores(clf.decision_function(xva_r), clf.classes_) / Te_lr
            meta_info["LOGREG_FULL_L2"].append({"C": best_c, "Te": round(Te_lr, 3)})

        # 6. LogisticRegression on log-probs + member entropies + margins
        if "LOGREG_PROB_UNC" in oof:
            sc_u = StandardScaler().fit(ft["logp_unc"])
            xtr_u = sc_u.transform(ft["logp_unc"])
            xva_u = sc_u.transform(fv["logp_unc"])
            cs = [3e-3, 1e-2, 3e-2, 0.1, 0.3]
            best_c, best_nll = cs[0], np.inf
            for C in cs:
                in_oof = np.zeros((len(yt), NUM_CLASSES), dtype=np.float64)
                for ihb in iflds:
                    imv = np.isin(bt, ihb)
                    imt = ~imv
                    clf = LogisticRegression(C=C, tol=1e-3, max_iter=200, random_state=SEED)
                    clf.fit(xtr_u[imt], yt[imt])
                    in_oof[imv] = scatter_scores(clf.decision_function(xtr_u[imv]), clf.classes_)
                nll = float(-log_softmax(in_oof, axis=1)[np.arange(len(yt)), yt].mean())
                if nll < best_nll:
                    best_nll, best_c = nll, C
            clf = LogisticRegression(C=best_c, tol=1e-3, max_iter=200, random_state=SEED).fit(xtr_u, yt)
            Te_u = fit_temp(scatter_scores(clf.decision_function(xtr_u), clf.classes_), yt)
            oof["LOGREG_PROB_UNC"][mv] = scatter_scores(clf.decision_function(xva_u), clf.classes_) / Te_u
            meta_info["LOGREG_PROB_UNC"].append({"C": best_c, "Te": round(Te_u, 3)})

        # 7. LightGBM shallow stacking meta-learner (single-threaded, zero OpenMP deadlock)
        Xg_tr, Xg_va = ft["gbdt_feat"], fv["gbdt_feat"]
        best_iters = []
        for ihb in iflds:
            imv = np.isin(bt, ihb)
            imt = ~imv
            m_in = lgb.LGBMClassifier(
                objective="multiclass", num_class=NUM_CLASSES,
                max_depth=2, num_leaves=4, min_child_samples=40,
                learning_rate=0.04, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.5, reg_lambda=15.0, reg_alpha=1.0,
                n_estimators=300, random_state=SEED, n_jobs=1, verbose=-1,
            )
            m_in.fit(
                Xg_tr[imt], yt[imt],
                eval_set=[(Xg_tr[imv], yt[imv])],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            best_iters.append(max(20, int(m_in.best_iteration_)))
        n_est = int(np.median(best_iters))
        m_lgb = lgb.LGBMClassifier(
            objective="multiclass", num_class=NUM_CLASSES,
            max_depth=2, num_leaves=4, min_child_samples=40,
            learning_rate=0.04, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.5, reg_lambda=15.0, reg_alpha=1.0,
            n_estimators=n_est, random_state=SEED, n_jobs=1, verbose=-1,
        )
        m_lgb.fit(Xg_tr, yt)
        z_lgb_tr = m_lgb.predict(Xg_tr, raw_score=True)
        Te_lgb = fit_temp(z_lgb_tr, yt)
        oof["GBDT_LGBM"][mv] = m_lgb.predict(Xg_va, raw_score=True) / Te_lgb
        meta_info["GBDT_LGBM"].append({"n_est": n_est, "Te": round(Te_lgb, 3)})

        # 8. sklearn HistGradientBoosting shallow stacker (inner 3-fold CV over max_iter)
        if "GBDT_HIST" in oof:
            h_iters = [40, 80, 140]
            best_hi, best_nll = h_iters[0], np.inf
            for hi in h_iters:
                in_oof = np.zeros((len(yt), NUM_CLASSES), dtype=np.float64)
                for ihb in iflds:
                    imv = np.isin(bt, ihb)
                    imt = ~imv
                    hb_m = HistGradientBoostingClassifier(
                        max_depth=2, max_leaf_nodes=4, min_samples_leaf=40,
                        l2_regularization=15.0, learning_rate=0.05,
                        max_iter=hi, early_stopping=False, random_state=SEED,
                    )
                    hb_m.fit(Xg_tr[imt], yt[imt])
                    in_oof[imv] = scatter_scores(hb_m.decision_function(Xg_tr[imv]), hb_m.classes_)
                nll = float(-log_softmax(in_oof, axis=1)[np.arange(len(yt)), yt].mean())
                if nll < best_nll:
                    best_nll, best_hi = nll, hi
            hb_f = HistGradientBoostingClassifier(
                max_depth=2, max_leaf_nodes=4, min_samples_leaf=40,
                l2_regularization=15.0, learning_rate=0.05,
                max_iter=best_hi, early_stopping=False, random_state=SEED,
            ).fit(Xg_tr, yt)
            z_hb_tr = scatter_scores(hb_f.decision_function(Xg_tr), hb_f.classes_)
            Te_hb = fit_temp(z_hb_tr, yt)
            oof["GBDT_HIST"][mv] = scatter_scores(hb_f.decision_function(Xg_va), hb_f.classes_) / Te_hb
            meta_info["GBDT_HIST"].append({"max_iter": best_hi, "Te": round(Te_hb, 3)})

        log(f"  outer fold {fi+1}/9 done ({time.monotonic() - tf0:.1f}s)")

    rows = []
    ref_z = oof["EQ_LOGIT"]
    for mn, z_oof in oof.items():
        ma = eval_metrics(z_oof, y_va)
        mg = eval_metrics(z_oof[va_gold_mask], y_va[va_gold_mask])
        ci = paired_block_boot(z_oof, ref_z, y_va, b_va, ub, by_b, draws) if mn != "EQ_LOGIT" else dict(
            d_oa_lo=0.0, d_oa_hi=0.0, d_f1_lo=0.0, d_f1_hi=0.0, d_nll_lo=0.0, d_nll_hi=0.0
        )
        ref_ma = eval_metrics(ref_z, y_va)
        row = dict(
            pool=pool_name,
            n_models=len(members),
            method=f"{pool_name}_{mn}",
            oa=round(ma["oa"], 5),
            macro_f1=round(ma["macro_f1"], 5),
            nll=round(ma["nll"], 5),
            ece=round(ma["ece"], 5),
            d_oa_vs_pool_eq=round(ma["oa"] - ref_ma["oa"], 5),
            d_oa_lo=round(ci["d_oa_lo"], 5), d_oa_hi=round(ci["d_oa_hi"], 5),
            d_f1_vs_pool_eq=round(ma["macro_f1"] - ref_ma["macro_f1"], 5),
            d_f1_lo=round(ci["d_f1_lo"], 5), d_f1_hi=round(ci["d_f1_hi"], 5),
            d_nll_vs_pool_eq=round(ma["nll"] - ref_ma["nll"], 5),
            d_nll_lo=round(ci["d_nll_lo"], 5), d_nll_hi=round(ci["d_nll_hi"], 5),
            gold_oa=round(mg["oa"], 5),
            gold_f1=round(mg["macro_f1"], 5),
            gold_nll=round(mg["nll"], 5),
            pair_forest_f1=round(ma["pair_forest_f1"], 5),
            pair_mining_f1=round(ma["pair_mining_f1"], 5),
            pair_crop_f1=round(ma["pair_crop_f1"], 5),
            pair_err_forest=ma["pair_err_forest"],
            pair_err_mining=ma["pair_err_mining"],
            pair_err_crop=ma["pair_err_crop"],
        )
        rows.append(row)
        log(
            f"  RES {row['method']:26s} | OA={row['oa']:.4f} F1={row['macro_f1']:.4f} NLL={row['nll']:.4f} ECE={row['ece']:.4f} "
            f"| ΔOA=[{100*row['d_oa_lo']:+.2f},{100*row['d_oa_hi']:+.2f}]pp ΔF1=[{100*row['d_f1_lo']:+.2f},{100*row['d_f1_hi']:+.2f}]pp "
            f"| gold={row['gold_oa']:.4f}"
        )
    return rows, oof, meta_info


def main():
    t0 = time.monotonic()
    log("START V2.3 Method 2: Validation-only Stacking Meta-Learners (CPU, offline)")

    # Verify roles SHA-256 across all sources
    ids = blk = y = role = None
    for slug in ("v21-c1-tm56-3s", "v21-c2-prithvi56", "v21-c3-full163-3s", "v21-c4-tm-large56", "v21-b3-gbdt56", "v22-a1-conv56-seeds"):
        with np.load(find_one(slug, "roles.npz"), allow_pickle=False) as z:
            ids, blk, y, role = z["id"].astype(str), z["block_id"].astype(int), z["y"].astype(int), z["role"].astype(int)
        fp = hashlib.sha256("\n".join(f"{ids[i]},{blk[i]},{y[i]},{role[i]}" for i in range(len(y))).encode()).hexdigest()
        assert fp == EXPECTED_FP, f"{slug}: fingerprint mismatch {fp}"
    log("ROLES_VERIFIED", EXPECTED_FP)

    va_idx = np.flatnonzero(role == 1)
    ids_va, y_va, b_va = ids[va_idx], y[va_idx], blk[va_idx]
    va_gold_mask = np.char.startswith(ids_va.astype(str), "gold:")
    assert len(y_va) == 4399 and int(va_gold_mask.sum()) == 84 and len(np.unique(b_va)) == 27

    val_logits = {}
    for mname, slug, fn in V21_TOP5 + V22_EXTRA:
        with np.load(find_one(slug, fn), allow_pickle=False) as z:
            assert np.array_equal(z["id"].astype(str), ids_va), f"{mname}: id mismatch"
            assert np.array_equal(z["y"].astype(int), y_va), f"{mname}: y mismatch"
            assert np.array_equal(z["block_id"].astype(int), b_va), f"{mname}: block mismatch"
            zl = z["logits"].astype(np.float64)
            assert np.isfinite(zl).all()
            val_logits[mname] = zl

    # Exact V2.2 outer 9-fold whole-block CV across 27 validation blocks
    ub = np.unique(b_va)
    perm = np.random.default_rng(SEED).permutation(ub)
    folds = [perm[i::9] for i in range(9)]
    ub_b, by_b, draws = make_boot_idx(b_va, n_boot=N_BOOT, seed=SEED)

    pool6 = [x[0] for x in V21_TOP5] + ["v22_a2_winner_3s"]
    pool7 = pool6 + ["v22_a1_winner_3s"]

    rows6, oof6, info6 = run_pool("M6", pool6, val_logits, y_va, b_va, va_gold_mask, folds, ub_b, by_b, draws, full_methods=True)

    # Strict parity check against locked V22_ENS_PRIMARY (V22_ADD_A2)
    eq6 = [r for r in rows6 if r["method"] == "M6_EQ_LOGIT"][0]
    assert abs(eq6["oa"] - 0.83019) < 1e-4, f"V22 OA parity fail: {eq6['oa']}"
    assert abs(eq6["macro_f1"] - 0.8236) < 2e-4, f"V22 F1 parity fail: {eq6['macro_f1']}"
    assert abs(eq6["nll"] - 0.4627) < 2e-4, f"V22 NLL parity fail: {eq6['nll']}"
    log(f"PARITY_V22_EXACT PASS | OA={eq6['oa']:.5f} F1={eq6['macro_f1']:.5f} NLL={eq6['nll']:.5f}")

    rows7, oof7, info7 = run_pool("M7", pool7, val_logits, y_va, b_va, va_gold_mask, folds, ub_b, by_b, draws, full_methods=False)

    # Compute paired Δ vs M6_EQ_LOGIT (locked V22_ENS_PRIMARY) for all M7 rows too
    ref_z = oof6["EQ_LOGIT"]
    ref_ma = eval_metrics(ref_z, y_va)
    for r in rows7:
        mn = r["method"].replace("M7_", "")
        ci = paired_block_boot(oof7[mn], ref_z, y_va, b_va, ub_b, by_b, draws)
        r["d_oa_vs_v22"] = round(r["oa"] - ref_ma["oa"], 5)
        r["d_f1_vs_v22"] = round(r["macro_f1"] - ref_ma["macro_f1"], 5)
        r["d_nll_vs_v22"] = round(r["nll"] - ref_ma["nll"], 5)
        r["d_oa_v22_lo"], r["d_oa_v22_hi"] = round(ci["d_oa_lo"], 5), round(ci["d_oa_hi"], 5)
        r["d_f1_v22_lo"], r["d_f1_v22_hi"] = round(ci["d_f1_lo"], 5), round(ci["d_f1_hi"], 5)
        r["d_nll_v22_lo"], r["d_nll_v22_hi"] = round(ci["d_nll_lo"], 5), round(ci["d_nll_hi"], 5)
    for r in rows6:
        r["d_oa_vs_v22"] = r["d_oa_vs_pool_eq"]
        r["d_f1_vs_v22"] = r["d_f1_vs_pool_eq"]
        r["d_nll_vs_v22"] = r["d_nll_vs_pool_eq"]
        r["d_oa_v22_lo"], r["d_oa_v22_hi"] = r["d_oa_lo"], r["d_oa_hi"]
        r["d_f1_v22_lo"], r["d_f1_v22_hi"] = r["d_f1_lo"], r["d_f1_hi"]
        r["d_nll_v22_lo"], r["d_nll_v22_hi"] = r["d_nll_lo"], r["d_nll_hi"]

    all_rows = rows6 + rows7
    df = pd.DataFrame(all_rows).sort_values("nll").reset_index(drop=True)
    df.to_csv(OUT / "m2_stacking_results.csv", index=False)

    best_row = df.iloc[0].to_dict()
    bname = best_row["method"]
    best_oof = oof6[bname[3:]] if bname.startswith("M6_") else oof7[bname[3:]]
    np.savez_compressed(
        OUT / "m2_best_oof_val.npz",
        id=ids_va, y=y_va, block_id=b_va, logits=best_oof.astype(np.float32),
        method=np.array(bname),
    )
    summary = dict(
        status="COMPLETE_VAL_ONLY",
        split_fingerprint=EXPECTED_FP,
        holdout_touched=False,
        v22_baseline=eq6,
        best_by_nll=best_row,
        best_by_oa=df.sort_values("oa", ascending=False).iloc[0].to_dict(),
        best_by_f1=df.sort_values("macro_f1", ascending=False).iloc[0].to_dict(),
        fold_meta_m6=info6,
        fold_meta_m7=info7,
        elapsed_sec=round(time.monotonic() - t0, 1),
    )
    (OUT / "m2_stacking_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"BEST_NLL: {best_row['method']} | OA={best_row['oa']:.4f} F1={best_row['macro_f1']:.4f} NLL={best_row['nll']:.4f}")
    log(f"BEST_OA:  {summary['best_by_oa']['method']} | OA={summary['best_by_oa']['oa']:.4f} F1={summary['best_by_oa']['macro_f1']:.4f}")
    log(f"BEST_F1:  {summary['best_by_f1']['method']} | OA={summary['best_by_f1']['oa']:.4f} F1={summary['best_by_f1']['macro_f1']:.4f}")
    log(f"DONE v23_m2_stacking_val in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
