"""V2.3 M1 Block-CV Evaluation (CPU, offline, ZERO holdout touched!).

Evaluates all 9 M1 seed-42 candidates (5 DynamicLocal + 4 TerraMind) as ADD and SWAP
into locked V22_ENS_PRIMARY on the exact 9-fold whole-block CV across 27 validation blocks
with 5,000-draw paired whole-block bootstrap 95% CIs.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_FP = "9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198"
SEED = 42
NUM_CLASSES = 10
N_BOOT = 5000

V22_MEMBERS = [
    ("tm56_3s",          "v21-c1-tm56-3s",    "tm56_3s_validation.npz"),
    ("prithvi56",        "v21-c2-prithvi56",  "prithvi56_validation.npz"),
    ("dynlocal56_3s",    "v21-c3-full163-3s", "dynlocal56_3s_validation.npz"),
    ("tm_large56",       "v21-c4-tm-large56", "tm_large56_validation.npz"),
    ("catboost56",       "v21-b3-gbdt56",     "catboost56_validation.npz"),
    ("v22_a2_winner_3s", "v22-a2-select-val", "a2_final_winner_3s_validation.npz"),
]
DYN_M1 = ["ce_base", "cb_focal_g15", "focal_pair_margin", "ohem_pair_mine", "focal_ohem_paste50"]
TM_M1 = ["cb_focal_g15", "focal_pair_margin", "ohem_pair_mine", "focal_ohem_paste50"]


def find_one(slug_frag, filename):
    assert "test" not in filename and "blind" not in filename and "calibration" not in filename
    hits = [p for p in ROOT.rglob(filename) if slug_frag in str(p.parent)]
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 {filename} under *{slug_frag}*, got {len(hits)}: {hits}")
    return hits[0]


def fit_temp(z_np, y_true):
    z = z_np.astype(np.float64)
    idx = np.arange(len(y_true))
    res = minimize_scalar(
        lambda lt: float(-log_softmax(z / math.exp(lt), axis=1)[idx, y_true].mean()),
        bounds=(math.log(0.25), math.log(4.0)),
        method="bounded",
    )
    return float(math.exp(res.x))


def eval_m(z, y_true):
    p = softmax(z.astype(np.float64), axis=1)
    pred = p.argmax(1)
    nll = float(-np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-12, 1.0)).mean())
    f1c = f1_score(y_true, pred, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    cm = confusion_matrix(y_true, pred, labels=list(range(NUM_CLASSES)))
    return dict(
        oa=float(accuracy_score(y_true, pred)), f1=float(f1c.mean()), nll=nll,
        pair_forest_f1=float(0.5 * (f1c[1] + f1c[2])),
        pair_mining_f1=float(0.5 * (f1c[7] + f1c[8])),
        pair_crop_f1=float(0.5 * (f1c[3] + f1c[4])),
        pair_err_forest=int(cm[1, 2] + cm[2, 1]),
        pair_err_mining=int(cm[7, 8] + cm[8, 7]),
        pair_err_crop=int(cm[3, 4] + cm[4, 3]),
    )


def eval_blockcv(logits_map, members, y_va, b_va, folds):
    oof = np.zeros((len(y_va), NUM_CLASSES), dtype=np.float64)
    for hb in folds:
        mv = np.isin(b_va, hb)
        mt = ~mv
        zt = np.zeros((int(mt.sum()), NUM_CLASSES), dtype=np.float64)
        zv = np.zeros((int(mv.sum()), NUM_CLASSES), dtype=np.float64)
        for mn in members:
            Tm = fit_temp(logits_map[mn][mt], y_va[mt])
            zt += logits_map[mn][mt] / Tm
            zv += logits_map[mn][mv] / Tm
        zt /= len(members)
        zv /= len(members)
        Te = fit_temp(zt, y_va[mt])
        oof[mv] = zv / Te
    return oof


def paired_boot(zc, zr, y_true, ub, by_b, draws):
    pc, pr = softmax(zc.astype(np.float64), axis=1), softmax(zr.astype(np.float64), axis=1)
    ar = np.arange(len(y_true))
    yc, yr = pc.argmax(1), pr.argmax(1)
    dc = (yc == y_true).astype(np.float64) - (yr == y_true).astype(np.float64)
    dn = -np.log(np.clip(pc[ar, y_true], 1e-12, 1.0)) + np.log(np.clip(pr[ar, y_true], 1e-12, 1.0))
    nb = len(ub)
    b_n = np.array([len(ix) for ix in by_b], dtype=np.float64)
    b_dc = np.array([dc[ix].sum() for ix in by_b], dtype=np.float64)
    b_dn = np.array([dn[ix].sum() for ix in by_b], dtype=np.float64)
    b_tr = np.zeros((nb, NUM_CLASSES))
    b_tpc = np.zeros((nb, NUM_CLASSES)); b_ppc = np.zeros((nb, NUM_CLASSES))
    b_tpr = np.zeros((nb, NUM_CLASSES)); b_ppr = np.zeros((nb, NUM_CLASSES))
    for bi, ix in enumerate(by_b):
        yt = y_true[ix]
        np.add.at(b_tr[bi], yt, 1.0)
        np.add.at(b_ppc[bi], yc[ix], 1.0); np.add.at(b_ppr[bi], yr[ix], 1.0)
        np.add.at(b_tpc[bi], yt[yc[ix] == yt], 1.0); np.add.at(b_tpr[bi], yt[yr[ix] == yt], 1.0)
    doa, dnll, df1 = np.empty(len(draws)), np.empty(len(draws)), np.empty(len(draws))
    for s in range(0, len(draws), 500):
        d = draws[s:s + 500]
        w = np.zeros((len(d), nb))
        for i in range(len(d)):
            np.add.at(w[i], d[i], 1.0)
        tn = np.maximum(w @ b_n, 1.0)
        doa[s:s + 500] = (w @ b_dc) / tn
        dnll[s:s + 500] = (w @ b_dn) / tn
        trs = w @ b_tr
        fc = np.where((trs + w @ b_ppc) > 0, 2 * (w @ b_tpc) / np.maximum(trs + w @ b_ppc, 1e-12), 0.0)
        fr = np.where((trs + w @ b_ppr) > 0, 2 * (w @ b_tpr) / np.maximum(trs + w @ b_ppr, 1e-12), 0.0)
        df1[s:s + 500] = np.nanmean(np.where(trs > 0, fc - fr, np.nan), axis=1)
    return dict(
        d_oa_lo=float(np.percentile(doa, 2.5)), d_oa_hi=float(np.percentile(doa, 97.5)),
        d_f1_lo=float(np.percentile(df1, 2.5)), d_f1_hi=float(np.percentile(df1, 97.5)),
        d_nll_lo=float(np.percentile(dnll, 2.5)), d_nll_hi=float(np.percentile(dnll, 97.5)),
    )


def main():
    t0 = time.monotonic()
    with np.load(find_one("v21-c1-tm56-3s", "roles.npz"), allow_pickle=False) as z:
        ids, blk, y, role = z["id"].astype(str), z["block_id"].astype(int), z["y"].astype(int), z["role"].astype(int)
    fp = hashlib.sha256("\n".join(f"{ids[i]},{blk[i]},{y[i]},{role[i]}" for i in range(len(y))).encode()).hexdigest()
    assert fp == EXPECTED_FP
    va_idx = np.flatnonzero(role == 1)
    ids_va, y_va, b_va = ids[va_idx], y[va_idx], blk[va_idx]
    va_gold_mask = np.char.startswith(ids_va.astype(str), "gold:")

    logits = {}
    for mn, slug, fn in V22_MEMBERS:
        with np.load(find_one(slug, fn), allow_pickle=False) as z:
            assert np.array_equal(z["id"].astype(str), ids_va)
            logits[mn] = z["logits"].astype(np.float64)
    for c in DYN_M1:
        with np.load(find_one("v23-m1-dynlocal-s42", f"{c}_s42_validation.npz"), allow_pickle=False) as z:
            assert np.array_equal(z["id"].astype(str), ids_va)
            logits[f"dyn_{c}"] = z["logits"].astype(np.float64)
    for c in TM_M1:
        with np.load(find_one("v23-m1-tm56-s42", f"{c}_s42_validation.npz"), allow_pickle=False) as z:
            assert np.array_equal(z["id"].astype(str), ids_va)
            logits[f"tm_{c}"] = z["logits"].astype(np.float64)

    ub = np.unique(b_va)
    perm = np.random.default_rng(SEED).permutation(ub)
    folds = [perm[i::9] for i in range(9)]
    by_b = [np.flatnonzero(b_va == b) for b in ub]
    draws = np.random.default_rng(SEED).integers(0, len(ub), size=(N_BOOT, len(ub)))

    base = [x[0] for x in V22_MEMBERS]
    oof_v22 = eval_blockcv(logits, base, y_va, b_va, folds)
    m_v22 = eval_m(oof_v22, y_va)
    rows = []

    def add(name, members):
        z_oof = eval_blockcv(logits, members, y_va, b_va, folds)
        ma = eval_m(z_oof, y_va)
        mg = eval_m(z_oof[va_gold_mask], y_va[va_gold_mask])
        ci = paired_boot(z_oof, oof_v22, y_va, ub, by_b, draws) if name != "V22_ENS_PRIMARY" else dict(
            d_oa_lo=0.0, d_oa_hi=0.0, d_f1_lo=0.0, d_f1_hi=0.0, d_nll_lo=0.0, d_nll_hi=0.0
        )
        rows.append(dict(
            candidate=name, oa=round(ma["oa"], 5), macro_f1=round(ma["f1"], 5), nll=round(ma["nll"], 5),
            d_oa=round(ma["oa"] - m_v22["oa"], 5), d_oa_lo=round(ci["d_oa_lo"], 5), d_oa_hi=round(ci["d_oa_hi"], 5),
            d_f1=round(ma["f1"] - m_v22["f1"], 5), d_f1_lo=round(ci["d_f1_lo"], 5), d_f1_hi=round(ci["d_f1_hi"], 5),
            d_nll=round(ma["nll"] - m_v22["nll"], 5), d_nll_lo=round(ci["d_nll_lo"], 5), d_nll_hi=round(ci["d_nll_hi"], 5),
            gold_oa=round(mg["oa"], 5), gold_f1=round(mg["f1"], 5),
            pair_forest_f1=round(ma["pair_forest_f1"], 5), pair_mining_f1=round(ma["pair_mining_f1"], 5), pair_crop_f1=round(ma["pair_crop_f1"], 5),
            pair_err_forest=ma["pair_err_forest"], pair_err_mining=ma["pair_err_mining"], pair_err_crop=ma["pair_err_crop"],
        ))

    add("V22_ENS_PRIMARY", base)
    for c in DYN_M1:
        add(f"M1A_ADD_{c}", base + [f"dyn_{c}"])
        add(f"M1A_SWAP_{c}", [f"dyn_{c}" if m == "dynlocal56_3s" else m for m in base])
    for c in TM_M1:
        add(f"M1B_ADD_{c}", base + [f"tm_{c}"])
        add(f"M1B_SWAP_{c}", [f"tm_{c}" if m == "tm56_3s" else m for m in base])

    df = pd.DataFrame(rows).sort_values("nll").reset_index(drop=True)
    df.to_csv(OUT / "m1_blockcv_results.csv", index=False)
    for _, r in df.iterrows():
        print(f"{r['candidate']:32s} | OA={r['oa']:.4f} F1={r['macro_f1']:.4f} NLL={r['nll']:.4f} | ΔOA=[{100*r['d_oa_lo']:+.2f},{100*r['d_oa_hi']:+.2f}]pp ΔNLL=[{r['d_nll_lo']:+.4f},{r['d_nll_hi']:+.4f}]", flush=True)
    (OUT / "m1_blockcv_summary.json").write_text(json.dumps(dict(
        status="COMPLETE_VAL_ONLY", n_candidates_tried=len(rows) - 1,
        v22_baseline=df[df["candidate"] == "V22_ENS_PRIMARY"].iloc[0].to_dict(),
        best_by_nll=df.iloc[0].to_dict(),
        best_by_oa=df.sort_values("oa", ascending=False).iloc[0].to_dict(),
        elapsed_sec=round(time.monotonic() - t0, 1),
    ), indent=2))


if __name__ == "__main__":
    main()
