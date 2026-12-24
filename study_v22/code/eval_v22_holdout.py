"""V2.2 One-Time Locked Holdout Evaluation & Conformal UQ (CPU, offline).

Reads the COMMITTED validation-only v22_lock.json (ZERO refitting of weights or temperatures!).
Verifies V21_ENS_PRIMARY reproduces exact Phase 3 Test OA (0.8568) and Blind OA (0.6373).
Evaluates ONCE on Spatial Test (6,486 pts / 41 blks) and Blind (510 AI sites), alongside
locked V2.1 (V21_ENS_PRIMARY) and locked V2 (v2_dynlocal).

Outputs:
  - v22_test_leaderboard.csv
  - v22_test_selective_curve.csv
  - v22_blind_leaderboard.csv
  - v22_uq_summary.csv
  - v22_holdout_summary.json
  - v22_primary_{validation,calibration,test,blind}.npz
"""
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_FP = "9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198"
SEED = 42
EPS = 1e-12
N_BOOT = 5000
N_ECE_BINS = 15
NUM_CLASSES = 10
NAMES = [
    "Water", "Dense forest", "Open forest/Scrub", "Cropland", "Fallow/Barren",
    "Settlement", "Industrial", "Active mining", "Overburden dump", "Fly-ash pond",
]
L2_TO_L1 = np.array([0, 1, 1, 2, 3, 4, 5, 6, 6, 7], dtype=int)
ALPHAS = (0.05, 0.10)
UQ_METHODS = ("LAC", "APS", "Block-LAC", "Block-APS")

POSTHOC_8CLS_DISCLOSURE = (
    "POST-HOC MERGE DISCLOSURE: The 8-class Level-1 merge (Forest = Dense + Open forest/Scrub; "
    "Mine land = Active mining + Overburden dump) was designed after viewing V2.1 Spatial Test errors. "
    "Always read the 10-class score first."
)
SHORTLIST_NON_GUARANTEE_DISCLOSURE = (
    "SHORTLIST COVERAGE DISCLOSURE: Conformal thresholds are calibrated strictly on the 40 untouched "
    "pure-cell calibration blocks (6,453 pts). Calibration-block coverage is NOT guaranteed on mixed sites."
)

MODEL_FILES = {
    "tm56_3s":          ("v21-c1-tm56-3s",       "tm56_3s_"),
    "prithvi56":        ("v21-c2-prithvi56",     "prithvi56_"),
    "dynlocal56_3s":    ("v21-c3-full163-3s",    "dynlocal56_3s_"),
    "tm_large56":       ("v21-c4-tm-large56",    "tm_large56_"),
    "catboost56":       ("v21-b3-gbdt56",        "catboost56_"),
    "v22_a2_winner_3s": ("v22-a2-select-val",    "a2_final_winner_3s_"),
    "v22_a1_winner_3s": ("v22-a1-conv56-seeds",  "a1_final_winner_3s_"),
}


def log(*args):
    print(*args, flush=True)


def find_one(slug_frag, filename):
    hits = [p for p in ROOT.rglob(filename) if slug_frag in str(p.parent)]
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 {filename} under *{slug_frag}*, got {len(hits)}: {hits}")
    return hits[0]


def brier_score(probs, y):
    oh = np.eye(NUM_CLASSES, dtype=np.float64)[y]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def ece_score(probs, y, n_bins=N_ECE_BINS):
    conf = probs.max(axis=1)
    corr = (probs.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf >= edges[i]) & (conf <= edges[i + 1]) if i == 0 else (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            ece += (m.sum() / len(y)) * abs(corr[m].mean() - conf[m].mean())
    return float(ece)


def probs_10_to_8(p10):
    p8 = np.zeros((len(p10), 8), dtype=np.float64)
    for c10, c8 in enumerate(L2_TO_L1):
        p8[:, c8] += p10[:, c10]
    return p8


def eval_metrics(probs, y, weights=None):
    pred = probs.argmax(axis=1)
    p8 = probs_10_to_8(probs)
    pred8 = p8.argmax(axis=1)
    y8 = L2_TO_L1[y]
    rep = classification_report(y, pred, labels=np.arange(NUM_CLASSES), target_names=NAMES, output_dict=True, zero_division=0)
    out = dict(
        n=int(len(y)),
        oa=float(accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
        oa8_posthoc=float(accuracy_score(y8, pred8)),
        f1_8_posthoc=float(f1_score(y8, pred8, average="macro", zero_division=0)),
        nll=float(-np.log(np.clip(probs, EPS, 1.0)[np.arange(len(y)), y]).mean()),
        brier=brier_score(probs, y),
        ece_15=ece_score(probs, y),
        per_class_f1={k: round(float(rep[k]["f1-score"]), 4) for k in NAMES},
        confusion=confusion_matrix(y, pred, labels=np.arange(NUM_CLASSES)).tolist(),
    )
    if weights is not None:
        out["area_oa"] = float(np.average(pred == y, weights=weights))
        out["area_oa8_posthoc"] = float(np.average(pred8 == y8, weights=weights))
    return out


def block_bootstrap_oa_f1(probs, y, draws, inv, n_blocks):
    correct = (probs.argmax(axis=1) == y).astype(np.float64)
    bc = np.bincount(inv, minlength=n_blocks).astype(np.float64)
    bcor = np.bincount(inv, weights=correct, minlength=n_blocks)
    boot_oa = bcor[draws].sum(axis=1) / bc[draws].sum(axis=1)
    pred = probs.argmax(axis=1)
    tp = np.zeros((n_blocks, NUM_CLASSES))
    fp = np.zeros((n_blocks, NUM_CLASSES))
    fn = np.zeros((n_blocks, NUM_CLASSES))
    for c in range(NUM_CLASSES):
        yt, yp = (y == c), (pred == c)
        tp[:, c] = np.bincount(inv, weights=(yt & yp).astype(np.float64), minlength=n_blocks)
        fp[:, c] = np.bincount(inv, weights=(~yt & yp).astype(np.float64), minlength=n_blocks)
        fn[:, c] = np.bincount(inv, weights=(yt & ~yp).astype(np.float64), minlength=n_blocks)
    boot_f1 = np.empty(len(draws))
    for s in range(0, len(draws), 500):
        d = draws[s:s + 500]
        TP, FP, FN = tp[d].sum(axis=1), fp[d].sum(axis=1), fn[d].sum(axis=1)
        den = 2.0 * TP + FP + FN
        f1c = np.divide(2.0 * TP, den, out=np.zeros_like(TP), where=den > 0)
        boot_f1[s:s + len(d)] = f1c.mean(axis=1)
    return boot_oa, boot_f1


def block_bootstrap_blind(probs, y, weights, draws, inv, n_blocks):
    correct = (probs.argmax(axis=1) == y).astype(np.float64)
    bc = np.bincount(inv, minlength=n_blocks).astype(np.float64)
    bcor = np.bincount(inv, weights=correct, minlength=n_blocks)
    bws = np.bincount(inv, weights=weights, minlength=n_blocks)
    bwc = np.bincount(inv, weights=weights * correct, minlength=n_blocks)
    return bcor[draws].sum(1) / bc[draws].sum(1), bwc[draws].sum(1) / bws[draws].sum(1)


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


def main():
    t0 = time.monotonic()
    log("START V2.2 one-time locked holdout evaluation (CPU, offline)")

    # Verify roles SHA-256
    with np.load(find_one("v21-c1-tm56-3s", "roles.npz"), allow_pickle=False) as z:
        ids, role, blk, y = z["id"].astype(str), z["role"].astype(int), z["block_id"].astype(int), z["y"].astype(int)
    fp = hashlib.sha256("\n".join(f"{ids[i]},{blk[i]},{y[i]},{role[i]}" for i in range(len(y))).encode()).hexdigest()
    assert fp == EXPECTED_FP, f"Fingerprint mismatch: {fp}"

    split_meta = {}
    for sname, rv in (("validation", 1), ("calibration", 2), ("test", 3)):
        ix = np.flatnonzero(role == rv)
        split_meta[sname] = {"id": ids[ix], "y": y[ix], "block_id": blk[ix]}
    bcsv = find_one("singrauli-lulc-v2-sites", "blind_validation.csv")
    with bcsv.open(newline="") as f:
        brows = list(csv.DictReader(f))
    assert len(brows) == 510
    split_meta["blind"] = {
        "id": np.array([str(r["site_id"]) for r in brows]),
        "y": np.array([int(float(r["label"])) - 1 for r in brows], dtype=int),
        "conf": np.array([int(float(r["conf"])) for r in brows], dtype=int),
        "block_id": np.array([int(float(r["block_id"])) for r in brows], dtype=int),
    }

    # Load COMMITTED validation-only locks (ZERO refitting!)
    v22_lock = json.loads(find_one("v22-ens-lock-val", "v22_lock.json").read_text())
    v21_lock = json.loads(find_one("v21-phase3-eval-uq", "v21_lock.json").read_text())
    assert v22_lock["split_fingerprint"] == EXPECTED_FP
    assert v21_lock["split_fingerprint"] == EXPECTED_FP
    temps_v22 = v22_lock["per_model_temperatures"]
    temps_v21 = v21_lock["per_model_temperatures"]
    log(f"LOADED v22_lock.json | primary={v22_lock['primary_ensemble']['strategy']} (k={len(v22_lock['primary_ensemble']['members'])}) | A2={v22_lock['a2_winner']} | A1={v22_lock['a1_winner']}")

    # Load base member logits across all 4 splits
    raw_z = {s: {} for s in ("validation", "calibration", "test", "blind")}
    b_weights = None
    for mname, (slug, pref) in MODEL_FILES.items():
        for sname in ("validation", "calibration", "test", "blind"):
            with np.load(find_one(slug, f"{pref}{sname}.npz"), allow_pickle=False) as z:
                assert np.array_equal(z["id"].astype(str), split_meta[sname]["id"])
                assert np.array_equal(z["y"].astype(int), split_meta[sname]["y"])
                raw_z[sname][mname] = z["logits"].astype(np.float64)
                if sname == "blind" and b_weights is None:
                    b_weights = z["weights"].astype(np.float64)

    # Assemble locked model calibrated logits & probs
    cal_z = {s: {} for s in ("validation", "calibration", "test", "blind")}
    cal_p = {s: {} for s in ("validation", "calibration", "test", "blind")}
    for sname in ("validation", "calibration", "test", "blind"):
        # V21_ENS_PRIMARY directly from phase3 output (parity checked below!)
        with np.load(find_one("v21-phase3-eval-uq", f"v21_primary_{sname}.npz"), allow_pickle=False) as z:
            assert np.array_equal(z["id"].astype(str), split_meta[sname]["id"])
            cal_z[sname]["V21_ENS_PRIMARY"] = z["logits"].astype(np.float64)
            cal_p[sname]["V21_ENS_PRIMARY"] = z["probs"].astype(np.float64)

        # V22_ENS_PRIMARY from frozen v22_lock.json
        pe = v22_lock["primary_ensemble"]
        zp = np.mean([raw_z[sname][m] / float(temps_v22[m]) for m in pe["members"]], axis=0) / float(pe["ensemble_temperature"])
        cal_z[sname]["V22_ENS_PRIMARY"] = zp
        cal_p[sname]["V22_ENS_PRIMARY"] = softmax(zp, axis=1)

        # V22_MIXED_ONLY reference from frozen v22_lock.json
        me = v22_lock["mixed_only_reference"]
        zm = np.mean([raw_z[sname][m] / float(temps_v22[m]) for m in me["members"]], axis=0) / float(me["ensemble_temperature"])
        cal_z[sname]["V22_MIXED_ONLY"] = zm
        cal_p[sname]["V22_MIXED_ONLY"] = softmax(zm, axis=1)

        # Individual locked V2.2 3-seed winners
        for mname in ("v22_a2_winner_3s", "v22_a1_winner_3s"):
            zs = raw_z[sname][mname] / float(temps_v22[mname])
            cal_z[sname][mname] = zs
            cal_p[sname][mname] = softmax(zs, axis=1)

    # Load V2 DynamicLocal (using wave2-dynamic-44 for calibration split, verified parity vs locked-dynamic-44)
    v2_tmp = {}
    for sname in ("validation", "calibration", "test"):
        with np.load(find_one("wave2-dynamic-44", f"{sname}.npz"), allow_pickle=False) as z:
            assert np.array_equal(z["id"].astype(str), split_meta[sname]["id"])
            v2_tmp[sname] = z["DynamicLocal_logits"].astype(np.float64)
    with np.load(find_one("locked-dynamic-44", "blind.npz"), allow_pickle=False) as z:
        assert np.array_equal(z["id"].astype(str), split_meta["blind"]["id"])
        v2_tmp["blind"] = z["logits"].astype(np.float64)
    y_val_s = split_meta["validation"]["y"]
    res_t = minimize_scalar(lambda lt: float(-log_softmax(v2_tmp["validation"] / math.exp(lt), axis=1)[np.arange(len(y_val_s)), y_val_s].mean()), bounds=(-3.0, 3.0), method="bounded")
    T_v2 = float(math.exp(res_t.x))
    for sname in ("validation", "calibration", "test", "blind"):
        zv = v2_tmp[sname] / T_v2
        cal_z[sname]["v2_dynlocal"] = zv
        cal_p[sname]["v2_dynlocal"] = softmax(zv, axis=1)

    # Save frozen V22_ENS_PRIMARY arrays on all 4 splits
    for sname in ("validation", "calibration", "test", "blind"):
        m = split_meta[sname]
        extra = dict(conf=m["conf"], weights=b_weights) if sname == "blind" else {}
        np.savez_compressed(
            OUT / f"v22_primary_{sname}.npz",
            id=m["id"], y=m["y"], block_id=m["block_id"],
            logits=cal_z[sname]["V22_ENS_PRIMARY"].astype(np.float32),
            probs=cal_p[sname]["V22_ENS_PRIMARY"].astype(np.float32),
            **extra,
        )

    # Parity assertion against V2.1 Phase 3 headline numbers
    v21_test_oa = accuracy_score(split_meta["test"]["y"], cal_p["test"]["V21_ENS_PRIMARY"].argmax(1))
    v21_blind_oa = accuracy_score(split_meta["blind"]["y"], cal_p["blind"]["V21_ENS_PRIMARY"].argmax(1))
    log(f"PARITY CHECK V21_ENS_PRIMARY | test_oa={v21_test_oa:.4f} (exp 0.8568) | blind_oa={v21_blind_oa:.4f} (exp 0.6373)")
    assert abs(v21_test_oa - 0.8568) < 1e-3 and abs(v21_blind_oa - 0.6373) < 1e-3

    eval_models = ["v2_dynlocal", "V21_ENS_PRIMARY", "V22_ENS_PRIMARY", "V22_MIXED_ONLY", "v22_a2_winner_3s", "v22_a1_winner_3s"]

    # 1. Spatial Test Leaderboard + Paired 5,000-draw whole-block bootstrap CIs
    y_te, b_te = split_meta["test"]["y"], split_meta["test"]["block_id"]
    utb, inv_te = np.unique(b_te, return_inverse=True)
    draws_te = np.random.default_rng(SEED).integers(0, len(utb), size=(N_BOOT, len(utb)))
    boot_te = {m: block_bootstrap_oa_f1(cal_p["test"][m], y_te, draws_te, inv_te, len(utb)) for m in eval_models}
    test_rows = []
    full_reports = {"test": {}, "blind": {}}
    for m in eval_models:
        r = eval_metrics(cal_p["test"][m], y_te)
        boa, bf1 = boot_te[m]
        d_v21_oa = np.percentile(boa - boot_te["V21_ENS_PRIMARY"][0], [2.5, 97.5])
        d_v21_f1 = np.percentile(bf1 - boot_te["V21_ENS_PRIMARY"][1], [2.5, 97.5])
        d_v2_oa = np.percentile(boa - boot_te["v2_dynlocal"][0], [2.5, 97.5])
        row = dict(
            model=m, test_oa=round(r["oa"], 5), test_f1=round(r["macro_f1"], 5),
            test_oa8_posthoc=round(r["oa8_posthoc"], 5), test_f1_8_posthoc=round(r["f1_8_posthoc"], 5),
            test_nll=round(r["nll"], 5), test_brier=round(r["brier"], 5), test_ece=round(r["ece_15"], 5),
            oa_ci_lo=round(float(np.percentile(boa, 2.5)), 5), oa_ci_hi=round(float(np.percentile(boa, 97.5)), 5),
            d_oa_vs_v21_lo=round(float(d_v21_oa[0]), 5), d_oa_vs_v21_hi=round(float(d_v21_oa[1]), 5),
            d_f1_vs_v21_lo=round(float(d_v21_f1[0]), 5), d_f1_vs_v21_hi=round(float(d_v21_f1[1]), 5),
            d_oa_vs_v2_lo=round(float(d_v2_oa[0]), 5), d_oa_vs_v2_hi=round(float(d_v2_oa[1]), 5),
            **{f"f1_{NAMES[c]}": r["per_class_f1"][NAMES[c]] for c in range(NUM_CLASSES)},
        )
        test_rows.append(row)
        full_reports["test"][m] = r
        log(f"  TEST  {m:18s} | OA={r['oa']:.4f} | F1={r['macro_f1']:.4f} | NLL={r['nll']:.4f} | OA8={r['oa8_posthoc']:.4f} | dOA_v21=[{d_v21_oa[0]:+.4f},{d_v21_oa[1]:+.4f}]")
    pd.DataFrame(test_rows).to_csv(OUT / "v22_test_leaderboard.csv", index=False)

    # 2. Selective prediction curve (V22 vs V21)
    sel_rows = []
    for m in ("V21_ENS_PRIMARY", "V22_ENS_PRIMARY"):
        p = cal_p["test"][m]
        cf, cr = p.max(1), (p.argmax(1) == y_te).astype(float)
        for thr in (0.0, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
            mk = cf >= thr
            sel_rows.append(dict(
                model=m, threshold=thr, n_accepted=int(mk.sum()), coverage=round(float(mk.mean()), 4),
                accuracy=round(float(cr[mk].mean()), 4) if mk.any() else None,
                macro_f1=round(float(f1_score(y_te[mk], p[mk].argmax(1), average="macro", zero_division=0)), 4) if mk.any() else None,
            ))
    pd.DataFrame(sel_rows).to_csv(OUT / "v22_test_selective_curve.csv", index=False)

    # 3. Blind Shift Check (510 AI sites)
    y_bl, b_bl, c_bl = split_meta["blind"]["y"], split_meta["blind"]["block_id"], split_meta["blind"]["conf"]
    ubb, inv_bl = np.unique(b_bl, return_inverse=True)
    draws_bl = np.random.default_rng(SEED).integers(0, len(ubb), size=(N_BOOT, len(ubb)))
    boot_bl = {m: block_bootstrap_blind(cal_p["blind"][m], y_bl, b_weights, draws_bl, inv_bl, len(ubb)) for m in eval_models}
    blind_rows = []
    for m in eval_models:
        p = cal_p["blind"][m]
        pred = p.argmax(1)
        r = eval_metrics(p, y_bl, weights=b_weights)
        boa, baoa = boot_bl[m]
        d_v21_oa = np.percentile(boa - boot_bl["V21_ENS_PRIMARY"][0], [2.5, 97.5])
        d_v21_aoa = np.percentile(baoa - boot_bl["V21_ENS_PRIMARY"][1], [2.5, 97.5])
        d_v2_oa = np.percentile(boa - boot_bl["v2_dynlocal"][0], [2.5, 97.5])
        w2f = int(((y_bl == 0) & (pred == 4)).sum())
        row = dict(
            model=m, blind_oa=round(r["oa"], 5), blind_area_oa=round(r["area_oa"], 5),
            blind_f1=round(r["macro_f1"], 5), blind_oa8_posthoc=round(r["oa8_posthoc"], 5),
            blind_area_oa8_posthoc=round(r["area_oa8_posthoc"], 5), blind_nll=round(r["nll"], 5),
            conf1_oa=round(float((pred[c_bl == 1] == y_bl[c_bl == 1]).mean()), 4),
            conf2_oa=round(float((pred[c_bl == 2] == y_bl[c_bl == 2]).mean()), 4),
            conf3_oa=round(float((pred[c_bl == 3] == y_bl[c_bl == 3]).mean()), 4),
            conf23_oa=round(float((pred[c_bl >= 2] == y_bl[c_bl >= 2]).mean()), 4),
            water_to_fallow_of_70=w2f,
            d_oa_vs_v21_lo=round(float(d_v21_oa[0]), 5), d_oa_vs_v21_hi=round(float(d_v21_oa[1]), 5),
            d_aoa_vs_v21_lo=round(float(d_v21_aoa[0]), 5), d_aoa_vs_v21_hi=round(float(d_v21_aoa[1]), 5),
            d_oa_vs_v2_lo=round(float(d_v2_oa[0]), 5), d_oa_vs_v2_hi=round(float(d_v2_oa[1]), 5),
        )
        blind_rows.append(row)
        full_reports["blind"][m] = r
        log(f"  BLIND {m:18s} | OA={r['oa']:.4f} | AOA={r['area_oa']:.4f} | F1={r['macro_f1']:.4f} | W->F={w2f}/70 | C3={row['conf3_oa']:.4f} | dOA_v21=[{d_v21_oa[0]:+.4f},{d_v21_oa[1]:+.4f}]")
    pd.DataFrame(blind_rows).to_csv(OUT / "v22_blind_leaderboard.csv", index=False)

    # 4. Conformal Prediction UQ (strictly calibrated on 40 untouched calibration blocks, 6,453 pts)
    y_cal, b_cal = split_meta["calibration"]["y"], split_meta["calibration"]["block_id"]
    u_cal = np.random.default_rng(SEED + 1001).random(len(y_cal), dtype=np.float64)
    u_te = np.random.default_rng(SEED + 2002).random(len(y_te), dtype=np.float64)
    u_bl = np.random.default_rng(SEED + 3003).random(len(y_bl), dtype=np.float64)
    row_cal = np.arange(len(y_cal))
    uq_rows = []
    for m in ("v2_dynlocal", "V21_ENS_PRIMARY", "V22_ENS_PRIMARY", "V22_MIXED_ONLY"):
        for method in UQ_METHODS:
            sm_cal = score_matrix(cal_p["calibration"][m], method, u_cal)
            s_cal = sm_cal[row_cal, y_cal]
            for alpha in ALPHAS:
                q = point_quantile(s_cal, alpha) if method in ("LAC", "APS") else block_cdf_quantile(s_cal, b_cal, alpha)
                for sname, ys, us in (("test", y_te, u_te), ("blind", y_bl, u_bl)):
                    cset = score_matrix(cal_p[sname][m], method, us) <= q
                    cov = cset[np.arange(len(ys)), ys].astype(np.float64)
                    sz = cset.sum(1).astype(np.float64)
                    sing = sz == 1
                    cls_covs = [float(cov[ys == c].mean()) for c in range(NUM_CLASSES) if (ys == c).any()]
                    rec = dict(
                        model=m, split=sname, method=method, alpha=alpha, nominal=1.0 - alpha,
                        q_frozen=round(float(q), 6),
                        point_coverage=round(float(cov.mean()), 4),
                        mean_set_size=round(float(sz.mean()), 3),
                        singleton_rate=round(float(sing.mean()), 4),
                        singleton_accuracy=round(float(cov[sing].mean()), 4) if sing.any() else None,
                        empty_rate=round(float((sz == 0).mean()), 4),
                        worst_class_coverage=round(float(min(cls_covs)), 4),
                    )
                    if sname == "blind":
                        rec["area_weighted_coverage"] = round(float(np.average(cov, weights=b_weights)), 4)
                    uq_rows.append(rec)
    pd.DataFrame(uq_rows).to_csv(OUT / "v22_uq_summary.csv", index=False)

    summary = dict(
        status="ONE_SHOT_HOLDOUT_EVAL_COMPLETE",
        split_fingerprint=EXPECTED_FP,
        v22_primary_strategy=v22_lock["primary_ensemble"]["strategy"],
        v22_primary_members=v22_lock["primary_ensemble"]["members"],
        a2_winner=v22_lock["a2_winner"],
        a1_winner=v22_lock["a1_winner"],
        v2_dynlocal_val_T=round(T_v2, 6),
        disclosures=[POSTHOC_8CLS_DISCLOSURE, SHORTLIST_NON_GUARANTEE_DISCLOSURE],
        test_leaderboard=test_rows,
        blind_leaderboard=blind_rows,
        uq_95_lac={
            f"{r['model']}_{r['split']}": dict(cov=r["point_coverage"], sz=r["mean_set_size"], single=r["singleton_rate"], worst=r["worst_class_coverage"])
            for r in uq_rows if r["alpha"] == 0.05 and r["method"] == "LAC"
        },
        elapsed_sec=round(time.monotonic() - t0, 1),
    )
    (OUT / "v22_holdout_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"FINISHED eval_v22_holdout in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
