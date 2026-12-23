"""Phase 3: Validation-only multi-family ensemble lock, one-shot test/blind evaluation, & conformal UQ.

Strict anti-leakage execution order:
  Stage 1: Integrity & SHA-256 alignment gate across ALL attached V2 & V2.1 kernels.
  Stage 2: Per-model validation-only temperature scaling + support audit.
  Stage 3: Validation-only ensemble optimization & 9-fold whole-block CV across the 27 val blocks.
           Writes v21_lock.json and FREEZES final model weights/biases BEFORE opening test or blind.
  Stage 4: One-shot locked evaluation on Spatial Test (6,486 pts / 41 blks) + 5,000 paired block bootstraps
           vs locked V2 DynamicLocal, plus selective-prediction accuracy-vs-coverage curve.
  Stage 5: Separate Blind check (510 AI-interpreted sites; unweighted, area-weighted, confidence-stratified).
  Stage 6: Conformal prediction UQ (LAC, APS, RAPS, Mondrian, Block-*) calibrated strictly on the
           40 untouched calibration blocks (6,453 pts) at alpha = 0.05, 0.10.

Pure CPU, offline (enable_internet: false). Never tunes anything on test or blind.
"""
import csv
import hashlib
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/phase3")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_FP = "9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198"
EXPECTED_ROLE_COUNTS = [25855, 4399, 6453, 6486]
EXPECTED_BLOCK_COUNTS = [163, 27, 40, 41]
EXPECTED_BLIND_COUNT = 510
NUM_CLASSES = 10
NAMES = [
    "Water", "Dense forest", "Open forest/Scrub", "Cropland", "Fallow/Barren",
    "Settlement", "Industrial", "Active mining", "Overburden dump", "Fly-ash pond",
]

SEED = 42
EPS = 1e-12
PROB_ATOL = 1e-4
N_BOOT = 5000
N_ECE_BINS = 15
ALPHAS = (0.05, 0.10)
RAPS_K_REG = 1
RAPS_LAMBDA = 0.05
MIN_MONDRIAN_BLOCKS = 8
UQ_METHODS = (
    "Raw-LAC", "LAC", "APS", "RAPS",
    "Mondrian-LAC", "Mondrian-APS",
    "Block-LAC", "Block-APS", "Block-RAPS",
)

# Locked V2 baseline kernels (comparison only; NOT included in V2.1 ensemble candidates)
V2_BASELINES = [
    ("v2_dynlocal", "locked-dynamic-44"),
    ("v2_hybrid", "locked-hybrid-43"),
    ("v2_terramind", "locked-terra-adapt"),
]
V2_WAVE2_CAL_SLUG = "wave2-dynamic-44"
LOCK_DIFF_ATOL = 1e-4
N_CAL_CV_FOLDS = 5

# V2.1 candidate models: (short_name, slug_fragment, file_prefix, family_tag, optional)
V21_CANDIDATES = [
    ("tm56_3s",         "v21-c1-tm56-3s",       "tm56_3s_",       "FM_TerraMindBase", False),
    ("tm_large56",      "v21-c4-tm-large56",    "tm_large56_",    "FM_TerraMindLarge", True),
    ("prithvi56",       "v21-c2-prithvi56",     "prithvi56_",     "FM_PrithviEO2",    False),
    ("conv56_3s",       "v21-c3-full163-3s",    "conv56_3s_",     "CNN_92ch",         False),
    ("dynlocal56_3s",   "v21-c3-full163-3s",    "dynlocal56_3s_", "DynLocal_92ch",    False),
    ("centerconv39_3s", "v21-c5-ms39-3s",       "centerconv39_3s_", "CNN_60ch_GEE",   True),
    ("stvit39_3s",      "v21-c5-ms39-3s",       "stvit39_3s_",    "STViT_60ch_GEE",   True),
    ("conv56_abl",      "v21-b1-conv56",        "ablation_best_", "CNN_92ch_1s",      False),
    ("stvit56_cv3",     "v21-b2-dynvit56",      "cv3_stvit56_",   "STViT_92ch",       False),
    ("tm56_b4",         "v21-b4-terramind56",   "terramind56_",   "FM_TerraMindB4",   False),
    ("centerconv39_1s", "v21-ms-models-39",     "centerconv39_",  "CNN_60ch_1s",      False),
    ("stvit39_1s",      "v21-ms-models-39",     "stvit39_",       "STViT_60ch_1s",    False),
    ("xgb56",           "v21-b3-gbdt56",        "xgb56_",         "GBDT_XGB",         False),
    ("lgbm56",          "v21-b3-gbdt56",        "lgbm56_",        "GBDT_LGBM",        False),
    ("catboost56",      "v21-b3-gbdt56",        "catboost56_",    "GBDT_CatBoost",    False),
]

DATASET_SLUG = "singrauli-lulc-v2-sites"


def log(*args):
    print(*args, flush=True)


def save_json(name, obj):
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2))
    log("SAVED", p)


def save_csv(name, rows):
    p = OUT / name
    pd.DataFrame(rows).to_csv(p, index=False)
    log("SAVED", p, f"({len(rows)} rows)")


def find_one(slug_fragment, filename, optional=False):
    hits = [p for p in ROOT.rglob(filename) if slug_fragment in str(p.parent)]
    if len(hits) == 0 and optional:
        return None
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 {filename} under *{slug_fragment}*, got {len(hits)}: {hits}")
    return hits[0]


def load_npz_checked(path, keys, label):
    try:
        with np.load(path, allow_pickle=False) as z:
            missing = [k for k in keys if k not in z.files]
            if missing:
                raise KeyError(f"missing {missing}; got {sorted(z.files)}")
            return {k: np.array(z[k], copy=True) for k in keys}
    except (OSError, zipfile.BadZipFile, ValueError, KeyError, EOFError) as exc:
        raise RuntimeError(f"INTEGRITY ERROR {label} ({path}): {exc}") from exc


def compute_fp(ids, blocks, y, role):
    return hashlib.sha256(
        "\n".join(f"{ids[i]},{int(blocks[i])},{int(y[i])},{int(role[i])}" for i in range(len(y))).encode()
    ).hexdigest()


def check_probs(probs, label, n):
    assert probs.shape == (n, NUM_CLASSES), f"{label}: bad shape {probs.shape}"
    assert np.isfinite(probs).all(), f"{label}: non-finite probs"
    assert probs.min() >= -PROB_ATOL and probs.max() <= 1.0 + PROB_ATOL, f"{label}: probs out of range"
    err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
    assert err <= PROB_ATOL, f"{label}: row sums deviate by {err}"
    return err


def check_logits(logits, probs, label, n):
    assert logits.shape == (n, NUM_CLASSES), f"{label}: bad logit shape {logits.shape}"
    assert np.isfinite(logits).all(), f"{label}: non-finite logits"
    err = float(np.max(np.abs(softmax(logits.astype(np.float64), axis=1) - probs.astype(np.float64))))
    assert err <= PROB_ATOL, f"{label}: softmax(logits) vs probs err {err}"
    return err


def nll_from_logits(logits, y, T=1.0, bias=None):
    z = logits / T
    if bias is not None:
        z = z + bias[None, :]
    lsm = log_softmax(z, axis=1)
    return float(-lsm[np.arange(len(y)), y].mean())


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


def eval_metrics(probs, y, weights=None):
    pred = probs.argmax(axis=1)
    oa = float(accuracy_score(y, pred))
    mf1 = float(f1_score(y, pred, average="macro", zero_division=0))
    rep = classification_report(y, pred, labels=np.arange(NUM_CLASSES), target_names=NAMES, output_dict=True, zero_division=0)
    out = dict(
        n=int(len(y)),
        oa=oa,
        macro_f1=mf1,
        nll=float(-np.log(np.clip(probs, EPS, 1.0)[np.arange(len(y)), y]).mean()),
        brier=brier_score(probs, y),
        ece_15=ece_score(probs, y),
        per_class_f1={k: float(rep[k]["f1-score"]) for k in NAMES},
        per_class_p={k: float(rep[k]["precision"]) for k in NAMES},
        per_class_r={k: float(rep[k]["recall"]) for k in NAMES},
        confusion=confusion_matrix(y, pred, labels=np.arange(NUM_CLASSES)).tolist(),
    )
    if weights is not None:
        out["area_oa"] = float(np.average(pred == y, weights=weights))
    return out


# -----------------------------------------------------------------------------
# Stage 1: Integrity & Alignment Gate (returns split metadata + file map ONLY)
# -----------------------------------------------------------------------------
def stage1_integrity():
    log("=== STAGE 1: Integrity & SHA-256 alignment gate ===")
    files_attached = sorted(str(p) for p in ROOT.rglob("*.npz"))
    log(f"Found {len(files_attached)} .npz files under {ROOT}")

    # Collect unique kernels to verify roles.npz
    slug_list = sorted(
        {slug for _, slug in V2_BASELINES}
        | {V2_WAVE2_CAL_SLUG}
        | {slug for _, slug, _, _, opt in V21_CANDIDATES if not opt}
    )
    for _, slug, _, _, opt in V21_CANDIDATES:
        if opt and find_one(slug, "roles.npz", optional=True) is not None and slug not in slug_list:
            slug_list.append(slug)

    ref_ids = ref_blocks = ref_y = ref_role = None
    role_audit = {}
    for slug in slug_list:
        rp = find_one(slug, "roles.npz")
        rd = load_npz_checked(rp, ["id", "role", "block_id", "y"], f"{slug}/roles.npz")
        ids, role, blocks, y = rd["id"].astype(str), rd["role"].astype(int), rd["block_id"].astype(int), rd["y"].astype(int)
        fp = compute_fp(ids, blocks, y, role)
        assert fp == EXPECTED_FP, f"{slug}: fingerprint {fp} != {EXPECTED_FP}"
        counts = [int((role == r).sum()) for r in range(4)]
        bcounts = [int(len(np.unique(blocks[role == r]))) for r in range(4)]
        assert counts == EXPECTED_ROLE_COUNTS, f"{slug}: counts {counts}"
        assert bcounts == EXPECTED_BLOCK_COUNTS, f"{slug}: bcounts {bcounts}"
        for i in range(4):
            for j in range(i):
                assert not (set(blocks[role == i].tolist()) & set(blocks[role == j].tolist()))
        if ref_ids is None:
            ref_ids, ref_blocks, ref_y, ref_role = ids, blocks, y, role
        else:
            assert np.array_equal(ids, ref_ids) and np.array_equal(blocks, ref_blocks) and np.array_equal(y, ref_y) and np.array_equal(role, ref_role)
        role_audit[slug] = {"fingerprint": fp, "counts": counts, "bcounts": bcounts}
        log(f"  OK roles.npz [{slug}] fp={fp[:12]}...")

    split_meta = {}
    for sname, rval in (("validation", 1), ("calibration", 2), ("test", 3)):
        ix = np.flatnonzero(ref_role == rval)
        split_meta[sname] = {"id": ref_ids[ix], "y": ref_y[ix], "block_id": ref_blocks[ix], "n": len(ix)}

    # Blind CSV metadata
    bcsv = find_one(DATASET_SLUG, "blind_validation.csv")
    with bcsv.open(newline="") as f:
        brows = list(csv.DictReader(f))
    assert len(brows) == EXPECTED_BLIND_COUNT
    split_meta["blind"] = {
        "id": np.array([str(r["site_id"]) for r in brows]),
        "y": np.array([int(float(r["label"])) - 1 for r in brows], dtype=int),
        "conf": np.array([int(float(r["conf"])) for r in brows], dtype=int),
        "block_id": np.array([int(float(r["block_id"])) for r in brows], dtype=int),
        "n": EXPECTED_BLIND_COUNT,
    }

    # Resolve available model file paths (NO test/blind scoring here!)
    active_v21 = []
    for name, slug, pref, fam, opt in V21_CANDIDATES:
        vp = find_one(slug, f"{pref}validation.npz", optional=opt)
        cp = find_one(slug, f"{pref}calibration.npz", optional=opt)
        tp = find_one(slug, f"{pref}test.npz", optional=opt)
        bp = find_one(slug, f"{pref}blind.npz", optional=opt)
        if vp is None:
            log(f"  SKIP optional {name} ({slug} not attached)")
            continue
        assert cp is not None and tp is not None and bp is not None, f"Incomplete files for {name}"
        active_v21.append((name, slug, pref, fam, {"validation": vp, "calibration": cp, "test": tp, "blind": bp}))

    active_v2 = []
    for name, slug in V2_BASELINES:
        vp = find_one(slug, "validation.npz")
        tp = find_one(slug, "test.npz")
        bp = find_one(slug, "blind.npz")
        active_v2.append((name, slug, {"validation": vp, "test": tp, "blind": bp}))

    # Verify wave2-dynamic-44 paths for V2 conformal calibration baseline
    w2_paths = {
        s: find_one(V2_WAVE2_CAL_SLUG, f"{s}.npz")
        for s in ("validation", "calibration", "test")
    }

    log(f"Active V2.1 candidates: {len(active_v21)} | V2 baselines: {len(active_v2)} | V2 wave2 cal: OK")
    save_json("stage1_roles_audit.json", {"fingerprint": EXPECTED_FP, "roles": role_audit, "v21_models": [x[0] for x in active_v21]})
    return split_meta, active_v21, active_v2, w2_paths


def load_verified_split(path, sname, split_meta, label, prob_key="probs", logit_key="logits"):
    req = ["id", "y", prob_key, logit_key] + (["conf", "weights"] if sname == "blind" else ["block_id"])
    arr = load_npz_checked(path, req, f"{label}/{sname}")
    n = split_meta[sname]["n"]
    assert np.array_equal(arr["id"].astype(str), split_meta[sname]["id"]), f"{label}/{sname}: id mismatch"
    assert np.array_equal(arr["y"].astype(int), split_meta[sname]["y"]), f"{label}/{sname}: y mismatch"
    if sname != "blind":
        assert np.array_equal(arr["block_id"].astype(int), split_meta[sname]["block_id"]), f"{label}/{sname}: block mismatch"
    else:
        assert np.array_equal(arr["conf"].astype(int), split_meta["blind"]["conf"]), f"{label}/blind: conf mismatch"
        assert np.isfinite(arr["weights"]).all() and (arr["weights"] > 0).all()
    p = arr[prob_key].astype(np.float64)
    z = arr[logit_key].astype(np.float64)
    check_probs(p, f"{label}/{sname}", n)
    check_logits(z, p, f"{label}/{sname}", n)
    out = {"probs": p, "logits": z}
    if sname == "blind":
        out["weights"] = arr["weights"].astype(np.float64)
    return out


# -----------------------------------------------------------------------------
# Stage 2 & 3: VALIDATION-ONLY Calibration, Ensemble Optimization & Lock
# -----------------------------------------------------------------------------
def fit_simplex_nll(Z_list, y, l2_reg=0.0):
    """Fit non-negative simplex weights minimizing NLL on logit average with mild L2 toward uniform."""
    M = len(Z_list)
    u = np.full(M, 1.0 / M, dtype=np.float64)
    Z_stack = np.stack(Z_list, axis=0)  # (M, N, K)

    def obj(w):
        z = np.tensordot(w, Z_stack, axes=(0, 0))
        lsm = log_softmax(z, axis=1)
        nll = -lsm[np.arange(len(y)), y].mean()
        return float(nll + l2_reg * np.sum((w - u) ** 2))

    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    bounds = [(0.0, 1.0)] * M
    res = minimize(obj, u, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-10, "maxiter": 500})
    w = np.clip(res.x, 0.0, 1.0)
    w /= w.sum()
    return w


def fit_class_bias(z, y, l2_reg=0.05):
    """Fit zero-sum per-class logit bias minimizing NLL (regularized strongly)."""
    def obj(b):
        b0 = b - b.mean()
        lsm = log_softmax(z + b0[None, :], axis=1)
        return float(-lsm[np.arange(len(y)), y].mean() + l2_reg * np.sum(b0 ** 2))
    res = minimize(obj, np.zeros(NUM_CLASSES), method="BFGS")
    b = res.x - res.x.mean()
    return b


def stage2_3_validation_lock(split_meta, active_v21):
    log("=== STAGE 2: Validation-only temperature scaling (test/blind NOT loaded yet!) ===")
    y_val = split_meta["validation"]["y"]
    b_val = split_meta["validation"]["block_id"]
    uniq_vb = np.unique(b_val)
    assert len(uniq_vb) == 27

    val_raw = {}
    val_cal_logits = {}
    temps = {}
    val_rows = []
    fams = {}
    for name, slug, pref, fam, paths in active_v21:
        fams[name] = fam
        d = load_verified_split(paths["validation"], "validation", split_meta, name)
        val_raw[name] = d
        res = minimize_scalar(lambda lt: nll_from_logits(d["logits"], y_val, math.exp(lt)), bounds=(-3.0, 3.0), method="bounded")
        T = float(math.exp(res.x))
        temps[name] = T
        zc = d["logits"] / T
        val_cal_logits[name] = zc
        m_raw = eval_metrics(d["probs"], y_val)
        m_cal = eval_metrics(softmax(zc, axis=1), y_val)
        val_rows.append({
            "model": name, "family": fam, "T": round(T, 4),
            "val_oa": round(m_raw["oa"], 5), "val_f1": round(m_raw["macro_f1"], 5),
            "val_nll_raw": round(m_raw["nll"], 5), "val_nll_cal": round(m_cal["nll"], 5),
            "val_brier_cal": round(m_cal["brier"], 5), "val_ece_cal": round(m_cal["ece_15"], 5),
            **{f"f1_{NAMES[c]}": round(m_raw["per_class_f1"][NAMES[c]], 4) for c in range(NUM_CLASSES)},
        })
        log(f"  VAL {name:16s} ({fam:18s}) | T={T:.3f} | OA={m_raw['oa']:.4f} | F1={m_raw['macro_f1']:.4f} | NLL {m_raw['nll']:.4f}->{m_cal['nll']:.4f}")
    save_csv("stage2_val_single_models.csv", val_rows)

    log("=== STAGE 3: Validation-only 9-fold whole-block CV ensemble selection (27 val blocks) ===")
    names = [x[0] for x in active_v21]
    Z_all = [val_cal_logits[n] for n in names]
    P_all = [softmax(val_cal_logits[n], axis=1) for n in names]

    # Deterministic 9-fold split of the 27 validation blocks (3 whole blocks per fold)
    rng = np.random.default_rng(SEED)
    perm_vb = rng.permutation(uniq_vb)
    vfolds = [perm_vb[i::9] for i in range(9)]

    # Identify top-K models strictly by val NLL (pick best 1 per distinct family to avoid redundancy)
    best_per_fam = {}
    for r in val_rows:
        fm = r["family"]
        if fm not in best_per_fam or r["val_nll_cal"] < best_per_fam[fm]["val_nll_cal"]:
            best_per_fam[fm] = r
    diverse_pool = sorted(best_per_fam.values(), key=lambda r: r["val_nll_cal"])
    top5_names = [r["model"] for r in diverse_pool[:5]]
    top7_names = [r["model"] for r in diverse_pool[:7]]

    def eval_strategy(label, mode, cand_names, l2_reg=0.0, use_bias=False):
        idxs = [names.index(n) for n in cand_names]
        Z_sub = [Z_all[i] for i in idxs]
        P_sub = [P_all[i] for i in idxs]
        oof_p = np.zeros((len(y_val), NUM_CLASSES), dtype=np.float64)
        for hb in vfolds:
            in_va = np.isin(b_val, hb)
            in_tr = ~in_va
            if mode == "equal_logit":
                w = np.full(len(idxs), 1.0 / len(idxs))
                z_tr = np.mean([z[in_tr] for z in Z_sub], axis=0)
                z_va = np.mean([z[in_va] for z in Z_sub], axis=0)
            elif mode == "equal_prob":
                p_va = np.mean([p[in_va] for p in P_sub], axis=0)
                oof_p[in_va] = p_va
                continue
            elif mode == "nll_logit":
                w = fit_simplex_nll([z[in_tr] for z in Z_sub], y_val[in_tr], l2_reg=l2_reg)
                z_tr = sum(wi * z[in_tr] for wi, z in zip(w, Z_sub))
                z_va = sum(wi * z[in_va] for wi, z in zip(w, Z_sub))
            else:
                raise ValueError(mode)
            if use_bias:
                b = fit_class_bias(z_tr, y_val[in_tr], l2_reg=0.05)
                z_va = z_va + b[None, :]
            oof_p[in_va] = softmax(z_va, axis=1)
        m = eval_metrics(oof_p, y_val)
        return dict(
            strategy=label, mode=mode, candidates=cand_names, l2_reg=l2_reg, use_bias=use_bias,
            oof_oa=m["oa"], oof_f1=m["macro_f1"], oof_nll=m["nll"], oof_brier=m["brier"], oof_ece=m["ece_15"],
            oof_per_class_f1=m["per_class_f1"],
        )

    strategies = [
        eval_strategy("TOP5_EQ_LOGIT", "equal_logit", top5_names),
        eval_strategy("TOP5_EQ_PROB",  "equal_prob",  top5_names),
        eval_strategy("TOP7_EQ_LOGIT", "equal_logit", top7_names),
        eval_strategy("ALL_EQ_LOGIT",  "equal_logit", names),
        eval_strategy("ALL_EQ_PROB",   "equal_prob",  names),
        eval_strategy("ALL_NLL_L2_0.00", "nll_logit", names, l2_reg=0.0),
        eval_strategy("ALL_NLL_L2_0.05", "nll_logit", names, l2_reg=0.05),
        eval_strategy("ALL_NLL_L2_0.15", "nll_logit", names, l2_reg=0.15),
        eval_strategy("ALL_NLL_L2_0.50", "nll_logit", names, l2_reg=0.50),
        eval_strategy("DIV_NLL_L2_0.05", "nll_logit", [r["model"] for r in diverse_pool], l2_reg=0.05),
        eval_strategy("ALL_NLL_L2_0.05_BIAS", "nll_logit", names, l2_reg=0.05, use_bias=True),
        eval_strategy("ALL_NLL_L2_0.15_BIAS", "nll_logit", names, l2_reg=0.15, use_bias=True),
    ]
    strat_rows = [
        {k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items() if k not in ("candidates", "oof_per_class_f1")}
        | {"n_models": len(s["candidates"])}
        for s in strategies
    ]
    save_csv("stage3_val_blockcv_strategies.csv", strat_rows)
    for s in sorted(strategies, key=lambda x: x["oof_nll"]):
        log(f"  VAL_CV {s['strategy']:22s} | n={len(s['candidates']):2d} | OOF_OA={s['oof_oa']:.4f} | OOF_F1={s['oof_f1']:.4f} | OOF_NLL={s['oof_nll']:.4f}")

    # Lock PRIMARY strategy strictly by lowest 9-fold whole-block val CV NLL (well-calibrated & non-overfit)
    # Also freeze an explicit F1-optimal strategy (highest OOF Macro F1) ONLY for transparent side-by-side comparison.
    best_nll = min(strategies, key=lambda x: x["oof_nll"])
    best_f1 = max(strategies, key=lambda x: x["oof_f1"])

    def fit_full_lock(spec):
        cnames = spec["candidates"]
        Z_sub = [val_cal_logits[n] for n in cnames]
        if spec["mode"] in ("equal_logit", "equal_prob"):
            w = np.full(len(cnames), 1.0 / len(cnames))
        else:
            w = fit_simplex_nll(Z_sub, y_val, l2_reg=spec["l2_reg"])
        b = np.zeros(NUM_CLASSES, dtype=np.float64)
        if spec["use_bias"] and spec["mode"] != "equal_prob":
            z_ens = sum(wi * z for wi, z in zip(w, Z_sub))
            b = fit_class_bias(z_ens, y_val, l2_reg=0.05)
        # Re-fit final scalar temperature on validation for the ensemble itself
        T_ens = 1.0
        if spec["mode"] != "equal_prob":
            z_ens = sum(wi * z for wi, z in zip(w, Z_sub)) + b[None, :]
            res = minimize_scalar(lambda lt: nll_from_logits(z_ens, y_val, math.exp(lt)), bounds=(-2.0, 2.0), method="bounded")
            T_ens = float(math.exp(res.x))
        return {
            "strategy": spec["strategy"],
            "mode": spec["mode"],
            "candidates": cnames,
            "weights": {n: round(float(wi), 6) for n, wi in zip(cnames, w)},
            "class_bias": [round(float(x), 6) for x in b],
            "ensemble_temperature": round(T_ens, 6),
            "val_blockcv_oa": round(spec["oof_oa"], 5),
            "val_blockcv_f1": round(spec["oof_f1"], 5),
            "val_blockcv_nll": round(spec["oof_nll"], 5),
            "oof_per_class_f1": {k: round(float(v), 4) for k, v in spec["oof_per_class_f1"].items()},
        }

    lock_primary = fit_full_lock(best_nll)
    lock_f1_ref = fit_full_lock(best_f1)
    lock_eq_all = fit_full_lock(next(s for s in strategies if s["strategy"] == "ALL_EQ_LOGIT"))

    lock_doc = {
        "status": "LOCKED_BEFORE_TEST_AND_BLIND_EVALUATION",
        "split_fingerprint": EXPECTED_FP,
        "selection_rule": "Lowest 9-fold whole-block CV NLL across the 27 validation blocks (no test/blind access).",
        "per_model_temperatures": {k: round(v, 6) for k, v in temps.items()},
        "primary_ensemble": lock_primary,
        "f1_cv_reference_ensemble": lock_f1_ref,
        "equal_all_reference_ensemble": lock_eq_all,
    }
    save_json("v21_lock.json", lock_doc)
    log(f"LOCKED PRIMARY ENSEMBLE: {lock_primary['strategy']} | OOF_OA={lock_primary['val_blockcv_oa']:.4f} | OOF_F1={lock_primary['val_blockcv_f1']:.4f} | OOF_NLL={lock_primary['val_blockcv_nll']:.4f}")
    log("LOCKED PRIMARY OOF_PER_CLASS_F1:", json.dumps(lock_primary["oof_per_class_f1"]))
    for k, wi in sorted(lock_primary["weights"].items(), key=lambda x: -x[1]):
        if wi >= 0.005:
            log(f"    w[{k:16s}] = {wi:.4f}")
    return lock_doc, temps


def apply_ensemble(lock_spec, split_cal_logits, split_cal_probs):
    cnames = lock_spec["candidates"]
    w = np.array([lock_spec["weights"][n] for n in cnames], dtype=np.float64)
    if lock_spec["mode"] == "equal_prob":
        p = sum(wi * split_cal_probs[n] for wi, n in zip(w, cnames))
        p /= p.sum(axis=1, keepdims=True)
        z = np.log(np.clip(p, EPS, 1.0))
        return z, p, z
    b = np.array(lock_spec["class_bias"], dtype=np.float64)
    T = float(lock_spec["ensemble_temperature"])
    z_pre_T = sum(wi * split_cal_logits[n] for wi, n in zip(w, cnames)) + b[None, :]
    z = z_pre_T / T
    return z, softmax(z, axis=1), z_pre_T


# -----------------------------------------------------------------------------
# Stage 4 & 5: One-Shot Locked Evaluation on Spatial Test & Blind
# -----------------------------------------------------------------------------
def block_bootstrap_oa_f1(probs, y, blocks, draws, inv, n_blocks):
    correct = (probs.argmax(axis=1) == y).astype(np.float64)
    b_cnt = np.bincount(inv, minlength=n_blocks).astype(np.float64)
    b_cor = np.bincount(inv, weights=correct, minlength=n_blocks)
    boot_oa = b_cor[draws].sum(axis=1) / b_cnt[draws].sum(axis=1)

    pred = probs.argmax(axis=1)
    # Vectorized per-block TP/FP/FN for Macro F1
    tp = np.zeros((n_blocks, NUM_CLASSES), dtype=np.float64)
    fp = np.zeros((n_blocks, NUM_CLASSES), dtype=np.float64)
    fn = np.zeros((n_blocks, NUM_CLASSES), dtype=np.float64)
    for c in range(NUM_CLASSES):
        yt = (y == c)
        yp = (pred == c)
        tp[:, c] = np.bincount(inv, weights=(yt & yp).astype(np.float64), minlength=n_blocks)
        fp[:, c] = np.bincount(inv, weights=(~yt & yp).astype(np.float64), minlength=n_blocks)
        fn[:, c] = np.bincount(inv, weights=(yt & ~yp).astype(np.float64), minlength=n_blocks)
    # Fast loop over bootstrap draws (chunked to stay light on RAM)
    boot_f1 = np.empty(len(draws), dtype=np.float64)
    for s in range(0, len(draws), 500):
        d = draws[s:s + 500]
        TP = tp[d].sum(axis=1)
        FP = fp[d].sum(axis=1)
        FN = fn[d].sum(axis=1)
        den = 2.0 * TP + FP + FN
        f1c = np.divide(2.0 * TP, den, out=np.zeros_like(TP), where=den > 0)
        boot_f1[s:s + len(d)] = f1c.mean(axis=1)
    return boot_oa, boot_f1


def block_bootstrap_blind_oa(probs, y, weights, draws, inv, n_blocks):
    correct = (probs.argmax(axis=1) == y).astype(np.float64)
    b_cnt = np.bincount(inv, minlength=n_blocks).astype(np.float64)
    b_cor = np.bincount(inv, weights=correct, minlength=n_blocks)
    b_wsum = np.bincount(inv, weights=weights, minlength=n_blocks)
    b_wcor = np.bincount(inv, weights=weights * correct, minlength=n_blocks)
    boot_oa = b_cor[draws].sum(axis=1) / b_cnt[draws].sum(axis=1)
    boot_aoa = b_wcor[draws].sum(axis=1) / b_wsum[draws].sum(axis=1)
    return boot_oa, boot_aoa


def stage4_5_eval_locked(split_meta, active_v21, active_v2, w2_paths, lock_doc, temps):
    log("=== STAGE 4 & 5: ONE-SHOT locked evaluation on Spatial Test (6,486 pts / 41 blks) & Blind (510 sites) ===")
    all_splits = {}
    for sname in ("validation", "calibration", "test", "blind"):
        zl, pl, pr = {}, {}, {}
        for name, slug, pref, fam, paths in active_v21:
            d = load_verified_split(paths[sname], sname, split_meta, name)
            pr[name] = d["probs"]
            zl[name] = d["logits"] / temps[name]
            pl[name] = softmax(zl[name], axis=1)
        all_splits[sname] = {"cal_logits": zl, "cal_probs": pl, "raw_probs": pr}

    # Build frozen ensembles on every split (raw_probs = pre-T ensemble softmax for true Raw-LAC ablation)
    ens_specs = [
        ("V21_ENS_PRIMARY", lock_doc["primary_ensemble"]),
        ("V21_ENS_F1CV",    lock_doc["f1_cv_reference_ensemble"]),
        ("V21_ENS_EQ_ALL",  lock_doc["equal_all_reference_ensemble"]),
    ]
    for ename, espec in ens_specs:
        for sname in ("validation", "calibration", "test", "blind"):
            z, p, z_pre_T = apply_ensemble(espec, all_splits[sname]["cal_logits"], all_splits[sname]["cal_probs"])
            all_splits[sname]["cal_logits"][ename] = z
            all_splits[sname]["cal_probs"][ename] = p
            all_splits[sname]["raw_probs"][ename] = softmax(z_pre_T, axis=1)

    # Load V2 locked baselines (test & blind & validation)
    v2_data = {"validation": {}, "test": {}, "blind": {}}
    b_weights = None
    for name, slug, paths in active_v2:
        for sname in ("validation", "test", "blind"):
            d = load_verified_split(paths[sname], sname, split_meta, name)
            v2_data[sname][name] = d
            if sname == "blind" and b_weights is None:
                b_weights = d["weights"]

    # Cross-check wave2-dynamic-44 against locked-dynamic-44 on validation & test, then load calibration
    w2_dyn = {}
    for sname in ("validation", "calibration", "test"):
        w2_dyn[sname] = load_verified_split(
            w2_paths[sname], sname, split_meta, "v2_wave2_dynlocal",
            prob_key="DynamicLocal_probs", logit_key="DynamicLocal_logits",
        )
        if sname in ("validation", "test"):
            pdiff = float(np.max(np.abs(w2_dyn[sname]["probs"] - v2_data[sname]["v2_dynlocal"]["probs"])))
            ldiff = float(np.max(np.abs(w2_dyn[sname]["logits"] - v2_data[sname]["v2_dynlocal"]["logits"])))
            assert pdiff <= LOCK_DIFF_ATOL and ldiff <= LOCK_DIFF_ATOL, (
                f"v2_dynlocal wave2 vs locked mismatch on {sname}: pdiff={pdiff}, ldiff={ldiff}"
            )
            log(f"  OK wave2 vs locked dynamic-44 parity on {sname}: pdiff={pdiff:.2e}, ldiff={ldiff:.2e}")

    # Fit validation-only temperature for V2 DynamicLocal and register in all_splits for Stage 6 UQ
    y_val_s = split_meta["validation"]["y"]
    res_v2 = minimize_scalar(
        lambda lt: nll_from_logits(w2_dyn["validation"]["logits"], y_val_s, math.exp(lt)),
        bounds=(-3.0, 3.0), method="bounded",
    )
    T_v2 = float(math.exp(res_v2.x))
    log(f"  V2 v2_dynlocal validation temperature T={T_v2:.4f}")
    for sname in ("validation", "calibration", "test", "blind"):
        src = w2_dyn[sname] if sname != "blind" else v2_data["blind"]["v2_dynlocal"]
        all_splits[sname]["raw_probs"]["v2_dynlocal"] = src["probs"]
        zc = src["logits"] / T_v2
        all_splits[sname]["cal_logits"]["v2_dynlocal"] = zc
        all_splits[sname]["cal_probs"]["v2_dynlocal"] = softmax(zc, axis=1)

    # Export frozen ensemble arrays for downstream use
    for sname in ("validation", "calibration", "test", "blind"):
        meta = split_meta[sname]
        extra = dict(conf=meta["conf"], weights=b_weights) if sname == "blind" else {}
        np.savez_compressed(
            OUT / f"v21_primary_{sname}.npz",
            id=meta["id"], y=meta["y"], block_id=meta["block_id"],
            logits=all_splits[sname]["cal_logits"]["V21_ENS_PRIMARY"].astype(np.float32),
            probs=all_splits[sname]["cal_probs"]["V21_ENS_PRIMARY"].astype(np.float32),
            **extra,
        )

    # Evaluate Test
    y_te, b_te = split_meta["test"]["y"], split_meta["test"]["block_id"]
    utb, inv_te = np.unique(b_te, return_inverse=True)
    draws_te = np.random.default_rng(SEED).integers(0, len(utb), size=(N_BOOT, len(utb)))

    boot_te = {}
    test_rows = []
    # V2 baselines first
    for name, _, _ in active_v2:
        p = v2_data["test"][name]["probs"]
        m = eval_metrics(p, y_te)
        boa, bf1 = block_bootstrap_oa_f1(p, y_te, b_te, draws_te, inv_te, len(utb))
        boot_te[name] = (boa, bf1)
        test_rows.append(dict(
            model=name, group="V2_LOCKED", test_oa=m["oa"], test_f1=m["macro_f1"],
            test_nll=m["nll"], test_ece=m["ece_15"],
            oa_ci_lo=float(np.percentile(boa, 2.5)), oa_ci_hi=float(np.percentile(boa, 97.5)),
            f1_ci_lo=float(np.percentile(bf1, 2.5)), f1_ci_hi=float(np.percentile(bf1, 97.5)),
            **{f"f1_{NAMES[c]}": m["per_class_f1"][NAMES[c]] for c in range(NUM_CLASSES)},
        ))
        log(f"  TEST {name:18s} | OA={m['oa']:.4f} | F1={m['macro_f1']:.4f} | NLL={m['nll']:.4f}")

    # V2.1 singles + ensembles
    eval_list = [x[0] for x in active_v21] + [x[0] for x in ens_specs]
    full_reports = {"test": {}, "blind": {}}
    for name in eval_list:
        p = all_splits["test"]["cal_probs"][name]
        m = eval_metrics(p, y_te)
        boa, bf1 = block_bootstrap_oa_f1(p, y_te, b_te, draws_te, inv_te, len(utb))
        boot_te[name] = (boa, bf1)
        d_oa = np.percentile(boa - boot_te["v2_dynlocal"][0], [2.5, 97.5])
        d_f1 = np.percentile(bf1 - boot_te["v2_dynlocal"][1], [2.5, 97.5])
        test_rows.append(dict(
            model=name, group="V21_ENS" if name.startswith("V21_ENS") else "V21_SINGLE",
            test_oa=m["oa"], test_f1=m["macro_f1"], test_nll=m["nll"], test_ece=m["ece_15"],
            oa_ci_lo=float(np.percentile(boa, 2.5)), oa_ci_hi=float(np.percentile(boa, 97.5)),
            f1_ci_lo=float(np.percentile(bf1, 2.5)), f1_ci_hi=float(np.percentile(bf1, 97.5)),
            d_oa_vs_v2_lo=float(d_oa[0]), d_oa_vs_v2_hi=float(d_oa[1]),
            d_f1_vs_v2_lo=float(d_f1[0]), d_f1_vs_v2_hi=float(d_f1[1]),
            **{f"f1_{NAMES[c]}": m["per_class_f1"][NAMES[c]] for c in range(NUM_CLASSES)},
        ))
        if name.startswith("V21_ENS"):
            full_reports["test"][name] = m
        log(f"  TEST {name:18s} | OA={m['oa']:.4f} ({d_oa[0]:+.4f},{d_oa[1]:+.4f}) | F1={m['macro_f1']:.4f} ({d_f1[0]:+.4f},{d_f1[1]:+.4f}) | NLL={m['nll']:.4f}")
    save_csv("stage4_test_leaderboard.csv", test_rows)

    # Selective prediction accuracy vs coverage curve for V21_ENS_PRIMARY on Spatial Test
    p_prim = all_splits["test"]["cal_probs"]["V21_ENS_PRIMARY"]
    conf_p = p_prim.max(axis=1)
    corr_p = (p_prim.argmax(axis=1) == y_te).astype(np.float64)
    sel_rows = []
    for thr in [0.0, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        mask = conf_p >= thr
        sel_rows.append({
            "max_prob_threshold": thr,
            "n_accepted": int(mask.sum()),
            "coverage_frac": round(float(mask.mean()), 4),
            "accuracy": round(float(corr_p[mask].mean()), 4) if mask.any() else None,
            "macro_f1": round(float(f1_score(y_te[mask], p_prim[mask].argmax(1), average="macro", zero_division=0)), 4) if mask.any() else None,
        })
    save_csv("stage4_test_selective_curve.csv", sel_rows)
    for r in sel_rows:
        log(f"  SEL_CURVE thr={r['max_prob_threshold']:.2f} | cov={r['coverage_frac']*100:5.1f}% | acc={r['accuracy']} | f1={r['macro_f1']}")

    # Evaluate Blind (510 sites, completely separate, with 5,000-draw whole-block bootstrap CIs!)
    y_bl, b_bl, c_bl = split_meta["blind"]["y"], split_meta["blind"]["block_id"], split_meta["blind"]["conf"]
    ubb, inv_bl = np.unique(b_bl, return_inverse=True)
    draws_bl = np.random.default_rng(SEED).integers(0, len(ubb), size=(N_BOOT, len(ubb)))
    boot_bl = {}
    blind_rows = []
    for name, _, _ in active_v2:
        p = v2_data["blind"][name]["probs"]
        m = eval_metrics(p, y_bl, weights=b_weights)
        boa, baoa = block_bootstrap_blind_oa(p, y_bl, b_weights, draws_bl, inv_bl, len(ubb))
        boot_bl[name] = (boa, baoa)
        hi = c_bl >= 2
        blind_rows.append(dict(
            model=name, group="V2_LOCKED", blind_oa=m["oa"], blind_f1=m["macro_f1"],
            blind_area_oa=m["area_oa"],
            oa_ci_lo=float(np.percentile(boa, 2.5)), oa_ci_hi=float(np.percentile(boa, 97.5)),
            area_oa_ci_lo=float(np.percentile(baoa, 2.5)), area_oa_ci_hi=float(np.percentile(baoa, 97.5)),
            blind_conf23_oa=float((p[hi].argmax(1) == y_bl[hi]).mean()),
            blind_conf3_oa=float((p[c_bl == 3].argmax(1) == y_bl[c_bl == 3]).mean()),
            blind_nll=m["nll"],
        ))
        log(f"  BLIND {name:17s} | OA={m['oa']:.4f} [{np.percentile(boa,2.5):.4f},{np.percentile(boa,97.5):.4f}] | AreaOA={m['area_oa']:.4f} | F1={m['macro_f1']:.4f} | Conf23={blind_rows[-1]['blind_conf23_oa']:.4f}")
    for name in eval_list:
        p = all_splits["blind"]["cal_probs"][name]
        m = eval_metrics(p, y_bl, weights=b_weights)
        boa, baoa = block_bootstrap_blind_oa(p, y_bl, b_weights, draws_bl, inv_bl, len(ubb))
        boot_bl[name] = (boa, baoa)
        d_oa = np.percentile(boa - boot_bl["v2_dynlocal"][0], [2.5, 97.5])
        d_aoa = np.percentile(baoa - boot_bl["v2_dynlocal"][1], [2.5, 97.5])
        hi = c_bl >= 2
        blind_rows.append(dict(
            model=name, group="V21_ENS" if name.startswith("V21_ENS") else "V21_SINGLE",
            blind_oa=m["oa"], blind_f1=m["macro_f1"], blind_area_oa=m["area_oa"],
            oa_ci_lo=float(np.percentile(boa, 2.5)), oa_ci_hi=float(np.percentile(boa, 97.5)),
            area_oa_ci_lo=float(np.percentile(baoa, 2.5)), area_oa_ci_hi=float(np.percentile(baoa, 97.5)),
            d_oa_vs_v2_lo=float(d_oa[0]), d_oa_vs_v2_hi=float(d_oa[1]),
            d_area_oa_vs_v2_lo=float(d_aoa[0]), d_area_oa_vs_v2_hi=float(d_aoa[1]),
            blind_conf23_oa=float((p[hi].argmax(1) == y_bl[hi]).mean()),
            blind_conf3_oa=float((p[c_bl == 3].argmax(1) == y_bl[c_bl == 3]).mean()),
            blind_nll=m["nll"],
        ))
        if name.startswith("V21_ENS"):
            full_reports["blind"][name] = m
        log(f"  BLIND {name:17s} | OA={m['oa']:.4f} ({d_oa[0]:+.4f},{d_oa[1]:+.4f}) | AreaOA={m['area_oa']:.4f} ({d_aoa[0]:+.4f},{d_aoa[1]:+.4f}) | F1={m['macro_f1']:.4f} | Conf23={blind_rows[-1]['blind_conf23_oa']:.4f}")
    save_csv("stage5_blind_leaderboard.csv", blind_rows)
    save_json("stage4_5_full_reports.json", full_reports)
    return all_splits, b_weights, T_v2


# -----------------------------------------------------------------------------
# Stage 6: Conformal Prediction UQ (40 untouched calibration blocks, 6,453 pts)
# -----------------------------------------------------------------------------
def split_u_draws(split_name, n):
    offsets = {"calibration": 1001, "test": 2002, "blind": 3003}
    return np.random.default_rng(SEED + offsets[split_name]).random(n, dtype=np.float64)


def score_matrix(probs, method, u):
    if method in ("Raw-LAC", "LAC", "Mondrian-LAC", "Block-LAC"):
        return 1.0 - probs
    n, k = probs.shape
    order = np.argsort(-probs, axis=1, kind="mergesort")
    ps = np.take_along_axis(probs, order, axis=1)
    cs_excl = np.cumsum(ps, axis=1) - ps
    if method in ("APS", "Mondrian-APS", "Block-APS"):
        ss = cs_excl + u[:, None] * ps
    else:
        ranks = np.arange(1, k + 1, dtype=np.float64)[None, :]
        ss = cs_excl + u[:, None] * ps + RAPS_LAMBDA * np.maximum(0.0, ranks - RAPS_K_REG)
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


def block_bootstrap_uq(cov, sz, draws, inv, n_blocks):
    b_cnt = np.bincount(inv, minlength=n_blocks).astype(np.float64)
    b_cov_sum = np.bincount(inv, weights=cov, minlength=n_blocks)
    b_sz_sum = np.bincount(inv, weights=sz, minlength=n_blocks)
    b_cov_mean = b_cov_sum / b_cnt
    return (
        b_cov_sum[draws].sum(axis=1) / b_cnt[draws].sum(axis=1),
        b_cov_mean[draws].mean(axis=1),
        b_sz_sum[draws].sum(axis=1) / b_cnt[draws].sum(axis=1),
    )


def fit_uq_threshold(s_cal, y_cal, b_cal, method, alpha):
    if method in ("Raw-LAC", "LAC", "APS", "RAPS"):
        return point_quantile(s_cal, alpha)
    if method in ("Block-LAC", "Block-APS", "Block-RAPS"):
        return block_cdf_quantile(s_cal, b_cal, alpha)
    fb = point_quantile(s_cal, alpha)
    qv = np.empty(NUM_CLASSES, dtype=np.float64)
    for c in range(NUM_CLASSES):
        cm = y_cal == c
        ok = (len(np.unique(b_cal[cm])) >= MIN_MONDRIAN_BLOCKS) and (cm.sum() >= math.ceil(1.0 / alpha))
        qv[c] = point_quantile(s_cal[cm], alpha) if ok else fb
    return qv


def stage6_conformal_uq(split_meta, all_splits, b_weights, T_v2):
    log("=== STAGE 6: V2.1 vs V2 Conformal Prediction UQ on 40 untouched calibration blocks (6,453 pts) ===")
    uq_models = ["v2_dynlocal", "V21_ENS_PRIMARY", "V21_ENS_EQ_ALL"]
    for opt_m in ("tm56_3s", "prithvi56", "tm_large56"):
        if opt_m in all_splits["calibration"]["cal_probs"]:
            uq_models.append(opt_m)
    log(f"  UQ models ({len(uq_models)}): {uq_models} | v2_dynlocal T={T_v2:.4f}")

    y_cal, b_cal = split_meta["calibration"]["y"], split_meta["calibration"]["block_id"]
    u_cal = split_u_draws("calibration", len(y_cal))
    row_cal = np.arange(len(y_cal))

    # Deterministic 5-fold partition of the 40 calibration blocks (8 whole blocks per fold)
    uniq_cb = np.unique(b_cal)
    assert len(uniq_cb) == 40
    perm_cb = np.random.default_rng(SEED).permutation(uniq_cb)
    cal_folds = [perm_cb[i::N_CAL_CV_FOLDS] for i in range(N_CAL_CV_FOLDS)]

    # Shared whole-block bootstrap draws for test & blind
    boot_meta = {}
    for sname in ("test", "blind"):
        ub, inv = np.unique(split_meta[sname]["block_id"], return_inverse=True)
        draws = np.random.default_rng(SEED).integers(0, len(ub), size=(N_BOOT, len(ub)))
        boot_meta[sname] = (ub, inv, draws)

    uq_rows = []
    class_rows = []
    conf_rows = []
    cv_rows = []

    for mname in uq_models:
        for method in UQ_METHODS:
            p_cal = all_splits["calibration"]["raw_probs" if method == "Raw-LAC" else "cal_probs"][mname]
            s_mat_cal = score_matrix(p_cal, method, u_cal)
            s_cal = s_mat_cal[row_cal, y_cal]
            for alpha in ALPHAS:
                q = fit_uq_threshold(s_cal, y_cal, b_cal, method, alpha)

                # 5-fold whole-block calibration CV for primary V2.1 ensemble and V2 baseline
                if mname in ("V21_ENS_PRIMARY", "v2_dynlocal"):
                    f_cov, f_blk_cov, f_sz, f_emp = [], [], [], []
                    for hb in cal_folds:
                        in_v = np.isin(b_cal, hb)
                        in_t = ~in_v
                        qf = fit_uq_threshold(s_cal[in_t], y_cal[in_t], b_cal[in_t], method, alpha)
                        cset_f = (s_mat_cal[in_v] <= qf) if np.ndim(qf) == 0 else (s_mat_cal[in_v] <= qf[None, :])
                        cov_f = cset_f[np.arange(in_v.sum()), y_cal[in_v]].astype(np.float64)
                        sz_f = cset_f.sum(axis=1).astype(np.float64)
                        f_cov.append(float(cov_f.mean()))
                        f_sz.append(float(sz_f.mean()))
                        f_emp.append(float((sz_f == 0).mean()))
                        for hbi in hb:
                            hm = b_cal[in_v] == hbi
                            if hm.any():
                                f_blk_cov.append(float(cov_f[hm].mean()))
                    cv_rows.append({
                        "model": mname, "method": method, "alpha": alpha, "nominal": 1.0 - alpha,
                        "cv_point_cov": round(float(np.mean(f_cov)), 4),
                        "cv_block_cov": round(float(np.mean(f_blk_cov)), 4),
                        "cv_min_block_cov": round(float(np.min(f_blk_cov)), 4),
                        "cv_mean_set_size": round(float(np.mean(f_sz)), 3),
                        "cv_empty_rate": round(float(np.mean(f_emp)), 4),
                    })

                for sname in ("test", "blind"):
                    y = split_meta[sname]["y"]
                    blk = split_meta[sname]["block_id"]
                    u = split_u_draws(sname, len(y))
                    pe = all_splits[sname]["raw_probs" if method == "Raw-LAC" else "cal_probs"][mname]
                    sm = score_matrix(pe, method, u)
                    cset = (sm <= q) if np.ndim(q) == 0 else (sm <= q[None, :])
                    cov = cset[np.arange(len(y)), y].astype(np.float64)
                    sz = cset.sum(axis=1).astype(np.float64)
                    is_single = sz == 1
                    ub, inv, draws = boot_meta[sname]
                    blk_cov = np.bincount(inv, weights=cov) / np.bincount(inv)
                    b_pt, b_blk, b_sz = block_bootstrap_uq(cov, sz, draws, inv, len(ub))
                    cls_covs = [float(cov[y == c].mean()) for c in range(NUM_CLASSES) if (y == c).any()]
                    rec = {
                        "model": mname, "split": sname, "method": method, "alpha": alpha,
                        "nominal": 1.0 - alpha,
                        "point_coverage": round(float(cov.mean()), 4),
                        "point_cov_ci_lo": round(float(np.percentile(b_pt, 2.5)), 4),
                        "point_cov_ci_hi": round(float(np.percentile(b_pt, 97.5)), 4),
                        "block_mean_coverage": round(float(blk_cov.mean()), 4),
                        "block_cov_ci_lo": round(float(np.percentile(b_blk, 2.5)), 4),
                        "block_cov_ci_hi": round(float(np.percentile(b_blk, 97.5)), 4),
                        "mean_set_size": round(float(sz.mean()), 3),
                        "set_size_ci_lo": round(float(np.percentile(b_sz, 2.5)), 3),
                        "set_size_ci_hi": round(float(np.percentile(b_sz, 97.5)), 3),
                        "singleton_rate": round(float(is_single.mean()), 4),
                        "singleton_accuracy": round(float(cov[is_single].mean()), 4) if is_single.any() else None,
                        "empty_rate": round(float((sz == 0).mean()), 4),
                        "worst_class_coverage": round(float(min(cls_covs)), 4),
                    }
                    if sname == "blind":
                        rec["area_weighted_coverage"] = round(float(np.average(cov, weights=b_weights)), 4)
                        for clvl in (1, 2, 3):
                            cm_c = split_meta["blind"]["conf"] == clvl
                            if cm_c.any() and mname in ("V21_ENS_PRIMARY", "v2_dynlocal"):
                                conf_rows.append({
                                    "model": mname, "method": method, "alpha": alpha, "conf": clvl,
                                    "n": int(cm_c.sum()),
                                    "coverage": round(float(cov[cm_c].mean()), 4),
                                    "area_weighted_coverage": round(float(np.average(cov[cm_c], weights=b_weights[cm_c])), 4),
                                    "mean_set_size": round(float(sz[cm_c].mean()), 3),
                                    "singleton_rate": round(float(is_single[cm_c].mean()), 4),
                                })
                    uq_rows.append(rec)
                    if mname in ("V21_ENS_PRIMARY", "v2_dynlocal") and sname == "test" and method in ("LAC", "APS", "Block-LAC", "Mondrian-LAC"):
                        for c in range(NUM_CLASSES):
                            cm = y == c
                            class_rows.append({
                                "model": mname, "method": method, "alpha": alpha, "class_name": NAMES[c],
                                "n": int(cm.sum()), "coverage": round(float(cov[cm].mean()), 4),
                                "mean_set_size": round(float(sz[cm].mean()), 3),
                            })
                    if mname in ("V21_ENS_PRIMARY", "v2_dynlocal") and method in ("LAC", "APS", "RAPS", "Block-LAC", "Block-APS", "Mondrian-LAC"):
                        log(
                            f"  UQ {sname:5s} {mname:15s} {method:12s} a={alpha:.2f} | "
                            f"pt={rec['point_coverage']:.4f} [{rec['point_cov_ci_lo']:.4f},{rec['point_cov_ci_hi']:.4f}] "
                            f"sz={rec['mean_set_size']:.3f} single={rec['singleton_rate']:.3f}({rec['singleton_accuracy']}) "
                            f"worst={rec['worst_class_coverage']:.4f}"
                        )

    save_csv("stage6_uq_summary.csv", uq_rows)
    save_csv("stage6_uq_test_by_class.csv", class_rows)
    save_csv("stage6_uq_blind_by_conf.csv", conf_rows)
    save_csv("stage6_uq_cal_block_cv.csv", cv_rows)


def main():
    t0 = time.monotonic()
    log("START Singrauli V2.1 Phase 3 (CPU only, offline)")
    split_meta, active_v21, active_v2, w2_paths = stage1_integrity()
    lock_doc, temps = stage2_3_validation_lock(split_meta, active_v21)
    all_splits, b_weights, T_v2 = stage4_5_eval_locked(split_meta, active_v21, active_v2, w2_paths, lock_doc, temps)
    stage6_conformal_uq(split_meta, all_splits, b_weights, T_v2)
    log(f"FINISHED phase3 in {time.monotonic() - t0:.1f}s | fp={EXPECTED_FP}")


if __name__ == "__main__":
    main()
