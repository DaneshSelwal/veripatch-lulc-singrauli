"""Job B3: Full 56-band multi-scale tabular GBDT 5-fold train-CV (LightGBM + CatBoost + XGBoost).

Attaches daneshselwal/singrauli-v21-extra-terrain & daneshjangra/singrauli-v21-extra-stac.
All 5-fold early stopping runs STRICTLY inside the 163 training blocks (zero outer val peeking!).
Logs ONLY validation metrics; exports lgbm56_*, catboost56_*, xgb56_* .npz silently.
"""
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

for pkg in ("lightgbm", "catboost", "xgboost"):
    if not importlib.util.find_spec(pkg):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", pkg])

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier

from v21_common import SEED, load_v2_21x21, log, save_roles, save_split_npz, val_report_only
from v21_features56 import concat_chunk, load_v21_extra, make_block_kfold

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

# Selected indices inside 92-ch stack:
# Core 5x5 mean+std: all 92 ch (184) -> or key 62 ch + center 92 ch
# Center 1x1: all 92 ch
# 3x3 mean: key 32 ch (optical+RE+indices+DEM+S1)
# 5x5 mean+std: key 62 ch (optical+RE+DEM+S1+derived)
# 11x11 mean+std: key 44 ch
# 21x21 mean+std: key 44 ch
# Contrasts (5x5 - 21x21) and (5x5 - 11x11): key 28 ch
KEY_3X3 = [7, 8, 9, 17, 18, 19, 27, 28, 29, 30, 31, 32, 42, 44, 45, 47, 48, 50,
           63, 65, 66, 68, 69, 71, 72, 74, 75, 76, 77, 78, 79, 80]
KEY_5X5 = list(range(33)) + [42, 43, 44, 45, 47, 48, 50, 54, 55, 56, 57, 58, 59, 60, 61, 62,
                             63, 65, 66, 68, 69, 71, 72, 74, 75, 76, 77, 78, 79, 80,
                             81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91]  # 74 ch
KEY_WIDE = [7, 8, 9, 17, 18, 19, 27, 28, 29, 4, 5, 6, 14, 15, 16, 24, 25, 26,
            30, 31, 32, 42, 44, 45, 47, 48, 50, 56, 59, 62, 63, 65, 69, 71, 72, 74,
            75, 76, 77, 78, 79, 80, 87, 88]  # 44 ch
KEY_CONT = [7, 8, 9, 17, 18, 19, 27, 28, 29, 4, 5, 6, 14, 24, 25, 26, 30, 31,
            42, 44, 45, 47, 48, 50, 63, 65, 75, 76, 78, 79]  # 30 ch


def extract_tabular56(x33, t6, re9, rad8, chunk=2048):
    n = len(x33)
    dim = 92 + len(KEY_3X3) + len(KEY_5X5) * 2 + len(KEY_WIDE) * 4 + len(KEY_CONT) * 2
    out = np.empty((n, dim), dtype=np.float32)
    pos_wide = [KEY_WIDE.index(k) for k in KEY_CONT]
    pos_5x5 = [KEY_5X5.index(k) for k in KEY_CONT]
    with np.errstate(all="ignore"):
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            full = concat_chunk(
                x33[s:e].astype(np.float32), t6[s:e].astype(np.float32),
                re9[s:e].astype(np.float32), rad8[s:e].astype(np.float32), mode="full56",
            )
            full[~np.isfinite(full)] = np.nan
            c1 = full[:, 10, 10, :]
            m3 = np.nanmean(full[:, 9:12, 9:12, :][:, :, :, KEY_3X3], axis=(1, 2))
            core = full[:, 8:13, 8:13, :][:, :, :, KEY_5X5]
            m5 = np.nanmean(core, axis=(1, 2))
            s5 = np.nanstd(core, axis=(1, 2))
            mid = full[:, 5:16, 5:16, :][:, :, :, KEY_WIDE]
            m11 = np.nanmean(mid, axis=(1, 2))
            s11 = np.nanstd(mid, axis=(1, 2))
            big = full[:, :, :, KEY_WIDE]
            m21 = np.nanmean(big, axis=(1, 2))
            s21 = np.nanstd(big, axis=(1, 2))
            d_big = m5[:, pos_5x5] - m21[:, pos_wide]
            d_mid = m5[:, pos_5x5] - m11[:, pos_wide]
            out[s:e] = np.concatenate([c1, m3, m5, s5, m11, s11, m21, s21, d_big, d_mid], axis=1)
    return out


def safe_log_probs(p):
    return np.log(np.clip(p, 1e-7, 1.0)).astype(np.float32)


def save_family(prefix, p_va, p_cal, p_te, p_bl, data):
    va, cal, te = data["va"], data["cal"], data["te"]
    y, bl = data["y"], data["blind"]
    save_split_npz(OUT, f"{prefix}_validation", data["ids"][va], y[va], data["xy"][va], data["blocks"][va], safe_log_probs(p_va), p_va)
    save_split_npz(OUT, f"{prefix}_calibration", data["ids"][cal], y[cal], data["xy"][cal], data["blocks"][cal], safe_log_probs(p_cal), p_cal)
    save_split_npz(OUT, f"{prefix}_test", data["ids"][te], y[te], data["xy"][te], data["blocks"][te], safe_log_probs(p_te), p_te)
    save_split_npz(OUT, f"{prefix}_blind", bl["id"], bl["y"], bl["xy"], bl["block_id"], safe_log_probs(p_bl), p_bl,
                   extra=dict(conf=bl["conf"], weights=bl["weights"]))


def main():
    t0 = time.monotonic()
    root = Path("/kaggle/input")
    data = load_v2_21x21(root, load_blind=True)
    save_roles(OUT, data)
    extra = load_v21_extra(root)
    tr, va, cal, te = data["tr"], data["va"], data["cal"], data["te"]
    y = data["y"]
    bl = data["blind"]

    log("Extracting full 56-band multi-scale tabular features...")
    F_all = extract_tabular56(data["X21"], extra["t6_s"], extra["re9_s"], extra["rad8_s"])
    F_bl = extract_tabular56(bl["X21"], extra["t6_b"], extra["re9_b"], extra["rad8_b"])
    data["X21"] = None
    data["blind"]["X21"] = None
    extra.clear()
    log("FEATURES56_READY", F_all.shape, F_bl.shape, f"sec={time.monotonic() - t0:.1f}")

    folds = make_block_kfold(data["blocks"], y, tr, n_splits=5, seed=SEED)
    X_va, X_cal, X_te = F_all[va], F_all[cal], F_all[te]
    summary = {"feature_dim": int(F_all.shape[1]), "split_fingerprint": data["fingerprint"]}

    # --- 1. LightGBM 5-fold train-CV (w_pow=0.35) ---
    log("=== 5-FOLD LightGBM56 (w_pow=0.35) ===")
    t1 = time.monotonic()
    pv, pc, pt, pb = [np.zeros((len(a), 10), np.float64) for a in (X_va, X_cal, X_te, F_bl)]
    iters_l = []
    for fi, (ftr, fva) in enumerate(folds):
        cnts = np.bincount(y[ftr], minlength=10).astype(np.float64)
        wc = (cnts.mean() / cnts) ** 0.35
        m = lgb.LGBMClassifier(
            objective="multiclass", num_class=10,
            n_estimators=2200, learning_rate=0.03, num_leaves=63,
            min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.35,
            reg_alpha=0.5, reg_lambda=2.5, random_state=SEED + fi, n_jobs=4, verbose=-1,
        )
        m.fit(F_all[ftr], y[ftr], sample_weight=wc[y[ftr]], eval_set=[(F_all[fva], y[fva])],
              callbacks=[lgb.early_stopping(90, verbose=False)])
        iters_l.append(int(m.best_iteration_))
        pv += m.predict_proba(X_va)
        pc += m.predict_proba(X_cal)
        pt += m.predict_proba(X_te)
        pb += m.predict_proba(F_bl)
        log(f"  LGBM56 f{fi} best_iter={m.best_iteration_}")
    pv, pc, pt, pb = pv / 5.0, pc / 5.0, pt / 5.0, pb / 5.0
    rep_l = val_report_only(y[va], pv, label="LGBM56_CV5")
    save_family("lgbm56", pv, pc, pt, pb, data)
    summary["lgbm56"] = dict(iters=iters_l, sec=round(time.monotonic() - t1, 1), val=rep_l)
    p_va_l = pv

    # --- 2. XGBoost 5-fold train-CV (w_pow=0.35, hist) ---
    log("=== 5-FOLD XGBoost56 (w_pow=0.35) ===")
    t1 = time.monotonic()
    pv, pc, pt, pb = [np.zeros((len(a), 10), np.float64) for a in (X_va, X_cal, X_te, F_bl)]
    iters_x = []
    for fi, (ftr, fva) in enumerate(folds):
        cnts = np.bincount(y[ftr], minlength=10).astype(np.float64)
        wc = (cnts.mean() / cnts) ** 0.35
        m = xgb.XGBClassifier(
            objective="multi:softprob", num_class=10, eval_metric="mlogloss",
            tree_method="hist", n_estimators=2000, learning_rate=0.03, max_depth=7,
            min_child_weight=5, subsample=0.8, colsample_bytree=0.35,
            reg_alpha=0.5, reg_lambda=2.5, random_state=SEED + 10 + fi, n_jobs=4,
            early_stopping_rounds=90,
        )
        m.fit(F_all[ftr], y[ftr], sample_weight=wc[y[ftr]], eval_set=[(F_all[fva], y[fva])], verbose=False)
        iters_x.append(int(m.best_iteration))
        pv += m.predict_proba(X_va)
        pc += m.predict_proba(X_cal)
        pt += m.predict_proba(X_te)
        pb += m.predict_proba(F_bl)
        log(f"  XGB56 f{fi} best_iter={m.best_iteration}")
    pv, pc, pt, pb = pv / 5.0, pc / 5.0, pt / 5.0, pb / 5.0
    rep_x = val_report_only(y[va], pv, label="XGB56_CV5")
    save_family("xgb56", pv, pc, pt, pb, data)
    summary["xgb56"] = dict(iters=iters_x, sec=round(time.monotonic() - t1, 1), val=rep_x)
    p_va_x = pv

    # --- 3. CatBoost 5-fold train-CV (w_pow=0.40) ---
    log("=== 5-FOLD CatBoost56 (w_pow=0.40) ===")
    t1 = time.monotonic()
    pv, pc, pt, pb = [np.zeros((len(a), 10), np.float64) for a in (X_va, X_cal, X_te, F_bl)]
    iters_c = []
    for fi, (ftr, fva) in enumerate(folds):
        cnts = np.bincount(y[ftr], minlength=10).astype(np.float64)
        wc = (cnts.mean() / cnts) ** 0.40
        m = CatBoostClassifier(
            loss_function="MultiClass", eval_metric="MultiClass", classes_count=10,
            iterations=1800, learning_rate=0.05, depth=7, l2_leaf_reg=5.0, rsm=0.4,
            class_weights=wc.tolist(), random_seed=SEED + 20 + fi, thread_count=4,
            early_stopping_rounds=120, verbose=False,
        )
        m.fit(F_all[ftr], y[ftr], eval_set=(F_all[fva], y[fva]), use_best_model=True)
        iters_c.append(int(m.get_best_iteration()))
        pv += m.predict_proba(X_va)
        pc += m.predict_proba(X_cal)
        pt += m.predict_proba(X_te)
        pb += m.predict_proba(F_bl)
        log(f"  CB56 f{fi} best_iter={m.get_best_iteration()}")
    pv, pc, pt, pb = pv / 5.0, pc / 5.0, pt / 5.0, pb / 5.0
    rep_c = val_report_only(y[va], pv, label="CATBOOST56_CV5")
    save_family("catboost56", pv, pc, pt, pb, data)
    summary["catboost56"] = dict(iters=iters_c, sec=round(time.monotonic() - t1, 1), val=rep_c)
    p_va_c = pv

    rep_b = val_report_only(y[va], (p_va_l + p_va_x + p_va_c) / 3.0, label="GBDT56_3WAY_BLEND")
    summary["gbdt56_3way_val"] = rep_b
    (OUT / "val_summary.json").write_text(json.dumps(summary, indent=2))
    log("FINISHED b3_gbdt56",
        round(rep_l["macro_f1"], 4), round(rep_x["macro_f1"], 4),
        round(rep_c["macro_f1"], 4), round(rep_b["macro_f1"], 4))


if __name__ == "__main__":
    main()
