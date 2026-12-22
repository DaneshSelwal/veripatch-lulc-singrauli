"""Job A4: Multi-scale tabular GBDT models (LightGBM + CatBoost) on 21x21x33 + 21 physical features.

Runs on Kaggle CPU. Zero leakage: all early stopping & diagnostics strictly on validation (27 blocks).
Exports lgbm_* and catboost_* (validation, calibration, test, blind) .npz for later locked evaluation.
"""
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

for pkg in ('lightgbm', 'catboost'):
    if not importlib.util.find_spec(pkg):
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', pkg])

import numpy as np
from catboost import CatBoostClassifier
import lightgbm as lgb
from sklearn.metrics import f1_score

from v21_common import (
    NAMES,
    SEED,
    compute_phys21_chunk,
    load_v2_21x21,
    log,
    save_roles,
    save_split_npz,
    val_report_only,
)

OUT = Path('/kaggle/working')
OUT.mkdir(parents=True, exist_ok=True)

# Key 24 channels for 3x3 mean (indices in 54-ch stack)
KEY_24 = [
    2, 3, 4, 5, 6, 7, 8, 9,      # pm R,B5,B8,B11,B12,NDVI,MNDWI,NDBI
    17, 18, 19,                  # rb indices
    27, 28, 29,                  # sm indices
    30, 31, 32,                  # S1_VV, S1_VH, NDVI_amp
    42, 43, 44,                  # NDRE1 x3
    45, 47, 48, 50,              # NBR(pm,sm), BSI(pm,sm)
]
# Base 33 + 6 key indices for 11x11 & 21x21 stats
KEY_39 = list(range(33)) + [42, 44, 45, 47, 48, 50]
# Contrast channels: core 5x5 minus 21x21 and minus 11x11
CONTRAST_CH = [7, 8, 9, 17, 18, 19, 27, 28, 29, 4, 5, 6, 14, 24, 25, 26, 30, 31, 42, 44, 45, 47, 48, 50]


def extract_tabular(X21, chunk=2048):
    """Build ~360 multi-scale deterministic features per sample from (N, 21, 21, 33)."""
    n = len(X21)
    dim = 54 + len(KEY_24) + 54 * 2 + len(KEY_39) * 2 + len(KEY_39) * 2 + len(CONTRAST_CH) * 2
    out = np.empty((n, dim), dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        b33 = X21[s:e].astype(np.float32)
        p21 = compute_phys21_chunk(b33)
        full = np.concatenate([b33, p21], axis=-1)
        full[~np.isfinite(full)] = np.nan

        with np.errstate(all='ignore'):
            c1 = full[:, 10, 10, :]                                # 54
            m3 = np.nanmean(full[:, 9:12, 9:12, :][:, :, :, KEY_24], axis=(1, 2))  # 24
            core = full[:, 8:13, 8:13, :]
            m5 = np.nanmean(core, axis=(1, 2))                     # 54
            s5 = np.nanstd(core, axis=(1, 2))                      # 54
            mid = full[:, 5:16, 5:16, :][:, :, :, KEY_39]
            m11 = np.nanmean(mid, axis=(1, 2))                     # 39
            s11 = np.nanstd(mid, axis=(1, 2))                      # 39
            big = full[:, :, :, KEY_39]
            m21 = np.nanmean(big, axis=(1, 2))                     # 39
            s21 = np.nanstd(big, axis=(1, 2))                      # 39
            d_big = m5[:, CONTRAST_CH] - m21[:, [KEY_39.index(k) for k in CONTRAST_CH]]
            d_mid = m5[:, CONTRAST_CH] - m11[:, [KEY_39.index(k) for k in CONTRAST_CH]]

        out[s:e] = np.concatenate([c1, m3, m5, s5, m11, s11, m21, s21, d_big, d_mid], axis=1)
    return out


def safe_log_probs(p):
    return np.log(np.clip(p, 1e-7, 1.0)).astype(np.float32)


def main():
    t0 = time.monotonic()
    data = load_v2_21x21(Path('/kaggle/input'), load_blind=True)
    save_roles(OUT, data)
    tr, va, cal, te = data['tr'], data['va'], data['cal'], data['te']
    y = data['y']

    log('Extracting multi-scale tabular features...')
    F_all = extract_tabular(data['X21'])
    F_blind = extract_tabular(data['blind']['X21'])
    data['X21'] = None
    data['blind']['X21'] = None
    log('FEATURES_READY', F_all.shape, F_blind.shape, f'sec={time.monotonic() - t0:.1f}')

    X_tr, y_tr = F_all[tr], y[tr]
    X_va, y_va = F_all[va], y[va]
    counts = np.bincount(y_tr, minlength=10).astype(np.float64)
    w_cls_sqrt = (counts.mean() / counts) ** 0.5
    w_cls_q4 = (counts.mean() / counts) ** 0.25
    w_tr_q4 = w_cls_q4[y_tr]
    w_tr_sqrt = w_cls_sqrt[y_tr]

    summary = {'feature_dim': int(F_all.shape[1]), 'split_fingerprint': data['fingerprint']}

    # --- 1. LightGBM (inverse-4th-root weights) ---
    log('=== TRAINING LightGBM (q4 weights) ===')
    t1 = time.monotonic()
    lgbm_q4 = lgb.LGBMClassifier(
        objective='multiclass', num_class=10,
        n_estimators=2500, learning_rate=0.03, num_leaves=63,
        min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.45,
        reg_alpha=0.5, reg_lambda=2.0, random_state=SEED, n_jobs=4, verbose=-1,
    )
    lgbm_q4.fit(
        X_tr, y_tr, sample_weight=w_tr_q4,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
    )
    p_va_q4 = lgbm_q4.predict_proba(X_va)
    summary['lgbm_q4'] = dict(best_iter=int(lgbm_q4.best_iteration_), sec=round(time.monotonic() - t1, 1),
                              val=val_report_only(y_va, p_va_q4, label='LGBM_Q4'))

    # --- 2. LightGBM (unweighted comparison) ---
    log('=== TRAINING LightGBM (unweighted) ===')
    t1 = time.monotonic()
    lgbm_uw = lgb.LGBMClassifier(
        objective='multiclass', num_class=10,
        n_estimators=2500, learning_rate=0.03, num_leaves=63,
        min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.45,
        reg_alpha=0.5, reg_lambda=2.0, random_state=SEED + 1, n_jobs=4, verbose=-1,
    )
    lgbm_uw.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
    )
    p_va_uw = lgbm_uw.predict_proba(X_va)
    summary['lgbm_uw'] = dict(best_iter=int(lgbm_uw.best_iteration_), sec=round(time.monotonic() - t1, 1),
                              val=val_report_only(y_va, p_va_uw, label='LGBM_UW'))

    # Pick winning LightGBM variant STRICTLY on validation Macro F1
    lgbm_name, lgbm_best, p_va_lgbm = (
        ('lgbm_q4', lgbm_q4, p_va_q4)
        if summary['lgbm_q4']['val']['macro_f1'] >= summary['lgbm_uw']['val']['macro_f1']
        else ('lgbm_uw', lgbm_uw, p_va_uw)
    )
    summary['lgbm_selected'] = lgbm_name
    log('LGBM_SELECTED_ON_VAL', lgbm_name)

    for rname, idx in (('validation', va), ('calibration', cal), ('test', te)):
        pr = lgbm_best.predict_proba(F_all[idx])
        save_split_npz(OUT, f'lgbm_{rname}', data['ids'][idx], y[idx], data['xy'][idx], data['blocks'][idx], safe_log_probs(pr), pr)
    bl = data['blind']
    pb_l = lgbm_best.predict_proba(F_blind)
    save_split_npz(OUT, 'lgbm_blind', bl['id'], bl['y'], bl['xy'], bl['block_id'], safe_log_probs(pb_l), pb_l,
                   extra=dict(conf=bl['conf'], weights=bl['weights']))

    # --- 3. CatBoost (inverse-4th-root class weights) ---
    log('=== TRAINING CatBoost (q4 weights) ===')
    t1 = time.monotonic()
    cb = CatBoostClassifier(
        loss_function='MultiClass', eval_metric='MultiClass',
        iterations=3000, learning_rate=0.05, depth=7, l2_leaf_reg=5.0,
        class_weights=w_cls_q4.tolist(), random_seed=SEED, thread_count=4,
        early_stopping_rounds=150, verbose=250,
    )
    cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True)
    p_va_cb = cb.predict_proba(X_va)
    summary['catboost_q4'] = dict(best_iter=int(cb.get_best_iteration()), sec=round(time.monotonic() - t1, 1),
                                  val=val_report_only(y_va, p_va_cb, label='CATBOOST_Q4'))

    for rname, idx in (('validation', va), ('calibration', cal), ('test', te)):
        pr = cb.predict_proba(F_all[idx])
        save_split_npz(OUT, f'catboost_{rname}', data['ids'][idx], y[idx], data['xy'][idx], data['blocks'][idx], safe_log_probs(pr), pr)
    pb_c = cb.predict_proba(F_blind)
    save_split_npz(OUT, 'catboost_blind', bl['id'], bl['y'], bl['xy'], bl['block_id'], safe_log_probs(pb_c), pb_c,
                   extra=dict(conf=bl['conf'], weights=bl['weights']))

    summary['gbdt_blend_50_50_val'] = val_report_only(y_va, 0.5 * (p_va_lgbm + p_va_cb), label='GBDT33_BLEND_50_50')
    (OUT / 'val_summary.json').write_text(json.dumps(summary, indent=2))
    log('FINISHED gbdt33', summary[lgbm_name]['val']['macro_f1'], summary['catboost_q4']['val']['macro_f1'], summary['gbdt_blend_50_50_val']['macro_f1'])


if __name__ == '__main__':
    main()
