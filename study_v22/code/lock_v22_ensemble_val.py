"""V2.2 Final Validation-Only Ensemble Lock (CPU, offline, zero test/blind access!).

Reads ONLY *_validation.npz across the 27 validation blocks (4,399 pts; val_gold = 84 pts):
  - V2.1 TOP5: tm56_3s, prithvi56, dynlocal56_3s, tm_large56, catboost56
  - V2.2 A2 locked 3-seed winner (from singrauli-v22-a2-select-val / a2_lock.json)
  - V2.2 A1 locked 3-seed winner (from singrauli-v22-a1-conv56-seeds / a1_lock.json)

Runs 9-fold whole-block CV across the 27 validation blocks (exact Phase 3 Stage 3 protocol):
  inside each fold, fit per-model temperature T_m on 24 train blocks, average calibrated
  logits equally, fit ensemble temperature T_e on 24 train blocks, evaluate 3 held-out blocks.

Fixed selection rule (before touching test or blind):
  Among the 8 V2.2 candidate strategies, require val_blockcv_f1 >= V21_ENS_PRIMARY - 0.005,
  then pick lowest 9-fold whole-block val CV NLL.

Outputs ONLY:
  - /kaggle/working/v22_lock.json
  - /kaggle/working/v22_val_ensemble_strategies.csv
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
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_FP = "9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198"
SEED = 42
NUM_CLASSES = 10
NAMES = [
    "Water", "Dense forest", "Open forest/Scrub", "Cropland", "Fallow/Barren",
    "Settlement", "Industrial", "Active mining", "Overburden dump", "Fly-ash pond",
]

V21_TOP5 = [
    ("tm56_3s",       "v21-c1-tm56-3s",    "tm56_3s_validation.npz"),
    ("prithvi56",     "v21-c2-prithvi56",  "prithvi56_validation.npz"),
    ("dynlocal56_3s", "v21-c3-full163-3s", "dynlocal56_3s_validation.npz"),
    ("tm_large56",    "v21-c4-tm-large56", "tm_large56_validation.npz"),
    ("catboost56",    "v21-b3-gbdt56",     "catboost56_validation.npz"),
]


def log(*args):
    print(*args, flush=True)


def find_one(slug_frag, filename):
    hits = [p for p in ROOT.rglob(filename) if slug_frag in str(p.parent)]
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 {filename} under *{slug_frag}*, got {len(hits)}: {hits}")
    return hits[0]


def fit_temp(logits_np, y_true):
    z = logits_np.astype(np.float64)
    def obj(lt):
        t = math.exp(lt)
        return float(-log_softmax(z / t, axis=1)[np.arange(len(y_true)), y_true].mean())
    res = minimize_scalar(obj, bounds=(math.log(0.25), math.log(4.0)), method="bounded")
    return float(math.exp(res.x))


def eval_m(logits_np, y_true, T=1.0):
    probs = softmax(logits_np.astype(np.float64) / T, axis=1)
    pred = probs.argmax(1)
    nll = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)).mean())
    return dict(
        n=int(len(y_true)),
        oa=round(float(accuracy_score(y_true, pred)), 5),
        macro_f1=round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 5),
        nll=round(nll, 5),
    )


def main():
    t0 = time.monotonic()
    log("START V2.2 final validation-only ensemble lock (CPU, offline)")

    # Verify roles SHA-256 across V2.1 TOP5 and A1
    for slug in ("v21-c1-tm56-3s", "v21-c2-prithvi56", "v21-c3-full163-3s", "v21-c4-tm-large56", "v21-b3-gbdt56", "v22-a1-conv56-seeds"):
        with np.load(find_one(slug, "roles.npz"), allow_pickle=False) as z:
            ids, blk, y, role = z["id"].astype(str), z["block_id"].astype(int), z["y"].astype(int), z["role"].astype(int)
        fp = hashlib.sha256("\n".join(f"{ids[i]},{blk[i]},{y[i]},{role[i]}" for i in range(len(y))).encode()).hexdigest()
        assert fp == EXPECTED_FP, f"{slug}: fingerprint mismatch {fp}"
    log("ROLES_VERIFIED", EXPECTED_FP)

    a2_lock = json.loads(find_one("v22-a2-select-val", "a2_lock.json").read_text())
    a1_lock = json.loads(find_one("v22-a1-conv56-seeds", "a1_lock.json").read_text())
    assert a2_lock["split_fingerprint"] == EXPECTED_FP
    assert a1_lock["split_fingerprint"] == EXPECTED_FP
    a2_win = a2_lock["winner"]
    a1_win = a1_lock["winner"]
    log(f"LOADED LOCKS | A2 winner={a2_win} | A1 winner={a1_win}")

    va_idx = np.flatnonzero(role == 1)
    ids_va, y_va, b_va = ids[va_idx], y[va_idx], blk[va_idx]
    va_gold_mask = np.char.startswith(ids_va.astype(str), "gold:")
    assert len(y_va) == 4399 and int(va_gold_mask.sum()) == 84 and len(np.unique(b_va)) == 27

    # Load ONLY validation arrays (ZERO calibration/test/blind files opened!)
    model_specs = list(V21_TOP5) + [
        ("v22_a2_winner_3s", "v22-a2-select-val",    "a2_final_winner_3s_validation.npz"),
        ("v22_a1_winner_3s", "v22-a1-conv56-seeds",  "a1_final_winner_3s_validation.npz"),
    ]
    val_logits = {}
    for mname, slug, fn in model_specs:
        with np.load(find_one(slug, fn), allow_pickle=False) as z:
            assert np.array_equal(z["id"].astype(str), ids_va), f"{mname}: id mismatch"
            assert np.array_equal(z["y"].astype(int), y_va), f"{mname}: y mismatch"
            assert np.array_equal(z["block_id"].astype(int), b_va), f"{mname}: block mismatch"
            zl = z["logits"].astype(np.float64)
            assert np.isfinite(zl).all()
            val_logits[mname] = zl

    # Single-model validation-only temperatures
    temps = {}
    single_val = {}
    for mname, zl in val_logits.items():
        Tm = fit_temp(zl, y_va)
        temps[mname] = round(Tm, 6)
        single_val[mname] = {"raw": eval_m(zl, y_va), "cal": eval_m(zl, y_va, Tm), "gold_cal": eval_m(zl[va_gold_mask], y_va[va_gold_mask], Tm)}
        log(f"  SINGLE {mname:18s} | T={Tm:.4f} | val_OA={single_val[mname]['cal']['oa']:.4f} F1={single_val[mname]['cal']['macro_f1']:.4f} NLL={single_val[mname]['cal']['nll']:.4f} | gold_OA={single_val[mname]['gold_cal']['oa']:.4f}")

    # Deterministic 9-fold whole-block CV across 27 validation blocks
    ub = np.unique(b_va)
    perm = np.random.default_rng(SEED).permutation(ub)
    folds = [perm[i::9] for i in range(9)]

    top5 = [x[0] for x in V21_TOP5]
    strategies = [
        ("V21_ENS_PRIMARY",    top5),
        ("V22_ADD_A2",         top5 + ["v22_a2_winner_3s"]),
        ("V22_SWAP_A2",        ["v22_a2_winner_3s" if m == "tm56_3s" else m for m in top5]),
        ("V22_ADD_A1",         top5 + ["v22_a1_winner_3s"]),
        ("V22_SWAP_A1",        ["v22_a1_winner_3s" if m == "dynlocal56_3s" else m for m in top5]),
        ("V22_ADD_A2_A1",      top5 + ["v22_a2_winner_3s", "v22_a1_winner_3s"]),
        ("V22_SWAP_A2_ADD_A1", ["v22_a2_winner_3s" if m == "tm56_3s" else m for m in top5] + ["v22_a1_winner_3s"]),
        ("V22_SWAP_BOTH",      ["v22_a2_winner_3s" if m == "tm56_3s" else ("v22_a1_winner_3s" if m == "dynlocal56_3s" else m) for m in top5]),
        ("V22_MIXED_ONLY",     ["v22_a2_winner_3s", "v22_a1_winner_3s"]),
    ]

    strat_rows = []
    strat_map = {}
    for sname, members in strategies:
        oof_z = np.zeros((len(y_va), NUM_CLASSES), dtype=np.float64)
        for hb in folds:
            mv = np.isin(b_va, hb)
            mt = ~mv
            zt = np.zeros((int(mt.sum()), NUM_CLASSES), dtype=np.float64)
            zv = np.zeros((int(mv.sum()), NUM_CLASSES), dtype=np.float64)
            for mn in members:
                Tm = fit_temp(val_logits[mn][mt], y_va[mt])
                zt += val_logits[mn][mt] / Tm
                zv += val_logits[mn][mv] / Tm
            zt /= len(members)
            zv /= len(members)
            Te = fit_temp(zt, y_va[mt])
            oof_z[mv] = zv / Te
        mv_all = eval_m(oof_z, y_va)
        mv_gld = eval_m(oof_z[va_gold_mask], y_va[va_gold_mask])
        row = dict(
            strategy=sname, n_models=len(members), members=",".join(members),
            val_blockcv_oa=mv_all["oa"], val_blockcv_f1=mv_all["macro_f1"], val_blockcv_nll=mv_all["nll"],
            val_gold_oa=mv_gld["oa"], val_gold_f1=mv_gld["macro_f1"], val_gold_nll=mv_gld["nll"],
        )
        strat_rows.append(row)
        strat_map[sname] = (members, row)
        log(f"  VAL_CV {sname:20s} (k={len(members)}) | val={mv_all['oa']:.4f}/{mv_all['macro_f1']:.4f}/nll={mv_all['nll']:.4f} | gold={mv_gld['oa']:.4f}/{mv_gld['macro_f1']:.4f}/nll={mv_gld['nll']:.4f}")

    # Locked selection rule: among the 8 V2.2 candidates, val_blockcv_f1 >= V21_ENS_PRIMARY - 0.005, lowest val_blockcv_nll
    v21_f1 = strat_map["V21_ENS_PRIMARY"][1]["val_blockcv_f1"]
    passing = []
    for r in strat_rows:
        if r["strategy"] == "V21_ENS_PRIMARY":
            r["passes_f1_gate"] = True
            continue
        ok = r["val_blockcv_f1"] >= (v21_f1 - 0.005)
        r["passes_f1_gate"] = bool(ok)
        if ok:
            passing.append((r["val_blockcv_nll"], r["strategy"]))
    assert passing, "No V2.2 candidate passed F1 gate!"
    passing.sort()
    chosen_name = passing[0][1]
    chosen_members, chosen_row = strat_map[chosen_name]

    def fit_ens_lock(sname, members, row):
        z_ens = np.mean([val_logits[m] / temps[m] for m in members], axis=0)
        Te = fit_temp(z_ens, y_va)
        return dict(
            strategy=sname,
            mode="equal_logit",
            members=members,
            weights={m: round(1.0 / len(members), 8) for m in members},
            ensemble_temperature=round(Te, 6),
            val_blockcv_oa=row["val_blockcv_oa"],
            val_blockcv_f1=row["val_blockcv_f1"],
            val_blockcv_nll=row["val_blockcv_nll"],
            val_gold_oa=row["val_gold_oa"],
            val_gold_f1=row["val_gold_f1"],
            val_gold_nll=row["val_gold_nll"],
        )

    lock_doc = dict(
        status="LOCKED_VAL_ONLY_BEFORE_TEST_BLIND",
        split_fingerprint=EXPECTED_FP,
        plan_commit="b560937",
        a2_winner=a2_win,
        a1_winner=a1_win,
        selection_rule="Among 8 V2.2 strategies, require 9-fold val block-CV macro F1 >= V21_ENS_PRIMARY - 0.005, then lowest 9-fold val block-CV NLL.",
        per_model_temperatures=temps,
        single_models_val=single_val,
        v21_reference_ensemble=fit_ens_lock("V21_ENS_PRIMARY", *strat_map["V21_ENS_PRIMARY"]),
        primary_ensemble=fit_ens_lock(chosen_name, chosen_members, chosen_row),
        mixed_only_reference=fit_ens_lock("V22_MIXED_ONLY", *strat_map["V22_MIXED_ONLY"]),
        elapsed_sec=round(time.monotonic() - t0, 1),
    )
    (OUT / "v22_lock.json").write_text(json.dumps(lock_doc, indent=2))
    pd.DataFrame(strat_rows).to_csv(OUT / "v22_val_ensemble_strategies.csv", index=False)
    log(f"LOCKED V2.2 PRIMARY: {chosen_name} (k={len(chosen_members)}) | val={chosen_row['val_blockcv_oa']:.4f}/{chosen_row['val_blockcv_f1']:.4f}/nll={chosen_row['val_blockcv_nll']:.4f} | T_ens={lock_doc['primary_ensemble']['ensemble_temperature']:.4f}")
    log(f"  vs V21_ENS_PRIMARY: val={strat_map['V21_ENS_PRIMARY'][1]['val_blockcv_oa']:.4f}/{v21_f1:.4f}/nll={strat_map['V21_ENS_PRIMARY'][1]['val_blockcv_nll']:.4f}")
    log(f"FINISHED lock_v22_ensemble_val in {lock_doc['elapsed_sec']}s")


if __name__ == "__main__":
    main()
