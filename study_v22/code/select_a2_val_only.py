"""V2.2 Task A2 Offline Selector & Val-Only V2.1 Ensemble Check (CPU, offline, ~15 s).

Collects all 12 (4 candidates x 3 seeds: 42, 43, 44) validation outputs from:
  - daneshjangra/singrauli-v22-a2-tm56-seeds   (part_a)
  - sujalml/singrauli-v22-a2-tm56-seeds-b      (part_b)

Applies the LOCKED rule from study_v22/PLAN.md (commit b560937):
  1. Gate: mean val macro F1 across seeds 42, 43, 44 >= p00_g1_base mean val macro F1 - 0.005.
  2. Rank: lowest mean_s[(val_NLL + val_gold_NLL + val_pasted_NLL) / 3] over seeds 42, 43, 44.
  Also logs 3-seed logit-averaged metrics and val-temperature-scaled 3-NLL for transparency.

Then runs STRICT VALIDATION-ONLY 9-fold whole-block CV across the 27 val blocks comparing:
  - V21_ENS_PRIMARY (tm56_3s, prithvi56, dynlocal56_3s, tm_large56, catboost56)
  - SWAP (replace tm56_3s with each candidate's 3-seed logit average)
  - ADD  (add each candidate's 3-seed logit average as 6th equal-logit member)

Silently averages the winning candidate's 3 seeds in logit space for {validation,calibration,test,blind}
and writes a2_final_winner_3s_{validation,calibration,test,blind}.npz + a2_lock.json + a2_val_ensemble_check.json.
ZERO metrics computed or printed on calibration, test, or blind!
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
EXPECTED_FP = "9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198"
BASE_SEED = 42
SEEDS = (42, 43, 44)
CANDIDATES = ("p00_g1_base", "p50_g1_base", "p30_g3_ctrmix", "p50_g3_ctrmix")
PART_SLUGS = {
    ("p00_g1_base", 42): "v22-a2-tm56-seeds",
    ("p00_g1_base", 43): "v22-a2-tm56-seeds",
    ("p00_g1_base", 44): "v22-a2-tm56-seeds",
    ("p50_g1_base", 42): "v22-a2-tm56-seeds",
    ("p50_g1_base", 43): "v22-a2-tm56-seeds",
    ("p50_g1_base", 44): "v22-a2-tm56-seeds",
    ("p30_g3_ctrmix", 42): "v22-a2-tm56-seeds",
    ("p30_g3_ctrmix", 43): "v22-a2-tm56-seeds",
    ("p30_g3_ctrmix", 44): "v22-a2-tm56-seeds-b",
    ("p50_g3_ctrmix", 42): "v22-a2-tm56-seeds-b",
    ("p50_g3_ctrmix", 43): "v22-a2-tm56-seeds-b",
    ("p50_g3_ctrmix", 44): "v22-a2-tm56-seeds-b",
}


def log(*args):
    print(*args, flush=True)


def find_one(slug_frag, filename):
    hits = [p for p in ROOT.rglob(filename) if p.parent.name.endswith(slug_frag) or f"/{slug_frag}/" in str(p)]
    if len(hits) != 1:
        hits = [p for p in ROOT.rglob(filename) if slug_frag in str(p.parent)]
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 {filename} under *{slug_frag}*, got {len(hits)}: {hits}")
    return hits[0]


def fit_temp(logits_np, y_true):
    z = logits_np.astype(np.float64)
    def obj(log_t):
        t = math.exp(log_t)
        return float(-log_softmax(z / t, axis=1)[np.arange(len(y_true)), y_true].mean())
    res = minimize_scalar(obj, bounds=(math.log(0.25), math.log(4.0)), method="bounded")
    return float(math.exp(res.x))


def eval_m(logits_np, y_true, T=1.0):
    probs = softmax(logits_np.astype(np.float64) / T, axis=1)
    pred = probs.argmax(1)
    nll = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)).mean())
    return dict(
        n=int(len(y_true)),
        oa=round(float(accuracy_score(y_true, pred)), 4),
        macro_f1=round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4),
        nll=round(nll, 4),
    )


def main():
    t0 = time.monotonic()
    log("START select_a2_val_only (CPU, offline)")

    # Verify exact SHA-256 roles alignment across Part A and Part B
    for part_slug in ("v22-a2-tm56-seeds", "v22-a2-tm56-seeds-b"):
        with np.load(find_one(part_slug, "roles.npz"), allow_pickle=False) as z:
            ids, blk, y, role = z["id"].astype(str), z["block_id"].astype(int), z["y"].astype(int), z["role"].astype(int)
        fp = hashlib.sha256("\n".join(f"{ids[i]},{blk[i]},{y[i]},{role[i]}" for i in range(len(y))).encode()).hexdigest()
        assert fp == EXPECTED_FP, f"{part_slug} fingerprint mismatch: {fp}"
    log("ROLES_VERIFIED", EXPECTED_FP)

    va_idx = np.flatnonzero(role == 1)
    ids_va = ids[va_idx]
    y_va = y[va_idx]
    b_va = blk[va_idx]
    va_gold_mask = np.char.startswith(ids_va.astype(str), "gold:")
    log(f"VAL n={len(y_va)} | val_gold n={int(va_gold_mask.sum())} | blocks={len(np.unique(b_va))}")
    assert len(y_va) == 4399 and int(va_gold_mask.sum()) == 84

    all_cands = {}
    cand_3s_val = {}
    for cname in CANDIDATES:
        zv_list, zp_list, sd_objs = [], [], {}
        for seed in SEEDS:
            slug = PART_SLUGS[(cname, seed)]
            tag = f"{cname}_s{seed}"
            with np.load(find_one(slug, f"{tag}_validation.npz"), allow_pickle=False) as z:
                assert np.array_equal(z["id"].astype(str), ids_va)
                assert np.array_equal(z["y"].astype(int), y_va)
                zv = z["logits"].astype(np.float64)
            with np.load(find_one(slug, f"{tag}_val_pasted.npz"), allow_pickle=False) as z:
                assert np.array_equal(z["id"].astype(str), ids_va)
                zp = z["logits"].astype(np.float64)
            m_val = eval_m(zv, y_va)
            m_gld = eval_m(zv[va_gold_mask], y_va[va_gold_mask])
            m_pst = eval_m(zp, y_va)
            tv = fit_temp(zv, y_va)
            a3 = (m_val["nll"] + m_gld["nll"] + m_pst["nll"]) / 3.0
            a3_cal = (eval_m(zv, y_va, tv)["nll"] + eval_m(zv[va_gold_mask], y_va[va_gold_mask], tv)["nll"] + eval_m(zp, y_va, tv)["nll"]) / 3.0
            sd_objs[str(seed)] = dict(
                val_T=round(tv, 4), val=m_val, val_gold=m_gld, val_pasted=m_pst,
                avg3_nll=round(a3, 5), avg3_nll_cal=round(a3_cal, 5),
            )
            zv_list.append(zv)
            zp_list.append(zp)
            log(f"  {tag:18s} | val={m_val['oa']:.4f}/{m_val['macro_f1']:.4f}(nll={m_val['nll']:.4f}) | gold={m_gld['oa']:.4f}/{m_gld['macro_f1']:.4f}(nll={m_gld['nll']:.4f}) | pasted={m_pst['oa']:.4f}/{m_pst['macro_f1']:.4f}(nll={m_pst['nll']:.4f}) | 3nll={a3:.4f}")

        sl = list(sd_objs.values())
        m3 = dict(
            val_oa=round(float(np.mean([o["val"]["oa"] for o in sl])), 5),
            val_f1=round(float(np.mean([o["val"]["macro_f1"] for o in sl])), 5),
            val_nll=round(float(np.mean([o["val"]["nll"] for o in sl])), 5),
            gold_oa=round(float(np.mean([o["val_gold"]["oa"] for o in sl])), 5),
            gold_f1=round(float(np.mean([o["val_gold"]["macro_f1"] for o in sl])), 5),
            gold_nll=round(float(np.mean([o["val_gold"]["nll"] for o in sl])), 5),
            pasted_oa=round(float(np.mean([o["val_pasted"]["oa"] for o in sl])), 5),
            pasted_f1=round(float(np.mean([o["val_pasted"]["macro_f1"] for o in sl])), 5),
            pasted_nll=round(float(np.mean([o["val_pasted"]["nll"] for o in sl])), 5),
            mean_3nll=round(float(np.mean([o["avg3_nll"] for o in sl])), 5),
            mean_3nll_cal=round(float(np.mean([o["avg3_nll_cal"] for o in sl])), 5),
        )
        z3v = np.mean(zv_list, axis=0)
        z3p = np.mean(zp_list, axis=0)
        cand_3s_val[cname] = z3v
        t3 = fit_temp(z3v, y_va)
        ev, eg, ep = eval_m(z3v, y_va), eval_m(z3v[va_gold_mask], y_va[va_gold_mask]), eval_m(z3p, y_va)
        e3 = (ev["nll"] + eg["nll"] + ep["nll"]) / 3.0
        e3_cal = (eval_m(z3v, y_va, t3)["nll"] + eval_m(z3v[va_gold_mask], y_va[va_gold_mask], t3)["nll"] + eval_m(z3p, y_va, t3)["nll"]) / 3.0
        all_cands[cname] = dict(
            seeds=sd_objs,
            mean_3s=m3,
            ens_3s_logit=dict(val_T=round(t3, 4), val=ev, val_gold=eg, val_pasted=ep, avg3_nll=round(e3, 5), avg3_nll_cal=round(e3_cal, 5)),
        )
        log(f"CAND_3S {cname:14s} | mean_val_f1={m3['val_f1']:.4f} | mean_3nll={m3['mean_3nll']:.5f} (cal={m3['mean_3nll_cal']:.5f}) | ens_3nll={e3:.5f}")

    # Locked selection rule (b560937)
    p00_f1 = all_cands["p00_g1_base"]["mean_3s"]["val_f1"]
    passing = []
    for cname in CANDIDATES:
        ok = all_cands[cname]["mean_3s"]["val_f1"] >= (p00_f1 - 0.005)
        all_cands[cname]["passes_f1_gate"] = bool(ok)
        if ok:
            passing.append((all_cands[cname]["mean_3s"]["mean_3nll"], cname))
    passing.sort()
    winner = passing[0][1]
    log(f"LOCKED_WINNER: {winner} | p00_mean_val_f1={p00_f1:.4f} | winner_mean_val_f1={all_cands[winner]['mean_3s']['val_f1']:.4f} | winner_mean_3nll={all_cands[winner]['mean_3s']['mean_3nll']:.5f}")

    # Validation-only 9-fold whole-block CV V2.1 ensemble check
    v21_specs = [
        ("tm56_3s",       "v21-c1-tm56-3s",    "tm56_3s_validation.npz"),
        ("prithvi56",     "v21-c2-prithvi56",  "prithvi56_validation.npz"),
        ("dynlocal56_3s", "v21-c3-full163-3s", "dynlocal56_3s_validation.npz"),
        ("tm_large56",    "v21-c4-tm-large56", "tm_large56_validation.npz"),
        ("catboost56",    "v21-b3-gbdt56",     "catboost56_validation.npz"),
    ]
    v21_val = {}
    for mname, slug, fn in v21_specs:
        with np.load(find_one(slug, fn), allow_pickle=False) as z:
            assert np.array_equal(z["id"].astype(str), ids_va)
            assert np.array_equal(z["y"].astype(int), y_va)
            v21_val[mname] = z["logits"].astype(np.float64)

    ub = np.unique(b_va)
    assert len(ub) == 27
    perm = np.random.default_rng(BASE_SEED).permutation(ub)
    folds = [perm[i::9] for i in range(9)]

    def eval_ens_cv(mdict):
        names = list(mdict.keys())
        oof_z = np.zeros((len(y_va), 10), dtype=np.float64)
        for hb in folds:
            m_val = np.isin(b_va, hb)
            m_trn = ~m_val
            zt = np.zeros((int(m_trn.sum()), 10), dtype=np.float64)
            zv = np.zeros((int(m_val.sum()), 10), dtype=np.float64)
            for mn in names:
                Tm = fit_temp(mdict[mn][m_trn], y_va[m_trn])
                zt += mdict[mn][m_trn] / Tm
                zv += mdict[mn][m_val] / Tm
            zt /= len(names)
            zv /= len(names)
            Te = fit_temp(zt, y_va[m_trn])
            oof_z[m_val] = zv / Te
        return dict(val=eval_m(oof_z, y_va), val_gold=eval_m(oof_z[va_gold_mask], y_va[va_gold_mask]))

    ens_check = {"V21_ENS_PRIMARY": eval_ens_cv(v21_val)}
    log(f"VAL_ENS V21_ENS_PRIMARY | val={ens_check['V21_ENS_PRIMARY']['val']} | gold={ens_check['V21_ENS_PRIMARY']['val_gold']}")
    for cname in CANDIDATES:
        sw = {k: v for k, v in v21_val.items() if k != "tm56_3s"}
        sw[f"a2_{cname}"] = cand_3s_val[cname]
        ad = dict(v21_val)
        ad[f"a2_{cname}"] = cand_3s_val[cname]
        ens_check[f"SWAP_{cname}"] = eval_ens_cv(sw)
        ens_check[f"ADD_{cname}"] = eval_ens_cv(ad)
        tag = " [WINNER]" if cname == winner else ""
        log(f"VAL_ENS SWAP_{cname}{tag} | val={ens_check[f'SWAP_{cname}']['val']} | gold={ens_check[f'SWAP_{cname}']['val_gold']}")
        log(f"VAL_ENS ADD_{cname}{tag}  | val={ens_check[f'ADD_{cname}']['val']} | gold={ens_check[f'ADD_{cname}']['val_gold']}")

    # Silently save 3-seed logit-averaged holdout arrays for the WINNING candidate ONLY (zero scoring!)
    for split in ("validation", "calibration", "test", "blind"):
        zlist, ref_extra = [], None
        for seed in SEEDS:
            slug = PART_SLUGS[(winner, seed)]
            p = find_one(slug, f"{winner}_s{seed}_{split}.npz")
            with np.load(p, allow_pickle=False) as z:
                zlist.append(z["logits"].astype(np.float64))
                if ref_extra is None:
                    ref_extra = {k: np.array(z[k], copy=True) for k in z.files if k not in ("logits", "probs")}
        zm = np.mean(zlist, axis=0)
        pm = softmax(zm, axis=1)
        np.savez_compressed(OUT / f"a2_final_winner_3s_{split}.npz", logits=zm.astype(np.float32), probs=pm.astype(np.float32), **ref_extra)
    log("SAVED a2_final_winner_3s_{validation,calibration,test,blind}.npz (SILENT holdout — zero cal/test/blind metrics computed!)")

    lock = dict(
        status="LOCKED_VAL_ONLY_BEFORE_TEST_BLIND",
        split_fingerprint=EXPECTED_FP,
        plan_commit="b560937",
        seeds=list(SEEDS),
        selection_rule="mean val macro F1 >= p00_g1_base - 0.005; then lowest mean_s[(val_nll + val_gold_nll + val_pasted_nll)/3]",
        p00_mean_val_f1=p00_f1,
        winner=winner,
        candidates=all_cands,
        val_only_v21_ensemble_check=ens_check,
        elapsed_sec=round(time.monotonic() - t0, 1),
    )
    (OUT / "a2_lock.json").write_text(json.dumps(lock, indent=2))
    (OUT / "a2_val_ensemble_check.json").write_text(json.dumps(ens_check, indent=2))
    log(f"FINISHED select_a2_val_only | winner={winner} | {lock['elapsed_sec']}s")


if __name__ == "__main__":
    main()
