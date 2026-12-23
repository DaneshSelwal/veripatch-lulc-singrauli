"""V2.2 Task B: Two-level (10-class -> 8-class parent) hierarchical legend analysis (CPU, offline).

Rules (study_v22/PLAN.md):
  - Level 2 (10 classes): exact original V2/V2.1 classes 0..9.
  - Level 1 (8 classes):
      0: Water            <- {0}
      1: Forest           <- {1: Dense forest, 2: Open forest/Scrub}
      2: Cropland         <- {3}
      3: Fallow/Barren    <- {4}
      4: Settlement       <- {5}
      5: Industrial       <- {6}
      6: Mine land        <- {7: Active mining, 8: Overburden dump}
      7: Fly-ash pond     <- {9}
  - Thresholds set STRICTLY on the 27 validation blocks (task_b_lock.json written BEFORE loading test/blind).
  - Always reports 10-class accuracy FIRST, then 8-class, then hierarchical metrics.
  - Explicitly discloses that the 8-class merge was chosen after seeing V2.1 test errors, and pairs
    clean-test (95.7%) vs mixed-blind (80.2%) V2.1 95% shortlist coverage.
"""
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_FP = "9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198"
SEED = 42
N_BOOT = 5000

L2_NAMES = [
    "Water", "Dense forest", "Open forest/Scrub", "Cropland", "Fallow/Barren",
    "Settlement", "Industrial", "Active mining", "Overburden dump", "Fly-ash pond",
]
L1_NAMES = [
    "Water", "Forest", "Cropland", "Fallow/Barren",
    "Settlement", "Industrial", "Mine land", "Fly-ash pond",
]
# Map L2 index (0..9) -> L1 index (0..7)
L2_TO_L1 = np.array([0, 1, 1, 2, 3, 4, 5, 6, 6, 7], dtype=int)
MULTI_PARENTS = {
    "Forest": (1, (1, 2)),
    "Mine land": (6, (7, 8)),
}
MODELS = [
    ("V21_ENS_PRIMARY", "v21-phase3-eval-uq", "v21_primary_"),
    ("tm56_3s",         "v21-c1-tm56-3s",     "tm56_3s_"),
    ("v2_dynlocal",     "locked-dynamic-44",  ""),
]
DISCLOSURE = (
    "POST-HOC MERGE DISCLOSURE: The 8-class Level-1 merge (Forest = Dense + Open forest/Scrub; "
    "Mine land = Active mining + Overburden dump) was designed after viewing V2.1 Spatial Test errors. "
    "Therefore all 8-class and two-level scores on Spatial Test and Blind are descriptive, not independent evidence. "
    "V2.1 95% shortlist (LAC) coverage context: clean Spatial Test = 95.7% vs mixed Blind = 80.2% "
    "(do NOT describe calibration-block coverage as guaranteed on mixed sites)."
)


def log(*args):
    print(*args, flush=True)


def find_one(slug, filename):
    hits = [p for p in ROOT.rglob(filename) if slug in str(p.parent)]
    assert len(hits) == 1, f"Expected 1 {filename} under *{slug}*, got {len(hits)}: {hits}"
    return hits[0]


def verify_roles():
    rp = find_one("v21-c1-tm56-3s", "roles.npz")
    with np.load(rp, allow_pickle=False) as z:
        ids, role, blk, y = z["id"].astype(str), z["role"].astype(int), z["block_id"].astype(int), z["y"].astype(int)
    fp = hashlib.sha256("\n".join(f"{ids[i]},{blk[i]},{y[i]},{role[i]}" for i in range(len(y))).encode()).hexdigest()
    assert fp == EXPECTED_FP, f"Fingerprint mismatch: {fp}"
    bcsv = find_one("singrauli-lulc-v2-sites", "blind_validation.csv")
    with bcsv.open(newline="") as f:
        brows = list(csv.DictReader(f))
    meta = {}
    for sname, rv in (("validation", 1), ("test", 3)):
        ix = np.flatnonzero(role == rv)
        meta[sname] = dict(id=ids[ix], y=y[ix], block_id=blk[ix])
    meta["blind"] = dict(
        id=np.array([str(r["site_id"]) for r in brows]),
        y=np.array([int(float(r["label"])) - 1 for r in brows], dtype=int),
        block_id=np.array([int(float(r["block_id"])) for r in brows], dtype=int),
        conf=np.array([int(float(r["conf"])) for r in brows], dtype=int),
    )
    log("ROLES_VERIFIED", fp)
    return meta


def load_probs(slug, pref, sname, meta):
    p = find_one(slug, f"{pref}{sname}.npz")
    with np.load(p, allow_pickle=False) as z:
        assert np.array_equal(z["id"].astype(str), meta[sname]["id"])
        assert np.array_equal(z["y"].astype(int), meta[sname]["y"])
        probs = z["probs"].astype(np.float64)
        weights = z["weights"].astype(np.float64) if sname == "blind" else None
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1.0, atol=1e-4)
    return probs, weights


def l1_probs_from_l2(p10):
    p8 = np.zeros((len(p10), 8), dtype=np.float64)
    for c10, c8 in enumerate(L2_TO_L1):
        p8[:, c8] += p10[:, c10]
    return p8


def block_boot_mean(correct, blocks, n_boot=N_BOOT):
    ub, inv = np.unique(blocks, return_inverse=True)
    draws = np.random.default_rng(SEED).integers(0, len(ub), size=(n_boot, len(ub)))
    bc = np.bincount(inv, minlength=len(ub)).astype(np.float64)
    bs = np.bincount(inv, weights=correct.astype(np.float64), minlength=len(ub))
    bm = bs[draws].sum(1) / bc[draws].sum(1)
    return float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


def eval_twolevel(p10, y10, tau_dict, mode="conditional"):
    """Apply frozen two-level decision rule and return L2-first, L1, and hierarchical metrics."""
    p8 = l1_probs_from_l2(p10)
    pred8 = p8.argmax(1)
    y8 = L2_TO_L1[y10]

    pred10_raw = p10.argmax(1)
    oa10 = float(accuracy_score(y10, pred10_raw))
    f1_10 = float(f1_score(y10, pred10_raw, average="macro", zero_division=0))
    oa8 = float(accuracy_score(y8, pred8))
    f1_8 = float(f1_score(y8, pred8, average="macro", zero_division=0))

    resolved = np.ones(len(y10), dtype=bool)
    hier_correct = np.zeros(len(y10), dtype=bool)
    parent_stats = {}

    for pname, (pid, (c1, c2)) in MULTI_PARENTS.items():
        m = pred8 == pid
        if not m.any():
            parent_stats[pname] = dict(n_pred=0, frac_resolved_l2=None, l2_acc_when_resolved=None, l1_acc_when_abstained=None)
            continue
        ps = p10[m][:, [c1, c2]]
        psum = np.maximum(ps.sum(1), 1e-12)
        child_pred = np.where(ps[:, 0] >= ps[:, 1], c1, c2)
        conf_score = (ps.max(1) / psum) if mode == "conditional" else ps.max(1)
        tau = tau_dict[pname]
        res_m = conf_score >= tau
        resolved[m] = res_m
        # Correct if resolved to right L2 class OR abstained to right L1 parent
        hc = np.where(res_m, child_pred == y10[m], y8[m] == pid)
        hier_correct[m] = hc
        parent_stats[pname] = dict(
            n_pred=int(m.sum()),
            tau=round(float(tau), 4),
            frac_resolved_l2=round(float(res_m.mean()), 4),
            l2_acc_when_resolved=round(float((child_pred[res_m] == y10[m][res_m]).mean()), 4) if res_m.any() else None,
            l1_acc_when_abstained=round(float((y8[m][~res_m] == pid).mean()), 4) if (~res_m).any() else None,
        )

    # Singletons are always resolved to L2
    sing_m = ~np.isin(pred8, [pid for pid, _ in MULTI_PARENTS.values()])
    hier_correct[sing_m] = (pred10_raw[sing_m] == y10[sing_m])

    l2_res_acc = float((pred10_raw[resolved] == y10[resolved]).mean()) if resolved.any() else None
    hier_acc = float(hier_correct.mean())
    return dict(
        l2_10cls_oa=oa10, l2_10cls_f1=f1_10,
        l1_8cls_oa=oa8, l1_8cls_f1=f1_8,
        frac_resolved_l2=float(resolved.mean()),
        resolved_l2_acc=l2_res_acc,
        hierarchical_acc=hier_acc,
        parent_stats=parent_stats,
        _hier_correct=hier_correct,
        _l2_correct=(pred10_raw == y10),
        _l1_correct=(pred8 == y8),
    )


def find_tau_on_val(p10_val, y10_val, target_acc, mode="conditional"):
    p8 = l1_probs_from_l2(p10_val)
    pred8 = p8.argmax(1)
    grid = np.linspace(0.50, 0.98, 49) if mode == "conditional" else np.linspace(0.30, 0.96, 67)
    taus = {}
    curves = {}
    for pname, (pid, (c1, c2)) in MULTI_PARENTS.items():
        m = pred8 == pid
        ps = p10_val[m][:, [c1, c2]]
        psum = np.maximum(ps.sum(1), 1e-12)
        child_pred = np.where(ps[:, 0] >= ps[:, 1], c1, c2)
        conf_score = (ps.max(1) / psum) if mode == "conditional" else ps.max(1)
        chosen = float(grid[-1])
        c_rows = []
        for t in grid:
            rm = conf_score >= t
            acc = float((child_pred[rm] == y10_val[m][rm]).mean()) if rm.sum() >= 20 else float("nan")
            frac = float(rm.mean())
            c_rows.append(dict(tau=round(float(t), 4), frac_resolved=round(frac, 4), acc=None if np.isnan(acc) else round(acc, 4)))
            if not np.isnan(acc) and acc >= target_acc and chosen == float(grid[-1]):
                chosen = float(t)
        taus[pname] = chosen
        curves[pname] = c_rows
    return taus, curves


def main():
    t0 = time.monotonic()
    log("START V2.2 Task B — Two-Level Legend (CPU, offline)")
    log(DISCLOSURE)
    meta = verify_roles()

    # Stage 1: VALIDATION-ONLY threshold selection & lock (BEFORE loading test or blind!)
    lock = {"split_fingerprint": EXPECTED_FP, "disclosure": DISCLOSURE, "models": {}}
    sweep_rows = []
    for mname, slug, pref in MODELS:
        pv, _ = load_probs(slug, pref, "validation", meta)
        yv = meta["validation"]["y"]
        m_entry = {}
        for mode in ("conditional", "marginal"):
            for tgt in (0.90, 0.95):
                key = f"{mode}_t{int(tgt * 100)}"
                taus, curves = find_tau_on_val(pv, yv, tgt, mode=mode)
                r = eval_twolevel(pv, yv, taus, mode=mode)
                m_entry[key] = dict(
                    mode=mode, target_val_l2_acc=tgt, taus=taus,
                    val_oa10=round(r["l2_10cls_oa"], 4), val_oa8=round(r["l1_8cls_oa"], 4),
                    val_frac_resolved_l2=round(r["frac_resolved_l2"], 4),
                    val_resolved_l2_acc=None if r["resolved_l2_acc"] is None else round(r["resolved_l2_acc"], 4),
                    val_hier_acc=round(r["hierarchical_acc"], 4),
                )
                for pname, rows in curves.items():
                    if tgt == 0.90:
                        for row in rows:
                            sweep_rows.append(dict(model=mname, mode=mode, parent=pname, **row))
                log(f"  LOCK_VAL {mname:15s} {key:16s} | taus={taus} | L2_10={r['l2_10cls_oa']:.4f} L1_8={r['l1_8cls_oa']:.4f} | res={r['frac_resolved_l2']:.3f} resAcc={r['resolved_l2_acc']:.4f} hier={r['hierarchical_acc']:.4f}")
        lock["models"][mname] = m_entry

    (OUT / "task_b_lock.json").write_text(json.dumps(lock, indent=2))
    pd.DataFrame(sweep_rows).to_csv(OUT / "task_b_val_sweeps.csv", index=False)
    log("SAVED task_b_lock.json BEFORE loading test or blind!")

    # Stage 2: Descriptive evaluation on Spatial Test & Blind
    out_rows = []
    full_json = {"disclosure": DISCLOSURE, "results": []}
    for mname, slug, pref in MODELS:
        for sname in ("test", "blind"):
            p, bw = load_probs(slug, pref, sname, meta)
            y, blk = meta[sname]["y"], meta[sname]["block_id"]
            for key, spec in lock["models"][mname].items():
                r = eval_twolevel(p, y, spec["taus"], mode=spec["mode"])
                ci10 = block_boot_mean(r["_l2_correct"], blk)
                ci8 = block_boot_mean(r["_l1_correct"], blk)
                cih = block_boot_mean(r["_hier_correct"], blk)
                rec = dict(
                    model=mname, split=sname, rule=key, mode=spec["mode"],
                    target_val_l2_acc=spec["target_val_l2_acc"],
                    tau_forest=spec["taus"]["Forest"], tau_mineland=spec["taus"]["Mine land"],
                    l2_10cls_oa=round(r["l2_10cls_oa"], 4),
                    l2_10cls_ci_lo=round(ci10[0], 4), l2_10cls_ci_hi=round(ci10[1], 4),
                    l2_10cls_f1=round(r["l2_10cls_f1"], 4),
                    l1_8cls_oa=round(r["l1_8cls_oa"], 4),
                    l1_8cls_ci_lo=round(ci8[0], 4), l1_8cls_ci_hi=round(ci8[1], 4),
                    l1_8cls_f1=round(r["l1_8cls_f1"], 4),
                    frac_resolved_l2=round(r["frac_resolved_l2"], 4),
                    resolved_l2_acc=None if r["resolved_l2_acc"] is None else round(r["resolved_l2_acc"], 4),
                    hierarchical_acc=round(r["hierarchical_acc"], 4),
                    hier_ci_lo=round(cih[0], 4), hier_ci_hi=round(cih[1], 4),
                    forest_frac_l2=r["parent_stats"]["Forest"]["frac_resolved_l2"],
                    forest_l2_acc=r["parent_stats"]["Forest"]["l2_acc_when_resolved"],
                    mineland_frac_l2=r["parent_stats"]["Mine land"]["frac_resolved_l2"],
                    mineland_l2_acc=r["parent_stats"]["Mine land"]["l2_acc_when_resolved"],
                )
                out_rows.append(rec)
                full_json["results"].append(dict(**rec, parent_stats=r["parent_stats"]))
                if key in ("conditional_t90", "conditional_t95"):
                    log(
                        f"  EVAL {sname:5s} {mname:15s} {key:15s} | "
                        f"10cls={rec['l2_10cls_oa']:.4f} 8cls={rec['l1_8cls_oa']:.4f} | "
                        f"res={rec['frac_resolved_l2']:.3f} resAcc={rec['resolved_l2_acc']} hier={rec['hierarchical_acc']:.4f} | "
                        f"F={rec['forest_frac_l2']}/{rec['forest_l2_acc']} M={rec['mineland_frac_l2']}/{rec['mineland_l2_acc']}"
                    )

    pd.DataFrame(out_rows).to_csv(OUT / "task_b_summary.csv", index=False)
    (OUT / "task_b_summary.json").write_text(json.dumps(full_json, indent=2))
    log(f"FINISHED task_b_twolevel in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
