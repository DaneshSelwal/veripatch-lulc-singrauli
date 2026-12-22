"""Shared 56-band / 92-channel feature builder & whole-block train-CV splitter for V2.1 Wave B.

Channel layout for mode="full56" (92 channels):
   0..32  (33): V2 base33 (pm/rb/sm x [B2,B3,B4,B5,B8,B11,B12,NDVI,MNDWI,NDBI], S1_VV, S1_VH, NDVI_amp)
  33..53  (21): phys21 (9 seasonal deltas, 3 NDRE1, 3 NBR, 3 BSI, sm_SWIR_ratio, S1_VH-VV, S1_mean_dB)
  54..62   (9): Red-Edge (pm/rb/sm x [B6, B7, B8A])
  63..74  (12): Red-Edge indices (3 NDRE2, 3 NDRE3, 3 CIre, 3 MSI)
  75..80   (6): Copernicus DEM GLO-30 (elev, slope, tpi50, tpi150, tpi500, roughness)
  --- mode="no_radar" stops here (81 channels) ---
  81..88   (8): Seasonal S1 RTC (pm/rb/sm x [VV, VH], S1_VV_std, S1_VH_std)
  89..91   (3): Seasonal S1 cross-pol (pm/rb/sm [VH - VV])
"""
import json
from pathlib import Path

import numpy as np

from v21_common import EXPECTED_FP, SEED, compute_phys21_chunk, log, one

DERIVED12_RE_NAMES = [
    "pm_NDRE2", "rb_NDRE2", "sm_NDRE2",
    "pm_NDRE3", "rb_NDRE3", "sm_NDRE3",
    "pm_CIre", "rb_CIre", "sm_CIre",
    "pm_MSI", "rb_MSI", "sm_MSI",
]
SEASON_SAR3_NAMES = ["pm_VH_minus_VV", "rb_VH_minus_VV", "sm_VH_minus_VV"]


def load_v21_extra(root=Path("/kaggle/input")):
    """Load and strictly verify terrain6, rededge9, and radar8 arrays + SHA-256 fingerprint."""
    root = Path(root)
    tmeta = json.loads(one(root, "terrain6_meta.json").read_text())
    assert tmeta["split_fingerprint"] == EXPECTED_FP, f"terrain6 fp mismatch: {tmeta}"
    smeta = json.loads(one(root, "stac_meta.json").read_text())
    assert smeta["split_fingerprint"] == EXPECTED_FP, f"stac17 fp mismatch: {smeta}"

    t6_s = np.load(one(root, "terrain6_sites.npy"))
    t6_b = np.load(one(root, "terrain6_blind.npy"))
    re9_s = np.load(one(root, "rededge9_sites.npy"))
    re9_b = np.load(one(root, "rededge9_blind.npy"))
    rad8_s = np.load(one(root, "radar8_sites.npy"))
    rad8_b = np.load(one(root, "radar8_blind.npy"))

    assert t6_s.shape == (46114, 21, 21, 6) and t6_b.shape == (510, 21, 21, 6)
    assert re9_s.shape == (46114, 21, 21, 9) and re9_b.shape == (510, 21, 21, 9)
    assert rad8_s.shape == (46114, 21, 21, 8) and rad8_b.shape == (510, 21, 21, 8)
    for name, arr in [
        ("t6_s", t6_s), ("t6_b", t6_b),
        ("re9_s", re9_s), ("re9_b", re9_b),
        ("rad8_s", rad8_s), ("rad8_b", rad8_b),
    ]:
        assert np.isfinite(arr).all(), f"Non-finite values in {name}"
    log("EXTRA23_VERIFIED", t6_s.shape, re9_s.shape, rad8_s.shape,
        "pm_B8_r=", round(smeta["s2"]["pm"]["parity_pm_B8"]["r"], 4),
        "S1_VV_r=", round(smeta["s1"]["parity_annual_VV"]["r"], 4))
    return dict(
        t6_s=t6_s, t6_b=t6_b,
        re9_s=re9_s, re9_b=re9_b,
        rad8_s=rad8_s, rad8_b=rad8_b,
        tmeta=tmeta, smeta=smeta,
    )


def _sratio(num, den, lo=-2.0, hi=2.0):
    out = np.full(num.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-4)
    np.divide(num, den, out=out, where=valid)
    np.clip(out, lo, hi, out=out)
    return out


def compute_re_idx12_chunk(x33, re9):
    """12 Red-Edge canopy & moisture indices directly targeting Dense vs Open forest."""
    ndre2, ndre3, cire, msi = [], [], [], []
    for si, off in enumerate((0, 10, 20)):
        b5 = x33[..., off + 3]
        b11 = x33[..., off + 5]
        b6 = re9[..., si * 3 + 0]
        b7 = re9[..., si * 3 + 1]
        b8a = re9[..., si * 3 + 2]
        ndre2.append(_sratio(b8a - b6, b8a + b6, -2.0, 2.0))
        ndre3.append(_sratio(b8a - b7, b8a + b7, -2.0, 2.0))
        c_val = _sratio(b7, b5 + 1e-3, -1.0, 11.0) - 1.0
        cire.append(np.clip(c_val, -2.0, 10.0))
        m_val = np.full(b11.shape, np.nan, dtype=np.float32)
        v = np.isfinite(b11) & np.isfinite(b8a) & (b8a > 1e-3)
        np.divide(b11, b8a + 1e-3, out=m_val, where=v)
        msi.append(np.clip(m_val, 0.0, 6.0))
    out = np.stack(ndre2 + ndre3 + cire + msi, axis=-1).astype(np.float32)
    out[~np.isfinite(out)] = np.nan
    return out


def compute_sar_idx3_chunk(rad8):
    """3 seasonal S1 RTC cross-pol ratios (VH - VV dB)."""
    out = np.stack([
        rad8[..., 1] - rad8[..., 0],
        rad8[..., 3] - rad8[..., 2],
        rad8[..., 5] - rad8[..., 4],
    ], axis=-1).astype(np.float32)
    out[~np.isfinite(out)] = np.nan
    return out


def concat_chunk(x33, t6, re9, rad8=None, mode="full56"):
    p21 = compute_phys21_chunk(x33)
    ri12 = compute_re_idx12_chunk(x33, re9)
    parts = [x33, p21, re9, ri12, t6]
    if mode == "full56":
        assert rad8 is not None
        si3 = compute_sar_idx3_chunk(rad8)
        parts.extend([rad8, si3])
    elif mode != "no_radar":
        raise ValueError(f"Unknown mode: {mode}")
    return np.concatenate(parts, axis=-1)


def build_fp16_stack(x33, t6, re9, rad8, tr_idx, mode="full56", out_dir=None,
                     x33_b=None, t6_b=None, re9_b=None, rad8_b=None, chunk=4096):
    """Fit float64 scaler strictly on tr_idx, return normalized float16 (N, C, 21, 21) arrays."""
    n_ch = 92 if mode == "full56" else 81
    cnt = np.zeros(n_ch, dtype=np.float64)
    s1 = np.zeros(n_ch, dtype=np.float64)
    s2 = np.zeros(n_ch, dtype=np.float64)
    with np.errstate(all="ignore"):
        for s in range(0, len(tr_idx), chunk):
            ix = tr_idx[s:s + chunk]
            blk = concat_chunk(
                x33[ix].astype(np.float32), t6[ix].astype(np.float32),
                re9[ix].astype(np.float32),
                rad8[ix].astype(np.float32) if mode == "full56" else None,
                mode=mode,
            ).reshape(-1, n_ch).astype(np.float64)
            valid = np.isfinite(blk)
            cnt += valid.sum(axis=0)
            z = np.where(valid, blk, 0.0)
            s1 += z.sum(axis=0)
            s2 += (z * z).sum(axis=0)
    mu = s1 / np.maximum(cnt, 1.0)
    sd = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1.0) - mu * mu, 0.0))
    assert np.isfinite(mu).all() and np.isfinite(sd).all()
    sd = np.where(sd < 1e-6, 1.0, sd)
    if out_dir is not None:
        np.savez(Path(out_dir) / f"scaler_{mode}.npz", mean=mu, std=sd, valid_count=cnt)
    mu32, sd32 = mu.astype(np.float32), sd.astype(np.float32)

    def _transform(xs, ts, res, rads):
        n = len(xs)
        out = np.empty((n, n_ch, 21, 21), dtype=np.float16)
        with np.errstate(all="ignore"):
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                blk = concat_chunk(
                    xs[s:e].astype(np.float32), ts[s:e].astype(np.float32),
                    res[s:e].astype(np.float32),
                    rads[s:e].astype(np.float32) if mode == "full56" else None,
                    mode=mode,
                )
                blk -= mu32
                blk /= sd32
                np.nan_to_num(blk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                np.clip(blk, -10.0, 10.0, out=blk)
                out[s:e] = blk.transpose(0, 3, 1, 2).astype(np.float16)
        return out

    A = _transform(x33, t6, re9, rad8)
    B = _transform(x33_b, t6_b, re9_b, rad8_b) if x33_b is not None else None
    log(f"STACK_READY mode={mode} sites={A.shape} ({A.nbytes / 1e9:.2f} GB)",
        f"blind={B.shape}" if B is not None else "")
    return A, B, mu32, sd32


def make_block_kfold(blocks, y, tr_idx, n_splits=5, seed=SEED):
    """Deterministic whole-block balanced K-fold STRICTLY inside tr_idx (zero val/test leakage).

    Never splits any 5 km block across folds. Strictly requires all 10 classes in every fold's
    TRAINING split (f_tr), and spreads scarce classes (< n_splits blocks) across
    min(n_splits, blocks_per_cls) distinct validation folds.
    """
    tr_blocks = blocks[tr_idx]
    tr_y = y[tr_idx]
    uniq_b, inv = np.unique(tr_blocks, return_inverse=True)
    n_b = len(uniq_b)
    counts = np.zeros((n_b, 10), dtype=int)
    np.add.at(counts, (inv, tr_y), 1)
    rng = np.random.default_rng(seed)

    cls_tot = counts.sum(axis=0)
    assert cls_tot.min() > 0, f"Training pool missing class(es): {cls_tot.tolist()}"
    blocks_per_cls = (counts > 0).sum(axis=0)
    assert blocks_per_cls.min() >= 2, (
        f"Scarce class has < 2 blocks in training pool; cannot guarantee all 10 classes in every f_tr: "
        f"{blocks_per_cls.tolist()}"
    )
    max_val_folds = np.minimum(n_splits, blocks_per_cls)
    target = np.full(n_splits, 1.0 / n_splits)

    # Greedy rarest-class-first whole-block initialization
    fold_p = np.full(n_b, -1, dtype=int)
    fold_cls = np.zeros((n_splits, 10), dtype=int)
    fold_blk = np.zeros(n_splits, dtype=int)
    cls_order = sorted(range(10), key=lambda c: (int(blocks_per_cls[c]), int(cls_tot[c])))
    for c in cls_order:
        unassigned = [int(b) for b in np.flatnonzero(counts[:, c] > 0) if fold_p[b] == -1]
        unassigned.sort(key=lambda b: (-int(counts[b, c]), b))
        for b in unassigned:
            k = min(
                range(n_splits),
                key=lambda f: (fold_cls[f, c] > 0, int(fold_cls[f, c]), int(fold_blk[f]), f),
            )
            fold_p[b] = k
            fold_cls[k] += counts[b]
            fold_blk[k] += 1
    leftovers = [int(b) for b in np.flatnonzero(fold_p == -1)]
    leftovers.sort(key=lambda b: (-int(counts[b].sum()), b))
    for b in leftovers:
        k = min(range(n_splits), key=lambda f: (int(fold_blk[f]), f))
        fold_p[b] = k
        fold_cls[k] += counts[b]
        fold_blk[k] += 1

    def _score(p):
        mask = np.eye(n_splits, dtype=int)[p].T
        sizes = mask @ counts
        fblks = mask.sum(axis=1)
        if fblks.min() == 0 or (cls_tot[None, :] - sizes).min() <= 0:
            return np.inf
        val_pres = (sizes > 0).sum(axis=0)
        return (
            ((sizes / cls_tot[None, :] - target[:, None]) ** 2).sum()
            + 0.05 * ((fblks / n_b - target) ** 2).sum()
            + 10.0 * np.maximum(0, max_val_folds - val_pres).sum()
        )

    best_p = fold_p.copy()
    best_err = _score(best_p)
    assert np.isfinite(best_err), (
        f"Failed to initialize whole-block {n_splits}-fold split with all 10 classes in every f_tr; "
        f"blocks_per_cls={blocks_per_cls.tolist()}"
    )

    for _ in range(8000):
        p = best_p.copy()
        i, j = rng.integers(n_b, size=2)
        if p[i] == p[j]:
            continue
        p[i], p[j] = p[j], p[i]
        err = _score(p)
        if err < best_err:
            best_err, best_p = err, p

    final_mask = np.eye(n_splits, dtype=int)[best_p].T
    val_class_presence = ((final_mask @ counts) > 0).sum(axis=0).tolist()

    folds = []
    for k in range(n_splits):
        val_mask_b = best_p[inv] == k
        f_tr = tr_idx[~val_mask_b]
        f_va = tr_idx[val_mask_b]
        assert not (set(blocks[f_tr].tolist()) & set(blocks[f_va].tolist())), f"Block overlap in fold {k}"
        assert np.bincount(y[f_tr], minlength=10).min() > 0, f"Fold {k} training split missing class"
        folds.append((f_tr, f_va))

    log(
        f"BLOCK_KFOLD n={n_splits} blocks={n_b} blocks_per_cls={blocks_per_cls.tolist()} "
        f"val_class_presence={val_class_presence} err={best_err:.4f} val_sizes={[len(fv) for _, fv in folds]}"
    )
    return folds
