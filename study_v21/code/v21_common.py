"""Shared utilities for Singrauli LULC V2.1 (strict V2 split parity, zero leakage).

All model/feature selection runs strictly on validation (27 blocks, 4,399 pts).
Development jobs never compute or print metrics on test or blind sets.
"""
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

NAMES = [
    'Water', 'Dense forest', 'Open forest/Scrub', 'Cropland', 'Fallow/Barren',
    'Settlement', 'Industrial', 'Active mining', 'Overburden dump', 'Fly-ash pond',
]
ROLES = ['train', 'validation', 'calibration', 'test']
SEED = 42
EXPECTED_FP = '9695d0c78bb2bda3da06a38b72e5d9a7512de7b71707b17c0254e082eee07198'
EXPECTED_BANDS_33 = [
    'pm_B2', 'pm_B3', 'pm_B4', 'pm_B5', 'pm_B8', 'pm_B11', 'pm_B12', 'pm_NDVI', 'pm_MNDWI', 'pm_NDBI',
    'rb_B2', 'rb_B3', 'rb_B4', 'rb_B5', 'rb_B8', 'rb_B11', 'rb_B12', 'rb_NDVI', 'rb_MNDWI', 'rb_NDBI',
    'sm_B2', 'sm_B3', 'sm_B4', 'sm_B5', 'sm_B8', 'sm_B11', 'sm_B12', 'sm_NDVI', 'sm_MNDWI', 'sm_NDBI',
    'S1_VV', 'S1_VH', 'NDVI_amp',
]
PHYS_EXTRA_NAMES = [
    'dNDVI_rb_pm', 'dNDVI_sm_rb', 'dNDVI_sm_pm',
    'dMNDWI_rb_pm', 'dMNDWI_sm_rb', 'dMNDWI_sm_pm',
    'dNDBI_rb_pm', 'dNDBI_sm_rb', 'dNDBI_sm_pm',
    'pm_NDRE1', 'rb_NDRE1', 'sm_NDRE1',
    'pm_NBR', 'rb_NBR', 'sm_NBR',
    'pm_BSI', 'rb_BSI', 'sm_BSI',
    'sm_SWIR_ratio', 'S1_VH_minus_VV', 'S1_mean_dB',
]


def log(*args):
    print(*args, flush=True)


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def one(root, name):
    paths = list(Path(root).rglob(name))
    if len(paths) != 1:
        raise ValueError(f'Expected one {name}, found {paths}')
    return paths[0]


def partition(counts):
    """Exact copy of classification/train.py whole-block spatial partition."""
    rng = np.random.default_rng(SEED)
    target = np.array([.60, .10, .15, .15])
    assignment = np.searchsorted(target.cumsum(), (np.arange(len(counts)) + .5) / len(counts))
    best = np.inf
    result = None
    for step in range(10000):
        if step < 5000 or result is None:
            p = rng.permutation(assignment)
        else:
            p = result.copy()
            i, j = rng.integers(len(p), size=2)
            if p[i] == p[j]:
                continue
            p[i], p[j] = p[j], p[i]
        mask = np.eye(4, dtype=int)[p].T
        sizes = mask @ counts
        support = mask @ (counts > 0)
        if sizes.min() == 0:
            continue
        err = ((sizes / counts.sum(0) - target[:, None]) ** 2).sum() + .1 * np.maximum(0, 1 - sizes / 60).sum()
        err += .02 * np.maximum(2 - support, 0).sum()
        if err < best:
            best, result = err, p
    if result is None:
        raise ValueError('Cannot represent all classes in each spatial partition')
    return result


def load_v2_21x21(root=Path('/kaggle/input'), load_blind=True):
    """Load exact 21x21x33 V2 arrays and reproduce exact authoritative split SHA-256."""
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    root = Path(root)
    cells = np.load(one(root, 'cells_v4.npy'), mmap_mode='r')
    with one(root, 'cells_v4_meta.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    with np.load(one(root, 'site_windows.npz'), allow_pickle=False) as gold:
        gx = gold['X'].astype(np.float32)
        gy = gold['label'].reshape(-1)
        gb = gold['block_id'].reshape(-1)
        bands = gold['bands'].tolist()
        assert bands == EXPECTED_BANDS_33, f'Band mismatch: {bands}'
        project = Transformer.from_crs(4326, 32644, always_xy=True).transform
        east, north = project(gold['lon'].reshape(-1), gold['lat'].reshape(-1))

    if cells.shape != (len(rows), 21, 21, 33) or gx.shape != (len(gy), 21, 21, 33):
        raise ValueError(f'Unexpected window shapes: cells={cells.shape}, gold={gx.shape}')

    coords = list(zip(east, north))
    units = [f'gold:{i}' for i in range(len(gy))]
    ids = units.copy()
    for row in rows:
        b, c, k = int(row['block_id']), row['cell'], int(row['point']) - 1
        if not 0 <= k < 25 or len(c) != 2:
            raise ValueError(row)
        x = (b // 1000) * 5000 + int(c[1]) * 500 + 50 + 100 * (k % 5)
        y = (b % 1000 + 1) * 5000 - 'ABCDEFGHIJ'.index(c[0]) * 500 - 50 - 100 * (k // 5)
        coords.append((x, y))
        units.append(f'{b}:{c}')
        ids.append(f'{b}:{c}:{k + 1}')

    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate sample IDs')

    blocks = np.r_[gb, [int(r['block_id']) for r in rows]].astype(int)
    raw = np.r_[gy, [int(r['label']) for r in rows]].astype(int)
    if not np.array_equal(np.unique(raw), np.arange(1, 11)):
        raise ValueError('Expected class IDs 1..10')
    y = raw - 1
    xy = np.asarray(coords, dtype=np.float64)
    grid = np.floor(xy / 5000)
    if not np.array_equal(grid[:, 0] * 1000 + grid[:, 1], blocks):
        raise ValueError('UTM projection or block metadata mismatch')

    n_total = len(y)
    n_gold = len(gy)
    X21 = np.empty((n_total, 21, 21, 33), dtype=np.float32)
    X21[:n_gold] = gx
    for s in range(0, len(rows), 4096):
        e = min(s + 4096, len(rows))
        X21[n_gold + s:n_gold + e] = np.asarray(cells[s:e], dtype=np.float32)

    # CRITICAL: central 15x15 finite check BEFORE partitioning reproduces exact V2 exclusions.
    keep = np.all((xy % 5000 >= 115) & (xy % 5000 <= 4885), axis=1)
    finite_c15 = np.empty(n_total, dtype=bool)
    for s in range(0, n_total, 4096):
        e = min(s + 4096, n_total)
        finite_c15[s:e] = np.isfinite(X21[s:e, 3:18, 3:18, :]).any(axis=(1, 2, 3))
    keep &= finite_c15

    unique, inv = np.unique(blocks, return_inverse=True)
    counts = np.zeros((len(unique), 10), dtype=int)
    np.add.at(counts, (inv[keep], y[keep]), 1)
    role = partition(counts)[inv]
    role[~keep] = -1
    tr, va, cal, te = [np.flatnonzero(role == i) for i in range(4)]
    assert list(map(len, (tr, va, cal, te))) == [25855, 4399, 6453, 6486], [len(a) for a in (tr, va, cal, te)]
    fingerprint = hashlib.sha256(
        '\n'.join(f'{ids[i]},{blocks[i]},{y[i]},{role[i]}' for i in range(n_total)).encode()
    ).hexdigest()
    assert fingerprint == EXPECTED_FP, f'Split fingerprint mismatch: {fingerprint}'
    log('PARTITIONS_VERIFIED', fingerprint, 'counts=', [len(tr), len(va), len(cal), len(te)])

    # Verify zero block overlap across roles 0..3
    for i in range(4):
        bi = set(blocks[role == i].tolist())
        for j in range(i + 1, 4):
            bj = set(blocks[role == j].tolist())
            assert not (bi & bj), f'Block overlap between roles {i} and {j}'

    ids_arr = np.array(ids)
    units_arr = np.array(units)
    blind = None
    if load_blind:
        with np.load(one(root, 'blind_windows.npz'), allow_pickle=False) as z:
            assert z['bands'].tolist() == EXPECTED_BANDS_33
            bx = z['X'].astype(np.float32)
            with one(root, 'blind_validation.csv').open() as f:
                brows = list(csv.DictReader(f))
            for k in ['label', 'lat', 'lon', 'conf', 'block_id']:
                assert np.allclose(z[k], [float(r[k]) for r in brows])
            be, bn = project(z['lon'], z['lat'])
            bxy = np.column_stack([be, bn]).astype(np.float64)
            assert cKDTree(xy[tr]).query(bxy)[0].min() > 215
            with one(root, 'blind_strata.csv').open() as f:
                pops = {int(r['stratum']): float(r['pixels']) for r in csv.DictReader(f)}
            st = np.array([int(r['stratum']) for r in brows])
            weights = np.array([pops[j] / (st == j).sum() for j in st], dtype=np.float64)
            blind = dict(
                X21=bx,
                y=z['label'].astype(int) - 1,
                id=np.array([r['site_id'] for r in brows]),
                conf=z['conf'].astype(int),
                weights=weights,
                xy=bxy,
                block_id=z['block_id'].astype(int),
            )
            log('BLIND_LOADED', bx.shape, 'min_dist_to_train_m=', round(float(cKDTree(xy[tr]).query(bxy)[0].min()), 1))

    return dict(
        X21=X21, y=y, blocks=blocks, ids=ids_arr, units=units_arr, xy=xy, keep=keep,
        role=role, tr=tr, va=va, cal=cal, te=te, fingerprint=fingerprint, bands=bands,
        blind=blind,
    )


def compute_phys21_chunk(x):
    """Compute 21 deterministic physical features from (B, H, W, 33) float32 chunk."""
    def sratio(num, den, lo=-2.0, hi=2.0):
        out = np.full(num.shape, np.nan, dtype=np.float32)
        valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-5)
        np.divide(num, den, out=out, where=valid)
        np.clip(out, lo, hi, out=out)
        return out

    feats = []
    # 9 seasonal index deltas: NDVI (7,17,27), MNDWI (8,18,28), NDBI (9,19,29)
    for base in (7, 8, 9):
        pm, rb, sm = x[..., base], x[..., base + 10], x[..., base + 20]
        feats.extend([rb - pm, sm - rb, sm - pm])
    # 3 seasonal NDRE1 = (B8 - B5) / (B8 + B5)
    for off in (0, 10, 20):
        b5, b8 = x[..., off + 3], x[..., off + 4]
        feats.append(sratio(b8 - b5, b8 + b5))
    # 3 seasonal NBR = (B8 - B12) / (B8 + B12)
    for off in (0, 10, 20):
        b8, b12 = x[..., off + 4], x[..., off + 6]
        feats.append(sratio(b8 - b12, b8 + b12))
    # 3 seasonal BSI = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))
    for off in (0, 10, 20):
        b2, b4, b8, b11 = x[..., off + 0], x[..., off + 2], x[..., off + 4], x[..., off + 5]
        feats.append(sratio((b11 + b4) - (b8 + b2), (b11 + b4) + (b8 + b2)))
    # 1 summer SWIR clay/mineral ratio sm_B11 / sm_B12
    sm_b11, sm_b12 = x[..., 25], x[..., 26]
    swir = np.full(sm_b11.shape, np.nan, dtype=np.float32)
    v = np.isfinite(sm_b11) & np.isfinite(sm_b12) & (sm_b12 > 1e-3)
    np.divide(sm_b11, sm_b12, out=swir, where=v)
    np.clip(swir, 0.0, 5.0, out=swir)
    feats.append(swir)
    # 2 SAR polarization features
    vv, vh = x[..., 30], x[..., 31]
    feats.append(vh - vv)
    feats.append(0.5 * (vv + vh))
    out = np.stack(feats, axis=-1).astype(np.float32)
    out[~np.isfinite(out)] = np.nan
    return out


def add_physical_features_33(X21, chunk=4096):
    """Expand (N, H, W, 33) -> (N, H, W, 54) float32 in chunks."""
    n, h, w, c = X21.shape
    assert c == 33
    out = np.empty((n, h, w, 54), dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        xc = X21[s:e]
        out[s:e, :, :, :33] = xc
        out[s:e, :, :, 33:] = compute_phys21_chunk(xc)
    return out


def fit_scaler_chunked(X21, tr_idx, out_dir=None, extra_fn=None, chunk=4096):
    """Fit float64 per-channel mean/std strictly on tr_idx without duplicating full array."""
    extra_ch = extra_fn(X21[:2]).shape[-1] if extra_fn is not None else 0
    n_ch = X21.shape[-1] + extra_ch
    cnt = np.zeros(n_ch, dtype=np.float64)
    s1 = np.zeros(n_ch, dtype=np.float64)
    s2 = np.zeros(n_ch, dtype=np.float64)
    for s in range(0, len(tr_idx), chunk):
        idx = tr_idx[s:s + chunk]
        blk = X21[idx].astype(np.float32)
        if extra_fn is not None:
            blk = np.concatenate([blk, extra_fn(blk)], axis=-1)
        blk[~np.isfinite(blk)] = np.nan
        flat = blk.reshape(-1, n_ch).astype(np.float64)
        valid = np.isfinite(flat)
        cnt += valid.sum(axis=0)
        z = np.where(valid, flat, 0.0)
        s1 += z.sum(axis=0)
        s2 += (z * z).sum(axis=0)
    mu = s1 / np.maximum(cnt, 1.0)
    var = np.maximum(s2 / np.maximum(cnt, 1.0) - mu * mu, 0.0)
    sd = np.sqrt(var)
    assert np.isfinite(mu).all() and np.isfinite(sd).all()
    sd = np.where(sd < 1e-6, 1.0, sd)
    if out_dir is not None:
        np.savez(Path(out_dir) / 'scaler.npz', mean=mu, std=sd, valid_count=cnt)
    return mu.astype(np.float32), sd.astype(np.float32)


def fit_apply_scaler(X, tr_idx, out_dir=None):
    """Fit float64 mean/std strictly on X[tr_idx], apply in-place to X (N,H,W,C)."""
    n_ch = X.shape[-1]
    fit = X[tr_idx]
    fit_clean = np.where(np.isfinite(fit), fit, np.nan)
    mu = np.nanmean(fit_clean, axis=(0, 1, 2), dtype=np.float64)
    sd = np.nanstd(fit_clean, axis=(0, 1, 2), dtype=np.float64)
    assert np.isfinite(mu).all() and np.isfinite(sd).all()
    sd = np.where(sd < 1e-6, 1.0, sd)
    if out_dir is not None:
        np.savez(Path(out_dir) / 'scaler.npz', mean=mu, std=sd)
    mu32 = mu.astype(np.float32)
    sd32 = sd.astype(np.float32)
    for s in range(0, len(X), 4096):
        e = min(s + 4096, len(X))
        blk = X[s:e]
        blk -= mu32
        blk /= sd32
        np.nan_to_num(blk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(blk, -10.0, 10.0, out=blk)
    return mu32, sd32


def save_roles(out_dir, data):
    np.savez_compressed(
        Path(out_dir) / 'roles.npz',
        id=data['ids'], role=data['role'], block_id=data['blocks'],
        xy=data['xy'], y=data['y'], unit=data['units'],
    )


def save_split_npz(out_dir, name, ids, y, xy, block_id, logits, probs, extra=None):
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1.0, atol=1e-4)
    payload = dict(id=ids, y=y, xy=xy, block_id=block_id, probs=probs.astype(np.float32))
    if logits is not None:
        assert np.isfinite(logits).all()
        payload['logits'] = logits.astype(np.float32)
    if extra:
        payload.update(extra)
    np.savez_compressed(Path(out_dir) / f'{name}.npz', **payload)


def val_report_only(y_va, probs_va, label='MODEL'):
    """Compute and log metrics STRICTLY on validation (never call on test or blind)."""
    pred = probs_va.argmax(1)
    oa = float(accuracy_score(y_va, pred))
    mf1 = float(f1_score(y_va, pred, average='macro', zero_division=0))
    rep = classification_report(
        y_va, pred, labels=np.arange(10), target_names=NAMES,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_va, pred, labels=np.arange(10)).tolist()
    log(f'VAL_RESULT {label} | OA={oa:.4f} | MacroF1={mf1:.4f}')
    cls_f1 = {k: round(rep[k]['f1-score'], 4) for k in NAMES}
    log(f'VAL_CLASS_F1 {label} | {json.dumps(cls_f1)}')
    return dict(n=int(len(y_va)), accuracy=oa, macro_f1=mf1, confusion=cm, metrics=rep)
