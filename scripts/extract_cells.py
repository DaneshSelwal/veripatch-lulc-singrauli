"""Extract training samples from eye-confirmed 500 m cells (work/cell_labels_*.csv).
One computePixels call per cell (cell + margin on the native 10 m grid), then a 21x21x33 window is cut around each
good sample point (25 per cell minus bad_points). Already-extracted cells are cached in data/cells_cache/.
Output: data/cells_v4.npy (X, float32, uncompressed) + data/cells_v4_meta.csv (one row per sample).
"""
import sys, os, glob, concurrent.futures as cf
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from cell_sheets import cell_geom

W, M = 21, 10
FEAT = ee.Image(f'projects/{PROJECT}/assets/singrauli_v2/features_2024_25')
bands = FEAT.bandNames().getInfo()
crs, (sx, _, gx0, _, sy, gy0) = (lambda p: (p['crs'], p['transform']))(FEAT.projection().getInfo())
CACHE = 'data/cells_cache'
os.makedirs(CACHE, exist_ok=True)

L = []
for f in sorted(glob.glob('work/cell_labels_*.csv')):
    rows = []
    for ln in open(f).read().splitlines()[1:]:            # tolerant: commas inside the note are kept in the note
        p = ln.split(',', 4)
        if len(p) >= 3 and p[2].strip().lstrip('-').isdigit():
            rows.append(dict(block=int(p[0]), cell=p[1].strip(), label=int(p[2]),
                             bad_points=p[3] if len(p) > 3 else '', note=p[4] if len(p) > 4 else ''))
    d = pd.DataFrame(rows).assign(src=os.path.basename(f))
    L.append(d)
L = pd.concat(L, ignore_index=True)
L = L[L.label > 0].drop_duplicates(['block', 'cell'], keep='last').reset_index(drop=True)
print('confirmed cells', len(L))


def fetch(r):
    fn = f'{CACHE}/{r.block}_{r.cell}.npy'
    x0, ytop, pts = cell_geom(r.block, r.cell)
    c0 = int((x0 - gx0) // sx) - M
    r0 = int((ytop - gy0) // sy) - M
    n = 50 + 2 * M + 1
    if not os.path.exists(fn):
        for _ in range(5):
            try:
                a = ee.data.computePixels({'expression': FEAT, 'fileFormat': 'NUMPY_NDARRAY',
                    'grid': {'dimensions': {'width': n, 'height': n},
                             'affineTransform': {'scaleX': sx, 'shearX': 0, 'translateX': gx0 + c0 * sx,
                                                 'shearY': 0, 'scaleY': sy, 'translateY': gy0 + r0 * sy},
                             'crsCode': crs}})
                np.save(fn, np.stack([a[b] for b in bands], -1).astype(np.float32))
                break
            except Exception as e:
                err = e
        else:
            print('FAILED', r.block, r.cell, str(err)[:80]); return None
    A = np.load(fn)
    bad = {int(b) for b in str(r.bad_points).split(';') if b.strip().isdigit()} if pd.notna(r.bad_points) else set()
    out = []
    for k, (x, y) in enumerate(pts, 1):
        if k in bad:
            continue
        pc, pr = int((x - gx0) // sx) - c0, int((y - gy0) // sy) - r0
        out.append((k, A[pr - W // 2:pr + W // 2 + 1, pc - W // 2:pc + W // 2 + 1]))
    return out


with cf.ThreadPoolExecutor(16) as ex:
    res = list(ex.map(fetch, L.itertuples()))
X, meta = [], []
for r, o in zip(L.itertuples(), res):
    for k, w in o or []:
        if w.shape == (W, W, len(bands)):
            X.append(w); meta.append(dict(block_id=r.block, cell=r.cell, point=k, label=int(r.label), src=r.src))
X = np.stack(X)
np.save('data/cells_v4.npy', X)
meta = pd.DataFrame(meta); meta.to_csv('data/cells_v4_meta.csv', index=False)
print('samples', X.shape, f'{X.nbytes / 1e9:.2f} GB', '| NaN frac', round(float(np.isnan(X).mean()), 4))
print(meta.label.value_counts().sort_index().to_dict())
