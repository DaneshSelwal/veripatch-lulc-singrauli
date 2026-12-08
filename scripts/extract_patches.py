"""Step 3: pull a 21x21x33 window (native 10 m grid of the feature asset) around every labelled site.
Saves data/site_windows.npz with: X (n,21,21,33) float32, site_id, label, conf, block_id, lon, lat, bands.
Patches (15x15 / 9x9) centred on any of the site's 3x3 core pixels are cut from these windows later.
"""
import sys, os, concurrent.futures as cf
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

W = 21
FEAT = ee.Image(f'projects/{PROJECT}/assets/singrauli_v2/features_2024_25')
bands = FEAT.bandNames().getInfo()
proj = FEAT.projection().getInfo()           # {'crs':..., 'transform':[10,0,x0,0,-10,y0]}
crs, (sx, _, x0, _, sy, y0) = proj['crs'], proj['transform']

if len(sys.argv) > 2:                       # generic: python extract_patches.py <sites.csv> <out.npz>
    S = pd.read_csv(sys.argv[1]).reset_index(drop=True)
    OUT_NPZ = sys.argv[2]
    for k, v in {'conf': 0, 'note': ''}.items():
        if k not in S:
            S[k] = v
else:                                       # gold sites
    C = pd.concat([pd.read_csv('work/candidates.csv'), pd.read_csv('work/candidates_r2.csv')])
    L = pd.read_csv('work/labels.csv')
    S = C.merge(L, on='site_id').query('label > 0').reset_index(drop=True)
    OUT_NPZ = 'data/site_windows.npz'

# site centre -> pixel col/row in asset grid
xy = []
for k in range(0, len(S), 2000):            # chunked (EE collection size limits)
    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat])) for r in S.iloc[k:k + 2000].itertuples()])
    xy += pts.map(lambda f: f.set('xy', f.geometry().transform(crs, 1).coordinates())).aggregate_array('xy').getInfo()
cols = [int((x - x0) // sx) for x, y in xy]
rows = [int((y - y0) // sy) for x, y in xy]


def fetch(i):
    c, r = cols[i] - W // 2, rows[i] - W // 2
    for attempt in range(5):
        try:
            arr = ee.data.computePixels({
                'expression': FEAT, 'fileFormat': 'NUMPY_NDARRAY',
                'grid': {'dimensions': {'width': W, 'height': W},
                         'affineTransform': {'scaleX': sx, 'shearX': 0, 'translateX': x0 + c * sx,
                                             'shearY': 0, 'scaleY': sy, 'translateY': y0 + r * sy},
                         'crsCode': crs}})
            return np.stack([arr[b] for b in bands], -1).astype(np.float32)
        except Exception as e:
            err = e
    print('FAILED', S.site_id[i], str(err)[:100])
    return np.full((W, W, len(bands)), np.nan, np.float32)


with cf.ThreadPoolExecutor(16) as ex:
    X = np.stack(list(ex.map(fetch, range(len(S)))))
os.makedirs('data', exist_ok=True)
extra = [k for k in ['rf_p'] if k in S]
np.savez_compressed(OUT_NPZ, X=X, bands=np.array(bands),
                    **{k: S[k].values for k in ['site_id', 'label', 'conf', 'block_id', 'lon', 'lat', 'note'] + extra})
print('saved', X.shape, '| NaN fraction', float(np.isnan(X).mean()).__round__(5))
print(S.label.value_counts().sort_index().to_dict())
