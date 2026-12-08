"""Step 1: propose candidate label sites per class from helper products + rules,
spread over a 5 km block grid. Every candidate is later verified visually (step 2).

Output: work/candidates.csv  (site_id, lon, lat, proposed, block_id, pool)
"""
import sys, os, random
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

random.seed(42)
ASSETS = f'projects/{PROJECT}/assets/singrauli_v2'
fs = ee.Image(f'{ASSETS}/features_2024_25')
H = ee.Image(f'{ASSETS}/helpers')
wc = H.select('WC')
dw = H.select(['DW_water', 'DW_trees', 'DW_crops', 'DW_shrub', 'DW_built', 'DW_bare'],
              ['water', 'trees', 'crops', 'shrub_and_scrub', 'built', 'bare']).divide(100)
occ = H.select('JRC_occ')
ndvi_max = fs.select(['pm_NDVI', 'rb_NDVI', 'sm_NDVI']).reduce(ee.Reducer.max())
rb_ndvi, amp = fs.select('rb_NDVI'), fs.select('NDVI_amp')

rules = {
    1: occ.gte(80).And(fs.select('rb_MNDWI').gt(0.1)).And(fs.select('sm_MNDWI').gt(0)),
    2: wc.eq(10).And(dw.select('trees').gt(0.6)).And(rb_ndvi.gt(0.55)),
    3: wc.eq(20).Or(wc.eq(10)).And(dw.select('trees').add(dw.select('shrub_and_scrub')).gt(0.5))
        .And(rb_ndvi.gt(0.25)).And(rb_ndvi.lt(0.5)).And(amp.lt(0.3)),
    4: wc.eq(40).And(dw.select('crops').gt(0.35))
        .And(rb_ndvi.gt(0.4).Or(fs.select('pm_NDVI').gt(0.4))).And(amp.gt(0.2)),
    5: wc.eq(60).Or(wc.eq(40)).Or(wc.eq(30)).And(ndvi_max.lt(0.22)).And(occ.lt(10)),
    6: wc.eq(50).And(dw.select('built').gt(0.5)),
}
# Pool for anthropogenic classes 7-10 (industrial, active mining, overburden, fly-ash):
# persistently low vegetation, not permanent water, built/bare/water-ish land cover.
anthro = (ndvi_max.lt(0.3).And(occ.lt(50))
          .And(wc.eq(50).Or(wc.eq(60)).Or(wc.eq(80)).Or(wc.eq(30))))

N_NAT, N_ANTHRO = 80, 260
proj = ee.Projection(CRS)
coords = ee.Image.pixelCoordinates(proj)
block = coords.select('x').divide(5000).floor().multiply(1000).add(coords.select('y').divide(5000).floor()).toInt().rename('block')


def sample_all(masks, n_each):
    """Stratified sample: one class image (later rules overwrite earlier), n_each points per value."""
    cls = ee.Image(0).toByte()
    for v, m in masks.items():
        cls = cls.where(m, v)
    cls = cls.rename('cand').addBands(block).updateMask(cls.gt(0)).clip(AOI)
    fc = cls.stratifiedSample(numPoints=n_each, classBand='cand', region=AOI, scale=10,
                              projection=proj, seed=42, geometries=True, tileScale=8)
    out = {}
    for f in fc.getInfo()['features']:
        pr = f['properties']
        out.setdefault(pr['cand'], []).append((*f['geometry']['coordinates'], pr['block']))
    return out


def spread(pts, n, per_block):
    random.shuffle(pts)
    used, out = {}, []
    for lon, lat, b in pts:
        if used.get(b, 0) < per_block:
            used[b] = used.get(b, 0) + 1
            out.append((lon, lat, b))
        if len(out) >= n:
            break
    return out


masks = dict(rules)
masks[11] = anthro                     # 11 = anthropogenic pool (classes 7-10 decided visually)
pools = sample_all(masks, 600)
rows = []
for c in list(rules) + [11]:
    n, cap = (N_NAT, 2) if c <= 6 else (N_ANTHRO, 6)
    pts = spread(pools.get(c, []), n, cap)
    rows += [dict(lon=lo, lat=la, block_id=b, proposed=(c if c <= 6 else 0), pool=('nat' if c <= 6 else 'anthro'))
             for lo, la, b in pts]
    print(CLASSES.get(c, 'Anthropogenic pool'), len(pts), 'candidates in', len({p[2] for p in pts}), 'blocks')

df = pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, 'site_id', [f'S{i:04d}' for i in range(len(df))])
os.makedirs('work', exist_ok=True)
df.to_csv('work/candidates.csv', index=False)
print('total', len(df))
