"""Blind validation set, step 1: stratified random points (Olofsson et al. 2014 style).
Strata = 'cls' band of rf_prob_v1 (used ONLY to allocate samples; labels are made by eye, independently).
Points within 250 m of any training cell or 300 m of any gold site are excluded. Stratum pixel counts are saved so
area-weighted (unbiased) accuracy can be computed later. Output: work/blind_candidates.csv, work/blind_strata.csv
"""
import sys, os, glob
import numpy as np, pandas as pd
from pyproj import Transformer
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from cell_sheets import cell_geom

ALLOC = {1: 40, 2: 60, 3: 60, 4: 70, 5: 60, 6: 45, 7: 45, 8: 45, 9: 45, 10: 40}   # 510 points
A = f'projects/{PROJECT}/assets/singrauli_v2'
FEAT = ee.Image(f'{A}/features_2024_25')
cls = ee.Image(f'{A}/rf_prob_v1').select('cls')

# exclusion zone: training cells (+250 m) and gold sites (+300 m)
L = pd.concat([pd.read_csv(f, usecols=[0, 1, 2], on_bad_lines='skip', engine='python')
               for f in glob.glob('work/cell_labels_*.csv')])
L = L[pd.to_numeric(L.label, errors='coerce') > 0].drop_duplicates(['block', 'cell'])
proj = ee.Projection(CRS)
rects = [ee.Feature(ee.Geometry.Rectangle([x0 - 250, yt - 750, x0 + 750, yt + 250], proj, False))
         for x0, yt, _ in (cell_geom(b, c) for b, c in zip(L.block, L.cell))]
d = np.load('data/site_windows.npz', allow_pickle=True)
gold = [ee.Feature(ee.Geometry.Point([float(a), float(b)]).buffer(300)) for a, b in zip(d['lon'], d['lat'])]
excl = ee.FeatureCollection(rects + gold)
keep = ee.Image(1).paint(excl, 0).reproject(proj.atScale(10))
strata = cls.updateMask(keep).updateMask(FEAT.select('rb_NDVI').mask()).clip(AOI).rename('stratum')

cnt = strata.reduceRegion(ee.Reducer.frequencyHistogram(), AOI, 10, maxPixels=1e10).getInfo()['stratum']
pd.Series({int(k): v for k, v in cnt.items()}, name='pixels').sort_index().to_csv('work/blind_strata.csv', index_label='stratum')
print('stratum pixels', cnt)

ks = sorted(ALLOC)
smp = strata.addBands(FEAT.select(['pm_NDVI', 'rb_NDVI', 'sm_NDVI', 'rb_MNDWI'])).stratifiedSample(
    numPoints=0, classBand='stratum', region=AOI, scale=10, projection=proj, seed=2025,
    classValues=ks, classPoints=[ALLOC[k] for k in ks], geometries=True, tileScale=8).getInfo()
to_utm = Transformer.from_crs('EPSG:4326', CRS, always_xy=True).transform
rows = []
for f in smp['features']:
    lon, lat = f['geometry']['coordinates']; x, y = to_utm(lon, lat)
    rows.append(dict(lon=lon, lat=lat, block_id=int(x // 5000) * 1000 + int(y // 5000), stratum=f['properties']['stratum'],
                     **{k: f['properties'].get(k) for k in ['pm_NDVI', 'rb_NDVI', 'sm_NDVI', 'rb_MNDWI']}))
df = pd.DataFrame(rows).sample(frac=1, random_state=7).reset_index(drop=True)   # shuffle so strata are hidden
df.insert(0, 'site_id', [f'V{i:04d}' for i in range(len(df))])
df.to_csv('work/blind_candidates.csv', index=False)
print(len(df), df.stratum.value_counts().sort_index().to_dict())
