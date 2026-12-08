"""Round 2: extra candidates inside the coal-mining / power-plant belt (classes 7-10 were scarce).
Belt = 3 km around round-1 sites labelled 7-10. Excludes points within 150 m of existing sites."""
import sys, os
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
A = f'projects/{PROJECT}/assets/singrauli_v2'
fs, H = ee.Image(f'{A}/features_2024_25'), ee.Image(f'{A}/helpers')
C = pd.read_csv('work/candidates.csv'); L = pd.read_csv('work/labels.csv')
seeds = C.merge(L, on='site_id').query('label >= 7')
belt = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat])) for r in seeds.itertuples()]).geometry().buffer(3000)
used = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat])) for r in C.itertuples()]).geometry().buffer(150)
ndvi_max = fs.select(['pm_NDVI', 'rb_NDVI', 'sm_NDVI']).reduce(ee.Reducer.max())
mask = ndvi_max.lt(0.3).And(H.select('JRC_occ').lt(80))
proj = ee.Projection(CRS)
xy = ee.Image.pixelCoordinates(proj)
block = xy.select('x').divide(5000).floor().multiply(1000).add(xy.select('y').divide(5000).floor()).toInt().rename('block')
img = block.updateMask(mask).clip(belt.difference(used, 10))
fc = img.sample(region=belt, scale=10, projection=proj, numPixels=6000, seed=7, geometries=True, tileScale=8).limit(1500)
pts = [(f['geometry']['coordinates'], f['properties']['block']) for f in fc.getInfo()['features']]
# thin: keep points >= 300 m apart
import math
keep = []
for (lon, lat), b in pts:
    if all(math.hypot((lon - k[0]) * 101000, (lat - k[1]) * 111000) > 300 for k in keep):
        keep.append((lon, lat, b))
    if len(keep) >= 300:
        break
df = pd.DataFrame(keep, columns=['lon', 'lat', 'block_id']).assign(proposed=0, pool='anthro_r2')
df.insert(0, 'site_id', [f'T{i:04d}' for i in range(len(df))])
df.to_csv('work/candidates_r2.csv', index=False)
print(len(seeds), 'seed sites ->', len(df), 'round-2 candidates in', df.block_id.nunique(), 'blocks')
