"""Attach 5x5-pixel mean NDVI/MNDWI per season to candidates (helps cropland vs fallow, water)."""
import sys, os
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
FEAT = ee.Image(f'projects/{PROJECT}/assets/singrauli_v2/features_2024_25')
df = pd.read_csv(sys.argv[1])
bands = ['pm_NDVI', 'rb_NDVI', 'sm_NDVI', 'rb_MNDWI']
out = []
for k in range(0, len(df), 400):
    d = df.iloc[k:k + 400]
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]).buffer(25).bounds(), {'site_id': r.site_id})
                               for r in d.itertuples()])
    res = FEAT.select(bands).reduceRegions(fc, ee.Reducer.mean(), scale=10, crs=CRS).getInfo()['features']
    out += [{'site_id': f['properties']['site_id'], **{b: f['properties'].get(b) for b in bands}} for f in res]
df = df.drop(columns=[c for c in bands if c in df]).merge(pd.DataFrame(out), on='site_id')
df.to_csv(sys.argv[1], index=False)
print(df[bands].describe().round(2))
