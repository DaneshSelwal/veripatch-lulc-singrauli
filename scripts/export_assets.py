"""Step 0: materialise the feature stack and helper layers as EE assets (fast reuse)."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from common import *

root = f'projects/{PROJECT}/assets/singrauli_v2'
try:
    ee.data.createAsset({'type': 'FOLDER'}, root)
except Exception as e:
    print('folder:', str(e)[:80])

fs = feature_stack()
wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').rename('WC')
dw = (ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(AOI)
      .filterDate('2024-10-01', '2025-05-31')
      .select(['water', 'trees', 'crops', 'shrub_and_scrub', 'built', 'bare']).mean()
      .multiply(100).rename(['DW_water', 'DW_trees', 'DW_crops', 'DW_shrub', 'DW_built', 'DW_bare']))
occ = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0).rename('JRC_occ')
helpers = ee.Image.cat([wc, dw, occ]).clip(AOI).toByte()

for img, name in [(fs, 'features_2024_25'), (helpers, 'helpers')]:
    t = ee.batch.Export.image.toAsset(image=img, description=f'sg_{name}', assetId=f'{root}/{name}',
                                      region=AOI, scale=SCALE, crs=CRS, maxPixels=1e11,
                                      pyramidingPolicy={'.default': 'mean'})
    t.start()
    print('started', name, t.id)
