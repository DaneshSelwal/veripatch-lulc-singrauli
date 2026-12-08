"""Silver-label step A: Random Forest on the gold sites (all 9 core pixels per site, 33 features),
applied to the whole district with per-class probabilities. Exported as an EE asset (uint8, prob*100):
  bands p1..p10 (class probabilities), 'cls' (argmax class), 'pmax'.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *

A = f'projects/{PROJECT}/assets/singrauli_v2'
FEAT = ee.Image(f'{A}/features_2024_25')
bands = FEAT.bandNames().getInfo()
d = np.load('data/site_windows.npz', allow_pickle=True)
X, y = d['X'], d['label'].astype(int)

# training table: 9 core pixels per site, straight from the extracted windows (no extra EE sampling)
feats = []
for i in range(len(y)):
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            v = X[i, 10 + dr, 10 + dc]
            if np.all(np.isfinite(v)):
                feats.append(ee.Feature(None, dict(zip(bands, map(float, v)), cls=int(y[i]))))
fc = ee.FeatureCollection(feats)
print('training pixels', len(feats))

rf = (ee.Classifier.smileRandomForest(numberOfTrees=300, variablesPerSplit=8, minLeafPopulation=2, seed=42)
      .setOutputMode('MULTIPROBABILITY').train(fc, 'cls', bands))
arr = FEAT.classify(rf)                                    # array image, length 10, order = sorted class values
probs = arr.arrayFlatten([[f'p{c}' for c in sorted(set(y.tolist()))]])
pmax = probs.reduce(ee.Reducer.max()).rename('pmax')
cls = arr.arrayArgmax().arrayGet(0).add(1).rename('cls')   # classes are 1..10 contiguous
out = probs.addBands([pmax]).multiply(100).round().addBands(cls).toUint8()

t = ee.batch.Export.image.toAsset(image=out, description='sg_rf_prob', assetId=f'{A}/rf_prob_v1',
                                  region=AOI, scale=SCALE, crs=CRS, maxPixels=1e11,
                                  pyramidingPolicy={'.default': 'mode'})
t.start()
print('started', t.id)
