"""Human-viewable copy of the labelled dataset (for the Kaggle dataset page).
  images/<class>/<site_id>.png  : 3 Sentinel-2 panels (rabi true colour 2.2 km | rabi true colour 21x21 patch |
                                   summer SWIR-NIR-Red 1.1 km), red box = 50 m labelled site
  patches_tif/<site_id>.tif     : 21x21x33 float32 GeoTIFF, EPSG:32644, 10 m, named bands
  labels.csv                    : one row per labelled site
"""
import sys, os, io, re, concurrent.futures as cf
import numpy as np, pandas as pd, requests, rasterio
from rasterio.transform import Affine
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(__file__))
from common import *

OUT = 'kaggle/dataset'
W, P = 21, 260
FEAT = ee.Image(f'projects/{PROJECT}/assets/singrauli_v2/features_2024_25')
crs, (sx, _, x0, _, sy, y0) = (lambda p: (p['crs'], p['transform']))(FEAT.projection().getInfo())
VIS_A = FEAT.visualize(bands=['rb_B4', 'rb_B3', 'rb_B2'], min=0.02, max=0.22, gamma=1.2)
VIS_C = FEAT.visualize(bands=['sm_B11', 'sm_B8', 'sm_B4'], min=0.02, max=0.45)

d = np.load('data/site_windows.npz', allow_pickle=True)
bands = list(d['bands'])
S = pd.DataFrame({k: d[k] for k in ['site_id', 'label', 'conf', 'block_id', 'lon', 'lat', 'note']})
S['class_name'] = S.label.map(CLASSES)
slug = lambda s: re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_')

# pixel grid position of each window (same arithmetic as extract_patches.py)
pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat])) for r in S.itertuples()])
xy = pts.map(lambda f: f.set('xy', f.geometry().transform(crs, 1).coordinates())).aggregate_array('xy').getInfo()
S['col0'] = [int((x - x0) // sx) - W // 2 for x, _ in xy]
S['row0'] = [int((y - y0) // sy) - W // 2 for _, y in xy]


def chip(vis, lon, lat, half):
    reg = ee.Geometry.Point([lon, lat]).buffer(half).bounds()
    for _ in range(5):
        try:
            u = vis.getThumbURL({'region': reg, 'dimensions': P, 'format': 'png'})
            return Image.open(io.BytesIO(requests.get(u, timeout=60).content)).convert('RGB').resize((P, P))
        except Exception:
            pass
    return Image.new('RGB', (P, P), (90, 90, 90))


def box(img, width_m):
    s = max(3, P * 50 / width_m / 2); c = P / 2
    ImageDraw.Draw(img).rectangle([c - s, c - s, c + s, c + s], outline=(255, 0, 0), width=2)
    return img


def patch_rgb(i):
    x = d['X'][i][..., [bands.index('rb_B4'), bands.index('rb_B3'), bands.index('rb_B2')]]
    x = np.clip((np.nan_to_num(x) - 0.02) / 0.20, 0, 1) ** (1 / 1.2)
    return box(Image.fromarray((x * 255).astype(np.uint8)).resize((P, P), Image.NEAREST), W * 10)


def do(i):
    r = S.iloc[i]
    a, c = box(chip(VIS_A, r.lon, r.lat, 1100), 2200), box(chip(VIS_C, r.lon, r.lat, 550), 1100)
    out = Image.new('RGB', (3 * P + 8, P + 22), 'white')
    for k, im in enumerate([a, patch_rgb(i), c]):
        out.paste(im, (k * (P + 4), 22))
    ImageDraw.Draw(out).text((4, 3), f'{r.site_id} | {r.class_name} | conf {r.conf} | '
                                     f'S2 rabi 2.2 km  |  21x21 patch  |  S2 summer SWIR 1.1 km',
                             fill=(0, 0, 0), font=ImageFont.load_default(13))
    img_path = f'images/{r.label:02d}_{slug(r.class_name)}/{r.site_id}.png'
    os.makedirs(os.path.dirname(f'{OUT}/{img_path}'), exist_ok=True)
    out.save(f'{OUT}/{img_path}')
    tif_path = f'patches_tif/{r.site_id}.tif'
    tr = Affine(sx, 0, x0 + r.col0 * sx, 0, sy, y0 + r.row0 * sy)
    with rasterio.open(f'{OUT}/{tif_path}', 'w', driver='GTiff', width=W, height=W, count=len(bands),
                       dtype='float32', crs=crs, transform=tr, nodata=np.nan, compress='deflate') as dst:
        dst.write(np.moveaxis(d['X'][i], -1, 0))
        dst.descriptions = tuple(bands)
        dst.update_tags(site_id=r.site_id, label=int(r.label), class_name=r.class_name, conf=int(r.conf))
    return img_path, tif_path


os.makedirs(f'{OUT}/patches_tif', exist_ok=True)
with cf.ThreadPoolExecutor(12) as ex:
    paths = list(ex.map(do, range(len(S))))
S['image'], S['geotiff'] = zip(*paths)
S.drop(columns=['col0', 'row0']).rename(columns={'label': 'class_id'})[
    ['site_id', 'class_id', 'class_name', 'conf', 'block_id', 'lon', 'lat', 'note', 'image', 'geotiff']
].to_csv(f'{OUT}/labels.csv', index=False)
print('done', len(S), 'sites')
