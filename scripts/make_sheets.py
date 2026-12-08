"""Step 2: build labelling contact sheets. Each site gets 3 panels:
  A  Sentinel-2 rabi true colour, 2.2 km context (zoomed out)
  B  High-res basemap (Esri World Imagery), ~450 m (zoomed in)
  C  Sentinel-2 summer false colour (SWIR-NIR-Red), 1.1 km
Red square = 50 m labelling site. 12 sites per sheet.

usage: python make_sheets.py <candidates.csv> <out_dir> [start] [end]
"""
import sys, os, io, math, requests, concurrent.futures as cf
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(__file__))
from common import *

FEAT = ee.Image(f'projects/{PROJECT}/assets/singrauli_v2/features_2024_25')
P = 220                     # panel size px
CACHE = 'work/tile_cache'
os.makedirs(CACHE, exist_ok=True)
UA = {'User-Agent': 'academic-lulc-labelling/1.0'}
VIS_A = FEAT.visualize(bands=['rb_B4', 'rb_B3', 'rb_B2'], min=0.02, max=0.22, gamma=1.2)
VIS_C = FEAT.visualize(bands=['sm_B11', 'sm_B8', 'sm_B4'], min=0.02, max=0.45)


def retry(fn, tries=5):
    import time
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if i == tries - 1:
                print('FAILED after retries:', str(e)[:100])
                return None
            time.sleep(3 * (i + 1))


def s2_chip(vis, lon, lat, half_m):
    reg = ee.Geometry.Point([lon, lat]).buffer(half_m).bounds()

    def go():
        url = vis.getThumbURL({'region': reg, 'dimensions': P, 'format': 'png'})
        return Image.open(io.BytesIO(requests.get(url, timeout=60).content)).convert('RGB').resize((P, P))
    return retry(go) or Image.new('RGB', (P, P), (90, 90, 90))


def tile(z, x, y):
    f = f'{CACHE}/{z}_{x}_{y}.jpg'
    if not os.path.exists(f):
        u = f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
        def go():
            r = requests.get(u, timeout=30, headers=UA)
            Image.open(io.BytesIO(r.content)).verify()
            return r.content
        c = retry(go)
        if c is None:
            return Image.new('RGB', (256, 256), (90, 90, 90))
        open(f, 'wb').write(c)
    return Image.open(f).convert('RGB')


def hires_chip(lon, lat, z=17, win=380):
    n = 2 ** z
    px = (lon + 180) / 360 * n * 256
    py = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n * 256
    x0, y0 = int(px - win / 2), int(py - win / 2)
    canvas = Image.new('RGB', (win, win))
    for tx in range(x0 // 256, (x0 + win) // 256 + 1):
        for ty in range(y0 // 256, (y0 + win) // 256 + 1):
            canvas.paste(tile(z, tx, ty), (tx * 256 - x0, ty * 256 - y0))
    return canvas.resize((P, P)), win * (40075016 * math.cos(math.radians(lat)) / (n * 256))  # img, width in m


def mark(img, width_m, site_m=50):
    d = ImageDraw.Draw(img)
    s = max(3, P * site_m / width_m / 2)
    c = P / 2
    d.rectangle([c - s, c - s, c + s, c + s], outline=(255, 0, 0), width=2)
    return img


def site_panel(row):
    lon, lat = row.lon, row.lat
    a = mark(s2_chip(VIS_A, lon, lat, 1100), 2200)
    b, wm = hires_chip(lon, lat)
    b = mark(b, wm)
    c = mark(s2_chip(VIS_C, lon, lat, 550), 1100)
    out = Image.new('RGB', (3 * P + 4, P + 18), 'white')
    for i, im in enumerate([a, b, c]):
        out.paste(im, (i * (P + 2), 18))
    nd = lambda v: '--' if v != v else f'{v:.2f}'
    txt = (f'{row.site_id}   NDVI pm {nd(row.pm_NDVI)} | rb {nd(row.rb_NDVI)} | sm {nd(row.sm_NDVI)}'
           f'   MNDWI {nd(row.rb_MNDWI)}')
    ImageDraw.Draw(out).text((3, 2), txt, fill=(0, 0, 0), font=ImageFont.load_default(14))
    return out


def main(csv, out_dir, start=0, end=None):
    df = pd.read_csv(csv).iloc[start:end]
    os.makedirs(out_dir, exist_ok=True)
    rows = list(df.itertuples())
    with cf.ThreadPoolExecutor(8) as ex:
        panels = list(ex.map(site_panel, rows))
    for k in range(0, len(panels), 12):
        chunk = panels[k:k + 12]
        w, h = chunk[0].size
        sheet = Image.new('RGB', (2 * w + 10, 6 * h + 10 * 5), (200, 200, 200))
        for i, p in enumerate(chunk):
            sheet.paste(p, ((i % 2) * (w + 10), (i // 2) * (h + 10)))
        name = f'{out_dir}/sheet_{start + k:04d}.png'
        sheet.save(name)
        print(name, [r.site_id for r in rows[k:k + 12]])


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 0, int(a[4]) if len(a) > 4 else None)
