"""Zoom-out step (no model): cut the district into 5 km UTM tiles (= the 5 km CV blocks) and draw each one with a
10x10 grid of 500 m cells (rows A-J top->bottom, cols 0-9 left->right).
  left  : Esri World Imagery (high-res), right: Sentinel-2 rabi true colour (2025 Jan-Mar), district boundary in yellow.
Output: work/overview/<block>.png and work/overview/tiles.csv (block, x0, y0, frac_in_aoi).
"""
import sys, os, io, math, concurrent.futures as cf
import numpy as np, pandas as pd, requests
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
from shapely.geometry import shape, box
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from make_sheets import tile, retry

OUT = 'work/overview'
os.makedirs(OUT, exist_ok=True)
T = 5000
Z = 15                                   # Esri zoom (~4.4 m/px at 24 N)
PS = 560                                 # S2 panel size px (~9 m/px)
FEAT = ee.Image(f'projects/{PROJECT}/assets/singrauli_v2/features_2024_25')
VIS = FEAT.visualize(bands=['rb_B4', 'rb_B3', 'rb_B2'], min=0.02, max=0.22, gamma=1.2)
to_ll = Transformer.from_crs(CRS, 'EPSG:4326', always_xy=True).transform
to_utm = Transformer.from_crs('EPSG:4326', CRS, always_xy=True).transform
FONT = ImageFont.load_default(16)

aoi_ll = shape(AOI.simplify(50).getInfo())
from shapely.ops import transform as sh_tf
aoi = sh_tf(to_utm, aoi_ll)
minx, miny, maxx, maxy = aoi.bounds
rows = []
for bx in range(int(minx // T), int(maxx // T) + 1):
    for by in range(int(miny // T), int(maxy // T) + 1):
        f = box(bx * T, by * T, (bx + 1) * T, (by + 1) * T).intersection(aoi).area / T ** 2
        if f > 0.02:
            rows.append(dict(block=bx * 1000 + by, x0=bx * T, y0=by * T, frac_in_aoi=round(f, 3)))
tiles = pd.DataFrame(rows)
tiles.to_csv(f'{OUT}/tiles.csv', index=False)
print('tiles', len(tiles))


def merc(lon, lat):
    n = 2 ** Z
    return (lon + 180) / 360 * n * 256, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n * 256


def draw_grid(img, to_px, x0, y0):
    d = ImageDraw.Draw(img)
    for i in range(11):
        w = 2 if i in (0, 10) else 1
        d.line([to_px(x0 + i * 500, y0), to_px(x0 + i * 500, y0 + T)], fill=(255, 255, 255), width=w)
        d.line([to_px(x0, y0 + i * 500), to_px(x0 + T, y0 + i * 500)], fill=(255, 255, 255), width=w)
    for r in range(10):
        for c in range(10):
            px, py = to_px(x0 + c * 500 + 25, y0 + T - r * 500 - 25)
            d.text((px, py), f'{"ABCDEFGHIJ"[r]}{c}', fill=(255, 255, 0), font=ImageFont.load_default(11),
                   stroke_width=1, stroke_fill=(0, 0, 0))
    ring = aoi.boundary
    for g in getattr(ring, 'geoms', [ring]):
        pts = [to_px(x, y) for x, y in g.coords]
        d.line(pts, fill=(255, 220, 0), width=2)
    return img


def do(r):
    fn = f'{OUT}/{r.block}.png'
    if os.path.exists(fn):
        return
    x0, y0 = r.x0, r.y0
    # Esri panel: lon/lat bbox of the tile -> mercator pixels
    corners = [to_ll(x0 + a, y0 + b) for a in (0, T) for b in (0, T)]
    mx = [merc(lo, la) for lo, la in corners]
    px0, py0 = int(min(p[0] for p in mx)), int(min(p[1] for p in mx))
    px1, py1 = int(max(p[0] for p in mx)), int(max(p[1] for p in mx))
    es = Image.new('RGB', (px1 - px0, py1 - py0))
    for tx in range(px0 // 256, px1 // 256 + 1):
        for ty in range(py0 // 256, py1 // 256 + 1):
            es.paste(tile(Z, tx, ty), (tx * 256 - px0, ty * 256 - py0))
    es = draw_grid(es, lambda x, y: (lambda m: (m[0] - px0, m[1] - py0))(merc(*to_ll(x, y))), x0, y0)
    # S2 panel in native UTM
    reg = ee.Geometry.Rectangle([x0, y0, x0 + T, y0 + T], ee.Projection(CRS), False)

    def go():
        u = VIS.getThumbURL({'region': reg, 'dimensions': PS, 'crs': CRS, 'format': 'png'})
        return Image.open(io.BytesIO(requests.get(u, timeout=90).content)).convert('RGB').resize((PS, PS))
    s2 = retry(go) or Image.new('RGB', (PS, PS), (90, 90, 90))
    s2 = draw_grid(s2, lambda x, y: ((x - x0) / T * PS, (y0 + T - y) / T * PS), x0, y0)
    H = max(es.height, PS)
    out = Image.new('RGB', (es.width + PS + 10, H + 26), 'white')
    out.paste(es, (0, 26)); out.paste(s2, (es.width + 10, 26))
    lon, lat = to_ll(x0 + T / 2, y0 + T / 2)
    ImageDraw.Draw(out).text((4, 4), f'block {r.block}  centre {lon:.4f},{lat:.4f}  in-district {r.frac_in_aoi:.0%}   '
                                     f'| left: hi-res basemap  | right: S2 rabi 2025   cells 500 m (A0 = top-left)',
                             fill=(0, 0, 0), font=FONT)
    out.save(fn)


if __name__ == '__main__':
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(do, list(tiles.head(lim).itertuples()) if lim else list(tiles.itertuples())))
    print('done')
