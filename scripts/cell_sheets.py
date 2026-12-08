"""Zoom-in step for eye-marked 500 m cells. Each cell: hi-res basemap of the cell (z17, ~1.2 m/px) with its 25 sample
points (5x5, 100 m apart, numbered 1-25 row-wise from top-left) + Sentinel-2 rabi and summer SWIR crops of the cell.
12 cells per sheet. Header shows block/cell and the class I marked when zoomed out.
usage: python cell_sheets.py [marks.csv] [out_dir]
"""
import sys, os, io, math, concurrent.futures as cf
import pandas as pd, requests
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from make_sheets import tile, retry

MARKS = sys.argv[1] if len(sys.argv) > 1 else 'work/cell_marks.csv'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'work/cell_sheets'
os.makedirs(OUT, exist_ok=True)
T, Z, PH, PS = 5000, 17, 300, 150
FEAT = ee.Image(f'projects/{PROJECT}/assets/singrauli_v2/features_2024_25')
VIS_R = FEAT.visualize(bands=['rb_B4', 'rb_B3', 'rb_B2'], min=0.02, max=0.22, gamma=1.2)
VIS_S = FEAT.visualize(bands=['sm_B11', 'sm_B8', 'sm_B4'], min=0.02, max=0.45)
to_ll = Transformer.from_crs(CRS, 'EPSG:4326', always_xy=True).transform
SHORT = {1: 'Water', 2: 'Dense forest', 3: 'Open forest/Scrub', 4: 'Cropland', 5: 'Fallow/Barren', 6: 'Settlement',
         7: 'Industrial', 8: 'Active mining', 9: 'OB dump', 10: 'Fly-ash pond'}


def cell_geom(block, cell):
    bx, by = divmod(int(block), 1000)
    r, c = 'ABCDEFGHIJ'.index(cell[0]), int(cell[1])
    x0, ytop = bx * T + c * 500, by * T + T - r * 500
    pts = [(x0 + 50 + 100 * i, ytop - 50 - 100 * j) for j in range(5) for i in range(5)]
    return x0, ytop, pts


def merc(lon, lat):
    n = 2 ** Z
    return (lon + 180) / 360 * n * 256, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n * 256


def panel(m):
    x0, ytop, pts = cell_geom(m.block, m.cell)
    cs = [merc(*to_ll(x, y)) for x in (x0, x0 + 500) for y in (ytop - 500, ytop)]
    px0, py0 = int(min(p[0] for p in cs)), int(min(p[1] for p in cs))
    px1, py1 = int(max(p[0] for p in cs)), int(max(p[1] for p in cs))
    es = Image.new('RGB', (px1 - px0, py1 - py0))
    for tx in range(px0 // 256, px1 // 256 + 1):
        for ty in range(py0 // 256, py1 // 256 + 1):
            es.paste(tile(Z, tx, ty), (tx * 256 - px0, ty * 256 - py0))
    sx, sy = PH / es.width, PH / es.height
    es = es.resize((PH, PH))
    d = ImageDraw.Draw(es)
    f = ImageFont.load_default(10)
    for k, (x, y) in enumerate(pts):
        mx, my = merc(*to_ll(x, y))
        u, v = (mx - px0) * sx, (my - py0) * sy
        d.ellipse([u - 3, v - 3, u + 3, v + 3], outline=(255, 0, 0), width=2)
        d.text((u + 4, v - 6), str(k + 1), fill=(255, 255, 0), font=f, stroke_width=1, stroke_fill=(0, 0, 0))
    reg = ee.Geometry.Rectangle([x0 - 100, ytop - 600, x0 + 600, ytop + 100], ee.Projection(CRS), False)

    def s2(vis):
        def go():
            u = vis.getThumbURL({'region': reg, 'dimensions': PS, 'crs': CRS, 'format': 'png'})
            return Image.open(io.BytesIO(requests.get(u, timeout=60).content)).convert('RGB').resize((PS, PS))
        im = retry(go) or Image.new('RGB', (PS, PS), (90, 90, 90))
        b = PS * 100 / 700
        ImageDraw.Draw(im).rectangle([b, b, PS - b, PS - b], outline=(255, 0, 0), width=1)
        return im
    def nd():
        return FEAT.select(['pm_NDVI', 'rb_NDVI', 'sm_NDVI', 'rb_MNDWI']).reduceRegion(
            ee.Reducer.mean(), ee.Geometry.Rectangle([x0, ytop - 500, x0 + 500, ytop], ee.Projection(CRS), False),
            10).getInfo()
    v = retry(nd) or {}
    g = lambda k: f"{v[k]:.2f}" if v.get(k) is not None else '?'
    out = Image.new('RGB', (PH + PS + 4, PH + 18), 'white')
    out.paste(es, (0, 18)); out.paste(s2(VIS_R), (PH + 4, 18)); out.paste(s2(VIS_S), (PH + 4, 18 + PS))
    ImageDraw.Draw(out).text((2, 2), f'{m.block} {m.cell} {SHORT[int(m.label)]} | NDVI kh {g("pm_NDVI")} rb {g("rb_NDVI")} sm {g("sm_NDVI")} MNDWI {g("rb_MNDWI")}', fill=(0, 0, 0),
                             font=ImageFont.load_default(11))
    return out


def sheet(args):
    k, grp = args
    fn = f'{OUT}/cells_{k:04d}.png'
    if os.path.exists(fn):
        return
    ims = [panel(m) for m in grp.itertuples()]
    W, H = ims[0].size
    S = Image.new('RGB', (4 * W + 30, 3 * H + 20), (200, 200, 200))
    for i, im in enumerate(ims):
        S.paste(im, ((i % 4) * (W + 10), (i // 4) * (H + 10)))
    S.save(fn)


if __name__ == '__main__':
    M = pd.read_csv(MARKS)
    M = M[M.label > 0].reset_index(drop=True)
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    jobs = [(k, M.iloc[k:k + 12]) for k in range(start, len(M), 12)]
    with cf.ThreadPoolExecutor(6) as ex:
        list(ex.map(sheet, jobs))
    print('sheets', len(jobs))
