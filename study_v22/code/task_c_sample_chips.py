"""V2.2 Task C: Fresh 400-site human-checked sample + Sentinel-2 1 km & Esri hi-res chips (Kaggle CPU, online).

Design (study_v22/PLAN.md):
  - 300 simple random sites (SRS) inside GADM 4.1 Singrauli polygon + 100 extra from 4 strictly disjoint
    index-based rare-class strata (25 each; ZERO classifier output).
  - Every site is >= 310.0 m from ALL 46,624 existing training, val, cal, test, and blind sites.
  - Exact N_valid, stratum pixel counts N_h, composite inclusion probability pi_i, and HT weight saved
    strictly in sites_hidden_meta.json (never shown to the labeller).
  - Renders 5 crisp 320x320 PNGs per site (with thin red 50 m centre box):
      pm_rgb.png, rb_rgb.png, sm_rgb.png, sm_swir.png (native 10 m, 1 km wide from Planetary Computer S2)
      hires.png (~450 m Esri World Imagery z=17)
  - Writes strictly blind sites.json (id, lon, lat, files, indices [centre + 50 m 5x5 median NDVI/MNDWI]),
    sites_hidden_meta.json, and chips_v22.tar.gz.
"""
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["GDAL_HTTP_MULTIRANGE"] = "YES"
os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".tif,.TIF,.tiff,.TIFF"
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
os.environ["GDAL_HTTP_MAX_RETRY"] = "4"
os.environ["GDAL_HTTP_RETRY_DELAY"] = "2"
os.environ["GDAL_HTTP_TIMEOUT"] = "45"

for pkg in ("rasterio", "shapely", "pyproj"):
    if not importlib.util.find_spec(pkg):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", pkg])

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_bounds as tf_from_bounds, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import bounds as win_bounds, from_bounds
from scipy.spatial import cKDTree
from shapely.geometry import Point, shape
from shapely.ops import transform as shp_transform

from v21_common import EXPECTED_FP, load_v2_21x21, log

OUT = Path("/kaggle/working")
CHIPS_DIR = OUT / "chips"
CHIPS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261223
MIN_DIST_M = 310.0
N_SRS = 300
N_PER_STRATUM = 25

# 40 m screening grid (same UTM 44N Singrauli extent as extra-stac)
X0, Y_TOP = 580000.0, 2740000.0
RES40 = 40.0
W40, H40 = 2750, 2875
TF40 = from_origin(X0, Y_TOP, RES40, RES40)
BOUNDS40 = (X0, Y_TOP - H40 * RES40, X0 + W40 * RES40, Y_TOP)
BBOX_WGS84 = [81.75, 23.70, 82.95, 24.80]
MGRS_TILES = ["44QNM", "44QPM", "44RNN", "44RPN"]
KEEP_SCL = np.array([2, 4, 5, 6, 7, 11], dtype=np.uint8)
SEASONS = [
    ("pm", "2024-10-01T00:00:00Z/2024-12-31T23:59:59Z"),
    ("rb", "2025-01-01T00:00:00Z/2025-03-15T23:59:59Z"),
    ("sm", "2025-03-16T00:00:00Z/2025-05-31T23:59:59Z"),
]
CHIP_PX = 320
HALF_CHIP_M = 500.0  # 1 km x 1 km (100x100 px at 10 m)
CHIP_W = 100
UA = {"User-Agent": "Singrauli-LULC-V22-Sampling/1.0"}


class TokenManager:
    def __init__(self, collection, ttl=1500):
        self.collection = collection
        self.ttl = ttl
        self._lock = threading.Lock()
        self._tok = None
        self._ts = 0.0

    def get(self):
        with self._lock:
            if self._tok is None or (time.monotonic() - self._ts) > self.ttl:
                url = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{self.collection}"
                req = urllib.request.Request(url, headers=UA)
                with urllib.request.urlopen(req, timeout=30) as r:
                    self._tok = json.loads(r.read())["token"]
                self._ts = time.monotonic()
            return self._tok


def sign(href, tok):
    return f"{href}{'&' if '?' in href else '?'}{tok}"


def stac_search(dt, max_cloud=25):
    body = {
        "collections": ["sentinel-2-l2a"], "bbox": BBOX_WGS84, "datetime": dt,
        "query": {"eo:cloud_cover": {"lt": max_cloud}}, "limit": 100,
    }
    url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
    items = []
    while url and len(items) < 250:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **UA})
        with urllib.request.urlopen(req, timeout=45) as r:
            d = json.loads(r.read())
        items.extend(d.get("features", []))
        nxt = next((lk for lk in d.get("links", []) if lk.get("rel") == "next"), None)
        if nxt and nxt.get("method") == "POST" and nxt.get("body"):
            url, body = nxt["href"], nxt["body"]
        else:
            break
    return items


def select_dates_per_tile(season_dt, k_per_tile=4):
    items = stac_search(season_dt, max_cloud=25)
    if len(items) < 12:
        items = stac_search(season_dt, max_cloud=40)
    by_tile = defaultdict(list)
    for it in items:
        props = it.get("properties", {})
        t = props.get("s2:mgrs_tile")
        if t in MGRS_TILES:
            by_tile[t].append(it)
    chosen = []
    for t in MGRS_TILES:
        cands = sorted(by_tile[t], key=lambda x: x["properties"].get("eo:cloud_cover", 100))
        picked = []
        for it in cands:
            dt_s = it["properties"]["datetime"][:10]
            if all(abs(int(dt_s[-2:]) - int(p["properties"]["datetime"][8:10])) >= 4 or dt_s[:7] != p["properties"]["datetime"][:7] for p in picked):
                picked.append(it)
            if len(picked) >= k_per_tile:
                break
        if len(picked) < k_per_tile:
            for it in cands:
                if it not in picked:
                    picked.append(it)
                if len(picked) >= k_per_tile:
                    break
        chosen.extend(picked)
    return chosen


def get_singrauli_polygon_utm():
    url = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IND_2.json.zip"
    log("Downloading GADM 4.1 India ADM2...")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        jname = next(n for n in zf.namelist() if n.endswith(".json"))
        gj = json.loads(zf.read(jname))
    hits = []
    for f in gj["features"]:
        p = f.get("properties", {})
        n1 = str(p.get("NAME_1", "")).lower().replace(" ", "")
        n2 = str(p.get("NAME_2", "")).lower().replace(" ", "")
        if n1 == "madhyapradesh" and n2 == "singrauli":
            hits.append(f)
    assert len(hits) == 1, f"Expected 1 Singrauli feature, found {len(hits)}"
    geom_wgs = shape(hits[0]["geometry"])
    to_utm = Transformer.from_crs(4326, 32644, always_xy=True).transform
    geom_utm = shp_transform(to_utm, geom_wgs)
    log(f"GADM41_SINGRAULI area_km2={geom_utm.area / 1e6:.1f}")
    return geom_wgs, geom_utm


def read_overview_40m(url, resamp, dtype=np.float32, nodata=0):
    with rasterio.open(url) as src:
        sb = transform_bounds("EPSG:32644", src.crs, *BOUNDS40, densify_pts=11)
        ix0, iy0 = max(sb[0], src.bounds.left), max(sb[1], src.bounds.bottom)
        ix1, iy1 = min(sb[2], src.bounds.right), min(sb[3], src.bounds.top)
        if ix1 <= ix0 or iy1 <= iy0:
            return None
        win = from_bounds(ix0, iy0, ix1, iy1, src.transform).round_offsets().round_lengths()
        rwin = rasterio.windows.Window(
            max(0, int(win.col_off) - 1), max(0, int(win.row_off) - 1),
            min(src.width, int(win.col_off + win.width) + 1) - max(0, int(win.col_off) - 1),
            min(src.height, int(win.row_off + win.height) + 1) - max(0, int(win.row_off) - 1),
        )
        th = max(1, int(round((iy1 - iy0) / RES40))) + 2
        tw = max(1, int(round((ix1 - ix0) / RES40))) + 2
        os_shape = (min(int(rwin.height), th), min(int(rwin.width), tw))
        arr = src.read(1, window=rwin, out_shape=os_shape, resampling=resamp)
        wb = win_bounds(rwin, src.transform)
        wtf = tf_from_bounds(*wb, arr.shape[1], arr.shape[0])
        dst = np.full((H40, W40), nodata, dtype=dtype)
        reproject(arr, dst, src_transform=wtf, src_crs=src.crs, src_nodata=src.nodata,
                  dst_transform=TF40, dst_crs="EPSG:32644", dst_nodata=nodata, resampling=resamp)
        return dst


def build_season_40m(items, tm):
    tok = tm.get()
    bands = ["B03", "B04", "B08", "B11"]
    stacks = {b: [] for b in bands}

    def fetch_item(it):
        assets = it["assets"]
        scl = read_overview_40m(sign(assets["SCL"]["href"], tok), Resampling.nearest, np.uint8, 0)
        if scl is None:
            return None
        good = np.isin(scl, KEEP_SCL)
        if good.sum() < 500:
            return None
        out = {}
        for b in bands:
            raw = read_overview_40m(sign(assets[b]["href"], tok), Resampling.bilinear, np.float32, np.nan)
            if raw is None:
                return None
            # Handle S2 L2A PB04+ baseline offset (-1000) safely
            val = np.where(good & np.isfinite(raw) & (raw > 0), (raw - 1000.0) / 10000.0, np.nan)
            # Detect older non-offset scenes (unlikely in 2024-25, safe guard)
            if np.nanmedian(raw[good]) < 400 and np.nanmedian(raw[good]) > 0:
                val = np.where(good & np.isfinite(raw) & (raw > 0), raw / 10000.0, np.nan)
            val = np.where((val > -0.05) & (val < 1.2), val, np.nan)
            out[b] = val.astype(np.float32)
        return out

    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(fetch_item, items):
            if res is not None:
                for b in bands:
                    stacks[b].append(res[b])

    med = {}
    with np.errstate(all="ignore"):
        for b in bands:
            st = np.stack(stacks[b], axis=0)
            med[b] = np.nanmedian(st, axis=0).astype(np.float32)
    return med


def safe_nd(a, b):
    out = np.full(a.shape, np.nan, dtype=np.float32)
    den = a + b
    m = np.isfinite(a) & np.isfinite(b) & (np.abs(den) > 1e-4)
    np.divide(a - b, den, out=out, where=m)
    return out


def fetch_site_chip_10m(site_utm_x, site_utm_y, item_list, tm):
    """Fetch native 10 m 100x100 px median patch for one site & one season."""
    tok = tm.get()
    x0, y0 = site_utm_x - HALF_CHIP_M, site_utm_y - HALF_CHIP_M
    x1, y1 = site_utm_x + HALF_CHIP_M, site_utm_y + HALF_CHIP_M
    dst_tf = from_origin(x0, y1, 10.0, 10.0)
    bands = ["B02", "B03", "B04", "B08", "B11"]
    stacks = {b: [] for b in bands}

    for it in item_list:
        assets = it["assets"]
        try:
            with rasterio.open(sign(assets["SCL"]["href"], tok)) as src:
                sb = transform_bounds("EPSG:32644", src.crs, x0, y0, x1, y1, densify_pts=5)
                if sb[2] <= src.bounds.left or sb[0] >= src.bounds.right or sb[3] <= src.bounds.bottom or sb[1] >= src.bounds.top:
                    continue
                win = from_bounds(*sb, src.transform).round_offsets().round_lengths()
                rwin = rasterio.windows.Window(
                    max(0, int(win.col_off) - 1), max(0, int(win.row_off) - 1),
                    min(src.width, int(win.col_off + win.width) + 1) - max(0, int(win.col_off) - 1),
                    min(src.height, int(win.row_off + win.height) + 1) - max(0, int(win.row_off) - 1),
                )
                if rwin.width <= 0 or rwin.height <= 0:
                    continue
                scl_raw = src.read(1, window=rwin)
                scl = np.zeros((CHIP_W, CHIP_W), dtype=np.uint8)
                reproject(scl_raw, scl, src_transform=tf_from_bounds(*win_bounds(rwin, src.transform), scl_raw.shape[1], scl_raw.shape[0]),
                          src_crs=src.crs, dst_transform=dst_tf, dst_crs="EPSG:32644", dst_nodata=0, resampling=Resampling.nearest)
            good = np.isin(scl, KEEP_SCL)
            if good.mean() < 0.25:
                continue
            vals = {}
            for b in bands:
                with rasterio.open(sign(assets[b]["href"], tok)) as src:
                    win = from_bounds(*sb, src.transform).round_offsets().round_lengths()
                    rwin = rasterio.windows.Window(
                        max(0, int(win.col_off) - 1), max(0, int(win.row_off) - 1),
                        min(src.width, int(win.col_off + win.width) + 1) - max(0, int(win.col_off) - 1),
                        min(src.height, int(win.row_off + win.height) + 1) - max(0, int(win.row_off) - 1),
                    )
                    raw = src.read(1, window=rwin).astype(np.float32)
                    dst = np.full((CHIP_W, CHIP_W), np.nan, dtype=np.float32)
                    reproject(raw, dst, src_transform=tf_from_bounds(*win_bounds(rwin, src.transform), raw.shape[1], raw.shape[0]),
                              src_crs=src.crs, src_nodata=0, dst_transform=dst_tf, dst_crs="EPSG:32644", dst_nodata=np.nan, resampling=Resampling.bilinear)
                v = np.where(good & np.isfinite(dst) & (dst > 0), (dst - 1000.0) / 10000.0, np.nan)
                vals[b] = np.clip(v, -0.05, 1.2)
            for b in bands:
                stacks[b].append(vals[b])
        except Exception:
            continue

    med = {}
    with np.errstate(all="ignore"):
        for b in bands:
            if stacks[b]:
                med[b] = np.nanmedian(np.stack(stacks[b], axis=0), axis=0).astype(np.float32)
            else:
                med[b] = np.full((CHIP_W, CHIP_W), np.nan, dtype=np.float32)
    return med


def render_chip_png(arr_hw3, vmin, vmax, gamma, out_path, box_width_m=1000.0, site_m=50.0):
    img = np.clip((np.nan_to_num(arr_hw3, nan=vmin) - vmin) / max(vmax - vmin, 1e-4), 0.0, 1.0)
    if gamma != 1.0:
        img = np.power(img, 1.0 / gamma)
    im = Image.fromarray((img * 255.0).astype(np.uint8), mode="RGB").resize((CHIP_PX, CHIP_PX), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    half = max(3, CHIP_PX * site_m / box_width_m / 2.0)
    c = CHIP_PX / 2.0
    d.rectangle([c - half, c - half, c + half, c + half], outline=(255, 0, 0), width=2)
    im.save(out_path)


def fetch_esri_hires(lon, lat, out_path, z=17, win=380):
    n = 2 ** z
    px = (lon + 180.0) / 360.0 * n * 256.0
    py = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n * 256.0
    x0, y0 = int(px - win / 2.0), int(py - win / 2.0)
    canvas = Image.new("RGB", (win, win), (90, 90, 90))
    for tx in range(x0 // 256, (x0 + win) // 256 + 1):
        for ty in range(y0 // 256, (y0 + win) // 256 + 1):
            u = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{ty}/{tx}"
            for attempt in range(3):
                try:
                    req = urllib.request.Request(u, headers=UA)
                    with urllib.request.urlopen(req, timeout=20) as r:
                        tile_im = Image.open(io.BytesIO(r.read())).convert("RGB")
                    canvas.paste(tile_im, (tx * 256 - x0, ty * 256 - y0))
                    break
                except Exception:
                    time.sleep(1.5 * (attempt + 1))
    width_m = win * (40075016.0 * math.cos(math.radians(lat)) / (n * 256.0))
    im = canvas.resize((CHIP_PX, CHIP_PX), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    half = max(3, CHIP_PX * 50.0 / width_m / 2.0)
    c = CHIP_PX / 2.0
    d.rectangle([c - half, c - half, c + half, c + half], outline=(255, 0, 0), width=2)
    im.save(out_path)


def round_opt(v):
    return None if (v is None or not np.isfinite(v)) else round(float(v), 4)


def main():
    t0 = time.monotonic()
    log("START V2.2 Task C — Fresh 400-site sample & chips (CPU, online)")
    data = load_v2_21x21(Path("/kaggle/input"), load_blind=True)
    existing_xy = np.vstack([data["xy"], data["blind"]["xy"]])
    block_to_role = {}
    for b, r in zip(data["blocks"], data["role"]):
        if int(r) >= 0:
            block_to_role[int(b)] = int(r)
    data["X21"] = None
    data["blind"]["X21"] = None
    tree = cKDTree(existing_xy)
    log(f"EXISTING_COORDS n={len(existing_xy)} unique_active_blocks={len(block_to_role)} fp={EXPECTED_FP[:12]}...")

    _, poly_utm = get_singrauli_polygon_utm()
    inside_cnt = sum(1 for x, y in existing_xy if poly_utm.contains(Point(x, y)))
    log(f"BOUNDARY_CHECK existing sites inside GADM 4.1 Singrauli: {inside_cnt}/{len(existing_xy)} ({100.0 * inside_cnt / len(existing_xy):.2f}%)")

    # Mask district on 40 m grid
    dist_mask = rasterize([(poly_utm, 1)], out_shape=(H40, W40), transform=TF40, fill=0, dtype=np.uint8).astype(bool)
    tm = TokenManager("sentinel-2-l2a")
    season_items = {}
    med40 = {}
    for sk, sdt in SEASONS:
        ts = time.monotonic()
        its = select_dates_per_tile(sdt, k_per_tile=4)
        season_items[sk] = its
        med40[sk] = build_season_40m(its, tm)
        log(f"  40m composite {sk}: {len(its)} scenes ({time.monotonic() - ts:.1f}s)")

    # Compute valid pixels: inside polygon, finite key bands, dist >= 310 m
    rr, cc = np.nonzero(dist_mask)
    xs = X0 + (cc + 0.5) * RES40
    ys = Y_TOP - (rr + 0.5) * RES40
    fin = np.ones(len(rr), dtype=bool)
    for sk in ("pm", "rb", "sm"):
        for b in ("B03", "B04", "B08", "B11"):
            fin &= np.isfinite(med40[sk][b][rr, cc])
    dists, _ = tree.query(np.column_stack([xs, ys]))
    ok = fin & (dists >= MIN_DIST_M)
    v_r, v_c, v_x, v_y, v_d = rr[ok], cc[ok], xs[ok], ys[ok], dists[ok]
    N_valid = int(len(v_r))
    log(f"VALID_40M_PIXELS inside={int(dist_mask.sum())} finite={int(fin.sum())} dist>=310m={N_valid}")

    # Strictly disjoint spectral strata (zero classifier output!)
    pm_mndwi = safe_nd(med40["pm"]["B03"][v_r, v_c], med40["pm"]["B11"][v_r, v_c])
    rb_mndwi = safe_nd(med40["rb"]["B03"][v_r, v_c], med40["rb"]["B11"][v_r, v_c])
    pm_ndvi = safe_nd(med40["pm"]["B08"][v_r, v_c], med40["pm"]["B04"][v_r, v_c])
    rb_ndvi = safe_nd(med40["rb"]["B08"][v_r, v_c], med40["rb"]["B04"][v_r, v_c])
    sm_ndvi = safe_nd(med40["sm"]["B08"][v_r, v_c], med40["sm"]["B04"][v_r, v_c])
    sm_ndbi = safe_nd(med40["sm"]["B11"][v_r, v_c], med40["sm"]["B08"][v_r, v_c])
    sm_b04 = med40["sm"]["B04"][v_r, v_c]
    sm_b11 = med40["sm"]["B11"][v_r, v_c]

    s1 = (rb_mndwi > -0.05) | (pm_mndwi > 0.0)
    s2 = (~s1) & (sm_ndbi > 0.02) & (sm_ndvi < 0.28) & (rb_ndvi < 0.30)
    s3 = (~s1) & (~s2) & (sm_b04 < 0.13) & (sm_ndvi < 0.18) & (rb_ndvi < 0.22)
    s4 = (~s1) & (~s2) & (~s3) & (sm_b11 > 0.24) & (sm_ndvi < 0.16) & (pm_ndvi < 0.22)
    stratum_arr = np.zeros(N_valid, dtype=int)
    stratum_arr[s1] = 1
    stratum_arr[s2] = 2
    stratum_arr[s3] = 3
    stratum_arr[s4] = 4
    s_names = {0: "S0_background", 1: "S1_water_wet", 2: "S2_built_ind", 3: "S3_dark_mine_ash", 4: "S4_bright_bare_ob"}
    N_h = {k: int((stratum_arr == k).sum()) for k in range(5)}
    log("STRATUM_PIXELS", {s_names[k]: N_h[k] for k in range(5)})

    # Draw 300 SRS + 100 rare-stratum sites (25 each from S1..S4)
    rng = np.random.default_rng(SEED)
    srs_idx = rng.choice(N_valid, size=N_SRS, replace=False)
    srs_set = set(srs_idx.tolist())
    extra_idx = []
    n_h_drawn = {}
    for k in (1, 2, 3, 4):
        pool = np.array([i for i in np.flatnonzero(stratum_arr == k) if i not in srs_set], dtype=int)
        take = min(N_PER_STRATUM, len(pool))
        n_h_drawn[k] = take
        if take > 0:
            extra_idx.extend(rng.choice(pool, size=take, replace=False).tolist())
    log("EXTRA_DRAWN", {s_names[k]: n_h_drawn[k] for k in (1, 2, 3, 4)})

    all_picks = [(int(i), "srs") for i in srs_idx] + [(int(i), "rare_stratum") for i in extra_idx]
    rng.shuffle(all_picks)
    to_wgs = Transformer.from_crs(32644, 4326, always_xy=True).transform
    role_names = {0: "train", 1: "validation", 2: "calibration", 3: "test"}

    # Build site coordinate records with sub-pixel jitter verified >= 310 m & inside polygon
    selected = []
    for k, (vi, stream) in enumerate(all_picks):
        sid = f"H{k + 1:04d}"
        cx, cy = float(v_x[vi]), float(v_y[vi])
        jx, jy = cx, cy
        for _ in range(10):
            cand_x = cx + float(rng.uniform(-15.0, 15.0))
            cand_y = cy + float(rng.uniform(-15.0, 15.0))
            d_cand = float(tree.query([cand_x, cand_y])[0])
            if d_cand >= MIN_DIST_M and poly_utm.contains(Point(cand_x, cand_y)):
                jx, jy = cand_x, cand_y
                break
        min_d = float(tree.query([jx, jy])[0])
        assert min_d >= MIN_DIST_M, f"Distance check failed for {sid}: {min_d}"
        lon, lat = to_wgs(jx, jy)
        blk_id = int(jx // 5000) * 1000 + int(jy // 5000)
        b_role = role_names.get(block_to_role.get(blk_id, -1), "new_block")
        st = int(stratum_arr[vi])
        if st == 0:
            pi_i = N_SRS / float(N_valid)
        else:
            p_srs = N_SRS / float(N_valid)
            p_str = n_h_drawn[st] / float(max(N_h[st], 1))
            pi_i = 1.0 - (1.0 - p_srs) * (1.0 - p_str)
        selected.append(dict(
            id=sid, lon=round(float(lon), 6), lat=round(float(lat), 6),
            utm_x=round(jx, 2), utm_y=round(jy, 2), block_id=blk_id, block_role=b_role,
            min_dist_existing_m=round(min_d, 1), stream=stream, stratum=s_names[st],
            inclusion_prob=pi_i, ht_weight=1.0 / pi_i,
        ))
    med40.clear()

    # Fetch native 10 m S2 chips + Esri z=17 hi-res chip for the 400 selected sites
    log(f"FETCHING native 10 m chips + Esri hi-res for {len(selected)} sites...")
    def process_site(s):
        sid = s["id"]
        sx, sy = s["utm_x"], s["utm_y"]
        indices = {"ndvi_center": {}, "mndwi_center": {}, "ndvi_50m": {}, "mndwi_50m": {}}
        for sk in ("pm", "rb", "sm"):
            med = fetch_site_chip_10m(sx, sy, season_items[sk], tm)
            rgb = np.stack([med["B04"], med["B03"], med["B02"]], axis=-1)
            render_chip_png(rgb, 0.02, 0.25, 1.25, CHIPS_DIR / f"{sid}_{sk}_rgb.png", 1000.0, 50.0)
            if sk == "sm":
                swir = np.stack([med["B11"], med["B08"], med["B04"]], axis=-1)
                render_chip_png(swir, 0.02, 0.45, 1.0, CHIPS_DIR / f"{sid}_sm_swir.png", 1000.0, 50.0)
            ndvi = safe_nd(med["B08"], med["B04"])
            mndwi = safe_nd(med["B03"], med["B11"])
            indices["ndvi_center"][sk] = round_opt(float(ndvi[50, 50]))
            indices["mndwi_center"][sk] = round_opt(float(mndwi[50, 50]))
            indices["ndvi_50m"][sk] = round_opt(float(np.nanmedian(ndvi[48:53, 48:53])))
            indices["mndwi_50m"][sk] = round_opt(float(np.nanmedian(mndwi[48:53, 48:53])))
        fetch_esri_hires(s["lon"], s["lat"], CHIPS_DIR / f"{sid}_hires.png")
        return sid, indices

    idx_map = {}
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(process_site, s): s["id"] for s in selected}
        for fu in as_completed(futs):
            sid, idxs = fu.result()
            idx_map[sid] = idxs
            done += 1
            if done % 50 == 0 or done == len(selected):
                log(f"  CHIPS_PROGRESS {done}/{len(selected)} ({time.monotonic() - t0:.1f}s)")

    # Write STRICTLY BLIND sites.json (NO stratum, stream, block_role, or model prediction!)
    public_sites = []
    for s in selected:
        sid = s["id"]
        public_sites.append({
            "id": sid,
            "lon": s["lon"],
            "lat": s["lat"],
            "files": {
                "pm_rgb": f"chips/{sid}_pm_rgb.png",
                "rb_rgb": f"chips/{sid}_rb_rgb.png",
                "sm_rgb": f"chips/{sid}_sm_rgb.png",
                "sm_swir": f"chips/{sid}_sm_swir.png",
                "hires": f"chips/{sid}_hires.png",
            },
            "indices": idx_map[sid],
        })
    (OUT / "sites.json").write_text(json.dumps({"n_sites": len(public_sites), "chip_width_m": 1000, "hires_approx_width_m": 450, "box_m": 50, "sites": public_sites}, indent=2))

    # Separate hidden metadata (NEVER expose to labelling UI!)
    hidden = {
        "seed": SEED,
        "min_dist_existing_m": MIN_DIST_M,
        "split_fingerprint": EXPECTED_FP,
        "boundary_source": "GADM 4.1 IND_2 Singrauli",
        "existing_inside_gadm41_pct": round(100.0 * inside_cnt / len(existing_xy), 2),
        "N_valid_40m": N_valid,
        "stratum_pixels_40m": {s_names[k]: N_h[k] for k in range(5)},
        "n_srs": N_SRS,
        "n_extra_by_stratum": {s_names[k]: n_h_drawn[k] for k in (1, 2, 3, 4)},
        "sites": selected,
    }
    (OUT / "sites_hidden_meta.json").write_text(json.dumps(hidden, indent=2))

    # Pack single archive for fast download
    with tarfile.open(OUT / "chips_v22.tar.gz", "w:gz") as tf:
        tf.add(OUT / "sites.json", arcname="sites.json")
        tf.add(CHIPS_DIR, arcname="chips")
    sz_mb = (OUT / "chips_v22.tar.gz").stat().st_size / 1e6
    log(f"FINISHED task_c_sample_chips | n={len(public_sites)} | tar={sz_mb:.1f} MB | {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
