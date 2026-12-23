"""V2.2 Task C Final Package: Fix 43% orbit-sliver coverage gap (>=98%), two-region proportional SRS,
redo kept sites with >1% panel no-data, and emit single 1440x960 JPEG sheets (<60 MB).

Inputs (attached via kernel_sources):
  - daneshselwal/singrauli-v22-c-sample-chips (sites.json, sites_hidden_meta.json, chips/*.png or chips_v22.tar.gz)
  - daneshselwal/singrauli-lulc-v2-sites (exact V2 split & 46,624 existing site coords)

Outputs:
  - sites.json (STRICTLY BLIND: id, lon, lat, file, missing_panels, indices — NO strata/region/stream/weights)
  - sites_hidden_meta.json (regional N_R1/N_R2, inclusion_prob, ht_weight, panel_nodata_frac, redo flags)
  - chips/{ID}.jpg (1440x960 JPEG q=85 of 480 px panels: top hires|rb_rgb|pm_rgb, bottom sm_rgb|sm_swir|blank)
  - chips_v22_final.tar.gz (sites.json + chips/*.jpg, asserted < 60 MB)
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
os.environ["GDAL_HTTP_MULTIPLEX"] = "YES"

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

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
CHIPS_DIR = OUT / "chips"
CHIPS_DIR.mkdir(parents=True, exist_ok=True)
V1_TMP = Path("/tmp/v1_chips")

SEED = 20261224
MIN_DIST_M = 310.0
TARGET_SRS = 300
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
HALF_CHIP_M = 500.0
CHIP_W = 100
PANEL_PX = 480
S2_BANDS = ["B02", "B03", "B04", "B08", "B11"]
PANEL_NAMES = ["pm_rgb", "rb_rgb", "sm_rgb", "sm_swir", "hires"]
WATER_RULE = "Water means the 50 m box is mostly open water in at least 2 of the 3 seasons; otherwise use what covers most of the box."
UA = {"User-Agent": "Singrauli-LULC-V22-FinalPkg/3.0"}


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


def find_v1_file(name):
    hits = [p for p in ROOT.rglob(name) if "v22-c-sample-chips" in str(p)]
    if hits:
        return hits[0]
    hits = [p for p in ROOT.rglob(name)]
    assert len(hits) >= 1, f"Missing {name} under {ROOT}"
    return hits[0]


def prepare_v1_chip_lookup():
    """Locate flat v1 PNG chips directly under /kaggle/input, or extract from chips_v22.tar.gz."""
    flat = {}
    for p in ROOT.rglob("H*.png"):
        if "v22-c-sample-chips" in str(p):
            flat[p.name] = p
    if len(flat) >= 2000:
        log(f"V1_CHIPS_FLAT found {len(flat)} PNGs")
        return flat
    tar_path = find_v1_file("chips_v22.tar.gz")
    log(f"V1_CHIPS extracting from {tar_path} ...")
    V1_TMP.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(V1_TMP)
    for p in V1_TMP.rglob("H*.png"):
        flat[p.name] = p
    log(f"V1_CHIPS_EXTRACTED {len(flat)} PNGs")
    assert len(flat) >= 2000, f"Expected >=2000 v1 PNGs, got {len(flat)}"
    return flat


def stac_search(dt, max_cloud=30):
    body = {
        "collections": ["sentinel-2-l2a"], "bbox": BBOX_WGS84, "datetime": dt,
        "query": {"eo:cloud_cover": {"lt": max_cloud}}, "limit": 200,
    }
    url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
    items = []
    while url and len(items) < 400:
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


def pick_spaced(cands, k):
    cands = sorted(cands, key=lambda x: (x["properties"].get("eo:cloud_cover", 100), x["properties"].get("s2:nodata_pixel_percentage", 100)))
    picked = []
    for it in cands:
        dt_s = it["properties"]["datetime"][:10]
        if all(abs(int(dt_s[-2:]) - int(p["properties"]["datetime"][8:10])) >= 4 or dt_s[:7] != p["properties"]["datetime"][:7] for p in picked):
            picked.append(it)
        if len(picked) >= k:
            break
    if len(picked) < k:
        for it in cands:
            if it not in picked:
                picked.append(it)
            if len(picked) >= k:
                break
    return picked


def select_dates_v1(items_raw, k_per_tile=4):
    """Replicate v1 scene selection EXACTLY (cloud-only sort, no nodata filter)."""
    items = [it for it in items_raw if it["properties"].get("eo:cloud_cover", 100) < 25]
    if len(items) < 12:
        items = [it for it in items_raw if it["properties"].get("eo:cloud_cover", 100) < 40]
    by_tile = defaultdict(list)
    for it in items:
        t = it.get("properties", {}).get("s2:mgrs_tile")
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


def select_dates_full(items_raw):
    """Fixed selection: 4 full-tile (<20% nodata) + 2 complementary-orbit scenes per MGRS tile (24/season)."""
    by_tile = defaultdict(list)
    for it in items_raw:
        t = it.get("properties", {}).get("s2:mgrs_tile")
        if t in MGRS_TILES:
            by_tile[t].append(it)
    chosen = []
    for t in MGRS_TILES:
        cands = by_tile[t]
        primary = [it for it in cands if it["properties"].get("s2:nodata_pixel_percentage", 100) < 20.0]
        if len(primary) < 4:
            primary = [it for it in cands if it["properties"].get("s2:nodata_pixel_percentage", 100) < 35.0]
        p4 = pick_spaced(primary, 4)
        p_orbs = {it["properties"].get("sat:relative_orbit") for it in p4}
        comp_pool = [it for it in cands if it["properties"].get("sat:relative_orbit") not in p_orbs and it not in p4]
        if not comp_pool:
            comp_pool = [it for it in cands if it not in p4]
        c2 = pick_spaced(comp_pool, 2)
        chosen.extend(p4 + c2)
    return chosen


def get_singrauli_polygon_utm():
    url = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IND_2.json.zip"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        jname = next(n for n in zf.namelist() if n.endswith(".json"))
        gj = json.loads(zf.read(jname))
    hits = [
        f for f in gj["features"]
        if str(f.get("properties", {}).get("NAME_1", "")).lower().replace(" ", "") == "madhyapradesh"
        and str(f.get("properties", {}).get("NAME_2", "")).lower().replace(" ", "") == "singrauli"
    ]
    assert len(hits) == 1
    geom_utm = shp_transform(Transformer.from_crs(4326, 32644, always_xy=True).transform, shape(hits[0]["geometry"]))
    log(f"GADM41_SINGRAULI area_km2={geom_utm.area / 1e6:.1f}")
    return geom_utm


def read_overview_40m(url, resamp, dtype=np.float32, nodata=0):
    with rasterio.open(url) as src:
        sb = transform_bounds("EPSG:32644", src.crs, *BOUNDS40, densify_pts=11)
        ix0, iy0 = max(sb[0], src.bounds.left), max(sb[1], src.bounds.bottom)
        ix1, iy1 = min(sb[2], src.bounds.right), min(sb[3], src.bounds.top)
        if ix1 <= ix0 or iy1 <= iy0:
            return None
        win = from_bounds(ix0, iy0, ix1, iy1, src.transform).round_offsets().round_lengths()
        c0, r0 = max(0, int(win.col_off) - 1), max(0, int(win.row_off) - 1)
        c1, r1 = min(src.width, int(win.col_off + win.width) + 1), min(src.height, int(win.row_off + win.height) + 1)
        if c1 <= c0 or r1 <= r0:
            return None
        rwin = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        th = max(1, int(round((iy1 - iy0) / RES40))) + 2
        tw = max(1, int(round((ix1 - ix0) / RES40))) + 2
        arr = src.read(1, window=rwin, out_shape=(min(int(rwin.height), th), min(int(rwin.width), tw)), resampling=resamp)
        wtf = tf_from_bounds(*win_bounds(rwin, src.transform), arr.shape[1], arr.shape[0])
        dst = np.full((H40, W40), nodata, dtype=dtype)
        reproject(arr, dst, src_transform=wtf, src_crs=src.crs, src_nodata=src.nodata,
                  dst_transform=TF40, dst_crs="EPSG:32644", dst_nodata=nodata, resampling=resamp)
        return dst


def scene_valid_mask_40m(it, tok):
    """Exact boolean 40 m valid mask matching v1 build_season_40m criteria."""
    try:
        assets = it["assets"]
        scl = read_overview_40m(sign(assets["SCL"]["href"], tok), Resampling.nearest, np.uint8, 0)
        if scl is None:
            return None
        good = np.isin(scl, KEEP_SCL)
        if good.sum() < 500:
            return None
        for b in ("B03", "B04", "B08", "B11"):
            raw = read_overview_40m(sign(assets[b]["href"], tok), Resampling.bilinear, np.float32, np.nan)
            if raw is None:
                return None
            val = np.where(good & np.isfinite(raw) & (raw > 0), (raw - 1000.0) / 10000.0, np.nan)
            if np.nanmedian(raw[good]) < 400 and np.nanmedian(raw[good]) > 0:
                val = np.where(good & np.isfinite(raw) & (raw > 0), raw / 10000.0, np.nan)
            good &= np.isfinite(val) & (val > -0.05) & (val < 1.2)
        return good
    except Exception:
        return None


def safe_nd(a, b):
    out = np.full(a.shape, np.nan, dtype=np.float32)
    den = a + b
    m = np.isfinite(a) & np.isfinite(b) & (np.abs(den) > 1e-4)
    np.divide(a - b, den, out=out, where=m)
    return out


def round_opt(v):
    return None if (v is None or not np.isfinite(v)) else round(float(v), 4)


def extract_scene_patches(it, site_list, tok):
    """Open each band of ONE scene ONCE and pull all overlapping 100x100 site windows."""
    assets = it["assets"]
    hits = {}
    try:
        with rasterio.open(sign(assets["SCL"]["href"], tok)) as scl_src:
            ov = []
            for idx, s in enumerate(site_list):
                x0, y0 = s["utm_x"] - HALF_CHIP_M, s["utm_y"] - HALF_CHIP_M
                x1, y1 = s["utm_x"] + HALF_CHIP_M, s["utm_y"] + HALF_CHIP_M
                sb = transform_bounds("EPSG:32644", scl_src.crs, x0, y0, x1, y1, densify_pts=3)
                if sb[2] <= scl_src.bounds.left or sb[0] >= scl_src.bounds.right or sb[3] <= scl_src.bounds.bottom or sb[1] >= scl_src.bounds.top:
                    continue
                win = from_bounds(*sb, scl_src.transform).round_offsets().round_lengths()
                c0, r0 = max(0, int(win.col_off) - 1), max(0, int(win.row_off) - 1)
                c1, r1 = min(scl_src.width, int(win.col_off + win.width) + 1), min(scl_src.height, int(win.row_off + win.height) + 1)
                if c1 <= c0 or r1 <= r0:
                    continue
                rwin = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
                scl_raw = scl_src.read(1, window=rwin)
                dst_tf = from_origin(x0, y1, 10.0, 10.0)
                scl = np.zeros((CHIP_W, CHIP_W), dtype=np.uint8)
                reproject(scl_raw, scl, src_transform=tf_from_bounds(*win_bounds(rwin, scl_src.transform), scl_raw.shape[1], scl_raw.shape[0]),
                          src_crs=scl_src.crs, dst_transform=dst_tf, dst_crs="EPSG:32644", dst_nodata=0, resampling=Resampling.nearest)
                good = np.isin(scl, KEEP_SCL)
                if good.mean() >= 0.05:  # Allow partial edge fills to contribute to median!
                    ov.append((idx, sb, dst_tf, good))
        if not ov:
            return hits
        bdata = {idx: {} for idx, _, _, _ in ov}
        for b in S2_BANDS:
            with rasterio.open(sign(assets[b]["href"], tok)) as bsrc:
                for idx, sb, dst_tf, good in ov:
                    win = from_bounds(*sb, bsrc.transform).round_offsets().round_lengths()
                    c0, r0 = max(0, int(win.col_off) - 1), max(0, int(win.row_off) - 1)
                    c1, r1 = min(bsrc.width, int(win.col_off + win.width) + 1), min(bsrc.height, int(win.row_off + win.height) + 1)
                    if c1 <= c0 or r1 <= r0:
                        continue
                    rwin = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
                    raw = bsrc.read(1, window=rwin).astype(np.float32)
                    dst = np.full((CHIP_W, CHIP_W), np.nan, dtype=np.float32)
                    reproject(raw, dst, src_transform=tf_from_bounds(*win_bounds(rwin, bsrc.transform), raw.shape[1], raw.shape[0]),
                              src_crs=bsrc.crs, src_nodata=0, dst_transform=dst_tf, dst_crs="EPSG:32644", dst_nodata=np.nan, resampling=Resampling.bilinear)
                    v = np.where(good & np.isfinite(dst) & (dst > 0), (dst - 1000.0) / 10000.0, np.nan)
                    bdata[idx][b] = np.clip(v, -0.05, 1.2).astype(np.float16)
        for idx, bd in bdata.items():
            if len(bd) == len(S2_BANDS):
                hits[idx] = bd
    except Exception as exc:
        log(f"    WARN scene {it.get('id', '?')}: {type(exc).__name__}: {str(exc)[:80]}")
    return hits


def render_panel_480(arr_hw3, vmin, vmax, gamma, box_width_m=1000.0, site_m=50.0):
    img = np.clip((np.nan_to_num(arr_hw3, nan=vmin) - vmin) / max(vmax - vmin, 1e-4), 0.0, 1.0)
    if gamma != 1.0:
        img = np.power(img, 1.0 / gamma)
    im = Image.fromarray((img * 255.0).astype(np.uint8), mode="RGB").resize((PANEL_PX, PANEL_PX), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    half = max(4, PANEL_PX * site_m / box_width_m / 2.0)
    c = PANEL_PX / 2.0
    d.rectangle([c - half, c - half, c + half, c + half], outline=(255, 0, 0), width=3)
    return im


def fetch_esri_hires_480(lon, lat, z=17, win=380):
    n = 2 ** z
    px = (lon + 180.0) / 360.0 * n * 256.0
    py = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n * 256.0
    x0, y0 = int(px - win / 2.0), int(py - win / 2.0)
    canvas = Image.new("RGB", (win, win), (90, 90, 90))
    ok_all = True
    for tx in range(x0 // 256, (x0 + win) // 256 + 1):
        for ty in range(y0 // 256, (y0 + win) // 256 + 1):
            u = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{ty}/{tx}"
            got = False
            for attempt in range(3):
                try:
                    req = urllib.request.Request(u, headers=UA)
                    with urllib.request.urlopen(req, timeout=20) as r:
                        canvas.paste(Image.open(io.BytesIO(r.read())).convert("RGB"), (tx * 256 - x0, ty * 256 - y0))
                    got = True
                    break
                except Exception:
                    time.sleep(1.5 * (attempt + 1))
            if not got:
                ok_all = False
    width_m = win * (40075016.0 * math.cos(math.radians(lat)) / (n * 256.0))
    im = canvas.resize((PANEL_PX, PANEL_PX), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    half = max(4, PANEL_PX * 50.0 / width_m / 2.0)
    c = PANEL_PX / 2.0
    d.rectangle([c - half, c - half, c + half, c + half], outline=(255, 0, 0), width=3)
    return im, ok_all


def panel_black_frac(im):
    arr = np.asarray(im, dtype=np.uint8)
    return float(((arr[:, :, 0] <= 2) & (arr[:, :, 1] <= 2) & (arr[:, :, 2] <= 2)).mean())


def panel_gray90_frac(im):
    arr = np.asarray(im, dtype=np.uint8)
    return float(((arr[:, :, 0] == 90) & (arr[:, :, 1] == 90) & (arr[:, :, 2] == 90)).mean())


def stitch_sheet_1440x960(panels, missing_set, out_path, quality=85):
    """Top row: hires | rb_rgb | pm_rgb. Bottom row: sm_rgb | sm_swir | blank. Zero text."""
    sheet = Image.new("RGB", (1440, 960), (245, 245, 245))
    layout = [
        ("hires", 0, 0), ("rb_rgb", 480, 0), ("pm_rgb", 960, 0),
        ("sm_rgb", 0, 480), ("sm_swir", 480, 480),
    ]
    for name, px, py in layout:
        if name in missing_set or panels.get(name) is None:
            sheet.paste(Image.new("RGB", (480, 480), (210, 210, 210)), (px, py))
        else:
            sheet.paste(panels[name], (px, py))
    sheet.save(out_path, format="JPEG", quality=quality, optimize=True)


def main():
    t0 = time.monotonic()
    log("START V2.2 Task C Final Package (coverage >=98%, two-region SRS, >1% nodata redo, 1440x960 JPEG)")

    v1_sites_doc = json.loads(find_v1_file("sites.json").read_text())
    v1_hidden = json.loads(find_v1_file("sites_hidden_meta.json").read_text())
    v1_chip_paths = prepare_v1_chip_lookup()
    v1_idx_by_id = {s["id"]: s["indices"] for s in v1_sites_doc["sites"]}
    v1_meta_by_id = {s["id"]: s for s in v1_hidden["sites"]}
    log(f"V1_LOADED n_sites={len(v1_meta_by_id)} N_valid_40m={v1_hidden['N_valid_40m']}")

    data = load_v2_21x21(ROOT, load_blind=True)
    existing_xy = np.vstack([data["xy"], data["blind"]["xy"]])
    block_to_role = {int(b): int(r) for b, r in zip(data["blocks"], data["role"]) if int(r) >= 0}
    data["X21"] = None
    data["blind"]["X21"] = None
    tree = cKDTree(existing_xy)
    poly_utm = get_singrauli_polygon_utm()
    dist_mask = rasterize([(poly_utm, 1)], out_shape=(H40, W40), transform=TF40, fill=0, dtype=np.uint8).astype(bool)
    inside_tot = int(dist_mask.sum())

    # Search STAC once per season & reconstruct R1 (v1 exact) + R2 (fixed >=98% full)
    tm = TokenManager("sentinel-2-l2a")
    finite_v1 = dist_mask.copy()
    finite_full = dist_mask.copy()
    full_items = {}
    for sk, sdt in SEASONS:
        ts = time.monotonic()
        raw_items = stac_search(sdt, max_cloud=30)
        it_v1 = select_dates_v1(raw_items, k_per_tile=4)
        it_full = select_dates_full(raw_items)
        full_items[sk] = it_full
        id_v1 = {it["id"] for it in it_v1}
        id_full = {it["id"] for it in it_full}
        union_map = {it["id"]: it for it in it_v1 + it_full}
        tok = tm.get()
        cov_v1 = np.zeros((H40, W40), dtype=bool)
        cov_full = np.zeros((H40, W40), dtype=bool)
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(scene_valid_mask_40m, it, tok): sid for sid, it in union_map.items()}
            for fu in as_completed(futs):
                sid = futs[fu]
                m = fu.result()
                if m is not None:
                    if sid in id_v1:
                        cov_v1 |= m
                    if sid in id_full:
                        cov_full |= m
        finite_v1 &= cov_v1
        finite_full &= cov_full
        log(f"  40m {sk}: v1={len(it_v1)} full={len(it_full)} | cov_v1={100*cov_v1[dist_mask].mean():.2f}% cov_full={100*cov_full[dist_mask].mean():.2f}% ({time.monotonic()-ts:.1f}s)")

    cov_v1_pct = 100.0 * finite_v1[dist_mask].mean()
    cov_full_pct = 100.0 * finite_full[dist_mask].mean()
    log(f"COVERAGE_SUMMARY inside={inside_tot} | finite_v1={int(finite_v1.sum())} ({cov_v1_pct:.2f}%) | finite_full={int(finite_full.sum())} ({cov_full_pct:.2f}%)")
    assert cov_full_pct >= 98.0, f"Fixed composite coverage {cov_full_pct:.2f}% < 98.0%!"

    # Distance mask (>=310 m from all 46,624 existing coords)
    rr, cc = np.nonzero(dist_mask)
    xs = X0 + (cc + 0.5) * RES40
    ys = Y_TOP - (rr + 0.5) * RES40
    d_all, _ = tree.query(np.column_stack([xs, ys]))
    ok_dist = np.zeros((H40, W40), dtype=bool)
    ok_dist[rr, cc] = d_all >= MIN_DIST_M

    R1_mask = finite_v1 & ok_dist
    R2_mask = finite_full & ok_dist & (~R1_mask)
    N_R1, N_R2 = int(R1_mask.sum()), int(R2_mask.sum())
    N_tot = N_R1 + N_R2
    n_srs_R1 = int(round(TARGET_SRS * N_R1 / float(N_tot)))
    n_srs_R2 = TARGET_SRS - n_srs_R1
    log(f"TWO_REGION N_R1={N_R1} (diff_vs_v1={N_R1 - v1_hidden['N_valid_40m']}) N_R2={N_R2} N_tot={N_tot} | alloc n_srs_R1={n_srs_R1} n_srs_R2={n_srs_R2}")
    assert abs(N_R1 - v1_hidden["N_valid_40m"]) <= max(50, int(0.002 * v1_hidden["N_valid_40m"])), f"R1 reconstruction drift too large: {N_R1} vs {v1_hidden['N_valid_40m']}"

    # Subsample existing 300 SRS + keep ALL 100 rare-stratum extras (keeping exact IDs)
    rng = np.random.default_rng(SEED)
    v1_srs = sorted([s for s in v1_hidden["sites"] if s["stream"] == "srs"], key=lambda x: x["id"])
    v1_extra = sorted([s for s in v1_hidden["sites"] if s["stream"] == "rare_stratum"], key=lambda x: x["id"])
    assert len(v1_srs) == 300 and len(v1_extra) == 100
    keep_idx = sorted(rng.choice(len(v1_srs), size=n_srs_R1, replace=False).tolist())
    kept_srs = [v1_srs[i] for i in keep_idx]
    kept_all = kept_srs + v1_extra

    # Exact regional inclusion probabilities for R1 (exact accounting of v1 300 SRS draw into each stratum!)
    n_srs300_by_h = defaultdict(int)
    for s in v1_srs:
        n_srs300_by_h[s["stratum"]] += 1
    N_h_v1 = v1_hidden["stratum_pixels_40m"]
    n_ext_v1 = v1_hidden["n_extra_by_stratum"]
    N_v1_tot = float(v1_hidden["N_valid_40m"])

    kept_records = []
    for s in kept_all:
        rec = dict(s)
        rec["region"] = "R1_covered"
        st = s["stratum"]
        p_srs_R1 = n_srs_R1 / float(N_R1)
        if st == "S0_background":
            pi_i = p_srs_R1
        else:
            pool_h = max(N_h_v1[st] - n_srs300_by_h[st], 1)
            pi_i = p_srs_R1 + ((N_v1_tot - 300.0) / N_v1_tot) * (n_ext_v1[st] / float(pool_h))
        rec["inclusion_prob"] = pi_i
        rec["ht_weight"] = 1.0 / pi_i
        rec["ht_weight_srs_only"] = (1.0 / p_srs_R1) if s["stream"] == "srs" else None
        rec["redone_s2"] = False
        rec["redone_hires"] = False
        kept_records.append(rec)

    # Draw n_srs_R2 new random sites in R2_uncovered (IDs H0401..)
    r2_r, r2_c = np.nonzero(R2_mask)
    picks_r2 = rng.choice(len(r2_r), size=n_srs_R2, replace=False)
    to_wgs = Transformer.from_crs(32644, 4326, always_xy=True).transform
    role_names = {0: "train", 1: "validation", 2: "calibration", 3: "test"}
    p_srs_R2 = n_srs_R2 / float(N_R2)

    new_records = []
    for k, pi in enumerate(picks_r2):
        sid = f"H{401 + k:04d}"
        cx = float(X0 + (r2_c[pi] + 0.5) * RES40)
        cy = float(Y_TOP - (r2_r[pi] + 0.5) * RES40)
        jx, jy = cx, cy
        for _ in range(10):
            cand_x = cx + float(rng.uniform(-15.0, 15.0))
            cand_y = cy + float(rng.uniform(-15.0, 15.0))
            if float(tree.query([cand_x, cand_y])[0]) >= MIN_DIST_M and poly_utm.contains(Point(cand_x, cand_y)):
                jx, jy = cand_x, cand_y
                break
        md = float(tree.query([jx, jy])[0])
        assert md >= MIN_DIST_M
        lon, lat = to_wgs(jx, jy)
        blk_id = int(jx // 5000) * 1000 + int(jy // 5000)
        new_records.append(dict(
            id=sid, lon=round(float(lon), 6), lat=round(float(lat), 6),
            utm_x=round(jx, 2), utm_y=round(jy, 2), block_id=blk_id,
            block_role=role_names.get(block_to_role.get(blk_id, -1), "new_block"),
            min_dist_existing_m=round(md, 1), stream="srs", stratum="R2_uncovered_srs",
            region="R2_uncovered", inclusion_prob=p_srs_R2, ht_weight=1.0 / p_srs_R2,
            ht_weight_srs_only=1.0 / p_srs_R2, redone_s2=True, redone_hires=True,
        ))
    log(f"DRAWN kept_srs={len(kept_srs)} kept_extra={len(v1_extra)} new_R2={len(new_records)} total={len(kept_all) + len(new_records)}")

    # Audit every kept R1 site for >1% no-data on any panel (e.g. H0003 pm_rgb/rb_rgb black strips)
    kept_panels_480 = {}
    flagged_s2 = []
    flagged_hr = []
    kept_orig_nodata = {}
    for s in kept_records:
        sid = s["id"]
        idx_d = v1_idx_by_id[sid]
        p_dict = {}
        nd_d = {}
        need_s2 = False
        need_hr = False
        for pname in PANEL_NAMES:
            im = Image.open(v1_chip_paths[f"{sid}_{pname}.png"]).convert("RGB")
            if pname == "hires":
                gf = panel_gray90_frac(im)
                nd_d[pname] = gf
                if gf > 0.01:
                    need_hr = True
            else:
                bf = panel_black_frac(im)
                nd_d[pname] = bf
                if bf > 0.01:
                    need_s2 = True
            p_dict[pname] = im.resize((PANEL_PX, PANEL_PX), Image.LANCZOS)
        for sk in ("pm", "rb", "sm"):
            if idx_d["ndvi_50m"][sk] is None:
                need_s2 = True
        kept_orig_nodata[sid] = nd_d
        kept_panels_480[sid] = p_dict
        if need_s2:
            s["redone_s2"] = True
            flagged_s2.append(s)
        if need_hr:
            s["redone_hires"] = True
            flagged_hr.append(s)
    log(f"KEPT_AUDIT total={len(kept_records)} flagged_s2_gt1pct={len(flagged_s2)} flagged_hires_gt1pct={len(flagged_hr)}")
    if any(s["id"] == "H0003" for s in kept_records):
        log(f"  H0003 check: orig_nodata={kept_orig_nodata['H0003']} flagged_s2={any(s['id']=='H0003' for s in flagged_s2)}")

    # Fast scene-grouped 10 m extraction on new_R2 + flagged_kept_R1_s2 using fixed 24-scene composites
    s2_targets = new_records + flagged_s2
    fresh_panels = {s["id"]: {} for s in s2_targets}
    fresh_indices = {s["id"]: {"ndvi_center": {}, "mndwi_center": {}, "ndvi_50m": {}, "mndwi_50m": {}} for s in s2_targets}
    fresh_nan_frac = {s["id"]: {} for s in s2_targets}
    fresh_centre_missing = {s["id"]: set() for s in s2_targets}

    if s2_targets:
        log(f"FETCHING fixed 24-scene 10 m S2 chips for {len(s2_targets)} sites ({len(new_records)} new R2 + {len(flagged_s2)} flagged R1)...")
        for sk in ("pm", "rb", "sm"):
            ts = time.monotonic()
            tok = tm.get()
            its = full_items[sk]
            stacks = [{b: [] for b in S2_BANDS} for _ in range(len(s2_targets))]
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(extract_scene_patches, it, s2_targets, tok) for it in its]
                for fu in as_completed(futs):
                    hits = fu.result()
                    for idx, bd in hits.items():
                        for b in S2_BANDS:
                            stacks[idx][b].append(bd[b].astype(np.float32))
            with np.errstate(all="ignore"):
                for idx, s in enumerate(s2_targets):
                    sid = s["id"]
                    med = {}
                    for b in S2_BANDS:
                        if stacks[idx][b]:
                            med[b] = np.nanmedian(np.stack(stacks[idx][b], axis=0), axis=0).astype(np.float32)
                        else:
                            med[b] = np.full((CHIP_W, CHIP_W), np.nan, dtype=np.float32)
                    nan_rgb = float((~np.isfinite(med["B04"]) | ~np.isfinite(med["B03"]) | ~np.isfinite(med["B02"])).mean())
                    ctr_ok = bool(np.isfinite(med["B04"][48:53, 48:53]).any())
                    fresh_nan_frac[sid][f"{sk}_rgb"] = nan_rgb
                    fresh_panels[sid][f"{sk}_rgb"] = render_panel_480(np.stack([med["B04"], med["B03"], med["B02"]], axis=-1), 0.02, 0.25, 1.25)
                    if nan_rgb > 0.50 or not ctr_ok:
                        fresh_centre_missing[sid].add(f"{sk}_rgb")
                    if sk == "sm":
                        nan_sw = float((~np.isfinite(med["B11"]) | ~np.isfinite(med["B08"]) | ~np.isfinite(med["B04"])).mean())
                        ctr_sw = bool(np.isfinite(med["B11"][48:53, 48:53]).any())
                        fresh_nan_frac[sid]["sm_swir"] = nan_sw
                        fresh_panels[sid]["sm_swir"] = render_panel_480(np.stack([med["B11"], med["B08"], med["B04"]], axis=-1), 0.02, 0.45, 1.0)
                        if nan_sw > 0.50 or not ctr_sw:
                            fresh_centre_missing[sid].add("sm_swir")
                    ndvi = safe_nd(med["B08"], med["B04"])
                    mndwi = safe_nd(med["B03"], med["B11"])
                    fresh_indices[sid]["ndvi_center"][sk] = round_opt(float(ndvi[50, 50]))
                    fresh_indices[sid]["mndwi_center"][sk] = round_opt(float(mndwi[50, 50]))
                    fresh_indices[sid]["ndvi_50m"][sk] = round_opt(float(np.nanmedian(ndvi[48:53, 48:53])))
                    fresh_indices[sid]["mndwi_50m"][sk] = round_opt(float(np.nanmedian(mndwi[48:53, 48:53])))
            log(f"  DONE fixed 10 m season={sk} ({time.monotonic() - ts:.1f}s)")

    # Fetch Esri z=17 hires (480x480) for new_R2 + flagged_hr
    hr_targets = new_records + flagged_hr
    hr_results = {}
    if hr_targets:
        ts = time.monotonic()
        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = {ex.submit(fetch_esri_hires_480, s["lon"], s["lat"]): s["id"] for s in hr_targets}
            for fu in as_completed(futs):
                hr_results[futs[fu]] = fu.result()
        log(f"  DONE Esri hires for {len(hr_targets)} sites ({time.monotonic() - ts:.1f}s)")

    # Stitch all 1440x960 JPEG sheets & measure remaining >1% no-data counts
    all_records = kept_records + new_records
    rng.shuffle(all_records)
    rem_gt1 = defaultdict(int)
    public_sites = []

    def build_all_sheets(quality):
        for s in all_records:
            sid = s["id"]
            if s["region"] == "R2_uncovered":
                p_dict = dict(fresh_panels[sid])
                hr_im, hr_ok = hr_results[sid]
                p_dict["hires"] = hr_im
                miss = set(fresh_centre_missing[sid])
                if not hr_ok:
                    miss.add("hires")
                nd_final = dict(fresh_nan_frac[sid], hires=0.0 if hr_ok else 1.0)
                indices = fresh_indices[sid]
            else:
                p_dict = dict(kept_panels_480[sid])
                nd_final = dict(kept_orig_nodata[sid])
                miss = set()
                if s["redone_s2"]:
                    for k in ("pm_rgb", "rb_rgb", "sm_rgb", "sm_swir"):
                        p_dict[k] = fresh_panels[sid][k]
                        nd_final[k] = fresh_nan_frac[sid][k]
                    miss |= fresh_centre_missing[sid]
                    indices = fresh_indices[sid]
                else:
                    indices = v1_idx_by_id[sid]
                if s["redone_hires"]:
                    hr_im, hr_ok = hr_results[sid]
                    p_dict["hires"] = hr_im
                    nd_final["hires"] = 0.0 if hr_ok else panel_gray90_frac(hr_im)
                    if not hr_ok:
                        miss.add("hires")
            s["panel_nodata_frac"] = {k: round(float(v), 5) for k, v in nd_final.items()}
            s["missing_panels"] = sorted(miss)
            stitch_sheet_1440x960(p_dict, miss, CHIPS_DIR / f"{sid}.jpg", quality=quality)
            if quality == 85:
                for k, v in nd_final.items():
                    if v > 0.01:
                        rem_gt1[k] += 1
                public_sites.append({
                    "id": sid,
                    "lon": s["lon"],
                    "lat": s["lat"],
                    "file": f"chips/{sid}.jpg",
                    "missing_panels": sorted(miss),
                    "indices": indices,
                })

    build_all_sheets(quality=85)
    log(f"REMAINING_GT1PCT_BY_PANEL (across {len(all_records)} sites): {dict(rem_gt1)}")

    # Strictly blind sites.json + forbidden-key assertion
    public_doc = {
        "version": "v22_final",
        "n_sites": len(public_sites),
        "sheet_size_px": [1440, 960],
        "panel_size_px": 480,
        "panel_layout": [["hires", "rb_rgb", "pm_rgb"], ["sm_rgb", "sm_swir", "blank"]],
        "chip_width_m": 1000,
        "hires_approx_width_m": 450,
        "box_m": 50,
        "water_rule": WATER_RULE,
        "sites": public_sites,
    }
    raw_pub = json.dumps(public_doc, indent=2)
    for bad in ("stratum", "region", "stream", "block_role", "inclusion_prob", "ht_weight"):
        assert f'"{bad}"' not in raw_pub, f"LEAKAGE FAIL: forbidden key {bad} in sites.json!"
    (OUT / "sites.json").write_text(raw_pub)

    hidden_doc = {
        "seed": SEED,
        "split_fingerprint": EXPECTED_FP,
        "min_dist_existing_m": MIN_DIST_M,
        "boundary_source": "GADM 4.1 IND_2 Singrauli",
        "coverage_v1_pct": round(cov_v1_pct, 3),
        "coverage_full_pct": round(cov_full_pct, 3),
        "inside_40m_pixels": inside_tot,
        "N_R1_covered": N_R1,
        "N_R2_uncovered": N_R2,
        "n_srs_R1": n_srs_R1,
        "n_srs_R2": n_srs_R2,
        "n_extra_R1_kept": len(v1_extra),
        "n_kept_flagged_s2_gt1pct": len(flagged_s2),
        "n_kept_flagged_hires_gt1pct": len(flagged_hr),
        "remaining_gt1pct_by_panel": dict(rem_gt1),
        "sites": all_records,
    }
    (OUT / "sites_hidden_meta.json").write_text(json.dumps(hidden_doc, indent=2))

    def pack_tar():
        tp = OUT / "chips_v22_final.tar.gz"
        with tarfile.open(tp, "w:gz") as tf:
            tf.add(OUT / "sites.json", arcname="sites.json")
            tf.add(CHIPS_DIR, arcname="chips")
        return tp.stat().st_size / 1e6

    sz_mb = pack_tar()
    q_used = 85
    if sz_mb >= 60.0:
        log(f"ARCHIVE {sz_mb:.1f} MB >= 60 MB; re-saving JPEGs at quality=80...")
        q_used = 80
        build_all_sheets(quality=80)
        sz_mb = pack_tar()
    assert sz_mb < 60.0, f"Archive still >= 60 MB: {sz_mb:.1f} MB"
    n_jpg = len(list(CHIPS_DIR.glob("*.jpg")))
    assert n_jpg == len(all_records)
    log(f"FINISHED task_c_final_package | n={len(all_records)} | jpgs={n_jpg} | q={q_used} | tar={sz_mb:.1f} MB | {time.monotonic()-t0:.1f}s")


if __name__ == "__main__":
    main()
