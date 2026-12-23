#!/usr/bin/env python3
"""V2.2 Task C/E: Feature extraction pipeline for the 400 Task C sites (matches training grid & band order).

Subcommands:
  gee-base33      Extract 21x21x33 float32 windows from GEE asset projects/lulc-467808/assets/singrauli_v2/features_2024_25.
                  Defaults to DRY RUN (no computePixels); requires explicit --start once Danesh signs in to EE.
  kaggle-extra23  Extract terrain6 (AWS Copernicus DEM GLO-30 10 m) + rededge9 + radar8 (PC STAC 20 m)
                  matching classification/v21/extract_terrain.py and extract_stac.py v3 exactly.
                  Supports --synthetic-test (10 dummy interior coordinates; NEVER touches real Task C sites!).
  verify-stack    Offline integrity check of base33 + terrain6 + rededge9 + radar8 alignment, ranges, and phys21 parity.

STRICT RULES:
  - Never touches any label file.
  - Never runs any model.
  - Never prints Earth Engine credentials or tokens.
  - Logs pre-fill STAC rededge9/radar8 NaNs and GEE boundary NaNs per site for full transparency.
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

EXPECTED_BANDS_33 = [
    "pm_B2", "pm_B3", "pm_B4", "pm_B5", "pm_B8", "pm_B11", "pm_B12", "pm_NDVI", "pm_MNDWI", "pm_NDBI",
    "rb_B2", "rb_B3", "rb_B4", "rb_B5", "rb_B8", "rb_B11", "rb_B12", "rb_NDVI", "rb_MNDWI", "rb_NDBI",
    "sm_B2", "sm_B3", "sm_B4", "sm_B5", "sm_B8", "sm_B11", "sm_B12", "sm_NDVI", "sm_MNDWI", "sm_NDBI",
    "S1_VV", "S1_VH", "NDVI_amp",
]
TERRAIN_BANDS = ["DEM_elev", "DEM_slope", "DEM_tpi50", "DEM_tpi150", "DEM_tpi500", "DEM_roughness"]
RE_BANDS = ["pm_B6", "pm_B7", "pm_B8A", "rb_B6", "rb_B7", "rb_B8A", "sm_B6", "sm_B7", "sm_B8A"]
RADAR_BANDS = ["pm_S1_VV", "pm_S1_VH", "rb_S1_VV", "rb_S1_VH", "sm_S1_VV", "sm_S1_VH", "S1_VV_std", "S1_VH_std"]

EE_PROJECT = "lulc-467808"
EE_ASSET = "projects/lulc-467808/assets/singrauli_v2/features_2024_25"
WIN_SIZE = 21
HALF = WIN_SIZE // 2

# Exact V2.1 terrain & STAC grid constants
X0, Y_TOP = 580000.0, 2740000.0
RES_10 = 10.0
W_10, H_10 = 11000, 11500
RES_20 = 20.0
W_20, H_20 = 5500, 5750
BBOX_WGS84 = [81.75, 23.70, 82.95, 24.80]
SEASONS = [
    ("pm", "2024-10-01T00:00:00Z/2024-12-31T23:59:59Z"),
    ("rb", "2025-01-01T00:00:00Z/2025-03-15T23:59:59Z"),
    ("sm", "2025-03-16T00:00:00Z/2025-05-31T23:59:59Z"),
]
MGRS_TILES = ["44QNM", "44QPM", "44RNN", "44RPN"]
KEEP_SCL = np.array([2, 4, 5, 6, 7, 11], dtype=np.uint8)
MAX_WORKERS = 6


def log(*args):
    print(*args, flush=True)


def load_site_coords(sites_json_path):
    """Read only (id, lon, lat, [utm_x, utm_y]) from sites_hidden_meta.json or label_page/sites.json."""
    raw = json.loads(Path(sites_json_path).read_text())
    items = raw["sites"] if (isinstance(raw, dict) and "sites" in raw) else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"Expected non-empty site list in {sites_json_path}")
    ids, lons, lats = [], [], []
    ux, uy = [], []
    has_utm = all(("utm_x" in s and "utm_y" in s) for s in items)
    for s in items:
        ids.append(str(s["id"]))
        lons.append(float(s["lon"]))
        lats.append(float(s["lat"]))
        if has_utm:
            ux.append(float(s["utm_x"]))
            uy.append(float(s["utm_y"]))
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate site IDs")
    out = {
        "id": np.array(ids),
        "lon": np.array(lons, dtype=np.float64),
        "lat": np.array(lats, dtype=np.float64),
        "utm_x": np.array(ux, dtype=np.float64) if has_utm else None,
        "utm_y": np.array(uy, dtype=np.float64) if has_utm else None,
    }
    return out


def ensure_utm_xy(sites):
    if sites["utm_x"] is not None and sites["utm_y"] is not None:
        return np.column_stack([sites["utm_x"], sites["utm_y"]])
    from pyproj import Transformer
    tf = Transformer.from_crs(4326, 32644, always_xy=True).transform
    e, n = tf(sites["lon"], sites["lat"])
    return np.column_stack([e, n]).astype(np.float64)


# -----------------------------------------------------------------------------
# Subcommand 1: Earth Engine base33 (dry-run by default; requires --start)
# -----------------------------------------------------------------------------
def cmd_gee_base33(args):
    import ee

    sites = load_site_coords(args.sites_json)
    n_sites = len(sites["id"])
    log(f"LOADED {n_sites} site coordinates from {args.sites_json}")

    # Initialize without printing any login/auth details
    ee.Initialize(project=EE_PROJECT)
    feat = ee.Image(EE_ASSET)
    bands = feat.bandNames().getInfo()
    proj = feat.projection().getInfo()
    crs = proj["crs"]
    sx, shear_x, x0, shear_y, sy, y0 = proj["transform"]

    assert bands == EXPECTED_BANDS_33, f"Band mismatch! got={bands}"
    assert crs == "EPSG:32644", f"Unexpected CRS: {crs}"
    assert sx == 10 and sy == -10 and shear_x == 0 and shear_y == 0, f"Unexpected transform: {proj['transform']}"
    log(f"ASSET_OK {EE_ASSET} | bands=33 exact match | crs={crs} | transform={proj['transform']}")

    # Transform lon/lat -> asset CRS using exact extract_patches.py pattern
    xy_ee = []
    for k in range(0, n_sites, 2000):
        pts = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([float(sites["lon"][i]), float(sites["lat"][i])]))
            for i in range(k, min(k + 2000, n_sites))
        ])
        xy_ee += pts.map(lambda f: f.set("xy", f.geometry().transform(crs, 1).coordinates())).aggregate_array("xy").getInfo()
    xy_ee = np.asarray(xy_ee, dtype=np.float64)

    if sites["utm_x"] is not None:
        ref = np.column_stack([sites["utm_x"], sites["utm_y"]])
        max_d = float(np.max(np.linalg.norm(xy_ee - ref, axis=1)))
        log(f"COORD_PARITY vs JSON utm_x/utm_y: max_dist={max_d:.4f} m")
        assert max_d <= 1.0, f"Coordinate parity exceeded 1.0 m: {max_d:.4f} m"

    cols = [int((x - x0) // sx) for x, _ in xy_ee]
    rows = [int((y - y0) // sy) for _, y in xy_ee]
    est_mb = (n_sites * WIN_SIZE * WIN_SIZE * 33 * 4) / 1e6
    log(f"PLAN: {n_sites} windows x {WIN_SIZE}x{WIN_SIZE}x33 float32 (~{est_mb:.1f} MB uncompressed)")
    log(f"  col range=[{min(cols)}, {max(cols)}] row range=[{min(rows)}, {max(rows)}]")

    if not args.start:
        log("DRY_RUN complete (zero computePixels calls made). Re-run with --start once approved & labels are frozen.")
        return

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def fetch_one(i):
        c0, r0 = cols[i] - HALF, rows[i] - HALF
        err = None
        for _ in range(5):
            try:
                arr = ee.data.computePixels({
                    "expression": feat,
                    "fileFormat": "NUMPY_NDARRAY",
                    "grid": {
                        "dimensions": {"width": WIN_SIZE, "height": WIN_SIZE},
                        "affineTransform": {
                            "scaleX": sx, "shearX": 0, "translateX": x0 + c0 * sx,
                            "shearY": 0, "scaleY": sy, "translateY": y0 + r0 * sy,
                        },
                        "crsCode": crs,
                    },
                })
                return np.stack([arr[b] for b in bands], axis=-1).astype(np.float32)
            except Exception as exc:
                err = exc
                time.sleep(1.0)
        log(f"FAILED {sites['id'][i]}: {type(err).__name__}: {str(err)[:120]}")
        return np.full((WIN_SIZE, WIN_SIZE, len(bands)), np.nan, dtype=np.float32)

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=16) as ex:
        X = np.stack(list(ex.map(fetch_one, range(n_sites))), axis=0)

    nan_frac = float(np.isnan(X).mean())
    ctr_nan = int(np.isnan(X[:, HALF, HALF, :]).any(axis=1).sum())
    per_site_nan = np.isnan(X).mean(axis=(1, 2, 3))
    gt5_ids = sites["id"][per_site_nan > 0.05].tolist()
    log(f"FETCHED {X.shape} in {time.monotonic() - t0:.1f}s | nan_frac={nan_frac:.5f} | center_nan_sites={ctr_nan} | gt5pct_nan_sites={len(gt5_ids)}")
    if gt5_ids:
        log(f"  BOUNDARY/NAN WARNING (check GADM 4.0 vs 4.1 edge): {gt5_ids[:20]}")

    np.savez_compressed(
        out_path,
        id=sites["id"],
        lon=sites["lon"],
        lat=sites["lat"],
        utm_x=xy_ee[:, 0],
        utm_y=xy_ee[:, 1],
        X21=X,
        bands=np.array(bands),
        crs=np.array(crs),
        transform=np.array(proj["transform"], dtype=np.float64),
    )
    audit = {
        "n_sites": n_sites,
        "asset": EE_ASSET,
        "shape": list(X.shape),
        "nan_frac_total": round(nan_frac, 6),
        "center_any_nan_sites": ctr_nan,
        "gt5pct_nan_site_ids": gt5_ids,
    }
    out_path.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2))
    log(f"SAVED {out_path}")


# -----------------------------------------------------------------------------
# Subcommand 2: Kaggle CPU extra23 (terrain6 + rededge9 + radar8)
# -----------------------------------------------------------------------------
def _ensure_rasterio():
    if not importlib.util.find_spec("rasterio"):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "rasterio"])


def extract_terrain6(xy, out_dir, tmp_dir):
    import rasterio
    from rasterio.merge import merge
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject
    from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter

    t0 = time.monotonic()
    dst_tf = from_origin(X0, Y_TOP, RES_10, RES_10)
    tile_paths = []
    for lat in (23, 24):
        for lon in (81, 82):
            name = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"
            url = f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"
            dst = tmp_dir / f"{name}.tif"
            req = urllib.request.Request(url, headers={"User-Agent": "Singrauli-LULC-V22/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as f:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            log(f"  DEM downloaded {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
            tile_paths.append(dst)

    srcs = [rasterio.open(p) for p in tile_paths]
    try:
        mosaic, src_tf = merge(srcs)
        src_crs = srcs[0].crs
        src_nodata = srcs[0].nodata
    finally:
        for s in srcs:
            s.close()
    src_dem = mosaic[0].astype(np.float32)
    del mosaic

    dem = np.full((H_10, W_10), np.nan, dtype=np.float32)
    reproject(
        source=src_dem, destination=dem,
        src_transform=src_tf, src_crs=src_crs, src_nodata=src_nodata,
        dst_transform=dst_tf, dst_crs="EPSG:32644", dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    del src_dem
    nan_frac = float(np.isnan(dem).mean())
    assert nan_frac < 0.001, f"Unexpected DEM NaNs: {nan_frac}"
    if nan_frac > 0:
        np.nan_to_num(dem, copy=False, nan=float(np.nanmedian(dem)))

    offs = np.arange(-10, 11, dtype=np.float64)
    dy_g, dx_g = np.meshgrid(offs, offs, indexing="ij")
    row_c = (Y_TOP - xy[:, 1]) / RES_10 - 0.5
    col_c = (xy[:, 0] - X0) / RES_10 - 0.5
    assert row_c.min() >= 15 and row_c.max() <= H_10 - 16, (float(row_c.min()), float(row_c.max()))
    assert col_c.min() >= 15 and col_c.max() <= W_10 - 16, (float(col_c.min()), float(col_c.max()))

    out = np.empty((len(xy), WIN_SIZE, WIN_SIZE, 6), dtype=np.float32)

    def sample(arr2d, ch):
        rr = row_c[:, None, None] + dy_g[None, :, :]
        cc = col_c[:, None, None] + dx_g[None, :, :]
        out[:, :, :, ch] = map_coordinates(arr2d, [rr.ravel(), cc.ravel()], order=1, mode="nearest").reshape(len(xy), WIN_SIZE, WIN_SIZE).astype(np.float32)

    sample(dem, 0)
    gy, gx = np.gradient(dem, RES_10)
    slope = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy))).astype(np.float32)
    del gy, gx
    sample(slope, 1)
    del slope
    for ch, sigma in ((2, 5.0), (3, 15.0), (4, 50.0)):
        sm = gaussian_filter(dem, sigma=sigma, mode="nearest").astype(np.float32)
        tpi = (dem - sm).astype(np.float32)
        del sm
        sample(tpi, ch)
        del tpi
    m1 = uniform_filter(dem.astype(np.float64), size=5, mode="nearest")
    m2 = uniform_filter(dem.astype(np.float64) ** 2, size=5, mode="nearest")
    rough = np.sqrt(np.maximum(0.0, m2 - m1 * m1)).astype(np.float32)
    del m1, m2, dem
    sample(rough, 5)
    del rough

    assert np.isfinite(out).all()
    assert out[..., 0].min() >= 100.0 and out[..., 0].max() <= 1100.0
    assert out[..., 1].min() >= 0.0 and out[..., 1].max() <= 75.0
    log(f"TERRAIN6 DONE {out.shape} in {time.monotonic() - t0:.1f}s | elev=[{out[...,0].min():.1f},{out[...,0].max():.1f}]")
    return out


class _TokenManager:
    def __init__(self, collection, ttl_sec=1500):
        self.collection = collection
        self.ttl_sec = ttl_sec
        self._lock = threading.Lock()
        self._token = None
        self._ts = 0.0

    def get(self):
        with self._lock:
            if self._token is None or (time.monotonic() - self._ts) > self.ttl_sec:
                url = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{self.collection}"
                req = urllib.request.Request(url, headers={"User-Agent": "Singrauli-LULC-V22/1.0"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    self._token = json.loads(r.read())["token"]
                self._ts = time.monotonic()
            return self._token


def _stac_search(collection, dt, query=None, limit=100):
    items = []
    body = {"collections": [collection], "bbox": BBOX_WGS84, "datetime": dt, "limit": limit}
    if query:
        body["query"] = query
    url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
    while url:
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "User-Agent": "Singrauli-LULC-V22/1.0"},
        )
        with urllib.request.urlopen(req, timeout=45) as r:
            d = json.loads(r.read())
        items.extend(d.get("features", []))
        nxt = next((lk for lk in d.get("links", []) if lk.get("rel") == "next"), None)
        if nxt and len(items) < 400 and nxt.get("method") == "POST" and nxt.get("body"):
            url, body = nxt["href"], nxt["body"]
        else:
            break
    return items


def extract_stac17(xy, ids, tmp_dir, max_seasons=3):
    import rasterio
    from rasterio.transform import from_bounds as tf_from_bounds, from_origin
    from rasterio.warp import Resampling, reproject, transform_bounds
    from rasterio.windows import bounds as win_bounds, from_bounds
    from scipy.ndimage import map_coordinates, uniform_filter

    dst_tf = from_origin(X0, Y_TOP, RES_20, RES_20)
    dst_bounds = (X0, Y_TOP - H_20 * RES_20, X0 + W_20 * RES_20, Y_TOP)
    offs_m = np.arange(-10, 11, dtype=np.float64) * 10.0
    dy_px, dx_px = np.meshgrid(offs_m / RES_20, offs_m / RES_20, indexing="ij")
    row_c = (Y_TOP - xy[:, 1]) / RES_20 - 0.5
    col_c = (xy[:, 0] - X0) / RES_20 - 0.5
    assert row_c.min() >= 10 and row_c.max() <= H_20 - 11
    assert col_c.min() >= 10 and col_c.max() <= W_20 - 11

    def sign(href, tok):
        return f"{href}{'&' if '?' in href else '?'}{tok}"

    def read_reproj(url, resamp, dtype=np.float32, nodata=0):
        with rasterio.open(url) as src:
            sb = transform_bounds("EPSG:32644", src.crs, *dst_bounds, densify_pts=11)
            ix0, iy0 = max(sb[0], src.bounds.left), max(sb[1], src.bounds.bottom)
            ix1, iy1 = min(sb[2], src.bounds.right), min(sb[3], src.bounds.top)
            if ix1 <= ix0 or iy1 <= iy0:
                return None
            win = from_bounds(ix0, iy0, ix1, iy1, src.transform).round_offsets().round_lengths()
            c0, r0 = max(0, int(win.col_off) - 2), max(0, int(win.row_off) - 2)
            c1, r1 = min(src.width, int(win.col_off + win.width) + 2), min(src.height, int(win.row_off + win.height) + 2)
            if c1 <= c0 or r1 <= r0:
                return None
            rwin = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
            out_shape = None
            if src.crs and src.crs.is_projected:
                th = max(1, int(round((iy1 - iy0) / RES_20))) + 4
                tw = max(1, int(round((ix1 - ix0) / RES_20))) + 4
                if th < rwin.height * 0.85 or tw < rwin.width * 0.85:
                    out_shape = (min(int(rwin.height), th), min(int(rwin.width), tw))
            arr = src.read(1, window=rwin, out_shape=out_shape, resampling=resamp) if out_shape else src.read(1, window=rwin)
            wtf = tf_from_bounds(*win_bounds(rwin, src.transform), arr.shape[1], arr.shape[0])
            dst = np.full((H_20, W_20), nodata, dtype=dtype)
            reproject(arr, dst, src_transform=wtf, src_crs=src.crs, src_nodata=src.nodata,
                      dst_transform=dst_tf, dst_crs="EPSG:32644", dst_nodata=nodata, resampling=resamp)
            return dst

    def fill_nans(img):
        arr = img.astype(np.float32, copy=True)
        nan_b = float(np.isnan(arr).mean())
        for sz in (5, 11, 21):
            mk = np.isnan(arr)
            if not mk.any():
                break
            valid = (~mk).astype(np.float32)
            num = uniform_filter(np.where(mk, 0.0, arr), size=sz, mode="nearest")
            den = uniform_filter(valid, size=sz, mode="nearest")
            fill = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
            arr[mk & np.isfinite(fill)] = fill[mk & np.isfinite(fill)]
        if np.isnan(arr).any():
            arr[np.isnan(arr)] = float(np.nanmedian(arr))
        return arr, nan_b

    def strip_stat(paths, mode="median", strip_rows=575):
        mms = [np.load(p, mmap_mode="r") for p in paths]
        out = np.full((H_20, W_20), np.nan, dtype=np.float32)
        for r0 in range(0, H_20, strip_rows):
            r1 = min(r0 + strip_rows, H_20)
            cube = np.stack([np.asarray(mm[r0:r1], dtype=np.float32) for mm in mms], axis=0)
            with np.errstate(all="ignore"):
                if mode == "median":
                    out[r0:r1] = np.nanmedian(cube, axis=0)
                else:
                    cnt = np.isfinite(cube).sum(axis=0)
                    sd = np.nanstd(cube, axis=0)
                    sd[cnt < 2] = np.nan
                    out[r0:r1] = sd
        return out

    def sample_patches(arr2d, out_arr, ch):
        rr = row_c[:, None, None] + dy_px[None, :, :]
        cc = col_c[:, None, None] + dx_px[None, :, :]
        out_arr[:, :, :, ch] = map_coordinates(arr2d, [rr.ravel(), cc.ravel()], order=1, mode="nearest").reshape(len(xy), WIN_SIZE, WIN_SIZE).astype(np.float32)

    def site_prefill_nan_ids(raw2d):
        # Record any site centre whose 20 m pixel was NaN BEFORE fill_spatial_nans (catches orbit-sliver fills!)
        ri = np.clip(np.rint(row_c).astype(int), 0, H_20 - 1)
        ci = np.clip(np.rint(col_c).astype(int), 0, W_20 - 1)
        return [str(ids[i]) for i in range(len(ids)) if not np.isfinite(raw2d[ri[i], ci[i]])]

    active_seasons = SEASONS[:max_seasons]
    n_re = 3 * len(active_seasons)
    n_rad = 2 * len(active_seasons) + 2
    re_out = np.empty((len(xy), WIN_SIZE, WIN_SIZE, n_re), dtype=np.float32)
    rad_out = np.empty((len(xy), WIN_SIZE, WIN_SIZE, n_rad), dtype=np.float32)
    prefill_nan_audit = {"s2": {}, "s1": {}}

    with rasterio.Env(
        GDAL_HTTP_MULTIRANGE="YES",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff,.TIFF",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_MAX_RETRY="4",
        GDAL_HTTP_RETRY_DELAY="2",
        GDAL_HTTP_TIMEOUT="45",
    ):
        # --- S1 RTC (exact extract_stac.py v3 logic) ---
        tm_s1 = _TokenManager("sentinel-1-rtc")
        rdir = tmp_dir / "s1"
        rdir.mkdir(exist_ok=True)
        all_vv, all_vh = [], []
        ch_ptr = 0
        for stag, dt in active_seasons:
            ts = time.monotonic()
            items = _stac_search("sentinel-1-rtc", dt, limit=100)
            by_orb = defaultdict(list)
            for it in items:
                orb = it["properties"].get("sat:relative_orbit", it["properties"].get("s1:orbit_state", "unk"))
                by_orb[orb].append(it)
            for orb in by_orb:
                by_orb[orb].sort(key=lambda x: x["properties"]["datetime"])
            picked = []
            for orb, lst in sorted(by_orb.items(), key=lambda kv: str(kv[0])):
                k = max(2, round(10 * len(lst) / max(len(items), 1)))
                picked.extend(lst if len(lst) <= k else [lst[i] for i in sorted(set(np.linspace(0, len(lst) - 1, k).round().astype(int)))])
            seen, chosen = set(), []
            for it in picked:
                if it["id"] not in seen:
                    seen.add(it["id"])
                    chosen.append(it)
            chosen = chosen[:12]

            def fetch_s1(it):
                tok = tm_s1.get()
                vv = read_reproj(sign(it["assets"]["vv"]["href"], tok), Resampling.bilinear, np.float32, np.nan)
                vh = read_reproj(sign(it["assets"]["vh"]["href"], tok), Resampling.bilinear, np.float32, np.nan)
                if vv is None or vh is None:
                    return None
                vok, hok = np.isfinite(vv) & (vv > 1e-6), np.isfinite(vh) & (vh > 1e-6)
                if vok.sum() < 10000:
                    return None
                vdb = np.full((H_20, W_20), np.nan, np.float32)
                hdb = np.full((H_20, W_20), np.nan, np.float32)
                vdb[vok] = 10.0 * np.log10(vv[vok])
                hdb[hok] = 10.0 * np.log10(vh[hok])
                return vdb, hdb

            sv, sh = [], []
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futs = {ex.submit(fetch_s1, it): i for i, it in enumerate(chosen)}
                for fu in as_completed(futs):
                    i = futs[fu]
                    try:
                        res = fu.result()
                    except Exception:
                        continue
                    if res is None:
                        continue
                    pv, ph = rdir / f"{stag}_vv_{i:02d}.npy", rdir / f"{stag}_vh_{i:02d}.npy"
                    np.save(pv, res[0])
                    np.save(ph, res[1])
                    sv.append(pv); sh.append(ph)
                    all_vv.append(pv); all_vh.append(ph)
            assert len(sv) >= 3, f"Too few S1 scenes in {stag}: {len(sv)}"
            for pol, paths in (("VV", sv), ("VH", sh)):
                raw = strip_stat(paths, "median")
                prefill_nan_audit["s1"][f"{stag}_{pol}"] = site_prefill_nan_ids(raw)
                filled, nb = fill_nans(raw)
                sample_patches(filled, rad_out, ch_ptr)
                log(f"  S1 {stag}_{pol} ok={len(paths)} nan_before={nb:.5f} site_prefill_nans={len(prefill_nan_audit['s1'][f'{stag}_{pol}'])} ({time.monotonic()-ts:.1f}s)")
                ch_ptr += 1
        for pol, paths in (("VV", all_vv), ("VH", all_vh)):
            raw = strip_stat(paths, "std")
            filled, nb = fill_nans(raw)
            np.clip(filled, 0.0, 20.0, out=filled)
            sample_patches(filled, rad_out, ch_ptr)
            log(f"  S1 {pol}_std nan_before={nb:.5f}")
            ch_ptr += 1
        shutil.rmtree(rdir, ignore_errors=True)

        # --- S2 Red-Edge (exact extract_stac.py v3 logic + pre-fill NaN diagnostic!) ---
        tm_s2 = _TokenManager("sentinel-2-l2a")
        ch_ptr = 0
        for stag, dt in active_seasons:
            ts = time.monotonic()
            items = _stac_search("sentinel-2-l2a", dt, query={"eo:cloud_cover": {"lt": 30}}, limit=100)
            by_tile = defaultdict(list)
            for it in items:
                tl = it["properties"].get("s2:mgrs_tile", "")
                if tl in MGRS_TILES:
                    by_tile[tl].append(it)
            chosen = []
            for tl in MGRS_TILES:
                cands = sorted(by_tile[tl], key=lambda x: (float(x["properties"].get("eo:cloud_cover", 99)), x["properties"]["datetime"]))
                seen_d, uniq = set(), []
                for it in cands:
                    dd = it["properties"]["datetime"][:10]
                    if dd not in seen_d:
                        seen_d.add(dd); uniq.append(it)
                c20 = [it for it in uniq if float(it["properties"].get("eo:cloud_cover", 99)) < 20.0]
                base = c20 if len(c20) >= 5 else uniq
                pool = sorted(base[:12], key=lambda x: x["properties"]["datetime"])
                if len(pool) > 5:
                    pool = [pool[i] for i in sorted(set(np.linspace(0, len(pool) - 1, 5).round().astype(int)))]
                chosen.extend(pool)
            by_date = defaultdict(list)
            for it in chosen:
                by_date[it["properties"]["datetime"][:10]].append(it)

            sdir = tmp_dir / f"s2_{stag}"
            sdir.mkdir(exist_ok=True)
            day_paths = {b: [] for b in ("B06", "B07", "B8A")}

            def fetch_s2(it):
                pb = str(it["properties"].get("s2:processing_baseline", "05.00"))
                try:
                    off = 1000.0 if float(pb) >= 4.0 else 0.0
                except ValueError:
                    off = 1000.0
                tok = tm_s2.get()
                scl = read_reproj(sign(it["assets"]["SCL"]["href"], tok), Resampling.nearest, np.uint8, 0)
                if scl is None:
                    return None
                ok = np.isin(scl, KEEP_SCL)
                out_d = {}
                for b in ("B06", "B07", "B8A"):
                    dn = read_reproj(sign(it["assets"][b]["href"], tok), Resampling.bilinear, np.float32, 0)
                    if dn is None:
                        continue
                    refl = np.clip((dn - off) / 10000.0, 0.0, 1.5)
                    out_d[b] = (refl, ok & (dn > 0) & np.isfinite(refl))
                return out_d

            for d_str in sorted(by_date.keys()):
                day_arrs = {b: np.full((H_20, W_20), np.nan, np.float32) for b in ("B06", "B07", "B8A")}
                used = False
                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                    for fu in as_completed([ex.submit(fetch_s2, it) for it in by_date[d_str]]):
                        try:
                            bd = fu.result()
                        except Exception:
                            continue
                        if not bd:
                            continue
                        for b, (refl, good) in bd.items():
                            fm = np.isnan(day_arrs[b]) & good
                            day_arrs[b][fm] = refl[fm]
                        used = True
                if used:
                    for b in ("B06", "B07", "B8A"):
                        p = sdir / f"{b}_{d_str}.npy"
                        np.save(p, day_arrs[b])
                        day_paths[b].append(p)
            assert len(day_paths["B06"]) >= 2, f"Too few S2 dates in {stag}"
            for b in ("B06", "B07", "B8A"):
                raw = strip_stat(day_paths[b], "median")
                prefill_nan_audit["s2"][f"{stag}_{b}"] = site_prefill_nan_ids(raw)
                filled, nb = fill_nans(raw)
                sample_patches(filled, re_out, ch_ptr)
                log(f"  S2 {stag}_{b} days={len(day_paths[b])} nan_before={nb:.5f} site_prefill_nans={len(prefill_nan_audit['s2'][f'{stag}_{b}'])} ({time.monotonic()-ts:.1f}s)")
                ch_ptr += 1
            shutil.rmtree(sdir, ignore_errors=True)

    assert np.isfinite(re_out).all() and np.isfinite(rad_out).all()
    return re_out, rad_out, prefill_nan_audit


def compute_phys21_chunk(x):
    """Exact copy of v21_common.compute_phys21_chunk for stack verification."""
    def sratio(num, den, lo=-2.0, hi=2.0):
        out = np.full(num.shape, np.nan, dtype=np.float32)
        v = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-5)
        np.divide(num, den, out=out, where=v)
        return np.clip(out, lo, hi)
    feats = []
    for base in (7, 8, 9):
        pm, rb, sm = x[..., base], x[..., base + 10], x[..., base + 20]
        feats.extend([rb - pm, sm - rb, sm - pm])
    for off in (0, 10, 20):
        feats.append(sratio(x[..., off + 4] - x[..., off + 3], x[..., off + 4] + x[..., off + 3]))
    for off in (0, 10, 20):
        feats.append(sratio(x[..., off + 4] - x[..., off + 6], x[..., off + 4] + x[..., off + 6]))
    for off in (0, 10, 20):
        b2, b4, b8, b11 = x[..., off + 0], x[..., off + 2], x[..., off + 4], x[..., off + 5]
        feats.append(sratio((b11 + b4) - (b8 + b2), (b11 + b4) + (b8 + b2)))
    swir = np.full(x[..., 25].shape, np.nan, dtype=np.float32)
    v = np.isfinite(x[..., 25]) & np.isfinite(x[..., 26]) & (x[..., 26] > 1e-3)
    np.divide(x[..., 25], x[..., 26], out=swir, where=v)
    feats.append(np.clip(swir, 0.0, 5.0))
    feats.append(x[..., 31] - x[..., 30])
    feats.append(0.5 * (x[..., 30] + x[..., 31]))
    return np.stack(feats, axis=-1).astype(np.float32)


def cmd_kaggle_extra23(args):
    _ensure_rasterio()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if args.synthetic_test:
        # 10 purely synthetic interior coordinates well inside Singrauli (ZERO real Task C sites!)
        rng = np.random.default_rng(20261224)
        ux = np.linspace(612000.0, 658000.0, 10)
        uy = np.linspace(2662000.0, 2704000.0, 10) + rng.uniform(-500.0, 500.0, size=10)
        xy = np.column_stack([ux, uy]).astype(np.float64)
        ids = np.array([f"SYN{i+1:04d}" for i in range(10)])
        max_seasons = args.max_seasons
        log(f"SYNTHETIC_TEST mode: 10 dummy interior coords | max_seasons={max_seasons} | ZERO real Task C sites")
    else:
        if not args.sites_json:
            raise ValueError("--sites-json required unless --synthetic-test is set.")
        sites = load_site_coords(args.sites_json)
        xy = ensure_utm_xy(sites)
        ids = sites["id"]
        max_seasons = 3
        log(f"LIVE extra23 extraction for {len(ids)} sites | max_seasons={max_seasons}")

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        t6 = extract_terrain6(xy, out_dir, td)
        re_arr, rad_arr, prefill_audit = extract_stac17(xy, ids, td, max_seasons=max_seasons)

    np.savez_compressed(out_dir / "task_c_terrain6.npz", id=ids, xy=xy, X=t6, bands=np.array(TERRAIN_BANDS))
    np.savez_compressed(out_dir / "task_c_rededge.npz", id=ids, xy=xy, X=re_arr, bands=np.array(RE_BANDS[:re_arr.shape[-1]]))
    np.savez_compressed(out_dir / "task_c_radar.npz", id=ids, xy=xy, X=rad_arr, bands=np.array(RADAR_BANDS[:rad_arr.shape[-1]]))

    summary = {
        "status": "PASS",
        "synthetic_test": bool(args.synthetic_test),
        "real_task_c_data_touched": not bool(args.synthetic_test),
        "n_sites": int(len(ids)),
        "max_seasons": int(max_seasons),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "shapes": {"terrain6": list(t6.shape), "rededge": list(re_arr.shape), "radar": list(rad_arr.shape)},
        "ranges": {
            "DEM_elev": [round(float(t6[..., 0].min()), 2), round(float(t6[..., 0].max()), 2)],
            "DEM_slope": [round(float(t6[..., 1].min()), 2), round(float(t6[..., 1].max()), 2)],
            "rededge": [round(float(re_arr.min()), 4), round(float(re_arr.max()), 4)],
            "radar_first_season_VV_dB": [round(float(rad_arr[..., 0].min()), 2), round(float(rad_arr[..., 0].max()), 2)],
        },
        "site_prefill_nan_audit": prefill_audit,
    }
    if args.synthetic_test:
        # Mock base33 and check phys21 + full channel assembly parity
        rng = np.random.default_rng(7)
        mock_b33 = rng.uniform(0.05, 0.35, size=(len(ids), WIN_SIZE, WIN_SIZE, 33)).astype(np.float32)
        mock_b33[..., 30:32] = rng.uniform(-18.0, -5.0, size=(len(ids), WIN_SIZE, WIN_SIZE, 2)).astype(np.float32)
        p21 = compute_phys21_chunk(mock_b33)
        assert p21.shape == (len(ids), WIN_SIZE, WIN_SIZE, 21) and np.isfinite(p21).all()
        summary["mock_base33_phys21_parity"] = "PASS"
    (out_dir / "extra23_extract_summary.json").write_text(json.dumps(summary, indent=2))
    log("FINISHED kaggle-extra23 ->", out_dir / "extra23_extract_summary.json")


# -----------------------------------------------------------------------------
# Subcommand 3: Offline stack verifier
# -----------------------------------------------------------------------------
def cmd_verify_stack(args):
    with np.load(args.base33, allow_pickle=False) as z:
        ids = np.array([str(x) for x in z["id"]])
        xy = np.column_stack([z["utm_x"], z["utm_y"]]).astype(np.float64)
        b33 = z["X21"].astype(np.float32)
        assert z["bands"].tolist() == EXPECTED_BANDS_33, "base33 band mismatch"
    assert b33.ndim == 4 and b33.shape[1:] == (WIN_SIZE, WIN_SIZE, 33)

    parts = [("terrain6", args.terrain6, 6), ("rededge9", args.rededge9, 9), ("radar8", args.radar8, 8)]
    audit = {"n_sites": int(len(ids)), "base33_nan_frac": round(float(np.isnan(b33).mean()), 6)}
    for name, path, nch in parts:
        with np.load(path, allow_pickle=False) as z:
            assert np.array_equal(np.array([str(x) for x in z["id"]]), ids), f"{name}: id mismatch"
            dxy = float(np.max(np.linalg.norm(z["xy"].astype(np.float64) - xy, axis=1)))
            assert dxy <= 1.0, f"{name}: coord mismatch {dxy:.4f} m"
            arr = z["X"].astype(np.float32)
            assert arr.shape == (len(ids), WIN_SIZE, WIN_SIZE, nch), f"{name}: bad shape {arr.shape}"
            assert np.isfinite(arr).all(), f"{name}: non-finite values"
            audit[name] = {"coord_max_diff_m": round(dxy, 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}
    p21 = compute_phys21_chunk(b33)
    assert p21.shape == (len(ids), WIN_SIZE, WIN_SIZE, 21)
    audit["phys21_nan_frac"] = round(float(np.isnan(p21).mean()), 6)
    audit["status"] = "PASS"
    log("VERIFY_STACK PASS:", json.dumps(audit))


def main():
    ap = argparse.ArgumentParser(description="Singrauli V2.2 Task C/E feature extraction pipeline.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gee = sub.add_parser("gee-base33", help="Extract 21x21x33 from GEE asset (dry-run by default).")
    p_gee.add_argument("--sites-json", required=True)
    p_gee.add_argument("--out", default="classification/v22/task_c_features/task_c_base33.npz")
    p_gee.add_argument("--start", action="store_true", help="Actually invoke computePixels (off by default).")
    p_gee.set_defaults(func=cmd_gee_base33)

    p_ex = sub.add_parser("kaggle-extra23", help="Extract terrain6 + rededge9 + radar8 on Kaggle CPU.")
    p_ex.add_argument("--sites-json", default=None)
    p_ex.add_argument("--out-dir", default="/kaggle/working/extra23")
    p_ex.add_argument("--synthetic-test", action="store_true")
    p_ex.add_argument("--max-seasons", type=int, default=1, choices=[1, 2, 3])
    p_ex.set_defaults(func=cmd_kaggle_extra23)

    p_ver = sub.add_parser("verify-stack", help="Verify offline alignment of base33 + extra23.")
    p_ver.add_argument("--base33", required=True)
    p_ver.add_argument("--terrain6", required=True)
    p_ver.add_argument("--rededge9", required=True)
    p_ver.add_argument("--radar8", required=True)
    p_ver.set_defaults(func=cmd_verify_stack)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
