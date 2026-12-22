"""Job A2: Extract 17 extra bands from Planetary Computer STAC (S2 Red-Edge 9 + S1 RTC 8).

Runs purely on Kaggle CPU with internet enabled (public STAC + SAS signing, no login).
Working grid: EPSG:32644 at 20 m (x0=580000, y_top=2740000, width=5500, height=5750).
Parity checks run strictly on V2 TRAINING centres (tr, 163 blocks).

Outputs:
  rededge9_sites.npy  (46114, 21, 21, 9) float32
  rededge9_blind.npy  (510, 21, 21, 9) float32
  radar8_sites.npy    (46114, 21, 21, 8) float32
  radar8_blind.npy    (510, 21, 21, 8) float32
  stac_meta.json, roles.npz
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

os.environ['GDAL_HTTP_MULTIRANGE'] = 'YES'
os.environ['CPL_VSIL_CURL_ALLOWED_EXTENSIONS'] = '.tif,.TIF'
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'
os.environ['GDAL_HTTP_MAX_RETRY'] = '5'
os.environ['GDAL_HTTP_RETRY_DELAY'] = '2'
os.environ['GDAL_HTTP_TIMEOUT'] = '60'

if not importlib.util.find_spec('rasterio'):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', 'rasterio'])

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
from scipy.ndimage import map_coordinates, uniform_filter

from v21_common import load_v2_21x21, log, save_roles

OUT = Path('/kaggle/working')
OUT.mkdir(parents=True, exist_ok=True)

X0, Y_TOP = 580000.0, 2740000.0
GRID_RES = 20.0
WIDTH, HEIGHT = 5500, 5750
DST_TRANSFORM = from_origin(X0, Y_TOP, GRID_RES, GRID_RES)
DST_BOUNDS = (X0, Y_TOP - HEIGHT * GRID_RES, X0 + WIDTH * GRID_RES, Y_TOP)
BBOX_WGS84 = [81.75, 23.70, 82.95, 24.80]

SEASONS = [
    ('pm', '2024-10-01T00:00:00Z/2024-12-31T23:59:59Z'),
    ('rb', '2025-01-01T00:00:00Z/2025-03-15T23:59:59Z'),
    ('sm', '2025-03-16T00:00:00Z/2025-05-31T23:59:59Z'),
]
MGRS_TILES = ['44QNM', '44QPM', '44RNN', '44RPN']
KEEP_SCL = np.array([2, 4, 5, 6, 7, 11], dtype=np.uint8)  # Keep SCL=2 dark mining pits!
RE_BANDS = ['pm_B6', 'pm_B7', 'pm_B8A', 'rb_B6', 'rb_B7', 'rb_B8A', 'sm_B6', 'sm_B7', 'sm_B8A']
RADAR_BANDS = ['pm_S1_VV', 'pm_S1_VH', 'rb_S1_VV', 'rb_S1_VH', 'sm_S1_VV', 'sm_S1_VH', 'S1_VV_std', 'S1_VH_std']


def get_sas_token(collection):
    url = f'https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}'
    req = urllib.request.Request(url, headers={'User-Agent': 'Singrauli-LULC-V21/1.0'})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read())
    return d['token']


def sign_href(href, token):
    return f"{href}{'&' if '?' in href else '?'}{token}"


def stac_search(collection, dt, query=None, limit=100):
    items = []
    body = {'collections': [collection], 'bbox': BBOX_WGS84, 'datetime': dt, 'limit': limit}
    if query:
        body['query'] = query
    url = 'https://planetarycomputer.microsoft.com/api/stac/v1/search'
    while url:
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(),
            headers={'Content-Type': 'application/json', 'User-Agent': 'Singrauli-LULC-V21/1.0'},
        )
        with urllib.request.urlopen(req, timeout=45) as r:
            d = json.loads(r.read())
        items.extend(d.get('features', []))
        next_link = next((lk for lk in d.get('links', []) if lk.get('rel') == 'next'), None)
        if next_link and len(items) < 400:
            if next_link.get('method') == 'POST' and next_link.get('body'):
                url = next_link['href']
                body = next_link['body']
            else:
                break
        else:
            break
    return items


def read_reproject_band(url, resampling, dtype=np.float32, nodata=0):
    """Read only the Singrauli-intersecting window of a remote COG and reproject to 20 m UTM 44N."""
    with rasterio.open(url) as src:
        # Transform destination UTM bounds to source CRS to read minimal window
        sb = transform_bounds('EPSG:32644', src.crs, *DST_BOUNDS, densify_pts=11)
        # Intersect with src bounds
        ix0, iy0 = max(sb[0], src.bounds.left), max(sb[1], src.bounds.bottom)
        ix1, iy1 = min(sb[2], src.bounds.right), min(sb[3], src.bounds.top)
        if ix1 <= ix0 or iy1 <= iy0:
            return None
        win = from_bounds(ix0, iy0, ix1, iy1, src.transform).round_offsets().round_lengths()
        # Pad window by 2 px for clean bilinear borders
        col_off = max(0, int(win.col_off) - 2)
        row_off = max(0, int(win.row_off) - 2)
        col_end = min(src.width, int(win.col_off + win.width) + 2)
        row_end = min(src.height, int(win.row_off + win.height) + 2)
        if col_end <= col_off or row_end <= row_off:
            return None
        rwin = rasterio.windows.Window(col_off, row_off, col_end - col_off, row_end - row_off)
        arr = src.read(1, window=rwin)
        w_transform = src.window_transform(rwin)
        dst = np.full((HEIGHT, WIDTH), nodata, dtype=dtype)
        reproject(
            source=arr,
            destination=dst,
            src_transform=w_transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=DST_TRANSFORM,
            dst_crs='EPSG:32644',
            dst_nodata=nodata,
            resampling=resampling,
        )
        return dst


def fill_spatial_nans(img):
    """Fill residual isolated NaN pixels via iterative 5x5 local mean, then global median."""
    arr = img.astype(np.float32, copy=True)
    nan_before = float(np.isnan(arr).mean())
    for size in (5, 11, 21):
        mask = np.isnan(arr)
        if not mask.any():
            break
        valid = (~mask).astype(np.float32)
        num = uniform_filter(np.where(mask, 0.0, arr), size=size, mode='nearest')
        den = uniform_filter(valid, size=size, mode='nearest')
        fill = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
        arr[mask & np.isfinite(fill)] = fill[mask & np.isfinite(fill)]
    if np.isnan(arr).any():
        med = float(np.nanmedian(arr))
        arr[np.isnan(arr)] = med
    return arr, nan_before


def strip_nanmedian(stack_paths, strip_rows=575):
    """Compute exact pixel-wise nanmedian from float32 .npy paths on disk with low RAM."""
    mmaps = [np.load(p, mmap_mode='r') for p in stack_paths]
    out = np.full((HEIGHT, WIDTH), np.nan, dtype=np.float32)
    for r0 in range(0, HEIGHT, strip_rows):
        r1 = min(r0 + strip_rows, HEIGHT)
        cube = np.stack([np.asarray(mm[r0:r1], dtype=np.float32) for mm in mmaps], axis=0)
        with np.errstate(all='ignore'):
            out[r0:r1] = np.nanmedian(cube, axis=0)
    return out


def strip_nanstd(stack_paths, strip_rows=575):
    """Compute exact pixel-wise nanstd from float32 .npy paths on disk with low RAM."""
    mmaps = [np.load(p, mmap_mode='r') for p in stack_paths]
    out = np.full((HEIGHT, WIDTH), np.nan, dtype=np.float32)
    for r0 in range(0, HEIGHT, strip_rows):
        r1 = min(r0 + strip_rows, HEIGHT)
        cube = np.stack([np.asarray(mm[r0:r1], dtype=np.float32) for mm in mmaps], axis=0)
        with np.errstate(all='ignore'):
            cnt = np.isfinite(cube).sum(axis=0)
            sd = np.nanstd(cube, axis=0)
            sd[cnt < 2] = np.nan
            out[r0:r1] = sd
    return out


def sample_patches(arr2d, xy, out_arr, ch_idx):
    """Bilinearly extract (N, 21, 21) at exact 10 m patch centres from 20 m grid."""
    offs_m = np.arange(-10, 11, dtype=np.float64) * 10.0  # -100..+100 m
    dy_px, dx_px = np.meshgrid(offs_m / GRID_RES, offs_m / GRID_RES, indexing='ij')
    row_c = (Y_TOP - xy[:, 1]) / GRID_RES - 0.5
    col_c = (xy[:, 0] - X0) / GRID_RES - 0.5
    assert row_c.min() >= 10 and row_c.max() <= HEIGHT - 11
    assert col_c.min() >= 10 and col_c.max() <= WIDTH - 11
    for s in range(0, len(xy), 4096):
        e = min(s + 4096, len(xy))
        rr = row_c[s:e, None, None] + dy_px[None, :, :]
        cc = col_c[s:e, None, None] + dx_px[None, :, :]
        out_arr[s:e, :, :, ch_idx] = map_coordinates(
            arr2d, [rr.ravel(), cc.ravel()], order=1, mode='nearest'
        ).reshape(e - s, 21, 21).astype(np.float32)


def sample_centers(arr2d, xy):
    row_c = (Y_TOP - xy[:, 1]) / GRID_RES - 0.5
    col_c = (xy[:, 0] - X0) / GRID_RES - 0.5
    return map_coordinates(arr2d, [row_c, col_c], order=1, mode='nearest').astype(np.float32)


def select_s2_items(items, max_dates=8):
    """Pick up to max_dates lowest-cloud dates well distributed per MGRS tile."""
    by_tile = defaultdict(list)
    for it in items:
        tile = it['properties'].get('s2:mgrs_tile', '')
        if tile in MGRS_TILES:
            by_tile[tile].append(it)
    chosen = []
    for tile in MGRS_TILES:
        cands = sorted(by_tile[tile], key=lambda x: (float(x['properties'].get('eo:cloud_cover', 99)), x['properties']['datetime']))
        # Deduplicate same date keeping lowest cloud
        seen_dates = set()
        uniq = []
        for it in cands:
            d = it['properties']['datetime'][:10]
            if d not in seen_dates:
                seen_dates.add(d)
                uniq.append(it)
        # Keep top 16 lowest cloud, then pick up to max_dates evenly in time for seasonal balance
        pool = sorted(uniq[:16], key=lambda x: x['properties']['datetime'])
        if len(pool) > max_dates:
            idxs = np.linspace(0, len(pool) - 1, max_dates).round().astype(int)
            pool = [pool[i] for i in sorted(set(idxs))]
        log(f'  S2 tile {tile}: {len(uniq)} dates avail -> selected {len(pool)} dates')
        chosen.extend(pool)
    return chosen


def extract_s2_rededge(data, tmp_dir):
    xy_sites = data['xy']
    xy_blind = data['blind']['xy']
    tr = data['tr']
    v2_pm_b8 = data['X21'][tr, 10, 10, 4].astype(np.float64)

    re_sites = np.empty((len(xy_sites), 21, 21, 9), dtype=np.float32)
    re_blind = np.empty((len(xy_blind), 21, 21, 9), dtype=np.float32)
    meta_s2 = {}

    ch_ptr = 0
    for s_idx, (stag, dt) in enumerate(SEASONS):
        log(f'=== S2 SEASON {stag} ({dt}) ===')
        token = get_sas_token('sentinel-2-l2a')
        items = stac_search('sentinel-2-l2a', dt, query={'eo:cloud_cover': {'lt': 30}}, limit=100)
        log(f'  STAC found {len(items)} items')
        chosen = select_s2_items(items, max_dates=8)

        # Group by date so multiple tiles from one pass mosaic cleanly without double counting
        by_date = defaultdict(list)
        for it in chosen:
            by_date[it['properties']['datetime'][:10]].append(it)

        band_keys = ['B06', 'B07', 'B8A'] + (['B08'] if stag == 'pm' else [])
        sdir = tmp_dir / f's2_{stag}'
        sdir.mkdir(exist_ok=True)
        day_paths = {b: [] for b in band_keys}
        baselines = set()
        n_ok, n_fail = 0, 0

        for d_str in sorted(by_date.keys()):
            day_arrs = {b: np.full((HEIGHT, WIDTH), np.nan, dtype=np.float32) for b in band_keys}
            used_any = False
            for it in by_date[d_str]:
                pb = str(it['properties'].get('s2:processing_baseline', '05.00'))
                baselines.add(pb)
                try:
                    pb_num = float(pb)
                except ValueError:
                    pb_num = 5.0
                offset = 1000.0 if pb_num >= 4.0 else 0.0
                try:
                    scl = read_reproject_band(sign_href(it['assets']['SCL']['href'], token), Resampling.nearest, dtype=np.uint8, nodata=0)
                    if scl is None:
                        continue
                    valid = np.isin(scl, KEEP_SCL)
                    for b in band_keys:
                        if b not in it['assets']:
                            continue
                        dn = read_reproject_band(sign_href(it['assets'][b]['href'], token), Resampling.bilinear, dtype=np.float32, nodata=0)
                        if dn is None:
                            continue
                        refl = np.clip((dn - offset) / 10000.0, 0.0, 1.5)
                        good = valid & (dn > 0) & np.isfinite(refl)
                        fill_mask = np.isnan(day_arrs[b]) & good
                        day_arrs[b][fill_mask] = refl[fill_mask]
                    used_any = True
                    n_ok += 1
                except Exception as exc:
                    n_fail += 1
                    log(f'  WARN S2 item {it.get("id")} failed: {type(exc).__name__}: {str(exc)[:120]}')
            if used_any:
                for b in band_keys:
                    p = sdir / f'{b}_{d_str}.npy'
                    np.save(p, day_arrs[b])
                    day_paths[b].append(p)

        log(f'  S2 {stag}: ok_items={n_ok} fail_items={n_fail} days={len(day_paths["B06"])} baselines={sorted(baselines)}')
        assert len(day_paths['B06']) >= 2, f'Too few valid S2 dates in {stag}'

        s_meta = dict(dates=len(day_paths['B06']), ok_items=n_ok, fail_items=n_fail, baselines=sorted(baselines), nan_before={})
        for b in ['B06', 'B07', 'B8A']:
            med = strip_nanmedian(day_paths[b])
            filled, nan_b = fill_spatial_nans(med)
            del med
            sample_patches(filled, xy_sites, re_sites, ch_ptr)
            sample_patches(filled, xy_blind, re_blind, ch_ptr)
            s_meta['nan_before'][b] = round(nan_b, 5)
            log(f'  EXTRACTED {RE_BANDS[ch_ptr]} nan_before={nan_b:.5f} range=[{float(filled.min()):.4f}, {float(filled.max()):.4f}]')
            del filled
            ch_ptr += 1

        if stag == 'pm':
            med8 = strip_nanmedian(day_paths['B08'])
            filled8, nan8 = fill_spatial_nans(med8)
            del med8
            pred8 = sample_centers(filled8, xy_sites[tr]).astype(np.float64)
            del filled8
            ok = np.isfinite(pred8) & np.isfinite(v2_pm_b8)
            r = float(np.corrcoef(pred8[ok], v2_pm_b8[ok])[0, 1])
            bias = float(np.mean(pred8[ok] - v2_pm_b8[ok]))
            rmse = float(np.sqrt(np.mean((pred8[ok] - v2_pm_b8[ok]) ** 2)))
            log(f'PARITY_S2_PM_B8 (train n={int(ok.sum())}) | r={r:.4f} | bias={bias:+.4f} | rmse={rmse:.4f} | nan_before={nan8:.5f}')
            s_meta['parity_pm_B8'] = dict(n=int(ok.sum()), r=r, bias=bias, rmse=rmse, nan_before=nan8)
            assert r > 0.85, f'S2 pm_B8 parity failed: r={r}'
            assert abs(bias) < 0.05, f'S2 pm_B8 bias failed: bias={bias}'

        meta_s2[stag] = s_meta
        shutil.rmtree(sdir, ignore_errors=True)

    assert np.isfinite(re_sites).all() and np.isfinite(re_blind).all()
    np.save(OUT / 'rededge9_sites.npy', re_sites)
    np.save(OUT / 'rededge9_blind.npy', re_blind)
    del re_sites, re_blind
    return meta_s2


def select_s1_items(items, max_scenes=16):
    """Pick up to max_scenes distributed across relative orbits and dates."""
    by_orb = defaultdict(list)
    for it in items:
        orb = it['properties'].get('sat:relative_orbit', it['properties'].get('s1:orbit_state', 'unk'))
        by_orb[orb].append(it)
    for orb in by_orb:
        by_orb[orb].sort(key=lambda x: x['properties']['datetime'])
    if len(items) <= max_scenes:
        return items
    picked = []
    # Take evenly spaced scenes from each orbit proportionally
    for orb, lst in sorted(by_orb.items(), key=lambda kv: str(kv[0])):
        k = max(2, round(max_scenes * len(lst) / len(items)))
        if len(lst) <= k:
            picked.extend(lst)
        else:
            idxs = np.linspace(0, len(lst) - 1, k).round().astype(int)
            picked.extend([lst[i] for i in sorted(set(idxs))])
    # Deduplicate by id and cap
    seen = set()
    uniq = []
    for it in picked:
        if it['id'] not in seen:
            seen.add(it['id'])
            uniq.append(it)
    return uniq[:max_scenes + 4]


def extract_s1_radar(data, tmp_dir):
    xy_sites = data['xy']
    xy_blind = data['blind']['xy']
    tr = data['tr']
    v2_vv = data['X21'][tr, 10, 10, 30].astype(np.float64)

    rad_sites = np.empty((len(xy_sites), 21, 21, 8), dtype=np.float32)
    rad_blind = np.empty((len(xy_blind), 21, 21, 8), dtype=np.float32)
    all_vv_paths, all_vh_paths = [], []
    meta_s1 = {}
    rdir = tmp_dir / 's1_all'
    rdir.mkdir(exist_ok=True)

    ch_ptr = 0
    for stag, dt in SEASONS:
        log(f'=== S1 RTC SEASON {stag} ({dt}) ===')
        token = get_sas_token('sentinel-1-rtc')
        items = stac_search('sentinel-1-rtc', dt, limit=100)
        chosen = select_s1_items(items, max_scenes=16)
        log(f'  STAC found {len(items)} S1 RTC items -> selected {len(chosen)}')

        s_vv_paths, s_vh_paths = [], []
        n_ok, n_fail = 0, 0
        raw_medians = []
        for idx, it in enumerate(chosen):
            try:
                vv_lin = read_reproject_band(sign_href(it['assets']['vv']['href'], token), Resampling.bilinear, dtype=np.float32, nodata=np.nan)
                vh_lin = read_reproject_band(sign_href(it['assets']['vh']['href'], token), Resampling.bilinear, dtype=np.float32, nodata=np.nan)
                if vv_lin is None or vh_lin is None:
                    continue
                valid_vv = np.isfinite(vv_lin) & (vv_lin > 1e-6)
                valid_vh = np.isfinite(vh_lin) & (vh_lin > 1e-6)
                if valid_vv.sum() < 10000:
                    continue
                if len(raw_medians) < 3:
                    med_lin = float(np.median(vv_lin[valid_vv]))
                    raw_medians.append(med_lin)
                    assert 1e-4 < med_lin < 2.0, f'Unexpected S1 RTC linear scale: {med_lin}'
                vv_db = np.full((HEIGHT, WIDTH), np.nan, dtype=np.float32)
                vh_db = np.full((HEIGHT, WIDTH), np.nan, dtype=np.float32)
                vv_db[valid_vv] = 10.0 * np.log10(vv_lin[valid_vv])
                vh_db[valid_vh] = 10.0 * np.log10(vh_lin[valid_vh])
                del vv_lin, vh_lin
                pv = rdir / f'{stag}_vv_{idx:02d}.npy'
                ph = rdir / f'{stag}_vh_{idx:02d}.npy'
                np.save(pv, vv_db)
                np.save(ph, vh_db)
                del vv_db, vh_db
                s_vv_paths.append(pv)
                s_vh_paths.append(ph)
                all_vv_paths.append(pv)
                all_vh_paths.append(ph)
                n_ok += 1
            except Exception as exc:
                n_fail += 1
                log(f'  WARN S1 item {it.get("id")} failed: {type(exc).__name__}: {str(exc)[:120]}')

        log(f'  S1 {stag}: ok={n_ok} fail={n_fail} sample_lin_medians={[round(m, 4) for m in raw_medians]}')
        assert n_ok >= 3, f'Too few valid S1 scenes in {stag}'
        s_meta = dict(ok=n_ok, fail=n_fail, nan_before={})
        for pol, paths in (('VV', s_vv_paths), ('VH', s_vh_paths)):
            med = strip_nanmedian(paths)
            filled, nan_b = fill_spatial_nans(med)
            del med
            sample_patches(filled, xy_sites, rad_sites, ch_ptr)
            sample_patches(filled, xy_blind, rad_blind, ch_ptr)
            s_meta['nan_before'][pol] = round(nan_b, 5)
            log(f'  EXTRACTED {RADAR_BANDS[ch_ptr]} nan_before={nan_b:.5f} range=[{float(filled.min()):.2f}, {float(filled.max()):.2f}]')
            del filled
            ch_ptr += 1
        meta_s1[stag] = s_meta

    # Oct-May temporal std dev + V2 parity check on annual VV median
    log('=== S1 OCT-MAY STD DEV & PARITY ===')
    vv_ann = strip_nanmedian(all_vv_paths)
    vv_ann_filled, vv_ann_nan = fill_spatial_nans(vv_ann)
    del vv_ann
    pred_vv = sample_centers(vv_ann_filled, xy_sites[tr]).astype(np.float64)
    del vv_ann_filled
    ok = np.isfinite(pred_vv) & np.isfinite(v2_vv)
    r = float(np.corrcoef(pred_vv[ok], v2_vv[ok])[0, 1])
    bias = float(np.mean(pred_vv[ok] - v2_vv[ok]))
    rmse = float(np.sqrt(np.mean((pred_vv[ok] - v2_vv[ok]) ** 2)))
    log(f'PARITY_S1_VV (train n={int(ok.sum())}) | r={r:.4f} | bias={bias:+.3f} dB | rmse={rmse:.3f} dB | nan_before={vv_ann_nan:.5f}')
    meta_s1['parity_annual_VV'] = dict(n=int(ok.sum()), r=r, bias=bias, rmse=rmse, nan_before=vv_ann_nan)
    assert r > 0.60, f'S1 VV parity failed: r={r}'
    assert vv_ann_nan < 0.01, f'S1 VV too many NaNs: {vv_ann_nan}'

    for pol, paths in (('VV', all_vv_paths), ('VH', all_vh_paths)):
        sd = strip_nanstd(paths)
        filled, nan_b = fill_spatial_nans(sd)
        del sd
        np.clip(filled, 0.0, 20.0, out=filled)
        sample_patches(filled, xy_sites, rad_sites, ch_ptr)
        sample_patches(filled, xy_blind, rad_blind, ch_ptr)
        meta_s1[f'{pol}_std_nan_before'] = round(nan_b, 5)
        log(f'  EXTRACTED {RADAR_BANDS[ch_ptr]} nan_before={nan_b:.5f} range=[{float(filled.min()):.2f}, {float(filled.max()):.2f}]')
        del filled
        ch_ptr += 1

    shutil.rmtree(rdir, ignore_errors=True)
    assert np.isfinite(rad_sites).all() and np.isfinite(rad_blind).all()
    np.save(OUT / 'radar8_sites.npy', rad_sites)
    np.save(OUT / 'radar8_blind.npy', rad_blind)
    del rad_sites, rad_blind
    return meta_s1


def main():
    data = load_v2_21x21(Path('/kaggle/input'), load_blind=True)
    save_roles(OUT, data)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        meta_s2 = extract_s2_rededge(data, tmp_dir)
        meta_s1 = extract_s1_radar(data, tmp_dir)
    meta = dict(
        rededge_bands=RE_BANDS,
        radar_bands=RADAR_BANDS,
        source='Microsoft Planetary Computer STAC (sentinel-2-l2a & sentinel-1-rtc)',
        grid=dict(crs='EPSG:32644', x0=X0, y_top=Y_TOP, res=GRID_RES, width=WIDTH, height=HEIGHT),
        split_fingerprint=data['fingerprint'],
        s2=meta_s2,
        s1=meta_s1,
    )
    (OUT / 'stac_meta.json').write_text(json.dumps(meta, indent=2))
    log('FINISHED stac17')


if __name__ == '__main__':
    main()
