"""Job A1: Extract 6 Copernicus DEM GLO-30 terrain channels on exact V2 21x21 grids.

Public AWS COGs (no credentials needed). Runs purely on Kaggle CPU.
Outputs:
  terrain6_sites.npy  (46114, 21, 21, 6) float32
  terrain6_blind.npy  (510, 21, 21, 6) float32
  terrain6_meta.json, roles.npz
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

if not importlib.util.find_spec('rasterio'):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', 'rasterio'])

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter

from v21_common import NAMES, load_v2_21x21, log, save_roles

OUT = Path('/kaggle/working')
OUT.mkdir(parents=True, exist_ok=True)

X0, Y_TOP = 580000.0, 2740000.0
RES = 10.0
WIDTH, HEIGHT = 11000, 11500
DST_TRANSFORM = from_origin(X0, Y_TOP, RES, RES)
BANDS = ['DEM_elev', 'DEM_slope', 'DEM_tpi50', 'DEM_tpi150', 'DEM_tpi500', 'DEM_roughness']


def download_tiles(tmp_dir):
    paths = []
    for lat in (23, 24):
        for lon in (81, 82):
            name = f'Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM'
            url = f'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif'
            dst = tmp_dir / f'{name}.tif'
            log('DOWNLOADING', url)
            req = urllib.request.Request(url, headers={'User-Agent': 'Singrauli-LULC-V21/1.0'})
            with urllib.request.urlopen(req, timeout=120) as resp, dst.open('wb') as f:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            log('DOWNLOADED', dst.name, f'{dst.stat().st_size / 1e6:.1f} MB')
            paths.append(dst)
    return paths


def sample_patches(arr2d, xy, out_arr, ch_idx):
    """Bilinearly extract (N, 21, 21) into out_arr[..., ch_idx] on 10 m grid."""
    offs = np.arange(-10, 11, dtype=np.float64)
    dy_grid, dx_grid = np.meshgrid(offs, offs, indexing='ij')  # (21, 21) north-to-south, west-to-east
    row_c = (Y_TOP - xy[:, 1]) / RES - 0.5
    col_c = (xy[:, 0] - X0) / RES - 0.5
    assert row_c.min() >= 15 and row_c.max() <= HEIGHT - 16, (row_c.min(), row_c.max())
    assert col_c.min() >= 15 and col_c.max() <= WIDTH - 16, (col_c.min(), col_c.max())
    for s in range(0, len(xy), 4096):
        e = min(s + 4096, len(xy))
        rr = row_c[s:e, None, None] + dy_grid[None, :, :]
        cc = col_c[s:e, None, None] + dx_grid[None, :, :]
        out_arr[s:e, :, :, ch_idx] = map_coordinates(
            arr2d, [rr.ravel(), cc.ravel()], order=1, mode='nearest'
        ).reshape(e - s, 21, 21).astype(np.float32)


def main():
    data = load_v2_21x21(Path('/kaggle/input'), load_blind=True)
    save_roles(OUT, data)
    xy_sites = data['xy']
    xy_blind = data['blind']['xy']
    tr = data['tr']
    y = data['y']

    with tempfile.TemporaryDirectory() as tmp:
        tile_paths = download_tiles(Path(tmp))
        srcs = [rasterio.open(p) for p in tile_paths]
        try:
            mosaic, src_transform = merge(srcs)
            src_crs = srcs[0].crs
            src_nodata = srcs[0].nodata
        finally:
            for s in srcs:
                s.close()
        src_dem = mosaic[0].astype(np.float32)
        del mosaic
        log('MOSAIC_WGS84', src_dem.shape, src_crs, 'range=', float(np.nanmin(src_dem)), float(np.nanmax(src_dem)))

        dem = np.full((HEIGHT, WIDTH), np.nan, dtype=np.float32)
        reproject(
            source=src_dem,
            destination=dem,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=src_nodata,
            dst_transform=DST_TRANSFORM,
            dst_crs='EPSG:32644',
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        del src_dem

    nan_frac = float(np.isnan(dem).mean())
    log('DEM_UTM44N', dem.shape, 'nan_frac=', nan_frac, 'min=', float(np.nanmin(dem)), 'max=', float(np.nanmax(dem)))
    assert nan_frac < 0.001, f'Unexpected DEM NaNs: {nan_frac}'
    if nan_frac > 0:
        med = float(np.nanmedian(dem))
        np.nan_to_num(dem, copy=False, nan=med)

    sites_out = np.empty((len(xy_sites), 21, 21, len(BANDS)), dtype=np.float32)
    blind_out = np.empty((len(xy_blind), 21, 21, len(BANDS)), dtype=np.float32)

    # 0: DEM_elev
    sample_patches(dem, xy_sites, sites_out, 0)
    sample_patches(dem, xy_blind, blind_out, 0)
    log('EXTRACTED DEM_elev')

    # 1: DEM_slope (degrees)
    gy, gx = np.gradient(dem, RES)
    slope = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy))).astype(np.float32)
    del gy, gx
    sample_patches(slope, xy_sites, sites_out, 1)
    sample_patches(slope, xy_blind, blind_out, 1)
    del slope
    log('EXTRACTED DEM_slope')

    # 2, 3, 4: Gaussian TPI at 50 m, 150 m, 500 m
    for idx, sigma in ((2, 5.0), (3, 15.0), (4, 50.0)):
        smooth = gaussian_filter(dem, sigma=sigma, mode='nearest').astype(np.float32)
        tpi = (dem - smooth).astype(np.float32)
        del smooth
        sample_patches(tpi, xy_sites, sites_out, idx)
        sample_patches(tpi, xy_blind, blind_out, idx)
        del tpi
        log(f'EXTRACTED {BANDS[idx]}')

    # 5: Local 50 m elevation std (roughness)
    m1 = uniform_filter(dem.astype(np.float64), size=5, mode='nearest')
    m2 = uniform_filter((dem.astype(np.float64)) ** 2, size=5, mode='nearest')
    rough = np.sqrt(np.maximum(0.0, m2 - m1 * m1)).astype(np.float32)
    del m1, m2, dem
    sample_patches(rough, xy_sites, sites_out, 5)
    sample_patches(rough, xy_blind, blind_out, 5)
    del rough
    log('EXTRACTED DEM_roughness')

    # Sanity assertions
    assert np.isfinite(sites_out).all(), 'Non-finite values in terrain6_sites'
    assert np.isfinite(blind_out).all(), 'Non-finite values in terrain6_blind'
    elev_s = sites_out[..., 0]
    slope_s = sites_out[..., 1]
    assert elev_s.min() >= 100.0 and elev_s.max() <= 1100.0, (float(elev_s.min()), float(elev_s.max()))
    assert slope_s.min() >= 0.0 and slope_s.max() <= 75.0, (float(slope_s.min()), float(slope_s.max()))

    # Train-only diagnostic: verify Active mining vs Overburden dump separation
    log('--- TRAIN-ONLY TERRAIN CLASS MEANS (163 train blocks, centre pixel) ---')
    stats = {}
    for c_idx, cname in enumerate(NAMES):
        m = tr[y[tr] == c_idx]
        vals = sites_out[m, 10, 10, :]
        means = [round(float(vals[:, k].mean()), 3) for k in range(len(BANDS))]
        stats[cname] = dict(n=int(len(m)), mean=dict(zip(BANDS, means)))
        log(f'{cname:18s} n={len(m):5d} elev={means[0]:6.1f} slope={means[1]:5.2f} '
            f'tpi50={means[2]:+6.2f} tpi150={means[3]:+6.2f} tpi500={means[4]:+6.2f} rough={means[5]:5.2f}')

    np.save(OUT / 'terrain6_sites.npy', sites_out)
    np.save(OUT / 'terrain6_blind.npy', blind_out)
    meta = dict(
        bands=BANDS,
        source='AWS Copernicus DEM GLO-30 (N23/N24, E081/E082)',
        crs='EPSG:32644',
        grid=dict(x0=X0, y_top=Y_TOP, res=RES, width=WIDTH, height=HEIGHT),
        split_fingerprint=data['fingerprint'],
        sites_shape=list(sites_out.shape),
        blind_shape=list(blind_out.shape),
        ranges={b: [float(sites_out[..., i].min()), float(sites_out[..., i].max())] for i, b in enumerate(BANDS)},
        train_class_means=stats,
    )
    (OUT / 'terrain6_meta.json').write_text(json.dumps(meta, indent=2))
    log('FINISHED terrain6', sites_out.shape, blind_out.shape)


if __name__ == '__main__':
    main()
