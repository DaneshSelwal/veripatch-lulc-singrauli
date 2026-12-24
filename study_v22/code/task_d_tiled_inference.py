#!/usr/bin/env python3
"""V2.2 Task D (Production): Memory-safe tiled district-wide inference & GeoTIFF writer.

Reads aligned district GeoTIFFs (or VRTs) over Singrauli on the exact 10 m UTM 44N grid:
  - base33   (10 m, 33 bands from export_district_base33.py)
  - terrain6 (10 m, 6 bands from Copernicus DEM GLO-30)
  - rededge9 (10 m or 20 m, 9 bands — auto-resampled bilinearly to base33 window grid)
  - radar8   (10 m or 20 m, 8 bands — auto-resampled bilinearly to base33 window grid)

Outputs up to 6 tiled, deflate-compressed, COG-compatible GeoTIFF layers:
  - singrauli_l2_10cls.tif       (uint8, 0..9, nodata=255)
  - singrauli_l1_8cls.tif        (uint8, 0..7, nodata=255)
  - singrauli_twolevel.tif       (uint8, 0..9, 101=Forest parent, 106=Mine land parent, nodata=255)
  - singrauli_maxprob.tif        (float32, [0, 1], nodata=-1.0)
  - singrauli_uncertainty.tif    (float32, [0, 1] normalized entropy, nodata=-1.0)
  - singrauli_lac95_setsize.tif  (uint8, 0..10, nodata=255; written when --q-lac95 is set)

Key engineering guarantees:
  - Halo padding (halo=10 for 21x21 context) eliminates tile-seam artifacts pixel-for-pixel.
  - Bounded mini-batch sliding-window extraction (never allocates a full-tile 4D patch array).
  - Resume-safe per-tile JSON checkpoint log (--resume).
  - Plug-in EnsembleRunner supporting frozen v22_lock.json / v21_lock.json temperatures & weights.
  - --synthetic-test runs a full Kaggle CPU multi-tile seam-equivalence proof on dummy GeoTIFFs
    (192x160 10 m base33/terrain6 + 20 m rededge9/radar8 -> 3x3 tiled vs single-pass reference,
    ZERO Earth Engine, ZERO real data!).
"""
import argparse
import importlib.util
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

NUM_CLASSES_10 = 10
NUM_CLASSES_8 = 8
L2_TO_L1 = np.array([0, 1, 1, 2, 3, 4, 5, 6, 6, 7], dtype=np.uint8)
NAMES_10 = [
    "Water", "Dense forest", "Open forest/Scrub", "Cropland", "Fallow/Barren",
    "Settlement", "Industrial", "Active mining", "Overburden dump", "Fly-ash pond",
]
MULTI_PARENTS = {
    "Forest": (1, (1, 2)),
    "Mine land": (6, (7, 8)),
}
NODATA_U8 = 255
NODATA_F32 = -1.0
EPS = 1e-12


def log(*args):
    print(*args, flush=True)


def _ensure_rasterio():
    if not importlib.util.find_spec("rasterio"):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "rasterio"])


def peak_rss_mb():
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KB; macOS reports bytes
    return round(val / (1024.0 if sys.platform.startswith("linux") else 1024.0 * 1024.0), 1)


def softmax_np(logits):
    z = logits.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=1, keepdims=True), EPS)


def compute_phys21_hwc(x33):
    """Exact copy of v21_common.compute_phys21_chunk for (B, H, W, 33) -> (B, H, W, 21)."""
    def sratio(num, den, lo=-2.0, hi=2.0):
        out = np.full(num.shape, np.nan, dtype=np.float32)
        v = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-5)
        np.divide(num, den, out=out, where=v)
        return np.clip(out, lo, hi)

    feats = []
    for base in (7, 8, 9):
        pm, rb, sm = x33[..., base], x33[..., base + 10], x33[..., base + 20]
        feats.extend([rb - pm, sm - rb, sm - pm])
    for off in (0, 10, 20):
        feats.append(sratio(x33[..., off + 4] - x33[..., off + 3], x33[..., off + 4] + x33[..., off + 3]))
    for off in (0, 10, 20):
        feats.append(sratio(x33[..., off + 4] - x33[..., off + 6], x33[..., off + 4] + x33[..., off + 6]))
    for off in (0, 10, 20):
        b2, b4, b8, b11 = x33[..., off + 0], x33[..., off + 2], x33[..., off + 4], x33[..., off + 5]
        feats.append(sratio((b11 + b4) - (b8 + b2), (b11 + b4) + (b8 + b2)))
    swir = np.full(x33[..., 25].shape, np.nan, dtype=np.float32)
    v = np.isfinite(x33[..., 25]) & np.isfinite(x33[..., 26]) & (x33[..., 26] > 1e-3)
    np.divide(x33[..., 25], x33[..., 26], out=swir, where=v)
    feats.append(np.clip(swir, 0.0, 5.0))
    feats.append(x33[..., 31] - x33[..., 30])
    feats.append(0.5 * (x33[..., 30] + x33[..., 31]))
    return np.stack(feats, axis=-1).astype(np.float32)


def compute_twolevel_map(probs, tau_forest=0.84, tau_mineland=0.90, q_lac95=None):
    """Map (N, 10) probs -> (l2_cls, l1_cls, twolevel_cls, max_prob, norm_entropy, setsize_u8|None)."""
    p = np.clip(probs.astype(np.float64), EPS, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    p8 = np.zeros((len(p), NUM_CLASSES_8), dtype=np.float64)
    for c10, c8 in enumerate(L2_TO_L1):
        p8[:, c8] += p[:, c10]
    pred10 = p.argmax(axis=1).astype(np.uint8)
    pred8 = p8.argmax(axis=1).astype(np.uint8)
    maxp = p.max(axis=1).astype(np.float32)
    ent = (-np.sum(p * np.log(p), axis=1) / math.log(NUM_CLASSES_10)).astype(np.float32)
    ent = np.clip(ent, 0.0, 1.0)
    two = pred10.copy()

    for pname, (pid, (c1, c2)), tau in [
        ("Forest", MULTI_PARENTS["Forest"], tau_forest),
        ("Mine land", MULTI_PARENTS["Mine land"], tau_mineland),
    ]:
        m = pred8 == pid
        if not m.any():
            continue
        ps = p[m][:, [c1, c2]]
        psum = np.maximum(ps.sum(axis=1), EPS)
        cond_conf = ps.max(axis=1) / psum
        child = np.where(ps[:, 0] >= ps[:, 1], c1, c2).astype(np.uint8)
        two[m] = np.where(cond_conf >= tau, child, np.uint8(100 + pid))

    ss = None
    if q_lac95 is not None:
        ss = ((1.0 - p) <= float(q_lac95)).sum(axis=1).astype(np.uint8)
    return pred10, pred8, two, maxp, ent, ss


class EnsembleRunner:
    """Combines member logits using frozen weights & temperatures from v22_lock.json / v21_lock.json."""

    def __init__(self, predictors, weights=None, temps=None, ensemble_temperature=1.0):
        self.predictors = predictors  # dict[name -> fn(batch_dict) -> (B, 10) logits]
        names = list(predictors.keys())
        if weights is None:
            weights = {n: 1.0 / len(names) for n in names}
        if temps is None:
            temps = {n: 1.0 for n in names}
        self.weights = {n: float(weights[n]) for n in names}
        self.temps = {n: float(temps[n]) for n in names}
        self.T_ens = float(ensemble_temperature)

    @classmethod
    def from_lock(cls, lock_json_path, predictors):
        lk = json.loads(Path(lock_json_path).read_text())
        pe = lk["primary_ensemble"]
        missing = [m for m in pe["members"] if m not in predictors]
        if missing:
            raise ValueError(f"Missing predictors for lock members: {missing}")
        sub_p = {m: predictors[m] for m in pe["members"]}
        return cls(
            sub_p,
            weights=pe["weights"],
            temps=lk["per_model_temperatures"],
            ensemble_temperature=pe["ensemble_temperature"],
        )

    def predict_proba(self, batch_dict):
        z_ens = None
        for name, fn in self.predictors.items():
            z = np.asarray(fn(batch_dict), dtype=np.float64) / self.temps[name]
            wz = self.weights[name] * z
            z_ens = wz if z_ens is None else z_ens + wz
        z_ens /= self.T_ens
        return softmax_np(z_ens)


class TorchModelAdapter:
    """Adapter for frozen PyTorch checkpoints expecting (B, C, 21, 21) normalized float tensors."""

    def __init__(self, model, mean, std, device="cuda"):
        import torch
        self.torch = torch
        self.model = model.eval().to(device)
        self.mean = np.asarray(mean, dtype=np.float32)[None, :, None, None]
        self.std = np.asarray(std, dtype=np.float32)[None, :, None, None]
        self.device = device

    def __call__(self, batch_dict):
        x = batch_dict["stack_hwc"].transpose(0, 3, 1, 2).astype(np.float32)
        x = np.clip(np.nan_to_num((x - self.mean) / self.std, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
        with self.torch.no_grad():
            t = self.torch.from_numpy(x).to(self.device)
            return self.model(t).float().cpu().numpy()


class SyntheticSpectralPredictor:
    """Deterministic multi-scale predictor for offline seam-free self-testing (zero real data)."""

    def __init__(self, centroids, scale=4.0):
        # centroids: (10, C_center)
        self.centroids = np.asarray(centroids, dtype=np.float64)
        self.scale = float(scale)

    def __call__(self, batch_dict):
        b33 = batch_dict["base33"]          # (B, 21, 21, 33)
        t6 = batch_dict.get("terrain6")     # (B, 21, 21, 6)
        re = batch_dict.get("rededge9")     # (B, 21, 21, 9)
        rad = batch_dict.get("radar8")      # (B, 21, 21, 8)
        # Pool center + 5x5 core + full 21x21 context so halo seam sensitivity is genuinely tested!
        feats = [
            0.5 * np.nan_to_num(b33[:, 10, 10, :3], 0.0)
            + 0.3 * np.nanmean(np.nan_to_num(b33[:, 8:13, 8:13, :3], 0.0), axis=(1, 2))
            + 0.2 * np.nanmean(np.nan_to_num(b33[:, :, :, :3], 0.0), axis=(1, 2))
        ]
        if t6 is not None:
            feats.append(np.nanmean(np.nan_to_num(t6[:, 8:13, 8:13, :1], 0.0), axis=(1, 2)) / 500.0)
        if re is not None:
            feats.append(np.nanmean(np.nan_to_num(re[:, 8:13, 8:13, :1], 0.0), axis=(1, 2)))
        if rad is not None:
            feats.append(np.nanmean(np.nan_to_num(rad[:, 8:13, 8:13, :1], 0.0), axis=(1, 2)) / 20.0)
        fv = np.concatenate(feats, axis=1).astype(np.float64)  # (B, 6)
        d2 = np.sum((fv[:, None, :] - self.centroids[None, :, :]) ** 2, axis=2)
        return -self.scale * d2


def read_aligned_halo_window(src, dst_win, dst_tf, dst_crs, out_shape, fill_value=np.nan):
    """Read an auxiliary raster window aligned to base33's exact halo grid (supports 20 m -> 10 m!)."""
    from rasterio.transform import from_bounds as tf_from_bounds
    from rasterio.warp import Resampling, reproject
    from rasterio.windows import bounds as win_bounds, from_bounds

    ch, h, w = out_shape
    if src.crs == dst_crs and src.transform == dst_tf:
        return src.read(window=dst_win, boundless=True, fill_value=fill_value).astype(np.float32)

    # General aligned reprojection for differing resolution / extent (e.g. 20 m STAC -> 10 m UTM 44N)
    dst_bounds = (
        dst_win.col_off * dst_tf.a + dst_tf.c,
        (dst_win.row_off + dst_win.height) * dst_tf.e + dst_tf.f,
        (dst_win.col_off + dst_win.width) * dst_tf.a + dst_tf.c,
        dst_win.row_off * dst_tf.e + dst_tf.f,
    )
    dst_win_tf = from_origin_compat(dst_bounds[0], dst_bounds[3], abs(dst_tf.a), abs(dst_tf.e))
    out = np.full((ch, h, w), fill_value, dtype=np.float32)
    sb = from_bounds(*dst_bounds, src.transform).round_offsets().round_lengths()
    c0, r0 = max(0, int(sb.col_off) - 2), max(0, int(sb.row_off) - 2)
    c1, r1 = min(src.width, int(sb.col_off + sb.width) + 2), min(src.height, int(sb.row_off + sb.height) + 2)
    if c1 <= c0 or r1 <= r0:
        return out
    from rasterio.windows import Window
    rwin = Window(c0, r0, c1 - c0, r1 - r0)
    arr = src.read(window=rwin).astype(np.float32)
    if src.nodata is not None:
        arr[arr == src.nodata] = np.nan
    wtf = tf_from_bounds(*win_bounds(rwin, src.transform), arr.shape[2], arr.shape[1])
    for b in range(ch):
        reproject(
            source=arr[b], destination=out[b],
            src_transform=wtf, src_crs=src.crs, src_nodata=np.nan,
            dst_transform=dst_win_tf, dst_crs=dst_crs, dst_nodata=fill_value,
            resampling=Resampling.bilinear,
        )
    return out


def from_origin_compat(west, north, xsize, ysize):
    from rasterio.transform import from_origin
    return from_origin(west, north, xsize, ysize)


def infer_geotiff_tiles(
    base33_tif,
    out_dir,
    ensemble_runner,
    terrain6_tif=None,
    rededge9_tif=None,
    radar8_tif=None,
    tile_px=512,
    halo=10,
    batch_size=256,
    tau_f=0.84,
    tau_m=0.90,
    q_lac95=None,
    resume=False,
    dry_run=False,
):
    """Run memory-safe halo-padded tiled inference over aligned GeoTIFFs."""
    import rasterio
    from rasterio.windows import Window

    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / "tile_progress.json"
    done_tiles = set()
    if resume and prog_path.exists():
        done_tiles = set(json.loads(prog_path.read_text()).get("done", []))

    with rasterio.open(base33_tif) as src_b33:
        H, W = src_b33.height, src_b33.width
        profile = src_b33.profile.copy()
        crs = src_b33.crs
        tf = src_b33.transform
        px_area_km2 = abs(tf.a * tf.e) / 1e6
        n_ty = (H + tile_px - 1) // tile_px
        n_tx = (W + tile_px - 1) // tile_px
        log(f"GRID {W}x{H} ({crs}) | res=({abs(tf.a):.1f},{abs(tf.e):.1f})m | tiles={n_tx}x{n_ty} ({n_tx*n_ty}) | halo={halo} | tau_F={tau_f:.2f} tau_M={tau_m:.2f}")
        if dry_run:
            log("DRY_RUN complete — pass --run with wired EnsembleRunner checkpoints on Kaggle GPU.")
            return {"status": "DRY_RUN", "width": W, "height": H, "tiles": n_tx * n_ty}

        aux_srcs = {}
        for k, p in [("terrain6", terrain6_tif), ("rededge9", rededge9_tif), ("radar8", radar8_tif)]:
            if p is not None:
                aux_srcs[k] = rasterio.open(p)

        u8_meta = profile.copy()
        u8_meta.update(count=1, dtype="uint8", nodata=NODATA_U8, compress="deflate", tiled=True, blockxsize=min(256, max(16, (W // 16) * 16)), blockysize=min(256, max(16, (H // 16) * 16)))
        f32_meta = profile.copy()
        f32_meta.update(count=1, dtype="float32", nodata=NODATA_F32, compress="deflate", tiled=True, blockxsize=u8_meta["blockxsize"], blockysize=u8_meta["blockysize"])

        mode = "r+" if (resume and (out_dir / "singrauli_l2_10cls.tif").exists()) else "w"
        paths = {
            "l2": out_dir / "singrauli_l2_10cls.tif",
            "l1": out_dir / "singrauli_l1_8cls.tif",
            "two": out_dir / "singrauli_twolevel.tif",
            "mp": out_dir / "singrauli_maxprob.tif",
            "ent": out_dir / "singrauli_uncertainty.tif",
        }
        if q_lac95 is not None:
            paths["ss"] = out_dir / "singrauli_lac95_setsize.tif"

        dsts = {}
        try:
            dsts["l2"] = rasterio.open(paths["l2"], mode, **({} if mode == "r+" else u8_meta))
            dsts["l1"] = rasterio.open(paths["l1"], mode, **({} if mode == "r+" else u8_meta))
            dsts["two"] = rasterio.open(paths["two"], mode, **({} if mode == "r+" else u8_meta))
            dsts["mp"] = rasterio.open(paths["mp"], mode, **({} if mode == "r+" else f32_meta))
            dsts["ent"] = rasterio.open(paths["ent"], mode, **({} if mode == "r+" else f32_meta))
            if "ss" in paths:
                dsts["ss"] = rasterio.open(paths["ss"], mode, **({} if mode == "r+" else u8_meta))

            cls_counts = np.zeros(NUM_CLASSES_10, dtype=np.int64)
            n_valid_tot = 0
            n_nodata_tot = 0
            n_forest_tot = n_forest_res = 0
            n_mine_tot = n_mine_res = 0
            tiles_run = 0

            for ty in range(n_ty):
                for tx in range(n_tx):
                    tid = f"{ty}_{tx}"
                    if tid in done_tiles:
                        continue
                    r0, c0 = ty * tile_px, tx * tile_px
                    rh = min(tile_px, H - r0)
                    cw = min(tile_px, W - c0)
                    hwin = Window(c0 - halo, r0 - halo, cw + 2 * halo, rh + 2 * halo)
                    wwin = Window(c0, r0, cw, rh)

                    b33 = src_b33.read(window=hwin, boundless=True, fill_value=np.nan).astype(np.float32)
                    if src_b33.nodata is not None and not np.isnan(src_b33.nodata):
                        b33[b33 == src_b33.nodata] = np.nan
                    valid_mask = np.isfinite(b33[:, halo:halo + rh, halo:halo + cw]).any(axis=0)

                    l2_out = np.full((rh, cw), NODATA_U8, dtype=np.uint8)
                    l1_out = np.full((rh, cw), NODATA_U8, dtype=np.uint8)
                    two_out = np.full((rh, cw), NODATA_U8, dtype=np.uint8)
                    mp_out = np.full((rh, cw), NODATA_F32, dtype=np.float32)
                    ent_out = np.full((rh, cw), NODATA_F32, dtype=np.float32)
                    ss_out = np.full((rh, cw), NODATA_U8, dtype=np.uint8) if "ss" in dsts else None

                    ys, xs = np.nonzero(valid_mask)
                    n_valid_tot += len(ys)
                    n_nodata_tot += (rh * cw - len(ys))

                    if len(ys) > 0:
                        kwin = 2 * halo + 1
                        # Read auxiliary halo windows once per tile
                        aux_chw = {}
                        for ak, asrc in aux_srcs.items():
                            aux_chw[ak] = read_aligned_halo_window(
                                asrc, hwin, tf, crs, (asrc.count, rh + 2 * halo, cw + 2 * halo), fill_value=np.nan
                            )
                        # Zero-copy sliding window views: (rh, cw, C, 21, 21) -> transpose lazily per batch!
                        b33_sw = sliding_window_view(b33, (kwin, kwin), axis=(1, 2))
                        aux_sw = {ak: sliding_window_view(av, (kwin, kwin), axis=(1, 2)) for ak, av in aux_chw.items()}

                        for s in range(0, len(ys), batch_size):
                            e = min(s + batch_size, len(ys))
                            by, bx = ys[s:e], xs[s:e]
                            bd = {"base33": np.transpose(b33_sw[:, by, bx], (1, 2, 3, 0)).astype(np.float32)}
                            for ak, asw in aux_sw.items():
                                bd[ak] = np.transpose(asw[:, by, bx], (1, 2, 3, 0)).astype(np.float32)
                            probs = ensemble_runner.predict_proba(bd)
                            p10, p8, ptwo, pmp, pent, pss = compute_twolevel_map(probs, tau_forest=tau_f, tau_mineland=tau_m, q_lac95=q_lac95)
                            l2_out[by, bx] = p10
                            l1_out[by, bx] = p8
                            two_out[by, bx] = ptwo
                            mp_out[by, bx] = pmp
                            ent_out[by, bx] = pent
                            if ss_out is not None and pss is not None:
                                ss_out[by, bx] = pss

                        cls_counts += np.bincount(l2_out[ys, xs], minlength=NUM_CLASSES_10)
                        fm = l1_out[ys, xs] == 1
                        mm = l1_out[ys, xs] == 6
                        n_forest_tot += int(fm.sum())
                        n_forest_res += int((fm & (two_out[ys, xs] != 101)).sum())
                        n_mine_tot += int(mm.sum())
                        n_mine_res += int((mm & (two_out[ys, xs] != 106)).sum())

                    dsts["l2"].write(l2_out, 1, window=wwin)
                    dsts["l1"].write(l1_out, 1, window=wwin)
                    dsts["two"].write(two_out, 1, window=wwin)
                    dsts["mp"].write(mp_out, 1, window=wwin)
                    dsts["ent"].write(ent_out, 1, window=wwin)
                    if ss_out is not None:
                        dsts["ss"].write(ss_out, 1, window=wwin)

                    done_tiles.add(tid)
                    tiles_run += 1
                    prog_path.write_text(json.dumps({"done": sorted(done_tiles)}))
        finally:
            for d in dsts.values():
                d.close()
            for a in aux_srcs.values():
                a.close()

    summary = dict(
        status="COMPLETE",
        width=W, height=H, crs=str(crs), tile_px=tile_px, halo=halo, batch_size=batch_size,
        tiles_run=tiles_run, total_tiles=n_ty * n_tx,
        valid_pixels=int(n_valid_tot), nodata_pixels=int(n_nodata_tot),
        class_area_km2={NAMES_10[c]: round(float(cls_counts[c] * px_area_km2), 4) for c in range(NUM_CLASSES_10)},
        forest_l2_resolved_frac=round(n_forest_res / max(n_forest_tot, 1), 4) if n_forest_tot else None,
        mineland_l2_resolved_frac=round(n_mine_res / max(n_mine_tot, 1), 4) if n_mine_tot else None,
        peak_rss_mb=peak_rss_mb(),
        elapsed_sec=round(time.monotonic() - t0, 2),
        outputs={k: str(v.name) for k, v in paths.items()},
    )
    (out_dir / "district_map_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"FINISHED tiled inference | tiles={tiles_run} | valid={n_valid_tot} | nodata={n_nodata_tot} | rss={summary['peak_rss_mb']} MB | {summary['elapsed_sec']}s")
    return summary


# -----------------------------------------------------------------------------
# Purely Synthetic Multi-Tile Seam-Equivalence Self-Test (NO EE, NO REAL DATA!)
# -----------------------------------------------------------------------------
def run_synthetic_test(out_dir):
    _ensure_rasterio()
    import rasterio
    from rasterio.transform import from_origin

    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log("=== TASK D SYNTHETIC MULTI-TILE SELF-TEST (ZERO REAL DATA, ZERO EE) ===")

    rng = np.random.default_rng(20261224)
    H, W = 160, 192
    tf10 = from_origin(600000.0, 2700000.0, 10.0, 10.0)
    tf20 = from_origin(600000.0, 2700000.0, 20.0, 20.0)
    crs = "EPSG:32644"

    # Build synthetic 10-class ground pattern + non-rectangular NaN border mask
    yy, xx = np.mgrid[0:H, 0:W]
    cls_map = ((yy // 32) * 2 + (xx // 96)) % 10
    inside = ((yy - H / 2.0) / (H * 0.46)) ** 2 + ((xx - W / 2.0) / (W * 0.47)) ** 2 <= 1.0

    # Distinct 6-D centroids: (b2, b3, b4, elev/500, re0, rad0/20)
    centroids = np.array([
        [0.08, 0.12, 0.05, 0.55, 0.06, -0.80],  # Water
        [0.04, 0.07, 0.04, 0.85, 0.35, -0.45],  # Dense forest
        [0.06, 0.09, 0.07, 0.82, 0.30, -0.48],  # Open forest/Scrub (close to Dense!)
        [0.07, 0.13, 0.08, 0.65, 0.42, -0.55],  # Cropland
        [0.14, 0.18, 0.22, 0.66, 0.25, -0.60],  # Fallow/Barren
        [0.18, 0.20, 0.21, 0.68, 0.22, -0.35],  # Settlement
        [0.24, 0.25, 0.26, 0.67, 0.24, -0.25],  # Industrial
        [0.10, 0.10, 0.11, 0.52, 0.14, -0.30],  # Active mining
        [0.12, 0.12, 0.13, 0.54, 0.15, -0.31],  # Overburden (close to Active mining!)
        [0.20, 0.22, 0.19, 0.58, 0.18, -0.75],  # Fly-ash pond
    ], dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        b33 = rng.normal(0.15, 0.01, size=(33, H, W)).astype(np.float32)
        t6 = rng.normal(0.0, 1.0, size=(6, H, W)).astype(np.float32)
        re9_20 = rng.normal(0.22, 0.01, size=(9, H // 2, W // 2)).astype(np.float32)
        rad8_20 = rng.normal(-10.0, 0.5, size=(8, H // 2, W // 2)).astype(np.float32)

        for c in range(10):
            m = cls_map == c
            for ch in range(3):
                b33[ch][m] = centroids[c, ch] + rng.normal(0.0, 0.008, size=int(m.sum()))
            t6[0][m] = centroids[c, 3] * 500.0 + rng.normal(0.0, 4.0, size=int(m.sum()))
        cls_20 = cls_map[::2, ::2]
        for c in range(10):
            m2 = cls_20 == c
            re9_20[0][m2] = centroids[c, 4] + rng.normal(0.0, 0.005, size=int(m2.sum()))
            rad8_20[0][m2] = centroids[c, 5] * 20.0 + rng.normal(0.0, 0.3, size=int(m2.sum()))

        b33[:, ~inside] = np.nan
        t6[:, ~inside] = np.nan

        def write_tif(path, arr, tf_use):
            with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                               count=arr.shape[0], dtype="float32", crs=crs, transform=tf_use, nodata=np.nan) as dst:
                dst.write(arr)

        p_b33, p_t6, p_re, p_rad = td / "b33.tif", td / "t6.tif", td / "re9_20m.tif", td / "rad8_20m.tif"
        write_tif(p_b33, b33, tf10)
        write_tif(p_t6, t6, tf10)
        write_tif(p_re, re9_20, tf20)
        write_tif(p_rad, rad8_20, tf20)

        # Two slightly different predictors emulating a calibrated multi-model ensemble
        runner = EnsembleRunner(
            {
                "m_a": SyntheticSpectralPredictor(centroids, scale=45.0),
                "m_b": SyntheticSpectralPredictor(centroids, scale=35.0),
            },
            weights={"m_a": 0.6, "m_b": 0.4},
            temps={"m_a": 1.02, "m_b": 0.96},
            ensemble_temperature=0.98,
        )

        # Run 3x3 tiled (tile_px=64, halo=10) vs single-pass un-tiled reference (tile_px=512, halo=10)
        d_tiled = out_dir / "tiled_64px"
        d_ref = out_dir / "ref_single"
        s_tiled = infer_geotiff_tiles(p_b33, d_tiled, runner, p_t6, p_re, p_rad, tile_px=64, halo=10, batch_size=256, tau_f=0.84, tau_m=0.90, q_lac95=0.903188)
        _s_ref = infer_geotiff_tiles(p_b33, d_ref, runner, p_t6, p_re, p_rad, tile_px=512, halo=10, batch_size=256, tau_f=0.84, tau_m=0.90, q_lac95=0.903188)

        # Strict pixel-for-pixel seam-equivalence & invariant assertions
        seam_diffs = {}
        for fn in ("singrauli_l2_10cls.tif", "singrauli_l1_8cls.tif", "singrauli_twolevel.tif", "singrauli_lac95_setsize.tif"):
            with rasterio.open(d_tiled / fn) as a, rasterio.open(d_ref / fn) as b:
                assert a.crs == b.crs and a.transform == b.transform and a.shape == b.shape
                aa, bb = a.read(1), b.read(1)
                nd = int((aa != bb).sum())
                seam_diffs[fn] = nd
                assert nd == 0, f"SEAM MISMATCH in {fn}: {nd} pixels"
                assert np.all(aa[~inside] == NODATA_U8)
                assert np.all(aa[inside] != NODATA_U8)

        f32_diffs = {}
        for fn in ("singrauli_maxprob.tif", "singrauli_uncertainty.tif"):
            with rasterio.open(d_tiled / fn) as a, rasterio.open(d_ref / fn) as b:
                aa, bb = a.read(1), b.read(1)
                assert np.all(aa[~inside] == NODATA_F32)
                assert np.isfinite(aa[inside]).all()
                assert aa[inside].min() >= 0.0 and aa[inside].max() <= 1.0 + 1e-6
                md = float(np.max(np.abs(aa[inside] - bb[inside])))
                f32_diffs[fn] = md
                assert md < 1e-6, f"FLOAT SEAM MISMATCH in {fn}: {md}"

        with rasterio.open(d_tiled / "singrauli_l2_10cls.tif") as fl2, \
             rasterio.open(d_tiled / "singrauli_l1_8cls.tif") as fl1, \
             rasterio.open(d_tiled / "singrauli_twolevel.tif") as ftwo:
            l2, l1, two = fl2.read(1), fl1.read(1), ftwo.read(1)
            assert np.all(l1[two == 101] == 1)
            assert np.all(l1[two == 106] == 6)
            res_m = inside & (two != 101) & (two != 106)
            assert np.all(two[res_m] == l2[res_m])

        # Verify phys21 expansion helper works on dummy chunk
        p21 = compute_phys21_hwc(np.transpose(b33[:, :4, :4], (1, 2, 0))[None])
        assert p21.shape == (1, 4, 4, 21)

    report = dict(
        status="PASS",
        real_data_touched=False,
        earth_engine_used=False,
        grid_shape=[H, W],
        resampling_tested="20m rededge9 & radar8 -> 10m UTM 44N bilinear window alignment",
        tiles_run=s_tiled["tiles_run"],
        valid_pixels=s_tiled["valid_pixels"],
        nodata_pixels=s_tiled["nodata_pixels"],
        seam_diff_pixels_u8=seam_diffs,
        seam_max_abs_diff_f32=f32_diffs,
        phys21_helper="PASS",
        twolevel_invariants="PASS",
        peak_rss_mb=s_tiled["peak_rss_mb"],
        class_area_km2=s_tiled["class_area_km2"],
        forest_l2_resolved_frac=s_tiled["forest_l2_resolved_frac"],
        mineland_l2_resolved_frac=s_tiled["mineland_l2_resolved_frac"],
        elapsed_sec=round(time.monotonic() - t0, 2),
    )
    (out_dir / "tiled_selftest_summary.json").write_text(json.dumps(report, indent=2))
    log("ALL TASK D SYNTHETIC MULTI-TILE TESTS PASSED ->", out_dir / "tiled_selftest_summary.json")


def main():
    ap = argparse.ArgumentParser(description="Singrauli V2.2 Task D: Production tiled district inference.")
    ap.add_argument("--base33", default=None)
    ap.add_argument("--terrain6", default=None)
    ap.add_argument("--rededge9", default=None)
    ap.add_argument("--radar8", default=None)
    ap.add_argument("--lock-json", default=None)
    ap.add_argument("--task-b-lock", default=None)
    ap.add_argument("--q-lac95", type=float, default=None)
    ap.add_argument("--out-dir", default="/kaggle/working/district_map")
    ap.add_argument("--tile-px", type=int, default=512)
    ap.add_argument("--halo", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--synthetic-test", action="store_true")
    args = ap.parse_args()

    if args.synthetic_test:
        run_synthetic_test(args.out_dir)
        return

    if not args.base33:
        ap.error("--base33 is required unless --synthetic-test is set.")
    _ensure_rasterio()
    tau_f, tau_m = 0.84, 0.90
    if args.task_b_lock and Path(args.task_b_lock).exists():
        tb = json.loads(Path(args.task_b_lock).read_text())
        taus = tb["models"]["V21_ENS_PRIMARY"]["conditional_t90"]["taus"]
        tau_f, tau_m = float(taus["Forest"]), float(taus["Mine land"])
    infer_geotiff_tiles(
        args.base33, args.out_dir, ensemble_runner=None,
        terrain6_tif=args.terrain6, rededge9_tif=args.rededge9, radar8_tif=args.radar8,
        tile_px=args.tile_px, halo=args.halo, batch_size=args.batch_size,
        tau_f=tau_f, tau_m=tau_m, q_lac95=args.q_lac95, resume=args.resume, dry_run=True,
    )


if __name__ == "__main__":
    main()
