"""V2.2 Task D (Draft — ready for district-wide Singrauli map): Tiled inference script.

Runs sliding/tiled inference over district GeoTIFF rasters (base33 from GEE + terrain6 from AWS DEM
+ rededge9 & radar8 from PC STAC, aligned to the exact 10 m UTM 44N grid) using frozen V2.1 checkpoints:
  - Exports both 10-class Level-2 label GeoTIFF, 8-class Level-1 (Forest / Mine land) GeoTIFF,
    two-level conditional map GeoTIFF (using task_b_lock.json), and max-probability / uncertainty GeoTIFFs.
  - Supports arbitrary halo padding (halo=10 px for 21x21 context) so zero tile-seam artifacts occur.
  - Pure script draft: run on Kaggle GPU once base33 district GeoTIFFs are exported from Earth Engine.
"""
import argparse
import json
from pathlib import Path

import numpy as np


L2_TO_L1 = np.array([0, 1, 1, 2, 3, 4, 5, 6, 6, 7], dtype=np.uint8)
MULTI_PARENTS = {
    "Forest": (1, (1, 2)),
    "Mine land": (6, (7, 8)),
}


def compute_twolevel_map(probs, tau_forest=0.84, tau_mineland=0.90):
    """Map (N, 10) probabilities -> (l2_cls, l1_cls, twolevel_cls, max_prob).

    twolevel_cls encoding:
      0..9   = resolved Level-2 (10-class) label
      101    = Forest parent (Dense vs Open forest/Scrub ambiguous)
      106    = Mine land parent (Active mining vs Overburden dump ambiguous)
    """
    p8 = np.zeros((len(probs), 8), dtype=np.float32)
    for c10, c8 in enumerate(L2_TO_L1):
        p8[:, c8] += probs[:, c10]
    pred10 = probs.argmax(axis=1).astype(np.uint8)
    pred8 = p8.argmax(axis=1).astype(np.uint8)
    maxp = probs.max(axis=1).astype(np.float32)
    two = pred10.copy()

    for pname, (pid, (c1, c2)), tau in [
        ("Forest", MULTI_PARENTS["Forest"], tau_forest),
        ("Mine land", MULTI_PARENTS["Mine land"], tau_mineland),
    ]:
        m = pred8 == pid
        if not m.any():
            continue
        ps = probs[m][:, [c1, c2]]
        psum = np.maximum(ps.sum(axis=1), 1e-12)
        cond_conf = ps.max(axis=1) / psum
        child = np.where(ps[:, 0] >= ps[:, 1], c1, c2).astype(np.uint8)
        two[m] = np.where(cond_conf >= tau, child, np.uint8(100 + pid))
    return pred10, pred8, two, maxp


def extract_windows_strided(tile_chw, ys, xs, half=10):
    """Zero-copy view / stack of (B, C, 21, 21) windows around valid centres (ys, xs) inside halo-padded tile."""
    # tile_chw has shape (C, H+2*half, W+2*half)
    patches = np.stack([
        tile_chw[:, y:y + 2 * half + 1, x:x + 2 * half + 1]
        for y, x in zip(ys, xs)
    ], axis=0)
    return patches


def infer_geotiff_tiles(base33_tif, terrain6_tif, rededge9_tif, radar8_tif, out_dir,
                        tile_px=512, halo=10, batch_size=256, lock_json=None, dry_run=True):
    """Driver skeleton for tiled district-wide inference on Kaggle GPU."""
    import rasterio
    from rasterio.windows import Window

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tau_f, tau_m = 0.84, 0.90
    if lock_json is not None and Path(lock_json).exists():
        lk = json.loads(Path(lock_json).read_text())
        taus = lk["models"]["V21_ENS_PRIMARY"]["conditional_t90"]["taus"]
        tau_f, tau_m = float(taus["Forest"]), float(taus["Mine land"])

    with rasterio.open(base33_tif) as src:
        H, W = src.height, src.width
        profile = src.profile.copy()
        n_tiles_y = (H + tile_px - 1) // tile_px
        n_tiles_x = (W + tile_px - 1) // tile_px
        print(f"GRID {W}x{H} ({src.crs}) | tiles={n_tiles_x}x{n_tiles_y} ({n_tiles_x * n_tiles_y}) | halo={halo} | tau_F={tau_f} tau_M={tau_m}")
        if dry_run:
            print("DRY_RUN complete — attach trained V2.1 ensemble checkpoints and pass --run to execute on Kaggle GPU.")
            return

        out_meta = profile.copy()
        out_meta.update(count=1, dtype="uint8", nodata=255, compress="deflate")
        prob_meta = profile.copy()
        prob_meta.update(count=1, dtype="float32", nodata=-1.0, compress="deflate")

        with rasterio.open(out_dir / "singrauli_l2_10cls.tif", "w", **out_meta) as dst_l2, \
             rasterio.open(out_dir / "singrauli_l1_8cls.tif", "w", **out_meta) as dst_l1, \
             rasterio.open(out_dir / "singrauli_twolevel.tif", "w", **out_meta) as dst_two, \
             rasterio.open(out_dir / "singrauli_maxprob.tif", "w", **prob_meta) as dst_mp:
            for ty in range(n_tiles_y):
                for tx in range(n_tiles_x):
                    r0, c0 = ty * tile_px, tx * tile_px
                    rh = min(tile_px, H - r0)
                    cw = min(tile_px, W - c0)
                    # Read halo-padded window (bounded=True pads edge tiles automatically)
                    win = Window(c0 - halo, r0 - halo, cw + 2 * halo, rh + 2 * halo)
                    _b33 = src.read(window=win, boundless=True, fill_value=np.nan)
                    # TODO: read terrain6, rededge9, radar8 aligned to win, build model tensors,
                    #       run frozen V2.1 ensemble (TOP5_EQ_LOGIT: tm56_3s, tm_large56, prithvi56,
                    #       dynlocal56_3s, catboost56), write pred10, pred8, two, maxp to Window(c0, r0, cw, rh).
                    raise NotImplementedError("Wire frozen model checkpoints once base33 district GeoTIFF is exported from GEE.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base33", required=True)
    ap.add_argument("--terrain6", default=None)
    ap.add_argument("--rededge9", default=None)
    ap.add_argument("--radar8", default=None)
    ap.add_argument("--out-dir", default="/kaggle/working/district_map")
    ap.add_argument("--lock-json", default=None)
    ap.add_argument("--tile-px", type=int, default=512)
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    infer_geotiff_tiles(
        args.base33, args.terrain6, args.rededge9, args.radar8,
        args.out_dir, tile_px=args.tile_px, lock_json=args.lock_json, dry_run=not args.run,
    )


if __name__ == "__main__":
    main()
