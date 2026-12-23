#!/usr/bin/env python3
"""Server-side Earth Engine export for Singrauli district V2.2 base33 GeoTIFF stack (Oct 2024 - May 2025).

Exports projects/lulc-467808/assets/singrauli_v2/features_2024_25 (all 33 bands, float32, exact
10 m EPSG:32644 grid) to a NEW Google Drive folder (default: Singrauli_V22_District_Base33_2024_25)
using fileDimensions=4096 tiled GeoTIFFs (cloudOptimized=True) for downstream Kaggle GPU tiled inference.

Defaults to DRY RUN (zero tasks started). Starts export ONLY with explicit --start flag after
verifying:
  1. Exact 33 band names/order and EPSG:32644 10 m grid on features_2024_25.
  2. No conflicting Earth Engine task or Drive file with the same prefix.
  3. Drive free space >= high estimate + 1 GB safety buffer.
Never prints Earth Engine login details or tokens.
"""
import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

PROJECT = "lulc-467808"
V2_ASSET_ID = "projects/lulc-467808/assets/singrauli_v2/features_2024_25"
EXPECTED_CRS = "EPSG:32644"
EXPECTED_SCALE = 10.0
DRIVE_FOLDER = "Singrauli_V22_District_Base33_2024_25"
TASK_NAME = "sg_v22_district_base33_2024_25"
FREE_SPACE_BUFFER_BYTES = 1024 ** 3  # +1 GB

EXPECTED_V2_BANDS = [
    "pm_B2", "pm_B3", "pm_B4", "pm_B5", "pm_B8", "pm_B11", "pm_B12", "pm_NDVI", "pm_MNDWI", "pm_NDBI",
    "rb_B2", "rb_B3", "rb_B4", "rb_B5", "rb_B8", "rb_B11", "rb_B12", "rb_NDVI", "rb_MNDWI", "rb_NDBI",
    "sm_B2", "sm_B3", "sm_B4", "sm_B5", "sm_B8", "sm_B11", "sm_B12", "sm_NDVI", "sm_MNDWI", "sm_NDBI",
    "S1_VV", "S1_VH", "NDVI_amp",
]


def fmt_gb(n_bytes):
    return f"{n_bytes / (1024 ** 3):.2f} GB"


def verify_v2_grid(ee, asset_id):
    meta = ee.data.getAsset(asset_id)
    if meta.get("type") != "IMAGE":
        raise RuntimeError(f"Expected IMAGE asset at {asset_id}, got {meta.get('type')!r}")
    bands = meta.get("bands", [])
    band_names = [b.get("id") for b in bands]
    if band_names != EXPECTED_V2_BANDS:
        raise RuntimeError(f"V2 band mismatch on {asset_id}: got {band_names}")
    g0 = bands[0].get("grid")
    if not g0:
        raise RuntimeError("Missing grid metadata on band 0")
    for idx, b in enumerate(bands[1:], 1):
        if b.get("grid") != g0:
            raise RuntimeError(f"Grid mismatch on band {idx} ({b.get('id')})")
    crs = g0.get("crsCode")
    at = g0.get("affineTransform", {})
    dims = g0.get("dimensions", {})
    sx = float(at.get("scaleX", 0))
    sy = float(at.get("scaleY", 0))
    tx = float(at.get("translateX", 0))
    ty = float(at.get("translateY", 0))
    width = int(dims.get("width", 0))
    height = int(dims.get("height", 0))
    if crs != EXPECTED_CRS or abs(sx - EXPECTED_SCALE) > 1e-6 or abs(sy + EXPECTED_SCALE) > 1e-6:
        raise RuntimeError(f"Unexpected CRS/scale: {crs} ({sx}, {sy})")
    return dict(
        crs=crs, width=width, height=height, dimensions=f"{width}x{height}",
        crs_transform=[sx, float(at.get("shearX", 0)), tx, float(at.get("shearY", 0)), sy, ty],
        n_bands=len(band_names),
    )


def drive_api_token_silent(ee):
    try:
        creds = ee.data.get_persistent_credentials()
        if hasattr(creds, "refresh") and not getattr(creds, "valid", False):
            import google.auth.transport.requests as tr
            creds.refresh(tr.Request())
        return getattr(creds, "token", None)
    except Exception:
        return None


def drive_get_json(token, url):
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_ee_task_conflicts(ee, prefix):
    hits = []
    for t in ee.data.getTaskList():
        desc = t.get("description", "")
        state = t.get("state", "")
        if desc == prefix and state in ("READY", "RUNNING", "COMPLETED"):
            hits.append((desc, state))
    return hits


def check_drive(ee, folder_name, prefix):
    out = dict(checked_quota=False, free_bytes=None, quota_text="unavailable", checked_conflicts=False, conflicts=[], warning=None)
    token = drive_api_token_silent(ee)
    if not token:
        out["warning"] = "Drive quota/conflict checks skipped (no Drive-scoped token on EE creds)."
        return out
    try:
        sq = drive_get_json(token, "https://www.googleapis.com/drive/v3/about?fields=storageQuota").get("storageQuota", {})
        if "limit" in sq and "usage" in sq:
            lim, use = int(sq["limit"]), int(sq["usage"])
            free = max(0, lim - use)
            out.update(checked_quota=True, free_bytes=free, quota_text=f"{fmt_gb(free)} free of {fmt_gb(lim)} ({fmt_gb(use)} used)")
    except (urllib.error.HTTPError, urllib.error.URLError, ValueError, KeyError):
        out["warning"] = "Drive quota check failed (Drive scope may not be authorized)."
        return out
    try:
        qf = f"name='{folder_name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
        flds = drive_get_json(token, "https://www.googleapis.com/drive/v3/files?" + urllib.parse.urlencode({"q": qf, "fields": "files(id,name)", "pageSize": 20})).get("files", [])
        for fld in flds:
            q2 = f"'{fld['id']}' in parents and trashed=false"
            for it in drive_get_json(token, "https://www.googleapis.com/drive/v3/files?" + urllib.parse.urlencode({"q": q2, "fields": "files(name)", "pageSize": 200})).get("files", []):
                if it.get("name", "").startswith(prefix):
                    out["conflicts"].append(f"{folder_name}/{it['name']}")
        out["checked_conflicts"] = True
    except (urllib.error.HTTPError, urllib.error.URLError, ValueError, KeyError):
        out["warning"] = "Drive quota read, but folder/file conflict check failed."
    return out


def main():
    ap = argparse.ArgumentParser(description="Dry-run or start Singrauli district base33 GEE export.")
    ap.add_argument("--start", action="store_true", help="Submit export task to Earth Engine servers.")
    ap.add_argument("--project", default=PROJECT)
    ap.add_argument("--folder", default=DRIVE_FOLDER)
    ap.add_argument("--prefix", default=TASK_NAME)
    args = ap.parse_args()

    import ee
    ee.Initialize(project=args.project)
    grid = verify_v2_grid(ee, V2_ASSET_ID)

    raw_bytes = grid["width"] * grid["height"] * grid["n_bands"] * 4
    est_lo = int(raw_bytes * 0.42)
    est_hi = int(raw_bytes * 0.56)
    req_free = est_hi + FREE_SPACE_BUFFER_BYTES

    print("=== Singrauli V2.2 District Base33 Server-Side Export ===")
    print(f"Mode          : {'START EXPORT' if args.start else 'DRY RUN (no task started)'}")
    print(f"Source Asset  : {V2_ASSET_ID} (33 bands exact match)")
    print(f"CRS / Grid    : {grid['crs']} | {grid['dimensions']} | transform={grid['crs_transform']}")
    print(f"Drive Target  : {args.folder}/{args.prefix}*.tif (fileDimensions=4096, COG float32)")
    print(f"Size Estimate : Raw={fmt_gb(raw_bytes)} | Est. COG={fmt_gb(est_lo)} - {fmt_gb(est_hi)} | Req free={fmt_gb(req_free)}")

    task_conflicts = check_ee_task_conflicts(ee, args.prefix)
    drive = check_drive(ee, args.folder, args.prefix)
    print(f"EE conflicts  : {task_conflicts or 'none'}")
    print(f"Drive quota   : {drive['quota_text']}")
    if drive["checked_conflicts"]:
        print(f"Drive conflict: {drive['conflicts'] or 'none'}")
    if drive["warning"]:
        print(f"WARNING       : {drive['warning']}")

    blockers = []
    if task_conflicts:
        blockers.append(f"EE task conflict: {task_conflicts}")
    if drive["conflicts"]:
        blockers.append(f"Drive file conflict: {drive['conflicts']}")
    if not drive["checked_quota"] or drive["free_bytes"] is None:
        blockers.append("Drive free space could not be verified.")
    elif drive["free_bytes"] < req_free:
        blockers.append(f"Drive free space {fmt_gb(drive['free_bytes'])} < required {fmt_gb(req_free)}")
    if not drive["checked_conflicts"]:
        blockers.append("Drive conflict check could not be completed.")

    if not args.start:
        print("\nDRY RUN COMPLETE — zero tasks started.")
        if blockers:
            print("NOTE — --start would be blocked by:", "; ".join(blockers))
        else:
            print("All checks passed. Re-run with --start to submit the district base33 export.")
        return

    if blockers:
        print("STOPPING — refusing to start export:", "; ".join(blockers))
        sys.exit(2)

    img = ee.Image(V2_ASSET_ID).select(EXPECTED_V2_BANDS).toFloat()
    task = ee.batch.Export.image.toDrive(
        image=img,
        description=args.prefix,
        folder=args.folder,
        fileNamePrefix=args.prefix,
        crs=grid["crs"],
        crsTransform=grid["crs_transform"],
        dimensions=grid["dimensions"],
        maxPixels=1e13,
        fileDimensions=4096,
        fileFormat="GeoTIFF",
        formatOptions={"cloudOptimized": True},
    )
    task.start()
    print(f"STARTED {args.prefix} | bands=33 | fileDimensions=4096 | task_id={task.id}")


if __name__ == "__main__":
    main()
