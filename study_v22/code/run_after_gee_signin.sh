#!/bin/bash
set -eu
# One-command launcher to run right after Danesh signs into Earth Engine:
#   Dry-run (default): bash classification/v22/run_after_gee_signin.sh
#   Start both jobs  : bash classification/v22/run_after_gee_signin.sh --start
#
# Never touches any label file and never prints credentials/tokens.

cd "$(dirname "$0")/../.."
FLAG=""
if [ "${1:-}" = "--start" ]; then
  FLAG="--start"
fi

PY_RUN="uv run --with earthengine-api --with numpy python3"

echo "=== 1/2: Task C 400-site base33 window extraction (${FLAG:-DRY RUN}) ==="
$PY_RUN classification/v22/extract_task_c_features.py gee-base33 \
  --sites-json classification/v22/task_c_final/sites_hidden_meta.json \
  --out classification/v22/task_c_features/task_c_base33.npz \
  $FLAG

echo ""
echo "=== 2/2: District-wide base33 GeoTIFF server-side Drive export (${FLAG:-DRY RUN}) ==="
$PY_RUN classification/v22/export_district_base33.py $FLAG
