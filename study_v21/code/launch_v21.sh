#!/bin/bash
set -eu
cd "$(dirname "$0")"

if [ $# -lt 2 ]; then
  echo "Usage: bash launch_v21.sh {extra-terrain|extra-stac|ms-models-33|gbdt-33} {status|logs|files|launch}" >&2
  exit 2
fi

JOB="$1"
ACTION="$2"

case "$JOB" in
  extra-terrain)
    owner=daneshselwal; profile=selwal; script=extract_terrain.py; title="Singrauli V21 Extra Terrain"; gpu=false; internet=true;;
  extra-stac)
    owner=daneshjangra; profile=jangra; script=extract_stac.py; title="Singrauli V21 Extra STAC"; gpu=false; internet=true;;
  ms-models-33)
    owner=sujalml; profile=sujal; script=train_ms33.py; title="Singrauli V21 MS Models 33"; gpu=true; internet=false;;
  gbdt-33)
    owner=daneshselwal; profile=selwal; script=train_gbdt33.py; title="Singrauli V21 GBDT 33"; gpu=false; internet=false;;
  *)
    echo "Unknown job: $JOB" >&2; exit 2;;
esac

cli="$HOME/Documents/agy/kaggle-cli/kaggle-$profile"
id="$owner/singrauli-v21-$JOB"

case "$ACTION" in
  status|logs|files)
    exec "$cli" kernels "$ACTION" "$id";;
  launch)
    ;;
  *)
    echo "Unknown action: $ACTION (expected status|logs|files|launch)" >&2; exit 2;;
esac

folder=$(mktemp -d)
trap 'rm -f "$folder/run.py" "$folder/v21_common.py" "$folder/kernel-metadata.json"; rmdir "$folder"' EXIT

cp v21_common.py "$folder/v21_common.py"
# Bundle v21_common inline into run.py so Kaggle single-script upload always imports cleanly
{
  cat <<'PYHDR'
import sys, types
_m = types.ModuleType('v21_common')
exec(compile(r'''
PYHDR
  cat v21_common.py
  cat <<'PYFTR'
''', 'v21_common.py', 'exec'), _m.__dict__)
sys.modules['v21_common'] = _m
PYFTR
  cat "$script"
} > "$folder/run.py"
rm -f "$folder/v21_common.py"

cat > "$folder/kernel-metadata.json" <<META
{"id":"$id","title":"$title","code_file":"run.py","language":"python","kernel_type":"script","is_private":false,"enable_gpu":$gpu,"enable_internet":$internet,"dataset_sources":["daneshselwal/singrauli-lulc-v2-sites"],"kernel_sources":[],"competition_sources":[]}
META

echo "Pushing public kernel $id (gpu=$gpu, internet=$internet)..."
if [ "$gpu" = true ]; then
  "$cli" kernels push -p "$folder" --accelerator NvidiaTeslaT4
else
  "$cli" kernels push -p "$folder"
fi
