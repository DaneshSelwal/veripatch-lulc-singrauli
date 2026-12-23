#!/bin/bash
set -eu
cd "$(dirname "$0")"

if [ $# -lt 2 ]; then
  echo "Usage: bash launch_v21.sh {extra-terrain|extra-stac|ms-models-33|ms-models-39|gbdt-33|b1-conv56|b2-dynvit56|b3-gbdt56|b4-terramind56|c1-tm56-3s|c2-prithvi56|c3-full163} {status|logs|files|launch}" >&2
  exit 2
fi

JOB="$1"
ACTION="$2"
ksources=""
bundle_f56=false
slug_override=""

case "$JOB" in
  extra-terrain)
    owner=daneshselwal; profile=selwal; script=extract_terrain.py; title="Singrauli V21 Extra Terrain"; gpu=false; internet=true;;
  extra-stac)
    owner=daneshjangra; profile=jangra; script=extract_stac.py; title="Singrauli V21 Extra STAC"; gpu=false; internet=true;;
  ms-models-33)
    owner=sujalml; profile=sujal; script=train_ms33.py; title="Singrauli V21 MS Models 33"; gpu=true; internet=false;;
  ms-models-39)
    owner=daneshselwal; profile=selwal; script=train_ms39.py; title="Singrauli V21 MS Models 39"; gpu=true; internet=false
    ksources='"daneshselwal/singrauli-v21-extra-terrain"';;
  gbdt-33)
    owner=daneshselwal; profile=selwal; script=train_gbdt33.py; title="Singrauli V21 GBDT 33"; gpu=false; internet=false;;
  b1-conv56)
    owner=daneshselwal; profile=selwal; script=train_b1_ablation_cv5.py; title="Singrauli V21 B1 Conv56"; gpu=true; internet=false; bundle_f56=true
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac"';;
  b2-dynvit56)
    owner=sujalml; profile=sujal; script=train_b2_dynlocal_stvit56.py; title="Singrauli V21 B2 DynViT56"; gpu=true; internet=false; bundle_f56=true
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac"';;
  b3-gbdt56)
    owner=daneshselwal; profile=selwal; script=train_b3_gbdt56.py; title="Singrauli V21 B3 GBDT56"; gpu=false; internet=false; bundle_f56=true
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac"';;
  b4-terramind56)
    owner=daneshjangra; profile=jangra; script=train_b4_terramind56.py; title="Singrauli V21 B4 TerraMind56"; gpu=true; internet=true; bundle_f56=true
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac"';;
  c1-tm56-3s)
    owner=daneshjangra; profile=jangra; script=train_c1_terramind56_3s.py; title="Singrauli V21 C1 TM56 3S"; gpu=true; internet=true; bundle_f56=true
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac"';;
  c2-prithvi56)
    owner=daneshselwal; profile=selwal; script=train_c2_prithvi56.py; title="Singrauli V21 C2 Prithvi56"; gpu=true; internet=true; bundle_f56=true
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac"';;
  c3-full163|c3-full163-3s)
    owner=sujalml; profile=sujal; script=train_c3_full163_3s.py; title="Singrauli V21 C3 Full163 3S"; gpu=true; internet=false; bundle_f56=true; slug_override="singrauli-v21-c3-full163-3s"
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac"';;
  *)
    echo "Unknown job: $JOB" >&2; exit 2;;
esac

cli="$HOME/Documents/agy/kaggle-cli/kaggle-$profile"
id="$owner/${slug_override:-singrauli-v21-$JOB}"

case "$ACTION" in
  status|logs|files)
    exec "$cli" kernels "$ACTION" "$id";;
  launch)
    ;;
  *)
    echo "Unknown action: $ACTION (expected status|logs|files|launch)" >&2; exit 2;;
esac

folder=$(mktemp -d)
trap 'rm -f "$folder/run.py" "$folder/kernel-metadata.json"; rmdir "$folder"' EXIT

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
  if [ "$bundle_f56" = true ]; then
    cat <<'PYHDR2'
_m2 = types.ModuleType('v21_features56')
exec(compile(r'''
PYHDR2
    cat v21_features56.py
    cat <<'PYFTR2'
''', 'v21_features56.py', 'exec'), _m2.__dict__)
sys.modules['v21_features56'] = _m2
PYFTR2
  fi
  cat "$script"
} > "$folder/run.py"

cat > "$folder/kernel-metadata.json" <<META
{"id":"$id","title":"$title","code_file":"run.py","language":"python","kernel_type":"script","is_private":false,"enable_gpu":$gpu,"enable_internet":$internet,"dataset_sources":["daneshselwal/singrauli-lulc-v2-sites"],"kernel_sources":[$ksources],"competition_sources":[]}
META

echo "Pushing public kernel $id (gpu=$gpu, internet=$internet, ksources=[$ksources])..."
if [ "$gpu" = true ]; then
  "$cli" kernels push -p "$folder" --accelerator NvidiaTeslaT4
else
  "$cli" kernels push -p "$folder"
fi
