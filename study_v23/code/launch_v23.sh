#!/bin/bash
set -eu
cd "$(dirname "$0")"

if [ $# -lt 2 ]; then
  echo "Usage: bash launch_v23.sh {m2-stacking-val|m3-tta-val|m1-dynlocal-s42|m1-tm56-s42|screen-summary} {status|logs|files|launch}" >&2
  exit 2
fi

JOB="$1"
ACTION="$2"
ksources=""
bundle_common=true
bundle_f56=false
slug_override=""
datasets='"daneshselwal/singrauli-lulc-v2-sites"'

case "$JOB" in
  m2-stacking-val)
    owner=daneshselwal; profile=selwal; script=v23_m2_stacking_val.py; title="Singrauli V23 M2 Stacking Val"; gpu=false; internet=false; bundle_common=false; bundle_f56=false; slug_override="singrauli-v23-m2-stacking-val"
    datasets=''
    ksources='"daneshjangra/singrauli-v21-c1-tm56-3s","daneshselwal/singrauli-v21-c2-prithvi56","sujalml/singrauli-v21-c3-full163-3s","daneshjangra/singrauli-v21-c4-tm-large56","daneshselwal/singrauli-v21-b3-gbdt56","daneshselwal/singrauli-v22-a2-select-val","daneshselwal/singrauli-v22-a1-conv56-seeds"';;
  m3-tta-val)
    owner=daneshselwal; profile=selwal; script=v23_m3_tta_val.py; title="Singrauli V23 M3 TTA Val"; gpu=true; internet=true; bundle_common=true; bundle_f56=true; slug_override="singrauli-v23-m3-tta-val"
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac","daneshjangra/singrauli-v21-c1-tm56-3s","daneshselwal/singrauli-v21-c2-prithvi56","sujalml/singrauli-v21-c3-full163-3s","daneshjangra/singrauli-v21-c4-tm-large56","daneshselwal/singrauli-v21-b3-gbdt56","daneshjangra/singrauli-v22-a2-tm56-screen","daneshjangra/singrauli-v22-a2-tm56-seeds","daneshselwal/singrauli-v22-a2-select-val"';;
  m1-dynlocal-s42)
    owner=sujalml; profile=sujal; script=v23_m1_dynlocal_s42.py; title="Singrauli V23 M1 DynLocal S42"; gpu=true; internet=false; bundle_common=true; bundle_f56=true; slug_override="singrauli-v23-m1-dynlocal-s42"
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac"';;
  m1-tm56-s42)
    owner=daneshjangra; profile=jangra; script=v23_m1_tm56_s42.py; title="Singrauli V23 M1 TM56 S42"; gpu=true; internet=true; bundle_common=true; bundle_f56=true; slug_override="singrauli-v23-m1-tm56-s42"
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac"';;
  screen-summary)
    owner=daneshselwal; profile=selwal; script=v23_screen_consolidate_val.py; title="Singrauli V23 Screen Summary"; gpu=false; internet=false; bundle_common=false; bundle_f56=false; slug_override="singrauli-v23-screen-summary"
    datasets=''
    ksources='"daneshjangra/singrauli-v21-c1-tm56-3s","daneshselwal/singrauli-v21-c2-prithvi56","sujalml/singrauli-v21-c3-full163-3s","daneshjangra/singrauli-v21-c4-tm-large56","daneshselwal/singrauli-v21-b3-gbdt56","daneshselwal/singrauli-v22-a2-select-val","sujalml/singrauli-v23-m1-dynlocal-s42","daneshjangra/singrauli-v23-m1-tm56-s42","daneshselwal/singrauli-v23-m3-tta-val","daneshselwal/singrauli-v23-m2-stacking-val"';;
  *)
    echo "Unknown job: $JOB" >&2; exit 2;;
esac

cli="$HOME/Documents/agy/kaggle-cli/kaggle-$profile"
id="$owner/${slug_override:-singrauli-v23-$JOB}"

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
  if [ "$bundle_common" = true ]; then
    cat <<'PYHDR'
import sys, types
_m = types.ModuleType('v21_common')
exec(compile(r'''
PYHDR
    cat ../v21/v21_common.py
    cat <<'PYFTR'
''', 'v21_common.py', 'exec'), _m.__dict__)
sys.modules['v21_common'] = _m
PYFTR
  fi
  if [ "$bundle_f56" = true ]; then
    cat <<'PYHDR2'
_m2 = types.ModuleType('v21_features56')
exec(compile(r'''
PYHDR2
    cat ../v21/v21_features56.py
    cat <<'PYFTR2'
''', 'v21_features56.py', 'exec'), _m2.__dict__)
sys.modules['v21_features56'] = _m2
PYFTR2
  fi
  cat "$script"
} > "$folder/run.py"

cat > "$folder/kernel-metadata.json" <<META
{"id":"$id","title":"$title","code_file":"run.py","language":"python","kernel_type":"script","is_private":false,"enable_gpu":$gpu,"enable_internet":$internet,"dataset_sources":[$datasets],"kernel_sources":[$ksources],"competition_sources":[]}
META

echo "Pushing public kernel $id (gpu=$gpu, internet=$internet, ksources=[$ksources])..."
if [ "$gpu" = true ]; then
  "$cli" kernels push -p "$folder" --accelerator NvidiaTeslaT4
else
  "$cli" kernels push -p "$folder"
fi
