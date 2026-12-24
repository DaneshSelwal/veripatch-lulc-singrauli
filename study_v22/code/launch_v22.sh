#!/bin/bash
set -eu
cd "$(dirname "$0")"

if [ $# -lt 2 ]; then
  echo "Usage: bash launch_v22.sh {a1-conv56-screen|a2-tm56-screen|task-b-twolevel|task-c-sample-chips} {status|logs|files|launch}" >&2
  exit 2
fi

JOB="$1"
ACTION="$2"
ksources=""
bundle_common=true
bundle_f56=false
slug_override=""
preamble=""
datasets='"daneshselwal/singrauli-lulc-v2-sites"'

case "$JOB" in
  a1-conv56-screen)
    owner=sujalml; profile=sujal; script=train_a1_conv56_screen.py; title="Singrauli V22 A1 Conv56 Screen"; gpu=true; internet=false; bundle_f56=true; slug_override="singrauli-v22-a1-conv56-screen"
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac"';;
  a1-conv56-seeds)
    owner=daneshselwal; profile=selwal; script=train_a1_conv56_seeds.py; title="Singrauli V22 A1 Conv56 Seeds"; gpu=true; internet=false; bundle_f56=true; slug_override="singrauli-v22-a1-conv56-seeds"
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac","sujalml/singrauli-v22-a1-conv56-screen"';;
  a2-tm56-screen)
    owner=daneshjangra; profile=jangra; script=train_a2_tm56_screen.py; title="Singrauli V22 A2 TM56 Screen"; gpu=true; internet=true; bundle_f56=true; slug_override="singrauli-v22-a2-tm56-screen"
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac"';;
  a2-tm56-seeds)
    owner=daneshjangra; profile=jangra; script=train_a2_tm56_seeds_parallel.py; title="Singrauli V22 A2 TM56 Seeds"; gpu=true; internet=true; bundle_f56=true; slug_override="singrauli-v22-a2-tm56-seeds"
    preamble="import os; os.environ['A2_SPLIT_TAG']='part_a'"
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac","daneshjangra/singrauli-v22-a2-tm56-screen"';;
  a2-tm56-seeds-b)
    owner=sujalml; profile=sujal; script=train_a2_tm56_seeds_parallel.py; title="Singrauli V22 A2 TM56 Seeds B"; gpu=true; internet=true; bundle_f56=true; slug_override="singrauli-v22-a2-tm56-seeds-b"
    preamble="import os; os.environ['A2_SPLIT_TAG']='part_b'"
    ksources='"daneshselwal/singrauli-v21-extra-terrain","daneshjangra/singrauli-v21-extra-stac","daneshjangra/singrauli-v22-a2-tm56-screen"';;
  a2-select-val)
    owner=daneshselwal; profile=selwal; script=select_a2_val_only.py; title="Singrauli V22 A2 Select Val"; gpu=false; internet=false; bundle_common=false; bundle_f56=false; slug_override="singrauli-v22-a2-select-val"
    datasets=''
    ksources='"daneshjangra/singrauli-v22-a2-tm56-seeds","sujalml/singrauli-v22-a2-tm56-seeds-b","daneshjangra/singrauli-v21-c1-tm56-3s","daneshselwal/singrauli-v21-c2-prithvi56","sujalml/singrauli-v21-c3-full163-3s","daneshjangra/singrauli-v21-c4-tm-large56","daneshselwal/singrauli-v21-b3-gbdt56"';;
  v22-ens-lock-val)
    owner=daneshselwal; profile=selwal; script=lock_v22_ensemble_val.py; title="Singrauli V22 Ens Lock Val"; gpu=false; internet=false; bundle_common=false; bundle_f56=false; slug_override="singrauli-v22-ens-lock-val"
    datasets=''
    ksources='"daneshselwal/singrauli-v22-a2-select-val","daneshselwal/singrauli-v22-a1-conv56-seeds","daneshjangra/singrauli-v21-c1-tm56-3s","daneshselwal/singrauli-v21-c2-prithvi56","sujalml/singrauli-v21-c3-full163-3s","daneshjangra/singrauli-v21-c4-tm-large56","daneshselwal/singrauli-v21-b3-gbdt56"';;
  v22-eval-holdout)
    owner=daneshselwal; profile=selwal; script=eval_v22_holdout.py; title="Singrauli V22 Eval Holdout"; gpu=false; internet=false; bundle_common=false; bundle_f56=false; slug_override="singrauli-v22-eval-holdout"
    ksources='"daneshselwal/singrauli-v22-ens-lock-val","daneshselwal/singrauli-v22-a2-select-val","daneshselwal/singrauli-v22-a1-conv56-seeds","daneshselwal/singrauli-v21-phase3-eval-uq","daneshjangra/singrauli-v21-c1-tm56-3s","daneshselwal/singrauli-v21-c2-prithvi56","sujalml/singrauli-v21-c3-full163-3s","daneshjangra/singrauli-v21-c4-tm-large56","daneshselwal/singrauli-v21-b3-gbdt56","daneshjangra/singrauli-locked-dynamic-44","daneshjangra/singrauli-wave2-dynamic-44"';;
  v22-make-figures)
    owner=daneshselwal; profile=selwal; script=make_v22_figures.py; title="Singrauli V22 Make Figures"; gpu=false; internet=false; bundle_common=false; bundle_f56=false; slug_override="singrauli-v22-make-figures"
    datasets=''
    ksources='"daneshselwal/singrauli-v22-eval-holdout"';;
  v22-d-tiled-selftest)
    owner=daneshselwal; profile=selwal; script=task_d_tiled_inference.py; title="Singrauli V22 D Tiled Selftest"; gpu=false; internet=true; bundle_common=false; bundle_f56=false; slug_override="singrauli-v22-d-tiled-selftest"
    datasets=''
    preamble="import sys; sys.argv = ['task_d_tiled_inference.py', '--synthetic-test', '--out-dir', '/kaggle/working/tiled_selftest']"
    ksources='';;
  task-b-twolevel)
    owner=daneshselwal; profile=selwal; script=task_b_twolevel_legend.py; title="Singrauli V22 B TwoLevel Legend"; gpu=false; internet=false; bundle_common=false; bundle_f56=false; slug_override="singrauli-v22-b-twolevel-legend"
    ksources='"daneshselwal/singrauli-v21-phase3-eval-uq","daneshjangra/singrauli-v21-c1-tm56-3s","daneshjangra/singrauli-locked-dynamic-44"';;
  task-c-sample-chips)
    owner=daneshselwal; profile=selwal; script=task_c_sample_chips.py; title="Singrauli V22 C Sample Chips"; gpu=false; internet=true; bundle_common=true; bundle_f56=false; slug_override="singrauli-v22-c-sample-chips"
    ksources='';;
  task-c-fast)
    owner=daneshjangra; profile=jangra; script=task_c_fast_chips.py; title="Singrauli V22 C Fast Chips"; gpu=false; internet=true; bundle_common=true; bundle_f56=false; slug_override="singrauli-v22-c-fast-chips"
    ksources='';;
  task-c-final)
    owner=daneshselwal; profile=selwal; script=task_c_final_package.py; title="Singrauli V22 C Final Package"; gpu=false; internet=true; bundle_common=true; bundle_f56=false; slug_override="singrauli-v22-c-final-package"
    ksources='"daneshselwal/singrauli-v22-c-sample-chips"';;
  *)
    echo "Unknown job: $JOB" >&2; exit 2;;
esac

cli="$HOME/Documents/agy/kaggle-cli/kaggle-$profile"
id="$owner/${slug_override:-singrauli-v22-$JOB}"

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
  if [ -n "$preamble" ]; then
    echo "$preamble"
  fi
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
