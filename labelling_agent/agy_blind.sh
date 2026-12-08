#!/bin/zsh
cd "<repo>"
k=$1; img="work/blind_sheets/sheet_$(printf %04d $k).png"
ids=$(.venv/bin/python -c "import pandas as pd;print(' '.join(pd.read_csv('work/blind_candidates.csv').site_id[$k:$k+12]))")
P="$(cat work/agy_teach_blind.md)

TASK: open and look at the image file $img . The sites on it, in order, are: $ids
Label every site. Reply with ONLY the CSV rows (site_id,label,conf,note), no header, no other text. Notes must not contain commas."
mkdir -p work/agy_blind
agy -p "$P" --model ${AGY_MODEL:-claude-sonnet-5-5-high} 2>/dev/null | grep -E '^V[0-9]{4},' > work/agy_blind/$(printf %04d $k).csv
