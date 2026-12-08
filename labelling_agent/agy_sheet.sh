#!/bin/zsh
# usage: agy_sheet.sh N k   -> labels sheet cells_<k>.png of batch N, appends rows to work/agy_out_N.csv
cd "<repo>"
N=$1; k=$2; img="work/cell_sheets_$N/cells_$(printf %04d $k).png"
rows=$(sed -n "$((k+2)),$((k+13))p" work/cell_marks_$N.csv)
P="$(cat work/agy_teach.md)

TASK: open and look at the image file $img (view it; you must see it). It holds these cells in order (block,cell,zoom-out mark,note):
$rows

Reply with ONLY the CSV rows (no header, no code fence, no other text), one per cell, in the same order."
agy -p "$P" --model ${AGY_MODEL:-claude-sonnet-5-5-high} 2>/dev/null | grep -E '^[0-9]{6},[A-J][0-9],' > work/agy_out_$N/$(printf %04d $k).csv
