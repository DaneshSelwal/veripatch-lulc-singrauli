# Cell-based labelling protocol (v3, no model involved)

Working dir: `<repo>`. Python: `.venv/bin/python`. Classes: see `CLASS_KEY.md`.
Everything is labelled by eye. Never use any model output, RF map or existing silver/candidate CSV to decide a label.

## Step 1 — zoom out (mark cells)
For each tile (5 km block) in your list:
1. Image: `work/overview/<block>.png`. If it does not exist yet: `.venv/bin/python scripts/render_tile.py <block>`
   (you can pass several blocks at once).
2. Left = high-res basemap (older date), right = Sentinel-2 rabi 2025 (current). Grid = 10x10 cells of 500 m,
   rows A-J top to bottom, columns 0-9 left to right (A0 top-left). Yellow line = district boundary; ignore cells
   outside it.
3. Mark cells that are **dominated (>= ~60%) by one class**. Priorities:
   - Mark EVERY clear cell of the rare classes: 1 Water, 6 Settlement (village cores, towns, colonies),
     7 Industrial, 8 Active mining, 9 Overburden dump, 10 Fly-ash pond, 5 Fallow/Barren.
   - Common classes 2 Dense forest, 3 Open forest/Scrub, 4 Cropland: at most 4 cells per class per tile,
     spread across the tile.
   - Skip ambiguous/mixed cells. If high-res and S2 disagree (e.g. new mine), trust S2.
4. Append rows to YOUR marks file `work/cell_marks_<N>.csv` (header `block,cell,label,note`), one tile at a time.

## Step 2 — zoom in (confirm cells and their 25 points)
1. After marking (or every ~15 tiles), run `.venv/bin/python scripts/cell_sheets.py work/cell_marks_<N>.csv work/cell_sheets_<N>`
   (skips sheets already made). Each sheet = 12 cells: hi-res cell with 25 numbered sample points (100 m apart),
   plus S2 rabi (top) and S2 summer SWIR (bottom) crops (red box = the cell). Sheet k holds marks rows k..k+11 (in order).
2. For each cell write a row to `work/cell_labels_<N>.csv` (header `block,cell,label,bad_points,note`):
   - `label` = the class the cell really is when zoomed in (change it if your zoom-out mark was wrong;
     e.g. bare fields in S2 rabi AND summer = 5 Fallow, not 4), or 0 to reject the whole cell.
   - `bad_points` = `;`-separated point numbers (1-25) that are NOT that class (roads, a village in a crop cell,
     trees in a field, water edge...). Empty if all 25 are fine. If more than ~12 points are bad, reject (0).
3. Be strict: a point counts only if the ~50 m around it is that class.

## Targets
~350-450 marked cells per agent; quality over quantity. Report counts per class at the end.

## IMPORTANT update — use the NDVI numbers in each cell header
Each zoom-in cell header now shows the cell's mean NDVI for kharif-end (kh, Oct-Dec 2024), rabi (rb, Jan-Mar 2025),
summer (sm, Mar-May 2025) and rabi MNDWI. The small true-colour S2 panel can look brown even when crops are green —
trust the numbers:
- Cropland: rb or kh NDVI clearly higher than sm (crop season peak, typically rb >= ~0.4 with field pattern).
- Fallow/Barren: NDVI < ~0.3 in ALL seasons.
- Dense forest: high NDVI in all seasons (sm stays >= ~0.3). Open forest/scrub: moderate, patchy.
- Water: MNDWI > 0. Mining/dump/ash/industrial: NDVI < ~0.15.
If you built sheets before this update, delete them (`rm work/cell_sheets_<N>/*.png`) and rebuild so the numbers appear.
