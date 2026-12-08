# How to label a 50 m site (blind validation set)
Each sheet = 12 sites in a 2-column x 6-row grid, read left-to-right, top-to-bottom (row 1: sites 1,2; row 2: 3,4 ...).
Each site panel has 3 images, the RED SQUARE in the centre of each is the 50 m site:
  A (left)   Sentinel-2 rabi 2025 true colour, 2.2 km context
  B (middle) high-res basemap (OLDER date), ~450 m, sharp detail
  C (right)  Sentinel-2 summer 2025 SWIR false colour, 1.1 km (water = dark blue/black, vegetation = green, bare = pink/white)
Header: site_id | NDVI pm (post-monsoon/kharif) rb (rabi) sm (summer) | MNDWI.
Classes: 1 Water 2 Dense forest 3 Open forest/Scrub 4 Cropland 5 Fallow/Barren 6 Settlement 7 Industrial
8 Active mining 9 Overburden dump 10 Fly-ash pond.

Label = the class covering most of the red square (the 50 m site) in 2024-25. Output one CSV row per site:
site_id,label,conf,note
- conf: 3 = clear, 2 = probable, 1 = unsure. label 0 ONLY when there is no usable imagery.
- Do NOT reject mixed sites: pick the class covering the largest part of the red square, and lower conf.
  (This is an accuracy-assessment sample: every site must get its best label.)

Decision rules (use the NDVI numbers, not only the colours):
- If high-res and S2 disagree (new mine, pond filled with ash, forest cleared), TRUST S2.
- Cropland 4: field pattern AND (pm or rb NDVI >= ~0.38). Fallow 5: NDVI < ~0.3 in ALL seasons (fallow fields,
  barren land, rock, river sand). Field pattern with pm 0.3-0.38 -> 4 or 5 with conf 1 (prefer 4 if any season >= 0.35).
- Water 1: dark in S2 SWIR, MNDWI > 0. Dry river bed -> 5.
- Dense forest 2: closed canopy, NDVI high all seasons (sm >= ~0.3). Open forest/scrub 3: patchy trees, bushes,
  degraded forest, tree belts, moderate NDVI (sm ~0.15-0.3). Plantations on reclaimed dumps: 2 if closed, else 3.
- Settlement 6: houses/roofs (village or town), including small hamlets if the square is on houses.
- Industrial 7: plants, sheds, coal yards/stockpiles, rail sidings, conveyor areas.
- Mining 8: pits, benches, exposed coal (dark grey/black with MNDWI < 0 = coal, NOT water), haul roads in pit, pit floor.
  Water inside a pit -> 1. Dump 9: terraced spoil heaps, bare or sparsely vegetated, grey/brown.
- Fly-ash 10: grey-white ash (wet or dry) inside dykes. S2 white/grey ash beats old high-res water.

Examples:
V9001,4,3,fields; rb NDVI 0.55
V9002,5,2,fallow fields; NDVI < 0.25 all seasons
V9003,3,2,scrub with scattered trees
V9004,8,3,coal bench in pit
V9005,9,2,terraced dump; sparse veg
V9006,6,1,edge of village; half houses half fields
