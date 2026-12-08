# How to confirm a 500 m cell (zoom-in step) — rules learned so far
Each sheet = 12 cells (3 rows x 4), read left-to-right, top-to-bottom. Each cell panel: big left image = high-res
basemap (OLDER date) with 25 red numbered points (5x5, 100 m apart, 1-5 top row ... 21-25 bottom row);
right top = Sentinel-2 rabi 2025 true colour, right bottom = S2 summer SWIR false colour (water = dark blue/black,
vegetation = green, bare = pink/white). Red box = the cell. Header: block cell mark | NDVI kh rb sm | MNDWI.
Classes: 1 Water 2 Dense forest 3 Open forest/Scrub 4 Cropland 5 Fallow/Barren 6 Settlement 7 Industrial
8 Active mining 9 Overburden dump 10 Fly-ash pond.

Output one CSV row per cell: block,cell,label,bad_points,note
- label 0 = reject. Reject when the cell is mixed (more than ~12 of 25 points not the class), ambiguous, or no data.
- bad_points = points whose ~50 m surroundings are NOT the label class (roads, dykes, houses, trees in fields, water edge).
- Quality over quantity: when in doubt, reject.

Decision rules (use the NDVI numbers, not only the colours):
- If high-res and S2 disagree (new mine, pond filled with ash, forest cleared), TRUST S2.
- Cropland 4: kh or rb NDVI >= ~0.38 with field pattern. Remove houses/tree clumps/streams as bad points.
- Fallow 5: NDVI < ~0.3 in ALL seasons (kh, rb, sm). If kh is 0.3-0.38 -> ambiguous -> reject. Kh >= 0.38 is a
  kharif crop -> label 4 (if fields) not 5. River sand bars = 5; remove points on the water channel (dark in S2 SWIR).
- Water 1: points must be water in S2 SWIR (dark). Half water / half sand or land -> reject. A single small pond -> reject.
- Dense forest 2: closed canopy, NDVI high all seasons (sm >= ~0.25-0.3). Open forest/scrub 3: patchy trees, moderate NDVI.
  Forest patch with fields around -> reject or mark the field points bad.
- Settlement 6: only dense village/town cores; scattered houses in fields -> reject.
- Industrial 7: plants, sheds, coal yards, rail sidings. Mostly trees/scrub with few sheds -> reject.
- Mining 8: pits, benches, exposed coal, haul roads, pit floor (remove pit-water points). Dump 9: terraced spoil heaps,
  bare or sparse veg. If you cannot tell pit vs dump -> reject. Vegetated dump with NDVI > ~0.2 -> reject.
- Fly-ash 10: grey-white ash (wet or dry) inside dykes; remove dyke/road/rail points. S2 white ash beats old hi-res water.

Worked examples (from sheets already done):
133530,C8,0,,river half sand half water mixed
133530,C5,4,5;10;14;19;24,fields; riparian strip
133530,F7,4,1;6;11;16;21;23,fields with hamlet
133534,A3,8,3;4;11;12;13;16;17;18,pit with ponds
133534,F7,2,,reclaimed plantation; NDVI high all seasons
133534,H4,0,,vegetated dump borderline plantation
133538,A3,0,,kharif NDVI 0.32 crop vs fallow ambiguous
133538,B8,5,5,fallow low NDVI all seasons
134532,F8,10,,S2 shows pond filled with wet ash
134532,G4,10,4;5;9;10;14;15;20;25,ash pond; dyke removed
134532,J4,1,7;8;11;12;13;16;17;18;22;23,reservoir; island removed
134544,B8,6,1;5;6;7;10;11;15;16;17;21;22,village core; fields removed
- Dark grey/black surfaces inside a mine with MNDWI < 0 and no blue in summer SWIR are exposed COAL, not water: keep them as 8.
- Riparian tree belts crossing a field cell: remove every point on the belt (check S2 summer SWIR green).
