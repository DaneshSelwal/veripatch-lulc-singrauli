# Singrauli LULC v2 – Class key (2024-25)

| ID | Class | Include | Exclude / decision rule |
|---|---|---|---|
| 1 | Water | Reservoirs (Rihand/GB Pant Sagar), rivers with water, ponds, flooded mine pits | Dry riverbed sand → 5; ash slurry ponds → 10 |
| 2 | Dense forest | Closed canopy (>~60%), hills & ridges, mature plantations on reclaimed dumps | – |
| 3 | Open forest / Scrub | Sparse trees, degraded forest, scrub, bushland, grassy slopes | Young sparse growth on dumps → 9 |
| 4 | Cropland | Fields cropped in kharif or rabi (seasonal NDVI peak) | – |
| 5 | Fallow / Barren | Fields not cropped all year, bare rock/soil, river sand bars | Bare land inside mine lease → 8 or 9 |
| 6 | Settlement | Villages, towns, residential colonies, roads in towns | Plants/factories/coal yards → 7 |
| 7 | Industrial | Power plants, aluminium/cement plants, coal handling yards, rail sidings, conveyors | – |
| 8 | Active mining | Open-cast pits, exposed coal, haul roads, benches | Pit water bodies → 1 |
| 9 | Overburden dump | Spoil heaps/dumps, bare or with sparse/young vegetation | Dense plantation on dump → 2 |
| 10 | Fly-ash pond | Ash dykes/ponds (wet or dry), grey-white ash surfaces near plants | Clear water in ash dyke → 1 |

## Labelling protocol
- A site = 50 m × 50 m (5×5 pixels) around the point. Label only if ≥ ~80% one class; otherwise `reject`.
- Look zoomed-out (S2 2024-25 context) first, then zoomed-in (high-res basemap). If the high-res image (older date) disagrees with the 2024-25 Sentinel-2, **trust Sentinel-2**.
- Confidence: 3 = certain, 2 = likely, 1 = unsure (excluded from training by default).
- Each site carries `block_id` (5 km grid) → train/val/test are split by block.
- Validation points for the final accuracy assessment are labelled separately and blind (not by this procedure).
