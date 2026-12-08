# Blind validation set (510 points) – protocol
Purpose: an independent accuracy assessment that was never used for training, model selection or early stopping.

1. **Sampling** – stratified random points (Olofsson et al. 2014 style). Strata = argmax class of an earlier Random Forest
   map (`rf_prob_v1`, trained only on the 807 gold sites). The map is used ONLY to allocate samples (40–70 per stratum,
   510 total, seed 2025); `blind_strata.csv` gives each stratum's pixel count so area-weighted accuracy can be computed.
2. **Exclusion** – no point within 250 m of any training cell or 300 m of any gold site. Points may share a 5 km block
   with training data.
3. **Labelling (blind)** – the stratum is hidden on the sheets (points shuffled). Each 50 m site labelled with the class
   covering most of it, using S2 rabi true colour (2.2 km), high-res basemap (~450 m) and S2 summer SWIR (1.1 km) + seasonal
   NDVI/MNDWI. Mixed sites are NOT rejected (best label + confidence 1–3).
   - Labeller 1 (Claude) labelled all 510 independently.
   - Labeller 2 (agy, claude-sonnet) labelled 204 points independently (quota ran out for the rest).
     Agreement 152/204 = 74.5%; the 52 disagreements were adjudicated against the sheets.
   - One rule applied to every river/channel point: water if NDVI < 0 in ≥ 2 seasons or rabi MNDWI ≥ −0.10, else sand (5).
   - `review` column: claude+agy_agree / adjudicated / claude_only. `claude_label`, `agy_label` keep the raw labels.
4. **Files** – `blind_validation.csv` (labels, strata, lon/lat, NDVI), `blind_windows.npz` (510×21×21×33, same band order
   as `site_windows.npz`, point at pixel [10,10]).

Caveats: not field-verified; OB dump (6) and fly-ash (6) have too few points for reliable per-class accuracy; road/rail
surfaces were labelled 6/7 (no road class). Report confidence intervals.
