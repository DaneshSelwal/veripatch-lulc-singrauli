"""Shared Earth Engine setup for the Singrauli LULC (v2) pipeline."""
import ee

PROJECT = 'lulc-467808'
ee.Initialize(project=PROJECT)

AOI_FC = ee.FeatureCollection("projects/onyx-seeker-461009-i4/assets/gadm40_IND_2").filter(
    ee.Filter.And(ee.Filter.eq('NAME_2', 'Singrauli'), ee.Filter.eq('NAME_1', 'Madhya Pradesh')))
AOI = AOI_FC.geometry()
CRS = 'EPSG:32644'
SCALE = 10

# 2024-25 agricultural year, split into cloud-free-ish seasons (monsoon Jul-Sep skipped: too cloudy)
SEASONS = {
    'pm': ('2024-10-01', '2024-12-31'),   # post-monsoon: kharif harvest / rabi sowing
    'rb': ('2025-01-01', '2025-03-15'),   # rabi peak
    'sm': ('2025-03-16', '2025-05-31'),   # dry summer: fallow, bare, dry scrub
}
S2_BANDS = ['B2', 'B3', 'B4', 'B5', 'B8', 'B11', 'B12']

CLASSES = {
    1: 'Water', 2: 'Dense forest', 3: 'Open forest/Scrub', 4: 'Cropland',
    5: 'Fallow/Barren', 6: 'Settlement', 7: 'Industrial', 8: 'Active mining',
    9: 'Overburden dump', 10: 'Fly-ash pond',
}


def s2_season(start, end):
    """Median of harmonized S2 SR, masked with Cloud Score+ (cs_cdf >= 0.6). Reflectance scaled 0-1."""
    cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
    col = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
           .filterBounds(AOI).filterDate(start, end)
           .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60))
           .linkCollection(cs, ['cs_cdf'])
           .map(lambda i: i.updateMask(i.select('cs_cdf').gte(0.6)).select(S2_BANDS).divide(10000)))
    return col.median()


def add_indices(img, p):
    ndvi = img.normalizedDifference(['B8', 'B4']).rename(f'{p}_NDVI')
    mndwi = img.normalizedDifference(['B3', 'B11']).rename(f'{p}_MNDWI')
    ndbi = img.normalizedDifference(['B11', 'B8']).rename(f'{p}_NDBI')
    bands = img.rename([f'{p}_{b}' for b in S2_BANDS])
    return bands.addBands([ndvi, mndwi, ndbi])


def s1_annual():
    s1 = (ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(AOI)
          .filterDate('2024-10-01', '2025-05-31')
          .filter(ee.Filter.eq('instrumentMode', 'IW'))
          .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
          .select(['VV', 'VH']))
    return s1.median().rename(['S1_VV', 'S1_VH'])  # dB


def feature_stack():
    """All model inputs: 3 seasons x (7 bands + 3 indices) + S1 VV/VH + annual NDVI amplitude = 33 bands."""
    seas = [add_indices(s2_season(*SEASONS[k]), k) for k in SEASONS]
    ndvi_amp = (ee.Image.cat([s.select(f'{k}_NDVI') for s, k in zip(seas, SEASONS)])
                .reduce(ee.Reducer.max().combine(ee.Reducer.min(), sharedInputs=True)))
    amp = ndvi_amp.select('max').subtract(ndvi_amp.select('min')).rename('NDVI_amp')
    return ee.Image.cat(seas + [s1_annual(), amp]).clip(AOI).toFloat()
