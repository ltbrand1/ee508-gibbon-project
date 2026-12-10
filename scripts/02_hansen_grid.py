"""Step 2: build the Thai gibbon study area and aggregate Hansen 30 m data to a
0.01 degree (~1 km) grid.

Outputs (in DIR_INTERIM):
  study_area.gpkg   gibbon range in Thailand by subspecies + Thai districts
  grid_hansen.parquet  one row per 0.01 deg cell: forest 2000 (ha) and
                       forest loss (ha) per year 2001-2025

Runtime: roughly 5-20 minutes (reads ~3 GB of tiles in strips).
"""
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import open as r_open
from rasterio.windows import from_bounds

from config import (
    DIR_INTERIM, HANSEN_TILES, PATH_GIBBONS, PATH_KUMMU_ADM2, hansen_path,
)

CELL = 0.01            # grid cell size in degrees
PIX = 0.00025          # Hansen pixel size in degrees
BLOCK = round(CELL / PIX)  # 40 pixels per cell side
FOREST_THRESHOLD = 30  # % canopy cover that counts as forest (GFW default)
N_YEARS = 25           # lossyear codes 1..25 = 2001..2025 (checked below)

# ---------------------------------------------------------------------------
# 1. Study area: Thai districts + native, extant gibbon range in Thailand
# ---------------------------------------------------------------------------
adm2 = gpd.read_file(PATH_KUMMU_ADM2, bbox=(97, 5, 106, 21))
districts = adm2.loc[adm2['iso3'] == 'THA'].copy()
districts = districts.rename(columns={'2012': 'gdppc_2012', '2022': 'gdppc_2022'})
districts = districts[['GID_2', 'NAME_2', 'gdppc_2012', 'gdppc_2022', 'geometry']]
print(len(districts), 'Thai districts')

thailand = districts.dissolve()[['geometry']]

gibbons = gpd.read_file(PATH_GIBBONS)
is_keep = (
    gibbons['presence'].eq(1)
    & gibbons['origin'].eq(1)
    & gibbons['subspecies'].isin(['carpenteri', 'entelloides', 'lar'])
)
range_th = gpd.clip(gibbons.loc[is_keep, ['subspecies', 'geometry']], thailand)
range_th = range_th.dissolve('subspecies').reset_index()
print(range_th[['subspecies']].assign(
    area_km2=range_th.to_crs('EPSG:32647').area / 1e6).round(0))

range_th.to_file(DIR_INTERIM / 'study_area.gpkg', layer='range_th', driver='GPKG')
districts.to_file(DIR_INTERIM / 'study_area.gpkg', layer='districts', driver='GPKG')

# Bounding box of the Thai range, snapped outward to 0.1 deg (strip height)
minx, miny, maxx, maxy = range_th.total_bounds
minx, miny = np.floor(minx * 10) / 10, np.floor(miny * 10) / 10
maxx, maxy = np.ceil(maxx * 10) / 10, np.ceil(maxy * 10) / 10
print('Processing bbox:', minx, miny, maxx, maxy)


# ---------------------------------------------------------------------------
# 2. Block aggregation (pure numpy)
# ---------------------------------------------------------------------------
def aggregate_strip(tc, ly):
    """Count forest pixels and forest-loss pixels per year in 40x40 blocks.

    tc, ly: 2D uint8 arrays (treecover2000, lossyear) with shape multiple of BLOCK.
    Returns array (n_block_rows, n_block_cols, 1 + N_YEARS) of pixel counts:
    [..., 0] = forest pixels in 2000, [..., y] = forest pixels lost in year y.
    """
    nr, nc = tc.shape[0] // BLOCK, tc.shape[1] // BLOCK
    forest = tc >= FOREST_THRESHOLD
    # block id of every pixel
    rows = np.repeat(np.arange(nr), BLOCK)[:, None]
    cols = np.repeat(np.arange(nc), BLOCK)[None, :]
    block = (rows * nc + cols)[forest]
    code = ly[forest].astype(np.int64)
    code[code > N_YEARS] = 0  # safety: ignore unexpected codes
    counts = np.bincount(block * (N_YEARS + 1) + code,
                         minlength=nr * nc * (N_YEARS + 1))
    counts = counts.reshape(nr, nc, N_YEARS + 1)
    # channel 0 currently = forest pixels with no loss; make it all forest pixels
    counts[..., 0] = counts.sum(axis=2)
    return counts


# ---------------------------------------------------------------------------
# 3. Loop over tiles and strips
# ---------------------------------------------------------------------------
records = []
max_code = 0
t0 = time.time()
for tile in HANSEN_TILES:
    with r_open(hansen_path('treecover2000', tile)) as src_tc, \
         r_open(hansen_path('lossyear', tile)) as src_ly:
        tl, tb, tr, tt = src_tc.bounds
        # overlap of tile and bbox
        x0, x1 = max(minx, tl), min(maxx, tr)
        y0, y1 = max(miny, tb), min(maxy, tt)
        if x0 >= x1 or y0 >= y1:
            continue
        print(f'{tile}: lon {x0:.1f}-{x1:.1f}, lat {y0:.1f}-{y1:.1f}', flush=True)
        # strips of 0.1 deg from north to south
        n_strips = int(round((y1 - y0) / 0.1))
        for k in range(n_strips):
            top = round(y1 - 0.1 * k, 6)
            bottom = round(top - 0.1, 6)
            win = from_bounds(x0, bottom, x1, top, transform=src_tc.transform)
            win = win.round_offsets().round_lengths()
            tc = src_tc.read(1, window=win)
            ly = src_ly.read(1, window=win)
            # trim to whole 40x40 blocks (guards against off-by-one rounding)
            h, w = (tc.shape[0] // BLOCK) * BLOCK, (tc.shape[1] // BLOCK) * BLOCK
            tc, ly = tc[:h, :w], ly[:h, :w]
            if tc.size == 0:
                continue
            max_code = max(max_code, int(ly.max()))
            counts = aggregate_strip(tc, ly)
            if counts[..., 0].sum() == 0:
                continue
            nr, nc = counts.shape[:2]
            lat = top - CELL * (np.arange(nr) + 0.5)
            lon = x0 + CELL * (np.arange(nc) + 0.5)
            LON, LAT = np.meshgrid(lon, lat)
            # Pixel area (ha) depends on latitude
            pix_ha = (PIX * 111_320 * np.cos(np.radians(LAT))) * (PIX * 110_574) / 1e4
            has_forest = counts[..., 0] > 0
            df = pd.DataFrame(
                counts[has_forest] * pix_ha[has_forest][:, None],
                columns=['forest2000_ha'] + [f'loss_{2000 + y}' for y in range(1, N_YEARS + 1)],
            )
            df['lon'] = LON[has_forest].round(3)
            df['lat'] = LAT[has_forest].round(3)
            records.append(df)
    print(f'  done after {time.time() - t0:.0f} s', flush=True)

grid = pd.concat(records, ignore_index=True)
grid.index.name = 'cell_id'
print('Max lossyear code found:', max_code, '(expected 25 for 2001-2025)')
print(grid.shape)
print(grid[['forest2000_ha', 'loss_2001', 'loss_2012', 'loss_2024', 'loss_2025']].describe().round(2))
grid.to_parquet(DIR_INTERIM / 'grid_hansen.parquet')
print('Saved', DIR_INTERIM / 'grid_hansen.parquet')
