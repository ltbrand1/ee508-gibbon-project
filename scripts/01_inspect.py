"""Step 1: inspect the gibbon range and the Kummu admin-2 GDP file.

Run from VS Code (Run Python File) or: python scripts/01_inspect.py
Paste the printed output back to Claude.
"""
import geopandas as gpd
import pandas as pd

from config import PATH_GIBBONS, PATH_KUMMU_ADM2, hansen_path, HANSEN_TILES

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 30)

# --- Gibbon range: all 6 records -------------------------------------------
gibbons = gpd.read_file(PATH_GIBBONS)
print(gibbons[['subspecies', 'presence', 'origin', 'seasonal', 'island', 'legend']])
print('Bounds of each record (minx, miny, maxx, maxy):')
print(gibbons.bounds.round(2))

# --- Kummu admin-2 GDP per capita ------------------------------------------
if PATH_KUMMU_ADM2 is None:
    print('\nKummu admin-2 gpkg not found in the project data folder yet.')
else:
    print('\nKummu file:', PATH_KUMMU_ADM2.name)
    # Read only a bounding box around Thailand to keep it fast
    adm2 = gpd.read_file(PATH_KUMMU_ADM2, bbox=(97, 5, 106, 21))
    print(adm2.shape, adm2.crs)
    print(adm2.columns.tolist()[:20], '...', adm2.columns.tolist()[-10:])
    print(adm2.drop(columns='geometry').head(3))

# --- Hansen tiles ------------------------------------------------------------
print('\nHansen tiles present:')
for tile in HANSEN_TILES:
    for layer in ['treecover2000', 'lossyear']:
        p = hansen_path(layer, tile)
        print(f'  {p.name}: {"OK" if p.exists() else "MISSING"}')
