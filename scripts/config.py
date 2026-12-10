"""Shared paths and constants for the EE508 lar gibbon project."""
from pathlib import Path

# EE 508 home directory
DIR_EE508 = Path('~').expanduser() / 'EE508'

# Data (stays outside the git repo)
DIR_PROJ = DIR_EE508 / 'data' / 'external' / 'project'
DIR_HANSEN = DIR_PROJ / 'hansen'
DIR_INTERIM = DIR_PROJ / 'interim'  # intermediate outputs (grid, tables)

# Repo outputs
DIR_REPO = DIR_EE508 / 'project'
DIR_REPORTS = DIR_REPO / 'reports'

for d in [DIR_HANSEN, DIR_INTERIM, DIR_REPORTS]:
    d.mkdir(parents=True, exist_ok=True)

# Gibbon distribution (IUCN)
PATH_GIBBONS = (
    DIR_PROJ / 'cc21393d-4914-41e0-879f-24418fc78430' / 'T10548A17967253.gpkg'
)

# Mammal species richness (IUCN)
PATH_MAMMALS = DIR_PROJ / 'Mammals_SR_2025' / 'Mammals_SR_2025.tif'
PATH_MAMMALS_THR = DIR_PROJ / 'Mammals_THR_SR_2025' / 'Mammals_THR_SR_2025.tif'

# Kummu et al. (2025) GDP per capita, admin 2 polygons.
# Uses whatever polyg_adm2_gdp_perCapita*.gpkg file is in DIR_PROJ.
_kummu = sorted(DIR_PROJ.glob('**/polyg_adm2_gdp_perCapita*.gpkg'))
PATH_KUMMU_ADM2 = _kummu[0] if _kummu else None

# Hansen Global Forest Change v1.13 (2000-2025)
HANSEN_VERSION = 'GFC-2025-v1.13'
HANSEN_TILES = ['30N_090E', '30N_100E', '20N_090E', '20N_100E', '10N_090E', '10N_100E']


def hansen_path(layer, tile):
    return DIR_HANSEN / f'Hansen_{HANSEN_VERSION}_{layer}_{tile}.tif'


# Equal-area projection for areas (UTM 47N covers most of Thailand)
CRS_AREA = 'EPSG:32647'
