"""Step 3b: aggregate the Earth Engine export (natural forest %, 0.001 deg) to the
0.01 deg project grid -> natural_forest_frac_001deg.tif (share 0-1).

Put the downloaded file(s) natural_forest_pct_0001deg*.tif in DIR_PROJ first.
If Earth Engine split the export into several pieces, they are merged here.
"""
import numpy as np
from rasterio import open as r_open
from rasterio.merge import merge
from rasterio.transform import from_origin

from config import DIR_PROJ

paths = sorted(DIR_PROJ.glob('natural_forest_pct_0001deg*.tif'))
assert paths, 'No natural_forest_pct_0001deg*.tif found in ' + str(DIR_PROJ)
print('Inputs:', [p.name for p in paths])

srcs = [r_open(p) for p in paths]
mosaic, transform = merge(srcs)  # merged on the shared 0.001 deg grid
for s in srcs:
    s.close()
arr = mosaic[0].astype('float32')  # percent 0-100
x0, y0 = transform.c, transform.f
print('Fine grid:', arr.shape, 'origin', round(x0, 4), round(y0, 4))

# Snap so that 10x10 blocks line up with the 0.01 deg grid (origin 97.6, 20.5)
k = 10
h, w = (arr.shape[0] // k) * k, (arr.shape[1] // k) * k
arr = arr[:h, :w]
coarse = arr.reshape(h // k, k, w // k, k).mean(axis=(1, 3)) / 100  # share 0-1

profile = {
    'driver': 'GTiff', 'dtype': 'float32', 'count': 1, 'crs': 'EPSG:4326',
    'height': coarse.shape[0], 'width': coarse.shape[1],
    'transform': from_origin(round(x0, 6), round(y0, 6), 0.01, 0.01),
    'compress': 'deflate',
}
out = DIR_PROJ / 'natural_forest_frac_001deg.tif'
with r_open(out, 'w', **profile) as dst:
    dst.write(coarse.astype('float32'), 1)
print('Saved', out, coarse.shape, 'mean share', round(float(coarse.mean()), 3))
