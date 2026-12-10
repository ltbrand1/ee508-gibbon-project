// Google Earth Engine (Code Editor) script used for the natural-forest correction.
// Share of natural forest per 0.001-degree cell (Natural Forests of the World 2020,
// Neumann et al. 2025). Aggregated to 0.01 degree in 03b_natural_forest_grid.py.
var col = ee.ImageCollection(
  'projects/nature-trace/assets/forest_typology/natural_forest_2020_v1_0_collection');
var p10 = ee.Projection('EPSG:4326').atScale(10);
var nat = col.mosaic().select(0).gte(0.5).unmask(0).setDefaultProjection(p10);

var grid = {crs: 'EPSG:4326', crsTransform: [0.001, 0, 97.6, 0, -0.001, 20.5]};
var frac = nat.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
              .reproject(grid)
              .multiply(100).round().toByte()   // percent 0-100
              .rename('nat_pct');

var region = ee.Geometry.Rectangle([97.6, 6.2, 102.5, 20.5], null, false);

Export.image.toDrive({
  image: frac,
  description: 'natural_forest_pct_0001deg',
  folder: 'EE508',
  region: region,
  crs: grid.crs,
  crsTransform: grid.crsTransform,
  maxPixels: 1e10
});
