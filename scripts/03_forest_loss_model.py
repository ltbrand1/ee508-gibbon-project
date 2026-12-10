"""Step 3: predict forest loss in the Thai gibbon range (Lab 3-1 approach).

Design (12-year windows):
  Training   features as of 2012 (past loss 2001-2012)  ->  outcome: % of 2012 forest lost 2013-2024
  Projection features as of 2025 (past loss 2014-2025)  ->  predicted % of 2025 forest lost 2026-2037

Models: OLS vs. Extra Trees, compared by 5-fold CV MSE (random folds, as in
Lab 3-1, plus spatial-block folds as a robustness check).

Outputs:
  DIR_INTERIM/cells.parquet                  cells in the Thai gibbon range with features + predictions
  DIR_REPORTS/3_mse_out_of_sample.csv        CV table
  DIR_REPORTS/3_feature_importance.png
  DIR_REPORTS/3_forestloss_pred_map.png
"""
import time

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rasterio import open as r_open
from scipy.ndimage import uniform_filter
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold, KFold

from config import DIR_INTERIM, DIR_REPORTS, PATH_MAMMALS_THR

SEED = 508
CELL = 0.01
NBR = 5            # neighbourhood window (cells) for "nearby loss" features (~5 km)
N_CV_SAMPLE = 100_000  # CV on a random subsample to keep runtime reasonable
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------------------
# 1. Load grid and compute forest stocks / loss for both windows
# ---------------------------------------------------------------------------
grid = pd.read_parquet(DIR_INTERIM / 'grid_hansen.parquet')
loss = lambda y0, y1: grid[[f'loss_{y}' for y in range(y0, y1 + 1)]].sum(axis=1)

grid['cell_ha'] = (CELL * 111_320 * np.cos(np.radians(grid['lat']))) * (CELL * 110_574) / 1e4
grid['forest2012_ha'] = grid['forest2000_ha'] - loss(2001, 2012)
grid['forest2025_ha'] = grid['forest2000_ha'] - loss(2001, 2025)
grid['loss_0112_ha'] = loss(2001, 2012)
grid['loss_1324_ha'] = loss(2013, 2024)
grid['loss_1425_ha'] = loss(2014, 2025)

# ---------------------------------------------------------------------------
# 2. Neighbourhood features on a 2D raster of the grid (uniform_filter = moving window mean)
# ---------------------------------------------------------------------------
lon0, lat0 = grid['lon'].min(), grid['lat'].max()
col = np.round((grid['lon'] - lon0) / CELL).astype(int).to_numpy()
row = np.round((lat0 - grid['lat']) / CELL).astype(int).to_numpy()
shape = (row.max() + 1, col.max() + 1)


def nbr_mean(values):
    a = np.zeros(shape)
    a[row, col] = values
    return uniform_filter(a, size=NBR, mode='constant')[row, col]


def nbr_ratio(num, den):
    n, d = nbr_mean(num), nbr_mean(den)
    return np.where(d > 0, n / np.maximum(d, 1e-9), 0) * 100


# share (%) of forest lost nearby in the past window
grid['nbr_loss_past_12'] = nbr_ratio(grid['loss_0112_ha'], grid['forest2000_ha'])
grid['nbr_loss_past_25'] = nbr_ratio(grid['loss_1425_ha'], grid['forest2000_ha'] - loss(2001, 2013))
# forest cover (%) nearby at the start of the prediction window
grid['nbr_forest_12'] = nbr_ratio(grid['forest2012_ha'], grid['cell_ha'])
grid['nbr_forest_25'] = nbr_ratio(grid['forest2025_ha'], grid['cell_ha'])

# ---------------------------------------------------------------------------
# 3. Attach subspecies range, district + GDP, threatened mammal richness
# ---------------------------------------------------------------------------
pts = gpd.GeoDataFrame(
    grid[['lon', 'lat']], geometry=gpd.points_from_xy(grid['lon'], grid['lat']), crs='EPSG:4326'
)
range_th = gpd.read_file(DIR_INTERIM / 'study_area.gpkg', layer='range_th')
districts = gpd.read_file(DIR_INTERIM / 'study_area.gpkg', layer='districts')

t0 = time.time()
j = gpd.sjoin(pts, range_th[['subspecies', 'geometry']], how='inner', predicate='within')
j = j[~j.index.duplicated()]
cells = grid.loc[j.index].copy()
cells['subspecies'] = j['subspecies']
print(f'{len(cells):,} forest cells inside the Thai gibbon range ({time.time() - t0:.0f} s)')

j = gpd.sjoin(pts.loc[cells.index], districts, how='left', predicate='within')
j = j[~j.index.duplicated()]
cells = cells.join(j[['GID_2', 'NAME_2', 'gdppc_2012', 'gdppc_2022']])
cells = cells.dropna(subset=['GID_2'])  # drops a few coastal/border cells

with r_open(PATH_MAMMALS_THR) as src:
    xy = pts.loc[cells.index].to_crs(src.crs)
    vals = np.array([v[0] for v in src.sample(zip(xy.geometry.x, xy.geometry.y))], dtype=float)
    if src.nodata is not None:
        vals[vals == src.nodata] = np.nan
cells['thr_richness'] = vals
cells['thr_richness'] = cells['thr_richness'].fillna(cells['thr_richness'].median())
print(cells['thr_richness'].describe().round(1))

# ---------------------------------------------------------------------------
# 4. Training and projection datasets (same feature names, different years)
# ---------------------------------------------------------------------------
XCOLS = [
    'perc_forest', 'past_loss_pct', 'nbr_loss_past', 'nbr_forest',
    'log_gdppc', 'thr_richness', 'lon', 'lat',
]


def features(df, base):
    if base == 2012:
        forest, past, start = df['forest2012_ha'], df['loss_0112_ha'], df['forest2000_ha']
        nl, nf, gdp = df['nbr_loss_past_12'], df['nbr_forest_12'], df['gdppc_2012']
    else:
        forest, past = df['forest2025_ha'], df['loss_1425_ha']
        start = df['forest2025_ha'] + past
        nl, nf, gdp = df['nbr_loss_past_25'], df['nbr_forest_25'], df['gdppc_2022']
    return pd.DataFrame({
        'perc_forest': forest / df['cell_ha'] * 100,
        'past_loss_pct': np.where(start > 0, past / start.clip(lower=1e-9) * 100, 0),
        'nbr_loss_past': nl,
        'nbr_forest': nf,
        'log_gdppc': np.log(gdp),
        'thr_richness': df['thr_richness'],
        'lon': df['lon'],
        'lat': df['lat'],
    }, index=df.index)[XCOLS]


is_train = cells['forest2012_ha'] > 0.5  # at least 0.5 ha of forest left in 2012
X_forest = features(cells.loc[is_train], 2012)
y_forest = (cells.loc[is_train, 'loss_1324_ha'] / cells.loc[is_train, 'forest2012_ha'] * 100).clip(0, 100)
print(f'Training set: {len(X_forest):,} cells; mean 12-yr loss {y_forest.mean():.2f}%')

is_proj = cells['forest2025_ha'] > 0.5
X_proj = features(cells.loc[is_proj], 2025)

# ---------------------------------------------------------------------------
# 5. Cross-validation (Lab 3-1 style), random folds + spatial 1-degree blocks
# ---------------------------------------------------------------------------
models = {
    'ols': lambda: LinearRegression(),
    'et_100': lambda: ExtraTreesRegressor(
        n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
}
idx = rng.choice(len(X_forest), size=min(N_CV_SAMPLE, len(X_forest)), replace=False)
X, y = X_forest.iloc[idx], y_forest.iloc[idx]
blocks = (np.floor(X['lon']) * 100 + np.floor(X['lat'])).to_numpy()

rows = []
for name, make in models.items():
    for cv_name, splits in [
        ('random', KFold(n_splits=5, shuffle=True, random_state=SEED).split(X)),
        ('spatial', GroupKFold(n_splits=5).split(X, y, groups=blocks)),
    ]:
        mse_train, mse_test = [], []
        t0 = time.time()
        for i_train, i_test in splits:
            print('.', end='', flush=True)
            model = make()
            model.fit(X.iloc[i_train], y.iloc[i_train])
            mse_train += [mean_squared_error(y.iloc[i_train], model.predict(X.iloc[i_train]))]
            mse_test += [mean_squared_error(y.iloc[i_test], model.predict(X.iloc[i_test]))]
        rows.append({'model': name, 'cv': cv_name,
                     'mse_within_sample': np.mean(mse_train),
                     'mse_out_of_sample': np.mean(mse_test)})
        print(f' {name} / {cv_name}: out-of-sample MSE {np.mean(mse_test):.2f} ({time.time() - t0:.0f} s)')

# Baseline: predict "same loss as the past window" (no model)
base_mse = mean_squared_error(y, X['past_loss_pct'].clip(0, 100))
rows.append({'model': 'naive_past_rate', 'cv': 'none',
             'mse_within_sample': np.nan, 'mse_out_of_sample': base_mse})
mse_table = pd.DataFrame(rows)
mse_table['var_y'] = y.var()
mse_table.to_csv(DIR_REPORTS / '3_mse_out_of_sample.csv', index=False)
print(mse_table.round(2))

# ---------------------------------------------------------------------------
# 6. Final model on all training cells (OOB check), then project 2026-2037
# ---------------------------------------------------------------------------
t0 = time.time()
model = ExtraTreesRegressor(
    n_estimators=250, min_samples_leaf=5, bootstrap=True, oob_score=True,
    max_samples=0.5, n_jobs=-1, random_state=SEED,
)
model.fit(X_forest, y_forest)
oob_mse = mean_squared_error(y_forest, model.oob_prediction_)
print(f'Final ET: OOB MSE {oob_mse:.2f}, OOB R2 {model.oob_score_:.3f} ({time.time() - t0:.0f} s)')

cells['loss_pct_1324_obs'] = y_forest
cells['loss_pct_1324_oob'] = pd.Series(model.oob_prediction_, index=X_forest.index)
cells['loss_pct_2637_pred'] = pd.Series(model.predict(X_proj), index=X_proj.index).clip(0, 100)
cells['loss_pct_2637_pred'] = cells['loss_pct_2637_pred'].fillna(0)
cells.drop(columns=[c for c in cells.columns if c.startswith('loss_20')]).to_parquet(
    DIR_INTERIM / 'cells.parquet')

feat_imp = pd.Series(model.feature_importances_, index=XCOLS).sort_values()
fig, ax = plt.subplots(figsize=(6, 4))
feat_imp.plot(kind='barh', ax=ax)
ax.set_title('Extra Trees feature importance (forest loss 2013-2024)')
fig.savefig(DIR_REPORTS / '3_feature_importance.png', dpi=200, bbox_inches='tight')

# Map of projected loss
thailand = districts.dissolve()
fig, ax = plt.subplots(figsize=(6, 9))
thailand.boundary.plot(ax=ax, color='grey', linewidth=0.4)
p = cells.loc[is_proj]
sc = ax.scatter(p['lon'], p['lat'], c=p['loss_pct_2637_pred'], s=0.3, cmap='Spectral_r',
                vmin=0, vmax=p['loss_pct_2637_pred'].quantile(0.99), linewidths=0)
fig.colorbar(sc, ax=ax, shrink=0.6, label='Predicted forest loss 2026-2037 (% of 2025 forest)')
ax.set_title('Predicted forest loss in the lar gibbon range, Thailand')
ax.set_axis_off()
fig.savefig(DIR_REPORTS / '3_forestloss_pred_map.png', dpi=200, bbox_inches='tight')
print('Done.')
