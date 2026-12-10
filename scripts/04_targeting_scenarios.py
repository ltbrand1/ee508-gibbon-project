"""Step 4: targeting scenarios for a fixed gibbon-habitat protection budget (Lab 3-2 approach).

Planning unit: district x subspecies range (cells grouped by GID_2 and subspecies).
Protecting a unit = protecting all its forest; protected forest is assumed not to be lost
(same simplification as Lab 3-2).

Benefit  B_i = expected gibbon habitat loss avoided over HORIZON years (ha), from the
               Extra Trees projection (12-yr % loss, extrapolated linearly, capped at 100%).
Weighted B^w_i = sum over cells of ha avoided * (1 + ALPHA * normalized threatened mammal richness).
Cost     C_i = forest ha * district GDP per capita 2022 (opportunity-cost index, USD PPP * ha).
Budget   = BUDGET_SHARE of the cost of protecting all forest in the Thai gibbon range.

Outputs in DIR_REPORTS:
  4_scenario_outcomes.csv, 4_budget_sensitivity.csv,
  4_cost_per_ha_avoided_map.png, 4_supply_curve.png, 4_selected_units.png
"""
import sys

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DIR_INTERIM, DIR_PROJ, DIR_REPORTS

# Run with --natural to count only natural forest (Natural Forests of the World 2020)
NATURAL = '--natural' in sys.argv
SUFFIX = '_natural' if NATURAL else ''
PATH_NATFRAC = DIR_PROJ / 'natural_forest_frac_001deg.tif'

HORIZON = 30          # years (2026-2055)
ALPHA = 1.0           # weight on threatened mammal richness (weighted objective)
BUDGET_SHARE = 0.10   # budget = 10% of cost of protecting all forest in the range
WTA_SD = 0.5          # Scenario 6: sd of log cost prediction error
SEED = 508
SUBSPECIES = ['carpenteri', 'entelloides', 'lar']

cells = pd.read_parquet(DIR_INTERIM / 'cells.parquet')
districts = gpd.read_file(DIR_INTERIM / 'study_area.gpkg', layer='districts')
thailand = districts.dissolve()

past = cells['loss_1425_ha']
f_all = cells['forest2025_ha']  # all tree cover >= 30% (Hansen)
hist_pct = np.where(f_all + past > 0, past / (f_all + past).clip(lower=1e-9) * 100, 0)

if NATURAL:
    from rasterio import open as r_open
    with r_open(PATH_NATFRAC) as src:
        vals = np.array([v[0] for v in src.sample(zip(cells['lon'], cells['lat']))], float)
    cells['nat_frac'] = np.nan_to_num(np.clip(vals, 0, 1))
    # natural forest ha = natural share of the cell, but never more than Hansen forest
    cells['forest2025_ha'] = np.minimum(cells['nat_frac'] * cells['cell_ha'], f_all)
    share = cells['forest2025_ha'].sum() / f_all.sum()
    print(f'Natural forest = {share:.0%} of Hansen tree cover in the range')
    print((cells.groupby('subspecies')['forest2025_ha'].sum()
           / f_all.groupby(cells['subspecies']).sum()).round(2).rename('natural share'))

# ---------------------------------------------------------------------------
# 1. Cell-level benefits
# ---------------------------------------------------------------------------
f = cells['forest2025_ha']
scale = HORIZON / 12
cells['ha_loss_T'] = f * (cells['loss_pct_2637_pred'] * scale).clip(upper=100) / 100
m = cells['thr_richness']
cells['m_norm'] = (m - m.min()) / (m.max() - m.min())
cells['wha_loss_T'] = cells['ha_loss_T'] * (1 + ALPHA * cells['m_norm'])
# historical-rate benefit (what you'd assume without a predictive model)
cells['ha_loss_T_hist'] = f * np.clip(hist_pct * scale, 0, 100) / 100
cells['cost'] = f * cells['gdppc_2022']

# ---------------------------------------------------------------------------
# 2. Planning units: district x subspecies
# ---------------------------------------------------------------------------
units = cells.groupby(['GID_2', 'subspecies']).agg(
    name=('NAME_2', 'first'),
    n_cells=('lon', 'size'),
    forest_ha=('forest2025_ha', 'sum'),
    ha_avoided=('ha_loss_T', 'sum'),
    wha_avoided=('wha_loss_T', 'sum'),
    ha_avoided_hist=('ha_loss_T_hist', 'sum'),
    gdppc=('gdppc_2022', 'first'),
    cost=('cost', 'sum'),
    thr_richness=('thr_richness', 'mean'),
).reset_index()
units = units[units['forest_ha'] > 0].copy()
units['loss_share'] = units['ha_avoided'] / units['forest_ha']
units['cost_per_ha_avoided'] = units['cost'] / units['ha_avoided']
units['cost_per_wha_avoided'] = units['cost'] / units['wha_avoided']
units['cost_per_ha_avoided_hist'] = units['cost'] / units['ha_avoided_hist']
units.index.name = 'unit_id'
units.to_csv(DIR_REPORTS / f'4_planning_units{SUFFIX}.csv')

TOTAL_COST = units['cost'].sum()
print(f'{len(units)} planning units; forest {units["forest_ha"].sum():,.0f} ha; '
      f'expected loss {units["ha_avoided"].sum():,.0f} ha over {HORIZON} yrs')
print(units.groupby('subspecies')[['forest_ha', 'ha_avoided', 'cost']].sum().round(0))


# ---------------------------------------------------------------------------
# 3. Selection rules
# ---------------------------------------------------------------------------
def greedy(rank, budget, pool=None, cost=None, ascending=True):
    """Fund units in rank order until the budget is exhausted (skip units that don't fit)."""
    cost = units['cost'] if cost is None else cost
    pool = units.index if pool is None else pool
    order = rank.loc[pool].replace([np.inf, -np.inf], np.nan).dropna()
    order = order.sort_values(ascending=ascending).index
    selected, spent = [], 0.0
    for i in order:
        if spent + cost[i] <= budget:
            selected.append(i)
            spent += cost[i]
    return units.index.isin(selected)


def summarize(name, is_sel, payment=None):
    sel = units.loc[is_sel]
    pay = sel['cost'] if payment is None else payment[is_sel]
    out = {
        'scenario': name,
        'n_units': len(sel),
        'forest_ha_protected': sel['forest_ha'].sum(),
        'ha_loss_avoided': sel['ha_avoided'].sum(),
        'weighted_ha_avoided': sel['wha_avoided'].sum(),
        'budget_spent': pay.sum(),
        'cost_per_ha_avoided': pay.sum() / sel['ha_avoided'].sum(),
    }
    for s in SUBSPECIES:
        out[f'ha_avoided_{s}'] = sel.loc[sel['subspecies'] == s, 'ha_avoided'].sum()
    return out


def run_scenarios(budget):
    sel, res = {}, []
    # 1. Cost-effective (benefit / cost), predicted threat
    sel[1] = greedy(units['cost_per_ha_avoided'], budget)
    # 2. Threat only: highest predicted loss share first
    sel[2] = greedy(units['loss_share'], budget, ascending=False)
    # 3. Habitat only: most forest habitat first
    sel[3] = greedy(units['forest_ha'], budget, ascending=False)
    # 4. Equal split across subspecies, cost-effective within each
    sel[4] = np.zeros(len(units), bool)
    for s in SUBSPECIES:
        pool = units.index[units['subspecies'] == s]
        sel[4] |= greedy(units['cost_per_ha_avoided'], budget / 3, pool=pool)
    # 5. Cost-effective on the richness-weighted objective
    sel[5] = greedy(units['cost_per_wha_avoided'], budget)
    # 6. Cost prediction error: landowner/community accepts only if true cost <= offer
    rng = np.random.default_rng(SEED)
    true_cost = units['cost'] * np.exp(rng.normal(0, WTA_SD, len(units)) + 0.1)
    accepts = true_cost <= units['cost']
    sel[6] = greedy(units['cost_per_ha_avoided'], budget, pool=units.index[accepts])
    # 7. Cost-effective, but threat from historical rates instead of the model
    sel[7] = greedy(units['cost_per_ha_avoided_hist'], budget)
    labels = {
        1: 'S1 cost-effective (predicted threat)',
        2: 'S2 threat only',
        3: 'S3 habitat only',
        4: 'S4 equal split by subspecies',
        5: 'S5 cost-effective, richness-weighted',
        6: 'S6 cost-effective with cost errors',
        7: 'S7 cost-effective (historical threat)',
    }
    for k in sel:
        res.append(summarize(labels[k], sel[k]))
    return sel, labels, pd.DataFrame(res)


BUDGET = BUDGET_SHARE * TOTAL_COST
sel, labels, table = run_scenarios(BUDGET)
table['pct_of_S1'] = table['ha_loss_avoided'] / table.loc[0, 'ha_loss_avoided'] * 100
table.to_csv(DIR_REPORTS / f'4_scenario_outcomes{SUFFIX}.csv', index=False)
pd.set_option('display.width', 220)
print(f'\nBudget = {BUDGET_SHARE:.0%} of total cost')
print(table[['scenario', 'n_units', 'forest_ha_protected', 'ha_loss_avoided',
             'weighted_ha_avoided', 'pct_of_S1'] + [f'ha_avoided_{s}' for s in SUBSPECIES]].round(0))

# Budget sensitivity
sens = []
for share in [0.05, 0.10, 0.20, 0.30]:
    _, _, t = run_scenarios(share * TOTAL_COST)
    t['budget_share'] = share
    t['pct_of_S1'] = t['ha_loss_avoided'] / t.loc[0, 'ha_loss_avoided'] * 100
    sens.append(t)
sens = pd.concat(sens)
sens.to_csv(DIR_REPORTS / f'4_budget_sensitivity{SUFFIX}.csv', index=False)
print('\nha avoided as % of S1, by budget share:')
print(sens.pivot(index='scenario', columns='budget_share', values='pct_of_S1').round(0))

# ---------------------------------------------------------------------------
# 4. Figures
# ---------------------------------------------------------------------------
cells = cells.join(units.reset_index().set_index(['GID_2', 'subspecies'])['unit_id'],
                   on=['GID_2', 'subspecies'])
cells = cells.dropna(subset=['unit_id'])
cells['unit_id'] = cells['unit_id'].astype(int)
cells['cost_per_ha_avoided'] = cells['unit_id'].map(units['cost_per_ha_avoided'])


def base_ax(ax):
    thailand.boundary.plot(ax=ax, color='grey', linewidth=0.4)
    ax.set_axis_off()


# Map of cost per ha avoided (quantile classes, as in Lab 3-2)
fig, ax = plt.subplots(figsize=(6, 9))
base_ax(ax)
v = cells['cost_per_ha_avoided'].replace(np.inf, np.nan)
q = pd.qcut(v, 10, labels=False, duplicates='drop')
sc = ax.scatter(cells['lon'], cells['lat'], c=q, s=0.3, cmap='Spectral_r', linewidths=0)
edges = v.quantile(np.linspace(0, 1, 11)).to_numpy()
cb = fig.colorbar(sc, ax=ax, shrink=0.6, ticks=range(10))
cb.ax.set_yticklabels([f'{edges[i]:,.0f}-{edges[i + 1]:,.0f}' for i in range(10)], fontsize=7)
cb.set_label('Cost index per ha of habitat loss avoided (deciles)')
ax.set_title('Cost per hectare of gibbon habitat loss avoided')
fig.savefig(DIR_REPORTS / f'4_cost_per_ha_avoided_map{SUFFIX}.png', dpi=200, bbox_inches='tight')

# Supply curve + efficiency frontier with scenario points
s = units.sort_values('cost_per_ha_avoided')
s = s[np.isfinite(s['cost_per_ha_avoided'])]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
ax.plot(s['ha_avoided'].cumsum() / 1e3, s['cost_per_ha_avoided'])
ax.set_yscale('log')
ax.set_xlabel('Cumulative habitat loss avoided (thousand ha)')
ax.set_ylabel('Cost index per ha avoided (log scale)')
ax.set_title('Supply curve of avoided gibbon habitat loss')
ax = axes[1]
ax.plot(s['cost'].cumsum() / TOTAL_COST * 100, s['ha_avoided'].cumsum() / 1e3,
        color='grey', label='Cost-effective frontier')
markers = ['o', 's', '^', 'D', 'v', 'P', 'X']
for k, mk in zip(range(7), markers):
    r = table.iloc[k]
    ax.scatter(r['budget_spent'] / TOTAL_COST * 100, r['ha_loss_avoided'] / 1e3,
               marker=mk, s=50, label=r['scenario'], zorder=3)
ax.axvline(BUDGET_SHARE * 100, color='grey', linestyle='--', linewidth=0.8)
ax.set_xlim(0, 40)
ax.set_xlabel('Budget (% of cost of protecting all forest in range)')
ax.set_ylabel('Habitat loss avoided (thousand ha)')
ax.set_title(f'Scenario outcomes at a {BUDGET_SHARE:.0%} budget')
ax.legend(fontsize=7, loc='lower right')
fig.tight_layout()
fig.savefig(DIR_REPORTS / f'4_supply_curve{SUFFIX}.png', dpi=200, bbox_inches='tight')

# Selected units for the four core scenarios
fig, axes = plt.subplots(1, 4, figsize=(16, 7))
colors = {'carpenteri': '#1b9e77', 'entelloides': '#d95f02', 'lar': '#7570b3'}
for ax, k in zip(axes, [1, 2, 3, 4]):
    base_ax(ax)
    chosen = units.index[sel[k]]
    c = cells[cells['unit_id'].isin(chosen)]
    for sp, col in colors.items():
        cc = c[c['subspecies'] == sp]
        ax.scatter(cc['lon'], cc['lat'], s=0.3, color=col, linewidths=0, label=sp)
    r = table.iloc[k - 1]
    ax.set_title(f'{labels[k]}\n{r["ha_loss_avoided"]:,.0f} ha avoided', fontsize=9)
handles = [plt.Line2D([], [], marker='o', ls='', color=c, label=s) for s, c in colors.items()]
fig.legend(handles=handles, loc='lower center', ncol=3, title='Subspecies range')
fig.savefig(DIR_REPORTS / f'4_selected_units{SUFFIX}.png', dpi=200, bbox_inches='tight')
print('Done.')
