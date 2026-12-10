# Targeting a limited budget to protect lar gibbon habitat in Thailand

EE508 (Data Science for Conservation), Boston University. Individual project, December 2026.

**Question:** Which parts of the lar gibbon (*Hylobates lar*) range in Thailand should a fixed conservation budget protect to avoid the most habitat loss? The project compares targeting rules (cost-effective, threat only, habitat only, equal budget per subspecies, and others) in the style of Newburn et al. (2006) and EE508 Lab 3.

**Approach:**
1. Aggregate Hansen Global Forest Change (v1.13, 2000–2025) to a 0.01° (~1 km) grid across the native subspecies ranges in Thailand.
2. Predict forest loss with Extra Trees: train on 2012 conditions → 2013–2024 loss, then project 2026–2037 from 2025 conditions. Compare with OLS and a naive baseline using random and spatial-block cross-validation.
3. Restrict habitat to natural forest (Natural Forests of the World 2020) to exclude rubber and oil palm.
4. Combine projected habitat loss with an opportunity-cost index (forest area × district GDP per capita) for district × subspecies planning units, and simulate budget-constrained targeting scenarios.

## Scripts (run in order)

| Script | What it does |
|---|---|
| `scripts/config.py` | Paths and shared constants (imported by all scripts) |
| `scripts/01_inspect.py` | Checks the input data |
| `scripts/02_hansen_grid.py` | Builds the study area; aggregates Hansen tiles to the 0.01° grid |
| `scripts/03_forest_loss_model.py` | Builds features; cross-validates OLS vs. Extra Trees; projects forest loss |
| `scripts/gee_natural_forest_export.js` | Google Earth Engine script that exports the natural-forest share (run in the Code Editor) |
| `scripts/03b_natural_forest_grid.py` | Aggregates the Earth Engine export to the 0.01° grid |
| `scripts/04_targeting_scenarios.py` | Planning units, scenarios, tables and figures. Run with `--natural` for the main results (natural forest); without it for the all-tree-cover comparison |

Outputs (CSV tables and PNG figures) are written to `reports/`.

## Environment

Python with the `ee508` conda environment (geopandas, rasterio, scikit-learn, scipy, matplotlib, pyarrow).

## Data (not included in this repository)

Expected in `~/EE508/data/external/project/` (see `config.py`):

- IUCN Red List range map for *Hylobates lar* (`T10548A17967253.gpkg`, assessment 17967253)
- IUCN Threatened Mammal Species Richness 2025 (`Mammals_THR_SR_2025.tif`): number of threatened mammal species per pixel; used as the co-benefit weight (scenario S5) and as a model predictor
- IUCN Mammal Species Richness 2025 (`Mammals_SR_2025.tif`): downloaded and listed in `config.py` but not used in the analysis
- Hansen et al. (2013) Global Forest Change v1.13: `treecover2000` and `lossyear` tiles 30N_090E, 30N_100E, 20N_090E, 20N_100E, 10N_090E, 10N_100E (in `hansen/`)
- Kummu et al. (2025) GDP per capita, admin-2 polygons (`polyg_adm2_gdp_perCapita_1990_2022.gpkg`, Zenodo)
- Natural Forests of the World 2020 (Neumann et al. 2025), exported via `gee_natural_forest_export.js`

## How to reproduce

1. **Get the data** into `~/EE508/data/external/project/`:
   - IUCN range map (*Hylobates lar*) and the Mammal / Threatened Mammal Species Richness 2025 rasters: IUCN Red List ([species range data](https://www.iucnredlist.org/resources/scientific-papers/data-repository) and [other spatial downloads](https://www.iucnredlist.org/resources/spatial-data/other-spatial-downloads); free account required).
   - Hansen tiles (into `hansen/`), from the [Global Forest Change 2000–2025 download page](https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13/download.html) ([interactive viewer](https://glad.earthengine.app/view/global-forest-change)):
     ```bash
     BASE=https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13
     for t in 30N_090E 30N_100E 20N_090E 20N_100E 10N_090E 10N_100E; do
       for l in treecover2000 lossyear; do
         curl -sSO -C - "$BASE/Hansen_GFC-2025-v1.13_${l}_${t}.tif"
       done
     done
     ```
   - Kummu et al. GDP per capita: `polyg_adm2_gdp_perCapita_1990_2022.gpkg` from [Zenodo](https://zenodo.org/records/16741980).
2. **Run the Python scripts** from the repository root with the `ee508` environment active:
   ```bash
   conda activate ee508
   python scripts/01_inspect.py
   python scripts/02_hansen_grid.py          # ~1 min
   python scripts/03_forest_loss_model.py    # ~1-2 min
   ```
3. **Natural-forest share (Google Earth Engine):** the dataset is [Natural Forests of the World 2020](https://developers.google.com/earth-engine/datasets/catalog/projects_nature-trace_assets_forest_typology_natural_forest_2020_v1_0_collection) (Neumann et al. 2025, [doi:10.1038/s41597-025-06097-z](https://doi.org/10.1038/s41597-025-06097-z)). Paste `scripts/gee_natural_forest_export.js` into the [Earth Engine Code Editor](https://code.earthengine.google.com) (noncommercial registration), click Run, and run the export task (~6 min). Download `natural_forest_pct_0001deg.tif` from the `EE508` folder in Google Drive into the data folder.
4. **Finish:**
   ```bash
   python scripts/03b_natural_forest_grid.py
   python scripts/04_targeting_scenarios.py --natural   # main results
   python scripts/04_targeting_scenarios.py             # all-tree-cover comparison
   ```

Report figures and tables: Figure 1 = `3_forestloss_pred_map.png` + `4_cost_per_ha_avoided_map.png`; Figure 2 = `4_supply_curve_natural.png`; Figure 3 = `4_selected_units_natural.png`; Table 1 = `3_mse_out_of_sample.csv`; Tables 2–3 = `4_scenario_outcomes_natural.csv`, `4_budget_sensitivity_natural.csv`; Table 4 compares the `_natural` and default outputs. Cross-validation folds use a fixed seed (508), but Extra Trees results can vary slightly across machines and library versions.

## Key parameters

Forest = tree cover ≥ 30%; natural forest = probability ≥ 0.5; 12-year windows; 5 × 5-cell neighborhood features; 30-year horizon; budget = 10% of the total cost of protecting all habitat (sensitivity 5–30%); random seed 508.
