Validation package — A_Zone — framework v0.03
Created 2026-10-25T03:39:15+00:00

Extents
  roi        analysis area (focus zone) — areas/analysis_area_roi.geojson
  perimeter  urban perimeter = thermal reference of the SUHI z-score — areas/urban_perimeter_thermal_reference.geojson

tables/
  reference_stats.csv      mu, sigma (°C) of the reference, °C limits of each SUHI class, valid share
  extent_summary.csv       LST_t1, LST_t2, dLST (°C) and SUHI_t1, SUHI_t2, dSUHI (z) per extent:
                           n, mean, median, std, min, max, p05-p95 (water excluded as in mu, sigma)
  class_areas.csv          km² and share of LTZ…HTZ per extent and date
  pixel_samples_<ext>.csv  random 30 m pixels (lon/lat WGS84) with all variables, in_roi,
                           in_perimeter, water and frac_new_building (U-Net) when available
  rainfall_antecedent.csv  CHIRPS rain before each date (cell 5.2)
  cd_benchmark*.{csv,json} U-Net vs index differencing (cell 6.6)
  joint_regression_*       samples and commonality analysis (cell 8.1b)
  zonal_built_vs_unbuilt   pixels with vs without new buildings (cell 9.1)
  grid_cells.csv           grid cells (x, y in export CRS) with frac_new, dLST, dUHI, group (9.1b)
  grid_summary.json        groups, contrasts, dose-response, model, bootstrap CI (9.1b)
  robustness_scenarios.csv selected pair / anniversary pair / seasonal median (9.3)

Rasters (Google Drive export folder, cell 10.2)
  ROI:       <product>_<site>_t1 / _t2 / delta ...
  perimeter: <product>_<site>_perimeter_t1 / _t2 / delta ... (Landsat products only)

Consistency checks
  * extent_summary (perimeter, LST_t1 / LST_t2, mean) ≈ reference_stats mu_c
  * extent_summary (perimeter, SUHI_t1 / SUHI_t2, mean) ≈ 0 and std ≈ 1
  * SUHI = (LST - mu_c) / sigma_c for every row of pixel_samples
