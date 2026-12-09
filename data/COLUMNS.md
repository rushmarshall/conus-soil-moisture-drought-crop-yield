# Columns of the data files

Every column of every CSV file under `data/`, file by file. Codes used throughout:

- **names kept from the code**: `planted` denotes the synthetic yields of known response duration, `build-up` a deficit accumulating over the stated months, `time scale` the accumulation period, `raw gain` the uncalibrated gain, `permuted gain` the selection bias, `left-out` or `held-out` years the withheld years, `loading` a ridge coefficient and `weighted mean lag` the temporal center (README.md, Terms in the code and the manuscript).
- **crop**: `corn` (grain), `soybean`, `winter_wheat`, `cotton` (upland, lint) and `sorghum` (grain).
- **FIPS**: five-digit county code of the 2022 Census boundaries, written without its leading zero; `State_FIPS` is its first two digits.
- **layer**: `swvl1` 0–7 cm, `swvl2` 7–28 cm, `swvl3` 28–100 cm and `l0028` 0–28 cm of the ERA5-Land soil water.
- **time scale** (`ts`, or the `mWW` ending of a series), the accumulation period: the mean of the WW months ending in the month read (`m01`, `m03`, `m06`, `m09`, `m12`).
- **series**: `<index>_<layer>_<time scale>`, where the index is `esmi`, the empirical standardized soil moisture index (ESMI) of the ERA5-Land soil water, standardized per calendar month against its 1991–2020 values.
- **month** (the month at which an index is read): `eval` the evaluation month (one month before maturity, rainfed calendar), `firr` the evaluation month of the irrigated calendar, `maturity` the maturity month, `aug` August, `annual` the mean of the twelve months of the calendar year.
- Correlations are taken with the yield anomaly, the county yield minus its linear 1950–2021 trend, over at least 20 years in which both exist. `p` values are two-sided; `bh` marks Benjamini-Hochberg significance at q < 0.05 within a family of counties.
- An empty cell is a value that is not defined for that row.

## `printed_values.csv`

| Column | Note |
|---|---|
| `key` | Name of the value; the part before the first dot is its namespace, which `RESULT_MAP.csv` uses. The namespace `h332` holds values of the product comparison (`code/multi_dataset*.py`) beside the namespace `multi_dataset`: the winter wheat stratum cells under both names are equal, and the aridity-within-region and 1991-2014 values are under `h332` only |
| `value` | The value as JSON: a number, a list (an interval is `[lower, upper]`), a string or an object |
| `unit` | Unit of the value; empty when it has none |
| `n` | Sample size behind the value (counties, cells, years or draws, as the definition says), as JSON |
| `definition` | What the value is and how it was computed |
| `source` | Result file of the step that wrote the value, under `results/`; the files of `further_analyses.py` and `excess_moisture.py`, named here under `results/further/`, are written to `results/` itself, and `data/results/` holds those of Figures S11 and S18 |

## `inputs/nass_20260730/`

The three staged inputs come from the July 30, 2026 USDA Quick Stats crops release identified in `PROVENANCE.json`.

| File | Columns |
|---|---|
| `yield_panel_clean.csv.gz` | `FIPS`, harmonized county identifier; `FIPS_NASS`, provider county identifier; `State_FIPS`, state identifier; `Year`, harvest year; `Crop`, crop name; `Yield`, output per harvested acre; `Unit`, provider yield unit; `Yield_Anomaly`, residual from the county-crop linear trend fitted over 1950–2021; `n_years`, number of reported yields in the same period for that county and crop |
| `state_year_dates.csv` | `short_desc`, USDA Crop Progress item; `state`, state FIPS; `year`, reporting year; `day50`, interpolated day of the year at which the item reaches 50 percent on a 365-day calendar; `n_reports`, weekly observations used; `crop`, crop name; `role`, maturity proxy or descriptive stage |
| `census_share_county_year.csv.gz` | `crop`, crop name; `FIPS`, county identifier; `year`, interpolation year; `share`, irrigated fraction of harvested acres; `n_census`, number of census years with a usable share for that county and crop |

## `RESULT_MAP.csv`

| Column | Note |
|---|---|
| `item` | Printed figure or table; `Text` for the text: the result files outside `printed_values.csv` from which it prints values, and the namespaces that serve the text and no figure or table |
| `files` | Files under `data/` that hold the values behind it, separated by `;` |
| `value_namespaces` | Namespaces of the keys of `printed_values.csv` that it prints or draws |
| `reads_gridded_or_panel_files` | `yes` when its values also come from gridded fields or county panel files that the code computes and `data/` does not hold |
| `gridded_or_panel_files_not_in_data` | Names of those files (braces stand for the parts of a name that vary) |

## `tables/Table_S1a_layer_lag.csv`

Table S1 part (a), one row per printed row, the interval printed beneath a value placed beside it. The temporal center is the mean lag of the distributed-lag regression on the 1-month ESMI, weighted by the absolute ridge coefficients (Equation 9 of the article), in months before the evaluation month; the calibrated gain is the cross-validated R² of the 6-month ESMI minus that of the most informative of its six 1-month values, less the mean of that difference over 200 within-county permutations (Equation 7). The last rows give the difference in temporal center between two crops at the 0–7 cm layer with the evaluation date moved to maturity and to 15, 45 and 60 days before it.

| Column | Note |
|---|---|
| `Quantity` | `Temporal center, months`, `Calibrated gain`, or the temporal center at 0–7 cm with the evaluation date named |
| `Row` | Crop, the difference between two crops, or the corn minus soybean contrast on the counties of both crops (`paired`) and with the years resampled |
| `0-7 cm` | Value at the 0–7 cm layer; empty where only an interval is printed |
| `0-7 cm, 95% interval` | Its 95% interval: state bootstrap (Bonferroni-adjusted, K = 10, for the differences between crops) or, on the rows with years resampled, year-block resampling |
| `28-100 cm` | The same at the 28–100 cm layer |
| `28-100 cm, 95% interval` | Its interval |
| `0-28 cm` | The same at the 0–28 cm layer |
| `0-28 cm, 95% interval` | Its interval |

## `tables/Table_S1b_duration_sensitivity.csv`

Table S1 part (b): the calibrated gain of the 6-month ESMI of the 0–7 cm layer over the most informative of its single months, in cross-validated R², for the reference test and its sensitivity tests, one row per printed test and interval (a test printed with two intervals takes two rows with the same values; the unrounded cells of the first tests are in `results/duration_test_cells.csv`).

| Column | Note |
|---|---|
| `Test` | The reference test at the evaluation month, or the design changed in the sensitivity test |
| `Interval` | Type of the 95% interval: `SB`, state bootstrap (2,000 draws of the states with replacement); `wild cluster bootstrap`, wild cluster bootstrap with the states as clusters; `YB`, year-block resampling of the 15 five-year blocks with the folds refitted in each draw (crop-area weighted row: folds kept); `YB env.`, the envelope of the year-block intervals with one state removed at a time; empty for a row printed without an interval |
| `Corn` | Cross-county mean of the calibrated gain for corn; empty where the test was not run for the crop, `n/a` where the stratum is below the reporting floor |
| `Corn, 95% interval` | Its 95% interval, of the type in `Interval` |
| `Soybean` | The same for soybean |
| `Soybean, 95% interval` | Its interval |
| `Winter wheat` | The same for winter wheat |
| `Winter wheat, 95% interval` | Its interval |
| `Sorghum` | The same for sorghum |
| `Sorghum, 95% interval` | Its interval |
| `Cotton` | The same for cotton |
| `Cotton, 95% interval` | Its interval |

## `tables/Table_S1c_planted_controls.csv`

Table S1 part (c): the calibrated gain for synthetic yield anomalies of the corn counties built on the real index, at the signal shares printed (unrounded values in `results/duration_test_planted_controls.csv` and `results/duration_test_buildup_controls.csv`, and for one month at lag 1 of the 6-month test under `dur.m6plant*.single_lag1` in `printed_values.csv`).

| Column | Note |
|---|---|
| `Synthetic signal` | No signal, a signal carried by one month (its lag before the evaluation month), a deficit accumulating over the number of months named and ending at the evaluation month, or the even mean of the months averaged; the last row, the resolution limit, is the shortest accumulation whose interval is not wholly below zero |
| `6 months, share 0.05` | Calibrated gain of the 6-month ESMI over the most informative of its six single months, with the signal explaining 5% of the yield variance; empty where the arm was not run |
| `6 months, share 0.05, 95% interval` | Its 95% state-bootstrap interval |
| `6 months, share 0.10` | The same with the signal explaining 10% |
| `6 months, share 0.10, 95% interval` | Its interval |
| `6 months, share 0.20` | The same with the signal explaining 20% |
| `6 months, share 0.20, 95% interval` | Its interval |
| `3 months, share 0.05` | Calibrated gain of the 3-month ESMI over the most informative of its three single months, share 5% |
| `3 months, share 0.05, 95% interval` | Its interval |

## `tables/Table_S1d_month_by_month_skill.csv`

Table S1 part (d): the cross-county mean of the blocked cross-validated R² of the 1-month ESMI of the 0–7 cm layer in each of the six months that the 6-month ESMI averages, one lag for all counties of a crop, without selection in the folds and without calibration, beside those of the 3- and 6-month ESMI on the same folds (`month_by_month_skill.py`; unrounded values under `monthskill.` in `printed_values.csv`).

| Column | Note |
|---|---|
| `Index` | The month read, relative to the evaluation month, the 3- or 6-month ESMI, or that index minus the month of highest mean skill among those it averages |
| `<crop>` | Cross-county mean, R² |
| `<crop>, 95% interval` | Its 95% joint state-bootstrap interval |

## `tables/Table_S2_regions.csv`

| Column | Note |
|---|---|
| `Region` | Region over which county results are averaged |
| `States` | States (and the District of Columbia) that form the region |
| `Corn` | Sample counties of corn in the region; `-` where the region holds none |
| `Soybean` | The same for soybean |
| `Winter wheat` | The same for winter wheat |
| `Sorghum` | The same for sorghum |

## `tables/Table_S3_long_time_scales.csv`

| Column | Note |
|---|---|
| `Crop` | Crop; a row naming a soil layer (0-7, 7-28, 28-100 or 0-28 cm, the last formed by equation 1 of the article) heads the five crops of that layer |
| `9 months` | Cross-county mean of the blocked cross-validated R² (Equation 6) of the 9-month ESMI of that layer (evaluation month), with its 95% state-bootstrap interval |
| `12 months` | The same at 12 months |
| `9 minus 6 months` | Mean of the county differences between 9 and 6 months, on the same bootstrap draws |
| `12 minus 9 months` | Mean of the county differences between 12 and 9 months |

## `tables/Table_S4_key_quantities.csv`

| Column | Note |
|---|---|
| `Crop` | Crop |
| `Counties (states)` | Sample counties of the crop, with the number of states in parentheses |
| `Mean r` | Cross-county mean r of the 3-month ESMI (0–7 cm, evaluation month) with the yield anomaly, 1950–2021, with its 95% state-bootstrap interval |
| `Cross-validated R2` | Cross-county mean blocked cross-validated R² of the same series, with its interval |
| `Optimal accumulation period (share of counties, %)` | Modal accumulation period with the highest county cross-validated R² (`None` when no period exceeds zero), with its share of counties; the no-association reference that the table prints after the share is `best_time_scale.<crop>.all.<period>.reference.expected_share` in `printed_values.csv` |
| `Counties at q < 0.05, % (positive r / negative r)` | Shares of counties with r significant at q < 0.05, positive and negative |
| `Temporal center, months (calendar center)` | Temporal center of the 0–7 cm layer, in months before the evaluation month, with the calendar center in parentheses where it is defined (intervals in Table S1) |
| `Irrigated minus rainfed mean r` | Difference of the mean r between irrigated and rainfed counties, with its interval |
| `Arid minus humid mean r, 1980 to 2014` | Difference of the mean r between arid and humid counties over 1980–2014, with its interval; a dash where a class has fewer than 30 counties or 5 states |
| `August minus evaluation-month mean r` | Mean r in August minus that at the evaluation month, over the counties not evaluated in August, with its interval |
| `National r` | r of the national crop-area-weighted yield anomaly with the national crop-weighted ESMI; `*` marks q < 0.05 across the 15 national fits |

## `results/correlation_summary.csv`

| Column | Note |
|---|---|
| `method` | Index: `esmi` |
| `crop` | Crop |
| `layer` | Soil layer |
| `ts` | Time scale |
| `month` | Month at which the index is read |
| `n_counties` | Counties with a correlation |
| `mean_r` | Cross-county mean of the Pearson r |
| `median_r` | Cross-county median of r |
| `share_neg` | Counties with r below zero, % |
| `mean_rho` | Cross-county mean of the Spearman rank correlation |
| `fdr_share` | Counties significant at q < 0.05 (Benjamini-Hochberg), % |
| `uncorrected_share` | Counties with p < 0.05, % |
| `mean_r2` | Cross-county mean of r² |
| `mean_abs_r` | Cross-county mean of the absolute r |
| `n_joint_min` | Fewest joint years of index and yield anomaly in any county |
| `n_below_40` | Counties with fewer than 40 joint years |
| `irrigated_n` | Irrigated counties (irrigated fraction 0.25 or more) |
| `irrigated_mean_r` | Mean r over the irrigated counties |
| `rainfed_n` | Rainfed counties |
| `rainfed_mean_r` | Mean r over the rainfed counties |
| `mean_r_ci_lo` | Lower bound of the 95% state-bootstrap interval of `mean_r` (2,000 draws) |
| `mean_r_ci_hi` | Upper bound of that interval |

## `results/county_correlations.csv`

| Column | Note |
|---|---|
| `crop` | Crop |
| `FIPS` | County |
| `series` | Index series |
| `month` | Month at which the series is read |
| `r` | Pearson r with the yield anomaly |
| `n` | Joint years |
| `p` | Two-sided p of r |
| `rho` | Spearman rank correlation |
| `bh_sig` | Significant at q < 0.05 across the counties of the crop, series and month |
| `irrigated_class` | `irrigated` or `rainfed` (MIRCA-OS irrigated fraction 0.25 or more), empty where it is not defined |

## `results/county_correlations_9_12_months.csv`

| Column | Note |
|---|---|
| `crop` | Crop |
| `FIPS` | County |
| `series` | Index series at 9 or 12 months (0–7 cm) |
| `month` | Month at which the series is read |
| `r` | Pearson r with the yield anomaly |
| `n` | Joint years |
| `p` | Two-sided p of r |
| `rho` | Spearman rank correlation |
| `bh_sig` | Significant at q < 0.05 across the counties of the crop and series |
| `depart_touch` | The county was left out of the 9- and 12-month statistics; `False` in every row |
| `bh_sig_union_9_12` | Significant at q < 0.05 within the second test family, the 9- and 12-month series together |

## `results/county_cross_validated_r2.csv`

| Column | Note |
|---|---|
| `crop` | Crop |
| `FIPS` | County |
| `series` | Index series, read at the evaluation month |
| `cvr2_block` | Cross-validated R² with five-year blocks left out in turn |
| `cvr2_loyo` | Cross-validated R² with one year left out in turn |
| `cvr_block` | Correlation of the left-out anomalies with their predictions, five-year blocks |

## `results/county_cross_validated_r2_9_12_months.csv`

| Column | Note |
|---|---|
| `crop` | Crop |
| `FIPS` | County |
| `series` | Index series at 9 or 12 months (0–7 cm), read at the evaluation month |
| `cvr2_block` | Cross-validated R² with five-year blocks left out in turn |
| `cvr2_loyo` | Cross-validated R² with one year left out in turn |
| `cvr_block` | Correlation of the left-out anomalies with their predictions, five-year blocks |
| `depart_touch` | The county was left out of the 9- and 12-month statistics; `False` in every row |

## `results/county_correlations_multi_dataset.csv`

Series codes: `e5esmi_l0_7` and `e5esmi_l0_28` the ERA5-Land ESMI of 0–7 and 0–28 cm, `cci` the ESMI of ESA CCI Combined v09.2 soil moisture, `gleam_sms` and `gleam_smrz` the ESMI of GLEAM v4.3a surface and root-zone soil moisture. Each series is read at the evaluation month over the county-years 1980–2014 at which every series has a value.

| Column | Note |
|---|---|
| `fips` | County |
| `mapclass` | Number (0 to 3) of the three surface series (`e5esmi_l0_7`, `cci`, `gleam_sms`) whose 3-month r is positive and significant at q < 0.05; −1 for a county outside the 3-month sample |
| `r\|e5esmi_l0_7\|m01` | r of the 1-month `e5esmi_l0_7` with the yield anomaly; each `r\|<series>\|mWW` column is that series at that time scale |
| `r\|e5esmi_l0_7\|m03` | The same at 3 months |
| `r\|e5esmi_l0_7\|m06` | The same at 6 months |
| `r\|cci\|m01` | r of `cci`, 1 month |
| `r\|cci\|m03` | r of `cci`, 3 months |
| `r\|cci\|m06` | r of `cci`, 6 months |
| `r\|gleam_sms\|m01` | r of `gleam_sms`, 1 month |
| `r\|gleam_sms\|m03` | r of `gleam_sms`, 3 months |
| `r\|gleam_sms\|m06` | r of `gleam_sms`, 6 months |
| `r\|e5esmi_l0_28\|m01` | r of `e5esmi_l0_28`, 1 month |
| `r\|e5esmi_l0_28\|m03` | r of `e5esmi_l0_28`, 3 months |
| `r\|e5esmi_l0_28\|m06` | r of `e5esmi_l0_28`, 6 months |
| `r\|gleam_smrz\|m01` | r of `gleam_smrz`, 1 month |
| `r\|gleam_smrz\|m03` | r of `gleam_smrz`, 3 months |
| `r\|gleam_smrz\|m06` | r of `gleam_smrz`, 6 months |
| `bh\|e5esmi_l0_7\|m03` | 3-month r of `e5esmi_l0_7` significant at q < 0.05 across the counties of the crop |
| `bh\|cci\|m03` | The same for `cci` |
| `bh\|gleam_sms\|m03` | The same for `gleam_sms` |
| `bh\|e5esmi_l0_28\|m03` | The same for `e5esmi_l0_28` |
| `bh\|gleam_smrz\|m03` | The same for `gleam_smrz` |
| `idx\|cci` | County correlation over time between the 3-month `cci` and the 3-month `e5esmi_l0_7` |
| `idx\|gleam_sms` | The same for `gleam_sms` |
| `idx\|e5esmi_l0_28` | The same for `e5esmi_l0_28` |
| `idx\|gleam_smrz` | The same for `gleam_smrz` |
| `crop` | Crop |

## `results/county_sample.csv`

Calendar columns come in two sets, `_noirr` for the rainfed and `_firr` for the irrigated GGCMI Phase 3 calendar.

| Column | Note |
|---|---|
| `crop` | Crop |
| `FIPS` | County |
| `n_yield_years` | Years with a NASS yield, 1950–2021 |
| `crop_weight_km2` | Crop-weighted area of the county: the area of each 0.1° cell in the county times the mean 1950–2021 CropAT-US fraction of the crop, summed, in km² |
| `anchor_day_noirr` | Day of year 30 days before maturity, the county median over its calendar cells |
| `maturity_day_noirr` | Maturity day of year |
| `eval_month_noirr` | Evaluation month, the calendar month of the anchor day |
| `maturity_month_noirr` | Calendar month of the maturity day |
| `data_source_used_noirr` | The `data_source_used` code of the GGCMI calendar cell |
| `nearest_cell_noirr` | The calendar was taken from the nearest valid calendar cell within 1° |
| `anchor_day_firr` | As `anchor_day_noirr`, irrigated calendar |
| `maturity_day_firr` | As `maturity_day_noirr`, irrigated calendar |
| `eval_month_firr` | As `eval_month_noirr`, irrigated calendar |
| `maturity_month_firr` | As `maturity_month_noirr`, irrigated calendar |
| `data_source_used_firr` | As `data_source_used_noirr`, irrigated calendar |
| `nearest_cell_firr` | As `nearest_cell_noirr`, irrigated calendar |
| `State_FIPS` | State |

## `results/evaluation_month_by_county.csv`

| Column | Note |
|---|---|
| `FIPS` | County |
| `crop` | Crop |
| `anchor_day_noirr` | Day of year 30 days before maturity, rainfed calendar |
| `eval_month` | Evaluation month, rainfed calendar |
| `maturity_day_noirr` | Maturity day of year, rainfed calendar |
| `maturity_month` | Maturity month, rainfed calendar |
| `anchor_day_firr` | Day of year 30 days before maturity, irrigated calendar |
| `firr_eval_month` | Evaluation month, irrigated calendar |
| `maturity_month_firr` | Maturity month, irrigated calendar |
| `data_source_used` | The `data_source_used` code of the GGCMI calendar cell, rainfed calendar |
| `nearest_cell_flag` | The calendar was taken from the nearest valid calendar cell within 1° |
| `crop_weight_km2` | Crop-weighted area of the county, km² (as in `county_sample.csv`) |

## `results/planting_month_by_county.csv`

| Column | Note |
|---|---|
| `crop` | Crop |
| `FIPS` | County |
| `planting_day` | GGCMI Phase 3 planting day of year, rainfed calendar |
| `planting_month` | Calendar month of the planting day |
| `eval_month` | Evaluation month |
| `season_months` | Months from the planting month to the evaluation month, both included |

## `results/irrigated_share_by_county.csv`

| Column | Note |
|---|---|
| `FIPS` | County |
| `crop` | Crop |
| `irrigated_ha_mean` | MIRCA-OS v0.1 irrigated harvested area, mean of 2000, 2005, 2010 and 2015, hectares |
| `rainfed_ha_mean` | Rainfed harvested area, the same years, hectares |
| `irrigated_share` | Irrigated fraction of the harvested area, the ratio of the two means |
| `irrigated_class` | `irrigated` at a fraction of 0.25 or more, otherwise `rainfed`; empty where there is no harvested area |

## `results/region_by_county.csv`

| Column | Note |
|---|---|
| `crop` | Crop |
| `FIPS` | County |
| `State_FIPS` | State |
| `region` | `Corn Belt`, `Gt Plains` (Great Plains), `Delta/SE` (Delta and Southeast), `Eastern` or `West` (Table S2) |

## `results/drought_areal_extent.csv`

| Column | Note |
|---|---|
| `method` | Index: `esmi` |
| `layer` | Soil layer |
| `ts` | Time scale |
| `mean` | Mean over 1950–2021 of the annual areal extent of drought, % of the domain: each month's share of the domain below −1.0, weighting each cell by its 1950–2021 mean summed fraction of the five crops, averaged over the twelve months of the year |
| `max` | Largest annual extent over 1950–2021, % |
| `max_year` | Year of that extent |
| `august_mean` | Mean over 1950–2021 of the August extent, weighted in the same way, % |
| `unweighted_mean` | As `mean`, every cell weighted equally |
| `unweighted_august_mean` | As `august_mean`, every cell weighted equally |

## `results/national_yield_climate_index_series.csv`

| Column | Note |
|---|---|
| `crop` | Crop |
| `year` | Year |
| `yield_level` | National crop-area-weighted mean county yield |
| `yield_trend` | Its linear 1950–2021 trend |
| `yield_anomaly_pct` | Yield minus trend, % of the trend |
| `ONI` | Oceanic Niño Index averaged over the 3 months ending at each county's evaluation month, crop-area-weighted over counties |
| `PDO` | The same for the Pacific Decadal Oscillation index |
| `AMO` | The same for the Atlantic Multidecadal Oscillation index |

## `results/crop_composition_by_year.csv`

From the CropAT-US 1 km maps; a cell is cultivated when its cropland fraction is 0.1 or more, and an area is the sum of the cropland fraction over cultivated cells.

| Column | Note |
|---|---|
| `year` | Year |
| `area_mha` | Cultivated crop area, Mha |
| `Corn` | Area of cells whose dominant crop is corn, Mha |
| `Soybean` | The same for soybean |
| `Winter Wheat` | The same for winter wheat |
| `Spring Wheat` | The same for spring wheat |
| `Durum Wheat` | The same for durum wheat |
| `Cotton` | The same for cotton |
| `Sorghum` | The same for sorghum |
| `Barley` | The same for barley |
| `Rice` | The same for rice |
| `Others` | The same for all other crops |
| `shannon` | Shannon index of the crop-class shares |
| `simpson` | Simpson diversity index, one minus `hhi` |
| `hhi` | Herfindahl index, the sum of squared crop-class shares |
| `cells` | 1 km cells with a cropland fraction above zero |
| `cells_01` | Cells with a cropland fraction of 0.1 or more |
| `intensity` | Mean cropland fraction of the cells with a fraction above zero |
| `intensity_idx` | `intensity` relative to 1950, 1950 = 100 |
| `spec_idx` | `hhi` relative to 1950, 1950 = 100 |

## `results/duration_test_cells.csv`

The duration test of Table S1 part (b): per county, the permutation-calibrated gain, the blocked cross-validated R² of the 6-month ESMI of the 0–7 cm layer minus that of the best single 1-month value of the same six months chosen inside each training fold, minus the mean of the same difference over 200 within-county permutations of the yield anomaly years. One row per crop and test; written by `duration_robustness.py` and `duration_robustness_extra.py`.

| Column | Note |
|---|---|
| `crop` | Crop |
| `test` | `reference`, the 6-month ESMI against its best single month at the evaluation month (30 days before maturity); `at_maturity`, `15_days_before_maturity`, `45_days_before_maturity` and `60_days_before_maturity`, the same test with the evaluation month moved to the month holding that day; `3_month_best_of_three`, the 3-month ESMI against the best of its three single months |
| `interval` | `state_bootstrap`, 2,000 draws of the states with replacement |
| `weighting` | `none`, each county counted once; `crop_area`, counties weighted by the area of the crop |
| `mean_gain` | Cross-county mean of the calibrated gain, R² |
| `ci_lo` | Lower bound of the 95% interval |
| `ci_hi` | Upper bound of the 95% interval |
| `n_counties` | Counties with a gain |
| `interval_side` | `below_zero`, `includes_zero` or `above_zero` |
| `raw_gain_mean` | Cross-county mean of the gain before calibration, R²; empty for the weighted rows |
| `permuted_gain_mean` | Cross-county mean of the gain over the permutations, which is subtracted from the raw gain; empty for the weighted rows |
| `mean_key` | Key of `mean_gain` in `printed_values.csv` |
| `interval_key` | Key of the interval in `printed_values.csv` |

## `results/duration_test_buildup_controls.csv`

Planted build-up controls of the calibrated gain (Table S1 part (c)): synthetic yields on the corn counties as in `results/duration_test_planted_controls.csv`, with the signal placed on one month or on the even mean of two to five consecutive months, under the same estimator and calibration (`duration_buildup.py`). The noise, single-month (lag 4) and even arms of six lags repeat those of the planted controls and must reproduce them.

| Column | Note |
|---|---|
| `lags` | Number of single months in the comparison, 6 or 3 |
| `arm` | `noise`, `spring` and `even` as in the planted controls; `single_lag0`, the signal on the evaluation month alone; `buildK_lag0`, the signal on the even mean of the K months ending at the evaluation month; `buildK_lag1`, the same ending one month before it |
| `signal_lags` | Lags carrying the signal, 0 being the evaluation month, separated by semicolons; empty for `noise` |
| `mean_gain` | Cross-county mean of the calibrated gain, R² |
| `ci_lo` | Lower bound of its 95% corn-state bootstrap interval |
| `ci_hi` | Upper bound of its 95% corn-state bootstrap interval |
| `interval_side` | `loss` (interval below zero, the sign of a one-month signal), `spans` or `gain` (interval above zero, the sign of an even-mean signal) |
| `n_counties` | Corn counties with a gain |
| `fixed_lag` | The single lag held fixed for the selection-free gain: the lag of highest cross-county mean cross-validated R² |
| `selection_free_gain` | Cross-county mean of the cross-validated R² of the averaged index minus that of the fixed lag, on the same rows and folds |
| `selection_free_ci_lo` | Lower bound of its 95% corn-state bootstrap interval |
| `selection_free_ci_hi` | Upper bound of its 95% corn-state bootstrap interval |
| `bias` | Cross-county mean of the calibrated gain minus the selection-free gain, per county: the bias left after calibration |
| `bias_ci_lo` | Lower bound of its 95% corn-state bootstrap interval |
| `bias_ci_hi` | Upper bound of its 95% corn-state bootstrap interval |
| `bias_side` | `toward a loss` (interval below zero), `toward a gain` (interval above zero) or `not significant` |

## `results/duration_test_planted_controls.csv`

Planted controls of the calibrated gain: synthetic yields on the corn counties, the trend plus noise with a share of 0.05 of its variance placed on a soil moisture signal, under the same estimator and calibration. At six lags they reproduce the controls of `skill_benchmark.py`; at three lags they test the `3_month_best_of_three` rows.

| Column | Note |
|---|---|
| `lags` | Number of single months in the comparison, 6 or 3 |
| `arm` | `noise`, no signal (passes when the interval includes zero); `spring`, the signal on one month, lag 4 at six lags, and `spring_lag0` to `spring_lag2`, the signal on each lag at three (passes when the lower bound is not above zero); `even`, the signal on the mean of the months (passes when the lower bound is above zero) |
| `mean_gain` | Cross-county mean of the calibrated gain, R² |
| `ci_lo` | Lower bound of its 95% corn-state bootstrap interval |
| `ci_hi` | Upper bound of its 95% corn-state bootstrap interval |
| `n_counties` | Corn counties with a gain |
| `passes` | Whether the arm meets its rule |
| `raw_gain_mean` | Cross-county mean of the gain before calibration, R² |
| `permuted_gain_mean` | Cross-county mean of the gain over the permutations, R² |

## `results/climate_index_correlations_quadratic_detrend.csv`

Mean county correlation of the yield anomaly with the 3-month ESMI of the 0–7 cm layer at the evaluation month and with the 3-month means of the ONI, PDO and AMO ending in it, under the linear detrend of the analysis and under a quadratic detrend in year; written by `fig6_quadratic_detrend.py`.

| Column | Note |
|---|---|
| `crop` | Crop |
| `series` | `ESMI`, `ONI`, `PDO` or `AMO` |
| `detrend` | `linear`, the yield anomaly of the analysis; `quadratic`, the county yield minus a quadratic in year fitted to at least 10 yields |
| `mean_r` | Mean of the county Pearson correlations over counties with at least 20 joint years |
| `ci_lo` | Lower bound of the 95% state-bootstrap interval (2,000 draws) |
| `ci_hi` | Upper bound of the 95% state-bootstrap interval |
| `n_counties` | Counties with a correlation |
| `interval_side` | `below_zero`, `includes_zero` or `above_zero` |

## `inputs/county_aridity_class.csv`

| Column | Note |
|---|---|
| `FIPS` | County, five digits |
| `aridity_index` | Mean annual precipitation divided by mean annual reference evapotranspiration, 1991–2020 |
| `aridity_class` | Aridity class of the index: `hyper-arid` (below 0.05), `arid` (0.05 to 0.20), `semi-arid` (0.20 to 0.50), `dry sub-humid` (0.50 to 0.65) or `humid` (0.65 and above); the analysis uses the bounds 0.50 and 0.65 of Zomer et al. (2022, https://doi.org/10.1038/s41597-022-01493-1), merging the classes below 0.50 |
| `P_ann_mm` | Mean annual precipitation, mm |
| `PET_ann_mm` | Mean annual reference evapotranspiration, mm |
| `n_years_P` | Years of precipitation in the mean |
| `n_years_PET` | Years of evapotranspiration in the mean |
| `baseline` | Years of the means |
| `P_source` | Source of the precipitation |
| `PET_source` | Source of the evapotranspiration |
| `index_definition` | Definition of the index |

## `inputs/merged_climate_indices_ONI_PDO_AMO.csv`

| Column | Note |
|---|---|
| `Date` | First day of the month |
| `ONI` | Oceanic Niño Index of the NOAA Climate Prediction Center |
| `PDO` | Pacific Decadal Oscillation index (ERSST version 5) of NOAA NCEI |
| `ENSO_Phase` | `El Niño` at an ONI of 0.5 or above, `La Niña` at −0.5 or below, otherwise `Neutral` |
| `AMO` | Unsmoothed detrended Atlantic Multidecadal Oscillation index of the NOAA Physical Sciences Laboratory, joined by calendar month; empty after January 2023 |
| `AMO_Phase` | `AMO+` where the AMO is above zero, `AMO-` otherwise, empty where it is missing |
| `Combined_Phase` | Label of the AMO and PDO phases together, as named in the source table; `Missing` where the AMO is missing |
