# Crop phenology and hydroclimatic regime condition the agricultural significance of soil moisture

Sebastian R.O. Marshall, Duc Tran and Venkataraman Lakshmi. Corresponding author: Sebastian R.O. Marshall (smarsh46@jh.edu). Manuscript prepared for *Water Resources Research*. The code and result tables are kept at https://github.com/rushmarshall/conus-soil-moisture-drought-crop-yield, and the code reproduces the workflow and analysis of the article, from the source datasets, through the soil moisture index computed from them, to the statistics of its text, tables and figures.

The study asks whether the time scale of soil moisture drought most strongly correlated with the county yield anomalies of corn, soybean, winter wheat, upland cotton and sorghum in the contiguous United States, 1950 to 2021, reflects the duration of the deficit or the timing of each crop's critical period within the growing season. Soil moisture drought is measured by the empirical standardized soil moisture index (ESMI) of Carrão et al. (2016): the ERA5-Land soil water of each grid cell, averaged over a time scale of 1 to 12 months, is standardized against a Gaussian kernel estimate of its 1991–2020 distribution for the same calendar month, then averaged to counties over the land of each crop and read at the crop's evaluation month, one month before maturity. This repository holds the code that obtains the source datasets, computes the ESMI from their soil moisture, builds the county panel and recomputes every statistic of the article and its supporting information, together with the result tables of the published run, so that a reader can check a result without rerunning the analysis and compare a rerun with the published values.

## Contents

| Path | Holds |
|---|---|
| `code/acquire.py` | Download of the source datasets, the ERA5-Land monthly soil water among them, the county yield panel built from the NASS bulk file, and the staging of the inputs of the statistics |
| `code/esmi_index.py` | The ESMI computed from the monthly soil moisture of ERA5-Land, GLEAM and ESA CCI and written as the index files the analysis reads, with a self-test of its rules |
| `code/paths.py`, `code/values_ledger.py`, `code/publish_values.py` | The folders the analysis reads and writes, the values table that every step writes and compares with the published run, and the appending of new values to `data/printed_values.csv` |
| `code/check_values.py` | The check of the values table against the result files: each listed step rebuilds its keys from the result files it wrote, and every key is compared with `data/printed_values.csv` |
| `code/county_climate.py` | County-month ERA5-Land precipitation and 2 m air temperature |
| `code/climate_index_table.py` | The monthly ONI, PDO and AMO table, with the AMO joined by calendar month from the NOAA Physical Sciences Laboratory series |
| `code/county_panel.py` | The ESMI files read onto the study box with the domain mask, county weights, crop fractions, the crop-weighted county ESMI, evaluation months, irrigated shares and the county-year panel |
| `code/index_threshold_share.py`, `code/august_drought_extent.py` | The share of baseline cell-months at or below each drought threshold, the August extent of drought on the cropland domain and the reference drought years |
| `code/county_statistics.py`, `code/drought_diagnostics.py`, `code/skill_benchmark.py`, `code/layer_lag.py`, `code/long_time_scales.py` | County correlations, cross-validated skill, the distributed-lag regression, drought extent and classes, the single-month benchmark, and the 9- and 12-month time scales |
| `code/further_analyses.py`, `code/acreage_screen.py`, `code/excess_moisture.py` | Participation ratio, crop-area weighting, partial correlation given air temperature, ridge regression, the acreage screen and the excess-moisture share of insured losses |
| `code/duration_robustness.py`, `code/duration_robustness_extra.py`, `code/duration_values.py` | The duration test of Table S1 part (b), the 6-month ESMI against the best of its single months, and its sensitivity tests: the evaluation date moved, crop-area weighting and the 3-month ESMI against the best of its three months, with their planted controls and the values they write; `code/state_influence.py` provides its block-resampling functions |
| `code/duration_buildup.py` | The planted signals of Table S1 part (c) built up over 2 to 5 months, beside a signal in one month, at the 6-month and the 3-month test, each with a gain that involves no selection of a month and the bias left after calibration |
| `code/gain_strata.py`, `code/gain_covariates.py`, `code/excess_moisture_aridity.py`, `code/best_scale_reference.py` | The 6-month gain of winter wheat by aridity class and by the sign of the county r; the 6-month gain with detrended air temperature partialled out and with a standardized precipitation index in place of the ESMI; the winter wheat excess-moisture correspondence conditioned on aridity and on 1989 to 2021; and the shares of counties by best accumulation period against a permutation reference |
| `code/duration_yearblock_refit.py`, `code/duration_buildup_lag.py`, `code/duration_mixture.py`, `code/duration_m3_single_month.py`, `code/duration_calibration_margin.py`, `code/duration_dependence_reference.py`, `code/selection_free_gain.py` | Further tests of the duration test: the year-block interval of the gain with every fold refitted inside each draw; build-ups ending one or two months before the evaluation month; mixtures of a build-up and a single month across counties, the signed loading pattern and the soybean plants; single-month plants at the 3-month test at larger shares; the raw gain and null selection cost behind the calibrated gain; dependence-preserving references (circular shifts, five-year block permutations) and planted AR(1) noise; and a gain that involves no selection of a month |
| `code/gain_temp_infold.py`, `code/gain_temp_infold_strata.py`, `code/gain_temp_infold_strata_crops.py`, `code/gain_raw_null_strata.py`, `code/gain_joint_strata.py`, `code/gain_abandonment_screen.py`, `code/period_split.py`, `code/preplant_reach.py` | The 6-month gain with air temperature removed inside each training fold, nationally and by aridity class; the raw gain and null selection cost by aridity class; winter wheat by aridity class and sign of r jointly; the gain without county-years of extensive abandonment; the gain in 1950-1985, 1986-2021 and 1979-2021; and the reach of the six-month window before planting |
| `code/gain_s1b_rows.py`, `code/gain_few_clusters.py`, `code/gain_few_clusters_ww.py`, `code/gain_mc_screen.py`, `code/gain_mc_bounds.py` | The per-county gains behind the rows of Table S1 part (b), their state counts and few-cluster intervals (wild cluster bootstrap and state jackknife), and the bounds near zero recomputed at 10,000 draws |
| `code/lag_center_stats.py`, `code/lag_strata_wheat.py`, `code/lag_contrast_resample.py`, `code/lag_power.py`, `code/cornbelt_calendar.py`, `code/cotton_anchor.py`, `code/lead_persistence.py`, `code/region_contrast.py` | The temporal center: its penalty, bias and bias-corrected intervals; winter wheat within aridity classes; the soybean minus sorghum contrast without Texas, without Kansas and under the state jackknife, and bounds at 10,000 draws; the power of the year-block interval for the corn minus soybean contrast; calendar centers inside and outside the Corn Belt; cotton read in August; the persistence of the index behind the lead test; and the regional skill contrast of the Corn Belt with the Delta and Southeast |
| `code/excess_moisture_causes.py`, `code/telecon_neff.py`, `code/figS5_layer_strength.py` | The causes and loss stages of insured losses beside the excess-moisture correspondence; the national fits to the climate modes and the ESMI with the effective sample size under serial correlation; and the layer contrasts in mean absolute r |
| `code/calendar_maturity_gap.py` | The rainfed maturity day of corn against that of soybean in the crop calendar over the Corn Belt counties, and the share of each crop's Corn Belt counties evaluated in August or September |
| `code/multi_dataset*.py` | The comparison of the ERA5-Land ESMI with the ESMI of ESA CCI and GLEAM soil moisture, its independent checks, aridity within the producing regions for winter wheat, and the comparison restricted to 1991-2014 |
| `code/fig*_*.py` | Values behind single figures, each named by the figure it serves in the final numbering (no drawing code) |
| `code/figure_derived_values.py` | Values the figures draw or print that no other step writes, among them the difference between the correlation read in August and at the evaluation month with its 95% state-bootstrap interval, computed from the county result tables and the values table (no drawing code) |
| `data/printed_values.csv` | The values table of the published run: every value of the text, tables and figures and of the checks, with its unit, sample size, definition and result file |
| `data/tables/` | Tables S1 to S4 of the supporting information, cell by cell as printed, Table S1 in its three parts (a) to (c); the unrounded cells of Table S1 parts (b) and (c) are in `data/results/duration_test_cells.csv` and `data/results/duration_test_planted_controls.csv`, with the build-up controls in `data/results/duration_test_buildup_controls.csv` |
| `data/results/` | County, regional and national result tables; the cells of the duration test and its sensitivity tests (`duration_test_*.csv`); the mean county correlations under the quadratic detrend (`climate_index_correlations_quadratic_detrend.csv`); and `figure_derived_values.json`, the values written by `code/figure_derived_values.py` with their definitions, sample sizes and input checksums |
| `data/inputs/` | Derived inputs: the county aridity classes from gridMET and the monthly ONI, PDO and AMO table |
| `data/RESULT_MAP.csv` | Each figure (1 to 7, S1 to S16) and table (S1 to S4) with its files and the namespaces of its values in `printed_values.csv`, and a row for the result files outside that table from which the text prints values |
| `data/COLUMNS.md` | A note on every column of every CSV file under `data/` |
| `environment.yml`, `LICENSE` | The pinned environment and the licences |

## Requirements

The code runs on Python 3.12 with the packages pinned in `environment.yml`:

```sh
conda env create -f environment.yml
conda activate ch1-soil-moisture-yield
```

Two environment variables set the folders (`code/paths.py`): `CH1_SOURCE` holds the source datasets and the ESMI files computed from them, and `CH1_WORK` the intermediate products. Results are written to `results/` beside the code. Each step compares its inputs with the SHA-256 checksums recorded in the published run and reports the comparison; with `CH1_PINS=strict` a differing input stops the step instead, a setting that suits a rerun from the files of the published run but not one from new downloads. Every step reads the ESMI files by coordinate over the study box.

## Data sources

Each source dataset is available from its provider at the link below. The ESMI is not distributed as such: `code/esmi_index.py` computes it from the ERA5-Land monthly soil water that `code/acquire.py era5_land` downloads, and from the GLEAM and ESA CCI soil moisture, and the repository provides the code that computes the index and performs the analysis.

| Dataset | Link |
|---|---|
| ERA5-Land monthly averaged data, volumetric soil water layers 1 to 3 | https://doi.org/10.24381/cds.68d2bb30 |
| GLEAM v4.3a surface and root-zone soil moisture (Miralles et al., 2025) | https://www.gleam.eu |
| ESA CCI soil moisture, COMBINED product, v09.2 (Dorigo et al., 2025; Gruber et al., 2019) | https://doi.org/10.5285/d4e66299f5054129b8076fb7502949e1 |
| USDA NASS Quick Stats bulk crops file | https://www.nass.usda.gov/datasets |
| CropAT-US 1 km crop area and type, version 2 | https://doi.org/10.6084/m9.figshare.22822838.v2 |
| GGCMI Phase 3 crop calendar, version 1.01 | https://doi.org/10.5281/zenodo.5062513 |
| MIRCA-OS irrigated and rainfed harvested areas, version 0.1 | https://doi.org/10.4211/hs.60a890eb841c460192c03bb590687145 |
| US Census Bureau cartographic boundary file, counties, 1:500,000, 2022 | https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_county_500k.zip |
| USDA RMA cause of loss historical data files | https://pubfs-rma.fpac.usda.gov/pub/Web_Data_Files/Summary_of_Business/cause_of_loss/ |
| USDA RMA Summary of Business, state, county and crop files (liability) | https://pubfs-rma.fpac.usda.gov/pub/Web_Data_Files/Summary_of_Business/ |
| NOAA Oceanic Niño Index | https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt |
| NOAA ERSST v5 Pacific Decadal Oscillation index | https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat |
| NOAA PSL Atlantic Multidecadal Oscillation index, unsmoothed | https://psl.noaa.gov/data/correlation/amon.us.long.data |
| ERA5-Land daily aggregates, precipitation and 2 m air temperature (Google Earth Engine `ECMWF/ERA5_LAND/DAILY_AGGR`) | https://doi.org/10.24381/cds.68d2bb30 |
| gridMET daily precipitation and reference evapotranspiration (Abatzoglou, 2013) | https://doi.org/10.21429/qynh-qy46 |

## The soil moisture index

The ESMI standardizes soil water against its own seasonal climatology without assuming a distributional form. For every grid cell, calendar month and time scale, the mean water content of the k months ending in the month read is taken on the logit scale, whose unbounded support frees the kernel from the physical limits of water content; a Gaussian kernel density with the bandwidth of Sheather and Jones (1991), estimated from the 30 values of the same calendar month in 1991–2020, assigns every month a non-exceedance probability; and that probability, bounded to [10⁻⁶, 1 − 10⁻⁶], is transformed to a standard normal deviate, which limits the index to ±4.75. The ERA5-Land index covers the 0–7, 7–28, 28–100 and 0–28 cm layers at 1, 3 and 6 months and the 0–7 cm layer also at 9 and 12 months; the ESA CCI and GLEAM indices are fitted in the same way on each product's native grid.

The repository holds no index values. `code/esmi_index.py` computes the ESMI from the monthly soil moisture of each product, with the settings listed under Methods detail, and writes it in the layout that the stage `clip_esmi` of `county_panel.py` reads by coordinate name onto the 0.1° study box. That stage writes the domain mask, the cells with a finite 1-month 0–7 cm value in 1950–2024 whose centre lies in a county of the contiguous United States (81,489 cells in the published run), and every later step reads the clipped files and that mask. `CH1_INDEX_VERSION` names the folder of a set of clipped files under `$CH1_WORK/index/`, so that a second set of index files can be run beside the first.

Recomputed by `code/esmi_index.py` from the raw ERA5-Land soil water, the index equals that of the published run over all 81,489 cells of the domain, at every layer and time scale: the correlation is 1.0, every cell-month holds a value in both or in neither, and 5 of about 1.02 billion cell-months differ by more than 0.001, by at most 0.0013 in units of the index. The GLEAM and ESA CCI indices, recomputed at the cells of their grids nearest 360 cropland points, agree to the same precision, apart from one GLEAM root-zone cell and calendar month at the 3-month time scale, whose nearly invariant baseline gives the bandwidth equation three solutions, the published file carrying a different one from the solution the root search reaches. Soil water downloaded through `acquire.py era5_land` for a test area and year is identical to the values from which the published index was computed.

## Order of the steps

Each script states its usage and its stages, in order, in its first lines, and each step writes its results to `results/<step>/`. The values table `results/values.json` starts from the 15,952 values of the published run in `data/printed_values.csv`; a step that computes a value replaces it there, and `results/values_comparison.csv` records the value beside its published one and whether the two are equal, so that a rerun shows which values it reproduced.

1. **Source data and the index.** `python code/acquire.py census`, then `nass`, `cropat_us`, `ggcmi` and `climate_indices`; follow the printed steps of `mirca_os` and `rma`; place the monthly ERA5-Land precipitation and 2 m air temperature from Google Earth Engine (the temperature as the mean of the daily means) under `$CH1_SOURCE/era5_land_daily_statistics/`, then run `python code/county_climate.py`. `python code/acquire.py era5_land` downloads the monthly soil water (a Climate Data Store account is required), and `python code/esmi_index.py era5` computes the ERA5-Land ESMI from it; `python code/acquire.py gleam_cci` prints how to obtain the GLEAM and ESA CCI soil moisture, which `esmi_index.py gleam` and `esmi_index.py cci` standardize in the same way; `python code/acquire.py esmi` then confirms that every index file the analysis reads is in place.
2. **County panel.** `python code/county_panel.py <stage>` for `clip_esmi`, `weights`, `cropfrac`, `county_index`, `calendar`, `irrigation`, `panel` and `numbers`, in that order, then `python code/acquire.py stage_inputs` and `python code/index_threshold_share.py "$CH1_WORK/scratch/inputs"`.
3. **County statistics.** `county_statistics.py` (stages `selftest`, `plants`, `regression`, `regression_planted`, `coupling`, `smoothing`, `cv`, `folds`), `drought_diagnostics.py` (`plants`, `extent`, `flash`, `national`, `refyears`, `regions`), `skill_benchmark.py` (`selftest`, `plants_bench`, `plants_leakage`, `real_bench`, `recount`, `reading_timing`), `layer_lag.py` (`run swvl1`, `run swvl3`, `run l0028`, `control`, `numbers`; `reproduce` compares the swvl1 and swvl3 runs with `data/printed_values.csv`, and `numbers l0028` writes the 0–28 cm values), the Figure 2, 4 and 5 values (`fig2_regional.py`, `fig4_values.py`, `fig5_regions.py`), and then `long_time_scales.py` (`pins`, `stage`, `clip`, `regress`, `regress_planted`, `calendar`, `extend`, `deep_build`, `deep`, `manifest`), whose stage `clip` stages the 9- and 12-month files of step 2 and whose stage `deep_build` forms the 0–28 cm water content from the soil water by the thickness-weighted mean of equation 1 before the kernel is fitted, so that stage `deep` carries the 7–28, 28–100 and 0–28 cm layers to the accumulation periods of 9 and 12 months of Table S3 once each layer has reproduced its 1-, 3- and 6-month values of record.
4. **Further analyses.** `further_analyses.py <stage>` for each stage listed at the end of the file, `acreage_screen.py` and `excess_moisture.py`, then `multi_dataset.py` and `multi_dataset_long_scales.py` with their stages and their two checks.
5. **Duration test.** `python code/duration_robustness.py "$CH1_WORK/scratch/inputs"`, the folder that `acquire.py stage_inputs` fills with the county panel and the monthly county indices, then `duration_robustness_extra.py` with the same folder; both read the results of `further_analyses.py` and `skill_benchmark.py` and repeat 200 permutations of the yield anomaly years for each crop and test. Then `python code/duration_buildup.py` with the same folder, which first reproduces the planted controls of `skill_benchmark.py` and then runs the build-up arms. A cell whose checks against the reference test fail is marked as held, and `python code/duration_values.py keys`, then `keys2` and `keys3`, writes every other cell into the values table. `python code/calendar_maturity_gap.py` writes the calendar maturity gap after step 2. `duration_buildup.py` with `--share 0.10` and `--share 0.20` repeats the build-up arms at larger signal shares, `duration_values.py yearblock` and `buildup_share` write the year-block intervals and the build-up values at those shares, and `state_influence.py paired` with the same folder, then `paired_numbers`, refits the corn-minus-soybean lag contrast on the counties of both samples.
6. **Values behind single figures and the result tables.** The remaining `fig*_*.py` scripts and `august_drought_extent.py`, each after the step whose results it reads; then `python code/figure_derived_values.py`, which reads the results of steps 3 and 4 and those of `figS8_values.py`, and whose option `--selftest` runs its planted controls.
7. **Further tests of the gain and the excess-moisture correspondence.** `gain_strata.py run`, `gain_covariates.py temp` and `spi`, `excess_moisture_aridity.py run` with the table that `excess_moisture.py` writes to `$CH1_WORK/scratch/excess_moisture/rma_col_county_crop_year_1989_2021.csv.gz`, and `best_scale_reference.py run`, each after steps 3 to 5; each first reproduces the published values it builds on and stops if they differ. Their stage `numbers` with `--publish` appends the keys that `data/printed_values.csv` lacks and refuses a key it already holds.
8. **Further tests of the duration test, the temporal center and the insured losses.** After steps 3 to 7, each script of the further tests in the table above, with the stages its first lines list (most take `selftest` and `run` with the data folder `"$CH1_WORK/scratch/inputs"`, then `numbers` or `keys`); `gain_s1b_rows.py build` precedes `gain_few_clusters.py` and `gain_mc_bounds.py`, `duration_buildup_lag.py` precedes `duration_calibration_margin.py`, `duration_dependence_reference.py`, `duration_m3_single_month.py` and `gain_raw_null_strata.py`, and `excess_moisture_causes.py table` precedes its other modes. Their stage `numbers` or `keys` writes the keys into `results/values.json`, comparing each with the published value, and with `--publish` appends the keys that `data/printed_values.csv` lacks.

Stages named `plants`, and runs with `--plant`, feed known errors to a test and confirm that it fails; they guard the code and change no result.

## Checking the values

`python code/check_values.py` rebuilds, for each step it lists, the keys of the values table from the result files that step wrote under `results/`, without recomputing anything from the data, and compares every key with `data/printed_values.csv` (relative difference 1e-9). It prints one line per step and a closing `CHECK` line; it exits 0 when every rebuilt key equals its published value. A step whose result files are not yet written is reported as not built, so a rerun can be checked as its steps finish; `--require-all` fails on such a step. `--plant KEY` moves one published value before the comparison, and the check must then fail on that key.

## Expected outputs and run time

A complete run writes the county panel of 380,867 county-years, the result files of every step under `results/` and the values table with its comparison. The run times below were measured in the published run on a 28-core workstation with 96 GB of memory, and they give the run time that a reader can expect for the steps that read the gridded data:

- computing the ERA5-Land ESMI of every layer and time scale from the monthly soil water, 9 minutes in a rerun on the same workstation, with the soil water and the index files on a network share;
- reading the ESMI files onto the study box, 35 minutes, with the files read over a network share;
- the county indices, 2 minutes, and the panel, under 1 minute;
- the duration test, 61 s, its further tests, 43 s, and the build-up controls, 34 s;
- the NASS step, which read the 1.1 GB bulk file and built the panel of two states in 63 s in a test run.

## Methods detail

This section gives the settings that the code applies, in the order of the Methods of the article, so that a run of the code can be checked against the paper; the estimators, tests and definitions are those of the article and Text S1 of its supporting information, and the values below are settings of the code, not results.

### Soil moisture index

- **Source.** ERA5-Land monthly means (Copernicus Climate Data Store, `reanalysis-era5-land-monthly-means`), volumetric soil water layers 1 to 3 (0–7, 7–28 and 28–100 cm) on the regular 0.1° grid; the analysis reads the ESMI over the box 23.9–49.9° N, 125.3–66.4° W for January 1950 to December 2024.
- **0–28 cm layer.** (7 × layer 1 + 21 × layer 2) / 28, formed from water content before any averaging or standardization.
- **Missing values.** A negative monthly water content is treated as missing, and water content is bounded to [10⁻⁶, 1 − 10⁻⁶] before the logit; a k-month mean requires every one of its k months, and the 0–28 cm water content requires both the 0–7 and the 7–28 cm values of that month.
- **Fits.** One fit for every time scale (1, 3, 6, 9 and 12 months), grid cell and calendar month, on the 30 values of 1991–2020; a fit requires at least 8 of them and two distinct values, and a baseline for which the bandwidth equation has no solution leaves that cell and calendar month without an index.
- **Kernel.** Gaussian kernel on y = ln[x / (1 − x)]; probability p = mean over i of Φ((logit x − yᵢ) / h); bandwidth by the solve-the-equation selector of Sheather and Jones (1991). In the 0–7 and 0–28 cm files every fit carries this bandwidth, with no fallback to another estimator.
- **Bounds.** p is bounded to [10⁻⁶, 1 − 10⁻⁶], which limits the index to ±4.75.
- **Domain.** Cells of the study box with a finite 1-month 0–7 cm ESMI in 1950–2024 whose centre lies in the 2022 Census county polygons of the contiguous United States.

### County index, evaluation month and irrigation

- **County weights.** Area of each 0.1° cell inside each county polygon of the 2022 Census cartographic boundary file (1:500,000), computed on cells densified to 11 points per edge in an Albers equal-area projection; times the CropAT-US fraction of the crop in the cell for each year, averaged by area from the 1 km product to the 0.1° grid. The county value is the weighted mean over cells with a defined index.
- **Evaluation month.** GGCMI Phase 3 crop calendar (2015 socioeconomic conditions), rainfed maturity day. The date 30 days before maturity is taken per calendar cell; the county value is the median over the parts of the 0.5° calendar cells within the county, each part weighted by its area times the mean CropAT-US fraction of the crop over 1950–2021. A county with no calendar cell takes the nearest valid calendar cell within 1° of its centroid.
- **Irrigated fraction.** MIRCA-OS v0.1 annual harvested-area grids for 2000, 2005, 2010 and 2015 at 5 arc minutes, regridded conservatively onto the 0.1° cells (overlaps weighted by area on the sphere; masked cells counted as zero area) and summed into each county by the share of each cell's area lying in the county. Irrigated class at a fraction of 0.25 or more; gradient classes at 0.10, 0.25 and 0.50.

### Yields and the sample

- **Yields.** NASS county estimates per harvested acre: corn grain, soybean, winter wheat and grain sorghum in bushels per acre; upland cotton in pounds of lint per acre. A reported yield of zero is excluded.
- **Detrending.** Ordinary least squares linear trend per county over 1950–2021, requiring at least 10 yields.
- **Sample.** Counties with 40 or more yield years in 1950–2021, a county polygon, crop weight above zero and an evaluation month.

### Correlation, cross-validation and resampling

- **Correlation.** A county correlation needs at least 20 years in which the index and the yield anomaly both exist.
- **Cross-validation.** Blocks of five years from 1950 (15 blocks; the last is 2020–2021). A training fold enters a county's cross-validation only with at least 10 years in which both a yield and an index value exist. Each time scale is cross-validated on its own available years.
- **State bootstrap.** 2,000 replicates of the states with sample counties, drawn once with replacement from the union of the five crops' states (random seed 20261116), so that one set of draws serves every crop and statistic.
- **Time-scale curve.** A tie in the highest mean within 10⁻¹² goes to the shorter time scale. The Bonferroni-adjusted intervals of the paired differences with the adjacent time scales are the 1.25th and 98.75th percentiles when there are two adjacent time scales and the 2.5th and 97.5th when there is one. A curve meeting the peak conditions at 1 or 12 months is labelled highest at the shortest or the longest time scale tested.

### Accumulation and timing

- **Permutations.** 200 per crop, each on an independent random stream; within each county the yield anomaly about the all-year trend is permuted over the county's finite yield years and the trend is restored, then the 6-month ESMI and its single-month benchmark are cross-validated again over the same blocks, on the county-years where the 6-month ESMI and all six 1-month values exist.
- **Ridge penalty.** Chosen from 13 values between 10⁻³ and 10³, evenly spaced in logarithm, by the smallest squared prediction error when each training block is left out in turn within the training fold; the coefficients are the mean over the 15 outer training folds.
- **Participation ratio.** Computed per county over the years in which the yield anomaly and every series exist, at least 20; summarized by the median and interquartile range by crop.
- **Jaccard reference.** The 6-month trailing average of the 1-month ESMI, z-scored per calendar month on 1991–2020 (population standard deviation); the Jaccard index is computed per cell over 1950-01 to 2021-12 on months where both series exist and averaged over cells weighted by the 1950–2021 mean of the summed CropAT-US fraction of the five crops.

### Groupings of counties and years

- **Crop-area terciles.** Within each crop, by the percentile rank of the mean CropAT-US crop area of the county over 1950–2021.
- **Hexagonal bins.** County R²cv against county r at 3 months, five crops pooled, a grid 26 hexagons wide over r from −0.6 to 0.9 and R²cv from −0.25 to 0.6; each hexagon is shaded by the modal best time scale of its counties.
- **Latitude bands.** The latitude of a representative point inside each county; 2° bands from 26° to 50° N for the timing plate and 1° bands for winter wheat; unweighted means over the counties not evaluated in August; bands of fewer than 10 counties are left out.
- **Epoch.** Years 1950–1978 are drawn without an outline and 1979–2021 with one.
- **ENSO phase.** The ENSO_Phase field of the August row of the monthly climate-index table: El Niño at an ONI of 0.5 or above, La Niña at −0.5 or below, neutral between.
- **Regional reporting.** A regional or stratified mean is resolved at 30 or more counties in 5 or more states; groups of 2 to 29 counties are computed and marked unresolved, and groups under 2 counties are not drawn.

### Comparison products and insurance records

- **ESA CCI Combined v09.2 and GLEAM v4.3a.** ESMI files fitted per calendar month on 1991–2020 on each product's native grid; county values are crop-area-weighted means on that grid, kept for a county-month only where cells with values cover at least half of the county's crop-weighted area. Series are compared on county-years of 1980–2014 at which every series has a value, in counties with at least 20 such years.
- **RMA cause-of-loss records.** Commodity codes 0041 (corn, grain and silage combined), 0081 (soybean), 0011 (wheat, all classes), 0021 (upland cotton; 0022, extra-long staple, excluded) and 0051 (sorghum); cause code 31 (excess moisture, precipitation or rain); indemnities in nominal dollars, not deflated; a county enters with at least five years of positive all-cause indemnity and a positive total. The interval of the rank correlation uses the state bootstrap with ranks weighted by state multiplicity.

## Limits of reproduction

- NASS replaces its bulk crops file with each release and may revise past county estimates, so the file that `acquire.py nass` downloads can differ from the file of 30 July 2026 that the published run read; the result tables in `data/` let a reader compare the yields and results of a rerun with those of the published run.
- The ERA5-Land soil water, which carries every result of the article except the comparison of products, is downloaded and standardized by the code. The GLEAM and ESA CCI soil moisture are obtained by hand, GLEAM after registration and ESA CCI as daily files that the reader averages to months, so the comparison of products rests on those downloads.
- No series of index values is redistributed: neither the clipped index files and the county series nor the national crop-area-weighted ESMI series by crop and year, nor the gridded fields drawn on the maps and the county panel files that some figures read. In the published run the clipped files took 35 minutes to write and the county indices and panel 3 minutes, after which the stage `refyears` of `drought_diagnostics.py` and the script `figS3_series.py` write the national series. In their place, `data/` holds the values those figures print and the county tables behind them, and the last two columns of `RESULT_MAP.csv` name the computed files each figure reads.
- The AMO column of `data/inputs/merged_climate_indices_ONI_PDO_AMO.csv` is the unsmoothed, detrended Atlantic Multidecadal Oscillation index of the NOAA Physical Sciences Laboratory, joined to each row by calendar month by `code/climate_index_table.py`. That series ends in January 2023, so later months carry no AMO value. The PDO column matches the NOAA file that `acquire.py climate_indices` downloads.

## Licences

The MIT License covers the code, and the Creative Commons Attribution 4.0 International licence covers the tables in `data/` (`LICENSE`); the source datasets remain under the terms of their providers.

## References

Abatzoglou, J. (2013). GridMET: Daily meteorological data for continental US [Dataset]. Climate Adaptation Science Centers. https://doi.org/10.21429/qynh-qy46

Carrão, H., Russo, S., Sepulcre-Canto, G., & Barbosa, P. (2016). An empirical standardized soil moisture index for agricultural drought assessment from remotely sensed data. *International Journal of Applied Earth Observation and Geoinformation*, 48, 74–84. https://doi.org/10.1016/j.jag.2015.06.011

Dorigo, W., Preimesberger, W., Hahn, S., Van der Schalie, R., De Jeu, R., Kidd, R., et al. (2025). ESA Soil Moisture Climate Change Initiative (Soil_Moisture_cci): COMBINED product, Version 09.2 [Dataset]. NERC EDS Centre for Environmental Data Analysis. https://doi.org/10.5285/d4e66299f5054129b8076fb7502949e1

Gruber, A., Scanlon, T., van der Schalie, R., Wagner, W., & Dorigo, W. (2019). Evolution of the ESA CCI Soil Moisture climate data records and their underlying merging methodology. *Earth System Science Data*, 11(2), 717–739. https://doi.org/10.5194/essd-11-717-2019

Miralles, D. G., Bonte, O., Koppa, A., Baez-Villanueva, O. M., Tronquo, E., Zhong, F., et al. (2025). GLEAM4: global land evaporation and soil moisture dataset at 0.1° resolution from 1980 to near present. *Scientific Data*, 12, 416. https://doi.org/10.1038/s41597-025-04610-y

Sheather, S. J., & Jones, M. C. (1991). A reliable data-based bandwidth selection method for kernel density estimation. *Journal of the Royal Statistical Society: Series B (Methodological)*, 53(3), 683–690. https://doi.org/10.1111/j.2517-6161.1991.tb01857.x
