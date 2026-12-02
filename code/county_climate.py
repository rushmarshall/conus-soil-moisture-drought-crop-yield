
"""County-month ERA5-Land precipitation and 2 m air temperature, 1950 to 2024, as county area means.
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from rasterio.features import rasterize
from rasterio.transform import from_origin

ROOT = Path(ROOT)
PRECIP_NC = Path(SOURCE + "/era5_land_daily_statistics/"
                 "ERA5L_monthly_ALL_AGGREGATIONS_1950_2024_complete.nc4")
T2M_NC = Path(SOURCE + "/era5_land_daily_statistics/"
              "ERA5L_T2M_monthly_ALL_AGGREGATIONS_1950_2024_complete.nc4")
SHP = Path(SOURCE) / "census_counties/cb_2022_us_county_500k.shp"
OUT = Path(WORK) / "county_climate/era5l_county_month_climate_1950_2024.parquet"
PROV = Path(WORK) / "county_climate/era5l_county_month_climate_provenance.json"

CONUS_LAT = (24.0, 50.0)
CONUS_LON = (-125.0, -66.0)
DROP_STATE = ["02", "15", "60", "66", "69", "72", "78"]
TEST = "--test" in sys.argv

def log(msg):
    os.write(2, ("[county-month-climate] %s\n" % msg).encode())

def conus_counties():
    cty = gpd.read_file(SHP).to_crs(4326)
    cty = cty[~cty["STATEFP"].isin(DROP_STATE)].reset_index(drop=True)
    cty["FIPS"] = (cty["STATEFP"] + cty["COUNTYFP"]).astype(int)
    return cty

def conus_subset(da):
    lon = da["lon"].values
    if lon.max() > 180.0:
        da = da.assign_coords(lon=(((da["lon"] + 180.0) % 360.0) - 180.0))
    da = da.sortby("lon").sortby("lat")
    return da.sel(lat=slice(*CONUS_LAT), lon=slice(*CONUS_LON))

def build_mask(lats, lons, cty):
    res_lat = float(np.abs(np.diff(lats)).mean())
    res_lon = float(np.abs(np.diff(lons)).mean())
    transform = from_origin(lons.min() - res_lon / 2.0, lats.max() + res_lat / 2.0,
                            res_lon, res_lat)
    shapes = [(geom, i) for i, geom in enumerate(cty.geometry)]
    idx = rasterize(shapes, out_shape=(len(lats), len(lons)), transform=transform,
                    fill=-1, dtype="int32", all_touched=False)
    idx = idx[::-1, :]
    present = set(np.unique(idx)) - {-1}
    missing = [i for i in range(len(cty)) if i not in present]

    fallback = {}
    for i in missing:
        c = cty.geometry.iloc[i].centroid
        yi = int(np.argmin(np.abs(lats - c.y)))
        xi = int(np.argmin(np.abs(lons - c.x)))
        fallback[i] = (yi, xi)
    shared = len([1 for (yi, xi) in fallback.values() if idx[yi, xi] != -1])
    return idx, fallback, shared, res_lat, res_lon

def county_means(vals2d, idx, ncty, fallback):
    flat_i = idx.ravel()
    flat_v = vals2d.ravel()
    good = (flat_i >= 0) & np.isfinite(flat_v)
    s = np.bincount(flat_i[good], weights=flat_v[good], minlength=ncty)
    n = np.bincount(flat_i[good], minlength=ncty)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 0, s / n, np.nan)
    for i, (yi, xi) in fallback.items():
        m[i] = vals2d[yi, xi]
    return m

def aggregate(nc_path, varnames, cty, cache):
    ds = xr.open_dataset(nc_path, decode_times=True)
    out = {}
    for v in varnames:
        da = conus_subset(ds[v]).transpose("time", "lat", "lon")
        lats = da["lat"].values
        lons = da["lon"].values
        key = (len(lats), len(lons), round(float(lats[0]), 4), round(float(lons[0]), 4))
        if key not in cache:
            cache[key] = build_mask(lats, lons, cty)
            idx, fb, shared, rlat, rlon = cache[key]
            covered = len(set(np.unique(idx)) - {-1})
            log("mask %dx%d res %.4f/%.4f: %d of %d counties rasterized, %d by fallback, "
                "%d fallback cells already owned"
                % (len(lats), len(lons), rlat, rlon, covered, len(cty), len(fb), shared))
        idx, fb, shared, rlat, rlon = cache[key]
        times = pd.to_datetime(da["time"].values)
        if TEST:
            da = da.isel(time=slice(0, 24))
            times = times[:24]
        arr = da.values
        ncty = len(cty)
        vals = np.vstack([county_means(arr[t], idx, ncty, fb) for t in range(arr.shape[0])])
        log("%s: %d months x %d counties" % (v, vals.shape[0], vals.shape[1]))
        out[v] = (times, vals)
    ds.close()
    return out

def to_long(times, vals, fips, name):
    df = pd.DataFrame(vals, columns=fips)
    df.insert(0, "Year", times.year)
    df.insert(1, "Month", times.month)
    return df.melt(id_vars=["Year", "Month"], var_name="FIPS", value_name=name)

def main():
    for p in (PRECIP_NC, T2M_NC):
        if not p.exists():
            raise SystemExit("missing input (is the source data folder mounted?): %s" % p)
    cty = conus_counties()
    log("CONUS counties in the shapefile: %d" % len(cty))
    fips = cty["FIPS"].values
    cache = {}

    pr = aggregate(PRECIP_NC, ["precip_sum"], cty, cache)
    tm = aggregate(T2M_NC, ["temp_mean", "temp_max"], cty, cache)

    dfp = to_long(*pr["precip_sum"], fips, "precip_mm")
    dfm = to_long(*tm["temp_mean"], fips, "t2m_mean_C")
    dfx = to_long(*tm["temp_max"], fips, "t2m_max_C")
    panel = (dfp.merge(dfm, on=["Year", "Month", "FIPS"], how="outer")
                .merge(dfx, on=["Year", "Month", "FIPS"], how="outer"))
    panel = panel.dropna(subset=["precip_mm", "t2m_mean_C"], how="all")
    panel["FIPS"] = panel["FIPS"].astype(np.int64)
    panel = panel.sort_values(["FIPS", "Year", "Month"]).reset_index(drop=True)

    n_pr_months = len(pr["precip_sum"][0])
    n_t2_months = len(tm["temp_mean"][0])
    log("precipitation months %d, temperature months %d" % (n_pr_months, n_t2_months))

    if not TEST:
        panel.to_parquet(OUT, index=False)
        log("wrote %s (%s rows)" % (OUT, f"{len(panel):,}"))

    key = list(cache.keys())[0]
    idx, fb, shared, rlat, rlon = cache[key]
    prov = {
        "product": "ERA5-Land county-month precipitation and 2 m temperature, CONUS",
        "output": str(OUT),
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            "precipitation": str(PRECIP_NC),
            "temperature": str(T2M_NC),
            "county_polygons": str(SHP),
        },
        "definitions": {
            "precip_mm": "ERA5-Land precip_sum, monthly total precipitation, mm per month",
            "t2m_mean_C": "ERA5-Land temp_mean, monthly mean of daily mean 2 m air "
                          "temperature, degrees C",
            "t2m_max_C": "ERA5-Land temp_max, monthly maximum of daily-mean 2 m temperature, "
                         "degrees C (each month's hottest daily-mean temperature, not a mean "
                         "daily maximum); the field the chapter's growing-season heat "
                         "co-stressor GS_Tmax_C is built from",
        },
        "aggregation": "unweighted mean over grid-cell centres inside the county polygon, "
                       "with a nearest-centroid-cell fallback for counties the rasterizer "
                       "missed; not cropland or population weighted",
        "grid_resolution_deg": {"lat": rlat, "lon": rlon},
        "conus_window": {"lat": list(CONUS_LAT), "lon": list(CONUS_LON)},
        "date_range": {"first_year": int(panel.Year.min()), "last_year": int(panel.Year.max())},
        "n_counties": int(panel.FIPS.nunique()),
        "n_counties_rasterized": int(len(set(np.unique(idx)) - {-1})),
        "n_counties_by_centroid_fallback": int(len(fb)),
        "n_fallback_cells_already_owned": int(shared),
        "n_rows": int(len(panel)),
        "months_precipitation": int(n_pr_months),
        "months_temperature": int(n_t2_months),
        "known_limits": [
            "unweighted area mean, so a county's value is not its cropland's value",
            "ERA5-Land is a reanalysis, not a gauge analysis; used because the soil "
            "moisture it will be compared against is the same reanalysis",
            "the precipitation file carries one month fewer than the temperature file",
        ],
    }
    if not TEST:
        with open(PROV, "w", encoding="utf-8") as fh:
            json.dump(prov, fh, indent=2)
        log("wrote %s" % PROV)

    print("\nCounty-month ERA5-Land climate panel")
    print(" rows %s" % f"{len(panel):,}")
    print(" counties %d (%d rasterized, %d by centroid fallback)"
          % (panel.FIPS.nunique(), prov["n_counties_rasterized"], len(fb)))
    print(" years %d to %d" % (panel.Year.min(), panel.Year.max()))
    print(" precip_mm mean %.1f median %.1f max %.1f"
          % (panel.precip_mm.mean(), panel.precip_mm.median(), panel.precip_mm.max()))
    print(" t2m_mean_C mean %.2f min %.2f max %.2f"
          % (panel.t2m_mean_C.mean(), panel.t2m_mean_C.min(), panel.t2m_mean_C.max()))
    print(" t2m_max_C mean %.2f min %.2f max %.2f"
          % (panel.t2m_max_C.mean(), panel.t2m_max_C.min(), panel.t2m_max_C.max()))

if __name__ == "__main__":
    main()
