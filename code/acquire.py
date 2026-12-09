"""Download the source datasets into source_data/ and build the county yield panel and the staged inputs.

Usage: python code/acquire.py <step> [options]
  era5_land         ERA5-Land monthly soil water, layers 1 to 3, over the study box, 1950-2025 (Copernicus Climate
                    Data Store; needs a CDS account and ~/.cdsapirc); esmi_index.py era5 computes the ESMI from it
  gleam_cci         prints the steps for the GLEAM v4.3a and ESA CCI soil moisture from which esmi_index.py computes
                    the ESMI of the two products
  esmi              lists the ESMI files the analysis reads and whether each is present
  nass [--bulk F]   USDA NASS Quick Stats bulk crops file, then the county yield panel of the five crops;
                    --bulk reads a bulk file already on disk instead of downloading it
  stage_nass_release  stages the study inputs derived from the archived 30 July 2026 NASS release
  cropat_us         CropAT-US annual 1 km crop area and type maps (figshare)
  ggcmi             GGCMI Phase 3 crop calendars, rainfed and irrigated (ISIMIP repository)
  census            2022 county cartographic boundaries, 1:500,000 (US Census Bureau)
  mirca_os          prints the steps for the MIRCA-OS harvested-area grids (HydroShare)
  rma               prints the steps for the RMA cause-of-loss and Summary of Business files
  climate_indices   NOAA ONI and PDO files (the merged monthly table the analysis reads is in data/inputs)
  stage_inputs      links the inputs of the statistics steps into work/scratch/inputs
Each step writes under CH1_SOURCE (or CH1_WORK for the yield panel and the staged inputs); see paths.py.
"""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import re
from tempfile import TemporaryDirectory
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS  # noqa: E402


def fetch(url, dest):
    """Download url to dest unless it is already there."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        print("present", dest)
        return dest
    print("download", url)
    with urllib.request.urlopen(url) as r, open(dest + ".part", "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(dest + ".part", dest)
    return dest


# ---------------------------------------------------------------- soil moisture and the ESMI files
ERA5_YEARS = range(1950, 2026)
ERA5_AREA = [49.9, -125.3, 23.9, -66.4]            # north, west, south, east: the study box


def era5_request(year, area=ERA5_AREA):
    return {"product_type": ["monthly_averaged_reanalysis"],
            "variable": ["volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2", "volumetric_soil_water_layer_3"],
            "year": [str(year)], "month": [f"{m:02d}" for m in range(1, 13)], "time": ["00:00"],
            "data_format": "netcdf", "download_format": "unarchived", "area": area}


def era5_land(years=ERA5_YEARS):
    """ERA5-Land monthly averaged reanalysis (https://doi.org/10.24381/cds.68d2bb30), one file per year."""
    import cdsapi
    d = os.path.join(SOURCE, "era5_land_soil_water")
    os.makedirs(d, exist_ok=True)
    c = cdsapi.Client()
    for y in years:
        dest = os.path.join(d, f"era5_land_soil_water_{y}.nc")
        if os.path.exists(dest):
            print("present", dest); continue
        c.retrieve("reanalysis-era5-land-monthly-means", era5_request(y), dest + ".part")
        os.replace(dest + ".part", dest)
        print("download", dest)


def gleam_cci():
    print("GLEAM v4.3a (https://www.gleam.eu; Miralles et al., 2025, https://doi.org/10.1038/s41597-025-04610-y):",
          "download the monthly surface (SMs) and root-zone (SMrz) soil moisture files of 1980-2025 from the GLEAM",
          "server after registering, then: python code/esmi_index.py gleam <files>.")
    print("ESA CCI soil moisture COMBINED v09.2 (https://doi.org/10.5285/d4e66299f5054129b8076fb7502949e1): download",
          "the daily files of November 1978 to December 2024, form the plain monthly mean of the daily soil moisture of",
          "each cell into one monthly file (variable sm), then: python code/esmi_index.py cci <file>.")


ESMI_FILES = [f"ERA5-Land/ESMI/ESSMI_swvl1_m{w:02d}_1950_2025_SJ.nc" for w in (1, 3, 6, 9, 12)] + \
    [f"ERA5-Land/ESMI/ESSMI_swvl{L}_m{w:02d}_1950_2025_SJ.nc" for L in (2, 3) for w in (1, 3, 6)] + \
    [f"ERA5-Land_0to28cm_CONUS/ESMI/ESSMI_sm0to28cm_m{w:02d}_1950_2025_SJ.nc" for w in (1, 3, 6)] + \
    [f"GLEAM_v43a/ESMI/ESSMI_SMs_m{w:02d}_1980_2025_SJ.nc" for w in (1, 3, 6, 9, 12)] + \
    [f"GLEAM_v43a/ESMI/ESSMI_SMrz_m{w:02d}_1980_2025_SJ.nc" for w in (1, 3, 6)] + \
    [f"ESA-CCI_Combined_v092/ESMI/ESSMI_sm_m{w:02d}_1978_2024_SJ.nc" for w in (1, 3, 6, 9, 12)]


def esmi():
    """The ESMI files written by esmi_index.py that the analysis reads, and whether each is present."""
    d = os.path.join(SOURCE, "esmi")
    for f in ESMI_FILES:
        print("present" if os.path.exists(os.path.join(d, f)) else "missing", os.path.join(d, f))


# ---------------------------------------------------------------- NASS yields
NASS_PAGE = "https://www.nass.usda.gov/datasets"                        # lists the current bulk files
NASS_URL = "https://www.nass.usda.gov/sites/default/files/datasets/"   # where the listed files are served
NON_CONUS = {"02", "15", "60", "66", "69", "72", "78"}
SELECT = {  # crop -> (commodity, class, NASS UTIL_PRACTICE_DESC, unit)
    "corn": ("CORN", "ALL CLASSES", "GRAIN", "BU / ACRE"),
    "soybean": ("SOYBEANS", "ALL CLASSES", "ALL UTILIZATION PRACTICES", "BU / ACRE"),
    "winter_wheat": ("WHEAT", "WINTER", "ALL UTILIZATION PRACTICES", "BU / ACRE"),
    "cotton": ("COTTON", "UPLAND", "ALL UTILIZATION PRACTICES", "LB / ACRE"),
    "sorghum": ("SORGHUM", "ALL CLASSES", "GRAIN", "BU / ACRE"),
}
STE_GENEVIEVE = {"29193": "29186"}      # Ste. Genevieve County, Missouri, filed under two codes
DEFUNCT = {"46131", "51123"}            # abolished counties with no 2022 boundary
CT_OLD = {f"09{c:03d}" for c in range(1, 16, 2)}   # former Connecticut counties
Y0, YFIT, Y1, MIN_TREND = 1950, 2021, 2025, 10
COLS = {"COMMODITY_DESC": "commodity", "CLASS_DESC": "class", "PRODN_PRACTICE_DESC": "prodn",
        "UTIL_PRACTICE_DESC": "util", "UNIT_DESC": "unit", "STATE_FIPS_CODE": "state_fips",
        "COUNTY_ANSI": "county_ansi", "YEAR": "year", "FREQ_DESC": "freq", "REFERENCE_PERIOD_DESC": "refperiod",
        "VALUE": "value"}


def nass_extract(bulk, states=None):
    """County-level YIELD rows of the bulk crops file (all commodities), read in chunks."""
    keep = []
    for ch in pd.read_csv(bulk, sep="\t", dtype=str, usecols=list(COLS) + ["AGG_LEVEL_DESC", "STATISTICCAT_DESC"],
                          chunksize=500_000, low_memory=False, na_filter=False):
        m = ch[(ch.AGG_LEVEL_DESC.str.strip() == "COUNTY") & (ch.STATISTICCAT_DESC.str.strip() == "YIELD")]
        if states is not None:
            m = m[m.STATE_FIPS_CODE.str.strip().str.zfill(2).isin(states)]
        if len(m):
            keep.append(m[list(COLS)].rename(columns=COLS))
    return pd.concat(keep, ignore_index=True)


def nass_select(raw, conus):
    """Grain (lint for cotton) per harvested acre, annual, all production practices, one series per crop; withheld
    values missing; zeros, abolished counties and former Connecticut counties dropped; Ste. Genevieve merged."""
    frames = []
    for crop, (com, cls, util, unit) in SELECT.items():
        g = raw[(raw.commodity == com) & (raw["class"] == cls) & (raw.util == util) & (raw.freq == "ANNUAL")
                & (raw.refperiod == "YEAR") & (raw.prodn == "ALL PRODUCTION PRACTICES")]
        g = g[g.unit.str.contains("/ ACRE", na=False) & ~g.unit.str.contains("PLANTED", na=False) & (g.unit == unit)]
        blank = g.county_ansi.str.strip() == ""
        g = g[~blank & ~g.state_fips.str.strip().str.zfill(2).isin(NON_CONUS)]
        k = pd.DataFrame({"FIPS_NASS": (g.state_fips.str.strip().str.zfill(2) + g.county_ansi.str.strip().str.zfill(3)).to_numpy(),
                          "Year": pd.to_numeric(g.year, errors="coerce").to_numpy(),
                          "Yield": pd.to_numeric(g.value.str.strip().str.replace(",", "", regex=False),
                                                 errors="coerce").to_numpy()}).dropna()
        k["Year"] = k.Year.astype(int)
        k = k[k.Year.between(Y0, Y1)].assign(Crop=crop, Unit=unit)
        assert not k.duplicated(["FIPS_NASS", "Year"]).any(), f"{crop}: duplicate county-year rows"
        frames.append(k)
    t = pd.concat(frames, ignore_index=True)
    unknown = sorted(set(t.FIPS_NASS) - conus - DEFUNCT - set(STE_GENEVIEVE) - CT_OLD)
    assert not unknown, f"county codes with no 2022 boundary: {unknown}"
    t = t[~((t.Yield == 0) | t.FIPS_NASS.isin(DEFUNCT) | t.FIPS_NASS.isin(CT_OLD))].copy()
    t["FIPS"] = t.FIPS_NASS.replace(STE_GENEVIEVE)
    assert not t.duplicated(["FIPS", "Crop", "Year"]).any(), "duplicate county-crop-year rows"
    t["State_FIPS"] = t.FIPS.str[:2]
    return t


def ols_anomaly(df, lo, hi):
    """Residual of yield from a least-squares line on year fitted per county and crop over [lo, hi]; missing outside
    the window and for a series with fewer than 10 values in it."""
    d = df.loc[df.Year.between(lo, hi) & df.Yield.notna(), ["FIPS", "Crop", "Year", "Yield"]].copy()
    g = d.groupby(["FIPS", "Crop"])
    gx = d.Year.astype(float) - g.Year.transform("mean")
    gy = d.Yield - g.Yield.transform("mean")
    sxy = (gx * gy).groupby([d.FIPS, d.Crop]).transform("sum")
    sxx = (gx ** 2).groupby([d.FIPS, d.Crop]).transform("sum")
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(sxx > 0, sxy / sxx, 0.0)
    return (gy - b * gx).where(g.Yield.transform("count") >= MIN_TREND).reindex(df.index)


def nass_current():
    """The name of the bulk crops file NASS serves now. NASS replaces the file with each release, so the published run's
    file of 30 July 2026 (qs.crops_20260730.txt.gz) is no longer served; the rows are selected from the current one."""
    req = urllib.request.Request(NASS_PAGE, headers={"User-Agent": "Mozilla/5.0 (compatible; ch1-acquire/1.0)"})
    names = sorted(set(re.findall(r"qs\.crops_\d{8}\.txt\.gz", urllib.request.urlopen(req, timeout=60).read().decode())))
    if not names:
        sys.exit(f"no qs.crops_YYYYMMDD.txt.gz listed at {NASS_PAGE}; download the bulk crops file there and pass --bulk")
    return names[-1]


def nass(bulk=None, states=None, out=None):
    if bulk is None:
        name = os.environ.get("CH1_NASS_FILE") or nass_current()
        print("NASS bulk crops file:", name, "(the published run read qs.crops_20260730.txt.gz; NASS revises past values)")
        bulk = fetch(NASS_URL + name, os.path.join(SOURCE, "nass", name))
        shutil.copyfile(bulk, os.path.join(SOURCE, "nass", "qs.crops.txt.gz"))
    import geopandas as gpd
    shp = os.path.join(SOURCE, "census_counties", "cb_2022_us_county_500k.shp")
    g = gpd.read_file(shp, ignore_geometry=True)
    conus = set(g.GEOID[~g.STATEFP.isin(NON_CONUS)])
    p = nass_select(nass_extract(bulk, states), conus)
    p = p.sort_values(["Crop", "FIPS", "Year"]).reset_index(drop=True)
    p["Yield_Anomaly"] = ols_anomaly(p, Y0, YFIT)
    p["n_years"] = p.Yield.where(p.Year <= YFIT).groupby([p.FIPS, p.Crop]).transform("count").astype(int)
    cols = ["FIPS", "FIPS_NASS", "State_FIPS", "Year", "Crop", "Yield", "Unit", "Yield_Anomaly", "n_years"]
    out = out or os.path.join(WORK, "yields", "yield_panel_clean.csv.gz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    p[cols].to_csv(out, index=False, compression="gzip")
    print(json.dumps({"rows": len(p), "by_crop": p.Crop.value_counts().to_dict(), "out": out}))
    return out


def stage_nass_release():
    """Use the frozen USDA inputs when the provider's historical bulk file is unavailable."""
    source_dir = Path(ROOT) / "data/inputs/nass_20260730"
    provenance = json.loads((source_dir / "PROVENANCE.json").read_text())
    targets = {
        source_dir / "yield_panel_clean.csv.gz": Path(WORK) / "yields/yield_panel_clean.csv.gz",
        source_dir / "state_year_dates.csv": Path(RESULTS) / "evidence_phenology/state_year_dates.csv",
        source_dir / "census_share_county_year.csv.gz": Path(RESULTS) / "evidence_irrigation/census_share_county_year.csv.gz",
    }
    hashes = {name: entry["sha256"] for name, entry in provenance["files"].items()}
    for name in ("evidence_phenology/calendar_summary.json", "evidence_irrigation/census_share_summary.json"):
        source = Path(ROOT) / "data/check_inputs" / name
        targets[source] = Path(RESULTS) / name
        hashes[source.name] = provenance["verification_summaries"][name]
    payloads = {}
    for source, destination in targets.items():
        payload = source.read_bytes()
        if sha256(payload).hexdigest() != hashes[source.name]:
            raise ValueError(f"Archived NASS input differs from its recorded SHA-256: {source.name}")
        if destination.exists():
            if destination.read_bytes() != payload:
                raise FileExistsError(f"The working file differs from the archived input: {destination}")
        else:
            payloads[destination] = payload
    for destination, payload in payloads.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temporary:
            staged = Path(temporary) / destination.name
            staged.write_bytes(payload)
            os.link(staged, destination)
    print(f"Verified {len(targets)} archived NASS files. Staged {len(payloads)}.")


# ---------------------------------------------------------------- crop area, calendars, boundaries
def cropat_us():
    """All files of figshare article 22822838, version 2 (DOI 10.6084/m9.figshare.22822838.v2)."""
    meta = json.load(urllib.request.urlopen("https://api.figshare.com/v2/articles/22822838/versions/2"))
    for f in meta["files"]:
        fetch(f["download_url"], os.path.join(SOURCE, "cropat_us", f["name"]))
    print("Unpack the archives in", os.path.join(SOURCE, "cropat_us"), "so that the yearly crop_density and",
          "crop_type rasters sit there, as the cropland steps read them.")


def ggcmi():
    """The GGCMI Phase 3 crop calendar, version 1.01 (Zenodo DOI 10.5281/zenodo.5062513), as repackaged by ISIMIP;
    noirr is rainfed and firr is irrigated."""
    base = "https://files.isimip.org/ISIMIP3a/InputData/socioeconomic/crop_calendar/2015soc/"
    for c in ("mai", "soy", "wwh", "swh", "cot", "sor"):
        for irr in ("noirr", "firr"):
            n = f"ggcmi-crop-calendar-phase3_2015soc_{c}_{irr}.nc"
            fetch(base + n, os.path.join(SOURCE, "ggcmi_calendar", n))


def census():
    """The 2022 cartographic boundary file of US counties, 1:500,000."""
    z = fetch("https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_county_500k.zip",
              os.path.join(SOURCE, "census_counties", "cb_2022_us_county_500k.zip"))
    shutil.unpack_archive(z, os.path.dirname(z))


def mirca_os():
    print("MIRCA-OS version 0.1, HydroShare resource 60a890eb841c460192c03bb590687145",
          "(https://doi.org/10.4211/hs.60a890eb841c460192c03bb590687145): download",
          "Annual_Harvested_Area_Grids.rar and unpack it into", os.path.join(SOURCE, "mirca_os"),
          "so that 'Annual Harvested Area Grids/<year>/5-arcminute/MIRCA-OS_<crop>_<year>_<ir|rf>.tif' exists",
          "for 2000, 2005, 2010 and 2015.")


def rma():
    print("USDA Risk Management Agency, cause of loss historical data files",
          "(https://pubfs-rma.fpac.usda.gov/pub/Web_Data_Files/Summary_of_Business/cause_of_loss/): download",
          "colsom_1989.zip to colsom_2021.zip into", os.path.join(SOURCE, "rma_cause_of_loss"), "without unpacking them,",
          "and the state, county, crop and coverage files of the Summary of Business, sobcov_1989.zip to sobcov_2021.zip",
          "(https://pubfs-rma.fpac.usda.gov/pub/Web_Data_Files/Summary_of_Business/), into",
          os.path.join(SOURCE, "rma_summary_of_business"), "likewise.")


def climate_indices():
    d = os.path.join(SOURCE, "climate_indices")
    fetch("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt", os.path.join(d, "oni.ascii.txt"))
    fetch("https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat", os.path.join(d, "ersst.v5.pdo.dat"))
    print("The monthly ONI, PDO and AMO table that the analysis reads is data/inputs/merged_climate_indices_ONI_PDO_AMO.csv.")


# ---------------------------------------------------------------- staged inputs of the statistics steps
def stage_inputs():
    """Link into work/scratch/inputs the county files of the index (work/county/<version>), the clipped ESMI files and
    the domain mask (work/index/<version>), the county weights and crop fractions (work/panel), the derived inputs of
    data/inputs and the GGCMI calendars, which the statistics steps read. A file found in two places is taken from the
    first."""
    dst = os.path.join(WORK, "scratch", "inputs")
    os.makedirs(dst, exist_ok=True)
    ver = os.environ.get("CH1_INDEX_VERSION", "esmi")
    srcs = [os.path.join(WORK, "county", ver), os.path.join(WORK, "index", ver), os.path.join(WORK, "panel"),
            os.path.join(ROOT, "data", "inputs"), os.path.join(SOURCE, "ggcmi_calendar")]
    files = []
    for s in srcs:
        if not os.path.isdir(s):
            print("missing", s); continue
        files += [os.path.join(s, f) for f in os.listdir(s)]
    n = 0
    for f in files:
        t = os.path.join(dst, os.path.basename(f))
        if not os.path.exists(f):
            print("missing", f); continue
        if not os.path.lexists(t):
            os.symlink(f, t); n += 1
    print("linked", n, "files into", dst)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["era5_land", "gleam_cci", "esmi", "nass", "stage_nass_release", "cropat_us", "ggcmi", "census", "mirca_os", "rma",
                                     "climate_indices", "stage_inputs"])
    ap.add_argument("--bulk", help="NASS bulk crops file already on disk")
    ap.add_argument("--states", help="comma-separated state FIPS codes, for a test on a subset")
    ap.add_argument("--out", help="output path of the yield panel")
    a = ap.parse_args()
    if a.step == "nass":
        nass(a.bulk, set(a.states.split(",")) if a.states else None, a.out)
    else:
        globals()[a.step]()
