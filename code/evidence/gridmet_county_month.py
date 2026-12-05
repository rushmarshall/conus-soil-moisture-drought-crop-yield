#!/usr/bin/env python3
"""County-month vapor pressure deficit and extreme-heat degree days from daily gridMET, 1979-2021, for the heat and demand test.

Stages:
  fetch   daily vpd, tmmx and tmmn 1979-2021 from https://www.northwestknowledge.net/metdata/data/ to $CH1_SOURCE/gridmet/<var>/
          (a file is kept only when its byte count equals the server's Content-Length; a partial file is removed)
  map     the cell-to-county map: each gridMET cell whose centre lies inside a county of the 2022 Census cartographic boundary
          file ($CH1_SOURCE/census_counties/cb_2022_us_county_500k.shp) takes that county; written to
          $CH1_WORK/evidence/gridmet_cell_county_map.pkl as (lats, lons, cell FIPS or None)
  build   per cell and day, degree days above b (29 and 30 C) by the single-sine method between the daily minimum and maximum
          (Baskerville and Emin 1969, the interpolation of Schlenker and Roberts 2009); per cell and month, the mean VPD (kPa), the
          mean daily maximum temperature (C) and the sum of degree days; per county and month, the plain mean over the county's
          cells. Written to $CH1_WORK/evidence/gridmet_county_month_vpd_hdd_1979_2021.parquet with its provenance JSON.
Check: the map's content hash (MAP_CONTENT, enforced with CH1_PINS=strict) is that of the published run; when
CH1_GRIDMET_GS_REF names a county-year April to September gridMET VPD table (columns FIPS, Year, vpd) built on the same map,
the April to September county mean of the daily VPD must reproduce it to 1e-4 kPa (the published run: 7.8e-7 kPa).
Usage: python code/evidence/gridmet_county_month.py fetch|map|build|selftest
"""
import os, sys, json, time, pickle, hashlib
import multiprocessing as mp
import numpy as np
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from paths import SOURCE, WORK, PIN  # noqa: E402

RAW = os.path.join(SOURCE, "gridmet")
MAP = os.path.join(WORK, "evidence", "gridmet_cell_county_map.pkl")
MAP_CONTENT = PIN("2881e4c690fdd2ca9f1ae5f103e06eb36e560be233791a1ee81c7c7fa66c8306")
SHP = os.path.join(SOURCE, "census_counties", "cb_2022_us_county_500k.shp")
GS_REF = os.environ.get("CH1_GRIDMET_GS_REF", "")
URL = "https://www.northwestknowledge.net/metdata/data/"
OUTD = os.path.join(WORK, "evidence")
OUT = os.path.join(OUTD, "gridmet_county_month_vpd_hdd_1979_2021.parquet")
YEARS = range(1979, 2022)
THR = (29.0, 30.0)
_M = {}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def dd_sine(tmin, tmax, b):
    """Single-sine degree days above b for one day (vectorised)."""
    tmin, tmax = np.minimum(tmin, tmax), np.maximum(tmin, tmax)
    M, W = (tmax + tmin) / 2, (tmax - tmin) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        th = np.arcsin(np.clip((b - M) / np.where(W > 0, W, 1), -1, 1))
        part = ((M - b) * (np.pi / 2 - th) + W * np.cos(th)) / np.pi
    out = np.where(tmax <= b, 0.0, np.where(tmin >= b, M - b, part))
    return np.where(np.isfinite(tmin) & np.isfinite(tmax), out, np.nan)


def read(path, li, lj):
    import netCDF4 as nc
    with nc.Dataset(path) as d:
        v = [k for k in d.variables if k not in ("lat", "lon", "day", "crs")][0]
        V = d.variables[v]; V.set_auto_maskandscale(True)
        a = np.ma.filled(np.ma.asarray(V[:]).astype(np.float32), np.nan)
        days = d.variables["day"][:]
    return a[:, li, lj], np.asarray(days)


def year_job(y):
    li, lj, cidx, ncty = _M["li"], _M["lj"], _M["cidx"], _M["ncty"]
    tx, dx = read(os.path.join(RAW, "tmmx", f"tmmx_{y}.nc"), li, lj)
    tn, dn = read(os.path.join(RAW, "tmmn", f"tmmn_{y}.nc"), li, lj)
    vp, dv = read(os.path.join(RAW, "vpd", f"vpd_{y}.nc"), li, lj)
    assert np.array_equal(dx, dn) and np.array_equal(dx, dv), y
    tx, tn = tx - 273.15, tn - 273.15
    dates = np.datetime64("1900-01-01") + dx.astype(int).astype("timedelta64[D]")
    mon = (dates.astype("datetime64[M]").astype(int) % 12) + 1
    assert (dates.astype("datetime64[Y]").astype(int) + 1970 == y).all(), y
    cnt = np.bincount(cidx, minlength=ncty).astype(float)
    rows = []
    for m in range(1, 13):
        s = mon == m
        cell = dict(vpd_kpa=np.nanmean(vp[s], 0), tmax_c=np.nanmean(tx[s], 0))
        for b in THR:
            cell[f"hdd{int(b)}"] = np.nansum(dd_sine(tn[s], tx[s], b), 0) * np.where(np.isfinite(tx[s]).all(0), 1, np.nan)
        rec = {}
        for k, v in cell.items():
            ok = np.isfinite(v)
            num = np.bincount(cidx[ok], weights=v[ok], minlength=ncty); den = np.bincount(cidx[ok], minlength=ncty)
            rec[k] = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        rec["n_cells"] = cnt
        rows.append((m, rec))
    gs = (mon >= 4) & (mon <= 9)
    cg = np.nanmean(vp[gs], 0); ok = np.isfinite(cg)
    gsv = np.where(np.bincount(cidx[ok], minlength=ncty) > 0,
                   np.bincount(cidx[ok], weights=cg[ok], minlength=ncty) / np.maximum(np.bincount(cidx[ok], minlength=ncty), 1), np.nan)
    return y, rows, gsv


def map_content(cf):
    return hashlib.sha256("\n".join(np.where(cf == None, "", cf).astype(str).ravel()).encode()).hexdigest()  # noqa: E711


def stage_fetch():
    import urllib.request
    for var in ("vpd", "tmmx", "tmmn"):
        os.makedirs(os.path.join(RAW, var), exist_ok=True)
        for y in YEARS:
            f, u = os.path.join(RAW, var, f"{var}_{y}.nc"), f"{URL}{var}_{y}.nc"
            n = int(urllib.request.urlopen(urllib.request.Request(u, method="HEAD")).headers["Content-Length"])
            if os.path.exists(f) and os.path.getsize(f) == n:
                print("have", var, y); continue
            urllib.request.urlretrieve(u, f + ".part")
            if os.path.getsize(f + ".part") == n:
                os.replace(f + ".part", f); print("got", var, y, n, flush=True)
            else:
                os.remove(f + ".part"); print("FAIL", var, y, flush=True)


def stage_map():
    import geopandas as gpd
    import netCDF4 as nc
    with nc.Dataset(os.path.join(RAW, "vpd", "vpd_1979.nc")) as d:
        lats, lons = np.asarray(d.variables["lat"][:]), np.asarray(d.variables["lon"][:])
    LO, LA = np.meshgrid(lons, lats)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(LO.ravel(), LA.ravel()), crs="EPSG:4326")
    cty = gpd.read_file(SHP).to_crs("EPSG:4326")[["GEOID", "geometry"]]
    j = gpd.sjoin(pts, cty, predicate="within", how="left")
    j = j[~j.index.duplicated()]
    cf = np.array([g if isinstance(g, str) else None for g in j.GEOID.values], dtype=object).reshape(LA.shape)
    os.makedirs(os.path.dirname(MAP), exist_ok=True)
    pickle.dump((lats, lons, cf), open(MAP, "wb"))
    print(json.dumps(dict(cells_in_counties=int((cf != None).sum()), content=map_content(cf), published=str(MAP_CONTENT))))  # noqa: E711


def load_map():
    lats, lons, cf = pickle.load(open(MAP, "rb"))
    assert map_content(cf) == MAP_CONTENT, "cell map differs from the map of the published run"
    li, lj = np.nonzero(cf != None)  # noqa: E711
    fips = np.array(sorted(set(cf[li, lj])))
    cidx = np.searchsorted(fips, cf[li, lj].astype(str))
    _M.update(li=li, lj=lj, cidx=cidx, ncty=len(fips), fips=fips)


def selftest():
    # plants: a day wholly above b gives mean - b; wholly below gives 0; symmetric straddle about b gives W/pi
    a = dd_sine(np.array([30.0, 10.0, 19.0]), np.array([40.0, 20.0, 39.0]), 29.0)
    ok = abs(a[0] - 6.0) < 1e-12 and a[1] == 0 and abs(dd_sine(np.array([19.0]), np.array([39.0]), 29.0)[0] - 10 / np.pi) < 1e-12
    # numeric integration check of the sine form on a straddling day
    t = np.linspace(0, 2 * np.pi, 200001)[:-1]; tmin, tmax, b = 22.0, 36.0, 29.0
    T = (tmax + tmin) / 2 + (tmax - tmin) / 2 * np.sin(t)
    num = np.mean(np.clip(T - b, 0, None))
    ok2 = abs(dd_sine(np.array([tmin]), np.array([tmax]), b)[0] - num) < 1e-4
    print(json.dumps(dict(plants=bool(ok), integral=bool(ok2), integral_value=float(num))))
    return ok and ok2


def main():
    import pandas as pd
    assert selftest()
    t0 = time.time(); load_map(); fips = _M["fips"]
    os.makedirs(OUTD, exist_ok=True)
    res = {}
    with mp.get_context("fork").Pool(6) as pool:
        for y, rows, gsv in pool.imap_unordered(year_job, YEARS):
            res[y] = (rows, gsv); print(f"{y} done {time.time() - t0:.0f}s", flush=True)
    recs = []
    for y in YEARS:
        for m, rec in res[y][0]:
            d = pd.DataFrame(dict(FIPS=fips, Year=y, Month=m, **{k: v for k, v in rec.items()}))
            recs.append(d)
    df = pd.concat(recs, ignore_index=True)
    gate = dict(note="CH1_GRIDMET_GS_REF not set; the April to September VPD check was not run")
    if GS_REF:      # April-September VPD reproduces a county-year gridMET table built on the same map from the same daily values
        ref = pd.read_csv(GS_REF, dtype={"FIPS": str})
        g = pd.DataFrame(dict(FIPS=np.repeat(fips, len(YEARS)), Year=np.tile(list(YEARS), len(fips)),
                              gsv=np.stack([res[y][1] for y in YEARS], 1).ravel()))
        mm = g.merge(ref[["FIPS", "Year", "vpd"]], on=["FIPS", "Year"])
        dev = float(np.nanmax(np.abs(mm.gsv - mm.vpd)))
        gate = dict(vpd_gs_max_abs_dev_kpa=dev, n_compared=int(np.isfinite(mm.gsv - mm.vpd).sum()), pass_=bool(dev <= 1e-4))
        print(json.dumps(gate))
        assert gate["pass_"], gate
    df.to_parquet(OUT, index=False)
    prov = dict(builder="code/evidence/gridmet_county_month.py build", map_content_sha256=str(MAP_CONTENT), years=[1979, 2021], thresholds_c=THR,
                method="single-sine degree days per cell-day, monthly sums; monthly mean VPD and tmax; plain mean over county cells",
                gate=gate, rows=len(df), sha256=sha(OUT), seconds=time.time() - t0,
                inputs=dict(tmmx="gridmet/tmmx", tmmn="gridmet/tmmn", vpd="gridmet/vpd"))
    json.dump(prov, open(OUT.replace(".parquet", ".provenance.json"), "w"), indent=1)
    print(json.dumps(prov, indent=1))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "selftest":
        sys.exit(0 if selftest() else 1)
    {"fetch": stage_fetch, "map": stage_map, "build": main}[stage]()
