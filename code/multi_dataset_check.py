
"""Independent recomputation of sampled cell values and differences of the multi-dataset comparison.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "multi_dataset")
WD = os.environ.get("CH1_MULTI_DATASET_WD", WORK + "/multi_dataset_cache")
PAPERS = ROOT
COUNTIES = SOURCE + "/census_counties/cb_2022_us_county_500k.shp"
YIELDS = WORK + "/yields/yield_panel_clean.csv.gz"
CROPAT = WD + "/cropat"
ARIDITY = os.path.join(ROOT, "data", "inputs", "county_aridity_class.csv")
ALB = "+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +x_0=0 +y_0=0 +datum=NAD83 +units=m +no_defs"
TOL = 1e-4
INDEX = "esmi"
REF = "e5esmi_l0_7"
ESMI_DIR = SOURCE + "/esmi"
W0, W1 = 1980, 2014
NB, SEED = 2000, 20261116

def crop_codes():
    import ast
    src = open(os.path.join(HERE, "county_panel.py")).read()
    i = src.index("CROPS = {"); j = src.index("}", i) + 1
    d = ast.literal_eval(src[i + len("CROPS = "):j])
    return {k: v[0] for k, v in d.items()}

def grid_cells(lat, lon, step):
    import shapely
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4269", ALB, always_xy=True)
    t = np.linspace(0, 1, 21)
    polys = []
    for la in lat:
        for lo in lon:
            s, n, w, e = la - step / 2, la + step / 2, lo - step / 2, lo + step / 2
            xs = np.concatenate([w + (e - w) * t, np.full(21, e), e - (e - w) * t, np.full(21, w)])
            ys = np.concatenate([np.full(21, s), s + (n - s) * t, np.full(21, n), n - (n - s) * t])
            X, Y = tr.transform(xs, ys)
            polys.append(shapely.Polygon(np.c_[X, Y]))
    return np.array(polys, dtype=object)

def county_weights(cells, fips_needed):
    import geopandas as gpd, shapely
    g = gpd.read_file(COUNTIES)
    g["FIPS"] = g.GEOID.astype(int)
    g = g[g.FIPS.isin(fips_needed)].to_crs(ALB)
    tree = shapely.STRtree(cells)
    rows = {}
    for f, geom in zip(g.FIPS.values, shapely.make_valid(g.geometry.values)):
        idx = tree.query(geom, predicate="intersects")
        a = shapely.area(shapely.intersection(cells[idx], geom)) / 1e6
        rows[f] = (idx[a > 0], a[a > 0])
    return rows

def cropfrac(lat, lon, step, cells_area, years, codes):
    import xarray as xr
    from pyproj import Transformer
    d = xr.open_dataset(f"{CROPAT}/CropDensity_NetCDF4/CropDensity_2000.nc4")
    X, Y = np.meshgrid(d.x.values, d.y.values); d.close()
    plon, plat = Transformer.from_crs(ALB, "EPSG:4269", always_xy=True).transform(X, Y)
    north, west = lat[0] + step / 2, lon[0] - step / 2
    r = np.floor((north - plat.ravel()) / step).astype(int); c = np.floor((plon.ravel() - west) / step).astype(int)
    ok = (r >= 0) & (r < len(lat)) & (c >= 0) & (c < len(lon))
    cell = np.where(ok, r * len(lon) + c, -1)
    F = {}
    for y in years:
        den = xr.open_dataset(f"{CROPAT}/CropDensity_NetCDF4/CropDensity_{y}.nc4")["crop_density"].values[0].ravel()
        typ = xr.open_dataset(f"{CROPAT}/CropType_NetCDF4/CropType_{y}.nc4")["crop_type"].values[0].ravel()
        for crop, code in codes.items():
            m = (cell >= 0) & (typ == code) & np.isfinite(den)
            F[(crop, y)] = np.bincount(cell[m], weights=den[m].astype(float), minlength=len(cells_area)) / cells_area
    return F

def county_index(Z, wts, F, crop, evm, years):
    out = {}
    for f, (idx, a) in wts.items():
        if f not in evm.index:
            continue
        m = int(evm[f])
        for y in years:
            w = a * F[(crop, y)][idx]
            tot = w.sum()
            x = Z[(y - 1980) * 12 + m - 1, idx]
            fin = np.isfinite(x)
            dsum = w[fin].sum()
            out[(f, y)] = float((w[fin] * x[fin]).sum() / dsum) if dsum > 0 and dsum >= 0.5 * tot else np.nan
    return out

def pearson(x, y):
    x = x - x.mean(); y = y - y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))

def main():
    stats = json.load(open(os.path.join(OUT, "stats.json")))
    rng = np.random.default_rng(20261120)

    cand = [(c, stg, s) for c in stats for stg, cell in stats[c]["cells"].items() if cell["resolved"] and not stg.startswith("ts_")
            for s in (REF, "cci", "gleam_sms", "gleam_smrz")]
    pick = [cand[i] for i in rng.choice(len(cand), 40, replace=False)]
    dcand = [(c, stg, s) for (c, stg, s) in cand if s != REF]
    dpick = [dcand[i] for i in rng.choice(len(dcand), 10, replace=False)]
    crops = sorted({p[0] for p in pick + dpick})
    codes = crop_codes()

    import netCDF4
    files = {"cci": (ESMI_DIR + "/ESA-CCI_Combined_v092/ESMI/ESSMI_sm_m03_1978_2024_SJ.nc", f"{INDEX}_cci_sm_m03.npz"),
             "gleam_sms": (ESMI_DIR + "/GLEAM_v43a/ESMI/ESSMI_SMs_m03_1980_2025_SJ.nc", f"{INDEX}_gleam_SMs_m03.npz"),
             "gleam_smrz": (ESMI_DIR + "/GLEAM_v43a/ESMI/ESSMI_SMrz_m03_1980_2025_SJ.nc", f"{INDEX}_gleam_SMrz_m03.npz")}
    clip, clipcheck = {}, {}
    for s, (fn, cn) in files.items():
        z = np.load(os.path.join(WD, cn)); Z = z["z"]; lat, lon = z["lat"], z["lon"]
        with netCDF4.Dataset(fn) as d:
            fl, fo = np.asarray(d["lat"][:]), np.asarray(d["lon"][:])
            t = d["time"]; dates = netCDF4.num2date(t[:], t.units, getattr(t, "calendar", "standard"))
            t0 = [i for i, x in enumerate(dates) if (x.year, x.month) == (1980, 1)][0]
            bad = 0
            for _ in range(20):
                k, i, j = rng.integers(0, Z.shape[0]), rng.integers(0, Z.shape[1]), rng.integers(0, Z.shape[2])
                fi, fj = int(np.argmin(np.abs(fl - lat[i]))), int(np.argmin(np.abs(fo - lon[j])))
                v_ = d["essmi_03m"]
                ix = {"lat": fi, "lon": fj, "time": t0 + k}
                v = np.ma.filled(v_[tuple(ix[x] for x in v_.dimensions)].astype(np.float32), np.nan)
                bad += not ((v == Z[k, i, j]) or (np.isnan(v) and np.isnan(Z[k, i, j])))
        clipcheck[s] = bad
        clip[s] = (Z.reshape(Z.shape[0], -1), lat, lon, 0.25 if s == "cci" else 0.1)

    y = pd.read_csv(YIELDS, usecols=["FIPS", "Year", "Crop", "Yield"])
    y = y[(y.Year >= 1950) & (y.Year <= 2021) & y.Yield.notna()]
    cs = pd.read_csv(os.path.join(RES, "panel", "county_set.csv"))
    panel = pd.read_parquet(os.path.join(WD, "county_panel_r2.parquet"), columns=["FIPS", "crop", "year", f"{INDEX}_swvl1_m03__eval",
                            f"{INDEX}_l0028_m03__eval"])
    reg = pd.read_csv(os.path.join(RES, "diagnostics", "region_membership.csv"))
    irr = pd.read_csv(os.path.join(RES, "panel", "irrigated_share_by_county.csv"))
    ar = pd.read_csv(ARIDITY, dtype={"FIPS": str}); ar["FIPS"] = ar.FIPS.astype(int)
    years = list(range(W0, W1 + 1))
    U = np.array(sorted(set(cs.State_FIPS)))
    draws = np.random.default_rng(SEED).integers(0, len(U), size=(NB, len(U)))
    cnt = np.zeros((NB, len(U)))
    for b in range(NB):
        np.add.at(cnt[b], draws[b], 1)
    results = {}
    grids = {}
    for c in crops:
        q = cs[cs.crop == c].sort_values("FIPS")
        evm = q.set_index("FIPS").eval_month_noirr
        yc = y[(y.Crop == c) & y.FIPS.isin(q.FIPS)]
        an = {}
        for f, g in yc.groupby("FIPS"):
            b1, b0 = np.polyfit(g.Year.values.astype(float), g.Yield.values, 1)
            for yr, v in zip(g.Year.values, g.Yield.values - (b0 + b1 * g.Year.values)):
                an[(f, yr)] = v
        series = {}
        p = panel[(panel.crop == c) & (panel.year >= W0) & (panel.year <= W1)]
        for s, col in ((REF, f"{INDEX}_swvl1_m03__eval"), ("e5esmi_l0_28", f"{INDEX}_l0028_m03__eval")):
            series[s] = {(f, yr): v for f, yr, v in zip(p.FIPS.values, p.year.values, p[col].values)}
        for s, (Z, lat, lon, step) in clip.items():
            gk = "cci" if s == "cci" else "gleam"
            if gk not in grids:
                cells = grid_cells(lat, lon, step)
                import shapely
                grids[gk] = (cells, shapely.area(cells) / 1e6, county_weights(cells, set(cs.FIPS)))
            cells, area, wts = grids[gk]
            if ("F", gk) not in grids:
                grids[("F", gk)] = cropfrac(lat, lon, step, area, years, {k: codes[k] for k in crops})
            F = grids[("F", gk)]
            series[s] = county_index(Z, wts, F, c, evm, years)

        fips = q.FIPS.values
        r = {s: np.full(len(fips), np.nan) for s in series}
        for i, f in enumerate(fips):
            yrs = [yr for yr in years if np.isfinite(an.get((f, yr), np.nan)) and all(np.isfinite(series[s].get((f, yr), np.nan)) for s in series)]
            if len(yrs) < 20:
                continue
            yy = np.array([an[(f, yr)] for yr in yrs])
            for s in series:
                r[s][i] = pearson(np.array([series[s][(f, yr)] for yr in yrs]), yy)
        st = fips // 1000
        Mc = cnt[:, np.searchsorted(U, st)]
        qq = q.set_index("FIPS")
        regc = reg[reg.crop == c].set_index("FIPS").region.reindex(fips).values
        irc = irr[irr.crop == c].set_index("FIPS").irrigated_class.reindex(fips).values
        aic = ar.set_index("FIPS").aridity_index.reindex(fips).values
        slug = {"corn_belt": "Corn Belt", "delta_se": "Delta/SE", "eastern": "Eastern", "gt_plains": "Gt Plains", "west": "West"}
        def mask(stg):
            if stg == "all": return np.ones(len(fips), bool)
            if stg in slug: return regc == slug[stg]
            if stg == "arid_semiarid": return aic < 0.5
            if stg == "dry_subhumid": return (aic >= 0.5) & (aic < 0.65)
            if stg == "humid": return aic >= 0.65
            return irc == stg
        for (cc, stg, s) in pick + dpick:
            if cc != c:
                continue
            m = mask(stg) & np.isfinite(r[REF])
            v = float(np.mean(r[s][m]))
            d = r[s] - r[REF]
            dv = float(np.mean(d[m]))
            dm = np.where(m, d, 0.0); w = Mc * m
            with np.errstate(all="ignore"):
                bd = (w @ np.where(m, d, 0.0)) / w.sum(1)
            bd = bd[np.isfinite(bd)]
            results[f"{c}|{stg}|{s}"] = dict(mean=v, diff=dv, diff_ci=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], n=int(m.sum()))
        print("G8 crop done", c, flush=True)
    rows, ok = [], True
    for (c, stg, s) in pick:
        a = results[f"{c}|{stg}|{s}"]["mean"]; b = stats[c]["cells"][stg]["series"][s]["mean"]
        rows.append(dict(kind="mean", key=f"{c}|{stg}|{s}", independent=a, builder=b, absdiff=abs(a - b), pass_=abs(a - b) <= TOL))
    for (c, stg, s) in dpick:
        e = results[f"{c}|{stg}|{s}"]; bb = stats[c]["cells"][stg]["series"][s]
        dd = max(abs(e["diff"] - bb["diff"]), abs(e["diff_ci"][0] - bb["diff_ci"][0]), abs(e["diff_ci"][1] - bb["diff_ci"][1]))
        rows.append(dict(kind="diff+ci", key=f"{c}|{stg}|{s}", independent=[e["diff"]] + e["diff_ci"], builder=[bb["diff"]] + bb["diff_ci"],
                         absdiff=dd, pass_=dd <= TOL))
    ok = all(r_["pass_"] for r_ in rows)

    r0 = rows[0]
    plant_fires = abs(r0["independent"] - (r0["builder"] + 0.01)) > TOL
    out = dict(rows=rows, pass_=ok, plant_fires=plant_fires, clip_direct_read_mismatches=clipcheck,
               max_absdiff=max(r_["absdiff"] for r_ in rows), tolerance=TOL)
    json.dump(out, open(os.path.join(OUT, "g8.json"), "w"), indent=1)
    print(json.dumps(dict(pass_=ok, plant_fires=plant_fires, max_absdiff=out["max_absdiff"], clipcheck=clipcheck)))

if __name__ == "__main__":
    main()
