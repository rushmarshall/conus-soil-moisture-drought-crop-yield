
"""Values behind Figure S1: cropland and crop composition from CropAT-US, 1950 to 2021.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(RES, "cropland", "cropland_s1.json")
CROPAT = (SOURCE + "/cropat_us")
CROPFRAC_NAS = WORK + "/panel/cropfrac_0p1_1950_2021.npz"
THRESH_MIN = 0.1
CLASSES = {1: "Corn", 2: "Soybean", 3: "Winter Wheat", 4: "Spring Wheat", 5: "Durum Wheat", 6: "Cotton",
           7: "Sorghum", 8: "Barley", 9: "Rice", 10: "Others"}
FIVE = {"corn": 1, "soybean": 2, "winter_wheat": 3, "cotton": 6, "sorghum": 7}
MAT = ["Corn", "Soybean", "Winter Wheat", "Cotton", "Sorghum", "Other crops", "Non-crop"]
MAT_CODES = [1, 2, 3, 6, 7]
YEARS = list(range(1950, 2022))
DECADES = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020]
MAP_YEARS = [1950, 1970, 1990, 2020]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def read(year):
    import xarray as xr
    d = xr.open_dataset(f"{CROPAT}/CropDensity_NetCDF4/CropDensity_{year}.nc4")["crop_density"].values[0]
    t = xr.open_dataset(f"{CROPAT}/CropType_NetCDF4/CropType_{year}.nc4")["crop_type"].values[0]
    return d, t

def year_areas(year):
    d, t = read(year)
    cult = d >= THRESH_MIN
    masked = {CLASSES[c]: float(d[cult & (t == c)].sum(dtype=np.float64) / 1e4) for c in CLASSES}
    allden = {k: float(np.nansum(d[t == c], dtype=np.float64)) for k, c in FIVE.items()}
    out = dict(year=year, masked_mha=masked, unmasked_km2=allden)
    if year in DECADES:
        out["cult_values"] = d[cult].astype(np.float32)
    if year in MAP_YEARS:
        out["map"] = dict(n_cultivated=int(cult.sum()), cult_frac_mean=float(d[cult].mean(dtype=np.float64)),
                          class_px={CLASSES[c]: int((cult & (t == c)).sum()) for c in CLASSES})
    return out

def classmap(t, cult):
    out = np.full(t.shape, 6, np.int8)
    out[cult] = 5
    for i, c in enumerate(MAT_CODES):
        out[cult & (t == c)] = i
    return out

def main():
    from scipy import stats
    plant = os.environ.get("S1_PLANT", "")
    with ProcessPoolExecutor(12) as ex:
        rows = sorted(ex.map(year_areas, YEARS), key=lambda r: r["year"])
    series = {cl: [r["masked_mha"][cl] for r in rows] for cl in CLASSES.values()}
    vmax_p95 = float(np.percentile(np.concatenate([r.pop("cult_values") for r in rows if "cult_values" in r]), 95))
    if plant == "area":
        series["Corn"][0] += 1.0

    d0, t0 = read(1950); d1, t1 = read(2020)
    c0, c1 = d0 >= THRESH_MIN, d1 >= THRESH_MIN
    m0, m1 = classmap(t0, c0), classmap(t1, c1)
    M = np.zeros((7, 7), np.int64)
    np.add.at(M, (m0.ravel(), m1.ravel()), 1)
    shares = (M / M.sum(1, keepdims=True) * 100.0)
    both = c0 & c1
    stable = both & (t0 == t1)
    dd = (d1 - d0)[stable].astype(np.float64)
    p50, p85 = (float(v) for v in np.percentile(np.abs(dd), [50, 85]))
    stab = dict(n_both=int(both.sum()), n_stable=int(stable.sum()), stable_share=float(stable.sum() / both.sum() * 100),
                abs_change_p50=p50, abs_change_p85=p85, mean_change=float(dd.mean()),
                n_class=[int((np.abs(dd) < p50).sum()), int(((np.abs(dd) >= p50) & (np.abs(dd) < p85)).sum()),
                         int((np.abs(dd) >= p85).sum())])

    ols = {}
    for cl, v in series.items():
        y = np.array([v[YEARS.index(yr)] for yr in DECADES])
        r = stats.linregress(DECADES, y)
        ols[cl] = dict(slope=float(r.slope), p=float(r.pvalue), r2=float(r.rvalue ** 2), n=len(DECADES))

    traj = {cl: float(stats.linregress(YEARS, v).slope) for cl, v in series.items()}

    import pandas as pd, scipy.sparse as sp
    want = json.load(open(os.path.join(RES, "panel", "cropfrac_summary.json")))["sha256"]
    assert sha256(CROPFRAC_NAS) == want, "cropfrac file differs from the pinned sha256"
    zf = np.load(CROPFRAC_NAS)
    F, fcrops, fyears = zf["frac"], list(zf["crops"]), list(zf["years"])
    assert fcrops == list(FIVE) and fyears == YEARS
    z = np.load(os.path.join(RES, "panel", "county_cell_weights.npz"))
    A = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    fips = z["fips"]; cell_area = z["cell_area_km2"]
    cs = pd.read_csv(os.path.join(RES, "panel", "county_set.csv"), usecols=["crop", "FIPS"])
    share, nat_km2, all_cty = {}, {}, {}
    for i, k in enumerate(FIVE):
        sel = np.isin(fips, cs.loc[cs.crop == k, "FIPS"].values)
        Fi = F[i].astype(np.float64)
        nat = Fi @ cell_area
        inside = (A[sel] @ Fi.T).sum(0)
        everyc = (A @ Fi.T).sum(0)
        share[k] = (inside / nat).tolist(); nat_km2[k] = nat.tolist(); all_cty[k] = (everyc / nat).tolist()
        n_sel = int(sel.sum())
        assert n_sel == int((cs.crop == k).sum()), f"{k}: county set FIPS not all in the weights"

    ref = json.load(open(os.path.join(RES, "panel", "cropfrac_summary.json")))["crop_km2_2012"]
    r12 = next(r for r in rows if r["year"] == 2012)["unmasked_km2"]
    chk = dict(
        unmasked_2012_matches_b2={k: abs(r12[k] / ref[k] - 1) < 1e-6 for k in FIVE},
        cropfrac_2012_matches_b2={k: abs(nat_km2[k][YEARS.index(2012)] / ref[k] - 1) < 1e-6 for k in FIVE},
        counties_hold_995={k: min(all_cty[k]) >= 0.995 for k in FIVE},
        shares_in_unit={k: 0 <= min(share[k]) and max(share[k]) <= 1 for k in FIVE},
        transition_rows_100=bool(np.allclose(shares.sum(1), 100.0)),
        dumbbell_equals_series=all(abs(series[c][0] - rows[0]["masked_mha"][c]) < 1e-12 for c in CLASSES.values()),
    )
    ok = all(all(v.values()) if isinstance(v, dict) else v for v in chk.values())
    res = dict(
        definition="Values of Figure S1 (cropland and crop composition, 1950 to 2021), computed before any drawing.\n\nSource: CropAT-US (Ye et al., 2024) on its 1 km Albers grid, the rasters of the second revision's base snapshot:\ncrop_density is the cropland fraction of a pixel (0 to 1) and crop_type its dominant crop (codes 1 to 10).\nDefinitions are those of the earlier builders (code/orig/ of the plate), kept so that the kept panels draw what they drew:\n * a pixel is cultivated when crop_density >= 0.1 (THRESH_MIN of both earlier builders); the fraction maps stretch\n their colour to the 95th percentile of cultivated values pooled over the eight decadal years (earlier S1);\n * the area of a crop class in a year is the sum of crop_density over its cultivated pixels, in Mha (km2 / 10,000);\n * the OLS trend of a class is the slope over the eight decadal years 1950 to 2020;\n * the transition matrix is the share of each 1950 class (5 crops, other crops, non-crop) found in each 2020 class;\n * stable pixels are cultivated in 1950 and 2020 with the same dominant crop; their density change classes are cut at\n the 50th and 85th percentiles of |change| (on every pixel).\nthe share of each crop's national CropAT-US area that lies inside the analysis county set\n(results/panel/county_set.csv, the counties with 40 or more yield years), 1950 to 2021, computed in the terms of the\ncrop weights (all density, no 0.1 floor): the 0.1 degree crop fractions of results (cropfrac_0p1_1950_2021.npz on\nthe work folder, its sha256 pinned in panel/cropfrac_summary.json) times the county-cell overlap areas of panel/county_cell_weights.npz.",
        sources=dict(cropat=CROPAT, cropfrac_sha256=want, county_set_sha256=sha256(os.path.join(RES, "panel", "county_set.csv")),
                     weights_sha256=sha256(os.path.join(RES, "panel", "county_cell_weights.npz"))),
        years=YEARS, decades=DECADES, map_years=MAP_YEARS, classes=list(CLASSES.values()),
        area_mha=series, fraction_vmax_p95=vmax_p95, ols_decadal=ols, trajectory_slope=traj,
        transition=dict(labels=MAT, counts=M.tolist(), share_pct=shares.tolist()),
        stability=stab, maps={str(r["year"]): r["map"] for r in rows if "map" in r},
        countyset_share=share, countyset_national_km2=nat_km2, all_counties_share=all_cty,
        countyset_n={k: int((cs.crop == k).sum()) for k in FIVE}, checks=chk, checks_pass=ok, plant=plant or None)
    if plant:
        print(json.dumps(dict(plant=plant, checks_pass=ok, checks=chk), indent=1))
        sys.exit(0 if not ok else 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(chk, indent=1)); print("checks_pass", ok, OUT)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
