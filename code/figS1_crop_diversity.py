
"""Values behind Figure S1 (i): crop diversity and composition by region and year.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(RES, "crop_diversity", "agri_s2.json")
OUT_CSV = os.path.join(RES, "crop_diversity", "agri_s2_annual.csv")
CROPAT = (SOURCE + "/cropat_us")
COUNTIES = os.path.join(SOURCE, "census_counties", "cb_2022_us_county_500k.shp")
CACHE = os.environ.get("S2_CACHE",
                       WORK + "/crop_diversity/cache")
CLASSES = {1: "Corn", 2: "Soybean", 3: "Winter Wheat", 4: "Spring Wheat", 5: "Durum Wheat", 6: "Cotton",
           7: "Sorghum", 8: "Barley", 9: "Rice", 10: "Others"}
YEARS = list(range(1950, 2022))
PERIODS = [(1950, 1959), (1960, 1969), (1970, 1979), (1980, 1989), (1990, 1999), (2000, 2009), (2010, 2021)]
TABLE_S2 = {
    "Corn Belt": {17, 18, 19, 26, 27, 29, 39, 55}, "Gt Plains": {20, 31, 38, 40, 46, 48},
    "Delta/SE": {1, 5, 12, 13, 21, 22, 28, 37, 45, 47, 51, 54},
    "Eastern": {9, 10, 11, 23, 24, 25, 33, 34, 36, 42, 44, 50},
    "West": {4, 6, 8, 16, 30, 32, 35, 41, 49, 53, 56}}
EXPECTED = dict(cells_1950=4199469, d_cells_k=-308, d_cells_pct=-7.3, slope=-0.146, r2=0.18, int_end=98, spec_end=89,
            vol={"Sorghum": 0.39, "Soybean": 0.38, "Cotton": 0.27, "Rice": 0.23, "Winter Wheat": 0.18, "Corn": 0.11})
SHAPE = (2895, 4614)
GT = (-2356095.0, 1000.0, 0.0, 3172605.0, 0.0, -1000.0)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def region_names():
    sys.path.insert(0, HERE)
    import county_statistics as BS
    return list(BS.REGIONS), {k: set(v) for k, v in BS.REGIONS.items()}

def build_regions():
    import geopandas as gpd, xarray as xr
    from rasterio.features import rasterize
    from affine import Affine
    names, R = region_names()
    ds = xr.open_dataset(f"{CROPAT}/CropDensity_NetCDF4/CropDensity_1950.nc4")
    wkt = ds["spatial_ref"].attrs["crs_wkt"]
    assert tuple(float(v) for v in ds["spatial_ref"].attrs["GeoTransform"].split()) == GT
    code = {int(f): i + 1 for i, n in enumerate(names) for f in R[n]}
    g = gpd.read_file(COUNTIES); g = g[g.STATEFP.astype(int).isin(code)]
    st = g.dissolve("STATEFP").to_crs(wkt)
    shapes = [(geom, code[int(fp)]) for fp, geom in zip(st.index, st.geometry)]
    tr = Affine(GT[1], GT[2], GT[0], GT[4], GT[5], GT[3])
    reg = rasterize(shapes, out_shape=SHAPE, transform=tr, fill=0, dtype="uint8")
    os.makedirs(CACHE, exist_ok=True)
    np.save(f"{CACHE}/region_raster.npy", reg)
    perm = np.random.default_rng(20261117).permutation(reg.ravel()).reshape(SHAPE).astype(np.uint8)
    np.save(f"{CACHE}/region_raster_shuffled.npy", perm)
    print("regions", {n: int((reg == i + 1).sum()) for i, n in enumerate(names)}, "outside", int((reg == 0).sum()))

def one_year(y):
    import xarray as xr
    out = f"{CACHE}/y{y}.npz"
    if os.path.exists(out):
        return
    d = xr.open_dataset(f"{CROPAT}/CropDensity_NetCDF4/CropDensity_{y}.nc4")["crop_density"].values[0].astype(np.float64)
    t = xr.open_dataset(f"{CROPAT}/CropType_NetCDF4/CropType_{y}.nc4")["crop_type"].values[0].astype(np.int64)
    assert d.shape == SHAPE and t.shape == SHAPE and np.isfinite(d).all() and d.min() >= 0 and d.max() <= 1 + 1e-6
    t = np.where((t >= 1) & (t <= 10), t, 0)
    reg = np.load(f"{CACHE}/region_raster.npy").astype(np.int64)
    shf = np.load(f"{CACHE}/region_raster_shuffled.npy").astype(np.int64)
    cls = np.bincount(t.ravel(), weights=d.ravel(), minlength=11)
    rc = np.bincount((reg * 11 + t).ravel(), weights=d.ravel(), minlength=66).reshape(6, 11)
    rs = np.bincount((shf * 11 + t).ravel(), weights=d.ravel(), minlength=66).reshape(6, 11)
    pos = d > 0
    np.savez(out + ".tmp.npz", total=d.sum(), cls=cls, rc=rc, rs=rs, n_pos=pos.sum(), n_01=(d >= 0.1).sum(),
             mean_pos=d[pos].mean())
    os.replace(out + ".tmp.npz", out)
    print("year", y, "done")

def shannon(a):
    p = np.asarray(a, float); p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum()), float(1 - (p ** 2).sum()), float((p ** 2).sum())

def assemble(plant=None):
    from scipy import stats
    names, R = region_names()
    chk = {}
    chk["regions_equal_table_s2"] = R == TABLE_S2 and sum(len(v) for v in R.values()) == 49 and \
        len(set().union(*R.values())) == 49
    Y = {y: dict(np.load(f"{CACHE}/y{y}.npz")) for y in YEARS}
    reg_raster = np.load(f"{CACHE}/region_raster.npy")
    yrs = np.array(YEARS)
    nat = {}
    nat["area_mha"] = np.array([Y[y]["total"] / 1e4 for y in YEARS])
    cls = np.array([Y[y]["cls"] for y in YEARS])
    for c, n in CLASSES.items():
        nat[n] = cls[:, c] / 1e4
    hs = np.array([shannon(cls[i, 1:]) for i in range(len(YEARS))])
    nat["shannon"], nat["simpson"], nat["hhi"] = hs[:, 0], hs[:, 1], hs[:, 2]
    nat["cells"] = np.array([int(Y[y]["n_pos"]) for y in YEARS])
    nat["cells_01"] = np.array([int(Y[y]["n_01"]) for y in YEARS])
    nat["intensity"] = np.array([float(Y[y]["mean_pos"]) for y in YEARS])
    nat["intensity_idx"] = nat["intensity"] / nat["intensity"][0] * 100
    nat["spec_idx"] = nat["hhi"] / nat["hhi"][0] * 100
    lr = stats.linregress(yrs, nat["area_mha"])
    resid = nat["area_mha"] - (lr.intercept + lr.slope * yrs)
    band = 1.96 * resid.std(ddof=2)
    vol = {n: float(nat[n].std() / nat[n].mean()) for n in ("Corn", "Soybean", "Winter Wheat", "Cotton", "Sorghum", "Rice")}
    per = []
    for a, b in PERIODS:
        v = nat["area_mha"][(yrs >= a) & (yrs <= b)]
        per.append(dict(start=a, end=b, n=int(len(v)), mean=float(v.mean()), sd=float(v.std(ddof=1)),
                        min=float(v.min()), max=float(v.max())))
    key = "rs" if plant == "shuffle" else "rc"
    rc = np.array([Y[y][key] for y in YEARS])
    reg_sum = rc[:, 1:, :].sum(axis=(0, 2))
    reg_share = {}
    for i, n in enumerate(names):
        tot = rc[:, i + 1, 1:].sum()
        reg_share[n] = {CLASSES[c]: float(rc[:, i + 1, c].sum() / tot * 100) for c in CLASSES}
    reg_h = {n: [shannon(rc[k, i + 1, 1:])[0] for k in range(len(YEARS))] for i, n in enumerate(names)}

    dec = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020]
    share_dec = {n: [float(nat[n][YEARS.index(y)] / nat["area_mha"][YEARS.index(y)] * 100) for y in dec]
                 for n in ("Corn", "Soybean", "Winter Wheat", "Cotton", "Sorghum", "Rice")}

    total_cls = cls[:, 1:].sum(axis=1)
    outside = rc[:, 0, 1:].sum(axis=1) / total_cls
    chk["regions_sum_to_national"] = bool(np.allclose(rc[:, 1:, 1:].sum(axis=(1, 2)) + rc[:, 0, 1:].sum(axis=1),
                                                      total_cls, rtol=1e-9))
    chk["outside_under_1pct"] = bool(outside.max() < 0.01)
    chk["identity_intensity_x_cells"] = bool(np.allclose(nat["intensity"] * nat["cells"], nat["area_mha"] * 1e4,
                                                         rtol=1e-9))
    chk["spec_plus_simpson_1"] = bool(np.allclose(nat["hhi"] + nat["simpson"], 1))
    chk["expected_cells_1950"] = int(nat["cells"][0]) == EXPECTED["cells_1950"]
    dk = (nat["cells"][-1] - nat["cells"][0]) / 1000
    chk["expected_d_cells"] = round(dk) == EXPECTED["d_cells_k"] and round(dk * 1000 / nat["cells"][0] * 100, 1) == EXPECTED["d_cells_pct"]
    chk["expected_slope_r2"] = round(lr.slope, 3) == EXPECTED["slope"] and round(lr.rvalue ** 2, 2) == EXPECTED["r2"]
    chk["expected_end_indices"] = round(nat["intensity_idx"][-1]) == EXPECTED["int_end"] and round(nat["spec_idx"][-1]) == EXPECTED["spec_end"]
    chk["expected_volatility"] = all(round(vol[k], 2) == v for k, v in EXPECTED["vol"].items())
    corn = [reg_share[n]["Corn"] for n in names]
    chk["regional_corn_share_differs"] = bool(max(corn) - min(corn) > 10)
    chk = {k: bool(v) for k, v in chk.items()}
    res = dict(
        source=dict(cropat=CROPAT, density_1950_sha256=sha(f"{CROPAT}/CropDensity_NetCDF4/CropDensity_1950.nc4"),
                    counties=COUNTIES, counties_sha256=sha(COUNTIES)),
        years=YEARS,
        national={k: [float(x) for x in v] for k, v in nat.items()},
        trend=dict(slope_mha_per_yr=float(lr.slope), intercept=float(lr.intercept), r2=float(lr.rvalue ** 2),
                   p=float(lr.pvalue), band_halfwidth_mha=float(band)),
        volatility=vol, periods=per,
        regions=dict(order=names, n_pixels={n: int((reg_raster == i + 1).sum())
                                             for i, n in enumerate(names)},
                     share_pct_1950_2021=reg_share, shannon_annual=reg_h,
                     class_km2_annual={n: {CLASSES[c]: [float(x) for x in rc[:, i + 1, c]] for c in CLASSES}
                                       for i, n in enumerate(names)},
                     area_mha_1950_2021_mean={n: float(rc[:, i + 1, 1:].sum(axis=1).mean() / 1e4)
                                              for i, n in enumerate(names)},
                     outside_share_max=float(outside.max())),
        share_decadal=dict(years=dec, pct=share_dec),
        national_shannon_mean=float(nat["shannon"].mean()),
        definitions_gap=dict(cells_01_over_cells_1950=float(nat["cells_01"][0] / nat["cells"][0]),
                             cells_01_over_cells_2021=float(nat["cells_01"][-1] / nat["cells"][-1])),
        plant=plant, checks=chk)
    return res, chk

def main():
    a = sys.argv[1:]
    if a[:1] == ["--regions"]:
        build_regions()
    elif a[:1] == ["--year"]:
        for y in a[1:]:
            one_year(int(y))
    elif a[:1] == ["--assemble"]:
        plant = os.environ.get("S2_PLANT")
        res, chk = assemble(plant)
        print(json.dumps(chk, indent=1))
        ok = all(chk.values())
        if plant:
            print("plant", plant, "checks_pass", ok, "(must be False)")
            sys.exit(0 if not ok else 1)
        if not ok:
            sys.exit(1)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(OUT + ".tmp", OUT)
        import pandas as pd
        df = pd.DataFrame({"year": YEARS, **{k: v for k, v in res["national"].items()}})
        df.to_csv(OUT_CSV, index=False, float_format="%.10g")
        print("written", OUT, OUT_CSV)
    else:
        print(__doc__)

if __name__ == "__main__":
    main()
