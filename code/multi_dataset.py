
"""Comparison of the county drought-yield association across the ESMI of ERA5-Land, ESA CCI and GLEAM soil moisture on their native grids.
Stages, in order: counts, copyin, clip, grids, cropfrac, g1, g3, county, sample, stats, g6.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import sys, json, time, hashlib, shutil, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

W0, W1 = 1980, 2014
GRID_Y0, GRID_Y1 = 1980, 2020
WINDOWS = (1, 3, 6)
INDEX = "esmi"
REF = "e5esmi_l0_7"
SERIES = ("e5esmi_l0_7", "cci", "gleam_sms", "e5esmi_l0_28", "gleam_smrz")
PANEL_COL = {"e5esmi_l0_7": INDEX + "_swvl1_m{w:02d}__eval", "e5esmi_l0_28": INDEX + "_l0028_m{w:02d}__eval"}
GRID_SERIES = {"cci": ("cci", "sm"), "gleam_sms": ("gleam", "SMs"), "gleam_smrz": ("gleam", "SMrz")}
COMPARISON = ("cci", "gleam_sms")
SURFACE = ("e5esmi_l0_7", "cci", "gleam_sms")
MIN_JOINT = 20
FDR_Q = 0.05
RES_MIN_COUNTIES, RES_MIN_STATES = 30, 5
GREY_MIN = 2
CROP_MIN_STATES = 10
ATTRITION_SHARE = 0.5
OPEN_TRI = 0.02
EQUIV = 0.05
COVER_MIN = 0.5
FILL_BREAKS = (0.0, 0.10, 0.20, 0.30)
ARID_BOUNDS = (0.50, 0.65)
G3_TOL = 0.1
G6_STATE = 0.02
G3_PLANT_AMP = 0.2
LAGS = (-2, -1, 0, 1, 2)
N_CELLS_CHECK = 200
SEED_CHECK = 20261117

import county_statistics as BS
import county_panel as BP
assert BS.MIN_JOINT == MIN_JOINT and BS.FDR_Q == FDR_Q and BS.MIN_STATES == CROP_MIN_STATES
assert INDEX == BP.INDEX == BS.INDEX, (INDEX, BP.INDEX, BS.INDEX)

PAPERS = ROOT
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "multi_dataset")
PANEL_DIR = os.path.join(RES, "panel")
NAS1 = WORK + ""
NAS_OUT = None
WD = WORK + "/multi_dataset_cache"

ARIDITY = os.path.join(ROOT, "data", "inputs", "county_aridity_class.csv")
CROPAT_LOCAL = WD + "/cropat"
CROPS = BS.CROPS

ESMI_FILE = {("gleam", "SMs"): BP.ESMI_DIR + "/GLEAM_v43a/ESMI/ESSMI_SMs_m{w:02d}_1980_2025_SJ.nc",
             ("gleam", "SMrz"): BP.ESMI_DIR + "/GLEAM_v43a/ESMI/ESSMI_SMrz_m{w:02d}_1980_2025_SJ.nc",
             ("cci", "sm"): BP.ESMI_DIR + "/ESA-CCI_Combined_v092/ESMI/ESSMI_sm_m{w:02d}_1978_2024_SJ.nc"}

GRIDS = {"era5": dict(lat0=49.9, lon0=-125.3, step=0.1, nrow=261, ncol=590, frac=0.0),
         "gleam": dict(lat0=49.95, lon0=-125.35, step=0.1, nrow=262, ncol=591, frac=0.05),
         "cci": dict(lat0=49.875, lon0=-125.375, step=0.25, nrow=106, ncol=238, frac=0.125)}
NM = (GRID_Y1 - GRID_Y0 + 1) * 12
NYW = W1 - W0 + 1

def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)

def sha256(path, bs=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()

def save(obj, name):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

def load(name):
    return json.load(open(os.path.join(OUT, name)))

def to_nas(local):
    os.makedirs(NAS_OUT, exist_ok=True)
    h = sha256(local)
    dst = os.path.join(NAS_OUT, os.path.basename(local))
    shutil.copyfile(local, dst)
    assert sha256(dst) == h, f"work folder read-back mismatch for {local}"
    with open(os.path.join(NAS_OUT, "SHA256SUMS.txt"), "a") as f:
        f.write(f"{h}  {os.path.basename(local)}\n")
    return h

def wd(*p):
    os.makedirs(os.path.join(WD, *p[:-1]), exist_ok=True)
    return os.path.join(WD, *p)

def asave(path, arr=None, **kw):
    tmp = path + ".part.npz" if path.endswith(".npz") else path + ".part.npy"
    if path.endswith(".npz"):
        np.savez(tmp, **kw) if arr is None else np.savez(tmp, arr)
    else:
        np.save(tmp, arr)
    os.replace(tmp, path)

def grid_coords(g):
    G = GRIDS[g]
    lat = np.round(G["lat0"] - G["step"] * np.arange(G["nrow"]), 4)
    lon = np.round(G["lon0"] + G["step"] * np.arange(G["ncol"]), 4)
    return lat, lon

def strata_table():
    import pandas as pd
    cs = pd.read_csv(os.path.join(PANEL_DIR, "county_set.csv"))[["crop", "FIPS", "State_FIPS", "eval_month_noirr"]]
    reg = pd.read_csv(os.path.join(RES, "diagnostics", "region_membership.csv"))[["crop", "FIPS", "region"]]
    irr = pd.read_csv(os.path.join(PANEL_DIR, "irrigated_share_by_county.csv"))[["crop", "FIPS", "irrigated_class"]]
    ar = pd.read_csv(ARIDITY, dtype={"FIPS": str})
    assert ar.FIPS.str.len().eq(5).all()
    ar["FIPS"] = ar.FIPS.astype(int)
    ai = ar.set_index("FIPS").aridity_index
    t = cs.merge(reg, on=["crop", "FIPS"], how="left").merge(irr, on=["crop", "FIPS"], how="left")
    a = ai.reindex(t.FIPS).values
    t["aridity_index"] = a
    t["arid"] = np.where(np.isnan(a), None, np.where(a < ARID_BOUNDS[0], "arid_semiarid",
                                                      np.where(a < ARID_BOUNDS[1], "dry_subhumid", "humid")))
    return t

FREEZE_COUNTS = {
    "corn": dict(arid_semiarid=(246, 15), dry_subhumid=(161, 11), humid=(1692, 33), rainfed=(1642, 31), irrigated=(457, 32)),
    "soybean": dict(arid_semiarid=(48, 4), dry_subhumid=(109, 6), humid=(1334, 28), rainfed=(1333, 28), irrigated=(158, 13)),
    "winter_wheat": dict(arid_semiarid=(384, 14), dry_subhumid=(158, 12), humid=(1230, 33), rainfed=(1569, 37), irrigated=(202, 20)),
    "cotton": dict(arid_semiarid=(103, 5), dry_subhumid=(23, 2), humid=(339, 12), rainfed=(316, 11), irrigated=(149, 11)),
    "sorghum": dict(arid_semiarid=(199, 7), dry_subhumid=(118, 5), humid=(173, 8), rainfed=(436, 11), irrigated=(54, 7))}
FREEZE_REGIONS = {"corn": (694, 8, 743, 12, 151, 5, 423, 6, 88, 9), "soybean": (644, 8, 563, 11, 32, 3, 252, 6, 0, 0),
                  "winter_wheat": (476, 7, 510, 11, 101, 5, 456, 6, 229, 8), "cotton": (7, 1, 320, 10, 0, 0, 118, 2, 20, 3),
                  "sorghum": (63, 2, 16, 2, 0, 0, 382, 5, 29, 2)}
REGIONS = ("Corn Belt", "Delta/SE", "Eastern", "Gt Plains", "West")
REGION_SLUG = {"Corn Belt": "corn_belt", "Delta/SE": "delta_se", "Eastern": "eastern", "Gt Plains": "gt_plains", "West": "west"}

def stage_counts():
    t = strata_table()
    out, ok = {}, True
    for c in CROPS:
        q = t[t.crop == c]
        got = {k: (int((q.arid == k).sum()), int(q[q.arid == k].State_FIPS.nunique())) for k in ("arid_semiarid", "dry_subhumid", "humid")}
        got.update({k: (int((q.irrigated_class == k).sum()), int(q[q.irrigated_class == k].State_FIPS.nunique())) for k in ("rainfed", "irrigated")})
        reg = []
        for r in REGIONS:
            reg += [int((q.region == r).sum()), int(q[q.region == r].State_FIPS.nunique())]
        eq = all(tuple(got[k]) == FREEZE_COUNTS[c][k] for k in got) and tuple(reg) == FREEZE_REGIONS[c]
        ok &= eq
        out[c] = dict(strata=got, regions=reg, equal_to_freeze=eq, n_no_aridity=int(q.arid.isna().sum()),
                      n_no_irrigation=int(q.irrigated_class.isna().sum()), n_no_region=int(q.region.isna().sum()),
                      n_hyperarid=int((q.aridity_index < 0.05).sum()))
    out["all_equal"] = ok
    save(out, "counts_check.json")
    log(json.dumps(out)[:600])
    assert ok, "stratum counts differ from the design"

def stage_copyin():
    for name, src in COPYIN.items():
        sums = dict(l.split()[::-1] for l in open(src + "/SHA256SUMS.txt") if l.strip())
        dst = wd(name)
        if not os.path.exists(dst):
            shutil.copyfile(src + "/" + name, dst)
        assert sha256(dst) == sums[name], name
        log(f"copyin {name} ok")

def file_box(fn, g):
    import netCDF4
    with netCDF4.Dataset(fn) as d:
        la = np.asarray(d["lat"][:], float); lo = np.asarray(d["lon"][:], float)
        t = d["time"]; dates = netCDF4.num2date(t[:], t.units, getattr(t, "calendar", "standard"))
    lat, lon = grid_coords(g)
    R = np.array([int(np.argmin(np.abs(la - a))) for a in lat]); C = np.array([int(np.argmin(np.abs(lo - b))) for b in lon])
    assert np.abs(la[R] - lat).max() < 1e-4 and np.abs(lo[C] - lon).max() < 1e-4, fn
    assert len(set(np.diff(R))) == 1 and abs(int(np.diff(R)[0])) == 1 and (np.diff(C) == 1).all(), fn
    t0 = [i for i, x in enumerate(dates) if (x.year, x.month) == (GRID_Y0, 1)][0]
    ym = [(x.year, x.month) for x in dates[t0:t0 + NM]]
    assert ym == [(y, m) for y in range(GRID_Y0, GRID_Y1 + 1) for m in range(1, 13)], fn
    return R, C, t0, la[R], lo[C]

def read_box(fn, var, g, rows=None):
    import netCDF4
    R, C, t0, _, _ = file_box(fn, g)
    if rows is not None:
        R = R[rows[0]:rows[1]]
    with netCDF4.Dataset(fn) as d:
        v = d[var]
        assert sorted(v.dimensions) == ["lat", "lon", "time"], (fn, v.dimensions)
        sl = {"lat": slice(int(R.min()), int(R.max()) + 1), "lon": slice(int(C[0]), int(C[-1]) + 1), "time": slice(t0, t0 + NM)}
        a = np.ma.filled(v[tuple(sl[x] for x in v.dimensions)].astype(np.float32), np.nan)
        a = np.transpose(a, [v.dimensions.index(x) for x in ("time", "lat", "lon")])
    if R[0] > R[-1]:
        a = a[:, ::-1]
    return np.ascontiguousarray(a)

CLIP_ROWS = 24

def stage_clip(prod, var, w, part=None):
    import netCDF4
    name = wd(f"{INDEX}_{prod}_{var}_m{w:02d}.npz")
    if os.path.exists(name):
        log(f"skip {name}"); return
    fn = ESMI_FILE[(prod, var)].format(w=w)
    vn = BP.ESMI_VAR.format(w=w)
    G = GRIDS[prod]
    _, _, _, la, lo = file_box(fn, prod)
    bands = [(b, min(b + CLIP_ROWS, G["nrow"])) for b in range(0, G["nrow"], CLIP_ROWS)]
    band = lambda i: wd(f"band_{INDEX}_{prod}_{var}_m{w:02d}_{i:02d}.npy")
    if part is not None:
        bn = band(part)
        if os.path.exists(bn):
            log(f"skip {bn}"); return
        asave(bn, read_box(fn, vn, prod, bands[part])); log(f"band {prod} {var} m{w:02d} {part}/{len(bands)}")
        if not all(os.path.exists(band(i)) for i in range(len(bands))):
            return
    with netCDF4.Dataset(fn) as d:
        v = d[vn]
        attrs = {a: str(v.getncattr(a)) for a in v.ncattrs() if a != "_FillValue"}
    Z = read_box(fn, vn, prod) if part is None else np.concatenate([np.load(band(i)) for i in range(len(bands))], 1)
    assert Z.shape == (NM, G["nrow"], G["ncol"]), Z.shape
    asave(name, z=Z, lat=la, lon=lo, attrs=json.dumps(attrs), source=fn)
    to_nas(name)
    log(f"clip {prod} {var} m{w:02d}: finite {np.isfinite(Z).mean():.3f}")

def cell_polygons(lat, lon, step, proj=True):
    import shapely
    from pyproj import Transformer
    t = np.linspace(0, 1, BP.EDGE_PTS)
    h = step / 2
    lat_c, lon_c = np.meshgrid(lat, lon, indexing="ij")
    s, n = lat_c.ravel() - h, lat_c.ravel() + h
    w, e = lon_c.ravel() - h, lon_c.ravel() + h
    E = BP.EDGE_PTS
    ring_lon = np.concatenate([w[:, None] + (e - w)[:, None] * t, np.repeat(e[:, None], E, 1),
                               e[:, None] - (e - w)[:, None] * t, np.repeat(w[:, None], E, 1)], 1)
    ring_lat = np.concatenate([np.repeat(s[:, None], E, 1), s[:, None] + (n - s)[:, None] * t,
                               np.repeat(n[:, None], E, 1), n[:, None] - (n - s)[:, None] * t], 1)
    if proj:
        tr = Transformer.from_crs("EPSG:4269", BP.ALBERS, always_xy=True)
        X, Y = tr.transform(ring_lon, ring_lat)
    else:
        X, Y = ring_lon, ring_lat
    return shapely.polygons(np.stack([X, Y], -1))

def assert_registration(g, lat, lon, file_lat, file_lon):
    import shapely
    from pyproj import Transformer
    G = GRIDS[g]
    assert np.abs(lat - file_lat).max() < 1e-6 and np.abs(lon - file_lon).max() < 1e-6, "centres differ from the file"
    for v in (lat, lon):
        k = (v - G["frac"]) / G["step"] if G["step"] == 0.1 else (v - G["frac"]) / G["step"]
        assert np.abs(k - np.round(k)).max() * G["step"] < 1e-6, "centres off the grid's offset"
    pol = cell_polygons(lat, lon, G["step"])
    tr = Transformer.from_crs("EPSG:4269", BP.ALBERS, always_xy=True)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    X, Y = tr.transform(lo.ravel(), la.ravel())
    assert shapely.contains_xy(pol, X, Y).all(), "a polygon does not contain its centre"
    return pol

def pixel_lonlat():
    import xarray as xr
    from pyproj import Transformer
    d = xr.open_dataset(f"{CROPAT_LOCAL}/CropDensity_NetCDF4/CropDensity_2000.nc4")
    x, y = d.x.values, d.y.values; d.close()
    X, Y = np.meshgrid(x, y)
    tr = Transformer.from_crs(BP.ALBERS, "EPSG:4269", always_xy=True)
    lon, lat = tr.transform(X, Y)
    return lon.ravel(), lat.ravel()

def pixel_index(lon, lat, lat_c, lon_c, step):
    nrow, ncol = len(lat_c), len(lon_c)
    r = np.rint((lat_c[0] - lat) / step).astype(np.int64); c = np.rint((lon - lon_c[0]) / step).astype(np.int64)
    ok = (r >= 0) & (r < nrow) & (c >= 0) & (c < ncol)
    return np.where(ok, r * ncol + c, -1)

def assert_pixels_inside(idx, lon, lat, lat_c, lon_c, step):
    ok = idx >= 0
    r, c = idx[ok] // len(lon_c), idx[ok] % len(lon_c)
    h = step / 2 + 1e-9
    assert (np.abs(lat[ok] - lat_c[r]) <= h).all() and (np.abs(lon[ok] - lon_c[c]) <= h).all(), "pixel outside its cell"

def weights(cells):
    import shapely, scipy.sparse as sp
    from concurrent.futures import ProcessPoolExecutor
    g = BP.conus_counties().to_crs(BP.ALBERS)
    geoms = shapely.make_valid(g.geometry.values)
    tree = shapely.STRtree(cells)
    kk, cc = tree.query(geoms, predicate="intersects")
    jobs, order = [], []
    for ks in np.array_split(np.arange(len(g)), BP.N_WORKERS * 4):
        p = np.nonzero(np.isin(kk, ks))[0]
        uc, lc = np.unique(cc[p], return_inverse=True); uk, lk = np.unique(kk[p], return_inverse=True)
        jobs.append((cells[uc], geoms[uk], lc, lk)); order.append(p)
    area = np.empty(len(kk))
    with ProcessPoolExecutor(BP.N_WORKERS) as ex:
        for p, a in zip(order, ex.map(BP._intersect_chunk, jobs)):
            area[p] = a
    keep = area > 0
    A = sp.csr_matrix((area[keep] / 1e6, (kk[keep], cc[keep])), shape=(len(g), len(cells)))
    cty_area = shapely.area(geoms) / 1e6
    cover = np.asarray(A.sum(1)).ravel() / cty_area
    return A, g.FIPS.values, shapely.area(cells) / 1e6, cover

def stage_grids():
    import netCDF4
    out = {}
    lon_p, lat_p = pixel_lonlat()
    file_coords = {"era5": wd(E5_M03), "gleam": wd(f"{INDEX}_gleam_SMs_m03.npz"), "cci": wd(f"{INDEX}_cci_sm_m03.npz")}
    for g in ("era5", "gleam", "cci"):
        fn = wd(f"grid_{g}.npz")
        if os.path.exists(fn):
            log(f"skip {fn}"); continue
        if g == "era5":
            with netCDF4.Dataset(file_coords[g]) as d:
                fla, flo = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
        else:
            z = np.load(file_coords[g]); fla, flo = z["lat"].astype(float), z["lon"].astype(float)
        lat, lon = (fla, flo) if g == "era5" else grid_coords(g)
        if g != "era5":
            lat, lon = fla.copy(), flo.copy()
        step = GRIDS[g]["step"]
        cells = assert_registration(g, lat, lon, fla, flo)
        idx = pixel_index(lon_p, lat_p, lat, lon, step)
        assert_pixels_inside(idx, lon_p, lat_p, lat, lon, step)
        A, fips, cell_area, cover = weights(cells)
        np.savez_compressed(fn, data=A.data, indices=A.indices, indptr=A.indptr, shape=A.shape, fips=fips, cell_area=cell_area,
                            lat=lat, lon=lon, pix=idx)
        to_nas(fn)
        lo_, hi_ = BP.TOL_W["cover_lo"], BP.TOL_W["cover_hi"]
        out[g] = dict(n_counties=len(fips), n_pairs=int(A.nnz), cover_min=float(cover.min()), cover_max=float(cover.max()),
                      n_cover_outside=int(((cover < lo_) | (cover > hi_)).sum()),
                      counties_cover_outside=fips[(cover < lo_) | (cover > hi_)].tolist()[:40],
                      pixels_assigned=int((idx >= 0).sum()), pixels_total=int(len(idx)))
        log(f"grid {g}: {out[g]}")

    plants = {}
    for g in ("gleam", "cci"):
        z = np.load(wd(f"grid_{g}.npz")); lat, lon = z["lat"], z["lon"]
        try:
            assert_registration(g, lat + 0.05, lon + 0.05, lat, lon); plants[f"{g}_offset_centres_fires"] = False
        except AssertionError:
            plants[f"{g}_offset_centres_fires"] = True
    z = np.load(wd("grid_gleam.npz")); lat, lon = z["lat"], z["lon"]
    era5_lat, era5_lon = grid_coords("era5")
    bad = pixel_index(lon_p, lat_p, era5_lat, era5_lon, 0.1)
    bad = np.where(bad >= 0, (bad // 590) * len(lon) + bad % 590, -1)
    bad = np.where((bad >= 0) & (bad < len(lat) * len(lon)), bad, -1)
    try:
        assert_pixels_inside(bad, lon_p, lat_p, lat, lon, 0.1); plants["gleam_era5_origin_pixels_fires"] = False
    except AssertionError:
        plants["gleam_era5_origin_pixels_fires"] = True

    ze = np.load(wd("grid_era5.npz")); zo = np.load(os.path.join(PANEL_DIR, "county_cell_weights.npz"))
    import scipy.sparse as sp
    Ae = sp.csr_matrix((ze["data"], ze["indices"], ze["indptr"]), shape=tuple(ze["shape"]))
    Ao = sp.csr_matrix((zo["data"], zo["indices"], zo["indptr"]), shape=tuple(zo["shape"]))
    plants["era5_weights_equal_"] = bool((ze["fips"] == zo["fips"]).all() and abs(Ae - Ao).max() == 0)
    prev = load("grids.json") if os.path.exists(os.path.join(OUT, "grids.json")) else {}
    prev.update(out); prev["G2_plants"] = plants
    prev["G2_pass"] = all(plants.values())
    save(prev, "grids.json")
    log(f"G2 plants {plants}")

def _cropfrac_year(args):
    year, gnames = args
    import xarray as xr
    den = xr.open_dataset(f"{CROPAT_LOCAL}/CropDensity_NetCDF4/CropDensity_{year}.nc4")["crop_density"].values[0].ravel()
    typ = xr.open_dataset(f"{CROPAT_LOCAL}/CropType_NetCDF4/CropType_{year}.nc4")["crop_type"].values[0].ravel()
    res = {}
    for g in gnames:
        z = np.load(wd(f"grid_{g}.npz")); idx = z["pix"]; cell_area = z["cell_area"]
        ok = idx >= 0
        out = np.zeros((len(BP.CROPS), len(cell_area)), np.float64)
        for i, (code, _, _) in enumerate(BP.CROPS.values()):
            m = ok & (typ == code) & np.isfinite(den)
            out[i] = np.bincount(idx[m], weights=den[m].astype(np.float64), minlength=len(cell_area))
        res[g] = (out / cell_area).astype(np.float32)
    return year, res

def stage_cropfrac(y0, y1):
    from concurrent.futures import ProcessPoolExecutor
    todo = []
    for y in range(y0, y1 + 1):
        gn = ["era5"] + (["gleam", "cci"] if W0 <= y <= W1 else [])
        if not all(os.path.exists(wd("cropfrac", f"{g}_{y}.npy")) for g in gn):
            todo.append((y, gn))
    os.makedirs(wd("cropfrac"), exist_ok=True)
    with ProcessPoolExecutor(8) as ex:
        for year, res in ex.map(_cropfrac_year, todo):
            for g, F in res.items():
                asave(wd("cropfrac", f"{g}_{year}.npy"), F)
            log(f"cropfrac {year}")

def load_A(g):
    import scipy.sparse as sp
    z = np.load(wd(f"grid_{g}.npz"))
    return sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"])), z["fips"]

def county_values(g, A, fips, crop, years, X, t_of_year, evm_by_fips, cover_min=COVER_MIN):
    ci = list(BP.CROPS).index(crop)
    rowpos = {f: i for i, f in enumerate(fips)}
    sel = np.array([rowpos[f] for f in evm_by_fips.index])
    Ac = A[sel]
    evm = evm_by_fips.values.astype(int)
    V0 = np.full((len(sel), len(years)), np.nan, np.float32); V1 = V0.copy()
    for j, yr in enumerate(years):
        F = np.load(wd("cropfrac", f"{g}_{yr}.npy"))[ci]
        W = Ac.multiply(F[None, :]).tocsr()
        t0 = t_of_year(yr)
        Xy = X[t0:t0 + 12].T
        fin = np.isfinite(Xy)
        num = W @ np.where(fin, Xy, 0).astype(np.float64)
        den = W @ fin.astype(np.float64)
        tot = np.asarray(W.sum(1)).ravel()
        V = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan).astype(np.float32)
        v = V[np.arange(len(sel)), evm - 1]
        d = den[np.arange(len(sel)), evm - 1]
        V0[:, j] = v
        V1[:, j] = np.where(d >= cover_min * tot, v, np.nan)
    return V0, V1

def county_set():
    import pandas as pd
    cs = pd.read_csv(os.path.join(PANEL_DIR, "county_set.csv"))
    return {c: cs[cs.crop == c].sort_values("FIPS").set_index("FIPS").eval_month_noirr for c in CROPS}

def stage_g1(plant=False):
    import netCDF4, pandas as pd
    with netCDF4.Dataset(wd(E5_M03)) as d:
        X = np.ma.filled(d["index"][:].astype(np.float32), np.nan).reshape(900, -1)
    A, fips = load_A("era5")
    if plant:

        r = int(np.where(fips == 17113)[0][0]); A = A.copy()
        lo, hi = A.indptr[r], A.indptr[r + 1]; k = lo + int(np.argmax(A.data[lo:hi])); A.data[k] *= 1.01
    pcol = PANEL_COL[REF].format(w=3)
    panel = pd.read_parquet(wd("county_panel_r2.parquet"), columns=["FIPS", "crop", "year", pcol])
    evm = county_set()
    years = np.arange(1950, 2022)
    res = {}
    for c in CROPS:
        V0, V1 = county_values("era5", A, fips, c, years, X, lambda y: (y - 1950) * 12, evm[c])
        p = panel[panel.crop == c]
        fp = evm[c].index.values
        P = np.full(V0.shape, np.nan, np.float32)
        P[np.searchsorted(fp, p.FIPS.values), p.year.values - 1950] = p[pcol].values.astype(np.float32)
        has = ~np.isnan(P) | ~np.isnan(V0)
        m = np.zeros(V0.shape, bool); m[np.searchsorted(fp, p.FIPS.values), p.year.values - 1950] = True
        eq0 = (V0[m] == P[m]) | (np.isnan(V0[m]) & np.isnan(P[m]))
        rule_changed = ~((V1[m] == V0[m]) | (np.isnan(V1[m]) & np.isnan(V0[m])))
        res[c] = dict(n_county_years=int(m.sum()), n_equal=int(eq0.sum()), n_rule_changed=int(rule_changed.sum()),
                      max_abs_diff=float(np.nanmax(np.abs(V0[m].astype(np.float64) - P[m])) if np.isfinite(V0[m] - P[m]).any() else 0.0),
                      n_differ=int((~eq0).sum()))
        if plant and c == "corn":
            break
    allc = [c for c in res]
    passed = all(res[c]["n_differ"] == 0 and res[c]["n_rule_changed"] == 0 for c in allc)
    key = "G1_plant" if plant else "G1"
    out = load("g1.json") if os.path.exists(os.path.join(OUT, "g1.json")) else {}
    out[key] = dict(per_crop=res, pass_=passed)
    save(out, "g1.json")
    log(f"{key}: pass {passed} {json.dumps(res)}")

def load_clip(prod, var, w):
    z = np.load(wd(f"{INDEX}_{prod}_{var}_m{w:02d}.npz"))
    return z["z"].reshape(NM, -1), z

CAL = np.tile(np.arange(12), GRID_Y1 - GRID_Y0 + 1)
YR = np.repeat(np.arange(GRID_Y0, GRID_Y1 + 1), 12)

def g3_check(Z, cells):
    base = (YR >= 1991) & (YR <= 2020)
    M = np.array([[np.nanmean(Z[base & (CAL == m), k]) for m in range(12)] for k in cells])
    return M

def stage_g3():
    rng = np.random.default_rng(SEED_CHECK)
    out = {}
    with np.errstate(all="ignore"):
        for (prod, var) in (("cci", "sm"), ("gleam", "SMs"), ("gleam", "SMrz")):
            Z3, _ = load_clip(prod, var, 3)
            land = np.where(np.isfinite(Z3[(YR >= 1991) & (YR <= 2020)]).sum(0) >= 240)[0]
            cells = np.sort(rng.choice(land, N_CELLS_CHECK, replace=False))
            res = {}
            for w in WINDOWS:
                Z, _ = load_clip(prod, var, w)
                M = g3_check(Z, cells)
                res[f"m{w:02d}"] = dict(max_abs_cell_month=float(np.nanmax(np.abs(M))), n_cell_months_over=int((np.abs(M) > G3_TOL).sum()),
                                        n_cell_months=int(np.isfinite(M).sum()), mean200_max_abs=float(np.nanmax(np.abs(np.nanmean(M, 0)))),
                                        pass_=bool(np.nanmax(np.abs(M)) <= G3_TOL))

            Zp = Z3[:, cells] + G3_PLANT_AMP * np.cos(2 * np.pi * CAL / 12)[:, None]
            Mp = g3_check(Zp, np.arange(len(cells)))
            res["plant_unconditioned"] = dict(max_abs_cell_month=float(np.nanmax(np.abs(Mp))), fires=bool(np.nanmax(np.abs(Mp)) > G3_TOL))
            out[f"{prod}_{var}"] = res
            log(f"G3 {prod} {var}: {res}")
    out["pass_"] = all(v[k]["pass_"] for v in out.values() if isinstance(v, dict) for k in v if k.startswith("m"))
    out["plants_fire"] = all(v["plant_unconditioned"]["fires"] for v in out.values() if isinstance(v, dict))
    save(out, "g3.json")
    stage_lagcheck()

def stage_lagcheck():
    import netCDF4
    with netCDF4.Dataset(wd(E5_M03)) as d:
        E = np.ma.filled(d["index"][(GRID_Y0 - 1950) * 12:(W1 - 1950 + 1) * 12].astype(np.float32), np.nan).reshape(-1, 261 * 590)
    elat, elon = grid_coords("era5")
    rng = np.random.default_rng(SEED_CHECK + 1)
    nmw = (W1 - GRID_Y0 + 1) * 12
    out = {}
    for (prod, var) in (("cci", "sm"), ("gleam", "SMs"), ("gleam", "SMrz")):
        Z, z = load_clip(prod, var, 3); Z = Z[:nmw]
        lat, lon = z["lat"], z["lon"]
        ok = np.where(np.isfinite(Z).sum(0) >= 200)[0]
        cells = rng.choice(ok, 500, replace=False)
        r_, c_ = cells // len(lon), cells % len(lon)
        er = np.rint((49.9 - lat[r_]) / 0.1).astype(int); ec = np.rint((lon[c_] + 125.3) / 0.1).astype(int)
        good = (er >= 0) & (er < 261) & (ec >= 0) & (ec < 590)
        Ec = E[:, er[good] * 590 + ec[good]]; Zc = Z[:, cells[good]]
        def med(Zc, L):
            a = Zc[max(0, L):nmw + min(0, L)]; b = Ec[max(0, -L):nmw - max(0, L)]
            r, n = BS.corr_rows(a.T.astype(float), b.T.astype(float))
            return float(np.nanmedian(r))
        real = {L: med(Zc, L) for L in LAGS}
        Zs = np.full_like(Zc, np.nan); Zs[1:] = Zc[:-1]
        pl = {L: med(Zs, L) for L in LAGS}
        out[f"{prod}_{var}"] = dict(median_r_by_lag={str(k): v for k, v in real.items()}, argmax=int(max(real, key=real.get)),
                                    plant_argmax=int(max(pl, key=pl.get)), pass_=max(real, key=real.get) == 0,
                                    plant_fires=max(pl, key=pl.get) != 0, n_cells=int(good.sum()))
    out["pass_"] = all(v["pass_"] for v in out.values() if isinstance(v, dict))
    out["plants_fire"] = all(v["plant_fires"] for v in out.values() if isinstance(v, dict))
    save(out, "lagcheck.json")
    log(f"lagcheck {out}")

def stage_county():
    import pandas as pd
    evm = county_set()
    years = np.arange(W0, W1 + 1)
    panel = pd.read_parquet(wd("county_panel_r2.parquet"),
                            columns=["FIPS", "State_FIPS", "crop", "year", "Yield", "yield_anomaly"] +
                            [PANEL_COL[s].format(w=w) for s in PANEL_COL for w in WINDOWS])
    panel = panel[(panel.year >= W0) & (panel.year <= W1)]
    arr = {}
    for c in CROPS:
        fp = evm[c].index.values
        p = panel[panel.crop == c]
        ri, ti = np.searchsorted(fp, p.FIPS.values), p.year.values - W0
        assert (fp[ri] == p.FIPS.values).all()
        for col in ["yield_anomaly", "Yield"]:
            a = np.full((len(fp), NYW), np.nan); a[ri, ti] = p[col].values; arr[(c, col)] = a
        for s in PANEL_COL:
            for w in WINDOWS:
                a = np.full((len(fp), NYW), np.nan); a[ri, ti] = p[PANEL_COL[s].format(w=w)].values; arr[(c, s, w)] = a
    cover = {}
    for s, (prod, var) in GRID_SERIES.items():
        A, fips = load_A(prod)
        for w in WINDOWS:
            X, _ = load_clip(prod, var, w)
            for c in CROPS:
                V0, V1 = county_values(prod, A, fips, c, years, X, lambda y: (y - GRID_Y0) * 12, evm[c])
                arr[(c, s, w)] = V1.astype(np.float64)
                cover[f"{s}.{c}.m{w:02d}"] = dict(n_finite_no_rule=int(np.isfinite(V0).sum()), n_finite_rule=int(np.isfinite(V1).sum()))
            log(f"county {s} m{w:02d}")
    np.savez_compressed(wd("county_arrays.npz"), **{"|".join(map(str, k)): v for k, v in arr.items()},
                        **{f"fips|{c}": evm[c].index.values for c in CROPS})
    h = to_nas(wd("county_arrays.npz"))
    save(dict(coverage_rule=cover, sha256=h), "county_index_summary.json")

def load_arrays():
    z = np.load(wd("county_arrays.npz"))
    arr = {}
    for k in z.files:
        parts = k.split("|")
        if parts[0] == "fips":
            arr[("fips", parts[1])] = z[k]
        elif len(parts) == 2:
            arr[(parts[0], parts[1])] = z[k]
        else:
            arr[(parts[0], parts[1], int(parts[2]))] = z[k]
    return arr

def common_mask(arr, c, w):
    m = np.isfinite(arr[(c, "yield_anomaly")])
    for s in SERIES:
        m &= np.isfinite(arr[(c, s, w)])
    return m

def sample_hash(arr, c, s, w, mask):
    X = np.where(mask, arr[(c, s, w)], np.nan)
    f = arr[("fips", c)]
    ii, jj = np.nonzero(np.isfinite(X) & np.isfinite(arr[(c, "yield_anomaly")]))
    return hashlib.sha256(np.stack([f[ii], jj + W0]).astype(np.int64).tobytes()).hexdigest()[:16]

def samples(arr):
    S = {}
    for c in CROPS:
        for w in WINDOWS:
            m = common_mask(arr, c, w)
            keep = m.sum(1) >= MIN_JOINT
            S[(c, w)] = m & keep[:, None]
    return S

def stage_sample():
    t = strata_table()
    arr = load_arrays()
    S = samples(arr)
    out = {}
    for c in CROPS:
        f = arr[("fips", c)]
        m = S[(c, 3)]; cnt = m.any(1)
        st = f // 1000
        hashes = {s: sample_hash(arr, c, s, 3, m) for s in SERIES}

        X = arr[(c, "cci", 3)].copy(); i, j = np.argwhere(m)[0]; arr2 = dict(arr); X[i, j] = np.nan; arr2[(c, "cci", 3)] = X
        h_pl = sample_hash(arr2, c, "cci", 3, m)
        e5_only = np.isfinite(arr[(c, "yield_anomaly")]) & np.isfinite(arr[(c, REF, 3)])
        n_e5 = int((e5_only.sum(1) >= MIN_JOINT).sum())
        q = t[t.crop == c]
        out[c] = dict(n_counties=int(cnt.sum()), n_states=int(np.unique(st[cnt]).size), n_county_years=int(m.sum()),
                      county_set_counties=int(len(f)), county_set_states=int(q.State_FIPS.nunique()),
                      share_of_county_set=float(cnt.sum() / len(f)),
                      descriptive=bool(np.unique(st[cnt]).size < CROP_MIN_STATES or cnt.sum() < ATTRITION_SHARE * len(f)),
                      e5_only_counties=n_e5,
                      ts={f"m{w:02d}": dict(n_counties=int(S[(c, w)].any(1).sum()), n_county_years=int(S[(c, w)].sum())) for w in WINDOWS},
                      G4_hashes=hashes, G4_pass=len(set(hashes.values())) == 1, G4_plant_fires=h_pl != hashes["cci"],
                      first_year_finite={s: int(W0 + np.argmax(np.isfinite(arr[(c, s, 3)]).any(0))) for s in SERIES},
                      county_years_finite={s: int(np.isfinite(arr[(c, s, 3)]).sum()) for s in SERIES})
    out["G4_pass"] = all(out[c]["G4_pass"] for c in CROPS); out["G4_plants_fire"] = all(out[c]["G4_plant_fires"] for c in CROPS)
    save(out, "sample.json")
    log(json.dumps(out)[:2000])

def stratum_masks(t, c, fips):
    q = t[t.crop == c].set_index("FIPS").reindex(fips)
    M = {"all": np.ones(len(fips), bool)}
    for r in REGIONS:
        M[REGION_SLUG[r]] = (q.region == r).values
    for k in ("arid_semiarid", "dry_subhumid", "humid"):
        M[k] = (q.arid == k).values
    for k in ("rainfed", "irrigated"):
        M[k] = (q.irrigated_class == k).values
    return M

STRATA = ["all", "ts_m01", "ts_m06"] + [REGION_SLUG[r] for r in REGIONS] + ["arid_semiarid", "dry_subhumid", "humid", "rainfed", "irrigated"]

def contrast_of(stratum):
    if stratum.startswith("ts_"):
        return "m03"
    if stratum in REGION_SLUG.values():
        return "complement"
    if stratum in ("arid_semiarid", "dry_subhumid"):
        return "humid"
    if stratum == "irrigated":
        return "rainfed"
    return None

class Boot:
    def __init__(self, U, cnt, states):
        self.M = BS.mult(U, cnt, states)

    def mean(self, v, mask):
        return BS.boot_mean(np.where(mask, v, np.nan), self.M)

def interval(b):
    return BS.ci(b), int((~np.isfinite(b)).sum())

def tri(ci_, d):
    if ci_[0] is None:
        return "none"
    if ci_[0] > 0 or ci_[1] < 0:
        return "filled_up" if d > 0 else "filled_down"
    return ("open_up" if d > 0 else "open_down") if abs(d) >= OPEN_TRI else "none"

def agree_mark(ci_):
    if ci_[0] is None:
        return "none"
    if ci_[0] >= -EQUIV and ci_[1] <= EQUIV:
        return "agree"
    if ci_[0] > 0 or ci_[1] < 0:
        return "depart"
    return "none"

def fill_class(v):
    return int(np.searchsorted(FILL_BREAKS, v, side="right")) if np.isfinite(v) else -1

def reading(e2_ci, ref_ci, d, d_ci):
    if e2_ci[0] is not None and e2_ci[0] > 0 and agree_mark(d_ci) == "agree":
        return "holds across products"
    if e2_ci[0] is not None and e2_ci[0] > 0 and (d_ci[0] > 0 or d_ci[1] < 0):
        return "holds, stronger" if d > 0 else "holds, weaker"
    if e2_ci[0] is not None and e2_ci[0] <= 0 <= e2_ci[1] and ref_ci[0] > 0:
        return "product-dependent"
    return "not significant between products"

def crop_stats(arr, S, t, c, U, cnt, shuffle=False, add_ref=None):
    fips = arr[("fips", c)]; st = fips // 1000
    B = Boot(U, cnt, st)
    M = stratum_masks(t, c, fips)
    Y = arr[(c, "yield_anomaly")]
    r, n, p, rho, sig = {}, {}, {}, {}, {}
    for w in WINDOWS:
        m = S[(c, w)]
        for s in SERIES:
            X = np.where(m, arr[(c, s, w)], np.nan)
            if shuffle and s == "cci":
                rng = np.random.default_rng(BS.SEED + 7)
                X = X.copy()
                for i in range(len(X)):
                    j = np.nonzero(m[i])[0]
                    X[i, j] = rng.permutation(X[i, j])
            rr, nn, pp, rh = BS.family_stats(X, np.where(m, Y, np.nan))
            if add_ref is not None and s == add_ref[0] and w == 3:
                rr = r[(REF, 3)] + add_ref[1]
            r[(s, w)], n[(s, w)], p[(s, w)], rho[(s, w)] = rr, nn, pp, rh
            sig[(s, w)] = BS.bh(pp)
    inS = {w: np.isfinite(r[(REF, w)]) for w in WINDOWS}
    cells = {}
    for stg in STRATA:
        w = int(stg[-2:]) if stg.startswith("ts_") else 3
        base = M["all"] if stg.startswith("ts_") else M[stg]
        cm = base & inS[w] & (inS[3] if stg.startswith("ts_") else True)
        nst = int(np.unique(st[cm]).size); nco = int(cm.sum())
        resolved = nco >= RES_MIN_COUNTIES and nst >= RES_MIN_STATES
        cell = dict(n=nco, n_states=nst, resolved=resolved, grey=nco < GREY_MIN, series={})
        bref = B.mean(r[(REF, w)], cm)
        for s in SERIES:
            b = B.mean(r[(s, w)], cm)
            ci_, nn_ = interval(b)
            v = float(np.nanmean(r[(s, w)][cm])) if nco else float("nan")
            e = dict(mean=v, ci=ci_, nan_draws=nn_, fill=fill_class(v),
                     mean_rho=float(np.nanmean(rho[(s, w)][cm])) if nco else float("nan"))
            if s != REF:
                d = r[(s, w)] - r[(REF, w)]
                bd = B.mean(d, cm)
                dci, dn = interval(bd)
                dv = float(np.nanmean(d[cm])) if nco else float("nan")
                e.update(diff=dv, diff_ci=dci, diff_nan_draws=dn, diff_tri=tri(dci, dv), agree=agree_mark(dci) if resolved else "none")
            cell["series"][s] = e
        cref = contrast_of(stg)
        if cref is not None:
            if cref == "m03":
                other = cm; bo = B.mean(r[(REF, 3)], other); vo = float(np.nanmean(r[(REF, 3)][other]))
                d = r[(REF, w)] - r[(REF, 3)]; bd = B.mean(d, cm); dv = float(np.nanmean(d[cm]))
            else:
                other = (~M[stg] if cref == "complement" else M[cref]) & inS[3]
                bd = B.mean(r[(REF, 3)], cm) - B.mean(r[(REF, 3)], other)
                dv = float(np.nanmean(r[(REF, 3)][cm]) - np.nanmean(r[(REF, 3)][other])) if nco and other.any() else float("nan")
            dci, dn = interval(bd)
            cell["strat"] = dict(reference=cref, diff=dv, ci=dci, nan_draws=dn, tri=tri(dci, dv))
        if stg != "all":
            cell["n_agree"] = sum(cell["series"][s]["agree"] == "agree" for s in COMPARISON) if resolved else 0
            cell["n_depart"] = sum(cell["series"][s]["agree"] == "depart" for s in COMPARISON) if resolved else 0
        cells[stg] = cell

    allm = M["all"] & inS[3]
    contrasts = {}
    for name, (a, bname) in {"irr_minus_rf": ("irrigated", "rainfed"), "arid_minus_humid": ("arid_semiarid", "humid")}.items():
        ma, mb = M[a] & allm, M[bname] & allm
        for s in SERIES:
            b = B.mean(r[(s, 3)], ma) - B.mean(r[(s, 3)], mb)
            v = float(np.nanmean(r[(s, 3)][ma]) - np.nanmean(r[(s, 3)][mb])) if ma.any() and mb.any() else float("nan")
            ci_, nn_ = interval(b)
            contrasts[f"{name}.{s}"] = dict(mean=v, ci=ci_, nan_draws=nn_, n_a=int(ma.sum()), n_b=int(mb.sum()))

    fdr = {s: float(100 * sig[(s, 3)][inS[3]].mean()) for s in SERIES}
    unc = {s: float(100 * (p[(s, 3)][inS[3]] < 0.05).mean()) for s in SERIES}
    m3 = S[(c, 3)]
    idx = {}
    for s in SERIES:
        if s == REF:
            continue
        rr, _ = BS.corr_rows(np.where(m3, arr[(c, s, 3)], np.nan), np.where(m3, arr[(c, REF, 3)], np.nan))
        rr = np.where(inS[3], rr, np.nan)
        idx[s] = dict(median=float(np.nanmedian(rr)), per_county=rr,
                      by_arid={k: float(np.nanmean(rr[M[k] & inS[3]])) if (M[k] & inS[3]).any() else float("nan")
                               for k in ("arid_semiarid", "dry_subhumid", "humid")})
    mc = sum(((r[(s, 3)] > 0) & sig[(s, 3)]).astype(int) for s in SURFACE)
    mapcls = np.where(inS[3], mc, -1)
    share = {k: float(100 * (mapcls[inS[3]] == k).mean()) for k in range(4)}
    per_county = dict(fips=fips, mapclass=mapcls, **{f"r|{s}|m{w:02d}": r[(s, w)] for s in SERIES for w in WINDOWS},
                      **{f"bh|{s}|m03": sig[(s, 3)] for s in SERIES}, **{f"idx|{s}": idx[s]["per_county"] for s in idx})
    for s in idx:
        idx[s].pop("per_county")
    return dict(cells=cells, contrasts=contrasts, fdr=fdr, uncorrected=unc, idxcorr=idx, map_share=share), per_county

def stage_stats():
    import pandas as pd
    t = strata_table()
    arr = load_arrays()
    S = samples(arr)
    sm = load("sample.json")
    statesets = [set(arr[("fips", c)] // 1000) for c in CROPS]
    U, cnt = BS.state_draws(statesets)
    res, plants = {}, {}
    pcs = []
    for c in CROPS:
        out, pc = crop_stats(arr, S, t, c, U, cnt)
        desc = sm[c]["descriptive"]
        out["descriptive"] = desc
        ref = out["cells"]["all"]["series"][REF]
        out["reading"] = {}
        for s in ("cci", "gleam_sms"):
            e = out["cells"]["all"]["series"][s]
            out["reading"][s] = "descriptive" if desc else reading(e["ci"], ref["ci"], e["diff"], e["diff_ci"])
        if desc:
            for cell in out["cells"].values():
                for e in cell["series"].values():
                    if "diff_tri" in e:
                        e["diff_tri"] = e["diff_tri"].replace("filled", "open") if e["diff_tri"].startswith("filled") else e["diff_tri"]
                if "strat" in cell and cell["strat"]["tri"].startswith("filled"):
                    cell["strat"]["tri"] = cell["strat"]["tri"].replace("filled", "open")

        fips = arr[("fips", c)]
        m = np.isfinite(arr[(c, "yield_anomaly")]) & np.isfinite(arr[(c, REF, 3)])
        rr, nn, _, _ = BS.family_stats(np.where(m, arr[(c, REF, 3)], np.nan), np.where(m, arr[(c, "yield_anomaly")], np.nan))
        B = Boot(U, cnt, fips // 1000)
        out["g9"] = dict(e5_only_mean=float(np.nanmean(rr)), e5_only_ci=BS.ci(B.mean(rr, np.isfinite(rr))), e5_only_n=int(np.isfinite(rr).sum()),
                         common_mean=ref["mean"], common_ci=ref["ci"], common_n=out["cells"]["all"]["n"])
        res[c] = out
        pcs.append(pd.DataFrame({k: v for k, v in pc.items()}).assign(crop=c))

        o7, _ = crop_stats(arr, S, t, c, U, cnt, add_ref=("e5esmi_l0_28", 0.05))
        e = o7["cells"]["all"]["series"]["e5esmi_l0_28"]
        plants[f"G7.{c}"] = dict(tri=e["diff_tri"], diff=e["diff"], ci=e["diff_ci"], n_states=out["cells"]["all"]["n_states"])

        o10, _ = crop_stats(arr, S, t, c, U, cnt, shuffle=True)
        e = o10["cells"]["all"]["series"]["cci"]
        plants[f"G10.{c}"] = dict(mean=e["mean"], ci=e["ci"], fdr=o10["fdr"]["cci"], uncorrected=o10["uncorrected"]["cci"])
        log(f"stats {c}: reading {out['reading']}")
    g7 = all(v["tri"].startswith("filled") for k, v in plants.items() if k.startswith("G7") and v["n_states"] >= CROP_MIN_STATES)
    unc = float(np.mean([v["uncorrected"] for k, v in plants.items() if k.startswith("G10")]))
    bhs = float(np.mean([v["fdr"] for k, v in plants.items() if k.startswith("G10")]))
    g10 = BS.pass_fdr_shuffle(unc, bhs) and all(v["ci"][0] <= 0 <= v["ci"][1] for k, v in plants.items() if k.startswith("G10"))
    plants["G7_pass"], plants["G10_pass"], plants["G10_pooled"] = g7, bool(g10), dict(uncorrected=unc, bh=bhs)
    save(res, "stats.json"); save(plants, "controls.json")
    df = pd.concat(pcs, ignore_index=True)
    df.to_csv(os.path.join(OUT, "per_county.csv.gz"), index=False, compression="gzip")
    log(f"G7 {g7} G10 {g10} ({unc:.2f}, {bhs:.2f})")

def lin_detrend(A):
    tt = np.arange(A.shape[1], dtype=float)[None, :]
    ok = np.isfinite(A); n = ok.sum(1)
    st, stt = (tt * ok).sum(1), (tt * tt * ok).sum(1)
    sy, sty = np.where(ok, A, 0).sum(1), np.where(ok, A * tt, 0).sum(1)
    with np.errstate(all="ignore"):
        b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
    out = A - (b0[:, None] + b1[:, None] * tt)
    return np.where((n >= 3)[:, None], out, np.nan)

def stage_g6():
    arr = load_arrays(); S = samples(arr)
    held = load("stats.json")
    out = {}
    for c in CROPS:
        m = S[(c, 3)]
        Yd = lin_detrend(np.where(m, arr[(c, "Yield")], np.nan))
        for s in SERIES:
            Xd = lin_detrend(np.where(m, arr[(c, s, 3)], np.nan))
            rr, _, _, _ = BS.family_stats(Xd, Yd)
            v = float(np.nanmean(rr)); h = held[c]["cells"]["all"]["series"][s]["mean"]
            out[f"{s}.{c}"] = dict(window_detrended_mean=v, held_mean=h, change=v - h)
    out["max_abs_change"] = float(max(abs(v["change"]) for v in out.values() if isinstance(v, dict)))
    out["legend_statement_needed"] = out["max_abs_change"] > G6_STATE
    save(out, "g6.json")
    log(f"G6: max change {out['max_abs_change']:.4f}")

E5_M03 = BP.BOX.format(L="swvl1", w=3)
COPYIN = {"county_panel_r2.parquet": BP.PANEL_OUT, E5_M03: BP.INDEX_DIR}
NAS_OUT = os.environ.get("CH1_MULTI_DATASET_OUT", NAS1 + "/multi_dataset/" + BP.INDEX_VERSION)
WD = os.environ.get("CH1_MULTI_DATASET_WD", WD)
CROPAT_LOCAL = WD + "/cropat"

if __name__ == "__main__":
    st = sys.argv[1]
    args = sys.argv[2:]
    if st == "counts": stage_counts()
    elif st == "copyin": stage_copyin()
    elif st == "clip": stage_clip(args[0], args[1], int(args[2]), int(args[3]) if len(args) > 3 else None)
    elif st == "grids": stage_grids()
    elif st == "cropfrac": stage_cropfrac(int(args[0]), int(args[1]))
    elif st == "g1": stage_g1(plant="--plant" in args)
    elif st == "g3": stage_g3()
    elif st == "lagcheck": stage_lagcheck()
    elif st == "county": stage_county()
    elif st == "sample": stage_sample()
    elif st == "stats": stage_stats()
    elif st == "g6": stage_g6()
    else: raise SystemExit(f"unknown stage {st}")
