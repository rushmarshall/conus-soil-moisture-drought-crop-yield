
"""County panel: the ESMI files read onto the analysis box with the domain mask (finite cells whose centre lies in a CONUS county), county weights, crop fractions, the crop-weighted county ESMI, evaluation months, irrigated shares and the joined county-year panel.
Stages, in order: clip_esmi, weights, cropfrac, county_index, calendar, irrigation, panel, numbers. CH1_INDEX_DIR holds the clipped ESMI files; CH1_DEEP_ESMI=0 leaves out the 7-28 and 28-100 cm layers.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys, json, time, hashlib, shutil, glob
import numpy as np

B1_NAS = WORK + "/index"
NAS_OUT = WORK + "/panel"
CROPAT = SOURCE + "/cropat_us"
COUNTIES = SOURCE + "/census_counties/cb_2022_us_county_500k.shp"
YIELDS = WORK + "/yields/yield_panel_clean.csv.gz"
GGCMI = SOURCE + "/ggcmi_calendar/ggcmi-crop-calendar-phase3_2015soc_{c}_{irr}.nc"
MIRCA = SOURCE + "/mirca_os/Annual Harvested Area Grids/{y}/5-arcminute"
ROW0, NROW, COL0, NCOL, NT = 401, 261, 546, 590, 900
Y0, Y1 = 1950, 2021
WINDOWS = (1, 3, 6)

INDEX = "esmi"
DEEP_ESMI = os.environ.get("CH1_DEEP_ESMI", "1") != "0"
ESMI_DIR = SOURCE + "/esmi"
ESMI_FILES = {"swvl1": "ERA5-Land/ESMI/ESSMI_swvl1_m{w:02d}_1950_2025_SJ.nc",
            "swvl2": "ERA5-Land/ESMI/ESSMI_swvl2_m{w:02d}_1950_2025_SJ.nc",
            "swvl3": "ERA5-Land/ESMI/ESSMI_swvl3_m{w:02d}_1950_2025_SJ.nc",
            "l0028": "ERA5-Land_0to28cm_CONUS/ESMI/ESSMI_sm0to28cm_m{w:02d}_1950_2025_SJ.nc"}
ESMI_VAR = "essmi_{w:02d}m"
BOX = "ESSMI_{L}_m{w:02d}_1950_2024_SJ_box.nc"
MASK = "ESSMI_swvl1_m01_1950_2024_SJ_domain.nc"
INDEX_LAYERS = ("swvl1", "l0028") + (("swvl2", "swvl3") if DEEP_ESMI else ())
BOX_WINDOWS = {"swvl1": (1, 3, 6, 9, 12)}
SERIES = {}
for _w in WINDOWS:
    for _L in INDEX_LAYERS:
        SERIES[f"{INDEX}_{_L}_m{_w:02d}"] = ("box", BOX.format(L=_L, w=_w), "index")

DATASET_CHECK_R_MIN, DATASET_CHECK_MAD_MAX, DATASET_CHECK_MIN_PAIRS = 0.9999, 0.01, 800
DATASET_CHECK_PLANT_CONST, DATASET_CHECK_PLANT_ROLL = 0.02, 1
CROPS = {
    "corn": (1, "mai", "Maize"), "soybean": (2, "soy", "Soybeans"), "winter_wheat": (3, "wwh", "Wheat"),
    "cotton": (6, "cot", "Cotton"), "sorghum": (7, "sor", "Sorghum")}
ALBERS = "+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +x_0=0 +y_0=0 +datum=NAD83 +units=m +no_defs"
EDGE_PTS = 11
NON_CONUS_STATEFP = {"02", "15", "60", "66", "69", "72", "78"}
ANCHOR_OFFSET_DAYS = 30
NEAREST_MAX_DEG = 1.0
CAL_WEIGHT = "mean crop fraction 1950-2021 times polygon area"
MIN_YIELD_YEARS = 40
MIN_DETREND = 10
IRR_CLASS_MIN = 0.25
IRR_SHARE = "sum over years of irrigated ha / sum over years of irrigated plus rainfed ha (ratio of the 4-year means)"
MIRCA_YEARS = (2000, 2005, 2010, 2015)
TOL_W = dict(norm_sum_abs=1e-9, cover_lo=0.995, cover_hi=1.005, indep_abs=1e-4, bbox_min_diff=1e-3)
EIGHT_POINTS = {
    "Iowa": (42.0, -93.5), "Illinois": (40.5, -89.0), "Nebraska": (41.0, -97.0), "Indiana": (40.0, -86.0),
    "Minnesota": (44.0, -94.5), "Ohio": (40.5, -83.0), "Kansas": (38.5, -95.5), "Delta": (33.5, -90.7)}
R2M4_ANCHOR_MONTHS = {
    "corn": ["Aug", "Sep", "Sep", "Sep", "Sep", "Sep", "Aug", "Jul"],
    "soybean": ["Aug", "Aug", "Aug", "Aug", "Aug", "Sep", "Aug", "Aug"],
    "winter_wheat": [("May", "Jun")] * 8,
    "sorghum": [("Sep", "Oct")] * 7 + ["Aug"],
    "cotton": {"Kansas": "Sep", "Delta": "Sep"}}
SORGHUM_STATES = {"48": "Texas", "40": "Oklahoma", "31": "Nebraska", "46": "South Dakota"}
N_WORKERS = min(20, os.cpu_count() or 1)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results", "panel")
SCRATCH = (WORK + "/scratch/panel")
LAT = np.round(49.9 - 0.1 * np.arange(NROW), 1)
LON = np.round(-125.3 + 0.1 * np.arange(NCOL), 1)
NCELL = NROW * NCOL
YEARS = np.arange(Y0, Y1 + 1)
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_START = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)

def sha256(path, bs=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()

def to_nas(local, name, out=None):
    os.makedirs(out := out or NAS_OUT, exist_ok=True)
    h = sha256(local)
    dst = os.path.join(out, name)
    shutil.copyfile(local, dst)
    assert sha256(dst) == h, f"work folder read-back mismatch for {name}"
    with open(os.path.join(out, "SHA256SUMS.txt"), "a") as f:
        f.write(f"{h}  {name}\n")
    return dst, h

def save_json(obj, name):
    os.makedirs(RESULTS, exist_ok=True)
    p = os.path.join(RESULTS, name)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return p

def month_of_doy(d):
    d = ((np.asarray(d, float) - 1) % 365) + 1
    return np.searchsorted(MONTH_START, d, side="left").clip(1, 12)

def wmedian(v, w):
    o = np.argsort(v, kind="stable"); v, w = v[o], w[o]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, 0.5 * c[-1])])

def _read_rows(args):
    fn, var, r0, r1 = args
    import netCDF4
    with netCDF4.Dataset(fn) as d:
        a = d[var][ROW0 + r0:ROW0 + r1, COL0:COL0 + NCOL, :NT]
    return r0, np.ma.filled(a.astype(np.float32), np.nan)

def clip_name(name):
    return f"DATASET_{name}_1950_2024.nc"

def load_series(name):
    import netCDF4
    src, rel, var = SERIES[name]
    assert src == "box", (name, src)
    fn = os.path.join(INDEX_DIR, rel)
    with netCDF4.Dataset(fn) as d:
        v = var
        assert np.abs(d["lat"][:] - LAT).max() < 1e-6 and np.abs(d["lon"][:] - LON).max() < 1e-6
        a = np.ma.filled(d[v][:].astype(np.float32), np.nan)
    assert a.shape == (NT, NROW, NCOL), a.shape
    return a.reshape(NT, NCELL)

def load_esmi(fn, var):
    import netCDF4
    with netCDF4.Dataset(fn) as d:
        v = d[var]
        assert sorted(v.dimensions) == ["lat", "lon", "time"], (fn, v.dimensions)
        lat = np.asarray(d["lat"][:], float); lon = np.asarray(d["lon"][:], float)
        t = d["time"]
        t0 = netCDF4.num2date(t[0], t.units, getattr(t, "calendar", "standard"))
        assert (t0.year, t0.month) == (1950, 1) and len(t) >= NT, (fn, t0, len(t))
        R = np.array([int(np.argmin(np.abs(lat - a))) for a in LAT]); C = np.array([int(np.argmin(np.abs(lon - b))) for b in LON])
        assert np.abs(lat[R] - LAT).max() < 1e-3 and np.abs(lon[C] - LON).max() < 1e-3, fn
        assert (np.abs(np.diff(R)) == 1).all() and len(set(np.diff(R))) == 1 and (np.diff(C) == 1).all(), fn
        sl = {"lat": slice(R.min(), R.max() + 1), "lon": slice(C.min(), C.max() + 1), "time": slice(0, NT)}
        a = np.ma.filled(v[tuple(sl[x] for x in v.dimensions)].astype(np.float32), np.nan)
        a = np.transpose(a, [v.dimensions.index("time"), v.dimensions.index("lat"), v.dimensions.index("lon")])
    if R[0] > R[-1]:
        a = a[:, ::-1]
    assert a.shape == (NT, NROW, NCOL), a.shape
    return np.ascontiguousarray(a).reshape(NT, NCELL)

def stage_clip_esmi():
    import netCDF4
    out = {}
    os.makedirs(SCRATCH, exist_ok=True)
    for L in INDEX_LAYERS:
        for w in BOX_WINDOWS.get(L, WINDOWS):
            name = BOX.format(L=L, w=w)
            assert not os.path.exists(os.path.join(INDEX_DIR, name)), f"{INDEX_DIR} already holds {name}"
            src = os.path.join(ESMI_DIR, ESMI_FILES[L].format(w=w))
            Z = load_esmi(src, ESMI_VAR.format(w=w)).reshape(NT, NROW, NCOL)
            local = os.path.join(SCRATCH, name)
            with netCDF4.Dataset(local, "w") as d:
                d.createDimension("time", NT); d.createDimension("lat", NROW); d.createDimension("lon", NCOL)
                d.createVariable("time", "i4", ("time",))[:] = np.arange(NT)
                d["time"].units = "months since 1950-01-01"
                d.createVariable("lat", "f8", ("lat",))[:] = LAT
                d.createVariable("lon", "f8", ("lon",))[:] = LON
                v = d.createVariable("index", "f4", ("time", "lat", "lon"), zlib=True, fill_value=np.float32(np.nan))
                v[:] = Z
                v.source = src; v.source_variable = ESMI_VAR.format(w=w)
                d.note = "box (rows of lat 49.9 to 23.9, lon -125.3 to -66.4) selected by coordinate name; months 0-899"
                d.builder = "code/county_panel.py clip_esmi"; d.author = "the authors"
            _, h = to_nas(local, name, INDEX_DIR)
            out[name] = dict(sha256=h, source=src, n_finite=int(np.isfinite(Z).sum()),
                             months_lost_1950=int((~np.isfinite(Z[:12].reshape(12, -1)).any(1)).sum()))
            os.remove(local); log(f"clip_esmi {name}")
            if (L, w) == ("swvl1", 1):
                land = conus_cell_mask().reshape(NROW, NCOL)
                dom = np.isfinite(Z).any(0) & land
                local = os.path.join(SCRATCH, MASK)
                with netCDF4.Dataset(local, "w") as d:
                    d.createDimension("lat", NROW); d.createDimension("lon", NCOL)
                    d.createVariable("lat", "f8", ("lat",))[:] = LAT
                    d.createVariable("lon", "f8", ("lon",))[:] = LON
                    d.createVariable("domain", "i1", ("lat", "lon"))[:] = dom.astype(np.int8)
                    d.n_cells = int(dom.sum()); d.source = src; d.land_polygon = COUNTIES
                    d.note = ("cells of the box with a finite value in any month 1950-01 to 2024-12 whose centre lies in the "
                              "contiguous-US land polygon (dissolved cb_2022 counties) (rulings 1 and 1b)")
                    d.builder = "code/county_panel.py clip_esmi"; d.author = "the authors"
                _, hm = to_nas(local, MASK, INDEX_DIR)
                out[MASK] = dict(sha256=hm, source=src, n_cells=int(dom.sum()), n_land_cells=int(land.sum()),
                                 n_finite_cells=int(np.isfinite(Z).any(0).sum()), land_polygon=COUNTIES); os.remove(local)
                log(f"clip_esmi {MASK}: {int(dom.sum())} cells")
    save_json(out, "clip_esmi.json")
    return out

def conus_cell_mask():
    import shapely
    g = conus_counties().to_crs(4326)
    poly = shapely.union_all(g.geometry.values)
    lo, la = np.meshgrid(LON, LAT)
    return np.asarray(shapely.contains_xy(poly, lo.ravel(), la.ravel()), bool)

def read_domain(path):
    import netCDF4
    with netCDF4.Dataset(path) as d:
        assert np.abs(d["lat"][:] - LAT).max() < 1e-6 and np.abs(d["lon"][:] - LON).max() < 1e-6
        dom = np.asarray(d["domain"][:]).astype(bool).ravel(); n = int(d.n_cells)
    assert dom.sum() == n, (path, int(dom.sum()), n)
    return dom

def baseline_domain():
    return read_domain(os.path.join(INDEX_DIR, MASK))

def percell_r_mad(X, Y):
    ok = np.isfinite(X) & np.isfinite(Y)
    n = ok.sum(0)
    Xz = np.where(ok, X, 0.0).astype(np.float64); Yz = np.where(ok, Y, 0.0).astype(np.float64)
    mx = Xz.sum(0) / np.maximum(n, 1); my = Yz.sum(0) / np.maximum(n, 1)
    dx = np.where(ok, Xz - mx, 0.0); dy = np.where(ok, Yz - my, 0.0)
    r = (dx * dy).sum(0) / np.sqrt((dx * dx).sum(0) * (dy * dy).sum(0))
    ad = np.where(ok, np.abs(Xz - Yz), 0.0)
    return r, n, ad.sum(0) / np.maximum(n, 1), ad.sum(), ok.sum()

def dataset_check_gate(X, Y):
    r, n, mad_cell, adsum, nok = percell_r_mad(X, Y)
    enough = n >= DATASET_CHECK_MIN_PAIRS
    mad = float(adsum / nok)
    res = dict(n_cells=int(X.shape[1]), n_cells_enough_pairs=int(enough.sum()),
               r_min=float(np.nanmin(np.where(enough, r, np.nan))), n_cells_r_below=int((enough & ~(r >= DATASET_CHECK_R_MIN)).sum()),
               mad_domain=mad, pass_=bool(enough.any() and (r[enough] >= DATASET_CHECK_R_MIN).all() and mad <= DATASET_CHECK_MAD_MAX))
    return res, r, mad_cell, n

def conus_counties(path=COUNTIES, key="GEOID"):
    import geopandas as gpd
    g = gpd.read_file(path)
    if "STATEFP" in g:
        g = g[~g["STATEFP"].isin(NON_CONUS_STATEFP)]
    g = g.rename(columns={key: "FIPS"})[["FIPS", "geometry"]].copy()
    g["FIPS"] = g["FIPS"].astype(int)
    return g.reset_index(drop=True)

def cell_polygons(proj=True):
    import shapely
    from pyproj import Transformer
    t = np.linspace(0, 1, EDGE_PTS)
    lat_c, lon_c = np.meshgrid(LAT, LON, indexing="ij")
    s, n = lat_c.ravel() - 0.05, lat_c.ravel() + 0.05
    w, e = lon_c.ravel() - 0.05, lon_c.ravel() + 0.05
    ring_lon = np.concatenate([w[:, None] + (e - w)[:, None] * t, np.repeat(e[:, None], EDGE_PTS, 1),
                               e[:, None] - (e - w)[:, None] * t, np.repeat(w[:, None], EDGE_PTS, 1)], 1)
    ring_lat = np.concatenate([np.repeat(s[:, None], EDGE_PTS, 1), s[:, None] + (n - s)[:, None] * t,
                               np.repeat(n[:, None], EDGE_PTS, 1), n[:, None] - (n - s)[:, None] * t], 1)
    if proj:
        tr = Transformer.from_crs("EPSG:4269", ALBERS, always_xy=True)
        X, Y = tr.transform(ring_lon, ring_lat)
    else:
        X, Y = ring_lon, ring_lat
    coords = np.stack([X, Y], -1)
    return shapely.polygons(coords)

def _intersect_chunk(args):
    import shapely
    cells_sub, geoms_sub, lc, lk = args
    return shapely.area(shapely.intersection(cells_sub[lc], geoms_sub[lk]))

def stage_weights():
    import shapely, scipy.sparse as sp
    from concurrent.futures import ProcessPoolExecutor
    g = conus_counties().to_crs(ALBERS)
    geoms = shapely.make_valid(g.geometry.values)
    cells = cell_polygons()
    tree = shapely.STRtree(cells)
    kk, cc = tree.query(geoms, predicate="intersects")
    log(f"weights: {len(g)} counties, {len(kk)} candidate pairs")
    jobs, order = [], []
    for ks in np.array_split(np.arange(len(g)), N_WORKERS * 4):
        p = np.nonzero(np.isin(kk, ks))[0]
        uc, lc = np.unique(cc[p], return_inverse=True); uk, lk = np.unique(kk[p], return_inverse=True)
        jobs.append((cells[uc], geoms[uk], lc, lk)); order.append(p)
    area = np.empty(len(kk))
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for p, a in zip(order, ex.map(_intersect_chunk, jobs)):
            area[p] = a
    keep = area > 0
    A = sp.csr_matrix((area[keep] / 1e6, (kk[keep], cc[keep])), shape=(len(g), NCELL))
    cell_area = shapely.area(cells) / 1e6
    cty_area = shapely.area(geoms) / 1e6
    cen = g.geometry.centroid.to_crs("EPSG:4269")
    os.makedirs(SCRATCH, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)
    np.savez_compressed(os.path.join(RESULTS, "county_cell_weights.npz"), data=A.data, indices=A.indices, indptr=A.indptr,
                        shape=A.shape, fips=g.FIPS.values, cell_area_km2=cell_area, county_area_km2=cty_area,
                        cen_lat=cen.y.values, cen_lon=cen.x.values)
    cover = np.asarray(A.sum(1)).ravel() / cty_area
    s = dict(n_counties=len(g), n_pairs=int(keep.sum()), cover_min=float(cover.min()), cover_max=float(cover.max()),
             n_cover_outside=int(((cover < TOL_W["cover_lo"]) | (cover > TOL_W["cover_hi"])).sum()),
             counties_cover_outside=g.FIPS.values[(cover < TOL_W["cover_lo"]) | (cover > TOL_W["cover_hi"])].tolist()[:30])
    save_json(s, "weights_summary.json")
    log(f"weights: {s}")
    return s

def load_weights():
    import scipy.sparse as sp
    z = np.load(os.path.join(RESULTS, "county_cell_weights.npz"))
    A = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    return A, z

def pixel_cell_index():
    import xarray as xr
    from pyproj import Transformer
    d = xr.open_dataset(f"{CROPAT}/CropDensity_NetCDF4/CropDensity_2000.nc4")
    x, y = d.x.values, d.y.values; d.close()
    X, Y = np.meshgrid(x, y)
    tr = Transformer.from_crs(ALBERS, "EPSG:4269", always_xy=True)
    lon, lat = tr.transform(X, Y)
    r = np.rint((49.9 - lat) / 0.1).astype(np.int64); c = np.rint((lon + 125.3) / 0.1).astype(np.int64)
    ok = (r >= 0) & (r < NROW) & (c >= 0) & (c < NCOL)
    idx = np.where(ok, r * NCOL + c, -1)
    return idx.ravel(), (x, y)

def _cropfrac_year(args):
    year, idx_path = args
    import xarray as xr
    idx = np.load(idx_path)
    den = xr.open_dataset(f"{CROPAT}/CropDensity_NetCDF4/CropDensity_{year}.nc4")["crop_density"].values[0].ravel()
    typ = xr.open_dataset(f"{CROPAT}/CropType_NetCDF4/CropType_{year}.nc4")["crop_type"].values[0].ravel()
    ok = idx >= 0
    out = np.zeros((len(CROPS), NCELL), np.float64)
    for i, (code, _, _) in enumerate(CROPS.values()):
        m = ok & (typ == code) & np.isfinite(den)
        out[i] = np.bincount(idx[m], weights=den[m].astype(np.float64), minlength=NCELL)
    lost = {name: float(np.nansum(den[(~ok) & (typ == code)])) for name, (code, _, _) in CROPS.items()}
    return year, out, lost

def stage_cropfrac():
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(SCRATCH, exist_ok=True)
    idx, _ = pixel_cell_index()
    ip = os.path.join(SCRATCH, "pixel_cell_index.npy"); np.save(ip, idx)
    _, z = load_weights()
    cell_area = z["cell_area_km2"]
    F = np.zeros((len(CROPS), len(YEARS), NCELL), np.float32)
    lost_all = {}
    with ProcessPoolExecutor(min(8, N_WORKERS)) as ex:
        for year, out, lost in ex.map(_cropfrac_year, [(int(y), ip) for y in YEARS]):
            F[:, year - Y0] = (out / cell_area).astype(np.float32)
            lost_all[year] = lost
            log(f"cropfrac {year}")
    local = os.path.join(SCRATCH, "cropfrac_0p1_1950_2021.npz")
    np.savez_compressed(local, frac=F, crops=list(CROPS), years=YEARS)
    _, h = to_nas(local, "cropfrac_0p1_1950_2021.npz")
    tot = {c: [float((F[i, j] * cell_area).sum()) for j in range(len(YEARS))] for i, c in enumerate(CROPS)}
    s = dict(sha256=h, frac_max=float(F.max()), n_frac_above_1=int((F > 1).sum()),
             crop_km2_2012={c: tot[c][2012 - Y0] for c in CROPS},
             crop_km2_outside_box_max={c: max(v[c] for v in lost_all.values()) for c in CROPS})
    save_json(s, "cropfrac_summary.json")
    os.remove(local)
    log(f"cropfrac: {s}")
    return s

def load_cropfrac():
    p = os.path.join(SCRATCH, "cropfrac_0p1_1950_2021.npz")
    if not os.path.exists(p):
        shutil.copyfile(os.path.join(NAS_OUT, "cropfrac_0p1_1950_2021.npz"), p)
    return np.load(p)["frac"]

def stage_county_index():
    import pandas as pd
    A, z = load_weights()
    fips = z["fips"]
    F = load_cropfrac()
    y = pd.read_csv(YIELDS, usecols=["FIPS", "Year", "Crop", "Yield"])
    y = y[(y.Year >= Y0) & (y.Year <= Y1) & y.Yield.notna()]
    rowpos = {f: i for i, f in enumerate(fips)}
    sel = {c: np.array(sorted(rowpos[f] for f in set(y.loc[y.Crop == c, "FIPS"]) if f in rowpos)) for c in CROPS}
    unmatched = {c: sorted(set(y.loc[y.Crop == c, "FIPS"]) - set(rowpos)) for c in CROPS}
    out = {c: {} for c in CROPS}
    area = {c: np.zeros((len(sel[c]), len(YEARS)), np.float32) for c in CROPS}
    names = list(SERIES)
    for name in names:
        X = load_series(name)
        for ci, c in enumerate(CROPS):
            Ac = A[sel[c]]
            V = np.full((len(sel[c]), len(YEARS), 12), np.nan, np.float32)
            for j, yr in enumerate(YEARS):
                W = Ac.multiply(F[ci, j][None, :]).tocsr()
                t0 = (yr - 1950) * 12
                Xy = X[t0:t0 + 12].T
                fin = np.isfinite(Xy)
                num = W @ np.where(fin, Xy, 0).astype(np.float64)
                den = W @ fin.astype(np.float64)
                V[:, j] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
                if name == names[0]:
                    area[c][:, j] = np.asarray(W.sum(1)).ravel()
            out[c][name] = V
        log(f"county_index {name}")
        del X
    rows = []
    for c in CROPS:
        n = len(sel[c])
        df = pd.DataFrame(dict(FIPS=np.repeat(fips[sel[c]], len(YEARS) * 12), crop=c,
                               year=np.tile(np.repeat(YEARS, 12), n), month=np.tile(np.arange(1, 13), n * len(YEARS)),
                               crop_area_km2=np.repeat(area[c].ravel(), 12)))
        for name in names:
            df[name] = out[c][name].ravel()
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    local = os.path.join(SCRATCH, "county_index_monthly_r2.parquet")
    df.to_parquet(local, index=False)
    _, h = to_nas(local, "county_index_monthly_r2.parquet", PANEL_OUT)
    s = dict(sha256=h, n_rows=len(df), n_county_crops={c: int(len(sel[c])) for c in CROPS},
             yield_fips_without_polygon={c: unmatched[c] for c in CROPS},
             county_years_zero_crop_weight={c: int((area[c] <= 0).sum()) for c in CROPS},
             series_sources={k: [v[0], v[1]] for k, v in SERIES.items()}, index_source=INDEX_SOURCE, index_dir=INDEX_DIR, panel_out=PANEL_OUT)
    save_json(s, "county_index_summary.json")
    log(f"county_index: rows {len(df)}")
    return s

def overlap_1d(src_lo, src_hi, dst_lo, dst_hi):
    lo = np.maximum(dst_lo[:, None], src_lo[None, :]); hi = np.minimum(dst_hi[:, None], src_hi[None, :])
    return np.clip(hi - lo, 0, None)

def ggcmi_grid(c, irr):
    import xarray as xr
    d = xr.open_dataset(GGCMI.format(c=c, irr=irr), decode_times=False)
    out = {k: d[k].values.astype(np.float64) for k in ("maturity_day", "data_source_used")}
    out["lat"], out["lon"] = d.lat.values, d.lon.values
    d.close()
    return out

def eval_months_grid(c, irr, planted_maturity=False):
    g = ggcmi_grid(c, irr)
    mat = g["maturity_day"]
    anchor = mat if planted_maturity else mat - ANCHOR_OFFSET_DAYS
    anchor = np.where(np.isfinite(anchor), ((anchor - 1) % 365) + 1, np.nan)
    g["anchor_day"] = anchor
    g["anchor_month"] = np.where(np.isfinite(anchor), month_of_doy(np.nan_to_num(anchor, nan=1)), np.nan)
    g["maturity_month"] = np.where(np.isfinite(mat), month_of_doy(np.nan_to_num(mat, nan=1)), np.nan)
    return g

def county_pieces(g):
    slat = np.sin(np.deg2rad(LAT));
    dlo, dhi = np.sin(np.deg2rad(LAT - 0.05)), np.sin(np.deg2rad(LAT + 0.05))
    glat, glon = g["lat"], g["lon"]
    glo, ghi = np.sin(np.deg2rad(glat - 0.25)), np.sin(np.deg2rad(glat + 0.25))
    Ola = overlap_1d(glo, ghi, dlo, dhi) / (dhi - dlo)[:, None]
    Olo = overlap_1d(glon - 0.25, glon + 0.25, LON - 0.05, LON + 0.05) / 0.1
    pieces = []
    for r in range(NROW):
        ir = np.nonzero(Ola[r])[0]
        for col in range(NCOL):
            jc = np.nonzero(Olo[col])[0]
            for i in ir:
                for j in jc:
                    pieces.append((r * NCOL + col, i, j, Ola[r, i] * Olo[col, j]))
    p = np.array(pieces)
    return p[:, 0].astype(int), p[:, 1].astype(int), p[:, 2].astype(int), p[:, 3]

def stage_calendar(planted_maturity=False):
    import pandas as pd
    A, z = load_weights()
    fips, cen_lat, cen_lon = z["fips"], z["cen_lat"], z["cen_lon"]
    F = load_cropfrac()
    Fm = F.mean(1)
    rows, grids = [], {}
    pc = pr = pj = pf = None
    Acsr = A.tocsr()
    for ci, (c, (_, gc, _)) in enumerate(CROPS.items()):
        gN = eval_months_grid(gc, "noirr", planted_maturity); gF = eval_months_grid(gc, "firr", planted_maturity)
        grids[c] = gN
        if pc is None:
            pc, pr, pj, pf = county_pieces(gN)
        for k in range(A.shape[0]):
            lo, hi = Acsr.indptr[k], Acsr.indptr[k + 1]
            cellk, ak = Acsr.indices[lo:hi], Acsr.data[lo:hi]
            wcell = dict(zip(cellk, ak * Fm[ci, cellk]))
            m = np.isin(pc, cellk)
            pw = np.array([wcell[q] for q in pc[m]]) * pf[m]
            rec = dict(FIPS=int(fips[k]), crop=c, crop_weight_km2=float(sum(wcell.values())))
            for tag, gg in (("noirr", gN), ("firr", gF)):
                ad = gg["anchor_day"][pr[m], pj[m]]; md = gg["maturity_day"][pr[m], pj[m]]; ds = gg["data_source_used"][pr[m], pj[m]]
                ok = np.isfinite(ad) & (pw > 0)
                if pw.sum() <= 0:
                    a_day = m_day = src = np.nan; near = False
                elif ok.any():
                    a_day = wmedian(ad[ok], pw[ok]); m_day = wmedian(md[ok], pw[ok]); src = wmedian(ds[ok], pw[ok]); near = False
                else:
                    a_day = m_day = src = np.nan; near = True
                    vi, vj = np.nonzero(np.isfinite(gg["anchor_day"]))
                    dd = np.hypot(gg["lat"][vi] - cen_lat[k], gg["lon"][vj] - cen_lon[k])
                    if len(dd) and dd.min() <= NEAREST_MAX_DEG:
                        q = int(np.argmin(dd))
                        a_day = gg["anchor_day"][vi[q], vj[q]]; m_day = gg["maturity_day"][vi[q], vj[q]]
                        src = gg["data_source_used"][vi[q], vj[q]]
                rec[f"anchor_day_{tag}"] = a_day
                rec[f"maturity_day_{tag}"] = m_day
                rec[f"eval_month_{tag}"] = int(month_of_doy(a_day)) if np.isfinite(a_day) else np.nan
                rec[f"maturity_month_{tag}"] = int(month_of_doy(m_day)) if np.isfinite(m_day) else np.nan
                rec[f"data_source_used_{tag}"] = src
                rec[f"nearest_cell_{tag}"] = bool(near and np.isfinite(a_day))
            rows.append(rec)
        log(f"calendar {c}")
    df = pd.DataFrame(rows)
    tag = "_PLANTED_MATURITY" if planted_maturity else ""
    os.makedirs(RESULTS, exist_ok=True)
    df.to_csv(os.path.join(SCRATCH if planted_maturity else RESULTS, f"crop_month_by_county_all{tag}.csv"), index=False)
    pts = {}
    import xarray as xr

    near = lambda v, x, dim: int(xr.DataArray(np.arange(len(v)), coords={dim: v}, dims=dim).sel({dim: x}, method="nearest"))
    for c, gN in grids.items():
        pts[c] = {}
        for name, (la, lo) in EIGHT_POINTS.items():
            i = near(gN["lat"], la, "lat"); j = near(gN["lon"], lo, "lon")
            pts[c][name] = dict(cell_lat=float(gN["lat"][i]), cell_lon=float(gN["lon"][j]), maturity_day=float(gN["maturity_day"][i, j]),
                                anchor_day=float(gN["anchor_day"][i, j]), anchor_month=MON[int(gN["anchor_month"][i, j]) - 1],
                                maturity_month=MON[int(gN["maturity_month"][i, j]) - 1],
                                data_source_used=float(gN["data_source_used"][i, j]))
    save_json(pts, f"eight_points{tag}.json")
    return df

def mirca_files():
    files = {}
    for y in MIRCA_YEARS:
        names = os.listdir(MIRCA.format(y=y))
        for c, (_, _, mc) in CROPS.items():
            for s in ("ir", "rf"):
                hit = [n for n in names if n.startswith(f"MIRCA-OS_{mc}") and n.endswith(f"_{s}.tif")
                       and str(y) in n and n[len(f"MIRCA-OS_{mc}"):].lstrip("_").startswith(str(y))]
                assert len(hit) == 1, (y, mc, s, hit)
                files[(c, y, s)] = os.path.join(MIRCA.format(y=y), hit[0])
    assert len(files) == 2 * len(CROPS) * len(MIRCA_YEARS), len(files)
    return files

def regrid_to_box(path):
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.open(path) as d:
        win = from_bounds(-125.5, 23.7, -66.2, 50.1, d.transform).round_offsets().round_lengths()
        a = d.read(1, window=win, boundless=True, fill_value=d.nodata if d.nodata is not None else 0).astype(np.float64)
        tr = d.window_transform(win); nod = d.nodata
    masked = ~np.isfinite(a) | ((a == nod) if nod is not None else False) | (a < 0)
    a = np.where(masked, 0.0, a)
    ny, nx = a.shape
    top = tr.f + tr.e * np.arange(ny); bot = top + tr.e
    left = tr.c + tr.a * np.arange(nx); right = left + tr.a
    sl, sh = np.sin(np.deg2rad(bot)), np.sin(np.deg2rad(top))
    Ola = overlap_1d(sl, sh, np.sin(np.deg2rad(LAT - 0.05)), np.sin(np.deg2rad(LAT + 0.05))) / (sh - sl)[None, :]
    Olo = overlap_1d(left, right, LON - 0.05, LON + 0.05) / (right - left)[None, :]
    return Ola @ a @ Olo.T, int(masked.sum()), float(a.sum())

def stage_irrigation():
    import pandas as pd
    A, z = load_weights()
    frac_cell = A.multiply(1.0 / z["cell_area_km2"][None, :]).tocsr()
    files = mirca_files()
    acc = {c: {"ir": 0.0, "rf": 0.0} for c in CROPS}
    meta = {}
    for (c, y, s), p in files.items():
        H, nmask, tot = regrid_to_box(p)
        acc[c][s] = acc[c][s] + frac_cell @ H.ravel()
        meta[os.path.basename(p)] = dict(masked_cells_in_window=nmask, window_ha=tot, box_ha=float(H.sum()))
        log(f"mirca {os.path.basename(p)}")
    rows = []
    for c in CROPS:
        ir, rf = acc[c]["ir"] / len(MIRCA_YEARS), acc[c]["rf"] / len(MIRCA_YEARS)
        tot = ir + rf
        share = np.where(tot > 0, ir / np.where(tot > 0, tot, 1), np.nan)
        rows.append(pd.DataFrame(dict(FIPS=z["fips"], crop=c, irrigated_ha_mean=ir, rainfed_ha_mean=rf, irrigated_share=share,
                                      irrigated_class=np.where(np.isfinite(share), np.where(share >= IRR_CLASS_MIN, "irrigated", "rainfed"), ""))))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(os.path.join(RESULTS, "irrigated_share_all_counties.csv"), index=False)
    save_json(dict(files=meta, rule=IRR_SHARE, class_min=IRR_CLASS_MIN), "irrigation_summary.json")
    return df

def detrend(g):
    yv = g["Yield"].values; xv = g["Year"].values.astype(float)
    if np.isfinite(yv).sum() < MIN_DETREND:
        return np.full(len(g), np.nan), np.full(len(g), np.nan)
    b1, b0 = np.polyfit(xv, yv, 1)
    tr = b0 + b1 * xv
    return yv - tr, tr

def stage_panel():
    import pandas as pd
    y = pd.read_csv(YIELDS, usecols=["FIPS", "State_FIPS", "Year", "Crop", "Yield", "Unit", "Yield_Anomaly"])
    y = y[(y.Year >= Y0) & (y.Year <= Y1) & y.Yield.notna()].rename(columns={"Crop": "crop", "Year": "year"})
    y = y.sort_values(["crop", "FIPS", "year"]).reset_index(drop=True)
    an = np.empty(len(y)); trd = np.empty(len(y))
    for _, idx in y.groupby(["crop", "FIPS"]).indices.items():
        a, t = detrend(y.iloc[idx].rename(columns={"year": "Year"}))
        an[idx] = a; trd[idx] = t
    y["yield_anomaly"], y["yield_trend"] = an, trd
    both = np.isfinite(y.yield_anomaly) & np.isfinite(y.Yield_Anomaly)
    detrend_check = dict(max_abs_diff_vs_clean_panel=float(np.abs(y.yield_anomaly - y.Yield_Anomaly)[both].max()),
                         nan_pattern_equal=bool((np.isfinite(y.yield_anomaly) == np.isfinite(y.Yield_Anomaly)).all()))
    nyr = y.groupby(["crop", "FIPS"]).year.size().rename("n_yield_years").reset_index()
    cal = pd.read_csv(os.path.join(RESULTS, "crop_month_by_county_all.csv"))
    _, z = load_weights()
    poly = set(z["fips"].tolist())
    cs = nyr[nyr.n_yield_years >= MIN_YIELD_YEARS].merge(cal, on=["crop", "FIPS"], how="left")
    funnel = {}
    for c in CROPS:
        q = nyr[nyr.crop == c]; s40 = q[q.n_yield_years >= MIN_YIELD_YEARS]; m = cs[cs.crop == c]
        funnel[c] = dict(county_crops_with_yield=int(len(q)), with_40_years=int(len(s40)),
                         no_polygon=int((~s40.FIPS.isin(poly)).sum()), zero_crop_weight=int((m.crop_weight_km2.fillna(0) <= 0).sum()),
                         no_ggcmi_within_1deg=int(m.eval_month_noirr.isna().sum()), nearest_cell=int(m.nearest_cell_noirr.fillna(False).sum()))
    cs = cs[cs.FIPS.isin(poly) & (cs.crop_weight_km2 > 0) & cs.eval_month_noirr.notna()].copy()
    cs["State_FIPS"] = cs.FIPS // 1000
    for c in CROPS:
        funnel[c]["county_set"] = int((cs.crop == c).sum()); funnel[c]["n_states"] = int(cs[cs.crop == c].State_FIPS.nunique())
    cs.to_csv(os.path.join(RESULTS, "county_set.csv"), index=False)
    out = cs[["FIPS", "crop", "anchor_day_noirr", "eval_month_noirr", "maturity_day_noirr", "maturity_month_noirr",
              "anchor_day_firr", "eval_month_firr", "maturity_month_firr", "data_source_used_noirr", "nearest_cell_noirr",
              "crop_weight_km2"]]
    out.rename(columns={"eval_month_noirr": "eval_month", "maturity_month_noirr": "maturity_month", "eval_month_firr": "firr_eval_month",
                        "data_source_used_noirr": "data_source_used", "nearest_cell_noirr": "nearest_cell_flag"}).to_csv(
        os.path.join(RESULTS, "crop_month_by_county.csv"), index=False)
    irr = pd.read_csv(os.path.join(RESULTS, "irrigated_share_all_counties.csv"))
    cs[["FIPS", "crop"]].merge(irr, on=["FIPS", "crop"], how="left").to_csv(os.path.join(RESULTS, "irrigated_share_by_county.csv"), index=False)

    ci = pd.read_parquet(os.path.join(SCRATCH, "county_index_monthly_r2.parquet")) if os.path.exists(
        os.path.join(SCRATCH, "county_index_monthly_r2.parquet")) else pd.read_parquet(os.path.join(PANEL_OUT, "county_index_monthly_r2.parquet"))
    ci = ci.merge(cs[["FIPS", "crop"]], on=["FIPS", "crop"])
    ci["month"] = ci["month"].astype(float)
    names = list(SERIES)
    gb = ci.groupby(["FIPS", "crop", "year"])[names]
    ann = gb.mean().where(gb.count() == 12).reset_index()
    panel = y[["FIPS", "State_FIPS", "crop", "year", "Yield", "Unit", "yield_anomaly", "yield_trend"]].merge(
        cs[["FIPS", "crop", "eval_month_noirr", "maturity_month_noirr", "eval_month_firr"]], on=["FIPS", "crop"])
    panel = panel.rename(columns={"eval_month_noirr": "eval_month", "maturity_month_noirr": "maturity_month", "eval_month_firr": "firr_month"})
    for tag, col in (("eval", "eval_month"), ("maturity", "maturity_month"), ("firr", "firr_month")):
        j = ci[["FIPS", "crop", "year", "month"] + names].rename(columns={n: f"{n}__{tag}" for n in names})
        panel = panel.merge(j, left_on=["FIPS", "crop", "year", col], right_on=["FIPS", "crop", "year", "month"], how="left").drop(columns="month")
    j = ci.loc[ci.month == 8.0, ["FIPS", "crop", "year"] + names].rename(columns={n: f"{n}__aug" for n in names})
    panel = panel.merge(j, on=["FIPS", "crop", "year"], how="left")
    panel = panel.merge(ann.rename(columns={n: f"{n}__annual" for n in names}), on=["FIPS", "crop", "year"], how="left")
    panel = panel.merge(ci.loc[ci.month == 1.0, ["FIPS", "crop", "year", "crop_area_km2"]], on=["FIPS", "crop", "year"], how="left")
    local = os.path.join(SCRATCH, "county_panel_r2.parquet")
    panel.to_parquet(local, index=False)
    _, h = to_nas(local, "county_panel_r2.parquet", PANEL_OUT)

    joint = {}
    for tag in ("eval", "aug", "annual"):
        fin = panel[[f"{n}__{tag}" for n in names]].notna().all(1) & panel.yield_anomaly.notna()
        jy = fin.groupby([panel.crop, panel.FIPS]).sum()
        joint[tag] = {c: dict(min=int(jy[c].min()), n_below_40=int((jy[c] < MIN_YIELD_YEARS).sum())) for c in CROPS}
    s = dict(sha256=h, n_rows=len(panel), funnel=funnel, detrend_check=detrend_check, joint_finite_years=joint)
    save_json(s, "panel_summary.json")
    log(f"panel: {json.dumps(funnel)}")
    return s

def src_line(pattern, path=__file__):
    for i, l in enumerate(open(path), 1):
        if pattern in l:
            return f"{os.path.basename(path)}:{i}"
    raise ValueError(pattern)

def stage_numbers():
    import values_ledger as NL
    pass
    cd = json.load(open(os.path.join(RESULTS, "clip_esmi.json")))
    lost_rec = {}
    for name, (src, rel, var) in SERIES.items():
        a = load_series(name)[:12]
        lost_rec[name] = int((~np.isfinite(a.reshape(12, -1)).any(1)).sum())
        assert lost_rec[name] == cd[rel]["months_lost_1950"], (name, lost_rec[name], cd[rel]["months_lost_1950"])
    b1 = {}
    for w in WINDOWS:
        got = {k: n for k, n in lost_rec.items() if k.endswith(f"_m{w:02d}")}
        assert len(set(got.values())) == 1, (w, got)
        b1[f"index.months_lost.m{w:02d}"] = dict(value=next(iter(got.values())), unit="months", n=len(got),
            definition=f"months of 1950 with no finite cell at the {w}-month window, identical for every layer of the ESMI of "
                       "record (files read onto the analysis box)",
            source="results/panel/clip_esmi.json", line=src_line("lost_rec[name] = int("))
    NL.add(b1)
    ps = json.load(open(os.path.join(RESULTS, "panel_summary.json")))
    ln = src_line("cs = cs[cs.FIPS.isin(poly)")
    b2 = {}
    for c in CROPS:
        f = ps["funnel"][c]
        b2[f"sample.{c}.n_counties"] = dict(value=f["county_set"], unit="count", n=f["with_40_years"],
            definition=f"counties in the fixed {c} county set: 40 or more yield years in 1950-2021 (clean panel), a cb_2022 polygon "
                       "with crop weight above zero, and a GGCMI noirr anchor (own cells or the nearest valid cell within 1 degree)",
            source="results/panel/county_set.csv", line=ln)
        b2[f"sample.{c}.n_states"] = dict(value=f["n_states"], unit="count", n=f["county_set"],
            definition=f"states holding the {c} sample counties (state FIPS = county FIPS // 1000)",
            source="results/panel/county_set.csv", line=src_line('funnel[c]["n_states"]'))
    NL.add(b2)
    r = dict(b1_keys=list(b1), b2_keys=list(b2), months_lost_series_of_record=lost_rec)
    save_json(r, "numbers_summary.json")
    return r

INDEX_SOURCE = "esmi"
INDEX_VERSION = os.environ.get("CH1_INDEX_VERSION", "esmi")
INDEX_DIR = os.environ.get("CH1_INDEX_DIR", WORK + "/index/" + INDEX_VERSION)
PANEL_OUT = WORK + "/county/" + INDEX_VERSION

if __name__ == "__main__":
    st = sys.argv[1]
    planted = "--planted-maturity" in sys.argv
    t0 = time.time()
    fn = dict(clip_esmi=stage_clip_esmi, weights=stage_weights, cropfrac=stage_cropfrac,
              county_index=stage_county_index, irrigation=stage_irrigation, panel=stage_panel, numbers=stage_numbers)
    if st == "calendar":
        stage_calendar(planted)
    else:
        r = fn[st]()
    log(f"{st} done in {time.time() - t0:.0f} s")
