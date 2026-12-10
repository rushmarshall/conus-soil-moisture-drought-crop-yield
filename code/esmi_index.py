"""The empirical standardized soil moisture index (ESMI, Carrao et al., 2016) computed from monthly soil moisture.

For each grid cell and time scale k, the mean x is taken over the original soil-water values of the k months
ending in the evaluation month. The archived files are reproduced using a float32 running sum from the first
month of the source series. At evaluation a rolled value below zero or above one is unavailable. For fitting
and evaluation, the retained values are bounded before applying y = log(x / (1 - x)). A Gaussian kernel
density is fitted to the 1991-2020 values of the
same calendar month with the bandwidth h of Sheather and Jones (1991, solve-the-equation form); every month receives
the non-exceedance probability p = mean_i Phi((y - y_i) / h), bounded to [1e-6, 1 - 1e-6], and the index is
z = Phi^-1(p). Rules: a negative value is missing, and values are bounded to [1e-6, 1 - 1e-6] before the logit; the
0-28 cm layer is (7 x layer 1 + 21 x layer 2) / 28 of the monthly values, missing when either is; a k-month mean is
missing unless all k months exist; a fit needs at least 8 of the 30 baseline values and two distinct values, and a
baseline for which the bandwidth equation has no solution gives a missing index for that cell and calendar month.
Where the interquartile range of the baseline logits is zero, their standard deviation sets the bandwidth's scale.

Each file is written as ESSMI_<name>_m<WW>_<first year>_<last year>_SJ.nc, variable essmi_<WW>m (lat, lon, time),
in the folder that county_panel.py and multi_dataset.py read under CH1_SOURCE/esmi.

Usage: python code/esmi_index.py era5            ERA5-Land layers 1 to 3 and 0-28 cm from CH1_SOURCE/era5_land_soil_water
       python code/esmi_index.py gleam FILE...   GLEAM v4.3a monthly SMs and SMrz
       python code/esmi_index.py cci FILE...     ESA CCI COMBINED v09.2 monthly mean sm
       python code/esmi_index.py selftest
"""
import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import SOURCE, WORK  # noqa: E402

BASE_Y0, BASE_Y1 = 1991, 2020
MIN_BASE = 8
P_CLIP = 1e-6
L0028_W = (7.0, 21.0, 28.0)
BOX = dict(lat=(23.5, 50.0), lon=(-125.5, -66.0))      # holds the study box of every product grid
CHUNK = 400
SQ2PI = float(np.sqrt(2 * np.pi))
OUT = os.path.join(SOURCE, "esmi")
PRODUCTS = {   # product -> (folder, [(output name, source variables, time scales)])
    "era5": ("ERA5-Land", [("swvl1", ("swvl1",), (1, 3, 6, 9, 12)), ("swvl2", ("swvl2",), (1, 3, 6, 9, 12)),
                           ("swvl3", ("swvl3",), (1, 3, 6, 9, 12))]),
    "era5_0028": ("ERA5-Land_0to28cm_CONUS", [("sm0to28cm", ("swvl1", "swvl2"), (1, 3, 6))]),
    "gleam": ("GLEAM_v43a", [("SMs", ("SMs",), (1, 3, 6, 9, 12)), ("SMrz", ("SMrz",), (1, 3, 6))]),
    "cci": ("ESA-CCI_Combined_v092", [("sm", ("sm",), (1, 3, 6, 9, 12))]),
}


def log(msg):
    os.write(2, (time.strftime("%H:%M:%S ") + msg + "\n").encode())


# ---------------------------------------------------------------- the index
def trailing(x, k):
    """Mean of the k months ending in each month along axis 0; missing unless all k months exist.

    The mean is a running sum in single precision from the first month of the record (add the new month, subtract the
    month leaving the window, multiply by the single-precision reciprocal of the count), the arithmetic of a rolling
    mean of float32 data in xarray and bottleneck (move_mean), which the published files follow: where a baseline
    varies by a few units in the last place (deep FLDAS layers), a mean taken any other way gives a different index."""
    f32 = np.float32
    x = np.asarray(x, f32)
    out = np.full(x.shape, np.nan, f32)
    s = np.zeros(x.shape[1:], f32); n = np.zeros(x.shape[1:], np.int64)
    with np.errstate(all="ignore"):
        for t in range(len(x)):
            a = x[t]; ia = np.isfinite(a)
            if t < k:
                s = np.where(ia, s + a, s); n = n + ia
                inv = (1.0 / n).astype(f32)
                if t == k - 1:
                    out[t] = np.where(n >= k, s / n.astype(f32), np.nan)
            else:
                o = x[t - k]; io = np.isfinite(o)
                s = np.where(ia & io, s + (a - o), np.where(ia, s + a, np.where(io, s - o, s)))
                n = n + ia.astype(np.int64) - io.astype(np.int64)
                inv = np.where(ia != io, (1.0 / n).astype(f32), inv)
                out[t] = np.where(n >= k, s * inv, np.nan)
    return out.astype(np.float64)


def _phi4(d, n, h):
    q = (d / h) ** 2
    return (2.0 * np.sum(np.exp(-q / 2) * (q * q - 6 * q + 3)) + 3.0 * n) / (n * (n - 1) * h ** 5 * SQ2PI)


def _phi6(d, n, h):
    q = (d / h) ** 2
    return (2.0 * np.sum(np.exp(-q / 2) * (q ** 3 - 15 * q * q + 45 * q - 15)) - 15.0 * n) / (n * (n - 1) * h ** 7 * SQ2PI)


def sj_bandwidth(y, c_alpha=1.357):
    """Sheather-Jones (1991) solve-the-equation bandwidth of y, or None where the equation has no solution."""
    from scipy.optimize import brentq
    y = np.asarray(y, float); n = len(y)
    d = np.abs(y[:, None] - y[None, :])[np.triu_indices(n, 1)]
    q75, q25 = np.percentile(y, [75, 25])
    scale = min(np.std(y, ddof=1), (q75 - q25) / 1.349)
    if not scale > 0:                       # interquartile range of zero: the standard deviation sets the scale
        scale = np.std(y, ddof=1)
    if not scale > 0:
        return None
    a, b, c1 = 1.24 * scale * n ** (-1 / 7), 1.23 * scale * n ** (-1 / 9), 1 / (2 * np.sqrt(np.pi) * n)
    td = -_phi6(d, n, b)
    if not (np.isfinite(td) and td > 0):
        return None
    alph2 = c_alpha * (_phi4(d, n, a) / td) ** (1 / 7)
    if not np.isfinite(alph2):
        return None
    with np.errstate(all="ignore"):
        f = lambda h: (c1 / _phi4(d, n, alph2 * h ** (5 / 7))) ** (1 / 5) - h
        hmax = 1.144 * scale * n ** (-1 / 5); lo, hi = 0.1 * hmax, hmax
        flo, fhi = f(lo), f(hi)
        for i in range(1, 101):
            if not (np.isfinite(flo) and np.isfinite(fhi)):
                return None
            if flo * fhi <= 0:
                return brentq(f, lo, hi, xtol=1e-12 * hmax, rtol=1e-12, maxiter=500)
            if i % 2:
                hi *= 1.2; fhi = f(hi)
            else:
                lo /= 1.2; flo = f(lo)
    return None


def esmi(A, calm, base, min_base=MIN_BASE):
    """ESMI of A (months, cells) of k-month means; calm is the calendar month (0-11) and base the 1991-2020 flag of
    each row."""
    from scipy import special
    Z = np.full(A.shape, np.nan, np.float32)
    rows_m = [np.where(calm == m)[0] for m in range(12)]
    for j in range(A.shape[1]):
        col = A[:, j]
        if not np.isfinite(col).any():
            continue
        for rows in rows_m:
            xb = col[rows[base[rows]]]; xb = xb[np.isfinite(xb)]
            if len(xb) < min_base or len(np.unique(xb)) < 2:
                continue
            xb = np.clip(xb, P_CLIP, 1 - P_CLIP); xe = np.clip(col[rows], P_CLIP, 1 - P_CLIP)
            with np.errstate(all="ignore"):
                yb = np.log(xb / (1.0 - xb)); ye = np.log(xe / (1.0 - xe))
            h = sj_bandwidth(yb)
            if h is None:
                continue
            with np.errstate(all="ignore"):
                p = special.ndtr((ye[:, None] - yb[None, :]) / h).mean(1)
                z = special.ndtri(np.clip(p, P_CLIP, 1 - P_CLIP))
            valid = np.isfinite(xe) & (col[rows] >= 0) & (col[rows] <= 1)
            Z[rows, j] = np.where(valid, z, np.nan)
    return Z


def monthly(raw, w=None):
    """Monthly soil moisture of a layer: negative values missing; with weights w = (w1, w2, total), the weighted mean
    of two layers, missing when either is."""
    def clean(a):
        a = np.asarray(a, np.float64).copy()
        a[~(a >= 0)] = np.nan
        return a
    if w is None:
        return clean(raw[0])
    return (w[0] * clean(raw[0]) + w[1] * clean(raw[1])) / w[2]


# ---------------------------------------------------------------- reading and writing
def _name(d, *cands):
    return next(c for c in cands if c in d.variables)


def read_source(files, variables, box=BOX):
    """The variables of the files over the box, (months, lat, lon) each, the files joined along time and sorted;
    longitudes of 0-360 are read as -180 to 180."""
    import netCDF4
    parts = []
    for fn in sorted(files):
        with netCDF4.Dataset(fn) as d:
            la, lo, tn = _name(d, "latitude", "lat"), _name(d, "longitude", "lon"), _name(d, "valid_time", "time")
            lat = np.asarray(d[la][:], float); lon = np.asarray(d[lo][:], float)
            lon = np.where(lon > 180, lon - 360, lon)
            R = np.where((lat >= box["lat"][0]) & (lat <= box["lat"][1]))[0]
            C = np.where((lon >= box["lon"][0]) & (lon <= box["lon"][1]))[0]
            assert len(R) and len(C) and (np.diff(R) == 1).all() and (np.diff(C) == 1).all(), fn
            t = d[tn]
            dates = netCDF4.num2date(t[:], t.units, getattr(t, "calendar", "standard"))
            data = []
            for v in variables:
                x = d[v]
                dims = [{la: "lat", lo: "lon", tn: "time"}.get(s, s) for s in x.dimensions]
                assert sorted(dims) == ["lat", "lon", "time"], (fn, v, x.dimensions)
                sl = {"lat": slice(R[0], R[-1] + 1), "lon": slice(C[0], C[-1] + 1), "time": slice(None)}
                a = np.ma.filled(x[tuple(sl[s] for s in dims)].astype(np.float32), np.nan)
                data.append(np.transpose(a, [dims.index(s) for s in ("time", "lat", "lon")]))
        parts.append(([(x.year, x.month) for x in dates], lat[R], lon[C], data))
    ym = [m for p in parts for m in p[0]]
    order = np.argsort([y * 12 + m for y, m in ym], kind="stable")
    ym = [ym[i] for i in order]
    assert len(set(ym)) == len(ym), "a month appears twice in the source files"
    first, last = ym[0], ym[-1]
    assert len(ym) == (last[0] - first[0]) * 12 + last[1] - first[1] + 1, "the source files leave a gap in the months"
    lat, lon = parts[0][1], parts[0][2]
    assert all(np.allclose(p[1], lat) and np.allclose(p[2], lon) for p in parts), "the source files differ in grid"
    data = [np.concatenate([p[3][i] for p in parts])[order] for i in range(len(variables))]
    return ym, lat, lon, data


def write_index(Z, ym, lat, lon, k, path):
    import netCDF4
    days = (np.array([f"{y:04d}-{m:02d}-01" for y, m in ym], "datetime64[D]") - np.datetime64("1900-01-01")).astype(int)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with netCDF4.Dataset(path + ".part", "w", format="NETCDF4") as d:
        d.createDimension("lat", len(lat)); d.createDimension("lon", len(lon)); d.createDimension("time", len(ym))
        v = d.createVariable("lat", "f8", ("lat",)); v[:] = lat; v.units = "degrees_north"
        v = d.createVariable("lon", "f8", ("lon",)); v[:] = lon; v.units = "degrees_east"
        v = d.createVariable("time", "i4", ("time",)); v[:] = days
        v.units = "days since 1900-01-01"; v.calendar = "standard"
        v = d.createVariable(f"essmi_{k:02d}m", "f4", ("lat", "lon", "time"), zlib=True, complevel=4,
                             fill_value=np.float32(np.nan))
        v[:] = np.transpose(Z.reshape(len(ym), len(lat), len(lon)), (1, 2, 0))
        v.long_name = f"ESMI ({k}-month)"; v.units = "1"
        v.method = ("Gaussian kernel CDF of logit(soil moisture), bandwidth of Sheather and Jones (1991), per cell and "
                    f"calendar month, reference period {BASE_Y0}-{BASE_Y1}")
    os.replace(path + ".part", path)


def _holds(fn, v):
    import netCDF4
    with netCDF4.Dataset(fn) as d:
        return v in d.variables


def _chunk(args):
    path, c0, c1, windows, calm, base = args
    X = np.load(path, mmap_mode="r")[:, c0:c1].astype(np.float64)
    return c0, c1, {k: esmi(trailing(X, k), calm, base) for k in windows}


def build(product, files, workers=None):
    folder, items = PRODUCTS[product]
    variables = sorted({v for _, vs, _ in items for v in vs})
    raw, ym = {}, None
    for v in variables:                     # a file may hold all the variables (ERA5-Land) or one (GLEAM)
        fs = [f for f in files if _holds(f, v)]
        assert fs, f"no source file holds {v}"
        ym_v, lat_v, lon_v, (raw[v],) = read_source(fs, [v])
        if ym is None:
            ym, lat, lon = ym_v, lat_v, lon_v
        assert ym_v == ym and np.allclose(lat_v, lat) and np.allclose(lon_v, lon), f"{v} differs in months or grid"
    calm = np.array([m - 1 for _, m in ym]); yr = np.array([y for y, _ in ym])
    base = (yr >= BASE_Y0) & (yr <= BASE_Y1)
    nt, ncell = len(ym), len(lat) * len(lon)
    log(f"{product}: {len(files)} files, {ym[0]} to {ym[-1]}, {len(lat)} x {len(lon)} cells")
    os.makedirs(WORK, exist_ok=True)
    for name, vs, windows in items:
        X = monthly([raw[v] for v in vs], L0028_W if len(vs) == 2 else None).reshape(nt, ncell)
        tmp = os.path.join(WORK, f"esmi_{product}_{name}.npy"); np.save(tmp, X); del X
        Z = {k: np.full((nt, ncell), np.nan, np.float32) for k in windows}
        jobs = [(tmp, c0, min(c0 + CHUNK, ncell), windows, calm, base) for c0 in range(0, ncell, CHUNK)]
        with ProcessPoolExecutor(workers or os.cpu_count()) as ex:
            for c0, c1, res in ex.map(_chunk, jobs):
                for k, z in res.items():
                    Z[k][:, c0:c1] = z
        os.remove(tmp)
        for k in windows:
            path = os.path.join(OUT, folder, "ESMI", f"ESSMI_{name}_m{k:02d}_{ym[0][0]}_{ym[-1][0]}_SJ.nc")
            write_index(Z[k], ym, lat, lon, k, path)
            log(f"wrote {path}")


# ---------------------------------------------------------------- self-test
def selftest():
    """Synthetic cells: on the baseline z has mean near 0 and a spread a little below 1 (the kernel smooths the 30
    values, about 0.85 here), z is monotone in x, the missing-value rules hold; planted: a 7-value baseline accepted
    by min_base=7 must be noticed."""
    rng = np.random.default_rng(20261202)
    nt = 900
    calm = np.arange(nt) % 12; yr = 1950 + np.arange(nt) // 12
    base = (yr >= BASE_Y0) & (yr <= BASE_Y1)
    X = np.clip(rng.uniform(0.15, 0.45, (nt, 5)), 1e-4, 0.999)
    X[:, 1] = 0.3                                                  # constant: no fit
    X[:, 2] = np.nan                                               # all missing
    X[np.where((calm == 0) & base)[0][:23], 3] = np.nan            # January of cell 3: 7 baseline values
    out = {}
    for k in (1, 3):
        Z = esmi(trailing(X, k), calm, base)
        zb = Z[base][:, [0, 4]]
        out[f"m{k}_mean_near_0"] = bool(abs(np.nanmean(zb)) < 0.1)
        out[f"m{k}_sd_0.75_to_1"] = bool(0.75 < np.nanstd(zb) < 1.0)
        out[f"m{k}_constant_and_empty_missing"] = bool(not np.isfinite(Z[:, 1:3]).any())
    Z = esmi(X, calm, base)
    out["short_january_missing"] = bool(not np.isfinite(Z[calm == 0, 3]).any())
    out["february_present"] = bool(np.isfinite(Z[calm == 1, 3]).any())
    xs, zs = X[calm == 6, 0], Z[calm == 6, 0]; o = np.argsort(xs)
    out["monotone"] = bool(np.all(np.diff(zs[o]) >= -1e-9))
    y = np.log(np.r_[[0.3246] * 20, 0.32461, 0.32462, 0.3247, 0.3248] / (1 - np.r_[[0.3246] * 20, 0.32461, 0.32462, 0.3247, 0.3248]))
    out["zero_iqr_scale_from_sd"] = bool(sj_bandwidth(y) is not None)
    out["layer_rule"] = bool(np.isnan(monthly([np.array([0.2, -1e-20]), np.array([0.3, 0.3])], L0028_W)[1]))
    out["zero_kept"] = bool(np.isfinite(monthly([np.array([0.0])])[0]))
    out["planted_min_base_7_noticed"] = bool(np.isfinite(esmi(X, calm, base, min_base=7)[calm == 0, 3]).any())
    # The archived one-month calculation uses the same running arithmetic.
    limits = np.array([0.02, 0.10, 0], dtype=np.float32)[:, None]
    rolled = trailing(limits, 1)
    out["m1_uses_float32_running_mean"] = bool(rolled[-1, 0] == -7.450580596923828e-9)
    limits_probe = X.copy()
    limits_probe[[0, 12, 24, 36], 0] = [rolled[-1, 0], 1.0000001192092896, 0, 1]
    endpoint = esmi(limits_probe, calm, base)[[0, 12, 24, 36], 0]
    out["mask_outside_range_keep_exact_endpoints"] = bool(
        np.array_equal(np.isfinite(endpoint), [False, False, True, True])
    )
    ok = all(out.values())
    for k, v in out.items():
        print(k, v)
    print("pass" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("product", choices=["era5", "gleam", "cci", "selftest"])
    ap.add_argument("files", nargs="*", help="monthly source files (gleam, cci); era5 reads CH1_SOURCE/era5_land_soil_water")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    if a.product == "selftest":
        sys.exit(selftest())
    if a.product == "era5":
        fs = sorted(glob.glob(os.path.join(SOURCE, "era5_land_soil_water", "*.nc")))
        assert fs, "no ERA5-Land files; run python code/acquire.py era5_land"
        build("era5", fs, a.workers); build("era5_0028", fs, a.workers)
    else:
        assert a.files, "name the monthly source files"
        build(a.product, a.files, a.workers)
