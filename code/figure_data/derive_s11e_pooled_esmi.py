#!/usr/bin/env python3
"""Values behind Figure S11: the August drought extent under an ESMI fitted to all calendar months of 1991-2020, beside
the calendar-month ESMI, computed before anything is drawn.

Two standardizations of the same 0-7 cm ERA5-Land soil moisture (swvl1), 1-, 3- and 6-month means, 1950 to 2021:
  calmonth  the ESMI of the analysis (the clipped files of county_panel.py clip_esmi under $CH1_WORK/index/<version>):
            one Gaussian kernel fit to the logit soil moisture of each cell and calendar month, 1991-2020,
            Sheather-Jones bandwidth;
  pooled    the same estimator (esmi_index.esmi()) with ONE fit per cell over all twelve calendar months of 1991-2020
            (360 values), computed from the monthly 0-7 cm soil water on the study box
            ($CH1_WORK/index/raw_clip_swvl1_1950_2024.nc).
Per index and time scale: the 72 Augusts' class shares (all finite domain cell-Augusts), the per-cell August mean and
its nine-class area shares, the per-cell share of the 72 Augusts below -1.0 and its class shares, the 1991-2020 share,
the cells with no 1991-2020 August below -1.0, and the cropland-weighted share of domain cells in drought (< -1.0) and
wet (> +1.0) each August (weights: 1950-2021 mean five-crop fraction, as august_drought_extent.py). Then pooled minus
calendar month in the share of Augusts below -1.0 (percentage points). Corn's national 3-month ESMI at its evaluation
month and the four reference years are read from results/diagnostics (drought_diagnostics.py) with a gate.

Gates (nothing is written on a refusal):
  G1 positive control: the calendar-month index recomputed from the soil water with esmi() on every 25th domain cell
     equals the clipped file (max |difference| <= 2e-3);
  G2 the calendar-month August extent equals results/diagnostics/areal_extent.csv (1e-4) and the series of
     results/figure_values/fig2_values.json (1e-9), and its share maps equal fig2_maps.npz permonth_share_* (1e-5);
  G3 negative control: the pooled index is not the calendar-month index (August national mean below -0.3 at 1 month,
     the calendar-month one within 0.3 of zero); planted: S11E_PLANT=calendar computes the 'pooled' index per calendar
     month and must be refused by G3;
  G4 the pooled 1991-2020 values of every cell have mean within 0.1 of zero (the pooled fit is centred on its baseline).
The pooled index files (over 200 MB each) are written to $CH1_WORK/index/pooled and reused when present with the
SHA-256 of the published run; otherwise they are recomputed.

Usage: python code/figure_data/derive_s11e_pooled_esmi.py [--workers N]   writes results/figure_S11/s11e_values.json
       and s11e_maps.npz; keys() builds the s11e.* values of data/printed_values.csv from results/figure_S11.
       python code/figure_data/derive_s11e_pooled_esmi.py --prepare-raw
       builds the study-box soil-water file from the annual ERA5-Land files fetched by acquire.py.
"""
import os, sys, json, hashlib, time, argparse
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.dont_write_bytecode = True
from math import erf, sqrt
import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402

OUT = os.path.join(RESULTS, "figure_S11")
RAW = os.path.join(WORK, "index", "raw_clip_swvl1_1950_2024.nc")
RAW_SHA = PIN("c181a3948ee3890f52be76011fb36a4e20e64c4def964614667010e7b8a0e76b")
POOLED_DIR = os.path.join(WORK, "index", "pooled")
POOLED = os.path.join(POOLED_DIR, "ESSMI_swvl1_m{w:02d}_1950_2024_SJ_pooled_domain.nc")
POOLED_SHA = {1: "7f16f37131788417636e3536d2097e8d4caf9afc93d809fd816abd97fe9e4162",     # published run; reuse only on
              3: "7259fc036bae52a7bd52bfbc9e6435dca867cbccbf9d4329556fc4b118b45358",     # an exact match
              6: "bd10cc15c59c1b681e2b9242cc5bb752cceaa0d0e37eaad9bfc2972e07920098"}
PRIOR = ("diagnostics/national_corn_esmi_m03_eval_by_year.csv", "diagnostics/refyears.json", "diagnostics/areal_extent.csv",
         "figure_values/fig2_values.json", "figure_values/fig2_maps.npz")
NLAT, NLON, NT = 261, 590, 900
Y0, NY = 1950, 72
AUG = slice(7, 12 * NY, 12)
WINDOWS = (1, 3, 6)
DROUGHT, WET = -1.0, 1.0
BOUNDS9 = [-3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0]
CLS9 = ('extreme_dry', 'severe_dry', 'moderate_dry', 'mild_dry', 'normal', 'mild_wet', 'moderate_wet', 'severe_wet',
        'extreme_wet')
SHARE_BOUNDS = [0, 4, 8, 12, 20, 24, 28, 100]
SHARE_CLS = ("lt4", "4to8", "8to12", "12to20", "20to24", "24to28", "ge28")
# (k): pooled minus calendar month, percentage points of the 72 Augusts; classes set from the field (1st, 50th and 99th
# percentiles at 3 months, printed by the run) so the warm side is resolved
DIFF_BOUNDS = [-100.0, -5.0, 5.0, 20.0, 35.0, 50.0, 65.0, 100.0]
DIFF_CLS = ("lt_m5", "m5to5", "5to20", "20to35", "35to50", "50to65", "ge65")
CHUNK = 400
PLANT = os.environ.get("S11E_PLANT", "")
TOL_REPRO = 2e-3


_SHA = {}


def sha(p):
    st = os.stat(p); key = (os.path.realpath(p), st.st_size, st.st_mtime_ns)    # each large file is read once per run
    if key not in _SHA:
        _SHA[key] = _sha(p)
    return _SHA[key]


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def hist_share(v, edges):
    """% of values per class, binned [a, b) with values outside in the end classes."""
    v = np.asarray(v, float)
    lo, hi = edges[0], edges[-1]
    n, _ = np.histogram(np.clip(v, lo, hi - 1e-9 * (hi - lo)), edges)
    return (100.0 * n / max(len(v), 1)).tolist()


def _pool_chunk(args):
    import esmi_index as E
    X, windows, calm, base = args
    return {k: E.esmi(E.trailing(X, k), calm, base) for k in windows}


def prepare_raw():
    """Stage the 1950–2024 surface soil water consumed by the pooled baseline."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import netCDF4
    from county_panel import LAT, LON
    from esmi_index import read_source

    destination = Path(RAW)
    if destination.exists():
        raise FileExistsError(destination)
    source = Path(SOURCE) / "era5_land_soil_water"
    years = range(Y0, Y0 + NT // 12)
    months = [(year, month) for year in years for month in range(1, 13)]
    files = [source / f"era5_land_soil_water_{year}.nc" for year in years]
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing ERA5-Land inputs in {source}: {', '.join(missing)}")
    box = dict(lat=(LAT[-1] - 1e-5, LAT[0] + 1e-5), lon=(LON[0] - 1e-5, LON[-1] + 1e-5))
    dates, latitudes, longitudes, (water,) = read_source(files, ["swvl1"], box)
    if water.shape != (NT, NLAT, NLON):
        raise ValueError(f"Expected a {(NT, NLAT, NLON)} study-box cube, found {water.shape}")
    if np.allclose(latitudes, LAT[::-1], rtol=0, atol=1e-5):
        latitudes, water = latitudes[::-1], water[:, ::-1, :]
    if (dates != months or not np.allclose(latitudes, LAT, rtol=0, atol=1e-5)
            or not np.allclose(longitudes, LON, rtol=0, atol=1e-5)):
        raise ValueError("ERA5-Land inputs must provide every study-box cell and month from 1950 to 2024")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        path = Path(temporary) / destination.name
        with netCDF4.Dataset(path, "w") as dataset:
            for name, values, dtype, units in (
                ("time", np.arange(NT), "i4", "months since 1950-01-01"),
                ("lat", LAT, "f8", "degrees_north"),
                ("lon", LON, "f8", "degrees_east"),
            ):
                dataset.createDimension(name, len(values))
                coordinate = dataset.createVariable(name, dtype, (name,))
                coordinate[:] = values
                coordinate.units = units
            moisture = dataset.createVariable("swvl1", "f4", ("time", "lat", "lon"),
                                              zlib=True, complevel=1, fill_value=np.float32(np.nan))
            moisture[:] = water
            moisture.units = "m3 m-3"
            dataset.source = "ERA5-Land monthly averaged reanalysis, 0–7 cm volumetric soil water"
            dataset.author = "Sebastian R.O. Marshall"
        os.link(path, destination)
    print(f"Prepared {destination} (SHA-256 {sha(destination)})", flush=True)


def pooled_index(dom, workers):
    """The pooled kernel ESMI over the domain cells, (NT, n_domain) per window; reuses the files of the published run."""
    import netCDF4
    from concurrent.futures import ProcessPoolExecutor
    import esmi_index as E
    paths = {w: POOLED.format(w=w) for w in WINDOWS}
    idx = np.where(dom)[0]
    if not PLANT and all(os.path.exists(p) and sha(p) == POOLED_SHA[w] for w, p in paths.items()):
        out = {}
        for w, p in paths.items():
            with netCDF4.Dataset(p) as d:
                assert d.getncattr("standardization").startswith("pooled"), p
                out[w] = np.ma.filled(d[f"essmi_{w:02d}m"][:].astype(np.float32), np.nan).transpose(2, 0, 1).reshape(NT, -1)[:, idx]
        print("pooled index read from", os.path.relpath(POOLED_DIR, WORK), "under CH1_WORK (hashes of the published run)", flush=True)
        return out, dict(reused=True)
    with netCDF4.Dataset(RAW) as d:
        assert abs(float(d["lat"][0]) - 49.9) < 1e-6 and d["lat"].shape[0] == NLAT and d["lon"].shape[0] == NLON
        assert d["time"].units == "months since 1950-01-01" and int(d["time"][0]) == 0 and d["time"].shape[0] == NT
        raw = np.ma.filled(d["swvl1"][:].astype(np.float32), np.nan).reshape(NT, -1)[:, idx]
    X = E.monthly([raw])                                    # negative values missing (the estimator's rule)
    yr = Y0 + np.arange(NT) // 12
    base = (yr >= E.BASE_Y0) & (yr <= E.BASE_Y1)
    calm = (np.arange(NT) % 12) if PLANT == "calendar" else np.zeros(NT, int)      # pooled: one 'month' of 12
    Z = {w: np.full((NT, len(idx)), np.nan, np.float32) for w in WINDOWS}
    jobs = [(X[:, c0:c0 + CHUNK], WINDOWS, calm, base) for c0 in range(0, len(idx), CHUNK)]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for j, res in enumerate(ex.map(_pool_chunk, jobs)):
            c0 = j * CHUNK
            for w, z in res.items():
                Z[w][:, c0:c0 + z.shape[1]] = z
            if j % 40 == 0:
                os.write(2, f"{time.strftime('%H:%M:%S')} pooled chunk {j + 1}/{len(jobs)}\n".encode())
    rec = dict(reused=False, seconds=round(time.time() - t0), workers=workers)
    if PLANT:
        return Z, rec
    os.makedirs(POOLED_DIR, exist_ok=True)
    ym = [(Y0 + m // 12, m % 12 + 1) for m in range(NT)]
    lat = np.round(49.9 - 0.1 * np.arange(NLAT), 1); lon = np.round(-125.3 + 0.1 * np.arange(NLON), 1)
    for w in WINDOWS:
        full = np.full((NT, NLAT * NLON), np.nan, np.float32); full[:, idx] = Z[w]
        part = paths[w] + ".part.nc"                       # a new file replaces any link in place; nothing is written through it
        E.write_index(full, ym, lat, lon, w, part)
        with netCDF4.Dataset(part, "a") as d:
            d.setncattr("standardization", "pooled over all calendar months (one fit per cell), comparison only")
            d.setncattr("author", "the authors")
            d.setncattr("builder", "code/figure_data/derive_s11e_pooled_esmi.py")
            d[f"essmi_{w:02d}m"].method = ("Gaussian kernel CDF of logit(soil moisture), bandwidth of Sheather and Jones "
                                           "(1991), one fit per cell over all calendar months, reference period "
                                           f"{E.BASE_Y0}-{E.BASE_Y1}; domain cells only")
        os.replace(part, paths[w])
        os.write(2, f"wrote {os.path.basename(paths[w])}\n".encode())
    return Z, rec


def calmonth_check(dom, workers, permonth):
    """G1: the calendar-month index recomputed from the soil water on every 25th domain cell against the clipped file."""
    import netCDF4
    from concurrent.futures import ProcessPoolExecutor
    import esmi_index as E
    idx = np.where(dom)[0][::25]
    with netCDF4.Dataset(RAW) as d:
        X = E.monthly([np.ma.filled(d["swvl1"][:].astype(np.float32), np.nan).reshape(NT, -1)[:, idx]])
    yr = Y0 + np.arange(NT) // 12
    base = (yr >= E.BASE_Y0) & (yr <= E.BASE_Y1)
    calm = np.arange(NT) % 12
    jobs = [(X[:, c0:c0 + CHUNK], WINDOWS, calm, base) for c0 in range(0, len(idx), CHUNK)]
    Z = {w: [] for w in WINDOWS}
    with ProcessPoolExecutor(workers) as ex:
        for res in ex.map(_pool_chunk, jobs):
            for w, z in res.items():
                Z[w].append(z)
    out = {}
    for w in WINDOWS:
        z = np.concatenate(Z[w], 1)
        with netCDF4.Dataset(permonth.format(w=w)) as d:
            r = np.ma.filled(d["index"][:].astype(np.float32), np.nan).reshape(NT, -1)[:, idx]
        ok = np.isfinite(z) & np.isfinite(r)
        out[f"m{w:02d}"] = dict(cells=int(len(idx)), n=int(ok.sum()), max_abs=float(np.abs(z[ok] - r[ok]).max()),
                                nan_mismatch=int((np.isfinite(z) != np.isfinite(r)).sum()))
    return out


def main(a):
    import pandas as pd
    import esmi_index as E
    import county_panel as BP
    import august_drought_extent as A
    t0 = time.time()
    hashes = {}
    sums = dict(l.split()[::-1] for l in open(os.path.join(BP.INDEX_DIR, "SHA256SUMS.txt")) if l.strip())
    for w in WINDOWS:
        p = A.PERMONTH.format(w=w); hashes[os.path.basename(p)] = sha(p)
        assert hashes[os.path.basename(p)] == sums[os.path.basename(p)], p
    pm = os.path.join(BP.INDEX_DIR, BP.MASK); hashes[BP.MASK] = sha(pm); assert hashes[BP.MASK] == sums[BP.MASK]
    hashes[os.path.basename(RAW)] = sha(RAW); assert hashes[os.path.basename(RAW)] == RAW_SHA, "the soil water file is not the pinned file"
    hashes[os.path.basename(A.CROPFRAC)] = sha(A.CROPFRAC)
    assert hashes[os.path.basename(A.CROPFRAC)].startswith(A.PINS[os.path.basename(A.CROPFRAC)])
    for rel in PRIOR:
        hashes["results/" + rel] = sha(os.path.join(RESULTS, rel))
    print(f"hashed {len(hashes)} inputs in {time.time() - t0:.0f}s", flush=True)

    dom = BP.read_domain(pm)
    F = np.load(A.CROPFRAC)
    assert [str(c) for c in F["crops"]] == ["corn", "soybean", "winter_wheat", "cotton", "sorghum"]
    w5 = np.where(dom, F["frac"].mean(1).sum(0).astype(np.float64), 0.0)
    idx = np.where(dom)[0]

    g1 = calmonth_check(dom, a.workers, A.PERMONTH)
    print("G1", json.dumps(g1), flush=True)
    if not all(v["max_abs"] <= TOL_REPRO and v["nan_mismatch"] == 0 for v in g1.values()):
        sys.exit(f"REFUSED G1: the soil water does not reproduce the calendar-month files {g1}")

    Zp, prec = pooled_index(dom, a.workers)
    yr = Y0 + np.arange(NT) // 12
    base = (yr >= E.BASE_Y0) & (yr <= E.BASE_Y1)
    g4 = {}
    for w in WINDOWS:
        mb = np.nanmean(Zp[w][base], 0)
        g4[f"m{w:02d}"] = dict(max_abs_cell_baseline_mean=float(np.nanmax(np.abs(mb))),
                               baseline_share_below_m1=float(100 * np.nanmean(Zp[w][base] < DROUGHT) /
                                                             np.mean(np.isfinite(Zp[w][base]))))
    print("G4", json.dumps(g4), flush=True)

    X_ = {}
    for w in WINDOWS:
        k = f"m{w:02d}"
        full = np.full((NY, NLAT * NLON), np.nan); full[:, idx] = Zp[w][AUG]
        X_[("pooled", k)] = full
        X_[("calmonth", k)] = A.aug(A.PERMONTH.format(w=w), "index")
    yrs = np.arange(Y0, Y0 + NY)
    bas_y = (yrs >= E.BASE_Y0) & (yrs <= E.BASE_Y1)
    vals = dict(index="esmi", layer="swvl1 (0-7 cm)", years=[Y0, Y0 + NY - 1], n_augusts=NY, drought=DROUGHT, wet=WET,
                n_domain=int(dom.sum()), bounds9=BOUNDS9, share_bounds=SHARE_BOUNDS, diff_bounds=DIFF_BOUNDS,
                diff_classes=list(DIFF_CLS), pooled={}, calmonth={}, diff={})
    maps = {}
    for (lab, k), X in X_.items():
        v = X[:, dom]; v = v[np.isfinite(v)]
        nfin = np.isfinite(X).sum(0)
        full72 = dom & (nfin == NY)
        mean = np.where(full72, np.nanmean(np.where(np.isfinite(X), X, np.nan), 0), np.nan)
        share = np.where(full72, 100.0 * (X < DROUGHT).sum(0) / NY, np.nan)
        bshare = np.where(full72, 100.0 * (X[bas_y] < DROUGHT).sum(0) / bas_y.sum(), np.nan)
        floor = full72 & ((X[bas_y] < DROUGHT).sum(0) == 0)
        ok = np.isfinite(X) & dom[None]
        ext = dict(drought=A.wshare(X < DROUGHT, ok, w5), extreme=A.wshare(X < -2.0, ok, w5),
                   severe=A.wshare((X >= -2.0) & (X < -1.5), ok, w5), moderate=A.wshare((X >= -1.5) & (X < -1.0), ok, w5),
                   wet=A.wshare(X > WET, ok, w5), wet_extreme=A.wshare(X > 2.0, ok, w5),
                   wet_severe=A.wshare((X > 1.5) & (X <= 2.0), ok, w5), wet_moderate=A.wshare((X > 1.0) & (X <= 1.5), ok, w5))
        i = int(np.argmax(ext["drought"]))
        mf = mean[np.isfinite(mean)]; sf = share[np.isfinite(share)]
        vals[lab][k] = dict(
            classes=A.june_shares(v), cell_august_n=int(v.size), cell_august_mean=float(v.mean()),
            share_below_m1_cell_augusts=float(100 * np.mean(v < DROUGHT)),
            aug_mean_field=dict(cells=int(mf.size), mean=float(mf.mean()), median=float(np.median(mf)),
                                class9=dict(zip(CLS9, hist_share(mf, BOUNDS9))),
                                below_m1_cells_pct=float(100 * np.mean(mf < DROUGHT))),
            aug_drought_share=dict(cells=int(sf.size), mean=float(sf.mean()), median=float(np.median(sf)),
                                   p05=float(np.percentile(sf, 5)), p95=float(np.percentile(sf, 95)),
                                   classes=dict(zip(SHARE_CLS, hist_share(sf, SHARE_BOUNDS))),
                                   ge20_cells_pct=float(100 * np.mean(sf >= 20.0))),
            baseline_share_mapped=float(np.nanmean(bshare)), floor_cells=int(floor.sum()),
            extent={s: x.tolist() for s, x in ext.items()},
            extent_august_mean=float(ext["drought"].mean()), extent_wet_august_mean=float(ext["wet"].mean()),
            extent_p05_p95=[float(x) for x in np.percentile(ext["drought"], [5, 95])],
            extent_august_max=[float(ext["drought"][i]), Y0 + i],
            extent_decades={f"{d0}s": float(ext["drought"][(yrs >= d0) & (yrs <= (d0 + 9 if d0 < 2010 else 2021))].mean())
                            for d0 in range(1950, 2020, 10)})
        maps[f"{lab}_aug_mean_{k}"] = mean.reshape(NLAT, NLON).astype(np.float32)
        maps[f"{lab}_share_{k}"] = share.reshape(NLAT, NLON).astype(np.float32)
        maps[f"{lab}_floor_{k}"] = floor.reshape(NLAT, NLON)
    for w in WINDOWS:
        k = f"m{w:02d}"
        d = (maps[f"pooled_share_{k}"] - maps[f"calmonth_share_{k}"]).astype(np.float32)
        maps[f"diff_share_{k}"] = d
        df = d[np.isfinite(d)].astype(float)
        po, cm = np.array(vals["pooled"][k]["extent"]["drought"]), np.array(vals["calmonth"][k]["extent"]["drought"])
        vals["diff"][k] = dict(cells=int(df.size), mean=float(df.mean()), median=float(np.median(df)),
                               p01=float(np.percentile(df, 1)), p99=float(np.percentile(df, 99)),
                               negative_cells_pct=float(100 * np.mean(df < 0)),
                               classes=dict(zip(DIFF_CLS, hist_share(df, DIFF_BOUNDS))),
                               years_pooled_higher=int((po > cm).sum()),
                               extent_difference_min=float((po - cm).min()), extent_difference_max=float((po - cm).max()),
                               extent_difference_mean=float((po - cm).mean()))
    print("diff percentiles", {k: [round(vals["diff"][k][q], 1) for q in ("p01", "median", "p99")] for k in vals["diff"]})

    # G2: the calendar-month side reproduces the August extent of drought_diagnostics.py and august_drought_extent.py
    ae = pd.read_csv(os.path.join(RESULTS, "diagnostics", "areal_extent.csv"))
    ae = ae[(ae.layer == "swvl1") & (ae.method == "esmi")].set_index("ts")["august_mean"]
    f2 = json.load(open(os.path.join(RESULTS, "figure_values", "fig2_values.json")))
    f2m = np.load(os.path.join(RESULTS, "figure_values", "fig2_maps.npz"))
    g2 = {}
    for w in WINDOWS:
        k = f"m{w:02d}"
        c = vals["calmonth"][k]
        sm = maps[f"calmonth_share_{k}"]; om = f2m[f"permonth_share_{k}"]
        g2[k] = dict(extent_vs_csv=abs(c["extent_august_mean"] - float(ae[k])),
                     series_vs_fig2=float(np.max(np.abs(np.array(c["extent"]["drought"]) -
                                                        np.array(f2["permonth"][k]["extent"]["drought"])))),
                     share_map_vs_fig2=float(np.nanmax(np.abs(sm - om))),
                     share_map_nan_mismatch=int((np.isfinite(sm) != np.isfinite(om)).sum()))
    print("G2", json.dumps(g2), flush=True)
    if not all(g["extent_vs_csv"] <= 1e-4 and g["series_vs_fig2"] <= 1e-9 and g["share_map_vs_fig2"] <= 1e-5
               and g["share_map_nan_mismatch"] == 0 for g in g2.values()):
        sys.exit(f"REFUSED G2: the calendar-month side differs from the August extent of the analysis {g2}")
    # G3: the pooled index is a different index (negative control; the 'calendar' plant must refuse here)
    nat = {lab: vals[lab]["m01"]["cell_august_mean"] for lab in ("pooled", "calmonth")}
    g3 = dict(pooled_aug_mean_m01=nat["pooled"], calmonth_aug_mean_m01=nat["calmonth"])
    print("G3", json.dumps(g3), flush=True)
    if not (nat["pooled"] < -0.3 and abs(nat["calmonth"]) < 0.3):
        sys.exit(f"REFUSED G3: the pooled index does not differ from the calendar-month index in August {g3}")
    if not all(g["max_abs_cell_baseline_mean"] < 0.1 for g in g4.values()):
        sys.exit(f"REFUSED G4: a pooled cell's 1991-2020 mean is not near zero {g4}")
    if PLANT:
        sys.exit(f"plant {PLANT} was not refused")

    # corn's national 3-month ESMI at its evaluation month and the reference years (drought_diagnostics.py)
    s = pd.read_csv(os.path.join(RESULTS, "diagnostics", "national_corn_esmi_m03_eval_by_year.csv")).set_index("year")["national_corn_esmi_m03_eval"]
    ry = json.load(open(os.path.join(RESULTS, "diagnostics", "refyears.json")))
    assert len(s) == NY and sorted(s.nsmallest(4).index.tolist()) == sorted(ry["years"])
    assert int(s.nsmallest(5).index[-1]) == ry["fifth_lowest"]["year"]
    vals["corn_esmi_m03_eval"] = {int(y): float(x) for y, x in s.items()}
    vals["refyears"] = ry
    vals["gates"] = dict(G1_calmonth_reproduced=g1, G2_calmonth_vs_record=g2, G3_negative_control=g3,
                         G4_pooled_baseline=g4)
    vals["pooled_compute"] = prec
    vals["provenance"] = dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        code="code/figure_data/derive_s11e_pooled_esmi.py", code_sha256=sha(os.path.abspath(__file__)),
        estimator="code/esmi_index.py esmi(), trailing(), monthly() (sha256 " + sha(os.path.join(CODE, "esmi_index.py")) + ")",
        inputs_sha256=hashes,
        pooled_files={os.path.basename(POOLED.format(w=w)): dict(path="$CH1_WORK/index/pooled/" + os.path.basename(POOLED.format(w=w)),
                                                                 sha256=sha(POOLED.format(w=w))) for w in WINDOWS},
        calmonth_files={os.path.basename(A.PERMONTH.format(w=w)): "$CH1_WORK/index/" + BP.INDEX_VERSION + "/"
                        + os.path.basename(A.PERMONTH.format(w=w)) for w in WINDOWS})
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "s11e_maps.npz"), lat=np.round(49.9 - 0.1 * np.arange(NLAT), 1),
                        lon=np.round(-125.3 + 0.1 * np.arange(NLON), 1), domain=dom.reshape(NLAT, NLON), **maps)
    with open(os.path.join(OUT, "s11e_values.json"), "w") as f:
        json.dump(vals, f, indent=1)
    print(f"written results/figure_S11/s11e_maps.npz and s11e_values.json in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ the s11e.* keys of data/printed_values.csv
SRC = "data/results/s11e_values.json"
NAME = {"pooled": "pooled ESMI (one kernel fit per cell over all calendar months of 1991-2020)",
        "calmonth": "calendar-month ESMI of record (one kernel fit per cell and calendar month, 1991-2020)"}
TS = {"m01": "1-month", "m03": "3-month", "m06": "6-month"}
CLS9_RANGE = dict(extreme_dry="below -2.0", severe_dry="-2.0 to -1.5", moderate_dry="-1.5 to -1.0",
                  mild_dry="-1.0 to -0.5", normal="-0.5 to 0.5", mild_wet="0.5 to 1.0", moderate_wet="1.0 to 1.5",
                  severe_wet="1.5 to 2.0", extreme_wet="above 2.0")


def keys(v=None):
    """key -> dict(value, unit, n, definition, source) for every s11e.* value, from results/figure_S11/s11e_values.json."""
    v = v or json.load(open(os.path.join(OUT, "s11e_values.json")))
    K = {}

    def add(k, val, unit, n, d):
        K["s11e." + k] = dict(value=val, unit=unit, n=n, definition=d, source=SRC)
    nd = v["n_domain"]
    add("n_domain", nd, "cells", nd, "0.1-degree domain cells (domain mask, CONUS land with a 1-month ESMI)")
    add("n_augusts", v["n_augusts"], "Augusts", v["n_augusts"], "Augusts 1950-2021")
    add("construction_share", 100 * 0.5 * (1 + erf(-1 / sqrt(2))), "percent", None,
        "share of a standard normal below -1.0, 100 Phi(-1)")
    for lab in ("pooled", "calmonth"):
        for k, ts in TS.items():
            x = v[lab][k]; p = f"{lab}.{k}."; who = f"{ts} {NAME[lab]}, 0-7 cm"
            add(p + "extent.august_mean", x["extent_august_mean"], "percent of cropland", 72,
                f"mean over the 72 Augusts 1950-2021 of the cropland-weighted share of domain cells with the {who} below -1.0")
            add(p + "extent.wet_august_mean", x["extent_wet_august_mean"], "percent of cropland", 72,
                f"mean over the 72 Augusts of the cropland-weighted share of domain cells with the {who} above +1.0")
            add(p + "extent.p05", x["extent_p05_p95"][0], "percent of cropland", 72,
                f"5th percentile of the 72 yearly August cropland shares below -1.0, {who}")
            add(p + "extent.p95", x["extent_p05_p95"][1], "percent of cropland", 72,
                f"95th percentile of the 72 yearly August cropland shares below -1.0, {who}")
            add(p + "extent.max", x["extent_august_max"][0], "percent of cropland", 72,
                f"largest August cropland share below -1.0, 1950-2021, {who}")
            add(p + "extent.max_year", x["extent_august_max"][1], "year", 72, f"the August of {p}extent.max")
            for dec, val in x["extent_decades"].items():
                add(p + f"extent.decade.{dec}", val, "percent of cropland", 12 if dec == "2010s" else 10,
                    f"mean August cropland share below -1.0 over the {dec}" + (" (2010-2021)" if dec == "2010s" else "")
                    + f", {who}")
            add(p + "cell_augusts.mean", x["cell_august_mean"], "index units", x["cell_august_n"],
                f"mean of every finite domain cell-August 1950-2021, {who}")
            add(p + "cell_augusts.below_m1", x["share_below_m1_cell_augusts"], "percent of cell-Augusts",
                x["cell_august_n"], f"share of finite domain cell-Augusts 1950-2021 below -1.0, {who}")
            for c in CLS9:
                add(p + f"cell_augusts.class9.{c}", x["classes"][c], "percent of cell-Augusts", x["cell_august_n"],
                    f"share of finite domain cell-Augusts 1950-2021 in class {c} ({CLS9_RANGE[c]}), {who}")
            f = x["aug_mean_field"]
            add(p + "aug_mean_field.mean", f["mean"], "index units", f["cells"],
                f"mean over domain cells with all 72 Augusts of the cell's 1950-2021 August mean, {who}")
            add(p + "aug_mean_field.median", f["median"], "index units", f["cells"],
                f"median over domain cells of the cell's 1950-2021 August mean, {who}")
            add(p + "aug_mean_field.below_m1_cells", f["below_m1_cells_pct"], "percent of cells", f["cells"],
                f"share of domain cells whose 1950-2021 August mean is below -1.0, {who}")
            for c in CLS9:
                add(p + f"aug_mean_field.class9.{c}_area", f["class9"][c], "percent of cells", f["cells"],
                    f"share of domain cells whose 1950-2021 August mean lies in class {c} ({CLS9_RANGE[c]}), {who}")
            s = x["aug_drought_share"]
            for q in ("mean", "median", "p05", "p95"):
                add(p + f"aug_drought_share.{q}", s[q], "percent of Augusts", s["cells"],
                    f"{q} over domain cells of the share of the 72 Augusts 1950-2021 below -1.0, {who}")
            add(p + "aug_drought_share.ge20_cells", s["ge20_cells_pct"], "percent of cells", s["cells"],
                f"share of domain cells with 20% or more of the 72 Augusts below -1.0, {who}")
            for c, val in s["classes"].items():
                add(p + f"aug_drought_share.class_{c}_cells", val, "percent of cells", s["cells"],
                    f"share of domain cells whose share of the 72 Augusts below -1.0 falls in class {c} (percent of "
                    f"Augusts), {who}")
            add(p + "baseline_share_mapped", x["baseline_share_mapped"], "percent of Augusts", s["cells"],
                f"mean over mapped cells of the share of the 30 Augusts 1991-2020 below -1.0, {who}")
            add(p + "floor_cells", x["floor_cells"], "cells", s["cells"],
                f"mapped cells with no August of 1991-2020 below -1.0, {who}")
    for k, ts in TS.items():
        x = v["diff"][k]; p = f"diff.{k}."
        who = f"{ts} pooled minus calendar-month ESMI, 0-7 cm"
        for q in ("mean", "median", "p01", "p99"):
            add(p + f"share.{q}", x[q], "percentage points", x["cells"],
                f"{q} over domain cells of the share of the 72 Augusts below -1.0, {who}")
        add(p + "share.negative_cells", x["negative_cells_pct"], "percent of cells", x["cells"],
            f"share of domain cells where the pooled index puts fewer of the 72 Augusts below -1.0 than the calendar-month index ({ts})")
        for c, val in x["classes"].items():
            add(p + f"share.class_{c}_cells", val, "percent of cells", x["cells"],
                f"share of domain cells whose difference in Augusts below -1.0 falls in class {c} (percentage points), {who}")
        add(p + "years_pooled_higher", x["years_pooled_higher"], "Augusts", 72,
            f"Augusts 1950-2021 in which the pooled index puts a larger share of cropland below -1.0 than the calendar-month index ({ts})")
        for q in ("min", "max", "mean"):
            add(p + f"extent_difference.{q}", x[f"extent_difference_{q}"], "percentage points of cropland", 72,
                f"{q} over the 72 Augusts of the pooled minus calendar-month cropland share below -1.0 ({ts})")
        g = v["gates"]["G4_pooled_baseline"][k]
        add(f"pooled.{k}.baseline_all_months_below_m1", g["baseline_share_below_m1"], "percent of cell-months", None,
            f"share of the finite domain cell-months of 1991-2020 (all calendar months) below -1.0 under the {ts} pooled ESMI")
        g = v["gates"]["G1_calmonth_reproduced"][k]
        add(f"check.calmonth_reproduced.{k}.max_abs", g["max_abs"], "index units", g["n"],
            f"largest absolute difference between the {ts} calendar-month ESMI recomputed from the soil water "
            f"(every 25th domain cell) and the clipped file")
    ry = v["refyears"]
    for y, val in zip(ry["years"], ry["values"]):
        add(f"corn_m03_eval.{y}", val, "index units", 72,
            f"national crop-weighted 3-month ESMI 0-7 cm at corn's evaluation month, {y} (a reference year)")
    add("corn_m03_eval.fifth_lowest", ry["fifth_lowest"]["value"], "index units", 72,
        f"fifth-lowest national corn 3-month ESMI at its evaluation month, {ry['fifth_lowest']['year']}")
    add("corn_m03_eval.fifth_lowest_year", ry["fifth_lowest"]["year"], "year", 72, "the year of corn_m03_eval.fifth_lowest")
    return K


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--prepare-raw", action="store_true", help="prepare the study-box soil water from annual inputs")
    args = ap.parse_args()
    if args.prepare_raw:
        prepare_raw()
    else:
        main(args)
