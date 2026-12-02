
"""Share of the 1991-2020 cell-months of the domain at or below -0.8, -1.0, -1.5 and -2.0 of the 0-7 cm ESMI at 1, 3, 6, 9 and 12 months, written to the values table; and, per domain cell, the share of the 1991-2020 months at the index limit of plus or minus 4.75, located by state.
Usage: index_threshold_share.py DIR [--dry] [--selftest] (DIR holds the index files of county_panel.py and its domain mask)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import numpy as np
import county_panel as BP
import values_ledger as NL

THRESHOLDS = (-0.8, -1.0, -1.5, -2.0)
WINDOWS = (1, 3, 6, 9, 12)
BASE0, BASE1 = 1991, 2020
LIMIT, NOTE2_SHARE = 4.75, 0.05

INDEX = BP.INDEX
T0, T1 = (BASE0 - 1950) * 12, (BASE1 - 1950 + 1) * 12
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "panel")

def tkey(t):
    return ("minus" if t < 0 else "") + f"{abs(t):.1f}".replace(".", "p")

def shares(Z, dom):
    X = Z[:, dom]
    fin = np.isfinite(X); n = int(fin.sum())
    return {t: (float((X[fin] <= t).sum() / n), n) for t in THRESHOLDS}

def limit_share(Z, dom):
    X = Z[:, dom]; fin = np.isfinite(X)
    return np.where(fin.sum(0) > 0, (fin & (np.abs(np.where(fin, X, 0)) >= LIMIT)).sum(0) / np.maximum(fin.sum(0), 1), np.nan)

def selftest():
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((360, 50)).astype(np.float32); dom = np.ones(50, bool)
    s = shares(Z, dom)
    ok_norm = bool(all(abs(s[t][0] - p) < 0.01 for t, p in ((-0.8, 0.2119), (-1.0, 0.1587), (-1.5, 0.0668), (-2.0, 0.0228))))
    Z2 = Z.copy(); Z2[:, 0] = 4.753424
    ls = limit_share(Z2, dom)
    ok_lim = bool(ls[0] == 1.0 and (ls[1:] < NOTE2_SHARE).all())
    Z3 = Z - 1.0
    ok_shift = bool(shares(Z3, dom)[-1.0][0] > 0.45)
    ok = ok_norm and ok_lim and ok_shift
    print(json.dumps(dict(normal_shares=ok_norm, planted_limit_cell=ok_lim, planted_shift=ok_shift, pass_=ok)))
    return ok

def cell_states(dom):
    import geopandas as gpd, shapely
    g = gpd.read_file(BP.COUNTIES); g = g[~g.STATEFP.isin(BP.NON_CONUS_STATEFP)].to_crs(4326)
    st = g.dissolve("STUSPS").reset_index()
    lo, la = np.meshgrid(BP.LON, BP.LAT); lo, la = lo.ravel()[dom], la.ravel()[dom]
    out = np.full(len(lo), "", object)
    for s, geom in zip(st.STUSPS, st.geometry):
        out[shapely.contains_xy(geom, lo, la)] = s
    return out

def main():
    import netCDF4
    d = sys.argv[1]
    assert selftest(), "selftest failed"
    dom = BP.read_domain(os.path.join(d, BP.MASK))
    keys, note2 = {}, {}
    states = cell_states(dom)
    lat = np.repeat(BP.LAT, BP.NCOL)[dom]; lon = np.tile(BP.LON, BP.NROW)[dom]
    for w in WINDOWS:
        fn = os.path.join(d, BP.BOX.format(L="swvl1", w=w))
        with netCDF4.Dataset(fn) as nc:
            assert np.abs(nc["lat"][:] - BP.LAT).max() < 1e-6 and np.abs(nc["lon"][:] - BP.LON).max() < 1e-6
            ZA = np.ma.filled(nc["index"][:].astype(np.float32), np.nan).reshape(BP.NT, -1)
        Z = ZA[T0:T1]
        ZO = np.concatenate([ZA[:T0], ZA[T1:]])
        for t, (v, n) in shares(Z, dom).items():
            keys[f"index.threshold_share.{tkey(t)}.m{w:02d}"] = dict(
                value=round(100 * v, 4), unit="percent", n=n,
                definition=(f"percent of the {BASE0}-{BASE1} cell-months of the CONUS domain mask (finite values) at which the swvl1 "
                            f"(0-7 cm) ESMI at the {w}-month window is at or below {t}; Sheather-Jones kernel "
                            "ESMI on the analysis box"),
                source=f"code/index_threshold_share.py on {BP.BOX.format(L='swvl1', w=w)}",
                line=f"index_threshold_share.py:{[i for i, l in enumerate(open(__file__), 1) if 'X[fin] <= t' in l][0]}")
        ls = limit_share(Z, dom)
        hi = ls > NOTE2_SHARE
        by_state = {}
        for s in states[hi]:
            by_state[s or "outside"] = by_state.get(s or "outside", 0) + 1
        note2[f"m{w:02d}"] = dict(n_mask_cells=int(dom.sum()), n_cells_above=int(hi.sum()),
                                  share_cells_above=float(hi.mean()), max_cell_share=float(np.nanmax(ls)),
                                  mean_cell_share=float(np.nanmean(ls)),
                                  n_cells_any_limit=int((ls > 0).sum()),
                                  cells_above_by_state=dict(sorted(by_state.items(), key=lambda kv: -kv[1])),
                                  lat_range_above=[float(lat[hi].min()), float(lat[hi].max())] if hi.any() else None,
                                  lon_range_above=[float(lon[hi].min()), float(lon[hi].max())] if hi.any() else None,
                                  max_abs_index_baseline=float(np.nanmax(np.abs(Z[:, dom]))))
        lo_ = limit_share(ZO, dom); ho = lo_ > NOTE2_SHARE; bs = {}
        for s_ in states[ho]:
            bs[s_ or "outside"] = bs.get(s_ or "outside", 0) + 1
        note2[f"m{w:02d}"]["outside_baseline_context"] = dict(
            months="1950-1990 and 2021-2024", n_cells_above=int(ho.sum()), max_abs_index=float(np.nanmax(np.abs(ZO[:, dom]))),
            cells_above_by_state=dict(sorted(bs.items(), key=lambda kv: -kv[1])))
        print(time.strftime("%H:%M:%S"), f"m{w:02d}", {k: keys[k]["value"] for k in keys if k.endswith(f"m{w:02d}")},
              f"note2 cells above {int(hi.sum())}", flush=True)
    os.makedirs(RES, exist_ok=True)
    json.dump(dict(limit=LIMIT, share_threshold=NOTE2_SHARE, baseline=[BASE0, BASE1], layer="swvl1", by_window=note2,
                   source_dir=d), open(os.path.join(RES, "index_limit.json"), "w"), indent=1)
    json.dump(keys, open(os.path.join(RES, "threshold_share_keys.json"), "w"), indent=1)
    if "--dry" in sys.argv:
        return
    lock = NL.LEDGER + ".lockdir"
    for _ in range(120):
        try:
            os.mkdir(lock); break
        except FileExistsError:
            time.sleep(1)
    else:
        raise TimeoutError(lock)
    try:
        NL.add(keys); print("written", len(keys))
    finally:
        os.rmdir(lock)

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    main()
