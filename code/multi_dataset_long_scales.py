
"""The 9- and 12-month columns of the multi-dataset comparison.
Stages: stage, cropat, clip, cropfrac, county, controls, sample, stats.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import sys, json, shutil, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_dataset as H
import county_statistics as BS
INDEX = H.INDEX

LANE = os.environ.get("CH1_MULTI_DATASET_LONG_SCALES_DIR", WORK + "/multi_dataset_long_scales_cache")
H.WD = LANE
H.CROPAT_LOCAL = LANE + "/cropat"
NASI = H.NAS_OUT
H.NAS_OUT = NASI + "/ts912"
OUT = os.path.join(H.RES, "multi_dataset", "ts912")
SURF3 = (H.REF, "cci", "gleam_sms")
NEW_W = (9, 12)
E5_GRID = {w: H.BP.BOX.format(L="swvl1", w=w) for w in (3,) + NEW_W}
STAGE = {
    "grid_era5.npz": (NASI, NASI), "grid_gleam.npz": (NASI, NASI), "grid_cci.npz": (NASI, NASI),
    "county_arrays.npz": (NASI, NASI), f"{INDEX}_cci_sm_m03.npz": (NASI, NASI), f"{INDEX}_gleam_SMs_m03.npz": (NASI, NASI),
    "county_panel_r2.parquet": (H.BP.PANEL_OUT,) * 2,
    **{E5_GRID[w]: (H.BP.INDEX_DIR,) * 2 for w in E5_GRID}}
CROPAT_NAS = H.BP.CROPAT
PY0, PY1 = 1950, 2021

def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)

def save(obj, name):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

def load(name):
    return json.load(open(os.path.join(OUT, name)))

def lane(*p):
    return H.wd(*p)

def stage_copy(name):
    src, sums = STAGE[name]
    want = dict(l.split()[::-1] for l in open(os.path.join(sums, "SHA256SUMS.txt")) if l.strip())[name]
    dst = lane(name)
    if os.path.exists(dst) and H.sha256(dst) == want:
        log(f"skip {name}"); return
    shutil.copyfile(os.path.join(src, name), dst + ".part"); os.replace(dst + ".part", dst)
    assert H.sha256(dst) == want, f"sha256 mismatch {name}"
    log(f"staged {name}")

def stage_cropat(y0, y1):
    for sub, stem in (("CropDensity_NetCDF4", "CropDensity"), ("CropType_NetCDF4", "CropType")):
        os.makedirs(os.path.join(H.CROPAT_LOCAL, sub), exist_ok=True)
        for y in range(y0, y1 + 1):
            s = os.path.join(CROPAT_NAS, sub, f"{stem}_{y}.nc4"); d = os.path.join(H.CROPAT_LOCAL, sub, f"{stem}_{y}.nc4")
            if os.path.exists(d) and os.path.getsize(d) == os.path.getsize(s):
                continue
            shutil.copyfile(s, d + ".part"); os.replace(d + ".part", d)
            assert os.path.getsize(d) == os.path.getsize(s), d
    log(f"cropat {y0}-{y1}")

def _cropfrac_job(a):
    H.WD, H.CROPAT_LOCAL = LANE, LANE + "/cropat"
    return H._cropfrac_year(a)

def stage_cropfrac():
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(os.path.join(LANE, "cropfrac"), exist_ok=True)
    todo = []
    for y in range(PY0, PY1 + 1):
        gn = ["era5"] + (["gleam", "cci"] if H.W0 <= y <= H.W1 else [])
        if not all(os.path.exists(lane("cropfrac", f"{g}_{y}.npy")) for g in gn):
            todo.append((y, gn))
    with ProcessPoolExecutor(min(16, os.cpu_count())) as ex:
        for year, res in ex.map(_cropfrac_job, todo):
            for g, F in res.items():
                H.asave(lane("cropfrac", f"{g}_{year}.npy"), F)
    log(f"cropfrac {len(todo)} years")

def era5_X(w):
    import netCDF4
    with netCDF4.Dataset(lane(E5_GRID[w])) as d:
        return np.ma.filled(d["index"][:].astype(np.float32), np.nan).reshape(900, -1)

def stage_county(plant=False):
    evm = H.county_set()
    arr = {}
    A, fips = H.load_A("era5")
    if plant:
        r = int(np.where(fips == 17113)[0][0]); A = A.copy()
        lo, hi = A.indptr[r], A.indptr[r + 1]; k = lo + int(np.argmax(A.data[lo:hi])); A.data[k] *= 1.01
    yrs = np.arange(PY0, PY1 + 1)
    for w in (3,) + NEW_W:
        X = era5_X(w)
        for c in H.CROPS:
            V0, V1 = H.county_values("era5", A, fips, c, yrs, X, lambda y: (y - 1950) * 12, evm[c])
            arr[f"e5full|{c}|{w}|V0"], arr[f"e5full|{c}|{w}|V1"] = V0, V1
        del X
        log(f"county era5 m{w:02d}")
    if not plant:
        yw = np.arange(H.W0, H.W1 + 1)
        for s, (prod, var) in (("cci", ("cci", "sm")), ("gleam_sms", ("gleam", "SMs"))):
            A, fips = H.load_A(prod)
            for w in (3,) + NEW_W:
                X, _ = H.load_clip(prod, var, w)
                for c in H.CROPS:
                    V0, V1 = H.county_values(prod, A, fips, c, yw, X, lambda y: (y - H.GRID_Y0) * 12, evm[c])
                    arr[f"{s}|{c}|{w}"] = V1
                del X
                log(f"county {s} m{w:02d}")
    name = lane("ts912_county_plant.npz" if plant else "ts912_county.npz")
    np.savez_compressed(name, **arr, **{f"fips|{c}": evm[c].index.values for c in H.CROPS})
    if not plant:
        os.makedirs(OUT, exist_ok=True)
        save(dict(sha256=H.to_nas(name)), "county.json")

def load_county(plant=False):
    z = np.load(lane("ts912_county_plant.npz" if plant else "ts912_county.npz"))
    return {k: z[k] for k in z.files}

def window_arrays(cz):
    arr = H.load_arrays()
    i0, i1 = H.W0 - PY0, H.W1 - PY0 + 1
    for c in H.CROPS:
        assert (cz[f"fips|{c}"] == arr[("fips", c)]).all()
        for w in NEW_W:
            arr[(c, H.REF, w)] = cz[f"e5full|{c}|{w}|V1"][:, i0:i1].astype(np.float64)
            for s in ("cci", "gleam_sms"):
                arr[(c, s, w)] = cz[f"{s}|{c}|{w}"].astype(np.float64)
    return arr

def eq_nan(a, b):
    return (a == b) | (np.isnan(a) & np.isnan(b))

PCOL3 = H.PANEL_COL[H.REF].format(w=3)

def panel():
    import pandas as pd
    return pd.read_parquet(lane("county_panel_r2.parquet"), columns=["FIPS", "crop", "year", "yield_anomaly", PCOL3])

def control_a(cz, p):
    arr = H.load_arrays()
    i0, i1 = H.W0 - PY0, H.W1 - PY0 + 1
    out = {}
    for c in H.CROPS:
        fp = cz[f"fips|{c}"]; q = p[p.crop == c]
        ri, ti = np.searchsorted(fp, q.FIPS.values), q.year.values - PY0
        P = np.full((len(fp), PY1 - PY0 + 1), np.nan, np.float32); P[ri, ti] = q[PCOL3].values.astype(np.float32)
        m = np.zeros(P.shape, bool); m[ri, ti] = True
        V0 = cz[f"e5full|{c}|3|V0"]
        e = dict(panel_county_years=int(m.sum()), panel_differ=int((~eq_nan(V0[m], P[m])).sum()))
        for s in ("cci", "gleam_sms"):
            e[f"{s}_differ"] = int((~eq_nan(cz[f"{s}|{c}|3"].astype(np.float64), arr[(c, s, 3)])).sum())
        mw = m[:, i0:i1]
        e["e5_window_differ"] = int((~eq_nan(V0[:, i0:i1].astype(np.float64)[mw], arr[(c, H.REF, 3)][mw])).sum())
        e["e5_window_outside_panel_finite"] = int(np.isfinite(arr[(c, H.REF, 3)][~mw]).sum())
        S3 = H.samples(arr)[(c, 3)]
        e["e5_rule_changes_in_3m_sample"] = int((~eq_nan(cz[f"e5full|{c}|3|V1"][:, i0:i1], V0[:, i0:i1]) & S3).sum())
        out[c] = e
    ok = all(v["panel_differ"] == 0 and v["cci_differ"] == 0 and v["gleam_sms_differ"] == 0 and v["e5_window_differ"] == 0 and v["e5_window_outside_panel_finite"] == 0 for v in out.values())
    return dict(per_crop=out, pass_=ok)

def control_c(cz, p, shift=False):
    import pandas as pd
    h = pd.read_csv(os.path.join(H.RES, "long_time_scales", "coupling_per_county_tscale.csv.gz"))
    h = h[h.month == "eval"]
    out = {}
    for c in H.CROPS:
        fp = cz[f"fips|{c}"]; q = p[p.crop == c]
        ri, ti = np.searchsorted(fp, q.FIPS.values), q.year.values - PY0
        Y = np.full((len(fp), PY1 - PY0 + 1), np.nan); Y[ri, ti] = q.yield_anomaly.values
        for w in NEW_W:
            X = cz[f"e5full|{c}|{w}|V0"].astype(np.float64)
            if shift and w == 9:
                X = np.roll(X, 1, axis=1)
            r, n, _, _ = BS.family_stats(X, Y)
            hh = h[(h.crop == c) & (h.series == f"{INDEX}_swvl1_m{w:02d}")].set_index("FIPS").r.reindex(fp).values
            d = np.abs(r - hh)
            out[f"{c}.m{w:02d}"] = dict(n=int(len(fp)), both_finite=int((np.isfinite(r) & np.isfinite(hh)).sum()),
                                        finite_mismatch=int((np.isfinite(r) != np.isfinite(hh)).sum()),
                                        max_abs_diff=float(np.nanmax(d)) if np.isfinite(d).any() else 0.0)
    ok = all(v["finite_mismatch"] == 0 and v["max_abs_diff"] <= 1e-9 for v in out.values())
    return dict(per_crop=out, pass_=ok)

def stage_controls():
    p = panel()
    cz = load_county()
    a = control_a(cz, p)
    a_pl = control_a(load_county(plant=True) | {k: v for k, v in cz.items() if not k.startswith("e5full")}, p)
    c = control_c(cz, p)
    c_pl = control_c(cz, p, shift=True)
    res = dict(a=a, a_plant=dict(pass_=a_pl["pass_"], corn_panel_differ=a_pl["per_crop"]["corn"]["panel_differ"]),
               c=c, c_plant=dict(pass_=c_pl["pass_"]),
               pass_=bool(a["pass_"] and c["pass_"]), plants_fire=bool(not a_pl["pass_"] and not c_pl["pass_"]))
    save(res, "controls.json")
    log(json.dumps(dict(a=a["pass_"], c=c["pass_"], plants_fire=res["plants_fire"])))
    log(json.dumps(a["per_crop"])); log(json.dumps({k: v["max_abs_diff"] for k, v in c["per_crop"].items()}))

def samples_new(arr):
    S = H.samples(arr)
    for c in H.CROPS:
        in3 = S[(c, 3)].any(1)
        for w in NEW_W:
            m = np.isfinite(arr[(c, "yield_anomaly")])
            for s in SURF3:
                m &= np.isfinite(arr[(c, s, w)])
            keep = (m.sum(1) >= H.MIN_JOINT) & in3
            S[(c, w)] = m & keep[:, None]
    return S

def stage_sample():
    arr = window_arrays(load_county()); S = samples_new(arr)
    out = {}
    for c in H.CROPS:
        st = arr[("fips", c)] // 1000
        out[c] = {f"m{w:02d}": dict(n_counties=int(S[(c, w)].any(1).sum()), n_states=int(np.unique(st[S[(c, w)].any(1)]).size),
                                    n_county_years=int(S[(c, w)].sum())) for w in (3, 6) + NEW_W}
        cz = load_county() if c == H.CROPS[0] else cz
        for w in NEW_W:
            v0 = cz[f"e5full|{c}|{w}|V0"][:, H.W0 - PY0:H.W1 - PY0 + 1]; v1 = cz[f"e5full|{c}|{w}|V1"][:, H.W0 - PY0:H.W1 - PY0 + 1]
            oth = np.isfinite(arr[(c, "yield_anomaly")]) & np.isfinite(arr[(c, "cci", w)]) & np.isfinite(arr[(c, "gleam_sms", w)])
            out[c][f"m{w:02d}"]["e5_cover_rule_removed"] = int((np.isfinite(v0) & ~np.isfinite(v1) & oth).sum())
    save(out, "sample.json")
    log(json.dumps(out))

def run_crop_stats(arr, S, windows, strata, c, U, cnt):
    saved = (H.WINDOWS, H.STRATA, H.SERIES)
    H.WINDOWS, H.STRATA, H.SERIES = windows, strata, SURF3
    try:
        out, _ = H.crop_stats(arr, S, H.strata_table(), c, U, cnt)
    finally:
        H.WINDOWS, H.STRATA, H.SERIES = saved
    return out

def same(v, w):
    if isinstance(v, float) or isinstance(w, float):
        return v == w or (isinstance(v, float) and isinstance(w, float) and np.isnan(v) and np.isnan(w))
    return v == w

def compare_cell(a, b, counts=True):
    bad = [f for f in (("n", "n_states", "resolved", "grey") + (("n_agree", "n_depart") if counts else ())) if not same(a[f], b[f])]
    for s in SURF3:
        bad += [f"{s}.{f}" for f, v in a["series"][s].items() if not same(v, b["series"][s][f])]
    if "strat" in a:
        bad += [f"strat.{f}" for f in ("diff", "ci", "tri", "reference") if not same(a["strat"][f], b["strat"][f])]
    return bad

def stage_stats():
    arr = window_arrays(load_county()); S = samples_new(arr)
    held = json.load(open(os.path.join(H.OUT, "stats.json")))
    U, cnt = BS.state_draws([set(arr[("fips", c)] // 1000) for c in H.CROPS])
    norm = lambda o: json.loads(json.dumps(o, default=lambda x: x.item() if hasattr(x, "item") else str(x)))

    ctl, ok = {}, True
    for c in H.CROPS:
        o = norm(run_crop_stats(arr, S, (3, 6), ["all", "ts_m06"], c, U, cnt))
        bad = compare_cell(o["cells"]["ts_m06"], held[c]["cells"]["ts_m06"]) + \
            [f"all.{x}" for x in compare_cell(o["cells"]["all"], held[c]["cells"]["all"], counts=False)]
        ctl[c] = bad; ok &= not bad
    arr_pl = dict(arr); X = arr[("corn", H.REF, 6)].copy()
    i = int(np.argmax(S[("corn", 6)].sum(1)))
    X[i] = X[i] + np.linspace(0.0, 1.0, X.shape[1])
    arr_pl[("corn", H.REF, 6)] = X
    o = norm(run_crop_stats(arr_pl, S, (3, 6), ["all", "ts_m06"], "corn", U, cnt))
    plant_fires = bool(compare_cell(o["cells"]["ts_m06"], held["corn"]["cells"]["ts_m06"]))
    save(dict(per_crop=ctl, pass_=bool(ok), plant_fires=plant_fires), "stats_control.json")
    log(f"control b: pass {ok}, plant fires {plant_fires}, {ctl}")
    assert ok and plant_fires, "control (b) failed; no 9- or 12-month statistic computed"

    strata = ["all", "ts_m09", "ts_m12"]
    res = {c: norm(run_crop_stats(arr, S, (3,) + NEW_W, strata, c, U, cnt)) for c in H.CROPS}
    allbad = {c: compare_cell(res[c]["cells"]["all"], held[c]["cells"]["all"], counts=False) for c in H.CROPS}
    assert not any(allbad.values()), f"the 3-month reference of this call differs from stats.json: {allbad}"
    cells = {c: {k: res[c]["cells"][k] for k in ("ts_m09", "ts_m12")} for c in H.CROPS}
    save(dict(cells=cells, reference_all={c: res[c]["cells"]["all"]["series"][H.REF]["mean"] for c in H.CROPS}), "stats.json")
    log(json.dumps({c: {k: (v["n"], v["resolved"], round(v["series"][H.REF]["mean"], 3), v["strat"]["tri"], v["n_agree"], v["n_depart"])
                        for k, v in cells[c].items()} for c in H.CROPS}))

if __name__ == "__main__":
    os.makedirs(LANE, exist_ok=True)
    st, args = sys.argv[1], sys.argv[2:]
    if st == "stage": stage_copy(args[0])
    elif st == "cropat": stage_cropat(int(args[0]), int(args[1]))
    elif st == "clip": H.stage_clip(args[0], args[1], int(args[2]), int(args[3]) if len(args) > 3 else None)
    elif st == "cropfrac": stage_cropfrac()
    elif st == "county": stage_county(plant="--plant" in args)
    elif st == "controls": stage_controls()
    elif st == "sample": stage_sample()
    elif st == "stats": stage_stats()
    else: raise SystemExit(f"unknown stage {st}")
