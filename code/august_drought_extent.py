
"""August drought on the cropland domain from the 0-7 cm ESMI at 1, 3 and 6 months, 1950 to 2021: per cell, the share of Augusts with the ESMI below -1.0; per August, the cropland-weighted share of the domain below -1.0 and above +1.0, which must reproduce the August mean of the areal extent of drought_diagnostics.py; and the reference drought years, the four years of lowest national crop-weighted 3-month ESMI at corn's evaluation month, with the rank of 1988. Writes results/figure_values/fig2_values.json.
Usage: august_drought_extent.py [--out DIR]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib, time
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import netCDF4

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
NAS = WORK + ""
sys.path.insert(0, HERE)
import county_panel as BP
INDEX = BP.INDEX
PERMONTH = BP.INDEX_DIR + "/" + BP.BOX.format(L="swvl1", w=1).replace("_m01_", "_m{w:02d}_")
CROPFRAC = NAS + "/panel/cropfrac_0p1_1950_2021.npz"
PINS = {"cropfrac_0p1_1950_2021.npz": "a5fc01f385759ae8462c"}
Y0, Y1, NY = 1950, 2021, 72
AUG = slice(7, 12 * NY, 12)
DROUGHT, WET = -1.0, 1.0
WINDOWS = (1, 3, 6)
BOUNDS = [-3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0]
HIST_EDGES = np.linspace(-3.5, 3.5, 51)
TOL_EXTENT = 1e-4
PLANT = os.environ.get("F2D_PLANT", "")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()

def aug(path, var):
    with netCDF4.Dataset(path) as d:
        assert abs(float(d["lat"][0]) - 49.9) < 1e-6 and d["lat"].shape[0] == 261 and d["lon"].shape[0] == 590
        assert int(d["time"][7]) == 7
        a = np.ma.filled(d[var][AUG].astype(np.float32), np.nan)
    assert a.shape == (NY, 261, 590)
    return a.reshape(NY, -1).astype(np.float64)

def june_shares(v):
    n = v.size
    return dict(extreme_dry=100 * np.sum(v < -2.0) / n, severe_dry=100 * np.sum((v >= -2.0) & (v < -1.5)) / n,
                moderate_dry=100 * np.sum((v >= -1.5) & (v < -1.0)) / n, mild_dry=100 * np.sum((v >= -1.0) & (v < -0.5)) / n,
                normal=100 * np.sum((v >= -0.5) & (v <= 0.5)) / n, mild_wet=100 * np.sum((v > 0.5) & (v <= 1.0)) / n,
                moderate_wet=100 * np.sum((v > 1.0) & (v <= 1.5)) / n, severe_wet=100 * np.sum((v > 1.5) & (v <= 2.0)) / n,
                extreme_wet=100 * np.sum(v > 2.0) / n)

def inset4(m):
    return dict(sev=100 * float((m < -1.5).mean()), mod=100 * float(((m >= -1.5) & (m < -0.5)).mean()),
                nrm=100 * float(((m >= -0.5) & (m < 0.5)).mean()), wet=100 * float((m >= 0.5).mean()))

def wshare(mask, ok, w):
    num = (mask & ok) @ w; den = ok @ w
    return 100 * num / den

def main(out):
    t0 = time.time()
    hashes = {}
    sums = dict(l.split()[::-1] for l in open(os.path.join(BP.INDEX_DIR, "SHA256SUMS.txt")) if l.strip())
    for name, p in [(os.path.basename(PERMONTH.format(w=w)), PERMONTH.format(w=w)) for w in WINDOWS] + \
                   [(BP.MASK, os.path.join(BP.INDEX_DIR, BP.MASK)), (os.path.basename(CROPFRAC), CROPFRAC)]:
        hashes[name] = sha(p)
        assert hashes[name].startswith(PINS[name]) if name in PINS else hashes[name] == sums[name], f"{name} is not the pinned file"
    print(f"hashed {len(hashes)} inputs in {time.time() - t0:.0f}s", flush=True)

    dom = BP.read_domain(os.path.join(BP.INDEX_DIR, BP.MASK))
    F = np.load(CROPFRAC)
    assert [str(c) for c in F["crops"]] == ["corn", "soybean", "winter_wheat", "cotton", "sorghum"]
    w5 = F["frac"].mean(1).sum(0).astype(np.float64)
    w = np.where(dom, w5, 0.0)

    M = {wd: aug(PERMONTH.format(w=wd), "index") for wd in WINDOWS}

    vals, maps = dict(inputs_sha256=hashes, n_augusts=NY, years=[Y0, Y1], drought=DROUGHT, n_domain=int(dom.sum())), {}
    vals["index"], vals["permonth"] = INDEX, {}
    for wd in WINDOWS:
        k = f"m{wd:02d}"
        for lab, X in (("permonth", M[wd]),):
            v = X[:, dom]; v = v[np.isfinite(v)]
            cnt, _ = np.histogram(np.clip(v, HIST_EDGES[0], HIST_EDGES[-1]), HIST_EDGES)
            vals[lab].setdefault(k, {}).update(
                hist_counts=cnt.tolist(), hist_n=int(v.size), n_below_edge=int((v < HIST_EDGES[0]).sum()),
                n_above_edge=int((v > HIST_EDGES[-1]).sum()), classes=june_shares(v), mean=float(v.mean()))

        okM = np.isfinite(M[wd])
        nfin = okM.sum(0)
        sh = np.where(dom & (nfin == NY), 100 * ((M[wd] < DROUGHT) & okM).sum(0) / np.maximum(nfin, 1), np.nan)
        maps[f"permonth_share_{k}"] = sh.reshape(261, 590).astype(np.float32)
        vals["permonth"][k]["share_cells"] = int(np.isfinite(sh).sum())
        vals["permonth"][k]["share_mean"] = float(np.nanmean(sh))
        vals["permonth"][k]["share_median"] = float(np.nanmedian(sh))

        for lab, X in (("permonth", M[wd] + 0.5 if PLANT == "shift" else M[wd]),):
            ok = np.isfinite(X) & dom[None]
            ser = dict(drought=wshare(X < DROUGHT, ok, w), extreme=wshare(X < -2.0, ok, w),
                       severe=wshare((X >= -2.0) & (X < -1.5), ok, w), moderate=wshare((X >= -1.5) & (X < -1.0), ok, w),
                       wet=wshare(X > WET, ok, w), wet_extreme=wshare(X > 2.0, ok, w),
                       wet_severe=wshare((X > 1.5) & (X <= 2.0), ok, w), wet_moderate=wshare((X > 1.0) & (X <= 1.5), ok, w))
            vals[lab][k]["extent"] = {s: v.tolist() for s, v in ser.items()}
            vals[lab][k]["extent_august_mean"] = float(ser["drought"].mean())
            vals[lab][k]["extent_wet_august_mean"] = float(ser["wet"].mean())
            i = int(np.argmax(ser["drought"]))
            vals[lab][k]["extent_august_max"] = [float(ser["drought"][i]), Y0 + i]

    ae = pd.read_csv(os.path.join(RES, "diagnostics", "areal_extent.csv"))
    ae = ae[(ae.layer == "swvl1") & (ae.method == INDEX)]
    gate_ext = {}
    for _, r in ae.iterrows():
        mine = vals["permonth"][r.ts]["extent_august_mean"]
        gate_ext[f"{r.method}.{r.ts}"] = [float(r.august_mean), mine, abs(mine - r.august_mean) <= TOL_EXTENT]
    vals["gate_extent"] = gate_ext
    if not all(g[2] for g in gate_ext.values()):
        sys.exit(f"REFUSED: August extent differs from areal_extent.csv: {gate_ext}")

    s = pd.read_csv(os.path.join(RES, "diagnostics", f"national_corn_{INDEX}_m03_eval_by_year.csv")).set_index("year")[f"national_corn_{INDEX}_m03_eval"]
    assert len(s) == NY and s.index.min() == Y0 and s.index.max() == Y1
    if PLANT == "refyears":
        s = s.copy(); s.loc[1988] = -5.0
    ry = json.load(open(os.path.join(RES, "diagnostics", "refyears.json")))
    low4 = sorted(s.nsmallest(4).index.tolist())
    if low4 != sorted(ry["years"]):
        sys.exit(f"REFUSED: four lowest years {low4} differ from refyears.json {ry['years']}")
    rank = int((s < s.loc[1988]).sum()) + 1
    vals["k5"] = dict(year=1988, value=float(s.loc[1988]), rank_from_lowest=rank, n=NY,
                      refyears=ry["years"], refyears_values=[float(s.loc[y]) for y in ry["years"]])
    vals[f"national_corn_{INDEX}_m03_eval"] = {int(y): float(v) for y, v in s.items()}

    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "fig2_maps.npz"), lat=np.round(49.9 - 0.1 * np.arange(261), 1),
                        lon=np.round(-125.3 + 0.1 * np.arange(590), 1), domain=dom.reshape(261, 590), **maps)
    with open(os.path.join(out, "fig2_values.json"), "w") as f:
        json.dump(vals, f, indent=1)
    print(json.dumps(dict(gate_extent=gate_ext, k5=vals["k5"]), indent=1))
    print(f"written to {out} in {time.time() - t0:.0f}s")

if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(RES, "figure_values")
    main(out)
