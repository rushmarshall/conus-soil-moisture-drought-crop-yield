
"""Inputs of the decadal figures (Figures S13 and S14): August fields of the 0-7 cm ESMI at 1, 3 and 6 months in the years of each decade, on the domain mask.
Usage: figS12_S13_data.py --years Y1 Y2 ... --tag TAG
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, argparse, hashlib, shutil
import numpy as np
import netCDF4

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "code"))
import county_panel as BP

INDEX = BP.INDEX
PERMONTH = os.path.join(BP.INDEX_DIR, BP.BOX.replace("{L}", "swvl1"))
SCALES = ("m01", "m03", "m06")
CLASS9 = ("extreme_dry", "severe_dry", "moderate_dry", "mild_dry", "normal", "mild_wet", "moderate_wet", "severe_wet",
          "extreme_wet")
INSET4 = ("sev", "mod", "nrm", "wet")
EDGES = np.round(np.arange(-3.5, 3.5001, 0.1), 1)
PLATE = os.path.join(RESULTS, "figure_S12_S13")
RESULTS = os.path.join(RESULTS, "diagnostics")

def tindex(year, month=8):
    return (year - 1950) * 12 + month - 1

def share9(x):
    n = x.size
    m = [x < -2.0, (x >= -2.0) & (x < -1.5), (x >= -1.5) & (x < -1.0), (x >= -1.0) & (x < -0.5),
         (x >= -0.5) & (x <= 0.5), (x > 0.5) & (x <= 1.0), (x > 1.0) & (x <= 1.5), (x > 1.5) & (x <= 2.0), x > 2.0]
    return {k: float(v.sum() / n * 100) for k, v in zip(CLASS9, m)}

def inset4(x):
    return {k: float(v) for k, v in zip(INSET4, ((x < -1.5).mean() * 100, ((x >= -1.5) & (x < -0.5)).mean() * 100,
                                                  ((x >= -0.5) & (x < 0.5)).mean() * 100, (x >= 0.5).mean() * 100))}

def stats(x):
    s9 = share9(x)
    h, _ = np.histogram(x, bins=EDGES)
    return dict(n_cells=int(x.size), share9=s9, inset4=inset4(x),
                drought_share=float(sum(s9[k] for k in CLASS9[:4])),
                mean=float(x.mean()), hist=[float(v) for v in h / x.size * 100],
                below_range=float((x < EDGES[0]).mean() * 100), above_range=float((x > EDGES[-1]).mean() * 100))

def read_permonth(scale, years):
    with netCDF4.Dataset(PERMONTH.format(w=int(scale[1:]))) as d:
        v = d["index"]
        assert v.dimensions == ("time", "lat", "lon") and v.shape == (900, 261, 590), (v.dimensions, v.shape)
        assert d["time"].units == "months since 1950-01-01"
        lat, lon = np.asarray(d["lat"][:]), np.asarray(d["lon"][:])
        out = {}
        for y in years:
            assert int(d["time"][tindex(y)]) == tindex(y)
            out[y] = np.ma.filled(v[tindex(y)].astype(np.float32), np.nan)
    return out, lat, lon

def domain():
    return BP.read_domain(os.path.join(BP.INDEX_DIR, BP.MASK)).reshape(BP.NROW, BP.NCOL)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    dom = domain()
    grids, vals = {}, dict(years=a.years, scales=list(SCALES), edges=[float(e) for e in EDGES], n_domain=int(dom.sum()),
                           index="ESMI 0 to 7 cm, kernel CDF per calendar month, 1991-2020 baseline (read onto the analysis box)",
                           share="unweighted share of finite CONUS grid cells, per cent", permonth={})
    for s in SCALES:
        pm, lat, lon = read_permonth(s, a.years)
        for y in a.years:
            g = np.where(dom, pm[y], np.nan).astype(np.float32)
            grids[f"{s}_{y}"] = g
            vals["permonth"][f"{s}.{y}"] = stats(g[np.isfinite(g)].astype(np.float64))
            print(y, s, {k: round(v) for k, v in vals["permonth"][f"{s}.{y}"]["inset4"].items()}, flush=True)
    np.savez_compressed(os.path.join(PLATE, "data", f"s5_grids_{a.tag}.npz"), lat=lat, lon=lon, dom=dom, **grids)
    out = os.path.join(PLATE, "data", f"s5_values_{a.tag}.json")
    json.dump(vals, open(out, "w"), indent=1)
    os.makedirs(RESULTS, exist_ok=True)
    shutil.copyfile(out, os.path.join(RESULTS, f"decadal_august_{a.tag}.json"))
    for f in (out, os.path.join(PLATE, "data", f"s5_grids_{a.tag}.npz")):
        print(os.path.basename(f), hashlib.sha256(open(f, "rb").read()).hexdigest()[:16])

if __name__ == "__main__":
    main()
