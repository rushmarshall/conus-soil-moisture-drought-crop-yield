
"""Input files and checks of the Figure S12 values.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json
import numpy as np, pandas as pd, netCDF4
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
R2 = ROOT
JS = os.path.join(RESULTS, "drought_years", "s3_timescales.json")
sys.path.insert(0, os.path.join(ROOT, "code"))
import county_panel as BP
INDEX = BP.INDEX
NAS = WORK + ""

FILES = {(INDEX, w): (os.path.join(BP.INDEX_DIR, BP.BOX.format(L="swvl1", w=w)), "index") for w in (1, 3, 6)}

def domain():
    return BP.read_domain(os.path.join(BP.INDEX_DIR, BP.MASK)).reshape(BP.NROW, BP.NCOL)

def share(v, edges, labels):
    c = pd.cut(pd.Series(v), bins=edges, right=False, labels=labels).value_counts(normalize=True)
    return {k: 100 * float(c[k]) for k in labels}

def main(plant):
    t = ((2011 if plant else 2012) - 1950) * 12 + 7
    dom = domain()
    f = {}
    for (k, w), (p, var) in FILES.items():
        with netCDF4.Dataset(p) as d:
            a = np.ma.filled(d[var][t].astype(np.float64), np.nan)
        a[~dom] = np.nan
        f[k, w] = a
    J = json.load(open(JS))
    bad = []
    inf = np.inf
    for k in (INDEX,):
        got = J[f"aug2012_{k}"]
        for w in (1, 3, 6):
            v = f[k, w][np.isfinite(f[k, w])]
            s = share(v, [-inf, -1.5, -0.5, 0.5, inf], ["severe", "moderate", "normal", "wet"])
            for c, x in s.items():
                if abs(x - got["class_shares"][f"m{w:02d}"][c]) > 1e-9: bad.append((k, w, c, x))
        for p, q in ((3, 1), (6, 1), (6, 3)):
            a, b = f[k, p], f[k, q]; m = np.isfinite(a) & np.isfinite(b)
            s = share((a - b)[m], [-inf, -0.5, 0.5, inf], ["drier", "same", "wetter"])
            key = f"m{p:02d}_m{q:02d}"
            for c, x in s.items():
                if abs(x - got["diff_shares"][key][c]) > 1e-9: bad.append((k, key, c, x))
            st = dict(r=pearsonr(a[m], b[m])[0], rho=spearmanr(a[m], b[m])[0], rms=float(np.sqrt(((a[m] - b[m]) ** 2).mean())))
            for c, x in st.items():
                if abs(x - got["stats"][key][c]) > 1e-6: bad.append((k, key, c, x))
        stk = np.stack([f[k, 1], f[k, 3], f[k, 6]]); ok = np.isfinite(stk).all(0)
        v = stk[:, ok]
        deep = pd.Series(v.argmin(0)).value_counts(normalize=True).reindex([0, 1, 2], fill_value=0) * 100
        for i, c in enumerate(("m01", "m03", "m06")):
            if abs(deep[i] - got["deepest"][c]) > 1e-9: bad.append((k, "deepest", c, deep[i]))
        sp = share(v.max(0) - v.min(0), [-inf, 0.5, 1.0, inf], ["lt0p5", "0p5to1", "ge1"])
        for c, x in sp.items():
            if abs(x - got["spread"][c]) > 1e-9: bad.append((k, "spread", c, x))
        nd = (v < -0.5).sum(0)
        ag = dict(all=100 * (nd == 3).mean(), mixed=100 * ((nd > 0) & (nd < 3)).mean(), none=100 * (nd == 0).mean())
        for c, x in ag.items():
            if abs(x - got["agree"][c]) > 1e-9: bad.append((k, "agree", c, x))

    SCR = os.environ.get("S3_SCRATCH", NAS + "/drought_years")
    aug = {w: np.load(f"{SCR}/aug_{INDEX}_m{w:02d}.npy").astype(np.float64) for w in (1, 3, 6)}
    for p, q in ((3, 1), (6, 1), (6, 3)):
        key = f"m{p:02d}_m{q:02d}"; vals = {"r": [], "rho": [], "rms": []}
        for y in range(72):
            a, b = aug[p][y], aug[q][y]; m = np.isfinite(a) & np.isfinite(b) & dom
            vals["r"].append(pearsonr(a[m], b[m])[0]); vals["rho"].append(spearmanr(a[m], b[m])[0])
            vals["rms"].append(np.sqrt(((a[m] - b[m]) ** 2).mean()))
        for s, arr in vals.items():
            ref = J["reference_permonth_1950_2021"][key][s]
            for nm, x in (("p05", np.percentile(arr, 5)), ("median", np.median(arr)), ("p95", np.percentile(arr, 95))):
                if abs(x - ref[nm]) > 1e-6: bad.append(("ref", key, s, nm, x))
    out = dict(plant=plant, time_index=t, mismatches=len(bad), first=[str(b) for b in bad[:5]], pass_=not bad)
    print(json.dumps(out))
    return out

if __name__ == "__main__":
    o = main("--plant" in sys.argv)
    sys.exit(0 if o["pass_"] else 1)
