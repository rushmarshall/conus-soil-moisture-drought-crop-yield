
"""Values behind Figure S11: drought-year fields at each time scale.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib
import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
PLATE = os.path.join(RESULTS, "figure_S11")
R2 = ROOT
RES = os.path.join(RESULTS, "drought_years")
sys.path.insert(0, os.path.join(ROOT, "code"))
import county_panel as BP
INDEX = BP.INDEX
SCR = os.environ.get("S3_SCRATCH", WORK + "/drought_years")
Y0, Y1, YEAR = 1950, 2021, 2012
W = (1, 3, 6)
PAIRS = ((3, 1), (6, 1), (6, 3))
CLASS_BINS = ("severe", "moderate", "normal", "wet")

def pct(m):
    return float(m.mean() * 100)

def class_shares(a):
    v = a[np.isfinite(a)]
    return [pct(v < -1.5), pct((v >= -1.5) & (v < -0.5)), pct((v >= -0.5) & (v < 0.5)), pct(v >= 0.5)]

def diff_shares(d):
    v = d[np.isfinite(d)]
    return [pct(v < -0.5), pct((v >= -0.5) & (v < 0.5)), pct(v >= 0.5)]

def pair_stats(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    x, y = a[m].astype(np.float64), b[m].astype(np.float64)
    r = float(np.corrcoef(x, y)[0, 1])
    rho = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    return r, rho, float(np.sqrt(np.mean((x - y) ** 2))), int(m.sum())

def row3(s1, s3, s6):
    stk = np.stack([s1, s3, s6]); ok = np.all(np.isfinite(stk), axis=0)
    arg = np.argmin(np.where(ok, stk, 0), axis=0)[ok]
    spread = (stk.max(0) - stk.min(0))[ok]
    nd = (stk < -0.5).sum(0)[ok]
    return dict(deepest=[pct(arg == k) for k in range(3)],
                spread=[pct(spread < 0.5), pct((spread >= 0.5) & (spread < 1.0)), pct(spread >= 1.0)],
                agree=[pct(nd == 3), pct((nd > 0) & (nd < 3)), pct(nd == 0)], n=int(ok.sum()))

def panel_values(f):
    out = {k: class_shares(f[w]) for k, w in zip("abc", W)}
    for k, (p, q) in zip("def", PAIRS):
        out[k] = diff_shares(f[p] - f[q])
    r3 = row3(f[1], f[3], f[6])
    out.update(g=r3["deepest"], h=r3["spread"], i=r3["agree"])
    out["stats"] = {f"{p}-{q}": list(pair_stats(f[p], f[q])[:3]) for p, q in PAIRS}
    return out

def domain():
    return BP.read_domain(os.path.join(BP.INDEX_DIR, BP.MASK)).reshape(BP.NROW, BP.NCOL)

def load_aug(kind, w):
    p = os.path.join(SCR, f"aug_{kind}_m{w:02d}.npy")
    rec = json.load(open(p.replace(".npy", ".json")))
    b = open(p, "rb").read()
    assert hashlib.sha256(b).hexdigest() == rec["out_sha256"], p
    return np.load(p), rec

def selftest():
    f = {1: np.array([-2.0, -1.0, 0.0, 1.0]), 3: np.array([-1.0, -1.0, 0.0, 2.0]), 6: np.array([-3.0, 0.0, 0.0, 1.0])}
    want = dict(a=[25.0, 25.0, 25.0, 25.0], d=[0.0, 50.0, 50.0], g=[75.0, 0.0, 25.0], h=[25.0, 0.0, 75.0],
                i=[25.0, 25.0, 50.0])
    def ok(f_):
        got = panel_values(f_)
        return all(np.allclose(got[k], v, atol=1e-12) for k, v in want.items())
    planted = {1: f[6], 3: f[3], 6: f[1]}
    out = dict(pass_=ok(f), planted_fails=not ok(planted))
    out["all_pass"] = bool(out["pass_"] and out["planted_fails"])
    return out

def main():
    lon, lat = BP.LON, BP.LAT
    dom = domain()
    out = dict(rules="domain county_panel.read_domain(INDEX_DIR/MASK) (its cell count asserted there).\n classes inset bins: severe < -1.5, moderate [-1.5, -0.5), normal [-0.5, 0.5), wet >= 0.5; share of a map's\n finite domain cells.\n pairs 3 minus 1, 6 minus 1, 6 minus 3 months; drier < -0.5, same [-0.5, 0.5), wetter >= 0.5; r Pearson, rho\n Spearman, RMS root-mean-square difference, over cells finite at both time scales.\n row 3 deepest = argmin over the three time scales; spread = max - min (< 0.5, 0.5-1, >= 1); agreement = number of\n time scales below -0.5 (all three, one or two, none); over cells finite at all three.\n reference the same r, rho and RMS for each August 1950-2021 of the per-month index: median and 5th and 95th\n percentiles (numpy linear) of the 72 values.\n histogram 2012 pairwise differences in 0.1 bins on [-3, 3], share of the pair's finite cells per bin, per index.\n control: the plate's\n functions on four constructed cells return their known shares and statistics (selftest), and a planted\n swap of two cells must fail it.",
               index=INDEX, domain_file=os.path.join(BP.INDEX_DIR, BP.MASK), domain_cells=int(dom.sum()))
    out["selftest"] = selftest()
    assert out["selftest"]["all_pass"], out["selftest"]
    aug = {}; recs = {}
    for kind in (INDEX,):
        for w in W:
            a, rec = load_aug(kind, w)
            a[:, ~dom] = np.nan
            aug[kind, w] = a; recs[f"{kind}_m{w:02d}"] = rec
    out["inputs"] = recs
    yi = YEAR - Y0
    f12 = {k: {w: aug[k, w][yi] for w in W} for k in (INDEX,)}
    for k in (INDEX,):
        pv = panel_values(f12[k])
        out[f"aug{YEAR}_{k}"] = dict(
            class_shares={f"m{w:02d}": dict(zip(CLASS_BINS, pv[c])) for c, w in zip("abc", W)},
            diff_shares={f"m{p:02d}_m{q:02d}": dict(zip(("drier", "same", "wetter"), pv[c]))
                         for c, (p, q) in zip("def", PAIRS)},
            deepest=dict(zip(("m01", "m03", "m06"), pv["g"])),
            spread=dict(zip(("lt0p5", "0p5to1", "ge1"), pv["h"])),
            agree=dict(zip(("all", "mixed", "none"), pv["i"])),
            stats={f"m{p:02d}_m{q:02d}": dict(zip(("r", "rho", "rms", "n"), pair_stats(f12[k][p], f12[k][q])))
                   for p, q in PAIRS},
            class_n={f"m{w:02d}": int(np.isfinite(f12[k][w]).sum()) for w in W},
            row3_n=row3(*(f12[k][w] for w in W))["n"])

    ref = {}
    for p, q in PAIRS:
        st = np.array([pair_stats(aug[INDEX, p][y], aug[INDEX, q][y])[:3] for y in range(Y1 - Y0 + 1)])
        ref[f"m{p:02d}_m{q:02d}"] = {s: dict(p05=float(np.percentile(st[:, j], 5)), median=float(np.median(st[:, j])),
                                             p95=float(np.percentile(st[:, j], 95)),
                                             rank_2012=int((st[:, j] < st[yi, j]).sum()) + 1)
                                     for j, s in enumerate(("r", "rho", "rms"))}
        ref[f"m{p:02d}_m{q:02d}"]["n_years"] = int(st.shape[0])
    out["reference_permonth_1950_2021"] = ref
    edges = np.round(np.arange(-3.0, 3.0001, 0.1), 1)
    hist = {}
    for k in (INDEX,):
        for p, q in PAIRS:
            d = (f12[k][p] - f12[k][q]); v = d[np.isfinite(d)].astype(np.float64)
            c, _ = np.histogram(np.clip(v, -2.999, 2.999), bins=edges)
            hist[f"{k}.m{p:02d}_m{q:02d}"] = dict(share=(100 * c / v.size).tolist(), mean=float(v.mean()),
                                                   n=int(v.size), clipped=int((np.abs(v) >= 3).sum()))
    out["hist_2012"] = dict(edges=edges.tolist(), note="values beyond +-3 counted in the end bins", by=hist)
    os.makedirs(RES, exist_ok=True)
    js = os.path.join(RES, "s3_timescales.json")
    json.dump(out, open(js, "w"), indent=1)
    npz = os.path.join(PLATE, "data", "s3_fields_2012.npz")
    np.savez_compressed(npz, lon=lon, lat=lat, domain=dom,
                        **{f"{k}_m{w:02d}": f12[k][w] for k in (INDEX,) for w in W})
    print(json.dumps(dict(selftest=out["selftest"], json=js, sha=hashlib.sha256(open(js, "rb").read()).hexdigest()), indent=1))

if __name__ == "__main__":
    main()
