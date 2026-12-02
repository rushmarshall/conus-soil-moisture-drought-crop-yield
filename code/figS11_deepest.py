
"""Values behind Figure S11: the deepest time scale of each drought year.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, io, json, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figS11_values as D

PLATE = D.PLATE
R2 = D.R2
RES = D.RES
NUM = os.path.join(RESULTS, "values.json")
CROPFRAC = WORK + "/panel/cropfrac_0p1_1950_2021.npz"
D10 = -1.0
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
WK = ("m01", "m03", "m06")

def deepest(s1, s3, s6):
    stk = np.stack([s1, s3, s6]); ok = np.all(np.isfinite(stk), axis=0)
    arg = np.full(s1.shape, np.nan); arg[ok] = np.argmin(np.where(ok, stk, 0), axis=0)[ok]
    return arg, ok

def deepest_drought(s1, s3, s6):
    arg, ok = deepest(s1, s3, s6)
    lo = np.fmin(np.fmin(s1, s3), s6)
    d = arg.copy(); d[ok & ~(lo < D10)] = 3
    return d, ok

def main():
    led = json.load(open(NUM))
    years = sorted(int(y) for y in led["refyears.years"]["value"])
    assert 2012 in years and len(years) == 4, years
    lon, lat = D.BP.LON, D.BP.LAT
    dom = D.domain()
    aug = {}
    for w in D.W:
        a, _ = D.load_aug(D.INDEX, w)
        a[:, ~dom] = np.nan
        aug[w] = a
    raw = open(CROPFRAC, "rb").read()
    want = json.load(open(os.path.join(RESULTS, "panel", "cropfrac_summary.json")))["sha256"]
    assert hashlib.sha256(raw).hexdigest() == want, "cropfrac differs from its pinned sha256"
    F = np.load(io.BytesIO(raw))
    assert [str(c) for c in F["crops"]] == list(CROPS)
    wc = F["frac"].mean(1).astype(np.float64).reshape(len(CROPS), *dom.shape)
    out = dict(rules="years the reference years of refyears.years; maps for those other than 2012, in calendar order.\n deepest per cell, the time scale (1, 3, 6 months) with the lowest August ESMI, over domain cells finite at all three;\n cell share as in (g) (figS11_values.row3, unweighted).\n cropland per crop (corn, soybean, winter wheat, cotton, sorghum), the same deepest time scale weighted by the crop's\n mean 1950-2021 cell fraction; share of the crop's weight over cells finite at all three; all four years.\n drought the same, with a fourth class 3 for cells where no time scale is below -1.0,\n the paper's drought threshold, so that no colour or share names a time scale where there is no deficit;\n shares over the same cells and weights, the four classes summing to 100; fields for all four years.\n control PC: the 2012 cell shares from this script equal the ledger keys aug2012.esmi.deepest_share.* (1e-9).\n The independent recompute is s3_row4_check.py, whose planted year must fail.",
               years=years, mapped=[y for y in years if y != 2012],
               cropfrac=dict(path=CROPFRAC, sha256=want), cell={}, cropland={},
               drought_threshold=D10, cell_drought={}, cropland_drought={})
    fields = {}
    for y in years:
        arg, ok = deepest(*(aug[w][y - D.Y0] for w in D.W))
        v = arg[ok]
        out["cell"][str(y)] = dict(zip(WK, [D.pct(v == k) for k in range(3)]), n=int(ok.sum()))
        out["cropland"][str(y)] = {}
        for ci, c in enumerate(CROPS):
            wv = wc[ci][ok]
            out["cropland"][str(y)][c] = dict(zip(WK, [float(100 * wv[v == k].sum() / wv.sum()) for k in range(3)]),
                                              weight=float(wv.sum()))
        if y != 2012:
            fields[f"deepest_{y}"] = arg
        dd, ok2 = deepest_drought(*(aug[w][y - D.Y0] for w in D.W))
        assert np.array_equal(ok, ok2) and np.array_equal(dd[ok & (dd < 3)], arg[ok & (dd < 3)])
        u = dd[ok]
        out["cell_drought"][str(y)] = dict(zip(WK + ("none",), [D.pct(u == k) for k in range(4)]), n=int(ok.sum()))
        out["cropland_drought"][str(y)] = {}
        for ci, c in enumerate(CROPS):
            wv = wc[ci][ok]
            out["cropland_drought"][str(y)][c] = dict(zip(WK + ("none",), [float(100 * wv[u == k].sum() / wv.sum())
                                                                            for k in range(4)]), weight=float(wv.sum()))
        fields[f"deep10_{y}"] = dd
    pc = {k: abs(out["cell"]["2012"][k] - led[f"aug2012.{D.INDEX}.deepest_share.{k}"]["value"]) for k in WK}
    out["pc_2012_cell_equals_ledger"] = dict(diff=pc, pass_=max(pc.values()) <= 1e-9)
    assert out["pc_2012_cell_equals_ledger"]["pass_"], pc
    js = os.path.join(RES, "s3_row4.json")
    json.dump(out, open(js, "w"), indent=1)
    np.savez_compressed(os.path.join(PLATE, "data", "s3_row4_fields.npz"), lon=lon, lat=lat, **fields)
    print(json.dumps(dict(json=js, sha=hashlib.sha256(open(js, "rb").read()).hexdigest(), pc=out["pc_2012_cell_equals_ledger"],
                          cell=out["cell"]), indent=1))

if __name__ == "__main__":
    main()
