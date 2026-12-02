
"""Values behind Figure 2: regional shares at 9 and 12 months.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, argparse
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import values_ledger as NL
import fig2_regional as F3
from values_ledger import line
from county_statistics import INDEX

RES = F3.RES
REL = "results/"
SRC = "long_time_scales/coupling_per_county_tscale.csv.gz"
PINS = {SRC: PIN("8653933988443adbfc6aac1ca52f63bac809205ed7e8c2f68070997a6ff0c7d4"),
        "diagnostics/region_membership.csv": PIN("03c32da2eaaa166d3b30089edd8e3166490028115b9c551e9759ea269dfdcac8")}
OUT = os.path.join(RES, "long_time_scales", "fig3_long_scales.json")
TS = ("m09", "m12")
SELF = os.path.basename(__file__)
TOL = 1e-12

def region_rows(pc):
    reg = pd.read_csv(os.path.join(RES, "diagnostics", "region_membership.csv"))
    pc = pc.merge(reg[["crop", "FIPS", "region"]], on=["crop", "FIPS"], how="left", validate="many_to_one")
    assert pc.region.notna().all(), "a county without a region"
    return pc

def shares(pc, ts):
    out, means = {}, {}
    for (c, t, rg), d in pc[np.isfinite(pc.r)].groupby(["crop", "ts", "region"]):
        if t not in ts or len(d) < F3.MIN_REGION:
            continue
        k = f"fig3.region.{c}.{F3.SLUG[rg]}.{t}"
        out[f"{k}.share_p05"] = (float(100 * (d.p.to_numpy() < 0.05).mean()), int(len(d)))
        out[f"{k}.share_fdr"] = (float(100 * d.bh_sig.to_numpy(bool).mean()), int(len(d)))
        means[k] = float(d.r.mean())
    return out, means

def load_tscale(plant=None):
    for rel, h in PINS.items():
        assert F3.sha(os.path.join(RES, rel)) == h, f"{rel} is not the pinned file"
    pc = pd.read_csv(os.path.join(RES, SRC))
    pc = pc[(pc.month == "eval") & pc.series.isin([f"{INDEX}_swvl1_{t}" for t in TS])].copy()
    pc["ts"] = pc.series.str[-3:]
    pc = region_rows(pc)
    if plant == "p":
        i = pc[(pc.crop == "corn") & (pc.ts == "m09") & (pc.region == "Corn Belt") & (pc.p < 0.05)].index[0]
        pc.loc[i, "p"] = 0.2
    if plant == "drop":
        pc = pc.drop(pc[(pc.crop == "soybean") & (pc.ts == "m12") & (pc.region == "Gt Plains")].index[0])
    return pc

def regression(led):
    pc = pd.read_csv(os.path.join(RES, "statistics", "coupling_per_county.csv.gz"))
    pc = pc[(pc.month == "eval") & pc.series.isin([f"{INDEX}_swvl1_m0{t}" for t in (1, 3, 6)])].copy()
    pc["ts"] = pc.series.str[-3:]
    out, _ = shares(region_rows(pc), ("m01", "m03", "m06"))
    have = {k for k in led if k.startswith("fig3.region.") and k.endswith((".share_p05", ".share_fdr"))
            and k.split(".")[4] in ("m01", "m03", "m06")}
    bad = [k for k in have if k not in out or abs(out[k][0] - led[k]["value"]) > TOL] + [k for k in out if k not in have]
    return dict(n=len(have), bad=bad[:10], pass_=bool(have) and not bad)

def compute(led, plant=None):
    pc = load_tscale(plant)
    out, means = shares(pc, TS)
    cells = {k.rsplit(".", 1)[0].replace("tscale.region.", "fig3.region.", 1)
             for k in led if k.startswith("tscale.region.") and k.endswith(".mean_r") and k.split(".")[4] in TS}
    mean_bad = [k for k in means if f"{k.replace('fig3.', 'tscale.', 1)}.mean_r" not in led
                or abs(means[k] - led[f"{k.replace('fig3.', 'tscale.', 1)}.mean_r"]["value"]) > TOL]
    checks = dict(cells_equal=set(means) == cells, mean_bad=mean_bad[:10], mean_ok=not mean_bad,
                  n_keys=len(out), count_ok=len(out) == 88)
    return out, checks

def entries(out):
    L_p = line(SELF, r'out\[f"\{k\}.share_p05"\]')
    L_f = line(SELF, r'out\[f"\{k\}.share_fdr"\]')
    E = {}
    for k, (v, n) in sorted(out.items()):
        c, rg, t, q = k.split(".")[2:6]
        what = {"share_p05": ("share of the region's counties with Pearson p < 0.05", L_p),
                "share_fdr": ("share of the region's counties significant at BH-FDR 0.05 within the crop x window family (not the 9-12 union)", L_f)}[q]
        E[k] = dict(value=v, n=n, source=REL + SRC, line=what[1], unit="percent",
                    definition=f"{what[0]}, {c}, region {rg} (fixed REGIONS, at least {F3.MIN_REGION} counties), ESMI 0-7 cm {t} "
                               "at the eval month, second test family (PF2)")
    return E

def selftest(led):
    reg = regression(led)
    out, ok = compute(led)
    outp, _ = compute(led, plant="p")
    _, okd = compute(led, plant="drop")
    moved = [k for k in out if abs(out[k][0] - outp[k][0]) > TOL]
    res = dict(regression=reg, real=ok, plant_p_moves_one=len(moved) == 1, plant_p_moved=moved,
               plant_drop_breaks_mean=not okd["mean_ok"])
    res["pass_"] = (reg["pass_"] and ok["cells_equal"] and ok["mean_ok"] and ok["count_ok"]
                    and res["plant_p_moves_one"] and res["plant_drop_breaks_mean"])
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--write", action="store_true"); ap.add_argument("--ledger", default=NL.LEDGER)
    a = ap.parse_args()
    led = NL.load(a.ledger)
    st = selftest(led)
    print(json.dumps(st, indent=1))
    if a.selftest or not st["pass_"]:
        sys.exit(0 if st["pass_"] else 1)
    out, _ = compute(led)
    E = entries(out)
    print(json.dumps(dict(n_keys=len(E))))
    if a.write:
        before = NL.load(a.ledger)
        NL.add(E, a.ledger)
        after = NL.load(a.ledger)
        assert all(after[k] == v for k, v in before.items()) and len(after) == len(before) + len(E)
        json.dump({k: v["value"] for k, v in E.items()}, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
        os.replace(OUT + ".tmp", OUT)
        print("written", len(E), "keys to", a.ledger, "and", OUT, "; ledger", len(before), "to", len(after))
