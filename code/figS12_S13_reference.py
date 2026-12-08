
"""Values behind Figures S13 and S14: the reference fields of each decade.
Usage: figS12_S13_reference.py --tag TAG --stage m01|m03|m06 (each once, writes the August fields of 1991-2020), then --tag TAG
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, argparse, hashlib, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figS12_S13_data as D

PLATE = os.path.join(RESULTS, "figure_S12_S13")
REF_YEARS = list(range(1991, 2021))
CACHE = os.environ.get("S5_REF_CACHE", os.path.join(WORK, "decadal_reference"))
BELOW_M1 = D.CLASS9[:3]

def stage(scale):
    os.makedirs(CACHE, exist_ok=True)
    g, lat, lon = D.read_permonth(scale, REF_YEARS)
    np.savez(os.path.join(CACHE, f"ref_{scale}.npz"), **{str(y): g[y] for y in REF_YEARS})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stage")
    a = ap.parse_args()
    if a.stage:
        return stage(a.stage)
    dom = np.load(os.path.join(PLATE, "data", f"s5_grids_{a.tag}.npz"))["dom"]
    V = json.load(open(os.path.join(PLATE, "data", f"s5_values_{a.tag}.json")))
    out = dict(tag=a.tag, period=[REF_YEARS[0], REF_YEARS[-1]], month=8, n_domain=int(dom.sum()),
               index=V["index"], share=V["share"], reference={}, below_m1={})
    for s in D.SCALES:
        R = np.load(os.path.join(CACHE, f"ref_{s}.npz"))
        per = []
        for y in REF_YEARS:
            g = np.where(dom, R[str(y)], np.nan)
            per.append(D.stats(g[np.isfinite(g)].astype(np.float64)))
        out["reference"][s] = dict(
            n_years=len(per), n_cells_min=min(p["n_cells"] for p in per), n_cells_max=max(p["n_cells"] for p in per),
            inset4={k: float(np.mean([p["inset4"][k] for p in per])) for k in D.INSET4},
            share9={k: float(np.mean([p["share9"][k] for p in per])) for k in D.CLASS9},
            below_m1=float(np.mean([sum(p["share9"][k] for k in BELOW_M1) for p in per])),
            below_m1_by_year={str(y): float(sum(p["share9"][k] for k in BELOW_M1)) for y, p in zip(REF_YEARS, per)})
    for y in V["years"]:
        for s in V["scales"]:
            out["below_m1"][f"{s}.{y}"] = float(sum(V["permonth"][f"{s}.{y}"]["share9"][k] for k in BELOW_M1))
    f = os.path.join(PLATE, "data", f"s5_reference_{a.tag}.json")
    json.dump(out, open(f, "w"), indent=1)
    shutil.copyfile(f, os.path.join(D.RESULTS, f"decadal_august_reference_{a.tag}.json"))
    for s in D.SCALES:
        r = out["reference"][s]
        print(s, {k: round(v, 2) for k, v in r["inset4"].items()}, "below -1.0", round(r["below_m1"], 2))
    print({k: round(v, 1) for k, v in out["below_m1"].items()})
    print(os.path.basename(f), hashlib.sha256(open(f, "rb").read()).hexdigest())

if __name__ == "__main__":
    main()
