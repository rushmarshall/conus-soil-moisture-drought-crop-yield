
"""Values behind Figure 4: county change in R2 between time scales, regional and state summaries.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib, argparse, time
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import values_ledger as NL
from values_ledger import line
from county_statistics import INDEX

RES = os.path.join(HERE, "..", "results")
REL = "results/"
PINS = {"statistics/coupling_per_county.csv.gz": PIN("b03216a56bc7f46d366cec32f507cf96c301e18d16055181f32afc2a77d70a1c"),
        "diagnostics/region_membership.csv": PIN("03c32da2eaaa166d3b30089edd8e3166490028115b9c551e9759ea269dfdcac8"),
        "statistics/coupling_summary.csv": PIN("6c83544b5ca4410c82d30311c3843f6d6c98bf58d2a0755416a1ef569dd68da4"),
        "statistics/bench_real.json": PIN("9400bd735915d3aa3a66bb50a6f636f8a32405afaeaa610875e87c1e91fd4dd7")}
OUT = os.path.join(RES, "statistics", "fig5_fig.json")
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
CMPS = {"m03_m01": ("m03", "m01"), "m06_m01": ("m06", "m01"), "m06_m03": ("m06", "m03")}
SLUG = {"Corn Belt": "corn_belt", "Gt Plains": "gt_plains", "Delta/SE": "delta_se", "Eastern": "eastern", "West": "west"}
ST = {1: 'AL', 4: 'AZ', 5: 'AR', 6: 'CA', 8: 'CO', 9: 'CT', 10: 'DE', 12: 'FL', 13: 'GA', 16: 'ID', 17: 'IL', 18: 'IN',
      19: 'IA', 20: 'KS', 21: 'KY', 22: 'LA', 23: 'ME', 24: 'MD', 25: 'MA', 26: 'MI', 27: 'MN', 28: 'MS', 29: 'MO',
      30: 'MT', 31: 'NE', 32: 'NV', 33: 'NH', 34: 'NJ', 35: 'NM', 36: 'NY', 37: 'NC', 38: 'ND', 39: 'OH', 40: 'OK',
      41: 'OR', 42: 'PA', 44: 'RI', 45: 'SC', 46: 'SD', 47: 'TN', 48: 'TX', 49: 'UT', 50: 'VT', 51: 'VA', 53: 'WA',
      54: 'WV', 55: 'WI', 56: 'WY'}
MIN_REGION, MIN_STATE = 5, 40
LOCK = os.path.join(RES, "NUMBERS.json.lockdir")

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def load():
    for rel, h in PINS.items():
        assert sha(os.path.join(RES, rel)) == h, f"input changed since pinned: {rel}"
    pc = pd.read_csv(os.path.join(RES, "statistics/coupling_per_county.csv.gz"))
    pc = pc[(pc.month == "eval") & pc.series.isin([f"{INDEX}_swvl1_{t}" for t in ("m01", "m03", "m06")])]
    reg = pd.read_csv(os.path.join(RES, "diagnostics/region_membership.csv"))
    summ = pd.read_csv(os.path.join(RES, "statistics/coupling_summary.csv"))
    bench = json.load(open(os.path.join(RES, "statistics/bench_real.json")))
    led = NL.load()
    return pc, reg, summ, bench, led

def per_county(pc, reg):
    w = pc.assign(ts=pc.series.str[-3:]).pivot_table(index=["crop", "FIPS"], columns="ts", values="r").reset_index()
    for t in ("m01", "m03", "m06"):
        w[f"r2_{t}"] = w[t] ** 2
    for c, (a, b) in CMPS.items():
        w[c] = w[f"r2_{a}"] - w[f"r2_{b}"]
    w = w.merge(reg[["crop", "FIPS", "region"]], on=["crop", "FIPS"], how="left")
    w["st"] = w.FIPS // 1000
    return w

def compute(pc, reg, summ, bench, led, plant=None):
    if plant == "county":
        pc = pc.copy()
        i = pc.index[(pc.crop == "corn") & (pc.series == f"{INDEX}_swvl1_m06")][0]
        pc.loc[i, "r"] += 0.2
    if plant == "perm":
        bench = json.loads(json.dumps(bench))
        bench["crops"]["corn"]["permutation"]["perm_gain_mean"] += 0.001
    w = per_county(pc, reg)
    out, checks = {}, {}
    s = summ[(summ.method == INDEX) & (summ.layer == "swvl1") & (summ.month == "eval")].set_index(["crop", "ts"])
    for crop in CROPS:
        d = w[w.crop == crop]
        for c, (a, b) in CMPS.items():
            v = d[c].dropna()
            out[f"fig5.dr2.{crop}.{c}.mean"] = (float(v.mean()), len(v), "per_county")
            out[f"fig5.dr2.{crop}.{c}.share_longer"] = (100.0 * float((v > 0).mean()), len(v), "per_county")
            ref = float(s.loc[(crop, a), "mean_r2"] - s.loc[(crop, b), "mean_r2"])
            checks[f"mean.{crop}.{c}"] = (len(v) == int(s.loc[(crop, a), "n_counties"])
                                         and abs(float(v.mean()) - ref) < 1e-12)
            for rg, slug in SLUG.items():
                sub = d[d.region == rg][c].dropna()
                if len(sub) >= MIN_REGION:
                    out[f"fig5.dr2.{crop}.{c}.region.{slug}.share_longer"] = (100.0 * float((sub > 0).mean()), len(sub), "region")
                    out[f"fig5.dr2.{crop}.{c}.region.{slug}.mean"] = (float(sub.mean()), len(sub), "region")
            g = d.groupby("st")[c].agg(["mean", "size"])
            for st, row in g[g["size"] >= MIN_STATE].iterrows():
                if st in ST:
                    out[f"fig5.dr2.{crop}.{c}.state.{ST[st]}.mean"] = (float(row["mean"]), int(row["size"]), "state")
        p = bench["crops"][crop]["permutation"]
        k = f"accum.{crop}.l0_7.gain_m6_vs_benchmark"
        out[f"fig5.accum.{crop}.raw_gain_mean"] = (float(p["raw_gain_mean"]), int(p["n"]), "bench")
        out[f"fig5.accum.{crop}.perm_gain_mean"] = (float(p["perm_gain_mean"]), int(p["n"]), "bench")
        checks[f"accum.{crop}"] = abs(p["raw_gain_mean"] - p["perm_gain_mean"] - led[k + ".mean"]["value"]) < 1e-12
    return out, checks, w

def entries(out):
    L_pc = line("fig4_values.py", r'w\[c\] = w\[f"r2_\{a\}"\] - w\[f"r2_\{b\}"\]')
    L_rg = line("fig4_values.py", r'sub = d\[d.region == rg\]')
    L_st = line("fig4_values.py", r'g = d.groupby\("st"\)')
    L_m = line("fig4_values.py", r'raw_gain_mean"\] = ')
    E = {}
    for k, (v, n, kind) in out.items():
        p = k.split(".")
        if kind == "bench":
            what = "raw" if p[3] == "raw_gain_mean" else "permutation"
            E[k] = dict(value=v, n=n, source=REL + "statistics/bench_real.json", line=L_m, unit="R2", definition=(
                f"{p[2]}: cross-county mean of the {what} gain in blocked cross-validated R2 of 6-month ESMI 0-7 cm over "
                "the best single month in fold; raw minus permutation is accum.*.gain_m6_vs_benchmark.mean"))
            continue
        crop, cmp_ = p[2], p[3]
        a, b = CMPS[cmp_]
        base = f"R2 of ESMI 0-7 cm {a} minus R2 at {b}, county yield anomaly at the eval month (in-sample, r squared)"
        if kind == "per_county":
            E[k] = dict(value=v, n=n, source=REL + "statistics/coupling_per_county.csv.gz", line=L_pc,
                        unit="R2" if p[-1] == "mean" else "percent",
                        definition=(f"{crop}: cross-county mean of the change in {base}" if p[-1] == "mean" else
                                    f"{crop}: share of counties whose change in {base} is above 0 (longer window higher)"))
        elif kind == "region":
            E[k] = dict(value=v, n=n, source=REL + "statistics/coupling_per_county.csv.gz", line=L_rg,
                        unit="R2" if p[-1] == "mean" else "percent",
                        definition=(f"{crop}, region {p[5]} (region_membership.csv, at least {MIN_REGION} counties): "
                                    + ("mean" if p[-1] == "mean" else "share of counties above 0") + f" of the change in {base}"))
        else:
            E[k] = dict(value=v, n=n, source=REL + "statistics/coupling_per_county.csv.gz", line=L_st, unit="R2",
                        definition=f"{crop}, state {p[5]} (at least {MIN_STATE} counties): mean of the change in {base}")
    return E

def selftest():
    pc, reg, summ, bench, led = load()
    _, ok, _ = compute(pc, reg, summ, bench, led)
    _, bc, _ = compute(pc, reg, summ, bench, led, plant="county")
    _, bp, _ = compute(pc, reg, summ, bench, led, plant="perm")
    res = dict(real_all_checks=all(ok.values()), n_checks=len(ok),
               planted_county_refused=not bc["mean.corn.m06_m01"] and not bc["mean.corn.m06_m03"],
               planted_perm_refused=not bp["accum.corn"],
               others_unmoved=all(v for k, v in bc.items() if not k.startswith("mean.corn.m06")))
    res["pass_"] = all(res[k] for k in ("real_all_checks", "planted_county_refused", "planted_perm_refused", "others_unmoved"))
    print(json.dumps(res))
    return res["pass_"]

def locked_add(E, path):
    for _ in range(120):
        try:
            os.mkdir(LOCK)
            break
        except FileExistsError:
            time.sleep(1)
    else:
        raise SystemExit("ledger lock held for 120 s; nothing written")
    try:
        before = set(NL.load(path))
        NL.add(E, path)
        after = NL.load(path)
        assert before <= set(after), "a key present before the write is gone"
        assert all(after[k]["value"] == E[k]["value"] for k in E), "read-back differs"
    finally:
        os.rmdir(LOCK)
    return len(before), len(after)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--write", action="store_true"); ap.add_argument("--ledger", default=NL.LEDGER)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    pc, reg, summ, bench, led = load()
    out, checks, w = compute(pc, reg, summ, bench, led)
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}
    E = entries(out)
    clash = [k for k in E if k in NL.load(a.ledger)]
    print(json.dumps(dict(n_keys=len(E), n_checks=len(checks), already_in_ledger=len(clash))))
    if a.write:
        assert not clash, clash[:5]
        json.dump({k: v["value"] for k, v in E.items()}, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
        os.replace(OUT + ".tmp", OUT)
        nb, na = locked_add(E, a.ledger)
        print("written", len(E), "keys to", a.ledger, f"({nb} to {na})", "and", OUT)
