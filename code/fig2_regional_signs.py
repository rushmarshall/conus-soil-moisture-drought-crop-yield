
"""Values behind Figure 2: regional shares of negative county correlations at each time scale.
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
LOCK = WORK + "/values.lock"
PINS = {"statistics/coupling_per_county.csv.gz": PIN("b03216a56bc7f46d366cec32f507cf96c301e18d16055181f32afc2a77d70a1c"),
        "long_time_scales/coupling_per_county_tscale.csv.gz": PIN("8653933988443adbfc6aac1ca52f63bac809205ed7e8c2f68070997a6ff0c7d4"),
        "diagnostics/region_membership.csv": PIN("03c32da2eaaa166d3b30089edd8e3166490028115b9c551e9759ea269dfdcac8")}
OUT = os.path.join(RES, "statistics", "fig3_r3.json")
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
TS = ("m01", "m03", "m06", "m09", "m12")
SLUG = {"Corn Belt": "corn_belt", "Gt Plains": "gt_plains", "Delta/SE": "delta_se", "Eastern": "eastern", "West": "west"}
MIN_REGION, MIN_STATE = 5, 40
SELF = os.path.basename(__file__)

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def load():
    for rel, h in PINS.items():
        assert sha(os.path.join(RES, rel)) == h, f"{rel} is not the pinned file"
    a = pd.read_csv(os.path.join(RES, "statistics", "coupling_per_county.csv.gz"))
    a = a[(a.month == "eval") & a.series.isin([f"{INDEX}_swvl1_{t}" for t in TS[:3]])]
    b = pd.read_csv(os.path.join(RES, "long_time_scales", "coupling_per_county_tscale.csv.gz"))
    b = b[b.series.isin([f"{INDEX}_swvl1_m09", f"{INDEX}_swvl1_m12"])]
    pc = pd.concat([a[["crop", "FIPS", "series", "r", "p"]], b[["crop", "FIPS", "series", "r", "p"]]], ignore_index=True)
    pc["ts"] = pc.series.str[-3:]
    pc["st"] = pc.FIPS // 1000
    reg = pd.read_csv(os.path.join(RES, "diagnostics", "region_membership.csv"))
    pc = pc.merge(reg[["crop", "FIPS", "region"]], on=["crop", "FIPS"], how="left", validate="many_to_one")
    assert pc.region.notna().all()
    irr = a[a.series == f"{INDEX}_swvl1_m03"][["crop", "FIPS", "r", "irrigated_class"]]
    return pc, irr

def compute(pc, irr, plant=None):
    out = {}
    for c in CROPS:
        for t in TS:
            d = pc[(pc.crop == c) & (pc.ts == t) & np.isfinite(pc.r)]
            r = d.r.to_numpy(float)
            if plant == "shift" and c == "corn" and t == "m09":
                r = r + 0.01
            for rg, s in SLUG.items():
                m = d.region.to_numpy() == rg
                if m.sum() < MIN_REGION:
                    continue
                k = f"fig3.region.{c}.{s}.{t}"
                out[f"{k}.share_neg"] = (float(100 * (r[m] < 0).mean()), int(m.sum()))
                out[f"{k}._mean_r_check"] = (float(r[m].mean()), int(m.sum()))
                if t == "m09":
                    out[f"{k}._p05_check"] = (float(100 * (d.p.to_numpy()[m] < 0.05).mean()), int(m.sum()))
            out[f"_national.{c}.{t}.share_neg"] = (float(100 * (r < 0).mean()), len(r))

    base = pc[(pc.ts == "m03") & np.isfinite(pc.r)]
    n_cs = base.groupby(["crop", "st"]).size()
    for (c, st), n in n_cs[n_cs >= MIN_STATE].items():
        fips = set(base[(base.crop == c) & (base.st == st)].FIPS)
        out[f"fig3.statecrop.{st:02d}.{c}.n"] = (int(n), int(n))
        for t in TS:
            d = pc[(pc.crop == c) & (pc.ts == t) & pc.FIPS.isin(fips) & np.isfinite(pc.r)]
            assert len(d) == n, (c, st, t, len(d), n)
            out[f"fig3.statecrop.{st:02d}.{c}.{t}.mean_r"] = (float(d.r.mean()), int(n))
    for c in CROPS:
        d = irr[(irr.crop == c) & np.isfinite(irr.r)]
        out[f"fig3.irr.{c}.m03.n_rainfed"] = (int((d.irrigated_class == "rainfed").sum()), int(len(d)))
        out[f"_irr.{c}.n_irrigated"] = (int((d.irrigated_class == "irrigated").sum()), int(len(d)))
    return out

def checks(out, led):
    v = lambda k: led[k]["value"]
    ok = {}
    for k, (val, n) in out.items():
        if k.endswith("._mean_r_check"):
            base = k[: -len("._mean_r_check")]
            c, s, t = base.split(".")[2:5]
            ref = f"{base}.mean_r" if t in ("m01", "m03", "m06") else f"tscale.region.{c}.{s}.{t}.mean_r"
            ok[k] = ref in led and abs(val - v(ref)) < 1e-12
        elif k.endswith("._p05_check"):
            base = k[: -len("._p05_check")]
            ok[k] = f"{base}.share_p05" in led and abs(val - v(f"{base}.share_p05")) < 1e-9
        elif k.startswith("_national."):
            _, c, t, _ = k.split(".")
            ref = (f"coupling.{INDEX}.{c}.l0_7.{t}.eval.share_neg" if t in ("m01", "m03", "m06")
                   else f"tscale.coupling.{INDEX}.{c}.l0_7.{t}.eval.share_neg")
            ok[k] = abs(val - v(ref)) < 1e-9
        elif k.startswith("_irr."):
            c = k.split(".")[1]
            ok[k] = (val == v(f"coupling_irr.{c}.n_irrigated")
                     and val + out[f"fig3.irr.{c}.m03.n_rainfed"][0] == led[f"fig3.irr.{c}.m03.diff"]["n"])
    return ok

def entries(out):
    L_neg = line(SELF, r'out\[f"\{k\}.share_neg"\]')
    L_sn = line(SELF, r'out\[f"fig3.statecrop.\{st:02d\}.\{c\}.n"\]')
    L_sm = line(SELF, r'out\[f"fig3.statecrop.\{st:02d\}.\{c\}.\{t\}.mean_r"\]')
    L_rn = line(SELF, r'out\[f"fig3.irr.\{c\}.m03.n_rainfed"\]')
    src = {t: ("statistics/coupling_per_county.csv.gz" if t in ("m01", "m03", "m06") else "long_time_scales/coupling_per_county_tscale.csv.gz")
           for t in TS}
    fam = {t: "" if t in ("m01", "m03", "m06") else ", second family" for t in TS}
    E = {}
    for k, (val, n) in out.items():
        if k.startswith("_") or k.endswith(("._mean_r_check", "._p05_check")):
            continue
        p = k.split(".")
        if p[1] == "region":
            c, rg, t, q = p[2], p[3], p[4], p[5]
            what = {"share_neg": ("share of the region's counties with Pearson r below zero", L_neg, "percent")}[q]
            d = (f"{what[0]}, {c}, region {rg} (fixed REGIONS, at least {MIN_REGION} counties), ESMI 0-7 cm {t} at the "
                 f"eval month{fam[t]}")
            E[k] = dict(value=val, definition=d, n=n, source=REL + src[t], line=what[1], unit=what[2])
        elif p[1] == "statecrop":
            st, c = p[2], p[3]
            if p[4] == "n":
                E[k] = dict(value=val, definition=f"sample counties of {c} in state {st} (at least {MIN_STATE})", n=n,
                            source=REL + src["m03"], line=L_sn, unit="count")
            else:
                t = p[4]
                E[k] = dict(value=val, definition=(f"mean county Pearson r of {c} in state {st} (crop held in at least "
                                                   f"{MIN_STATE} counties), ESMI 0-7 cm {t} at the eval month{fam[t]}"),
                            n=n, source=REL + src[t], line=L_sm, unit="r")
        else:
            c = p[2]
            E[k] = dict(value=val, definition=(f"rainfed counties (MIRCA-OS irrigated share below 0.25) behind "
                                               f"the rainfed mean r of {c}, ESMI 0-7 cm m03 at the eval month"),
                        n=n, source=REL + src["m03"], line=L_rn, unit="count")
    return E

def selftest():
    pc, irr = load()
    led = NL.load()
    ok = checks(compute(pc, irr), led)
    bad = checks(compute(pc, irr, plant="shift"), led)
    moved = [k for k in ok if ok[k] != bad[k]]
    res = dict(n_checks=len(ok), real_all=all(ok.values()), planted_refused=not all(bad.values()),
               planted_moved_only_corn_m09=bool(moved) and all(".corn." in k and "m09" in k for k in moved))
    res["pass_"] = res["real_all"] and res["planted_refused"] and res["planted_moved_only_corn_m09"]
    print(json.dumps(res))
    return res["pass_"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    pc, irr = load()
    out = compute(pc, irr)
    led0 = NL.load()
    ok = checks(out, led0)
    assert all(ok.values()), {k: v for k, v in ok.items() if not v}
    E = entries(out)
    print(json.dumps(dict(n_keys=len(E), n_checks=len(ok))))
    if a.write:
        for _ in range(60):
            try:
                os.mkdir(LOCK); break
            except FileExistsError:
                time.sleep(5)
        else:
            sys.exit("mutex not acquired")
        try:
            before = NL.load()
            NL.add(E, NL.LEDGER)
            after = NL.load()
            changed = [k for k in before if after.get(k) != before[k]]
            assert not changed and len(after) == len(before) + len(E), (changed[:5], len(before), len(after), len(E))
        finally:
            os.rmdir(LOCK)
        json.dump({k: e["value"] for k, e in E.items()}, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
        os.replace(OUT + ".tmp", OUT)
        print("written", len(E), "keys; ledger", len(before), "to", len(after))
