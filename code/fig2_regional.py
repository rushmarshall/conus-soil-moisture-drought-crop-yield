
"""Values behind Figure 2: regional shares and means of county correlations, state means and the irrigated minus rainfed difference.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib, argparse
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import values_ledger as NL
import county_statistics as BS
from values_ledger import line

RES = os.path.join(HERE, "..", "results")
REL = "results/"
PINS = {"statistics/coupling_per_county.csv.gz": PIN("b03216a56bc7f46d366cec32f507cf96c301e18d16055181f32afc2a77d70a1c"),
        "diagnostics/region_membership.csv": PIN("03c32da2eaaa166d3b30089edd8e3166490028115b9c551e9759ea269dfdcac8"),
        "statistics/coupling_summary.csv": PIN("6c83544b5ca4410c82d30311c3843f6d6c98bf58d2a0755416a1ef569dd68da4")}
OUT = os.path.join(RES, "statistics", "fig3_fig.json")
TS = ("m01", "m03", "m06")
SLUG = {"Corn Belt": "corn_belt", "Gt Plains": "gt_plains", "Delta/SE": "delta_se", "Eastern": "eastern", "West": "west"}
MIN_REGION, MIN_STATE = 5, 40
SELF = os.path.basename(__file__)

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def load():
    for rel, h in PINS.items():
        assert sha(os.path.join(RES, rel)) == h, f"{rel} is not the pinned file"
    pc = pd.read_csv(os.path.join(RES, "statistics", "coupling_per_county.csv.gz"))
    pc = pc[(pc.month == "eval") & pc.series.isin([f"{BS.INDEX}_swvl1_{t}" for t in TS])].copy()
    pc["ts"] = pc.series.str[-3:]
    pc["st"] = pc.FIPS // 1000
    reg = pd.read_csv(os.path.join(RES, "diagnostics", "region_membership.csv"))
    pc = pc.merge(reg[["crop", "FIPS", "region"]], on=["crop", "FIPS"], how="left", validate="many_to_one")
    assert pc.region.notna().all()
    return pc

def bootstrap(pc):
    sets = [set(pc[pc.crop == c].st) for c in BS.CROPS]
    return BS.state_draws(sets)

def compute(pc, plant=None):
    U, cnt = bootstrap(pc)
    out, checks = {}, {}
    summ = pd.read_csv(os.path.join(RES, "statistics", "coupling_summary.csv"))
    summ = summ[(summ.method == BS.INDEX) & (summ.layer == "swvl1") & (summ.month == "eval")].set_index(["crop", "ts"])
    for c in BS.CROPS:
        for t in TS:
            d = pc[(pc.crop == c) & (pc.ts == t)].sort_values("FIPS")
            r = d.r.to_numpy(float)
            if plant == "draws" and c == "corn" and t == "m03":
                r = r + 0.01
            M = BS.mult(U, cnt, d.st.to_numpy())
            lo, hi = BS.ci(BS.boot_mean(r, M))
            ref = summ.loc[(c, t)]
            checks[f"ci.{c}.{t}"] = bool(np.isclose(lo, ref.mean_r_ci_lo, atol=1e-12) and np.isclose(hi, ref.mean_r_ci_hi, atol=1e-12))
            f = np.isfinite(r)
            for rg, s in SLUG.items():
                m = f & (d.region.to_numpy() == rg)
                if m.sum() < MIN_REGION:
                    continue
                k = f"fig3.region.{c}.{s}.{t}"
                out[f"{k}.share_p05"] = (float(100 * (d.p.to_numpy()[m] < 0.05).mean()), int(m.sum()))
                out[f"{k}.share_fdr"] = (float(100 * d.bh_sig.to_numpy()[m].mean()), int(m.sum()))
                out[f"{k}.mean_r"] = (float(r[m].mean()), int(m.sum()))
            if t == "m03":
                cls = d.irrigated_class.to_numpy()
                bi = BS.boot_mean(np.where(cls == "irrigated", r, np.nan), M)
                br = BS.boot_mean(np.where(cls == "rainfed", r, np.nan), M)
                mi, mr = np.nanmean(r[f & (cls == "irrigated")]), np.nanmean(r[f & (cls == "rainfed")])
                ref_i, ref_r = ref.irrigated_mean_r, ref.rainfed_mean_r
                checks[f"irr.{c}"] = bool(np.isclose(mi, ref_i) and np.isclose(mr, ref_r))
                ni, nr = int((f & (cls == "irrigated")).sum()), int((f & (cls == "rainfed")).sum())
                out[f"fig3.irr.{c}.m03.diff"] = (float(mi - mr), ni + nr)
                out[f"fig3.irr.{c}.m03.diff_ci"] = (BS.ci(bi - br), ni + nr)

    w = pc[np.isfinite(pc.r)].pivot_table(index=["crop", "FIPS", "st"], columns="ts", values="r").reset_index()
    n_cs = w.groupby(["crop", "st"]).size()
    keep = n_cs[n_cs >= MIN_STATE].index
    w = w.set_index(["crop", "st"]).loc[keep].reset_index()
    cm = w.groupby(["crop", "st"])[list(TS)].mean()
    for st, g in cm.groupby(level="st"):
        crops = list(g.index.get_level_values("crop"))
        sub = w[w.st == st]
        for t in TS:
            out[f"fig3.state.{st:02d}.{t}.mean_r"] = (float(g[t].mean()), len(crops))
        out[f"fig3.state.{st:02d}.n_crops"] = (len(crops), len(crops))
        out[f"fig3.state.{st:02d}.rose_share"] = (float(100 * (sub.m06 > sub.m01).mean()), int(len(sub)))
    return out, checks

def entries(out):
    L_reg = line(SELF, r'out\[f"\{k\}.share_p05"\]')
    L_fdr = line(SELF, r'out\[f"\{k\}.share_fdr"\]')
    L_rm = line(SELF, r'out\[f"\{k\}.mean_r"\]')
    L_d = line(SELF, r'out\[f"fig3.irr.\{c\}.m03.diff"\]')
    L_dc = line(SELF, r'out\[f"fig3.irr.\{c\}.m03.diff_ci"\]')
    L_s = line(SELF, r'out\[f"fig3.state.\{st:02d\}.\{t\}.mean_r"\]')
    L_n = line(SELF, r'out\[f"fig3.state.\{st:02d\}.n_crops"\]')
    L_rs = line(SELF, r'out\[f"fig3.state.\{st:02d\}.rose_share"\]')
    src = "statistics/coupling_per_county.csv.gz"
    E = {}
    for k, (v, n) in out.items():
        p = k.split(".")
        if p[1] == "region":
            c, rg, t, q = p[2], p[3], p[4], p[5]
            what = {"share_p05": ("share of the region's counties with Pearson p < 0.05", L_reg, "percent"),
                    "share_fdr": ("share of the region's counties significant at BH-FDR 0.05 within the family", L_fdr, "percent"),
                    "mean_r": ("mean Pearson r over the region's counties", L_rm, "r")}[q]
            d = f"{what[0]}, {c}, region {rg} (fixed REGIONS, at least {MIN_REGION} counties), ESMI 0-7 cm {t} at the eval month"
            E[k] = dict(value=v, definition=d, n=n, source=REL + src, line=what[1], unit=what[2])
        elif p[1] == "irr":
            c = p[2]
            if p[4] == "diff":
                E[k] = dict(value=v, definition=f"irrigated minus rainfed cross-county mean r (MIRCA-OS share >= 0.25), {c}, ESMI 0-7 cm m03 at the eval month",
                            n=n, source=REL + src, line=L_d, unit="r")
            else:
                E[k] = dict(value=v, definition=f"95% interval of that difference from the 2,000 joint state-bootstrap draws of every mean_r_ci, {c}",
                            n=n, source=REL + src, line=L_dc, unit="r")
        else:
            st = p[2]
            if p[3] == "n_crops":
                E[k] = dict(value=v, definition=f"crops with at least {MIN_STATE} sample counties in state {st}", n=n, source=REL + src, line=L_n, unit="count")
            elif p[3] == "rose_share":
                E[k] = dict(value=v, definition=f"share of state {st}'s county-crop pairs (crops held at {MIN_STATE} counties) with r at 6 months above r at 1 month, eval month",
                            n=n, source=REL + src, line=L_rs, unit="percent")
            else:
                E[k] = dict(value=v, definition=f"state {st} mean r: mean over the crops held at {MIN_STATE} counties of the crop's mean county r, ESMI 0-7 cm {p[3]} at the eval month",
                            n=n, source=REL + src, line=L_s, unit="r")
    return E

def selftest():
    pc = load()
    _, ok = compute(pc)
    _, bad = compute(pc, plant="draws")
    res = dict(real_all_checks=all(ok.values()), n_checks=len(ok),
               planted_draws_refused=not bad["ci.corn.m03"] and not bad["irr.corn"],
               other_checks_unmoved=all(v for k, v in bad.items() if k not in ("ci.corn.m03", "irr.corn")))
    res["pass_"] = all(res[k] for k in ("real_all_checks", "planted_draws_refused", "other_checks_unmoved"))
    print(json.dumps(res))
    return res["pass_"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--write", action="store_true"); ap.add_argument("--ledger", default=NL.LEDGER)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    pc = load()
    out, checks = compute(pc)
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}
    E = entries(out)
    print(json.dumps(dict(n_keys=len(E), n_checks=len(checks)), indent=0))
    if a.write:
        json.dump({k: v["value"] for k, v in E.items()}, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
        os.replace(OUT + ".tmp", OUT)
        NL.add(E, a.ledger)
        print("written", len(E), "keys to", a.ledger, "and", OUT)
