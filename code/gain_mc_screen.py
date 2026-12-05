"""Monte Carlo error of every interval bound of Table S1 at 2,000 resampling draws, and the rows whose bound lies within two
Monte Carlo standard errors of zero.

The rows are those of Table S1: part (a) the temporal centres and calibrated gains of the three layers, the contrasts,
the paired and year-resampled rows and the displaced dates (further.further3.*); part (b) the sensitivity rows; part (c) the
planted signals at the shares 0.05, 0.10 and 0.20 and at 3 months. Their values are read from data/printed_values.csv.
Every key the pattern names must exist (a missing key fails the run). For a bound at tail probability p (0.025, or 0.0025
for the Bonferroni K = 10 intervals, read from the key's definition), the Monte Carlo standard error of the percentile at
B = 2,000 draws is taken as sqrt(p (1 - p) / B) / phi(z_p) x sigma, with sigma = (upper - lower) / (2 z_p), the normal
approximation the finding uses. A one-state-removed envelope takes sigma from the crop's year-block interval, since each
of its bounds is a bound of one state's year-block interval. A row is flagged when either bound lies within two such
standard errors of zero. This is a screen on the published values; gain_mc_bounds.py replaces it with the exact
order-statistic check (zero between the order statistics of ranks Bp +/- 2 sqrt(Bp(1 - p))) on the rebuilt replicates.
Selftest: the formula returns the finding's value for the temperature-removed winter wheat bound (about 0.00035 and 0.3
standard errors), a planted interval [2.5 SE, ...] is not flagged and [1.5 SE, ...] is.
Usage: gain_mc_screen.py selftest | run
Writes results/statistics/gain_mc_screen.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, published_values
import json, os, sys
import numpy as np
from scipy.stats import norm

OUT = os.path.join(ROOT, "results", "statistics", "gain_mc_screen.json")
B_DRAWS = 2000
CROPS = ("corn", "soybean", "winter_wheat", "sorghum", "cotton")
PAIRS = ("corn_vs_soybean", "soybean_vs_sorghum", "corn_vs_sorghum")
DATES = ("d00", "d15", "d45", "d60")
ARMS6 = ("noise", "single_lag0", "spring", "build2_lag0", "build3_lag0", "build4_lag0", "build5_lag0", "even")
ARMS3 = ("noise", "spring_lag0", "spring_lag1", "spring_lag2", "build2_lag0", "even")

def rows():
    r = []
    for c in CROPS:
        for lay, t in (("0-7", f"lag.{c}.l0_7"), ("28-100", f"lag.deep28_100.{c}"), ("0-28", f"lag.l0_28.{c}")):
            r.append(("a", f"temporal center {c} {lay}", t + ".weighted_mean_lag.ci", "sb"))
        for lay, g in (("0-7", f"accum.{c}.l0_7"), ("28-100", f"lag.deep28_100.{c}"), ("0-28", f"lag.l0_28.{c}")):
            r.append(("a", f"calibrated gain {c} {lay}", g + ".gain_m6_vs_benchmark.ci", "sb"))
    for k in PAIRS:
        for lay, t in (("0-7", f"lag.{k}.l0_7.diff"), ("28-100", f"lag.deep28_100.{k}.diff"), ("0-28", f"lag.l0_28.{k}.diff")):
            r.append(("a", f"temporal center {k} {lay}", t, "diff"))
    r += [("a", "temporal center corn_vs_soybean paired", "lag.paired.corn_vs_soybean.l0_7.diff", "diff"),
          ("a", "temporal center corn_vs_soybean paired, years resampled", "lag.paired.corn_vs_soybean.l0_7.yearblock.ci", "yb"),
          ("a", "temporal center corn_vs_soybean, years resampled", "lag.corn_vs_soybean.l0_7.yearblock.ci", "yb")]
    for k in ("corn_vs_soybean", "soybean_vs_sorghum"):
        for d in DATES:
            r.append(("a", f"temporal center {k} at {d}", f"further.further3.{k}.{d}.diff", "diff"))
    for c in CROPS:
        a = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
        for lab, key, kind in (("reference", a + ".ci", "sb"), ("at maturity", f"dur.{c}.d00.ci", "sb"), ("15 days", f"dur.{c}.d15.ci", "sb"),
                               ("45 days", f"dur.{c}.d45.ci", "sb"), ("60 days", f"dur.{c}.d60.ci", "sb"), ("weighted", f"dur.{c}.weighted.ci", "sb"),
                               ("3 months of three", f"dur.{c}.m3_best3.ci", "sb"), ("years resampled", f"dur.{c}.yearblock.ci", "yb"),
                               ("weighted, years resampled", f"dur.{c}.weighted.yearblock.ci", "yb"), ("one state removed", f"dur.{c}.loso.ci_envelope", "env"),
                               ("temperature removed 6", a + ".t2m6_resid.ci", "sb"), ("same years 6", a + ".t2m6_resid.same_years.ci", "sb"),
                               ("removed minus kept 6", a + ".t2m6_resid.minus_same_years.ci", "sb"), ("temperature removed 3", a + ".t2m3_resid.ci", "sb"),
                               ("removed minus kept 3", a + ".t2m3_resid.minus_same_years.ci", "sb"), ("6-month SPI", f"accum.{c}.spi.gain_m6_vs_benchmark.ci", "sb"),
                               ("SPI minus ESMI", f"accum.{c}.spi.gain_m6_vs_benchmark.minus_esmi.ci", "sb")):
            r.append(("b", f"{lab} {c}", key, kind))
    r.append(("b", "at maturity, weighted winter_wheat", "dur.winter_wheat.d00.weighted.ci", "sb"))
    w = "accum.winter_wheat.l0_7.gain_m6_vs_benchmark"
    for s in ("aridity.arid_semiarid", "aridity.dry_subhumid", "aridity.humid", "sign.r_positive", "sign.r_negative"):
        r.append(("b", f"{s} winter_wheat", f"{w}.{s}.ci", "sb"))
    r += [("b", "arid minus humid winter_wheat", f"{w}.arid_semiarid_minus_humid", "diff"),
          ("b", "r above minus at or below zero winter_wheat", f"{w}.r_positive_minus_r_negative", "diff")]
    for p, arms in (("m6plant", ARMS6), ("m6plant_s0p10", ARMS6), ("m6plant_s0p20", ARMS6), ("m3plant", ARMS3)):
        for a in arms:
            r.append(("c", f"planted {p} {a}", f"dur.{p}.{a}.ci", "sb"))
    return r

def mcse(lo, hi, p, B=B_DRAWS):
    z = norm.ppf(1 - p); sig = (hi - lo) / (2 * z)
    return float(np.sqrt(p * (1 - p) / B) / norm.pdf(z) * sig)

def interval(v):
    if isinstance(v, dict):
        return v.get("ci"), v.get("diff")
    return v, None

def screen(N):
    out, missing = [], []
    for part, lab, key, kind in rows():
        if key not in N:
            missing.append(key); continue
        e = N[key]; ci, _ = interval(e["value"])
        if ci is None:
            out.append(dict(part=part, row=lab, key=key, interval=None, note="no interval (null below the floor)")); continue
        p = 0.0025 if "Bonferroni" in (e.get("definition") or "") else 0.025
        if kind == "env":
            yb = interval(N[key.replace("loso.ci_envelope", "yearblock.ci")]["value"])[0]
            se = mcse(yb[0], yb[1], p)
        else:
            se = mcse(ci[0], ci[1], p)
        dist = [abs(ci[0]) / se, abs(ci[1]) / se]
        out.append(dict(part=part, row=lab, key=key, kind=kind, interval=ci, tail_p=p, mc_se=se, bound_distance_in_se=dist,
                        nearest=float(min(dist)), flagged=bool(min(dist) <= 2.0), side="above" if ci[0] > 0 else ("below" if ci[1] < 0 else "spans")))
    return out, missing

def selftest():
    se = mcse(0.0001, 0.0234, 0.025)
    ok1 = abs(se - 0.00035) < 0.00002 and abs(0.0001 / se - 0.3) < 0.05
    plant_far = mcse(2.5 * se, 2.5 * se + 0.0233, 0.025)
    far_ok = (2.5 * se) / plant_far > 2.0
    near_ok = (1.5 * se) / mcse(1.5 * se, 1.5 * se + 0.0233, 0.025) <= 2.0
    res = dict(finding_value_se=se, finding_value_distance=0.0001 / se, reproduces_finding=bool(ok1), far_plant_not_flagged=bool(far_ok),
               near_plant_flagged=bool(near_ok), pass_=bool(ok1 and far_ok and near_ok))
    print(json.dumps(res)); return res

def run():
    st = selftest(); assert st["pass_"], st
    N = published_values()
    out, missing = screen(N)
    assert not missing, ("Table S1 keys missing from data/printed_values.csv", missing)
    fl = [o for o in out if o.get("flagged")]
    res = dict(selftest=st, values_table="data/printed_values.csv", draws=B_DRAWS, rows=out, n_intervals=len(out),
               n_flagged=len(fl), flagged=[dict(row=o["row"], key=o["key"], interval=o["interval"], nearest_se=o["nearest"]) for o in fl])
    json.dump(res, open(OUT, "w"), indent=1)
    print(len(out), "intervals;", len(fl), "flagged")
    for o in fl:
        print(f"  {o['part']} {o['row']}: {o['interval']} nearest bound {o['nearest']:.2f} SE (SE {o['mc_se']:.2g}, p {o['tail_p']})")

if __name__ == "__main__":
    {"selftest": selftest, "run": run}[sys.argv[1]]()
