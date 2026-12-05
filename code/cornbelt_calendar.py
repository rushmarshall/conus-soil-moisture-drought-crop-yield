"""The evaluation-anchor offset of corn and soybean and their calendar-month temporal centres inside and outside the Corn
Belt. Rules (fixed before any value below was computed):
 regions   the Corn Belt of county_statistics.REGIONS (states 17 18 19 26 27 29 39 55), checked equal to the list of
           further_analyses.REGIONS that calendar_maturity_gap.py reads; outside = every other county of the crop's fixed set.
 offset    on the counties of the fixed set holding both crops (the panel's evaluation month, one month before the GGCMI
           Phase 3 rainfed maturity month), inside and outside the Corn Belt: n, the mean evaluation month of each crop, the
           mean of corn minus soybean, and the shares of counties where corn is evaluated later, in the same month, earlier.
 centre    the pooled ridge distributed-lag regression of record (layer_lag.py run swvl1; lag_center_stats.fit), refitted
           for corn and for soybean on the counties inside and outside the Corn Belt; weighted mean lag sum m|b_m| / sum |b_m|.
 calendar  the Table S4 form (figure_derived_values.calendar_centre): the mean evaluation month of the counties fitted minus
           their weighted mean lag; its interval over the published joint state draws (2,000, seed 20261116, union of the five
           crops' states), per replicate the replicate-weighted mean evaluation month minus the replicate's refitted lag;
           corn minus soybean in calendar centre and in lag within each region, within the same draws (percentile 95%,
           finite replicates counted). The Corn Belt has 8 states, fewer than MIN_STATES = 10: descriptive only there.
Gates (any failure exits 1 and writes nothing):
 G1  the all-county corn and soybean fits reproduce lag.<crop>.l0_7.{loadings,weighted_mean_lag,weighted_mean_lag.ci} of
     data/printed_values.csv at |d| <= 1e-12.
 G2  the panel reproduces cal.cornbelt.corn.eval_month_09.share and cal.cornbelt.soybean.eval_month_08.share (and their n),
     and the all-county calendar centres reproduce calendar_centre.corn and .soybean of data/results/figure_derived_values.json,
     |d| <= 1e-9.
 G3  the two Corn Belt lists are equal.
 Plant: 1e-9 added to the first corn loading of the same fit must fail G1 (recorded as gates.plant_loadings; the run
 stops when it passes); --plant loadings applies it to G1 itself, which must then stop the run.
Output: results/statistics/cornbelt_calendar.json and .log.
Usage: cornbelt_calendar.py run [--plant loadings] | numbers [--dry] [--publish]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, RESULTS, published_values
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys, json, time
import numpy as np
import county_statistics as B
import lag_center_stats as LC

NAME = "cornbelt_calendar"
OUT = os.path.join(RESULTS, "statistics", NAME + ".json")
LOG = os.path.join(RESULTS, "statistics", NAME + ".log")
FDV = os.path.join(ROOT, "data", "results", "figure_derived_values.json")
CROPS = ("corn", "soybean")
BELT = B.REGIONS["Corn Belt"]

def log(m):
    s = time.strftime("%H:%M:%S") + " " + m
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")

def fdv(key):
    d = json.load(open(FDV))
    for v in d.values():
        if isinstance(v, dict) and key in v:
            return v[key]["value"] if isinstance(v[key], dict) else v[key]
    raise KeyError(key)

def offset(ev):
    both = ev["corn"].index.intersection(ev["soybean"].index)
    out = {}
    for name, sel in (("cornbelt", np.isin(both // 1000, BELT)), ("outside", ~np.isin(both // 1000, BELT)), ("all", np.ones(len(both), bool))):
        f = both[sel]; c, s = ev["corn"].loc[f].values, ev["soybean"].loc[f].values; d = c - s
        out[name] = dict(n_paired=int(len(f)), n_states=int(len(set(f // 1000))), mean_eval_corn=float(c.mean()),
                         mean_eval_soybean=float(s.mean()), corn_minus_soybean=float(d.mean()),
                         share_corn_later=float(100 * (d > 0).mean()), share_equal=float(100 * (d == 0).mean()),
                         share_corn_earlier=float(100 * (d < 0).mean()))
    return out

def run(plant=None):
    import pandas as pd
    import further_analyses as FA
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(LOG, "a").write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} run plant={plant}\n")
    pub = published_values()
    gates = {"G3": dict(county_statistics=list(BELT), further_analyses=list(FA.REGIONS["Corn Belt"]),
                        pass_=tuple(BELT) == tuple(FA.REGIONS["Corn Belt"]) == (17, 18, 19, 26, 27, 29, 39, 55))}
    panel, arrays, U, cnt = LC.setup()
    ev, fits, inp = {}, {}, {}
    for c in CROPS:
        fips, st, A = arrays[c]
        L, evm = LC.lag_inputs(panel, c, fips)
        ev[c] = pd.Series(evm, index=fips); inp[c] = (fips, st, A, L, evm)
    g2 = {}
    for c, m in (("corn", 9), ("soybean", 8)):
        fips, evm = inp[c][0], inp[c][4]; inb = np.isin(fips // 1000, BELT)
        v = 100 * float((evm[inb] == m).mean()); k = f"cal.cornbelt.{c}.eval_month_{m:02d}.share"
        g2[k] = dict(d=abs(v - pub[k]["value"]), n=int(inb.sum()), n_published=pub[k]["n"],
                     pass_=bool(abs(v - pub[k]["value"]) <= 1e-9 and int(inb.sum()) == pub[k]["n"]))
    off = offset(ev)
    log(f"offset {json.dumps(off)}")
    res_c = {}
    for c in CROPS:
        fips, st, A, L, evm = inp[c]
        t0 = time.time()
        f = LC.fit(A["Yield"], L, st, U, cnt, [])
        g = LC.reproduce(c, dict(f, coef=f["coef"] + (np.eye(1, B.LAGS) * 1e-9 if (plant == "loadings" and c == "corn") else 0)), pub)
        gates[f"G1.{c}"] = g
        if c == "corn":
            gp = LC.reproduce(c, dict(f, coef=f["coef"] + np.eye(1, B.LAGS) * 1e-9), pub)
            gates["plant_loadings"] = dict(gate_on_planted=gp, refused=not gp["pass_"], pass_=not gp["pass_"])
        cal = float(evm.mean() - f["ml"][0]); want = fdv(f"calendar_centre.{c}")
        g2[f"calendar_centre.{c}"] = dict(value=cal, published=want, d=abs(cal - want), pass_=bool(abs(cal - want) <= 1e-9))
        log(f"{c} all counties {time.time() - t0:.0f} s; G1 {g}; calendar {cal:.4f} vs {want}")
        fits[(c, "all")] = (f, st, evm)
        for reg in ("cornbelt", "outside"):
            sel = np.isin(fips // 1000, BELT) if reg == "cornbelt" else ~np.isin(fips // 1000, BELT)
            t0 = time.time()
            fits[(c, reg)] = (LC.fit(A["Yield"][sel], L[:, sel], st[sel], U, cnt, []), st[sel], evm[sel])
            log(f"{c} {reg}: n {int(sel.sum())} {time.time() - t0:.0f} s")
    gates["G2"] = dict(checks=g2, pass_=all(v["pass_"] for v in g2.values()))
    ok = all(v["pass_"] for v in gates.values())
    log("gates " + ("pass" if ok else "FAIL " + json.dumps({k: v for k, v in gates.items() if not v["pass_"]})))
    if not ok:
        sys.exit(1 if not plant else f"PLANT {plant} refused")
    if plant:
        sys.exit(f"PLANT {plant} passed every gate: the plant did not fire")
    nb = B.N_BOOT + 1
    for (c, reg), (f, st, evm) in fits.items():
        M = B.mult(U, cnt, st); w = M.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            evb = np.where(w > 0, (M @ evm) / w, np.nan)
        lagb = f["ml"][1:nb]
        res_c[f"{c}.{reg}"] = dict(n_counties=int(len(evm)), n_states=int(len(set(st))), descriptive_only=bool(len(set(st)) < B.MIN_STATES),
                                   loadings=f["coef"][0].tolist(), weighted_mean_lag=float(f["ml"][0]), weighted_mean_lag_ci=B.ci(lagb.copy()),
                                   mean_eval_month=float(evm.mean()), calendar_centre=float(evm.mean() - f["ml"][0]),
                                   calendar_centre_ci=B.ci((evb - lagb).copy()), n_finite=int(np.isfinite(evb - lagb).sum()),
                                   _cal_boot=(evb - lagb), _lag_boot=lagb)
    diffs = {}
    for reg in ("all", "cornbelt", "outside"):
        a, b = res_c[f"corn.{reg}"], res_c[f"soybean.{reg}"]
        for stat, bk in (("calendar_centre", "_cal_boot"), ("weighted_mean_lag", "_lag_boot")):
            db = a[bk] - b[bk]
            diffs[f"{reg}.{stat}"] = dict(diff=float(a[stat] - b[stat]), ci=B.ci(db.copy()), n_finite=int(np.isfinite(db).sum()))
    for v in res_c.values():
        v.pop("_cal_boot"); v.pop("_lag_boot")
    for k, v in res_c.items():
        log(f"{k}: n {v['n_counties']} states {v['n_states']} lag {v['weighted_mean_lag']:.3f} {np.round(v['weighted_mean_lag_ci'], 3).tolist()} "
            f"eval {v['mean_eval_month']:.3f} calendar {v['calendar_centre']:.3f} {np.round(v['calendar_centre_ci'], 3).tolist()}")
    log("corn minus soybean " + json.dumps(diffs))
    res = dict(rules=__doc__.split("Rules (fixed before any value below was computed):")[1].split("Output:")[0].strip(),
               gates=gates, offset=off, fits=res_c, corn_minus_soybean=diffs, n_boot=int(B.N_BOOT), seed=int(B.SEED))
    with open(OUT + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(OUT + ".tmp", OUT)
    log("wrote " + OUT)

SRC = "results/statistics/cornbelt_calendar.json"
REG = dict(cornbelt="Corn Belt counties (states 17 18 19 26 27 29 39 55)", outside="counties outside the Corn Belt",
           all="all counties of the fixed set")

def entries():
    from values_ledger import line
    d = json.load(open(OUT)); assert all(v["pass_"] for v in d["gates"].values())
    Lo = line("cornbelt_calendar.py", r"def offset\(ev\)")
    L = line("cornbelt_calendar.py", r"fits\[\(c, reg\)\] = \(LC.fit\(")
    Ld = line("cornbelt_calendar.py", r'diffs\[f"\{reg\}\.\{stat\}"\]')
    D = ("pooled ridge distributed-lag regression of record (1-month ESMI 0-7 cm, lags 0 to 5) refitted on these counties; "
         "interval over the finite replicates of the 2,000 joint state draws (seed 20261116), each refitted with its own penalty")
    out = {}
    for reg, v in d["offset"].items():
        P, n = f"cal.{reg}.paired", v["n_paired"]
        put = lambda k, val, unit, df: out.__setitem__(f"{P}.{k}", dict(value=val, n=n, source=SRC, line=Lo, unit=unit,
            definition=f"{REG[reg]} of the fixed set holding both corn and soybean: {df} (evaluation month one month before the GGCMI Phase 3 rainfed maturity month)"))
        put("n_states", v["n_states"], "states", "number of states")
        put("corn.mean_eval_month", v["mean_eval_corn"], "month", "mean evaluation month of corn")
        put("soybean.mean_eval_month", v["mean_eval_soybean"], "month", "mean evaluation month of soybean")
        put("corn_minus_soybean.eval_month.mean", v["corn_minus_soybean"], "months", "mean over counties of the corn evaluation month minus the soybean evaluation month")
        put("corn_minus_soybean.eval_month.share_corn_later", v["share_corn_later"], "percent", "share of counties where corn is evaluated in a later month than soybean")
        put("corn_minus_soybean.eval_month.share_equal", v["share_equal"], "percent", "share of counties where both crops are evaluated in the same month")
    for k, v in d["fits"].items():
        c, reg = k.split(".")
        if reg == "all":
            P = f"lag.{c}.l0_7.calendar_centre"
            out[P + ".ci"] = dict(value=v["calendar_centre_ci"], n=v["n_counties"], source=SRC, line=L, unit="month",
                definition=f"{c}, {REG[reg]}: 95% interval of the calendar centre (mean evaluation month minus the weighted mean lag, the Table S4 form; per replicate the replicate-weighted mean evaluation month minus the replicate's lag); {D}")
            continue
        P, n = f"lag.{c}.l0_7.{reg}", v["n_counties"]
        put = lambda kk, val, unit, df: out.__setitem__(f"{P}.{kk}", dict(value=val, n=n, source=SRC, line=L, unit=unit, definition=f"{c}, {REG[reg]}: {df}; {D}"))
        put("n_states", v["n_states"], "states", "number of states holding the counties")
        put("descriptive_only", v["descriptive_only"], "flag", "true when the counties lie in fewer than 10 states (the chapter's MIN_STATES rule)")
        put("loadings", v["loadings"], "standardized coefficient", "the six standardized loadings, lag 0 (crop month) to 5")
        put("weighted_mean_lag", v["weighted_mean_lag"], "months", "weighted mean lag sum m|b_m| / sum |b_m|")
        put("weighted_mean_lag.ci", v["weighted_mean_lag_ci"], "months", "95% percentile interval of the weighted mean lag")
        put("mean_eval_month", v["mean_eval_month"], "month", "mean evaluation month of the counties")
        put("calendar_centre", v["calendar_centre"], "month", "calendar centre: mean evaluation month minus the weighted mean lag (the Table S4 form)")
        put("calendar_centre.ci", v["calendar_centre_ci"], "month", f"95% percentile interval of the calendar centre over {v['n_finite']} finite replicates")
    for k, v in d["corn_minus_soybean"].items():
        reg, stat = k.split(".")
        out[f"lag.corn_vs_soybean.l0_7.{reg}.{stat}_diff"] = dict(value=dict(diff=v["diff"], ci=v["ci"]), n=None, source=SRC, line=Ld, unit="months",
            definition=f"corn minus soybean, {REG[reg]}: difference in the {'calendar centre (mean evaluation month minus weighted mean lag)' if stat == 'calendar_centre' else 'weighted mean lag'}, with its 95% percentile interval within the same joint draws ({v['n_finite']} finite replicates); {D}")
    return out

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "run":
        run(sys.argv[sys.argv.index("--plant") + 1] if "--plant" in sys.argv else None)
    elif st == "numbers":
        LC.entries = entries; LC.SRC = SRC
        LC.numbers("--dry" in sys.argv, "--publish" in sys.argv)
    elif st == "selftest":
        pub = published_values(); panel, arrays, U, cnt = LC.setup(); fips, s_, A = arrays["corn"]
        L, evm = LC.lag_inputs(panel, "corn", fips); f = LC.fit(A["Yield"], L, s_, U, cnt, [])
        g = LC.reproduce("corn", f, pub); gp = LC.reproduce("corn", dict(f, coef=f["coef"] + np.eye(1, B.LAGS) * 1e-9), pub)
        dc = abs(float(evm.mean() - f["ml"][0]) - fdv("calendar_centre.corn"))
        ds = abs(100 * float((evm[np.isin(fips // 1000, BELT)] == 9).mean()) - pub["cal.cornbelt.corn.eval_month_09.share"]["value"])
        ok = bool(g["pass_"] and not gp["pass_"] and dc <= 1e-9 and ds <= 1e-9)
        print(json.dumps(dict(G1_corn=g, calendar_centre_d=dc, cornbelt_sep_share_d=ds, plant_loadings=gp,
                              plant_refused=not gp["pass_"], pass_=ok))); sys.exit(0 if ok else 1)
    else:
        sys.exit("unknown stage; usage: cornbelt_calendar.py run [--plant loadings] | selftest | numbers [--dry] [--publish]")
