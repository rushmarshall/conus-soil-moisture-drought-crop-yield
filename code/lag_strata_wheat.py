"""The distributed-lag regression of winter wheat fitted within arid rainfed and within humid counties.
Rules (fixed before any value below was computed):
 model     the pooled ridge distributed-lag regression of record (layer_lag.py run swvl1; lag_center_stats.fit): county
           yields on the six 1-month ESMI 0-7 cm values at lags 0 (the crop month) to 5, county intercepts and trends
           partialled out, penalty by inner leave-one-block-out cross-validation in every fit and replicate, refitted on
           the counties of one stratum only.
 strata    arid_rainfed  winter wheat counties of the fixed set with aridity index below 0.5 (the arid and semi-arid class
                         of gain_strata.py; data/inputs/county_aridity_class.csv, gridMET 1991-2020) and irrigated class
                         "rainfed" (irrigated share below 0.25; data/results/irrigated_share_by_county.csv);
           humid         winter wheat counties with aridity index 0.65 or above (gain_strata.py's humid class), any
                         irrigated class.
 interval  the published joint state draws (2,000, seed 20261116, union of the five crops' states), each replicate refitted
           on the stratum's counties with their state multiplicities; a replicate that draws none of the stratum's states
           is not finite and is counted out; percentile 95% interval over the finite replicates.
 reported  per stratum: n counties, n states, the loadings and their signs, the lag of the largest |loading|, the weighted
           mean lag (sum m|b_m| / sum |b_m|) and the squared-loading centre c2 (lag_center_stats.py) with intervals, the 15
           selected penalties, the mean evaluation month and the calendar centre (mean evaluation month minus the weighted
           mean lag, the Table S4 form); arid rainfed minus humid in both centres within the same draws.
 floor     the chapter's rule (county_statistics.MIN_STATES = 10): a stratum with sample counties in fewer than 10 states
           is descriptive only; its interval is reported but not read as inference.
Gates: G1 the all-county winter wheat fit reproduces lag.winter_wheat.l0_7.{loadings,weighted_mean_lag,weighted_mean_lag.ci}
 of data/printed_values.csv at |d| <= 1e-12; --plant loadings (1e-9 on the first all-county loading) must refuse.
Output: results/statistics/lag_strata_wheat.json and .log.
Usage: lag_strata_wheat.py run [--plant loadings] | numbers [--dry] [--publish]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, RESULTS, published_values
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys, json, time
import numpy as np
import pandas as pd
import county_statistics as B
import lag_center_stats as LC

NAME = "lag_strata_wheat"
OUT = os.path.join(RESULTS, "statistics", NAME + ".json")
LOG = os.path.join(RESULTS, "statistics", NAME + ".log")
ARID = os.path.join(ROOT, "data", "inputs", "county_aridity_class.csv")
IRR = os.path.join(ROOT, "data", "results", "irrigated_share_by_county.csv")
CROP = "winter_wheat"

def log(m):
    s = time.strftime("%H:%M:%S") + " " + m
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")

def strata(fips):
    a = pd.read_csv(ARID, dtype={"FIPS": int}).set_index("FIPS").aridity_index.reindex(fips).values
    i = pd.read_csv(IRR); i = i[i.crop == CROP].set_index("FIPS").irrigated_class.reindex(fips).values
    return dict(arid_rainfed=np.isfinite(a) & (a < 0.5) & (i == "rainfed"), humid=np.isfinite(a) & (a >= 0.65))

def summary(f, sel_st, evm, M):
    nb = f["nb"]; coef0 = f["coef"][0]
    ml, cc = f["ml"][1:nb], f["c2"][1:nb]
    lam0 = f["lam"][0].astype(int)
    w = M.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ev_b = (M @ evm) / w
    cal_b = np.where(w > 0, ev_b - ml, np.nan)
    return dict(n_counties=int(len(evm)), n_states=int(len(set(sel_st))), descriptive_only=bool(len(set(sel_st)) < B.MIN_STATES),
                loadings=coef0.tolist(), loading_signs=["+" if b > 0 else "-" for b in coef0],
                peak_abs_lag=int(np.argmax(np.abs(coef0))), sum_abs_loadings=float(np.abs(coef0).sum()),
                weighted_mean_lag=float(f["ml"][0]), weighted_mean_lag_ci=B.ci(ml.copy()), n_finite=int(np.isfinite(ml).sum()),
                c2=float(f["c2"][0]), c2_ci=B.ci(cc.copy()),
                penalty_full_sample=[float(B.RIDGE_GRID[i]) for i in lam0], n_folds_at_grid_max=int((lam0 == LC.GRID_MAX).sum()),
                mean_eval_month=float(evm.mean()), calendar_centre=float(evm.mean() - f["ml"][0]),
                calendar_centre_ci=B.ci(cal_b.copy()))

def run(plant=None):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(LOG, "a").write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} run plant={plant}\n")
    pub = published_values()
    panel, arrays, U, cnt = LC.setup()
    fips, st, A = arrays[CROP]
    L, evm = LC.lag_inputs(panel, CROP, fips)
    t0 = time.time()
    f = LC.fit(A["Yield"], L, st, U, cnt, [])
    g1 = LC.reproduce(CROP, dict(f, coef=f["coef"] + (np.eye(1, B.LAGS) * 1e-9 if plant == "loadings" else 0)), pub)
    log(f"all counties: {time.time() - t0:.0f} s; G1 {g1}")
    if not g1["pass_"]:
        sys.exit(1 if not plant else f"PLANT {plant} refused by G1 (max dev {max(v for k, v in g1.items() if k != 'pass_'):.3g})")
    if plant:
        sys.exit(f"PLANT {plant} passed every gate: the plant did not fire")
    out, fits = {}, {}
    for name, sel in strata(fips).items():
        t0 = time.time()
        fs = LC.fit(A["Yield"][sel], L[:, sel], st[sel], U, cnt, [])
        out[name] = summary(fs, st[sel], evm[sel], B.mult(U, cnt, st[sel]))
        fits[name] = fs
        v = out[name]
        log(f"{name}: {time.time() - t0:.0f} s; n {v['n_counties']} states {v['n_states']} loadings {np.round(v['loadings'], 4).tolist()} "
            f"centre {v['weighted_mean_lag']:.3f} {np.round(v['weighted_mean_lag_ci'], 3).tolist()} c2 {v['c2']:.3f} "
            f"{np.round(v['c2_ci'], 3).tolist()} penalty max-folds {v['n_folds_at_grid_max']} calendar {v['calendar_centre']:.2f}")
    nb = f["nb"]; diff = {}
    for stat in ("ml", "c2"):
        a, b = fits["arid_rainfed"][stat], fits["humid"][stat]
        diff[("centre" if stat == "ml" else "c2")] = dict(diff=float(a[0] - b[0]), ci=B.ci((a[1:nb] - b[1:nb]).copy()),
                                                          n_finite=int(np.isfinite(a[1:nb] - b[1:nb]).sum()))
    log(f"arid rainfed minus humid: {diff}")
    res = dict(rules=__doc__.split("Rules (fixed before any value below was computed):")[1].split("Gates:")[0].strip(),
               gates=dict(G1=g1), all_counties=dict(n_counties=int(len(fips)), weighted_mean_lag=float(f["ml"][0]),
                                                     c2=float(f["c2"][0]), loadings=f["coef"][0].tolist()),
               strata=out, arid_rainfed_minus_humid=diff, n_boot=int(B.N_BOOT), seed=int(B.SEED))
    with open(OUT + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(OUT + ".tmp", OUT)
    log("wrote " + OUT)

SRC = "results/statistics/lag_strata_wheat.json"
LAB = dict(arid_rainfed="arid and semi-arid (aridity index below 0.5) rainfed (irrigated share below 0.25) winter wheat counties",
           humid="humid (aridity index 0.65 or above) winter wheat counties")

def entries():
    from values_ledger import line
    d = json.load(open(OUT)); assert d["gates"]["G1"]["pass_"]
    L = line("lag_strata_wheat.py", r"fs = LC.fit\(")
    D = ("pooled ridge distributed-lag regression of record refitted on these counties only, 1-month ESMI 0-7 cm at lags 0 "
         "(crop month) to 5; intervals over the finite replicates of the 2,000 joint state draws (seed 20261116), each refitted with its own penalty")
    out = {}
    for s, v in d["strata"].items():
        P, n, lab = f"lag.winter_wheat.l0_7.{s}", v["n_counties"], LAB[s]
        put = lambda k, val, unit, df, nn=n: out.__setitem__(f"{P}.{k}", dict(value=val, n=nn, source=SRC, line=L, unit=unit, definition=f"{lab}: {df}; {D}"))
        put("n_states", v["n_states"], "states", "number of states holding these counties")
        put("descriptive_only", v["descriptive_only"], "flag", "true when the counties lie in fewer than 10 states (the chapter's MIN_STATES rule), so the stratum is descriptive only")
        put("loadings", v["loadings"], "standardized coefficient", "the six standardized loadings, lag 0 (crop month) to 5")
        put("loading_signs", v["loading_signs"], "list", "signs of the six loadings")
        put("peak_abs_lag", v["peak_abs_lag"], "months", "lag (months before the crop month) of the largest absolute loading")
        put("weighted_mean_lag", v["weighted_mean_lag"], "months", "weighted mean lag sum m|b_m| / sum |b_m|")
        put("weighted_mean_lag.ci", v["weighted_mean_lag_ci"], "months", f"95% percentile interval of the weighted mean lag over {v['n_finite']} finite replicates")
        put("c2", v["c2"], "months", "squared-loading centre c2 = sum m b_m^2 / sum b_m^2")
        put("c2.ci", v["c2_ci"], "months", "95% percentile interval of c2")
        put("penalty.full_sample", v["penalty_full_sample"], "ridge penalty", "penalty selected in each of the 15 outer folds of the full-stratum fit")
        put("penalty.n_folds_at_grid_max", v["n_folds_at_grid_max"], "folds", "number of the 15 outer folds selecting the grid maximum 1000", 15)
        put("mean_eval_month", v["mean_eval_month"], "month", "mean evaluation month of these counties (GGCMI Phase 3 rainfed calendar)")
        put("calendar_centre", v["calendar_centre"], "month", "mean evaluation month minus the weighted mean lag (the Table S4 calendar-centre form)")
        put("calendar_centre.ci", v["calendar_centre_ci"], "month", "95% percentile interval of the calendar centre (per replicate: replicate-weighted mean evaluation month minus the replicate's weighted mean lag)")
    for k, v in d["arid_rainfed_minus_humid"].items():
        out[f"lag.winter_wheat.l0_7.arid_rainfed_minus_humid.{k}"] = dict(
            value=dict(diff=v["diff"], ci=v["ci"]), n=None, source=SRC, line=L, unit="months",
            definition=f"arid rainfed minus humid winter wheat counties in the {'weighted mean lag' if k == 'centre' else 'squared-loading centre c2'}, with its 95% percentile interval within the same joint draws ({v['n_finite']} finite replicates); {D}")
    return out

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "run":
        run(sys.argv[sys.argv.index("--plant") + 1] if "--plant" in sys.argv else None)
    elif st == "numbers":
        LC.entries = entries; LC.SRC = SRC
        LC.numbers("--dry" in sys.argv, "--publish" in sys.argv)
    elif st == "selftest":
        pub = published_values(); panel, arrays, U, cnt = LC.setup(); fips, s_, A = arrays[CROP]
        f = LC.fit(A["Yield"], LC.lag_inputs(panel, CROP, fips)[0], s_, U, cnt, [])
        g = LC.reproduce(CROP, f, pub); gp = LC.reproduce(CROP, dict(f, coef=f["coef"] + np.eye(1, B.LAGS) * 1e-9), pub)
        ok = bool(g["pass_"] and not gp["pass_"])
        print(json.dumps(dict(G1=g, plant_loadings=gp, plant_refused=not gp["pass_"], pass_=ok))); sys.exit(0 if ok else 1)
    else:
        sys.exit("unknown stage; usage: lag_strata_wheat.py run [--plant loadings] | selftest | numbers [--dry] [--publish]")
