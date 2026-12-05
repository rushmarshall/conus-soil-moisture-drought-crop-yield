"""The winter wheat calibrated six-month gain with temperature residualized inside the folds, by aridity stratum, and the
few-cluster intervals of its arid and semi-arid row.

The per-county gains are those of gain_temp_infold.py: the
residualization slope on detrended ERA5-Land 2 m air temperature (the 3- or 6-month mean ending at the evaluation month) is
fitted inside each blocked five-year training fold, and the calibration permutes yield anomaly and temperature together (200
permutations, the seed streams of gain_covariates.SEEDS). Its job for winter wheat is rerun for both windows; the 'infold' arm
is the published t2m{w}_resid_infold row. The strata are those of gain_strata.strata (aridity index below 0.5, 0.5 to 0.65,
0.65 or above) with its floor (gain_strata.resolved: at least 30 counties in at least 5 states, else the mean and interval are
null), on the counties of the in-fold row (county-years with temperature). Each stratum mean carries the 95% joint
state-bootstrap interval of the same 2,000 draws (gain_covariates.setup, seed 20261116). For the arid and semi-arid stratum at
6 months, the few-cluster methods of gain_few_clusters.py (imported): wild cluster bootstrap (restricted, CR1 t, test inversion
at 5%) with Rademacher weights over all 2^G sign vectors and with Webb weights (9,999 draws; generator seeded with
[20261204, 2, 50], the seed of the reference-test arid stratum in gain_few_clusters_ww.py), and the delete-one-state jackknife
with t on G - 1; its state-bootstrap interval is also given at 10,000 draws (first 2,000 the same draws) with the Monte
Carlo range of its lower bound.
Selftest (stage selftest computes the same arrays and writes nothing; stage run applies it to the arrays before writing): the
national in-fold mean and interval reproduce the published t2m6_resid_infold and t2m3_resid_infold within 1e-12; a 1e-9 shift
of every county is refused; the arid stratum centred on its mean gives p = 1 under both weight sets.
Usage: gain_temp_infold_strata.py selftest | run | numbers [--publish]
Writes results/statistics/gain_temp_infold_strata.json.
"""
import os as _os, sys as _sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import PUBLISHED, published_values
import json, os, sys, time
import numpy as np
import gain_temp_infold as TI
import gain_covariates as G
import gain_strata as GS
import gain_few_clusters as GF

C = "winter_wheat"
WINDOWS = (6, 3)
CLS = ("aridity.arid_semiarid", "aridity.dry_subhumid", "aridity.humid")
FN = "gain_temp_infold_strata.json"
TOL = 1e-12
WEBB_RNG = [GF.WEBB_SEED, 2, 50]

def compute():
    panel, arrays, U, cnt = G.setup()
    jobs = {(C, w): TI.inputs(C, w, panel, arrays) for w in WINDOWS}
    D = {key[1]: v for key, v in TI.run_pool(jobs)}
    fips, st, _ = arrays[C]
    COMPUTED.update(arrays=arrays, U=U, cnt=cnt)
    return D, fips, st, TI.B.mult(U, cnt, st)

COMPUTED = {}

def at_10000(d, st, ci_published_draws):
    from lag_contrast_resample import mc_check
    B_ = TI.B; arrays = COMPUTED["arrays"]
    B_.N_BOOT = 10000
    try:
        U, cnt = B_.state_draws([set(arrays[c][1]) for c in B_.CROPS])
    finally:
        B_.N_BOOT = 2000
    assert np.array_equal(U, COMPUTED["U"]) and np.array_equal(cnt[:2000], COMPUTED["cnt"]), "10,000 draws do not extend the 2,000"
    b = B_.boot_mean(d, B_.mult(U, cnt, st))
    assert float(np.max(np.abs(np.subtract(B_.ci(b[:2000]), ci_published_draws)))) <= TOL
    return dict(ci_10000=B_.ci(b), mc_2000=mc_check(b[:2000], 0.025), mc_10000=mc_check(b, 0.025))

def gates(D, fips, st, M):
    pub = published_values(); g = {}
    for w in WINDOWS:
        P = f"accum.{C}.l0_7.gain_m6_vs_benchmark.t2m{w}_resid_infold"
        ref = [pub[P + ".mean"]["value"]] + pub[P + ".ci"]["value"]
        def dev(d):
            s_ = G.summ(d, M); return float(np.max(np.abs(np.subtract([s_["mean"]] + s_["ci"], ref))))
        g[f"t2m{w}"] = dict(max_abs_dev=dev(D[w]["infold"]), n=int(np.isfinite(D[w]["infold"]).sum()), published_n=pub[P + ".mean"]["n"],
                            plant_1e9_refused=bool(dev(D[w]["infold"] + 1e-9) > TOL))
    S = GS.strata(C, fips); dm = np.where(S["aridity.arid_semiarid"], D[6]["infold"], np.nan)
    nul = GF.few(dm - np.nanmean(dm), np.ones_like(dm), st, np.random.default_rng(1))
    g["null_p_zero"] = dict(webb=nul["wild_webb"]["p_zero"], rademacher=nul["wild_rademacher"]["p_zero"])
    g["pass_"] = bool(all(v["max_abs_dev"] <= TOL and v["n"] == v["published_n"] and v["plant_1e9_refused"] for k, v in g.items() if k.startswith("t2m"))
                      and nul["wild_webb"]["p_zero"] == 1.0 and nul["wild_rademacher"]["p_zero"] == 1.0)
    print(json.dumps(g)); return g

def selftest():
    D, fips, st, M = compute()
    return gates(D, fips, st, M)

def run():
    t0 = time.time(); D, fips, st, M = compute()
    g = gates(D, fips, st, M); assert g["pass_"], g
    S = GS.strata(C, fips); out = {}
    for w in WINDOWS:
        out[f"t2m{w}"] = {}
        for nm in CLS:
            dm = np.where(S[nm], D[w]["infold"], np.nan); f = np.isfinite(dm); gs, Wg, _ = GF.clusters(dm, np.ones_like(dm), st)
            e = dict(n_counties=int(f.sum()), n_states=int(len(gs)), kish_states=GF.kish(Wg), resolved=GS.resolved(int(f.sum()), int(len(gs))))
            if e["resolved"]:
                s = G.summ(dm, M); e.update(mean=s["mean"], ci=s["ci"], reading_state_bootstrap=GF.reading(s["ci"]))
                if w == 6 and nm == "aridity.arid_semiarid":
                    e.update(GF.few(dm, np.ones_like(dm), st, np.random.default_rng(WEBB_RNG)), webb_seed=WEBB_RNG)
                    e.update(at_10000(dm, st, e["ci"]))
                    e["reading_few_cluster"] = {k: GF.reading(e[k]["ci"]) for k in ("wild_webb", "wild_rademacher", "jackknife_t")}
            out[f"t2m{w}"][nm] = e
            TI.B.log(f"t2m{w} {nm}: " + json.dumps(TI.F.jsonable(e)))
    res = dict(selftest=g, crop=C, draws=dict(state_bootstrap=2000, seed=20261116), permutations=200, strata=out,
               floor=dict(min_counties=GS.MIN_N, min_states=GS.MIN_STATES), seconds=time.time() - t0)
    json.dump(TI.F.jsonable(res), open(os.path.join(TI.OUT, FN), "w"), indent=1)

def keys():
    d = json.load(open(os.path.join(TI.OUT, FN))); assert d["selftest"]["pass_"]
    src, ln = f"results/statistics/{FN}", "gain_temp_infold_strata.py:run"
    lab = dict(arid_semiarid="arid and semi-arid counties (aridity index below 0.5)", dry_subhumid="dry sub-humid counties (aridity index 0.5 to 0.65)",
               humid="humid counties (aridity index 0.65 or above)")
    k = {}
    for wk, rows in d["strata"].items():
        w = wk[3:]
        for nm, e in rows.items():
            s = nm.split(".")[1]; P = f"accum.{C}.l0_7.gain_m6_vs_benchmark.t2m{w}_resid_infold.{nm}"
            df = (f"winter wheat: the calibrated six-month gain of accum.{C}.l0_7.gain_m6_vs_benchmark.t2m{w}_resid_infold (yield residualized on the "
                  f"{w}-month mean 2 m air temperature with the slope fitted inside each training fold; 200 paired permutations), cross-county mean over "
                  f"the {lab[s]} of gain_strata.py among the counties of that row; null below the floor of gain_strata.py "
                  f"(at least {GS.MIN_N} counties in at least {GS.MIN_STATES} states)")
            k[P + ".mean"] = dict(value=e.get("mean"), definition=df, n=e["n_counties"], source=src, line=ln, unit="R2")
            k[P + ".ci"] = dict(value=e.get("ci"), definition=f"95% joint state-bootstrap interval of {P}.mean (2,000 draws, seed 20261116, the draws of the reference test)",
                                n=e["n_counties"], source=src, line=ln, unit="R2")
            k[P + ".n_counties"] = dict(value=e["n_counties"], definition=f"counties behind {P}.mean", n=e["n_counties"], source=src, line=ln, unit="counties")
            k[P + ".n_states"] = dict(value=e["n_states"], definition=f"states holding the counties behind {P}.mean", n=e["n_counties"], source=src, line=ln, unit="states")
            if "wild_webb" in e:
                k[f"fewcl.{C}.t2m{w}_resid_infold.{nm}.few_cluster"] = dict(
                    value=dict(n_counties=e["n_counties"], n_states=e["n_states"], kish_states=e["kish_states"], mean=e["mean"], ci_state_bootstrap=e["ci"],
                               wild_rademacher=e["wild_rademacher"], wild_webb=e["wild_webb"], jackknife_t=e["jackknife_t"]["ci"],
                               reading_few_cluster=e["reading_few_cluster"], ci_state_bootstrap_10000=e["ci_10000"],
                               mc_range_lower_2000=e["mc_2000"]["lower"]["value_range"], mc_range_lower_10000=e["mc_10000"]["lower"]["value_range"]),
                    definition=(f"few-cluster intervals of {P}.mean with states as clusters, counties weighted equally: wild cluster bootstrap (restricted, "
                                "CR1 t, test inversion at 5%) with Rademacher weights over all 2^G sign vectors and with Webb six-point weights "
                                f"({GF.WEBB_N} draws, generator seeded {WEBB_RNG}), each with its p-value at zero, and the delete-one-state jackknife "
                                "interval (t on G - 1 degrees of freedom); Kish effective states by county count; the state-bootstrap interval again at 10,000 "
                                "draws (seed 20261116, first 2,000 the published draws) and the two-Monte-Carlo-SE range of its lower bound (order "
                                "statistics of ranks Bp +/- 2 sqrt(Bp(1 - p))) at 2,000 and 10,000 draws"),
                    n=e["n_counties"], source=src, line=ln)
    return k

if __name__ == "__main__":
    s = sys.argv[1]
    if s == "selftest":
        sys.exit(0 if selftest()["pass_"] else 1)
    elif s == "run":
        run()
    elif s == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            print("appended", publish_values.append(k), PUBLISHED)
    else:
        print("unknown stage", s); sys.exit(1)
