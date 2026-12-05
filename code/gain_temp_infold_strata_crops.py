"""The in-fold temperature-residualized calibrated six-month gain by aridity stratum for corn, soybean, cotton and sorghum, with
few-cluster intervals.

The per-county gains are those of gain_temp_infold.py (imported, unchanged): its job is rerun for each
crop and window (t2m6, t2m3; 3 worker processes) and its 'infold' arm is the published t2m{w}_resid_infold row. The strata and the
floor are those of gain_strata.py (strata, resolved: at least 30 counties in at least 5 states, else the mean and interval are
null and resolved is false), on the counties of the in-fold row. Means carry the 95% joint state-bootstrap interval of the same
2,000 draws (gain_covariates.setup, seed 20261116). Few-cluster intervals (gain_few_clusters.py methods, imported) for the humid
stratum of every crop and every resolved arid and semi-arid stratum, both windows: wild cluster bootstrap (restricted, CR1 t,
test inversion at 5%) with Rademacher weights over all 2^G sign vectors when G <= 16 and with Webb weights (9,999 draws), the
generator seeded [20261204, crop index in further_analyses.CROPS, 50 + stratum index in gain_strata.strata] as
gain_few_clusters.analyse seeds its strata, and the delete-one-state jackknife with t on G - 1.
Selftest (stage selftest computes and writes nothing; stage run applies it before writing): the national in-fold mean and
interval of every crop and window reproduce the published values within 1e-12; a 1e-9 shift of every county is refused in each;
the corn humid 6-month row centred on its mean gives p = 1 under both weight sets.
Usage: gain_temp_infold_strata_crops.py selftest | run | numbers [--publish]
Writes results/statistics/gain_temp_infold_strata_crops.json.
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
from gain_s1b_rows import B as FA

TI.WORKERS = 3
CROPS = ("corn", "soybean", "cotton", "sorghum")
WINDOWS = (6, 3)
CLS = ("aridity.arid_semiarid", "aridity.dry_subhumid", "aridity.humid")
FN = "gain_temp_infold_strata_crops.json"
TOL = 1e-12

def compute():
    panel, arrays, U, cnt = G.setup()
    jobs = {(c, w): TI.inputs(c, w, panel, arrays) for c in CROPS for w in WINDOWS}
    D = {key: v["infold"] for key, v in TI.run_pool(jobs)}
    return D, arrays, U, cnt

def gates(D, arrays, U, cnt):
    pub = published_values(); g = {}
    for (c, w), d in D.items():
        M = TI.B.mult(U, cnt, arrays[c][1]); P = f"accum.{c}.l0_7.gain_m6_vs_benchmark.t2m{w}_resid_infold"
        ref = [pub[P + ".mean"]["value"]] + pub[P + ".ci"]["value"]

        def dev(x):
            s_ = G.summ(x, M); return float(np.max(np.abs(np.subtract([s_["mean"]] + s_["ci"], ref))))
        g[f"{c}.t2m{w}"] = dict(max_abs_dev=dev(d), n=int(np.isfinite(d).sum()), published_n=pub[P + ".mean"]["n"], plant_1e9_refused=bool(dev(d + 1e-9) > TOL))
    fips, st, _ = arrays["corn"]; dm = np.where(GS.strata("corn", fips)["aridity.humid"], D[("corn", 6)], np.nan)
    nul = GF.few(dm - np.nanmean(dm), np.ones_like(dm), st, np.random.default_rng(1))
    g["null_p_zero"] = dict(webb=nul["wild_webb"]["p_zero"], rademacher=nul["wild_rademacher"]["p_zero"])
    g["pass_"] = bool(all(v["max_abs_dev"] <= TOL and v["n"] == v["published_n"] and v["plant_1e9_refused"] for k, v in g.items() if ".t2m" in k)
                      and nul["wild_webb"]["p_zero"] == 1.0 and nul["wild_rademacher"]["p_zero"] == 1.0)
    print(json.dumps(g)); return g

def selftest():
    return gates(*compute())

def run():
    t0 = time.time(); D, arrays, U, cnt = compute()
    g = gates(D, arrays, U, cnt); assert g["pass_"], g
    out = {}
    for c in CROPS:
        fips, st, _ = arrays[c]; M = TI.B.mult(U, cnt, st); S = GS.strata(c, fips); out[c] = {}
        for w in WINDOWS:
            out[c][f"t2m{w}"] = {}
            for nm in CLS:
                dm = np.where(S[nm], D[(c, w)], np.nan); f = np.isfinite(dm); gs, Wg, _ = GF.clusters(dm, np.ones_like(dm), st)
                e = dict(n_counties=int(f.sum()), n_states=int(len(gs)), kish_states=GF.kish(Wg) if len(gs) else None,
                         resolved=GS.resolved(int(f.sum()), int(len(gs))))
                if e["resolved"]:
                    s = G.summ(dm, M); e.update(mean=s["mean"], ci=s["ci"], reading_state_bootstrap=GF.reading(s["ci"]))
                    if nm in ("aridity.humid", "aridity.arid_semiarid"):
                        seed = [GF.WEBB_SEED, FA.CROPS.index(c), 50 + list(S).index(nm)]
                        e.update(GF.few(dm, np.ones_like(dm), st, np.random.default_rng(seed)), webb_seed=seed)
                        e["reading_few_cluster"] = {k: GF.reading(e[k]["ci"]) for k in ("wild_webb", "wild_rademacher", "jackknife_t")}
                out[c][f"t2m{w}"][nm] = e
                TI.B.log(f"{c} t2m{w} {nm}: " + json.dumps(TI.F.jsonable(e)))
    res = dict(selftest=g, crops=out, draws=dict(state_bootstrap=2000, seed=20261116), permutations=200,
               floor=dict(min_counties=GS.MIN_N, min_states=GS.MIN_STATES), seconds=time.time() - t0)
    json.dump(TI.F.jsonable(res), open(os.path.join(TI.OUT, FN), "w"), indent=1)

def keys():
    d = json.load(open(os.path.join(TI.OUT, FN))); assert d["selftest"]["pass_"]
    src, ln = f"results/statistics/{FN}", "gain_temp_infold_strata_crops.py:run"
    lab = dict(arid_semiarid="arid and semi-arid counties (aridity index below 0.5)", dry_subhumid="dry sub-humid counties (aridity index 0.5 to 0.65)",
               humid="humid counties (aridity index 0.65 or above)")
    k = {}
    for c, wins in d["crops"].items():
        cc = c.replace("_", " ")
        for wk, rows in wins.items():
            w = wk[3:]
            for nm, e in rows.items():
                s = nm.split(".")[1]; P = f"accum.{c}.l0_7.gain_m6_vs_benchmark.t2m{w}_resid_infold.{nm}"
                df = (f"{cc}: the calibrated six-month gain of accum.{c}.l0_7.gain_m6_vs_benchmark.t2m{w}_resid_infold (yield residualized on the "
                      f"{w}-month mean 2 m air temperature with the slope fitted inside each training fold; 200 paired permutations), cross-county mean "
                      f"over the {lab[s]} of gain_strata.py among the counties of that row; null below the floor of gain_strata.py "
                      f"(at least {GS.MIN_N} counties in at least {GS.MIN_STATES} states)")
                k[P + ".mean"] = dict(value=e.get("mean"), definition=df, n=e["n_counties"], source=src, line=ln, unit="R2")
                k[P + ".ci"] = dict(value=e.get("ci"), definition=f"95% joint state-bootstrap interval of {P}.mean (2,000 draws, seed 20261116, the draws of the reference test); null below the floor",
                                    n=e["n_counties"], source=src, line=ln, unit="R2")
                k[P + ".n_counties"] = dict(value=e["n_counties"], definition=f"counties behind {P}.mean", n=e["n_counties"], source=src, line=ln, unit="counties")
                k[P + ".n_states"] = dict(value=e["n_states"], definition=f"states holding the counties behind {P}.mean", n=e["n_counties"], source=src, line=ln, unit="states")
                k[P + ".resolved"] = dict(value=e["resolved"], definition=f"whether {P} is read: at least {GS.MIN_N} counties in at least {GS.MIN_STATES} states; when false its mean and interval are null",
                                          n=e["n_counties"], source=src, line=ln)
                if "wild_webb" in e:
                    k[f"fewcl.{c}.t2m{w}_resid_infold.{nm}.few_cluster"] = dict(
                        value=dict(n_counties=e["n_counties"], n_states=e["n_states"], kish_states=e["kish_states"], mean=e["mean"], ci_state_bootstrap=e["ci"],
                                   wild_rademacher=e["wild_rademacher"], wild_webb=e["wild_webb"], jackknife_t=e["jackknife_t"]["ci"],
                                   reading_few_cluster=e["reading_few_cluster"]),
                        definition=(f"few-cluster intervals of {P}.mean with states as clusters, counties weighted equally: wild cluster bootstrap "
                                    "(restricted, CR1 t, test inversion at 5%) with Rademacher weights over all 2^G sign vectors when G <= 16 (else "
                                    f"{GF.WEBB_N} random draws) and with Webb six-point weights ({GF.WEBB_N} draws, generator seeded {e['webb_seed']}), each "
                                    "with its p-value at zero, and the delete-one-state jackknife interval (t on G - 1 degrees of freedom); Kish effective "
                                    "states by county count"),
                        n=e["n_counties"], source=src, line=ln)
    return k

if __name__ == "__main__":
    s = sys.argv[1]
    if s == "selftest":
        sys.exit(0 if selftest()["pass_"] else 1)
    elif s == "run":
        run()
    elif s == "numbers":
        k = keys(); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            print("appended", publish_values.append(k), PUBLISHED)
    else:
        print("unknown stage", s); sys.exit(1)
