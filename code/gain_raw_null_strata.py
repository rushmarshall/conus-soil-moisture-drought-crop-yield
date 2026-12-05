"""Raw gain and null selection cost beside the calibrated gain, by aridity stratum, for the reference test and for the
in-fold temperature residualization.

Per county the calibrated six-month gain is d = g - c, with g the raw (uncalibrated) gain in blocked
cross-validated R2 of the 6-month ESMI 0-7 cm over the best single 1-month value chosen in fold, and c the null selection cost,
the mean of that gain over the 200 within-county permutations.
  reference  duration_calibration_margin.job (imported, unchanged; the permutation streams of the reference test), run for all
             five crops through duration_buildup_lag.pool_cached
  infold     gain_temp_infold.py's in-fold arm (gain_fast with the slope fitted inside each training fold; yield anomaly and
             temperature permuted together, the gain_covariates.SEEDS streams), g and c kept apart, windows t2m6 and t2m3
Strata and floor of gain_strata.py (strata, resolved: at least 30 counties in at least 5 states, else mean and interval null).
Cross-county means with the 95% joint state-bootstrap interval of the same 2,000 draws (seed 20261116).
Selftest (stage selftest computes and writes nothing; run applies it before writing):
  per stratum and nationally, calibrated = raw - null (per county and in the mean) within 1e-12;
  reference: the national raw and null means reproduce fig5.accum.<crop>.raw_gain_mean and .perm_gain_mean, the calibrated mean
  and interval accum.<crop>.l0_7.gain_m6_vs_benchmark.mean/.ci, the raw and null intervals dur.<crop>.raw_gain.ci and
  .null_cost.ci where published (corn, soybean), and the stratum calibrated means and intervals those of gain_strata.py;
  infold: the national calibrated mean and interval reproduce accum.<crop>.l0_7.gain_m6_vs_benchmark.t2m{w}_resid_infold;
  plant: a 1e-9 shift of every county's raw gain is refused by the fig5 gate of every crop.
Usage: gain_raw_null_strata.py selftest | run | numbers [--publish]   (CH1_WORK set; data directory: $CH1_WORK/scratch/inputs)
Writes results/statistics/gain_raw_null_strata.json.
"""
import os as _os, sys as _sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)
from paths import PUBLISHED, WORK, published_values
import json, os, sys, time
import multiprocessing as mp
import numpy as np
import duration_calibration_margin as CM
import gain_temp_infold as TI
import gain_covariates as G
import gain_strata as GS

A, B = CM.A, CM.B
CROPS = ("corn", "soybean", "winter_wheat", "sorghum", "cotton")
WINDOWS = (6, 3)
CLS = ("aridity.arid_semiarid", "aridity.dry_subhumid", "aridity.humid")
FN = "gain_raw_null_strata.json"
TOL = 1e-12

def _infold(key):
    c, w = key
    Y_, trend, z, X6, L = TI._J[key]
    S = G.SEEDS[c]; ss = np.random.SeedSequence(S.entropy, spawn_key=S.spawn_key)
    g = TI.gain_fast(Y_, X6, L, z); Gp = []
    for s in ss.spawn(TI.R.BENCH_N_PERM):
        Yp, zp = TI.permute_pairs(Y_, trend, z, np.random.default_rng(s)); Gp.append(TI.gain_fast(Yp, X6, L, zp))
    with np.errstate(invalid="ignore"):
        return key, dict(g=g, c=np.nanmean(np.stack(Gp), 0))

def compute():
    S = A.setup(os.path.join(WORK, "scratch", "inputs"))
    U, cnt = B.draws(set(sorted(set(S["cs"].FIPS // 1000))))
    R = A.pool_cached(CM.job, [(c, c) for c in CROPS], "calib_margin", extra=(os.path.abspath(CM.__file__),))
    ref = {c: dict(fips=CM.H.DATA[c]["fips"], g=R[(c, c)]["g"], c=R[(c, c)]["c"], d=R[(c, c)]["d"]) for c in CROPS}
    panel, arrays, U2, cnt2 = G.setup()
    assert np.array_equal(U, U2) and np.array_equal(cnt, cnt2), "the two setups do not give the same state draws"
    TI._J.clear(); TI._J.update({(c, w): TI.inputs(c, w, panel, arrays) for c in CROPS for w in WINDOWS})
    inf = {}
    with mp.get_context("fork").Pool(3) as pool:
        for key, o in pool.imap_unordered(_infold, list(TI._J)):
            o.update(fips=arrays[key[0]][0], d=o["g"] - o["c"]); inf[key] = o; B.log(f"infold {key} done")
    return ref, inf, U, cnt

def summ(x, M):
    f = np.isfinite(x)
    return dict(mean=float(np.mean(x[f])), ci=B.ci95(B.bmean(x, M)), n=int(f.sum()))

def gates(ref, inf, U, cnt):
    pub = published_values(); g = {}
    dev = lambda a, b: float(np.max(np.abs(np.subtract(a, b))))
    for c in CROPS:
        r = ref[c]; M = B.mult(U, cnt, r["fips"] // 1000); k = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
        sg, sc, sd = summ(r["g"], M), summ(r["c"], M), summ(r["d"], M)
        e = dict(identity=dev(np.nan_to_num(r["d"]), np.nan_to_num(r["g"] - r["c"])),
                 fig5=dev([sg["mean"], sc["mean"]], [pub[f"fig5.accum.{c}.raw_gain_mean"]["value"], pub[f"fig5.accum.{c}.perm_gain_mean"]["value"]]),
                 calibrated=dev([sd["mean"]] + sd["ci"], [pub[k + ".mean"]["value"]] + pub[k + ".ci"]["value"]),
                 plant_1e9_refused=dev([summ(r["g"] + 1e-9, M)["mean"]], [pub[f"fig5.accum.{c}.raw_gain_mean"]["value"]]) > TOL)
        if f"dur.{c}.raw_gain.ci" in pub:
            e["raw_null_ci"] = dev(sg["ci"] + sc["ci"], pub[f"dur.{c}.raw_gain.ci"]["value"] + pub[f"dur.{c}.null_cost.ci"]["value"])
        S = GS.strata(c, r["fips"]); sdev = 0.0
        for nm in CLS:
            dm = np.where(S[nm], r["d"], np.nan); f = np.isfinite(dm)
            if GS.resolved(int(f.sum()), len(set((r["fips"][f] // 1000).tolist()))):
                s_ = summ(dm, M); P = f"{k}.{nm}"
                sdev = max(sdev, dev([s_["mean"]] + s_["ci"], [pub[P + ".mean"]["value"]] + pub[P + ".ci"]["value"]))
        e["strata_calibrated"] = sdev
        g[f"reference.{c}"] = e
        for w in WINDOWS:
            o = inf[(c, w)]; Mi = B.mult(U, cnt, o["fips"] // 1000); s_ = summ(o["d"], Mi); P = f"{k}.t2m{w}_resid_infold"
            g[f"infold.{c}.t2m{w}"] = dict(calibrated=dev([s_["mean"]] + s_["ci"], [pub[P + ".mean"]["value"]] + pub[P + ".ci"]["value"]))
    num = [v for e in g.values() for kk, v in e.items() if kk != "plant_1e9_refused"]
    g["pass_"] = bool(all(v <= TOL for v in num) and all(e["plant_1e9_refused"] for kk, e in g.items() if kk.startswith("reference.")))
    print(json.dumps(g)); return g

def selftest():
    return gates(*compute())

def run():
    t0 = time.time(); ref, inf, U, cnt = compute()
    g = gates(ref, inf, U, cnt); assert g["pass_"], g
    out = {}
    cases = [(c, "reference", ref[c]) for c in CROPS] + [(c, f"t2m{w}_resid_infold", inf[(c, w)]) for c in CROPS for w in WINDOWS]
    for c, case, r in cases:
        st = r["fips"] // 1000; M = B.mult(U, cnt, st); S = GS.strata(c, r["fips"]); rows = {}
        for nm in ["all"] + list(CLS):
            m = np.ones(len(st), bool) if nm == "all" else S[nm]
            dg, dc, dd = (np.where(m, r[x], np.nan) for x in ("g", "c", "d")); f = np.isfinite(dd)
            e = dict(n_counties=int(f.sum()), n_states=len(set(st[f].tolist())))
            e["resolved"] = True if nm == "all" else GS.resolved(e["n_counties"], e["n_states"])
            if e["resolved"]:
                e.update(raw=summ(dg, M), null_cost=summ(dc, M), calibrated=summ(dd, M))
                e["identity_abs"] = abs(e["calibrated"]["mean"] - (e["raw"]["mean"] - e["null_cost"]["mean"]))
                assert e["identity_abs"] <= TOL, (c, case, nm, e["identity_abs"])
            rows[nm] = e
            if e["resolved"]:
                B.log(f"{c} {case} {nm}: n {e['n_counties']} G {e['n_states']} raw {e['raw']['mean']:.4f} {e['raw']['ci']} null "
                      f"{e['null_cost']['mean']:.4f} {e['null_cost']['ci']} cal {e['calibrated']['mean']:.4f} {e['calibrated']['ci']}")
        out.setdefault(c, {})[case] = rows
    json.dump(B.jsonable(dict(selftest=g, crops=out, draws=dict(state_bootstrap=2000, seed=20261116),
                              floor=dict(min_counties=GS.MIN_N, min_states=GS.MIN_STATES), seconds=time.time() - t0)),
              open(os.path.join(TI.OUT, FN), "w"), indent=1)

def keys():
    d = json.load(open(os.path.join(TI.OUT, FN))); assert d["selftest"]["pass_"]
    src, ln = f"results/statistics/{FN}", "gain_raw_null_strata.py:run"
    lab = dict(arid_semiarid="arid and semi-arid counties (aridity index below 0.5)", dry_subhumid="dry sub-humid counties (aridity index 0.5 to 0.65)",
               humid="humid counties (aridity index 0.65 or above)")
    what = dict(raw=("raw_gain_m6_vs_benchmark", "raw (uncalibrated) gain in blocked cross-validated R2 of the 6-month ESMI 0-7 cm over the best "
                     "single 1-month value of the same six months chosen inside each training fold"),
                null_cost=("null_cost_m6_vs_benchmark", "null selection cost: the mean of that gain over the 200 within-county permutations "
                           "(the calibrated gain is the raw gain minus it)"))
    k = {}
    for c, cases in d["crops"].items():
        for case, rows in cases.items():
            tail = "" if case == "reference" else f".{case}"
            cdesc = ("reference test, the permutation streams of the reference test (duration_calibration_margin.job)" if case == "reference" else
                     f"yield residualized on the {case[3]}-month mean 2 m air temperature with the slope fitted inside each training fold, yield "
                     "anomaly and temperature permuted together (gain_temp_infold.py)")
            for nm, e in rows.items():
                if nm == "all":
                    continue
                s = nm.split(".")[1]
                for q, (stem, desc) in what.items():
                    P = f"accum.{c}.l0_7.{stem}{tail}.{nm}"
                    df = (f"{c.replace('_', ' ')}: {desc}; {cdesc}; cross-county mean over the {lab[s]} of gain_strata.py "
                          f"({e['n_counties']} counties in {e['n_states']} states); null below the floor of gain_strata.py "
                          f"(at least {GS.MIN_N} counties in at least {GS.MIN_STATES} states)")
                    v = e.get(q)
                    k[P + ".mean"] = dict(value=v["mean"] if v else None, definition=df, n=e["n_counties"], source=src, line=ln, unit="R2")
                    k[P + ".ci"] = dict(value=v["ci"] if v else None, definition=f"95% joint state-bootstrap interval of {P}.mean (2,000 draws, seed 20261116); null below the floor",
                                        n=e["n_counties"], source=src, line=ln, unit="R2")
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
