"""Selection-free gain of 6-month integration on the real yields of the five crops, beside the calibrated gain.

The selection-free gain is the one duration_buildup.py computes for the planted arms
(fixed_lag_r2, imported, not edited): per county, the blocked cross-validated R2 of the 6-month ESMI 0-7 cm at the
evaluation month minus that of ONE 1-month value of the same six months held fixed, on the same rows and five-year folds,
with no permutation. The fixed lag is chosen three ways: national (the lag of highest cross-county mean cvR2, chosen once
over all the crop's counties, as for the plants); state (the lag of highest mean cvR2 over the state's counties, a
selection at state level that is not removed); state without the county (the state's lag chosen on its other counties,
so that no county's own cvR2 chooses its lag). The calibrated gain per county (duration_robustness.calibrated, the
seed stream of further_analyses further1_perm, 200 permutations) is recomputed in the same run, and calibrated minus
selection-free is read in the same draws: the 2,000 joint state draws of duration_robustness.py (further_analyses.draws,
seed 20261116, union of the states of the county set).
Gates before any real-crop value is read: (1) the planted build-up arm build3_lag0 (share 0.05) of duration_buildup.py is
rebuilt from its random state and its selection-free mean and interval reproduce results/duration_robustness/
duration_buildup.json within 1e-9; a fixed lag other than the chosen one must be refused by that gate; (2) after
fixed_lag_r2 (which sets further_analyses.LAGS = 1) LAGS is restored and the calibrated record gain of every crop reproduces
the published accum.<crop>.l0_7.gain_m6_vs_benchmark mean and interval and fig5 raw and permuted gains within 1e-12.
Usage: selection_free_gain.py selftest | run | numbers [--publish]      (CH1_WORK must point at the work folder)
Writes results/duration_robustness/selection_free_real.json.
"""
import os as _os, sys as _sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import PUBLISHED, published_values
import json, os, sys, time
import duration_robustness as H
import duration_robustness_extra as E
import duration_buildup as DB
from duration_robustness import B, Y, np, mp

WORKERS = 3
TOL_PLANT, TOL = 1e-9, 1e-12
FN = "selection_free_real.json"
OUT = os.path.join(B.R2, "duration_robustness")

def load():
    import pandas as pd
    cs = B.county_set(); cm = pd.read_csv(f"{B.R2}/panel/crop_month_by_county.csv")
    H.load(cs, cm)
    return cs

def _calib(c):
    X, Lg, _ = H.inputs(c, "record")
    ss = np.random.SeedSequence(H.PERM_SS).spawn(len(B.CROPS))[B.CROPS.index(c)]
    A = H.DATA[c]["A"]
    return c, H.calibrated(A["Yield"], A["yield_trend"], X, Lg, ss)

def plant_gate():
    A = H.DATA["corn"]["A"]
    X6, L6, _ = H.inputs("corn", "record")
    rng = np.random.default_rng(E.BENCH_SEED)
    sig6 = dict(noise=(None, 0.0), spring=(L6[E.SPRING6], E.BENCH_SHARE), even=(np.mean(L6, 0), E.BENCH_SHARE))
    st = {}
    for a in E.ARMS6:
        st[a] = rng.bit_generator.state
        E.synth(A["Yield"], A["yield_trend"], A["yield_anomaly"], sig6[a][0], sig6[a][1], rng)
    r = np.random.default_rng(); r.bit_generator.state = st["even"]
    Ys = E.synth(A["Yield"], A["yield_trend"], A["yield_anomaly"], np.mean(L6[[0, 1, 2]], 0), E.BENCH_SHARE, r)[0]
    r6, rj = DB.fixed_lag_r2(Ys, X6, L6); B.LAGS = 6
    D = H.DATA["corn"]; U, cnt = B.draws(set(D["fips"] // 1000)); Mc = B.mult(U, cnt, D["fips"] // 1000)
    ref = json.load(open(os.path.join(OUT, "duration_buildup.json")))["plants"]["6"]["build3_lag0"]
    jbest = int(np.nanargmax(np.nanmean(rj, 1)))
    def check(j):
        sf = r6 - rj[j]
        return B.close([float(np.nanmean(sf))] + B.ci95(B.bmean(sf, Mc)), [ref["selection_free_mean"]] + ref["selection_free_ci"], TOL_PLANT)
    ok, dev = check(jbest)
    wrong = (jbest + 1) % 6
    return dict(fixed_lag=jbest, published_fixed_lag=ref["fixed_lag"], max_abs_dev=dev, pass_=bool(ok and jbest == ref["fixed_lag"]),
                wrong_lag=wrong, wrong_lag_refused=not check(wrong)[0])

def selection_free(cs, Cal):
    Uall = sorted(set(cs.FIPS // 1000)); U, cnt = B.draws(set(Uall))
    pub = published_values(); res, gate = {}, {}
    for c in B.CROPS:
        D = H.DATA[c]; fips = D["fips"]; st = fips // 1000; Mw = B.mult(U, cnt, st)
        X, Lg, _ = H.inputs(c, "record")
        r6, rj = DB.fixed_lag_r2(D["A"]["Yield"], X, Lg); B.LAGS = 6
        cal = Cal[c]; d = cal["d"]
        k = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
        s0 = dict(mean=float(np.nanmean(d)), ci=B.ci95(B.bmean(d, Mw)))
        gate[c] = B.close([s0["mean"]] + s0["ci"] + [cal["raw_gain_mean"], cal["perm_gain_mean"]],
                          [pub[k + ".mean"]["value"]] + pub[k + ".ci"]["value"] + [pub[f"fig5.accum.{c}.raw_gain_mean"]["value"], pub[f"fig5.accum.{c}.perm_gain_mean"]["value"]], TOL)
        means = np.nanmean(rj, 1); jn = int(np.nanargmax(means))
        sts = np.unique(st); js, jl = {}, np.full(len(fips), -1)
        for s in sts:
            m = st == s
            js[int(s)] = int(np.nanargmax(np.nanmean(rj[:, m], 1)))
            S = np.nansum(rj[:, m], 1); N = np.isfinite(rj[:, m]).sum(1)
            for i in np.flatnonzero(m):
                own = np.where(np.isfinite(rj[:, i]), rj[:, i], 0.0); n1 = N - np.isfinite(rj[:, i])
                with np.errstate(invalid="ignore", divide="ignore"):
                    mm = np.where(n1 > 0, (S - own) / n1, -np.inf)
                jl[i] = int(np.argmax(mm)) if np.isfinite(mm).any() else jn
        idx = np.arange(len(fips))
        arms = dict(national=r6 - rj[jn], state=r6 - rj[np.array([js[int(s)] for s in st]), idx], state_without_county=r6 - rj[jl, idx])
        out = dict(n_states=int(len(sts)), r6_mean=float(np.nanmean(r6)), fixed_lag_r2_means=means.tolist(), national_lag=jn,
                   state_lags=js, state_lag_counts={int(j): int(sum(v == j for v in js.values())) for j in range(6)},
                   calibrated=dict(s0, n=int(np.isfinite(d).sum())), raw_gain_mean=cal["raw_gain_mean"], perm_gain_mean=cal["perm_gain_mean"])
        for nm, sf in arms.items():
            f = np.isfinite(sf); bias = d - sf
            out[nm] = dict(mean=float(np.mean(sf[f])), ci=B.ci95(B.bmean(sf, Mw)), n=int(f.sum()),
                           calibrated_minus=dict(mean=float(np.nanmean(bias)), ci=B.ci95(B.bmean(bias, Mw)), n=int(np.isfinite(bias).sum())))
        res[c] = out
        B.log(f"{c}: calibrated {s0['mean']:.4f} {s0['ci']}; national lag {jn} {out['national']['mean']:.4f} {out['national']['ci']}; "
              f"state {out['state']['mean']:.4f} {out['state']['ci']}; state w/o county {out['state_without_county']['mean']:.4f}")
    return res, {c: dict(pass_=bool(v[0]), max_abs_diff=v[1]) for c, v in gate.items()}

def main(write):
    t0 = time.time(); cs = load()
    pg = plant_gate(); B.log(json.dumps(pg)); assert pg["pass_"] and pg["wrong_lag_refused"], pg
    with mp.get_context("fork").Pool(WORKERS) as pool:
        Cal = dict(pool.imap_unordered(_calib, list(B.CROPS)))
    res, gate = selection_free(cs, Cal)
    ok = pg["pass_"] and pg["wrong_lag_refused"] and all(g["pass_"] for g in gate.values())
    out = dict(selftest=dict(plant_gate=pg, record_gate=gate, pass_=ok), draws=dict(n=B.N_BOOT, seed=B.SEED, kind="joint state bootstrap, states of the county set"),
               permutations=dict(n=H.N_PERM, seed=H.PERM_SS), crops=res, seconds=time.time() - t0)
    print(json.dumps(out["selftest"]))
    assert ok, out["selftest"]
    if write:
        with open(os.path.join(OUT, FN), "w") as f:
            json.dump(B.jsonable(out), f, indent=1)
    return out

def keys():
    d = json.load(open(os.path.join(OUT, FN))); assert d["selftest"]["pass_"]
    src, ln = f"results/duration_robustness/{FN}", "selection_free_gain.py:selection_free"
    ci_def = f"95% joint state-bootstrap interval (2,000 draws, seed {B.SEED}, the draws of the reference test)"
    base = ("blocked cross-validated R2 (five-year folds) of the 6-month ESMI 0-7 cm at the evaluation month minus that of one 1-month value of "
            "the same six months held fixed, per county on the same rows, no permutation (selection-free gain, fixed_lag_r2 of duration_buildup.py), cross-county mean; ")
    lagdef = dict(national="the fixed lag is the one of highest cross-county mean cvR2 over all the crop's counties (one choice per crop)",
                  state="the fixed lag is the one of highest mean cvR2 over the counties of the county's state (a state-level selection, not removed)",
                  state_without_county="the fixed lag is the one of highest mean cvR2 over the other counties of the county's state (the county's own cvR2 does not choose it)")
    k = {}
    for c, v in d["crops"].items():
        cc = c.replace("_", " ")
        P = f"accum.{c}.l0_7.gain_m6_vs_fixed_lag"
        for nm in ("national", "state", "state_without_county"):
            a = v[nm]; K = f"{P}.{nm}"
            k[K + ".mean"] = dict(value=a["mean"], definition=f"{cc}: {base}{lagdef[nm]}", n=a["n"], source=src, line=ln, unit="R2")
            k[K + ".ci"] = dict(value=a["ci"], definition=ci_def + " of that mean", n=a["n"], source=src, line=ln, unit="R2")
            k[K + ".calibrated_minus"] = dict(value=dict(mean=a["calibrated_minus"]["mean"], ci=a["calibrated_minus"]["ci"]),
                                              definition=f"{cc}: permutation-calibrated gain (accum.{c}.l0_7.gain_m6_vs_benchmark, recomputed in the same run) minus that selection-free gain, per county, cross-county mean with its {ci_def}",
                                              n=a["calibrated_minus"]["n"], source=src, line=ln, unit="R2")
        k[f"{P}.national.lag"] = dict(value=v["national_lag"], definition=f"{cc}: the national fixed lag (months before the evaluation month, 0 to 5); cross-county mean cvR2 of the six lags in the source file", n=None, source=src, line=ln, unit="months")
        k[f"{P}.state.lag_counts"] = dict(value=v["state_lag_counts"], definition=f"{cc}: number of states whose fixed lag is 0, 1, ... 5 months", n=v["n_states"], source=src, line=ln, unit="states")
    return k

if __name__ == "__main__":
    s = sys.argv[1]
    if s == "selftest":
        main(False)
    elif s == "run":
        main(True)
    elif s == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()})); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            print("appended", publish_values.append(k), PUBLISHED)
    if s not in ('selftest', 'run', 'numbers'):
        print("unknown stage", s); sys.exit(1)
