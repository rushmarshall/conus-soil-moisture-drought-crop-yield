
"""Planted build-up signals for the duration test (Table S1 part (c)): synthetic yields on the corn counties, built on the real 0-7 cm index with 5% of their variance placed on the even mean of 2, 3, 4 or 5 months ending at the evaluation month (or one or two months before it), or on one month, under the estimator and permutation calibration of duration_robustness.py, at the 6-month and the 3-month test. Each arm also gets a selection-free gain (the averaged index against one lag held fixed) and the bias left after calibration. The noise, single-month and even arms of skill_benchmark.py are rebuilt from the same random states and must be reproduced before any new arm is read. Writes results/duration_robustness/duration_buildup.json.
With --share S (S other than 0.05) every arm carrying a signal places the share S of the variance on it, the noise arm
is unchanged and must equal that of the 0.05 run, and the result goes to duration_buildup_s<S>.json.
Usage: duration_buildup.py DATA_DIR [--share S]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import duration_robustness as H
import duration_robustness_extra as E
from duration_robustness import B, Y, np, mp

SHARE = float(sys.argv[sys.argv.index("--share") + 1]) if "--share" in sys.argv else E.BENCH_SHARE
TAG = "" if SHARE == E.BENCH_SHARE else "_s" + f"{SHARE:.2f}".replace(".", "p")

ARMS = {
    ("6", "noise"): (6, None, "noise"), ("6", "spring"): (6, (4,), "spring"), ("6", "even"): (6, tuple(range(6)), "even"),
    ("6", "single_lag0"): (6, (0,), "spring"),
    ("6", "build2_lag0"): (6, (0, 1), "even"), ("6", "build3_lag0"): (6, (0, 1, 2), "even"),
    ("6", "build4_lag0"): (6, (0, 1, 2, 3), "even"), ("6", "build5_lag0"): (6, (0, 1, 2, 3, 4), "even"),
    ("6", "build2_lag1"): (6, (1, 2), "even"), ("6", "build3_lag1"): (6, (1, 2, 3), "even"),
    ("3", "build2_lag0"): (3, (0, 1), "even"), ("3", "build2_lag1"): (3, (1, 2), "even"),
}

TOL = 1e-9

OUT = os.path.join(RESULTS, "duration_robustness")
PLANTS = {}

def side(ci):
    return "gain" if ci[0] > 0 else ("loss" if ci[1] < 0 else "spans")

def bias_side(ci):
    return "toward a gain" if ci[0] > 0 else ("toward a loss" if ci[1] < 0 else "not significant")

def fixed_lag_r2(Yld, X, Lg):
    one = np.ones((1, Y.NB)); r6, rj = None, []
    for j in range(len(Lg)):
        order = [j] + [k for k in range(len(Lg)) if k != j]
        B.LAGS = 1
        q = Y.comparator_blocks(Yld, X, Lg[order])
        r6 = Y.r2_of(*q["m6"], one)[0]
        rj.append(Y.r2_of(*q["comp"], one)[0])
    return r6, np.stack(rj)

def plant_job(key):
    t0 = time.time()
    Ys, X, Lg, ss = PLANTS[key]
    ss = np.random.SeedSequence(ss.entropy, spawn_key=ss.spawn_key)

    o = H.calibrated(Ys, H.DATA["corn"]["A"]["yield_trend"], X, Lg, ss)
    r6, rj = fixed_lag_r2(Ys, X, Lg)
    return key, dict(d=o["d"], raw_gain_mean=o["raw_gain_mean"], perm_gain_mean=o["perm_gain_mean"], r6=r6, rj=rj,
                     seconds=time.time() - t0)

def main():
    import pandas as pd
    B.SCR = sys.argv[1]; t_start = time.time()
    sha = B.check_inputs(("county_panel_r2.parquet", "county_index_monthly_r2.parquet"))
    cs = B.county_set(); cm = pd.read_csv(f"{B.R2}/panel/crop_month_by_county.csv")
    H.load(cs, cm)
    p6 = json.load(open(os.path.join(B.R2, "statistics", "bench_plants.json")))["permutation"]
    A = H.DATA["corn"]["A"]
    X6, L6, _ = H.inputs("corn", "record"); X3, L3, _ = H.inputs("corn", "m3_best3")

    rng = np.random.default_rng(E.BENCH_SEED)
    sig6 = dict(noise=(None, 0.0), spring=(L6[E.SPRING6], SHARE), even=(np.mean(L6, 0), SHARE))
    pseed = dict(zip(E.ARMS6, np.random.SeedSequence(E.BENCH_SEED).spawn(3)))
    st = {}
    for a in E.ARMS6:
        st[a] = rng.bit_generator.state
        E.synth(A["Yield"], A["yield_trend"], A["yield_anomaly"], sig6[a][0], sig6[a][1], rng)

    def ys(state, signal, share):
        r = np.random.default_rng(); r.bit_generator.state = state
        return E.synth(A["Yield"], A["yield_trend"], A["yield_anomaly"], signal, share, r)[0]
    for (test, name), (nl, lags, stream) in ARMS.items():
        X, L = (X6, L6) if nl == 6 else (X3, L3)
        signal = None if lags is None else np.mean(L[list(lags)], 0)
        PLANTS[(test, name)] = (ys(st[stream], signal, 0.0 if lags is None else SHARE), X, L, pseed[stream])

    t1 = time.time()
    with mp.get_context("fork").Pool(min(H.FULL_CORES, len(PLANTS))) as pool:
        P = dict(pool.imap_unordered(plant_job, list(PLANTS)))
    for k, o in P.items():
        B.log(f"plant {k}: {o['seconds']:.0f}s")
    t_jobs = time.time() - t1

    D = H.DATA["corn"]; U, cnt = B.draws(set(D["fips"] // 1000)); Mc = B.mult(U, cnt, D["fips"] // 1000)
    plants, gate = {"6": {}, "3": {}}, {}
    for (test, name), o in P.items():
        d = o["d"]; f = np.isfinite(d)
        jbest = int(np.nanargmax(np.nanmean(o["rj"], 1)))
        sf = o["r6"] - o["rj"][jbest]
        bias = d - sf
        fb = np.isfinite(bias)
        plants[test][name] = dict(
            signal_lags=None if ARMS[(test, name)][1] is None else list(ARMS[(test, name)][1]),
            mean=float(np.mean(d[f])), ci=B.ci95(B.bmean(d, Mc)), n=int(f.sum()), side=side(B.ci95(B.bmean(d, Mc))),
            raw_gain_mean=o["raw_gain_mean"], perm_gain_mean=o["perm_gain_mean"],
            fixed_lag=jbest, fixed_lag_r2_means=[float(np.nanmean(x)) for x in o["rj"]], r2_avg_mean=float(np.nanmean(o["r6"])),
            selection_free_mean=float(np.nanmean(sf)), selection_free_ci=B.ci95(B.bmean(sf, Mc)),
            bias_mean=float(np.mean(bias[fb])), bias_ci=B.ci95(B.bmean(bias, Mc)), n_bias=int(fb.sum()))
        plants[test][name]["bias_side"] = bias_side(plants[test][name]["bias_ci"])
    if not TAG:
        for a in E.ARMS6:
            s, r = plants["6"][a], p6[a]
            gate[f"plant6_{a}"] = B.close([s["mean"]] + s["ci"] + [s["raw_gain_mean"], s["perm_gain_mean"], s["n"]],
                                          [r["mean"]] + r["ci"] + [r["raw_gain_mean"], r["perm_gain_mean"], r["n"]], TOL)
    else:
        ref = json.load(open(os.path.join(OUT, "duration_buildup.json")))
        gate["ref_plant6_reproduced"] = (bool(ref["plant6_reproduced"]), None)
        for t in ("6",):
            s, r = plants[t]["noise"], ref["plants"][t]["noise"]
            gate[f"noise{t}_equals_s0p05"] = B.close([s["mean"]] + s["ci"] + [s["bias_mean"]], [r["mean"]] + r["ci"] + [r["bias_mean"]], TOL)
    reproduced = all(gate[k][0] for k in gate)
    limit = next((k for k in (2, 3, 4, 5) if plants["6"][f"build{k}_lag0"]["side"] != "loss"), "above 5")
    out = dict(item="round 3: build-up plants and the bias left after calibration", share=SHARE, inputs_sha256=sha,
               gates={k: dict(pass_=bool(v[0]), max_abs_diff=v[1]) for k, v in gate.items()}, plant6_reproduced=reproduced,
               resolution_limit_months=limit if reproduced else None, plants=plants,
               seconds=dict(jobs=t_jobs, total=time.time() - t_start, cores=H.FULL_CORES))
    with open(os.path.join(OUT, f"duration_buildup{TAG}.json"), "w") as fh:
        json.dump(B.jsonable(out), fh, indent=1)
    B.log(json.dumps(dict(reproduced=reproduced, limit=limit,
                          arms={f"{t}/{n}": (round(p["mean"], 4), p["side"], round(p["bias_mean"], 4), p["bias_side"])
                                for t in plants for n, p in plants[t].items()})))

if __name__ == "__main__":
    main()
