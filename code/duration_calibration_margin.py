
"""The calibration margin of the corn and soybean losses.

Uses duration_robustness.py (load, inputs, its permutation streams) and duration_buildup_lag.py (setup, publish).
Per county, at the reference test (6-month ESMI 0-7 cm against the best of its six 1-month values chosen in fold): the raw
(uncalibrated) gain g, the null selection cost c (mean gain over the 200 within-county permutations of the yield anomaly,
the streams SeedSequence(20261179 + 1000), one child per crop) and the calibrated gain d = g - c. Cross-county means with
the joint state-bootstrap interval (2,000 draws, seed 20261116, the 40 states of the five crops) and the year-block interval
(15 five-year blocks, 2,000 draws, seed 20261116, fold models and permutations kept).
Gate: d's mean and both intervals and the means of g and c reproduce accum.<crop>.l0_7.gain_m6_vs_benchmark.mean/.ci,
dur.<crop>.yearblock.ci, fig5.accum.<crop>.raw_gain_mean and .perm_gain_mean within 1e-9; plant: corn calibrated on
soybean's permutation stream must be refused.
Bias sign: the bias left after calibration (calibrated minus selection-free gain) of every published 6-month planted arm at
shares 0.05, 0.10 and 0.20 (dur.m6plant[_s0p10|_s0p20].<arm>.bias.*), read by class: build-up (build*, even) against single
month (single_lag0, spring); any other arm under the prefix is listed as unclassified and left out.
Usage: duration_calibration_margin.py selftest|run DATA_DIR ; duration_calibration_margin.py keys [--publish]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import duration_buildup_lag as A
from duration_buildup_lag import H, HB, B, Y, np

CROPS = ("corn", "soybean")
PLANT = ("corn", "soybean")
TOL = 1e-9
SINGLE = ("single_lag0", "spring")
BUILDUP = r"build[2-5]_lag[0-2]|even"

OUT = A.OUT
DATA = {}

def job(arg):
    c, sc = arg; t0 = time.time()
    X, Lg, _ = H.inputs(c, "record"); A_ = H.DATA[c]["A"]
    ss = np.random.SeedSequence(H.PERM_SS).spawn(len(B.CROPS))[B.CROPS.index(sc)]
    B.LAGS = len(Lg)
    obs = Y.comparator_blocks(A_["Yield"], X, Lg)
    a = A_["Yield"] - A_["yield_trend"]; Q = [[], [], [], []]
    for s in ss.spawn(H.N_PERM):
        rng = np.random.default_rng(s); P = np.full_like(A_["Yield"], np.nan)
        for i in range(len(P)):
            f = np.nonzero(np.isfinite(A_["Yield"][i]))[0]
            P[i, f] = A_["yield_trend"][i, f] + a[i, f][rng.permutation(len(f))]
        q = Y.comparator_blocks(P, X, Lg)
        for j, v in enumerate((q["m6"][0], q["m6"][1], q["comp"][0], q["comp"][1])):
            Q[j].append(v)
    perm = tuple(np.stack(x) for x in Q)
    one = np.ones((1, Y.NB)); m = Y.block_draws()
    g = (Y.r2_of(*obs["m6"], one) - Y.r2_of(*obs["comp"], one))[0]
    d = Y.gain_rep(obs, perm, one)[0]
    G = (Y.r2_of(perm[0], perm[1], one) - Y.r2_of(perm[2], perm[3], one))[0]
    dgr = Y.gain_rep(obs, perm, m)
    grr = Y.r2_of(*obs["m6"], m) - Y.r2_of(*obs["comp"], m)
    return arg, dict(g=g, c=np.nanmean(G, 0), d=d, dgr=dgr, cgr=grr - dgr, grr=grr, seconds=time.time() - t0)

def run(data_dir, with_new):
    t0 = time.time(); S = A.setup(data_dir)
    cs = S["cs"]; U, cnt = B.draws(set(sorted(set(cs.FIPS // 1000))))
    jobs = [(c, c) for c in CROPS] + [PLANT]
    R = A.pool_cached(job, jobs, "calib_margin", extra=(os.path.abspath(__file__),))
    L = B.ledger(); g = {}; res = {}
    for (c, sc), o in R.items():
        st = H.DATA[c]["fips"] // 1000; Mw = B.mult(U, cnt, st)
        f = np.isfinite(o["d"])
        yb = lambda x: B.ci95(np.nanmean(x, 1))
        r = dict(n=int(f.sum()),
                 calibrated=dict(mean=float(np.nanmean(o["d"])), ci=B.ci95(B.bmean(o["d"], Mw)), yearblock_ci=yb(o["dgr"])),
                 raw=dict(mean=float(np.nanmean(o["g"])), ci=B.ci95(B.bmean(o["g"], Mw)), yearblock_ci=yb(o["grr"])),
                 null_cost=dict(mean=float(np.nanmean(o["c"])), ci=B.ci95(B.bmean(o["c"], Mw)), yearblock_ci=yb(o["cgr"])))
        k = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
        got = [r["calibrated"]["mean"]] + r["calibrated"]["ci"] + r["calibrated"]["yearblock_ci"] + [r["raw"]["mean"], r["null_cost"]["mean"]]
        ref = [L[k + ".mean"]["value"]] + L[k + ".ci"]["value"] + L[f"dur.{c}.yearblock.ci"]["value"] + \
              [L[f"fig5.accum.{c}.raw_gain_mean"]["value"], L[f"fig5.accum.{c}.perm_gain_mean"]["value"]]
        if (c, sc) == PLANT:
            v = B.close(got, ref, TOL); g["plant_corn_on_soybean_stream_refused"] = (not v[0], v[1])
        else:
            g[c] = B.close(got, ref, TOL); res[c] = r
    g = {k: dict(pass_=bool(v[0]), max_abs_diff=v[1]) for k, v in g.items()}
    ok = all(v["pass_"] for v in g.values())
    B.log(json.dumps(g))
    if not with_new:
        print(json.dumps(dict(selftest_pass=ok, gates=g))); return ok
    assert ok, "reproduction gate failed or the plant was not refused: nothing written"

    bias = {}; unclassified = {}
    for sh, tag in A.TAG.items():
        rows = {}; unc = []
        for kk in sorted(L):
            p = kk.split(".")
            if len(p) == 5 and p[1] == f"m6plant{tag}" and p[3:] == ["bias", "mean"] and p[2] != "noise":
                a = p[2]; ci = L[kk.replace(".mean", ".ci")]["value"]
                cls = "single month" if a in SINGLE else "build-up" if re.fullmatch(BUILDUP, a) else None
                if cls is None:
                    unc.append(a); continue
                rows[a] = dict(cls=cls, bias_mean=L[kk]["value"], bias_ci=ci, bias_side=HB.bias_side(ci), key=kk)
        bias[str(sh)] = rows; unclassified[str(sh)] = unc
    by_class = {sh: {cl: {s: sorted(a for a, r in rows.items() if r["cls"] == cl and r["bias_side"] == s)
                          for s in ("toward a loss", "not significant", "toward a gain")} for cl in ("build-up", "single month")}
                for sh, rows in bias.items()}
    rng_b = {sh: [min(r["bias_mean"] for r in rows.values() if r["cls"] == "build-up"),
                  max(r["bias_mean"] for r in rows.values() if r["cls"] == "build-up")] for sh, rows in bias.items()}
    out = dict(item="raw gain, null selection cost and calibrated gain; bias sign by planted arm class",
               inputs_sha256=S["sha"], gates=g, crops=res, bias=bias, bias_by_class=by_class, buildup_bias_mean_range=rng_b,
               unclassified_arms=unclassified,
               seconds=dict(total=time.time() - t0, per_job={f"{k[0]}/{k[1]}": o["seconds"] for k, o in R.items()}, workers=A.WORKERS))
    with open(os.path.join(OUT, "duration_calibration_margin.json"), "w") as fh:
        json.dump(B.jsonable(out), fh, indent=1)
    B.log(json.dumps(dict(crops=res, by_class=by_class, buildup_range=rng_b, unclassified=unclassified)))
    return ok

def keys():
    e = json.load(open(os.path.join(OUT, "duration_calibration_margin.json")))
    assert all(v["pass_"] for v in e["gates"].values())
    src = A.REL + "duration_calibration_margin.json"; line = "duration_calibration_margin.py:run"; k = {}
    def put(key, value, definition, n, unit):
        k[key] = dict(value=value, definition=definition + "; computed by duration_calibration_margin.py",
                      n=n, source=src, line=line, unit=unit)
    stb = "95% joint state-bootstrap interval (2,000 draws, seed 20261116, the 40 states of the five crops' county set)"
    ybk = "95% interval with years resampled in the 15 five-year blocks of the fold design (2,000 draws, seed 20261116), every state present, fold models and permutations kept"
    for c, r in e["crops"].items():
        q = (f"{c}: reference test, 6-month ESMI 0-7 cm against the best of its six 1-month values chosen inside each training fold, "
             f"blocked cross-validated R2, per county, cross-county mean over {r['n']} counties")
        put(f"dur.{c}.raw_gain.ci", r["raw"]["ci"], f"{stb} of fig5.accum.{c}.raw_gain_mean ({q}; raw, uncalibrated gain)", r["n"], "R2")
        put(f"dur.{c}.raw_gain.yearblock.ci", r["raw"]["yearblock_ci"], f"{ybk} of fig5.accum.{c}.raw_gain_mean ({q}; raw, uncalibrated gain)", r["n"], "R2")
        put(f"dur.{c}.null_cost.ci", r["null_cost"]["ci"], f"{stb} of fig5.accum.{c}.perm_gain_mean ({q}; null selection cost: mean gain over 200 within-county permutations of the yield anomaly, the record streams)", r["n"], "R2")
        put(f"dur.{c}.null_cost.yearblock.ci", r["null_cost"]["yearblock_ci"], f"{ybk} of fig5.accum.{c}.perm_gain_mean ({q}; null selection cost, the record's 200 permutations)", r["n"], "R2")
    for sh, cls in e["bias_by_class"].items():
        tag = A.TAG[float(sh)]
        put(f"dur.m6plant{tag}.bias_side_by_class", cls,
            f"6-month planted controls at share {float(sh):.2f} (corn counties): arms grouped by class (build-up: build-up arms and the even mean; "
            "single month: single_lag0 and spring) and by the side of the 95% corn-state bootstrap interval of their bias left after calibration "
            f"(dur.m6plant{tag}.<arm>.bias.ci: toward a loss = upper bound below zero, toward a gain = lower bound above zero)", None, "arms")
        put(f"dur.m6plant{tag}.bias.buildup_range", e["buildup_bias_mean_range"][sh],
            f"lowest and highest dur.m6plant{tag}.<arm>.bias.mean over the build-up arms (build-ups ending at lags 0, 1 and 2, and the even mean) at share {float(sh):.2f}", None, "R2")
    return k

if __name__ == "__main__":
    st = sys.argv[1]
    if st in ("selftest", "run"):
        sys.exit(0 if run(sys.argv[2], st == "run") else 1)
    if st == "keys":
        A.publish(keys(), "--publish" in sys.argv)
