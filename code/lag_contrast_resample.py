"""Temporal-center contrasts resampled again: soybean minus sorghum without Texas and without Kansas, with a delete-one-state
jackknife, and the two
temporal-center contrasts of Table S1 (a) whose Bonferroni bound the Monte Carlo screen flags, rerun at 10,000 state
draws.

The temporal center is the weighted mean lag of the pooled ridge loadings of the six 1-month ESMI
values (county_statistics.ridge_stats, ridge_prepare, ridge_solve, lag_summary: the construction of layer_lag.run, every
replicate refitted with its own penalty), on the joint state draws of the reference test (county_statistics.state_draws,
seed 20261116, union of the five crops' states); the replicates are solved in chunks of 1,000 draws. Pair intervals are
Bonferroni-adjusted (K = 10: percentiles 0.25 and 99.75) as published; the plain 95% interval is added.
  r2_211   soybean minus sorghum at 0-7 cm, evaluation month: all states (gate), without Texas (48), without Kansas (20)
           (the state's counties dropped from both crops, same draws), and the delete-one-state jackknife over the union of
           the two crops' states (theta_s refitted without state s; interval theta +/- t(G - 1) x jackknife SE, at 95% and
           at the Bonferroni level).
  mc       10,000 draws (seed 20261116; the first 2,000 are the published draws, gated) for lag.deep28_100.corn_vs_sorghum
           (layer_lag.run with the 28-100 cm layer) and b6.b63.soybean_vs_sorghum.d00 (further_analyses.stage_ridge at the
           maturity date, its own ridge functions and draws, published as further.further3.soybean_vs_sorghum.d00.diff); for each bound, the
           exact Monte Carlo check: zero between the order statistics of ranks Bp +/- 2 sqrt(Bp(1 - p)).
Gates within 1e-9 (the analysis rules' default): the contrast and both crops' centers and intervals at 2,000 draws; the
10,000-draw state draws and those of further_analyses.py equal the 2,000-draw ones on their first 2,000 rows. Plant: a 1e-8 shift of the contrast
must be refused by that gate.
Usage: lag_contrast_resample.py selftest | r2_211 | mc | numbers [r2_211|mc] [--publish]      (CH1_WORK set)
Writes results/statistics/lag_contrast_resample.json.
"""
import os as _os, sys as _sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, PUBLISHED, published_values
import json, os, sys, time
import numpy as np
from scipy import stats
import county_statistics as CS

FN = "lag_contrast_resample.json"
OUT = os.path.join(CS.RES, "statistics")
TOL = 1e-9
K = 10
BONF = (100 * 0.05 / K / 2, 100 * (1 - 0.05 / K / 2))
DROP = {48: "Texas", 20: "Kansas"}
CHUNK = 1000

def pct(b, q):
    b = b[np.isfinite(b)]; return [float(np.percentile(b, q[0])), float(np.percentile(b, q[1]))]

def ridge_lags(Yld, L, W):
    S, nb = CS.ridge_stats(Yld, L); Fc, lay = CS.ridge_prepare(S, nb)
    out = []
    for i in range(0, len(W), CHUNK):
        coef, _ = CS.ridge_solve(W[i:i + CHUNK] @ Fc, lay, nb); out.append(CS.lag_summary(coef)[1])
    return np.concatenate(out)

def inputs(layer, crops):
    panel = CS.load_panel(); arrays, sets = {}, []
    m1 = f"{CS.INDEX}_{layer}_m01"
    for c in CS.CROPS:
        fips, st, A = CS.crop_arrays(panel, c, ["Yield"]); arrays[c] = (fips, st, A); sets.append(set(st))
    res = {}
    for c in crops:
        fips, st, A = arrays[c]
        L = CS.lag_stack(CS.monthly_arrays(c, fips, [m1])[m1], CS.panel_eval(panel, c, fips))
        res[c] = (fips, st, A["Yield"], L)
    return res, sets

def draws(sets, n):
    CS.N_BOOT = n
    try:
        return CS.state_draws(sets)
    finally:
        CS.N_BOOT = 2000

def mc_check(rep, p, B=None):
    x = np.sort(rep[np.isfinite(rep)]); B = len(x)
    out = {}
    for side, q in (("lower", p), ("upper", 1 - p)):
        r, h = B * q, 2 * np.sqrt(B * q * (1 - q))
        lo, hi = int(np.clip(np.floor(r - h), 1, B)), int(np.clip(np.ceil(r + h), 1, B))
        rng_ = [float(x[lo - 1]), float(x[hi - 1])]
        out[side] = dict(rank_range=[lo, hi], value_range=rng_, zero_inside=bool(rng_[0] <= 0 <= rng_[1]))
    return out

def contrast(D, a, b, Ma, Mb, keep=None):
    res = {}
    for c, M in ((a, Ma), (b, Mb)):
        fips, st, Yld, L = D[c]
        k = np.ones(len(fips), bool) if keep is None else keep(st)
        res[c] = ridge_lags(Yld[k], L[:, k], np.vstack([np.ones((1, int(k.sum()))), M[:, k]]))
        res[c + "_n"] = (int(k.sum()), int(len(set(st[k].tolist()))))
    return res, res[a] - res[b]

def summary(ml):
    return dict(point=float(ml[0]), ci95=pct(ml[1:], (2.5, 97.5)))

def gate_pair(key, dd, pub, a_key=None, ra=None, b_key=None, rb=None):
    v = pub[key]["value"]; got = [float(dd[0])] + pct(dd[1:2001], BONF)
    dev = [float(np.max(np.abs(np.subtract(got, [v["diff"]] + v["ci"]))))]
    for k_, r_ in ((a_key, ra), (b_key, rb)):
        if k_ is not None:
            dev.append(float(np.max(np.abs(np.subtract([float(r_[0])] + pct(r_[1:2001], (2.5, 97.5)), [pub[k_]["value"]] + pub[k_ + ".ci"]["value"])))))
    bad = [got[0] + 1e-8] + got[1:]
    refused = float(np.max(np.abs(np.subtract(bad, [v["diff"]] + v["ci"])))) > TOL
    return dict(max_abs_dev=max(dev), pass_=bool(max(dev) <= TOL), plant_1e8_refused=bool(refused))

def selftest(full=False):
    D, sets = inputs("swvl1", ("soybean", "sorghum") if full else ("soybean",))
    U2, c2 = draws(sets, 2000); U10, c10 = draws(sets, 10000)
    ext = bool(np.array_equal(U2, U10) and np.array_equal(c2, c10[:2000]))
    res = dict(state_draws_extend=ext)
    if full:
        pub = published_values(); M = {c: CS.mult(U2, c2, D[c][1]) for c in D}
        R, dd = contrast(D, "soybean", "sorghum", M["soybean"], M["sorghum"])
        A, Bk = "lag.soybean.l0_7.weighted_mean_lag", "lag.sorghum.l0_7.weighted_mean_lag"
        key = "lag.soybean_vs_sorghum.l0_7.diff"
        res["reproduce"] = gate_pair(key, dd, pub, A, R["soybean"], Bk, R["sorghum"])
        res["plant_swapped_refused"] = not gate_pair(key, -dd, pub)["pass_"]
        fips, st, Yld, L = D["soybean"]; k = np.arange(len(fips)) != 0
        p0 = float(ridge_lags(Yld[k], L[:, k], np.ones((1, int(k.sum()))))[0])
        res["plant_one_county_removed"] = dict(center=p0, published=pub[A]["value"], refused=bool(abs(p0 - pub[A]["value"]) > TOL))
        res["pass_"] = bool(ext and res["reproduce"]["pass_"] and res["plant_swapped_refused"] and res["plant_one_county_removed"]["refused"])
    else:
        res["pass_"] = ext
    print(json.dumps(res)); return res

def r2_211():
    t0 = time.time(); pub = published_values()
    D, sets = inputs("swvl1", ("soybean", "sorghum")); U, cnt = draws(sets, 2000)
    M = {c: CS.mult(U, cnt, D[c][1]) for c in D}
    R, dd = contrast(D, "soybean", "sorghum", M["soybean"], M["sorghum"])
    g = gate_pair("lag.soybean_vs_sorghum.l0_7.diff", dd, pub, "lag.soybean.l0_7.weighted_mean_lag", R["soybean"],
                  "lag.sorghum.l0_7.weighted_mean_lag", R["sorghum"])
    CS.log(f"gate {json.dumps(g)} ({time.time() - t0:.0f}s)")
    assert g["pass_"] and g["plant_1e8_refused"], g
    out = dict(gate=g, all_states=dict(diff=float(dd[0]), ci_bonferroni=pct(dd[1:], BONF), ci95=pct(dd[1:], (2.5, 97.5)),
                                       soybean=summary(R["soybean"]), sorghum=summary(R["sorghum"]),
                                       n=dict(soybean=R["soybean_n"], sorghum=R["sorghum_n"])))
    for s_, nm in DROP.items():
        Rs, ds = contrast(D, "soybean", "sorghum", M["soybean"], M["sorghum"], keep=lambda st: st != s_)
        out[f"without_{s_}"] = dict(state=nm, diff=float(ds[0]), ci_bonferroni=pct(ds[1:], BONF), ci95=pct(ds[1:], (2.5, 97.5)),
                                    soybean=summary(Rs["soybean"]), sorghum=summary(Rs["sorghum"]),
                                    n=dict(soybean=Rs["soybean_n"], sorghum=Rs["sorghum_n"]))
        CS.log(f"without {nm}: {json.dumps(out[f'without_{s_}'])} ({time.time() - t0:.0f}s)")

    G = sorted(set(D["soybean"][1].tolist()) | set(D["sorghum"][1].tolist()))
    th = {}
    for c in ("soybean", "sorghum"):
        st = D[c][1]; W = np.vstack([np.ones((1, len(st)))] + [(st != s)[None].astype(float) for s in G])
        th[c] = ridge_lags(D[c][2], D[c][3], W)
    full = th["soybean"][0] - th["sorghum"][0]; js = th["soybean"][1:] - th["sorghum"][1:]
    se = float(np.sqrt((len(G) - 1) / len(G) * np.sum((js - js.mean()) ** 2)))
    out["jackknife"] = dict(G=len(G), states=G, theta=float(full), se=se, df=len(G) - 1,
                            ci95=[float(full - stats.t.ppf(0.975, len(G) - 1) * se), float(full + stats.t.ppf(0.975, len(G) - 1) * se)],
                            ci_bonferroni=[float(full - stats.t.ppf(1 - 0.0025, len(G) - 1) * se), float(full + stats.t.ppf(1 - 0.0025, len(G) - 1) * se)],
                            delete_one=dict(zip([int(s) for s in G], js.tolist())))
    CS.log(f"jackknife {json.dumps({k: v for k, v in out['jackknife'].items() if k != 'delete_one'})} ({time.time() - t0:.0f}s)")
    save("r2_211", out)

def mc():
    t0 = time.time(); pub = published_values(); out = {}

    D, sets = inputs("swvl3", ("corn", "sorghum"))
    U2, c2 = draws(sets, 2000); U, cnt = draws(sets, 10000)
    ext = bool(np.array_equal(U2, U) and np.array_equal(c2, cnt[:2000]))
    M = {c: CS.mult(U, cnt, D[c][1]) for c in D}
    R, dd = contrast(D, "corn", "sorghum", M["corn"], M["sorghum"])
    key = "lag.deep28_100.corn_vs_sorghum.diff"
    g = gate_pair(key, dd, pub, "lag.deep28_100.corn.weighted_mean_lag", R["corn"], "lag.deep28_100.sorghum.weighted_mean_lag", R["sorghum"])
    g["draws_extend"] = ext
    assert g["pass_"] and ext and g["plant_1e8_refused"], g
    out[key] = dict(gate=g, diff=float(dd[0]), ci_bonferroni_2000=pct(dd[1:2001], BONF), ci_bonferroni_10000=pct(dd[1:], BONF),
                    ci95_10000=pct(dd[1:], (2.5, 97.5)), mc_2000=mc_check(dd[1:2001], 0.0025), mc_10000=mc_check(dd[1:], 0.0025))
    CS.log(f"{key}: {json.dumps(out[key])} ({time.time() - t0:.0f}s)")

    import further_analyses as B6
    cs = B6.county_set()
    B6.N_BOOT = 2000; U2, c2 = B6.draws(set(cs.FIPS // 1000)); B6.N_BOOT = 10000; U, cnt = B6.draws(set(cs.FIPS // 1000)); B6.N_BOOT = 2000
    ext = bool(np.array_equal(U2, U) and np.array_equal(c2, cnt[:2000]))
    lag = {}
    for c in ("soybean", "sorghum"):
        fips, A, Ld, mon = B6.ridge_inputs(c, 0)
        Fc, lay = B6.ridge_features(B6.gram_blocks(A["Yield"], Ld))
        beta = B6.ridge_fit(Fc, lay, np.vstack([np.ones((1, len(fips))), B6.mult(U, cnt, fips // 1000)]))
        lag[c] = B6.lag_abs(beta)
    dd = lag["soybean"] - lag["sorghum"]; key = "b6.b63.soybean_vs_sorghum.d00.diff"
    v = published_values()["further.further3.soybean_vs_sorghum.d00.diff"]["value"]; got = [float(dd[0])] + pct(dd[1:2001], BONF)
    dev = float(np.max(np.abs(np.subtract(got, [v["diff"]] + v["ci"]))))
    refused = float(np.max(np.abs(np.subtract([got[0] + 1e-8] + got[1:], [v["diff"]] + v["ci"])))) > TOL
    g = dict(max_abs_dev=dev, pass_=bool(dev <= TOL), plant_1e8_refused=bool(refused), draws_extend=ext)
    assert g["pass_"] and ext and refused, g
    out[key] = dict(gate=g, diff=float(dd[0]), ci_bonferroni_2000=pct(dd[1:2001], BONF), ci_bonferroni_10000=pct(dd[1:], BONF),
                    ci95_10000=pct(dd[1:], (2.5, 97.5)), mc_2000=mc_check(dd[1:2001], 0.0025), mc_10000=mc_check(dd[1:], 0.0025))
    CS.log(f"{key}: {json.dumps(out[key])} ({time.time() - t0:.0f}s)")
    save("mc", out)

def save(part, obj):
    p = os.path.join(OUT, FN)
    d = json.load(open(p)) if os.path.exists(p) else {}
    import further_analyses as F
    d[part] = F.jsonable(obj)
    d.setdefault("draws", dict(seed=CS.SEED, base=2000, extended=10000, bonferroni_K=K))
    json.dump(d, open(p, "w"), indent=1)

def keys(part=None):
    d = json.load(open(os.path.join(OUT, FN)))
    if part:
        d = {part: d[part]}
    src = f"results/statistics/{FN}"; k = {}
    if "r2_211" in d:
        r = d["r2_211"]; assert r["gate"]["pass_"]
        ln = "lag_contrast_resample.py:r2_211"
        base = ("difference of the temporal centers (weighted mean lag of the pooled ridge loadings of the six 1-month ESMI 0-7 cm values, months), "
                "soybean minus sorghum, at the evaluation month")
        for s_, nm in DROP.items():
            e = r[f"without_{s_}"]
            k[f"lag.soybean_vs_sorghum.l0_7.without_{nm.lower()}.diff"] = dict(
                value=dict(diff=e["diff"], ci_bonferroni=e["ci_bonferroni"], ci95=e["ci95"]),
                definition=(f"{base}, with the counties of {nm} removed from both crops (soybean {e['n']['soybean'][0]} counties in {e['n']['soybean'][1]} states, "
                            f"sorghum {e['n']['sorghum'][0]} in {e['n']['sorghum'][1]}), on the same 2,000 joint state draws (seed {CS.SEED}); Bonferroni-adjusted "
                            "interval (K = 10, percentiles 0.25 and 99.75) and plain 95% interval"), n=None, source=src, line=ln, unit="months")
        j = r["jackknife"]
        k["lag.soybean_vs_sorghum.l0_7.jackknife"] = dict(
            value=dict(diff=j["theta"], se=j["se"], df=j["df"], ci95=j["ci95"], ci_bonferroni=j["ci_bonferroni"]),
            definition=(f"{base}: delete-one-state jackknife over the {j['G']} states holding soybean or sorghum counties (each replicate refitted without "
                        "one state), standard error sqrt((G - 1)/G sum (theta_s - mean)^2), intervals theta +/- t(G - 1) x SE at 95% and at the Bonferroni level (K = 10)"),
            n=j["G"], source=src, line=ln, unit="months")
    if "mc" in d:
        ln = "lag_contrast_resample.py:mc"
        for key, e in d["mc"].items():
            assert e["gate"]["pass_"]
            k[key + ".mc10000"] = dict(
                value=dict(ci_bonferroni=e["ci_bonferroni_10000"], ci95=e["ci95_10000"],
                           mc_range_2000=dict(lower=e["mc_2000"]["lower"]["value_range"], upper=e["mc_2000"]["upper"]["value_range"]),
                           mc_range_10000=dict(lower=e["mc_10000"]["lower"]["value_range"], upper=e["mc_10000"]["upper"]["value_range"])),
                definition=(f"{key} recomputed on 10,000 joint state draws (seed {CS.SEED}; its first 2,000 are the published draws and reproduce the published "
                            "value): Bonferroni-adjusted interval (K = 10) and plain 95% interval; for each Bonferroni bound, the range between the order statistics "
                            "of ranks Bp +/- 2 sqrt(Bp(1 - p)) at 2,000 and at 10,000 draws (the bound's two-Monte-Carlo-SE range)"),
                n=None, source=src, line=ln, unit="months")
    return k

if __name__ == "__main__":
    s = sys.argv[1]
    if s == "selftest":
        sys.exit(0 if selftest(full=True)["pass_"] else 1)
    elif s == "r2_211":
        assert selftest()["pass_"]; r2_211()
    elif s == "mc":
        assert selftest()["pass_"]; mc()
    elif s == "numbers":
        k = keys(next((a for a in sys.argv[2:] if a in ("r2_211", "mc")), None)); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            print("appended", publish_values.append(k), PUBLISHED)
    else:
        print("unknown stage", s); sys.exit(1)
