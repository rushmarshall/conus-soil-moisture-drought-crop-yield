"""The pre-planting reach of the six-month window: the in-season span of each crop, the calibrated
six-month gain on the counties whose season covers the whole window, and a window truncated at the planting month.

Season span L = ((evaluation month - GGCMI noirr planting month) mod 12) + 1, read from
data/results/planting_month_by_county.csv (long_time_scales.py stage_calendar); the six-month window reaches before planting
when 6 > L. Three arms per crop, each the reference test of skill_benchmark.repair_permutation (blocked cross-validation,
best single 1-month value of the window chosen inside each training fold, 200 permutations of the yield anomaly years,
the seed stream of layer_lag.py and gain_strata.py) on the full crop sample, so that every county keeps its permutations:
  published  the 6-month ESMI 0-7 cm at the evaluation month (must reproduce accum.<crop>.l0_7.gain_m6_vs_benchmark);
  mean1m6    the mean of the county 1-month ESMI 0-7 cm over the six months ending in the evaluation month (reference arm:
             the construction of the truncated window at its full length);
  trunc      the mean of the county 1-month ESMI 0-7 cm over the k = min(6, L) months ending in the evaluation month, against
             the best single month of those k months.
The county monthly table holds the 1-, 3- and 6-month ESMI only, and esmi_index.py standardizes the k-month mean soil moisture
per grid cell, so a 2-, 4- or 5-month ESMI is not available; the truncated window is therefore the mean of the 1-month ESMI
(missing unless all k months exist), the closest construction the existing code allows. Per-county least squares on one
predictor is invariant to its scale, so the mean is not re-standardized. The benchmark of the truncated window is restricted
to its k months by passing cv_comparator a lag stack whose lags k..5 are copies of lag 0 (argmin keeps the first index, so a
copy never displaces lag 0). The per-county gain is masked to a stratum only after the full-sample run; strata are read with
the 2,000 joint state-bootstrap draws of the five crops' states and the gain_strata.py floor (30 counties in 5 states).
Writes results/statistics/preplant_reach_{selftest,spans,<crop>}.json.
Usage: preplant_reach.py selftest | spans | run CROP | numbers [--publish]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, PUBLISHED, published_values
import json, os, sys
import numpy as np
import county_statistics as B
import skill_benchmark as R
from gain_strata import resolved

OUT = os.path.join(B.RES, "statistics")
CAL = os.path.join(ROOT, "data", "results", "planting_month_by_county.csv")
TOL = 1e-9
W6 = B.LAGS
GAIN_CROPS = ("corn", "soybean", "cotton", "sorghum")
M1, M6 = f"{B.INDEX}_swvl1_m01", f"{B.INDEX}_swvl1_m06__eval"

def calendar(crop):
    import pandas as pd
    q = pd.read_csv(CAL)
    return q[(q.crop == crop) & q.season_months.notna()].set_index("FIPS")

def preplant(L, w):
    return dict(share_counties=float(100 * (w > L).mean()), median_months=float(np.median(np.maximum(0, w - L))), n=int(len(L)))

def span_stats(L):
    q25, med, q75 = np.percentile(L, [25, 50, 75])
    return dict(median=float(med), q25=float(q25), q75=float(q75), n=int(len(L)), counts={int(k): int((L == k).sum()) for k in np.unique(L)})

def window(L, k):
    sel = (np.arange(W6)[:, None] < k[None, :])[:, :, None]
    X = np.where(sel, L, 0.0).sum(0) / k[:, None]
    return X, np.where(sel, L, L[0][None])

def seed_for(crop):

    return dict(zip(B.CROPS, np.random.SeedSequence(R.BENCH_SEED + 1000).spawn(len(B.CROPS))))[crop]

def setup(crop):
    panel = B.load_panel()
    statesets, arrays = [], {}
    for c in B.CROPS:
        fips, st, A = B.crop_arrays(panel, c, ["Yield", "yield_trend", M6])
        arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = B.state_draws(statesets)
    fips, st, A = arrays[crop]
    evm = B.panel_eval(panel, crop, fips)
    L = B.lag_stack(B.monthly_arrays(crop, fips, [M1])[M1], evm)
    return fips, st, A, L, B.mult(U, cnt, st), evm

def published_dev(crop, d, M):
    pub = published_values(); k = f"accum.{crop}.l0_7.gain_m6_vs_benchmark"
    s = R.summ(d, M)
    return float(np.max(np.abs(np.subtract([s["mean"]] + s["ci"], [pub[k + ".mean"]["value"]] + pub[k + ".ci"]["value"])))), s

def sub(d, mask, M, st):
    dm = np.where(mask, d, np.nan); f = np.isfinite(dm)
    b = B.boot_mean(dm, M)
    ns = int(len(set(st[f])))
    return dict(mean=float(np.mean(dm[f])) if f.any() else None, ci=B.ci(b), n=int(f.sum()), n_states=ns,
                resolved=resolved(int(f.sum()), ns), n_draws_finite=int(np.isfinite(b).sum())), b

def stage_spans():
    import pandas as pd
    crops = pd.read_csv(CAL).crop.unique()
    out = {c: span_stats(calendar(c).season_months.to_numpy(float)) for c in crops}
    R.save(out, "statistics", "preplant_reach_spans.json"); R.log(json.dumps(out))

def stage_run(crop):
    fips, st, A, L, M, evm = setup(crop)
    cal = calendar(crop)
    assert np.array_equal(cal.eval_month.reindex(fips).to_numpy(float), evm), "calendar eval_month differs from the panel"
    span = cal.season_months.reindex(fips).to_numpy(float)
    assert np.isfinite(span).all() and (span >= 1).all()
    k = np.minimum(W6, span).astype(int)
    full, reach = span >= W6, span < W6
    Y, tr = A["Yield"], A["yield_trend"]
    arms = {}
    d0, g0, G0 = R.repair_permutation(Y, tr, A[M6], L, seed_for(crop))
    dev, s0 = published_dev(crop, d0, M)
    assert dev <= TOL, ("published gain not reproduced", crop, dev)
    arms["published"] = (d0, g0, G0)
    Xr, Lr = window(L, np.full(len(fips), W6))
    arms["mean1m6"] = R.repair_permutation(Y, tr, Xr, Lr, seed_for(crop))
    Xt, Lt = window(L, k)
    arms["trunc"] = R.repair_permutation(Y, tr, Xt, Lt, seed_for(crop))
    out = dict(crop=crop, control=dict(key=f"accum.{crop}.l0_7.gain_m6_vs_benchmark", max_abs_dev=dev, tol=TOL, pass_=True),
               span=span_stats(span), n_full_season=int(full.sum()), n_preplant_reach=int(reach.sum()), arms={}, contrasts={})
    boot = {}
    for a, (d, g, G) in arms.items():
        out["arms"][a] = dict(raw_gain_mean=float(np.nanmean(g)), perm_gain_mean=float(np.nanmean(G)))
        for name, m in (("all", np.ones(len(fips), bool)), ("full_season", full), ("preplant_reach", reach)):
            out["arms"][a][name], boot[(a, name)] = sub(d, m, M, st)
    assert out["arms"]["published"]["all"]["ci"] == s0["ci"]
    b = boot[("published", "full_season")] - boot[("published", "preplant_reach")]
    out["contrasts"]["published.full_season_minus_preplant_reach"] = dict(
        diff=out["arms"]["published"]["full_season"]["mean"] - out["arms"]["published"]["preplant_reach"]["mean"], ci=B.ci(b))
    dd = arms["trunc"][0] - arms["mean1m6"][0]
    same = np.isfinite(dd[full])
    out["control"]["trunc_equals_mean1m6_on_full_season"] = bool(np.array_equal(arms["trunc"][0][full], arms["mean1m6"][0][full], equal_nan=True))
    assert out["control"]["trunc_equals_mean1m6_on_full_season"], "a full-season county's truncated window differs from its six-month window"
    for name, m in (("all", np.ones(len(fips), bool)), ("preplant_reach", reach)):
        out["contrasts"][f"trunc_minus_mean1m6.{name}"], _ = sub(dd, m, M, st)
    for name, m in (("all", np.ones(len(fips), bool)), ("preplant_reach", reach)):
        out["contrasts"][f"trunc_minus_published.{name}"], _ = sub(arms["trunc"][0] - d0, m, M, st)
    r, n = B.corr_rows(Xr, A[M6])
    f = np.isfinite(r) & (n >= B.MIN_JOINT)
    out["construction"] = dict(mean1m6_vs_m06_r_mean=float(r[f].mean()), mean1m6_vs_m06_r_median=float(np.median(r[f])),
                               mean1m6_vs_m06_r_p05=float(np.percentile(r[f], 5)), n=int(f.sum()), n_full_season_paired=int(same.sum()))
    R.save(out, "statistics", f"preplant_reach_{crop}.json"); R.log(json.dumps(out))

def stage_selftest():
    pub = published_values()
    dev, n_keys = 0.0, 0
    for key, e in pub.items():
        if not key.startswith("tscale.preplant.") or key.split(".")[3] not in ("m01", "m03", "m06", "m09", "m12"):
            continue
        _, _, c, w, f = key.split(".")
        L = calendar(c).season_months.to_numpy(float)
        v = preplant(L, int(w[1:]))
        dev = max(dev, abs(v[f] - e["value"])); n_keys += 1
        assert v["n"] == e["n"], (key, v["n"], e["n"])
    Lp = calendar("corn").season_months.to_numpy(float).copy()
    Lp[np.nonzero(Lp == 6)[0][0]] = 5
    plant_share_dev = abs(preplant(Lp, 6)["share_counties"] - pub["tscale.preplant.corn.m06.share_counties"]["value"])
    out = dict(preplant=dict(n_keys=n_keys, max_abs_dev=dev, pass_=bool(n_keys == 50 and dev <= TOL),
                             planted_span_shift_dev=plant_share_dev, planted_refused=bool(plant_share_dev > TOL)))

    fips, st, A, L, M, evm = setup("corn")
    d, _, _ = R.repair_permutation(A["Yield"], A["yield_trend"], A[M6], L, seed_for("corn"))
    g_dev, s = published_dev("corn", d, M)
    wrong = dict(zip(B.CROPS, np.random.SeedSequence(R.BENCH_SEED + 1001).spawn(len(B.CROPS))))["corn"]
    dw, _, _ = R.repair_permutation(A["Yield"], A["yield_trend"], A[M6], L, wrong)
    w_dev, _ = published_dev("corn", dw, M)
    out["gain"] = dict(key="accum.corn.l0_7.gain_m6_vs_benchmark", mean=s["mean"], ci=s["ci"], max_abs_dev=g_dev, pass_=bool(g_dev <= TOL),
                       planted_seed_dev=w_dev, planted_refused=bool(w_dev > TOL))

    rng = np.random.default_rng(7)
    C = 300
    tt = B.YEARS - 1985.0
    Ls = rng.standard_normal((W6, C, B.T))
    k = rng.integers(1, W6 + 1, C); k[:50] = 3
    Y = 50 + 0.5 * tt[None] + 3 * Ls[4] + rng.standard_normal((C, B.T))
    X, Lt = window(Ls, k)
    _, _, ch = B.cv_comparator(Y, X, Lt)
    beyond = int(sum(ch[i, k[i]:].sum() for i in range(C)))
    _, _, ch0 = B.cv_comparator(Y, X, Ls)
    beyond_unmasked = int(sum(ch0[i, k[i]:].sum() for i in range(C)))
    k1 = np.ones(C, int); X1, L1 = window(Ls, k1)
    trend = 50 + 0.5 * tt[None] + np.zeros((C, B.T))
    d1, g1, _ = R.repair_permutation(Y, trend, X1, L1, 11)
    mean_ok = bool(np.allclose(X[k == 3], Ls[:3, k == 3].mean(0), rtol=0, atol=1e-12))
    out["window"] = dict(selected_beyond_window=beyond, unmasked_selected_beyond_window=beyond_unmasked, planted_refused=bool(beyond_unmasked > 0),
                         one_month_gain_max_abs=float(np.nanmax(np.abs(d1))), raw_one_month_gain_max_abs=float(np.nanmax(np.abs(g1))),
                         three_month_mean_equals_direct=mean_ok,
                         pass_=bool(beyond == 0 and np.nanmax(np.abs(d1)) == 0 and np.nanmax(np.abs(g1)) == 0 and mean_ok))
    out["pass_"] = all(out[s_][f_] for s_ in ("preplant", "gain", "window") for f_ in ("pass_", "planted_refused"))
    R.save(out, "statistics", "preplant_reach_selftest.json"); R.log(json.dumps(out))
    return out["pass_"]

def keys():
    sp = json.load(open(os.path.join(OUT, "preplant_reach_spans.json")))
    k = {}
    src, ln = "results/statistics/preplant_reach_spans.json", "preplant_reach.py:stage_spans"
    Ldef = "L = ((evaluation month - GGCMI noirr planting month) mod 12) + 1, the months from planting to the evaluation month inclusive (data/results/planting_month_by_county.csv)"
    for c, s in sp.items():
        for f, lab in (("median", "median"), ("q25", "25th percentile (linear interpolation)"), ("q75", "75th percentile (linear interpolation)")):
            k[f"tscale.preplant.{c}.season_span.{f}"] = dict(value=s[f], definition=f"{lab} over the {c.replace('_', ' ')} counties of the in-season span {Ldef}",
                                                         n=s["n"], source=src, line=ln, unit="months")
    g6 = "permutation-calibrated gain in blocked cross-validated R2 of the 6-month ESMI 0-7 cm over the best single 1-month value of the same six months chosen inside each training fold (200 permutations, the reference test run on the full crop sample)"
    sub_lab = dict(full_season=f"the counties whose season covers the whole six-month window (L >= 6; {Ldef})",
                   preplant_reach=f"the counties whose six-month window reaches before the planting month (L < 6; {Ldef})")
    ci_def = "95% joint state-bootstrap interval of that mean (2,000 draws, the draws of the reference test)"
    for c in GAIN_CROPS:
        d = json.load(open(os.path.join(OUT, f"preplant_reach_{c}.json")))
        assert d["control"]["pass_"] and d["control"]["max_abs_dev"] <= TOL and d["control"]["trunc_equals_mean1m6_on_full_season"]
        src, ln = f"results/statistics/preplant_reach_{c}.json", "preplant_reach.py:stage_run"
        cc = c.replace("_", " ")

        def put(P, v, label, extra_ci=ci_def):
            ok = v["resolved"]
            note = "" if ok else f" (fewer than 30 counties or 5 states: not read, null)"
            k[P + ".mean"] = dict(value=v["mean"] if ok else None, definition=label + note, n=v["n"], source=src, line=ln, unit="R2")
            k[P + ".ci"] = dict(value=v["ci"] if ok else None, definition=extra_ci, n=v["n"], source=src, line=ln, unit="R2")
            k[P + ".n_counties"] = dict(value=v["n"], definition="counties with a finite gain in that mean", n=v["n"], source=src, line=ln, unit="counties")
            k[P + ".n_states"] = dict(value=v["n_states"], definition="states holding those counties", n=v["n"], source=src, line=ln, unit="states")

        P = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
        for s in ("full_season", "preplant_reach"):
            put(f"{P}.{s}", d["arms"]["published"][s], f"{cc}: {g6}, cross-county mean over {sub_lab[s]}")
        v = d["contrasts"]["published.full_season_minus_preplant_reach"]
        both = d["arms"]["published"]["full_season"]["resolved"] and d["arms"]["published"]["preplant_reach"]["resolved"]
        k[f"{P}.full_season_minus_preplant_reach"] = dict(value=dict(diff=v["diff"], ci=v["ci"]) if both else None,
                                                          definition=f"{cc}: difference of the two stratum means of that gain (full season minus pre-planting reach), with its 95% interval on the same state-bootstrap draws",
                                                          n=None, source=src, line=ln, unit="R2")
        gt = ("permutation-calibrated gain in blocked cross-validated R2 of the window truncated at the planting month (the mean of the 1-month ESMI 0-7 cm over the "
              "k = min(6, L) months ending in the evaluation month; a 2-, 4- or 5-month ESMI is not available, and the mean is not re-standardized because one-predictor "
              "least squares is scale-invariant) over the best single 1-month value of the same k months chosen inside each training fold (200 permutations, the seeds of the reference test)")
        gm = ("permutation-calibrated gain in blocked cross-validated R2 of the mean of the 1-month ESMI 0-7 cm over the six months ending in the evaluation month (the "
              "truncated-window construction at full length, the reference arm) over the best single 1-month value of the same six months chosen inside each training fold")
        put(f"accum.{c}.l0_7.gain_trunc_vs_benchmark", d["arms"]["trunc"]["all"], f"{cc}: {gt}, cross-county mean over all {cc} counties")
        put(f"accum.{c}.l0_7.gain_trunc_vs_benchmark.preplant_reach", d["arms"]["trunc"]["preplant_reach"], f"{cc}: {gt}, cross-county mean over {sub_lab['preplant_reach']}")
        put(f"accum.{c}.l0_7.gain_mean1m6_vs_benchmark", d["arms"]["mean1m6"]["all"], f"{cc}: {gm}, cross-county mean over all {cc} counties")
        put(f"accum.{c}.l0_7.gain_mean1m6_vs_benchmark.preplant_reach", d["arms"]["mean1m6"]["preplant_reach"], f"{cc}: {gm}, cross-county mean over {sub_lab['preplant_reach']}")
        put(f"accum.{c}.l0_7.gain_trunc_minus_mean1m6.preplant_reach", d["contrasts"]["trunc_minus_mean1m6.preplant_reach"],
            f"{cc}: cross-county mean over {sub_lab['preplant_reach']} of the per-county difference between the truncated-window gain and the mean-of-1-month six-month gain "
            "(the effect of truncation at one construction; same permuted yields; zero by construction where L >= 6)",
            "95% joint state-bootstrap interval of that mean of paired differences (2,000 draws, the draws of the reference test)")
        cs = d["construction"]
        for f in ("mean", "median"):
            k[f"accum.{c}.l0_7.mean1m6_vs_m06.r.{f}"] = dict(value=cs[f"mean1m6_vs_m06_r_{f}"], definition=f"{cc}: cross-county {f} of the per-county Pearson r over the years between the mean of the 1-month ESMI 0-7 cm over the six months ending in the evaluation month and the 6-month ESMI 0-7 cm at the evaluation month (counties with at least 20 joint years)",
                                                              n=cs["n"], source=src, line=ln, unit="r")
    return k

if __name__ == "__main__":
    a = sys.argv[1]
    if a == "selftest":
        sys.exit(0 if stage_selftest() else 1)
    elif a == "spans":
        stage_spans()
    elif a == "run":
        stage_run(sys.argv[2])
    elif a == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            publish_values.append(k); print("appended", len(k), PUBLISHED)
