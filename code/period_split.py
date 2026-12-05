"""The calibrated six-month gain (0-7 cm) and the temporal centre of the association by period: 1950-1985 against 1986-2021,
and the gain for 1979-2021 alone.

CH1_WORK names the staged inputs.
No estimator is written here. A period is a year mask on the county yields; everything else is the published code path:
- Gain: skill_benchmark.repair_permutation (in-fold best single month of the six, blocked cross-validation over the calendar
  five-year blocks of county_statistics.fold_masks, 200 within-county permutations of the anomaly years), the seed of each crop
  that layer_lag.py and the reference test use (SeedSequence(BENCH_SEED + 1000).spawn(5), built fresh for every call, because
  spawn advances the object it is called on), and the joint state bootstrap of county_statistics.state_draws (2,000 draws over
  the union of the five crops' states). With the yields outside the period set missing, the trend is fitted and the folds are
  scored inside the period only, and the permutations shuffle the period's years only. The blocks that hold years of a period:
  1950-1985, 1950-54 ... 1980-84 and 1985 alone (8 folds); 1986-2021, 1986-89, 1990-94 ... 2015-19 and 2020-21 (8 folds);
  1979-2021, 1979 alone, 1980-84 ... 2015-19 and 2020-21 (10 folds); the full record has 15.
- Temporal centre: county_statistics.ridge_stats on the period's yields, with the blocks that hold no year of the period removed
  before ridge_prepare, ridge_solve and lag_summary (otherwise every empty block would enter the average of the outer-fold
  coefficients as a fold with nothing held out); at the full record the removal is the identity. The pairwise contrast takes the
  Bonferroni percentiles of county_statistics.stage_cv (K = 10 pairs of the eligible crops).
County set, fixed before any period value was computed: a county enters a period's published values when it holds at least
20 joint years (finite yield, 6-month value and all six 1-month values) in each half for the two halves (the same counties
in both, so late minus early is paired), and at least 24 joint years in 1979-2021 for that period: the panel's floor of 40
of 72 years scaled to 36 and 43 years. Each county's gain is computed on the period's years over every county of the crop,
then read on the set; the cross-county means without the floor are kept in the JSON. The ridge is fitted on the set.
Late minus early: the difference of the two means on the same counties, its 95% interval on the same state draws.
Outputs: results/statistics/period_split_selftest.json, period_split_<crop>.json (halves), period_split_<crop>_p1979_2021.json,
period_split_pairs.json.
Usage: CH1_WORK=... period_split.py selftest | crop CROP [halves|p1979_2021] | pairs | numbers WHAT [--publish]
WHAT: CROP[,CROP...]:halves, CROP[,CROP...]:p1979_2021 or pairs. --publish appends to data/printed_values.csv (refuses an
existing key).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT, WORK, published_values
import numpy as np
import county_statistics as B
import skill_benchmark as R

OUT = os.path.join(B.RES, "statistics")
FULL = (B.Y0, B.Y1)
HALVES = {"p1950_1985": (1950, 1985), "p1986_2021": (1986, 2021)}
SAT = {"p1979_2021": (1979, 2021)}
MIN_YEARS = {"p1950_1985": 20, "p1986_2021": 20, "p1979_2021": 24}
TOL = 1e-12
PLANT_SHARE, PLANT_SEED = 0.20, R.BENCH_SEED + 2000
PLANT_LAGS = (4, 1)
M1, M6 = f"{B.INDEX}_swvl1_m01", f"{B.INDEX}_swvl1_m06__eval"
LABEL = {"p1950_1985": "1950-1985", "p1986_2021": "1986-2021", "p1979_2021": "1979-2021"}

def years(p):
    return (B.YEARS >= p[0]) & (B.YEARS <= p[1])

def seed(crop):
    return np.random.SeedSequence(R.BENCH_SEED + 1000).spawn(len(B.CROPS))[B.CROPS.index(crop)]

def draws(panel):
    sets = [set(B.crop_arrays(panel, c, ["Yield"])[1]) for c in B.CROPS]
    return B.state_draws(sets)

def inputs(panel, crop):
    fips, st, A = B.crop_arrays(panel, crop, ["Yield", "yield_trend", "yield_anomaly", M6])
    L = B.lag_stack(B.monthly_arrays(crop, fips, [M1])[M1], B.panel_eval(panel, crop, fips))
    ok = np.isfinite(A["Yield"]) & np.isfinite(A[M6]) & np.isfinite(L).all(0)
    return dict(fips=fips, st=st, Y=A["Yield"], trend=A["yield_trend"], anom=A["yield_anomaly"], X6=A[M6], L=L, ok=ok)

def gain_period(I, p, crop, Y=None):
    Y = I["Y"] if Y is None else Y
    d, g, G = R.repair_permutation(np.where(years(p)[None, :], Y, np.nan), I["trend"], I["X6"], I["L"], seed(crop))
    return d

def ridge_period(Y, L, M, p, keep):
    S, nb = B.ridge_stats(np.where(keep[:, None] & years(p)[None, :], Y, np.nan), L)
    blk = np.nonzero(S["n"].sum(0) > 0)[0]
    assert len(blk) == nblocks(p), "a block of the period holds no data"
    S = {k: v[:, blk] for k, v in S.items()}
    Fc, layout = B.ridge_prepare(S, len(blk))
    assert sum(1 for it in layout if it[0] == "outer") == len(blk)
    coef, lam = B.ridge_solve(np.vstack([np.ones((1, Fc.shape[0])), M]) @ Fc, layout, len(blk))
    w, ml = B.lag_summary(coef)
    return coef, w, ml, len(blk)

def nblocks(p):
    return int(len(np.unique((B.YEARS[years(p)] - B.Y0) // B.BLOCK)))

def floor_set(ok, names):
    return np.logical_and.reduce([(ok & years(({**HALVES, **SAT})[n])[None, :]).sum(1) >= MIN_YEARS[n] for n in names])

def summ_set(d, M, st, keep):
    v = np.where(keep, d, np.nan); f = np.isfinite(v)
    return dict(R.summ(v, M), n_states=int(len(set(st[f])))), B.boot_mean(v, M)

def maxdev(a, b):
    return float(np.max(np.abs(np.subtract(a, b))))

def save(obj, name):
    R.save(obj, "statistics", name); R.log(f"wrote results/statistics/{name}")

def selftest():
    pub = published_values()
    panel = B.load_panel(); U, cnt = draws(panel)
    out = dict(ch1_work=WORK, tol=TOL)
    Ic, Is = inputs(panel, "corn"), inputs(panel, "soybean")
    Mc, Ms = B.mult(U, cnt, Ic["st"]), B.mult(U, cnt, Is["st"])

    k = "accum.corn.l0_7.gain_m6_vs_benchmark"
    dfull = gain_period(Ic, FULL, "corn")
    s = R.summ(dfull, Mc)
    got_g, ref_g = [s["mean"]] + s["ci"], [pub[k + ".mean"]["value"]] + pub[k + ".ci"]["value"]
    allc = np.ones(len(Ic["fips"]), bool); alls = np.ones(len(Is["fips"]), bool)
    _, _, mlc, nbc = ridge_period(Ic["Y"], Ic["L"], Mc, FULL, allc)
    _, _, mls, nbs = ridge_period(Is["Y"], Is["L"], Ms, FULL, alls)
    K, lo, hi = pair_k(panel)
    dd = mlc - mls; db = dd[1:][np.isfinite(dd[1:])]
    got_l = [mlc[0]] + B.ci(mlc[1:]) + [mls[0]] + B.ci(mls[1:]) + [dd[0], float(np.percentile(db, lo)), float(np.percentile(db, hi))]
    P = pub["lag.corn_vs_soybean.l0_7.diff"]["value"]
    ref_l = ([pub["lag.corn.l0_7.weighted_mean_lag"]["value"]] + pub["lag.corn.l0_7.weighted_mean_lag.ci"]["value"]
             + [pub["lag.soybean.l0_7.weighted_mean_lag"]["value"]] + pub["lag.soybean.l0_7.weighted_mean_lag.ci"]["value"]
             + [P["diff"]] + P["ci"])
    out["reproduce"] = dict(gain_corn=dict(got=got_g, published=ref_g, max_abs_dev=maxdev(got_g, ref_g)),
                            lag_corn_soybean=dict(got=got_l, published=ref_l, max_abs_dev=maxdev(got_l, ref_l)),
                            n_blocks_full=[nbc, nbs])
    out["reproduce"]["pass_"] = bool(out["reproduce"]["gain_corn"]["max_abs_dev"] <= TOL and out["reproduce"]["lag_corn_soybean"]["max_abs_dev"] <= TOL
                                     and nbc == nbs == 15)
    planted = [got_g[0] + 1e-9] + got_g[1:]
    out["reproduce"]["plant_1e-9_refused"] = bool(maxdev(planted, ref_g) > TOL)
    R.log("reproduce " + json.dumps(out["reproduce"]))

    sub = {kk: (v[:60] if kk not in ("L",) else v[:, :60]) for kk, v in Ic.items()}
    a, b = gain_period(sub, HALVES["p1950_1985"], "corn"), gain_period(sub, HALVES["p1950_1985"], "corn")
    ss = seed("corn"); Ym = np.where(years(HALVES["p1950_1985"])[None, :], sub["Y"], np.nan)
    f1 = R.repair_permutation(Ym, sub["trend"], sub["X6"], sub["L"], ss)[0]; f2 = R.repair_permutation(Ym, sub["trend"], sub["X6"], sub["L"], ss)[0]
    out["seed"] = dict(repeat_identical=bool(np.array_equal(a, b, equal_nan=True)), reused_object_differs=bool(not np.array_equal(f1, f2, equal_nan=True)))
    R.log("seed " + json.dumps(out["seed"]))

    rng = np.random.default_rng(PLANT_SEED)
    Ysig, _ = R.synth(Ic["Y"], Ic["trend"], Ic["anom"], np.mean(Ic["L"], 0), PLANT_SHARE, rng)
    Ynoi, _ = R.synth(Ic["Y"], Ic["trend"], Ic["anom"], None, 0.0, rng)
    keep = floor_set(Ic["ok"], HALVES)
    plants = {}
    for sh in HALVES:
        Ys = np.where(years(HALVES[sh])[None, :], Ysig, Ynoi)
        for p in HALVES:
            sm, _ = summ_set(gain_period(Ic, HALVES[p], "corn", Ys), Mc, Ic["st"], keep)
            ok_ = R.pass_bench_even(sm["ci"]) if p == sh else R.pass_bench_noise(sm["ci"])
            plants[f"signal_{sh}.read_{p}"] = dict(sm, expect="gain" if p == sh else "none", pass_=bool(ok_))
            R.log(f"plant signal {sh} read {p}: {sm['mean']:.4f} {sm['ci']} pass={ok_}")
    out["plants_gain"] = plants

    out["full_record_on_halves_set"] = summ_set(dfull, Mc, Ic["st"], keep)[0]
    R.log("full record on the halves' set " + json.dumps(out["full_record_on_halves_set"]))

    e = years(HALVES["p1950_1985"])
    Yp = np.where(e[None, :], sub["Y"], sub["Y"] * 1.5 + 7.0)
    ks = floor_set(sub["ok"], HALVES); Msub = Mc[:200, :60]
    r0 = ridge_period(sub["Y"], sub["L"], Msub, HALVES["p1950_1985"], ks); r1 = ridge_period(Yp, sub["L"], Msub, HALVES["p1950_1985"], ks)
    out["mask"] = dict(gain_unchanged=bool(np.array_equal(a, gain_period(sub, HALVES["p1950_1985"], "corn", Yp), equal_nan=True)),
                       ridge_unchanged=bool(np.array_equal(r0[0], r1[0], equal_nan=True) and np.array_equal(r0[2], r1[2], equal_nan=True)),
                       fault_full_record_changes=bool(not np.array_equal(gain_period(sub, FULL, "corn"), gain_period(sub, FULL, "corn", Yp), equal_nan=True)))
    R.log("mask " + json.dumps(out["mask"]))

    YA, _ = R.synth(Ic["Y"], Ic["trend"], Ic["anom"], Ic["L"][PLANT_LAGS[0]], B.PLANT_R2, rng)
    YB, _ = R.synth(Ic["Y"], Ic["trend"], Ic["anom"], Ic["L"][PLANT_LAGS[1]], B.PLANT_R2, rng)
    Ys = np.where(years(HALVES["p1950_1985"])[None, :], YA, YB)
    rp = {}
    for p, lag in zip(HALVES, PLANT_LAGS):
        _, w, ml, nb = ridge_period(Ys, Ic["L"], Mc[:200], HALVES[p], keep)
        rp[p] = dict(planted_lag=lag, weights=w[0].tolist(), weighted_mean_lag=float(ml[0]), n_blocks=nb,
                     pass_=bool(int(np.argmax(w[0])) == lag and w[0, lag] >= 0.5))
        R.log(f"ridge plant {p}: lag {lag} weights {np.round(w[0], 3).tolist()} pass={rp[p]['pass_']}")
    out["plants_ridge"] = rp
    out["pass_"] = bool(out["reproduce"]["pass_"] and out["reproduce"]["plant_1e-9_refused"] and all(out["seed"].values())
                        and all(v["pass_"] for v in plants.values()) and all(out["mask"].values())
                        and all(v["pass_"] for v in rp.values()))
    save(out, "period_split_selftest.json"); R.log(f"selftest pass={out['pass_']}")
    return out["pass_"]

def pair_k(panel):
    elig, _ = B.eligible(panel)
    K = len(elig) * (len(elig) - 1) // 2
    return K, 100 * 0.05 / K / 2, 100 * (1 - 0.05 / K / 2)

def crop_run(crop, part):
    panel = B.load_panel(); U, cnt = draws(panel)
    I = inputs(panel, crop); M = B.mult(U, cnt, I["st"])
    per = HALVES if part == "halves" else SAT
    keep = floor_set(I["ok"], per)
    d = {p: gain_period(I, per[p], crop) for p in per}
    for p in per:
        R.log(f"{crop} {p}: gain done")
    if part == "halves":
        keep = keep & np.logical_and.reduce([np.isfinite(d[p]) for p in per])
    out = dict(crop=crop, part=part, ch1_work=WORK, min_years={p: MIN_YEARS[p] for p in per}, n_counties_crop=len(I["fips"]), gain={}, lag={})
    boot = {}
    for p in per:
        s, boot[p] = summ_set(d[p], M, I["st"], keep)
        s0, _ = summ_set(d[p], M, I["st"], np.ones(len(I["fips"]), bool))
        out["gain"][p] = dict(s, no_floor=s0, joint_years_median=float(np.median((I["ok"] & years(per[p])[None, :]).sum(1)[keep])))
        R.log(f"{crop} {p}: gain {s['mean']:.4f} {s['ci']} n={s['n']} states={s['n_states']}")
    if part == "halves":
        e, l = HALVES
        out["gain"]["late_minus_early"] = dict(diff=out["gain"][l]["mean"] - out["gain"][e]["mean"], ci=B.ci(boot[l] - boot[e]), n=out["gain"][l]["n"])
        ml = {}
        for p in per:
            coef, w, ml[p], nb = ridge_period(I["Y"], I["L"], M, per[p], keep)
            out["lag"][p] = dict(loadings=coef[0].tolist(), weights=w[0].tolist(), weighted_mean_lag=float(ml[p][0]), ci=B.ci(ml[p][1:]),
                                 n_blocks=nb, n=int(keep.sum()), draws=ml[p].tolist())
            R.log(f"{crop} {p}: lag {ml[p][0]:.4f} {out['lag'][p]['ci']}")
        dl = ml[l] - ml[e]
        out["lag"]["late_minus_early"] = dict(diff=float(dl[0]), ci=B.ci(dl[1:]))
    save(out, f"period_split_{crop}.json" if part == "halves" else f"period_split_{crop}_{part}.json")

def pairs():
    panel = B.load_panel()
    K, lo, hi = pair_k(panel)
    elig, _ = B.eligible(panel)
    have = [c for c in elig if os.path.exists(os.path.join(OUT, f"period_split_{c}.json"))]
    ml = {c: {p: np.array(json.load(open(os.path.join(OUT, f"period_split_{c}.json")))["lag"][p]["draws"], float) for p in HALVES} for c in have}
    out = dict(K=K, percentiles=[lo, hi], crops=have, pairs={})
    for i, a in enumerate(have):
        for b in have[i + 1:]:
            r = {}
            for p in HALVES:
                dd = ml[a][p] - ml[b][p]; db = dd[1:][np.isfinite(dd[1:])]
                iv = [float(np.percentile(db, lo)), float(np.percentile(db, hi))]
                r[p] = dict(diff=float(dd[0]), ci_bonferroni=iv, excludes_zero=bool(iv[0] > 0 or iv[1] < 0))
            e, l = HALVES
            ch = (ml[a][l] - ml[b][l]) - (ml[a][e] - ml[b][e])
            r["late_minus_early"] = dict(diff=float(ch[0]), ci=B.ci(ch[1:]))
            out["pairs"][f"{a}_vs_{b}"] = r
            R.log(f"pair {a}_vs_{b}: {json.dumps(r)}")
    save(out, "period_split_pairs.json")

GAIN = ("permutation-calibrated gain in blocked cross-validated R2 of the 6-month ESMI 0-7 cm over the best single 1-month value "
        "of the same six months chosen inside each training fold (skill_benchmark.repair_permutation, 200 within-county permutations "
        "of the anomaly years, the crop's seed of the reference test), computed on the years {per} alone: trend, training and test "
        "folds and permutations inside those years, the calendar five-year blocks restricted to them ({nf} folds, against 15 for the "
        "full record); cross-county mean over the {n} counties ({ns} states) holding at least {my} joint years in {sets}")

def keys(what):
    sel = json.load(open(os.path.join(OUT, "period_split_selftest.json")))
    assert sel["pass_"], "selftest has not passed"
    src = lambda f: f"results/statistics/{f}"
    k = {}
    if what == "pairs":
        d = json.load(open(os.path.join(OUT, "period_split_pairs.json")))
        v = d["pairs"]["corn_vs_soybean"]; f = "period_split_pairs.json"
        for p in HALVES:
            k[f"lag.corn_vs_soybean.l0_7.{p}.diff"] = dict(value=dict(diff=v[p]["diff"], ci=v[p]["ci_bonferroni"]), unit="months", n=None, source=src(f), line="period_split.py:pairs",
                definition=f"corn minus soybean weighted mean lag of the pooled ridge loadings of the six 1-month ESMI 0-7 cm values, both fitted on {LABEL[p]} alone over each crop's counties holding at least {MIN_YEARS[p]} joint years in each half (lag.<crop>.l0_7.weighted_mean_lag.{p}), with its Bonferroni-adjusted interval on the same 2,000 joint state-bootstrap draws (K = {d['K']}, as lag.corn_vs_soybean.l0_7.diff)")
        k["lag.corn_vs_soybean.l0_7.late_minus_early.diff"] = dict(value=dict(diff=v["late_minus_early"]["diff"], ci=v["late_minus_early"]["ci"]), unit="months", n=None, source=src(f), line="period_split.py:pairs",
            definition="change of the corn minus soybean weighted mean lag between the halves (1986-2021 minus 1950-1985, the counties of lag.<crop>.l0_7.weighted_mean_lag.p1950_1985 in both), with its 95% interval on the same 2,000 joint state-bootstrap draws (one pre-stated contrast, not Bonferroni-adjusted; the per-half intervals are)")
        return k
    crops, part = what.split(":")
    for c in crops.split(","):
        f = f"period_split_{c}.json" if part == "halves" else f"period_split_{c}_{part}.json"
        d = json.load(open(os.path.join(OUT, f)))
        assert d["part"] == part and d["crop"] == c
        per = HALVES if part == "halves" else SAT
        nf = {q: nblocks(per[q]) for q in per}
        sets = "each half (1950-1985 and 1986-2021; the same counties in both)" if part == "halves" else "1979-2021"
        P = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
        for p in per:
            g = d["gain"][p]
            k[f"{P}.{p}.mean"] = dict(value=g["mean"], unit="R2", n=g["n"], source=src(f), line="period_split.py:crop_run",
                definition=f"{c.replace('_', ' ')}: " + GAIN.format(per=LABEL[p], nf=nf[p], n=g["n"], ns=g["n_states"], my=MIN_YEARS[p], sets=sets))
            k[f"{P}.{p}.ci"] = dict(value=g["ci"], unit="R2", n=g["n"], source=src(f), line="period_split.py:crop_run",
                definition="95% joint state-bootstrap interval of that mean (2,000 draws, the draws of the reference test)")
        if part == "halves":
            g = d["gain"]["late_minus_early"]
            k[f"{P}.late_minus_early.diff"] = dict(value=g["diff"], unit="R2", n=g["n"], source=src(f), line="period_split.py:crop_run",
                definition=f"{c.replace('_', ' ')}: that gain on 1986-2021 minus that gain on 1950-1985, the same {g['n']} counties in both halves")
            k[f"{P}.late_minus_early.ci"] = dict(value=g["ci"], unit="R2", n=g["n"], source=src(f), line="period_split.py:crop_run",
                definition="95% interval of that difference on the same 2,000 joint state-bootstrap draws")
            Q = f"lag.{c}.l0_7.weighted_mean_lag"
            for p in per:
                v = d["lag"][p]
                k[f"{Q}.{p}"] = dict(value=v["weighted_mean_lag"], unit="months", n=v["n"], source=src(f), line="period_split.py:ridge_period",
                    definition=f"{c.replace('_', ' ')}: weighted mean lag (months before the crop month) of the pooled ridge distributed-lag loadings of the six 1-month ESMI 0-7 cm values (county_statistics.ridge_run), fitted on {LABEL[p]} alone over the {v['n']} counties holding at least {MIN_YEARS[p]} joint years in each half, nested cross-validation over the {v['n_blocks']} five-year blocks holding years of {LABEL[p]}")
                k[f"{Q}.{p}.ci"] = dict(value=v["ci"], unit="months", n=v["n"], source=src(f), line="period_split.py:ridge_period",
                    definition="95% joint state-bootstrap interval (2,000 draws), every replicate refitted with its own penalty")
            v = d["lag"]["late_minus_early"]
            k[f"{Q}.late_minus_early"] = dict(value=dict(diff=v["diff"], ci=v["ci"]), unit="months", n=d["lag"]["p1950_1985"]["n"], source=src(f), line="period_split.py:crop_run",
                definition=f"{c.replace('_', ' ')}: weighted mean lag on 1986-2021 minus that on 1950-1985 (same counties), with its 95% interval on the same 2,000 joint state-bootstrap draws")
    return k

def numbers(what, publish):
    k = keys(what)
    print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
    if publish:
        import publish_values
        publish_values.append(k)
        back = published_values()
        assert all(json.dumps(back[kk]["value"], sort_keys=True) == json.dumps(v["value"], sort_keys=True) for kk, v in k.items())
        print("appended", len(k), publish_values.PUBLISHED)

if __name__ == "__main__":
    R.log(f"period_split {' '.join(sys.argv[1:])} CH1_WORK={WORK}")
    st = sys.argv[1]
    if st == "selftest":
        sys.exit(0 if selftest() else 1)
    elif st == "crop":
        crop_run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "halves")
    elif st == "pairs":
        pairs()
    elif st == "numbers":
        numbers(sys.argv[2], "--publish" in sys.argv)
