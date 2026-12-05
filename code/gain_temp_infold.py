"""The temperature-residualized calibrated six-month gain (0-7 cm reference test) with the residualization fitted inside the folds.

gain_covariates.py stage temp residualizes each county's yield anomaly on detrended ERA5-Land 2 m air temperature (the w-month
mean ending at the evaluation month, w = 3 or 6) with one least-squares slope fitted on the county's full record, outside the
folds, so the slope sees the held-out years. Here the slope is fitted inside each blocked five-year training fold, on the
training years only:
  in the fold, the yield anomaly a is the yield minus its linear trend fitted on the training years (as cv_comparator does),
  zd is the temperature minus its linear trend fitted on the same training years, b = sum_tr(a zd) / sum_tr(zd^2), and the
  training and held-out anomalies both become a - b zd. This is the least-squares coefficient of yield on temperature with an
  intercept and a linear trend, fitted on the training years (Frisch-Waugh), so no held-out yield or temperature enters it.
The 6-month and best single 1-month models (lags 0 to 5) are then fitted and selected on the residualized training anomalies and
scored on the residualized held-out anomalies, exactly as in county_statistics.cv_comparator. Only the yield is residualized.
Permutation calibration: 200 permutations per county (the seed streams of layer_lag.py, one rng.permutation per county in the
order of skill_benchmark.permute_anomaly) of the yield anomaly about yield_trend and the temperature TOGETHER, the slope refitted
in every fold of every permutation. Permuting the pairs is the in-fold counterpart of the published null (which permutes the
full-record residual): with a full-record slope the two are identical, which gate 'record' checks.
One job per crop and window computes three arms on the same permutations:
  same_years  no residualization, county-years that have temperature (published .same_years)
  record      the published full-record residualization, applied to each observed and permuted data set (published t2m*_resid)
  infold      the residualization fitted inside the folds (new)
Cross-county means carry the 95% joint state-bootstrap interval of the same 2,000 draws (gain_covariates.setup).
Gates (selftest; run repeats 1 to 3 per crop): 1 the fold loop with no temperature equals cv_comparator exactly, and the
vectorized gain_fast (used for the 201 x 3 gains of every job) equals the fold loop within 1e-12 with and without temperature; 2 the pair permuter
moves the yield exactly as permute_anomaly; 3 record and same_years reproduce the published mean and ci (and their difference)
within 1e-12; 4 a planted temperature effect (kappa z added to every yield) leaves the in-fold gain unchanged (1e-9) while the
unresidualized gain changes (the refusal); 5 the in-fold slope of a fold does not move when its held-out yields change, while a
full-record slope does; 6 a planted 1e-8 shift in a published value is refused.
Usage: gain_temp_infold.py selftest | run | numbers [--publish]
Writes results/statistics/gain_temp_infold.json and gain_temp_infold.log beside it.
"""
import os as _os, sys as _sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, published_values
import json, os, sys, time
import multiprocessing as mp
import numpy as np
import county_statistics as B
import skill_benchmark as R
import further_analyses as F
import gain_covariates as G

OUT = os.path.join(B.RES, "statistics")
JSON = os.path.join(OUT, "gain_temp_infold.json")
LOG = os.path.join(OUT, "gain_temp_infold.log")
TOL, PLANT_TOL, KAPPA = 1e-12, 1e-9, 7.0
WORKERS = 4
ORDER = [(c, w) for c in ("corn", "soybean", "winter_wheat", "sorghum", "cotton") for w in (6, 3)]
ARMS = ("same_years", "record", "infold")
_J = {}

def log(m):
    s = time.strftime("%H:%M:%S") + " " + m
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")

def gain_folds(Yld, X6, L, z=None):
    tt = (B.YEARS - 1985.0)[None, :]
    ok = np.isfinite(Yld) & np.isfinite(X6) & np.isfinite(L).all(0)
    C = len(Yld)
    out = {k: [np.zeros(C), np.zeros(C)] for k in ("m6", "comp")}
    for test in B.fold_masks("block"):
        tr = ok & ~test[None, :]; te = ok & test[None, :]
        n = tr.sum(1); good = n >= B.CV_MIN_TRAIN
        st, stt = (tt * tr).sum(1), (tt * tt * tr).sum(1)
        sy, sty = np.where(tr, Yld, 0).sum(1), np.where(tr, Yld * tt, 0).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
        base = b0[:, None] + b1[:, None] * tt
        a = Yld - base
        if z is not None:
            a = infold_resid(a, z, tr, tt, n, st, stt)[0]

        def fit(X):
            ax = np.where(tr, a, 0); xx = np.where(tr, X, 0)
            sx, sa, sxx, sxa = xx.sum(1), ax.sum(1), (xx * xx).sum(1), (xx * ax).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                c1 = (n * sxa - sx * sa) / (n * sxx - sx * sx); c0 = (sa - c1 * sx) / n
            pa = c0[:, None] + c1[:, None] * X
            return pa, np.where(tr, (a - pa) ** 2, 0).sum(1)
        p6, _ = fit(X6)
        fits = [fit(L[k]) for k in range(B.LAGS)]
        tsse = np.stack([f[1] for f in fits])
        best = np.argmin(np.where(np.isfinite(tsse), tsse, np.inf), 0)
        pc = np.take_along_axis(np.stack([f[0] for f in fits]), best[None, :, None], 0)[0]
        m = te & good[:, None]
        for name, pa in (("m6", p6), ("comp", pc)):
            mm = m & np.isfinite(pa)
            out[name][0] += np.where(mm, (a - pa) ** 2, 0).sum(1); out[name][1] += np.where(mm, a ** 2, 0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = {k: np.where(v[1] > 0, 1 - v[0] / v[1], np.nan) for k, v in out.items()}
    return r2["m6"] - r2["comp"]

_FIDX = (B.YEARS - B.Y0) // B.BLOCK
_STARTS = np.arange(0, B.T, B.BLOCK)

def gain_fast(Yld, X6, L, z=None):
    t = (B.YEARS - 1985.0)[None, :]
    ok = np.isfinite(Yld) & np.isfinite(X6) & np.isfinite(L).all(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        Yc = np.where(ok, Yld - (np.where(ok, Yld, 0).sum(1) / ok.sum(1))[:, None], 0.0)
    O = ok.astype(float)

    def trn(P):
        b = np.add.reduceat(P, _STARTS, axis=1)
        return b.sum(1, keepdims=True) - b
    n, st, stt, sy, sty, syy = (trn(P) for P in (O, O * t, O * t * t, Yc, Yc * t, Yc * Yc))
    with np.errstate(invalid="ignore", divide="ignore"):
        b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
        k0, k1, k2 = b0, b1, np.zeros_like(b0)
        if z is not None:
            assert np.isfinite(z[ok]).all()
            zc = np.where(ok, z, 0.0)
            sz, stz, szz, syz = (trn(P) for P in (zc, zc * t, zc * zc, Yc * zc))
            g1 = (n * stz - st * sz) / (n * stt - st * st); g0 = (sz - g1 * st) / n
            saz = syz - g0 * sy - g1 * sty - b0 * sz - b1 * stz + b0 * g0 * n + (b0 * g1 + b1 * g0) * st + b1 * g1 * stt
            szd = szz - 2 * g0 * sz - 2 * g1 * stz + g0 * g0 * n + 2 * g0 * g1 * st + g1 * g1 * stt
            k2 = saz / szd; k0, k1 = b0 - k2 * g0, b1 - k2 * g1
        Sa = sy - k0 * n - k1 * st - (k2 * sz if z is not None else 0)
        Saa = syy + k0 * k0 * n + k1 * k1 * stt - 2 * k0 * sy - 2 * k1 * sty + 2 * k0 * k1 * st
        if z is not None:
            Saa = Saa + k2 * k2 * szz - 2 * k2 * syz + 2 * k0 * k2 * sz + 2 * k1 * k2 * stz
        F_ = _FIDX
        a = Yc - k0[:, F_] - k1[:, F_] * t - (k2[:, F_] * zc if z is not None else 0)

        def fit(X):
            Xc = np.where(ok, X, 0.0)
            sx, stx, sxx, syx = (trn(P) for P in (Xc, Xc * t, Xc * Xc, Yc * Xc))
            sax = syx - k0 * sx - k1 * stx - (k2 * trn(zc * Xc) if z is not None else 0)
            c1 = (n * sax - sx * Sa) / (n * sxx - sx * sx); c0 = (Sa - c1 * sx) / n
            tsse = Saa - 2 * c0 * Sa - 2 * c1 * sax + n * c0 * c0 + 2 * c0 * c1 * sx + c1 * c1 * sxx
            return c0, c1, tsse
        c06, c16, _ = fit(X6)
        fits = [fit(L[k]) for k in range(B.LAGS)]
        best = np.argmin(np.where(np.isfinite(np.stack([f[2] for f in fits])), np.stack([f[2] for f in fits]), np.inf), 0)
        c0b = np.take_along_axis(np.stack([f[0] for f in fits]), best[None], 0)[0]
        c1b = np.take_along_axis(np.stack([f[1] for f in fits]), best[None], 0)[0]
        Xb = np.take_along_axis(L, best[:, F_][None], 0)[0]
        m = ok & (n >= B.CV_MIN_TRAIN)[:, F_]
        r2 = []
        for pa in (c06[:, F_] + c16[:, F_] * X6, c0b[:, F_] + c1b[:, F_] * Xb):
            mm = m & np.isfinite(pa)
            sse, sst = np.where(mm, (a - pa) ** 2, 0).sum(1), np.where(mm, a ** 2, 0).sum(1)
            r2.append(np.where(sst > 0, 1 - sse / sst, np.nan))
    return r2[0] - r2[1]

def infold_resid(a, z, tr, tt, n, st, stt):
    sz, stz = np.where(tr, z, 0).sum(1), np.where(tr, z * tt, 0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        g1 = (n * stz - st * sz) / (n * stt - st * st); g0 = (sz - g1 * st) / n
        zd = z - (g0[:, None] + g1[:, None] * tt)
        b = np.where(tr, a * zd, 0).sum(1) / np.where(tr, zd * zd, 0).sum(1)
    return a - b[:, None] * zd, b

def resid_record(Y, trend, z):
    a = Y - trend; ok = np.isfinite(a) & np.isfinite(z); n = ok.sum(1)
    za, aa = np.where(ok, z, 0), np.where(ok, a, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        zb, ab = za.sum(1) / n, aa.sum(1) / n
        b = ((za - zb[:, None]) * (aa - ab[:, None]) * ok).sum(1) / (((za - zb[:, None]) ** 2) * ok).sum(1)
    res = np.where(ok, a - b[:, None] * (z - zb[:, None]), np.nan)
    return np.where(ok, trend + res, np.nan), b

def permute_pairs(Yld, trend, z, rng):
    Yp, zp = np.full_like(Yld, np.nan), np.full_like(z, np.nan)
    a = Yld - trend
    for i in range(len(Yld)):
        f = np.nonzero(np.isfinite(Yld[i]))[0]
        p = rng.permutation(len(f))
        Yp[i, f] = trend[i, f] + a[i, f][p]; zp[i, f] = z[i, f][p]
    return Yp, zp

def fast_gates(Y, trend, z, X6, L, tag):
    a6, ac, _ = B.cv_comparator(Y, X6, L, "block")
    out = {f"loop_equals_cv_comparator.{tag}": (bool(np.array_equal(gain_folds(Y, X6, L), a6 - ac, equal_nan=True)), None)}
    Yp, zp = permute_pairs(Y, trend, z, np.random.default_rng(5))
    for lab, (Yv, zv) in (("observed", (Y, z)), ("permuted", (Yp, zp))):
        for arm, zz in (("plain", None), ("infold", zv)):
            f, s = gain_fast(Yv, X6, L, zz), gain_folds(Yv, X6, L, zz)
            same_nan = bool(np.array_equal(np.isnan(f), np.isnan(s)))
            d = float(np.nanmax(np.abs(f - s)))
            out[f"fast_equals_loop.{tag}.{lab}.{arm}"] = (bool(same_nan and d <= TOL), d)
    return out

def arms(Y, trend, z, X6, L):
    return dict(same_years=gain_fast(Y, X6, L), record=gain_fast(resid_record(Y, trend, z)[0], X6, L),
                infold=gain_fast(Y, X6, L, z))

def _job(key):
    c, w = key
    Y, trend, z, X6, L = _J[key]
    S = G.SEEDS[c]; ss = np.random.SeedSequence(S.entropy, spawn_key=S.spawn_key)
    g = arms(Y, trend, z, X6, L)
    Gp = {k: [] for k in ARMS}
    for s in ss.spawn(R.BENCH_N_PERM):
        Yp, zp = permute_pairs(Y, trend, z, np.random.default_rng(s))
        for k, v in arms(Yp, trend, zp, X6, L).items():
            Gp[k].append(v)
    with np.errstate(invalid="ignore"):
        return key, {k: g[k] - np.nanmean(np.stack(Gp[k]), 0) for k in ARMS}

def inputs(c, w, panel, arrays):
    fips, st, A = arrays[c]
    evm = F.crop_month(c, fips)
    assert np.array_equal(evm, B.panel_eval(panel, c, fips), equal_nan=True), c
    Tm = G.climate("t2m_mean_C", fips)
    z = F.detrend(np.mean(np.stack([F.shift(Tm, evm, k) for k in range(w)]), 0))
    ok = np.isfinite(A["Yield"] - A["yield_trend"]) & np.isfinite(z)
    return np.where(ok, A["Yield"], np.nan), A["yield_trend"], z, A[f"{B.INDEX}_swvl1_m06__eval"], G.esmi_L(panel, c, fips)

def published_dev(pub, c, w, r):
    P = f"accum.{c}.l0_7.gain_m6_vs_benchmark.t2m{w}_resid"
    pairs = [(r["record"], P), (r["same_years"], P + ".same_years"), (r["record_minus_same_years"], P + ".minus_same_years")]
    return float(max(np.max(np.abs(np.subtract([s["mean"]] + s["ci"], [pub[k + ".mean"]["value"]] + pub[k + ".ci"]["value"])))
                     for s, k in pairs))

def summarize(c, D, M):
    r = {k: G.summ(D[k], M) for k in ARMS}
    for a, b in (("infold", "same_years"), ("infold", "record"), ("record", "same_years")):
        dd = D[a] - D[b]
        r[f"{a}_minus_{b}"] = dict(mean=float(np.nanmean(dd)), ci=B.ci(B.boot_mean(dd, M)), n=int(np.isfinite(dd).sum()))
    return r

def run_pool(jobs):
    _J.clear(); _J.update(jobs)
    with mp.get_context("fork").Pool(min(WORKERS, len(jobs))) as pool:
        for key, D in pool.imap_unordered(_job, list(jobs)):
            yield key, D

def stage_selftest():
    pub = published_values(); panel, arrays, U, cnt = G.setup()
    log(f"selftest start; CH1_WORK={WORK}")
    Y, trend, z, X6, L = inputs("corn", 6, panel, arrays)
    g = {}

    a6, ac, _ = B.cv_comparator(Y, X6, L, "block"); g["loop_equals_cv_comparator"] = bool(np.array_equal(gain_folds(Y, X6, L), a6 - ac, equal_nan=True))

    s = np.random.SeedSequence(11).spawn(3)
    g["permuter_equals_permute_anomaly"] = all(np.array_equal(permute_pairs(Y, trend, z, np.random.default_rng(x))[0],
                                                              R.permute_anomaly(Y, trend, np.random.default_rng(x)), equal_nan=True) for x in s)

    g.update(fast_gates(Y, trend, z, X6, L, "corn.t2m6"))
    Yk = Y + KAPPA * z
    d_in = float(np.nanmax(np.abs(gain_fast(Yk, X6, L, z) - gain_fast(Y, X6, L, z))))
    d_no = float(np.nanmax(np.abs(gain_fast(Yk, X6, L) - gain_fast(Y, X6, L))))
    g["plant_removed_infold"] = (d_in <= PLANT_TOL, d_in); g["plant_refused_without_resid"] = (d_no > 1e-3, d_no)

    tt = (B.YEARS - 1985.0)[None, :]; test = B.fold_masks("block")[0]
    ok = np.isfinite(Y) & np.isfinite(X6) & np.isfinite(L).all(0); tr = ok & ~test[None, :]
    Yh = np.where(test[None, :], Y * 3 + 50, Y)

    @np.errstate(all="ignore")
    def fold0_slope(Yv):
        n = tr.sum(1); st, stt = (tt * tr).sum(1), (tt * tt * tr).sum(1)
        sy, sty = np.where(tr, Yv, 0).sum(1), np.where(tr, Yv * tt, 0).sum(1)
        b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
        return infold_resid(Yv - (b0[:, None] + b1[:, None] * tt), z, tr, tt, n, st, stt)[1]
    g["infold_slope_blind_to_heldout"] = bool(np.array_equal(fold0_slope(Y), fold0_slope(Yh), equal_nan=True))
    with np.errstate(all="ignore"):
        g["record_slope_sees_heldout"] = bool(not np.allclose(resid_record(Y, trend, z)[1], resid_record(Yh, trend, z)[1], equal_nan=True))
    log("selftest cheap gates " + json.dumps(g))

    jobs = {("corn", w): inputs("corn", w, panel, arrays) for w in (6, 3)}
    M = B.mult(U, cnt, arrays["corn"][1]); res = {}
    for key, D in run_pool(jobs):
        res[key] = r = summarize("corn", D, M); dev = published_dev(pub, "corn", key[1], r)
        g[f"published.corn.t2m{key[1]}"] = (dev <= TOL, dev)
        log(f"selftest corn t2m{key[1]}: record {r['record']['mean']!r} same_years {r['same_years']['mean']!r} infold {r['infold']['mean']!r} dev {dev:.3g}")
    k = "accum.corn.l0_7.gain_m6_vs_benchmark.t2m6_resid.mean"; pub[k] = dict(pub[k], value=pub[k]["value"] + 1e-8)
    dev = published_dev(pub, "corn", 6, res[("corn", 6)])
    g["planted_1e-8_shift_refused"] = (not dev <= TOL, dev)
    ok_all = all((v[0] if isinstance(v, tuple) else v) for v in g.values())
    log("selftest " + ("PASS " if ok_all else "FAIL ") + json.dumps(g))
    assert ok_all, g
    return g

def stage_run():
    pub = published_values(); panel, arrays, U, cnt = G.setup()
    log(f"run start; CH1_WORK={WORK}; workers={WORKERS}")
    out = dict(item="six-month gain on yields residualized on 2 m air temperature with the slope fitted inside the training folds",
               design=__doc__.split("Usage:")[0].strip(), gate={}, crops={}, complete=False)
    jobs = {}
    for c, w in ORDER:
        jobs[(c, w)] = J = inputs(c, w, panel, arrays)
        out["gate"].update(fast_gates(*J, f"{c}.t2m{w}"))
        out["crops"].setdefault(c, {})[f"t{w}"] = dict(county_years_with_temperature=int(np.isfinite(J[0]).sum()))
    assert all(v[0] for v in out["gate"].values()), out["gate"]
    for (c, w), D in run_pool(jobs):
        r = summarize(c, D, B.mult(U, cnt, arrays[c][1]))
        dev = published_dev(pub, c, w, r); out["gate"][f"published.{c}.t2m{w}"] = (bool(dev <= TOL), dev)
        out["crops"][c][f"t{w}"].update(r)
        out["complete"] = len([k for k in out["gate"] if k.startswith("published.")]) == len(ORDER)
        out["pass_"] = all(v[0] for v in out["gate"].values())
        R.save(out, "statistics", "gain_temp_infold.json")
        log(f"{c} t2m{w}: dev {dev:.3g} " + json.dumps({k: [v["mean"], v["ci"]] for k, v in r.items()}))
    assert out["pass_"], out["gate"]
    log("run complete, pass")

DEF = ("permutation-calibrated gain in blocked cross-validated R2 of the 6-month value over the best single 1-month value of the "
       "same six months chosen inside each training fold, cross-county mean (200 permutations, five-year blocked folds), ESMI 0-7 cm")

def keys():
    d = json.load(open(JSON)); assert d["pass_"] and d["complete"]
    src, ln = "results/statistics/gain_temp_infold.json", "gain_temp_infold.py:stage_run"
    k = {}

    def put(key, s, df):
        k[key + ".mean"] = dict(value=s["mean"], definition=df, n=s["n"], source=src, line=ln, unit="R2")
        k[key + ".ci"] = dict(value=s["ci"], definition="95% joint state-bootstrap interval (2,000 draws) of " + key + ".mean", n=s["n"], source=src, line=ln, unit="R2")
    for c, rr in d["crops"].items():
        cc = c.replace("_", " ")
        for w in (3, 6):
            r = rr[f"t{w}"]; P = f"accum.{c}.l0_7.gain_m6_vs_benchmark.t2m{w}_resid_infold"
            tmp = f"the {w}-month mean 2 m air temperature ending at the evaluation month (ERA5-Land)"
            put(P, r["infold"], f"{cc}: {DEF}, yield anomalies residualized on {tmp} inside each training fold: in each fold the slope of the "
                f"training-year yield anomaly (yield minus its linear trend on the training years) on the temperature (minus its linear trend on "
                f"the training years) is fitted by least squares on the training years only, and the training and held-out anomalies are both "
                f"residualized with it before the models are fitted, selected and scored; calibration permutes each county's yield anomaly and "
                f"temperature together and refits the slope in every fold of every permutation; county-years that have that temperature")
            put(P + ".minus_same_years", r["infold_minus_same_years"], f"{cc}: in-fold residualized minus unresidualized gain per county "
                f"(temperature {w}-month window), on the same county-years and permutations, cross-county mean")
            put(P + ".minus_full_record", r["infold_minus_record"], f"{cc}: in-fold residualized minus full-record residualized gain "
                f"(accum.{c}.l0_7.gain_m6_vs_benchmark.t2m{w}_resid) per county, on the same county-years and permutations, cross-county mean")
    return k

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "selftest":
        stage_selftest()
    elif st == "run":
        stage_run()
    elif st == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            publish_values.append({kk: {f: v[f] for f in ("value", "unit", "n", "definition", "source")} for kk, v in k.items()})
            print("appended", len(k))
