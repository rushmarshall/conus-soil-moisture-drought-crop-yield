
"""The single-month benchmark of cross-validated skill with its permutation calibration, the leakage control, the recount of drought classes and the reading of the timing pairs.
Stages, in order: selftest, plants_bench, plants_leakage, real_bench, recount, reading_timing.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import county_statistics as B
import drought_diagnostics as BD

BENCH_N_PERM, BENCH_SHARE, BENCH_SPRING_LAG, BENCH_CROP = 200, 0.05, B.PLANT_SPRING_LAG, "corn"
BENCH_SEED = B.SEED + 63
SEL, SCORE = (1950, 1985), (1986, 2021)
BENCH_ORDER = ("permutation", "split")
def pass_bench_noise(ci): return ci[0] <= 0 <= ci[1]
def pass_bench_spring(ci): return not (ci[0] > 0)
def pass_bench_even(ci): return ci[0] > 0
def pass_bench(p): return bool(pass_bench_noise(p["noise"]) and pass_bench_spring(p["spring"]) and pass_bench_even(p["even"]))
def bench_excess(ci): return ci[0] > 0

LEAKAGE_SHARE, LEAKAGE_QUAD_SD, LEAKAGE_BREAK_SD, LEAKAGE_BREAK_YEAR = B.PLANT_R2, 1.0, 0.5, 1985
LEAKAGE_N_FOLDBOOT, LEAKAGE_SEED = 2000, B.SEED + 64
def pass_leakage(infl, ci): return bool(ci[0] > 0 and B.leak_flag(infl))

RECOUNT_YEAR, RECOUNT_PLANT_W, RECOUNT_PLANT_X = 2012, 1.01, 1e-3
def pass_recount(diff): return bool(BD.pass_recount(diff))

TIMING_SERIES = (B.INDEX, "swvl1", "m03", "eval")
def timing_reading(excl, a_ok, b_ok):
    return "supported" if excl and a_ok and b_ok else ("descriptive" if excl else "interval includes zero")

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
YEARS, T = B.YEARS, B.T

def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)

def save(obj, sub, name):
    os.makedirs(os.path.join(RES, sub), exist_ok=True)
    with open(os.path.join(RES, sub, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

def permute_anomaly(Yld, trend, rng):
    out = np.full_like(Yld, np.nan)
    a = Yld - trend
    for i in range(len(Yld)):
        f = np.nonzero(np.isfinite(Yld[i]))[0]
        out[i, f] = trend[i, f] + a[i, f][rng.permutation(len(f))]
    return out

def gain_b(Yld, X6, L):
    a6, ac, _ = B.cv_comparator(Yld, X6, L, "block")
    return a6 - ac

def repair_permutation(Yld, trend, X6, L, seed):
    g = gain_b(Yld, X6, L)
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    rngs = [np.random.default_rng(s) for s in ss.spawn(BENCH_N_PERM)]
    G = np.stack([gain_b(permute_anomaly(Yld, trend, r), X6, L) for r in rngs])
    with np.errstate(invalid="ignore"):
        d = g - np.nanmean(G, 0)
    return d, g, G

def split_select(Yld, X6, L):
    ok = np.isfinite(Yld) & np.isfinite(X6) & np.isfinite(L).all(0)
    sel = ok & ((YEARS >= SEL[0]) & (YEARS <= SEL[1]))[None, :]
    tt = (YEARS - 1985.0)[None, :]
    n = sel.sum(1)
    st, stt = (tt * sel).sum(1), (tt * tt * sel).sum(1)
    sy, sty = np.where(sel, Yld, 0).sum(1), np.where(sel, Yld * tt, 0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
    a = Yld - (b0[:, None] + b1[:, None] * tt)
    sse = []
    for k in range(B.LAGS):
        ax = np.where(sel, a, 0); xx = np.where(sel, L[k], 0)
        sx, sa, sxx, sxa = xx.sum(1), ax.sum(1), (xx * xx).sum(1), (xx * ax).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            c1 = (n * sxa - sx * sa) / (n * sxx - sx * sx); c0 = (sa - c1 * sx) / n
        sse.append(np.where(sel, (a - c0[:, None] - c1[:, None] * L[k]) ** 2, 0).sum(1))
    sse = np.stack(sse)
    best = np.argmin(np.where(np.isfinite(sse), sse, np.inf), 0)
    return np.where(n >= B.CV_MIN_TRAIN, best, -1), ok

def repair_split(Yld, X6, L):
    best, ok = split_select(Yld, X6, L)
    sc = ok & ((YEARS >= SCORE[0]) & (YEARS <= SCORE[1]))[None, :] & (best >= 0)[:, None]
    Lb = np.take_along_axis(L, np.clip(best, 0, None)[None, :, None], 0)[0]
    Ys, X6s, Lbs = (np.where(sc, v, np.nan) for v in (Yld, X6, Lb))
    r6, _ = B.cv_simple(Ys, X6s, "block"); rc, _ = B.cv_simple(Ys, Lbs, "block")
    g = r6 - rc
    g[best < 0] = np.nan
    return g, best

def cv_folds(Yld, X, target=None, trend=None, contaminate=False):
    tt = (YEARS - 1985.0)[None, :]
    ok = np.isfinite(Yld) & np.isfinite(X)
    SSE, SST = [], []
    for test in B.fold_masks("block"):
        te = ok & test[None, :]; tr = ok if contaminate else ok & ~test[None, :]   # contaminate: the test years also enter training
        n = tr.sum(1); good = n >= B.CV_MIN_TRAIN
        if target is None:
            st, stt = (tt * tr).sum(1), (tt * tt * tr).sum(1)
            sy, sty = np.where(tr, Yld, 0).sum(1), np.where(tr, Yld * tt, 0).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
            a = Yld - (b0[:, None] + b1[:, None] * tt)
        else:
            a = target
        ax = np.where(tr, a, 0); xx = np.where(tr, X, 0)
        sx, sa, sxx, sxa = xx.sum(1), ax.sum(1), (xx * xx).sum(1), (xx * ax).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            c1 = (n * sxa - sx * sa) / (n * sxx - sx * sx); c0 = (sa - c1 * sx) / n
        pa = c0[:, None] + c1[:, None] * X
        m = te & good[:, None] & np.isfinite(pa) & np.isfinite(a)
        SSE.append(np.where(m, (a - pa) ** 2, 0).sum(1)); SST.append(np.where(m, a ** 2, 0).sum(1))
    return np.stack(SSE, 1), np.stack(SST, 1)

def r2_from(SSE, SST):
    s, t = SSE.sum(-1), SST.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(t > 0, 1 - s / t, np.nan)

def all_year(Ys):
    tr = np.full_like(Ys, np.nan); an = np.full_like(Ys, np.nan); tt = YEARS - 1985.0
    for i in range(len(Ys)):
        f = np.isfinite(Ys[i])
        if f.sum() >= 2:
            b = np.polyfit(tt[f], Ys[i, f], 1); tr[i, f] = np.polyval(b, tt[f]); an[i, f] = Ys[i, f] - tr[i, f]
    return an, tr

def synth(Yld, trend, anom, signal, share, rng):
    sd = np.nanstd(anom, 1, keepdims=True)
    e = rng.standard_normal(Yld.shape)
    z = np.zeros_like(Yld) if signal is None else (signal - np.nanmean(signal, 1, keepdims=True)) / np.nanstd(signal, 1, keepdims=True)
    out = trend + sd * (np.sqrt(share) * z + np.sqrt(1 - share) * e)
    return np.where(np.isfinite(Yld), out, np.nan), sd

def corn_inputs():
    panel = B.load_panel()
    fips, st, A = B.crop_arrays(panel, BENCH_CROP, ["Yield", "yield_trend", "yield_anomaly", "eval_month", f"{B.INDEX}_swvl1_m06__eval"])
    evm = np.nanmax(A["eval_month"], 1)
    L = B.lag_stack(B.monthly_arrays(BENCH_CROP, fips, [f"{B.INDEX}_swvl1_m01"])[f"{B.INDEX}_swvl1_m01"], evm)
    U, cnt = B.state_draws([set(st)])
    return fips, st, A, L, B.mult(U, cnt, st)

def summ(d, M):
    f = np.isfinite(d)
    return dict(mean=float(np.mean(d[f])), ci=B.ci(B.boot_mean(d, M)), n=int(f.sum()))

def stage_selftest():
    rng = np.random.default_rng(5)
    C = 200
    tt = YEARS - 1985.0
    L = rng.standard_normal((B.LAGS, C, T)); X6 = L.mean(0)
    Y = 50 + 0.7 * tt[None] + 3 * L[2] + rng.standard_normal((C, T)); Y[:5, :10] = np.nan
    trend = 50 + 0.7 * tt[None] + np.zeros((C, T))
    P = permute_anomaly(Y, trend, np.random.default_rng(1))
    multiset = all(np.allclose(np.sort((P - trend)[i][np.isfinite(P[i])]), np.sort((Y - trend)[i][np.isfinite(Y[i])])) for i in range(C))
    nan_kept = bool((np.isfinite(P) == np.isfinite(Y)).all())
    best, _ = split_select(Y, X6, L)
    picks_lag2 = float((best == 2).mean())
    SSE, SST = cv_folds(Y, X6)
    same_in = float(np.nanmax(np.abs(r2_from(SSE, SST) - B.cv_simple(Y, X6, "block")[0])))
    an, tr = all_year(Y)
    SSEa, SSTa = cv_folds(Y, X6, target=an, trend=tr)
    same_all = float(np.nanmax(np.abs(r2_from(SSEa, SSTa) - B.cv_simple(Y, X6, "block", target=an, trend=tr)[0])))
    out = dict(permutation_multiset=bool(multiset), permutation_nan_kept=nan_kept, split_picks_planted_lag=picks_lag2,
               cv_folds_in_fold_max_diff=same_in, cv_folds_all_year_max_diff=same_all)
    out["pass"] = bool(multiset and nan_kept and picks_lag2 > 0.95 and same_in < 1e-12 and same_all < 1e-12)
    save(out, "statistics", "repairs_selftest.json"); log(json.dumps(out))
    if not out["pass"]:
        sys.exit(1)

def stage_plants_bench():
    fips, st, A, L, M = corn_inputs()
    X6 = A[f"{B.INDEX}_swvl1_m06__eval"]
    rng = np.random.default_rng(BENCH_SEED)
    sig = dict(noise=(None, 0.0), spring=(L[BENCH_SPRING_LAG], BENCH_SHARE), even=(np.mean(L, 0), BENCH_SHARE))
    perm_seeds = dict(zip(sig, np.random.SeedSequence(BENCH_SEED).spawn(len(sig))))
    out = dict(permutation={}, split={})
    for name, (s, share) in sig.items():
        Ys, _ = synth(A["Yield"], A["yield_trend"], A["yield_anomaly"], s, share, rng)
        d, g, G = repair_permutation(Ys, A["yield_trend"], X6, L, perm_seeds[name])
        out["permutation"][name] = dict(summ(d, M), raw_gain_mean=float(np.nanmean(g)), perm_gain_mean=float(np.nanmean(G)))
        gs, best = repair_split(Ys, X6, L)
        out["split"][name] = dict(summ(gs, M), lag_share=[float((best == k).mean()) for k in range(B.LAGS)], n_no_selection=int((best < 0).sum()))
        log(f"plants_bench {name}: permutation {out['permutation'][name]['mean']:.4f} {out['permutation'][name]['ci']}; split {out['split'][name]['mean']:.4f} {out['split'][name]['ci']}")
    for rep in BENCH_ORDER:
        out[rep]["pass"] = pass_bench({k: out[rep][k]["ci"] for k in sig})
    out["used"] = next((r for r in BENCH_ORDER if out[r]["pass"]), None)
    out["withdrawn"] = out["used"] is None
    save(out, "statistics", "bench_plants.json"); log(json.dumps(dict(permutation=out["permutation"]["pass"], split=out["split"]["pass"], used=out["used"])))

def stage_plants_leakage():
    fips, st, A, L, M = corn_inputs()
    X = A[f"{B.INDEX}_swvl1_m06__eval"]
    rng = np.random.default_rng(LEAKAGE_SEED)
    Ys0, sd = synth(A["Yield"], A["yield_trend"], A["yield_anomaly"], np.mean(L, 0), LEAKAGE_SHARE, rng)
    Ct = LEAKAGE_QUAD_SD * ((YEARS - 1985.5) / 35.5) ** 2 + LEAKAGE_BREAK_SD * (YEARS >= LEAKAGE_BREAK_YEAR)
    Ys1 = np.where(np.isfinite(Ys0), Ys0 + sd * Ct[None, :], np.nan)
    draws = np.random.default_rng(LEAKAGE_SEED + 1).integers(0, len(B.fold_masks("block")), size=(LEAKAGE_N_FOLDBOOT, len(B.fold_masks("block"))))
    W = np.zeros((LEAKAGE_N_FOLDBOOT, draws.shape[1]))
    np.add.at(W, (np.repeat(np.arange(LEAKAGE_N_FOLDBOOT), draws.shape[1]), draws.ravel()), 1)
    res = {}
    for name, Ys in (("plant", Ys1), ("control", Ys0)):
        Si, Ti = cv_folds(Ys, X); an, tr = all_year(Ys); Sa, Ta = cv_folds(Ys, X, target=an, trend=tr)
        ri, ra = r2_from(Si, Ti), r2_from(Sa, Ta)
        chk = max(float(np.nanmax(np.abs(ri - B.cv_simple(Ys, X, "block")[0]))),
                  float(np.nanmax(np.abs(ra - B.cv_simple(Ys, X, "block", target=an, trend=tr)[0]))))
        f = np.isfinite(ri) & np.isfinite(ra)
        with np.errstate(invalid="ignore", divide="ignore"):
            bi = np.where(Ti[f] @ W.T > 0, 1 - (Si[f] @ W.T) / (Ti[f] @ W.T), np.nan)
            ba = np.where(Ta[f] @ W.T > 0, 1 - (Sa[f] @ W.T) / (Ta[f] @ W.T), np.nan)
        bd = np.nanmean(ba - bi, 0)
        res[name] = dict(cvr2_in_fold=float(ri[f].mean()), cvr2_all_year=float(ra[f].mean()), inflation=float((ra[f] - ri[f]).mean()),
                         ci_fold_bootstrap=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], n_counties=int(f.sum()),
                         flagged=B.leak_flag(float((ra[f] - ri[f]).mean())), cv_folds_equals_cv_simple_max_diff=chk,
                         per_fold_mean_sst_in_fold=Ti[f].mean(0).tolist(), per_fold_mean_sst_all_year=Ta[f].mean(0).tolist())
        assert chk < 1e-12
        log(f"plants_leakage {name}: {json.dumps({k: v for k, v in res[name].items() if not k.startswith('per_fold')})}")
    res["curve_sd"] = dict(quad=LEAKAGE_QUAD_SD, brk=LEAKAGE_BREAK_SD, break_year=LEAKAGE_BREAK_YEAR, share=LEAKAGE_SHARE)
    # A trend fitted on all years lowers the skill of this design, so the two variants above measure that choice and do not
    # detect leakage. The control does: the test years of every fold are added to its training years, on the real yields.
    (Sc, Tc), (Sl, Tl) = cv_folds(A["Yield"], X), cv_folds(A["Yield"], X, contaminate=True)
    rc, rl = r2_from(Sc, Tc), r2_from(Sl, Tl); f = np.isfinite(rc) & np.isfinite(rl)
    with np.errstate(invalid="ignore", divide="ignore"):
        bd = np.nanmean((1 - (Sl[f] @ W.T) / (Tl[f] @ W.T)) - (1 - (Sc[f] @ W.T) / (Tc[f] @ W.T)), 0)
    infl, ci = float((rl[f] - rc[f]).mean()), [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]
    res["contaminated"] = dict(cvr2_clean=float(rc[f].mean()), cvr2_contaminated=float(rl[f].mean()), inflation=infl, ci_fold_bootstrap=ci, n_counties=int(f.sum()))
    res["pass"] = pass_leakage(infl, ci)
    save(res, "statistics", "leakage_plant.json"); log(f"plants_leakage contaminated: {json.dumps(res['contaminated'])} pass={res['pass']}")

def stage_real_bench():
    import pandas as pd
    pl = json.load(open(os.path.join(RES, "statistics", "bench_plants.json")))
    run = [r for r in BENCH_ORDER if pl[r]["pass"]]
    out = dict(used=pl["used"], run=run, crops={})
    if not run:
        out["withdrawn"] = True
        save(out, "statistics", "bench_real.json"); log("real_bench: neither repair passed its plants; test (b) withdrawn"); return
    panel = B.load_panel()
    elig, nst = B.eligible(panel)
    arrays, statesets = {}, []
    for c in B.CROPS:
        fips, st, A = B.crop_arrays(panel, c, ["Yield", "yield_trend", "eval_month", f"{B.INDEX}_swvl1_m06__eval"])
        arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = B.state_draws(statesets)
    seeds = dict(zip(B.CROPS, np.random.SeedSequence(BENCH_SEED + 1000).spawn(len(B.CROPS))))
    for c in B.CROPS:
        fips, st, A = arrays[c]
        M = B.mult(U, cnt, st)
        evm = B.panel_eval(panel, c, fips)
        L = B.lag_stack(B.monthly_arrays(c, fips, [f"{B.INDEX}_swvl1_m01"])[f"{B.INDEX}_swvl1_m01"], evm)
        X6 = A[f"{B.INDEX}_swvl1_m06__eval"]
        out["crops"][c] = dict(eligible=c in elig, n_states=nst[c])
        if "permutation" in run:
            d, g, G = repair_permutation(A["Yield"], A["yield_trend"], X6, L, seeds[c])
            s = summ(d, M); s["excess"] = bench_excess(s["ci"])
            out["crops"][c]["permutation"] = dict(s, raw_gain_mean=float(np.nanmean(g)), perm_gain_mean=float(np.nanmean(G)))
        if "split" in run:
            gs, best = repair_split(A["Yield"], X6, L)
            s = summ(gs, M); s["excess"] = bench_excess(s["ci"])
            out["crops"][c]["split"] = dict(s, lag_share=[float((best == k).mean()) for k in range(B.LAGS)])
        log(f"real_bench {c}: {json.dumps(out['crops'][c])}")
    save(out, "statistics", "bench_real.json")

def stage_recount():
    import pandas as pd, xarray as xr
    D = B.DATA
    t = (RECOUNT_YEAR - 1950) * 12 + 7
    rd = lambda fn: xr.open_dataset(os.path.join(D, fn), decode_times=False)["index"].isel(time=t).transpose("lat", "lon").values.astype(np.float32).astype(np.float64).ravel()
    s1, s6 = rd(B.INDEX_GRID.format(L="swvl1", w=1)), rd(B.INDEX_GRID.format(L="swvl1", w=6))
    dom = BD.BP.read_domain(os.path.join(D, BD.BP.MASK))
    F = np.load(os.path.join(D, "cropfrac_0p1_1950_2021.npz"))["frac"]
    w = np.where(dom, F.mean(1).sum(0), 0.0)
    assert w.dtype == np.float32
    ok = np.isfinite(s1) & np.isfinite(s6)
    fl = (s1 < s6 - 0.5) & (s1 < BD.DROUGHT)
    pe = (s6 < s1 - 0.5) & (s6 < BD.DROUGHT) & ~fl
    ba = (np.abs(s1 - s6) < 0.5) & ((s1 < BD.DROUGHT) | (s6 < BD.DROUGHT)) & ~fl & ~pe
    cls = dict(normal=ok & ~(fl | pe | ba), flash=fl & ok, persistent=pe & ok, balanced=ba & ok)
    cols = np.nonzero(dom)[0]
    def shares(wv):
        wc = wv[cols]; den = (ok[cols] * wc).sum()
        return {k: float(np.float32(100) * (m[cols] * wc).sum() / den) for k, m in cls.items()}
    built = dict(zip(BD.CLASSES, json.load(open(os.path.join(RES, "diagnostics", f"flash_per_year_{B.INDEX}.json")))["aug"][RECOUNT_YEAR - BD.Y0]))
    mine = shares(w)
    diff = max(abs(mine[k] - built[k]) for k in BD.CLASSES)
    wp = w.copy(); wp[np.nonzero(cls["persistent"] & (w > 0))[0][0]] *= np.float32(RECOUNT_PLANT_W)
    diff_pl = max(abs(shares(wp)[k] - built[k]) for k in BD.CLASSES)

    p = B.load_panel()[["FIPS", "crop", "year", "crop_area_km2"]]
    p = p[p.crop == "corn"]
    cal = pd.read_csv(os.path.join(RES, "panel", "crop_month_by_county.csv"))
    cal = cal[cal.crop == "corn"][["FIPS", "eval_month"]].astype({"eval_month": float})
    import pyarrow.parquet as pq
    mi = pq.read_table(os.path.join(D, "county_index_monthly_r2.parquet"), columns=["FIPS", "crop", "year", "month", f"{B.INDEX}_swvl1_m03"],
                       filters=[("crop", "=", "corn")]).to_pandas()
    q = p.merge(cal, on="FIPS", how="left", sort=False)
    q = q.merge(mi.assign(eval_month_i=mi.month.astype(float)).drop(columns="month"), left_on=["FIPS", "crop", "year", "eval_month"], right_on=["FIPS", "crop", "year", "eval_month_i"], how="left", sort=False)
    assert len(q) == len(p) and (q[["FIPS", "year"]].values == p[["FIPS", "year"]].values).all()
    q = q[q[f"{B.INDEX}_swvl1_m03"].notna() & (q.crop_area_km2 > 0) & (q.year >= BD.Y0) & (q.year <= BD.Y1)]
    def nat(df):
        return df.groupby("year").apply(lambda d: np.average(d[f"{B.INDEX}_swvl1_m03"].values.astype(np.float32), weights=d.crop_area_km2.values.astype(np.float32)), include_groups=False)
    g = nat(q)
    bv = pd.read_csv(os.path.join(RES, "diagnostics", f"national_corn_{B.INDEX}_m03_eval_by_year.csv"), index_col=0).iloc[:, 0]
    ndiff = float((g.astype(float) - bv.reindex(g.index)).abs().max())
    q2 = q.copy(); q2.iloc[0, q2.columns.get_loc(f"{B.INDEX}_swvl1_m03")] += RECOUNT_PLANT_X
    ndiff_pl = float((nat(q2).astype(float) - bv.reindex(g.index)).abs().max())
    out = dict(year=RECOUNT_YEAR, recount=mine, built=built, max_abs_diff=diff, pass_shares=pass_recount(diff),
               planted_weight_diff=diff_pl, plant_weight_fires=not pass_recount(diff_pl),
               national_max_abs_diff=ndiff, pass_national=pass_recount(ndiff), planted_value_diff=ndiff_pl, plant_value_fires=not pass_recount(ndiff_pl),
               n_years=int(len(g)), n_county_years=int(len(q)), weight_dtype=str(w.dtype))
    out["pass"] = bool(out["pass_shares"] and out["pass_national"] and out["plant_weight_fires"] and out["plant_value_fires"])
    save(out, "diagnostics", "recount.json"); log(json.dumps(out))

def stage_reading_timing():
    import pandas as pd
    sm = pd.read_csv(os.path.join(RES, "statistics", "coupling_summary.csv"))
    m, L, ts, mo = TIMING_SERIES
    cpl = {}
    for _, r in sm[(sm.method == m) & (sm.layer == L) & (sm.ts == ts) & (sm.month == mo)].iterrows():
        cpl[r.crop] = dict(mean_r=float(r.mean_r), ci=[float(r.mean_r_ci_lo), float(r.mean_r_ci_hi)], excludes_zero=bool(r.mean_r_ci_lo > 0 or r.mean_r_ci_hi < 0))
    cv = json.load(open(os.path.join(RES, "statistics", "cv.json")))
    pairs = {}
    for k, v in cv["lag_pairs"]["pairs"].items():
        a, b = next((a, k[len(a) + 4:]) for a in B.CROPS if k.startswith(a + "_vs_"))
        pairs[k] = dict(excludes_zero=v["excludes_zero"], crop_a_coupled=cpl[a]["excludes_zero"], crop_b_coupled=cpl[b]["excludes_zero"],
                        reading=timing_reading(v["excludes_zero"], cpl[a]["excludes_zero"], cpl[b]["excludes_zero"]))
    out = dict(series=TIMING_SERIES, coupling=cpl, pairs=pairs, post_hoc=True,
               supported=[k for k, v in pairs.items() if v["reading"] == "supported"], descriptive=[k for k, v in pairs.items() if v["reading"] == "descriptive"])
    save(out, "statistics", "timing_timing_reading.json"); log(json.dumps(dict(supported=out["supported"], descriptive=out["descriptive"])))

if __name__ == "__main__":
    dict(selftest=stage_selftest, plants_bench=stage_plants_bench, plants_leakage=stage_plants_leakage, real_bench=stage_real_bench,
         recount=stage_recount, reading_timing=stage_reading_timing)[sys.argv[1]]()
