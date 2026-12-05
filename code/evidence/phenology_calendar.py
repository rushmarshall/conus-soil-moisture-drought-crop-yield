#!/usr/bin/env python3
"""The duration test and the temporal-centre contrasts with a year-specific crop calendar, 1981-2021.

Estimators imported unchanged: state_influence.comparator_blocks / gain_rep / r2_of (the permutation-calibrated gain of the
duration test, with the permutation streams of the duration test, SeedSequence(20261179 + 1000), one child per crop, 200
children), the joint state bootstrap of further_analyses, and its pooled ridge (gram_blocks, ridge_features, ridge_fit, lag_abs)
with state_influence.replicate_lags for the year-block interval. New code: a (county, year) month shift (shift_ct, checked to
equal further_analyses.shift when fed the static month) and year-block draws restricted to the five-year blocks that hold data.
Calendars R (static), Ya (year-specific, primary), S and Y from phenology_dates.county_months. County floor: 23 or more joint
years in 1981-2021 under every calendar (the panel floor of 40 of 72 years scaled to the 41 years, the period_split rule).
Stages (phenology_dates.py writes results/evidence_phenology/state_year_dates.csv first):
  run     results/evidence_phenology/phenology_values.json: the calibrated gain under each calendar, the paired differences from
          the static calendar (joint state bootstrap and year-block intervals), the temporal centres and their contrasts
          (Bonferroni intervals); the gain and lag paths on the full record must reproduce the published values first
  period  results/evidence_phenology/period_gate.json: the sub-period path with the static calendar against the published
          period values (1950-1985, 1986-2021, 1979-2021; the floor of each period); floor_sensitivity.json: soybean, the static
          and year-specific calendars with and without the 23-year floor, on the counties kept, the counties excluded and by
          joint-year bins
keys() builds the phen.* values of data/printed_values.csv from the three result files of results/evidence_phenology.
Usage: python code/evidence/phenology_calendar.py run|period [DATA_DIR]   (DATA_DIR default $CH1_WORK/scratch/inputs)
"""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
import multiprocessing as mp
import numpy as np
from paths import RESULTS  # noqa: E402

OUT = os.path.join(RESULTS, "evidence_phenology")
N_PERM = 200
ARMS = ("R", "Ya", "S", "Y")
FIRST_YEAR = 1981
MIN_JOINT_A = 23
DATA = {}
_M = {}


def _mods():
    """further_analyses (B), state_influence (Y), phenology_dates (PH), imported on first use so that keys() reads no data."""
    if not _M:
        import further_analyses as B
        import state_influence as Y
        import phenology_dates as PH
        _M.update(B=B, Y=Y, PH=PH)
    return _M["B"], _M["Y"], _M["PH"]


def shift_ct(M, mon, k):
    """Value of a (C, T*12) array k months before the (C, T) month mon (1-12, NaN allowed) of each county-year."""
    B, Y, _ = _mods()
    ok = np.isfinite(mon)
    t = np.arange(B.T)[None, :] * 12 + (np.where(ok, mon, 1).astype(int) - 1) - k
    out = np.take_along_axis(M, np.clip(t, 0, None), 1)
    return np.where((t >= 0) & ok, out, np.nan)


def present_block_draws():
    """Year-block multiplicities over the blocks holding 1981-2021 (seed and draw count of state_influence.block_draws)."""
    B, Y, _ = _mods()
    pres = np.unique((np.arange(FIRST_YEAR, B.Y1 + 1) - B.Y0) // B.BLOCK)
    idx = np.random.default_rng(Y.DRAW_SEED).integers(0, len(pres), size=(Y.N_DRAW, len(pres)))
    m = np.zeros((Y.N_DRAW, Y.NB)); np.add.at(m, (np.repeat(np.arange(Y.N_DRAW), len(pres)), pres[idx].ravel()), 1)
    return m, pres


def load(cs, D):
    B, Y, _ = _mods()
    for c in B.CROPS:
        fips, A = B.panel(c, ["Yield", "yield_trend", f"{B.INDEX}_swvl1_m06__eval"])
        x = cs[cs.crop == c].set_index("FIPS").reindex(fips)
        anc, st = x.anchor_day_noirr.values.astype(float), x.State_FIPS.values.astype(int)
        mon = {"m01": B.monthly(c, fips, f"{B.INDEX}_swvl1_m01"), "m06": B.monthly(c, fips, f"{B.INDEX}_swvl1_m06")}
        cal = _mods()[2].county_months(D, c, fips, anc, st)
        DATA[c] = dict(fips=fips, A=A, mon=mon, cal=cal, st=st, evm=B.crop_month(c, fips))
        keep = np.ones(len(fips), bool)
        for a in ARMS:
            Yld, X, Lg, _ = inputs(c, a)
            keep &= (np.isfinite(Yld) & np.isfinite(X) & np.isfinite(Lg).all(0)).sum(1) >= MIN_JOINT_A
        DATA[c]["keep"] = keep
        B.log(f"loaded {c} ({len(fips)}; {int(keep.sum())} with {MIN_JOINT_A}+ joint years 1981-2021 under every calendar)")


def inputs(c, arm, full=False, ymask=None):
    B, Y, _ = _mods()
    d = DATA[c]
    if full:      # the record on every year: the static month, broadcast; ymask (T,) restricts to a period (period gate)
        mon = np.repeat(d["evm"][:, None], B.T, 1)
        Yld = d["A"]["Yield"] if ymask is None else np.where(ymask[None], d["A"]["Yield"], np.nan)
    else:
        mon = d["cal"][arm]
        Yld = np.where(np.isfinite(d["cal"]["R"]), d["A"]["Yield"], np.nan)
    X = shift_ct(d["mon"]["m06"], mon, 0)
    Lg = np.stack([shift_ct(d["mon"]["m01"], mon, k) for k in range(6)])
    return Yld, X, Lg, mon


def calib(c, arm, full=False, ymask=None):
    B, Y, _ = _mods()
    B.LAGS = 6
    Yld, X, Lg, _ = inputs(c, arm, full, ymask)
    trend = DATA[c]["A"]["yield_trend"]
    obs = Y.comparator_blocks(Yld, X, Lg)
    ss = np.random.SeedSequence(B.SEEDS["further1_perm"]).spawn(len(B.CROPS))[B.CROPS.index(c)]
    a = Yld - trend; P6s, P6t, Pcs, Pct = [], [], [], []
    for s in ss.spawn(N_PERM):
        rng = np.random.default_rng(s); P = np.full_like(Yld, np.nan)
        for i in range(len(P)):
            f = np.nonzero(np.isfinite(Yld[i]))[0]
            P[i, f] = trend[i, f] + a[i, f][rng.permutation(len(f))]
        q = Y.comparator_blocks(P, X, Lg)
        P6s.append(q["m6"][0]); P6t.append(q["m6"][1]); Pcs.append(q["comp"][0]); Pct.append(q["comp"][1])
    perm = tuple(np.stack(x) for x in (P6s, P6t, Pcs, Pct))
    one = np.ones((1, Y.NB))
    d = Y.gain_rep(obs, perm, one)[0]
    raw = (Y.r2_of(*obs["m6"], one) - Y.r2_of(*obs["comp"], one))[0]
    out = dict(d=d, raw=raw, null=raw - d)
    if not full:
        out["dgr"] = Y.gain_rep(obs, perm, present_block_draws()[0])
    return out


def job(arg):
    c, arm, full = arg; t0 = time.time()
    return (c, arm, full), calib(c, arm, full), time.time() - t0


def summ(v, M, mb=None):
    B, Y, _ = _mods()
    s = dict(mean=float(np.nanmean(v)), ci_state=B.ci95(B.bmean(v, M)), n=int(np.isfinite(v).sum()))
    if mb is not None:
        f = np.isfinite(v)
        s["ci_yearblock"] = B.ci95(np.nanmean(np.where(f[None], mb, np.nan), 1))
    s["side_state"] = "above" if s["ci_state"][0] > 0 else ("below" if s["ci_state"][1] < 0 else "spans")
    return s


def gain_stage(cs, D):
    B, Y, _ = _mods()
    L = B.ledger(); U, cnt = B.draws(set(cs.FIPS // 1000))
    jobs = [(c, "R", True) for c in B.CROPS] + [(c, a, False) for c in B.CROPS for a in ARMS]
    R = {}
    with mp.get_context("fork").Pool(min(B.FULL_CORES if hasattr(B, "FULL_CORES") else mp.cpu_count(), len(jobs))) as pool:
        for key, o, sec in pool.imap_unordered(job, jobs):
            R[key] = o; B.log(f"gain {key}: {sec:.0f}s")
    out = dict(gate={}, crops={})
    for c in B.CROPS:
        d = DATA[c]; M = B.mult(U, cnt, d["st"])
        kp = d["keep"]; K = lambda v: np.where(kp, v, np.nan) if v.ndim == 1 else np.where(kp[None], v, np.nan)
        g = R[(c, "R", True)]["d"]; k = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
        s0 = summ(g, M)
        out["gate"][c] = B.close([s0["mean"]] + s0["ci_state"], [L[k + ".mean"]["value"]] + L[k + ".ci"]["value"], 1e-12)
        e = {}
        have = np.isfinite(d["cal"]["R"]) & np.isfinite(d["A"]["Yield"]) & kp[:, None]
        e["county_years"] = int(have.sum()); e["n_counties_set"] = int(kp.sum()); e["n_counties_crop"] = int(len(kp))
        e["share_county_years_month_moved_Ya_vs_R"] = float((d["cal"]["Ya"] != d["cal"]["R"])[have].mean())
        for a in ARMS:
            o = R[(c, a, False)]
            e[a] = dict(gain=summ(K(o["d"]), M, K(o["dgr"])), raw_gain_mean=float(np.nanmean(K(o["raw"]))), null_cost_mean=float(np.nanmean(K(o["null"]))))
        for a in ("Ya", "S", "Y"):
            dd = K(R[(c, a, False)]["d"] - R[(c, "R", False)]["d"])
            e[f"{a}_minus_R"] = summ(dd, M, K(R[(c, a, False)]["dgr"] - R[(c, "R", False)]["dgr"]))
        out["crops"][c] = e
        B.log(f"{c}: gate {out['gate'][c]} R {e['R']['gain']['mean']:.4f} Ya {e['Ya']['gain']['mean']:.4f} "
              f"Ya-R {e['Ya_minus_R']['mean']:.4f} {e['Ya_minus_R']['ci_state']} {e['Ya_minus_R']['ci_yearblock']}")
    out["pass_"] = all(v[0] for v in out["gate"].values())
    return out


def lag_stage(cs):
    B, Y, _ = _mods()
    L = B.ledger(); U, cnt = B.draws(set(cs.FIPS // 1000)); m, pres = present_block_draws()
    ind = np.zeros(Y.NB); ind[pres] = 1.0
    out = dict(gate={}, arms={}, present_blocks=pres.tolist(), n_counties_set={c: int(DATA[c]["keep"].sum()) for c in B.RIDGE_CROPS})
    pts, sb, yb = {}, {}, {}
    for arm in ("full_R", "R", "Ya", "S", "Y"):
        G, W = {}, {}
        for c in B.RIDGE_CROPS:
            full = arm == "full_R"
            Yld, _, Lg, _ = inputs(c, "R" if full else arm, full)
            if not full:     # fitted on the county set; blocks holding no year of 1981-2021 removed (period_split rule)
                Yld = np.where(DATA[c]["keep"][:, None], Yld, np.nan)
            G[c] = B.gram_blocks(Yld, Lg)
            F, lay = B.ridge_features(G[c]) if full else Y.ridge_features_w(G[c], ind)
            st = DATA[c]["st"]
            fit = B.lag_abs(B.ridge_fit(F, lay, np.vstack([np.ones((1, len(st))), B.mult(U, cnt, st)])))
            pts[(arm, c)], sb[(arm, c)] = float(fit[0]), fit[1:]
            W[c] = np.ones((1, len(st)))
        if arm == "full_R":
            for c in B.RIDGE_CROPS:
                out["gate"][c] = B.close(pts[(arm, c)], L[f"lag.{c}.l0_7.weighted_mean_lag"]["value"], 1e-9)
            v = L["lag.corn_vs_soybean.l0_7.diff"]["value"]; dd = sb[(arm, "corn")] - sb[(arm, "soybean")]
            out["gate"]["corn_vs_soybean"] = B.close([pts[(arm, "corn")] - pts[(arm, "soybean")]] + B.cib(dd), [v["diff"]] + v["ci"], 1e-9)
            continue
        rep = Y.replicate_lags(G, W, m)
        for c in B.RIDGE_CROPS:
            yb[(arm, c)] = rep[c][:, 0]
        B.log(f"lags {arm}: " + json.dumps({c: pts[(arm, c)] for c in B.RIDGE_CROPS}))
    for arm in ("R", "Ya", "S", "Y"):
        e = {c: dict(lag=pts[(arm, c)], ci_state=B.ci95(sb[(arm, c)]), ci_yearblock=B.ci95(yb[(arm, c)])) for c in B.RIDGE_CROPS}
        for a, b in (("corn", "soybean"), ("sorghum", "soybean")):
            dd_s, dd_y = sb[(arm, a)] - sb[(arm, b)], yb[(arm, a)] - yb[(arm, b)]
            e[f"{a}_minus_{b}"] = dict(diff=pts[(arm, a)] - pts[(arm, b)], ci_bonf_state=B.cib(dd_s), ci_bonf_yearblock=B.cib(dd_y),
                                       excl0_state=B.excl0(B.cib(dd_s)), excl0_yearblock=B.excl0(B.cib(dd_y)))
            if arm != "R":
                ps = (sb[(arm, a)] - sb[(arm, b)]) - (sb[("R", a)] - sb[("R", b)])
                py = (yb[(arm, a)] - yb[(arm, b)]) - (yb[("R", a)] - yb[("R", b)])
                e[f"{a}_minus_{b}_vs_R"] = dict(diff=(pts[(arm, a)] - pts[(arm, b)]) - (pts[("R", a)] - pts[("R", b)]),
                                                ci_bonf_state=B.cib(ps), ci_bonf_yearblock=B.cib(py))
        out["arms"][arm] = e
    out["pass_"] = all(v[0] for v in out["gate"].values())
    return out


def selftest(cs, D):
    B, Y, _ = _mods()
    g = {}
    for c in B.CROPS:
        d = DATA[c]; mon = np.repeat(d["evm"][:, None], B.T, 1)
        for k in (0, 3, 5):
            a, b = shift_ct(d["mon"]["m01"], mon, k), B.shift(d["mon"]["m01"], d["evm"], k)
            g[f"{c}.k{k}"] = bool(np.array_equal(a, b, equal_nan=True))
        X, Xp = shift_ct(d["mon"]["m06"], mon, 0), d["A"][f"{B.INDEX}_swvl1_m06__eval"]
        ok = np.isfinite(d["A"]["Yield"])
        g[f"{c}.X_equals_panel"] = bool(np.nanmax(np.abs(X[ok] - Xp[ok])) <= 1e-12)
    m, pres = present_block_draws()
    g["blocks"] = bool(m[:, :pres.min()].sum() == 0 and (m.sum(1) == len(pres)).all())
    return g


PER = {"p1950_1985": (1950, 1985), "p1986_2021": (1986, 2021), "p1979_2021": (1979, 2021)}
HALVES = ("p1950_1985", "p1986_2021")
FLOOR = {"p1950_1985": 20, "p1986_2021": 20, "p1979_2021": 24}
TOL = 1e-9


def ymask(p):
    B, Y, _ = _mods()
    return (B.YEARS >= PER[p][0]) & (B.YEARS <= PER[p][1])


def joint(c, m=None):
    Yld, X, Lg, _ = inputs(c, "R", True, m)
    return (np.isfinite(Yld) & np.isfinite(X) & np.isfinite(Lg).all(0)).sum(1)


def pset(c, p):
    if p in HALVES:
        return np.logical_and.reduce([joint(c, ymask(h)) >= FLOOR[h] for h in HALVES])
    return joint(c, ymask(p)) >= FLOOR[p]


def period_job(arg):
    c, p = arg; t0 = time.time()
    if p == "floor":
        return arg, {a: calib(c, a) for a in ("R", "Ya")}, time.time() - t0
    return arg, calib(c, "R", True, ymask(p)), time.time() - t0


def ci_close(a, b):
    return float(np.max(np.abs(np.subtract(a, b))))


def stage_run():
    import pandas as pd
    B, Y, PH = _mods(); t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    sha = B.check_inputs(("county_panel_r2.parquet", "county_index_monthly_r2.parquet"))
    cs = B.county_set(); D = pd.read_csv(os.path.join(OUT, "state_year_dates.csv"))
    load(cs, D)
    st = selftest(cs, D); B.log("selftest " + json.dumps(st)); assert all(st.values()), st
    res = dict(item="year-specific crop calendar: calibrated gain and temporal centres, 1981-2021", inputs_sha256=sha, selftest=st,
               calendars=dict(R="static GGCMI anchor", Ya="static anchor + state-year proxy anomaly (primary)",
                              S="NASS state-mean proxy date - 30 d", Y="NASS state-year proxy date - 30 d"),
               proxies=PH.PROXY, n_perm=N_PERM, state_draws=dict(n=B.N_BOOT, seed=B.SEED),
               yearblock=dict(n=Y.N_DRAW, seed=Y.DRAW_SEED, blocks=present_block_draws()[1].tolist()))
    res["gain"] = gain_stage(cs, D)
    json.dump(B.jsonable(res), open(os.path.join(OUT, "phenology_values.json"), "w"), indent=1)
    res["lag"] = lag_stage(cs)
    res["seconds"] = time.time() - t0
    json.dump(B.jsonable(res), open(os.path.join(OUT, "phenology_values.json"), "w"), indent=1)
    B.log(f"done {time.time() - t0:.0f}s gain pass {res['gain']['pass_']} lag pass {res['lag']['pass_']}")


def stage_period():
    import pandas as pd
    B, Y, _ = _mods(); t0 = time.time()
    B.check_inputs(("county_panel_r2.parquet", "county_index_monthly_r2.parquet"))
    cs = B.county_set(); D = pd.read_csv(os.path.join(OUT, "state_year_dates.csv")); load(cs, D)
    L = B.ledger(); U, cnt = B.draws(set(cs.FIPS // 1000))
    jobs = [(c, p) for c in B.CROPS for p in PER] + [("soybean", "floor")]
    R = {}
    with mp.get_context("fork").Pool(min(len(jobs), mp.cpu_count())) as pool:
        for k, o, s in pool.imap_unordered(period_job, jobs):
            R[k] = o; B.log(f"{k} {s:.0f}s")
    out = dict(item="sub-period path of the calendar test, static calendar, against the published period values",
               floors=FLOOR, tolerance=TOL, gain={}, lag={})
    for c in B.CROPS:
        M = B.mult(U, cnt, DATA[c]["st"])
        for p in PER:
            keep = pset(c, p); d = np.where(keep, R[(c, p)]["d"], np.nan)
            mine = [float(np.nanmean(d))] + B.ci95(B.bmean(d, M))
            k = f"accum.{c}.l0_7.gain_m6_vs_benchmark.{p}"
            pub = [L[k + ".mean"]["value"]] + L[k + ".ci"]["value"]
            out["gain"][f"{c}.{p}"] = dict(mine=mine, published=pub, max_abs_dev=ci_close(mine, pub), n=int(np.isfinite(d).sum()),
                                           published_n=L[k + ".mean"]["n"], pass_=bool(ci_close(mine, pub) <= TOL and int(np.isfinite(d).sum()) == L[k + ".mean"]["n"]))
    # ridge on the halves, fitted on the half-record set, with the blocks holding no year of the half removed
    pts = {}
    for p in HALVES:
        m = ymask(p); ind = np.zeros(Y.NB); ind[np.unique((B.YEARS[m] - B.Y0) // B.BLOCK)] = 1.0
        for c in B.CROPS:
            keep = pset(c, "p1950_1985")     # the halves share one set
            Yld, _, Lg, _ = inputs(c, "R", True, m); Yld = np.where(keep[:, None], Yld, np.nan)
            G = B.gram_blocks(Yld, Lg); F, lay = Y.ridge_features_w(G, ind); st = DATA[c]["st"]
            fit = B.lag_abs(B.ridge_fit(F, lay, np.vstack([np.ones((1, len(st))), B.mult(U, cnt, st)])))
            pts[(p, c)] = fit
            k = f"lag.{c}.l0_7.weighted_mean_lag.{p}"
            mine = [float(fit[0])] + B.ci95(fit[1:]); pub = [L[k]["value"]] + L[k + ".ci"]["value"]
            out["lag"][f"{c}.{p}"] = dict(mine=mine, published=pub, max_abs_dev=ci_close(mine, pub), pass_=bool(ci_close(mine, pub) <= TOL))
        dd = pts[(p, "corn")] - pts[(p, "soybean")]; v = L[f"lag.corn_vs_soybean.l0_7.{p}.diff"]["value"]
        mine = [float(dd[0])] + B.cib(dd[1:]); pub = [v["diff"]] + v["ci"]
        out["lag"][f"corn_vs_soybean.{p}"] = dict(mine=mine, published=pub, max_abs_dev=ci_close(mine, pub), pass_=bool(ci_close(mine, pub) <= TOL))
    out["pass_"] = all(v["pass_"] for g in ("gain", "lag") for v in out[g].values())
    json.dump(B.jsonable(out), open(os.path.join(OUT, "period_gate.json"), "w"), indent=1)
    B.log(f"period gate pass {out['pass_']}: " + json.dumps({k: round(v['max_abs_dev'], 15) for g in ('gain', 'lag') for k, v in out[g].items()}))
    # 2. soybean floor sensitivity
    c = "soybean"; d = DATA[c]; M = B.mult(U, cnt, d["st"]); o = R[(c, "floor")]
    jy = np.min(np.stack([(np.isfinite(Yv) & np.isfinite(X) & np.isfinite(Lg).all(0)).sum(1)
                          for Yv, X, Lg, _ in (inputs(c, a) for a in ARMS)]), 0)
    keep = d["keep"]
    gR, gY = o["R"]["d"], o["Ya"]["d"]; dd = gY - gR
    def s(v):
        f = np.isfinite(v)
        return dict(mean=float(np.nanmean(v)), ci_state=B.ci95(B.bmean(v, M)), n=int(f.sum()), median=float(np.nanmedian(v)) if f.any() else None)
    sub = lambda v, m: np.where(m, v, np.nan)
    fs = dict(item="soybean, static (R) and year-specific (Ya) calendars on 1981-2021: every county against the 23-year floor",
              no_floor=dict(R=s(gR), Ya=s(gY), Ya_minus_R=s(dd)), floor23=dict(R=s(sub(gR, keep)), Ya=s(sub(gY, keep)), Ya_minus_R=s(sub(dd, keep))),
              excluded=dict(R=s(sub(gR, ~keep)), Ya=s(sub(gY, ~keep)), Ya_minus_R=s(sub(dd, ~keep))), bins={})
    for lo, hi in ((10, 15), (15, 20), (20, 23), (23, 30), (30, 42)):
        m = (jy >= lo) & (jy < hi) & np.isfinite(dd)
        fs["bins"][f"{lo}-{hi - 1}"] = dict(n=int(m.sum()), Ya_minus_R_mean=float(dd[m].mean()) if m.any() else None,
                                            Ya_minus_R_sd=float(dd[m].std()) if m.any() else None,
                                            R_mean=float(gR[m].mean()) if m.any() else None, R_sd=float(gR[m].std()) if m.any() else None)
    json.dump(B.jsonable(fs), open(os.path.join(OUT, "floor_sensitivity.json"), "w"), indent=1)
    B.log("floor " + json.dumps(B.jsonable({k: fs[k]["Ya_minus_R"] for k in ("no_floor", "floor23", "excluded")})) + " bins " + json.dumps(B.jsonable(fs["bins"])))
    B.log(f"done {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ values table keys
CNAME = dict(corn="Corn", soybean="Soybean", sorghum="Sorghum", cotton="Cotton", winter_wheat="Winter wheat")
GAIN = ("permutation-calibrated gain in blocked cross-validated R2 of the 6-month ESMI 0-7 cm over the best single 1-month "
        "value of the same six months chosen inside each training fold, cross-county mean (200 permutations, five-year blocked folds)")
STATE = "95% joint state-bootstrap interval (2,000 draws)"
BLOCKS = "95% interval from 2,000 draws of the five-year year blocks holding 1981-2021 data (9 blocks)"
CAL = dict(static="the static crop calendar (evaluation month one month before the GGCMI Phase 3 rainfed maturity month)",
           year_specific="the year-specific crop calendar (the static maturity date shifted by the state-year anomaly of the "
                         "NASS Crop Progress 50% date of the maturity proxy)")
SRC = dict(values="results/evidence_phenology/phenology_values.json", floor="results/evidence_phenology/floor_sensitivity.json",
           calendar="results/evidence_phenology/calendar_summary.json")


def keys(V=None, FS=None, CS=None):
    """key -> dict(value, unit, n, definition, source) for every phen.* value, from the three result files of OUT."""
    V = V or json.load(open(os.path.join(OUT, "phenology_values.json")))
    FS = FS or json.load(open(os.path.join(OUT, "floor_sensitivity.json")))
    CS = CS or json.load(open(os.path.join(OUT, "calendar_summary.json")))
    K = {}

    def put(k, v, n, d, unit, src="values"):
        K[k] = dict(value=v, unit=unit, n=n, definition=d, source=SRC[src])
    for c, g in V["gain"]["crops"].items():
        n, pre = g["n_counties_set"], f"{CNAME[c]}, 1981-2021, counties with 23 or more years of yield and ESMI under every calendar"
        for arm, lab in (("R", "static"), ("Ya", "year_specific")):
            e = g[arm]["gain"]; b = f"phen.gain.{c}.{lab}"
            put(b + ".mean", e["mean"], e["n"], f"{pre}: {GAIN}, under {CAL[lab]}", "R2")
            put(b + ".ci", e["ci_state"], e["n"], f"{STATE} of {b}.mean", "R2")
        e = g["Ya_minus_R"]; b = f"phen.gain.{c}.year_specific_minus_static"
        put(b + ".mean", e["mean"], e["n"], f"{pre}: per-county calibrated gain under the year-specific calendar minus that under "
            "the static calendar, on the same county-years and permutations, cross-county mean", "R2")
        put(b + ".ci", e["ci_state"], e["n"], f"{STATE} of {b}.mean", "R2")
        put(b + ".ci_yearblock", e["ci_yearblock"], e["n"], f"{BLOCKS} of {b}.mean", "R2")
        put(f"phen.floor.{c}.counties_kept", n, g["n_counties_crop"], f"{CNAME[c]}: counties of the crop sample with 23 or more "
            "years of yield and ESMI in 1981-2021 under every calendar (the floor of the analysis); n is the crop sample", "counties")
        put(f"phen.calendar.{c}.share_month_moved", g["share_county_years_month_moved_Ya_vs_R"], n, f"{CNAME[c]}, 1981-2021, "
            "county-years of the analysis counties: share whose evaluation month under the year-specific calendar differs "
            "from the static month", "share")
        s = CS[c]
        put(f"phen.calendar.{c}.median_sd_days", s["median_state_sd_days"], s["states_with_dates"], f"{CNAME[c]}, 1981-2021: "
            "median over states of the between-year standard deviation of the NASS Crop Progress 50% date of the maturity "
            "proxy; n is the states with dates", "days", "calendar")
    for lab, key in (("no_floor", "no_floor"), ("floor23", "floor23")):
        e = FS[key]["Ya_minus_R"]; b = f"phen.floor_sensitivity.soybean.{lab}"
        smp = "every county with yield and ESMI" if lab == "no_floor" else "counties with 23 or more years of yield and ESMI"
        put(b + ".mean", e["mean"], e["n"], f"Soybean, 1981-2021, {smp} under every calendar: per-county calibrated gain under "
            "the year-specific calendar minus that under the static calendar, cross-county mean", "R2", "floor")
        put(b + ".ci", e["ci_state"], e["n"], f"{STATE} of {b}.mean", "R2", "floor")
        put(b + ".n_counties", e["n"], e["n"], f"counties of {b}.mean", "counties", "floor")
    L = V["lag"]["arms"]; nc = V["lag"]["n_counties_set"]
    for pair, (a, z) in (("corn_minus_soybean", ("corn", "soybean")), ("sorghum_minus_soybean", ("sorghum", "soybean"))):
        n = [nc[a], nc[z]]
        pre = (f"{CNAME[a]} minus {CNAME[z].lower()}, 1981-2021, counties with 23 or more years under every calendar: "
               "difference of the temporal centre (mean lag in months, lag 0 the crop month, weighted by the absolute loadings of the "
               "pooled ridge distributed-lag regression of the 1-month ESMI 0-7 cm)")
        for arm, lab in (("R", "static"), ("Ya", "year_specific")):
            e = L[arm][pair]; b = f"phen.lag.{pair}.{lab}"
            put(b + ".diff", e["diff"], n, f"{pre}, under {CAL[lab]}", "months")
            put(b + ".ci", e["ci_bonf_state"], n, f"Bonferroni-adjusted interval of {b}.diff from the joint state bootstrap (2,000 draws)", "months")
            put(b + ".ci_yearblock", e["ci_bonf_yearblock"], n, f"Bonferroni-adjusted interval of {b}.diff from 2,000 draws of the "
                "five-year year blocks holding 1981-2021 data", "months")
        e = L["Ya"][pair + "_vs_R"]; b = f"phen.lag.{pair}.year_specific_minus_static"
        put(b + ".diff", e["diff"], n, f"{pre}: the contrast under the year-specific calendar minus that under the static calendar, "
            "on the same draws", "months")
        put(b + ".ci", e["ci_bonf_state"], n, f"Bonferroni-adjusted interval of {b}.diff from the joint state bootstrap (2,000 draws)", "months")
        put(b + ".ci_yearblock", e["ci_bonf_yearblock"], n, f"Bonferroni-adjusted interval of {b}.diff from 2,000 draws of the "
            "five-year year blocks holding 1981-2021 data", "months")
    return K


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if len(sys.argv) > 2:
        _mods()[0].SCR = sys.argv[2]
    {"run": stage_run, "period": stage_period}[stage]()
