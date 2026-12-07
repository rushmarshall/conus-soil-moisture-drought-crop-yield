
"""Block-resampling helpers of the duration test (per-block comparator sums of squares, the cross-validated gain and its five-year block draws), imported by duration_robustness.py. Its stages plant, real and pcv run a leave-one-state-out test with five-year blocks whose values the article does not report.
Stage paired refits the corn-minus-soybean lag contrast on the counties of both samples, with state-bootstrap and
year-block intervals, after reproducing the published full-sample contrast; paired_numbers [--publish] writes its keys.
Usage: state_influence.py selftest | plant | real | pcv | paired | paired_numbers DATA_DIR [OUT_DIR] [--publish]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multiprocessing as mp
import numpy as np
import further_analyses as B

NB = 15
N_DRAW, DRAW_SEED = 2000, 20261116
FIRST = os.path.join(B.OUT, "further1.json")
OUT_DIR = B.OUT
NOT_READ = "not read: not significant with all states"
PCV_SEED = 20262001
INPUTS = ("county_panel_r2.parquet", "county_index_monthly_r2.parquet")

def out_path(name):
    return os.path.join(OUT_DIR, name)

def brings_zero(ci, side):
    return bool(ci[0] <= 0) if side > 0 else bool(ci[1] >= 0)

def read_claim(recv, cis, rows):
    unres = not B.excl0(cis[0])
    crossing = [rows[r] for r in range(1, len(rows)) if brings_zero(cis[r], np.sign(recv))]
    return dict(unresolved_allstates=unres, states_bringing_zero=NOT_READ if unres else crossing,
                drops=False if unres else bool(crossing))
FULL_CORES = mp.cpu_count()
BLK = (B.YEARS - B.Y0) // B.BLOCK
assert BLK.max() + 1 == NB

def block_draws():
    idx = np.random.default_rng(DRAW_SEED).integers(0, NB, size=(N_DRAW, NB))
    m = np.zeros((N_DRAW, NB)); np.add.at(m, (np.repeat(np.arange(N_DRAW), NB), idx.ravel()), 1)
    return m

def ridge_features_w(G, m):
    Gw = G * m[None, :, None, None]
    pres = np.nonzero(m > 0)[0]
    feats, layout = [], []
    for o in pres:
        sel = np.arange(NB) != o
        R, _, good = B.resid_gram(Gw[:, sel].sum(1))
        feats += [R.reshape(len(R), -1), (Gw[:, sel, 0, 0].sum(1) * good)[:, None]]
        layout.append(("outer", o))
        for i in pres:
            if i == o:
                continue
            s2 = sel & (np.arange(NB) != i)
            Ri, Gm, gi = B.resid_gram(Gw[:, s2].sum(1))
            P = np.concatenate([-Gm, np.broadcast_to(np.eye(7), (len(Gm), 7, 7))], 1)
            Tg = np.einsum("cai,cab,cbj->cij", P, Gw[:, i], P); Tg[~gi] = 0.0
            feats += [Ri.reshape(len(Ri), -1), (Gw[:, s2, 0, 0].sum(1) * gi)[:, None], Tg.reshape(len(Tg), -1)]
            layout.append(("inner", o, i))
    return np.concatenate(feats, 1), layout

_G, _W, _M = {}, {}, None

def _draw(j):
    out = {}
    for c in _G:
        Fc, lay = ridge_features_w(_G[c], _M[j])
        out[c] = B.lag_abs(B.ridge_from_pooled(_W[c] @ Fc, lay))
    return j, out

def replicate_lags(G, W, m):
    global _G, _W, _M
    _G, _W, _M = G, W, m
    res = {c: np.full((len(m), len(W[c])), np.nan) for c in G}
    t0 = time.time()
    with mp.get_context("fork").Pool(FULL_CORES) as pool:
        for k, (j, o) in enumerate(pool.imap_unordered(_draw, range(len(m)), chunksize=4)):
            for c in o:
                res[c][j] = o[c]
            if k % 200 == 0:
                B.log(f"draw {k}/{len(m)} ({time.time() - t0:.0f}s)")
    return res

def cv_blocks(Yld, X):
    tt = (B.YEARS - 1985.0)[None, :]
    ok = np.isfinite(Yld) & np.isfinite(X)
    sse = np.zeros((len(X), NB)); sst = np.zeros((len(X), NB))
    for b in range(NB):
        test = BLK == b
        tr = ok & ~test[None, :]; te = ok & test[None, :]
        n = tr.sum(1); good = n >= B.MIN_TRAIN
        st, stt = (tt * tr).sum(1), (tt * tt * tr).sum(1)
        sy, sty = np.where(tr, Yld, 0).sum(1), np.where(tr, Yld * tt, 0).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
        a = Yld - (b0[:, None] + b1[:, None] * tt)
        ax = np.where(tr, a, 0); xx = np.where(tr, X, 0)
        sx, sa, sxx, sxa = xx.sum(1), ax.sum(1), (xx * xx).sum(1), (xx * ax).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            c1 = (n * sxa - sx * sa) / (n * sxx - sx * sx); c0 = (sa - c1 * sx) / n
        pa = c0[:, None] + c1[:, None] * X
        mm = te & good[:, None] & np.isfinite(pa) & np.isfinite(a)
        sse[:, b] = np.where(mm, (a - pa) ** 2, 0).sum(1); sst[:, b] = np.where(mm, a ** 2, 0).sum(1)
    return sse, sst

def comparator_blocks(Yld, X6, Lg):
    tt = (B.YEARS - 1985.0)[None, :]
    ok = np.isfinite(Yld) & np.isfinite(X6) & np.isfinite(Lg).all(0)
    C = len(Yld); acc = {k: [np.zeros((C, NB)), np.zeros((C, NB))] for k in ("m6", "comp")}
    for b in range(NB):
        test = BLK == b
        tr = ok & ~test[None, :]; te = ok & test[None, :]
        n = tr.sum(1); good = n >= B.MIN_TRAIN
        st, stt = (tt * tr).sum(1), (tt * tt * tr).sum(1)
        sy, sty = np.where(tr, Yld, 0).sum(1), np.where(tr, Yld * tt, 0).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
        a = Yld - (b0[:, None] + b1[:, None] * tt)
        def fit(X):
            ax = np.where(tr, a, 0); xx = np.where(tr, X, 0)
            sx, sa, sxx, sxa = xx.sum(1), ax.sum(1), (xx * xx).sum(1), (xx * ax).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                c1 = (n * sxa - sx * sa) / (n * sxx - sx * sx); c0 = (sa - c1 * sx) / n
            pa = c0[:, None] + c1[:, None] * X
            return pa, np.where(tr, (a - pa) ** 2, 0).sum(1)
        p6, _ = fit(X6)
        fs = [fit(Lg[k]) for k in range(B.LAGS)]
        tsse = np.stack([f[1] for f in fs])
        best = np.argmin(np.where(np.isfinite(tsse), tsse, np.inf), 0)
        pc = np.take_along_axis(np.stack([f[0] for f in fs]), best[None, :, None], 0)[0]
        m = te & good[:, None]
        for k, pa in (("m6", p6), ("comp", pc)):
            mm = m & np.isfinite(pa)
            acc[k][0][:, b] = np.where(mm, (a - pa) ** 2, 0).sum(1); acc[k][1][:, b] = np.where(mm, a ** 2, 0).sum(1)
    return acc

def r2_of(sse, sst, m):
    a, b = sse @ m.T, sst @ m.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.moveaxis(np.where(b > 0, 1 - a / b, np.nan), -1, 0)

def gain_blocks():
    fips, A = B.panel("winter_wheat", ["Yield", "yield_trend", f"{B.INDEX}_swvl1_m06__eval"])
    evm = B.crop_month("winter_wheat", fips)
    Lg = np.stack([B.shift(B.monthly("winter_wheat", fips, f"{B.INDEX}_swvl1_m01"), evm, k) for k in range(B.LAGS)])
    X6 = A[f"{B.INDEX}_swvl1_m06__eval"]
    obs = comparator_blocks(A["Yield"], X6, Lg)
    ss = np.random.SeedSequence(B.SEEDS["further1_perm"]).spawn(len(B.CROPS))[B.CROPS.index("winter_wheat")]
    a = A["Yield"] - A["yield_trend"]; P6s, P6t, Pcs, Pct = [], [], [], []
    for s in ss.spawn(200):
        rng = np.random.default_rng(s); P = np.full_like(A["Yield"], np.nan)
        for i in range(len(P)):
            f = np.nonzero(np.isfinite(A["Yield"][i]))[0]
            P[i, f] = A["yield_trend"][i, f] + a[i, f][rng.permutation(len(f))]
        q = comparator_blocks(P, X6, Lg)
        P6s.append(q["m6"][0]); P6t.append(q["m6"][1]); Pcs.append(q["comp"][0]); Pct.append(q["comp"][1])
    return fips, obs, tuple(np.stack(x) for x in (P6s, P6t, Pcs, Pct))

def gain_rep(obs, perm, m, chunk=50):
    out = []
    for i in range(0, len(m), chunk):
        mm = m[i:i + chunk]
        g = r2_of(*obs["m6"], mm) - r2_of(*obs["comp"], mm)
        G = r2_of(perm[0], perm[1], mm) - r2_of(perm[2], perm[3], mm)
        with np.errstate(invalid="ignore"):
            out.append(g - np.nanmean(G, 1))
    return np.concatenate(out)

def planted(cs):
    corn = cs[cs.crop == "corn"]
    top = corn.groupby("State_FIPS").FIPS.count(); s0 = int(top[top == top.max()].index.min())
    rng = np.random.default_rng(B.SEEDS["further1_plant"])
    G, st = {}, {}
    for c in ("corn", "soybean"):
        fips, A, Lg, _ = B.ridge_inputs(c)
        an = A["yield_anomaly"].copy(); sd = np.nanstd(A["yield_anomaly"], 1, keepdims=True)
        s = fips // 1000
        for i in range(len(fips)):
            f = np.nonzero(np.isfinite(an[i]))[0]
            if c == "corn" and s[i] == s0:
                continue
            an[i, f] = an[i, f][rng.permutation(len(f))]
        if c == "corn":
            x = Lg[5]; z = (x - np.nanmean(x, 1, keepdims=True)) / np.nanstd(x, 1, keepdims=True)
            an = np.where(s[:, None] == s0, sd * z, an)
        Yp = np.where(np.isfinite(A["Yield"]), A["yield_trend"] + an, np.nan)
        G[c] = B.gram_blocks(Yp, Lg); st[c] = s
    return s0, int(top.max()), G, st

def point_lag(Gc, w):
    Fc, lay = B.ridge_features(Gc)
    return B.lag_abs(B.ridge_from_pooled(w[None] @ Fc, lay))[0]

def stage_plant():
    cs = B.county_set()
    s0, n0, G, st = planted(cs)
    W = {c: np.vstack([np.ones(len(st[c])), (st[c] != s0).astype(float)]) for c in G}

    first = json.load(open(FIRST))["plant"]
    pts = {c: [point_lag(G[c], W[c][r]) for r in range(2)] for c in G}
    same = dict(all_states=pts["corn"][0] - pts["soybean"][0], removed=pts["corn"][1] - pts["soybean"][1])
    same_ok = bool(first["state"] == s0 and abs(same["all_states"] - first["all_states"]["diff"]) < 1e-12
                   and abs(same["removed"] - first["state_removed"]["diff"]) < 1e-12)
    assert same_ok, (same, first)
    m = block_draws()
    lags = replicate_lags(G, W, m)
    d = lags["corn"] - lags["soybean"]
    a = dict(diff=float(same["all_states"]), ci=B.cib(d[:, 0]))
    b = dict(diff=float(same["removed"]), ci=B.cib(d[:, 1]))
    out = dict(item="plant, year-block interval", state=s0, n_corn_counties=n0,
               panel_equals_first_run=same_ok, all_states=a, state_removed=b,
               all_excludes=B.excl0(a["ci"]), removed_includes=not B.excl0(b["ci"]),
               draws=dict(n=N_DRAW, seed=DRAW_SEED, blocks=NB, mean_distinct_blocks=float((m > 0).sum(1).mean())))
    out["pass_"] = bool(out["all_excludes"] and out["removed_includes"])
    B.dump(out, "further1_yearblock_plant.json")
    B.log(json.dumps(B.jsonable(out)))

def stage_real():
    import pandas as pd
    pl = json.load(open(out_path("further1_yearblock_plant.json")))
    assert pl["pass_"], "plant failed as fixed; is held and no real value is read"
    L = B.ledger(); cs = B.county_set(); Uall = sorted(set(cs.FIPS // 1000)); U, cnt = B.draws(set(Uall))
    m = block_draws(); gate = {}
    t0 = time.time()

    cvf = pd.read_csv(f"{B.R2}/statistics/cv_per_county.csv.gz"); cvf = cvf[cvf.series == f"{B.INDEX}_swvl1_m03"]
    q = {}
    for c in B.CROPS:
        fips, A = B.panel(c, ["Yield", f"{B.INDEX}_swvl1_m03__eval"])
        assert np.array_equal(fips, np.sort(cs[cs.crop == c].FIPS.values)), c
        sse, sst = cv_blocks(A["Yield"], A[f"{B.INDEX}_swvl1_m03__eval"])
        v = r2_of(sse, sst, np.ones((1, NB)))[0]
        filev = cvf[cvf.crop == c].set_index("FIPS").cvr2_block.reindex(fips).values
        gate[f"cv.{c}.per_county"] = B.close(np.nan_to_num(v, nan=9e9), np.nan_to_num(filev, nan=9e9), 1e-12)
        gate[f"cv.{c}"] = B.close([np.nanmean(v)] + B.ci95(B.bmean(v, B.mult(U, cnt, fips // 1000))),
                                  [L[f"cv.{B.INDEX}.{c}.l0_7.m03.eval.cvr2_block"]["value"]] + L[f"cv.{B.INDEX}.{c}.l0_7.m03.eval.cvr2_block.ci"]["value"], 1e-9)
        q[c] = (fips, v, r2_of(sse, sst, m))

    wf, obs, perm = gain_blocks()
    dg = gain_rep(obs, perm, np.ones((1, NB)))[0]
    gate["accum.winter_wheat"] = B.close([np.nanmean(dg)] + B.ci95(B.bmean(dg, B.mult(U, cnt, wf // 1000))),
                                         [L["accum.winter_wheat.l0_7.gain_m6_vs_benchmark.mean"]["value"]] + L["accum.winter_wheat.l0_7.gain_m6_vs_benchmark.ci"]["value"], 1e-9)
    dgr = gain_rep(obs, perm, m)
    B.log(f"gates cv/accum {json.dumps(gate)} ({time.time() - t0:.0f}s)")

    G, W, stt = {}, {}, {}
    full = {}
    for c in B.RIDGE_CROPS:
        fips, A, Lg, _ = B.ridge_inputs(c); G[c] = B.gram_blocks(A["Yield"], Lg); stt[c] = fips // 1000
        F0, l0 = B.ridge_features(G[c]); F1, l1 = ridge_features_w(G[c], np.ones(NB))
        gate[f"features_w1.{c}"] = B.close(F1, F0, 1e-12) if l0 == l1 else (False, None)
        full[c] = B.lag_abs(B.ridge_fit(F0, l0, np.vstack([np.ones((1, len(fips))), B.mult(U, cnt, stt[c])])))
        gate[f"lag.{c}.l0_7.weighted_mean_lag"] = B.close(full[c][0], L[f"lag.{c}.l0_7.weighted_mean_lag"]["value"], 1e-9)
        W[c] = np.vstack([np.ones(len(fips))] + [(stt[c] != s).astype(float) for s in Uall])
    for a, b in B.PAIRS:
        dd = full[a] - full[b]; v = L[f"lag.{a}_vs_{b}.l0_7.diff"]["value"]
        gate[f"lag.{a}_vs_{b}"] = B.close([dd[0]] + B.cib(dd[1:]), [v["diff"]] + v["ci"], 1e-9)
    gate_ok = {k: bool(g[0]) for k, g in gate.items()}
    B.log(f"gates {json.dumps(gate_ok)} ({time.time() - t0:.0f}s)")
    hold = dict(lag=not all(v for k, v in gate_ok.items() if k.startswith(("lag.", "features_w1."))),
                accum=not gate_ok["accum.winter_wheat"],
                cv={c: not (gate_ok[f"cv.{c}"] and gate_ok[f"cv.{c}.per_county"]) for c in B.CROPS})
    rows = ["all"] + [int(s) for s in Uall]
    lagrep = replicate_lags(G, W, m) if not hold["lag"] else None
    pts = {c: np.array([point_lag(G[c], W[c][r]) for r in range(len(rows))]) for c in B.RIDGE_CROPS} if not hold["lag"] else None
    B.log(f"ridge replicates done ({time.time() - t0:.0f}s)")
    claims, per_state = {}, {r: {} for r in rows}

    def states_left(fips, keep):
        return int(len(set(fips[keep] // 1000)))

    def claim(name, recv, rec_ci, point, reps, nleft, ci_fn):
        cis = [ci_fn(reps[:, r]) for r in range(len(rows))]
        for r, rr in enumerate(rows):
            per_state[rr][name] = dict(point=float(point[r]), ci=cis[r], states_left=nleft[r])
        shifts = {rows[r]: float(point[r] - recv) for r in range(1, len(rows))}
        big = max(shifts, key=lambda s: abs(shifts[s]))
        rd = read_claim(recv, cis, rows)
        claims[name] = dict(record=recv, record_ci=rec_ci, allstates_point=float(point[0]), allstates_yearblock_ci=cis[0],
                            unresolved_allstates=rd["unresolved_allstates"], largest_shift=shifts[big], largest_shift_state=big,
                            states_bringing_zero=rd["states_bringing_zero"], drops=rd["drops"],
                            min_states_left=min(nleft[1:]), states_below_10=[rows[r] for r in range(1, len(rows)) if nleft[r] < 10])

    if not hold["lag"]:
        for a, b in B.PAIRS:
            v = L[f"lag.{a}_vs_{b}.l0_7.diff"]["value"]
            if B.excl0(v["ci"]):
                nl = [min(len(set(stt[c][W[c][r] > 0])) for c in (a, b)) for r in range(len(rows))]
                claim(f"{a}_vs_{b}", v["diff"], v["ci"], pts[a] - pts[b], lagrep[a] - lagrep[b], nl, B.cib)
    keeps = [np.ones(len(wf), bool)] + [wf // 1000 != s for s in Uall]
    if not hold["accum"]:
        rc = L["accum.winter_wheat.l0_7.gain_m6_vs_benchmark.ci"]["value"]
        if B.excl0(rc):
            point = np.array([np.nanmean(dg[k]) for k in keeps])
            reps = np.stack([np.nanmean(np.where(k[None], dgr, np.nan), 1) for k in keeps], 1)
            claim("accum_winter_wheat", L["accum.winter_wheat.l0_7.gain_m6_vs_benchmark.mean"]["value"], rc, point, reps,
                  [states_left(wf, k) for k in keeps], B.ci95)
    for c in B.CROPS:
        rc = L[f"cv.{B.INDEX}.{c}.l0_7.m03.eval.cvr2_block.ci"]["value"]
        if hold["cv"][c] or not B.excl0(rc):
            continue
        fips, v, vr = q[c]
        kk = [np.ones(len(fips), bool)] + [fips // 1000 != s for s in Uall]
        point = np.array([np.nanmean(v[k]) for k in kk])
        reps = np.stack([np.nanmean(np.where(k[None], vr, np.nan), 1) for k in kk], 1)
        claim(f"cv_{c}", L[f"cv.{B.INDEX}.{c}.l0_7.m03.eval.cvr2_block"]["value"], rc, point, reps, [states_left(fips, k) for k in kk], B.ci95)
    out = dict(item="year-block interval with the remaining states fixed", plant=pl,
               gate={k: dict(pass_=bool(g[0]), max_abs_diff=g[1]) for k, g in gate.items()}, held=hold,
               draws=dict(n=N_DRAW, seed=DRAW_SEED, blocks=NB), claims=claims, per_state=per_state,
               record_claims_not_tested=[c for c in B.CROPS if not B.excl0(L[f"cv.{B.INDEX}.{c}.l0_7.m03.eval.cvr2_block.ci"]["value"])])
    B.dump(out, "state_influence.json")
    B.log(f"done ({time.time() - t0:.0f}s)")

def stage_pcv():
    cs = B.county_set(); Uall = sorted(set(cs.FIPS // 1000)); rows = ["all"] + [int(s) for s in Uall]
    srg = cs[cs.crop == "sorghum"]
    top = srg.groupby("State_FIPS").FIPS.count(); s0 = int(top[top == top.max()].index.min())
    fips, A = B.panel("sorghum", ["Yield", "yield_trend", "yield_anomaly", f"{B.INDEX}_swvl1_m03__eval"])
    assert np.array_equal(fips, np.sort(srg.FIPS.values))
    st = fips // 1000; X = A[f"{B.INDEX}_swvl1_m03__eval"]; m = block_draws()
    sd = np.nanstd(A["yield_anomaly"], 1, keepdims=True)
    z = (X - np.nanmean(X, 1, keepdims=True)) / np.nanstd(X, 1, keepdims=True)
    out = dict(item="P-cv and P-cv0", state=s0, n_sorghum_counties_state=int(top.max()),
               seed=PCV_SEED, draws=dict(n=N_DRAW, seed=DRAW_SEED, blocks=NB))
    for arm, plant_s0 in (("pcv", True), ("pcv0", False)):
        rng = np.random.default_rng(PCV_SEED); an = A["yield_anomaly"].copy()
        for i in range(len(fips)):
            if plant_s0 and st[i] == s0:
                continue
            f = np.nonzero(np.isfinite(an[i]))[0]
            an[i, f] = an[i, f][rng.permutation(len(f))]
        if plant_s0:
            an = np.where(st[:, None] == s0, sd * z, an)
        Yp = np.where(np.isfinite(A["Yield"]), A["yield_trend"] + an, np.nan)
        sse, sst = cv_blocks(Yp, X)
        v = r2_of(sse, sst, np.ones((1, NB)))[0]; vr = r2_of(sse, sst, m)
        kk = [np.ones(len(fips), bool)] + [st != s for s in Uall]
        point = np.array([np.nanmean(v[k]) for k in kk])
        reps = np.stack([np.nanmean(np.where(k[None], vr, np.nan), 1) for k in kk], 1)
        cis = [B.ci95(reps[:, r]) for r in range(len(rows))]
        rd = read_claim(point[0], cis, rows); r0 = rows.index(s0)
        a = dict(allstates=dict(point=float(point[0]), ci=cis[0]), s0_removed=dict(point=float(point[r0]), ci=cis[r0]), **rd,
                 counted_by_5b_test=[rows[r] for r in range(1, len(rows)) if not B.excl0(cis[r])])
        if plant_s0:
            a["pass_"] = bool(cis[0][0] > 0 and cis[r0][0] <= 0 and isinstance(rd["states_bringing_zero"], list)
                              and s0 in rd["states_bringing_zero"] and rd["drops"] and s0 not in a["counted_by_5b_test"])
        else:
            a["pass_"] = bool(not cis[0][0] > 0 and rd["unresolved_allstates"] and rd["states_bringing_zero"] == NOT_READ
                              and rd["drops"] is False)
        out[arm] = a
    out["pass_"] = bool(out["pcv"]["pass_"] and out["pcv0"]["pass_"])
    B.dump(out, "further1_yearblock_pcv.json")
    B.log(json.dumps(B.jsonable(out)))

PAIR = ("corn", "soybean")

def stage_paired(plant=0.0):
    L = B.ledger(); cs = B.county_set(); Uall = sorted(set(cs.FIPS // 1000)); U, cnt = B.draws(set(Uall))
    m = block_draws(); t0 = time.time()
    inp = {c: B.ridge_inputs(c) for c in PAIR}
    both = np.intersect1d(inp["corn"][0], inp["soybean"][0])
    res = {}
    for arm, sel in (("all", None), ("paired", both)):
        G, S = {}, {}
        for c, (fips, A, Lg, _) in inp.items():
            k = np.ones(len(fips), bool) if sel is None else np.isin(fips, sel)
            G[c] = B.gram_blocks(A["Yield"][k], Lg[:, k]); S[c] = fips[k] // 1000
        st = {}
        for c in PAIR:
            F0, l0 = B.ridge_features(G[c])
            st[c] = B.lag_abs(B.ridge_fit(F0, l0, np.vstack([np.ones((1, len(S[c]))), B.mult(U, cnt, S[c])])))
        d = st["corn"] - st["soybean"]
        if arm == "all":
            v = L["lag.corn_vs_soybean.l0_7.diff"]["value"]
            gate = dict(contrast=B.close([d[0] + plant] + B.cib(d[1:]), [v["diff"]] + v["ci"], 1e-9),
                        **{f"lag.{c}": B.close([st[c][0]] + B.ci95(st[c][1:]), [L[f"lag.{c}.l0_7.weighted_mean_lag"]["value"]]
                                               + L[f"lag.{c}.l0_7.weighted_mean_lag.ci"]["value"], 1e-9) for c in PAIR})
            B.log(f"control {json.dumps(gate)}")
            if not all(g[0] for g in gate.values()):
                return dict(gate=gate, pass_=False)
        yb = replicate_lags(G, {c: np.ones((1, len(S[c]))) for c in PAIR}, m)
        dy = yb["corn"][:, 0] - yb["soybean"][:, 0]
        res[arm] = dict(n_counties={c: int(len(S[c])) for c in PAIR}, n_states={c: int(len(set(S[c]))) for c in PAIR},
                        lag={c: dict(point=float(st[c][0]), ci95_state=B.ci95(st[c][1:]), ci95_yearblock=B.ci95(yb[c][:, 0])) for c in PAIR},
                        diff=float(d[0]), ci_bonferroni_state=B.cib(d[1:]), ci95_state=B.ci95(d[1:]),
                        ci_bonferroni_yearblock=B.cib(dy), ci95_yearblock=B.ci95(dy),
                        share_draws_le0_state=float(np.mean(d[1:] <= 0)), share_draws_le0_yearblock=float(np.mean(dy[np.isfinite(dy)] <= 0)))
        B.log(f"{arm}: {json.dumps(B.jsonable(res[arm]))} ({time.time() - t0:.0f}s)")
    out = dict(item="corn minus soybean weighted mean lag on paired counties", gate={k: dict(pass_=g[0], max_abs_diff=g[1]) for k, g in gate.items()},
               pass_=True, bonferroni_percentiles=list(B.BONF), state_draws=dict(n=B.N_BOOT, seed=B.SEED), year_blocks=dict(n=N_DRAW, seed=DRAW_SEED, blocks=NB),
               paired_definition="counties in both the corn and the soybean samples, each crop at its own evaluation month", arms=res)
    B.dump(out, "paired_lag.json")
    return out

def paired_keys():
    d = json.load(open(out_path("paired_lag.json"))); assert d["pass_"]
    src, ln = "results/paired_lag.json", "state_influence.py:stage_paired"
    e = lambda v, df, n, u: dict(value=v, definition=df, n=n, source=src, line=ln, unit=u)
    a, p = d["arms"]["all"], d["arms"]["paired"]
    w = "weighted mean lag (months before the crop month) of the pooled ridge loadings of the six 1-month ESMI 0-7 cm values"
    k = {"lag.corn_vs_soybean.l0_7.yearblock.ci": e(a["ci_bonferroni_yearblock"], "Bonferroni-adjusted (K = 10) interval of lag.corn_vs_soybean.l0_7.diff with the years resampled in the 15 five-year blocks of the fold design (2,000 draws, seed 20261116), every state present", None, "months"),
         "lag.paired.corn_vs_soybean.l0_7.diff": e(dict(diff=p["diff"], ci=p["ci_bonferroni_state"]), "difference of " + w + ", corn minus soybean, refitted on the counties of both samples (each crop at its own evaluation month), with its Bonferroni-adjusted (K = 10) state-bootstrap interval (2,000 draws)", p["n_counties"]["corn"], "months"),
         "lag.paired.corn_vs_soybean.l0_7.yearblock.ci": e(p["ci_bonferroni_yearblock"], "Bonferroni-adjusted (K = 10) year-block interval of lag.paired.corn_vs_soybean.l0_7.diff (15 five-year blocks, 2,000 draws, every state present)", p["n_counties"]["corn"], "months")}
    for c in PAIR:
        k[f"lag.paired.{c}.l0_7.weighted_mean_lag"] = e(p["lag"][c]["point"], w + f", {c}, on the counties of both the corn and the soybean samples", p["n_counties"][c], "months")
        k[f"lag.paired.{c}.l0_7.weighted_mean_lag.ci"] = e(p["lag"][c]["ci95_state"], "95% joint state-bootstrap interval, every replicate refitted with its own penalty", p["n_counties"][c], "months")
    k["lag.paired.n_counties"] = e(p["n_counties"]["corn"], "counties in both the corn and the soybean samples", None, "counties")
    k["lag.paired.n_states"] = e(p["n_states"]["corn"], "states holding those counties", None, "states")
    return k

def selftest():
    rng = np.random.default_rng(1)
    Yd = rng.standard_normal((30, B.T)); Lg = rng.standard_normal((6, 30, B.T))
    G = B.gram_blocks(Yd, Lg)
    F0, l0 = B.ridge_features(G); F1, l1 = ridge_features_w(G, np.ones(NB))
    m = np.ones(NB); m[3] = 0; m[4] = 2
    F2, l2 = ridge_features_w(G, m)
    G3 = G.copy(); G3[:, 4] *= 2; G3[:, 3] = 0
    F3, l3 = ridge_features_w(G3, np.where(m > 0, 1.0, 0.0))
    ok = dict(w1=bool(l0 == l1 and np.array_equal(F0, F1)), dup=bool(l2 == l3 and np.allclose(F2, F3, atol=1e-10)),
              folds=len([x for x in l2 if x[0] == "outer"]) == 14)

    sse, sst = rng.random((5, NB)), rng.random((5, NB)) + 1
    ok["r2"] = bool(np.allclose(r2_of(sse, sst, np.ones((1, NB)))[0], 1 - sse.sum(1) / sst.sum(1)))

    pos = [((0.1, 0.2), False), ((-0.1, 0.1), True), ((0.0, 0.2), True), ((-0.3, -0.1), True)]
    ok["drop_pos"] = all(brings_zero(ci, 1) == e for ci, e in pos)
    ok["drop_neg"] = all(brings_zero((-ci[1], -ci[0]), -1) == e for ci, e in pos)
    ok["old_misses_far_side"] = B.excl0((-0.3, -0.1))
    rd = read_claim(-1.0, [(-0.2, 0.1), (0.1, 0.3)], ["all", 1])
    ok["marker"] = rd["states_bringing_zero"] == NOT_READ and rd["drops"] is False and rd["unresolved_allstates"]
    print(json.dumps(ok)); assert all(ok.values())

if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "paired_numbers":
        k = paired_keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0))
        if "--publish" in sys.argv:
            import publish_values
            publish_values.append(k); print("appended", len(k))
        sys.exit(0)
    sys.argv = [a for a in sys.argv if a != "--publish"]
    if stage != "selftest":
        B.SCR = sys.argv[2]
        if len(sys.argv) > 3:
            OUT_DIR = B.OUT = sys.argv[3]
        B.check_inputs(INPUTS)
    dict(plant=stage_plant, real=stage_real, pcv=stage_pcv, paired=stage_paired, selftest=selftest)[stage]()
