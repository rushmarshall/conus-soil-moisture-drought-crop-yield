"""Year-block interval of the calibrated six-month gain of the duration test with the fold fits refitted inside each draw.

The published year-block interval (keys dur.<crop>.yearblock.ci, duration_robustness.py) weights the per-block out-of-sample
errors of the record folds by the block multiplicities of each draw, with the fold fits, the in-fold choice of the best single
month and the 200-permutation calibration held fixed (state_influence.gain_rep). Here every draw refits them. A draw gives each
of the 15 five-year blocks of the fold design a multiplicity m_b (state_influence.block_draws: 2,000 draws, seed 20261116);
as in state_influence.ridge_features_w, the folds are the distinct blocks drawn, each held out with all its copies, and the
training years of a fold carry the multiplicities of their blocks as weights. Inside every fold the linear yield trend, the
regression of the anomaly on the 6-month ESMI 0-7 cm and on each of its six 1-month values, and the choice of the best month
(least weighted training error) are refitted; the held-out error and variance of the fold count m_o times. The minimum
training size (10 years) is read on the weighted count, as resid_gram reads it under ridge_features_w. The 200 permuted
panels of the calibration are the published ones (duration_robustness.calibrated: seed 20262179, spawned per crop and per
permutation), each refitted under the same draw weights; they are not permuted again per draw. Per county the calibrated
gain is the observed gain minus the mean gain over the permuted panels; the draw value is its cross-county mean over every
county of the crop that has an evaluable fold in that draw; the interval is the 2.5th and 97.5th percentiles over the draws.
Three rules are reported side by side (RULE_TEXT): the weighted training floor of state_influence.ridge_features_w; the
same with at least 10 distinct training years; and the weighted floor with a county entering a draw only when its resampled
finite years number at least 40 (the county-set rule). All three are identical at m = 1 (every county has 40 or more years). Under the weighted floor, a sparse county can be
left with one fold fitted on fewer than 10 distinct years that predicts a single held-out year of near-zero variance, which
gives cvR2 values far below -1 in a few draws (corn, draw 1716, FIPS 22105).
The refit is computed from per-block sums (the Gram blocks of further_analyses.gram_blocks over 1, year, the six 1-month
values, the 6-month value and yield), from which every weighted fold fit and held-out sum of squares follows in closed form.
Yield is first reduced by its county least-squares line and each index by its county mean, which leaves every fold's
residuals unchanged and keeps the sums small.
Stages:
  selftest DATA_DIR   with all multiplicities 1 the refit reproduces, for every crop, the published calibrated gain
                      (accum.<crop>.l0_7.gain_m6_vs_benchmark.mean, 1e-9) and the per-county gains of
                      duration_robustness.calibrated (1e-9); the fold-kept path reproduces dur.<crop>.yearblock.ci (1e-9);
                      the refit equals a plain row-by-row cross validation of the resampled years (blocks literally
                      repeated) on sampled counties (1e-9); the refit of a resampled draw differs from the fold-kept value;
                      two planted controls are refused (the m = 1 gate fed a resampled draw; the row check fed the m = 1
                      refit against the rows of a resampled draw). Writes duration_yearblock_refit_selftest.json.
  run DATA_DIR [--draws N] [--perms K] [--crops a,b]   the refit interval under both floors (first N draws of the published
                      draws, first K permuted panels), after the selftest passed on the same inputs and the distinct floor
                      passed its own gates (distinct_gates). Writes duration_yearblock_refit.json.
  numbers [--publish] keys dur.<crop>.yearblock_refit.* from that file (--publish appends to data/printed_values.csv).
  diagnose            the draw median against the estimate, the re-centred interval, the draw value by distinct blocks
                      drawn and the raw gain against its permutation part, from the stored draws.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN
import os, sys, json, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import duration_robustness as H
from county_panel import MIN_YIELD_YEARS
from duration_robustness import B, Y, np, mp

N_WORK = 4
ORDER = ("corn", "soybean", "winter_wheat", "sorghum", "cotton")
OUT = os.path.join(RESULTS, "duration_robustness")
F_SELF = os.path.join(OUT, "duration_yearblock_refit_selftest.json")
F_RUN = os.path.join(OUT, "duration_yearblock_refit.json")
SRC, LINE = "results/duration_robustness/duration_yearblock_refit.json", "duration_yearblock_refit.py:stage_run"
TOL = 1e-9
I6 = 6
NB = Y.NB

def centred(Yp, Z):
    ok = np.isfinite(Yp) & np.isfinite(Z).all(0)
    t = np.broadcast_to(B.YEARS - 1985.0, Yp.shape)
    n = ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tm = np.where(ok, t, 0).sum(1) / n; ym = np.where(ok, Yp, 0).sum(1) / n
        dt = np.where(ok, t - tm[:, None], 0)
        beta = (dt * np.where(ok, Yp - ym[:, None], 0)).sum(1) / (dt * dt).sum(1)
        zm = np.where(ok[None], Z, 0).sum(2) / n
    beta = np.where(np.isfinite(beta), beta, 0.0)
    Yc = np.where(ok, Yp - ym[:, None] - beta[:, None] * (t - tm[:, None]), np.nan)
    Zc = np.where(ok[None], Z - zm[:, :, None], np.nan)
    return Yc, Zc, ok

def sums(Yp, X, Lg):
    Yc, Zc, ok = centred(Yp, np.concatenate([Lg, X[None]]))
    G = B.gram_blocks(Yc, Zc)
    mv = lambda a: np.moveaxis(a, 1, -1).copy()
    xs = dict(n=mv(G[:, :, 0, 0]), st=mv(G[:, :, 0, 1]), stt=mv(G[:, :, 1, 1]), sx=mv(G[:, :, 0, 2:9]),
              sxt=mv(G[:, :, 1, 2:9]), sxx=mv(np.einsum("cbjj->cbj", G[:, :, 2:9, 2:9])))
    ys = dict(sy=mv(G[:, :, 9, 0]), sty=mv(G[:, :, 9, 1]), syy=mv(G[:, :, 9, 9]), sxy=mv(G[:, :, 9, 2:9]))
    return xs, ys, ok

def perm_panels(c, k=None):
    A = H.DATA[c]["A"]; Yld, trend = A["Yield"], A["yield_trend"]
    ss = np.random.SeedSequence(H.PERM_SS).spawn(len(B.CROPS))[B.CROPS.index(c)]
    a = Yld - trend; out = [Yld]
    for s in ss.spawn(H.N_PERM)[:k]:
        rng = np.random.default_rng(s); P = np.full_like(Yld, np.nan)
        for i in range(len(P)):
            f = np.nonzero(np.isfinite(Yld[i]))[0]
            P[i, f] = trend[i, f] + a[i, f][rng.permutation(len(f))]
        out.append(P)
    return out

def crop_sums(c, k=None):
    X, Lg, _ = H.inputs(c, "record")
    xs, ys, oks = None, [], []
    for Yp in perm_panels(c, k):
        x, y, ok = sums(Yp, X, Lg)
        if xs is None:
            xs, ok0 = x, ok
        assert np.array_equal(ok, ok0), "a permuted panel changes the common mask"
        ys.append(y)
    return xs, {kk: np.stack([y[kk] for y in ys]) for kk in ys[0]}

def refit_r2(m, xs, ys):
    m = np.asarray(m, float); pres = np.nonzero(m > 0)[0]; mo = m[pres]
    tr = lambda s: (s @ m)[..., None] - s[..., pres] * mo
    te = lambda s: s[..., pres]
    n, st, stt = tr(xs["n"]), tr(xs["st"]), tr(xs["stt"])
    sx, sxt, sxx = tr(xs["sx"]), tr(xs["sxt"]), tr(xs["sxx"])
    sy, sty, syy, sxy = tr(ys["sy"]), tr(ys["sty"]), tr(ys["syy"]), tr(ys["sxy"])
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
        sa = sy - b0 * n - b1 * st
        saa = syy - 2 * b0 * sy - 2 * b1 * sty + b0 * b0 * n + 2 * b0 * b1 * st + b1 * b1 * stt
        B0, B1, SA, n7 = b0[:, :, None], b1[:, :, None], sa[:, :, None], n[:, None]
        sxa = sxy - B0 * sx - B1 * sxt
        c1 = (n7 * sxa - sx * SA) / (n7 * sxx - sx * sx); c0 = (SA - c1 * sx) / n7
        tsse = saa[:, :, None] - 2 * c0 * SA - 2 * c1 * sxa + c0 * c0 * n7 + 2 * c0 * c1 * sx + c1 * c1 * sxx
        best = np.argmin(np.where(np.isfinite(tsse[:, :, :I6]), tsse[:, :, :I6], np.inf), 2)
        tn, tst, tstt = te(xs["n"]), te(xs["st"]), te(xs["stt"])
        tsy, tsty, tsyy, tsxy = te(ys["sy"]), te(ys["sty"]), te(ys["syy"]), te(ys["sxy"])
        sst = tsyy - 2 * b0 * tsy - 2 * b1 * tsty + b0 * b0 * tn + 2 * b0 * b1 * tst + b1 * b1 * tstt
        ta = tsy - b0 * tn - b1 * tst
        txa = tsxy - B0 * te(xs["sx"]) - B1 * te(xs["sxt"])
        tx = np.broadcast_to(te(xs["sx"]), txa.shape); txx = np.broadcast_to(te(xs["sxx"]), txa.shape)
        good = n >= B.MIN_TRAIN
        out = []
        for k in (np.full(best.shape, I6), best):
            pick = lambda a: np.take_along_axis(a, k[:, :, None], 2)[:, :, 0]
            C0, C1 = pick(c0), pick(c1)
            sse = sst - 2 * C0 * ta - 2 * C1 * pick(txa) + C0 * C0 * tn + 2 * C0 * C1 * pick(tx) + C1 * C1 * pick(txx)
            ok = good & np.isfinite(C0) & np.isfinite(C1)
            A_ = (np.where(ok, sse, 0) * mo).sum(-1); B_ = (np.where(ok, sst, 0) * mo).sum(-1)
            out.append(np.where(B_ > 0, 1 - A_ / B_, np.nan))
    return out

import numba

@numba.njit(cache=False, error_model="numpy")
def _kernel(m, n_, st_, stt_, sx_, sxt_, sxx_, sy_, sty_, syy_, sxy_, min_train, out):
    P, C, nb = sy_.shape[0], sy_.shape[1], m.shape[0]
    c0 = np.empty(7); c1 = np.empty(7); sxa = np.empty(7)
    for c in range(C):
        Tn = Tt = Ttt = Tnd = 0.0
        Tx = np.zeros(7); Txt = np.zeros(7); Txx = np.zeros(7)
        for b in range(nb):
            Tn += n_[c, b] * m[b]; Tt += st_[c, b] * m[b]; Ttt += stt_[c, b] * m[b]
            if m[b] > 0:
                Tnd += n_[c, b]
            for j in range(7):
                Tx[j] += sx_[c, j, b] * m[b]; Txt[j] += sxt_[c, j, b] * m[b]; Txx[j] += sxx_[c, j, b] * m[b]
        for p in range(P):
            Ty = Tty = Tyy = 0.0
            Txy = np.zeros(7)
            for b in range(nb):
                Ty += sy_[p, c, b] * m[b]; Tty += sty_[p, c, b] * m[b]; Tyy += syy_[p, c, b] * m[b]
                for j in range(7):
                    Txy[j] += sxy_[p, c, j, b] * m[b]
            A6 = B6 = Ac = Bc = A6d = B6d = Acd = Bcd = 0.0
            for o in range(nb):
                mo = m[o]
                if mo <= 0:
                    continue
                n = Tn - n_[c, o] * mo; st = Tt - st_[c, o] * mo; stt = Ttt - stt_[c, o] * mo
                sy = Ty - sy_[p, c, o] * mo; sty = Tty - sty_[p, c, o] * mo; syy = Tyy - syy_[p, c, o] * mo
                b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
                sa = sy - b0 * n - b1 * st
                saa = syy - 2 * b0 * sy - 2 * b1 * sty + b0 * b0 * n + 2 * b0 * b1 * st + b1 * b1 * stt
                best = 0; bv = np.inf
                for j in range(7):
                    sx = Tx[j] - sx_[c, j, o] * mo; sxt = Txt[j] - sxt_[c, j, o] * mo; sxx = Txx[j] - sxx_[c, j, o] * mo
                    sxa[j] = (Txy[j] - sxy_[p, c, j, o] * mo) - b0 * sx - b1 * sxt
                    c1[j] = (n * sxa[j] - sx * sa) / (n * sxx - sx * sx); c0[j] = (sa - c1[j] * sx) / n
                    if j < 6:
                        tsse = saa - 2 * c0[j] * sa - 2 * c1[j] * sxa[j] + c0[j] * c0[j] * n + 2 * c0[j] * c1[j] * sx + c1[j] * c1[j] * sxx
                        if np.isfinite(tsse) and tsse < bv:
                            best = j; bv = tsse
                if not n >= min_train:
                    continue
                dist_ok = Tnd - n_[c, o] >= min_train
                tn, tst, tstt = n_[c, o], st_[c, o], stt_[c, o]
                tsy, tsty, tsyy = sy_[p, c, o], sty_[p, c, o], syy_[p, c, o]
                sst = tsyy - 2 * b0 * tsy - 2 * b1 * tsty + b0 * b0 * tn + 2 * b0 * b1 * tst + b1 * b1 * tstt
                ta = tsy - b0 * tn - b1 * tst
                for k in range(2):
                    j = 6 if k == 0 else best
                    C0, C1 = c0[j], c1[j]
                    if not (np.isfinite(C0) and np.isfinite(C1)):
                        continue
                    tx, txx = sx_[c, j, o], sxx_[c, j, o]
                    txa = sxy_[p, c, j, o] - b0 * tx - b1 * sxt_[c, j, o]
                    sse = sst - 2 * C0 * ta - 2 * C1 * txa + C0 * C0 * tn + 2 * C0 * C1 * tx + C1 * C1 * txx
                    if k == 0:
                        A6 += sse * mo; B6 += sst * mo
                        if dist_ok:
                            A6d += sse * mo; B6d += sst * mo
                    else:
                        Ac += sse * mo; Bc += sst * mo
                        if dist_ok:
                            Acd += sse * mo; Bcd += sst * mo
            out[0, p, c] = 1 - A6 / B6 if B6 > 0 else np.nan
            out[1, p, c] = 1 - Ac / Bc if Bc > 0 else np.nan
            out[2, p, c] = 1 - A6d / B6d if B6d > 0 else np.nan
            out[3, p, c] = 1 - Acd / Bcd if Bcd > 0 else np.nan

def refit_r2_fast(m, xs, ys, distinct=False):
    out = kernel_all(m, xs, ys)
    return (out[2], out[3]) if distinct else (out[0], out[1])

def kernel_all(m, xs, ys):
    out = np.empty((4,) + ys["sy"].shape[:2])
    _kernel(np.asarray(m, float), xs["n"], xs["st"], xs["stt"], xs["sx"], xs["sxt"], xs["sxx"],
            ys["sy"], ys["sty"], ys["syy"], ys["sxy"], float(B.MIN_TRAIN), out)
    return out

def calibrate(r6, rc):
    g = r6 - rc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return g[0] - np.nanmean(g[1:], 0), g[0]

def refit_gain(m, xs, ys, chunk=40, fast=True):
    if fast:
        r6, rc = refit_r2_fast(m, xs, ys); g = r6 - rc
    else:
        g = []
        for i in range(0, len(ys["sy"]), chunk):
            r6, rc = refit_r2(m, xs, {k: v[i:i + chunk] for k, v in ys.items()})
            g.append(r6 - rc)
        g = np.concatenate(g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return g[0] - np.nanmean(g[1:], 0), g[0]

def cmean(d):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(d))

def direct_r2(y, Z, m, distinct=False):
    t = B.YEARS - 1985.0
    rows = np.concatenate([np.nonzero(Y.BLK == b)[0] for b in range(NB) for _ in range(int(m[b]))])
    yy, zz, tt, gg = y[rows], Z[:, rows], t[rows], Y.BLK[rows]
    ok = np.isfinite(yy) & np.isfinite(zz).all(0)
    acc = np.zeros((2, 2))
    for o in np.unique(gg):
        tr, te = ok & (gg != o), ok & (gg == o)
        if tr.sum() < B.MIN_TRAIN or not te.any() or (distinct and len(np.unique(rows[tr])) < B.MIN_TRAIN):
            continue
        D = np.column_stack([np.ones(tr.sum()), tt[tr]])
        b = np.linalg.lstsq(D, yy[tr], rcond=None)[0]; a = yy - b[0] - b[1] * tt
        fits = []
        for j in range(7):
            Dj = np.column_stack([np.ones(tr.sum()), zz[j, tr]]); cj = np.linalg.lstsq(Dj, a[tr], rcond=None)[0]
            r = a[tr] - Dj @ cj; fits.append((cj, r @ r))
        jb = int(np.argmin([f[1] for f in fits[:I6]]))
        for row, j in ((0, I6), (1, jb)):
            r = a[te] - fits[j][0][0] - fits[j][0][1] * zz[j, te]
            acc[row] += (r @ r, a[te] @ a[te])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(acc[:, 1] > 0, 1 - acc[:, 0] / acc[:, 1], np.nan)

_X, _YS, _M, _ST, _NY = None, None, None, None, None

def _draw(j):
    out = kernel_all(_M[j], _X, _YS); r = []
    keep = _NY @ _M[j] >= MIN_YIELD_YEARS
    for a, k in ((0, None), (2, None), (0, keep)):
        d, g = calibrate(out[a], out[a + 1])
        if k is not None:
            d, g = np.where(k, d, np.nan), np.where(k, g, np.nan)
        f = np.isfinite(d)
        r.append((cmean(d), cmean(g), int(f.sum()), int(len(set(_ST[f])))))
    return j, r

def _calib(c):
    t0 = time.time()
    X, Lg, _ = H.inputs(c, "record")
    ss = np.random.SeedSequence(H.PERM_SS).spawn(len(B.CROPS))[B.CROPS.index(c)]
    o = H.calibrated(H.DATA[c]["A"]["Yield"], H.DATA[c]["A"]["yield_trend"], X, Lg, ss, want_draws=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return c, dict(d=o["d"], foldkept=np.nanmean(o["dgr"], 1), seconds=time.time() - t0)

def setup(data_dir):
    import pandas as pd
    B.SCR = data_dir
    sha = B.check_inputs(("county_panel_r2.parquet", "county_index_monthly_r2.parquet"))
    cs = B.county_set(); cm = pd.read_csv(f"{B.R2}/panel/crop_month_by_county.csv")
    H.load(cs, cm)
    return sha

def published(L, c):
    return L[f"accum.{c}.l0_7.gain_m6_vs_benchmark.mean"]["value"], L[f"dur.{c}.yearblock.ci"]["value"]

def stage_selftest(data_dir):
    t_start = time.time(); sha = setup(data_dir); L = B.ledger(); M = Y.block_draws()
    with mp.get_context("fork").Pool(N_WORK) as pool:
        CAL = dict(pool.imap_unordered(_calib, ORDER))
    B.log(f"fold-kept reference path done ({time.time() - t_start:.0f}s)")
    rng = np.random.default_rng(20261204)
    res, gate = {}, {}
    for c in ORDER:
        t0 = time.time(); xs, ys = crop_sums(c); t_sums = time.time() - t0
        pmean, pci = published(L, c)
        t0 = time.time(); d1, g1 = refit_gain(np.ones(NB), xs, ys); t_one = time.time() - t0
        cal = CAL[c]
        both = np.isfinite(d1) | np.isfinite(cal["d"])
        gate[f"{c}.m1_mean"] = B.close(cmean(d1), pmean, TOL)
        gate[f"{c}.m1_per_county"] = B.close(np.nan_to_num(d1[both], nan=9e9), np.nan_to_num(cal["d"][both], nan=9e9), TOL)
        gate[f"{c}.foldkept_ci"] = B.close(B.ci95(cal["foldkept"]), pci, TOL)
        t0 = time.time(); d0, _ = refit_gain(M[0], xs, ys); t_draw = time.time() - t0
        gate[f"{c}.refit_differs_draw0"] = (bool(abs(cmean(d0) - cal["foldkept"][0]) > 1e-6), float(abs(cmean(d0) - cal["foldkept"][0])))

        X, Lg, _ = H.inputs(c, "record"); Z = np.concatenate([Lg, X[None]]); pan = perm_panels(c, 2)
        cty = rng.choice(len(X), 6, replace=False); dev = 0.0; devf = 0.0
        for j in (0, 1):
            y3 = {k: v[:3] for k, v in ys.items()}
            for r6, rc in (refit_r2(M[j], xs, y3), refit_r2_fast(M[j], xs, y3)):
                for p in range(3):
                    for i in cty:
                        dr = direct_r2(pan[p][i], Z[:, i], M[j])
                        dev = max(dev, float(np.nanmax(np.abs(np.nan_to_num(np.array([r6[p, i], rc[p, i]]), nan=9e9) - np.nan_to_num(dr, nan=9e9)))))

        y20 = {k: v[:20] for k, v in ys.items()}
        for mm in (M[0], M[1], np.eye(NB)[0] * 14 + np.eye(NB)[1]):
            a, b = np.stack(refit_r2(mm, xs, y20)), np.stack(refit_r2_fast(mm, xs, y20))
            same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
            devf = max(devf, B.close(np.nan_to_num(a, nan=9e9), np.nan_to_num(b, nan=9e9), 1e-12)[1] if same_nan else float("inf"))
        gate[f"{c}.rows_match"] = (dev <= TOL, dev)
        gate[f"{c}.kernel_equals_array_form"] = (devf <= 1e-12, devf)

        gate[f"{c}.plant_m1_gate_fed_draw0"] = (not B.close(cmean(d0), pmean, TOL)[0], abs(cmean(d0) - pmean))
        r6, rc = refit_r2(np.ones(NB), xs, {k: v[:1] for k, v in ys.items()})
        pdev = max(float(np.nanmax(np.abs(np.nan_to_num(np.array([r6[0, i], rc[0, i]]), nan=9e9)
                                          - np.nan_to_num(direct_r2(pan[0][i], Z[:, i], M[0]), nan=9e9)))) for i in cty)
        gate[f"{c}.plant_rows_fed_m1"] = (pdev > TOL, pdev)
        res[c] = dict(published_mean=pmean, refit_m1_mean=cmean(d1), raw_gain_m1_mean=cmean(g1), published_yearblock_ci=pci,
                      foldkept_ci_rerun=B.ci95(cal["foldkept"]), draw0=dict(refit=cmean(d0), foldkept=float(cal["foldkept"][0])),
                      n_counties=int(np.isfinite(d1).sum()), sampled_counties=[int(H.DATA[c]["fips"][i]) for i in cty],
                      foldkept_draw_means=cal["foldkept"],
                      seconds=dict(sums=t_sums, m1=t_one, one_draw=t_draw, calibrated=cal["seconds"]))
        B.log(f"{c}: {json.dumps({k: [bool(v[0]), v[1]] for k, v in gate.items() if k.startswith(c + '.')})} one draw {t_draw:.1f}s")
        del xs, ys
    out = dict(item="selftest of duration_yearblock_refit.py", inputs_sha256=sha, tol=TOL,
               gates={k: dict(pass_=bool(v[0]), max_abs_diff=v[1]) for k, v in gate.items()},
               pass_=bool(all(v[0] for v in gate.values())), crops=res,
               frozen=dict(n_perm=H.N_PERM, perm_seed=H.PERM_SS, year_blocks=dict(n=Y.N_DRAW, seed=Y.DRAW_SEED, blocks=NB)),
               seconds=time.time() - t_start)
    os.makedirs(OUT, exist_ok=True)
    with open(F_SELF, "w") as f:
        json.dump(B.jsonable(out), f, indent=1)
    B.log(f"selftest pass_={out['pass_']} ({out['seconds']:.0f}s)")
    assert out["pass_"], [k for k, v in gate.items() if not v[0]]

RULES = ("weighted", "distinct", "county40")
RULE_TEXT = dict(weighted="a fold is evaluated when its training years number at least 10 counted with their block multiplicities "
                          "(the weighted count, as resid_gram reads it under state_influence.ridge_features_w)",
                 distinct="a fold is evaluated when its training years number at least 10 counted with their block multiplicities "
                          "and at least 10 counted once each (distinct years of the blocks drawn), as no published fold fits on fewer than 10 actual years",
                 county40="a fold is evaluated under the weighted floor, and a county enters a draw only when its resampled yield years, "
                          f"counted with their block multiplicities, number at least {MIN_YIELD_YEARS} (the county-set rule, county_panel.MIN_YIELD_YEARS)")

def yield_years(c):
    f = np.isfinite(H.DATA[c]["A"]["Yield"])
    return np.stack([f[:, Y.BLK == b].sum(1) for b in range(NB)], 1).astype(float)

def distinct_gates(c, xs, ys, M):
    gate = {}
    a1 = kernel_all(np.ones(NB), xs, ys)
    gate["m1_rules_identical"] = (bool(np.array_equal(a1[:2], a1[2:], equal_nan=True)), float(np.nanmax(np.abs(a1[:2] - a1[2:]))))
    nt = yield_years(c).sum(1); d1 = calibrate(a1[0], a1[1])[0]
    gate["m1_county40_keeps_all"] = (bool(np.all(nt[np.isfinite(d1)] >= MIN_YIELD_YEARS)), int(nt[np.isfinite(d1)].min()))

    gate["plant_county41_drops_at_m1"] = (bool(np.any(nt[np.isfinite(d1)] < MIN_YIELD_YEARS + 1)), int(np.sum(nt[np.isfinite(d1)] < MIN_YIELD_YEARS + 1)))
    X, Lg, _ = H.inputs(c, "record"); Z = np.concatenate([Lg, X[None]]); pan = perm_panels(c, 2)
    y3 = {k: v[:3] for k, v in ys.items()}
    cty = list(np.random.default_rng(20261204).choice(len(X), 6, replace=False))
    dev, plant = 0.0, None
    for j in (0, 1, 1716):
        out = kernel_all(M[j], xs, y3)
        diff = np.nonzero(~np.isclose(out[0, 0], out[2, 0], equal_nan=True))[0]
        extra = [int(diff[0])] if len(diff) else []
        for i in cty + extra:
            for p in range(3):
                for a, dist in ((0, False), (2, True)):
                    dr = direct_r2(pan[p][i], Z[:, i], M[j], dist)
                    dev = max(dev, float(np.nanmax(np.abs(np.nan_to_num(out[a:a + 2, p, i], nan=9e9) - np.nan_to_num(dr, nan=9e9)))))
            if i in extra and plant is None:
                dr = direct_r2(pan[0][i], Z[:, i], M[j], True)
                pdev = float(np.nanmax(np.abs(np.nan_to_num(out[0:2, 0, i], nan=9e9) - np.nan_to_num(dr, nan=9e9))))
                plant = (pdev > TOL, pdev, dict(draw=j, county=int(H.DATA[c]["fips"][i])))
    gate["rows_match_both_rules"] = (dev <= TOL, dev)
    gate["plant_weighted_vs_distinct_rows"] = plant[:2] if plant else (False, None)
    return {k: dict(pass_=bool(v[0]), max_abs_diff=v[1]) for k, v in gate.items()}, (plant[2] if plant else None)

def stage_run(data_dir, n_draws, n_perm, crops):
    global _X, _YS, _M, _ST, _NY
    st = json.load(open(F_SELF))
    t_start = time.time(); sha = setup(data_dir)
    assert st["pass_"] and st["inputs_sha256"] == sha, "selftest not passed on these inputs: nothing is run"
    L = B.ledger(); Mall = Y.block_draws(); M = Mall[:n_draws]
    res = json.load(open(F_RUN))["crops"] if os.path.exists(F_RUN) else {}
    for c in crops:
        t0 = time.time(); xs, ys = crop_sums(c, n_perm)
        pmean, pci = published(L, c)
        a1 = kernel_all(np.ones(NB), xs, ys)
        d1, _ = calibrate(a1[0], a1[1]); m1 = cmean(d1)
        if n_perm == H.N_PERM:
            assert B.close(m1, pmean, TOL)[0], (c, m1, pmean)
        y20 = {k: v[:20] for k, v in ys.items()}
        kdev = max(B.close(np.nan_to_num(np.stack(refit_r2(Mall[j], xs, y20)), nan=9e9),
                           np.nan_to_num(kernel_all(Mall[j], xs, y20)[:2], nan=9e9), 1e-12)[1] for j in (0, 1))
        gates, plant_case = distinct_gates(c, xs, ys, Mall)
        gates["kernel_weighted_equals_array_form"] = dict(pass_=bool(kdev <= 1e-12), max_abs_diff=kdev)
        B.log(f"{c}: gates {json.dumps(gates)}")
        assert all(g["pass_"] for g in gates.values()), (c, gates)
        _X, _YS, _M, _ST, _NY = xs, ys, M, H.DATA[c]["fips"] // 1000, yield_years(c)
        R_ = {r: dict(v=np.full(n_draws, np.nan), g=np.full(n_draws, np.nan), nc=np.zeros(n_draws, int), ns=np.zeros(n_draws, int)) for r in RULES}
        with mp.get_context("fork").Pool(N_WORK) as pool:
            for k, (j, rr) in enumerate(pool.imap_unordered(_draw, range(n_draws), chunksize=5)):
                for r, (v, g, nc, ns) in zip(RULES, rr):
                    R_[r]["v"][j], R_[r]["g"][j], R_[r]["nc"][j], R_[r]["ns"][j] = v, g, nc, ns
                if k % 250 == 0:
                    B.log(f"{c} draw {k}/{n_draws} ({time.time() - t0:.0f}s)")
        fk = np.asarray(st["crops"][c]["foldkept_draw_means"], float)[:n_draws]
        n_states = int(len(set(_ST[np.isfinite(d1)])))
        res[c] = dict(m1_mean=m1, published_mean=pmean, published_yearblock_ci_foldkept_2000=pci, foldkept_ci_same_draws=B.ci95(fk),
                      foldkept_median_same_draws=float(np.median(fk)), n_draws=n_draws, n_perm=n_perm,
                      n_counties=int(np.isfinite(d1).sum()), n_states=n_states, gates=gates, plant_case=plant_case,
                      seconds=time.time() - t0)
        for r in RULES:
            v = R_[r]["v"]; f = np.isfinite(v)
            res[c][r] = dict(ci=B.ci95(v), draws_median=float(np.nanmedian(v)), share_draws_le0=float(np.mean(v[f] <= 0)),
                             n_draws_finite=int(f.sum()), counties_per_draw=[int(R_[r]["nc"].min()), int(R_[r]["nc"].max())],
                             states_per_draw=[int(R_[r]["ns"].min()), int(R_[r]["ns"].max())],
                             draws_beyond_1=int(np.sum(np.abs(v[f]) > 1)), percentiles_0_1_99_100=np.percentile(v[f], [0, 1, 99, 100]),
                             draw_means=v, draw_raw_gain_means=R_[r]["g"])
        out = dict(item="year-block interval of the calibrated six-month gain, fold fits refitted inside each draw",
                   inputs_sha256=sha, selftest=os.path.relpath(F_SELF, os.path.dirname(RESULTS)),
                   design=dict(draws=f"first {n_draws} of state_influence.block_draws (seed {Y.DRAW_SEED}, 15 five-year blocks)",
                               perms=f"first {n_perm} of the {H.N_PERM} permuted panels of duration_robustness.calibrated (seed {H.PERM_SS}), each refitted under the draw weights",
                               folds="distinct blocks drawn, held out with all copies; training years weighted by block multiplicity",
                               floor_rules=RULE_TEXT,
                               refitted="linear trend, regression on the 6-month value and on each 1-month value, best month by least weighted training error, for the observed and every permuted panel",
                               counties="every county of the crop enters each draw; a county with no evaluable fold in a draw has no value and is left out of that draw's mean (counties_per_draw, states_per_draw)",
                               workers=N_WORK),
                   crops=res, seconds=time.time() - t_start)
        with open(F_RUN, "w") as fh:
            json.dump(B.jsonable(out), fh, indent=1)
        B.log(f"{c}: refit ci weighted {res[c]['weighted']['ci']} distinct {res[c]['distinct']['ci']} county40 {res[c]['county40']['ci']} fold-kept same draws {res[c]['foldkept_ci_same_draws']} ({res[c]['seconds']:.0f}s)")
        del xs, ys

def keys(rules=RULES):
    d = json.load(open(F_RUN))
    g = ("the permutation-calibrated gain in held-out explained variance (blocked cvR2) of the 6-month ESMI 0-7 cm over the best "
         "single 1-month value of the same six months chosen inside each training fold, cross-county mean of the reference test")
    k = {}
    for c, r in d["crops"].items():
        cn, n = c.replace("_", " "), r["n_counties"]
        e = lambda v, df, u: dict(value=v, definition=df, n=n, source=SRC, line=LINE, unit=u)
        for rule in rules:
            s = r[rule]; nm = f"dur.{c}.yearblock_refit" + dict(weighted="", distinct="_distinct10", county40="_county40")[rule]
            k[nm + ".ci"] = e(s["ci"], f"{cn}: 95% interval (2.5th and 97.5th percentiles over the draws) of {g}, with the years resampled in the 15 five-year blocks of the fold "
                f"design ({'all' if r['n_draws'] == Y.N_DRAW else 'the first'} {r['n_draws']:,} draws of seed {Y.DRAW_SEED}) and the fold fits refitted inside each draw: folds over the distinct blocks drawn, "
                "training years weighted by their block multiplicity, the linear trend, the regressions, the in-fold choice of the best month and the calibration "
                f"on the first {r['n_perm']} permuted panels of seed {H.PERM_SS} all refitted under the draw weights; {RULE_TEXT[rule]}; each draw's mean is over "
                f"the counties of the crop with a value in that draw ({s['counties_per_draw'][0]} to {s['counties_per_draw'][1]} of {r['n_counties']} counties, "
                f"in {s['states_per_draw'][0]} to {s['states_per_draw'][1]} of the crop's {r['n_states']} states)", "R2")
            k[nm + ".median"] = e(s["draws_median"], f"{cn}: median over the draws of the cross-county mean of {nm}.ci", "R2")
        k[f"dur.{c}.yearblock_refit.n_draws"] = e(r["n_draws"], f"{cn}: year-block draws of dur.{c}.yearblock_refit.ci (the first of the 2,000 draws of seed {Y.DRAW_SEED})", "draws")
        k[f"dur.{c}.yearblock_refit.n_perm"] = e(r["n_perm"], f"{cn}: permuted yield panels refitted in each draw of dur.{c}.yearblock_refit.ci (the first of the 200 panels of seed {H.PERM_SS})", "permutations")
        if r["n_draws"] < Y.N_DRAW:
            k[f"dur.{c}.yearblock_refit.foldkept_ci_same_draws"] = e(r["foldkept_ci_same_draws"], f"{cn}: the fold-kept year-block interval (as dur.{c}.yearblock.ci) on the same first {r['n_draws']} draws", "R2")
    return k

def stage_diagnose():
    d = json.load(open(F_RUN)); st = json.load(open(F_SELF)); L = B.ledger()
    M = Y.block_draws(); nd = (M > 0).sum(1); out = {}
    for c, r in d["crops"].items():
        est = r["published_mean"]; raw0 = L[f"fig5.accum.{c}.raw_gain_mean"]["value"]; perm0 = L[f"fig5.accum.{c}.perm_gain_mean"]["value"]
        fk = np.asarray(st["crops"][c]["foldkept_draw_means"], float)[:r["n_draws"]]; k = nd[:r["n_draws"]]
        out[c] = dict(estimate=est, raw_gain_m1=raw0, perm_gain_m1=perm0)
        for rule in RULES:
            v = np.asarray(r[rule]["draw_means"], float); g = np.asarray(r[rule]["draw_raw_gain_means"], float)
            med = float(np.nanmedian(v)); sh = est - med
            by = {int(n): dict(draws=int((k == n).sum()), median=float(np.nanmedian(v[k == n])), foldkept_median=float(np.median(fk[k == n])))
                  for n in np.unique(k) if (k == n).sum() >= 20}
            out[c][rule] = dict(ci=r[rule]["ci"], median=med, estimate_minus_median=sh, ci_recentred=[x + sh for x in r[rule]["ci"]],
                                raw_gain_draw_median=float(np.nanmedian(g)), perm_part_draw_median=float(np.nanmedian(g - v)),
                                by_distinct_blocks=by)
    with open(os.path.join(OUT, "duration_yearblock_refit_diagnose.json"), "w") as f:
        json.dump(B.jsonable(dict(item="diagnosis of the refit draws (stored draws only)", source=os.path.basename(F_RUN), crops=out)), f, indent=1)
    for c, o in out.items():
        w = o["weighted"]
        print(c, f"est {o['estimate']:.4f} med {w['median']:.4f} recentred {[round(x, 4) for x in w['ci_recentred']]} raw m1 {o['raw_gain_m1']:.4f} "
              f"raw med {w['raw_gain_draw_median']:.4f} perm m1 {o['perm_gain_m1']:.4f} perm med {w['perm_part_draw_median']:.4f}",
              {n: round(b_["median"], 4) for n, b_ in w["by_distinct_blocks"].items()})

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "selftest":
        stage_selftest(sys.argv[2])
    elif st == "run":
        a = sys.argv
        opt = lambda f, dv: a[a.index(f) + 1] if f in a else dv
        stage_run(a[2], int(opt("--draws", Y.N_DRAW)), int(opt("--perms", H.N_PERM)), opt("--crops", ",".join(ORDER)).split(","))
    elif st == "diagnose":
        stage_diagnose()
    elif st == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0))
        if "--publish" in sys.argv:
            import publish_values
            publish_values.append(k); print("appended", len(k))
