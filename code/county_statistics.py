
"""County statistics: correlations of the ESMI with detrended yields, smoothing, blocked cross-validation, the distributed-lag regression and the climate indices, with a check of the helper functions against an independent computation.
Stages, in order: selftest, plants, regression, regression_planted, coupling, smoothing, cv, folds.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import sys, json, hashlib, time
import numpy as np

DATA = (WORK + "/scratch/inputs")
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
Y0, Y1 = 1950, 2021
WINDOWS = (1, 3, 6)

INDEX = "esmi"
RECORD = {INDEX: ("swvl1", "swvl2", "swvl3", "l0028")}
COMPARE = {}
MONTHS = ("eval", "aug", "annual", "maturity", "firr")
MIN_JOINT = 20

FDR_Q = 0.05
MIN_STATES = 10
N_BOOT, SEED = 2000, 20261116
CI = (2.5, 97.5)
ALLCROPS = "mean over the eligible crops of the per-crop cross-county value"
BLOCK, CV_MIN_TRAIN = 5, 10

LAGS = 6

RIDGE_GRID = np.logspace(-3, 3, 13)
LEADS = (0, 1, 2, 3)
TELE = ("ONI", "PDO", "AMO")
IRR_CLASSES = ("irrigated", "rainfed")
REGIONS = {
    "Corn Belt": (17, 18, 19, 26, 27, 29, 39, 55), "Gt Plains": (20, 31, 38, 40, 46, 48),
    "Delta/SE": (1, 5, 12, 13, 21, 22, 28, 37, 45, 47, 51, 54),
    "Eastern": (9, 10, 11, 23, 24, 25, 33, 34, 36, 42, 44, 50), "West": (4, 6, 8, 16, 30, 32, 35, 41, 49, 53, 56)}
REGION_SERIES = f"{INDEX}_swvl1_m03"

DROUGHT, N_SURR, J_CELLS_MAX = -1.0, 100, None

PLANT_R2, PLANT_SPRING_LAG, PLANT_CROP = 0.3, 4, "corn"
LEAK_FLAG = 0.005
def pass_regression(cmp): return all(v["equal"] for v in cmp)
def pass_fdr_shuffle(unc, bh): return 3.0 <= unc <= 7.0 and bh <= 1.0
def pass_no_excess_jaccard(pct): return pct <= 97.5
def pass_excess_jaccard(pct): return pct > 97.5
def pass_no_excess_b(ci): return not (ci[0] > 0)
def pass_excess_b(ci): return ci[0] > 0
def pass_spring_loading(w): return int(np.argmax(w)) == PLANT_SPRING_LAG and w[PLANT_SPRING_LAG] >= 0.5
def leak_flag(inflation): return inflation > LEAK_FLAG
INDEP_TOL = 1e-9

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "statistics")
PANEL_DIR = os.path.join(RES, "panel")
YEARS = np.arange(Y0, Y1 + 1)
T = len(YEARS)
NR, NC = 261, 590

def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)

def save(obj, name):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

def series_names(include_compare=True):
    out = [f"{m}_{L}_m{w:02d}" for m, Ls in RECORD.items() for L in Ls for w in WINDOWS]
    if include_compare:
        out += [f"{m}_{L}_m{w:02d}" for m, Ls in COMPARE.items() for L in Ls for w in WINDOWS]
    return out

def corr_rows(X, Y):
    ok = np.isfinite(X) & np.isfinite(Y)
    n = ok.sum(1)
    Xz = np.where(ok, X, 0.0); Yz = np.where(ok, Y, 0.0)
    mx = Xz.sum(1) / np.maximum(n, 1); my = Yz.sum(1) / np.maximum(n, 1)
    dx = np.where(ok, X - mx[:, None], 0.0); dy = np.where(ok, Y - my[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (dx * dy).sum(1) / np.sqrt((dx * dx).sum(1) * (dy * dy).sum(1))
    return r, n

def pvals(r, n):
    from scipy import stats
    with np.errstate(invalid="ignore", divide="ignore"):
        t = r * np.sqrt((n - 2) / np.clip(1 - r * r, 1e-300, None))
        return 2 * stats.t.sf(np.abs(t), n - 2)

def spearman_rows(X, Y):
    from scipy.stats import rankdata
    ok = np.isfinite(X) & np.isfinite(Y)
    Xm = np.where(ok, X, np.nan); Ym = np.where(ok, Y, np.nan)
    return corr_rows(rankdata(Xm, axis=1, nan_policy="omit"), rankdata(Ym, axis=1, nan_policy="omit"))[0]

def bh(p):
    from statsmodels.stats.multitest import multipletests
    out = np.zeros(len(p), bool); f = np.isfinite(p)
    if f.any():
        out[f] = multipletests(p[f], alpha=FDR_Q, method="fdr_bh")[0]
    return out

def load_panel():
    import pandas as pd
    return pd.read_parquet(os.path.join(DATA, "county_panel_r2.parquet"))

def crop_arrays(panel, crop, cols):
    p = panel[panel.crop == crop]
    fips = np.sort(p.FIPS.unique())
    ri = np.searchsorted(fips, p.FIPS.values); ti = p.year.values - Y0
    out = {}
    for c in cols:
        a = np.full((len(fips), T), np.nan); a[ri, ti] = p[c].values; out[c] = a
    return fips, fips // 1000, out

def monthly_arrays(crop, fips, names):
    import pyarrow.parquet as pq, pyarrow.compute as pc
    tb = pq.read_table(os.path.join(DATA, "county_index_monthly_r2.parquet"), columns=["FIPS", "crop", "year", "month"] + names,
                       filters=[("crop", "=", crop), ("year", ">=", Y0), ("year", "<=", Y1)])
    d = tb.to_pandas()
    d = d[d.FIPS.isin(fips)]
    ri = np.searchsorted(fips, d.FIPS.values); ti = (d.year.values - Y0) * 12 + d.month.values.astype(int) - 1
    out = {}
    for n in names:
        a = np.full((len(fips), T * 12), np.nan); a[ri, ti] = d[n].values; out[n] = a
    return out

def at_lag(M, evm, lag):
    t = (np.arange(T)[None, :] * 12 + (evm[:, None].astype(int) - 1) - lag)
    ok = t >= 0
    out = np.take_along_axis(M, np.clip(t, 0, None), 1)
    return np.where(ok, out, np.nan)

def window_mean(M, evm, k=3):
    return np.mean(np.stack([at_lag(M, evm, j) for j in range(k)]), 0)

def state_draws(state_sets):
    U = np.array(sorted(set().union(*state_sets)))
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(U), size=(N_BOOT, len(U)))
    cnt = np.zeros((N_BOOT, len(U)))
    np.add.at(cnt, (np.repeat(np.arange(N_BOOT), len(U)), idx.ravel()), 1)
    return U, cnt

def mult(U, cnt, states):
    return cnt[:, np.searchsorted(U, states)]

def boot_mean(v, M):
    f = np.isfinite(v)
    Mf = M[:, f]
    with np.errstate(invalid="ignore", divide="ignore"):
        b = Mf @ v[f] / Mf.sum(1)
    return b

def ci(b):
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, CI[0])), float(np.percentile(b, CI[1]))] if len(b) else [None, None]

def fold_masks(scheme):
    if scheme == "block":
        return [((YEARS - Y0) // BLOCK) == b for b in range(int(np.ceil(T / BLOCK)))]
    return [YEARS == y for y in YEARS]

def cv_simple(Yld, X, scheme, target=None, trend=None):
    tt = (YEARS - 1985.0)[None, :]
    ok = np.isfinite(Yld) & np.isfinite(X)
    sse = np.zeros(len(X)); sst = np.zeros(len(X)); obs, prd = [], []
    for test in fold_masks(scheme):
        tr = ok & ~test[None, :]; te = ok & test[None, :]
        n = tr.sum(1)
        good = n >= CV_MIN_TRAIN
        if target is None:
            st, stt = (tt * tr).sum(1), (tt * tt * tr).sum(1)
            sy, sty = np.where(tr, Yld, 0).sum(1), np.where(tr, Yld * tt, 0).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
            base = b0[:, None] + b1[:, None] * tt
            a = Yld - base
        else:
            base = trend; a = target
        ax = np.where(tr, a, 0); xx = np.where(tr, X, 0)
        sx, sa = xx.sum(1), ax.sum(1)
        sxx, sxa = (xx * xx).sum(1), (xx * ax).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            c1 = (n * sxa - sx * sa) / (n * sxx - sx * sx); c0 = (sa - c1 * sx) / n
        pred_a = c0[:, None] + c1[:, None] * X
        obs_a = (Yld - base) if target is None else target
        m = te & good[:, None] & np.isfinite(pred_a) & np.isfinite(obs_a)
        sse += np.where(m, (obs_a - pred_a) ** 2, 0).sum(1); sst += np.where(m, obs_a ** 2, 0).sum(1)
        obs.append(np.where(m, obs_a, np.nan)); prd.append(np.where(m, pred_a, np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = np.where(sst > 0, 1 - sse / sst, np.nan)
    O = np.concatenate(obs, 1); P = np.concatenate(prd, 1)
    r, n = corr_rows(O, P)
    return r2, r

def cv_comparator(Yld, X6, L, scheme="block"):
    tt = (YEARS - 1985.0)[None, :]
    ok = np.isfinite(Yld) & np.isfinite(X6) & np.isfinite(L).all(0)
    C = len(Yld)
    out = {}
    for name in ("m6", "comp"):
        out[name] = [np.zeros(C), np.zeros(C)]
    chosen = np.zeros((C, LAGS))
    for test in fold_masks(scheme):
        tr = ok & ~test[None, :]; te = ok & test[None, :]
        n = tr.sum(1); good = n >= CV_MIN_TRAIN
        st, stt = (tt * tr).sum(1), (tt * tt * tr).sum(1)
        sy, sty = np.where(tr, Yld, 0).sum(1), np.where(tr, Yld * tt, 0).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
        base = b0[:, None] + b1[:, None] * tt
        a = Yld - base
        def fit(X):
            ax = np.where(tr, a, 0); xx = np.where(tr, X, 0)
            sx, sa, sxx, sxa = xx.sum(1), ax.sum(1), (xx * xx).sum(1), (xx * ax).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                c1 = (n * sxa - sx * sa) / (n * sxx - sx * sx); c0 = (sa - c1 * sx) / n
            pa = c0[:, None] + c1[:, None] * X
            train_sse = np.where(tr, (a - pa) ** 2, 0).sum(1)
            return pa, train_sse
        p6, _ = fit(X6)
        fits = [fit(L[k]) for k in range(LAGS)]
        tsse = np.stack([f[1] for f in fits])
        best = np.argmin(np.where(np.isfinite(tsse), tsse, np.inf), 0)
        pc = np.take_along_axis(np.stack([f[0] for f in fits]), best[None, :, None], 0)[0]
        m = te & good[:, None]
        chosen[np.arange(C)[good], best[good]] += 1
        for name, pa in (("m6", p6), ("comp", pc)):
            mm = m & np.isfinite(pa)
            out[name][0] += np.where(mm, (a - pa) ** 2, 0).sum(1); out[name][1] += np.where(mm, a ** 2, 0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = {k: np.where(v[1] > 0, 1 - v[0] / v[1], np.nan) for k, v in out.items()}
    return r2["m6"], r2["comp"], chosen

def ridge_stats(Yld, L):
    ok = np.isfinite(Yld) & np.isfinite(L).all(0)
    blk = (YEARS - Y0) // BLOCK; nb = blk.max() + 1
    tt = (YEARS - 1985.0)
    C = len(Yld)
    Z = np.stack([np.ones(T), tt])
    X = np.where(ok[None], L, 0.0)
    y = np.where(ok, Yld, 0.0)
    w = ok.astype(float)
    S = {}
    Bm = np.stack([(blk == b).astype(float) for b in range(nb)])
    W = w[:, None, :] * Bm[None]
    S["n"] = W.sum(2)
    S["zz"] = np.einsum("cbt,it,jt->cbij", W, Z, Z)
    S["zy"] = np.einsum("cbt,it,ct->cbi", W, Z, y)
    S["zx"] = np.einsum("cbt,it,kct->cbik", W, Z, X)
    S["xx"] = np.einsum("cbt,kct,lct->cbkl", W, X, X)
    S["xy"] = np.einsum("cbt,kct,ct->cbk", W, X, y)
    S["yy"] = np.einsum("cbt,ct->cb", W, y * y)
    return S, nb

def _resid(S, sel):
    zz = S["zz"][:, sel].sum(1); zy = S["zy"][:, sel].sum(1); zx = S["zx"][:, sel].sum(1)
    xx = S["xx"][:, sel].sum(1); xy = S["xy"][:, sel].sum(1); yy = S["yy"][:, sel].sum(1); n = S["n"][:, sel].sum(1)
    det = zz[:, 0, 0] * zz[:, 1, 1] - zz[:, 0, 1] ** 2
    good = (n >= CV_MIN_TRAIN) & (det > 1e-9)
    inv = np.zeros_like(zz)
    inv[good, 0, 0] = zz[good, 1, 1] / det[good]; inv[good, 1, 1] = zz[good, 0, 0] / det[good]
    inv[good, 0, 1] = inv[good, 1, 0] = -zz[good, 0, 1] / det[good]
    gy = np.einsum("cij,cj->ci", inv, zy); G = np.einsum("cij,cjk->cik", inv, zx)
    Rxx = xx - np.einsum("cik,cil->ckl", zx, G)
    Rxy = xy - np.einsum("cik,ci->ck", zx, gy)
    Ryy = yy - np.einsum("ci,ci->c", zy, gy)
    g = good.astype(float)
    return dict(Rxx=Rxx * g[:, None, None], Rxy=Rxy * g[:, None], Ryy=Ryy * g, n=n * g, gy=gy, G=G, good=good)

def _test_parts(S, b, R):
    zz, zy, zx = S["zz"][:, b], S["zy"][:, b], S["zx"][:, b]
    xx, xy, yy = S["xx"][:, b], S["xy"][:, b], S["yy"][:, b]
    gy, G = R["gy"], R["G"]
    uu = yy - 2 * np.einsum("ci,ci->c", gy, zy) + np.einsum("ci,cij,cj->c", gy, zz, gy)
    vu = xy - np.einsum("cik,ci->ck", G, zy) - np.einsum("cik,ci->ck", zx, gy) + np.einsum("cik,cij,cj->ck", G, zz, gy)
    vv = xx - np.einsum("cik,cil->ckl", G, zx) - np.einsum("cik,cil->ckl", zx, G) + np.einsum("cik,cij,cjl->ckl", G, zz, G)
    g = R["good"].astype(float)
    return uu * g, vu * g[:, None], vv * g[:, None, None]

def ridge_prepare(S, nb):
    parts, layout = [], []
    allb = np.ones(nb, bool)
    for o in range(nb):
        so = allb.copy(); so[o] = False
        R = _resid(S, so)
        parts += [R["Rxx"].reshape(len(R["n"]), -1), R["Rxy"], R["Ryy"][:, None], R["n"][:, None]]
        layout.append(("outer", o))
        for i in range(nb):
            if i == o:
                continue
            si = so.copy(); si[i] = False
            Ri = _resid(S, si)
            uu, vu, vv = _test_parts(S, i, Ri)
            parts += [Ri["Rxx"].reshape(len(Ri["n"]), -1), Ri["Rxy"], Ri["Ryy"][:, None], Ri["n"][:, None],
                      uu[:, None], vu, vv.reshape(len(uu), -1)]
            layout.append(("inner", o, i))
    return np.concatenate(parts, 1), layout

def ridge_solve(F, layout, nb):
    B = F.shape[0]; pos = 0
    I6 = np.eye(LAGS)
    def take(k):
        nonlocal pos
        v = F[:, pos:pos + k]; pos += k; return v
    outer_coef = []
    lam_chosen = []
    cur = None
    for item in layout:
        if item[0] == "outer":
            if cur is not None:
                outer_coef.append(finish(cur)); lam_chosen.append(cur["lam"])
            Rxx = take(36).reshape(B, 6, 6); Rxy = take(6); Ryy = take(1)[:, 0]; n = take(1)[:, 0]
            cur = dict(Rxx=Rxx, Rxy=Rxy, Ryy=Ryy, n=n, sse=np.zeros((B, len(RIDGE_GRID))))
        else:
            Rxx = take(36).reshape(B, 6, 6); Rxy = take(6); Ryy = take(1)[:, 0]; n = take(1)[:, 0]
            uu = take(1)[:, 0]; vu = take(6); vv = take(36).reshape(B, 6, 6)
            braw = std_coef(Rxx, Rxy, Ryy, n, raw=True)
            cur["sse"] += uu[:, None] - 2 * np.einsum("blk,bk->bl", braw, vu) + np.einsum("blk,bkm,blm->bl", braw, vv, braw)
    outer_coef.append(finish(cur)); lam_chosen.append(cur["lam"])
    return np.mean(np.stack(outer_coef), 0), np.stack(lam_chosen, 1)

def std_coef(Rxx, Rxy, Ryy, n, raw=False, lam_idx=None):
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.sqrt(np.einsum("bkk->bk", Rxx) / n[:, None]); sy = np.sqrt(Ryy / n)
        R = Rxx / (n[:, None, None] * s[:, :, None] * s[:, None, :]); r = Rxy / (n[:, None] * s * sy[:, None])
    lams = RIDGE_GRID if lam_idx is None else RIDGE_GRID[lam_idx][:, None]
    if lam_idx is None:
        M = R[:, None] + lams[None, :, None, None] * np.eye(LAGS)[None, None]
        b = np.linalg.solve(M, np.repeat(r[:, None, :, None], len(lams), 1))[..., 0]
        return b * (sy[:, None, None] / s[:, None, :]) if raw else b
    M = R + RIDGE_GRID[lam_idx][:, None, None] * np.eye(LAGS)[None]
    return np.linalg.solve(M, r[..., None])[..., 0]

def finish(cur):
    li = np.argmin(cur["sse"], 1)
    cur["lam"] = li
    return std_coef(cur["Rxx"], cur["Rxy"], cur["Ryy"], cur["n"], lam_idx=li)

def lag_summary(coef):
    a = np.abs(coef)
    w = a / a.sum(-1, keepdims=True)
    return w, (w * np.arange(LAGS)).sum(-1)

def ridge_run(Yld, L, M):
    S, nb = ridge_stats(Yld, L)
    Fc, layout = ridge_prepare(S, nb)
    Wt = np.vstack([np.ones((1, Fc.shape[0])), M])
    F = Wt @ Fc
    coef, lam = ridge_solve(F, layout, nb)
    w, ml = lag_summary(coef)
    return coef, w, ml, lam

def jacc(D1, D6, ok):
    inter = (D1 & D6 & ok).sum(0); uni = ((D1 | D6) & ok).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(uni > 0, inter / uni, np.nan)

def restd_runmean(X):
    c = np.cumsum(np.nan_to_num(X), 0); k = np.cumsum(np.isfinite(X), 0)
    s = np.full_like(X, np.nan)
    s[5:] = np.where((k[5:] - np.r_[np.zeros((1, X.shape[1])), k[:-6]]) == 6,
                     (c[5:] - np.r_[np.zeros((1, X.shape[1])), c[:-6]]) / 6, np.nan)
    yr = Y0 + np.arange(len(X)) // 12
    out = np.empty_like(s)
    for m in range(12):
        t = np.arange(m, len(X), 12); b = t[(yr[t] >= 1991) & (yr[t] <= 2020)]
        mu, sd = np.nanmean(s[b], 0), np.nanstd(s[b], 0)
        out[t] = (s[t] - mu) / sd
    return out

def aaft(X, rng):
    n = len(X)
    order = np.argsort(X, 0); srt = np.take_along_axis(X, order, 0)
    g = np.sort(rng.standard_normal(X.shape), 0)
    ranks = np.argsort(order, 0)
    G = np.take_along_axis(g, ranks, 0)
    F = np.fft.rfft(G, axis=0)
    ph = rng.uniform(0, 2 * np.pi, F.shape); ph[0] = 0
    if n % 2 == 0:
        ph[-1] = 0
    S = np.fft.irfft(np.abs(F) * np.exp(1j * (np.angle(F) + ph)), n=n, axis=0)
    return np.take_along_axis(srt, np.argsort(np.argsort(S, 0), 0), 0)

_JX = _JW = None

def _jinit(X, w):
    global _JX, _JW
    _JX, _JW = X, w

def _one_surrogate(seed):
    S = aaft(_JX, np.random.default_rng(seed)); RS = restd_runmean(S); okS = np.isfinite(RS)
    v = jacc(S < DROUGHT, RS < DROUGHT, okS); f = np.isfinite(v)
    return float((v[f] * _JW[f]).sum() / _JW[f].sum())

def jaccard_test(X1, X6, w, rng, n_surr=N_SURR):
    ok = np.isfinite(X1) & np.isfinite(X6)
    obs = jacc(X1 < DROUGHT, X6 < DROUGHT, ok)
    R1 = restd_runmean(X1); ok1 = np.isfinite(X1) & np.isfinite(R1)
    ref1 = jacc(X1 < DROUGHT, R1 < DROUGHT, ok1)
    def wm(v):
        f = np.isfinite(v); return float((v[f] * w[f]).sum() / w[f].sum())

    from concurrent.futures import ProcessPoolExecutor
    seeds = np.random.SeedSequence(int(rng.integers(2**63))).spawn(n_surr)
    with ProcessPoolExecutor(min(n_surr, max(1, (os.cpu_count() or 2) - 4)), initializer=_jinit, initargs=(X1, w)) as ex:
        sur = np.array(list(ex.map(_one_surrogate, seeds)))
    o = wm(obs)
    return dict(observed=o, ref_runmean=wm(ref1), surrogate_mean=float(sur.mean()), surrogate_p2_5=float(np.percentile(sur, 2.5)),
                surrogate_p97_5=float(np.percentile(sur, 97.5)), percentile=float(100 * (sur <= o).mean()), n_surrogates=n_surr)

def stage_selftest():
    rng = np.random.default_rng(1)
    C = 300
    tt = YEARS - 1985.0
    sig = rng.standard_normal((C, T))
    Y = 50 + 0.8 * tt[None] + 3 * sig + rng.standard_normal((C, T))
    r, n = corr_rows(sig, Y - (50 + 0.8 * tt[None]))
    from scipy import stats
    r0 = stats.pearsonr(sig[0], (Y - (50 + 0.8 * tt[None]))[0])
    ok_r = abs(r[0] - r0[0]) < 1e-12 and abs(pvals(r[:1], n[:1])[0] - r0[1]) < 1e-9
    rho = spearman_rows(sig, Y)
    ok_rho = abs(rho[1] - stats.spearmanr(sig[1], Y[1])[0]) < 1e-12
    r2b, _ = cv_simple(Y, sig, "block"); r2l, _ = cv_simple(Y, sig, "loyo")
    ok_cv = 0.8 < np.nanmean(r2b) < 0.95 and 0.8 < np.nanmean(r2l) < 0.95

    L = rng.standard_normal((LAGS, C, T))
    Y2 = 10 + 0.3 * tt[None] + 2 * L[2] + rng.standard_normal((C, T)) + rng.standard_normal((C, 1)) * 5
    M = np.ones((3, C))
    coef, w, ml, lam = ridge_run(Y2, L, M)
    ok_ridge = int(np.argmax(w[0])) == 2 and w[0, 2] > 0.8

    X6 = L.mean(0)
    Y3 = 10 + 0.3 * tt[None] + 2 * L[1] + rng.standard_normal((C, T))
    a6, ac, ch = cv_comparator(Y3, X6, L)
    Y4 = 10 + 0.3 * tt[None] + 4 * X6 + rng.standard_normal((C, T))
    further, bc, _ = cv_comparator(Y4, X6, L)
    ok_comp = np.nanmean(a6 - ac) < 0 and np.nanmean(further - bc) > 0 and ch[:, 1].sum() / ch.sum() > 0.9

    X1 = rng.standard_normal((T * 12, 400)); X6s = restd_runmean(X1)
    jt = jaccard_test(X1, X6s, np.ones(400), rng, n_surr=40)
    je = jaccard_test(X1, X1.copy(), np.ones(400), rng, n_surr=40)
    ok_j = pass_no_excess_jaccard(jt["percentile"]) and pass_excess_jaccard(je["percentile"])
    out = dict(pearson=ok_r, spearman=ok_rho, cv=ok_cv, cv_block=float(np.nanmean(r2b)), ridge=ok_ridge, ridge_w=w[0].tolist(),
               comparator=ok_comp, comp_gain_lag1=float(np.nanmean(a6 - ac)), comp_gain_even=float(np.nanmean(further - bc)),
               jaccard_noise=jt, jaccard_equal=je, jaccard=ok_j)
    out["pass"] = bool(ok_r and ok_rho and ok_cv and ok_ridge and ok_comp and ok_j)
    save(out, "selftest.json"); log(json.dumps({k: v for k, v in out.items() if not isinstance(v, (dict, list))}, default=str))
    return out

def synthetic_yields(Yld, trend, anom, signal, rng):
    sd = np.nanstd(anom, 1, keepdims=True)
    e = rng.standard_normal(Yld.shape)
    if signal is None:
        z = np.zeros_like(Yld); share = 0.0
    else:
        mu = np.nanmean(signal, 1, keepdims=True); s = np.nanstd(signal, 1, keepdims=True)
        z = (signal - mu) / s; share = PLANT_R2
    out = trend + sd * (np.sqrt(share) * z + np.sqrt(1 - share) * e)
    return np.where(np.isfinite(Yld), out, np.nan)

def lag_stack(Mm, evm):
    return np.stack([at_lag(Mm, evm, k) for k in range(LAGS)])

def stage_plants():
    panel = load_panel()
    rng = np.random.default_rng(SEED + 1)
    out = {}

    unc = bhn = tot = 0
    for c in CROPS:
        fips, st, A = crop_arrays(panel, c, ["yield_anomaly", f"{INDEX}_swvl1_m01__eval"])
        Ysh = A["yield_anomaly"].copy()
        for i in range(len(Ysh)):
            f = np.isfinite(Ysh[i]); Ysh[i, f] = rng.permutation(Ysh[i, f])
        r, n = corr_rows(A[f"{INDEX}_swvl1_m01__eval"], Ysh); p = pvals(r, n)
        unc += int((p < 0.05).sum()); bhn += int(bh(p).sum()); tot += int(np.isfinite(p).sum())
    out["fdr_shuffle"] = dict(uncorrected_pct=100 * unc / tot, bh_pct=100 * bhn / tot, n=tot)
    out["fdr_shuffle"]["pass"] = pass_fdr_shuffle(out["fdr_shuffle"]["uncorrected_pct"], out["fdr_shuffle"]["bh_pct"])

    fips, st, A = crop_arrays(panel, PLANT_CROP, ["Yield", "yield_trend", "yield_anomaly", "eval_month", f"{INDEX}_swvl1_m06__eval"])
    evm = np.nanmax(A["eval_month"], 1)
    Mm = monthly_arrays(PLANT_CROP, fips, [f"{INDEX}_swvl1_m01"])[f"{INDEX}_swvl1_m01"]
    L = lag_stack(Mm, evm)
    states = [set(st)]
    U, cnt = state_draws(states); M = mult(U, cnt, st)
    res = {}
    for name, sig in (("noise", None), ("spring", L[PLANT_SPRING_LAG]), ("even", np.mean(L, 0))):
        Ys = synthetic_yields(A["Yield"], A["yield_trend"], A["yield_anomaly"], sig, rng)
        a6, ac, ch = cv_comparator(Ys, A[f"{INDEX}_swvl1_m06__eval"], L)
        g = a6 - ac
        res[name] = dict(mean_gain=float(np.nanmean(g)), ci=ci(boot_mean(g, M)),
                         comparator_lag_share=(ch.sum(0) / ch.sum()).tolist())
        if name == "spring":
            coef, w, ml, lam = ridge_run(Ys, L, M[:200])
            res[name]["lag_weights"] = w[0].tolist(); res[name]["weighted_mean_lag"] = float(ml[0])
            res[name]["pass_loading"] = pass_spring_loading(w[0])
    res["noise"]["pass"] = pass_no_excess_b(res["noise"]["ci"])
    res["spring"]["pass"] = pass_no_excess_b(res["spring"]["ci"]) and res["spring"]["pass_loading"]
    res["even"]["pass"] = pass_excess_b(res["even"]["ci"])
    out["comparator"] = res

    Ys = synthetic_yields(A["Yield"], A["yield_trend"], A["yield_anomaly"], np.mean(L, 0), rng)
    tr_all = np.full_like(Ys, np.nan); an_all = np.full_like(Ys, np.nan)
    tt = YEARS - 1985.0
    for i in range(len(Ys)):
        f = np.isfinite(Ys[i])
        b = np.polyfit(tt[f], Ys[i, f], 1); tr_all[i, f] = np.polyval(b, tt[f]); an_all[i, f] = Ys[i, f] - tr_all[i, f]
    X = A[f"{INDEX}_swvl1_m06__eval"]
    proper = np.nanmean(cv_simple(Ys, X, "block")[0]); leak = np.nanmean(cv_simple(Ys, X, "block", target=an_all, trend=tr_all)[0])
    out["leakage_synthetic"] = dict(proper=float(proper), leak=float(leak), inflation=float(leak - proper),
                                    flagged=leak_flag(leak - proper), control_flagged=leak_flag(0.0))
    out["leakage_synthetic"]["pass"] = bool(out["leakage_synthetic"]["flagged"] and not out["leakage_synthetic"]["control_flagged"])
    out["pass"] = bool(out["fdr_shuffle"]["pass"] and all(v["pass"] for v in res.values()) and out["leakage_synthetic"]["pass"])
    save(out, "plants.json"); log(json.dumps(out, default=str)[:1500])
    return out

def family_stats(X, Y):
    r, n = corr_rows(X, Y)
    r = np.where(n >= MIN_JOINT, r, np.nan)
    p = pvals(r, n)
    rho = np.where(n >= MIN_JOINT, spearman_rows(X, Y), np.nan)
    return r, n, p, rho

def stage_regression(plant=False):
    from scipy import stats as ss
    panel = load_panel()
    cmp = []
    for c in CROPS:
        cols = ["yield_anomaly"] + [f"{INDEX}_swvl1_m{w:02d}__eval" for w in WINDOWS]
        fips, st, A = crop_arrays(panel, c, cols)
        Y0_ = A["yield_anomaly"]; Y = Y0_.copy(); f0 = None
        if plant and c == "sorghum":
            i0 = int(np.nonzero(np.isfinite(Y).sum(1) >= 40)[0][0]); f0 = int(fips[i0])
            Y[i0] = A[f"{INDEX}_swvl1_m01__eval"][i0]
        for w in WINDOWS:
            X = A[f"{INDEX}_swvl1_m{w:02d}__eval"]
            r, n = corr_rows(X, Y); ok = n >= 40
            r, n = r[ok], n[ok]; p = pvals(r, n); N = len(r)
            mine = dict(N=N, mean_r2=float(np.mean(r * r)), unc=100 * float((p < 0.05).mean()), bh=100 * float(bh(p).mean()),
                        bonf=100 * float((p < 0.05 / N).mean()))
            rr, pp = [], []
            for k in range(len(fips)):
                m = np.isfinite(X[k]) & np.isfinite(Y0_[k])
                if m.sum() >= 40:
                    t = ss.pearsonr(X[k][m], Y0_[k][m]); rr.append(float(t[0])); pp.append(float(t[1]))
            rr, pp = np.array(rr), np.array(pp); N2 = len(rr)
            o = np.argsort(pp); q = pp[o] * N2 / np.arange(1, N2 + 1)
            q = np.minimum.accumulate(q[::-1])[::-1]; sig = np.empty(N2, bool); sig[o] = q <= FDR_Q
            ref = dict(N=N2, mean_r2=float(np.mean(rr * rr)), unc=100 * float((pp < 0.05).mean()), bh=100 * float(sig.mean()),
                       bonf=100 * float((pp < 0.05 / N2).mean()))
            eq = all(abs(mine[k] - ref[k]) < 1e-9 for k in ref)
            cmp.append(dict(crop=c, window=f"m{w:02d}", mine=mine, table=ref, equal=bool(eq), planted_fips=f0))
    out = dict(rows=cmp, n_equal=sum(c["equal"] for c in cmp), pass_=pass_regression(cmp), planted=plant,
               reference="independent per-county scipy.stats.pearsonr with the BH step-up written out")
    if plant:
        out["plant_fires"] = not out["pass_"]
    save(out, "regression_planted.json" if plant else "regression.json")
    log(f"regression planted={plant}: {out['n_equal']} of {len(cmp)} equal")
    if (plant and out["pass_"]) or (not plant and not out["pass_"]):
        sys.exit(1)
    return out

def eligible(panel):
    st = {c: int(panel.loc[panel.crop == c, "State_FIPS"].nunique()) for c in CROPS}
    return [c for c in CROPS if st[c] >= MIN_STATES], st

def stage_coupling():
    import pandas as pd
    panel = load_panel()
    elig, nst = eligible(panel)
    names = series_names()
    cols = [f"{n}__{m}" for n in names for m in MONTHS]
    irr = pd.read_csv(os.path.join(PANEL_DIR, "irrigated_share_by_county.csv"))
    arrays, statesets = {}, []
    for c in CROPS:
        fips, st, A = crop_arrays(panel, c, ["yield_anomaly", "crop_area_km2"] + cols)
        arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = state_draws(statesets)
    percounty, summ, boot_cache = [], {}, {}
    for c in CROPS:
        fips, st, A = arrays[c]
        M = mult(U, cnt, st)
        icls = irr[irr.crop == c].set_index("FIPS").reindex(fips).irrigated_class.values
        for col in cols:
            n_, mo = col.split("__"); meth = n_.rsplit("_", 2)[0]; layer = n_.rsplit("_", 2)[1]; ts = n_.rsplit("_", 1)[1]
            r, n, p, rho = family_stats(A[col], A["yield_anomaly"])
            sig = bh(p)
            key = (meth, c, layer, ts, mo)
            b = boot_mean(r, M)
            boot_cache[key] = b
            f = np.isfinite(r)
            summ[key] = dict(n_counties=int(f.sum()), mean_r=float(np.mean(r[f])), mean_r_ci=ci(b), median_r=float(np.median(r[f])),
                             share_neg=float(100 * (r[f] < 0).mean()), mean_rho=float(np.nanmean(rho[f])),
                             fdr_share=float(100 * sig[f].mean()), uncorrected_share=float(100 * (p[f] < 0.05).mean()),
                             mean_r2=float(np.mean(r[f] ** 2)), mean_abs_r=float(np.mean(np.abs(r[f]))),
                             n_joint_min=int(n[f].min()), n_below_40=int((n[f] < 40).sum()))
            for cl in IRR_CLASSES:
                mm = f & (icls == cl)
                summ[key][f"{cl}_n"] = int(mm.sum())
                summ[key][f"{cl}_mean_r"] = float(np.mean(r[mm])) if mm.any() else None
            if mo in ("eval", "aug", "annual"):
                percounty.append(pd.DataFrame(dict(crop=c, FIPS=fips, series=n_, month=mo, r=r, n=n, p=p, rho=rho, bh_sig=sig,
                                                   irrigated_class=icls)))
    df = pd.concat(percounty, ignore_index=True)
    df.to_csv(os.path.join(OUT, "coupling_per_county.csv.gz"), index=False, compression="gzip")
    rows = [dict(method=k[0], crop=k[1], layer=k[2], ts=k[3], month=k[4], **v) for k, v in summ.items()]
    sm = pd.DataFrame(rows); sm["mean_r_ci_lo"] = sm.mean_r_ci.map(lambda v: v[0]); sm["mean_r_ci_hi"] = sm.mean_r_ci.map(lambda v: v[1])
    sm.drop(columns="mean_r_ci").to_csv(os.path.join(OUT, "coupling_summary.csv"), index=False)

    allc, ldiff = {}, {}
    for L in RECORD[INDEX]:
        for w in WINDOWS:
            for mo in MONTHS:
                allc[f"{INDEX}.{L}.m{w:02d}.{mo}"] = float(np.mean([summ[(INDEX, c, L, f"m{w:02d}", mo)]["mean_r"] for c in elig]))
    for c in CROPS:
        for w in WINDOWS:
            d = boot_cache[(INDEX, c, "l0028", f"m{w:02d}", "eval")] - boot_cache[(INDEX, c, "swvl1", f"m{w:02d}", "eval")]
            ldiff[f"{c}.m{w:02d}"] = dict(diff=summ[(INDEX, c, "l0028", f"m{w:02d}", "eval")]["mean_r"] - summ[(INDEX, c, "swvl1", f"m{w:02d}", "eval")]["mean_r"],
                                          ci=ci(d))

    sign = {}
    for c in CROPS:
        for mo in ("eval", "aug"):
            r1 = df[(df.crop == c) & (df.series == f"{INDEX}_swvl1_m01") & (df.month == mo)].set_index("FIPS").r
            for w in (3, 6):
                rw = df[(df.crop == c) & (df.series == f"{INDEX}_swvl1_m{w:02d}") & (df.month == mo)].set_index("FIPS").r.reindex(r1.index)
                f = np.isfinite(r1) & np.isfinite(rw)
                g2 = (rw ** 2 - r1 ** 2)[f]; ga = (rw.abs() - r1.abs())[f]; neg = (rw < 0)[f]
                pos2, posa = g2 > 0, ga > 0
                sign[f"{c}.m{w:02d}.{mo}"] = dict(
                    n_gain_r2=int(pos2.sum()), count_share_neg_r2=float(100 * neg[pos2].mean()) if pos2.any() else None,
                    dr2_share_from_neg_r=float(100 * g2[pos2 & neg].sum() / g2[pos2].sum()) if pos2.any() else None,
                    gain_share_from_neg_r=float(100 * ga[posa & neg].sum() / ga[posa].sum()) if posa.any() else None,
                    sign_agreement_pct=float(100 * (np.sign(rw[f]) == np.sign(r1[f])).mean()))

    weighting = stage_weighting(panel, arrays)

    tele = stage_tele(panel, arrays, U, cnt)

    out = dict(eligible_crops=elig, n_states=nst, allcrops=allc, layer_diff=ldiff, signsplit=sign, weighting=weighting,
               telecon=tele, n_families=len(summ))
    save(out, "coupling.json")
    log(f"coupling: {len(summ)} families; eligible {elig}")
    return out

def stage_weighting(panel, arrays):
    import scipy.sparse as sp, netCDF4
    z = np.load(os.path.join(PANEL_DIR, "county_cell_weights.npz"))
    A = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    A = A.multiply(1 / np.asarray(A.sum(1))).tocsr()
    rowpos = {f: i for i, f in enumerate(z["fips"])}
    out = {}
    for w in WINDOWS:
        with netCDF4.Dataset(os.path.join(DATA, INDEX_GRID.format(L="swvl1", w=w))) as d:
            X = np.ma.filled(d["index"][:].astype(np.float64), np.nan)
        X = np.moveaxis(X, -1, 0).reshape(X.shape[-1], -1) if X.shape[0] == NR else X.reshape(X.shape[0], -1)
        X = X[: T * 12]
        fin = np.isfinite(X)
        num = A @ np.where(fin, X, 0).T; den = A @ fin.T.astype(float)
        Uni = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        for c in CROPS:
            fips, st, Ar = arrays[c]
            evm = panel_eval(panel, c, fips)
            Uc = Uni[[rowpos[f] for f in fips]]
            u = at_lag(Uc, evm, 0)
            wv = Ar[f"{INDEX}_swvl1_m{w:02d}__eval"]
            rwu, _ = corr_rows(wv, u)
            ru, n = corr_rows(u, Ar["yield_anomaly"]); ru = np.where(n >= MIN_JOINT, ru, np.nan)
            rw_, n2 = corr_rows(wv, Ar["yield_anomaly"]); rw_ = np.where(n2 >= MIN_JOINT, rw_, np.nan)
            out[f"{c}.m{w:02d}"] = dict(median_r_weighted_uniform=float(np.nanmedian(rwu)), mean_r_uniform=float(np.nanmean(ru)),
                                        mean_r_weighted=float(np.nanmean(rw_)), n=int(np.isfinite(rwu).sum()))
    return out

def panel_eval(panel, crop, fips):
    e = panel[panel.crop == crop].groupby("FIPS").eval_month.first()
    return e.reindex(fips).values.astype(float)

def stage_tele(panel, arrays, U, cnt):
    import pandas as pd
    ci_ = pd.read_csv(os.path.join(DATA, "merged_climate_indices_ONI_PDO_AMO.csv"), parse_dates=["Date"])
    ci_ = ci_[(ci_.Date.dt.year >= Y0) & (ci_.Date.dt.year <= Y1)].sort_values("Date")
    assert len(ci_) == T * 12 and (ci_.Date.dt.month.values == np.tile(np.arange(1, 13), T)).all()
    out = {}
    for c in CROPS:
        fips, st, A = arrays[c]
        evm = panel_eval(panel, c, fips)
        M = mult(U, cnt, st)
        for k in TELE:
            Mk = np.repeat(ci_[k].values[None, :].astype(float), len(fips), 0)
            x = window_mean(Mk, evm, 3)
            r, n = corr_rows(x, A["yield_anomaly"]); r = np.where(n >= MIN_JOINT, r, np.nan)
            out[f"{c}.{k.lower()}"] = dict(mean_r=float(np.nanmean(r)), ci=ci(boot_mean(r, M)), share_neg=float(100 * (r[np.isfinite(r)] < 0).mean()))
    return out

def stage_smoothing():
    import netCDF4
    def g(fn):
        with netCDF4.Dataset(os.path.join(DATA, fn)) as d:
            X = np.ma.filled(d["index"][:].astype(np.float64), np.nan)
        return (np.moveaxis(X, -1, 0).reshape(X.shape[-1], -1) if X.shape[0] == NR else X.reshape(X.shape[0], -1))[: T * 12]
    X1, X6 = g(INDEX_GRID.format(L="swvl1", w=1)), g(INDEX_GRID.format(L="swvl1", w=6))
    F = np.load(os.path.join(DATA, "cropfrac_0p1_1950_2021.npz"))["frac"]
    w = F.sum(0).mean(0)
    dom = _BP.read_domain(os.path.join(DATA, _BP.MASK))
    cells = np.nonzero(dom & (w > 0) & np.isfinite(X1).all(0))[0]
    rng = np.random.default_rng(SEED + 2)
    res = jaccard_test(X1[:, cells], X6[:, cells], w[cells], rng)
    res["n_cells"] = int(len(cells)); res["weight_sum"] = float(w[cells].sum())

    Z = rng.standard_normal((T * 12, len(cells)))
    pn = jaccard_test(Z, restd_runmean(Z), w[cells], rng)
    pe = jaccard_test(X1[:, cells], X1[:, cells].copy(), w[cells], rng)
    res["plant_noise"] = pn; res["plant_equal"] = pe
    res["plant_pass"] = bool(pass_no_excess_jaccard(pn["percentile"]) and pass_excess_jaccard(pe["percentile"]))
    save(res, "smoothing.json"); log(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, default=str))
    return res

def stage_cv():
    import pandas as pd
    panel = load_panel()
    elig, nst = eligible(panel)
    arrays, statesets = {}, []
    cols = ["Yield", "yield_anomaly", "yield_trend", "eval_month"] + [f"{m}_{L}_m{w:02d}__eval" for m in RECORD for L in RECORD[m] for w in WINDOWS]
    for c in CROPS:
        fips, st, A = crop_arrays(panel, c, cols); arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = state_draws(statesets)
    out = dict(cv={}, cvdiff={}, accum={}, lead={}, region={}, leakage={}, lag={})
    percounty = []
    region_of = {s: k for k, v in REGIONS.items() for s in v}
    lagres = {}
    for c in CROPS:
        fips, st, A = arrays[c]
        M = mult(U, cnt, st)
        evm = panel_eval(panel, c, fips)
        cache = {}
        for m in RECORD:
            for L in RECORD[m]:
                for w in WINDOWS:
                    X = A[f"{m}_{L}_m{w:02d}__eval"]
                    r2b, rb = cv_simple(A["Yield"], X, "block"); r2l, rl = cv_simple(A["Yield"], X, "loyo")
                    cache[(m, L, w)] = r2b
                    out["cv"][f"{m}.{c}.{L}.m{w:02d}"] = dict(cvr2_block=float(np.nanmean(r2b)), cvr2_block_ci=ci(boot_mean(r2b, M)),
                                                              cvr2_loyo=float(np.nanmean(r2l)), cvr_block=float(np.nanmean(rb)),
                                                              share_positive=float(100 * (r2b[np.isfinite(r2b)] > 0).mean()),
                                                              n=int(np.isfinite(r2b).sum()))
                    percounty.append(pd.DataFrame(dict(crop=c, FIPS=fips, series=f"{m}_{L}_m{w:02d}", cvr2_block=r2b, cvr2_loyo=r2l, cvr_block=rb)))
        for L in RECORD[INDEX]:
            d = cache[(INDEX, L, 6)] - cache[(INDEX, L, 3)]
            out["cvdiff"][f"{c}.{L}"] = dict(mean=float(np.nanmean(d)), ci=ci(boot_mean(d, M)), boot=boot_mean(d, M))

        reg = np.array([region_of.get(int(s), None) for s in st])
        r2 = cache[(INDEX, "swvl1", 3)]
        for k in REGIONS:
            mm = (reg == k) & np.isfinite(r2)
            out["region"][f"{c}.{k}"] = dict(cvr2_block=float(r2[mm].mean()) if mm.any() else None, n=int(mm.sum()))

        Mm = monthly_arrays(c, fips, [f"{INDEX}_swvl1_m01", f"{INDEX}_swvl1_m03"])
        Ls = lag_stack(Mm[f"{INDEX}_swvl1_m01"], evm)

        for Ld in LEADS:
            x = at_lag(Mm[f"{INDEX}_swvl1_m03"], evm, Ld)
            r2b, _ = cv_simple(A["Yield"], x, "block")
            out["lead"][f"{c}.lead{Ld}"] = dict(cvr2_block=float(np.nanmean(r2b)), ci=ci(boot_mean(r2b, M)))
        coef, wts, ml, lam = ridge_run(A["Yield"], Ls, M)
        lagres[c] = ml
        out["lag"][c] = dict(loadings=coef[0].tolist(), weights=wts[0].tolist(), weighted_mean_lag=float(ml[0]), ci=ci(ml[1:]),
                             loading_signs=["+" if b > 0 else "-" for b in coef[0]],
                             penalty_index_full=lam[0].tolist(), n_counties=len(fips))
        log(f"cv {c} done")
    out["held"] = ["accum (noise plant failed)", "leakage (plant unable to fire)"]

    K = len(elig) * (len(elig) - 1) // 2
    lo, hi = 100 * 0.05 / K / 2, 100 * (1 - 0.05 / K / 2)
    pairs = {}
    for i, a in enumerate(elig):
        for b in elig[i + 1:]:
            d = lagres[a] - lagres[b]
            db = d[1:][np.isfinite(d[1:])]
            iv = [float(np.percentile(db, lo)), float(np.percentile(db, hi))]
            pairs[f"{a}_vs_{b}"] = dict(diff=float(d[0]), ci_bonferroni=iv, excludes_zero=bool(iv[0] > 0 or iv[1] < 0))
    out["lag_pairs"] = dict(K=K, percentiles=[lo, hi], pairs=pairs, timing_supported=any(v["excludes_zero"] for v in pairs.values()))

    for L in RECORD[INDEX]:
        bb = np.mean([out["cvdiff"][f"{c}.{L}"]["boot"] for c in elig], 0)
        out["cvdiff"][f"alleligible.{L}"] = dict(mean=float(np.mean([out["cvdiff"][f"{c}.{L}"]["mean"] for c in elig])), ci=ci(bb))
    for k in list(out["cvdiff"]):
        out["cvdiff"][k].pop("boot", None)
    pd.concat(percounty, ignore_index=True).to_csv(os.path.join(OUT, "cv_per_county.csv.gz"), index=False, compression="gzip")
    save(out, "cv.json"); log(json.dumps(dict(pairs=out["lag_pairs"]), default=str)[:1500])
    return out

def stage_folds():
    out = dict(years=YEARS.tolist(), source="county_statistics.fold_masks; training years = every year not in the fold's test")
    for s in ("block", "loyo"):
        out[s] = [dict(test=YEARS[t].tolist(), train=YEARS[~t].tolist()) for t in fold_masks(s)]
    save(out, "cv_folds.json")

import county_panel as _BP
assert _BP.INDEX == INDEX
INDEX_GRID = _BP.BOX

if __name__ == "__main__":
    st = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    fn = dict(selftest=stage_selftest, plants=stage_plants, regression=stage_regression,
              regression_planted=lambda: stage_regression(plant=True), coupling=stage_coupling, smoothing=stage_smoothing, cv=stage_cv, folds=stage_folds)
    fn[st]()
