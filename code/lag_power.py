
"""Power of the year-block interval for the corn-minus-soybean temporal-centre contrast.

Uses state_influence.py (block_draws, ridge_features_w) and through it further_analyses.py (ridge_inputs, gram_blocks,
ridge_features, ridge_fit, draws, mult, lag_abs, cib, ci95).
Plant: corn and soybean yields rebuilt on their own counties from the real 1-month ESMI 0-7 cm lags, as the year-block
plant of further_analyses.py builds them (the county's anomaly SD times a standardized index signal, the noise a permutation
of the county's real anomaly): anomaly = sd x sum_k b_k z_k + sqrt(1 - q) x permuted anomaly, where z_k is the
county-standardized lag k, b the published standardized ridge loadings of the crop (lag.<crop>.l0_7.loadings) and q the
county variance of the signal. The planted temporal centres are lag_abs(b) = 1.4933 (corn) and 0.9629 (soybean), so the
planted contrast is the observed 0.5303 months. Null arm: both crops carry the mean of the two loading vectors (planted
contrast 0).
Noise designs: "indep" permutes each county's years on its own; "common" permutes the years with one permutation shared by
every county of both crops, keeping the between-county dependence of a year's anomalies, and fills a county-year whose
permuted year has no yield with a draw from the county's own anomalies (share filled recorded).
Each replicate refits the pooled ridge and reads the Bonferroni (K = 10) year-block interval (draws of
state_influence.block_draws, the 15 five-year blocks, seed 20261116) and the Bonferroni state-bootstrap interval (2,000
draws, seed 20261116); power = share of replicates whose interval excludes zero.
Fast paths: the year-block lags come from county sums of the ridge features, the yield-free part of each draw computed once
and shared by every replicate; the state lags come from the state sums of the features weighted by each of the 2,001 state
weightings, each yield-free ridge system factorized once for all replicates. selftest proves both equal to the
straightforward functions (ridge_features_w + ridge_from_pooled; ridge_features + ridge_fit, all 2,001 weightings) to 1e-9,
and reproduces the published contrast and its Bonferroni state interval to 1e-9 (a 1e-8 plant refuses). The published
2,000-draw year-block interval is checked on the real yields, carried as replicate 0 of run(), when the run reaches 2,000
draws.
run is bounded by the wall clock (argument MINUTES): the year-block draws are dispatched in order and checkpointed under
$CH1_WORK/scratch/lag_power, and each arm uses the longest prefix of draws completed by all its groups (at least 400).
Usage: lag_power.py selftest DATA_DIR | run DATA_DIR MINUTES | numbers [--publish]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import multiprocessing as mp
import numpy as np
import state_influence as Y
B = Y.B

PAIR = ("corn", "soybean")
POWER_SEED = 20261205
N_REP, N_NULL = 100, 50
WORKERS = 4
TOL, PLANT_SHIFT = 1e-9, 1e-8

OUT = os.path.join(B.OUT, "lag_power.json")
CKPT_DIR = os.path.join(WORK, "scratch", "lag_power")
SRC, LINE = "results/lag_power.json", "code/lag_power.py:run"

def gsum(X, H1):
    return (H1.T @ X.reshape(len(X), -1)).reshape((H1.shape[1],) + X.shape[1:])

def resid(QX, QY, QYY, H1, Gi=None):
    Qzz = QX[..., :2, :2]
    det = Qzz[..., 0, 0] * Qzz[..., 1, 1] - Qzz[..., 0, 1] ** 2
    good = (QX[..., 0, 0] >= B.MIN_TRAIN) & (det > 1e-9)
    QzL = QX[..., :2, 2:]
    QzY = np.swapaxes(QY[..., :2], -1, -2)
    rhs = np.concatenate([QzL, QzY], -1)
    sol = np.zeros_like(rhs)
    sol[good] = np.linalg.solve(Qzz[good], rhs[good])
    GmL, gy = sol[..., :6], sol[..., 6:]
    w = good.astype(float)
    out = dict(RLL=gsum((QX[..., 2:, 2:] - np.einsum("...ak,...al->...kl", QzL, GmL)) * w[..., None, None], H1),
               RLy=gsum((QY[..., 2:] - np.einsum("...ak,...ar->...rk", QzL, gy)) * w[..., None, None], H1),
               Ryy=gsum((QYY - np.einsum("...ar,...ar->...r", QzY, gy)) * w[..., None], H1),
               n=gsum(QX[..., 0, 0] * w, H1))
    if Gi is not None:
        GX, GY, GYY = Gi
        GZZ, GZL = GX[..., :2, :2], GX[..., :2, 2:]
        M = GZZ @ GmL
        Gzy = np.swapaxes(GY[..., :2], -1, -2)
        out["TLL"] = gsum((GX[..., 2:, 2:] - np.swapaxes(GmL, -1, -2) @ GZL - np.swapaxes(GZL, -1, -2) @ GmL
                           + np.swapaxes(GmL, -1, -2) @ M) * w[..., None, None], H1)
        out["TLy"] = gsum((GY[..., 2:] - np.einsum("...ak,...ar->...rk", GmL, Gzy) - np.einsum("...ak,...ar->...rk", GZL - M, gy))
                          * w[..., None, None], H1)
        out["Tyy"] = gsum((GYY - 2 * np.einsum("...ar,...ar->...r", gy, Gzy) + np.einsum("...ar,...ab,...br->...r", gy, GZZ, gy))
                          * w[..., None], H1)
    return out

def pooled(GX, GY, GYY, m, H1):
    pres = np.nonzero(m > 0)[0]
    GXw, GYw, GYYw = GX * m[None, :, None, None], GY * m[None, :, None, None], GYY * m[None, :, None]
    SX, SY, SYY = GXw.sum(1), GYw.sum(1), GYYw.sum(1)
    folds = []
    for o in pres:
        QX, QY, QYY = SX - GXw[:, o], SY - GYw[:, o], SYY - GYYw[:, o]
        inn = pres[pres != o]
        folds.append((o, resid(QX, QY, QYY, H1), inn,
                      resid(QX[:, None] - GXw[:, inn], QY[:, None] - GYw[:, inn], QYY[:, None] - GYYw[:, inn], H1,
                            (GXw[:, inn], GYw[:, inn], GYYw[:, inn]))))
    return folds

def coef_v(RLL, RLy, Ryy, n):
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.sqrt(np.einsum("...kk->...k", RLL) / n[..., None]); sy = np.sqrt(Ryy / n[..., None])
        Cm = RLL / (n[..., None, None] * s[..., :, None] * s[..., None, :])
        cr = RLy / (n[..., None, None] * s[..., None, :] * sy[..., :, None])
    A = Cm[..., None, :, :] + B.RIDGE[:, None, None] * np.eye(6)
    badA = ~np.isfinite(A).all((-1, -2, -3)); badc = ~np.isfinite(cr).all(-1)
    A[badA] = np.eye(6)
    rhs = np.swapaxes(np.where(badc[..., None], 0.0, cr), -1, -2)[..., None, :, :]
    b = np.linalg.solve(A, np.broadcast_to(rhs, A.shape[:-2] + rhs.shape[-2:]).copy())
    b[badA] = np.nan
    b = np.where(badc[..., None, None, :], np.nan, b)
    return b, s, sy

def ridge_v(S):
    bi, s, sy = coef_v(S["iRLL"], S["iRLy"], S["iRyy"], S["in"])
    braw = bi * (sy[..., None, None, :] / s[..., None, :, None])
    sse = (np.einsum("...lar,...ab,...lbr->...lr", braw, S["TLL"], braw) - 2 * np.einsum("...lar,...ra->...lr", braw, S["TLy"])
           + S["Tyy"][..., None, :]).sum(-3)
    li = np.argmin(np.where(np.isfinite(sse), sse, np.inf), -2)
    bo, _, _ = coef_v(S["RLL"], S["RLy"], S["Ryy"], S["n"])
    coef = np.take_along_axis(bo, li[..., None, None, :], -3)[..., 0, :, :].mean(-3)
    return B.lag_abs(np.swapaxes(coef, -1, -2))

def fold_stack(folds):
    O = [f[1] for f in folds]; I = [f[3] for f in folds]
    st = lambda L, k: np.stack([x[k] for x in L], 1)
    return dict(RLL=st(O, "RLL"), RLy=st(O, "RLy"), Ryy=st(O, "Ryy"), n=st(O, "n"), iRLL=st(I, "RLL"), iRLy=st(I, "RLy"),
                iRyy=st(I, "Ryy"), **{"in": st(I, "n")}, TLL=st(I, "TLL"), TLy=st(I, "TLy"), Tyy=st(I, "Tyy"))

def state_lags(folds, W, wchunk=50):
    G = fold_stack(folds)
    return np.concatenate([ridge_v({k: np.tensordot(W[a:a + wchunk], v, 1) for k, v in G.items()})
                           for a in range(0, len(W), wchunk)])

def lags_from_folds(folds):
    return ridge_v({k: v[0] for k, v in fold_stack(folds).items()})

def yfree(QX):
    Qzz = QX[..., :2, :2]
    det = Qzz[..., 0, 0] * Qzz[..., 1, 1] - Qzz[..., 0, 1] ** 2
    good = (QX[..., 0, 0] >= B.MIN_TRAIN) & (det > 1e-9)
    inv = np.zeros(Qzz.shape)
    inv[good] = np.linalg.inv(Qzz[good])
    QzL = QX[..., :2, 2:]
    GmL = np.einsum("...ab,...bk->...ak", inv, QzL)
    w = good.astype(float)
    RLL = np.einsum("c...,c...kl->...kl", w, QX[..., 2:, 2:] - np.einsum("...ak,...al->...kl", QzL, GmL))
    return w, inv, GmL, RLL, np.einsum("c...,c...->...", w, QX[..., 0, 0])

def yb_sums(X, m):
    return yb_sums_multi([X], m)[0]

def yb_sums_multi(Xs, m):
    GX = Xs[0]["GX"]
    C = GX.shape[0]
    pres = np.nonzero(m > 0)[0]
    GXw = GX * m[None, :, None, None]; SX = GXw.sum(1)
    sums = [(np.tensordot(m, X["GYz"], 1), np.tensordot(m, X["GYL"], 1), np.tensordot(m, X["GYY"], 1)) for X in Xs]

    def gyq(inv, Q):
        g0 = inv[:, 0, 0, None] * Q[:, 0] + inv[:, 0, 1, None] * Q[:, 1]
        g1 = inv[:, 1, 0, None] * Q[:, 0] + inv[:, 1, 1, None] * Q[:, 1]
        return np.stack([g0, g1], 1), Q[:, 0] * g0 + Q[:, 1] * g1

    def proj(w, A, Q):
        return ((A * w[:, None, None]).reshape(2 * C, 6).T @ Q.reshape(2 * C, Q.shape[-1])).T

    keys = ("RLL", "RLy", "Ryy", "n", "iRLL", "iRLy", "iRyy", "in", "TLL", "TLy", "Tyy")
    out = [{k: [] for k in keys} for _ in Xs]
    for o in pres:
        mo = m[o]
        w, inv, GmL, RLL, n = yfree(SX - GXw[:, o])
        inn = pres[pres != o]
        Wk, invk, GmLk, RLLk, nk = yfree((SX - GXw[:, o])[:, None] - GXw[:, inn])
        GZZ, GZL = GXw[:, inn, :2, :2], GXw[:, inn, :2, 2:]
        M = np.einsum("...ab,...bk->...ak", GZZ, GmLk)
        TLL = np.einsum("ck,ckab->kab", Wk, GXw[:, inn, 2:, 2:] - np.einsum("...ak,...al->...kl", GmLk, GZL)
                        - np.einsum("...ak,...al->...kl", GZL, GmLk) + np.einsum("...ak,...al->...kl", GmLk, M))
        GZLM = GZL - M
        for X, (SYz, SYL, SYY), S in zip(Xs, sums, out):
            GYz, GYL, GYY = X["GYz"], X["GYL"], X["GYY"]
            R = GYY.shape[2]
            Qo = SYz - mo * GYz[o]
            gy, q = gyq(inv, Qo)
            S["RLL"].append(RLL); S["n"].append(n)
            S["RLy"].append((w @ SYL - mo * (w @ GYL[o])).reshape(R, 6) - proj(w, GmL, Qo))
            S["Ryy"].append(w @ SYY - mo * (w @ GYY[o]) - w @ q)
            linL = Wk.T @ SYL - mo * (Wk.T @ GYL[o]); linY = Wk.T @ SYY - mo * (Wk.T @ GYY[o])
            iRLy, iRyy, TLy, Tyy = [], [], [], []
            for j, i in enumerate(inn):
                mi, wj = m[i], Wk[:, j]
                Qj = Qo - mi * GYz[i]
                gy, q = gyq(invk[:, j], Qj)
                wGi, wYi = wj @ GYL[i], wj @ GYY[i]
                iRLy.append((linL[j] - mi * wGi).reshape(R, 6) - proj(wj, GmLk[:, j], Qj))
                iRyy.append(linY[j] - mi * wYi - wj @ q)
                TLy.append(mi * wGi.reshape(R, 6) - mi * proj(wj, GmLk[:, j], GYz[i]) - proj(wj, GZLM[:, j], gy))
                Z = GZZ[:, j]
                Tyy.append(mi * wYi - 2 * mi * (wj @ (gy[:, 0] * GYz[i][:, 0] + gy[:, 1] * GYz[i][:, 1]))
                           + wj @ (Z[:, 0, 0, None] * gy[:, 0] ** 2 + 2 * Z[:, 0, 1, None] * gy[:, 0] * gy[:, 1] + Z[:, 1, 1, None] * gy[:, 1] ** 2))
            S["iRLL"].append(RLLk); S["in"].append(nk); S["TLL"].append(TLL)
            for k, v in (("iRLy", iRLy), ("iRyy", iRyy), ("TLy", TLy), ("Tyy", Tyy)):
                S[k].append(np.stack(v))
    return [{k: np.stack(v) for k, v in S.items()} for S in out]

def layout_features(folds, r):
    def full(RLL, RLy, Ryy):
        g = RLL.shape[0]; R7 = np.zeros((g, 7, 7)); R7[:, :6, :6] = RLL; R7[:, :6, 6] = R7[:, 6, :6] = RLy[:, r]; R7[:, 6, 6] = Ryy[:, r]
        return R7.reshape(g, 49)
    feats, layout = [], []
    for o, fo, inn, fi in folds:
        feats += [full(fo["RLL"], fo["RLy"], fo["Ryy"]), fo["n"][:, None]]; layout.append(("outer", int(o)))
        for j, i in enumerate(inn):
            feats += [full(fi["RLL"][:, j], fi["RLy"][:, j], fi["Ryy"][:, j]), fi["n"][:, j, None],
                      full(fi["TLL"][:, j], fi["TLy"][:, j], fi["Tyy"][:, j])]
            layout.append(("inner", int(o), int(i)))
    return np.concatenate(feats, 1), layout

def split(G):
    return G[..., :8, :8], G[..., :8, 8], G[..., 8, 8]

def stack_reps(Ys, Lg):
    Gs = [B.gram_blocks(y, Lg) for y in Ys]
    GX = split(Gs[0])[0]
    for G in Gs[1:]:
        assert np.array_equal(split(G)[0], GX), "yield-free Gram part differs between replicates"
    GY, GYY = np.stack([split(G)[1] for G in Gs], 2), np.stack([split(G)[2] for G in Gs], 2)
    return GX, GY, GYY

def yb_layout(GX, GY, GYY):
    C, R = GY.shape[0], GY.shape[2]
    return dict(GX=GX, GYz=np.ascontiguousarray(np.moveaxis(GY[..., :2], (1, 3), (0, 2))),
                GYL=np.ascontiguousarray(np.moveaxis(GY[..., 2:], 1, 0)).reshape(Y.NB, C, R * 6),
                GYY=np.ascontiguousarray(np.moveaxis(GYY, 1, 0)))

def load():
    L = B.ledger(); cs = B.county_set(); Uall = sorted(set(cs.FIPS // 1000)); U, cnt = B.draws(set(Uall))
    D = {}
    for c in PAIR:
        fips, A, Lg, _ = B.ridge_inputs(c)
        st = fips // 1000; us = np.unique(st)
        H1 = (st[:, None] == us[None, :]).astype(float)
        Wst = np.vstack([np.ones((1, len(us))), B.mult(U, cnt, us)])
        z = (Lg - np.nanmean(Lg, 2, keepdims=True)) / np.nanstd(Lg, 2, keepdims=True)
        D[c] = dict(fips=fips, A=A, Lg=Lg, z=z, H1=H1, Wst=Wst, sd=np.nanstd(A["yield_anomaly"], 1, keepdims=True),
                    ok=np.isfinite(A["Yield"]) & np.isfinite(Lg).all(0))
    return L, D

def planted(D, b, noise):
    sig = np.tensordot(b, D["z"], 1)
    q = np.nanvar(sig, 1, keepdims=True)
    an = D["sd"] * sig + np.sqrt(np.clip(1 - q, 0, None)) * noise
    return np.where(np.isfinite(D["A"]["Yield"]), D["A"]["yield_trend"] + an, np.nan)

def noise_draws(D, rep_ss):
    ss_i, ss_c = rep_ss.spawn(2)
    ri, rc = np.random.default_rng(ss_i), np.random.default_rng(ss_c)
    perm = rc.permutation(B.T)
    out = dict(indep={}, common={}); filled = {}
    for c in PAIR:
        a = D[c]["A"]["yield_anomaly"]; ai = a.copy()
        for i in range(len(a)):
            f = np.nonzero(np.isfinite(a[i]))[0]; ai[i, f] = a[i, f][ri.permutation(len(f))]
        ac = a[:, perm].copy(); need = D[c]["ok"] & ~np.isfinite(ac)
        for i in np.nonzero(need.any(1))[0]:
            f = a[i][np.isfinite(a[i])]; k = np.nonzero(need[i])[0]; ac[i, k] = f[rc.integers(0, len(f), len(k))]
        out["indep"][c], out["common"][c] = ai, ac
        filled[c] = float(need.sum() / D[c]["ok"].sum())
    return out, filled

_S = {}
ST_CHUNK = 25
YB_CHUNK = 25

def _task(t):
    if t[0] == "yb":
        _, g, js = t; m = _S["m"]
        return t, {c: np.stack([np.concatenate([ridge_v(S) for S in yb_sums_multi(_S["ybc"][c][g], m[j])]) for j in js]) for c in PAIR}
    _, g, c, r0, r1 = t; X = _S["st"][c]
    folds = pooled(X["GX"], X["GY"][:, :, r0:r1], X["GYY"][:, :, r0:r1], np.ones(Y.NB), X["H1"])
    return t, state_lags(folds, X["Wst"]).T

def prepare(D, Ys, groups):
    global _S
    _S = dict(m=Y.block_draws(), st={}, ybc={})
    for c in PAIR:
        GX, GY, GYY = stack_reps(Ys[c], D[c]["Lg"])
        _S["st"][c] = dict(GX=GX, GY=GY, GYY=GYY, H1=D[c]["H1"], Wst=D[c]["Wst"])
        _S["ybc"][c] = {g: [yb_layout(GX, GY[:, :, a:min(hi, a + YB_CHUNK)], GYY[:, :, a:min(hi, a + YB_CHUNK)]) for a in range(lo, hi, YB_CHUNK)]
                        for g, lo, hi in groups}
    return len(Ys[PAIR[0]])

def execute(tasks, groups, R, n_max, t_end, ckpt=None, workers=WORKERS):
    t0 = time.time(); lohi = {g: (lo, hi) for g, lo, hi in groups}
    yb = {c: np.full((n_max, R), np.nan) for c in PAIR}; st = {c: np.full((R, B.N_BOOT + 1), np.nan) for c in PAIR}
    dyb = {g: np.zeros(n_max, bool) for g in lohi}; dst = {g: 0 for g in lohi}; last = time.time(); stopped = "complete"

    def save():
        if ckpt:
            np.savez(ckpt + ".part.npz", **{f"yb_{c}": yb[c] for c in PAIR}, **{f"st_{c}": st[c] for c in PAIR},
                     **{f"done_{g}": dyb[g] for g in lohi})
            os.replace(ckpt + ".part.npz", ckpt + ".npz")
    pool = mp.get_context("fork").Pool(workers)
    try:
        it = pool.imap_unordered(_task, tasks)
        for k in range(len(tasks)):
            try:
                t, o = it.next(timeout=max(1.0, t_end - time.time()))
            except mp.TimeoutError:
                stopped = "deadline"; break
            if t[0] == "yb":
                lo, hi = lohi[t[1]]
                for c in PAIR:
                    yb[c][list(t[2]), lo:hi] = o[c]
                dyb[t[1]][list(t[2])] = True
            else:
                st[t[2]][t[3]:t[4]] = o; dst[t[1]] += (t[4] - t[3]) / 2
            if k % 10 == 0 or time.time() - last > 300:
                pre = {g: int(np.argmin(np.append(dyb[g], False))) for g in lohi}
                B.log(f"task {k + 1}/{len(tasks)} ({time.time() - t0:.0f}s) state done {dst} draw prefix {pre}"); save(); last = time.time()
            if time.time() >= t_end:
                stopped = "deadline"; break
    finally:
        pool.terminate(); pool.join()
    save()
    prefix = {g: int(np.argmin(np.append(dyb[g], False))) for g in lohi}
    return yb, st, dict(state_done={g: int(v) for g, v in dst.items()}, prefix=prefix, stopped=stopped, seconds=time.time() - t0)

def rep_result(yb, st, r, n):
    d = st["corn"][r] - st["soybean"][r]; dy = yb["corn"][:n, r] - yb["soybean"][:n, r]
    return dict(lag_corn=float(st["corn"][r, 0]), lag_soybean=float(st["soybean"][r, 0]), diff=float(d[0]),
                state_bonf=B.cib(d[1:]), state_95=B.ci95(d[1:]), yb_bonf=B.cib(dy), yb_95=B.ci95(dy), yb_finite=int(np.isfinite(dy).sum()))

def synth_reps(D, c, n_syn, seed=1):
    rng = np.random.default_rng(seed); ys = [D[c]["A"]["Yield"]]
    for _ in range(n_syn):
        a = D[c]["A"]["yield_anomaly"].copy()
        for i in range(len(a)):
            f = np.nonzero(np.isfinite(a[i]))[0]; a[i, f] = a[i, f][rng.permutation(len(f))]
        ys.append(np.where(np.isfinite(D[c]["A"]["Yield"]), D[c]["A"]["yield_trend"] + a, np.nan))
    return ys

def check_fast(D, n_syn=2):
    m = Y.block_draws(); out = {}
    for c in PAIR:
        t0 = time.time()
        G = B.gram_blocks(D[c]["A"]["Yield"], D[c]["Lg"]); GX1, GY1, GYY1 = split(G)
        X1 = yb_layout(GX1, GY1[:, :, None], GYY1[:, :, None]); one = np.ones((len(G), 1))
        fast, ref = [], []
        for j in (0, 1):
            Fc, lay = Y.ridge_features_w(G, m[j])
            ref.append(B.lag_abs(B.ridge_from_pooled(one.T @ Fc, lay))[0]); fast.append(ridge_v(yb_sums(X1, m[j]))[0])
        ys = synth_reps(D, c, n_syn); GX, GY, GYY = stack_reps(ys, D[c]["Lg"])
        Xs = [yb_layout(GX, GY[:, :, :1], GYY[:, :, :1]), yb_layout(GX, GY[:, :, 1:], GYY[:, :, 1:])]
        f2 = np.stack([np.concatenate([ridge_v(S) for S in yb_sums_multi(Xs, m[j])]) for j in (2, 3)])
        r2 = np.stack([lags_from_folds(pooled(GX, GY, GYY, m[j], one)) for j in (2, 3)])
        folds = pooled(GX, GY, GYY, np.ones(Y.NB), D[c]["H1"])
        sl = state_lags(folds, D[c]["Wst"])[:, 1]
        Fs, ls = layout_features(folds, 1); sr = B.lag_abs(B.ridge_fit(Fs, ls, D[c]["Wst"]))
        F0, l0 = B.ridge_features(B.gram_blocks(ys[1], D[c]["Lg"]))
        ok = dict(yearblock_vs_ridge_features_w=B.close(fast, ref, TOL), yearblock_multi_vs_pooled=B.close(f2, r2, TOL),
                  state_lags_vs_ridge_fit=B.close(sl, sr, TOL))
        plant = dict(yearblock_vs_ridge_features_w=B.close(np.add(fast, [PLANT_SHIFT, 0]), ref, TOL)[0],
                     yearblock_multi_vs_pooled=B.close(f2 + PLANT_SHIFT * (np.arange(f2.size) == 0).reshape(f2.shape), r2, TOL)[0],
                     state_lags_vs_ridge_fit=B.close(sl + PLANT_SHIFT * (np.arange(sl.size) == 0), sr, TOL)[0])
        out[c] = dict(**{k: dict(pass_=v[0], max_abs_diff=v[1]) for k, v in ok.items()}, layout_equal=ls == l0,
                      state_features_maxreldev=float(np.max(np.abs(Fs - D[c]["H1"].T @ F0)) / np.max(np.abs(D[c]["H1"].T @ F0))),
                      plants_refused={k: not v for k, v in plant.items()}, seconds=time.time() - t0)
        out[c]["pass_"] = bool(all(v[0] for v in ok.values()) and out[c]["layout_equal"] and out[c]["state_features_maxreldev"] <= 1e-12
                               and all(out[c]["plants_refused"].values()))
        B.log(f"check_fast {c}: {json.dumps(B.jsonable(out[c]))}")
    return out

def selftest():
    B.SCR = sys.argv[2]; B.check_inputs(Y.INPUTS)
    L, D = load(); t0 = time.time()
    fast = check_fast(D)
    lag = {}
    for c in PAIR:
        G = B.gram_blocks(D[c]["A"]["Yield"], D[c]["Lg"]); GX, GY, GYY = split(G)
        lag[c] = state_lags(pooled(GX, GY[:, :, None], GYY[:, :, None], np.ones(Y.NB), D[c]["H1"]), D[c]["Wst"])[:, 0]
    d = lag["corn"] - lag["soybean"]; v = L["lag.corn_vs_soybean.l0_7.diff"]["value"]
    g_state = B.close([d[0]] + B.cib(d[1:]), [v["diff"]] + v["ci"], TOL)
    p_state = B.close([d[0] + PLANT_SHIFT] + B.cib(d[1:]), [v["diff"]] + v["ci"], TOL)
    g_lag = {c: B.close([lag[c][0]] + B.ci95(lag[c][1:]), [L[f"lag.{c}.l0_7.weighted_mean_lag"]["value"]] + L[f"lag.{c}.l0_7.weighted_mean_lag.ci"]["value"], TOL)
             for c in PAIR}
    out = dict(fast_path=fast, fast_path_pass=all(f["pass_"] for f in fast.values()),
               reproduce_diff_and_state_bonferroni_ci=dict(pass_=g_state[0], max_abs_diff=g_state[1], value=[d[0]] + B.cib(d[1:]), published=[v["diff"]] + v["ci"]),
               reproduce_crop_lags_and_state_ci={c: dict(pass_=g[0], max_abs_diff=g[1]) for c, g in g_lag.items()},
               plant_shift=PLANT_SHIFT, plant_state_refused=not p_state[0],
               yearblock_2000_draw_ci="not recomputed in the selftest; checked on replicate 0 of run when it reaches 2,000 draws",
               lag_abs_of_published_loadings={c: float(B.lag_abs(np.array(L[f"lag.{c}.l0_7.loadings"]["value"])[None])[0]) for c in PAIR},
               seconds=time.time() - t0)
    out["pass_"] = bool(out["fast_path_pass"] and g_state[0] and all(g[0] for g in g_lag.values()) and out["plant_state_refused"])
    B.dump(out, "lag_power_selftest.json"); print(json.dumps(B.jsonable(out))); assert out["pass_"], out

def arms(L, D, n_rep, offset):
    b = {c: np.array(L[f"lag.{c}.l0_7.loadings"]["value"]) for c in PAIR}; bn = (b["corn"] + b["soybean"]) / 2
    kids = np.random.SeedSequence(POWER_SEED).spawn(offset + n_rep)[offset:]
    Ys = {(a, d): {c: [] for c in PAIR} for a in ("shift", "null") for d in ("indep", "common")}; fill = []
    for ss in kids:
        nz, f = noise_draws(D, ss); fill.append(f)
        for d in ("indep", "common"):
            for c in PAIR:
                Ys[("shift", d)][c].append(planted(D[c], b[c], nz[d][c])); Ys[("null", d)][c].append(planted(D[c], bn, nz[d][c]))
    return Ys, fill, dict(shift={c: float(B.lag_abs(b[c][None])[0]) for c in PAIR}, null=float(B.lag_abs(bn[None])[0]))

def summarize(res):
    ex = lambda k: float(np.mean([B.excl0(x[k]) for x in res]))
    up = lambda k: float(np.mean([x[k][0] > 0 for x in res]))
    wd = lambda k: float(np.median([x[k][1] - x[k][0] for x in res]))
    return dict(n_rep=len(res), mean_diff=float(np.mean([x["diff"] for x in res])), sd_diff=float(np.std([x["diff"] for x in res], ddof=1)),
                yb_bonf_share_excl0=ex("yb_bonf"), yb_bonf_share_above0=up("yb_bonf"), yb_95_share_excl0=ex("yb_95"),
                yb_bonf_median_width=wd("yb_bonf"), yb_95_median_width=wd("yb_95"), yb_finite_min=int(min(x["yb_finite"] for x in res)),
                state_bonf_share_excl0=ex("state_bonf"), state_bonf_share_above0=up("state_bonf"), state_95_share_excl0=ex("state_95"),
                state_bonf_median_width=wd("state_bonf"))

N_FIRST = 400

def run():
    B.SCR = sys.argv[2]; minutes = float(sys.argv[3]); B.check_inputs(Y.INPUTS); L, D = load(); t_start = time.time()
    self = json.load(open(os.path.join(B.OUT, "lag_power_selftest.json"))); assert self["pass_"], "selftest not passed"
    A, fill, truth = arms(L, D, N_REP, 0)
    h, q = N_REP // 2, N_NULL // 2
    parts = [("s0", [("real", None, 0, 1), ("shift", "indep", 0, h), ("shift", "common", 0, h)]),
             ("s1", [("shift", "indep", h, N_REP), ("shift", "common", h, N_REP)]),
             ("n0", [("null", "indep", 0, q), ("null", "common", 0, q)]),
             ("n1", [("null", "indep", q, N_NULL), ("null", "common", q, N_NULL)])]
    Ys = {c: [] for c in PAIR}; groups = []; label = []
    for g, items in parts:
        lo = len(Ys["corn"])
        for a, d, i0, i1 in items:
            for c in PAIR:
                Ys[c] += [D[c]["A"]["Yield"]] if a == "real" else A[(a, d)][c][i0:i1]
            label += [("real", None, 0)] if a == "real" else [(a, d, i) for i in range(i0, i1)]
        groups.append((g, lo, len(Ys["corn"])))
    del A
    R = prepare(D, Ys, groups); del Ys
    n_max = Y.N_DRAW; ch = lambda a, b: [tuple(range(x, min(b, x + 2))) for x in range(a, b, 2)]
    tasks = []
    for g, lo, hi in groups:
        for c in PAIR:
            tasks += [("st", g, c, a, min(hi, a + ST_CHUNK)) for a in range(lo, hi, ST_CHUNK)]
        tasks += [("yb", g, js) for js in ch(0, N_FIRST)]
    for pair in (("s0", "s1"), ("n0", "n1")):
        for js in ch(N_FIRST, n_max):
            tasks += [("yb", g, js) for g in pair]
    B.log(f"replicates {R}, groups {groups}, tasks {len(tasks)}, deadline {minutes} min")
    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt = os.path.join(CKPT_DIR, "lag_power_draws")
    yb, st, info = execute(tasks, groups, R, n_max, t_start + 60 * minutes, ckpt)
    out = dict(item="power of the year-block and state intervals for the corn-minus-soybean temporal-centre contrast",
               truth=truth, seed=POWER_SEED, minutes=minutes, groups=groups, execution=info, selftest=self, arms={}, per_rep={},
               checkpoint=dict(path=ckpt + ".npz", sha256=B.sha(ckpt + ".npz")),
               fill_share=dict(mean={c: float(np.mean([f[c] for f in fill])) for c in PAIR}))
    out["published"] = dict(diff=L["lag.corn_vs_soybean.l0_7.diff"]["value"], yearblock_bonf=L["lag.corn_vs_soybean.l0_7.yearblock.ci"]["value"])
    size = {g: hi - lo for g, lo, hi in groups}
    for arm, gs in (("shift", ("s0", "s1")), ("null", ("n0", "n1"))):
        use = []
        for g in gs:
            if info["state_done"][g] == size[g] and info["prefix"][g] >= N_FIRST:
                use.append(g)
            else:
                break
        out["arms"][arm] = dict(groups=use)
        if not use:
            continue
        n = min(info["prefix"][g] for g in use); out["arms"][arm]["n_draw"] = n
        idx = [r for g, lo, hi in groups if g in use for r in range(lo, hi)]
        for d in ("indep", "common"):
            rr = [dict(rep_result(yb, st, r, n), replicate=label[r][2]) for r in idx if label[r][:2] == (arm, d)]
            out["arms"][arm][d] = summarize(rr); out["per_rep"][f"{arm}.{d}"] = rr
        if arm == "shift":
            real = rep_result(yb, st, 0, n); out["real"] = dict(real, n_draw=n)
            g_state = B.close([real["diff"]] + real["state_bonf"], [out["published"]["diff"]["diff"]] + out["published"]["diff"]["ci"], TOL)
            out["real"]["reproduces_published_state"] = dict(pass_=g_state[0], max_abs_diff=g_state[1])
            if n == n_max:
                g_yb = B.close(real["yb_bonf"], out["published"]["yearblock_bonf"], TOL)
                out["real"]["reproduces_published_yearblock_2000"] = dict(pass_=g_yb[0], max_abs_diff=g_yb[1])
            else:
                out["real"]["reproduces_published_yearblock_2000"] = f"not checked: the run reached {n} of {n_max} draws"
            wr = dict(yb=real["yb_bonf"][1] - real["yb_bonf"][0], state=real["state_bonf"][1] - real["state_bonf"][0])
            w = {d: abs(out["arms"]["shift"][d]["yb_bonf_median_width"] / wr["yb"] - 1) + abs(out["arms"]["shift"][d]["state_bonf_median_width"] / wr["state"] - 1)
                 for d in ("indep", "common")}
            out["real"]["widths"] = wr; out["width_distance"] = w; out["design_quoted"] = min(w, key=w.get)
    out["pass_"] = bool(self["pass_"] and "n_draw" in out["arms"]["shift"] and out.get("real", {}).get("reproduces_published_state", {}).get("pass_", False))
    out["seconds"] = time.time() - t_start
    B.dump(out, "lag_power.json"); B.log(json.dumps(B.jsonable({k: v for k, v in out.items() if k not in ("per_rep", "selftest")})))

def keys():
    e = json.load(open(OUT)); assert e["pass_"] and e["selftest"]["pass_"]
    k = {}
    def put(key, value, definition, n, unit):
        k[key] = dict(value=value, definition=definition, n=n, source=SRC, line=LINE, unit=unit)
    pre0 = "lag.power.corn_vs_soybean"
    def base(n_draw):
        return (f"power run of the corn-minus-soybean weighted mean lag contrast (lag.corn_vs_soybean.l0_7.diff): synthetic corn and soybean "
                f"yields on their own counties (2,099 and 1,491), anomaly = county anomaly SD x sum_k b_k z_k + sqrt(1 - q) x permuted real anomaly, "
                f"z_k the county-standardized 1-month ESMI 0-7 cm at lag k, q the county variance of the signal; replicates from "
                f"SeedSequence({POWER_SEED}); each replicate refits the pooled ridge and reads the Bonferroni (K = 10, percentiles 0.25 and 99.75) "
                f"year-block interval (15 five-year blocks, the first {n_draw} of the 2,000 draws of seed 20261116, every county) and the "
                f"Bonferroni state-bootstrap interval (2,000 draws, seed 20261116); ")
    arm = dict(shift="b = each crop's published loadings (lag.<crop>.l0_7.loadings), planted contrast 1.4933 - 0.9629 = 0.5303 months; ",
               null="b = the mean of the two crops' published loadings in both crops, planted contrast 0; ")
    des = dict(indep="noise: each county's years permuted on their own (the plant construction)",
               common="noise: one year permutation shared by every county of both crops (between-county dependence of a year's anomalies kept), "
                      "county-years whose permuted year has no yield filled from the county's own anomalies")
    for a, nm in (("shift", "shift053"), ("null", "null")):
        A = e["arms"][a]
        if "n_draw" not in A:
            continue
        put(f"{pre0}.{nm}.n_draw", A["n_draw"], base(A["n_draw"]) + arm[a] + "year-block draws per replicate (the longest prefix of the 2,000 draws completed "
            "by every replicate of the arm within the wall-clock limit of the run)", None, "draws")
        for d in ("indep", "common"):
            s_ = A[d]; dd = base(A["n_draw"]) + arm[a] + des[d]; n = s_["n_rep"]; pre = f"{pre0}.{nm}.{d}"
            put(pre + ".n_rep", n, dd + "; replicates", None, "replicates")
            put(pre + ".mean_diff", s_["mean_diff"], dd + "; mean over replicates of the refitted contrast", n, "months")
            put(pre + ".sd_diff", s_["sd_diff"], dd + "; standard deviation over replicates of the refitted contrast", n, "months")
            put(pre + ".yearblock.share_excl0", s_["yb_bonf_share_excl0"], dd + "; share of replicates whose Bonferroni year-block interval excludes zero", n, "share")
            put(pre + ".yearblock.share_above0", s_["yb_bonf_share_above0"], dd + "; share of replicates whose Bonferroni year-block interval lies wholly above zero", n, "share")
            put(pre + ".yearblock95.share_excl0", s_["yb_95_share_excl0"], dd + "; share of replicates whose unadjusted 95% year-block interval excludes zero", n, "share")
            put(pre + ".yearblock.median_width", s_["yb_bonf_median_width"], dd + "; median width of the Bonferroni year-block interval", n, "months")
            put(pre + ".state.share_excl0", s_["state_bonf_share_excl0"], dd + "; share of replicates whose Bonferroni state-bootstrap interval excludes zero", n, "share")
            put(pre + ".state.share_above0", s_["state_bonf_share_above0"], dd + "; share of replicates whose Bonferroni state-bootstrap interval lies wholly above zero", n, "share")
            put(pre + ".state95.share_excl0", s_["state_95_share_excl0"], dd + "; share of replicates whose unadjusted 95% state-bootstrap interval excludes zero", n, "share")
            put(pre + ".state.median_width", s_["state_bonf_median_width"], dd + "; median width of the Bonferroni state-bootstrap interval", n, "months")
    r = e["real"]; nd = r["n_draw"]
    put(f"{pre0}.real.yearblock.ci", r["yb_bonf"], f"real corn and soybean yields (replicate 0 of the power run): Bonferroni (K = 10) year-block interval of "
        f"lag.corn_vs_soybean.l0_7.diff from the first {nd} of the 2,000 block draws of seed 20261116 (the published interval, "
        f"lag.corn_vs_soybean.l0_7.yearblock.ci, uses all 2,000)", None, "months")
    put(f"{pre0}.real.yearblock.width", r["widths"]["yb"], f"width of {pre0}.real.yearblock.ci ({nd} draws), the reference width of the design choice", None, "months")
    put(f"{pre0}.real.state.width", r["widths"]["state"], "width of the published Bonferroni state-bootstrap interval of lag.corn_vs_soybean.l0_7.diff "
        "(2,000 draws, seed 20261116), recomputed as replicate 0 of the power run, the reference width of the design choice", None, "months")
    put(f"{pre0}.design_quoted", e["design_quoted"], "noise design whose median replicate interval widths (year-block and state Bonferroni) are nearest those of "
        f"the real yields read at the same draws ({pre0}.real.yearblock.width, {pre0}.real.state.width; relative distance summed), fixed before the run "
        "as the design from which power is quoted", None, "label")
    put(f"{pre0}.common.fill_share", e["fill_share"]["mean"], "common design of the power run: mean share of county-years whose permuted year has no yield, "
        "filled from the county's own anomalies, per crop (100 replicates)", None, "share")
    return k

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
        VL.add({kk: {f: v[f] for f in ("value", "definition", "n", "source", "line", "unit") if f in v} for kk, v in k.items()})
        if "--publish" in sys.argv:
            import publish_values
            publish_values.append({kk: {f: v[f] for f in ("value", "unit", "n", "definition", "source")} for kk, v in k.items()})
            print("published", len(k))
        sys.exit(0)
    dict(selftest=selftest, run=run)[st]()
