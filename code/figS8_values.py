
"""Values behind Figure S8: sensitivity of the county correlations to the analysis choices.
Reads the results of county_panel.py and county_statistics.py, the county climate of county_climate.py and the acreage extract of
acreage_screen.py.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN, ACREAGE_EXTRACT as NASS  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import sys, json, hashlib, time, gzip
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); FOLD = os.path.join(RESULTS, "figure_S8")
R2 = ROOT
CODE = os.path.join(ROOT, "code"); sys.path.insert(0, CODE)
import county_statistics as bs
import county_panel as BP
import values_ledger as NL

NAS_B2 = BP.PANEL_OUT
CROPS = bs.CROPS
INDEX = "esmi"
RECORD = f"{INDEX}_swvl1_m03"
MONTH = "eval"
MIN_JOINT = bs.MIN_JOINT

OFFSETS = (0, 15, 30, 45, 60)
ANCHOR = 30

ABAND_SCREEN = 0.25
ABAND_LO, ABAND_HI = -0.05, 1.0

R_BOUNDS = (0.0, 0.1, 0.2, 0.3)
TRI_FRAC = 0.05

TOL = 1e-9

assert INDEX == bs.INDEX == BP.INDEX, (INDEX, bs.INDEX, BP.INDEX)
NAS_B2 = os.environ.get("CH1_PANEL_DIR", NAS_B2); bs.DATA = NAS_B2
RES = RESULTS
DATA = os.path.join(FOLD, "data")
T2M = os.path.join(WORK, "county_climate", "era5l_county_month_climate_1950_2024.parquet")
CMB = os.path.join(RESULTS, "panel", "crop_month_by_county.csv")
PERC = os.path.join(RESULTS, "statistics", "coupling_per_county.csv.gz")
COUPJ = os.path.join(RESULTS, "statistics", "coupling.json")
OUTV = os.path.join(DATA, "s11_values.json")
OUTC = os.path.join(DATA, "s11_county.csv.gz")
NASS_SERIES = {
    "corn": ("CORN - ACRES PLANTED", "CORN, GRAIN - ACRES HARVESTED", "CORN, SILAGE - ACRES HARVESTED"),
    "soybean": ("SOYBEANS - ACRES PLANTED", "SOYBEANS - ACRES HARVESTED", None),
    "winter_wheat": ("WHEAT, WINTER - ACRES PLANTED", "WHEAT, WINTER - ACRES HARVESTED", None),
    "cotton": ("COTTON, UPLAND - ACRES PLANTED", "COTTON, UPLAND - ACRES HARVESTED", None),
    "sorghum": ("SORGHUM - ACRES PLANTED", "SORGHUM, GRAIN - ACRES HARVESTED", "SORGHUM, SILAGE - ACRES HARVESTED"),
}

def sha(p, n=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()

def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)

def check_nas():
    want = {**sums_of(GRID_DIR), **sums_of(NAS_B2)}
    got = {}
    for f in ("county_panel_r2.parquet", "county_index_monthly_r2.parquet", bs.INDEX_GRID.format(L="swvl1", w=3)):
        got[f] = sha(os.path.join(GRID_DIR if f.endswith(".nc") else NAS_B2, f))
        assert got[f] == want[f], ("work folder file differs from its SHA256SUMS line", f)
    return got

def load_panel():
    import pandas as pd
    cols = ["FIPS", "State_FIPS", "crop", "year", "yield_anomaly", "eval_month", "maturity_month",
            f"{RECORD}__eval", f"{RECORD}__maturity"]
    return pd.read_parquet(os.path.join(NAS_B2, "county_panel_r2.parquet"), columns=cols)

def ledger():
    return NL.load(NL.LEDGER)

def K(led, k):
    return led[k]["value"]

def weighting(panel, arrays):
    import scipy.sparse as sp, netCDF4
    z = np.load(os.path.join(RESULTS, "panel", "county_cell_weights.npz"))
    A = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    A = A.multiply(1 / np.asarray(A.sum(1))).tocsr()
    rowpos = {f: i for i, f in enumerate(z["fips"])}
    with netCDF4.Dataset(os.path.join(GRID_DIR, bs.INDEX_GRID.format(L="swvl1", w=3))) as d:
        X = np.ma.filled(d["index"][:].astype(np.float64), np.nan)
    X = np.moveaxis(X, -1, 0).reshape(X.shape[-1], -1) if X.shape[0] == bs.NR else X.reshape(X.shape[0], -1)
    X = X[: bs.T * 12]
    fin = np.isfinite(X)
    num = A @ np.where(fin, X, 0).T; den = A @ fin.T.astype(float)
    Uni = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    out = {}
    for c in CROPS:
        fips, st, Ar = arrays[c]
        evm = bs.panel_eval(panel, c, fips)
        u = bs.at_lag(Uni[[rowpos[f] for f in fips]], evm, 0)
        wv = Ar[f"{RECORD}__eval"]
        rwu, _ = bs.corr_rows(wv, u)
        ru, n = bs.corr_rows(u, Ar["yield_anomaly"]); ru = np.where(n >= MIN_JOINT, ru, np.nan)
        rw, n2 = bs.corr_rows(wv, Ar["yield_anomaly"]); rw = np.where(n2 >= MIN_JOINT, rw, np.nan)
        out[c] = dict(fips=fips, st=st, rwu=rwu, ru=ru, rw=rw)
    return out

def offsets(panel, arrays, cmb):
    out = {}
    for c in CROPS:
        fips, st, Ar = arrays[c]
        g = cmb[cmb.crop == c].set_index("FIPS").reindex(fips)
        anchor = g.anchor_day_noirr.to_numpy(float)
        assert np.isfinite(anchor).all(), c
        Mm = bs.monthly_arrays(c, fips, [RECORD])[RECORD]
        res = {}
        for d in OFFSETS:
            day = anchor + ANCHOR - d
            assert (day >= 1).all() and (day <= 365).all(), ("offset leaves the calendar year", c, d)
            mon = month_of_doy(day)
            x = bs.at_lag(Mm, mon.astype(float), 0)
            r, n = bs.corr_rows(x, Ar["yield_anomaly"]); r = np.where(n >= MIN_JOINT, r, np.nan)
            res[d] = dict(r=r, month=mon, x=x)
        out[c] = res

        ev = bs.panel_eval(panel, c, fips)
        assert np.array_equal(res[ANCHOR]["month"].astype(float), ev), ("offset 30 is not the evaluation month", c)

        pe, xm = np.isfinite(Ar[f"{RECORD}__eval"]), np.isfinite(res[ANCHOR]["x"])
        assert (xm[pe]).all() and np.array_equal(Ar[f"{RECORD}__eval"][pe], res[ANCHOR]["x"][pe]), c
        assert not (xm & ~pe & np.isfinite(Ar["yield_anomaly"])).any(), c
    return out

MONTH_START = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

def month_of_doy(d):
    d = ((np.asarray(d, float) - 1) % 365) + 1
    return np.searchsorted(MONTH_START, d, side="left").clip(1, 12)

def nass_abandonment():
    import pandas as pd
    d = pd.read_csv(NASS, sep="\t", header=None, dtype=str,
                    names=["SHORT_DESC", "STATE_FIPS_CODE", "COUNTY_ANSI", "YEAR", "VALUE"])
    st = d.STATE_FIPS_CODE.str.strip(); cy = d.COUNTY_ANSI.str.strip()
    ok = st.str.fullmatch(r"\d{1,2}") & cy.str.fullmatch(r"\d{1,3}")
    d = d[ok].copy()
    d["FIPS"] = (st[ok].astype(int) * 1000 + cy[ok].astype(int)).astype(int)
    d["YEAR"] = pd.to_numeric(d.YEAR, errors="coerce")
    d["v"] = pd.to_numeric(d.VALUE.str.strip().str.replace(",", "", regex=False), errors="coerce")
    d = d[(d.YEAR >= bs.Y0) & (d.YEAR <= bs.Y1)]
    out = {}
    for c, (pl_, hv, sil) in NASS_SERIES.items():
        names = [s for s in (pl_, hv, sil) if s]
        sub = d[d.SHORT_DESC.isin(names)].drop_duplicates(["FIPS", "YEAR", "SHORT_DESC"])
        val = sub.pivot(index=["FIPS", "YEAR"], columns="SHORT_DESC", values="v")
        prs = sub.assign(p=1).pivot(index=["FIPS", "YEAR"], columns="SHORT_DESC", values="p").notna()
        for s in names:
            if s not in val:
                val[s] = np.nan; prs[s] = False
        harv = val[hv].to_numpy(float)
        if sil:
            sp_ = prs[sil].to_numpy(); sv = val[sil].to_numpy(float)
            s_ = np.where(sp_, sv, 0.0); s_ = np.where(sp_ & ~np.isfinite(sv), np.nan, s_)
            harv = harv + s_
        p = val[pl_].to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ab = np.where(p > 0, (p - harv) / p, np.nan)
        ab = np.where(np.isfinite(ab) & (ab >= ABAND_LO) & (ab <= ABAND_HI), ab, np.nan)
        t = val.index.to_frame(index=False); t["ab"] = ab
        out[c] = t
    return out

def detrend_rows(Z):
    tt = (bs.YEARS - 1985.0)[None, :]
    ok = np.isfinite(Z); n = ok.sum(1)
    st_, stt = (tt * ok).sum(1), (tt * tt * ok).sum(1)
    sy, sty = np.where(ok, Z, 0).sum(1), np.where(ok, Z * tt, 0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        b1 = (n * sty - st_ * sy) / (n * stt - st_ * st_); b0 = (sy - b1 * st_) / n
    return Z - (b0[:, None] + b1[:, None] * tt)

def partial_rows(x, y, z):
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    X, Y, Z = (np.where(ok, a, np.nan) for a in (x, y, z))
    rxy, n = bs.corr_rows(X, Y); rxz, _ = bs.corr_rows(X, Z); ryz, _ = bs.corr_rows(Y, Z)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_idx = (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
        p_tmp = (ryz - rxy * rxz) / np.sqrt((1 - rxy ** 2) * (1 - rxz ** 2))
    bad = n < MIN_JOINT
    return np.where(bad, np.nan, p_idx), np.where(bad, np.nan, p_tmp), np.where(bad, np.nan, rxy), n

def t2m_arrays(fips_by_crop):
    import pandas as pd
    t = pd.read_parquet(T2M, columns=["Year", "Month", "FIPS", "t2m_mean_C"])
    t = t[(t.Year >= bs.Y0) & (t.Year <= bs.Y1)]
    out = {}
    for c, fips in fips_by_crop.items():
        s = t[t.FIPS.isin(fips)]
        a = np.full((len(fips), bs.T * 12), np.nan)
        a[np.searchsorted(fips, s.FIPS.values), (s.Year.values - bs.Y0) * 12 + s.Month.values - 1] = s.t2m_mean_C.values
        out[c] = a
    return out

def paired(rec, alt, M):
    f = np.isfinite(rec) & np.isfinite(alt)
    d = np.where(f, alt - rec, np.nan)
    b = bs.boot_mean(d, M)
    return dict(diff=float(np.nanmean(d)), ci=bs.ci(b), n=int(f.sum()),
                rec_mean=float(np.mean(rec[f])), alt_mean=float(np.mean(alt[f])))

def tri(rec_mean, diff, ci_):
    if ci_ is not None and ci_[0] is not None and (ci_[0] > 0 or ci_[1] < 0):
        return ("up" if diff > 0 else "down") + "_filled"
    if abs(diff) >= TRI_FRAC * abs(rec_mean):
        return ("up" if diff > 0 else "down") + "_open"
    return "none"

def r_class(v):
    return int(np.searchsorted(R_BOUNDS, v, side="right"))

def controls():
    rng = np.random.default_rng(20261117)
    res = {}

    import pandas as pd
    cmb = pd.read_csv(CMB)
    panel = load_panel()
    peaks = {}
    for c in CROPS:
        fips, st, Ar = bs.crop_arrays(panel, c, ["yield_anomaly", f"{RECORD}__eval"])
        anchor = cmb[cmb.crop == c].set_index("FIPS").reindex(fips).anchor_day_noirr.to_numpy(float)
        Mm = bs.monthly_arrays(c, fips, [RECORD])[RECORD]
        xs = {d: bs.at_lag(Mm, month_of_doy(anchor + ANCHOR - d).astype(float), 0) for d in OFFSETS}
        y = xs[45] + rng.normal(0, 1.0, xs[45].shape)
        m = {d: float(np.nanmean(np.where(bs.corr_rows(xs[d], y)[1] >= MIN_JOINT, bs.corr_rows(xs[d], y)[0], np.nan)))
             for d in OFFSETS}
        peaks[c] = dict(peak=max(m, key=m.get), means=m)
    res["C1_offset_peak"] = dict(peaks=peaks, pass_=all(v["peak"] == 45 for v in peaks.values()))

    fips, st, Ar = bs.crop_arrays(panel, "corn", ["yield_anomaly", f"{RECORD}__eval"])
    x = Ar[f"{RECORD}__eval"]
    ab = np.where(np.isfinite(x), np.where(x < -1, 0.4, 0.0), np.nan)
    r, n = bs.corr_rows(x, ab); r = np.where(n >= MIN_JOINT, r, np.nan)
    screened = np.isfinite(ab) & (ab >= ABAND_SCREEN)
    res["C2_abandonment_found"] = dict(mean_r=float(np.nanmean(r)), screened=int(screened.sum()),
                                      index_below=int((x < -1).sum()),
                                      pass_=bool(np.nanmean(r) < -0.3 and screened.sum() == (x < -1).sum()))

    z = rng.normal(0, 1, x.shape)
    yv = 2.0 * z + rng.normal(0, 0.3, x.shape)
    p_idx, _, _, _ = partial_rows(x, yv, z)
    res["C3_temperature_only"] = dict(mean_partial=float(np.nanmean(p_idx)), pass_=bool(abs(np.nanmean(p_idx)) < 0.02))

    stt = st.copy(); s0 = np.unique(stt)[3]
    rr = np.where(stt == s0, 1.0, 0.0)
    lo = {s: float(rr[stt != s].mean()) for s in np.unique(stt)}
    res["C4_one_state"] = dict(planted_state=int(s0), lowest=int(min(lo, key=lo.get)), pass_=int(min(lo, key=lo.get)) == int(s0))

    b = np.zeros(bs.LAGS); b[2] = 0.7
    a_ = np.abs(b) / np.abs(b).sum(); p_ = np.clip(b, 0, None) / np.clip(b, 0, None).sum()
    res["C5_one_lag"] = dict(abs_lag=float((a_ * np.arange(bs.LAGS)).sum()), pos_lag=float((p_ * np.arange(bs.LAGS)).sum()),
                             pass_=bool(abs((a_ * np.arange(bs.LAGS)).sum() - 2) < TOL and abs((p_ * np.arange(bs.LAGS)).sum() - 2) < TOL))
    res["all_pass"] = all(v["pass_"] for k, v in res.items() if isinstance(v, dict))
    return res

def compute():
    import pandas as pd
    led = ledger()
    t0 = time.time()
    nas = check_nas(); log(f"work folder inputs read back ({time.time() - t0:.0f} s)")
    panel = load_panel()
    cmb = pd.read_csv(CMB)
    arrays, statesets = {}, []
    for c in CROPS:
        fips, st, A = bs.crop_arrays(panel, c, ["yield_anomaly", f"{RECORD}__eval", f"{RECORD}__maturity"])
        arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = bs.state_draws(statesets)
    perc = pd.read_csv(PERC)
    perc = perc[(perc.series == RECORD) & (perc.month == MONTH)]
    coupj = json.load(open(COUPJ))
    V = dict(meta=dict(record=RECORD, month=MONTH, offsets=OFFSETS, aband_screen=ABAND_SCREEN, r_bounds=R_BOUNDS,
                       tri_frac=TRI_FRAC, nas_sha256=nas, inputs={os.path.relpath(p, FOLD): sha(p) for p in
                       (CMB, PERC, COUPJ, T2M, NASS, os.path.join(RESULTS, "panel", "county_cell_weights.npz"))},
                       ledger_sha256_at_read=sha(NL.LEDGER)),
             anchors={}, a={}, b={}, c={}, d={}, e={}, f={}, g={})
    rows = []

    W = weighting(panel, arrays)
    for c in CROPS:
        w = W[c]; fips, st, A = arrays[c]
        med = float(np.nanmedian(w["rwu"]))
        assert abs(med - K(led, f"weighting.{c}.m03.median_r_weighted_uniform")) < TOL, (c, med)
        cj = coupj["weighting"][f"{c}.m03"]
        assert abs(np.nanmean(w["ru"]) - cj["mean_r_uniform"]) < TOL and abs(np.nanmean(w["rw"]) - cj["mean_r_weighted"]) < TOL, c
        pr = paired(w["ru"], w["rw"], bs.mult(U, cnt, st))
        V["a"][c] = dict(n=pr["n"], mean_r_weighted=pr["alt_mean"], mean_r_area_only=pr["rec_mean"], diff=pr["diff"],
                         diff_ci=pr["ci"], median_r_index=med,
                         share_abs_diff_below_0p02=float(100 * np.nanmean(np.abs(w["rw"] - w["ru"])[np.isfinite(w["rw"] - w["ru"])] < 0.02)))
    V["anchors"]["a"] = "median index r and both mean yield r equal weighting.* and coupling.json to 1e-9"
    log("(a) done")

    for c in CROPS:
        p = perc[perc.crop == c]
        f = np.isfinite(p.r) & np.isfinite(p.rho)
        assert abs(p.r[f].mean() - K(led, f"coupling.{INDEX}.{c}.l0_7.m03.eval.mean_r")) < TOL, c
        assert abs(p.rho[f].mean() - K(led, f"coupling.{INDEX}.{c}.l0_7.m03.eval.mean_rho")) < TOL, c
        V["b"][c] = dict(n=int(f.sum()), mean_r=float(p.r[f].mean()), mean_rho=float(p.rho[f].mean()),
                         r_pearson_spearman=float(np.corrcoef(p.r[f], p.rho[f])[0, 1]),
                         share_abs_diff_below_0p05=float(100 * (np.abs(p.rho[f] - p.r[f]) < 0.05).mean()))
    V["anchors"]["b"] = f"mean r and mean rho of coupling_per_county equal coupling.{INDEX}.*.l0_7.m03.eval.{{mean_r,mean_rho}}"

    for c in CROPS:
        V["c"][c] = {mo: dict(mean_r=K(led, f"coupling.{INDEX}.{c}.l0_7.m03.{mo}.mean_r"),
                              ci=K(led, f"coupling.{INDEX}.{c}.l0_7.m03.{mo}.mean_r_ci"))
                     for mo in ("eval", "maturity", "firr", "aug", "annual")}
        V["d"][c] = dict(block=K(led, f"cv.{INDEX}.{c}.l0_7.m03.eval.cvr2_block"),
                         block_ci=K(led, f"cv.{INDEX}.{c}.l0_7.m03.eval.cvr2_block.ci"),
                         loyo=K(led, f"cv.{INDEX}.{c}.l0_7.m03.eval.cvr2_loyo"))
    log("(b) to (d) done")

    O = offsets(panel, arrays, cmb)
    for c in CROPS:
        fips, st, A = arrays[c]
        M = bs.mult(U, cnt, st)
        V["e"][c] = {}
        for d in OFFSETS:
            r = O[c][d]["r"]
            moved = O[c][d]["month"] != O[c][ANCHOR]["month"]
            V["e"][c][str(d)] = dict(mean_r=float(np.nanmean(r)), ci=bs.ci(bs.boot_mean(r, M)), n=int(np.isfinite(r).sum()),
                                     share_moved=float(100 * moved.mean()), n_counties=int(len(fips)),
                                     month_counts={int(k): int(v) for k, v in zip(*np.unique(O[c][d]["month"], return_counts=True))})
        e30 = V["e"][c][str(ANCHOR)]
        assert abs(e30["mean_r"] - K(led, f"coupling.{INDEX}.{c}.l0_7.m03.eval.mean_r")) < TOL, (c, e30["mean_r"])
        assert np.allclose(e30["ci"], K(led, f"coupling.{INDEX}.{c}.l0_7.m03.eval.mean_r_ci"), rtol=0, atol=TOL), c
        mat_equal = bool(np.array_equal(O[c][0]["month"].astype(float),
                                        panel[panel.crop == c].groupby("FIPS").maturity_month.first().reindex(fips).to_numpy(float)))
        V["e"][c]["offset0_is_maturity_month"] = mat_equal
        if mat_equal:
            assert abs(V["e"][c]["0"]["mean_r"] - K(led, f"coupling.{INDEX}.{c}.l0_7.m03.maturity.mean_r")) < TOL, c
    V["anchors"]["e"] = "offset 30 equals the evaluation-month key (mean and interval); offset 0 equals the maturity key where every county's month is the maturity month"
    log("(e) done")

    ab = nass_abandonment()
    tm = t2m_arrays({c: arrays[c][0] for c in CROPS})
    for c in CROPS:
        fips, st, A = arrays[c]
        M = bs.mult(U, cnt, st)
        x, y = A[f"{RECORD}__eval"], A["yield_anomaly"]
        rec, n = bs.corr_rows(x, y); rec = np.where(n >= MIN_JOINT, rec, np.nan)
        rec_mean = K(led, f"coupling.{INDEX}.{c}.l0_7.m03.eval.mean_r")
        assert abs(np.nanmean(rec) - rec_mean) < TOL, c

        f = np.isfinite(rec)
        loso = {int(s): float(rec[f & (st != s)].mean()) for s in np.unique(st[f])}
        smin, smax = min(loso, key=loso.get), max(loso, key=loso.get)

        a = ab[c]
        Ab = np.full(x.shape, np.nan)
        m_ = a.FIPS.isin(fips).to_numpy()
        Ab[np.searchsorted(fips, a.FIPS.to_numpy()[m_]), a.YEAR.to_numpy(int)[m_] - bs.Y0] = a.ab.to_numpy()[m_]
        have = np.isfinite(y)
        covered = have & np.isfinite(Ab)
        scr = covered & (Ab >= ABAND_SCREEN)
        ys = np.where(scr, np.nan, y)
        rs, ns = bs.corr_rows(x, ys); rs = np.where(ns >= MIN_JOINT, rs, np.nan)
        rab, nab = bs.corr_rows(x, Ab); rab = np.where(nab >= MIN_JOINT, rab, np.nan)

        evm = bs.panel_eval(panel, c, fips)
        z = detrend_rows(bs.window_mean(tm[c], evm, 3))
        p_idx, p_tmp, rxy_joint, npj = partial_rows(x, y, z)
        t_matched = int(np.isfinite(z).any(1).sum())
        cells = {"record": dict(mean_r=rec_mean, cls=r_class(rec_mean), tri="reference")}
        lo_d, hi_d = loso[smin] - rec_mean, loso[smax] - rec_mean
        cells["loso_low"] = dict(mean_r=loso[smin], diff=lo_d, cls=r_class(loso[smin]), tri=tri(rec_mean, lo_d, None),
                                 state=smin, n_states=len(loso))
        cells["loso_high"] = dict(mean_r=loso[smax], diff=hi_d, cls=r_class(loso[smax]), tri=tri(rec_mean, hi_d, None),
                                  state=smax, n_states=len(loso))
        ps = paired(rec, rs, M)
        cells["screen"] = dict(mean_r=ps["alt_mean"], diff=ps["diff"], ci=ps["ci"], n=ps["n"], cls=r_class(ps["alt_mean"]),
                               tri=tri(ps["rec_mean"], ps["diff"], ps["ci"]),
                               county_years=int(have.sum()), covered=int(covered.sum()), screened=int(scr.sum()),
                               counties_lost=int((np.isfinite(rec) & ~np.isfinite(rs)).sum()),
                               mean_r_esmi_abandonment=float(np.nanmean(rab)), n_r_esmi_abandonment=int(np.isfinite(rab).sum()))
        pp = paired(rec, p_idx, M)
        cells["partial_t2m"] = dict(mean_r=pp["alt_mean"], diff=pp["diff"], ci=pp["ci"], n=pp["n"], cls=r_class(pp["alt_mean"]),
                                    tri=tri(pp["rec_mean"], pp["diff"], pp["ci"]), counties_with_temperature=t_matched,
                                    counties=int(len(fips)), mean_partial_t2m_yield=float(np.nanmean(p_tmp)),
                                    record_mean_same_counties=pp["rec_mean"])
        V["f"][c] = cells
        for i, fp in enumerate(fips):
            rows.append(dict(crop=c, FIPS=int(fp), state=int(st[i]), r=rec[i], r_area_only=W[c]["ru"][i], r_weighted=W[c]["rw"][i],
                             r_index_weighted_area_only=W[c]["rwu"][i], r_screened=rs[i], r_partial_t2m=p_idx[i],
                             r_partial_t2m_yield=p_tmp[i], r_esmi_abandonment=rab[i]))
    V["anchors"]["f"] = f"record county r recomputed from the panel equals coupling.{INDEX}.*.l0_7.m03.eval.mean_r"
    log("(f) done")

    for c in CROPS:
        b = np.array(K(led, f"lag.{c}.l0_7.loadings"), float)
        a_ = np.abs(b) / np.abs(b).sum()
        lag_abs = float((a_ * np.arange(bs.LAGS)).sum())
        assert abs(lag_abs - K(led, f"lag.{c}.l0_7.weighted_mean_lag")) < TOL, (c, lag_abs)
        p_ = np.clip(b, 0, None); p_ = p_ / p_.sum()
        V["g"][c] = dict(lag_all=lag_abs, lag_all_ci=K(led, f"lag.{c}.l0_7.weighted_mean_lag.ci"),
                         lag_positive=float((p_ * np.arange(bs.LAGS)).sum()), n_negative=int((b < 0).sum()),
                         negative_weight_share=float(a_[b < 0].sum()))
    for a1, a2 in (("corn", "soybean"), ("soybean", "sorghum")):
        V["g"][f"{a1}_vs_{a2}"] = dict(diff_all=V["g"][a1]["lag_all"] - V["g"][a2]["lag_all"],
                                       diff_positive=V["g"][a1]["lag_positive"] - V["g"][a2]["lag_positive"])
    V["anchors"]["g"] = "|b|-weighted lag from the keyed loadings equals lag.*.l0_7.weighted_mean_lag"
    log(f"all computed ({time.time() - t0:.0f} s)")
    return V, pd.DataFrame(rows)

LEVEL_TOL = 1e-8

def excl0(ci_):
    return ci_[0] > 0 or ci_[1] < 0

def levels(V, df):
    statesets = [set(df.state[df.crop == c].astype(int)) for c in CROPS]
    U, cnt = bs.state_draws(statesets)
    for c in CROPS:
        dc = df[df.crop == c]
        st = dc.state.to_numpy(int)
        M = bs.mult(U, cnt, st)
        rec = dc.r.to_numpy(float)
        f = V["f"][c]
        rec_ci = V["c"][c]["eval"]["ci"]
        assert np.allclose(bs.ci(bs.boot_mean(rec, M)), rec_ci, rtol=0, atol=LEVEL_TOL), ("record interval", c)
        rec_resolved = excl0(rec_ci)
        f["record"]["mean_r_ci"] = rec_ci
        f["record"]["tri_drawn"] = "reference"
        for nm in ("loso_low", "loso_high"):
            v = np.where(st != f[nm]["state"], rec, np.nan)
            assert abs(np.nanmean(v) - f[nm]["mean_r"]) < LEVEL_TOL, (c, nm)
            f[nm]["mean_r_ci"] = bs.ci(bs.boot_mean(v, M))
        for nm, col in (("screen", "r_screened"), ("partial_t2m", "r_partial_t2m")):
            alt = dc[col].to_numpy(float)
            ok = np.isfinite(rec) & np.isfinite(alt)
            v = np.where(ok, alt, np.nan)
            assert abs(np.nanmean(v) - f[nm]["mean_r"]) < LEVEL_TOL, (c, nm)
            assert np.allclose(bs.ci(bs.boot_mean(np.where(ok, alt - rec, np.nan), M)), f[nm]["ci"], rtol=0,
                               atol=LEVEL_TOL), ("paired interval", c, nm)
            f[nm]["mean_r_ci"] = bs.ci(bs.boot_mean(v, M))
        for nm in ("loso_low", "loso_high", "screen", "partial_t2m"):
            ci_ = f[nm].get("ci")
            if rec_resolved:
                f[nm]["tri_drawn"] = f[nm]["tri"]
            elif ci_ is not None and excl0(ci_):
                f[nm]["tri_drawn"] = ("up" if f[nm]["diff"] > 0 else "down") + "_filled"
            else:
                f[nm]["tri_drawn"] = "none"
            f[nm]["level_resolved"] = excl0(f[nm]["mean_r_ci"])
        f["record"]["level_resolved"] = rec_resolved
    V["anchors"]["f_levels"] = ("record interval and the paired intervals of the screen and the partial r reproduced "
                                "from the county file to 1e-8")
    return V

def level_keys(V):
    src = "results/figure_S8/data/s11_values.json"
    k = {}
    for c in CROPS:
        f = V["f"][c]
        for nm, key, what in (("loso_low", f"s11.loso.{c}.low.mean_r_ci", "lowest one-state-out mean r"),
                              ("loso_high", f"s11.loso.{c}.high.mean_r_ci", "highest one-state-out mean r"),
                              ("screen", f"s11.screen.{c}.mean_r_ci", "mean r with failures screened"),
                              ("partial_t2m", f"s11.partial_t2m.{c}.mean_r_ci", "mean partial r given 2 m temperature")):
            k[key] = dict(value=f[nm]["mean_r_ci"], n=f[nm].get("n", f[nm].get("n_states")), unit="r",
                          definition=f"95% joint state-bootstrap interval of the {what}, over the counties the cell holds (2,000 draws)",
                          source=src, line="figS8_values.py:levels")
    return k

def keys_from(V):
    src = "results/figure_S8/data/s11_values.json"
    ln = "figS8_values.py:compute"
    k = {}

    def put(key, value, definition, n, unit):
        k[key] = dict(value=value, definition=definition, n=n, source=src, line=ln, unit=unit)
    for c in CROPS:
        a = V["a"][c]
        put(f"s11.weighting.{c}.m03.eval.mean_r_area_only", a["mean_r_area_only"], "cross-county mean yield r of the area-only county ESMI 0-7 cm, 3-month, evaluation month (counties with both r)", a["n"], "r")
        put(f"s11.weighting.{c}.m03.eval.diff", a["diff"], "mean of crop-weighted minus area-only county yield r", a["n"], "r")
        put(f"s11.weighting.{c}.m03.eval.diff_ci", a["diff_ci"], "95% joint state-bootstrap interval of that mean (2,000 draws)", a["n"], "r")
        b = V["b"][c]
        put(f"s11.spearman.{c}.m03.eval.r_pearson_spearman", b["r_pearson_spearman"], "correlation across counties of county Pearson r and Spearman rho", b["n"], "r")
        for d in OFFSETS:
            e = V["e"][c][str(d)]
            put(f"s11.offset.{c}.d{d:02d}.mean_r", e["mean_r"], f"cross-county mean r of the 3-month ESMI 0-7 cm at the month holding the day {d} days before maturity", e["n"], "r")
            put(f"s11.offset.{c}.d{d:02d}.mean_r_ci", e["ci"], "95% joint state-bootstrap interval (2,000 draws)", e["n"], "r")
            put(f"s11.offset.{c}.d{d:02d}.share_moved", e["share_moved"], "percentage of the crop's counties whose month at this offset differs from the evaluation month", e["n_counties"], "%")
        f = V["f"][c]
        for nm in ("loso_low", "loso_high"):
            put(f"s11.loso.{c}.{nm.split('_')[1]}.mean_r", f[nm]["mean_r"], f"{'lowest' if nm.endswith('low') else 'highest'} cross-county mean r with one state left out", f[nm]["n_states"], "r")
        put(f"s11.screen.{c}.mean_r", f["screen"]["mean_r"], f"cross-county mean r with county-years of abandoned share >= {ABAND_SCREEN} removed", f["screen"]["n"], "r")
        put(f"s11.screen.{c}.diff_ci", f["screen"]["ci"], "95% joint state-bootstrap interval of the paired difference from the record", f["screen"]["n"], "r")
        put(f"s11.screen.{c}.screened_share", 100 * f["screen"]["screened"] / f["screen"]["county_years"], "percentage of the crop's county-years screened out", f["screen"]["county_years"], "%")
        put(f"s11.screen.{c}.covered_share", 100 * f["screen"]["covered"] / f["screen"]["county_years"], "percentage of the crop's county-years with an abandoned share", f["screen"]["county_years"], "%")
        put(f"s11.screen.{c}.mean_r_{INDEX}_abandonment", f["screen"]["mean_r_esmi_abandonment"], "cross-county mean r of the ESMI with the abandoned share of planted area, county-years with an abandoned share", f["screen"]["n_r_esmi_abandonment"], "r")
        put(f"s11.partial_t2m.{c}.mean_r", f["partial_t2m"]["mean_r"], "cross-county mean partial r of the ESMI and yield given detrended mean 2 m temperature of the same three months", f["partial_t2m"]["n"], "r")
        put(f"s11.partial_t2m.{c}.diff_ci", f["partial_t2m"]["ci"], "95% joint state-bootstrap interval of the paired difference from the record", f["partial_t2m"]["n"], "r")
        g = V["g"][c]
        put(f"s11.lag.{c}.l0_7.weighted_mean_lag_positive", g["lag_positive"], "weighted mean lag from the positive loadings only", 6, "months")
    return k

def key_into_ledger(keys, path=NL.LEDGER):
    lock = str(path) + ".lockdir"
    for _ in range(120):
        try:
            os.mkdir(lock); break
        except FileExistsError:
            time.sleep(1)
    else:
        raise TimeoutError(lock)
    try:
        led = NL.load(path)
        new = {}
        for k, e in keys.items():
            if k in led:
                assert np.allclose(led[k]["value"], e["value"], rtol=0, atol=1e-12), ("ledger holds a different value, refused", k)
            else:
                new[k] = e
        n0 = len(led)
        if new:
            NL.add(new, path)
        n1 = len(NL.load(path)); assert n1 == n0 + len(new), (n0, n1, len(new))
        return len(new), n1
    finally:
        os.rmdir(lock)

def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o

GRID_DIR = BP.INDEX_DIR

def sums_of(d):
    return dict(l.split()[::-1] for l in open(os.path.join(d, "SHA256SUMS.txt")) if l.strip())

if __name__ == "__main__":
    if "--controls" in sys.argv:
        r = controls()
        json.dump(jsonable(r), open(os.path.join(DATA, "s11_controls.json"), "w"), indent=1)
        print(json.dumps(jsonable({k: (v["pass_"] if isinstance(v, dict) else v) for k, v in r.items()})))
        sys.exit(0 if r["all_pass"] else 1)
    import pandas as pd
    if "--levels" in sys.argv:
        V = levels(json.load(open(OUTV)), pd.read_csv(OUTC))
        json.dump(jsonable(V), open(OUTV, "w"), indent=1)
        lk = level_keys(jsonable(V))
        json.dump(jsonable({**json.load(open(os.path.join(DATA, "s11_keys.json"))), **lk}),
                  open(os.path.join(DATA, "s11_keys.json"), "w"), indent=1)
        if "--dry" not in sys.argv:
            a, n = key_into_ledger(jsonable(lk))
            print(f"level keys added {a}, ledger now {n}")
        sys.exit(0)
    V, df = compute()
    df.to_csv(OUTC, index=False, compression="gzip", float_format="%.10g")
    V = levels(jsonable(V), pd.read_csv(OUTC))
    json.dump(jsonable(V), open(OUTV, "w"), indent=1)
    keys = {**keys_from(jsonable(V)), **level_keys(jsonable(V))}
    json.dump(jsonable(keys), open(os.path.join(DATA, "s11_keys.json"), "w"), indent=1)
    if "--dry" not in sys.argv:
        a, n = key_into_ledger(jsonable(keys))
        print(f"keys added {a}, ledger now {n}")
