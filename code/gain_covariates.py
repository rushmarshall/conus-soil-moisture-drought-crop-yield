"""The calibrated six-month gain (0-7 cm reference test) under two hydroclimatic alternatives, ERA5-Land county-month climate.

Stage temp: yields residualized on growing-season temperature before the test. The temperature is the covariate of the
printed temperature partials (s11.partial_t2m): the 3-month mean 2 m air temperature ending at the evaluation month,
detrended per county. Each county's anomaly (Yield - yield_trend) loses its least-squares slope on that temperature over
the county's own record, and the same test (blocked five-year folds, 200 permutations, the seed streams of layer_lag.py)
runs on trend + residual. Gates before any new value: the s11 partials reproduce (1e-9), the residual is uncorrelated with
temperature in every county (1e-10), and the unresidualized gain reproduces the printed value (1e-12). The unresidualized
gain on the county-years that have temperature is reported beside it, so the change isolates temperature, not sample.

Stage spi: the same test with a standardized precipitation index in place of ESMI: SPI-6 at the evaluation month against
the best of SPI-1 at lags 0 to 5. SPI per county and calendar month, gamma distribution (Thom maximum-likelihood
approximation) with the probability of zero, fitted on 1991-2020 like the ESMI. Gates: the printed ESMI gain reproduces
in the same run (1e-12), and the 1991-2020 SPI has mean within 0.05 of 0 and sd within 0.10 of 1 for the median county-month.
ERA5-Land January 1981 precipitation is absent from the county-month file; accumulations holding it are missing.

Stage temp also runs the 6-month temperature window (the test's own window). Stage spi also runs ESMI on the SPI county-years,
and gates the county-month precipitation against gridMET 1991-2020 mean annual precipitation (Spearman above 0.9).
Usage: gain_covariates.py temp|spi | numbers temp|spi [--publish]
Writes results/statistics/gain_temp.json, gain_spi.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, WORK, PUBLISHED, published_values  # noqa: E402
import json, os, sys
import multiprocessing as mp
import numpy as np
import county_statistics as B
import skill_benchmark as R
import further_analyses as F

CLIM = os.path.join(WORK, "county_climate", "era5l_county_month_climate_1950_2024.parquet")
OUT = os.path.join(B.RES, "statistics")
BASE = (1991, 2020)
SEEDS = dict(zip(B.CROPS, np.random.SeedSequence(R.BENCH_SEED + 1000).spawn(len(B.CROPS))))  # layer_lag.py's streams
_JOBS = {}


def climate(col, fips):
    import pandas as pd
    t = pd.read_parquet(CLIM, columns=["Year", "Month", "FIPS", col]); t = t[(t.Year >= B.Y0) & (t.Year <= B.Y1) & t.FIPS.isin(fips)]
    M = np.full((len(fips), B.T * 12), np.nan)
    M[np.searchsorted(fips, t.FIPS.values), (t.Year.values - B.Y0) * 12 + t.Month.values - 1] = t[col].values
    return M


def _job(key):
    Y, tr, X6, L, c = _JOBS[key]
    ss = np.random.SeedSequence(SEEDS[c].entropy, spawn_key=SEEDS[c].spawn_key)  # fresh copy: spawn() is stateful
    return key, R.repair_permutation(Y, tr, X6, L, ss)[0]


def run_jobs(jobs):
    _JOBS.clear(); _JOBS.update(jobs)
    with mp.get_context("fork").Pool(min(len(jobs), mp.cpu_count())) as pool:
        return dict(pool.imap_unordered(_job, list(jobs)))


def setup():
    panel = B.load_panel(); arrays, sets = {}, []
    for c in B.CROPS:
        fips, st, A = B.crop_arrays(panel, c, ["Yield", "yield_trend", "yield_anomaly", f"{B.INDEX}_swvl1_m06__eval", f"{B.INDEX}_swvl1_m03__eval"])
        arrays[c] = (fips, st, A); sets.append(set(st))
    U, cnt = B.state_draws(sets)
    return panel, arrays, U, cnt


def esmi_L(panel, c, fips):
    m1 = f"{B.INDEX}_swvl1_m01"
    return B.lag_stack(B.monthly_arrays(c, fips, [m1])[m1], B.panel_eval(panel, c, fips))


def summ(d, M):
    s = R.summ(d, M); s["side"] = "gain" if s["ci"][0] > 0 else ("loss" if s["ci"][1] < 0 else "spans zero"); return s


def control_dev(c, s, pub):
    k = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
    return float(np.max(np.abs(np.subtract([s["mean"]] + s["ci"], [pub[k + ".mean"]["value"]] + pub[k + ".ci"]["value"]))))


def stage_temp():
    pub = published_values(); panel, arrays, U, cnt = setup()
    out = dict(item="six-month gain on yields residualized on growing-season temperature", gate={}, crops={})
    jobs, aux = {}, {}
    for c in B.CROPS:
        fips, st, A = arrays[c]
        evm = F.crop_month(c, fips)
        assert np.array_equal(evm, B.panel_eval(panel, c, fips), equal_nan=True), c
        Tm = climate("t2m_mean_C", fips)
        L = esmi_L(panel, c, fips); X6 = A[f"{B.INDEX}_swvl1_m06__eval"]
        jobs[(c, "record")] = (A["Yield"], A["yield_trend"], X6, L, c)
        aux[c] = dict(county_years_record=int(np.isfinite(A["Yield"]).sum()))
        for w in (3, 6):  # 3: the s11 covariate (gated); 6: the window of the test itself
            z = F.detrend(np.mean(np.stack([F.shift(Tm, evm, k) for k in range(w)]), 0))
            if w == 3:
                x, y = A[f"{B.INDEX}_swvl1_m03__eval"], A["yield_anomaly"]
                rec, _ = F.r_rows(x, y); ps, _ = F.partials(x, y, z); f = np.isfinite(rec) & np.isfinite(ps)
                out["gate"][f"s11.{c}"] = F.close(float(ps[f].mean()), pub[f"s11.partial_t2m.{c}.mean_r"]["value"], 1e-9)
            a = A["Yield"] - A["yield_trend"]; ok = np.isfinite(a) & np.isfinite(z); n = ok.sum(1)
            za, aa = np.where(ok, z, 0), np.where(ok, a, 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                zb, ab = za.sum(1) / n, aa.sum(1) / n
                b = ((za - zb[:, None]) * (aa - ab[:, None]) * ok).sum(1) / (((za - zb[:, None]) ** 2) * ok).sum(1)
            res = np.where(ok, a - b[:, None] * (z - zb[:, None]), np.nan)
            rr, _ = F.r_rows(res, np.where(ok, z, np.nan), 3)
            out["gate"][f"orthogonal.t{w}.{c}"] = (bool(np.nanmax(np.abs(rr)) <= 1e-10), float(np.nanmax(np.abs(rr))))
            jobs[(c, f"same_years_t{w}")] = (np.where(ok, A["Yield"], np.nan), A["yield_trend"], X6, L, c)
            jobs[(c, f"residualized_t{w}")] = (np.where(ok, A["yield_trend"] + res, np.nan), A["yield_trend"], X6, L, c)
            aux[c][f"t{w}"] = dict(county_years_with_temperature=int(ok.sum()), median_slope_per_C=float(np.nanmedian(b)),
                                   share_counties_negative_slope=float(np.mean(b[np.isfinite(b)] < 0)))
    assert all(g[0] for g in out["gate"].values()), out["gate"]
    D = run_jobs(jobs)
    for c in B.CROPS:
        M = B.mult(U, cnt, arrays[c][1])
        r = {a: summ(D[(c, a)], M) for a in ("record", "same_years_t3", "residualized_t3", "same_years_t6", "residualized_t6")}
        dev = control_dev(c, r["record"], pub); out["gate"][f"record.{c}"] = (bool(dev <= 1e-12), dev)
        for w in (3, 6):
            dd = D[(c, f"residualized_t{w}")] - D[(c, f"same_years_t{w}")]
            r[f"residualized_minus_same_years_t{w}"] = dict(mean=float(np.nanmean(dd)), ci=B.ci(B.boot_mean(dd, M)))
        out["crops"][c] = dict(r, **aux[c])
        R.log(f"temp {c}: {json.dumps(out['crops'][c])}")
    out["pass_"] = all(g[0] for g in out["gate"].values())
    assert out["pass_"], out["gate"]
    R.save(out, "statistics", "gain_temp.json")


def spi(P, k):
    """SPI-k per county (rows) and calendar month on a county x month matrix of monthly totals; 1991-2020 fit."""
    from scipy import stats
    A = np.full_like(P, np.nan)
    for j in range(k - 1, P.shape[1]):
        A[:, j] = P[:, j - k + 1:j + 1].sum(1)  # NaN if any month is missing
    out = np.full_like(P, np.nan)
    yr = B.Y0 + np.arange(P.shape[1]) // 12
    for m in range(12):
        cols = np.arange(m, P.shape[1], 12); base = cols[(yr[cols] >= BASE[0]) & (yr[cols] <= BASE[1])]
        Xb = A[:, base]; nb = np.isfinite(Xb).sum(1)
        q = np.where(nb > 0, (Xb == 0).sum(1) / np.maximum(nb, 1), np.nan)
        pos = np.where(Xb > 0, Xb, np.nan)
        mu = np.nanmean(pos, 1); Aa = np.log(mu) - np.nanmean(np.log(pos), 1)
        alpha = (1 + np.sqrt(1 + 4 * Aa / 3)) / (4 * Aa); beta = mu / alpha
        x = A[:, cols]
        G = stats.gamma.cdf(np.where(x > 0, x, 0), alpha[:, None], scale=beta[:, None])
        H = q[:, None] + (1 - q[:, None]) * G  # McKee et al. (1993): H = q + (1 - q) G, so a zero total takes H = q
        out[:, cols] = np.where(np.isfinite(x) & (nb[:, None] >= 25), stats.norm.ppf(np.clip(H, 1e-6, 1 - 1e-6)), np.nan)
    return out


def spi_selftest():
    rng = np.random.default_rng(3); P = rng.gamma(2.0, 30.0, size=(40, B.T * 12))
    S = spi(P, 1); yr = B.Y0 + np.arange(P.shape[1]) // 12; b = (yr >= BASE[0]) & (yr <= BASE[1])
    ok = abs(np.nanmean(S[:, b])) < 0.05 and abs(np.nanstd(S[:, b]) - 1) < 0.05
    S6 = spi(P, 6); ok &= bool(np.isnan(S6[:, :5]).all() and np.isfinite(S6[:, 5:]).all())
    assert ok, "spi selftest"; return True


def stage_spi():
    import pandas as pd
    from scipy.stats import spearmanr
    pub = published_values(); panel, arrays, U, cnt = setup(); spi_selftest()
    out = dict(item="six-month gain with SPI in place of ESMI", gate=dict(spi_selftest=(True, None)), crops={}, spi_check={})
    t = pd.read_parquet(CLIM, columns=["Year", "FIPS", "precip_mm"]); t = t[(t.Year >= BASE[0]) & (t.Year <= BASE[1])]
    pa = (t.groupby("FIPS").precip_mm.sum() / (BASE[1] - BASE[0] + 1)).rename("era5l")
    g = pd.read_csv(os.path.join(ROOT, "data", "inputs", "county_aridity_class.csv"))
    m = g.set_index("FIPS").join(pa, how="inner")
    rho = float(spearmanr(m.era5l, m.P_ann_mm).statistic); ratio = float((m.era5l / m.P_ann_mm).median())
    out["precip_vs_gridmet"] = dict(n_counties=int(len(m)), spearman=rho, median_ratio_era5l_to_gridmet=ratio)
    out["gate"]["precip_vs_gridmet"] = (bool(rho > 0.9), rho)
    jobs, aux = {}, {}
    for c in B.CROPS:
        fips, st, A = arrays[c]; evm = B.panel_eval(panel, c, fips)
        P = climate("precip_mm", fips)
        S1, S6 = spi(P, 1), spi(P, 6)
        yr = B.Y0 + np.arange(P.shape[1]) // 12; b = (yr >= BASE[0]) & (yr <= BASE[1])
        mcm = [np.nanmean(S1[:, b][:, m::12], 1) for m in range(12)]; scm = [np.nanstd(S1[:, b][:, m::12], 1) for m in range(12)]
        med_m, med_s = float(np.nanmedian(np.concatenate(mcm))), float(np.nanmedian(np.concatenate(scm)))
        out["spi_check"][c] = dict(median_baseline_mean_spi1=med_m, median_baseline_sd_spi1=med_s)
        out["gate"][f"spi_baseline.{c}"] = (bool(abs(med_m) < 0.05 and abs(med_s - 1) < 0.10), [med_m, med_s])
        Ls = B.lag_stack(S1, evm); X6s = B.at_lag(S6, evm, 0)
        jobs[(c, "esmi")] = (A["Yield"], A["yield_trend"], A[f"{B.INDEX}_swvl1_m06__eval"], esmi_L(panel, c, fips), c)
        jobs[(c, "spi")] = (A["Yield"], A["yield_trend"], X6s, Ls, c)
        ok = np.isfinite(A["Yield"]) & np.isfinite(X6s) & np.isfinite(Ls).all(0)
        jobs[(c, "esmi_same_years")] = (np.where(ok, A["Yield"], np.nan), A["yield_trend"], A[f"{B.INDEX}_swvl1_m06__eval"], esmi_L(panel, c, fips), c)
        aux[c] = dict(county_years_spi=int(ok.sum()), county_years_record=int(np.isfinite(A["Yield"]).sum()))
    assert all(g[0] for g in out["gate"].values()), out["gate"]
    D = run_jobs(jobs)
    for c in B.CROPS:
        M = B.mult(U, cnt, arrays[c][1])
        e, s, es = summ(D[(c, "esmi")], M), summ(D[(c, "spi")], M), summ(D[(c, "esmi_same_years")], M)
        dev = control_dev(c, e, pub); out["gate"][f"record.{c}"] = (bool(dev <= 1e-12), dev)
        dd = D[(c, "spi")] - D[(c, "esmi_same_years")]
        out["crops"][c] = dict(esmi=e, esmi_same_years=es, spi=s, spi_minus_esmi=dict(mean=float(np.nanmean(dd)), ci=B.ci(B.boot_mean(dd, M))), **aux[c])
        R.log(f"spi {c}: {json.dumps(out['crops'][c])}")
    out["pass_"] = all(g[0] for g in out["gate"].values())
    assert out["pass_"], out["gate"]
    R.save(out, "statistics", "gain_spi.json")


GDEF = ("permutation-calibrated gain in blocked cross-validated R2 of the 6-month value over the best single 1-month value of the "
        "same six months chosen inside each training fold, cross-county mean (200 permutations, five-year blocked folds)")


def keys(which):
    d = json.load(open(os.path.join(OUT, f"gain_{which}.json"))); assert d["pass_"]
    src, ln = f"results/statistics/gain_{which}.json", f"gain_covariates.py:stage_{which}"
    k = {}
    def put(key, s, df):
        k[key + ".mean"] = dict(value=s["mean"], definition=df, n=s.get("n"), source=src, line=ln, unit="R2")
        k[key + ".ci"] = dict(value=s["ci"], definition="95% joint state-bootstrap interval (2,000 draws) of " + key + ".mean", n=s.get("n"), source=src, line=ln, unit="R2")
    for c, r in d["crops"].items():
        cc = c.replace("_", " ")
        if which == "temp":
            for w in (3, 6):
                P = f"accum.{c}.l0_7.gain_m6_vs_benchmark.t2m{w}_resid"
                put(P, r[f"residualized_t{w}"], f"{cc}: {GDEF}, ESMI 0-7 cm, yield anomalies residualized per county (full-record least squares) on the detrended {w}-month mean 2 m air temperature ending at the evaluation month (ERA5-Land)")
                put(P + ".same_years", r[f"same_years_t{w}"], f"{cc}: the same gain without residualization, on the county-years that have that temperature")
                put(P + ".minus_same_years", r[f"residualized_minus_same_years_t{w}"], f"{cc}: residualized minus unresidualized gain per county, on the same county-years and permutation streams")
        else:
            P = f"accum.{c}.spi.gain_m6_vs_benchmark"
            put(P, r["spi"], f"{cc}: {GDEF}, standardized precipitation index (ERA5-Land precipitation, gamma fit per county and calendar month, 1991-2020) in place of ESMI: SPI-6 at the evaluation month against SPI-1 at lags 0 to 5")
            put(P + ".minus_esmi", r["spi_minus_esmi"], f"{cc}: SPI gain minus ESMI 0-7 cm gain per county, ESMI restricted to the SPI county-years, same permutation streams")
    return k


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "temp":
        stage_temp()
    elif st == "spi":
        stage_spi()
    elif st == "numbers":
        k = keys(sys.argv[2]); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            publish_values.append(k); print("appended", len(k), PUBLISHED)
