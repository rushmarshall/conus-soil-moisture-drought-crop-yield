
"""Values behind Figure 6: county and national correlations of yields with the ONI, PDO and AMO.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys, json, hashlib
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import county_panel as BP
INDEX = BP.INDEX
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "figure_values")
CLIMATE_SHA = {"merged_climate_indices_ONI_PDO_AMO.csv": PIN("0eb755c2dfee6090277a450f96b9490c42942df90763f2360f52a0abfa1980a8")}
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
TELE = ("ONI", "PDO", "AMO")
Y0, Y1 = 1950, 2021
T = Y1 - Y0 + 1
MIN_JOINT, FDR_Q = 20, 0.05

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def input_sha():
    rows = dict(l.split()[::-1] for l in open(os.path.join(BP.PANEL_OUT, "SHA256SUMS.txt")) if l.strip())
    return {"county_panel_r2.parquet": rows["county_panel_r2.parquet"], **CLIMATE_SHA}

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
    with np.errstate(invalid="ignore", divide="ignore"):
        t = r * np.sqrt((n - 2) / np.clip(1 - r * r, 1e-300, None))
        return 2 * stats.t.sf(np.abs(t), n - 2)

def bh(p, q=FDR_Q):
    from statsmodels.stats.multitest import multipletests
    out = np.zeros(len(p), bool); f = np.isfinite(p)
    if f.any():
        out[f] = multipletests(p[f], alpha=q, method="fdr_bh")[0]
    return out

def at_lag(M, evm, lag):
    t = (np.arange(T)[None, :] * 12 + (evm[:, None].astype(int) - 1) - lag)
    out = np.take_along_axis(M, np.clip(t, 0, None), 1)
    return np.where(t >= 0, out, np.nan)

def window_mean(M, evm, k=3):
    return np.mean(np.stack([at_lag(M, evm, j) for j in range(k)]), 0)

def wmean_by_year(v, w):
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    num = np.where(ok, v * w, 0).sum(0); den = np.where(ok, w, 0).sum(0)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

def main(data, plant=None):
    SHA = input_sha()
    for f, h in SHA.items():
        got = sha(os.path.join(data, f))
        if got != h:
            sys.exit(f"REFUSED: {f} sha256 {got[:16]} != {h[:16]}")
    cols = ["FIPS", "crop", "year", "Yield", "yield_anomaly", "yield_trend", "eval_month", "crop_area_km2", f"{INDEX}_swvl1_m03__eval"]
    panel = pd.read_parquet(os.path.join(data, "county_panel_r2.parquet"), columns=cols)
    ci_ = pd.read_csv(os.path.join(data, "merged_climate_indices_ONI_PDO_AMO.csv"), parse_dates=["Date"])
    ci_ = ci_[(ci_.Date.dt.year >= Y0) & (ci_.Date.dt.year <= Y1)].sort_values("Date")
    assert len(ci_) == T * 12 and (ci_.Date.dt.month.values == np.tile(np.arange(1, 13), T)).all()
    coup = json.load(open(os.path.join(RES, "statistics", "coupling.json")))["telecon"]
    summ = pd.read_csv(os.path.join(RES, "statistics", "coupling_summary.csv"))
    pc = pd.read_csv(os.path.join(RES, "statistics", "coupling_per_county.csv.gz"))
    k_win = 2 if plant == "tele" else 3
    gates, out_c, out_n, series = {}, {}, {}, {}
    years = np.arange(Y0, Y1 + 1)
    for c in CROPS:
        p = panel[panel.crop == c]
        fips = np.sort(p.FIPS.unique())
        ri = np.searchsorted(fips, p.FIPS.values); ti = p.year.values - Y0
        A = {}
        for col in ("Yield", "yield_anomaly", "yield_trend", "crop_area_km2", f"{INDEX}_swvl1_m03__eval"):
            a = np.full((len(fips), T), np.nan); a[ri, ti] = p[col].values; A[col] = a
        evm = p.groupby("FIPS").eval_month.first().reindex(fips).values.astype(float)
        pct = np.where(np.isfinite(A["yield_anomaly"]), A["Yield"], np.nan)
        w = np.where(np.isfinite(pct), A["crop_area_km2"], np.nan)
        y_lvl = wmean_by_year(pct, w)
        fy = np.isfinite(y_lvl)
        b1, b0 = np.polyfit(years[fy], y_lvl[fy], 1)
        trend = b0 + b1 * years
        y_nat = 100 * (y_lvl - trend) / trend
        assert np.all(trend[fy] > 0)
        series[c] = {"yield_level": y_lvl, "yield_trend": trend, "yield_anomaly_pct": y_nat}
        for k in TELE:
            Mk = np.repeat(ci_[k].values[None, :].astype(float), len(fips), 0)
            x = window_mean(Mk, evm, k_win)
            r, n = corr_rows(x, A["yield_anomaly"]); r = np.where(n >= MIN_JOINT, r, np.nan)
            pv = pvals(r, n); f = np.isfinite(r)
            sig = bh(np.where(f, pv, np.nan))
            ref = coup[f"{c}.{k.lower()}"]
            d1 = abs(float(np.nanmean(r)) - ref["mean_r"]); d2 = abs(float(100 * (r[f] < 0).mean()) - ref["share_neg"])
            gates[f"G1.{c}.{k}"] = dict(d_mean_r=d1, d_share_neg=d2, pass_=bool(d1 <= 1e-12 and d2 <= 1e-12))
            x_nat = wmean_by_year(np.where(np.isfinite(pct), x, np.nan), w)
            series[c][k] = x_nat
            m = np.isfinite(x_nat) & np.isfinite(y_nat)
            lr = stats.linregress(x_nat[m], y_nat[m])
            out_c[f"{c}.{k.lower()}"] = dict(
                n_counties=int(f.sum()), mean_r=float(np.nanmean(r)),
                uncorrected_share=float(100 * (pv[f] < 0.05).mean()), fdr_share=float(100 * sig[f].mean()),
                uncorrected_share_pos=float(100 * ((pv[f] < 0.05) & (r[f] > 0)).mean()),
                fdr_share_pos=float(100 * (sig[f] & (r[f] > 0)).mean()))
            out_n[f"{c}.{k.lower()}"] = dict(r=float(lr.rvalue), p=float(lr.pvalue), slope=float(lr.slope),
                                             intercept=float(lr.intercept), n_years=int(m.sum()))

        s = pc[(pc.crop == c) & (pc.series == f"{INDEX}_swvl1_m03") & (pc.month == "eval") & np.isfinite(pc.r)]
        q = 0.10 if plant == "bh" else FDR_Q
        my_fdr = float(100 * bh(s.p.values, q).mean()); my_unc = float(100 * (s.p.values < (0.10 if plant == "unc" else 0.05)).mean())
        row = summ[(summ.method == INDEX) & (summ.crop == c) & (summ.layer == "swvl1") & (summ.ts == "m03") & (summ.month == "eval")].iloc[0]
        gates[f"G3.{c}"] = dict(d=abs(my_fdr - row.fdr_share), pass_=bool(abs(my_fdr - row.fdr_share) <= 1e-9))
        gates[f"G4.{c}"] = dict(d=abs(my_unc - row.uncorrected_share), pass_=bool(abs(my_unc - row.uncorrected_share) <= 1e-9))
        out_c[f"{c}.{INDEX}_m03"] = dict(n_counties=int(len(s)), mean_r=float(row.mean_r), ci=[float(row.mean_r_ci_lo), float(row.mean_r_ci_hi)],
                                     uncorrected_share=my_unc, fdr_share=my_fdr,
                                     uncorrected_share_pos=float(100 * ((s.p.values < 0.05) & (s.r.values > 0)).mean()),
                                     fdr_share_pos=float(100 * (s.bh_sig.values & (s.r.values > 0)).mean()))
        if c == "corn":
            ww = np.where(np.isfinite(A[f"{INDEX}_swvl1_m03__eval"]) & (A["crop_area_km2"] > 0), A["crop_area_km2"], np.nan)
            if plant == "weights":
                ww = np.where(np.isfinite(ww), 1.0, np.nan)
            nat = wmean_by_year(A[f"{INDEX}_swvl1_m03__eval"], ww)
            b4 = pd.read_csv(os.path.join(RES, "diagnostics", f"national_corn_{INDEX}_m03_eval_by_year.csv"), index_col=0).iloc[:, 0]
            d = float(np.nanmax(np.abs(nat - b4.reindex(years).values)))
            gates["G2.corn"] = dict(d=d, pass_=bool(d <= 1e-6))
    ok = all(g["pass_"] for g in gates.values())
    print(json.dumps({k: v for k, v in gates.items() if not v["pass_"]}, indent=1) if not ok else "all gates pass")
    if not ok:
        sys.exit(1)
    if plant:
        sys.exit(f"PLANT {plant} passed every gate: the plant did not fire")
    os.makedirs(OUT, exist_ok=True)
    ry = json.load(open(os.path.join(RES, "diagnostics", "refyears.json")))["years"]
    res = dict(rules="(fixed before any value was looked at; the fixed rules where they apply):\n window ONI, PDO and AMO averaged over the 3 months ending at the county's crop month (county_statistics TELE).\n county r Pearson r of that mean with the county yield anomaly, 1950-2021, at least 20 joint years (MIN_JOINT);\n p from t with n - 2 df; Benjamini-Hochberg at q 0.05 within each crop x index over counties with an r\n (county_statistics.bh, FDR_Q). Shares are per cent of counties with an r.\n national per crop and year, the crop-area-weighted mean yield (Yield, weights crop_area_km2 of that year)\n over counties with a finite yield anomaly (the earlier construction with R2 data: national yield first),\n linearly detrended by OLS on year over 1950-2021 and given as per cent of that trend; the index is the\n same weighted mean of each county's 3-month index; OLS and Pearson r of anomaly on index over the years\n with both (scipy linregress).\n ESMI ref the 3-month ESMI 0-7 cm at the crop month (series esmi_swvl1_m03, month eval), the comparator of\n the 3-month index window; its uncorrected share from coupling_per_county.csv.gz.", gates=gates, county=out_c, national=out_n,
               refyears=sorted(ry), inputs={**SHA})
    with open(os.path.join(OUT, "fig8_telecon.json"), "w") as f:
        json.dump(res, f, indent=1)
    rows = []
    for c in CROPS:
        for i, yr in enumerate(years):
            rows.append(dict(crop=c, year=int(yr), yield_level=series[c]["yield_level"][i], yield_trend=series[c]["yield_trend"][i],
                             yield_anomaly_pct=series[c]["yield_anomaly_pct"][i],
                             **{k: series[c][k][i] for k in TELE}))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fig8_national_series.csv"), index=False, float_format="%.10g")
    print("wrote", OUT)

if __name__ == "__main__":
    pl = sys.argv[sys.argv.index("--plant") + 1] if "--plant" in sys.argv else None
    main(sys.argv[1], pl)
