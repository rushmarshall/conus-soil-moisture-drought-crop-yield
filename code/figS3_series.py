
"""Values behind Figure S3: national yield anomaly and crop-weighted ESMI series per crop and year.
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
import county_statistics as bs
import county_panel as BP

RES = os.path.join(HERE, "..", "results")
OUT = os.environ.get("CH1_FIGS3_OUT", os.path.join(RES, "figure_values"))
INDEX = bs.INDEX
PANEL_FILES = ("county_panel_r2.parquet", "county_index_monthly_r2.parquet")
CROPS = bs.CROPS
Y0, Y1, T = bs.Y0, bs.Y1, bs.T
WINDOWS = (1, 3, 6)
LEADS = bs.LEADS

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def panel_sha():
    rows = dict(l.split()[::-1] for l in open(os.path.join(BP.PANEL_OUT, "SHA256SUMS.txt")) if l.strip())
    return {f: rows[f] for f in PANEL_FILES}

def wmean_by_year(v, w):
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    num = np.where(ok, v * w, 0).sum(0); den = np.where(ok, w, 0).sum(0)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

def main(data, plant=None):
    SHA = panel_sha()
    for f, h in SHA.items():
        got = sha(os.path.join(data, f))
        if got != h:
            sys.exit(f"REFUSED: {f} sha256 {got[:16]} != {h[:16]}")
    bs.DATA = data
    cols = ["Yield", "yield_anomaly", "yield_trend", "crop_area_km2"] + [f"{INDEX}_swvl1_m{w:02d}__eval" for w in WINDOWS]
    panel = pd.read_parquet(os.path.join(data, "county_panel_r2.parquet"),
                            columns=["FIPS", "State_FIPS", "crop", "year", "eval_month"] + cols)
    cvj = json.load(open(os.path.join(RES, "statistics", "cv.json")))
    coup = pd.read_csv(os.path.join(RES, "statistics", "coupling_summary.csv"))
    b4 = pd.read_csv(os.path.join(RES, "diagnostics", f"national_corn_{INDEX}_m03_eval_by_year.csv"), index_col=0).iloc[:, 0]
    ref = json.load(open(os.path.join(RES, "diagnostics", "refyears.json")))
    years = np.arange(Y0, Y1 + 1)
    arrays, statesets = {}, []
    for c in CROPS:
        fips, st, A = bs.crop_arrays(panel, c, cols)
        arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = bs.state_draws(statesets)
    gates, nat, fits, lead = {}, {}, {}, {}
    rows = []
    for c in CROPS:
        fips, st, A = arrays[c]
        M = bs.mult(U, cnt, st)
        area = A["crop_area_km2"]

        lvl = np.where(np.isfinite(A["yield_anomaly"]), A["Yield"], np.nan)
        y_lvl = wmean_by_year(lvl, np.where(np.isfinite(lvl), area, np.nan))
        fy = np.isfinite(y_lvl)
        b1, b0 = np.polyfit(years[fy], y_lvl[fy], 1)
        trend = b0 + b1 * years
        assert np.all(trend[fy] > 0)
        y_nat = 100 * (y_lvl - trend) / trend
        nat[c] = dict(yield_anomaly_pct=y_nat)
        for w in WINDOWS:
            x = A[f"{INDEX}_swvl1_m{w:02d}__eval"]
            wt = np.ones_like(area) if (plant == "weights" and c == "corn" and w == 3) else area
            x_nat = wmean_by_year(x, np.where(np.isfinite(x), wt, np.nan))
            nat[c][f"{INDEX}_m{w:02d}"] = x_nat
            m = np.isfinite(x_nat) & np.isfinite(y_nat)
            lr = stats.linregress(x_nat[m], y_nat[m])
            fits[f"{c}.m{w:02d}"] = dict(slope=float(lr.slope), intercept=float(lr.intercept), r=float(lr.rvalue),
                                         p=float(lr.pvalue), n=int(m.sum()), significant=bool(lr.pvalue < 0.05))

        evm = bs.panel_eval(panel, c, fips)
        Mm = bs.monthly_arrays(c, fips, [f"{INDEX}_swvl1_m01", f"{INDEX}_swvl1_m03"])
        for Ld in LEADS:
            src = Mm[f"{INDEX}_swvl1_m01"] if (plant == "insample" and Ld == 0) else Mm[f"{INDEX}_swvl1_m03"]
            x = bs.at_lag(src, evm, Ld)
            r, n, p, rho = bs.family_stats(x, A["yield_anomaly"])
            f = np.isfinite(r)
            r2 = np.where(f, r ** 2, np.nan)
            ins = dict(mean_r2=float(np.mean(r2[f])), ci=bs.ci(bs.boot_mean(r2, M)), n_counties=int(f.sum()))
            xc = bs.at_lag(Mm[f"{INDEX}_swvl1_m03"], evm, Ld + 1 if plant == "lead" else Ld)
            r2b, _ = bs.cv_simple(A["Yield"], xc, "block")
            lead[f"{c}.lead{Ld}"] = dict(insample=ins, cvr2_block=float(np.nanmean(r2b)))

        ref0 = coup[(coup.method == INDEX) & (coup.crop == c) & (coup.layer == "swvl1") & (coup.ts == "m03") &
                    (coup.month == "eval")].mean_r2.values[0]
        d3 = abs(lead[f"{c}.lead0"]["insample"]["mean_r2"] - ref0)
        gates[f"G3.{c}"] = dict(diff=d3, ok=bool(d3 <= 1e-12))
        d4 = max(abs(lead[f"{c}.lead{L}"]["cvr2_block"] - cvj["lead"][f"{c}.lead{L}"]["cvr2_block"]) for L in LEADS)
        gates[f"G4.{c}"] = dict(diff=d4, ok=bool(d4 <= 1e-12))
        for i, yv in enumerate(years):
            rows.append(dict(crop=c, year=int(yv), yield_level=y_lvl[i], yield_trend=trend[i], yield_anomaly_pct=y_nat[i],
                             **{f"{INDEX}_m{w:02d}": nat[c][f"{INDEX}_m{w:02d}"][i] for w in WINDOWS}))

    s = pd.Series(nat["corn"][f"{INDEX}_m03"], index=years)
    d1 = float(np.nanmax(np.abs(s.reindex(b4.index).values - b4.values)))
    gates["G1"] = dict(diff=d1, ok=bool(d1 <= 1e-6))
    k = 5 if plant == "years" else ref["years"].__len__()
    low = sorted(int(v) for v in s.sort_values().index[:k])
    gates["G2"] = dict(years=low, ok=bool(low == sorted(ref["years"])))
    bad = [g for g, v in gates.items() if not v["ok"]]
    print(json.dumps(gates, indent=1))
    if bad:
        sys.exit(f"REFUSED: gates failed {bad}; nothing written")
    os.makedirs(OUT, exist_ok=True)
    res = dict(rules="(fixed before any value was looked at):\n national ESMI per crop, window (1, 3, 6 months) and year, the crop-area-weighted mean (crop_area_km2 of that year)\n of esmi_swvl1_m0W__eval over the crop's counties with a finite value and area > 0 ('s reference-year\n rule, drought_diagnostics.py:248-257, applied to every crop and window).\n national yield the construction of fig6_climate_indices.py: per crop and year the crop-area-weighted mean yield over\n counties with a finite county yield anomaly, linearly detrended by OLS on year over 1950-2021, given as\n per cent of that trend. The same series on both plates, so their rows share one yield axis.\n panel fit OLS of national anomaly on national ESMI over the years with both (scipy linregress): slope, r, p, n;\n the panel tint is p < 0.05.\n in-sample R2 per crop and lead L = 0..3: the 3-month ESMI 0-7 cm L months before the crop month (county_statistics.at_lag on\n esmi_swvl1_m03 of the monthly county index), Pearson r with the county yield anomaly (the panel's\n all-year linear detrending), at least 20 joint years (MIN_JOINT); value = cross-county mean of r^2,\n interval = the 2,000-draw joint state bootstrap of county_statistics (same seed, same draws). Lead 0 is the\n existing key coupling.esmi.<crop>.l0_7.m03.eval.mean_r2, which is not keyed again.", gates=gates, fits=fits, lead=lead,
               inputs={f: h for f, h in SHA.items()}, script_sha256=sha(__file__))
    json.dump(res, open(os.path.join(OUT, "fig7_values.json"), "w"), indent=1)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fig7_national_series.csv"), index=False, float_format="%.10g")
    print("written", OUT)
    return res

def keys(path=None):
    import values_ledger as nl
    from values_ledger import line
    res = json.load(open(os.path.join(OUT, "fig7_values.json")))
    cvj = json.load(open(os.path.join(RES, "statistics", "cv.json")))
    src = "results/figure_values/fig7_values.json"
    e = {}
    for c in CROPS:
        for w in WINDOWS:
            f = res["fits"][f"{c}.m{w:02d}"]
            base = f"fig7.national.{c}.l0_7.m{w:02d}.eval"
            for k, unit, d in (("slope", "percent per ESMI unit", "OLS slope of the national crop-area-weighted yield anomaly (per cent of its linear trend) on the national crop-area-weighted ESMI"),
                               ("r", "r", "Pearson r of the national crop-area-weighted yield anomaly with the national crop-area-weighted ESMI"),
                               ("p", "p", "two-sided p of that r (t with n - 2 df)")):
                e[f"{base}.{k}"] = dict(value=f[k], unit=unit, n=f["n"], source=src, line="figS3_series.py:main fits",
                                        definition=f"{d}, ESMI 0-7 cm, {w}-month window, at the crop month, 1950-2021")
        for L in LEADS[1:]:
            v = res["lead"][f"{c}.lead{L}"]["insample"]
            e[f"cv.{INDEX}.{c}.l0_7.m03.lead{L}.insample_r2"] = dict(
                value=v["mean_r2"], unit="R2", n=v["n_counties"], source=src, line="figS3_series.py:main leads",
                definition=f"cross-county mean in-sample R2 (r squared of the county yield anomaly, all-year linear trend) of the 3-month ESMI 0-7 cm observed {L} months before the crop month; lead 0 is coupling.{INDEX}.{c}.l0_7.m03.eval.mean_r2")
            e[f"cv.{INDEX}.{c}.l0_7.m03.lead{L}.insample_r2.ci"] = dict(
                value=v["ci"], unit="R2", n=v["n_counties"], source=src, line="figS3_series.py:main leads",
                definition="95% joint state-bootstrap interval of that mean (2,000 draws)")
        e[f"cv.{INDEX}.{c}.l0_7.m03.lead0.insample_r2.ci"] = dict(
            value=res["lead"][f"{c}.lead0"]["insample"]["ci"], unit="R2", n=res["lead"][f"{c}.lead0"]["insample"]["n_counties"],
            source=src, line="figS3_series.py:main leads",
            definition=f"95% joint state-bootstrap interval of coupling.{INDEX}.{c}.l0_7.m03.eval.mean_r2 (2,000 draws)")
        e[f"lag.{c}.l0_7.loadings"] = dict(
            value=cvj["lag"][c]["loadings"], unit="standardized coefficient", n=cvj["lag"][c]["n_counties"],
            source="results/statistics/cv.json", line=line("county_statistics.py", r"coef, wts, ml, lam = ridge_run"),
            definition="the six standardized loadings of the pooled ridge distributed-lag regression, lag 0 (crop month) to 5, 1-month ESMI 0-7 cm")
    nl.add(e, path) if path else nl.add(e)
    print(f"added {len(e)} keys")

if __name__ == "__main__":
    if "--keys" in sys.argv:
        keys(os.environ.get("CH1_FIGS3_LEDGER"))
    else:
        pl = sys.argv[sys.argv.index("--plant") + 1] if "--plant" in sys.argv else None
        main(sys.argv[1], pl)
