
"""Values behind Figure 6: signed county shares and the trend-form sensitivity.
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
import fig6_climate_indices as T8

RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "figure_values", "fig8_r3.json")
INDEX = T8.INDEX
SHA_RES = {"fig8_national_series.csv": PIN("bf418154d3c643d8f3e2c8af89c3b7a94a7de876eb62c7503c9338ad2ecf6b62"),
           "fig8_telecon.json": PIN("17959279a06a529fa29fc8a4f7d9814839311dbaf9d88372c0b4145d88cd35b1")}
CROPS, TELE, Y0, Y1, T = T8.CROPS, T8.TELE, T8.Y0, T8.Y1, T8.T
MIN_DETREND = 10

def detrend_rows(Yl, deg):
    yrs = np.arange(Y0, Y1 + 1, dtype=float)
    out = np.full_like(Yl, np.nan)
    for i in range(Yl.shape[0]):
        f = np.isfinite(Yl[i])
        if f.sum() < MIN_DETREND:
            continue
        c = np.polyfit(yrs[f], Yl[i, f], deg)
        out[i, f] = Yl[i, f] - np.polyval(c, yrs[f])
    return out

def shares(r, pv, sig, f):
    return dict(uncorrected_share=float(100 * (pv[f] < 0.05).mean()), fdr_share=float(100 * sig[f].mean()),
                uncorrected_share_pos=float(100 * ((pv[f] < 0.05) & (r[f] > 0)).mean()),
                fdr_share_pos=float(100 * (sig[f] & (r[f] > 0)).mean()))

def bh_vec(p):
    return [bool(b) for b in T8.bh(np.asarray(p, float))]

def main(data, plant=None):
    SHA = T8.input_sha()
    for f, h in SHA.items():
        got = T8.sha(os.path.join(data, f))
        if got != h:
            sys.exit(f"REFUSED: {f} sha256 {got[:16]} != {h[:16]}")
    for f, h in SHA_RES.items():
        got = T8.sha(os.path.join(RES, "figure_values", f))
        if got != h:
            sys.exit(f"REFUSED: {f} sha256 {got[:16]} != {h[:16]}")
    tel = json.load(open(os.path.join(RES, "figure_values", "fig8_telecon.json")))
    ser = pd.read_csv(os.path.join(RES, "figure_values", "fig8_national_series.csv"))
    cols = ["FIPS", "crop", "year", "Yield", "yield_anomaly", "eval_month", f"{INDEX}_swvl1_m03__eval"]
    panel = pd.read_parquet(os.path.join(data, "county_panel_r2.parquet"), columns=cols)
    ci_ = pd.read_csv(os.path.join(data, "merged_climate_indices_ONI_PDO_AMO.csv"), parse_dates=["Date"])
    ci_ = ci_[(ci_.Date.dt.year >= Y0) & (ci_.Date.dt.year <= Y1)].sort_values("Date")
    pc = pd.read_csv(os.path.join(RES, "statistics", "coupling_per_county.csv.gz"))
    gates, county, quad = {}, {}, {}
    neg_thr = 0.10 if plant == "sign" else 0.05
    for c in CROPS:
        p = panel[panel.crop == c]
        fips = np.sort(p.FIPS.unique()); ri = np.searchsorted(fips, p.FIPS.values); ti = p.year.values - Y0
        A = {}
        for col in ("Yield", "yield_anomaly", f"{INDEX}_swvl1_m03__eval"):
            a = np.full((len(fips), T), np.nan); a[ri, ti] = p[col].values; A[col] = a
        evm = p.groupby("FIPS").eval_month.first().reindex(fips).values.astype(float)
        lin = detrend_rows(A["Yield"], 0 if plant == "detrend" else 1)
        both = np.isfinite(lin) & np.isfinite(A["yield_anomaly"])
        d3 = float(np.nanmax(np.abs(lin[both] - A["yield_anomaly"][both])))
        same = bool((np.isfinite(lin) == np.isfinite(A["yield_anomaly"])).all())
        gates[f"G3.{c}"] = dict(d=d3, same_rows=same, pass_=bool(d3 <= 1e-6 and same))
        qa = detrend_rows(A["Yield"], 2)
        for k in TELE:
            Mk = np.repeat(ci_[k].values[None, :].astype(float), len(fips), 0)
            x = T8.window_mean(Mk, evm, 2 if plant == "county" else 3)
            for form, Y in (("linear", A["yield_anomaly"]), ("quadratic", qa)):
                r, n = T8.corr_rows(x, Y); r = np.where(n >= T8.MIN_JOINT, r, np.nan)
                pv = T8.pvals(r, n); f = np.isfinite(r); sig = T8.bh(np.where(f, pv, np.nan))
                sh = shares(r, pv, sig, f)
                ent = dict(n_counties=int(f.sum()), mean_r=float(np.nanmean(r)), **sh,
                           uncorrected_share_neg=float(100 * ((pv[f] < neg_thr) & (r[f] < 0)).mean()),
                           fdr_share_neg=float(100 * (sig[f] & (r[f] < 0)).mean()))
                if form == "linear":
                    ref = tel["county"][f"{c}.{k.lower()}"]
                    d1 = max(abs(ent[q] - ref[q]) for q in ("mean_r", "uncorrected_share", "fdr_share",
                                                            "uncorrected_share_pos", "fdr_share_pos"))
                    gates[f"G1.{c}.{k}"] = dict(d=d1, pass_=bool(d1 <= 1e-9))
                    county[f"{c}.{k.lower()}"] = ent
                else:
                    quad[f"{c}.{k.lower()}"] = dict(n_counties=ent["n_counties"], mean_r=ent["mean_r"],
                                                    uncorrected_share=ent["uncorrected_share"], fdr_share=ent["fdr_share"])

        s = pc[(pc.crop == c) & (pc.series == f"{INDEX}_swvl1_m03") & (pc.month == "eval") & np.isfinite(pc.r)]
        r, pv, sig = s.r.values, s.p.values, s.bh_sig.values.astype(bool); f = np.ones(len(r), bool)
        ent = dict(n_counties=int(len(r)), **shares(r, pv, sig, f),
                   uncorrected_share_neg=float(100 * ((pv < neg_thr) & (r < 0)).mean()),
                   fdr_share_neg=float(100 * (sig & (r < 0)).mean()))
        ref = tel["county"][f"{c}.{INDEX}_m03"]
        d1 = max(abs(ent[q] - ref[q]) for q in ("uncorrected_share", "fdr_share", "uncorrected_share_pos", "fdr_share_pos"))
        gates[f"G1.{c}.{INDEX.upper()}"] = dict(d=d1, pass_=bool(d1 <= 1e-9))
        county[f"{c}.{INDEX}_m03"] = ent
        rq, nq = T8.corr_rows(A[f"{INDEX}_swvl1_m03__eval"], qa); rq = np.where(nq >= T8.MIN_JOINT, rq, np.nan)
        pq = T8.pvals(rq, nq); fq = np.isfinite(rq); sq = T8.bh(np.where(fq, pq, np.nan))
        rl, nl = T8.corr_rows(A[f"{INDEX}_swvl1_m03__eval"], A["yield_anomaly"]); rl = np.where(nl >= T8.MIN_JOINT, rl, np.nan)
        quad[f"{c}.{INDEX}_m03"] = dict(n_counties=int(fq.sum()), mean_r=float(np.nanmean(rq)),
                                    uncorrected_share=float(100 * (pq[fq] < 0.05).mean()), fdr_share=float(100 * sq[fq].mean()),
                                    linear_mean_r_recomputed=float(np.nanmean(rl)))
    for key, ent in county.items():
        for t in ("uncorrected", "fdr"):
            d2 = abs(ent[f"{t}_share_pos"] + ent[f"{t}_share_neg"] - ent[f"{t}_share"])
            gates[f"G2.{key}.{t}"] = dict(d=d2, pass_=bool(d2 <= 1e-9))

    nat = {}
    for c in CROPS:
        d = ser[ser.crop == c].sort_values("year"); yl = d.yield_level.values; yr = d.year.values.astype(float)
        qtr = np.polyval(np.polyfit(yr, yl, 2), yr); yq = 100 * (yl / qtr - 1)
        for k in TELE:
            x = d[k].values
            lr = stats.linregress(x, d.yield_anomaly_pct.values)
            qr = stats.linregress(x, yq)
            if plant == "national":
                lr = qr
            fd = stats.linregress(np.diff(x), np.diff(np.log(yl)))
            ref = tel["national"][f"{c}.{k.lower()}"]
            d4 = max(abs(lr.rvalue - ref["r"]) / abs(ref["r"]), abs(lr.pvalue - ref["p"]) / ref["p"])
            gates[f"G4.{c}.{k}"] = dict(d_rel=float(d4), pass_=bool(d4 <= 1e-6))
            nat[f"{c}.{k.lower()}"] = dict(linear=dict(r=ref["r"], p=ref["p"]), quadratic=dict(r=float(qr.rvalue), p=float(qr.pvalue)),
                                           first_difference=dict(r=float(fd.rvalue), p=float(fd.pvalue), n_years=int(len(x) - 1)))
    keys = list(nat)
    for form in ("linear", "quadratic", "first_difference"):
        passed = bh_vec([nat[k][form]["p"] for k in keys])
        for k, b in zip(keys, passed):
            nat[k][form]["bh15"] = b
    for k in keys:
        nat[k]["tint"] = nat[k]["linear"]["bh15"]
    ok = all(g["pass_"] for g in gates.values())
    print(json.dumps({k: v for k, v in gates.items() if not v["pass_"]}, indent=1)[:3000] if not ok else "all gates pass")
    if not ok:
        sys.exit(1)
    if plant:
        sys.exit(f"PLANT {plant} passed every gate: the plant did not fire")
    res = dict(rules="signed shares per crop and index (and the 3-month ESMI 0-7 cm at the crop month), the share of counties with p < 0.05\n and with Benjamini-Hochberg significance at q 0.05, split by the sign of r: pos (r > 0) and neg (r < 0),\n in per cent of counties with an r; the county r, p and BH are those of fig6_climate_indices.py (index) and\n coupling_per_county.csv.gz (ESMI).\n tint rule a scatter of national yield against a climate index is tinted where its national least-squares fit (the plate's linearly detrended\n series) passes Benjamini-Hochberg at q 0.05 across the 15 fits of the plate, the false discovery control\n that q draws for the counties.\n trend form sensitivity only, never a tint condition: the national fit refitted with the yield detrended by a\n quadratic in year (per cent of that trend), and as first differences of log yield against first\n differences of the index; the county mean r of each index and of the ESMI with the county yield\n detrended by a quadratic in year (level residual, the panel's linear rule with degree 2, at least 10\n values), at least 20 joint years, with its shares at p < 0.05 and BH q 0.05. BH across the 15 national\n fits is reported under each form.", gates=gates, county_signed=county,
               county_quadratic=quad, national=nat, inputs={**SHA, **SHA_RES})
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT)

if __name__ == "__main__":
    pl = sys.argv[sys.argv.index("--plant") + 1] if "--plant" in sys.argv else None
    main(sys.argv[1], pl)
