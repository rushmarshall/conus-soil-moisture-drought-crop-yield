
"""Values behind Figure S3: the tint rule, its trend-form sensitivity and the ONI class of each year.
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
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from county_statistics import INDEX
RES = os.path.join(HERE, "..", "results")
H = os.path.join(RES, "figure_values")
OUT = os.environ.get("CH1_FIGS3_TINT_OUT", os.path.join(H, "fig7_r3.json"))
SHA = {"fig7_national_series.csv": PIN("18a40fcc7217ecee25bef3e2b91554bbbfa1ae3ad78343f161978b99871fccbd"),
       "fig8_national_series.csv": PIN("bf418154d3c643d8f3e2c8af89c3b7a94a7de876eb62c7503c9338ad2ecf6b62"),
       "fig7_values.json": PIN("b810d089a64266fb8c65f84220e722811d7844ad8be0ce13a603032aea93b660")}
CROPS = ["corn", "soybean", "winter_wheat", "cotton", "sorghum"]
WINDOWS = (1, 3, 6)
ONI_WARM, ONI_COOL, Q = 0.5, -0.5, 0.05
FORMS = ("linear", "quadratic", "first_difference")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def stepup(p, q=Q):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, n + 1) / n
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    out = np.zeros(n, bool); out[o[:k]] = True
    return out

def main(plant=None):
    for f, h in SHA.items():
        got = sha(os.path.join(H, f))
        if got != h:
            sys.exit(f"input {f} sha256 {got[:16]} differs from the recorded {h[:16]}")
    s7 = pd.read_csv(os.path.join(H, "fig7_national_series.csv"))
    s8 = pd.read_csv(os.path.join(H, "fig8_national_series.csv"))
    if plant == "join":
        s8 = s8.iloc[1:]
    F7 = json.load(open(os.path.join(H, "fig7_values.json")))
    NUM = json.load(open(os.path.join(RES, "values.json")))
    gates = {}
    j = s7.merge(s8[["crop", "year", "yield_anomaly_pct", "ONI"]], on=["crop", "year"], how="left", suffixes=("", "_f8"))
    dy = float(np.nanmax(np.abs(j.yield_anomaly_pct - j.yield_anomaly_pct_f8))) if j.yield_anomaly_pct_f8.notna().all() else np.inf
    gates["G3"] = dict(rows=int(len(j)), oni_missing=int(j.ONI.isna().sum()), max_d_yield=dy,
                       pass_=bool(len(j) == 360 and j.ONI.notna().all() and dy == 0.0))
    nat = {}
    for c in CROPS:
        d = j[j.crop == c].sort_values("year"); yl = d.yield_level.values; yr = d.year.values.astype(float)
        yq = 100 * (yl / np.polyval(np.polyfit(yr, yl, 2), yr) - 1)
        for w in WINDOWS:
            x = d[f"{INDEX}_m{w:02d}"].values
            lr = stats.linregress(x, d.yield_anomaly_pct.values); qr = stats.linregress(x, yq)
            fd = stats.linregress(np.diff(x), np.diff(np.log(yl)))
            if plant == "national":
                lr = qr
            k = f"{c}.m{w:02d}"; ref = F7["fits"][k]
            kr, kp = (NUM[f"fig7.national.{c}.l0_7.m{w:02d}.eval.{s}"]["value"] for s in ("r", "p"))
            d1 = max(abs(lr.rvalue - ref["r"]) / abs(ref["r"]), abs(lr.pvalue - ref["p"]) / ref["p"],
                     abs(lr.rvalue - kr) / abs(kr), abs(lr.pvalue - kp) / kp)
            gates[f"G1.{k}"] = dict(d_rel=float(d1), pass_=bool(d1 <= 1e-6))
            nat[k] = dict(linear=dict(r=ref["r"], p=ref["p"]), quadratic=dict(r=float(qr.rvalue), p=float(qr.pvalue)),
                          first_difference=dict(r=float(fd.rvalue), p=float(fd.pvalue), n_years=int(len(x) - 1)))
    keys = list(nat)
    for form in FORMS:
        p = [nat[k][form]["p"] for k in keys]
        a = multipletests(p, alpha=Q, method="fdr_bh")[0]
        b = stepup(p) if plant != "bh" else np.asarray(p) <= Q / len(p)
        gates[f"G2.{form}"] = dict(n_pass=int(a.sum()), same=bool((a == b).all()), pass_=bool((a == b).all()))
        for k, v in zip(keys, a):
            nat[k][form]["bh15"] = bool(v)
    oni = {}
    for c in CROPS:
        d = j[j.crop == c]
        cls = np.where(d.ONI >= ONI_WARM, "warm", np.where(d.ONI <= ONI_COOL, "cool", "neutral"))
        oni[c] = {int(y): str(k) for y, k in zip(d.year, cls)}
    ok = all(g["pass_"] for g in gates.values())
    print("all gates pass" if ok else json.dumps({k: v for k, v in gates.items() if not v["pass_"]}, indent=1)[:3000])
    if not ok:
        sys.exit(1)
    if plant:
        sys.exit(f"PLANT {plant} passed every gate: the plant did not fire")
    counts = {c: {k: sum(1 for v in oni[c].values() if v == k) for k in ("warm", "neutral", "cool")} for c in CROPS}
    res = dict(rules="(fixed before any value was computed; the rules of fig6_county_shares.py, on the 15 national fits of the five crops and three ESMI time scales):\n tint a scatter of a to o is tinted where its linear national fit passes Benjamini-Hochberg at q 0.05 across\n the 15 fits of the plate (statsmodels fdr_bh), the false discovery control of the sibling plate.\n trend form sensitivity only: the national fit refitted with the yield detrended by a quadratic in year (per cent of\n that trend) and as first differences of log yield on first differences of the ESMI; Benjamini-Hochberg\n across the 15 under each form.\n ONI class each crop-year's national 3-month ONI (fig8_national_series.csv) is warm at 0.5 or above, cool at -0.5\n or below and neutral between: the ONI threshold of the NOAA Climate Prediction Center, applied to the\n 3-month mean (no persistence rule). It is the second variable drawn on the points.", gates=gates, national=nat, oni_class=oni,
               oni_counts=counts, thresholds=dict(warm=ONI_WARM, cool=ONI_COOL, q=Q), inputs=SHA)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT)
    for k in keys:
        v = nat[k]
        print(k, " ".join(f"{f}:p={v[f]['p']:.4g},bh={int(v[f]['bh15'])}" for f in FORMS))
    print("ONI classes", counts)
    if "--keys" in sys.argv:
        add_keys(res)

def add_keys(res):
    import values_ledger as NL
    src, line = "results/figure_values/fig7_r3.json", "figS3_tint.py:main"
    out = {}
    for k, v in res["national"].items():
        c, m = k.split(".")
        base = f"fig7.national.{c}.l0_7.{m}.eval"
        nat = f"national crop-area-weighted yield against the crop-area-weighted ESMI 0-7 cm, {int(m[1:])}-month window, at the crop month, 1950-2021"
        out[f"{base}.bh15"] = dict(value=v["linear"]["bh15"], n=15, source=src, line=line, unit="pass",
                                   definition="the linear national fit passes Benjamini-Hochberg at q 0.05 across the 15 national fits of the five crops and three ESMI time scales (the tint rule): " + nat)
        out[f"{base}.p_quadratic"] = dict(value=v["quadratic"]["p"], n=72, source=src, line=line, unit="p",
                                          definition="two-sided p of the OLS slope, yield detrended by a quadratic in year, per cent of trend (sensitivity): " + nat)
        out[f"{base}.p_first_difference"] = dict(value=v["first_difference"]["p"], n=v["first_difference"]["n_years"], source=src,
                                                 line=line, unit="p",
                                                 definition="two-sided p of the OLS slope of first differences of log yield on first differences of the ESMI (sensitivity): " + nat)
    for t, val in (("warm", ONI_WARM), ("cool", ONI_COOL)):
        out[f"fig7.oni_class.{t}_threshold"] = dict(
            value=val, n=None, source=src, line=line, unit="ONI",
            definition=f"point shape: a crop-year's national 3-month ONI is {t} at {'or above' if t == 'warm' else 'or below'} this value (NOAA Climate Prediction Center ONI threshold, on the 3-month mean)")
    before = set(NL.load())
    clash = sorted(set(out) & before)
    assert not clash, clash
    led = NL.add(out)
    assert set(out) <= set(led)
    print(len(out), "keys added; ledger now", len(led))

if __name__ == "__main__":
    pl = sys.argv[sys.argv.index("--plant") + 1] if "--plant" in sys.argv else None
    main(pl)
