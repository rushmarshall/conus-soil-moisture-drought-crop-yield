"""Serial correlation in the national fits of Figure 6 (climate modes) and Figure S3 (ESMI), under three trend forms.
Rules (fixed before any value below was computed):
 families  six families of 15 national fits each: the five crops against the crop-area-weighted 3-month ONI, PDO and AMO
           (data/results/national_yield_climate_index_series.csv, the series of Figure 6 a to o) and against the
           crop-area-weighted ESMI 0-7 cm at 1, 3 and 6 months (results/figure_values/fig7_national_series.csv, the series
           of Figure S3), each under three trend forms, as figS3_tint.py and fig6_county_shares.py build them:
             linear            yield_anomaly_pct (per cent of the linear 1950-2021 trend) on the index, n 72;
             quadratic         100 (yield / quadratic-in-year trend - 1) on the index, n 72;
             first_difference  first differences of log yield on first differences of the index, n 71.
 r1        lag-1 sample autocorrelation of each series of the fit (the yield series as fitted, and the index series):
           r1 = sum((x_t - m)(x_t+1 - m)) / sum((x_t - m)^2).
 n_eff     n (1 - r1_y r1_x) / (1 + r1_y r1_x) (Bretherton et al. 1999, the form of their eq. 31), capped at n. For first
           differences the AR(1) form is an approximation, because a differenced series is not AR(1).
 p_neff    two-sided p of the Pearson r with t = r sqrt((n_eff - 2) / (1 - r^2)) on n_eff - 2 degrees of freedom.
 BH        Benjamini-Hochberg at q 0.05 within each family of 15 (statsmodels fdr_bh), on the OLS p and on p_neff;
           q15 and q15_neff are the BH-adjusted p-values (a fit passes where its adjusted value is at most 0.05).
Gates (any failure exits 1 and writes nothing):
 G1  every linear, quadratic and first-difference r and p of the 30 national fits reproduces the published value in
     data/printed_values.csv (telecon.<crop>.<mode>.national_{r,p,p_quadratic,p_first_difference};
     fig7.national.<crop>.l0_7.m0W.eval.{r,p,p_quadratic,p_first_difference}), and the linear BH pass reproduces
     national_bh15 and fig7...bh15: |d| <= 1e-9 for the mode series (as first run, against fig8_telecon.json); for the
     ESMI series the relative 1e-6 that figS3_tint.py documents, the series CSV holding 10 significant digits.
 G2  where results/figure_values holds fig8_r3.json and fig7_r3.json, the BH pass of every fit under every form equals theirs.
 G3  synthetic: white noise (n 4,000) gives n_eff within 3% of n; two AR(1) series (phi 0.6) give n_eff within 15% of
     n 0.64 / 1.36; the BH step-up passes [0.001] of [0.001, 0.2, 0.9] and none of [0.06, 0.5, 0.9].
 G4  the 76 published keys of the linear mode family (data/printed_values.csv) equal their recomputed values
     (|d| <= 1e-12).
 Plant: --plant series moves one crop's yield series by one year; G1 must refuse it.
Output: results/statistics/telecon_neff.json and telecon_neff.log.
Usage: telecon_neff.py run [--plant series] | selftest | numbers [--dry] [--publish]
  numbers --publish  appends the keys to data/printed_values.csv (publish_values.append), which refuses a key it holds.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, RESULTS, PIN, published_values
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys, json, hashlib
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))
FV = os.environ.get("CH1_FIGURE_VALUES", os.path.join(RESULTS, "figure_values"))
MODE_CSV = os.path.join(ROOT, "data", "results", "national_yield_climate_index_series.csv")
ESMI_CSV = os.path.join(FV, "fig7_national_series.csv")
OUT = os.path.join(RESULTS, "statistics", "telecon_neff.json")
LOG = os.path.join(RESULTS, "statistics", "telecon_neff.log")
SHA = {MODE_CSV: PIN("bf418154d3c643d8f3e2c8af89c3b7a94a7de876eb62c7503c9338ad2ecf6b62"),
       ESMI_CSV: PIN("18a40fcc7217ecee25bef3e2b91554bbbfa1ae3ad78343f161978b99871fccbd")}
CROPS = ["corn", "soybean", "winter_wheat", "cotton", "sorghum"]
MODES = ["ONI", "PDO", "AMO"]
WINDOWS = (1, 3, 6)
FORMS = ("linear", "quadratic", "first_difference")
Q = 0.05
TOL_MODE, RTOL_ESMI = 1e-9, 1e-6

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def r1(x):
    x = np.asarray(x, float); d = x - x.mean()
    return float((d[:-1] * d[1:]).sum() / (d * d).sum())

def neff(n, a, b):
    return float(min(n, n * (1 - a * b) / (1 + a * b)))

def p_t(r, n_eff):
    t = r * np.sqrt((n_eff - 2) / (1 - r * r))
    return float(2 * stats.t.sf(abs(t), n_eff - 2))

def bh(p, q=Q):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, m + 1) / m
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    out = np.zeros(m, bool); out[o[:k]] = True
    return out

def one(x, yl, yanom, yr):
    yq = 100 * (yl / np.polyval(np.polyfit(yr, yl, 2), yr) - 1)
    pairs = dict(linear=(x, yanom), quadratic=(x, yq), first_difference=(np.diff(x), np.diff(np.log(yl))))
    out = {}
    for f, (a, b) in pairs.items():
        lr = stats.linregress(a, b); n = len(b)
        ry, rx = r1(b), r1(a); ne = neff(n, ry, rx)
        out[f] = dict(n=n, r=float(lr.rvalue), p=float(lr.pvalue), r1_yield=ry, r1_index=rx, n_eff=ne,
                      p_neff=p_t(lr.rvalue, ne))
    return out

def fits(plant=None):
    m = pd.read_csv(MODE_CSV); e = pd.read_csv(ESMI_CSV)
    fam = {"mode": {}, "esmi": {}}
    for c in CROPS:
        for src, name in ((m, "mode"), (e, "esmi")):
            s = src[src.crop == c].sort_values("year")
            assert len(s) == 72 and (np.diff(s.year.values) == 1).all(), f"{c}: years not consecutive"
            yl, ya, yr = s.yield_level.values, s.yield_anomaly_pct.values, s.year.values.astype(float)
            if plant == "series" and c == "sorghum":
                yl, ya = np.roll(yl, 1), np.roll(ya, 1)
            cols = [(k.lower(), k) for k in MODES] if name == "mode" else [(f"m{w:02d}", f"esmi_m{w:02d}") for w in WINDOWS]
            for key, col in cols:
                x = s[col].values
                assert np.isfinite(x).all() and np.isfinite(ya).all(), f"{c}.{key}: a year without both values"
                fam[name][f"{c}.{key}"] = one(x, yl, ya, yr)
    for name, d in fam.items():
        keys = list(d)
        for f in FORMS:
            for tag, col in (("", "p"), ("_neff", "p_neff")):
                p = np.array([d[k][f][col] for k in keys])
                rej, qv = multipletests(p, alpha=Q, method="fdr_bh")[:2]
                assert (rej == bh(p)).all(), "statsmodels and the step-up disagree"
                for k, a, b in zip(keys, rej, qv):
                    d[k][f]["bh15" + tag] = bool(a); d[k][f]["q15" + tag] = float(b)
    return fam

def pub_name(fam, k, form, stat):
    c, m = k.split(".")
    if fam == "mode":
        base = f"telecon.{c}.{m}.national_"
        return base + {("linear", "r"): "r", ("linear", "p"): "p", ("quadratic", "p"): "p_quadratic",
                       ("first_difference", "p"): "p_first_difference", ("linear", "bh15"): "bh15"}[(form, stat)]
    base = f"fig7.national.{c}.l0_7.{m}.eval."
    return base + {("linear", "r"): "r", ("linear", "p"): "p", ("quadratic", "p"): "p_quadratic",
                   ("first_difference", "p"): "p_first_difference", ("linear", "bh15"): "bh15"}[(form, stat)]

def gates(fam):
    pub = published_values(); g = {}
    for name, d in fam.items():
        for k, v in d.items():
            for form, stat in (("linear", "r"), ("linear", "p"), ("quadratic", "p"), ("first_difference", "p"), ("linear", "bh15")):
                pk = pub_name(name, k, form, stat); want = pub[pk]["value"]; got = v[form][stat]
                if stat == "bh15":
                    d1, ok = float(got != want), got == want
                elif name == "mode":
                    d1 = abs(got - want); ok = d1 <= TOL_MODE
                else:
                    d1 = abs(got - want) / abs(want); ok = d1 <= RTOL_ESMI
                g[f"G1.{name}.{k}.{form}.{stat}"] = dict(published_key=pk, d=float(d1), pass_=bool(ok))
    for name, fn in (("mode", "fig8_r3.json"), ("esmi", "fig7_r3.json")):
        p = os.path.join(FV, fn)
        if not os.path.exists(p):
            g[f"G2.{name}"] = dict(skipped=f"{fn} not in {FV}", pass_=True); continue
        nat = json.load(open(p))["national"]
        bad = [f"{k}.{f}" for k in fam[name] for f in FORMS if nat[k][f]["bh15"] != fam[name][k][f]["bh15"]]
        g[f"G2.{name}"] = dict(source=fn, compared=len(fam[name]) * len(FORMS), differing=bad, pass_=not bad)
    return g

def synthetic():
    g = np.random.default_rng(20261204); n = 4000
    c = abs(neff(n, r1(g.standard_normal(n)), r1(g.standard_normal(n))) / n - 1) < 0.03
    def ar(phi):
        e = g.standard_normal(n); x = np.empty(n); x[0] = e[0]
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        return x
    ne = neff(n, r1(ar(0.6)), r1(ar(0.6)))
    d = abs(ne / (n * 0.64 / 1.36) - 1) < 0.15
    e = list(bh([0.001, 0.2, 0.9])) == [True, False, False] and not bh([0.06, 0.5, 0.9]).any()
    return dict(white_noise_neff_near_n=c, ar1_neff=round(ne, 1), ar1_neff_reduced=d, bh_plant=e, pass_=bool(c and d and e))

FIRST_RUN = ("r1_yield", "r1_index", "n_eff", "p_neff", "bh15_neff")

def first_run_check(fam):
    N = published_values(); dev = []
    for k, v in fam["mode"].items():
        for s in FIRST_RUN:
            a, b = v["linear"][s], N[f"telecon.{k}.national_{s}"]["value"]
            dev.append(float(a != b) if isinstance(a, bool) else abs(a - b))
    nb = sum(v["linear"]["bh15_neff"] for v in fam["mode"].values())
    dev.append(abs(nb - N["telecon.national_bh15_neff_n"]["value"]))
    return dict(n_keys=len(dev), max_abs_dev=float(max(dev)), pass_=bool(max(dev) <= 1e-12))

def selftest():
    for p, h in SHA.items():
        got = sha(p)
        if got != h:
            sys.exit(f"REFUSED: {os.path.basename(p)} sha256 {got[:16]} != {h[:16]}")
    fam = fits(); G = gates(fam)
    G["G3"] = synthetic(); G["G4"] = first_run_check(fam)
    gp = gates(fits("series"))
    plant_refused = not all(v["pass_"] for v in gp.values())
    n1 = sum(1 for k in G if k.startswith("G1."))
    worst_mode = max(v["d"] for k, v in G.items() if k.startswith("G1.mode") and not k.endswith("bh15"))
    worst_esmi = max(v["d"] for k, v in G.items() if k.startswith("G1.esmi") and not k.endswith("bh15"))
    ok = all(v["pass_"] for v in G.values()) and plant_refused
    summ = dict(G1_checks=n1, G1_pass=all(v["pass_"] for k, v in G.items() if k.startswith("G1.")), G1_worst_abs_mode=worst_mode,
                G1_worst_rel_esmi=worst_esmi, G2={k: G[k] for k in G if k.startswith("G2")}, G3=G["G3"], G4=G["G4"],
                plant_series_refused=plant_refused,
                plant_failed_checks=sum(1 for v in gp.values() if not v["pass_"]), pass_=ok)
    print(json.dumps(summ, indent=1))
    return ok, G, summ

def run():
    ok, G, summ = selftest()
    if not ok:
        sys.exit(1)
    fam = fits()
    res = dict(rules=__doc__.split("Rules (fixed before any value below was computed):")[1].split("Output:")[0].strip(),
               q=Q, inputs={os.path.relpath(p, ROOT): sha(p) for p in SHA}, selftest=summ,
               families={n: {k: v for k, v in d.items()} for n, d in fam.items()},
               bh15_pass={f"{n}.{f}.{t}": [k for k, v in d.items() if v[f]["bh15" + t]] for n, d in fam.items() for f in FORMS
                          for t in ("", "_neff")})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, OUT)
    lines = []
    for n, d in fam.items():
        for f in FORMS:
            for k, v in d.items():
                w = v[f]
                lines.append(f"{n:4s} {f:16s} {k:20s} n {w['n']} r {w['r']:+.3f} p {w['p']:.3g} q15 {w['q15']:.3g} "
                             f"r1y {w['r1_yield']:+.2f} r1x {w['r1_index']:+.2f} n_eff {w['n_eff']:5.1f} p_neff {w['p_neff']:.3g} "
                             f"q15_neff {w['q15_neff']:.3g}")
    lines += [f"{k}: {v}" for k, v in res["bh15_pass"].items()]
    open(LOG, "w").write("\n".join(lines) + "\n"); print("\n".join(lines)); print("wrote", OUT)

SRC = "results/statistics/telecon_neff.json"
NAT_MODE = "national crop-area-weighted yield against the crop-area-weighted 3-month {m}, 1950-2021"
NAT_ESMI = "national crop-area-weighted yield against the crop-area-weighted ESMI 0-7 cm, {w}-month window, at the crop month, 1950-2021"
FORM_TXT = dict(linear="yield linearly detrended, per cent of trend (n 72)",
                quadratic="yield detrended by a quadratic in year, per cent of that trend (n 72)",
                first_difference="first differences of log yield on first differences of the index (n 71; the AR(1) "
                                 "form of n_eff is an approximation for differenced series)")
FAM_TXT = dict(mode="the 15 national fits of the five crops and the ONI, PDO and AMO", esmi="the 15 national fits of the "
               "five crops and the 1-, 3- and 6-month ESMI 0-7 cm")

def entries():
    from values_ledger import line
    d = json.load(open(OUT)); assert d["selftest"]["pass_"]
    L = line("telecon_neff.py", r"out\[f\] = dict\(n=n, r=float")
    Lb = line("telecon_neff.py", r'd\[k\]\[f\]\["bh15" \+ tag\]')
    first, new = {}, {}
    for name, fam in d["families"].items():
        for k, v in fam.items():
            c, m = k.split(".")
            what = NAT_MODE.format(m=m.upper()) if name == "mode" else NAT_ESMI.format(w=int(m[1:]))
            for form in FORMS:
                w = v[form]
                if name == "mode":
                    base = f"telecon.{c}.{m}.national_" if form == "linear" else f"telecon.{c}.{m}.national_{form}."
                else:
                    base = f"natesmi.{c}.{m}.national_" if form == "linear" else f"natesmi.{c}.{m}.national_{form}."
                ctx = f"{FORM_TXT[form]}: {what}"
                fam_ctx = f"within the family of {FAM_TXT[name]} under this trend form"
                defs = dict(
                    r=("r", "Pearson r of the national fit, " + ctx, L),
                    r1_yield=("r", "lag-1 autocorrelation of the fitted yield series, " + ctx, L),
                    r1_index=("r", "lag-1 autocorrelation of the fitted index series, " + ctx, L),
                    n_eff=("years", "AR(1) effective sample size n(1 - r1y r1x)/(1 + r1y r1x), capped at n, " + ctx, L),
                    p_neff=("p", "two-sided p of r on n_eff - 2 degrees of freedom, " + ctx, L),
                    bh15=("pass", f"passes Benjamini-Hochberg at q 0.05 on the OLS p {fam_ctx}, " + ctx, Lb),
                    q15=("q", f"Benjamini-Hochberg adjusted p of the OLS p {fam_ctx}, " + ctx, Lb),
                    bh15_neff=("pass", f"passes Benjamini-Hochberg at q 0.05 on the effective-n p {fam_ctx}, " + ctx, Lb),
                    q15_neff=("q", f"Benjamini-Hochberg adjusted p of the effective-n p {fam_ctx}, " + ctx, Lb))
                for s, (unit, df, ln) in defs.items():
                    key = base + s
                    if form == "linear" and s in ("r", "bh15"):
                        continue
                    e = dict(value=w[s], n=15 if s.startswith(("bh15", "q15")) else w["n"], source=SRC, line=ln, unit=unit,
                             definition=df)
                    (first if name == "mode" and form == "linear" and s in FIRST_RUN else new)[key] = e
        for form in FORMS:
            for tag, txt in (("", "OLS p"), ("_neff", "effective-n p")):
                pre = "telecon" if name == "mode" else "natesmi"
                key = f"{pre}.national_bh15_neff_n" if (name == "mode" and form == "linear" and tag == "_neff") else \
                      f"{pre}.national{'' if form == 'linear' else '_' + form}.bh15{tag}_n"
                e = dict(value=len(d["bh15_pass"][f"{name}.{form}.{tag}"]), n=15, source=SRC, line=Lb, unit="fits",
                         definition=f"number of {FAM_TXT[name]} passing Benjamini-Hochberg at q 0.05 on the {txt}, "
                                    f"{FORM_TXT[form]}")
                (first if key == "telecon.national_bh15_neff_n" else new)[key] = e
    return first, new

def numbers(dry, publish):
    first, new = entries()
    assert len(first) == 76, len(first)
    print(len(first), "first-run keys,", len(new), "new keys")
    if dry:
        return
    if publish:
        import publish_values
        publish_values.append({**first, **new}); print("appended", len(first) + len(new), "rows to", publish_values.PUBLISHED)
        back = published_values()
        assert all(back[k]["value"] == json.loads(json.dumps(v["value"])) for k, v in {**first, **new}.items()), "read-back differs"

if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "run"
    if st == "selftest":
        sys.exit(0 if selftest()[0] else 1)
    elif st == "run":
        if "--plant" in sys.argv:
            g = gates(fits(sys.argv[sys.argv.index("--plant") + 1]))
            bad = sum(1 for v in g.values() if not v["pass_"])
            sys.exit(f"PLANT refused by {bad} checks" if bad else "PLANT passed every gate: the plant did not fire")
        run()
    elif st == "numbers":
        numbers("--dry" in sys.argv, "--publish" in sys.argv)
    else:
        sys.exit("unknown stage; usage: telecon_neff.py run [--plant series] | selftest | numbers [--dry] [--publish]")
