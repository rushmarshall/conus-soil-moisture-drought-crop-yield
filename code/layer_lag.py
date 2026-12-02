
"""Distributed-lag regression and single-month benchmark on one soil layer (0-7 or 28-100 cm).
Usage: layer_lag.py run swvl1|swvl3, then layer_lag.py control, then layer_lag.py numbers.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import county_statistics as B
import skill_benchmark as R

OUT = os.path.join(B.RES, "statistics")
LAYERS = ("swvl1", "swvl3")
TOL = 1e-12

def run(layer):
    assert layer in LAYERS
    panel = B.load_panel()
    elig, nst = B.eligible(panel)
    m1, m6 = f"{B.INDEX}_{layer}_m01", f"{B.INDEX}_{layer}_m06__eval"
    arrays, statesets = {}, []
    for c in B.CROPS:
        fips, st, A = B.crop_arrays(panel, c, ["Yield", "yield_trend", m6])
        arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = B.state_draws(statesets)
    seeds = dict(zip(B.CROPS, np.random.SeedSequence(R.BENCH_SEED + 1000).spawn(len(B.CROPS))))
    out = dict(layer=layer, series_1m=m1, series_6m=m6, eligible=elig, lag={}, benchmark={})
    lagres = {}
    for c in B.CROPS:
        fips, st, A = arrays[c]
        M = B.mult(U, cnt, st)
        evm = B.panel_eval(panel, c, fips)
        L = B.lag_stack(B.monthly_arrays(c, fips, [m1])[m1], evm)
        coef, wts, ml, lam = B.ridge_run(A["Yield"], L, M)
        lagres[c] = ml
        out["lag"][c] = dict(loadings=coef[0].tolist(), weights=wts[0].tolist(), weighted_mean_lag=float(ml[0]), ci=B.ci(ml[1:]),
                             loading_signs=["+" if b > 0 else "-" for b in coef[0]], n_counties=len(fips))
        d, g, G = R.repair_permutation(A["Yield"], A["yield_trend"], A[m6], L, seeds[c])
        s = R.summ(d, M); s["excess"] = R.bench_excess(s["ci"])
        out["benchmark"][c] = dict(s, raw_gain_mean=float(np.nanmean(g)), perm_gain_mean=float(np.nanmean(G)))
        R.log(f"{layer} {c}: lag {ml[0]:.4f} {out['lag'][c]['ci']} gain {s['mean']:.4f} {s['ci']}")
    K = len(elig) * (len(elig) - 1) // 2
    lo, hi = 100 * 0.05 / K / 2, 100 * (1 - 0.05 / K / 2)
    pairs = {}
    for i, a in enumerate(elig):
        for b in elig[i + 1:]:
            d = lagres[a] - lagres[b]
            db = d[1:][np.isfinite(d[1:])]
            iv = [float(np.percentile(db, lo)), float(np.percentile(db, hi))]
            pairs[f"{a}_vs_{b}"] = dict(diff=float(d[0]), ci_bonferroni=iv, excludes_zero=bool(iv[0] > 0 or iv[1] < 0))
    out["lag_pairs"] = dict(K=K, percentiles=[lo, hi], pairs=pairs)
    R.save(out, "statistics", f"layer_lag_{layer}.json")

def control():
    J = lambda f: json.load(open(os.path.join(OUT, f)))
    mine, cv, bench = J("layer_lag_swvl1.json"), J("cv.json"), J("bench_real.json")
    dev = []
    for c in B.CROPS:
        a, b = mine["lag"][c], cv["lag"][c]
        dev += [abs(a["weighted_mean_lag"] - b["weighted_mean_lag"])] + list(np.abs(np.subtract(a["ci"], b["ci"])))
        dev += list(np.abs(np.subtract(a["loadings"], b["loadings"])))
        p, q = mine["benchmark"][c], bench["crops"][c]["permutation"]
        dev += [abs(p["mean"] - q["mean"])] + list(np.abs(np.subtract(p["ci"], q["ci"])))
    for k, v in cv["lag_pairs"]["pairs"].items():
        w = mine["lag_pairs"]["pairs"][k]
        dev += [abs(w["diff"] - v["diff"])] + list(np.abs(np.subtract(w["ci_bonferroni"], v["ci_bonferroni"])))
    res = dict(n_values=len(dev), max_abs_dev=float(max(dev)), tol=TOL, pass_=bool(max(dev) <= TOL))

    planted = abs((mine["lag"]["corn"]["loadings"][0] + 1e-9) - cv["lag"]["corn"]["loadings"][0]) > TOL
    res["plant_fires"] = bool(planted)
    R.save(res, "statistics", "layer_lag_control.json"); R.log(json.dumps(res))
    assert res["pass_"] and res["plant_fires"]

def numbers(dry):
    import values_ledger as NL
    from values_ledger import line, e
    J = lambda f: json.load(open(os.path.join(OUT, f)))
    ctl, d = J("layer_lag_control.json"), J("layer_lag_swvl3.json")
    assert ctl["pass_"] and ctl["plant_fires"] and d["layer"] == "swvl3"
    src = "statistics/layer_lag_swvl3.json"
    L_r = line("layer_lag.py", r"coef, wts, ml, lam = B.ridge_run\(")
    L_b = line("layer_lag.py", r"d, g, G = R.repair_permutation\(")
    L_p = line("layer_lag.py", r'pairs\[f"\{a\}_vs_\{b\}"\] = dict\(')
    out = {}
    for c, v in d["lag"].items():
        n = v["n_counties"]; P = f"lag.deep28_100.{c}"
        out[f"{P}.loadings"] = e(v["loadings"], "the six standardized loadings of the pooled ridge distributed-lag regression, lag 0 (crop month) to 5, 1-month ESMI 28-100 cm (sensitivity; same procedure as lag.*.l0_7)", n, src, L_r, "standardized coefficient")
        out[f"{P}.loading_signs"] = e(v["loading_signs"], "signs of the six standardized loadings, lag 0 (crop month) to 5, 1-month ESMI 28-100 cm", n, src, L_r, "list")
        out[f"{P}.weighted_mean_lag"] = e(v["weighted_mean_lag"], "weighted mean lag (months before the crop month) of the pooled ridge loadings of the six 1-month ESMI 28-100 cm values", n, src, L_r, "months")
        out[f"{P}.weighted_mean_lag.ci"] = e(v["ci"], "95% joint state-bootstrap interval, every replicate refitted with its own penalty", n, src, L_r, "months")
        b = d["benchmark"][c]
        out[f"{P}.gain_m6_vs_benchmark.mean"] = e(b["mean"], "cross-county mean of the per-county difference in blocked cross-validated R2 between 6-month ESMI 28-100 cm and the best single 1-month 28-100 cm value of the same six months chosen inside each training fold, each county's gain minus its mean gain over 200 within-county permutations of the yield anomaly years (on the 28-100 cm layer)", b["n"], src, L_b, "R2")
        out[f"{P}.gain_m6_vs_benchmark.ci"] = e(b["ci"], "95% joint state-bootstrap interval of that mean (2,000 draws)", b["n"], src, L_b, "R2")
    for k, v in d["lag_pairs"]["pairs"].items():
        out[f"lag.deep28_100.{k}.diff"] = e(dict(diff=v["diff"], ci=v["ci_bonferroni"]), "difference of weighted mean lag, 1-month ESMI 28-100 cm, with its Bonferroni-adjusted interval (K = 10; )", None, src, L_p, "months")
    print(f"{len(out)} keys")
    if not dry:
        NL.add(out); print("written", NL.LEDGER)

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "run":
        run(sys.argv[2])
    elif st == "control":
        control()
    elif st == "numbers":
        numbers("--dry" in sys.argv)
