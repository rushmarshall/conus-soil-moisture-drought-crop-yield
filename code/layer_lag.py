
"""Distributed-lag regression and single-month benchmark on one soil layer (0-7, 28-100 or 0-28 cm).
Usage: layer_lag.py run swvl1|swvl3|l0028 [aug], then layer_lag.py control, then layer_lag.py numbers [LAYER] [--dry].
reproduce compares the swvl1 and swvl3 runs with the published values (data/printed_values.csv), with a planted change that
must fail; numbers LAYER --publish appends the keys of LAYER that the published table lacks to data/printed_values.csv.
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
LAYERS = ("swvl1", "swvl3", "l0028")

KEYS = {"swvl3": ("deep28_100", "28-100 cm"), "l0028": ("l0_28", "0-28 cm"), "swvl1": ("l0_7", "0-7 cm")}
AUG = 8
TOL = 1e-12

def fname(layer, month="eval"):
    return f"layer_lag_{layer}{'' if month == 'eval' else '_' + month}.json"

def run(layer, month="eval"):
    assert layer in LAYERS and month in ("eval", "aug")
    panel = B.load_panel()
    elig, nst = B.eligible(panel)
    m1, m6 = f"{B.INDEX}_{layer}_m01", f"{B.INDEX}_{layer}_m06__{month}"
    arrays, statesets = {}, []
    for c in B.CROPS:
        fips, st, A = B.crop_arrays(panel, c, ["Yield", "yield_trend", m6])
        arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = B.state_draws(statesets)
    seeds = dict(zip(B.CROPS, np.random.SeedSequence(R.BENCH_SEED + 1000).spawn(len(B.CROPS))))
    out = dict(layer=layer, month=month, series_1m=m1, series_6m=m6, eligible=elig, lag={}, benchmark={}, x6_check={})
    lagres = {}
    for c in B.CROPS:
        fips, st, A = arrays[c]
        M = B.mult(U, cnt, st)
        evm = B.panel_eval(panel, c, fips) if month == "eval" else np.full(len(fips), float(AUG))
        mon = B.monthly_arrays(c, fips, [m1, m1[:-2] + "06"])
        L = B.lag_stack(mon[m1], evm)
        x6, ok = B.at_lag(mon[m1[:-2] + "06"], evm, 0), np.isfinite(A["Yield"])
        dx = np.abs(x6[ok] - A[m6][ok])
        out["x6_check"][c] = dict(same_finite=bool(np.array_equal(np.isfinite(x6[ok]), np.isfinite(A[m6][ok]))), max_abs_diff=float(np.nanmax(dx)))
        assert out["x6_check"][c]["same_finite"] and out["x6_check"][c]["max_abs_diff"] <= TOL, (c, out["x6_check"][c])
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
    R.save(out, "statistics", fname(layer, month))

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

def entries(layer, month="eval"):
    from values_ledger import line, e
    d = json.load(open(os.path.join(OUT, fname(layer, month))))
    assert d["layer"] == layer and d.get("month", "eval") == month
    pre, depth = KEYS[layer]
    if month != "eval":
        pre, depth = f"{pre}.{month}", f"{depth}, read in August with the lags anchored at August"
    src = "statistics/" + fname(layer, month)
    L_r = line("layer_lag.py", r"coef, wts, ml, lam = B.ridge_run\(")
    L_b = line("layer_lag.py", r"d, g, G = R.repair_permutation\(")
    L_p = line("layer_lag.py", r'pairs\[f"\{a\}_vs_\{b\}"\] = dict\(')
    out = {}
    for c, v in d["lag"].items():
        n = v["n_counties"]; P = f"lag.{pre}.{c}"
        out[f"{P}.loadings"] = e(v["loadings"], f"the six standardized loadings of the pooled ridge distributed-lag regression, lag 0 (crop month) to 5, 1-month ESMI {depth} (sensitivity; same procedure as lag.*.l0_7)", n, src, L_r, "standardized coefficient")
        out[f"{P}.loading_signs"] = e(v["loading_signs"], f"signs of the six standardized loadings, lag 0 (crop month) to 5, 1-month ESMI {depth}", n, src, L_r, "list")
        out[f"{P}.weighted_mean_lag"] = e(v["weighted_mean_lag"], f"weighted mean lag (months before the crop month) of the pooled ridge loadings of the six 1-month ESMI {depth} values", n, src, L_r, "months")
        out[f"{P}.weighted_mean_lag.ci"] = e(v["ci"], "95% joint state-bootstrap interval, every replicate refitted with its own penalty", n, src, L_r, "months")
        b = d["benchmark"][c]
        out[f"{P}.gain_m6_vs_benchmark.mean"] = e(b["mean"], f"cross-county mean of the per-county difference in blocked cross-validated R2 between 6-month ESMI {depth} and the best single 1-month {depth} value of the same six months chosen inside each training fold, each county's gain minus its mean gain over 200 within-county permutations of the yield anomaly years (on the {depth} layer)", b["n"], src, L_b, "R2")
        out[f"{P}.gain_m6_vs_benchmark.ci"] = e(b["ci"], "95% joint state-bootstrap interval of that mean (2,000 draws)", b["n"], src, L_b, "R2")
    for k, v in d["lag_pairs"]["pairs"].items():
        out[f"lag.{pre}.{k}.diff"] = e(dict(diff=v["diff"], ci=v["ci_bonferroni"]), f"difference of weighted mean lag, 1-month ESMI {depth}, with its Bonferroni-adjusted interval (K = {d['lag_pairs']['K']}; )", None, src, L_p, "months")
    return out

def _dev(a, b):
    if isinstance(a, dict):
        return max(_dev(a[k], b[k]) for k in a) if set(a) == set(b) else float("inf")
    if isinstance(a, list):
        return max(_dev(x, y) for x, y in zip(a, b)) if len(a) == len(b) else float("inf")
    if isinstance(a, str) or isinstance(b, str):
        return 0.0 if a == b else float("inf")
    return abs(a - b)

def reproduce(plant=0.0):
    from paths import published_values
    pub = published_values()
    J = lambda f: json.load(open(os.path.join(OUT, f)))
    s1 = J(fname("swvl1"))
    got = {}
    for c in B.CROPS:
        a, b = s1["lag"][c], s1["benchmark"][c]
        got[f"lag.{c}.l0_7.loadings"] = a["loadings"]; got[f"lag.{c}.l0_7.loading_signs"] = a["loading_signs"]
        got[f"lag.{c}.l0_7.weighted_mean_lag"] = a["weighted_mean_lag"]; got[f"lag.{c}.l0_7.weighted_mean_lag.ci"] = a["ci"]
        got[f"accum.{c}.l0_7.gain_m6_vs_benchmark.mean"] = b["mean"]; got[f"accum.{c}.l0_7.gain_m6_vs_benchmark.ci"] = b["ci"]
        got[f"fig5.accum.{c}.raw_gain_mean"] = b["raw_gain_mean"]; got[f"fig5.accum.{c}.perm_gain_mean"] = b["perm_gain_mean"]
    for k, v in s1["lag_pairs"]["pairs"].items():
        got[f"lag.{k}.l0_7.diff"] = dict(diff=v["diff"], ci=v["ci_bonferroni"])
    got.update({k: v["value"] for k, v in entries("swvl3").items()})
    first = sorted(got)[0]
    if plant and isinstance(got[first], list):
        got[first] = [got[first][0] + plant] + got[first][1:]
    missing = sorted(k for k in got if k not in pub)
    dev = {k: _dev(got[k], pub[k]["value"]) for k in got if k in pub}
    worst = max(dev, key=dev.get)
    res = dict(n_keys=len(dev), n_swvl1=sum(1 for k in dev if "deep28_100" not in k), n_swvl3=sum(1 for k in dev if "deep28_100" in k),
               missing=missing, max_abs_dev=dev[worst], worst_key=worst, tol=TOL, compared_with="data/printed_values.csv",
               pass_=bool(not missing and dev[worst] <= TOL))
    return res

def stage_reproduce():
    res = reproduce()
    res["plant_fires"] = not reproduce(plant=1e-9)["pass_"]
    R.save(res, "statistics", "layer_lag_reproduce.json"); R.log(json.dumps(res))
    assert res["pass_"] and res["plant_fires"]

def numbers(layer, dry, publish=False, month="eval"):
    J = lambda f: json.load(open(os.path.join(OUT, f)))
    rep = J("layer_lag_reproduce.json") if os.path.exists(os.path.join(OUT, "layer_lag_reproduce.json")) else {}
    ctl = J("layer_lag_control.json") if os.path.exists(os.path.join(OUT, "layer_lag_control.json")) else {}
    assert (ctl.get("pass_") and ctl.get("plant_fires")) or (rep.get("pass_") and rep.get("plant_fires")), "no passing control"
    out = entries(layer, month)
    print(f"{len(out)} keys")
    if dry:
        return
    if publish:
        import publish_values
        publish_values.append(out); print("appended", publish_values.PUBLISHED)
    else:
        import values_ledger as NL
        NL.add(out); print("written", NL.LEDGER)

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "run":
        run(sys.argv[2], *sys.argv[3:4])
    elif st == "control":
        control()
    elif st == "reproduce":
        stage_reproduce()
    elif st == "numbers":
        pos = [a for a in sys.argv[2:] if not a.startswith("--")]
        numbers(pos[0] if pos else "swvl3", "--dry" in sys.argv, "--publish" in sys.argv, pos[1] if len(pos) > 1 else "eval")
