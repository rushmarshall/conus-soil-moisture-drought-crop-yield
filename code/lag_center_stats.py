"""The temporal centre of the distributed-lag regression: selected penalty, bootstrap bias, BCa intervals and a smooth
alternative statistic. Rules (fixed before any value below was computed):
 model     the pooled ridge distributed-lag regression of layer_lag.py run swvl1 (county_statistics.ridge_run on the county
           yields and the six 1-month ESMI 0-7 cm values at lags 0 (the crop month) to 5), its joint state draws (2,000,
           seed 20261116, over the union of the five crops' states) and its inner leave-one-block-out penalty selection.
 penalty   the RIDGE_GRID value (10^-3 to 10^3, 13 values) selected in each of the 15 outer folds of the full-sample fit
           (row 0 of ridge_run's lam); a crop is flagged when most of its 15 folds (8 or more) select the grid maximum 1000.
 centre    the weighted mean lag of record, sum_m m |b_m| / sum_m |b_m| (lag_summary).
 smooth    ONE alternative, the squared-loading centre c2 = sum_m m b_m^2 / sum_m b_m^2 over lags 0 to 5, from the same
           loadings of the same fits (differentiable in the loadings wherever they are not all zero).
 bias      mean over the finite bootstrap replicates minus the full-sample value; the number of finite replicates kept.
 BCa       95% bias-corrected and accelerated interval: z0 = Phi^-1(share of finite replicates below the full-sample value);
           acceleration a = sum d^3 / (6 (sum d^2)^1.5), d = mean(theta_(i)) - theta_(i), over the leave-one-state-out
           jackknife of the crop's own states (0/1 weight rows stacked under the 2,000 bootstrap rows in the same ridge_run
           call); interval = bootstrap percentiles at Phi(z0 + (z0 + z)/(1 - a (z0 + z))), z = Phi^-1(0.025), Phi^-1(0.975).
 contrast  corn minus soybean in c2 (and in the centre of record), within the same joint draws; its jackknife runs over the
           states of either crop (a state of only one crop moves only that crop's fit).
Gates (any failure exits 1 and writes nothing):
 G1  per crop, the full-sample loadings, the weighted mean lag and its percentile interval reproduce lag.<crop>.l0_7.loadings,
     .weighted_mean_lag and .weighted_mean_lag.ci of data/printed_values.csv, |d| <= 1e-12 (layer_lag.py's TOL).
 G2  synthetic: c2 of a single loading at lag 2 is 2; the BCa interval of the mean of 400 normal draws (2,000 resamples) lies
     within 0.02 SD of the percentile interval (z0 and a near zero).
 Plant: --plant loadings adds 1e-9 to the first corn loading before G1; G1 must refuse it.
Output: results/statistics/lag_center_stats.json and .log.
Usage: lag_center_stats.py run [CROP ...] [--plant loadings] | numbers [--dry] [--publish]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, RESULTS, published_values
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys, json, time
import numpy as np
from scipy.stats import norm
import county_statistics as B

NAME = "lag_center_stats"
OUT = os.path.join(RESULTS, "statistics", NAME + ".json")
LOG = os.path.join(RESULTS, "statistics", NAME + ".log")
TOL = 1e-12
GRID_MAX = int(len(B.RIDGE_GRID) - 1)

def log(m):
    s = time.strftime("%H:%M:%S") + " " + m
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")

def setup():
    panel = B.load_panel()
    arrays, statesets = {}, []
    for c in B.CROPS:
        fips, st, A = B.crop_arrays(panel, c, ["Yield"])
        arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = B.state_draws(statesets)
    return panel, arrays, U, cnt

def lag_inputs(panel, c, fips):
    m1 = f"{B.INDEX}_swvl1_m01"
    evm = B.panel_eval(panel, c, fips)
    return B.lag_stack(B.monthly_arrays(c, fips, [m1])[m1], evm), evm

def c2(coef):
    b2 = np.asarray(coef, float) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return (b2 * np.arange(B.LAGS)).sum(-1) / b2.sum(-1)

def fit(Yld, L, st, U, cnt, jack_states):
    M = B.mult(U, cnt, st)
    J = np.stack([(st != s).astype(float) for s in jack_states]) if len(jack_states) else np.zeros((0, len(st)))
    coef, wts, ml, lam = B.ridge_run(Yld, L, np.vstack([M, J]))
    nb = len(M) + 1
    return dict(coef=coef, ml=ml, c2=c2(coef), lam=lam, nb=nb)

def bca(theta, boot, jack):
    b = boot[np.isfinite(boot)]
    share = float((b < theta).mean())
    jk = np.asarray(jack, float)
    d = jk.mean() - jk
    den = 6 * (d ** 2).sum() ** 1.5
    a = float((d ** 3).sum() / den) if den > 0 else 0.0
    if not 0 < share < 1:
        return dict(ci=[None, None], z0=None, a=a, share_below=share)
    z0 = float(norm.ppf(share)); z = norm.ppf([0.025, 0.975])
    adj = norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    return dict(ci=[float(np.percentile(b, 100 * adj[0])), float(np.percentile(b, 100 * adj[1]))], z0=z0, a=a,
                share_below=share, levels=[float(adj[0]), float(adj[1])])

def summ(theta, boot, jack):
    b = boot[np.isfinite(boot)]
    return dict(est=float(theta), ci_percentile=B.ci(boot), bias=float(b.mean() - theta), n_finite=int(len(b)),
                boot_sd=float(b.std(ddof=1)), bca=bca(theta, boot, jack))

def synthetic():
    one = np.zeros(B.LAGS); one[2] = 0.3
    ok1 = abs(float(c2(one)) - 2.0) < 1e-15
    g = np.random.default_rng(20261204); x = g.standard_normal(400)
    idx = g.integers(0, 400, size=(2000, 400)); boot = x[idx].mean(1)
    jack = np.array([np.delete(x, i).mean() for i in range(400)])
    r = bca(x.mean(), boot, jack); p = B.ci(boot); sd = boot.std()
    ok2 = r["ci"][0] is not None and max(abs(r["ci"][0] - p[0]), abs(r["ci"][1] - p[1])) <= 0.02 * x.std()
    return dict(c2_single_lag2=ok1, bca_normal_mean_near_percentile=bool(ok2), bca=r["ci"], pct=p, boot_sd=float(sd),
                pass_=bool(ok1 and ok2))

def reproduce(crop, f, pub, plant=None):
    coef0 = f["coef"][0].copy()
    if plant == "loadings" and crop == "corn":
        coef0[0] += 1e-9
    ml = f["ml"][:f["nb"]]
    dev = dict(loadings=float(np.max(np.abs(coef0 - np.array(pub[f"lag.{crop}.l0_7.loadings"]["value"])))),
               weighted_mean_lag=abs(float(ml[0]) - pub[f"lag.{crop}.l0_7.weighted_mean_lag"]["value"]),
               ci=float(np.max(np.abs(np.array(B.ci(ml[1:])) - np.array(pub[f"lag.{crop}.l0_7.weighted_mean_lag.ci"]["value"])))))
    return dict(dev, pass_=bool(max(dev.values()) <= TOL))

def run(crops, plant=None):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(LOG, "a").write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} run {crops} plant={plant}\n")
    pub = published_values()
    panel, arrays, U, cnt = setup()
    gates, crop_out, fits = {"G2": synthetic()}, {}, {}
    pair = [c for c in ("corn", "soybean") if c in crops]
    pair_states = sorted(set().union(*(set(arrays[c][1]) for c in pair))) if len(pair) == 2 else []
    for c in crops:
        fips, st, A = arrays[c]
        t0 = time.time()
        L, evm = lag_inputs(panel, c, fips)
        own = sorted(set(st))
        js = pair_states if (c in pair and len(pair) == 2) else own
        f = fit(A["Yield"], L, st, U, cnt, js)
        gates[f"G1.{c}"] = reproduce(c, f, pub, plant)
        nb = f["nb"]; jidx = {s: nb + i for i, s in enumerate(js)}
        own_rows = [jidx[s] for s in own]
        lam0 = f["lam"][0].astype(int)
        boot_lam = f["lam"][1:nb].astype(int)
        crop_out[c] = dict(
            n_counties=int(len(fips)), n_states=len(own),
            penalty=dict(grid=B.RIDGE_GRID.tolist(), full_sample_index=lam0.tolist(),
                         full_sample_value=[float(B.RIDGE_GRID[i]) for i in lam0], n_folds=int(len(lam0)),
                         n_folds_at_grid_max=int((lam0 == GRID_MAX).sum()), median_value=float(np.median(B.RIDGE_GRID[lam0])),
                         flag_grid_max=bool((lam0 == GRID_MAX).sum() >= 8),
                         bootstrap_share_folds_at_grid_max=float((boot_lam == GRID_MAX).mean())),
            loadings=f["coef"][0].tolist(),
            centre=summ(f["ml"][0], f["ml"][1:nb], f["ml"][own_rows]),
            c2=summ(f["c2"][0], f["c2"][1:nb], f["c2"][own_rows]))
        fits[c] = f
        log(f"{c}: {time.time() - t0:.0f} s; G1 {gates[f'G1.{c}']}; penalty folds at max {crop_out[c]['penalty']['n_folds_at_grid_max']}; "
            f"centre {crop_out[c]['centre']['est']:.4f} bias {crop_out[c]['centre']['bias']:+.4f} BCa {crop_out[c]['centre']['bca']['ci']}; "
            f"c2 {crop_out[c]['c2']['est']:.4f} {crop_out[c]['c2']['ci_percentile']} BCa {crop_out[c]['c2']['bca']['ci']}")
    contrast = {}
    if len(pair) == 2:
        a, b = fits["corn"], fits["soybean"]; nb = a["nb"]
        for stat in ("c2", "ml"):
            boot = a[stat][1:nb] - b[stat][1:nb]
            jack = a[stat][nb:] - b[stat][nb:]
            s = summ(a[stat][0] - b[stat][0], boot, jack)
            s["n_jackknife_states"] = len(pair_states)
            contrast["corn_minus_soybean." + ("c2" if stat == "c2" else "centre")] = s
        log(f"corn - soybean: {json.dumps({k: [v['est'], v['ci_percentile'], v['bca']['ci']] for k, v in contrast.items()})}")
    ok = all(g["pass_"] for g in gates.values())
    log("gates " + ("pass" if ok else "FAIL " + json.dumps({k: v for k, v in gates.items() if not v["pass_"]})))
    if not ok:
        sys.exit(1)
    if plant:
        sys.exit(f"PLANT {plant} passed every gate: the plant did not fire")
    res = dict(rules=__doc__.split("Rules (fixed before any value below was computed):")[1].split("Output:")[0].strip(),
               gates=gates, crops=crop_out, contrasts=contrast, n_boot=int(B.N_BOOT), seed=int(B.SEED))
    if os.path.exists(OUT) and set(crops) != set(B.CROPS):
        sys.exit("a partial run does not overwrite the full results file")
    with open(OUT + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(OUT + ".tmp", OUT)
    log("wrote " + OUT)

SRC = "results/statistics/lag_center_stats.json"

def entries():
    from values_ledger import line
    d = json.load(open(OUT)); assert all(g["pass_"] for g in d["gates"].values()) and set(d["crops"]) == set(B.CROPS)
    L = line("lag_center_stats.py", r"f = fit\(A\[\"Yield\"\]")
    Lc = line("lag_center_stats.py", r"for stat in \(\"c2\", \"ml\"\)")
    out = {}
    D = "1-month ESMI 0-7 cm, pooled ridge distributed-lag regression of record (layer_lag.py run swvl1)"
    BOOT = "2,000 joint state draws, seed 20261116, each replicate refitted with its own penalty"
    for c, v in d["crops"].items():
        n, P = v["n_counties"], f"lag.{c}.l0_7"
        p = v["penalty"]
        out[f"{P}.penalty.full_sample"] = dict(value=p["full_sample_value"], n=n, source=SRC, line=L, unit="ridge penalty",
            definition=f"{c}: ridge penalty selected by inner leave-one-block-out cross-validation in each of the 15 outer folds of the full-sample fit (grid 10^-3 to 10^3, 13 values), {D}")
        out[f"{P}.penalty.n_folds_at_grid_max"] = dict(value=p["n_folds_at_grid_max"], n=15, source=SRC, line=L, unit="folds",
            definition=f"{c}: number of the 15 outer folds of the full-sample fit whose selected penalty is the grid maximum 1000, {D}")
        out[f"{P}.penalty.flag_grid_max"] = dict(value=p["flag_grid_max"], n=15, source=SRC, line=L, unit="flag",
            definition=f"{c}: true when 8 or more of the 15 outer folds select the grid maximum 1000, so that the loadings are shrunk toward zero and the temporal centre locates little, {D}")
        out[f"{P}.penalty.bootstrap_share_folds_at_grid_max"] = dict(value=p["bootstrap_share_folds_at_grid_max"], n=n, source=SRC, line=L,
            unit="share", definition=f"{c}: share of the outer folds of the 2,000 bootstrap replicates whose selected penalty is the grid maximum, {D}")
        for stat, lab in (("centre", "weighted mean lag (temporal centre of record, sum m|b_m| / sum |b_m|)"),
                          ("c2", "squared-loading centre c2 = sum m b_m^2 / sum b_m^2 over lags 0 to 5 (smooth alternative)")):
            s = v[stat]; K = f"{P}.weighted_mean_lag" if stat == "centre" else f"{P}.c2"
            if stat == "c2":
                out[K] = dict(value=s["est"], n=n, source=SRC, line=L, unit="months", definition=f"{c}: {lab} of the full-sample loadings, {D}")
                out[K + ".ci"] = dict(value=s["ci_percentile"], n=n, source=SRC, line=L, unit="months",
                                      definition=f"{c}: 95% percentile interval of the {lab}, {BOOT}")
            out[K + ".bias"] = dict(value=s["bias"], n=s["n_finite"], source=SRC, line=L, unit="months",
                definition=f"{c}: bootstrap bias of the {lab}: mean over the finite replicates of the {BOOT}, minus the full-sample value (n = finite replicates)")
            out[K + ".bca_ci"] = dict(value=s["bca"]["ci"], n=s["n_finite"], source=SRC, line=L, unit="months",
                definition=f"{c}: 95% BCa interval of the {lab}: bias correction z0 from the share of finite replicates below the full-sample value, acceleration from the leave-one-state-out jackknife of the crop's states, {BOOT}")
            out[K + ".bca_z0_a"] = dict(value=[s["bca"]["z0"], s["bca"]["a"]], n=s["n_finite"], source=SRC, line=L, unit="[z0, a]",
                definition=f"{c}: BCa bias correction z0 and acceleration a of the {lab}")
    for k, s in d["contrasts"].items():
        stat = k.split(".")[1]
        lab = "squared-loading centre c2" if stat == "c2" else "weighted mean lag of record"
        K = f"lag.corn_vs_soybean.l0_7.{stat}_diff"
        out[K] = dict(value=dict(diff=s["est"], ci=s["ci_percentile"]), n=None, source=SRC, line=Lc, unit="months",
                      definition=f"corn minus soybean in the {lab}, with its 95% percentile interval within the same joint draws ({BOOT})")
        out[K + ".bca_ci"] = dict(value=s["bca"]["ci"], n=s["n_finite"], source=SRC, line=Lc, unit="months",
                                  definition=f"95% BCa interval of corn minus soybean in the {lab}; jackknife over the {s['n_jackknife_states']} states of either crop")
        out[K + ".bias"] = dict(value=s["bias"], n=s["n_finite"], source=SRC, line=Lc, unit="months",
                                definition=f"bootstrap bias of corn minus soybean in the {lab}")
    return out

def numbers(dry, publish):
    new = entries(); print(len(new), "keys")
    pub = published_values()
    if dry:
        return
    if publish:
        import publish_values
        publish_values.append(new); back = published_values()
        assert all(back[k]["value"] == json.loads(json.dumps(v["value"])) for k, v in new.items()), "read-back differs"
        print("appended", len(new), "rows")

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "run":
        cr = [a for a in sys.argv[2:] if a in B.CROPS] or list(B.CROPS)
        run(cr, sys.argv[sys.argv.index("--plant") + 1] if "--plant" in sys.argv else None)
    elif st == "numbers":
        numbers("--dry" in sys.argv, "--publish" in sys.argv)
    elif st == "selftest":
        pub = published_values(); panel, arrays, U, cnt = setup(); fips, s_, A = arrays["corn"]
        f = fit(A["Yield"], lag_inputs(panel, "corn", fips)[0], s_, U, cnt, [])
        g, gp, g2 = reproduce("corn", f, pub), reproduce("corn", f, pub, "loadings"), synthetic()
        ok = bool(g["pass_"] and not gp["pass_"] and g2["pass_"])
        print(json.dumps(dict(G1_corn=g, plant_loadings=gp, plant_refused=not gp["pass_"], G2=g2, pass_=ok))); sys.exit(0 if ok else 1)
    else:
        sys.exit("unknown stage; usage: lag_center_stats.py run [CROP ...] [--plant loadings] | selftest | numbers [--dry] [--publish]")
