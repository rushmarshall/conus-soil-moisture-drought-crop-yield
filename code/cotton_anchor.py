"""Cotton re-read at an earlier anchor. Cotton is evaluated in September or October, at boll opening, where its distributed-lag loadings are negative and its
mean county r near zero. The association and the gain are re-read at an anchor nearer peak bloom.
Rules (fixed before any cotton value at the new anchor was computed):
 anchor   the GGCMI Phase 3 calendar of the analysis holds planting and maturity days only (planting_month_by_county.csv,
          evaluation_month_by_county.csv), with no flowering stage, and the analysis holds no documented constant for days
          from planting to peak bloom; peak bloom itself is therefore not read. The closest anchor the calendar and
          code hold is August, the fixed alternative anchor of the paper (panel columns *__aug; layer_lag.py run ... aug,
          with the lags anchored at August): a calendar proxy, 1 to 2 months before the cotton evaluation month, not a
          phenological stage.
 association  per county, the Pearson r of the yield anomaly with the 1-, 3- and 6-month ESMI 0-7 cm at the anchor
          (county_statistics.family_stats, at least 20 joint years); the cross-county mean with its 95% joint
          state-bootstrap interval (2,000 draws of county_statistics.py, seed 20261116, union of the five crops' states);
          August minus evaluation month as the mean of the per-county difference, on the same draws.
 gain     the calibrated 6-month gain of the reference test (skill_benchmark.repair_permutation: blocked cross-validated R2
          of the 6-month ESMI 0-7 cm minus that of the best single 1-month value of the same six months chosen inside each
          training fold, minus its mean over 200 within-county permutations of the yield anomaly years, the cotton seed
          stream of layer_lag.py) with the lags and the 6-month value anchored at the anchor; mean and interval; August
          minus evaluation month on the same draws.
 lag      the pooled ridge distributed-lag regression of county_statistics.ridge_run (six 1-month values, lag 0 at the
          anchor, inner leave-one-block-out penalty, every replicate refitted): loadings, weighted mean lag and interval.
Gates (any failure exits 1 and writes nothing):
 G1  the evaluation-month path reproduces the published lag.cotton.l0_7.{loadings,weighted_mean_lag,weighted_mean_lag.ci},
     accum.cotton.l0_7.gain_m6_vs_benchmark.{mean,ci}, fig5.accum.cotton.{raw_gain_mean,perm_gain_mean} and
     coupling.esmi.cotton.l0_7.m0W.eval.{mean_r,mean_r_ci}; the August path reproduces the published
     coupling.esmi.cotton.l0_7.m0W.aug.{mean_r,mean_r_ci} (|d| <= 1e-12, layer_lag.py's TOL).
 G2  the 6-month value at lag 0 of the monthly file equals the panel's 6-month value at the anchor (layer_lag.py x6 check).
 G3  where results/statistics/layer_lag_swvl1_aug.json exists (layer_lag.py run swvl1 aug), its cotton lag and benchmark
     equal the August path here.
 Plant: --plant anchor reads August as September; the August association of G1 must refuse.
Output: results/statistics/cotton_anchor.json and .log.
Usage: cotton_anchor.py run [--plant anchor] | numbers [--dry] [--publish]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, RESULTS, published_values
import os, sys, json
import numpy as np
import county_statistics as B
import skill_benchmark as R

OUT = os.path.join(RESULTS, "statistics", "cotton_anchor.json")
LOG = os.path.join(RESULTS, "statistics", "cotton_anchor.log")
SIB = os.path.join(RESULTS, "statistics", "layer_lag_swvl1_aug.json")
CROP, AUG, TOL = "cotton", 8, 1e-12
WINS = (1, 3, 6)
M1, M6 = f"{B.INDEX}_swvl1_m01", f"{B.INDEX}_swvl1_m06"

def dev(a, b):
    return float(np.max(np.abs(np.subtract(a, b))))

def setup():
    panel = B.load_panel()
    cols = ["Yield", "yield_trend", "yield_anomaly"] + [f"{B.INDEX}_swvl1_m{w:02d}__{mo}" for w in WINS for mo in ("eval", "aug")]
    statesets, arrays = [], {}
    for c in B.CROPS:
        fips, st, A = B.crop_arrays(panel, c, cols if c == CROP else ["Yield"]); arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = B.state_draws(statesets)
    fips, st, A = arrays[CROP]
    return panel, fips, st, A, B.mult(U, cnt, st)

def association(panel, fips, A, M, plant=None):
    pub = published_values(); out, gates, r_by = {}, {}, {}
    for w in WINS:
        for mo in ("eval", "aug"):
            col = f"{B.INDEX}_swvl1_m{w:02d}__{mo}"
            X = A[col]
            if plant == "anchor" and mo == "aug":
                mon = B.monthly_arrays(CROP, fips, [f"{B.INDEX}_swvl1_m{w:02d}"])[f"{B.INDEX}_swvl1_m{w:02d}"]
                X = B.at_lag(mon, np.full(len(fips), 9.0), 0)
            r = B.family_stats(X, A["yield_anomaly"])[0]; r_by[(w, mo)] = r
            f = np.isfinite(r)
            ent = dict(mean_r=float(np.mean(r[f])), mean_r_ci=B.ci(B.boot_mean(r, M)), n=int(f.sum()))
            k = f"coupling.{B.INDEX}.{CROP}.l0_7.m{w:02d}.{mo}"
            gates[f"G1.assoc.m{w:02d}.{mo}"] = dict(d=max(abs(ent["mean_r"] - pub[k + ".mean_r"]["value"]), dev(ent["mean_r_ci"], pub[k + ".mean_r_ci"]["value"])))
            gates[f"G1.assoc.m{w:02d}.{mo}"]["pass_"] = bool(gates[f"G1.assoc.m{w:02d}.{mo}"]["d"] <= TOL)
            out[f"m{w:02d}.{mo}"] = ent
        d = r_by[(w, "aug")] - r_by[(w, "eval")]; f = np.isfinite(d)
        out[f"m{w:02d}.aug_minus_eval"] = dict(mean=float(np.mean(d[f])), ci=B.ci(B.boot_mean(d, M)), n=int(f.sum()))
    return out, gates

def lag_gain(panel, fips, A, M):
    pub = published_values(); out, gates, dd = {}, {}, {}
    mon = B.monthly_arrays(CROP, fips, [M1, M6])
    for mo in ("eval", "aug"):
        evm = B.panel_eval(panel, CROP, fips) if mo == "eval" else np.full(len(fips), float(AUG))
        L = B.lag_stack(mon[M1], evm)
        X6 = A[f"{M6}__{mo}"]
        x6, ok = B.at_lag(mon[M6], evm, 0), np.isfinite(A["Yield"])
        gates[f"G2.{mo}"] = dict(same_finite=bool(np.array_equal(np.isfinite(x6[ok]), np.isfinite(X6[ok]))),
                                 max_abs_diff=float(np.nanmax(np.abs(x6[ok] - X6[ok]))))
        gates[f"G2.{mo}"]["pass_"] = bool(gates[f"G2.{mo}"]["same_finite"] and gates[f"G2.{mo}"]["max_abs_diff"] <= TOL)
        coef, wts, ml, lam = B.ridge_run(A["Yield"], L, M)
        seed = dict(zip(B.CROPS, np.random.SeedSequence(R.BENCH_SEED + 1000).spawn(len(B.CROPS))))[CROP]
        d, g, G = R.repair_permutation(A["Yield"], A["yield_trend"], X6, L, seed); dd[mo] = d
        s = R.summ(d, M)
        out[mo] = dict(lag=dict(loadings=coef[0].tolist(), weighted_mean_lag=float(ml[0]), ci=B.ci(ml[1:]),
                                penalty_index_full=lam[0].tolist(), n_finite_draws=int(np.isfinite(ml[1:]).sum())),
                       gain=dict(s, raw_gain_mean=float(np.nanmean(g)), perm_gain_mean=float(np.nanmean(G))))
        B.log(f"{CROP} {mo}: lag {ml[0]:.4f} gain {s['mean']:.4f} {s['ci']}")
    e = out["eval"]; P = lambda k: pub[k]["value"]
    gates["G1.lag_gain.eval"] = dict(d=max(dev(e["lag"]["loadings"], P(f"lag.{CROP}.l0_7.loadings")),
                                           abs(e["lag"]["weighted_mean_lag"] - P(f"lag.{CROP}.l0_7.weighted_mean_lag")),
                                           dev(e["lag"]["ci"], P(f"lag.{CROP}.l0_7.weighted_mean_lag.ci")),
                                           abs(e["gain"]["mean"] - P(f"accum.{CROP}.l0_7.gain_m6_vs_benchmark.mean")),
                                           dev(e["gain"]["ci"], P(f"accum.{CROP}.l0_7.gain_m6_vs_benchmark.ci")),
                                           abs(e["gain"]["raw_gain_mean"] - P(f"fig5.accum.{CROP}.raw_gain_mean")),
                                           abs(e["gain"]["perm_gain_mean"] - P(f"fig5.accum.{CROP}.perm_gain_mean"))))
    gates["G1.lag_gain.eval"]["pass_"] = bool(gates["G1.lag_gain.eval"]["d"] <= TOL)
    if os.path.exists(SIB):
        s = json.load(open(SIB)); a = out["aug"]
        d3 = max(dev(a["lag"]["loadings"], s["lag"][CROP]["loadings"]), abs(a["lag"]["weighted_mean_lag"] - s["lag"][CROP]["weighted_mean_lag"]),
                 dev(a["lag"]["ci"], s["lag"][CROP]["ci"]), abs(a["gain"]["mean"] - s["benchmark"][CROP]["mean"]),
                 dev(a["gain"]["ci"], s["benchmark"][CROP]["ci"]))
        gates["G3.sibling_aug"] = dict(d=d3, pass_=bool(d3 <= TOL))
    else:
        gates["G3.sibling_aug"] = dict(skipped="layer_lag_swvl1_aug.json absent", pass_=True)
    x = dd["aug"] - dd["eval"]; f = np.isfinite(x)
    out["gain_aug_minus_eval"] = dict(mean=float(np.mean(x[f])), ci=B.ci(B.boot_mean(x, M)), n=int(f.sum()))
    return out, gates

def run():
    panel, fips, st, A, M = setup()
    assoc, g1 = association(panel, fips, A, M)
    gp = association(panel, fips, A, M, "anchor")[1]
    refused = not all(v["pass_"] for v in gp.values())
    if not (all(v["pass_"] for v in g1.values()) and refused):
        print(json.dumps(dict(g1={k: v for k, v in g1.items() if not v["pass_"]}, plant_refused=refused))); sys.exit(1)
    lg, g2 = lag_gain(panel, fips, A, M)
    gates = {**g1, **g2}
    ok = all(v["pass_"] for v in gates.values())
    summ = dict(gates=gates, plant_anchor_refused=refused, plant_failed=[k for k, v in gp.items() if not v["pass_"]],
                max_abs_dev=max(v.get("d", v.get("max_abs_diff", 0.0)) for v in gates.values()), pass_=bool(ok and refused))
    print(json.dumps(summ)[:1500])
    if not summ["pass_"]:
        sys.exit(1)
    res = dict(rules=__doc__.split("Rules (fixed before any cotton value at the new anchor was computed):")[1].split("Gates")[0].strip(),
               selftest=summ, n_counties=int(len(fips)), n_states=int(len(np.unique(st))), association=assoc, lag_gain=lg)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    iv = lambda m, c: f"{m:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]"
    lines = [f"cotton n {len(fips)} counties, {len(np.unique(st))} states"]
    for k, v in assoc.items():
        lines.append(f"assoc {k:20s} " + (iv(v["mean_r"], v["mean_r_ci"]) if "mean_r" in v else iv(v["mean"], v["ci"])))
    for mo in ("eval", "aug"):
        a = lg[mo]
        lines.append(f"{mo}: loadings {[round(x, 3) for x in a['lag']['loadings']]} centre {iv(a['lag']['weighted_mean_lag'], a['lag']['ci'])} "
                     f"penalty idx {a['lag']['penalty_index_full']} | gain {iv(a['gain']['mean'], a['gain']['ci'])} raw {a['gain']['raw_gain_mean']:+.4f} perm {a['gain']['perm_gain_mean']:+.4f}")
    lines.append("gain aug minus eval " + iv(lg["gain_aug_minus_eval"]["mean"], lg["gain_aug_minus_eval"]["ci"]))
    open(LOG, "w").write("\n".join(lines) + "\n"); print("\n".join(lines)); print("wrote", OUT)

SRC = "results/statistics/cotton_anchor.json"
BOOT = "95% joint state-bootstrap interval (2,000 draws of county_statistics.py, seed 20261116)"
AUGTXT = "August, the paper's fixed alternative anchor, used as the closest calendar proxy for cotton bloom (the GGCMI calendar holds no flowering stage)"

def entries():
    from values_ledger import line
    d = json.load(open(OUT)); assert d["selftest"]["pass_"]
    La = line("cotton_anchor.py", r"r = B.family_stats\(X, A\[")
    Lg = line("cotton_anchor.py", r"d, g, G = R.repair_permutation\(")
    Ll = line("cotton_anchor.py", r"coef, wts, ml, lam = B.ridge_run\(")
    n = d["n_counties"]; out = {}
    def e(k, v, nn, unit, df, ln):
        out[k] = dict(value=v, n=nn, source=SRC, line=ln, unit=unit, definition=df)
    for w in WINS:
        v = d["association"][f"m{w:02d}.aug_minus_eval"]
        e(f"cottonanchor.assoc.m{w:02d}.aug_minus_eval.mean", v["mean"], v["n"], "r",
          f"cotton: cross-county mean of the county r at August minus at the evaluation month, {w}-month ESMI 0-7 cm, yield anomaly, 1950-2021 ({AUGTXT})", La)
        e(f"cottonanchor.assoc.m{w:02d}.aug_minus_eval.ci", v["ci"], v["n"], "r", BOOT + ", of that mean difference", La)
    a = d["lag_gain"]["aug"]
    e("cottonanchor.aug.lag.loadings", a["lag"]["loadings"], n, "standardized coefficient",
      f"cotton: the six standardized loadings of the pooled ridge distributed-lag regression with lag 0 at August and lags 1 to 5 the months before, 1-month ESMI 0-7 cm ({AUGTXT})", Ll)
    e("cottonanchor.aug.lag.weighted_mean_lag", a["lag"]["weighted_mean_lag"], n, "months",
      "cotton: weighted mean lag (months before August) of those loadings, weights |b| / sum |b|", Ll)
    e("cottonanchor.aug.lag.weighted_mean_lag.ci", a["lag"]["ci"], n, "months", BOOT + ", every replicate refitted with its own penalty", Ll)
    e("cottonanchor.aug.lag.penalty_index_full", a["lag"]["penalty_index_full"], n, "index",
      "cotton, lags anchored at August: index into the ridge grid logspace(-3, 3, 13) of the penalty chosen in each of the 15 outer folds of the full sample", Ll)
    e("cottonanchor.aug.gain_m6_vs_benchmark.mean", a["gain"]["mean"], a["gain"]["n"], "R2",
      f"cotton: cross-county mean calibrated 6-month gain (6-month ESMI 0-7 cm against the best single 1-month value of the same six months chosen inside each training fold, minus its mean over 200 within-county permutations of the yield anomaly years), the six months ending in August ({AUGTXT})", Lg)
    e("cottonanchor.aug.gain_m6_vs_benchmark.ci", a["gain"]["ci"], a["gain"]["n"], "R2", BOOT + ", of that mean", Lg)
    v = d["lag_gain"]["gain_aug_minus_eval"]
    e("cottonanchor.gain_m6_vs_benchmark.aug_minus_eval.mean", v["mean"], v["n"], "R2",
      "cotton: cross-county mean of the per-county calibrated 6-month gain anchored at August minus that anchored at the evaluation month", Lg)
    e("cottonanchor.gain_m6_vs_benchmark.aug_minus_eval.ci", v["ci"], v["n"], "R2", BOOT + ", of that mean difference", Lg)
    e("cottonanchor.peak_bloom.status", "not run", n, "",
      "cotton peak bloom anchor: not read, because the GGCMI Phase 3 crop calendar holds planting and maturity days only and the chapter holds no documented days-to-bloom constant; August is read as the closest calendar proxy", La)
    return out

def numbers(dry, publish):
    out = entries(); print(len(out), "keys")
    if dry:
        return
    if publish:
        import publish_values
        publish_values.append(out); back = published_values()
        assert all(back[k]["value"] == json.loads(json.dumps(v["value"])) for k, v in out.items()), "read-back differs"
        print("appended", len(out), "rows")

if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "run"
    if st == "run":
        if "--plant" in sys.argv:
            panel, fips, st_, A, M = setup()
            g = association(panel, fips, A, M, sys.argv[sys.argv.index("--plant") + 1])[1]; bad = sum(1 for v in g.values() if not v["pass_"])
            sys.exit(f"PLANT refused by {bad} checks" if bad else "PLANT passed every gate: the plant did not fire")
        run()
    elif st == "numbers":
        numbers("--dry" in sys.argv, "--publish" in sys.argv)
    elif st == "selftest":
        panel, fips, st_, A, M = setup()
        g1 = association(panel, fips, A, M)[1]; gp = association(panel, fips, A, M, "anchor")[1]; g2 = lag_gain(panel, fips, A, M)[1]
        g = {**g1, **g2}; ok = bool(all(v["pass_"] for v in g.values()) and not all(v["pass_"] for v in gp.values()))
        print(json.dumps(dict(gates=g, plant_failed=[k for k, v in gp.items() if not v["pass_"]], pass_=ok))); sys.exit(0 if ok else 1)
    else:
        sys.exit("unknown stage; usage: cotton_anchor.py run [--plant anchor] | selftest | numbers [--dry] [--publish]")
