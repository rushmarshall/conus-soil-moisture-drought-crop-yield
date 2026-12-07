"""The calibrated six-month gain (0-7 cm) of one crop by hydroclimatic regime and by the sign of the county association.

The per-county gain is computed exactly as for the reference test (skill_benchmark.repair_permutation, the seed stream of
layer_lag.py, 200 permutations) and must reproduce the published cross-county mean and interval before any stratum is read.
Strata: the aridity class of data/inputs/county_aridity_class.csv (arid and semi-arid, aridity index below 0.5; dry
sub-humid, 0.5 to 0.65; humid, 0.65 or above) and the sign of the county's 3-month 0-7 cm r at the evaluation month
(data/results/county_correlations.csv). Each stratum mean carries the 95% joint state-bootstrap interval of the same 2,000
draws, and each contrast is taken within those draws. Writes results/statistics/gain_strata_<crop>.json.
A stratum is read only with at least MIN_N counties in at least MIN_STATES states (resolved()); below that floor its published
mean and interval are null (printed as n/a), as is any contrast that involves it, and its n, n_states and resolved flag are kept.
Usage: gain_strata.py run [CROP] | numbers [CROP] [--publish] | selftest   (CROP defaults to winter_wheat)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, PUBLISHED, published_values  # noqa: E402
import json, os, sys
import numpy as np
import county_statistics as B
import skill_benchmark as R

OUT = os.path.join(B.RES, "statistics")
ARID = os.path.join(ROOT, "data", "inputs", "county_aridity_class.csv")
CORR = os.path.join(ROOT, "data", "results", "county_correlations.csv")
CLASSES = (("arid_semiarid", None, 0.5), ("dry_subhumid", 0.5, 0.65), ("humid", 0.65, None))
TOL = 1e-12
MIN_N, MIN_STATES = 30, 5
CONTRASTS = (("aridity.arid_semiarid", "aridity.humid"), ("sign.r_positive", "sign.r_negative"))


def resolved(n, n_states):
    """The floor: a stratum is read only with at least MIN_N counties in at least MIN_STATES states."""
    return bool(n >= MIN_N and n_states >= MIN_STATES)


def strata(crop, fips):
    import pandas as pd
    a = pd.read_csv(ARID, dtype={"FIPS": int}).set_index("FIPS").aridity_index.reindex(fips).values
    c = pd.read_csv(CORR)
    r = c[(c.crop == crop) & (c.series == f"{B.INDEX}_swvl1_m03") & (c.month == "eval")].set_index("FIPS").r.reindex(fips).values
    out = {f"aridity.{k}": (np.isfinite(a) & (True if lo is None else a >= lo) & (True if hi is None else a < hi)) for k, lo, hi in CLASSES}
    out["sign.r_positive"], out["sign.r_negative"] = np.isfinite(r) & (r > 0), np.isfinite(r) & (r <= 0)
    return out


def run(crop):
    panel = B.load_panel()
    statesets, arrays = [], {}
    for c in B.CROPS:  # the state draws of layer_lag.py and the reference test: union of the five crops' states
        fips, st, A = B.crop_arrays(panel, c, ["Yield", "yield_trend", f"{B.INDEX}_swvl1_m06__eval"])
        arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = B.state_draws(statesets)
    seed = dict(zip(B.CROPS, np.random.SeedSequence(R.BENCH_SEED + 1000).spawn(len(B.CROPS))))[crop]
    fips, st, A = arrays[crop]
    M = B.mult(U, cnt, st)
    m1 = f"{B.INDEX}_swvl1_m01"
    L = B.lag_stack(B.monthly_arrays(crop, fips, [m1])[m1], B.panel_eval(panel, crop, fips))
    d, g, G = R.repair_permutation(A["Yield"], A["yield_trend"], A[f"{B.INDEX}_swvl1_m06__eval"], L, seed)
    pub = published_values()
    k = f"accum.{crop}.l0_7.gain_m6_vs_benchmark"
    s = R.summ(d, M)
    dev = float(np.max(np.abs(np.subtract([s["mean"]] + s["ci"], [pub[k + ".mean"]["value"]] + pub[k + ".ci"]["value"]))))
    out = dict(crop=crop, control=dict(key=k, max_abs_dev=dev, tol=TOL, pass_=bool(dev <= TOL)), strata={}, contrasts={})
    assert out["control"]["pass_"], out["control"]
    boot = {}
    for name, mask in strata(crop, fips).items():
        dm = np.where(mask, d, np.nan); f = np.isfinite(dm)
        b = B.boot_mean(dm, M); boot[name] = b
        ns = int(len(set(st[f])))
        out["strata"][name] = dict(mean=float(np.mean(dm[f])) if f.any() else None, ci=B.ci(b), n=int(f.sum()), n_states=ns,
                                   resolved=resolved(int(f.sum()), ns))
    for a, b_ in CONTRASTS:
        diff = boot[a] - boot[b_]
        out["contrasts"][f"{a.split('.')[1]}_minus_{b_.split('.')[1]}"] = dict(
            diff=out["strata"][a]["mean"] - out["strata"][b_]["mean"], ci=B.ci(diff))
    # negative control: a stratum holding every county reproduces the published mean and interval
    allm = B.boot_mean(d, M)
    out["control"]["all_counties_stratum_equals_record"] = bool(np.allclose(B.ci(allm), s["ci"], atol=TOL, rtol=0))
    R.save(out, "statistics", f"gain_strata_{crop}.json"); R.log(json.dumps(out))


def keys(crop, d=None):
    d = json.load(open(os.path.join(OUT, f"gain_strata_{crop}.json"))) if d is None else d
    assert d["control"]["pass_"]
    src, ln = f"results/statistics/gain_strata_{crop}.json", "gain_strata.py:run"
    lab = dict(arid_semiarid="arid and semi-arid counties (aridity index below 0.5)", dry_subhumid="dry sub-humid counties (aridity index 0.5 to 0.65)",
               humid="humid counties (aridity index 0.65 or above)", r_positive="counties whose 3-month 0-7 cm r at the evaluation month is above zero",
               r_negative="counties whose 3-month 0-7 cm r at the evaluation month is zero or below")
    g = f"{crop.replace('_', ' ')}: permutation-calibrated gain in blocked cross-validated R2 of the 6-month ESMI 0-7 cm over the best single 1-month value of the same six months chosen inside each training fold, cross-county mean over "
    k, ok = {}, {}
    for name, v in d["strata"].items():
        grp, s = name.split(".")
        ok[s] = resolved(v["n"], v["n_states"])
        assert v.get("resolved", ok[s]) == ok[s], ("stored resolved flag disagrees with the floor", name, v)
        P = f"accum.{crop}.l0_7.gain_m6_vs_benchmark.{grp}.{s}"
        k[P + ".mean"] = dict(value=v["mean"] if ok[s] else None, definition=g + lab[s], n=v["n"], source=src, line=ln, unit="R2")
        k[P + ".ci"] = dict(value=v["ci"] if ok[s] else None, definition="95% joint state-bootstrap interval of that mean (2,000 draws, the draws of the reference test)", n=v["n"], source=src, line=ln, unit="R2")
        k[P + ".n_states"] = dict(value=v["n_states"], definition="states holding those counties", n=v["n"], source=src, line=ln, unit="states")
        k[P + ".resolved"] = dict(value=ok[s], definition=f"whether that stratum is read: at least {MIN_N} counties in at least {MIN_STATES} states; when false its mean and interval are null (printed as n/a)", n=v["n"], source=src, line=ln)
    for name, v in d["contrasts"].items():
        a, b_ = name.split("_minus_")
        k[f"accum.{crop}.l0_7.gain_m6_vs_benchmark.{name}"] = dict(value=dict(diff=v["diff"], ci=v["ci"]) if ok[a] and ok[b_] else None, definition=f"{crop.replace('_', ' ')}: difference of the stratum means of that gain ({name.replace('_', ' ')}), with its 95% interval on the same state-bootstrap draws", n=None, source=src, line=ln, unit="R2")
    return k


def selftest():
    """Planted floor faults through keys(): 29 counties (10 states) and 4 states (100 counties) must publish null, 30 counties in
    5 states must carry its value, a contrast with a stratum below the floor must be null, and a stored flag that contradicts the
    floor must be refused."""
    st = lambda m, n, ns: dict(mean=m, ci=[m - 0.01, m + 0.01], n=n, n_states=ns)
    d = dict(control=dict(pass_=True), strata={"aridity.arid_semiarid": st(0.1, 29, 10), "aridity.dry_subhumid": st(0.2, 100, 4),
             "aridity.humid": st(0.3, 30, 5), "sign.r_positive": st(0.4, 30, 5), "sign.r_negative": st(0.5, 31, 6)},
             contrasts={"arid_semiarid_minus_humid": dict(diff=-0.2, ci=[-0.3, -0.1]), "r_positive_minus_r_negative": dict(diff=-0.1, ci=[-0.2, 0.0])})
    k = keys("planted", d)
    P = "accum.planted.l0_7.gain_m6_vs_benchmark."
    v = lambda s: k[P + s]["value"]
    nul = lambda c: v(c + ".mean") is None and v(c + ".ci") is None and v(c + ".resolved") is False
    try:
        bad = json.loads(json.dumps(d)); bad["strata"]["aridity.arid_semiarid"]["resolved"] = True
        keys("planted", bad); flag_refused = False
    except AssertionError:
        flag_refused = True
    r = dict(n29_states10_null=nul("aridity.arid_semiarid"), n100_states4_null=nul("aridity.dry_subhumid"),
             n30_states5_carried=v("aridity.humid.mean") == 0.3 and v("aridity.humid.ci") == [0.29, 0.31] and v("aridity.humid.resolved") is True,
             n_and_states_kept=v("aridity.arid_semiarid.n_states") == 10 and k[P + "aridity.arid_semiarid.mean"]["n"] == 29 and v("aridity.dry_subhumid.n_states") == 4,
             contrast_with_unresolved_null=v("arid_semiarid_minus_humid") is None,
             contrast_both_resolved_carried=v("r_positive_minus_r_negative") == dict(diff=-0.1, ci=[-0.2, 0.0]),
             contradicting_stored_flag_refused=flag_refused)
    r["pass_"] = all(r.values())
    print(json.dumps(r))
    return r["pass_"]


if __name__ == "__main__":
    pos = [a for a in sys.argv[2:] if not a.startswith("--")]
    crop = pos[0] if pos else "winter_wheat"
    if sys.argv[1] == "selftest":
        sys.exit(0 if selftest() else 1)
    if sys.argv[1] == "run":
        run(crop)
    elif sys.argv[1] == "numbers":
        k = keys(crop); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            publish_values.append(k); print("appended", len(k), PUBLISHED)
