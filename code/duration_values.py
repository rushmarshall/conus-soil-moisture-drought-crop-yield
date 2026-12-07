
"""Writes the values of the duration sensitivity tests (keys dur.*) into results/values.json, read only from the result files of duration_robustness.py (stage keys) and duration_robustness_extra.py (stage keys2).
Stage keys3 writes the build-up controls of duration_buildup.py.
Stage yearblock writes the year-block intervals and one-state-removed envelopes that keys and keys2 leave out while the
year-block power check of state_influence.py is not passed: it first requires every key of keys and keys2 already in
data/printed_values.csv to equal the rerun (1e-12), then reports each cell whose own reproduction gates pass.
Stage buildup_share writes the build-up controls of duration_buildup.py --share 0.10 and 0.20 (keys dur.m6plant_s0p10.*,
dur.m3plant_s0p20.* and so on), after requiring every keys3 key in data/printed_values.csv to equal the 0.05 rerun (1e-12).
Usage: duration_values.py keys|keys2|keys3|yearblock|buildup_share [--dry] [--publish] (--publish appends to data/printed_values.csv)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import values_ledger as NL

F = os.path.join(RESULTS, "duration_robustness", "duration_robustness.json")
F2 = os.path.join(RESULTS, "duration_robustness", "duration_robustness_extra.json")
SRC2 = "results/duration_robustness/duration_robustness_extra.json"
LINE2 = "duration_robustness_extra.py:main"
F3 = os.path.join(RESULTS, "duration_robustness", "duration_buildup.json")
SRC3 = "results/duration_robustness/duration_buildup.json"
LINE3 = "duration_buildup.py:main"
NEW3 = {("6", "single_lag0"), ("6", "build2_lag0"), ("6", "build3_lag0"), ("6", "build4_lag0"), ("6", "build5_lag0"),
        ("6", "build2_lag1"), ("6", "build3_lag1"), ("3", "build2_lag0"), ("3", "build2_lag1")}
SRC = "results/duration_robustness/duration_robustness.json"
LINE = "duration_robustness.py:main"
CROPS = ("corn", "soybean", "sorghum", "cotton", "winter_wheat")
GAIN = ("the permutation-calibrated gain in held-out explained variance (blocked cvR2) of the 6-month ESMI 0-7 cm over the best single "
        "1-month value of the same six months chosen inside each training fold, cross-county mean")
VDEF = dict(d00="with the evaluation month moved to the month holding maturity (30 days later than the reference test; offset d00)",
            d15="with the evaluation month moved to the month holding the day 15 days before maturity (15 days later; d15)",
            d45="with the evaluation month moved to the month holding the day 45 days before maturity (15 days earlier; d45)",
            d60="with the evaluation month moved to the month holding the day 60 days before maturity (30 days earlier; d60)",
            weighted="with the cross-county mean and its state-bootstrap interval weighted by crop_weight_km2",
            m3_best3="for the 3-month ESMI against the best of its three 1-month values (same estimator with three lags; validated by the three-lag planted controls dur.m3plant.* of round 2, every arm passing its rule (dur.m3plant.pass))")

def keys3(tag=""):
    f3, src3 = F3.replace(".json", tag + ".json"), SRC3.replace(".json", tag + ".json")
    e = json.load(open(f3)); k = {}
    assert e["plant6_reproduced"], "six-lag plants not reproduced: no key"
    sh = e.get("share", 0.05); assert abs(sh - (0.05 if not tag else int(tag[-2:]) / 100)) < 1e-12, (tag, sh)
    def put(key, value, definition, n, unit):
        k[key] = dict(value=value, definition=definition, n=n, source=src3, line=LINE3, unit=unit)
    base = (f"round 3 planted control: corn counties, real 0-7 cm ESMI, synthetic yields = trend + sd x (sqrt({sh:.2f}) z + sqrt({1 - sh:.2f}) e) "
            "with the noise draws and permutation streams of the plants (single month: the spring arm's; build-up: the even arm's); ")
    test = {"6": "6-month ESMI against the best of its six 1-month values", "3": "3-month ESMI against the best of its three 1-month values"}
    for t, arms in e["plants"].items():
        for a, p in arms.items():
            lags = "no signal" if p["signal_lags"] is None else ("signal on lag %d" % p["signal_lags"][0] if len(p["signal_lags"]) == 1
                     else "signal on the even mean of lags %d to %d (a %d-month build-up)" % (p["signal_lags"][0], p["signal_lags"][-1], len(p["signal_lags"])))
            pre = "dur.m%splant%s.%s" % ("6" if t == "6" else "3", tag, a)
            what = f"{base}{test[t]}; {lags}"
            if (t, a) in NEW3 or tag:
                put(pre + ".mean", p["mean"], what + "; cross-county mean permutation-calibrated gain (200 permutations)", p["n"], "R2")
                put(pre + ".ci", p["ci"], f"95% corn-state bootstrap interval of {pre}.mean", p["n"], "R2")
            put(pre + ".selection_free.mean", p["selection_free_mean"], what + "; selection-free gain: cvR2 of the averaged index minus cvR2 of lag "
                f"{p['fixed_lag']} held fixed (the lag of highest cross-county mean cvR2), cross-county mean", p["n_bias"], "R2")
            put(pre + ".selection_free.ci", p["selection_free_ci"], f"95% corn-state bootstrap interval of {pre}.selection_free.mean", p["n_bias"], "R2")
            put(pre + ".bias.mean", p["bias_mean"], what + "; bias left after calibration: calibrated minus selection-free gain per county, cross-county mean", p["n_bias"], "R2")
            put(pre + ".bias.ci", p["bias_ci"], f"95% corn-state bootstrap interval of {pre}.bias.mean", p["n_bias"], "R2")
    put(f"dur.m6plant{tag}.resolution_limit", e["resolution_limit_months"], "shortest build-up length k (2 to 5 months, the even mean of lags 0 to k-1) whose "
        "planted calibrated gain at the 6-month test is not read as a loss (interval not wholly below zero); shorter build-ups give the loss of a single-month signal", 2099, "months")
    return k

def keys2(report_held=False):
    e = json.load(open(F2)); k = {}
    def put(key, value, definition, n, unit):
        k[key] = dict(value=value, definition=definition, n=n, source=SRC2, line=LINE2, unit=unit)
    yb = "years resampled in the 15 five-year blocks of the fold design (2,000 draws, seed 20261116) with every state present, fold models and permutations kept, each draw's mean weighted by crop_weight_km2 over the counties with a finite replicate gain"
    for c in CROPS:
        s = e["cells"][f"{c}.weighted_yearblock"]
        if not s["held"] or report_held:
            put(f"dur.{c}.weighted.yearblock.ci", s["ci"], f"{c.replace('_', ' ')}: 95% interval of dur.{c}.weighted.mean ({GAIN.format(c=c)}, weighted by crop_weight_km2), {yb}", s["n"], "R2")
    g = GAIN.format(c="winter_wheat")
    s = e["cells"]["winter_wheat.d00.weighted"]
    if not s["held"]:
        put("dur.winter_wheat.d00.weighted.mean", s["mean"], f"winter wheat: {g}, {VDEF['d00']}, cross-county mean weighted by crop_weight_km2", s["n"], "R2")
        put("dur.winter_wheat.d00.weighted.ci", s["ci"], "winter wheat: 95% joint state-bootstrap interval (2,000 draws, weighted by crop_weight_km2) of dur.winter_wheat.d00.weighted.mean", s["n"], "R2")
        put("dur.winter_wheat.d00.weighted.yearblock.ci", e["cells"]["winter_wheat.d00.weighted_yearblock"]["ci"], f"winter wheat: 95% interval of dur.winter_wheat.d00.weighted.mean, {yb}", s["n"], "R2")
        u = e["cells"]["winter_wheat.d00.yearblock"]
        put("dur.winter_wheat.d00.yearblock.ci", u["ci"], "winter wheat: 95% interval of dur.winter_wheat.d00.mean (unweighted), years resampled in the 15 five-year blocks (2,000 draws, seed 20261116) with every state present, fold models and permutations kept", u["n"], "R2")
    pd_ = ("planted control at the 3-month against best-of-three setting: corn counties, real 3-month ESMI 0-7 cm and its three 1-month lags, "
           "synthetic yields = trend + sd x (sqrt(s) z + sqrt(1 - s) e) with the noise draws and permutation streams of the six-lag plants (skill_benchmark.stage_plants_bench); "
           "cross-county mean calibrated gain and its 95% corn-state bootstrap interval; arm: ")
    arm = dict(noise="noise, s = 0 (pass: interval covers zero)", even="even, s = 0.05 on the mean of the three lags (pass: lower bound above zero)",
               **{f"spring_lag{i}": f"single month, s = 0.05 on lag {i} (pass: lower bound not above zero)" for i in range(3)})
    for a, p in e["plants"]["3"].items():
        if a == "pass_":
            continue
        put(f"dur.m3plant.{a}.mean", p["mean"], pd_ + arm[a], p["n"], "R2")
        put(f"dur.m3plant.{a}.ci", p["ci"], pd_ + arm[a] + "; interval", p["n"], "R2")
    put("dur.m3plant.pass", e["m3_validated"], "whether the six-lag plants were reproduced (results/statistics/bench_plants.json within 1e-9) and every three-lag arm passed its rule, i.e. whether the dur.<crop>.m3_best3 calibration is validated by its own planted controls", None, "boolean")
    return k

def keys(report_held=False):
    d = json.load(open(F)); k = {}
    def put(key, value, definition, n, unit):
        k[key] = dict(value=value, definition=definition, n=n, source=SRC, line=LINE, unit=unit)
    for c in CROPS:
        C = d["cells"][c]; g = GAIN.format(c=c); cn = c.replace("_", " ")
        for v in ("d00", "d15", "d45", "d60", "weighted", "m3_best3"):
            s = C[v]
            if s["held"]:
                continue
            put(f"dur.{c}.{v}.mean", s["mean"], f"{cn}: {g}, {VDEF[v]}", s["n"], "R2")
            put(f"dur.{c}.{v}.ci", s["ci"], f"{cn}: 95% joint state-bootstrap interval (2,000 draws{', weighted' if v == 'weighted' else ''}) of dur.{c}.{v}.mean", s["n"], "R2")
        if c == "winter_wheat" and not report_held:
            continue
        yb, lo = C["yearblock"], C["loso"]
        if report_held:
            gt = d["gates"][c]; ok = all(gt[x]["pass_"] for x in ("record", "raw_gain", "perm_gain"))
            yb, lo = dict(yb, held=not ok), dict(lo, held=not ok)
        if not yb["held"]:
            put(f"dur.{c}.yearblock.ci", yb["ci"], f"{cn}: 95% interval of {g} of the reference test, with the years resampled in the 15 five-year blocks of the fold design (2,000 draws, seed 20261116) and every state present, fold models kept", yb["n"], "R2")
        if not lo["held"]:
            n = 40
            put(f"dur.{c}.loso.largest_shift", lo["largest_shift"], f"{cn}: largest change of {g} of the reference test when the counties of one state are removed (each of the 40 states of the five crops' union in turn)", n, "R2")
            put(f"dur.{c}.loso.largest_shift_state", lo["largest_shift_state"], f"{cn}: State FIPS whose removal gives dur.{c}.loso.largest_shift", n, "State FIPS")
            put(f"dur.{c}.loso.ci_envelope", lo["ci"], f"{cn}: lowest lower bound and highest upper bound of the 40 year-block 95% intervals of the gain of the reference test with one state removed", n, "R2")
            put(f"dur.{c}.loso.states_bringing_zero", lo["states_bringing_zero"], f"{cn}: states whose removal brings the year-block interval of the gain of the reference test to zero, by the sign-aware rule of read_claim in state_influence.py; the not-read marker where the all-states year-block interval already includes zero", n, "State FIPS")
            put(f"dur.{c}.loso.drops", lo["drops"], f"{cn}: whether one state's removal brings the year-block interval of the reference test's gain to zero (the same rule); false where not significant with all states", n, "boolean")
            put(f"dur.{c}.loso.min_states_left", lo["min_states_left"], f"{cn}: fewest states left to the crop after one state's removal (minimum 10)", n, "states")
    return k

def yearblock():
    from paths import published_values
    pub = published_values()
    old = {**keys(), **keys2()}
    def d(x, y):
        if isinstance(x, (bool, str)) or x is None or isinstance(y, (bool, str)) or y is None:
            return 0.0 if x == y else float("inf")
        return float(np.max(np.abs(np.subtract(x, y)))) if np.shape(x) == np.shape(y) else float("inf")
    dev = {kk: d(v["value"], pub[kk]["value"]) for kk, v in old.items() if kk in pub}
    assert dev and max(dev.values()) <= 1e-12, ("rerun differs from the published values", max(dev.items(), key=lambda x: x[1]))
    print(f"control: {len(dev)} published dur.* keys reproduced, max abs dev {max(dev.values()):.3g}")
    new = {kk: v for kk, v in {**keys(True), **keys2(True)}.items() if kk not in pub}
    return new

def buildup_share():
    from paths import published_values
    pub = published_values(); old = keys3()
    dev = {kk: (0.0 if v["value"] == pub[kk]["value"] else float(np.max(np.abs(np.subtract(v["value"], pub[kk]["value"])))))
           for kk, v in old.items() if kk in pub}
    assert dev and max(dev.values()) <= 1e-12, ("rerun differs from the published values", max(dev.items(), key=lambda x: x[1]))
    print(f"control: {len(dev)} of {len(old)} keys3 keys published and reproduced, max abs dev {max(dev.values()):.3g}")
    new = {**keys3("_s0p10"), **keys3("_s0p20")}
    assert not set(new) & set(pub)
    return new

def main():
    dry = "--dry" in sys.argv
    st = sys.argv[1]
    k = dict(keys=keys, keys2=keys2, keys3=keys3, yearblock=yearblock, buildup_share=buildup_share)[st](); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
    assert all(kk.startswith("dur.") for kk in k)
    if dry:
        return
    if "--publish" in sys.argv:
        import publish_values
        publish_values.append(k); print(json.dumps(dict(appended=len(k), table=publish_values.PUBLISHED))); return
    NL.add(k)
    print(json.dumps(dict(written=len(k), ledger=NL.LEDGER)))

if __name__ == "__main__":
    main()
