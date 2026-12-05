"""The flagged Table S1 (b) gain intervals rerun at 10,000 draws, and the winter wheat at-maturity minus reference difference
in the same draws.

Rows flagged by gain_mc_screen.py (a bound within two normal-approximation Monte Carlo SE of zero at
2,000 draws) that are gain rows: winter wheat with temperature removed (6 months), cotton weighted by crop area (joint
state bootstrap) and soybean's one-state-removed year-block envelope. The per-county gains are those gain_s1b_rows.py
rebuilt and gated (stage build), and the year-block replicates those of its stage yearblock at 10,000 draws (gated on the
first 2,000). The 10,000 state draws extend the published ones with the same seed (20261116; gain_s1b_rows.state_draws,
whose first 2,000 rows equal further_analyses.draws, checked in its selftest). For each row: the published interval
reproduced on the first 2,000 draws (1e-12), the interval at 10,000 draws, and at both sizes the exact Monte Carlo check
of each bound (zero between the order statistics of ranks Bp +/- 2 sqrt(Bp(1 - p)), lag_contrast_resample.mc_check).
the winter wheat gain at maturity minus the reference gain, per county, cross-county mean over the counties with
both, with its interval on the same 2,000 and 10,000 joint state draws; a planted difference (reference + 0.01 as the
at-maturity row) must return 0.01 with a zero-width interval.
Usage: gain_mc_bounds.py selftest | run | numbers [--publish]
Writes results/statistics/gain_mc_bounds.json.
"""
import os as _os, sys as _sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import PUBLISHED, published_values
import json, os, sys
import numpy as np
import gain_s1b_rows as GR
from gain_s1b_rows import B
from lag_contrast_resample import mc_check

FN = "gain_mc_bounds.json"
OUT = os.path.join(B.R2, "statistics")
TOL = 1e-12
ROWS = (("winter_wheat", "temp6_removed"), ("cotton", "weighted"))

def wboot(d, M, w=None):
    return B.bmean(d, M, w)

def selftest():
    pub = published_values()
    U2, c2 = B.draws(set(sorted(set(B.county_set().FIPS // 1000))))
    U, cnt = GR.state_draws(10000)
    res = dict(draws_extend=bool(np.array_equal(U, U2) and np.array_equal(cnt[:2000], c2)), rows={})
    for c, row in ROWS + (("winter_wheat", "reference"), ("winter_wheat", "at_maturity")):
        r, _, _ = GR.load(c); M = B.mult(U2, c2, r["fips"] // 1000)
        km, kc, wt, nm = GR.rowspec(c)[row]; w = r["w"] if wt else None
        def dev(d):
            s_ = GR.summ(d, M, w); return float(np.max(np.abs(np.subtract([s_["mean"]] + s_["ci"], [pub[km]["value"]] + pub[kc]["value"]))))
        res["rows"][f"{c}.{row}"] = dict(max_abs_dev=dev(r[nm]), plant_1e9_refused=bool(dev(r[nm] + 1e-9) > TOL))
    r, _, _ = GR.load("winter_wheat"); M = B.mult(U, cnt, r["fips"] // 1000); bp = wboot((r["record"] + 0.01) - r["record"], M)
    res["plant_0p01_recovered"] = bool(np.nanmax(np.abs(bp - 0.01)) < 1e-12)
    res["soybean_yearblock_gate"] = bool(json.load(open(os.path.join(GR.CACHE, "yb_gate_10000_soybean.json")))["pass_"])
    res["pass_"] = bool(res["draws_extend"] and res["plant_0p01_recovered"] and res["soybean_yearblock_gate"]
                        and all(v["max_abs_dev"] <= TOL and v["plant_1e9_refused"] for v in res["rows"].values()))
    print(json.dumps(res)); return res

def run():
    pub = published_values()
    U2, c2 = B.draws(set(sorted(set(B.county_set().FIPS // 1000))))
    U, cnt = GR.state_draws(10000)
    assert np.array_equal(U, U2) and np.array_equal(cnt[:2000], c2), "10,000 draws do not extend the published draws"
    out = dict(draws=dict(seed=B.SEED, base=2000, extended=10000), rows={})
    for c, row in ROWS:
        r, _, _ = GR.load(c); st = r["fips"] // 1000; M = B.mult(U, cnt, st)
        km, kc, wt, nm = GR.rowspec(c)[row]; w = r["w"] if wt else None; d = r[nm]
        ww = 1 if w is None else w
        mean = float(np.nansum(d * ww) / np.nansum(np.where(np.isfinite(d), ww, 0)))
        b = wboot(d, M, w)
        g = float(np.max(np.abs(np.subtract([mean] + B.ci95(b[:2000]), [pub[km]["value"]] + pub[kc]["value"]))))
        assert g <= TOL, (c, row, g)
        out["rows"][f"{c}.{row}"] = dict(key=kc, mean=mean, ci_2000=B.ci95(b[:2000]), ci_10000=B.ci95(b), gate_max_abs_dev=g,
                                         mc_2000=mc_check(b[:2000], 0.025), mc_10000=mc_check(b, 0.025), n=int(np.isfinite(d).sum()))
        B.log(f"{c} {row}: {json.dumps(out['rows'][f'{c}.{row}'])}")

    yb = dict(np.load(os.path.join(GR.CACHE, "yb_soybean_10000.npz"))); gy = json.load(open(os.path.join(GR.CACHE, "yb_gate_10000_soybean.json")))
    assert gy["pass_"], gy
    lo2 = [B.ci95(v[:2000]) for v in yb["loso"]]; lo10 = [B.ci95(v) for v in yb["loso"]]
    env2 = [min(x[0] for x in lo2), max(x[1] for x in lo2)]; env10 = [min(x[0] for x in lo10), max(x[1] for x in lo10)]
    j = int(np.argmax([x[1] for x in lo2])); s_ = int(yb["states"][j])
    out["rows"]["soybean.one_state_removed_yearblock"] = dict(
        key="dur.soybean.loso.ci_envelope", envelope_2000=env2, envelope_10000=env10, upper_set_by_state=s_,
        that_state_ci_2000=lo2[j], that_state_ci_10000=lo10[j], mc_2000=mc_check(yb["loso"][j][:2000], 0.025), mc_10000=mc_check(yb["loso"][j], 0.025),
        all_states_yearblock_2000=B.ci95(yb["all"][:2000]), all_states_yearblock_10000=B.ci95(yb["all"]),
        states_whose_upper_bound_is_above_zero_10000=[int(yb["states"][i]) for i, x in enumerate(lo10) if x[1] > 0],
        gate_max_abs_dev=float(np.max(np.abs(np.subtract(env2, pub["dur.soybean.loso.ci_envelope"]["value"])))))
    assert out["rows"]["soybean.one_state_removed_yearblock"]["gate_max_abs_dev"] <= TOL
    B.log(f"soybean envelope: {json.dumps(out['rows']['soybean.one_state_removed_yearblock'])}")

    r, _, _ = GR.load("winter_wheat"); st = r["fips"] // 1000; M = B.mult(U, cnt, st)
    diff = r["d00"] - r["record"]; f = np.isfinite(diff); bd = wboot(diff, M)
    plant = (r["record"] + 0.01) - r["record"]; bp = wboot(plant, M)
    plant_ok = bool(abs(np.nanmean(plant) - 0.01) < 1e-12 and np.nanmax(np.abs(bp - 0.01)) < 1e-12)
    ref, mat = wboot(r["record"], M), wboot(r["d00"], M)
    out["winter_wheat_at_maturity_minus_reference"] = dict(
        mean=float(np.mean(diff[f])), n=int(f.sum()), ci_2000=B.ci95(bd[:2000]), ci_10000=B.ci95(bd),
        mc_2000=mc_check(bd[:2000], 0.025), mc_10000=mc_check(bd, 0.025),
        reference_ci_2000=B.ci95(ref[:2000]), at_maturity_ci_2000=B.ci95(mat[:2000]),
        reference_ci_10000=B.ci95(ref), at_maturity_ci_10000=B.ci95(mat),
        share_of_draws_difference_below_zero_10000=float(np.mean(bd < 0)), planted_0p01_recovered=plant_ok)
    assert plant_ok
    B.log(f"ww d00 - record: {json.dumps(out['winter_wheat_at_maturity_minus_reference'])}")
    json.dump(B.jsonable(out), open(os.path.join(OUT, FN), "w"), indent=1)

def keys():
    d = json.load(open(os.path.join(OUT, FN)))
    src, ln = f"results/statistics/{FN}", "gain_mc_bounds.py:run"
    mcdef = ("; with, at 2,000 and at 10,000 draws, the range between the order statistics of ranks Bp +/- 2 sqrt(Bp(1 - p)) for each "
             "bound (its two-Monte-Carlo-SE range)")
    k = {}
    for name, e in d["rows"].items():
        if name == "soybean.one_state_removed_yearblock":
            k["dur.soybean.loso.ci_envelope.mc10000"] = dict(
                value=dict(envelope_10000=e["envelope_10000"], upper_set_by_state=e["upper_set_by_state"], that_state_ci_10000=e["that_state_ci_10000"],
                           mc_range_upper_2000=e["mc_2000"]["upper"]["value_range"], mc_range_upper_10000=e["mc_10000"]["upper"]["value_range"],
                           yearblock_10000=e["all_states_yearblock_10000"], states_with_upper_above_zero_10000=e["states_whose_upper_bound_is_above_zero_10000"]),
                definition=("soybean: envelope of the 40 one-state-removed year-block 95% intervals of the reference gain at 10,000 block draws (seed 20261116; the "
                            "first 2,000 reproduce dur.soybean.loso.ci_envelope), the state whose interval sets the upper bound and that interval, the two-"
                            "Monte-Carlo-SE range of that upper bound at 2,000 and 10,000 draws, the all-state year-block interval at 10,000, and the removed "
                            "states whose interval reaches above zero at 10,000"), n=40, source=src, line=ln, unit="R2")
            continue
        k[e["key"] + ".mc10000"] = dict(
            value=dict(ci_10000=e["ci_10000"], mc_range_2000=dict(lower=e["mc_2000"]["lower"]["value_range"], upper=e["mc_2000"]["upper"]["value_range"]),
                       mc_range_10000=dict(lower=e["mc_10000"]["lower"]["value_range"], upper=e["mc_10000"]["upper"]["value_range"])),
            definition=(f"{e['key']} recomputed on 10,000 joint state draws (seed 20261116; the first 2,000 are the published draws and reproduce it): "
                        "95% interval" + mcdef), n=e["n"], source=src, line=ln, unit="R2")
    e = d["winter_wheat_at_maturity_minus_reference"]
    k["dur.winter_wheat.d00_minus_reference"] = dict(
        value=dict(mean=e["mean"], ci_2000=e["ci_2000"], ci_10000=e["ci_10000"], share_of_draws_below_zero_10000=e["share_of_draws_difference_below_zero_10000"],
                   mc_range_2000=dict(lower=e["mc_2000"]["lower"]["value_range"], upper=e["mc_2000"]["upper"]["value_range"])),
        definition=("winter wheat: calibrated gain with the evaluation date at maturity (dur.winter_wheat.d00) minus the reference gain (30 days before "
                    "maturity), per county, cross-county mean over the counties with both, with its 95% joint state-bootstrap interval on the same draws "
                    "(2,000, the published draws, and 10,000, seed 20261116) and the share of the 10,000 draws below zero" + mcdef),
        n=e["n"], source=src, line=ln, unit="R2")
    return k

if __name__ == "__main__":
    s = sys.argv[1]
    if s == "selftest":
        sys.exit(0 if selftest()["pass_"] else 1)
    elif s == "run":
        run()
    elif s == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            print("appended", publish_values.append(k), PUBLISHED)
    else:
        print("unknown stage", s); sys.exit(1)
