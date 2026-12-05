"""State-bootstrap interval of the regional difference in blocked cross-validated R2, Corn Belt minus Delta and Southeast, for
corn and soybean.

Per county, cvR2 of the 3-month ESMI 0-7 cm at the evaluation month with five-year blocked folds,
exactly as county_statistics.stage_cv computes the region values (cv_simple, REGIONS); the published region means and counts
(region.<crop>.corn_belt|delta_se.cvr2_block) must reproduce within 1e-12 before the difference is read. The difference of
the two regional means is taken within each of the 2,000 joint state draws of the reference test (county_statistics.
state_draws, seed 20261116); draws that hold no state of one region are dropped and counted. Also reported: the states in
each region and the range of the difference with one state removed at a time (point values).
Usage: region_contrast.py selftest | run | numbers [--publish]
Writes results/statistics/region_contrast_cvr2.json.
"""
import os as _os, sys as _sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import PUBLISHED, published_values
import json, os, sys
import numpy as np
import county_statistics as B
import skill_benchmark as R

CROPS = ("corn", "soybean")
A_REG, B_REG = "Corn Belt", "Delta/SE"
KEYN = {"Corn Belt": "corn_belt", "Delta/SE": "delta_se"}
TOL = 1e-12
FN = "region_contrast_cvr2.json"

def inputs():
    panel = B.load_panel()
    arrays, sets = {}, []
    for c in B.CROPS:
        fips, st, A = B.crop_arrays(panel, c, ["Yield", f"{B.INDEX}_swvl1_m03__eval"]); arrays[c] = (fips, st, A); sets.append(set(st))
    U, cnt = B.state_draws(sets)
    region_of = {s: k for k, v in B.REGIONS.items() for s in v}
    out = {}
    for c in CROPS:
        fips, st, A = arrays[c]
        r2, _ = B.cv_simple(A["Yield"], A[f"{B.INDEX}_swvl1_m03__eval"], "block")
        out[c] = (st, np.array([region_of.get(int(s), None) for s in st]), r2, B.mult(U, cnt, st))
    return out

def contrast(st, reg, r2, M):
    ma, mb = (reg == A_REG) & np.isfinite(r2), (reg == B_REG) & np.isfinite(r2)
    ba, bb = B.boot_mean(np.where(ma, r2, np.nan), M), B.boot_mean(np.where(mb, r2, np.nan), M)
    diff = ba - bb
    sa, sb = sorted(set(st[ma].tolist())), sorted(set(st[mb].tolist()))
    loso = [float(np.mean(r2[ma & (st != s)]) - np.mean(r2[mb & (st != s)])) for s in sa + sb]
    return dict(mean_a=float(r2[ma].mean()), n_a=int(ma.sum()), mean_b=float(r2[mb].mean()), n_b=int(mb.sum()),
                diff=float(r2[ma].mean() - r2[mb].mean()), ci=B.ci(diff), draws_dropped=int((~np.isfinite(diff)).sum()),
                states_a=sa, states_b=sb, one_state_removed_range=[min(loso), max(loso)])

def reproduce(res, pub):
    dev = []
    for c, v in res.items():
        for nm, m, n in ((A_REG, v["mean_a"], v["n_a"]), (B_REG, v["mean_b"], v["n_b"])):
            k = pub[f"region.{c}.{KEYN[nm]}.cvr2_block"]
            dev.append(abs(m - k["value"])); dev.append(0.0 if n == k["n"] else float("inf"))
    return dict(n_values=len(dev), max_abs_dev=float(max(dev)), tol=TOL, pass_=bool(max(dev) <= TOL))

def selftest(keep=None):
    pub = published_values(); D = inputs() if keep is None else keep
    res = {c: contrast(*D[c]) for c in CROPS}
    rep = reproduce(res, pub)
    st, reg, r2, M = D["corn"]
    bad = dict(res, corn=dict(res["corn"], mean_a=res["corn"]["mean_a"] + 1e-9))
    refused = not reproduce(bad, pub)["pass_"]
    pl = contrast(st, reg, np.where(np.isfinite(r2), np.where(reg == A_REG, 0.1, 0.2), np.nan), M)
    recovered = abs(pl["diff"] + 0.1) <= 1e-15 and max(abs(x + 0.1) for x in pl["ci"]) <= 1e-12
    out = dict(reproduce=rep, perturbed_1e9_refused=refused, planted_minus_0p1_recovered=bool(recovered),
               pass_=bool(rep["pass_"] and refused and recovered))
    print(json.dumps(out)); return out, D, res

def run():
    s, D, res = selftest(); assert s["pass_"], s
    R.save(dict(selftest=s, draws=dict(n=B.N_BOOT, seed=B.SEED), crops=res), "statistics", FN); R.log(json.dumps(res))

def keys():
    d = json.load(open(os.path.join(B.RES, "statistics", FN))); assert d["selftest"]["pass_"]
    src, ln = f"results/statistics/{FN}", "region_contrast.py:contrast"
    k = {}
    for c, v in d["crops"].items():
        K = f"region.{c}.corn_belt_minus_delta_se.cvr2_block"
        k[K] = dict(value=dict(diff=v["diff"], ci=v["ci"]), definition=(f"{c}: mean blocked cross-validated R2 (3-month ESMI 0-7 cm, crop month) of the Corn Belt counties "
                    f"minus that of the Delta/SE counties, with its 95% joint state-bootstrap interval (2,000 draws, seed {B.SEED}, the draws of the reference test; "
                    f"{v['draws_dropped']} draws holding no state of one region dropped)"), n=v["n_a"] + v["n_b"], source=src, line=ln, unit="R2")
        k[K + ".n_states"] = dict(value=[len(v["states_a"]), len(v["states_b"])], definition="states holding the Corn Belt and the Delta/SE counties of that difference", n=None, source=src, line=ln, unit="states")
        k[K + ".one_state_removed_range"] = dict(value=v["one_state_removed_range"], definition="lowest and highest point value of that difference with one state of either region removed at a time", n=None, source=src, line=ln, unit="R2")
    return k

if __name__ == "__main__":
    s = sys.argv[1]
    if s == "selftest":
        sys.exit(0 if selftest()[0]["pass_"] else 1)
    if s == "run":
        run()
    elif s == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()})); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            print("appended", publish_values.append(k), PUBLISHED)
    if s not in ('selftest', 'run', 'numbers'):
        print("unknown stage", s); sys.exit(1)
