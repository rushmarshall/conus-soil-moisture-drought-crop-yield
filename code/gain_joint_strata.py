"""Winter wheat calibrated six-month gain in joint strata, aridity class by sign of the county association, with the
within-humid sign contrast and contrasts standardized on in-sample r2.

Imports gain_strata.py (strata, resolved, MIN_N, MIN_STATES) and does not edit it. The per-county
gain is computed exactly as gain_strata.run computes it (skill_benchmark.repair_permutation, the seed stream of
layer_lag.py, 200 permutations, the 2,000 joint state draws of the reference test). Before any joint stratum is read, the
record and the published marginal strata and contrasts (data/printed_values.csv) must reproduce within 1e-12.
Joint strata: the three aridity classes of gain_strata by the sign of the 3-month 0-7 cm r at the evaluation month. A
stratum is read only with at least 30 counties in at least 5 states (gain_strata.resolved); otherwise its mean and interval
are null (n/a). Contrasts, each within the same draws: humid r > 0 minus humid r <= 0 (the within-humid sign contrast),
arid and semi-arid r > 0 minus humid r > 0 (aridity at a fixed sign), and the two marginal contrasts standardized on the
in-sample r2 (r squared of the same county correlation): the second group's mean is reweighted to the first group's
distribution over r2 quintile bins whose edges are fixed on all winter wheat counties with a finite gain before any gain is
read (direct standardization; the bin shares and bin means are recomputed in every draw).
Usage: gain_joint_strata.py selftest | run | numbers [--publish]
Writes results/statistics/gain_joint_strata_winter_wheat.json.
"""
import os as _os, sys as _sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import PUBLISHED, published_values
import hashlib, json, os, sys
import numpy as np
import county_statistics as B
import skill_benchmark as R
import gain_strata as GS

CROP = "winter_wheat"
TOL = 1e-12
NBIN = 5
OUT = os.path.join(B.RES, "statistics")
FN = f"gain_joint_strata_{CROP}.json"
P = f"accum.{CROP}.l0_7.gain_m6_vs_benchmark"
ARID = ("arid_semiarid", "dry_subhumid", "humid")
SIGN = ("r_positive", "r_negative")

CONTRASTS = (("humid.r_positive_minus_humid.r_negative", ("humid", "r_positive"), ("humid", "r_negative")),
             ("arid_semiarid.r_positive_minus_humid.r_positive", ("arid_semiarid", "r_positive"), ("humid", "r_positive")))
STD = (("arid_semiarid_minus_humid.r2_standardized", "aridity.arid_semiarid", "aridity.humid"),
       ("humid.r_positive_minus_humid.r_negative.r2_standardized", ("humid", "r_positive"), ("humid", "r_negative")),
       ("r_positive_minus_r_negative.r2_standardized", "sign.r_positive", "sign.r_negative"))

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def gains():
    panel = B.load_panel()
    statesets, arrays = [], {}
    for c in B.CROPS:
        fips, st, A = B.crop_arrays(panel, c, ["Yield", "yield_trend", f"{B.INDEX}_swvl1_m06__eval"])
        arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = B.state_draws(statesets)
    seed = dict(zip(B.CROPS, np.random.SeedSequence(R.BENCH_SEED + 1000).spawn(len(B.CROPS))))[CROP]
    fips, st, A = arrays[CROP]
    M = B.mult(U, cnt, st)
    m1 = f"{B.INDEX}_swvl1_m01"
    L = B.lag_stack(B.monthly_arrays(CROP, fips, [m1])[m1], B.panel_eval(panel, CROP, fips))
    d = R.repair_permutation(A["Yield"], A["yield_trend"], A[f"{B.INDEX}_swvl1_m06__eval"], L, seed)[0]
    import pandas as pd
    c = pd.read_csv(GS.CORR)
    r = c[(c.crop == CROP) & (c.series == f"{B.INDEX}_swvl1_m03") & (c.month == "eval")].set_index("FIPS").r.reindex(fips).values
    return fips, st, d, M, GS.strata(CROP, fips), r

def stat(d, mask, M, st):
    dm = np.where(mask, d, np.nan); f = np.isfinite(dm); ns = int(len(set(st[f])))
    return dict(mean=float(np.mean(dm[f])) if f.any() else None, ci=B.ci(B.boot_mean(dm, M)), n=int(f.sum()), n_states=ns,
                resolved=GS.resolved(int(f.sum()), ns)), B.boot_mean(dm, M)

def reproduce(d, M, S, st, pub):
    got, boot = {P + ".mean": None}, {}
    s = R.summ(d, M); got[P + ".mean"], got[P + ".ci"] = s["mean"], s["ci"]
    for name, mask in S.items():
        v, b = stat(d, mask, M, st); boot[name] = b
        got[f"{P}.{name}.mean"], got[f"{P}.{name}.ci"], got[f"{P}.{name}.n_states"] = v["mean"], v["ci"], v["n_states"]
    for a, b_ in GS.CONTRASTS:
        nm = f"{a.split('.')[1]}_minus_{b_.split('.')[1]}"
        got[f"{P}.{nm}"] = dict(diff=got[f"{P}.{a}.mean"] - got[f"{P}.{b_}.mean"], ci=B.ci(boot[a] - boot[b_]))
    dev = {}
    for k, v in got.items():
        w = pub[k]["value"]
        a = [v["diff"]] + v["ci"] if isinstance(v, dict) else ([v] if not isinstance(v, list) else v)
        bb = [w["diff"]] + w["ci"] if isinstance(w, dict) else ([w] if not isinstance(w, list) else w)
        dev[k] = float(np.max(np.abs(np.subtract(a, bb))))
    worst = max(dev, key=dev.get)
    return dict(n_keys=len(dev), max_abs_dev=dev[worst], worst_key=worst, tol=TOL, pass_=bool(dev[worst] <= TOL))

def joint_masks(S):
    return {(a, s): S[f"aridity.{a}"] & S[f"sign.{s}"] for a in ARID for s in SIGN}

def mask_of(g, S, J):
    return J[g] if isinstance(g, tuple) else S[g]

def standardized(d, mA, mB, binid, M, st):
    W = np.vstack([np.ones((1, M.shape[1])), M])
    fA, fB = mA & np.isfinite(d), mB & np.isfinite(d)
    meanA = (W[:, fA] @ d[fA]) / W[:, fA].sum(1)
    std_B = np.zeros(len(W)); bins = []
    for b in range(NBIN):
        ia, ib = fA & (binid == b), fB & (binid == b)
        wa, wb = W[:, ia].sum(1), W[:, ib].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mb = (W[:, ib] @ d[ib]) / wb
        share = wa / W[:, fA].sum(1)
        std_B += np.where(share > 0, share * mb, 0.0)
        std_B = np.where((share > 0) & ~np.isfinite(mb), np.nan, std_B)
        bins.append(dict(bin=b, n_A=int(ia.sum()), n_B=int(ib.sum()), n_states_A=int(len(set(st[ia]))), n_states_B=int(len(set(st[ib])))))
    diff = meanA - std_B
    rep = diff[1:]
    return dict(diff=float(diff[0]), ci=B.ci(rep), mean_A=float(meanA[0]), mean_B_standardized=float(std_B[0]),
                draws_dropped_empty_bin=int((~np.isfinite(rep)).sum()), bins=bins)

def compute(d, M, S, st, r):
    J = joint_masks(S)
    out = dict(joint={}, contrasts={}, r2_standardized={})
    boot = {}
    for (a, s), mask in J.items():
        v, b = stat(d, mask, M, st); boot[(a, s)] = b
        out["joint"][f"{a}.{s}"] = v
    for nm, A, Bb in CONTRASTS:
        ok = out["joint"][f"{A[0]}.{A[1]}"]["resolved"] and out["joint"][f"{Bb[0]}.{Bb[1]}"]["resolved"]
        out["contrasts"][nm] = dict(diff=out["joint"][f"{A[0]}.{A[1]}"]["mean"] - out["joint"][f"{Bb[0]}.{Bb[1]}"]["mean"],
                                    ci=B.ci(boot[A] - boot[Bb]), resolved=bool(ok))
    r2 = r ** 2
    f = np.isfinite(d) & np.isfinite(r2)
    edges = np.quantile(r2[f], np.linspace(0, 1, NBIN + 1))
    binid = np.where(f, np.clip(np.searchsorted(edges, r2, side="right") - 1, 0, NBIN - 1), -1)
    out["r2_bins"] = dict(edges=edges.tolist(), n_per_bin=[int((binid == b).sum()) for b in range(NBIN)],
                          rule="quintiles of in-sample r2 over all winter wheat counties with a finite gain and r")
    for nm, A, Bb in STD:
        mA, mB = mask_of(A, S, J), mask_of(Bb, S, J)
        v = standardized(d, mA, mB, binid, M, st)
        v["mean_r2_A"], v["mean_r2_B"] = float(np.nanmean(r2[mA & f])), float(np.nanmean(r2[mB & f]))
        v["floor_every_bin"] = all(GS.resolved(x["n_A"], x["n_states_A"]) and GS.resolved(x["n_B"], x["n_states_B"]) for x in v["bins"])
        out["r2_standardized"][nm] = v
    for a in ARID:
        f_ = S[f"aridity.{a}"] & np.isfinite(d) & np.isfinite(r2)
        out.setdefault("mean_r2_by_aridity", {})[a] = float(np.mean(r2[f_]))
    return out

def plants(d, M, S, st, pub):
    d1 = d.copy(); i = int(np.flatnonzero(np.isfinite(d) & S["aridity.humid"])[0]); d1[i] += 1e-9
    refused = not reproduce(d1, M, S, st, pub)["pass_"]
    J = joint_masks(S)
    v, _ = stat(d, J[("arid_semiarid", "r_negative")], M, st)
    floor_null = (not v["resolved"]) and v["n"] < GS.MIN_N
    dp = np.where(np.isfinite(d), np.where(J[("humid", "r_positive")], 0.01, 0.0), np.nan)
    c = compute(dp, M, S, st, np.where(np.isfinite(d), 0.3, np.nan) + np.linspace(0, 0.1, len(d)))["contrasts"]["humid.r_positive_minus_humid.r_negative"]
    recovered = abs(c["diff"] - 0.01) <= 1e-15 and abs(c["ci"][0] - 0.01) <= 1e-12 and abs(c["ci"][1] - 0.01) <= 1e-12
    return dict(perturbed_1e9_refused=bool(refused), arid_r_negative_floor_null=bool(floor_null), planted_contrast_recovered=bool(recovered),
                pass_=bool(refused and floor_null and recovered))

def selftest(keep=None):
    pub = published_values()
    fips, st, d, M, S, r = gains() if keep is None else keep
    rep = reproduce(d, M, S, st, pub)
    J = joint_masks(S)
    counts = {f"{a}.{s}": int((J[(a, s)] & np.isfinite(d)).sum()) for a in ARID for s in SIGN}
    expect = {"humid.r_negative": 899, "humid.r_positive": 331, "arid_semiarid.r_negative": 24, "arid_semiarid.r_positive": 360,
              "dry_subhumid.r_negative": 23, "dry_subhumid.r_positive": 135}
    pl = plants(d, M, S, st, pub)
    res = dict(reproduce=rep, counts=counts, counts_match_finding=counts == expect, plants=pl,
               pass_=bool(rep["pass_"] and counts == expect and pl["pass_"]))
    print(json.dumps(res))
    return res, (fips, st, d, M, S, r)

def run():
    st_, keep = selftest()
    assert st_["pass_"], st_
    fips, st, d, M, S, r = keep
    out = dict(crop=CROP, selftest=st_, gain_strata_sha256=sha(GS.__file__), floor=dict(min_n=GS.MIN_N, min_states=GS.MIN_STATES),
               draws=dict(n=B.N_BOOT, seed=B.SEED, kind="joint state bootstrap, union of the five crops' states"),
               permutations=dict(n=R.BENCH_N_PERM, seed_stream=f"SeedSequence({R.BENCH_SEED + 1000}).spawn(5)[{B.CROPS.index(CROP)}]"),
               **compute(d, M, S, st, r))
    R.save(out, "statistics", FN); R.log(json.dumps({k: v for k, v in out.items() if k not in ("selftest",)})[:4000])

def keys():
    d = json.load(open(os.path.join(OUT, FN))); assert d["selftest"]["pass_"]
    src, ln = f"results/statistics/{FN}", "gain_joint_strata.py:compute"
    g = ("winter wheat: permutation-calibrated gain in blocked cross-validated R2 of the 6-month ESMI 0-7 cm over the best single 1-month "
         "value of the same six months chosen inside each training fold (200 permutations), cross-county mean over ")
    lab = dict(arid_semiarid="arid and semi-arid (aridity index below 0.5)", dry_subhumid="dry sub-humid (aridity index 0.5 to 0.65)",
               humid="humid (aridity index 0.65 or above)", r_positive="whose 3-month 0-7 cm r at the evaluation month is above zero",
               r_negative="whose 3-month 0-7 cm r at the evaluation month is zero or below")
    ci_def = f"95% joint state-bootstrap interval (2,000 draws, seed {B.SEED}, the draws of the reference test)"
    k = {}
    for nm, v in d["joint"].items():
        a, s = nm.split(".")
        K = f"{P}.joint.{nm}"
        k[K + ".mean"] = dict(value=v["mean"] if v["resolved"] else None, definition=g + f"{lab[a]} counties {lab[s]}; null (n/a) below 30 counties in 5 states", n=v["n"], source=src, line=ln, unit="R2")
        k[K + ".ci"] = dict(value=v["ci"] if v["resolved"] else None, definition=ci_def + " of that mean; null below the floor", n=v["n"], source=src, line=ln, unit="R2")
        k[K + ".n_states"] = dict(value=v["n_states"], definition="states holding those counties", n=v["n"], source=src, line=ln, unit="states")
    for nm, v in d["contrasts"].items():
        k[f"{P}.joint.{nm}"] = dict(value=dict(diff=v["diff"], ci=v["ci"]) if v["resolved"] else None,
                                    definition=f"winter wheat: difference of the joint-stratum means of that gain ({nm.replace('_minus_', ' minus ').replace('.', ' ')}), with its {ci_def} on the same draws",
                                    n=None, source=src, line=ln, unit="R2")
    for nm, v in d["r2_standardized"].items():
        k[f"{P}.joint.{nm}"] = dict(value=dict(diff=v["diff"], ci=v["ci"]),
                                    definition=(f"winter wheat: {nm.split('.r2_standardized')[0].replace('_minus_', ' minus ').replace('.', ' ')} difference of that gain with the second group's mean "
                                                f"reweighted to the first group's distribution over five in-sample r2 bins (quintiles of the squared 3-month 0-7 cm county r over all "
                                                f"winter wheat counties, edges fixed before any gain was read; bin shares and means recomputed in every draw); {ci_def}; "
                                                f"{v['draws_dropped_empty_bin']} draws dropped for an empty bin"), n=None, source=src, line=ln, unit="R2")
        k[f"{P}.joint.{nm}.floor_every_bin"] = dict(value=v["floor_every_bin"], definition="whether both groups hold at least 30 counties in at least 5 states in every r2 bin of that standardized difference (bin counts in the source file)", n=None, source=src, line=ln)
    return k

if __name__ == "__main__":
    s = sys.argv[1]
    if s == "selftest":
        sys.exit(0 if selftest()[0]["pass_"] else 1)
    if s == "run":
        run()
    elif s == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            print("appended", publish_values.append(k), PUBLISHED)
    if s not in ('selftest', 'run', 'numbers'):
        print("unknown stage", s); sys.exit(1)
