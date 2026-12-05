"""Few-cluster intervals of the winter wheat calibrated six-month gain in the three aridity strata.

The per-county gains are the reference-test gains of winter wheat rebuilt and gated by gain_s1b_rows.py
(row 'reference'); the strata are those of gain_strata.strata (aridity index classes arid/semi-arid < 0.5, dry sub-humid
0.5-0.65, humid >= 0.65), each gated on its published counties, states, mean and 95% joint state-bootstrap interval (2,000
draws, seed 20261116; 1e-12). For each stratum, with states as clusters and every county weighted equally, the machinery of
gain_few_clusters.py (imported, unchanged): wild cluster bootstrap (restricted, CR1 t, test inversion at 5%) with Rademacher
weights over all 2^G sign vectors (G <= 16; 2^14 = 16,384 for the arid stratum) and with Webb six-point weights (9,999 draws,
seed 20261204, generator seeded as gain_few_clusters.analyse seeds the strata), and the delete-one-state jackknife with t on
G - 1. Selftest (writes nothing): the three strata reproduce their published values; plants refused: a 1e-9 shift of every
county of the arid stratum fails the published gate, and the arid stratum centred on its own mean (a planted null) gives
p = 1 under both weight sets; the Rademacher set of the arid stratum is the full 2^G enumeration.
Usage: gain_few_clusters_ww.py selftest | run | numbers [--publish]
Writes results/statistics/gain_few_clusters_ww.json.
"""
import os as _os, sys as _sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import PUBLISHED, published_values
import json, os, sys
import numpy as np
import gain_few_clusters as GF
from gain_few_clusters import GR, GS, B

FN = "gain_few_clusters_ww.json"
C = "winter_wheat"
CLS = ("aridity.arid_semiarid", "aridity.dry_subhumid", "aridity.humid")
P = f"accum.{C}.l0_7.gain_m6_vs_benchmark"
TOL = 1e-12

def strata():
    pub = published_values(); U, cnt = GR.state_draws()
    r, _, _ = GR.load(C); st = r["fips"] // 1000; M = B.mult(U, cnt, st); S = GS.strata(C, r["fips"])
    rows = {}
    for nm in CLS:
        dm = np.where(S[nm], r["record"], np.nan); f = np.isfinite(dm); g, Wg, _ = GF.clusters(dm, np.ones_like(dm), st)
        ci = B.ci95(B.bmean(dm, M)); mean = float(np.mean(dm[f]))
        dev = float(np.max(np.abs(np.subtract([mean] + ci, [pub[f"{P}.{nm}.mean"]["value"]] + pub[f"{P}.{nm}.ci"]["value"]))))
        gate = dict(n=int(f.sum()) == pub[f"{P}.{nm}.mean"]["n"], n_states=int(len(g)) == pub[f"{P}.{nm}.n_states"]["value"],
                    max_abs_dev=dev, pass_=bool(dev <= TOL and int(f.sum()) == pub[f"{P}.{nm}.mean"]["n"]
                                               and int(len(g)) == pub[f"{P}.{nm}.n_states"]["value"]))
        rows[nm] = dict(d=dm, mean=mean, ci=ci, n=int(f.sum()), G=int(len(g)), kish=GF.kish(Wg), gate=gate,
                        rng=[GF.WEBB_SEED, B.CROPS.index(C), 50 + list(S).index(nm)])
    return rows, st, M, pub

def selftest():
    rows, st, M, pub = strata(); a = rows["aridity.arid_semiarid"]; d = a["d"]
    s = B.bmean(d + 1e-9, M)
    shifted = float(np.max(np.abs(np.subtract([float(np.nanmean(d + 1e-9))] + B.ci95(s), [pub[f"{P}.aridity.arid_semiarid.mean"]["value"]] + pub[f"{P}.aridity.arid_semiarid.ci"]["value"]))))
    nul = GF.few(d - a["mean"], np.ones_like(d), st, np.random.default_rng(1))
    _, rad = GF.weight_sets(a["G"], np.random.default_rng(1))
    res = dict(rows={k: v["gate"] for k, v in rows.items()}, plant_1e9_refused=bool(shifted > TOL),
               null_p_zero=dict(webb=nul["wild_webb"]["p_zero"], rademacher=nul["wild_rademacher"]["p_zero"]),
               arid_G=a["G"], rademacher_vectors=int(len(rad)), rademacher_full_enumeration=bool(len(rad) == 2 ** a["G"] and len(np.unique(rad, axis=0)) == 2 ** a["G"]))
    res["pass_"] = bool(all(v["pass_"] for v in res["rows"].values()) and res["plant_1e9_refused"] and res["rademacher_full_enumeration"]
                        and nul["wild_webb"]["p_zero"] == 1.0 and nul["wild_rademacher"]["p_zero"] == 1.0)
    print(json.dumps(res)); return res

def run():
    st_ = selftest(); assert st_["pass_"], st_
    rows, st, M, _ = strata(); out = {}
    for nm, e in rows.items():
        o = dict(n_counties=e["n"], n_states=e["G"], kish_states=e["kish"], mean=e["mean"], ci_state_bootstrap=e["ci"],
                 reading_state_bootstrap=GF.reading(e["ci"]), resolved=GS.resolved(e["n"], e["G"]), webb_seed=e["rng"])
        o.update(GF.few(e["d"], np.ones_like(e["d"]), st, np.random.default_rng(e["rng"])))
        o["reading_few_cluster"] = {k: GF.reading(o[k]["ci"]) for k in ("wild_webb", "wild_rademacher", "jackknife_t")}
        out[nm] = o
        B.log(f"{nm}: n {e['n']} G {e['G']} kish {e['kish']:.2f} mean {e['mean']:.4f} SB {e['ci']} rad {o['wild_rademacher']} "
              f"webb {o['wild_webb']} jack {o['jackknife_t']}")
    json.dump(B.jsonable(dict(selftest=st_, wild=dict(webb_draws=GF.WEBB_N, seed=GF.WEBB_SEED, rademacher="all 2^G vectors when G <= 16"),
                              crop=C, strata=out)), open(os.path.join(GF.OUT, FN), "w"), indent=1)

def keys():
    d = json.load(open(os.path.join(GF.OUT, FN))); assert d["selftest"]["pass_"]
    k = {}
    for nm, e in d["strata"].items():
        k[f"fewcl.{C}.stratum.{nm}.few_cluster"] = dict(
            value=dict(n_counties=e["n_counties"], n_states=e["n_states"], kish_states=e["kish_states"], mean=e["mean"],
                       ci_state_bootstrap=e["ci_state_bootstrap"], wild_rademacher=e["wild_rademacher"], wild_webb=e["wild_webb"],
                       jackknife_t=e["jackknife_t"]["ci"], reading_few_cluster=e["reading_few_cluster"]),
            definition=(f"winter wheat, the {nm.replace('.', ' ')} stratum of gain_strata.py (calibrated six-month gain, reference test, counties "
                        "weighted equally): counties, states, Kish effective states, mean and 95% joint state-bootstrap interval as published "
                        "(2,000 draws, seed 20261116, reproduced within 1e-12); few-cluster intervals with states as clusters: wild cluster "
                        "bootstrap (restricted, CR1 t, test inversion at 5%) with Rademacher weights over all 2^G sign vectors and with Webb "
                        f"six-point weights ({GF.WEBB_N} draws, seed {GF.WEBB_SEED}), each with its p-value at zero, and the delete-one-state "
                        "jackknife interval (t on G - 1 degrees of freedom)"),
            n=e["n_counties"], source=f"results/statistics/{FN}", line="gain_few_clusters_ww.py:run")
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
