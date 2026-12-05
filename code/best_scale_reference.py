"""Shares of counties by best accumulation period (1, 3 or 6 months, or none above zero) against a no-association reference.

Observed: per county, the blocked cross-validated R2 of the 0-7 cm ESMI at 1, 3 and 6 months at the evaluation month
(county_statistics.cv_simple, as in stage_cv); the best period is the one with the largest R2 if it is above zero, else
none (figure_derived_values.best_time_scale). Gate: the observed counts equal the printed best_time_scale.<crop>.all.*.n
of data/results/figure_derived_values.json. Reference: 200 within-county permutations of the yield anomaly about the
yield trend (skill_benchmark.permute_anomaly), the same permutation for the three periods in a draw so that their
correlation is kept; each draw gives the shares a county set with no association would show.
Usage: best_scale_reference.py run | numbers [--publish]
Writes results/statistics/best_scale_reference.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, PUBLISHED  # noqa: E402
import json, os, sys
import multiprocessing as mp
import numpy as np
import county_statistics as B
import skill_benchmark as R

TS = ("m01", "m03", "m06")
CLS = TS + ("none",)
N_PERM, SEED = 200, 20261116 + 1300
FDV = os.path.join(ROOT, "data", "results", "figure_derived_values.json")
_D = {}


def best(Yld, Xs):
    a = np.stack([B.cv_simple(Yld, X, "block")[0] for X in Xs], 1)
    with np.errstate(invalid="ignore"):
        mx = np.nanmax(np.where(np.isfinite(a), a, -np.inf), 1)
    k = np.argmax(np.where(np.isfinite(a), a, -np.inf), 1)
    return np.where(mx > 0, k, 3)   # 3 = none (as fdv: a county whose R2 are all missing or at most zero is none)


def counts(b):
    return np.bincount(b, minlength=4)


def _crop(c):
    Y, tr, Xs, ss = _D[c]
    obs = counts(best(Y, Xs))
    P = np.stack([counts(best(R.permute_anomaly(Y, tr, np.random.default_rng(s)), Xs)) for s in ss.spawn(N_PERM)])
    return c, obs, P


def run():
    panel = B.load_panel()
    seeds = dict(zip(B.CROPS, np.random.SeedSequence(SEED).spawn(len(B.CROPS))))
    for c in B.CROPS:
        fips, st, A = B.crop_arrays(panel, c, ["Yield", "yield_trend"] + [f"{B.INDEX}_swvl1_{t}__eval" for t in TS])
        _D[c] = (A["Yield"], A["yield_trend"], [A[f"{B.INDEX}_swvl1_{t}__eval"] for t in TS], seeds[c])
    with mp.get_context("fork").Pool(len(B.CROPS)) as pool:
        res = {c: (o, P) for c, o, P in pool.imap_unordered(_crop, B.CROPS)}
    fdv = json.load(open(FDV))["values"]
    v = lambda k: fdv[k]["value"] if isinstance(fdv[k], dict) else fdv[k]
    out = dict(item="best accumulation period against a permutation reference", n_perm=N_PERM, seed=SEED, gate={}, crops={})
    for c in B.CROPS:
        o, P = res[c]; n = int(o.sum())
        printed = [v(f"best_time_scale.{c}.all.{t}.n") for t in CLS]
        out["gate"][c] = dict(pass_=bool(list(map(int, o)) == list(map(int, printed))), observed=o.tolist(), printed=printed)
        S = 100 * P / n
        out["crops"][c] = {t: dict(observed_share=float(100 * o[i] / n), expected_share=float(S[:, i].mean()),
                                   reference_95=[float(np.percentile(S[:, i], 2.5)), float(np.percentile(S[:, i], 97.5))],
                                   share_of_draws_at_or_above_observed=float(np.mean(P[:, i] >= o[i])), n=n)
                           for i, t in enumerate(CLS)}
        R.log(f"{c}: {json.dumps(out['crops'][c])}")
    out["pass_"] = all(g["pass_"] for g in out["gate"].values())
    assert out["pass_"], out["gate"]
    R.save(out, "statistics", "best_scale_reference.json")


def keys():
    d = json.load(open(os.path.join(B.RES, "statistics", "best_scale_reference.json"))); assert d["pass_"]
    src, ln = "results/statistics/best_scale_reference.json", "best_scale_reference.py:run"
    k = {}
    for c, r in d["crops"].items():
        for t, x in r.items():
            w = f"{c.replace('_', ' ')}: share of counties " + (f"best read at {t}" if t != "none" else "with no period above zero")
            P = f"best_time_scale.{c}.all.{t}.reference"
            k[P + ".expected_share"] = dict(value=x["expected_share"], definition=w + ", mean over 200 within-county permutations of the yield anomaly (no association)", n=x["n"], source=src, line=ln, unit="percent")
            k[P + ".range95"] = dict(value=x["reference_95"], definition="2.5th and 97.5th percentiles of that share over the permutations", n=x["n"], source=src, line=ln, unit="percent")
            k[P + ".p_at_or_above"] = dict(value=x["share_of_draws_at_or_above_observed"], definition="share of permutations whose count is at or above the observed count", n=x["n"], source=src, line=ln, unit="share")
    return k


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    elif sys.argv[1] == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            publish_values.append(k); print("appended", len(k), PUBLISHED)
