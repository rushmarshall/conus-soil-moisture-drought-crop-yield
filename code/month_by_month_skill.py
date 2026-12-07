"""Month-by-month skill of the 1-month ESMI (Table S1 part (d)): blocked cross-validated R2 of the 0-7 cm ESMI in each of the
six months that the 6-month ESMI averages, one lag at a time for all counties of a crop, on the rows and five-year folds of the
6-month test (fixed_lag_r2 of duration_buildup.py, imported), with no selection inside the folds and no calibration; beside it
the 3-month ESMI and its difference from the best of its three months, on the rows of the 3-month test.
State intervals: the 2,000 joint state draws of the reference test. Year intervals (corn, soybean, winter wheat): the fifteen
five-year blocks resampled with the fitted folds kept (state_influence.py), so they are conditional on those fits. The 6-month
minus 3-month, 6-month minus best-month and 3-month minus best-month differences also carry year intervals with the trend and the
regressions refitted in every draw (kernel and rules of duration_yearblock_refit.py), on the years that hold both indices; this
resampling was added after the main results were known.
Gate before anything is written: the six monthly means, the 6-month mean and the 6-month minus best-month difference with its
interval reproduce results/duration_robustness/selection_free_real.json within 1e-12, and a month other than the best is refused;
for corn and soybean the 3-month mean and its three monthly means reproduce dur.<crop>.m3_best3 of data/printed_values.csv within
1e-12, and the same months in another order are refused; with every block drawn once the refit reproduces the corn and soybean
differences within 1e-9, and a resampled draw is refused.
Usage: month_by_month_skill.py selftest | run | numbers [--publish]      (after selection_free_gain.py run)
Writes results/duration_robustness/month_by_month_skill.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json, os, sys
import duration_robustness as H
import duration_buildup as DB
import duration_yearblock_refit as R
import selection_free_gain as F
from paths import published_values
from duration_robustness import B, Y, np

TOL = 1e-12
FN = "month_by_month_skill.json"
YEAR_CROPS = ("corn", "soybean", "winter_wheat")


def refit(Yld, A, C, W):
    """Mean skill difference of two fixed indices at unit weights, and its year intervals with every fold refitted in each draw."""
    xs, ys, _ = R.sums(Yld, A, np.stack([C] * 6)); ys = {k: v[None] for k, v in ys.items()}   # six equal candidates: no choice of month
    def one(m):
        o = R.kernel_all(m, xs, ys); e = (o[0] - o[1])[0]
        return R.cmean(e), R.cmean(np.where(xs["n"] @ np.asarray(m, float) >= R.MIN_YIELD_YEARS, e, np.nan))
    D = np.array([one(m) for m in W])
    return dict(unit=one(np.ones(R.NB))[0], first=float(D[0, 0]), ci=B.ci95(D[:, 0]), ci_county40=B.ci95(D[:, 1]))


def main(write):
    cs = F.load()
    ref = json.load(open(os.path.join(F.OUT, F.FN)))["crops"]; pub = published_values()
    U, cnt = B.draws(set(cs.FIPS // 1000)); W = Y.block_draws(); out, gated3 = {}, []
    for c in B.CROPS:
        d = H.DATA[c]; Mw = B.mult(U, cnt, d["fips"] // 1000); X, Lg, _ = H.inputs(c, "record")
        r6, rj = DB.fixed_lag_r2(d["A"]["Yield"], X, Lg); B.LAGS = 6
        est = lambda v: dict(mean=float(np.nanmean(v)), ci=B.ci95(B.bmean(v, Mw)), n=int(np.isfinite(v).sum()))
        j, r = ref[c]["national_lag"], ref[c]
        same = lambda e: B.close([e["mean"]] + list(e["ci"]), [r["national"]["mean"]] + r["national"]["ci"], TOL)[0]
        g = est(r6 - rj[j])
        assert same(g) and not same(est(r6 - rj[(j + 1) % 6])), c
        assert B.close([float(np.nanmean(r6))] + np.nanmean(rj, 1).tolist(), [r["r6_mean"]] + r["fixed_lag_r2_means"], TOL)[0], c
        out[c] = dict(best_lag=j, six_months=est(r6), lag=[est(v) for v in rj], lag1_minus_lag0=est(rj[1] - rj[0]), six_minus_best=g)
        X3, L3, _ = H.inputs(c, "m3_best3"); r3, r3j = DB.fixed_lag_r2(d["A"]["Yield"], X3, L3); B.LAGS = 6
        j3 = int(np.nanargmax(np.nanmean(r3j, 1)))
        k3 = f"dur.{c}.m3_best3"
        if k3 + ".r2_avg_rows.mean" in pub:   # published for corn and soybean
            got, want = [float(np.nanmean(r3))] + np.nanmean(r3j, 1).tolist(), [pub[k3 + ".r2_avg_rows.mean"]["value"]] + pub[k3 + ".fixed_lag_r2.means"]["value"]
            assert B.close(got, want, TOL)[0] and not B.close(got[:1] + got[2:] + got[1:2], want, TOL)[0], (c, got, want)
            gated3.append(c)
        out[c].update(best_lag_of_three=j3, three_months=est(r3), three_minus_best=est(r3 - r3j[j3]), six_minus_three=est(r6 - r3))
        if c in YEAR_CROPS:
            B.LAGS = 1; q3 = Y.comparator_blocks(d["A"]["Yield"], X3, L3[[j3] + [i for i in range(3) if i != j3]])
            y3 = np.nanmean(Y.r2_of(*q3["m6"], W), 1) - np.nanmean(Y.r2_of(*q3["comp"], W), 1)   # "m6" holds the averaged index passed in, here 3 months
            S = []
            for k in range(6):
                B.LAGS = 1   # the comparator of comparator_blocks is then the first month of the stack
                q = Y.comparator_blocks(d["A"]["Yield"], X, Lg[[k] + [i for i in range(6) if i != k]])
                S.append(np.nanmean(Y.r2_of(*q["comp"], W), 1))
            B.LAGS = 6
            out[c]["yearblock"] = dict(lag=[B.ci95(s) for s in S], lag1_minus_lag0=B.ci95(S[1] - S[0]), three_minus_best=B.ci95(y3))
            rf = dict(six_minus_three=refit(d["A"]["Yield"], X, X3, W), six_minus_best=refit(d["A"]["Yield"], X, Lg[j], W), three_minus_best=refit(d["A"]["Yield"], X3, L3[j3], W))
            if c != "winter_wheat":   # its six and three months are paired on the years that hold both, fewer than either holds alone
                assert all(abs(v["unit"] - out[c][k]["mean"]) < 1e-9 < abs(v["first"] - out[c][k]["mean"]) for k, v in rf.items()), (c, rf)
            out[c]["yearblock_refit"] = rf
        B.log(f"{c}: 6 months {out[c]['six_months']['mean']:.3f}; months 0 to 5 before evaluation " + " ".join(f"{e['mean']:.3f}" for e in out[c]["lag"]))
    assert gated3 == ["corn", "soybean"], gated3
    if write:
        with open(os.path.join(F.OUT, FN), "w") as f:
            json.dump(B.jsonable(dict(selftest=dict(pass_=True), crops=out)), f, indent=1)
    print("gate pass: selection_free_real.json and the 3-month means of", gated3, "reproduced within", TOL)


def keys():
    d = json.load(open(os.path.join(F.OUT, FN))); assert d["selftest"]["pass_"]
    src, ln = f"results/duration_robustness/{FN}", "month_by_month_skill.py:main"
    sb = f"95% joint state-bootstrap interval (2,000 draws, seed {B.SEED}, the draws of the reference test) of that mean"
    yb = "95% interval of that mean over resampled five-year blocks with the fitted folds kept (conditional on the fits)"
    k = {}
    for c, v in d["crops"].items():
        cc, P = c.replace("_", " "), f"monthskill.{c}.l0_7"
        rows = [(f"{P}.lag{i}.cvr2", e, f"{cc}: cross-county mean of the blocked cross-validated R2 (five-year folds) of the 1-month ESMI 0-7 cm read {i} months before the evaluation month, one lag for all counties, no selection in the folds and no calibration",
                 v.get("yearblock", {}).get("lag", [None] * 6)[i]) for i, e in enumerate(v["lag"])]
        rows.append((f"{P}.lag1_minus_lag0", v["lag1_minus_lag0"], f"{cc}: that skill one month before the evaluation month minus that in the evaluation month, per county, cross-county mean", v.get("yearblock", {}).get("lag1_minus_lag0")))
        rows.append((f"{P}.m6.cvr2", v["six_months"], f"{cc}: cross-county mean of the blocked cross-validated R2 of the 6-month ESMI 0-7 cm at the evaluation month, on the same rows and folds", None))
        rows.append((f"{P}.m3.cvr2", v["three_months"], f"{cc}: cross-county mean of the blocked cross-validated R2 of the 3-month ESMI 0-7 cm at the evaluation month, on the rows and folds of the 3-month test", None))
        rows.append((f"{P}.m3_minus_best", v["three_minus_best"], f"{cc}: that 3-month skill minus the skill of the 1-month ESMI {v['best_lag_of_three']} months before the evaluation month, the best of the three months it averages, one choice for all counties, per county, cross-county mean", v.get("yearblock", {}).get("three_minus_best")))
        if "yearblock_refit" in v:
            rows.append((f"{P}.m6_minus_m3", v["six_minus_three"], f"{cc}: that 6-month skill minus that 3-month skill, per county, cross-county mean", None))
            for nm, kk in (("m6_minus_m3", "six_minus_three"), ("m6_minus_best", "six_minus_best"), ("m3_minus_best", "three_minus_best")):
                for q, rule in (("ci", "weighted training floor"), ("ci_county40", "counties holding 40 or more resampled years")):
                    k[f"{P}.{nm}.yearblock_refit.{q}"] = dict(value=v["yearblock_refit"][kk][q], n=v[kk]["n"], source=src, line=ln, unit="R2",
                        definition=f"{cc}: 95% interval of the {kk.replace('_', ' ')} (month common to all counties) skill difference over 2,000 draws of the fifteen five-year blocks, trend and regressions refitted in every draw; {rule}")
        for K, e, what, y in rows:
            k[K + ".mean"] = dict(value=e["mean"], definition=what, n=e["n"], source=src, line=ln, unit="R2")
            k[K + ".ci"] = dict(value=e["ci"], definition=sb, n=e["n"], source=src, line=ln, unit="R2")
            if y is not None:
                k[K + ".ci_yearblock"] = dict(value=y, definition=yb, n=e["n"], source=src, line=ln, unit="R2")
    return k


if __name__ == "__main__":
    s = sys.argv[1] if len(sys.argv) > 1 else ""
    if s in ("selftest", "run"):
        main(s == "run")
    elif s == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()})); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            print("appended", publish_values.append(k))
    else:
        sys.exit(f"unknown stage {s!r}")
