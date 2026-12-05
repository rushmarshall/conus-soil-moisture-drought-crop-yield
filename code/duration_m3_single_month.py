
"""Single-month planted signals at the 3-month test (3-month ESMI against the best of its three 1-month values) at signal
shares 0.10 and 0.20, read against the observed corn and soybean 3-month gains (dur.<crop>.m3_best3.*).

Uses duration_buildup_lag.py (setup, plant, summarise, keys_from, publish) and through it duration_buildup.py,
duration_robustness_extra.py and duration_robustness.py. Corn counties, real 0-7 cm ESMI, synthetic yields, 200 permutations,
2,000 corn-state bootstrap draws (seed 20261116). Single-month arm at lag k (k = 0, 1, 2): the spring arm's noise draw and
permutation stream (as duration_robustness_extra.py); even arm (mean of the three lags, a 3-month build-up): the even arm's.
Gate: the published share-0.05 single-month arms (dur.m3plant.spring_lag{0,1,2}.mean, .ci) and the share-0.10 2-month
build-up (dur.m3plant_s0p10.build2_lag0.mean, .ci, .selection_free.mean, .bias.mean) reproduce within 1e-9; plant: the
lag-1 single-month arm rebuilt on the even arm's noise draw must be refused.
Observed signal strength: cvR2 of the 3-month index and of each 1-month lag held fixed, cross-county mean, on the rows
the comparator uses, for corn and soybean (real yields), beside the same quantities of every plant.
Usage: duration_m3_single_month.py selftest|run DATA_DIR ; duration_m3_single_month.py keys [--publish]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import duration_buildup_lag as A
from duration_buildup_lag import H, HB, B, np

NEW_SHARES = (0.10, 0.20)
ARMS = {f"spring_lag{k}": ((k,), "spring") for k in range(3)} | {"even": ((0, 1, 2), "even")}
PLANT = (0.05, "spring_lag1", "even")
CROPS = ("corn", "soybean")
TOL = 1e-9

OUT = A.OUT

def run(data_dir, with_new):
    t0 = time.time(); S = A.setup(data_dir)
    ks = [(0.05, f"spring_lag{k}", "spring", "3") for k in range(3)] + [(0.10, "build2_lag0", "even", "3"), PLANT + ("3",)]
    if with_new:
        ks += [(sh, a, ARMS[a][1], "3") for sh in NEW_SHARES for a in ARMS]
    for k in ks:
        lags = ARMS[k[1]][0] if k[1] in ARMS else (0, 1)
        A.plant(S, k, 3, lags, k[2], k[0])
    B.log(f"{len(ks)} arms on {A.WORKERS} workers")
    P = A.run_pool(ks, "m3single")
    L = B.ledger(); g = {}
    for k in range(3):
        s = A.summarise(P[(0.05, f"spring_lag{k}", "spring", "3")], S["Mc"], (k,))
        pre = f"dur.m3plant.spring_lag{k}"
        g[f"s0p05.spring_lag{k}"] = B.close([s["mean"]] + s["ci"], [L[pre + ".mean"]["value"]] + L[pre + ".ci"]["value"], TOL)
    s = A.summarise(P[(0.10, "build2_lag0", "even", "3")], S["Mc"], (0, 1))
    g["s0p10.build2_lag0"] = B.close(A.flat(s), A.published(L, "dur.m3plant_s0p10.build2_lag0"), TOL)
    s = A.summarise(P[PLANT + ("3",)], S["Mc"], (1,))
    pl = B.close([s["mean"]] + s["ci"], [L["dur.m3plant.spring_lag1.mean"]["value"]] + L["dur.m3plant.spring_lag1.ci"]["value"], TOL)
    g["plant_wrong_stream_refused"] = (not pl[0], pl[1])
    g = {k: dict(pass_=bool(v[0]), max_abs_diff=v[1]) for k, v in g.items()}
    ok = all(v["pass_"] for v in g.values())
    B.log(json.dumps(g))
    if not with_new:
        print(json.dumps(dict(selftest_pass=ok, gates=g))); return ok
    assert ok, "reproduction gate failed or the plant was not refused: nothing written"

    obs = {}
    for c in CROPS:
        X3, L3, _ = H.inputs(c, "m3_best3")
        r6, rj = HB.fixed_lag_r2(H.DATA[c]["A"]["Yield"], X3, L3)
        obs[c] = dict(r2_avg_mean=float(np.nanmean(r6)), fixed_lag_r2_means=[float(np.nanmean(x)) for x in rj],
                      n=int(np.isfinite(r6).sum()), ledger_cvr2_m03=L[f"cv.esmi.{c}.l0_7.m03.eval.cvr2_block"]["value"],
                      gain=dict(mean=L[f"dur.{c}.m3_best3.mean"]["value"], ci=L[f"dur.{c}.m3_best3.ci"]["value"]))
    arms = {sh: {} for sh in (0.05,) + NEW_SHARES}
    for k in range(3):
        arms[0.05][f"spring_lag{k}"] = A.summarise(P[(0.05, f"spring_lag{k}", "spring", "3")], S["Mc"], (k,))
    for sh in NEW_SHARES:
        for a, (lags, st) in ARMS.items():
            arms[sh][a] = A.summarise(P[(sh, a, st, "3")], S["Mc"], lags)
    read = {c: {} for c in CROPS}
    for c in CROPS:
        lo, hi = obs[c]["gain"]["ci"]
        for sh, aa in arms.items():
            for a, p in aa.items():
                if a.startswith("spring"):
                    read[c][f"{A.TAG[sh] or '_s0p05'}.{a}"] = dict(excluded=bool(not lo <= p["mean"] <= hi),
                                                                  disjoint=bool(p["ci"][1] < lo or p["ci"][0] > hi))
    for sh in NEW_SHARES:
        out = dict(item="single-month plants at the 3-month test", share=sh, inputs_sha256=S["sha"], gates=g,
                   plant6_reproduced=ok, resolution_limit_months=None, plants={"3": arms[sh]},
                   share005_single_month=arms[0.05], observed=obs, reading=read, seconds=dict(total=time.time() - t0, workers=A.WORKERS))
        with open(os.path.join(OUT, f"duration_m3_single_month{A.TAG[sh]}.json"), "w") as fh:
            json.dump(B.jsonable(out), fh, indent=1)
    B.log(json.dumps(dict(observed={c: (round(o["r2_avg_mean"], 4), [round(x, 4) for x in o["fixed_lag_r2_means"]]) for c, o in obs.items()},
                          arms={f"{sh}/{a}": (round(p["mean"], 4), [round(x, 4) for x in p["ci"]], p["side"], round(p["r2_avg_mean"], 4),
                                              [round(x, 4) for x in p["fixed_lag_r2_means"]]) for sh, aa in arms.items() for a, p in aa.items()},
                          reading=read)))
    return ok

def keys():
    k = A.keys_from("duration_m3_single_month", "duration_m3_single_month.py", "", {("3", a) for a in ARMS})
    e = json.load(open(os.path.join(OUT, "duration_m3_single_month_s0p10.json")))
    src = A.REL + "duration_m3_single_month_s0p10.json"; line = "duration_m3_single_month.py:run"
    suf = A.SUFFIX.format(script="duration_m3_single_month.py", ids="")
    obs_suf = ("; observed yields and the real 0-7 cm ESMI (no synthetic draws, no permutations); duration_buildup.fixed_lag_r2 on the "
               "inputs of duration_robustness.inputs(<crop>, 'm3_best3'); computed by duration_m3_single_month.py")
    def put(key, value, definition, n, unit, real=False, source=None):
        k[key] = dict(value=value, definition=definition + (obs_suf if real else suf), n=n, source=source or src, line=line, unit=unit)
    rows = "cross-county mean over the corn counties, on the rows the duration comparator uses (index and all three lags finite), blocked cross-validated"
    for sh in (0.05,) + NEW_SHARES:
        fn = f"duration_m3_single_month{A.TAG[sh] or '_s0p10'}.json"; f = json.load(open(os.path.join(OUT, fn)))
        aa = f["share005_single_month"] if sh == 0.05 else f["plants"]["3"]
        for a, p in aa.items():
            what = f"planted control at the 3-month test, share {sh:.2f} on " + ("the mean of the three lags" if a == "even" else f"lag {a[-1]}")
            put(f"dur.m3plant{A.TAG[sh]}.{a}.r2_avg.mean", p["r2_avg_mean"], f"{what}: {rows} R2 of the 3-month ESMI 0-7 cm", p["n"], "R2", source=A.REL + fn)
            put(f"dur.m3plant{A.TAG[sh]}.{a}.fixed_lag_r2.means", p["fixed_lag_r2_means"], f"{what}: {rows} R2 of the 1-month ESMI 0-7 cm at lags 0, 1 and 2 held fixed", p["n"], "R2", source=A.REL + fn)
    for c, o in e["observed"].items():
        put(f"dur.{c}.m3_best3.r2_avg_rows.mean", o["r2_avg_mean"], f"{c}: real yields, {rows.replace('corn counties', c + ' counties')} R2 of the 3-month ESMI 0-7 cm at the evaluation month", o["n"], "R2", real=True)
        put(f"dur.{c}.m3_best3.fixed_lag_r2.means", o["fixed_lag_r2_means"], f"{c}: real yields, {rows.replace('corn counties', c + ' counties')} R2 of the 1-month ESMI 0-7 cm at lags 0, 1 and 2 held fixed", o["n"], "R2", real=True)
        exc = {s: [a for a, r in e["reading"][c].items() if r["excluded"] and a.startswith(s + ".")] for s in ("_s0p05", "_s0p10", "_s0p20")}
        put(f"dur.{c}.m3_best3.single_month_plants_excluded", {s[1:]: sorted(int(a[-1]) for a in v) for s, v in exc.items()},
            f"{c}: lags k (0, 1, 2) of the corn-county single-month planted controls at the 3-month test whose mean calibrated gain lies outside "
            f"dur.{c}.m3_best3.ci, by signal share (s0p05 from dur.m3plant.spring_lag<k>, s0p10 and s0p20 from dur.m3plant_s0p10/_s0p20.spring_lag<k>)", None, "lags")
    return k

if __name__ == "__main__":
    st = sys.argv[1]
    if st in ("selftest", "run"):
        sys.exit(0 if run(sys.argv[2], st == "run") else 1)
    if st == "keys":
        A.publish(keys(), "--publish" in sys.argv)
