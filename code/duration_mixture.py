
"""Mixture plants on the corn counties and the build-up arms on the soybean counties, for the calibrated six-month gain.

Uses duration_robustness.py (load, inputs, calibrated), duration_robustness_extra.py (synth, the constants and draw order of
the planted controls) and duration_buildup.py (ARMS, side, bias_side, fixed_lag_r2). Same design as duration_buildup.py:
real 0-7 cm index, synthetic yields trend + sd x (sqrt(0.05) z + sqrt(0.95) e), 200 permutations, state bootstrap of the
crop's own states (2,000 draws).
  (a) corn mixtures on the even arm's noise draw and permutation stream: a build-up (the even mean of lags 0-3, or of
      lags 0-5) in a random 25% or 50% of counties (the 25% set nested in the 50% set, MIX_SEED), a single-month signal
      on lag 0 in the rest. The calibrated gain is per county, so on one stream a mixture is the county-wise
      recombination of its two pure arms; that is gated with array_equal before any mixture value is read.
  (b) soybean counties, every arm of duration_buildup.ARMS, with a soybean stream built as the corn one (noise, spring and
      even drawn in that order from one generator; permutation streams its three children) on the crop-indexed root
      SeedSequence([M63_SEED, 1]) (1 = CROPS.index("soybean")), so it shares no draw with the corn stream.
  (c) the signed pattern of the corn ridge loadings (lag.corn.l0_7.loading_signs + + + + - -): signal = (L0 + L1 + L2
      + L3 - L4 - L5) / 6, a four-month build-up ending at the evaluation month preceded by two months of opposite sign,
      in all corn counties and as the build-up part of the 25% and 50% mixtures.
Gates (values read only when all pass): corn build4_lag0 and single_lag0 reproduce the published dur.m6plant keys and
the even arm reproduces results/statistics/bench_plants.json (1e-9); every mixture equals the recombination of its pure arms.
Usage: duration_mixture.py selftest DATA_DIR | run DATA_DIR | numbers [--publish]
Writes results/duration_robustness/duration_mixture.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import duration_robustness as H
import duration_robustness_extra as E
import duration_buildup as BU
from duration_robustness import B, Y, np, mp

SHARE = E.BENCH_SHARE
MIX_SEED, MIX_SHARES = 20261204, (0.25, 0.50)
SIGNED = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0]) / 6
SOY_ROOT = (E.BENCH_SEED, 1)
TOL, PLANT_SHIFT = 1e-9, 1e-8
WORKERS = 3

OUT = os.path.join(RESULTS, "duration_robustness", "duration_mixture.json")
SRC = "results/duration_robustness/duration_mixture.json"
LINE = "duration_mixture.py:run"
PLANTS = {}

def job(key):
    t0 = time.time()
    crop, Ys, X, Lg, ss = PLANTS[key]
    ss = np.random.SeedSequence(ss.entropy, spawn_key=ss.spawn_key)
    o = H.calibrated(Ys, H.DATA[crop]["A"]["yield_trend"], X, Lg, ss)
    r6, rj = BU.fixed_lag_r2(Ys, X, Lg)
    return key, dict(d=o["d"], raw_gain_mean=o["raw_gain_mean"], perm_gain_mean=o["perm_gain_mean"], r6=r6, rj=rj,
                     seconds=time.time() - t0)

def summary(o, Mc, lags=None):
    d = o["d"]; f = np.isfinite(d)
    jbest = int(np.nanargmax(np.nanmean(o["rj"], 1)))
    sf = o["r6"] - o["rj"][jbest]; bias = d - sf; fb = np.isfinite(bias)
    ci = B.ci95(B.bmean(d, Mc))
    s = dict(signal_lags=lags, mean=float(np.mean(d[f])), ci=ci, n=int(f.sum()), side=BU.side(ci),
             raw_gain_mean=o["raw_gain_mean"], perm_gain_mean=o["perm_gain_mean"],
             fixed_lag=jbest, fixed_lag_r2_means=[float(np.nanmean(x)) for x in o["rj"]], r2_avg_mean=float(np.nanmean(o["r6"])),
             selection_free_mean=float(np.nanmean(sf)), selection_free_ci=B.ci95(B.bmean(sf, Mc)),
             bias_mean=float(np.mean(bias[fb])), bias_ci=B.ci95(B.bmean(bias, Mc)), n_bias=int(fb.sum()))
    s["bias_side"] = BU.bias_side(s["bias_ci"])
    return s

def streams(A, rng):
    st = {}
    for a in E.ARMS6:
        st[a] = rng.bit_generator.state
        rng.standard_normal(A["Yield"].shape)
    return st

def ys(A, state, signal, share):
    r = np.random.default_rng(); r.bit_generator.state = state
    return E.synth(A["Yield"], A["yield_trend"], A["yield_anomaly"], signal, share, r)[0]

def published_gate(s, name, L, shift=0.0):
    p = f"dur.m6plant.{name}"
    return B.close([s["mean"] + shift] + s["ci"] + [s["selection_free_mean"], s["bias_mean"]],
                   [L[p + ".mean"]["value"]] + L[p + ".ci"]["value"] + [L[p + ".selection_free.mean"]["value"], L[p + ".bias.mean"]["value"]], TOL)

def setup():
    import pandas as pd
    B.SCR = sys.argv[2]
    sha = B.check_inputs(("county_panel_r2.parquet", "county_index_monthly_r2.parquet"))
    cs = B.county_set(); cm = pd.read_csv(f"{B.R2}/panel/crop_month_by_county.csv")
    H.load(cs, cm)
    return sha

def mc(crop):
    f = H.DATA[crop]["fips"]; U, cnt = B.draws(set(f // 1000)); return B.mult(U, cnt, f // 1000)

def selftest():
    setup(); L = B.ledger(); A = H.DATA["corn"]["A"]
    X6, L6, _ = H.inputs("corn", "record")
    st = streams(A, np.random.default_rng(E.BENCH_SEED)); ps = dict(zip(E.ARMS6, np.random.SeedSequence(E.BENCH_SEED).spawn(3)))
    PLANTS["b4"] = ("corn", ys(A, st["even"], np.mean(L6[[0, 1, 2, 3]], 0), SHARE), X6, L6, ps["even"])
    _, o = job("b4"); s = summary(o, mc("corn"), [0, 1, 2, 3])
    g, gp = published_gate(s, "build4_lag0", L), published_gate(s, "build4_lag0", L, PLANT_SHIFT)
    out = dict(reproduced=bool(g[0]), max_abs_diff=g[1], mean=s["mean"], published=L["dur.m6plant.build4_lag0.mean"]["value"],
               plant_shift=PLANT_SHIFT, plant_refused=not gp[0], plant_max_abs_diff=gp[1])
    print(json.dumps(out)); assert out["reproduced"] and out["plant_refused"], out

def run():
    t_start = time.time(); sha = setup(); L = B.ledger()
    p6 = json.load(open(os.path.join(B.R2, "statistics", "bench_plants.json")))["permutation"]

    A = H.DATA["corn"]["A"]; X6, L6, _ = H.inputs("corn", "record"); C = len(H.DATA["corn"]["fips"])
    st = streams(A, np.random.default_rng(E.BENCH_SEED)); ps = dict(zip(E.ARMS6, np.random.SeedSequence(E.BENCH_SEED).spawn(3)))
    order = np.random.default_rng(MIX_SEED).permutation(C)
    masks = {f"p{int(round(100 * q))}": np.isin(np.arange(C), order[:int(round(q * C))]) for q in MIX_SHARES}
    sig = dict(build4=np.mean(L6[[0, 1, 2, 3]], 0), even=np.mean(L6, 0), signed=np.tensordot(SIGNED, L6, 1), single=L6[0])
    corn = dict(build4_lag0=("even", "build4"), even=("even", "even"), single_lag0=("spring", "single"),
                single_lag0_evenstream=("even", "single"), signed_all=("even", "signed"))
    for name, (stream, s) in corn.items():
        PLANTS[("corn", name)] = ("corn", ys(A, st[stream], sig[s], SHARE), X6, L6, ps[stream])
    for b in ("build4", "even", "signed"):
        for mk, m in masks.items():
            PLANTS[("corn", f"{b}_{mk}")] = ("corn", ys(A, st["even"], np.where(m[:, None], sig[b], sig["single"]), SHARE), X6, L6, ps["even"])

    As = H.DATA["soybean"]["A"]; Xs6, Ls6, _ = H.inputs("soybean", "record"); Xs3, Ls3, _ = H.inputs("soybean", "m3_best3")
    sts = streams(As, np.random.default_rng(np.random.SeedSequence(list(SOY_ROOT))))
    pss = dict(zip(E.ARMS6, np.random.SeedSequence(list(SOY_ROOT)).spawn(3)))
    for (test, name), (nl, lags, stream) in BU.ARMS.items():
        X, Lg = (Xs6, Ls6) if nl == 6 else (Xs3, Ls3)
        signal = None if lags is None else np.mean(Lg[list(lags)], 0)
        PLANTS[("soybean", f"{test}/{name}")] = ("soybean", ys(As, sts[stream], signal, 0.0 if lags is None else SHARE), X, Lg, pss[stream])
    assert np.array_equal(PLANTS[("corn", "build4_p25")][1][masks["p25"]], PLANTS[("corn", "build4_lag0")][1][masks["p25"]], equal_nan=True)

    t1 = time.time()
    with mp.get_context("fork").Pool(WORKERS) as pool:
        P = dict(pool.imap_unordered(job, sorted(PLANTS, key=lambda k: k[0] != "corn")))
    for k, o in P.items():
        B.log(f"{k}: {o['seconds']:.0f}s")
    t_jobs = time.time() - t1

    Mc = dict(corn=mc("corn"), soybean=mc("soybean"))
    lagmap = dict(build4_lag0=[0, 1, 2, 3], even=list(range(6)), single_lag0=[0], single_lag0_evenstream=[0], signed_all="signed")
    res = dict(corn={}, soybean={"6": {}, "3": {}})
    for (crop, name), o in P.items():
        if crop == "corn":
            res["corn"][name] = summary(o, Mc["corn"], lagmap.get(name, "mixture"))
        else:
            t, a = name.split("/"); lg = BU.ARMS[(t, a)][1]
            res["soybean"][t][a] = summary(o, Mc["soybean"], None if lg is None else list(lg))
    gate = {f"pub_{n}": published_gate(res["corn"][n], n, L) for n in ("build4_lag0", "single_lag0")}
    s, r = res["corn"]["even"], p6["even"]
    gate["bench_even"] = B.close([s["mean"]] + s["ci"] + [s["raw_gain_mean"], s["perm_gain_mean"], s["n"]],
                               [r["mean"]] + r["ci"] + [r["raw_gain_mean"], r["perm_gain_mean"], r["n"]], TOL)
    pure = dict(build4="build4_lag0", even="even", signed="signed_all")
    for b, pn in pure.items():
        for mk, m in masks.items():
            want = np.where(m, P[("corn", pn)]["d"], P[("corn", "single_lag0_evenstream")]["d"])
            gate[f"recombine_{b}_{mk}"] = (bool(np.array_equal(P[("corn", f"{b}_{mk}")]["d"], want, equal_nan=True)), None)
    ok = all(v[0] for v in gate.values())
    for b in pure:
        for mk, m in masks.items():
            res["corn"][f"{b}_{mk}"].update(buildup_share=float(m.mean()), n_buildup_counties=int(m.sum()),
                                            buildup_counties_mean=float(np.nanmean(P[("corn", f"{b}_{mk}")]["d"][m])),
                                            single_counties_mean=float(np.nanmean(P[("corn", f"{b}_{mk}")]["d"][~m])))
    limit = next((k for k in (2, 3, 4, 5) if res["soybean"]["6"][f"build{k}_lag0"]["side"] != "loss"), "above 5")
    out = dict(item="corn mixture plants, signed build-up, soybean plants",
               share=SHARE, inputs_sha256=sha, mix_seed=MIX_SEED, soybean_root=list(SOY_ROOT), signed_weights=SIGNED.tolist(),
               gates={k: dict(pass_=bool(v[0]), max_abs_diff=v[1]) for k, v in gate.items()}, pass_=ok,
               soybean_resolution_limit_months=limit if ok else None, plants=res if ok else None,
               seconds=dict(jobs=t_jobs, total=time.time() - t_start, workers=WORKERS))
    with open(OUT, "w") as fh:
        json.dump(B.jsonable(out), fh, indent=1)
    B.log(json.dumps(dict(pass_=ok, gates={k: bool(v[0]) for k, v in gate.items()}, limit=limit,
                          corn={n: (round(p["mean"], 4), p["ci"], p["side"]) for n, p in res["corn"].items()},
                          soybean={f"{t}/{n}": (round(p["mean"], 4), p["side"], round(p["bias_mean"], 4)) for t in res["soybean"] for n, p in res["soybean"][t].items()})))

def keys():
    e = json.load(open(OUT)); assert e["pass_"], "gates failed: no key"
    k = {}
    def put(key, value, definition, n, unit):
        k[key] = dict(value=value, definition=definition, n=n, source=SRC, line=LINE, unit=unit)
    base = ("planted control: real 0-7 cm ESMI, synthetic yields = trend + sd x (sqrt(0.05) z + sqrt(0.95) e), "
            "200 permutations, 6-month ESMI against the best of its six 1-month values; ")
    corn = ("corn counties, noise draw and permutation stream of the even arm (skill_benchmark.stage_plants_bench, seed 20261179); ")
    mixd = dict(build4="the even mean of lags 0 to 3 (a 4-month build-up ending at the evaluation month)",
                even="the even mean of lags 0 to 5 (a 6-month build-up)",
                signed="(L0 + L1 + L2 + L3 - L4 - L5) / 6 (a 4-month build-up ending at the evaluation month, its two earlier months of opposite sign, the sign pattern of lag.corn.l0_7.loading_signs)")
    desc = dict(single_lag0_evenstream=corn + "signal on lag 0 in every county (the single-month part of the mixtures)",
                signed_all=corn + "signal on " + mixd["signed"] + " in every county")
    for b, txt in mixd.items():
        for q in ("p25", "p50"):
            desc[f"{b}_{q}"] = (corn + f"mixture: signal on {txt} in a random {q[1:]}% of counties (seed 20261204, the 25% set nested in the 50% set), "
                                "on lag 0 in the rest; per county it equals the matching pure arm, so the mixture is their county-wise recombination")
    for name, what in desc.items():
        p = e["plants"]["corn"][name]; pre = f"dur.m6mix.{name}"
        put(pre + ".mean", p["mean"], base + what + "; cross-county mean permutation-calibrated gain", p["n"], "R2")
        put(pre + ".ci", p["ci"], f"95% corn-state bootstrap interval (2,000 draws, seed 20261116) of {pre}.mean", p["n"], "R2")
        put(pre + ".side", p["side"], f"reading of {pre}.ci: gain (lower bound > 0), loss (upper bound < 0), spans", p["n"], "label")
        put(pre + ".selection_free.mean", p["selection_free_mean"], base + what + f"; selection-free gain: cvR2 of the averaged index minus cvR2 of lag {p['fixed_lag']} held fixed, cross-county mean", p["n_bias"], "R2")
        put(pre + ".selection_free.ci", p["selection_free_ci"], f"95% corn-state bootstrap interval of {pre}.selection_free.mean", p["n_bias"], "R2")
        put(pre + ".bias.mean", p["bias_mean"], base + what + "; bias left after calibration: calibrated minus selection-free gain per county, cross-county mean", p["n_bias"], "R2")
        put(pre + ".bias.ci", p["bias_ci"], f"95% corn-state bootstrap interval of {pre}.bias.mean", p["n_bias"], "R2")
        if "n_buildup_counties" in p:
            put(pre + ".n_buildup_counties", p["n_buildup_counties"], f"corn counties carrying the build-up signal in {pre}", p["n"], "counties")
            put(pre + ".buildup_counties.mean", p["buildup_counties_mean"], f"cross-county mean calibrated gain of {pre} over its build-up counties", p["n_buildup_counties"], "R2")
            put(pre + ".single_counties.mean", p["single_counties_mean"], f"cross-county mean calibrated gain of {pre} over its single-month (lag 0) counties", p["n"] - p["n_buildup_counties"], "R2")
    soy = ("soybean counties, noise draws and permutation streams built as those of the corn plants on the root SeedSequence([20261179, 1]) "
           "(noise, spring, even drawn in that order; single month: the spring arm's stream; build-up: the even arm's); ")
    test = {"6": "6-month ESMI against the best of its six 1-month values", "3": "3-month ESMI against the best of its three 1-month values"}
    base_s = "planted control: real 0-7 cm ESMI, synthetic yields = trend + sd x (sqrt(0.05) z + sqrt(0.95) e), 200 permutations, "
    for t, arms in e["plants"]["soybean"].items():
        for a, p in arms.items():
            lg = p["signal_lags"]
            lags = "no signal (placebo)" if lg is None else ("signal on lag %d" % lg[0] if len(lg) == 1 else
                    "signal on the even mean of lags %d to %d (a %d-month build-up)" % (lg[0], lg[-1], len(lg)))
            pre = f"dur.m{t}plant_soy.{a}"; what = f"{base_s}{soy}{test[t]}; {lags}"
            put(pre + ".mean", p["mean"], what + "; cross-county mean permutation-calibrated gain", p["n"], "R2")
            put(pre + ".ci", p["ci"], f"95% soybean-state bootstrap interval (2,000 draws, seed 20261116) of {pre}.mean", p["n"], "R2")
            put(pre + ".side", p["side"], f"reading of {pre}.ci: gain, loss or spans", p["n"], "label")
            put(pre + ".selection_free.mean", p["selection_free_mean"], what + f"; selection-free gain: cvR2 of the averaged index minus cvR2 of lag {p['fixed_lag']} held fixed, cross-county mean", p["n_bias"], "R2")
            put(pre + ".selection_free.ci", p["selection_free_ci"], f"95% soybean-state bootstrap interval of {pre}.selection_free.mean", p["n_bias"], "R2")
            put(pre + ".bias.mean", p["bias_mean"], what + "; bias left after calibration: calibrated minus selection-free gain per county, cross-county mean", p["n_bias"], "R2")
            put(pre + ".bias.ci", p["bias_ci"], f"95% soybean-state bootstrap interval of {pre}.bias.mean", p["n_bias"], "R2")
    put("dur.m6plant_soy.resolution_limit", e["soybean_resolution_limit_months"], "soybean: shortest build-up length k (2 to 5 months, the even mean "
        "of lags 0 to k-1) whose planted calibrated gain at the 6-month test is not read as a loss (interval not wholly below zero)",
        e["plants"]["soybean"]["6"]["noise"]["n"], "months")
    return k

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
        VL.add({kk: {f: v[f] for f in ("value", "definition", "n", "source", "line", "unit") if f in v} for kk, v in k.items()})
        if "--publish" in sys.argv:
            import publish_values
            publish_values.append({kk: {f: v[f] for f in ("value", "unit", "n", "definition", "source")} for kk, v in k.items()})
            print("published", len(k))
        sys.exit(0)
    dict(selftest=selftest, run=run)[st]()
