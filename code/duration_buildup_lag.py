
"""Planted build-ups ending one or two months before the evaluation month, at the 6-month test (the 6-month ESMI 0-7 cm
against the best of its six 1-month values), at signal shares 0.05, 0.10 and 0.20.

Uses duration_buildup.py (plant_job, side, bias_side), duration_robustness_extra.py (synth and the constants of the planted
controls) and duration_robustness.py (load, inputs, calibrated). Corn counties, real 0-7 cm ESMI, synthetic yields, 200
permutations, 2,000 corn-state bootstrap draws (seed 20261116), the noise draw and permutation stream of the even arm of
the planted controls for every build-up (as duration_buildup.py).
Arms (signal on the even mean of the lags named): ending at lag 1, 4 months (lags 1-4) and 5 months (1-5); ending at lag 2,
2 months (2-3), 3 months (2-4) and 4 months (2-5). A 5-month build-up ending at lag 2 needs lag 6, outside the six averaged
months, and is not run. The 2- and 3-month build-ups ending at lag 1 are published at all three shares
(dur.m6plant[_s0p10|_s0p20].build{2,3}_lag1.*) and are the reproduction gate.
Usage: duration_buildup_lag.py selftest DATA_DIR   (reproduction gate and its planted refusal only)
       duration_buildup_lag.py run DATA_DIR [--lag2]   (gate, plant, the lag-1 arms, or with --lag2 the lag-2 arms; writes
                                                       results/duration_robustness/duration_buildup_lag[2][_s0p10|_s0p20].json)
       duration_buildup_lag.py keys [--lag2] [--publish]   (keys of those arms, written to results/values.json and compared
                                                           with the published values; --publish appends new keys to
                                                           data/printed_values.csv)
Jobs are cached per arm (pool_cached), so a stopped run resumes.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import duration_robustness as H
import duration_robustness_extra as E
import duration_buildup as HB
from duration_robustness import B, Y, np, mp

SHARES = (0.05, 0.10, 0.20)
TAG = {0.05: "", 0.10: "_s0p10", 0.20: "_s0p20"}
REPRO = {"build2_lag1": (1, 2), "build3_lag1": (1, 2, 3)}
NEW = {1: {"build4_lag1": (1, 2, 3, 4), "build5_lag1": (1, 2, 3, 4, 5)},
       2: {"build2_lag2": (2, 3), "build3_lag2": (2, 3, 4), "build4_lag2": (2, 3, 4, 5)}}
STEM = {1: "duration_buildup_lag", 2: "duration_buildup_lag2"}
PLANT = (0.10, "build3_lag1", "spring")
GATE_FIELDS = ("mean", "ci", "selection_free.mean", "bias.mean")
TOL = 1e-9
WORKERS = 3

OUT = os.path.join(RESULTS, "duration_robustness")
REL = "results/duration_robustness/"
SUFFIX = ("; noise state of numpy default_rng(20261179) in the draw order (noise, spring, even), permutation "
          "streams SeedSequence(20261179).spawn(3); 95% intervals from 2,000 corn-state bootstrap draws (seed 20261116), "
          "2,099 corn counties; computed by {script}")

def setup(data_dir):
    import pandas as pd
    B.SCR = data_dir
    sha = B.check_inputs(("county_panel_r2.parquet", "county_index_monthly_r2.parquet"))
    cs = B.county_set(); H.load(cs, pd.read_csv(f"{B.R2}/panel/crop_month_by_county.csv"))
    A = H.DATA["corn"]["A"]
    X6, L6, _ = H.inputs("corn", "record"); X3, L3, _ = H.inputs("corn", "m3_best3")
    rng = np.random.default_rng(E.BENCH_SEED)
    sig6 = dict(noise=(None, 0.0), spring=(L6[E.SPRING6], E.BENCH_SHARE), even=(np.mean(L6, 0), E.BENCH_SHARE))
    st = {}
    for a in E.ARMS6:
        st[a] = rng.bit_generator.state
        E.synth(A["Yield"], A["yield_trend"], A["yield_anomaly"], sig6[a][0], sig6[a][1], rng)
    pseed = dict(zip(E.ARMS6, np.random.SeedSequence(E.BENCH_SEED).spawn(3)))
    U, cnt = B.draws(set(H.DATA["corn"]["fips"] // 1000))
    return dict(A=A, X6=X6, L6=L6, X3=X3, L3=L3, st=st, pseed=pseed, sha=sha, cs=cs,
                Mc=B.mult(U, cnt, H.DATA["corn"]["fips"] // 1000))

def fresh(seed, stream):
    return np.random.SeedSequence(seed).spawn(3)[E.ARMS6.index(stream)]

def plant(S, key, nl, lags, stream, share):
    X, L = (S["X6"], S["L6"]) if nl == 6 else (S["X3"], S["L3"])
    r = np.random.default_rng(); r.bit_generator.state = S["st"][stream]
    sig = None if lags is None else np.mean(L[list(lags)], 0)
    A = S["A"]
    Ys = E.synth(A["Yield"], A["yield_trend"], A["yield_anomaly"], sig, 0.0 if lags is None else share, r)[0]
    HB.PLANTS[key] = (Ys, X, L, fresh(E.BENCH_SEED, stream))

DEPS = [os.path.join(HERE, f) for f in ("duration_robustness.py", "duration_robustness_extra.py", "duration_buildup.py")] + \
       [os.path.join(HERE, f) for f in ("further_analyses.py", "state_influence.py")]

def pool_cached(fn, keys, name, extra=()):
    import pickle, hashlib
    h = hashlib.sha256(b"".join(open(f, "rb").read() for f in DEPS + list(extra))).hexdigest()[:10]
    d = os.path.join(os.environ.get("CH1_PLANTED_CACHE", WORK + "/scratch/planted_controls/cache"), f"{name}_{h}")
    os.makedirs(d, exist_ok=True)
    path = lambda k: os.path.join(d, "_".join(map(str, k)) + ".pkl")
    P = {k: pickle.load(open(path(k), "rb")) for k in keys if os.path.exists(path(k))}
    todo = [k for k in keys if k not in P]
    B.log(f"{name}: {len(P)} of {len(keys)} jobs cached, {len(todo)} to run on {WORKERS} workers")
    if todo:
        with mp.get_context("fork").Pool(WORKERS) as pool:
            for k, o in pool.imap_unordered(fn, todo):
                pickle.dump(o, open(path(k) + ".tmp", "wb")); os.replace(path(k) + ".tmp", path(k))
                P[k] = o; B.log(f"{name} {k}: {o['seconds']:.0f}s")
    return P

def run_pool(keys, name="buildup_lag"):
    return pool_cached(HB.plant_job, keys, name)

def summarise(o, Mc, lags):
    d = o["d"]; f = np.isfinite(d)
    jbest = int(np.nanargmax(np.nanmean(o["rj"], 1)))
    sf = o["r6"] - o["rj"][jbest]; bias = d - sf; fb = np.isfinite(bias)
    ci = B.ci95(B.bmean(d, Mc))
    s = dict(signal_lags=None if lags is None else list(lags), mean=float(np.mean(d[f])), ci=ci, n=int(f.sum()),
             side=HB.side(ci), raw_gain_mean=o["raw_gain_mean"], perm_gain_mean=o["perm_gain_mean"],
             fixed_lag=jbest, fixed_lag_r2_means=[float(np.nanmean(x)) for x in o["rj"]], r2_avg_mean=float(np.nanmean(o["r6"])),
             selection_free_mean=float(np.nanmean(sf)), selection_free_ci=B.ci95(B.bmean(sf, Mc)),
             bias_mean=float(np.mean(bias[fb])), bias_ci=B.ci95(B.bmean(bias, Mc)), n_bias=int(fb.sum()))
    s["bias_side"] = HB.bias_side(s["bias_ci"])
    return s

def flat(s):
    return [s["mean"]] + s["ci"] + [s["selection_free_mean"], s["bias_mean"]]

def published(L, pre):
    return [L[pre + ".mean"]["value"]] + L[pre + ".ci"]["value"] + [L[pre + ".selection_free.mean"]["value"], L[pre + ".bias.mean"]["value"]]

def gate(P, S, test="6", prefix="dur.m6plant"):
    L = B.ledger(); g = {}; per = {}
    for sh in SHARES:
        for a, lags in REPRO.items():
            s = summarise(P[(sh, a, "even", test)], S["Mc"], lags); x, y = flat(s), published(L, f"{prefix}{TAG[sh]}.{a}")
            k = f"{TAG[sh] or '_s0p05'}.{a}"; g[k] = B.close(x, y, TOL)
            per[k] = dict(calibrated=B.close(x[:3], y[:3], TOL)[1], selection_free=abs(x[3] - y[3]), bias=abs(x[4] - y[4]),
                          fixed_lag=s["fixed_lag"], fixed_lag_r2_means=s["fixed_lag_r2_means"])
    sh, a, stream = PLANT
    s = summarise(P[(sh, a, stream, test)], S["Mc"], REPRO[a])
    planted = B.close(flat(s), published(L, f"{prefix}{TAG[sh]}.{a}"), TOL)
    g["plant_wrong_stream_refused"] = (not planted[0], planted[1])
    out = {k: dict(pass_=bool(v[0]), max_abs_diff=v[1], **per.get(k, {})) for k, v in g.items()}
    return out, all(v["pass_"] for v in out.values())

def base_keys(S, lag):
    ks = [(sh, a, "even", "6") for sh in SHARES for a in REPRO] + [(PLANT[0], PLANT[1], PLANT[2], "6")]
    for k in ks:
        plant(S, k, 6, REPRO[k[1]], k[2], k[0])
    if lag:
        for a, lags in NEW[lag].items():
            for sh in SHARES:
                plant(S, (sh, a, "even", "6"), 6, lags, "even", sh)
                ks.append((sh, a, "even", "6"))
    return ks

def reading(L, new_by_share):
    out = {}
    for sh in SHARES:
        rows = {}
        for k in (2, 3, 4, 5):
            for lag in (0, 1, 2):
                a = f"build{k}_lag{lag}"; pre = f"dur.m6plant{TAG[sh]}.{a}"
                if pre + ".mean" in L:
                    m, ci, src = L[pre + ".mean"]["value"], L[pre + ".ci"]["value"], "published " + pre
                elif a in new_by_share[sh]:
                    m, ci, src = new_by_share[sh][a]["mean"], new_by_share[sh][a]["ci"], "this run"
                elif a == "build5_lag2":
                    rows[a] = dict(side="not run: lag 6 lies outside the six averaged months"); continue
                else:
                    rows[a] = dict(side="not in this run (see the other lag's file)"); continue
                rows[a] = dict(mean=m, ci=ci, side=HB.side(ci), source=src)
        out[str(sh)] = rows
    return out

def main_run(data_dir, lag):
    t0 = time.time(); S = setup(data_dir)
    ks = base_keys(S, lag)
    B.log(f"{len(ks)} arms on {WORKERS} workers")
    P = run_pool(ks)
    g, ok = gate(P, S)
    B.log(json.dumps(g))
    if not lag:
        print(json.dumps(dict(selftest_pass=ok, gates=g)))
        return ok
    assert ok, "reproduction gate failed or the plant was not refused: nothing written"
    new = {sh: {a: summarise(P[(sh, a, "even", "6")], S["Mc"], lags) for a, lags in NEW[lag].items()} for sh in SHARES}
    rd = reading(B.ledger(), new)
    for sh in SHARES:
        out = dict(item="build-ups ending one or two months before the evaluation month",
                   share=sh, inputs_sha256=S["sha"], gates=g, plant6_reproduced=ok, resolution_limit_months=None,
                   plants={"6": new[sh]}, reading=rd[str(sh)],
                   seconds=dict(total=time.time() - t0, workers=WORKERS))
        with open(os.path.join(OUT, f"{STEM[lag]}{TAG[sh]}.json"), "w") as fh:
            json.dump(B.jsonable(out), fh, indent=1)
    for sh in SHARES:
        B.log(f"share {sh}: " + json.dumps({a: (r.get("side"), None if "mean" not in r else round(r["mean"], 4)) for a, r in rd[str(sh)].items()}))
    return ok

def keys_from(stem, script, ids, arms):
    import duration_values as ND
    ND.F3 = os.path.join(OUT, stem + ".json"); ND.SRC3 = REL + stem + ".json"; ND.LINE3 = f"{script}:run"
    ND.NEW3 = set(arms)
    k = {}
    for sh in SHARES:
        if not os.path.exists(ND.F3.replace(".json", TAG[sh] + ".json")):
            continue
        for kk, v in ND.keys3(TAG[sh]).items():
            if kk.endswith(".resolution_limit"):
                continue
            t, a = ("6" if kk.startswith("dur.m6plant") else "3"), kk.split(".")[2]
            if (t, a) in arms:
                v["definition"] += SUFFIX.format(script=script, ids=ids)
                v["source"] = ND.SRC3.replace(".json", TAG[sh] + ".json")
                k[kk] = v
    return k

def publish(k, append=False):
    import publish_values as PV
    print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
    VL.add(k)
    if append:
        PV.append(k)

if __name__ == "__main__":
    st = sys.argv[1]
    lag = 2 if "--lag2" in sys.argv else 1
    if st in ("selftest", "run"):
        sys.exit(0 if main_run(sys.argv[2], lag if st == "run" else None) else 1)
    if st == "keys":
        publish(keys_from(STEM[lag], "duration_buildup_lag.py", "",
                          {("6", a) for a in NEW[lag]}), "--publish" in sys.argv)
