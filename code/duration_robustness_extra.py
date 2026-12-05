
"""Further sensitivity tests of the duration test: winter wheat at maturity with counties weighted by crop area, and the planted controls of the 3-month against best-of-three test (synthetic yields on the corn counties). Run after duration_robustness.py, whose result it reads.
Usage: duration_robustness_extra.py DATA_DIR
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import duration_robustness as H
from duration_robustness import B, Y, np, mp

BENCH_SEED, BENCH_SHARE, SPRING6 = 20261116 + 63, 0.05, 4
ARMS6 = ("noise", "spring", "even")

ARMS3 = ("noise", "spring_lag0", "spring_lag1", "spring_lag2", "even")
def pass_noise(ci): return ci[0] <= 0 <= ci[1]
def pass_spring(ci): return not (ci[0] > 0)
def pass_even(ci): return ci[0] > 0

OUT = os.path.join(RESULTS, "duration_robustness")
TOL = 1e-9

def synth(Yld, trend, anom, signal, share, rng):
    sd = np.nanstd(anom, 1, keepdims=True)
    e = rng.standard_normal(Yld.shape)
    z = np.zeros_like(Yld) if signal is None else (signal - np.nanmean(signal, 1, keepdims=True)) / np.nanstd(signal, 1, keepdims=True)
    out = trend + sd * (np.sqrt(share) * z + np.sqrt(1 - share) * e)
    return np.where(np.isfinite(Yld), out, np.nan), sd

PLANTS = {}

def plant_job(key):
    t0 = time.time()
    Ys, X, Lg, ss = PLANTS[key]
    ss = np.random.SeedSequence(ss.entropy, spawn_key=ss.spawn_key)

    o = H.calibrated(Ys, H.DATA["corn"]["A"]["yield_trend"], X, Lg, ss)
    return key, dict(d=o["d"], raw_gain_mean=o["raw_gain_mean"], perm_gain_mean=o["perm_gain_mean"], seconds=time.time() - t0)

def run(arg):
    if arg[0] == "plant":
        return ("plant",) + plant_job(arg[1])
    o = H.job(arg)
    return ("cell", (o["crop"], o["variant"]), o)

def wci(dgr, w):
    f = np.isfinite(dgr)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = np.where(f, dgr * w[None], 0).sum(1) / np.where(f, w[None], 0).sum(1)
    return B.ci95(reps)

def main():
    import pandas as pd
    B.SCR = sys.argv[1]; t_start = time.time()
    sha = B.check_inputs(("county_panel_r2.parquet", "county_index_monthly_r2.parquet"))
    L = B.ledger(); cs = B.county_set(); cm = pd.read_csv(f"{B.R2}/panel/crop_month_by_county.csv")
    H.load(cs, cm)
    prev = json.load(open(os.path.join(OUT, "duration_robustness.json")))
    p6 = json.load(open(os.path.join(B.R2, "statistics", "bench_plants.json")))["permutation"]

    D = H.DATA["corn"]; A = D["A"]
    X6, L6, _ = H.inputs("corn", "record"); X3, L3, _ = H.inputs("corn", "m3_best3")
    rng = np.random.default_rng(BENCH_SEED)
    sig = dict(noise=(None, 0.0), spring=(L6[SPRING6], BENCH_SHARE), even=(np.mean(L6, 0), BENCH_SHARE))
    pseed = dict(zip(ARMS6, np.random.SeedSequence(BENCH_SEED).spawn(3)))
    e = {}
    for a in ARMS6:
        st = rng.bit_generator.state
        PLANTS[("6", a)] = (synth(A["Yield"], A["yield_trend"], A["yield_anomaly"], sig[a][0], sig[a][1], rng)[0], X6, L6, pseed[a])
        e[a] = st
    def ys3(arm_state, signal, share):
        r = np.random.default_rng(); r.bit_generator.state = arm_state
        return synth(A["Yield"], A["yield_trend"], A["yield_anomaly"], signal, share, r)[0]
    PLANTS[("3", "noise")] = (ys3(e["noise"], None, 0.0), X3, L3, pseed["noise"])
    for k in range(3):
        PLANTS[("3", f"spring_lag{k}")] = (ys3(e["spring"], L3[k], BENCH_SHARE), X3, L3, pseed["spring"])
    PLANTS[("3", "even")] = (ys3(e["even"], np.mean(L3, 0), BENCH_SHARE), X3, L3, pseed["even"])
    assert np.array_equal(PLANTS[("3", "noise")][0], PLANTS[("6", "noise")][0], equal_nan=True)

    jobs = [("plant", k) for k in PLANTS] + [(c, "record", True) for c in B.CROPS] + [("winter_wheat", "d00", True)]
    R, P = {}, {}
    t1 = time.time()
    with mp.get_context("fork").Pool(min(H.FULL_CORES, len(jobs))) as pool:
        for kind, key, o in pool.imap_unordered(run, jobs):
            (P if kind == "plant" else R)[key] = o
            B.log(f"{kind} {key}: {o['seconds']:.0f}s")
    t_jobs = time.time() - t1

    gate = {}

    U, cnt = B.draws(set(D["fips"] // 1000)); Mc = B.mult(U, cnt, D["fips"] // 1000)
    plants = {"6": {}, "3": {}}
    for (lag, a), o in P.items():
        dd = o["d"]; f = np.isfinite(dd)
        plants[lag][a] = dict(mean=float(np.mean(dd[f])), ci=B.ci95(B.bmean(dd, Mc)), n=int(f.sum()),
                              raw_gain_mean=o["raw_gain_mean"], perm_gain_mean=o["perm_gain_mean"])
    for a in ARMS6:
        s, r = plants["6"][a], p6[a]
        gate[f"plant6_{a}"] = B.close([s["mean"]] + s["ci"] + [s["raw_gain_mean"], s["perm_gain_mean"], s["n"]],
                                      [r["mean"]] + r["ci"] + [r["raw_gain_mean"], r["perm_gain_mean"], r["n"]], TOL)
    rule = lambda a: pass_noise if a == "noise" else (pass_even if a == "even" else pass_spring)
    for lag in ("6", "3"):
        for a, s in plants[lag].items():
            s["pass_"] = bool(rule(a)(s["ci"]))
    plants["6"]["pass_"] = all(plants["6"][a]["pass_"] for a in ARMS6)
    plants["3"]["pass_"] = all(plants["3"][a]["pass_"] for a in ARMS3)
    plant6_reproduced = all(gate[f"plant6_{a}"][0] for a in ARMS6)

    Uall = sorted(set(cs.FIPS // 1000)); U, cnt = B.draws(set(Uall))
    cells = {}
    for c in B.CROPS:
        fips = H.DATA[c]["fips"]; Mw = B.mult(U, cnt, fips // 1000)
        w = cs[cs.crop == c].set_index("FIPS").crop_weight_km2.reindex(fips).values.astype(float)
        o = R[(c, "record")]; d = o["d"]; f = np.isfinite(d)
        rec = prev["cells"][c]
        gate[f"{c}.record"] = B.close([float(np.mean(d[f]))] + B.ci95(B.bmean(d, Mw)), [rec["record"]["mean"]] + rec["record"]["ci"], TOL)
        gate[f"{c}.uniform_yearblock"] = B.close(wci(o["dgr"], np.ones_like(w)), rec["yearblock"]["ci"], 1e-12)
        ok = gate[f"{c}.record"][0] and gate[f"{c}.uniform_yearblock"][0]
        wm = float((w[f] * d[f]).sum() / w[f].sum())
        cells[f"{c}.weighted_yearblock"] = dict(mean=wm, ci=wci(o["dgr"], w), n=int(f.sum()), held=not ok,
                                                interval="year-block 95%, weighted by crop_weight_km2, all states")
        if c == "winter_wheat":
            o0 = R[(c, "d00")]; d0 = o0["d"]; f0 = np.isfinite(d0)
            gate["winter_wheat.d00"] = B.close([float(np.mean(d0[f0]))] + B.ci95(B.bmean(d0, Mw)), [rec["d00"]["mean"]] + rec["d00"]["ci"], TOL)
            ok0 = ok and gate["winter_wheat.d00"][0]
            wm0 = float((w[f0] * d0[f0]).sum() / w[f0].sum())
            cells["winter_wheat.d00.weighted"] = dict(mean=wm0, ci=B.ci95(B.bmean(d0, Mw, w)), n=int(f0.sum()), held=not ok0,
                                                      interval="state bootstrap 95%, weighted by crop_weight_km2")
            cells["winter_wheat.d00.weighted_yearblock"] = dict(mean=wm0, ci=wci(o0["dgr"], w), n=int(f0.sum()), held=not ok0,
                                                                interval="year-block 95%, weighted by crop_weight_km2, all states")
            cells["winter_wheat.d00.yearblock"] = dict(mean=float(np.mean(d0[f0])), ci=wci(o0["dgr"], np.ones_like(w)), n=int(f0.sum()),
                                                       held=not ok0, interval="year-block 95%, unweighted, all states")
    for k, s in cells.items():
        if not s["held"]:
            crop = k.split(".")[0]; s["side"] = H.side(s["ci"]); s["changes_finding_1"] = H.changes_finding(crop, s["side"])
    out = dict(item="weighted year-block cells and the planted controls at three lags", inputs_sha256=sha, ledger_keys=len(L),
               gates={k: dict(pass_=bool(v[0]), max_abs_diff=v[1]) for k, v in gate.items()},
               plant6_reproduced=plant6_reproduced, m3_validated=bool(plant6_reproduced and plants["3"]["pass_"]),
               plants=plants, cells=cells,
               seconds=dict(jobs=t_jobs, total=time.time() - t_start, cores=H.FULL_CORES,
                            per_job={str(k): v["seconds"] for k, v in {**P, **R}.items()}))
    with open(os.path.join(OUT, "duration_robustness_extra.json"), "w") as fh:
        json.dump(B.jsonable(out), fh, indent=1)
    B.log(json.dumps(dict(plant6_reproduced=plant6_reproduced, m3_validated=out["m3_validated"],
                          gates={k: bool(v[0]) for k, v in gate.items()})))

if __name__ == "__main__":
    main()
