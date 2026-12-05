
"""A dependence-preserving no-association reference for the gain calibration, beside the exchangeable 200-permutation
calibration; and planted arms with AR(1) noise.

Uses duration_robustness.py, duration_robustness_extra.py and duration_buildup.py (through duration_buildup_lag.py: setup,
summarise, publish).
References (per county, on its sequence of finite yield years; trend restored as in duration_robustness.calibrated):
  exch   200 random permutations of the anomaly (the streams of the reference test or of the planted arm);
  shift  200 circular shifts of the anomaly, each county's shift k drawn uniformly from 5..n-5 (at least one five-year fold
         block from the identity either way; 1..n-1 when n < 10), so serial dependence is kept except at the wrap;
  block  200 permutations of whole five-year chunks of the anomaly (chunks of 5 consecutive finite years from the first,
         the last shorter), order permuted.
Real crops: corn, soybean and winter wheat. Per county the calibrated gain d_ref = raw gain - mean gain over the reference's
200 draws; cross-county mean, joint state-bootstrap interval (2,000 draws, seed 20261116, 40 states) and year-block interval
(15 blocks, 2,000 draws); and the paired per-county difference d_ref - d_exch (= exchangeable null cost - reference null
cost) with the same intervals.
Plants (corn counties, real 0-7 cm index, share 0.05, the 6-month test): arms noise, single_lag0, spring (lag 4),
build-ups of 2 to 5 months ending at the evaluation month, even; noise iid (the draws of the planted controls) or AR(1)
(per-county phi = lag-1 autocorrelation of the corn yield anomaly over consecutive finite years, clipped to [-0.95, 0.95];
unit-variance stationary AR(1) over 1950-2021); calibrated by exch (the arm's stream) and by shift.
Gates: exch reproduces accum.<crop>.l0_7.gain_m6_vs_benchmark.mean/.ci, dur.<crop>.yearblock.ci,
fig5.accum.<crop>.raw_gain_mean/.perm_gain_mean; the iid x exch plants noise, single_lag0 and build3_lag0 reproduce
dur.m6plant.<arm>.mean/.ci, and the other iid x exch cells are those published values; plant: a shift reference with every
shift 0 (the identity) must be refused by the validity gate (some county's calibrated gain must depart from 0 by more than
1e-9).
Usage: duration_dependence_reference.py selftest DATA_DIR ; run DATA_DIR [main|block|wheat] ; plants DATA_DIR ; keys [--publish]
       (run main: corn and soybean, exch and shift, duration_dependence_reference.json; block: corn and soybean, exch and
       block, duration_dependence_reference_block.json; wheat: winter wheat, all three,
       duration_dependence_reference_wheat.json; each stage gated and written on its own, finished jobs cached across stages;
       plants: the AR(1) and iid planted arms, duration_dependence_reference_plants.json; all under results/duration_robustness)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import duration_buildup_lag as A
from duration_buildup_lag import H, E, HB, B, Y, np

CROPS = ("corn", "soybean", "winter_wheat")
REFS = ("exch", "shift", "block")
DEP_SEED = H.PERM_SS + 210
PLANT_DEP_SEED = E.BENCH_SEED + 210
AR_SEED = E.BENCH_SEED + 211
MIN_SHIFT = 5
ARMS = {"noise": (None, "noise"), "single_lag0": ((0,), "spring"), "spring": ((4,), "spring"),
        "build2_lag0": ((0, 1), "even"), "build3_lag0": ((0, 1, 2), "even"), "build4_lag0": ((0, 1, 2, 3), "even"),
        "build5_lag0": ((0, 1, 2, 3, 4), "even"), "even": (tuple(range(6)), "even")}
TOL = 1e-9
VALID = 1e-9

GATE_ARMS = ("noise", "single_lag0", "build3_lag0")

OUT = A.OUT
YB = None

def draw_perm(kind, n, rng):
    if n < 2:
        return np.arange(n)
    if kind == "exch":
        return rng.permutation(n)
    if kind in ("shift", "shift0"):
        lo, hi = (MIN_SHIFT, n - MIN_SHIFT) if n >= 2 * MIN_SHIFT else (1, n - 1)
        k = 0 if kind == "shift0" else int(rng.integers(lo, hi + 1))
        return np.roll(np.arange(n), k)
    ch = [np.arange(i, min(i + 5, n)) for i in range(0, n, 5)]
    return np.concatenate([ch[j] for j in rng.permutation(len(ch))])

def calibrate(Yld, trend, X, Lg, ss, kind, n_perm=H.N_PERM, want_yb=False):
    B.LAGS = len(Lg)
    obs = Y.comparator_blocks(Yld, X, Lg)
    a = Yld - trend; Q = [[], [], [], []]
    for s in ss.spawn(n_perm):
        rng = np.random.default_rng(s); P = np.full_like(Yld, np.nan)
        for i in range(len(P)):
            f = np.nonzero(np.isfinite(Yld[i]))[0]
            P[i, f] = trend[i, f] + a[i, f][draw_perm(kind, len(f), rng)]
        q = Y.comparator_blocks(P, X, Lg)
        for j, v in enumerate((q["m6"][0], q["m6"][1], q["comp"][0], q["comp"][1])):
            Q[j].append(v)
    perm = tuple(np.stack(x) for x in Q); one = np.ones((1, Y.NB))
    g = (Y.r2_of(*obs["m6"], one) - Y.r2_of(*obs["comp"], one))[0]
    G = (Y.r2_of(perm[0], perm[1], one) - Y.r2_of(perm[2], perm[3], one))[0]
    out = dict(d=Y.gain_rep(obs, perm, one)[0], raw_gain_mean=float(np.nanmean(g)), perm_gain_mean=float(np.nanmean(G)),
               differs=bool(np.nanmax(np.abs(G - g[None])) > 0))
    if want_yb:
        out["dgr"] = Y.gain_rep(obs, perm, Y.block_draws())
    return out

def unit_checks():
    r = np.random.default_rng(1); out = {}
    for n in (0, 1, 7, 30, 72):
        for kind in ("exch", "shift", "block"):
            for _ in range(20):
                o = draw_perm(kind, n, r)
                assert sorted(o) == list(range(n)), (kind, n)
                if kind == "shift" and n >= 10:
                    assert (o[0] - 0) % n != 0 and np.array_equal(o, np.roll(np.arange(n), (n - o[0]) % n)), (kind, n)
                if kind == "block" and n >= 2:
                    for i in range(0, n, 5):
                        j = np.nonzero(o == i)[0][0]; w = min(i + 5, n) - i
                        assert np.array_equal(o[j:j + w], np.arange(i, i + w)), (kind, n)
    out["draw_perm"] = "pass"
    Yz = np.zeros((4000, 72)); an = r.standard_normal((4000, 72)); sd = np.nanstd(an, 1, keepdims=True)
    for ph in (0.0, 0.5, -0.4):
        e = ar_synth(Yz, Yz, an, None, 0.0, np.full(4000, ph), np.random.default_rng(2)) / sd
        v, rho = float(np.mean(e ** 2)), float(np.sum(e[:, 1:] * e[:, :-1]) / np.sum(e[:, :-1] ** 2))
        assert abs(v - 1) < 0.03 and abs(rho - ph) < 0.02, (ph, v, rho)
        out[f"ar_synth_phi{ph}"] = dict(variance=v, pooled_lag1=rho)
    B.log("unit checks " + json.dumps(out))
    return out

def crop_job(arg):
    c, kind, n_perm = arg; t0 = time.time()
    X, Lg, _ = H.inputs(c, "record"); D = H.DATA[c]["A"]
    base = H.PERM_SS if kind == "exch" else DEP_SEED
    ss = np.random.SeedSequence(base).spawn(len(B.CROPS))[B.CROPS.index(c)]
    if kind != "exch":
        ss = ss.spawn(2)[0 if kind.startswith("shift") else 1]
    o = calibrate(D["Yield"], D["yield_trend"], X, Lg, ss, kind, n_perm, want_yb=True)
    o["seconds"] = time.time() - t0
    return arg, o

PL = {}

def plant_job(key):
    t0 = time.time(); Ys, X, Lg, ss, kind = PL[key]
    o = calibrate(Ys, H.DATA["corn"]["A"]["yield_trend"], X, Lg, ss, kind)
    o["seconds"] = time.time() - t0
    return key, o

def summ(d, M):
    f = np.isfinite(d); ci = B.ci95(B.bmean(d, M))
    return dict(mean=float(np.mean(d[f])), ci=ci, n=int(f.sum()), side=HB.side(ci))

STAGES = {"main": (("corn", "soybean"), ("exch", "shift")),
          "block": (("corn", "soybean"), ("exch", "block")),
          "wheat": (("winter_wheat",), ("exch", "shift", "block"))}
OUTF = {"main": "duration_dependence_reference.json", "block": "duration_dependence_reference_block.json", "wheat": "duration_dependence_reference_wheat.json"}

def need_keys(L, crops):
    ks = [f"{p}.{c}.{q}" for c in crops for p, q in (("accum", "l0_7.gain_m6_vs_benchmark.mean"), ("accum", "l0_7.gain_m6_vs_benchmark.ci"),
                                                     ("dur", "yearblock.ci"), ("fig5.accum", "raw_gain_mean"), ("fig5.accum", "perm_gain_mean"))]
    miss = [k for k in ks if k not in L]
    assert not miss, ("ledger keys missing, nothing run", miss)

def years(c):
    n = np.isfinite(H.DATA[c]["A"]["Yield"]).sum(1)
    return dict(min=int(n.min()), median=float(np.median(n)), n_lt_10=int((n < 10).sum()), n_le_5=int((n <= 5).sum()), counties=int(n.size))

def run(data_dir, stage):
    uc = unit_checks(); t0 = time.time(); S = A.setup(data_dir); L = B.ledger()
    crops, refs = STAGES[stage] if stage else (("corn",), ("exch",))
    need_keys(L, crops)
    U, cnt = B.draws(set(sorted(set(S["cs"].FIPS // 1000))))
    jobs = [(c, k, H.N_PERM) for c in crops for k in refs] + [("corn", "shift0", 2)]
    R = A.pool_cached(crop_job, jobs, "dep_null", extra=(os.path.abspath(__file__),))
    g = {}
    for c in crops:
        o = R[(c, "exch", H.N_PERM)]; Mw = B.mult(U, cnt, H.DATA[c]["fips"] // 1000)
        s = summ(o["d"], Mw); yb = B.ci95(np.nanmean(o["dgr"], 1)); k = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
        g[f"{c}.exch"] = B.close([s["mean"]] + s["ci"] + yb + [o["raw_gain_mean"], o["perm_gain_mean"]],
                                 [L[k + ".mean"]["value"]] + L[k + ".ci"]["value"] + L[f"dur.{c}.yearblock.ci"]["value"] +
                                 [L[f"fig5.accum.{c}.raw_gain_mean"]["value"], L[f"fig5.accum.{c}.perm_gain_mean"]["value"]], TOL)
    valid = lambda o: bool(np.nanmax(np.abs(o["d"])) > VALID)
    z = R[("corn", "shift0", 2)]
    g["plant_identity_shift_refused"] = (not valid(z), float(np.nanmax(np.abs(z["d"]))))
    g = {k: dict(pass_=bool(v[0]), max_abs_diff=v[1]) for k, v in g.items()}
    ok = all(v["pass_"] for v in g.values())
    B.log(json.dumps(g))
    if not stage:
        print(json.dumps(dict(selftest_pass=ok, gates=g))); return ok
    assert ok and all(valid(R[(c, k, H.N_PERM)]) for c in crops for k in refs), "gate failed: nothing written"
    res = {}
    for c in crops:
        Mw = B.mult(U, cnt, H.DATA[c]["fips"] // 1000); ex = R[(c, "exch", H.N_PERM)]; res[c] = {}
        for k in refs:
            o = R[(c, k, H.N_PERM)]; yb = B.ci95(np.nanmean(o["dgr"], 1))
            r = dict(summ(o["d"], Mw), yearblock_ci=yb, yearblock_side=HB.side(yb), raw_gain_mean=o["raw_gain_mean"],
                     null_cost_mean=o["perm_gain_mean"])
            if k != "exch":
                dd = o["d"] - ex["d"]; ddr = o["dgr"] - ex["dgr"]
                r["minus_exch"] = dict(summ(dd, Mw), yearblock_ci=B.ci95(np.nanmean(ddr, 1)))
                r["minus_exch"]["side"] = HB.side(r["minus_exch"]["ci"])
                r["counties_d_zero"] = int(np.sum(o["d"] == 0))
            res[c][k] = r
    out = dict(item=f"dependence-preserving references for the gain calibration (real crops), stage {stage}",
               inputs_sha256=S["sha"], gates=g, unit_checks=uc, crops=res, finite_years={c: years(c) for c in crops},
               frozen=dict(dep_seed=DEP_SEED, min_shift=MIN_SHIFT, n_perm=H.N_PERM, stage=stage, crops=crops, refs=refs),
               seconds=dict(total=time.time() - t0, per_job={"/".join(map(str, k)): o["seconds"] for k, o in R.items()}, workers=A.WORKERS))
    with open(os.path.join(OUT, OUTF[stage]), "w") as fh:
        json.dump(B.jsonable(out), fh, indent=1)
    B.log(json.dumps(dict(finite_years=out["finite_years"], res={c: {k: (round(r["mean"], 4), [round(x, 4) for x in r["ci"]], r["side"],
          [round(x, 4) for x in r["yearblock_ci"]], None if "minus_exch" not in r else (round(r["minus_exch"]["mean"], 4),
          [round(x, 4) for x in r["minus_exch"]["ci"]])) for k, r in v.items()} for c, v in res.items()})))
    return ok

def ar1_phi(anom):
    a0, a1 = anom[:, :-1], anom[:, 1:]; ok = np.isfinite(a0) & np.isfinite(a1)
    phi = np.full(len(anom), np.nan)
    for i in range(len(anom)):
        if ok[i].sum() >= 10:
            phi[i] = np.corrcoef(a0[i, ok[i]], a1[i, ok[i]])[0, 1]
    return np.clip(np.nan_to_num(phi, nan=0.0), -0.95, 0.95), phi

def ar_synth(Yld, trend, anom, signal, share, phi, rng):
    sd = np.nanstd(anom, 1, keepdims=True); u = rng.standard_normal(Yld.shape); e = np.empty_like(u); e[:, 0] = u[:, 0]
    for t in range(1, Yld.shape[1]):
        e[:, t] = phi * e[:, t - 1] + np.sqrt(1 - phi ** 2) * u[:, t]
    z = np.zeros_like(Yld) if signal is None else (signal - np.nanmean(signal, 1, keepdims=True)) / np.nanstd(signal, 1, keepdims=True)
    return np.where(np.isfinite(Yld), trend + sd * (np.sqrt(share) * z + np.sqrt(1 - share) * e), np.nan)

def plants(data_dir):
    uc = unit_checks(); t0 = time.time(); S = A.setup(data_dir); L = B.ledger(); Ac = S["A"]
    phi, phi_raw = ar1_phi(Ac["yield_anomaly"])
    for a, (lags, st) in ARMS.items():
        sig = None if lags is None else np.mean(S["L6"][list(lags)], 0); sh = 0.0 if lags is None else E.BENCH_SHARE
        r = np.random.default_rng(); r.bit_generator.state = S["st"][st]
        y_iid = E.synth(Ac["Yield"], Ac["yield_trend"], Ac["yield_anomaly"], sig, sh, r)[0]
        y_ar = ar_synth(Ac["Yield"], Ac["yield_trend"], Ac["yield_anomaly"], sig, sh, phi, np.random.default_rng(A.fresh(AR_SEED, st)))
        for noise, ys in (("iid", y_iid), ("ar1", y_ar)):
            if noise == "ar1" or a in GATE_ARMS:
                PL[(a, noise, "exch")] = (ys, S["X6"], S["L6"], A.fresh(E.BENCH_SEED, st), "exch")
            PL[(a, noise, "shift")] = (ys, S["X6"], S["L6"], A.fresh(PLANT_DEP_SEED, st), "shift")

    ks = sorted(PL, key=lambda k: (k[0] != "noise", not (k[1] == "iid" and k[2] == "exch"), k))
    B.log(f"{len(ks)} plant jobs; phi mean {np.nanmean(phi_raw):.3f}")
    R = A.pool_cached(plant_job, ks, "dep_null_plants", extra=(os.path.abspath(__file__),))
    g = {}
    for a in GATE_ARMS:
        s = summ(R[(a, "iid", "exch")]["d"], S["Mc"]); pre = f"dur.m6plant.{a}"
        g[f"iid.exch.{a}"] = B.close([s["mean"]] + s["ci"], [L[pre + ".mean"]["value"]] + L[pre + ".ci"]["value"], TOL)
    g = {k: dict(pass_=bool(v[0]), max_abs_diff=v[1]) for k, v in g.items()}
    ok = all(v["pass_"] for v in g.values()) and all(np.nanmax(np.abs(o["d"])) > VALID for o in R.values())
    B.log(json.dumps(g))
    assert ok, "plant gate failed: nothing written"
    cells = {f"{n}.{ref}": {a: dict(summ(R[(a, n, ref)]["d"], S["Mc"]), raw_gain_mean=R[(a, n, ref)]["raw_gain_mean"],
                                    null_cost_mean=R[(a, n, ref)]["perm_gain_mean"]) if (a, n, ref) in R else
                                dict(mean=L[f"dur.m6plant.{a}.mean"]["value"], ci=L[f"dur.m6plant.{a}.ci"]["value"],
                                     side=HB.side(L[f"dur.m6plant.{a}.ci"]["value"]), source=f"published dur.m6plant.{a}") for a in ARMS}
             for n in ("iid", "ar1") for ref in ("exch", "shift")}
    fp = phi_raw[np.isfinite(phi_raw)]
    out = dict(item="planted arms with iid and AR(1) noise under the exchangeable and circular-shift references",
               inputs_sha256=S["sha"], gates=g, share=E.BENCH_SHARE,
               phi=dict(n=int(fp.size), mean=float(fp.mean()), median=float(np.median(fp)), q25_q75=[float(np.percentile(fp, 25)), float(np.percentile(fp, 75))],
                        share_clipped=float(np.mean(np.abs(fp) > 0.95)), n_set_zero=int(np.sum(~np.isfinite(phi_raw)))),
               cells=cells, unit_checks=uc,
               validity_control=dict(rule="the no-signal arm with iid noise under the circular-shift reference must span zero; "
                                          "otherwise the shift reference is not a no-association reference here",
                                     side=cells["iid.shift"]["noise"]["side"], ci=cells["iid.shift"]["noise"]["ci"]),
               frozen=dict(plant_dep_seed=PLANT_DEP_SEED, ar_seed=AR_SEED, min_shift=MIN_SHIFT),
               seconds=dict(total=time.time() - t0, workers=A.WORKERS))
    with open(os.path.join(OUT, "duration_dependence_reference_plants.json"), "w") as fh:
        json.dump(B.jsonable(out), fh, indent=1)
    B.log(json.dumps({c: {a: (round(v["mean"], 4), v["side"]) for a, v in arms.items()} for c, arms in cells.items()}))
    return ok

def keys():
    k = {}; line = "duration_dependence_reference.py:{}"
    def put(key, value, definition, n, unit, src, fn):
        k[key] = dict(value=value, definition=definition + "; computed by duration_dependence_reference.py",
                      n=n, source=A.REL + src, line=line.format(fn), unit=unit)
    REFD = dict(shift=("200 circular shifts of each county's yield anomaly over its finite years (shift drawn uniformly from 5 to n-5 years, "
                       f"seed SeedSequence({DEP_SEED}) child per crop, first sub-stream), trend restored"),
                block=("200 permutations of whole five-year chunks of each county's yield anomaly over its finite years (chunks from the first "
                       f"finite year, the last shorter; seed SeedSequence({DEP_SEED}) child per crop, second sub-stream), trend restored"))
    stb = "95% joint state-bootstrap interval (2,000 draws, seed 20261116, 40 states)"
    ybk = "95% interval with years resampled in the 15 five-year blocks (2,000 draws, seed 20261116), every state present, fold models and reference draws kept"
    for stage, fn in OUTF.items():
        f = os.path.join(OUT, fn)
        if not os.path.exists(f):
            continue
        e = json.load(open(f)); assert all(v["pass_"] for v in e["gates"].values())
        for c, refs in e["crops"].items():
            q = f"{c}: 6-month ESMI 0-7 cm against the best of its six 1-month values chosen inside each training fold, blocked cross-validated R2"
            for ref in [x for x in refs if x != "exch"]:
                r = refs[ref]; d = REFD[ref]
                put(f"dur.{c}.{ref}_ref.mean", r["mean"], f"{q}; raw gain minus its mean over {d}; cross-county mean", r["n"], "R2", fn, "run")
                put(f"dur.{c}.{ref}_ref.ci", r["ci"], f"{stb} of dur.{c}.{ref}_ref.mean", r["n"], "R2", fn, "run")
                put(f"dur.{c}.{ref}_ref.yearblock.ci", r["yearblock_ci"], f"{ybk}, of dur.{c}.{ref}_ref.mean", r["n"], "R2", fn, "run")
                put(f"dur.{c}.{ref}_ref.null_cost.mean", r["null_cost_mean"], f"{q}; mean gain over {d}; cross-county mean (the null selection cost under this reference)", r["n"], "R2", fn, "run")
                m = r["minus_exch"]
                put(f"dur.{c}.{ref}_ref.minus_exch.mean", m["mean"], f"{q}; per county, the gain calibrated by {d}, minus the gain calibrated by the record's 200 exchangeable permutations; cross-county mean", m["n"], "R2", fn, "run")
                put(f"dur.{c}.{ref}_ref.minus_exch.ci", m["ci"], f"{stb} of dur.{c}.{ref}_ref.minus_exch.mean", m["n"], "R2", fn, "run")
                put(f"dur.{c}.{ref}_ref.minus_exch.yearblock.ci", m["yearblock_ci"], f"{ybk}, of dur.{c}.{ref}_ref.minus_exch.mean", m["n"], "R2", fn, "run")
    f = os.path.join(OUT, "duration_dependence_reference_plants.json")
    if os.path.exists(f):
        e = json.load(open(f)); assert all(v["pass_"] for v in e["gates"].values())
        ph = e["phi"]
        put("dur.m6plant_ar1.phi", dict(mean=ph["mean"], median=ph["median"], q25_q75=ph["q25_q75"]),
            "AR(1) coefficient of the planted noise: per corn county, lag-1 Pearson autocorrelation of the yield anomaly over consecutive finite years "
            f"(counties with 10 or more pairs; others set to 0, clipped to [-0.95, 0.95]); distribution over {ph['n']} counties", ph["n"], "phi", "duration_dependence_reference_plants.json", "plants")
        for cell, arms in e["cells"].items():
            n_, ref = cell.split(".")
            if (n_, ref) == ("iid", "exch"):
                continue
            nd = ("iid noise (the draws)" if n_ == "iid" else f"unit-variance stationary AR(1) noise with the per-county phi of dur.m6plant_ar1.phi (seed SeedSequence({AR_SEED}), one child per stream)")
            rd = ("the arm's exchangeable 200-permutation stream" if ref == "exch" else
                  f"200 circular shifts of each county's synthetic anomaly (shift from 5 to n-5 years; seed SeedSequence({PLANT_DEP_SEED}), one child per stream)")
            for a, v in arms.items():
                lags = ARMS[a][0]; sig = ("no signal" if lags is None else f"5% of the variance on lag {lags[0]}" if len(lags) == 1 else
                       f"5% of the variance on the mean of lags {lags[0]} to {lags[-1]}")
                pre = f"dur.m6plant_{n_}_{ref}.{a}" if n_ == "ar1" or ref != "exch" else None
                what = (f"planted control on the 2,099 corn counties, real 0-7 cm ESMI, 6-month test, {sig}, {nd}; calibrated by {rd}; "
                        "cross-county mean calibrated gain")
                put(pre + ".mean", v["mean"], what, v["n"], "R2", "duration_dependence_reference_plants.json", "plants")
                put(pre + ".ci", v["ci"], f"95% corn-state bootstrap interval (2,000 draws, seed 20261116) of {pre}.mean", v["n"], "R2", "duration_dependence_reference_plants.json", "plants")
    return k

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "selftest":
        sys.exit(0 if run(sys.argv[2], None) else 1)
    if st == "run":
        sys.exit(0 if run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "main") else 1)
    if st == "plants":
        sys.exit(0 if plants(sys.argv[2]) else 1)
    if st == "keys":
        A.publish(keys(), "--publish" in sys.argv)
