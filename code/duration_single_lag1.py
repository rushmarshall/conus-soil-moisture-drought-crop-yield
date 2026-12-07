"""Planted signal confined to the month before the evaluation month (lag 1) at the 6-month test, the month of highest corn skill
in Table S1 part (d): signal shares 0.05, 0.10 and 0.20 in every corn county, and the mixtures of duration_mixture.py with lag 1
in place of lag 0 in the counties without the build-up.

Uses duration_buildup_lag.py (setup, plant, summarise, pool_cached, keys_from, publish) and the masks and signed pattern of
duration_mixture.py. Corn counties, real 0-7 cm ESMI, synthetic yields, 200 permutations, 2,000 corn-state bootstrap draws; the
single month on the noise draw and permutation stream of the published single-month arms (spring), the mixtures on those of the
even arm. A mixture is the county-wise recombination of its two pure arms (the gain is per county).
Gates before any value is written: the single month at lag 0 at the three shares and the two published mixtures of the
four-month build-up with lag 0 reproduce within 1e-9; the lag-0 arm on the wrong noise draw is refused; one lag-1 mixture
computed directly equals its recombination exactly.
Beside the gain, the skill of the 6-month index minus that of the evaluation month and of lag 1 in the same plants, and both at
the share that matches the observed corn skill at lag 1 (linear between the two shares that bracket it).
Usage: duration_single_lag1.py run DATA_DIR ; duration_single_lag1.py keys [--publish]      (after duration_mixture.py and month_by_month_skill.py)
Writes results/duration_robustness/duration_single_lag1.json and, for the keys, _s0p10 and _s0p20.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json, os, sys, time
import duration_buildup_lag as A
import duration_mixture as M
from duration_buildup_lag import HB, B, np

STEM = "duration_single_lag1"
PURE = {"build4": ((0, 1, 2, 3), "build4_lag0"), "even": (tuple(range(6)), "even"), "signed": ("signed", "signed_all")}
TOL = 1e-9


def put_plant(S, key, sig, stream, share):
    r = np.random.default_rng(); r.bit_generator.state = S["st"][stream]; a = S["A"]
    Ys = A.E.synth(a["Yield"], a["yield_trend"], a["yield_anomaly"], sig, share, r)[0]
    HB.PLANTS[key] = (Ys, S["X6"], S["L6"], A.fresh(A.E.BENCH_SEED, stream))


def est(v, Mc):
    return dict(mean=float(np.nanmean(v)), ci=B.ci95(B.bmean(v, Mc)), n=int(np.isfinite(v).sum()))


def run(data_dir):
    t0 = time.time(); S = A.setup(data_dir); L6, Mc, led = S["L6"], S["Mc"], B.ledger()
    C = len(S["A"]["Yield"])
    order = np.random.default_rng(M.MIX_SEED).permutation(C)
    masks = {f"p{int(round(100 * q))}": np.isin(np.arange(C), order[:int(round(q * C))]) for q in M.MIX_SHARES}
    sig = dict(build4=np.mean(L6[[0, 1, 2, 3]], 0), even=np.mean(L6, 0), signed=np.tensordot(M.SIGNED, L6, 1))
    ks = []
    def add(key, s, stream, share):
        put_plant(S, key, s, stream, share); ks.append(key)
    for sh in A.SHARES:
        add((sh, "single_lag0", "spring"), L6[0], "spring", sh); add((sh, "single_lag1", "spring"), L6[1], "spring", sh)
    add((0.05, "single_lag0", "even"), L6[0], "even", 0.05); add((0.05, "single_lag1", "even"), L6[1], "even", 0.05)
    for b in PURE:
        add((0.05, b, "even"), sig[b], "even", 0.05)
    add((0.05, "build4_p25_direct", "even"), np.where(masks["p25"][:, None], sig["build4"], L6[1]), "even", 0.05)
    P = A.pool_cached(HB.plant_job, ks, STEM)

    g = {}
    for sh in A.SHARES:
        g[f"single_lag0{A.TAG[sh] or '_s0p05'}"] = B.close(A.flat(A.summarise(P[(sh, "single_lag0", "spring")], Mc, (0,))), A.published(led, f"dur.m6plant{A.TAG[sh]}.single_lag0"), TOL)
    w = B.close(A.flat(A.summarise(P[(0.05, "single_lag0", "even")], Mc, (0,))), A.published(led, "dur.m6plant.single_lag0"), TOL)
    g["wrong_stream_refused"] = (not w[0], w[1])
    def mixed(b, m, lag):
        x, y = P[(0.05, b, "even")], P[(0.05, f"single_lag{lag}", "even")]
        return dict(d=np.where(m, x["d"], y["d"]), r6=np.where(m, x["r6"], y["r6"]), rj=np.where(m[None], x["rj"], y["rj"]), raw_gain_mean=None, perm_gain_mean=None)
    for q, m in masks.items():
        g[f"build4_{q}_lag0"] = B.close(A.flat(A.summarise(mixed("build4", m, 0), Mc, None)), A.published(led, f"dur.m6mix.build4_{q}"), TOL)
    g["direct_equals_recombined"] = (bool(np.array_equal(P[(0.05, "build4_p25_direct", "even")]["d"], mixed("build4", masks["p25"], 1)["d"], equal_nan=True)), None)
    g = {k: dict(pass_=bool(v[0]), max_abs_diff=v[1]) for k, v in g.items()}; B.log(json.dumps(g))
    assert all(v["pass_"] for v in g.values()), "a control failed: nothing written"

    obs = {k: led[f"monthskill.corn.l0_7.{k}.cvr2.mean"]["value"] for k in ("lag0", "lag1", "m6")}
    r6, rj = HB.fixed_lag_r2(S["A"]["Yield"], S["X6"], L6); B.LAGS = 6                     # the recorded yields
    assert abs(np.nanmean(r6) - obs["m6"]) < 1e-12 and abs(np.nanmean(rj[0]) - obs["lag0"]) < 1e-12 and abs(np.nanmean(rj[1]) - obs["lag1"]) < 1e-12
    U, cnt = B.draws(set(S["cs"].FIPS // 1000))                                              # the joint draws of the reference test
    obs["m6_minus_lag0"] = est(r6 - rj[0], B.mult(U, cnt, A.H.DATA["corn"]["fips"] // 1000))
    skill, single = {}, {}
    for sh in A.SHARES:
        for a in ("single_lag0", "single_lag1"):
            o = P[(sh, a, "spring")]
            skill[f"{a}/{sh}"] = dict(m6=est(o["r6"], Mc), lag0=est(o["rj"][0], Mc), lag1=est(o["rj"][1], Mc), m6_minus_lag0=est(o["r6"] - o["rj"][0], Mc), m6_minus_lag1=est(o["r6"] - o["rj"][1], Mc))
        single[sh] = A.summarise(P[(sh, "single_lag1", "spring")], Mc, (1,))
    sk = [skill[f"single_lag1/{sh}"]["lag1"]["mean"] for sh in A.SHARES]
    matched = None
    for i in range(len(sk) - 1):
        if sk[i] <= obs["lag1"] <= sk[i + 1]:
            w = (obs["lag1"] - sk[i]) / (sk[i + 1] - sk[i]); mix = lambda f: float((1 - w) * f(A.SHARES[i]) + w * f(A.SHARES[i + 1]))
            matched = dict(share=mix(lambda s: s), bracket=[A.SHARES[i], A.SHARES[i + 1]], gain=mix(lambda s: single[s]["mean"]),
                           **{k: mix(lambda s: skill[f"single_lag1/{s}"][k]["mean"]) for k in ("m6", "lag0", "lag1", "m6_minus_lag0", "m6_minus_lag1")})
    mixes = {"single_lag1_evenstream": A.summarise(P[(0.05, "single_lag1", "even")], Mc, (1,))}
    for b in PURE:
        for q, m in masks.items():
            mixes[f"{b}_{q}_lag1"] = A.summarise(mixed(b, m, 1), Mc, None)
    for sh in A.SHARES:
        out = dict(item="single month one month before the evaluation month, 6-month test", share=sh, inputs_sha256=S["sha"], gates=g, plant6_reproduced=True,
                   resolution_limit_months=None, plants={"6": {"single_lag1": single[sh]}})
        if sh == 0.05:
            out.update(skill=skill, observed=obs, matched=matched, mixtures=mixes, seconds=time.time() - t0)
        with open(os.path.join(A.OUT, f"{STEM}{A.TAG[sh]}.json"), "w") as f:
            json.dump(B.jsonable(out), f, indent=1)
    print(json.dumps(B.jsonable(dict(single={s: (p["mean"], p["ci"], p["side"], p["selection_free_mean"], p["selection_free_ci"], p["fixed_lag"]) for s, p in single.items()}, matched=matched, observed=obs,
                                     skill=skill, mixtures={k: (p["mean"], p["ci"], p["side"]) for k, p in mixes.items()})), indent=1))


def keys():
    k = A.keys_from(STEM, STEM + ".py", "", {("6", "single_lag1")})
    e = json.load(open(os.path.join(A.OUT, STEM + ".json"))); src, ln = A.REL + STEM + ".json", STEM + ".py:run"
    def put(key, value, definition, n, unit="R2"):
        k[key] = dict(value=value, definition=definition, n=n, source=src, line=ln, unit=unit)
    ci = "95% corn-state bootstrap interval (2,000 draws, seed 20261116) of that mean"
    what = {"m6": "the 6-month ESMI", "lag0": "the 1-month ESMI in the evaluation month", "lag1": "the 1-month ESMI one month before it",
            "m6_minus_lag0": "the 6-month ESMI minus that of the 1-month ESMI in the evaluation month", "m6_minus_lag1": "the 6-month ESMI minus that of the 1-month ESMI one month before it"}
    for sh in A.SHARES:
        for q, v in e["skill"][f"single_lag1/{sh}"].items():
            pre = f"dur.m6plant{A.TAG[sh]}.single_lag1.skill.{q}"
            put(pre + ".mean", v["mean"], f"planted control, corn counties, signal on lag 1 at share {sh:.2f}: cross-county mean blocked cross-validated R2 of {what[q]}", v["n"]); put(pre + ".ci", v["ci"], ci, v["n"])
    for q, v in e["matched"].items():
        put(f"dur.m6plant_matched.single_lag1.{q}", v, "planted signal on lag 1 at the share whose lag-1 skill equals the observed corn skill (monthskill.corn.l0_7.lag1.cvr2.mean), linear between the two shares that bracket it: "
            + dict(what, share="that share", bracket="the two shares", gain="the calibrated 6-month gain")[q], 2099, "share" if q in ("share", "bracket") else "R2")
    o = e["observed"]["m6_minus_lag0"]
    put("monthskill.corn.l0_7.m6_minus_lag0.mean", o["mean"], "corn, recorded yields: cross-county mean blocked cross-validated R2 of the 6-month ESMI minus that of the 1-month ESMI in the evaluation month, on the same rows and folds", o["n"])
    put("monthskill.corn.l0_7.m6_minus_lag0.ci", o["ci"], "95% joint state-bootstrap interval (2,000 draws, seed 20261116, the draws of the reference test) of that mean", o["n"])
    for a, p in e["mixtures"].items():
        pre = f"dur.m6mix.{a}"
        txt = "signal on lag 1 in every county, noise draw and permutation stream of the even arm" if a.startswith("single") else f"mixture of duration_mixture.py ({a[:-5]}) with lag 1 in place of lag 0 in the counties without the build-up"
        put(pre + ".mean", p["mean"], f"planted control, corn counties, share 0.05, 6-month test: {txt}; cross-county mean permutation-calibrated gain", p["n"])
        put(pre + ".ci", p["ci"], ci, p["n"]); put(pre + ".side", p["side"], f"reading of {pre}.ci: gain, loss or spans", p["n"], "label")
    return k


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "run":
        run(sys.argv[2])
    elif st == "keys":
        A.publish(keys(), "--publish" in sys.argv)
    else:
        sys.exit(f"unknown stage {st!r}")
