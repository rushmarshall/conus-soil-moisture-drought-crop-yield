"""State counts, effective state clusters and few-cluster intervals behind the Table S1 part (b) gain intervals, and the
crop-area weighted sorghum gain without Texas and without Kansas.

Reads the per-county gains that gain_s1b_rows.py rebuilt and gated (every row reproduces its
published mean and 2,000-draw state-bootstrap interval within 1e-12; the row is re-checked here before use).
For every crop and row: counties, states, and the Kish effective number of states, (sum_s W_s)^2 / sum_s W_s^2, with W_s the
state's county count (unweighted rows) or crop area of its counties (crop-area weighted rows); a row whose gains were not
rebuilt (gain_s1b_rows FULL) is counted on the counties it holds, a count gated on the published n. For the aridity and
sign strata of every crop (gain_strata.strata, imported) the same, gated on the published counts, states, means and
intervals. For every row and resolved stratum of sorghum and cotton and every crop-area weighted row, three few-cluster
intervals of the (weighted) cross-county mean with states as clusters: (1) wild cluster bootstrap, restricted (WCR), with
the CR1 cluster-robust t statistic, test inversion, Webb six-point weights (9,999 draws, seed 20261204); (2) the same with
Rademacher weights, every one of the 2^G sign vectors enumerated when G <= 16 (no interval when G <= 5, where the smallest
attainable p, 2 / 2^G, exceeds 5%); (3) delete-one-state jackknife, mean plus
or minus t(G - 1, 0.975) times the jackknife standard error. Year-block rows resample 15 five-year blocks, not states, and
are not part of this check. A row is read as not significant when a few-cluster interval spans zero.
Controls: a planted null (each county's gain minus the weighted mean, so the estimate is exactly zero) must give p = 1 at
zero; a planted shift of +0.1 must move each interval by 0.1 (within 1e-6) and resolve it above zero; a 1e-9 shift of every
county must be refused by the reproduction gate.
Usage: gain_few_clusters.py selftest | run | numbers [--publish]      (after gain_s1b_rows.py build)
Writes results/statistics/gain_few_clusters.json.
"""
import os as _os, sys as _sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import PUBLISHED, published_values
import hashlib, itertools, json, os, sys
import numpy as np
from scipy import stats
import gain_s1b_rows as GR
from gain_s1b_rows import B
import gain_strata as GS

FN = "gain_few_clusters.json"
OUT = os.path.join(B.R2, "statistics")
WEBB_N, WEBB_SEED, ALPHA, TOL = 9999, 20261204, 0.05, 1e-12
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
WILD_CROPS = ("sorghum", "cotton")
DROP = {"sorghum": (48, 20)}

def kish(W):
    W = np.asarray(W, float); return float(W.sum() ** 2 / (W ** 2).sum())

def clusters(d, w, st):
    f = np.isfinite(d); d, w, st = d[f], w[f], st[f]
    g, inv = np.unique(st, return_inverse=True)
    Wg = np.bincount(inv, w); Dg = np.bincount(inv, w * d)
    return g, Wg, Dg

def wild(Wg, Dg, V, grid_halfwidth=12.0, want_ci=True):
    G = len(Wg); Wt = Wg.sum(); mu = Dg.sum() / Wt
    s = Dg - mu * Wg; se = np.sqrt(G / (G - 1) * (s ** 2).sum()) / Wt
    def p(mu0):
        U = Dg - mu0 * Wg
        ms = mu0 + (V @ U) / Wt
        ss = V * U[None] - (ms - mu0)[:, None] * Wg[None]
        with np.errstate(invalid="ignore", divide="ignore"):
            ts = (ms - mu0) / (np.sqrt(G / (G - 1) * (ss ** 2).sum(1)) / Wt)
        t0 = (mu - mu0) / se
        return float(np.mean(np.abs(ts) >= abs(t0) - 1e-12))
    def edge(sign):
        lo, hw = mu, grid_halfwidth
        while p(mu + sign * hw * se) >= ALPHA:
            hw *= 2
            assert hw <= 1e4, "no rejection within 1e4 standard errors"
        hi = mu + sign * hw * se
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if p(mid) >= ALPHA:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    if not want_ci:
        return dict(ci=None, p_zero=p(0.0), mean=float(mu), cr1_se=float(se))
    return dict(ci=sorted([edge(-1), edge(1)]), p_zero=p(0.0), mean=float(mu), cr1_se=float(se))

def jack(Wg, Dg):
    G = len(Wg); Wt = Wg.sum(); mu = Dg.sum() / Wt
    m = (Dg.sum() - Dg) / (Wt - Wg); se = np.sqrt((G - 1) / G * ((m - m.mean()) ** 2).sum()); t = stats.t.ppf(0.975, G - 1)
    return dict(ci=[float(mu - t * se), float(mu + t * se)], se=float(se), df=G - 1)

def weight_sets(G, rng):
    rad = np.array(list(itertools.product((-1.0, 1.0), repeat=G))) if G <= 16 else rng.choice((-1.0, 1.0), size=(WEBB_N, G))
    return WEBB[rng.integers(0, 6, size=(WEBB_N, G))], rad

def few(d, w, st, rng):
    g, Wg, Dg = clusters(d, w, st)
    Vw, Vr = weight_sets(len(g), rng)
    a, b = wild(Wg, Dg, Vw), wild(Wg, Dg, Vr, want_ci=2.0 / 2 ** len(g) <= ALPHA)
    rad = dict(ci=b["ci"], p_zero=b["p_zero"], enumerated=bool(len(g) <= 16))
    if 2.0 / 2 ** len(g) > ALPHA:
        rad.update(ci=None, note=f"not defined: with G = {len(g)} the smallest attainable p is {2.0 / 2 ** len(g):.3f}")
    return dict(n_states=int(len(g)), wild_webb=dict(ci=a["ci"], p_zero=a["p_zero"]),
                wild_rademacher=rad, jackknife_t=jack(Wg, Dg))

def reading(ci):
    if ci is None:
        return "not defined"
    return "above zero" if ci[0] > 0 else ("below zero" if ci[1] < 0 else "spans zero")

def analyse(check_only=False):
    pub = published_values(); U, cnt = GR.state_draws()
    out, gate = {}, {}
    for c in B.CROPS:
        r, _, bg = GR.load(c); fips = r["fips"]; st = fips // 1000; M = B.mult(U, cnt, st); w = r["w"]
        out[c] = {}
        for row, (km, kc, wt, nm) in GR.rowspec(c).items():
            if km not in pub:
                continue
            if nm not in r:
                f = r["mask__" + nm]
                gate[f"{c}.{row}"] = bool(bg["gate"][c][row]["pass_"] and bg["gate"][c][row]["n"] == int(f.sum()))
                g, Wg, _ = clusters(np.where(f, 0.0, np.nan), w if wt else np.ones(len(f)), st)
                out[c][row] = dict(n_counties=int(f.sum()), n_states=int(len(g)), kish_states=kish(Wg), weighted=bool(wt), counts_only=True)
                continue
            d = r[nm]; ww = w if wt else None
            s = GR.summ(d, M, ww)
            dev = float(np.max(np.abs(np.subtract([s["mean"]] + s["ci"], [pub[km]["value"]] + pub[kc]["value"]))))
            gate[f"{c}.{row}"] = bool(dev <= TOL)
            f = np.isfinite(d); g, Wg, _ = clusters(d, w if wt else np.ones_like(d), st)
            e = dict(mean=s["mean"], ci_state_bootstrap=s["ci"], n_counties=int(f.sum()), n_states=int(len(g)),
                     kish_states=kish(Wg), weighted=bool(wt), reading_state_bootstrap=reading(s["ci"]))
            if not check_only and (c in WILD_CROPS or wt):
                rng = np.random.default_rng([WEBB_SEED, B.CROPS.index(c), list(GR.rowspec(c)).index(row)])
                e.update(few(d, w if wt else np.ones_like(d), st, rng))
                e["reading_few_cluster"] = {k: reading(e[k]["ci"]) for k in ("wild_webb", "wild_rademacher", "jackknife_t")}
            out[c][row] = e
        cs = B.county_set(); q = cs[cs.crop == c]
        out[c]["county_set"] = dict(n_states=int(q.State_FIPS.nunique()), kish_states_counties=kish(q.groupby("State_FIPS").size().values),
                                    kish_states_area=kish(q.groupby("State_FIPS").crop_weight_km2.sum().values))

        S = GS.strata(c, fips); P = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
        for nm, m in S.items():
            dm = np.where(m, r["record"], np.nan); f = np.isfinite(dm); g, Wg, _ = clusters(dm, np.ones_like(dm), st)
            ok = GS.resolved(int(f.sum()), int(len(g)))
            e = dict(n_counties=int(f.sum()), n_states=int(len(g)), kish_states=kish(Wg), resolved=ok)
            gk = [int(f.sum()) == pub[f"{P}.{nm}.mean"]["n"], int(len(g)) == pub[f"{P}.{nm}.n_states"]["value"]]
            if ok:
                ci = B.ci95(B.bmean(dm, M)); e.update(mean=float(np.mean(dm[f])), ci_state_bootstrap=ci, reading_state_bootstrap=reading(ci))
                gk.append(float(np.max(np.abs(np.subtract([e["mean"]] + ci, [pub[f"{P}.{nm}.mean"]["value"]] + pub[f"{P}.{nm}.ci"]["value"])))) <= TOL)
                if not check_only and c in WILD_CROPS:
                    rng = np.random.default_rng([WEBB_SEED, B.CROPS.index(c), 50 + list(S).index(nm)])
                    e.update(few(dm, np.ones_like(dm), st, rng))
                    e["reading_few_cluster"] = {k: reading(e[k]["ci"]) for k in ("wild_webb", "wild_rademacher", "jackknife_t")}
            gate[f"{c}.stratum.{nm}"] = bool(all(gk))
            out[c][f"stratum.{nm}"] = e

    r, _, _ = GR.load("sorghum"); st = r["fips"] // 1000; M = B.mult(U, cnt, st)
    for s_ in DROP["sorghum"]:
        keep = st != s_
        for row, wt in (("reference", None), ("weighted", r["w"])):
            d = np.where(keep, r["record"], np.nan); sm = GR.summ(d, M, wt)
            g, Wg, _ = clusters(d, r["w"] if wt is not None else np.ones_like(d), st)
            e = dict(mean=sm["mean"], ci_state_bootstrap=sm["ci"], n_counties=sm["n"], n_states=int(len(g)), kish_states=kish(Wg),
                     weighted=wt is not None, reading_state_bootstrap=reading(sm["ci"]))
            if not check_only:
                rng = np.random.default_rng([WEBB_SEED, 99, int(s_), int(wt is not None)])
                e.update(few(d, r["w"] if wt is not None else np.ones_like(d), st, rng))
                e["reading_few_cluster"] = {k: reading(e[k]["ci"]) for k in ("wild_webb", "wild_rademacher", "jackknife_t")}
            out["sorghum"][f"{row}.without_state_{s_}"] = e
    return out, gate

def controls():
    pub = published_values(); U, cnt = GR.state_draws()
    r, _, _ = GR.load("sorghum"); st = r["fips"] // 1000; w = r["w"]; d = r["record"]
    g, Wg, Dg = clusters(d, w, st); mu = Dg.sum() / Wg.sum()
    rng = np.random.default_rng(1)
    nul = few(d - mu, w, st, rng)
    base = few(d, w, st, np.random.default_rng(1)); sh = few(d + 0.1, w, st, np.random.default_rng(1))
    shift_ok = all(abs((sh[k]["ci"][i] - base[k]["ci"][i]) - 0.1) <= 1e-6 for k in ("wild_webb", "wild_rademacher", "jackknife_t") for i in (0, 1))
    shift_resolved = all(sh[k]["ci"][0] > 0 for k in ("wild_webb", "wild_rademacher", "jackknife_t"))
    null_p1 = nul["wild_webb"]["p_zero"] == 1.0 and nul["wild_rademacher"]["p_zero"] == 1.0
    M = B.mult(U, cnt, st); d1 = d + 1e-9
    km, kc = GR.rowspec("sorghum")["reference"][:2]; s = GR.summ(d1, M)
    refused = float(np.max(np.abs(np.subtract([s["mean"]] + s["ci"], [pub[km]["value"]] + pub[kc]["value"])))) > TOL
    res = dict(null_p_zero_is_1=bool(null_p1), shift_moves_intervals_by_0p1=bool(shift_ok), shift_resolved_above_zero=bool(shift_resolved),
               perturbed_1e9_refused=bool(refused))
    res["pass_"] = all(res.values()); return res

def selftest():
    _, gate = analyse(check_only=True); ctl = controls()
    res = dict(rows_reproduced=sum(gate.values()), rows=len(gate), all_reproduced=all(gate.values()), controls=ctl,
               pass_=bool(all(gate.values()) and ctl["pass_"]))
    print(json.dumps(res)); return res

def run():
    st_ = selftest(); assert st_["pass_"], st_
    out, gate = analyse()
    res = dict(selftest=st_, rows_cache_gate=json.load(open(os.path.join(GR.CACHE, "build_gate.json")))["pass_"],
               gain_strata_sha256=hashlib.sha256(open(GS.__file__, "rb").read()).hexdigest(),
               wild=dict(webb_draws=WEBB_N, seed=WEBB_SEED, rademacher="all 2^G vectors when G <= 16", statistic="WCR, CR1 t, test inversion at 5%"),
               crops=out)
    json.dump(B.jsonable(res), open(os.path.join(OUT, FN), "w"), indent=1)
    for c in ("sorghum", "cotton"):
        for row, e in out[c].items():
            if "wild_webb" in e:
                B.log(f"{c} {row}: SB {e.get('ci_state_bootstrap', e.get('ci'))} webb {e['wild_webb']['ci']} rad {e['wild_rademacher']['ci']} jack {e['jackknife_t']['ci']} G={e['n_states']} kish={e.get('kish_states')}")

def keys():
    d = json.load(open(os.path.join(OUT, FN))); assert d["selftest"]["pass_"]
    src, ln = f"results/statistics/{FN}", "gain_few_clusters.py:analyse"
    fewdef = ("; few-cluster intervals of the (weighted) cross-county mean with states as clusters: wild cluster bootstrap (restricted, CR1 t, "
              f"test inversion at 5%) with Webb six-point weights ({WEBB_N} draws, seed {WEBB_SEED}) and with Rademacher weights (all 2^G vectors "
              "when G <= 16), each with its p-value at zero, and the delete-one-state jackknife interval (t on G - 1 degrees of freedom)")
    k = {}
    for c, rows in d["crops"].items():
        cc = c.replace("_", " ")
        for row, e in rows.items():
            if row == "county_set":
                k[f"fewcl.{c}.county_set"] = dict(value=e, definition=f"{cc}: states of the county set and Kish effective number of states by county count and by crop area (all counties of results/panel/county_set.csv)", n=None, source=src, line=ln)
                continue
            v = {x: e[x] for x in ("n_counties", "n_states", "kish_states")}
            area = "crop area" if e.get("weighted") else "county count"
            if row.startswith("stratum."):
                df = f"{cc}, the {row[8:].replace('.', ' ')} stratum of gain_strata.py (reference test): counties, states and Kish effective number of states ((sum W_s)^2 / sum W_s^2, W_s the state's county count)"
            elif ".without_state_" in row:
                df = (f"{cc}, {'crop-area weighted ' if e.get('weighted') else ''}calibrated gain of the reference test with the counties of "
                      f"{'Texas' if row.endswith('48') else 'Kansas'} removed: counties, states, Kish effective number of states (W_s the state's {area}), "
                      "mean and 95% joint state-bootstrap interval on the same 2,000 draws (seed 20261116)")
            else:
                df = (f"{cc}, Table S1 (b) row '{row}': counties, states and Kish effective number of states ((sum W_s)^2 / sum W_s^2, W_s the state's "
                      f"{area}) behind its interval" + (" (counties with a finite observed gain; count equal to the published n)" if e.get("counts_only") else ""))
            if "mean" in e:
                v.update(mean=e["mean"], ci_state_bootstrap=e["ci_state_bootstrap"])
                if ".without_state_" not in row:
                    df += "; mean and 95% joint state-bootstrap interval (2,000 draws, seed 20261116) as published, reproduced within 1e-12"
            if "wild_webb" in e:
                v.update(wild_webb=e["wild_webb"], wild_rademacher=e["wild_rademacher"], jackknife_t=e["jackknife_t"]["ci"],
                         reading_few_cluster=e["reading_few_cluster"])
                df += fewdef
            k[f"fewcl.{c}.{row}"] = dict(value=v, definition=df, n=e["n_counties"], source=src, line=ln)
    return k

if __name__ == "__main__":
    s = sys.argv[1]
    if s == "selftest":
        sys.exit(0 if selftest()["pass_"] else 1)
    if s == "run":
        run()
    elif s == "numbers":
        k = keys(); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            print("appended", publish_values.append(k), PUBLISHED)
    if s not in ('selftest', 'run', 'numbers'):
        print("unknown stage", s); sys.exit(1)
