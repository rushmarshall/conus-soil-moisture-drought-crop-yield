"""Persistence of the 3-month ESMI behind the lead test. The lead test of county_statistics.py (stage cv) reads the 3-month ESMI 0-7 cm observed L = 0 to 3 months before each
county's crop month and finds the blocked cross-validated R2 of winter wheat nearly flat with L. Flat skill can arise from
information over earlier stages or from persistence of the index carrying the evaluation-month signal back to earlier
months. This step measures the persistence and tests each lead index after partialling on the lead-0 index.
Rules (fixed before any value below was computed):
 series   x_L = the 3-month ESMI 0-7 cm (county_index_monthly_r2.parquet) at L = 0, 1, 2, 3 months before the county's
          crop month (county_statistics.at_lag, the series of the lead test); y = the panel's yield_anomaly (the linearly
          detrended county yield); years 1950-2021 where the yield is finite.
 persistence  per county, the Pearson r of x_0 with x_L across years (L = 1, 2, 3), with at least 20 joint years
          (MIN_JOINT); the cross-county mean and its 95% joint state-bootstrap interval (the 2,000 draws of
          county_statistics.py, seed 20261116, union of the five crops' states). The 3-month windows of x_0 and x_L share
          3 - L months at L = 1 and 2, so their persistence is partly mechanical; at L = 3 the windows do not overlap.
 partial  per county, the partial correlation of y with x_L given x_0 (both residualized on x_0 by OLS with an intercept
          over the county's joint finite years, at least 20), L = 1, 2, 3; the cross-county mean with its interval on the
          same draws, the share of counties with p < 0.05 (t on n - 3 df) and with Benjamini-Hochberg significance at q 0.05
          within crop and lead; beside it the unpartialled mean county r of y with x_L on the same county-years.
 crops    the five crops; winter wheat also within the aridity classes of gain_strata.py (arid and semi-arid, aridity
          index below 0.5; humid, 0.65 or above; data/inputs/county_aridity_class.csv), whose county r differ in sign; a
          class is read only with at least 30 counties in at least 5 states.
Gates (any failure exits 1 and writes nothing):
 G1  the lead test recomputed here (county_statistics.cv_simple, block scheme, on x_L) reproduces the published
     cv.esmi.<crop>.l0_7.m03.lead<L>.cvr2_block and .ci for the five crops and four leads (|d| <= 1e-12).
 G2  synthetic: an AR(1) monthly series with phi 0.9 gives a lag-3 persistence of the 3-month mean near its theoretical
     value, and a yield built from x_0 alone gives a mean partial r with x_3 given x_0 within 0.02 of zero.
 Plant: --plant anchor reads x_L one month later (L - 1); G1 must refuse.
Output: results/statistics/lead_persistence.json and .log.
Usage: lead_persistence.py run [--plant anchor] | numbers [--dry] [--publish]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, RESULTS, published_values
import os, sys, json
import numpy as np
import pandas as pd
import county_statistics as B

ARID = os.path.join(ROOT, "data", "inputs", "county_aridity_class.csv")
OUT = os.path.join(RESULTS, "statistics", "lead_persistence.json")
LOG = os.path.join(RESULTS, "statistics", "lead_persistence.log")
LEADS = B.LEADS
S3 = f"{B.INDEX}_swvl1_m03"
CLASSES = (("arid_semiarid", None, 0.5), ("humid", 0.65, None))
MIN_N, MIN_STATES = 30, 5
TOL = 1e-12

def rows_r(X, Y):
    r, n = B.corr_rows(X, Y)
    return np.where(n >= B.MIN_JOINT, r, np.nan), n

def resid(Y, Z):
    ok = np.isfinite(Y) & np.isfinite(Z)
    n = ok.sum(1)
    Zz, Yz = np.where(ok, Z, 0.0), np.where(ok, Y, 0.0)
    mz, my = Zz.sum(1) / np.maximum(n, 1), Yz.sum(1) / np.maximum(n, 1)
    dz, dy = np.where(ok, Z - mz[:, None], 0.0), np.where(ok, Y - my[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (dz * dy).sum(1) / (dz * dz).sum(1)
    return np.where(ok, dy - b[:, None] * dz, np.nan)

def partial(y, xL, x0):
    ok = np.isfinite(y) & np.isfinite(xL) & np.isfinite(x0)
    yy, xx, zz = (np.where(ok, a, np.nan) for a in (y, xL, x0))
    r, n = B.corr_rows(resid(yy, zz), resid(xx, zz))
    r = np.where(n >= B.MIN_JOINT, r, np.nan)
    from scipy import stats
    with np.errstate(invalid="ignore", divide="ignore"):
        t = r * np.sqrt((n - 3) / np.clip(1 - r * r, 1e-300, None))
        p = 2 * stats.t.sf(np.abs(t), n - 3)
    r_raw, _ = B.corr_rows(yy, xx)
    return r, p, np.where(n >= B.MIN_JOINT, r_raw, np.nan)

def summ(v, M):
    f = np.isfinite(v)
    return dict(mean=float(np.nanmean(v)), ci=B.ci(B.boot_mean(v, M)), n=int(f.sum()))

def compute(plant=None):
    panel = B.load_panel()
    arrays, statesets = {}, []
    for c in B.CROPS:
        fips, st, A = B.crop_arrays(panel, c, ["Yield", "yield_anomaly"]); arrays[c] = (fips, st, A); statesets.append(set(st))
    U, cnt = B.state_draws(statesets)
    pub = published_values()
    arid = pd.read_csv(ARID, dtype={"FIPS": int}).set_index("FIPS").aridity_index
    gates, res = {}, {}
    for c in B.CROPS:
        fips, st, A = arrays[c]
        M = B.mult(U, cnt, st)
        evm = B.panel_eval(panel, c, fips)
        Mm = B.monthly_arrays(c, fips, [S3])[S3]
        X = {L: B.at_lag(Mm, evm, max(L - 1, 0) if plant == "anchor" else L) for L in LEADS}
        dev = []
        for L in LEADS:
            r2b, _ = B.cv_simple(A["Yield"], X[L], "block")
            k = f"cv.{B.INDEX}.{c}.l0_7.m03.lead{L}.cvr2_block"
            dev += [abs(float(np.nanmean(r2b)) - pub[k]["value"])] + list(np.abs(np.subtract(B.ci(B.boot_mean(r2b, M)), pub[k + ".ci"]["value"])))
        gates[f"G1.{c}"] = dict(n_values=len(dev), max_abs_dev=float(max(dev)), pass_=bool(max(dev) <= TOL))
        y = np.where(np.isfinite(A["Yield"]), A["yield_anomaly"], np.nan)
        x0 = np.where(np.isfinite(y), X[0], np.nan)
        a = arid.reindex(fips).values
        groups = [("all", np.ones(len(fips), bool))]
        if c == "winter_wheat":
            groups += [(k, np.isfinite(a) & (True if lo is None else a >= lo) & (True if hi is None else a < hi)) for k, lo, hi in CLASSES]
        for g, m in groups:
            n, nst = int(m.sum()), int(len(np.unique(st[m])))
            ent = dict(n_counties=n, n_states=nst, resolved=bool(g == "all" or (n >= MIN_N and nst >= MIN_STATES)))
            if ent["resolved"]:
                r0, _ = rows_r(np.where(m[:, None], x0, np.nan), y)
                ent["r_lead0"] = summ(r0, M)
                for L in LEADS[1:]:
                    xL = np.where(np.isfinite(y) & m[:, None], X[L], np.nan)
                    rp, _ = rows_r(np.where(m[:, None], x0, np.nan), xL)
                    pr, pp, rr = partial(np.where(m[:, None], y, np.nan), xL, x0)
                    f = np.isfinite(pr)
                    ent[f"lead{L}"] = dict(persistence=summ(rp, M), r_raw=summ(rr, M), partial_r=summ(pr, M),
                                           partial_share_p05=float(100 * (pp[f] < 0.05).mean()),
                                           partial_share_bh=float(100 * B.bh(np.where(f, pp, np.nan))[f].mean()),
                                           partial_share_pos=float(100 * (pr[f] > 0).mean()))
            res[f"{c}.{g}"] = ent
    return gates, res

def synthetic():
    g = np.random.default_rng(20261204); C, T = 400, B.T
    e = g.standard_normal((C, T * 12)); m = np.empty_like(e); m[:, 0] = e[:, 0]
    for t in range(1, T * 12):
        m[:, t] = 0.9 * m[:, t - 1] + np.sqrt(1 - 0.81) * e[:, t]
    m3 = (m + np.roll(m, 1, 1) + np.roll(m, 2, 1)) / 3; m3[:, :2] = np.nan
    evm = np.full(C, 7.0)
    x0, x3 = B.at_lag(m3, evm, 0), B.at_lag(m3, evm, 3)
    rho = lambda k: 0.9 ** abs(k)
    theo = sum(rho(3 + i - j) for i in range(3) for j in range(3)) / sum(rho(i - j) for i in range(3) for j in range(3))
    got = float(np.nanmean(B.corr_rows(x0, x3)[0]))
    y = 0.6 * x0 + g.standard_normal(x0.shape)
    pr = partial(y, x3, x0)[0]
    a, b = abs(got - theo) < 0.03, abs(float(np.nanmean(pr))) < 0.02
    return dict(ar1_lag3_persistence=got, theory=theo, persistence_ok=bool(a), partial_null_mean=float(np.nanmean(pr)),
                partial_null_ok=bool(b), pass_=bool(a and b))

def run():
    gates, res = compute()
    gp = compute("anchor")[0]
    G2 = synthetic()
    refused = not all(v["pass_"] for v in gp.values())
    ok = all(v["pass_"] for v in gates.values()) and G2["pass_"] and refused
    summ_ = dict(G1_values=sum(v["n_values"] for v in gates.values()), G1_max_abs_dev=max(v["max_abs_dev"] for v in gates.values()),
                 G1_pass=all(v["pass_"] for v in gates.values()), G2=G2, plant_anchor_refused=refused,
                 plant_failed_crops=sum(1 for v in gp.values() if not v["pass_"]), pass_=ok)
    print(json.dumps(summ_))
    if not ok:
        sys.exit(1)
    out = dict(rules=__doc__.split("Rules (fixed before any value below was computed):")[1].split("Gates")[0].strip(),
               selftest=summ_, gates=gates, results=res)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    iv = lambda s: f"{s['mean']:+.3f} [{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}]"
    lines = []
    for k, v in res.items():
        if not v["resolved"]:
            lines.append(f"{k:26s} n {v['n_counties']} states {v['n_states']} NOT RESOLVED"); continue
        lines.append(f"{k:26s} n {v['n_counties']} states {v['n_states']} r(y,x0) {iv(v['r_lead0'])}")
        for L in LEADS[1:]:
            w = v[f"lead{L}"]
            lines.append(f"   lead{L}: persistence r(x0,xL) {iv(w['persistence'])} | r(y,xL) {iv(w['r_raw'])} | partial r(y,xL|x0) "
                         f"{iv(w['partial_r'])} p<.05 {w['partial_share_p05']:.1f}% BH {w['partial_share_bh']:.1f}% pos {w['partial_share_pos']:.1f}%")
    open(LOG, "w").write("\n".join(lines) + "\n"); print("\n".join(lines)); print("wrote", OUT)

SRC = "results/statistics/lead_persistence.json"
BOOT = "95% joint state-bootstrap interval of that mean (2,000 draws of county_statistics.py, seed 20261116)"
GTXT = dict(all="all counties of the crop", arid_semiarid="arid and semi-arid counties (aridity index below 0.5)",
            humid="humid counties (aridity index 0.65 or above)")

def entries():
    from values_ledger import line
    d = json.load(open(OUT)); assert d["selftest"]["pass_"]
    ln = line("lead_persistence.py", r"ent\[f\"lead\{L\}\"\] = dict")
    ln0 = line("lead_persistence.py", r'ent\["r_lead0"\] = summ')
    out = {}
    def e(k, v, n, unit, df, l=ln):
        out[k] = dict(value=v, n=n, source=SRC, line=l, unit=unit, definition=df)
    X = lambda L: f"the 3-month ESMI 0-7 cm observed {L} months before the crop month"
    for k, v in d["results"].items():
        c, g = k.split("."); base = f"leadpersist.{c}.{g}"; ctx = f"{c}, {GTXT[g]}, 1950-2021"
        e(base + ".n_counties", v["n_counties"], v["n_counties"], "counties", f"counties of the group, {ctx}", ln0)
        e(base + ".n_states", v["n_states"], v["n_counties"], "states", f"states of the group, {ctx}", ln0)
        if g != "all":
            e(base + ".resolved", v["resolved"], v["n_counties"], "", f"whether the group is read: at least 30 counties in at least 5 states (gain_strata.py rule), {ctx}", ln0)
        if not v["resolved"]:
            continue
        s = v["r_lead0"]
        e(base + ".r_lead0.mean", s["mean"], s["n"], "r", f"cross-county mean r of the yield anomaly with {X(0)}, on the county-years with a yield, {ctx}", ln0)
        e(base + ".r_lead0.ci", s["ci"], s["n"], "r", BOOT, ln0)
        for L in LEADS[1:]:
            w = v[f"lead{L}"]; b = f"{base}.lead{L}"
            mech = " (the two 3-month windows share {} months)".format(3 - L) if L < 3 else " (the two 3-month windows do not overlap)"
            for nm, df in (("persistence", f"cross-county mean of the county r between {X(0)} and {X(L)}{mech}, {ctx}"),
                           ("r_raw", f"cross-county mean r of the yield anomaly with {X(L)}, on the county-years of the partial test, {ctx}"),
                           ("partial_r", f"cross-county mean partial r of the yield anomaly with {X(L)} given {X(0)} (both residualized on it by OLS, at least 20 joint years), {ctx}")):
                e(f"{b}.{nm}.mean", w[nm]["mean"], w[nm]["n"], "r", df)
                e(f"{b}.{nm}.ci", w[nm]["ci"], w[nm]["n"], "r", BOOT)
            n = w["partial_r"]["n"]
            e(f"{b}.partial_r.share_p05", w["partial_share_p05"], n, "percent", f"share of counties whose partial r has p < 0.05 (t on n - 3 df), {ctx}, lead {L}")
            e(f"{b}.partial_r.share_bh", w["partial_share_bh"], n, "percent", f"share of counties whose partial r passes Benjamini-Hochberg at q 0.05 within crop and lead, {ctx}, lead {L}")
            e(f"{b}.partial_r.share_pos", w["partial_share_pos"], n, "percent", f"share of counties whose partial r is above zero, {ctx}, lead {L}")
    return out

def numbers(dry, publish):
    out = entries(); print(len(out), "keys")
    if dry:
        return
    if publish:
        import publish_values
        publish_values.append(out); back = published_values()
        assert all(back[k]["value"] == json.loads(json.dumps(v["value"])) for k, v in out.items()), "read-back differs"
        print("appended", len(out), "rows")

if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "run"
    if st == "run":
        if "--plant" in sys.argv:
            g = compute(sys.argv[sys.argv.index("--plant") + 1])[0]; bad = sum(1 for v in g.values() if not v["pass_"])
            sys.exit(f"PLANT refused by {bad} crops" if bad else "PLANT passed every gate: the plant did not fire")
        run()
    elif st == "numbers":
        numbers("--dry" in sys.argv, "--publish" in sys.argv)
    elif st == "selftest":
        g = compute()[0]; gp = compute("anchor")[0]; g2 = synthetic()
        ok = bool(all(v["pass_"] for v in g.values()) and g2["pass_"] and not all(v["pass_"] for v in gp.values()))
        print(json.dumps(dict(G1_values=sum(v["n_values"] for v in g.values()), G1_max_abs_dev=max(v["max_abs_dev"] for v in g.values()),
                              G2=g2, plant_anchor_failed_crops=sum(1 for v in gp.values() if not v["pass_"]), pass_=ok))); sys.exit(0 if ok else 1)
    else:
        sys.exit("unknown stage; usage: lead_persistence.py run [--plant anchor] | selftest | numbers [--dry] [--publish]")
