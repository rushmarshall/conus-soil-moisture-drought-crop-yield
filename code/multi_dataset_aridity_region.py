
"""Aridity within producing region for the winter wheat county moisture-yield association.

The aridity classes and the five producing regions split the winter wheat counties alike (the arid counties sit in the Great
Plains and the West), so the stratum means of the product comparison (results/multi_dataset/stats.json, multi_dataset.py) do
not say whether r follows aridity or region. Here the county r is regressed on the UNEP aridity index (mean annual P / PET,
1991-2020, gridMET; data/inputs/county_aridity_class.csv, column aridity_index) with region fixed effects (one intercept per
region, multi_dataset.REGIONS, region of data/results/region_by_county.csv), and without them (one intercept) for comparison.
Point values: unweighted OLS across counties. Interval: 95% percentile interval over the 2,000 joint state-bootstrap draws of
county_statistics.state_draws (seed 20261116, states drawn from the union over the five crops' county sets); each draw refits
by weighted least squares with the multiplicity of each county's state as its weight (a state drawn k times enters k times);
a region with no county in a draw drops its intercept for that draw. Variance shares: R2 of plain OLS of r on the region
intercepts alone, on the aridity index alone (with one intercept), and on both.
Arms:
  h332  1980-2014 common sample of the product comparison (ERA5-Land ESMI 0-7 cm, 3-month, evaluation month; 1,514 counties)
  full  1950-2021 county r of record (data/results/county_correlations.csv, esmi_swvl1_m03, eval)
Aridity spread rule (fixed before any slope was read): a region has too little aridity spread for a slope of its own when
the 5th to 95th percentile range of its counties' aridity index lies inside one aridity class (classes split at 0.50 and
0.65, multi_dataset.ARID_BOUNDS). Each region's share of the within-region aridity sum of squares says how much of the
fixed-effects slope it carries.
Gates (selftest, rerun by run): the published means and intervals of arid_semiarid and gt_plains of the product comparison,
the published 1950-2021 cross-county mean r and interval and the gt_plains and west region means reproduce within 1e-9; a
value moved by 1e-6 is refused; the aridity file equals the index multi_dataset.py reads; the estimator equals np.polyfit
(pooled) and the within-region demeaned slope (fixed effects) at unit weights. Plants: r built from region means only gives
a fixed-effects interval that spans zero (and a pooled interval that does not); r built from aridity alone (0.5 per unit
index) gives back 0.5 with an interval that excludes zero.
Usage: multi_dataset_aridity_region.py selftest | run | numbers [--publish]
Writes results/multi_dataset/aridity_within_region.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_dataset as H
import county_statistics as BS

REPRO = ROOT
ARID = os.path.join(REPRO, "data", "inputs", "county_aridity_class.csv")
CORR = os.path.join(REPRO, "data", "results", "county_correlations.csv")
REGION_FULL = os.path.join(REPRO, "data", "results", "region_by_county.csv")
PUBLISHED = os.path.join(REPRO, "data", "printed_values.csv")
OUTF = os.path.join(H.OUT, "aridity_within_region.json")
SRC = "results/multi_dataset/aridity_within_region.json"
CROP = "winter_wheat"
COL_MULTI_DATASET = f"r|{H.REF}|m03"
SERIES_FULL = f"{BS.INDEX}_swvl1_m03"
TOL, TOL_ZERO, PLANT_MOVE, B_PLANT = 1e-9, 1e-12, 1e-6, 0.5
PREFIX = {"h332": "h332.r.e5esmi_l0_7.winter_wheat.aridity_within_region",
          "full": "coupling.esmi.winter_wheat.l0_7.m03.eval.aridity_within_region"}
PERIOD = {"h332": "1980-2014 common sample of the product comparison (yield anomaly of record and all five products finite, counties with 20 or more "
                  "such years)", "full": "1950-2021, county r of record (counties with 20 or more joint years)"}

def log(m):
    H.log(m)

def close(a, b, tol=TOL):
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    return bool(a.shape == b.shape and np.all(np.abs(a - b) <= tol))

def excludes_zero(ci):
    return ci[0] is not None and (ci[0] > TOL_ZERO or ci[1] < -TOL_ZERO)

def draws():
    import pandas as pd
    pc = pd.read_csv(os.path.join(H.OUT, "per_county.csv.gz"), usecols=["crop", "fips"])
    return BS.state_draws([set(pc[pc.crop == c].fips.values // 1000) for c in H.CROPS])

def arm_multi_dataset():
    import pandas as pd
    pc = pd.read_csv(os.path.join(H.OUT, "per_county.csv.gz"), usecols=["crop", "fips", COL_MULTI_DATASET])
    pc = pc[pc.crop == CROP].sort_values("fips")
    t = H.strata_table(); q = t[t.crop == CROP].set_index("FIPS").reindex(pc.fips.values)
    r = pc[COL_MULTI_DATASET].values.astype(float); ok = np.isfinite(r)
    return dict(fips=pc.fips.values[ok], r=r[ok], ai=q.aridity_index.values[ok], region=q.region.values[ok],
                all_masks=H.stratum_masks(t, CROP, pc.fips.values), all_fips=pc.fips.values, all_r=r)

def arm_full():
    import pandas as pd
    cc = pd.read_csv(CORR, usecols=["crop", "FIPS", "series", "month", "r"])
    cc = cc[(cc.crop == CROP) & (cc.series == SERIES_FULL) & (cc.month == "eval")].sort_values("FIPS")
    reg = pd.read_csv(REGION_FULL); reg = reg[reg.crop == CROP].set_index("FIPS").region
    ai = pd.read_csv(ARID, dtype={"FIPS": str}); ai["FIPS"] = ai.FIPS.astype(int); ai = ai.set_index("FIPS").aridity_index
    r = cc.r.values.astype(float); ok = np.isfinite(r); f = cc.FIPS.values[ok]
    return dict(fips=f, r=r[ok], ai=ai.reindex(f).values, region=reg.reindex(f).values)

def design(ai, region, fe, w=None):
    if not fe:
        return np.column_stack([np.ones(len(ai)), ai]), 0
    present = [g for g in H.REGIONS if ((region == g) & (w > 0 if w is not None else True)).any()]
    return np.column_stack([(region == g).astype(float) for g in present] + [ai]), len(H.REGIONS) - len(present)

def slope(r, ai, region, fe, w=None):
    X, absent = design(ai, region, fe, w)
    sw = np.sqrt(np.ones(len(r)) if w is None else w)
    coef = np.linalg.lstsq(X * sw[:, None], r * sw, rcond=None)[0]
    return float(coef[-1]), absent

def r2(r, X):
    e = r - X @ np.linalg.lstsq(X, r, rcond=None)[0]
    return float(1 - (e @ e) / ((r - r.mean()) @ (r - r.mean())))

def boot(r, ai, region, st, U, cnt, fe):
    M = BS.mult(U, cnt, st)
    b = np.full(len(M), np.nan); absent = 0
    for i in range(len(M)):
        k = M[i] > 0
        if k.sum() < 3 or np.ptp(ai[k]) == 0:
            continue
        b[i], a = slope(r[k], ai[k], region[k], fe, M[i][k]); absent += a > 0
    return b, absent

def class_of(ai):
    lo, hi = H.ARID_BOUNDS
    return np.where(ai < lo, "arid_semiarid", np.where(ai < hi, "dry_subhumid", "humid"))

def analyse(d, U, cnt):
    r, ai, reg = d["r"], d["ai"], d["region"]
    assert np.isfinite(ai).all() and all(g in H.REGIONS for g in reg), "a county without aridity index or region"
    st = d["fips"] // 1000
    D = np.column_stack([(reg == g).astype(float) for g in H.REGIONS])
    b_fe, _ = slope(r, ai, reg, True); bb_fe, absent = boot(r, ai, reg, st, U, cnt, True)
    b_po, _ = slope(r, ai, reg, False); bb_po, _ = boot(r, ai, reg, st, U, cnt, False)
    dev = ai - D @ (D.T @ ai / D.sum(0))
    out = dict(n=int(len(r)), n_states=int(np.unique(st).size), slope=b_fe, ci=BS.ci(bb_fe), nan_draws=int((~np.isfinite(bb_fe)).sum()),
               draws_with_region_absent=int(absent), slope_pooled=b_po, ci_pooled=BS.ci(bb_po),
               nan_draws_pooled=int((~np.isfinite(bb_po)).sum()),
               r2_region=r2(r, D), r2_aridity=r2(r, np.column_stack([np.ones(len(r)), ai])), r2_both=r2(r, np.column_stack([D, ai])),
               mean_r=float(r.mean()), regions={})
    for g in H.REGIONS:
        m = reg == g
        p05, p95 = np.percentile(ai[m], [5, 95])
        bg, _ = boot(r[m], ai[m], reg[m], st[m], U, cnt, False)
        out["regions"][H.REGION_SLUG[g]] = dict(
            n=int(m.sum()), n_states=int(np.unique(st[m]).size), ai_min=float(ai[m].min()), ai_max=float(ai[m].max()),
            ai_sd=float(ai[m].std(ddof=1)), ai_p05_p95=[float(p05), float(p95)],
            classes={k: int((class_of(ai[m]) == k).sum()) for k in ("arid_semiarid", "dry_subhumid", "humid")},
            enough_spread=bool(class_of(np.array([p05]))[0] != class_of(np.array([p95]))[0]),
            ss_share=float((dev[m] ** 2).sum() / (dev ** 2).sum()), mean_r=float(r[m].mean()),
            slope=slope(r[m], ai[m], reg[m], False)[0], ci=BS.ci(bg), nan_draws=int((~np.isfinite(bg)).sum()))
    return out

def gates(U, cnt, h=None, f=None):
    import pandas as pd
    from paths import published_values
    pub = published_values()
    h = h or arm_multi_dataset(); f = f or arm_full()
    S = json.load(open(os.path.join(H.OUT, "stats.json")))[CROP]["cells"]
    g, moved = {}, {}
    Mh = BS.mult(U, cnt, h["all_fips"] // 1000)
    for k in ("arid_semiarid", "gt_plains"):
        e = S[k]["series"][H.REF]; m = h["all_masks"][k] & np.isfinite(h["all_r"])
        mean = float(np.nanmean(h["all_r"][m])); ci = BS.ci(BS.boot_mean(np.where(m, h["all_r"], np.nan), Mh))
        g[f"multi_dataset.{k}.mean"] = dict(pass_=close(mean, e["mean"]), got=mean, published=e["mean"])
        g[f"multi_dataset.{k}.ci"] = dict(pass_=close(ci, e["ci"]), got=ci, published=e["ci"])
        moved[f"multi_dataset.{k}.mean"] = not close(mean, e["mean"] + PLANT_MOVE)
    Mf = BS.mult(U, cnt, f["fips"] // 1000)
    K = "coupling.esmi.winter_wheat.l0_7.m03.eval."
    got = dict(mean_r=float(f["r"].mean()), mean_r_ci=BS.ci(BS.boot_mean(f["r"], Mf)))
    for k in ("mean_r", "mean_r_ci"):
        g["full." + k] = dict(pass_=close(got[k], pub[K + k]["value"]) and len(f["r"]) == pub[K + "mean_r"]["n"], got=got[k], published=pub[K + k]["value"])
    for k in ("gt_plains", "west"):
        P = pub[f"fig3.region.{CROP}.{k}.m03.mean_r"]; m = f["region"] == {v: u for u, v in H.REGION_SLUG.items()}[k]
        g[f"full.region.{k}.mean_r"] = dict(pass_=close(f["r"][m].mean(), P["value"]) and int(m.sum()) == P["n"], got=float(f["r"][m].mean()), published=P["value"])
    moved["full.mean_r"] = not close(got["mean_r"], pub[K + "mean_r"]["value"] + PLANT_MOVE)
    a = pd.read_csv(ARID, dtype={"FIPS": str}); a["FIPS"] = a.FIPS.astype(int)
    g["aridity_file_equals_multi_dataset"] = dict(pass_=bool(np.array_equal(a.set_index("FIPS").aridity_index.reindex(h["fips"]).values, h["ai"])))

    D = np.column_stack([(h["region"] == x).astype(float) for x in H.REGIONS])
    dm = lambda v: v - D @ (D.T @ v / D.sum(0))
    g["estimator_pooled_polyfit"] = dict(pass_=close(slope(h["r"], h["ai"], h["region"], False)[0], np.polyfit(h["ai"], h["r"], 1)[0], 1e-12))
    g["estimator_fe_demeaned"] = dict(pass_=close(slope(h["r"], h["ai"], h["region"], True)[0],
                                                  (dm(h["ai"]) @ dm(h["r"])) / (dm(h["ai"]) @ dm(h["ai"])), 1e-12))
    return g, moved, h, f

def plants(h, U, cnt):
    r, ai, reg = h["r"], h["ai"], h["region"]; st = h["fips"] // 1000
    D = np.column_stack([(reg == x).astype(float) for x in H.REGIONS])
    rA = D @ (D.T @ r / D.sum(0))
    rB = 0.1 + B_PLANT * ai
    out = {}
    for name, rp in (("region_means_only", rA), ("aridity_only", rB)):
        b, _ = slope(rp, ai, reg, True); bb, _ = boot(rp, ai, reg, st, U, cnt, True)
        p, _ = slope(rp, ai, reg, False); bp, _ = boot(rp, ai, reg, st, U, cnt, False)
        out[name] = dict(slope=b, ci=BS.ci(bb), excludes_zero=excludes_zero(BS.ci(bb)), slope_pooled=p, ci_pooled=BS.ci(bp),
                         pooled_excludes_zero=excludes_zero(BS.ci(bp)), max_abs_draw_minus_planted=float(np.nanmax(np.abs(bb - B_PLANT))) if name == "aridity_only" else None)
    A, B = out["region_means_only"], out["aridity_only"]
    out["region_means_only"]["refused"] = not A["excludes_zero"]
    out["region_means_only"]["pass_"] = (not A["excludes_zero"]) and A["pooled_excludes_zero"]
    out["aridity_only"]["pass_"] = B["excludes_zero"] and close(B["slope"], B_PLANT) and B["max_abs_draw_minus_planted"] <= TOL
    return out

def selftest(U=None, cnt=None):
    if U is None:
        U, cnt = draws()
    g, moved, h, f = gates(U, cnt)
    p = plants(h, U, cnt)
    ok = all(v["pass_"] for v in g.values()) and all(moved.values()) and all(v["pass_"] for v in p.values())
    log(json.dumps(dict(gates=g, moved_value_refused=moved, plants=p, pass_=ok), default=str))
    return ok, g, moved, p, h, f

def run():
    U, cnt = draws()
    ok, g, moved, p, h, f = selftest(U, cnt)
    assert ok, "selftest failed; nothing written"
    out = dict(crop=CROP, design=__doc__.split("Usage")[0], gates=g, moved_value_refused=moved, plants=p,
               arms={"h332": analyse(h, U, cnt), "full": analyse(f, U, cnt)})
    for a, v in out["arms"].items():
        log(f"{a}: " + json.dumps({k: v[k] for k in v if k != "regions"}, default=str))
        for k, x in v["regions"].items():
            log(f"  {k}: " + json.dumps(x, default=str))
    with open(OUTF, "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log(f"wrote {OUTF}")

def keys():
    d = json.load(open(OUTF))
    assert all(v["pass_"] for v in d["gates"].values()) and all(d["moved_value_refused"].values()) and all(v["pass_"] for v in d["plants"].values())
    line = "multi_dataset_aridity_region.py:analyse"
    boot_ = ("95% percentile interval over the 2,000 joint state-bootstrap draws (seed 20261116, states of the five crops' county "
             "sets, county_statistics.state_draws); each draw refits by weighted least squares with each county weighted by its state's "
             "multiplicity")
    unit = "change in county r per unit of the UNEP aridity index (mean annual P / PET, 1991-2020, gridMET)"
    k = {}

    def put(key, v, df, n, u):
        k[key] = dict(value=v, definition=df, n=n, source=SRC, line=line, unit=u)

    for arm, a in d["arms"].items():
        P, n = PREFIX[arm], a["n"]
        what = (f"winter wheat county Pearson r of the 3-month ERA5-Land ESMI 0-7 cm at the evaluation month with the yield anomaly, "
                f"{PERIOD[arm]}, {n} counties in {a['n_states']} states")
        put(P + ".slope", a["slope"], f"{what}: OLS slope of county r on the aridity index with region fixed effects (one intercept "
            f"for each of the five producing regions), the within-region aridity slope; {unit}", n, "r per unit aridity index")
        put(P + ".ci", a["ci"], f"{boot_}; a region with no county in a draw drops its intercept ({a['draws_with_region_absent']} of "
            f"2,000 draws)", n, "r per unit aridity index")
        put(P + ".slope_pooled", a["slope_pooled"], f"{what}: OLS slope of county r on the aridity index with one intercept and no "
            f"region effects; {unit}", n, "r per unit aridity index")
        put(P + ".ci_pooled", a["ci_pooled"], boot_, n, "r per unit aridity index")
        put(P + ".r2_region", a["r2_region"], f"{what}: share of cross-county r variance explained by the five region intercepts "
            "alone (OLS R2)", n, "R2")
        put(P + ".r2_aridity", a["r2_aridity"], f"{what}: share of cross-county r variance explained by the aridity index alone "
            "(OLS R2, linear, one intercept)", n, "R2")
        put(P + ".r2_both", a["r2_both"], f"{what}: share of cross-county r variance explained by the region intercepts and the "
            "aridity index together (OLS R2)", n, "R2")
        for s, x in a["regions"].items():
            Q, m = f"{P}.region.{s}", x["n"]
            rw = f"{what}; {s} counties only ({m} counties, {x['n_states']} states)"
            put(Q + ".ai_p05_p95", x["ai_p05_p95"], f"{rw}: 5th and 95th percentiles of the aridity index", m, "aridity index")
            put(Q + ".ai_sd", x["ai_sd"], f"{rw}: standard deviation of the aridity index across counties", m, "aridity index")
            put(Q + ".enough_spread", x["enough_spread"], f"{rw}: true when the 5th to 95th percentile range of the aridity index "
                "crosses an aridity class bound (0.50 or 0.65), the rule fixed before any slope was read; false means too little "
                "aridity spread for a slope of the region's own", m, "flag")
            put(Q + ".ss_share", x["ss_share"], f"{rw}: the region's share of the within-region aridity sum of squares, the share of "
                "the fixed-effects slope's leverage it carries", m, "share")
            put(Q + ".slope", x["slope"], f"{rw}: OLS slope of county r on the aridity index inside the region; {unit}"
                + ("" if x["enough_spread"] else "; too little aridity spread, descriptive only"), m, "r per unit aridity index")
            put(Q + ".ci", x["ci"], boot_ + f", the region's counties only ({x['nan_draws']} draws with fewer than three of its counties or "
                "no aridity spread left out)", m, "r per unit aridity index")
    return k

def numbers(publish):
    k = keys()
    print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0, default=str)); print(len(k), "keys")
    VL.add({kk: {f: v[f] for f in ("value", "definition", "n", "source", "line", "unit") if f in v} for kk, v in k.items()})
    if publish:
        import publish_values
        publish_values.append({kk: {f: v[f] for f in ("value", "unit", "n", "definition", "source")} for kk, v in k.items()}, PUBLISHED)


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "selftest":
        sys.exit(0 if selftest()[0] else 1)
    elif st == "run":
        run()
    elif st == "numbers":
        numbers("--publish" in sys.argv)
    else:
        raise SystemExit(f"unknown stage {st}")
