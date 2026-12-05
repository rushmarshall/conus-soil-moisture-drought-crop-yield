"""The excess-moisture correspondence for one crop, conditioned on aridity and on the RMA period.

Reads the county-crop-year indemnity table that excess_moisture.py writes (all causes, and cause 31 excess moisture,
1989-2021), the county r of the 3-month ESMI 0-7 cm at the evaluation month (data/results/county_correlations.csv), the
county panel (to recompute r over 1989-2021 only) and the UNEP aridity index (data/inputs/county_aridity_class.csv).
Gates before any new value: the printed further8 rho and its interval reproduce from the table (1e-12), and r recomputed
from the panel over 1950-2021 equals the shipped county r (1e-12). New values, each with the 95% joint state-bootstrap
interval of excess_moisture.py (same draws):
  rho of r (1950-2021 and 1989-2021) with the excess-moisture share; partial Spearman given the aridity index (Pearson
  correlation of the ranks with the aridity ranks partialled out, weighted ranks in each draw); rho within each aridity
  class (arid and semi-arid below 0.50, dry sub-humid 0.50 to 0.65, humid 0.65 or above).
Usage: excess_moisture_aridity.py run TABLE [CROP] | numbers [CROP] [--publish]
Writes results/statistics/excess_moisture_aridity_<crop>.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, PUBLISHED, published_values  # noqa: E402
import json, os, sys
import numpy as np
import excess_moisture as E
import county_statistics as B
import further_analyses as F

OUT = os.path.join(B.RES, "statistics")
CLASSES = (("arid_semiarid", None, 0.5), ("dry_subhumid", 0.5, 0.65), ("humid", 0.65, None))
P0, P1 = 1989, 2021


def wpartial(x, y, z, m):
    """Weighted partial Spearman of x and y given z (weighted ranks, weighted Pearson of the ranks)."""
    m = np.asarray(m, float)
    if m.sum() < 4:
        return np.nan
    R = [E.wranks(v, m) for v in (x, y, z)]; s = m.sum()
    D = [r - (m * r).sum() / s for r in R]
    c = lambda a, b: (m * a * b).sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        rxy, rxz, ryz = (c(D[i], D[j]) / np.sqrt(c(D[i], D[i]) * c(D[j], D[j])) for i, j in ((0, 1), (0, 2), (1, 2)))
        return (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def run(table, crop):
    import pandas as pd
    pub = published_values(); gate = {}
    t = pd.read_csv(table); t = t[t.crop == crop]
    acc = t.groupby("FIPS").agg(a=("indem_all", "sum"), em=("indem_em31", "sum"), ny=("indem_all", lambda v: int((v > 0).sum())))
    cs = pd.read_csv(os.path.join(B.RES, "panel", "county_set.csv"))
    U, cnt = E.draws(set(cs.FIPS.values // 1000))
    fips = np.sort(cs[cs.crop == crop].FIPS.values)
    cc = pd.read_csv(os.path.join(ROOT, "data", "results", "county_correlations.csv"))
    r_rec = cc[(cc.crop == crop) & (cc.series == f"{B.INDEX}_swvl1_m03") & (cc.month == "eval")].set_index("FIPS").r.reindex(fips).values
    panel = B.load_panel(); pf, st, A = B.crop_arrays(panel, crop, ["yield_anomaly", f"{B.INDEX}_swvl1_m03__eval"])
    assert np.array_equal(pf, fips)
    x, y = A[f"{B.INDEX}_swvl1_m03__eval"], A["yield_anomaly"]
    r_full, _ = F.r_rows(x, y)
    gate["r_full_equals_shipped"] = E.close(np.nan_to_num(r_full, nan=9e9), np.nan_to_num(r_rec, nan=9e9), 1e-12)
    yrs = B.Y0 + np.arange(B.T); per = (yrs >= P0) & (yrs <= P1)
    r_8921, n_8921 = F.r_rows(np.where(per[None], x, np.nan), np.where(per[None], y, np.nan))
    ok = np.isfinite(r_rec)
    f, ss = fips[ok], fips[ok] // 1000
    keep = np.array([fp in acc.index and acc.ny[fp] >= E.MIN_IND_YEARS and acc.a[fp] > 0 for fp in f])
    fk, sk = f[keep], ss[keep]
    sh = (acc.em / acc.a).reindex(fk).values
    rr = r_rec[ok][keep]
    M = E.mult(U, cnt, sk)
    rho = E.spearman(rr, sh); ci = E.ci95(np.array([E.wspearman(rr, sh, M[i]) for i in range(E.N_BOOT)]))
    gate["further8_rho"] = E.close([rho] + ci, [pub[f"further.further8.{crop}.rho"]["value"]] + pub[f"further.further8.{crop}.rho_ci"]["value"], 1e-12)
    gate["further8_n"] = (int(keep.sum()) == pub[f"further.further8.{crop}.rho"]["n"], int(keep.sum()))
    assert all(g[0] for g in gate.values()), gate
    ai = pd.read_csv(os.path.join(ROOT, "data", "inputs", "county_aridity_class.csv")).set_index("FIPS").aridity_index.reindex(fk).values
    r8 = r_8921[ok][keep]
    out = dict(crop=crop, gate={k: dict(pass_=bool(v[0]), dev=v[1]) for k, v in gate.items()}, n_counties=int(keep.sum()),
               period=[P0, P1], arms={})
    # weighted partial at unit weights equals the textbook rank partial (negative control of the estimator)
    from scipy.stats import rankdata
    aw = np.isfinite(ai)
    R = [rankdata(v) for v in (rr[aw], sh[aw], ai[aw])]; C = np.corrcoef(R)
    tp = (C[0, 1] - C[0, 2] * C[1, 2]) / np.sqrt((1 - C[0, 2] ** 2) * (1 - C[1, 2] ** 2))
    out["gate"]["partial_unit_weights"] = dict(pass_=bool(abs(wpartial(rr[aw], sh[aw], ai[aw], np.ones(aw.sum())) - tp) < 1e-12), dev=None)
    assert out["gate"]["partial_unit_weights"]["pass_"]
    for name, r in (("r_1950_2021", rr), ("r_1989_2021", r8)):
        g = np.isfinite(r) & np.isfinite(ai)
        Mg = M[:, g]
        a = dict(n=int(g.sum()), rho=E.spearman(r[g], sh[g]),
                 rho_ci=E.ci95(np.array([E.wspearman(r[g], sh[g], Mg[i]) for i in range(E.N_BOOT)])),
                 partial_rho_given_aridity=float(wpartial(r[g], sh[g], ai[g], np.ones(g.sum()))),
                 partial_ci=E.ci95(np.array([wpartial(r[g], sh[g], ai[g], Mg[i]) for i in range(E.N_BOOT)])),
                 rho_share_aridity=E.spearman(sh[g], ai[g]), rho_r_aridity=E.spearman(r[g], ai[g]), within={})
        for cl, lo, hi in CLASSES:
            w = g & (True if lo is None else ai >= lo) & (True if hi is None else ai < hi)
            Mw = M[:, w]; nst = int(len(set(sk[w])))
            a["within"][cl] = dict(n=int(w.sum()), n_states=nst, rho=E.spearman(r[w], sh[w]) if w.sum() > 3 else None,
                                   rho_ci=E.ci95(np.array([E.wspearman(r[w], sh[w], Mw[i]) for i in range(E.N_BOOT)])) if w.sum() > 3 else None,
                                   descriptive=bool(nst < E.MIN_STATES))
        out["arms"][name] = a
        B.log(f"{name}: {json.dumps(E.jsonable(a))}")
    with open(os.path.join(OUT, f"excess_moisture_aridity_{crop}.json"), "w") as fh:
        json.dump(E.jsonable(out), fh, indent=1)


def keys(crop):
    d = json.load(open(os.path.join(OUT, f"excess_moisture_aridity_{crop}.json")))
    assert all(g["pass_"] for g in d["gate"].values())
    src, ln = f"results/statistics/excess_moisture_aridity_{crop}.json", "excess_moisture_aridity.py:run"
    cc = crop.replace("_", " ")
    base = (f"{cc}: Spearman's rho across counties between the county r of the 3-month ESMI 0-7 cm at the evaluation month ({{p}}) "
            "and the county's share of indemnity paid for excess moisture (RMA cause-of-loss, 1989-2021, nominal dollars)")
    ci = "95% joint state-bootstrap interval (2,000 draws, the draws of further.further8)"
    k = {}
    def put(key, v, df, n, unit="rho"):
        k[key] = dict(value=v, definition=df, n=n, source=src, line=ln, unit=unit)
    for arm, a in d["arms"].items():
        p = arm[2:].replace("_", "-"); P = f"further.further8.{crop}.aridity.{arm}"
        b = base.format(p=p)
        put(P + ".rho", a["rho"], b + ", counties with an aridity index", a["n"]); put(P + ".rho_ci", a["rho_ci"], ci, a["n"])
        put(P + ".partial_rho", a["partial_rho_given_aridity"], "partial Spearman correlation of that pair given the UNEP aridity index (rank partial correlation)", a["n"])
        put(P + ".partial_rho_ci", a["partial_ci"], ci + ", weighted ranks in each draw", a["n"])
        put(P + ".rho_share_aridity", a["rho_share_aridity"], f"{cc}: Spearman's rho of the excess-moisture share with the aridity index", a["n"])
        put(P + ".rho_r_aridity", a["rho_r_aridity"], f"{cc}: Spearman's rho of the county r ({p}) with the aridity index", a["n"])
        for cl, w in a["within"].items():
            put(f"{P}.within.{cl}.rho", w["rho"], b + f", {cl.replace('_', ' ')} counties only" + (" (fewer than 10 states: descriptive)" if w["descriptive"] else ""), w["n"])
            put(f"{P}.within.{cl}.rho_ci", w["rho_ci"], ci, w["n"])
    return k


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "run":
        run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "winter_wheat")
    elif st == "numbers":
        pos = [a for a in sys.argv[2:] if not a.startswith("--")]
        k = keys(pos[0] if pos else "winter_wheat"); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            publish_values.append(k); print("appended", len(k), PUBLISHED)
