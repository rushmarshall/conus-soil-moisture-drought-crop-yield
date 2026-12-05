"""Layer contrasts of Figure S5 in strength of association and within aridity classes.
The published layer pairs (figS5_values.py: s4.pairs.<crop>.<w>.eval.<k>_minus_l0_7.*) compare the signed cross-county mean
r of each deeper layer with that of 0-7 cm. For winter wheat, whose county r changes sign with aridity, a signed difference
can reflect a change in the balance of signs. This step adds the same contrasts in mean |r| and within aridity classes.
Rules (fixed before any value below was computed):
 input   data/results/county_correlations.csv (the county r of every layer, window and month; equal to coupling_per_county),
         evaluation month, ESMI at 0-7, 7-28, 0-28 and 28-100 cm, 1-, 3- and 6-month windows.
 draws   the 2,000 joint state-bootstrap draws of county_statistics.py (seed 20261116) over the union of the five crops'
         states, the counties of a crop weighted by the multiplicity of their state, exactly as figS5_values.py.
 strength  for each of the five crops, window and layer: the cross-county mean |r| and its 95% interval (2.5 and 97.5
         percentiles of the draws); each deeper layer minus 0-7 cm in mean |r|, its interval, the two-sided bootstrap p
         ((1 + count) / (B + 1) on each side, doubled, at most 1) and the Holm adjustment over the three deeper layers
         within crop and window (the rule of the published pairs).
 aridity winter wheat only, in the classes of gain_strata.py (data/inputs/county_aridity_class.csv: arid and semi-arid,
         aridity index below 0.5; dry sub-humid, 0.5 to 0.65; humid, 0.65 or above): per class, window and layer the
         signed mean r, the mean |r| (each with its interval on the same draws, the class's counties only) and the share of
         counties with r below zero; and the deeper-minus-0-7 cm contrasts in both measures with interval, bootstrap p and
         Holm over the three deeper layers within class, window and measure. A class is read only with at least 30
         counties in at least 5 states (gain_strata.resolved); below that floor its values are null and its n, n_states
         and resolved flag are kept. A draw that gives a class no county is dropped from its interval and p; the number of
         finite draws is kept.
Gates (any failure exits 1 and writes nothing):
 G1  the signed path reproduces, for all five crops and three windows, the published coupling.esmi.<crop>.<layer>.<w>.eval
     .mean_r and .mean_r_ci, s4.pairs.<crop>.<w>.eval.<k>_minus_l0_7.{diff,ci,p,holm_p} and
     coupling.esmi.<crop>.l0_28_minus_l0_7.<w>.eval.mean_r_diff (|d| <= 1e-12).
 Plant: --plant seed draws the states with seed 20261117; G1 must refuse.
Output: results/statistics/figS5_layer_strength.json and .log.
Usage: figS5_layer_strength.py run [--plant seed] | numbers [--dry] [--publish]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, RESULTS, published_values
import os, sys, json
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
import county_statistics as BS

CORR = os.path.join(ROOT, "data", "results", "county_correlations.csv")
ARID = os.path.join(ROOT, "data", "inputs", "county_aridity_class.csv")
OUT = os.path.join(RESULTS, "statistics", "figS5_layer_strength.json")
LOG = os.path.join(RESULTS, "statistics", "figS5_layer_strength.log")
CROPS = ["corn", "soybean", "winter_wheat", "cotton", "sorghum"]
WINS = ["m01", "m03", "m06"]
LAYERS = [("swvl1", "l0_7"), ("swvl2", "l7_28"), ("l0028", "l0_28"), ("swvl3", "l28_100")]
CLASSES = (("arid_semiarid", None, 0.5), ("dry_subhumid", 0.5, 0.65), ("humid", 0.65, None))
MIN_N, MIN_STATES = 30, 5
TOL = 1e-12
INDEX = BS.INDEX

def boot_p(d):
    d = d[np.isfinite(d)]; B = len(d)
    return float(min(1.0, 2 * min((1 + (d <= 0).sum()) / (B + 1), (1 + (d >= 0).sum()) / (B + 1))))

def contrasts(boot, est):
    out = {}
    for _, k in LAYERS[1:]:
        dd = boot[k] - boot["l0_7"]
        out[k] = dict(diff=float(est[k] - est["l0_7"]), ci=BS.ci(dd), p=boot_p(dd), n_finite=int(np.isfinite(dd).sum()))
    hp = multipletests([out[k]["p"] for _, k in LAYERS[1:]], method="holm")[1]
    for (_, k), h in zip(LAYERS[1:], hp):
        out[k]["holm_p"] = float(h)
    return out

def compute(plant=None):
    d = pd.read_csv(CORR); d = d[d.month == "eval"]
    sets = {c: np.sort(d[d.crop == c].FIPS.unique()) for c in CROPS}
    seed0 = BS.SEED
    if plant == "seed":
        BS.SEED = seed0 + 1
    try:
        U, cnt = BS.state_draws([set(sets[c] // 1000) for c in CROPS])
    finally:
        BS.SEED = seed0
    pub = published_values(); gates, strength, signed = {}, {}, {}
    arid = pd.read_csv(ARID, dtype={"FIPS": int}).set_index("FIPS").aridity_index
    aridity = {}
    for crop in CROPS:
        M = BS.mult(U, cnt, sets[crop] // 1000)
        for w in WINS:
            R = {k: d[(d.crop == crop) & (d.series == f"{INDEX}_{s}_{w}")].set_index("FIPS").r.reindex(sets[crop]).values
                 for s, k in LAYERS}
            bs = {k: BS.boot_mean(v, M) for k, v in R.items()}
            es = {k: float(np.nanmean(v)) for k, v in R.items()}
            ba = {k: BS.boot_mean(np.abs(v), M) for k, v in R.items()}
            ea = {k: float(np.nanmean(np.abs(v))) for k, v in R.items()}
            cs = contrasts(bs, es)
            dev = []
            for _, k in LAYERS:
                b = f"coupling.{INDEX}.{crop}.{k}.{w}.eval"
                dev += [abs(es[k] - pub[b + ".mean_r"]["value"])] + list(np.abs(np.subtract(BS.ci(bs[k]), pub[b + ".mean_r_ci"]["value"])))
            for _, k in LAYERS[1:]:
                b = f"s4.pairs.{crop}.{w}.eval.{k}_minus_l0_7"
                if k == "l0_28":
                    ref = pub[f"coupling.{INDEX}.{crop}.l0_28_minus_l0_7.{w}.eval.mean_r_diff"]["value"]
                    dev += [abs(cs[k]["diff"] - ref["diff"])] + list(np.abs(np.subtract(cs[k]["ci"], ref["ci"])))
                else:
                    dev += [abs(cs[k]["diff"] - pub[b + ".diff"]["value"])] + list(np.abs(np.subtract(cs[k]["ci"], pub[b + ".ci"]["value"])))
                dev += [abs(cs[k]["p"] - pub[b + ".p"]["value"]), abs(cs[k]["holm_p"] - pub[b + ".holm_p"]["value"])]
            gates[f"G1.{crop}.{w}"] = dict(n_values=len(dev), max_abs_dev=float(max(dev)), pass_=bool(max(dev) <= TOL))
            signed[f"{crop}.{w}"] = dict(mean_r=es, pairs=cs)
            strength[f"{crop}.{w}"] = dict(n=int(np.isfinite(R["l0_7"]).sum()), mean_abs_r=ea,
                                           mean_abs_r_ci={k: BS.ci(v) for k, v in ba.items()}, pairs=contrasts(ba, ea))
            if crop != "winter_wheat":
                continue
            a = arid.reindex(sets[crop]).values
            for cl, lo, hi in CLASSES:
                m = np.isfinite(a) & (True if lo is None else a >= lo) & (True if hi is None else a < hi)
                n, nst = int(m.sum()), int(len(np.unique(sets[crop][m] // 1000)))
                ok = bool(n >= MIN_N and nst >= MIN_STATES)
                ent = dict(n=n, n_states=nst, resolved=ok)
                if ok:
                    Rm = {k: np.where(m, v, np.nan) for k, v in R.items()}
                    b1 = {k: BS.boot_mean(v, M) for k, v in Rm.items()}; e1 = {k: float(np.nanmean(v)) for k, v in Rm.items()}
                    b2 = {k: BS.boot_mean(np.abs(v), M) for k, v in Rm.items()}; e2 = {k: float(np.nanmean(np.abs(v))) for k, v in Rm.items()}
                    ent.update(mean_r=e1, mean_r_ci={k: BS.ci(v) for k, v in b1.items()},
                               mean_abs_r=e2, mean_abs_r_ci={k: BS.ci(v) for k, v in b2.items()},
                               share_neg={k: float(100 * (v[m] < 0).mean()) for k, v in R.items()},
                               n_finite_draws=int(np.isfinite(b1["l0_7"]).sum()),
                               pairs_signed=contrasts(b1, e1), pairs_abs=contrasts(b2, e2))
                aridity[f"{cl}.{w}"] = ent
    return gates, signed, strength, aridity

def run():
    gates, signed, strength, aridity = compute()
    gp = compute("seed")[0]
    plant_refused = not all(v["pass_"] for v in gp.values())
    ok = all(v["pass_"] for v in gates.values()) and plant_refused
    summ = dict(G1_cells=len(gates), G1_values=sum(v["n_values"] for v in gates.values()),
                G1_max_abs_dev=max(v["max_abs_dev"] for v in gates.values()), G1_pass=all(v["pass_"] for v in gates.values()),
                plant_seed_refused=plant_refused, plant_failed_cells=sum(1 for v in gp.values() if not v["pass_"]), pass_=ok)
    print(json.dumps(summ))
    if not ok:
        sys.exit(1)
    res = dict(rules=__doc__.split("Rules (fixed before any value below was computed):")[1].split("Gates")[0].strip(),
               selftest=summ, gates=gates, signed=signed, strength=strength, aridity_winter_wheat=aridity)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    f3 = lambda v: f"{v:+.3f}"
    lines = []
    for k, v in strength.items():
        s = signed[k]
        lines.append(f"{k:18s} n {v['n']:5d} signed " + " ".join(f"{L}:{f3(s['mean_r'][L])}" for _, L in LAYERS)
                     + " | abs " + " ".join(f"{L}:{v['mean_abs_r'][L]:.3f}" for _, L in LAYERS))
        for _, L in LAYERS[1:]:
            a, b = s["pairs"][L], v["pairs"][L]
            lines.append(f"   {L}-l0_7 signed {f3(a['diff'])} [{f3(a['ci'][0])},{f3(a['ci'][1])}] holm {a['holm_p']:.3g} | "
                         f"abs {f3(b['diff'])} [{f3(b['ci'][0])},{f3(b['ci'][1])}] p {b['p']:.3g} holm {b['holm_p']:.3g}")
    for k, v in aridity.items():
        if not v["resolved"]:
            lines.append(f"ww {k:20s} n {v['n']} states {v['n_states']} NOT RESOLVED"); continue
        lines.append(f"ww {k:20s} n {v['n']} states {v['n_states']} draws {v['n_finite_draws']} signed "
                     + " ".join(f"{L}:{f3(v['mean_r'][L])}" for _, L in LAYERS) + " | abs "
                     + " ".join(f"{L}:{v['mean_abs_r'][L]:.3f}" for _, L in LAYERS) + " | neg% "
                     + " ".join(f"{L}:{v['share_neg'][L]:.1f}" for _, L in LAYERS))
        for _, L in LAYERS[1:]:
            a, b = v["pairs_signed"][L], v["pairs_abs"][L]
            lines.append(f"   {L}-l0_7 signed {f3(a['diff'])} [{f3(a['ci'][0])},{f3(a['ci'][1])}] holm {a['holm_p']:.3g} | "
                         f"abs {f3(b['diff'])} [{f3(b['ci'][0])},{f3(b['ci'][1])}] holm {b['holm_p']:.3g}")
    open(LOG, "w").write("\n".join(lines) + "\n"); print("\n".join(lines)); print("wrote", OUT)

SRC = "results/statistics/figS5_layer_strength.json"
DEPTH = dict(l0_7="0 to 7", l7_28="7 to 28", l0_28="0 to 28", l28_100="28 to 100")
ARID_TXT = dict(arid_semiarid="arid and semi-arid counties (aridity index below 0.5)",
                dry_subhumid="dry sub-humid counties (aridity index 0.5 to 0.65)", humid="humid counties (aridity index 0.65 or above)")
BOOT = "95% interval, 2,000 joint state-bootstrap draws of county_statistics.py (seed 20261116), the draws of the published layer pairs"
PTXT = "two-sided state-bootstrap p, (1 + count) / (B + 1) on each side, B = 2,000"

def entries():
    from values_ledger import line
    d = json.load(open(OUT)); assert d["selftest"]["pass_"]
    Ls = line("figS5_layer_strength.py", r"strength\[f\"\{crop\}\.\{w\}\"\] = dict")
    La = line("figS5_layer_strength.py", r"pairs_signed=contrasts\(b1, e1\)")
    out = {}
    def e(k, v, n, unit, df, ln):
        out[k] = dict(value=v, n=n, source=SRC, line=ln, unit=unit, definition=df)
    def pairs(base, P, n, what, ctx, ln, finite=False):
        for _, L in LAYERS[1:]:
            v = P[L]; b = f"{base}.{L}_minus_l0_7"; nm = DEPTH[L]
            e(b + ".diff", v["diff"], n, "r", f"{what} at {nm} cm minus at 0 to 7 cm, {ctx}", ln)
            e(b + ".ci", v["ci"], n, "r", f"{BOOT}, of that difference" + (f"; {v['n_finite']} draws gave the class a county" if finite else ""), ln)
            e(b + ".p", v["p"], n, "p", f"{PTXT}, of that difference, {ctx}", ln)
            e(b + ".holm_p", v["holm_p"], n, "p", f"that p Holm-adjusted over the three deeper layers ({ctx})", ln)
    for k, v in d["strength"].items():
        crop, w = k.split("."); n = v["n"]; ctx = f"ESMI {w}, evaluation month, {crop}"
        for _, L in LAYERS:
            b = f"s4abs.{crop}.{w}.eval.{L}"
            e(b + ".mean_abs_r", v["mean_abs_r"][L], n, "|r|", f"cross-county mean of the absolute county r, ESMI {DEPTH[L]} cm, {ctx}", Ls)
            e(b + ".mean_abs_r_ci", v["mean_abs_r_ci"][L], n, "|r|", f"{BOOT}, of that mean", Ls)
        pairs(f"s4abs.{crop}.{w}.eval", v["pairs"], n, "cross-county mean |r|", ctx, Ls)
    for k, v in d["aridity_winter_wheat"].items():
        cl, w = k.split("."); n = v["n"]; base = f"s4arid.winter_wheat.{cl}.{w}.eval"
        ctx = f"ESMI {w}, evaluation month, winter wheat, {ARID_TXT[cl]}"
        e(base + ".n", n, n, "counties", f"counties of the class with a county r, {ctx}", La)
        e(base + ".n_states", v["n_states"], n, "states", f"states holding those counties, {ctx}", La)
        e(base + ".resolved", v["resolved"], n, "", f"whether the class is read: at least 30 counties in at least 5 states (gain_strata.py rule), {ctx}", La)
        if not v["resolved"]:
            continue
        for _, L in LAYERS:
            b = f"{base}.{L}"
            e(b + ".mean_r", v["mean_r"][L], n, "r", f"cross-county mean signed r, ESMI {DEPTH[L]} cm, {ctx}", La)
            e(b + ".mean_r_ci", v["mean_r_ci"][L], n, "r", f"{BOOT}, of that mean (the class's counties)", La)
            e(b + ".mean_abs_r", v["mean_abs_r"][L], n, "|r|", f"cross-county mean of the absolute county r, ESMI {DEPTH[L]} cm, {ctx}", La)
            e(b + ".mean_abs_r_ci", v["mean_abs_r_ci"][L], n, "|r|", f"{BOOT}, of that mean (the class's counties)", La)
            e(b + ".share_neg", v["share_neg"][L], n, "percent", f"share of the class's counties with r below zero, ESMI {DEPTH[L]} cm, {ctx}", La)
        pairs(base + ".signed", v["pairs_signed"], n, "cross-county mean signed r", ctx, La, True)
        pairs(base + ".abs", v["pairs_abs"], n, "cross-county mean |r|", ctx, La, True)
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
            sys.exit(f"PLANT refused by {bad} cells" if bad else "PLANT passed every gate: the plant did not fire")
        run()
    elif st == "numbers":
        numbers("--dry" in sys.argv, "--publish" in sys.argv)
    elif st == "selftest":
        g = compute()[0]; gp = compute("seed")[0]
        ok = bool(all(v["pass_"] for v in g.values()) and not all(v["pass_"] for v in gp.values()))
        print(json.dumps(dict(G1_values=sum(v["n_values"] for v in g.values()), G1_max_abs_dev=max(v["max_abs_dev"] for v in g.values()),
                              plant_seed_failed_cells=sum(1 for v in gp.values() if not v["pass_"]), pass_=ok))); sys.exit(0 if ok else 1)
    else:
        sys.exit("unknown stage; usage: figS5_layer_strength.py run [--plant seed] | selftest | numbers [--dry] [--publish]")
