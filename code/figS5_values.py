
"""Values behind Figure S5: county correlations by soil layer and their differences.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib, time, inspect
import numpy as np, pandas as pd, scipy.stats as st
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(RESULTS, "figure_S5")
C2 = ROOT
CODE = os.path.join(ROOT, "code"); sys.path.insert(0, CODE)
import values_ledger as NL
import county_statistics as BS
import county_panel as BP
INDEX = BS.INDEX
LEDGER = NL.LEDGER
CSV = os.path.join(F, "data", "statistics", "coupling_per_county.csv.gz")
REG = os.path.join(F, "data", "diagnostics", "region_membership.csv")
EXTRACT = os.path.join(F, "data", "panel", "panel_m03_eval_extract.parquet")
PANEL_NAS = os.path.join(os.environ.get("CH1_PANEL_DIR", BP.PANEL_OUT), "county_panel_r2.parquet")
CSV_SHA = PIN("b03216a56bc7f46d366cec32f507cf96c301e18d16055181f32afc2a77d70a1c")
REG_SHA = PIN("03c32da2eaaa166d3b30089edd8e3166490028115b9c551e9759ea269dfdcac8")
PANEL_SHA = PIN("91cbca01bb875257e16cf1390ff981e5aa7c8929d2def990f4f0395a37d2becd")
SRC = "results/statistics/coupling_per_county.csv.gz"
SRC_PANEL = "work/county/esmi/county_panel_r2.parquet"
CROPS = ["corn", "soybean", "winter_wheat", "cotton", "sorghum"]
MAPCROPS = ["soybean"]
WINS = ["m01", "m03", "m06"]
LAYERS = [("swvl1", "l0_7"), ("swvl2", "l7_28"), ("l0028", "l0_28"), ("swvl3", "l28_100")]
REGIONS = [("Corn Belt", "belt"), ("Gt Plains", "plains"), ("Delta/SE", "delta"), ("Eastern", "east"), ("West", "west")]
MIN_REGION_N = 5
ALPHA = 0.05

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()

def L():
    return f"figS5_values.py:{inspect.currentframe().f_back.f_lineno}"

def boot_p(d):
    d = d[np.isfinite(d)]; B = len(d)
    return float(min(1.0, 2 * min((1 + (d <= 0).sum()) / (B + 1), (1 + (d >= 0).sum()) / (B + 1))))

def williams(rjk, rjh, rkh, n):
    R = 1 - rjk ** 2 - rjh ** 2 - rkh ** 2 + 2 * rjk * rjh * rkh; rb = (rjk + rjh) / 2
    t = (rjk - rjh) * np.sqrt((n - 1) * (1 + rkh) / (2 * (n - 1) / (n - 3) * R + rb ** 2 * (1 - rkh) ** 3))
    return t, 2 * st.t.sf(np.abs(t), n - 3)

def make_extract():
    assert sha(PANEL_NAS) == PANEL_SHA, "work folder panel differs from PANEL_SHA"
    import pyarrow.parquet as pq
    t = pq.read_table(PANEL_NAS, columns=["FIPS", "crop", "year", "yield_anomaly", f"{INDEX}_swvl1_m03__eval", f"{INDEX}_l0028_m03__eval"],
                      filters=[("crop", "in", CROPS)])
    os.makedirs(os.path.dirname(EXTRACT), exist_ok=True); pq.write_table(t, EXTRACT)
    print("extract", t.num_rows, "rows", sha(EXTRACT))

def county_test(x, crop, copy_plant=False):
    g = x[x.crop == crop]; rows = []
    for f, h in g.groupby("FIPS"):
        a = h[["yield_anomaly", f"{INDEX}_l0028_m03__eval", f"{INDEX}_swvl1_m03__eval"]].to_numpy(float)
        a = a[np.isfinite(a).all(1)]
        if copy_plant:
            a[:, 1] = a[:, 2] + 0.05 * np.nanstd(a[:, 2]) * np.random.default_rng(int(f)).standard_normal(len(a))
        if len(a) < BS.MIN_JOINT:
            continue
        C = np.corrcoef(a.T)
        rows.append((int(f), len(a), C[0, 1], C[0, 2], C[1, 2]))
    R = pd.DataFrame(rows, columns=["FIPS", "n_years", "r_0_28", "r_0_7", "r_layers"])
    R["t"], R["p"] = williams(R.r_0_28.values, R.r_0_7.values, R.r_layers.values, R.n_years.values)
    R["q"] = multipletests(R.p.values, method="fdr_bh")[1]
    R["dr"] = R.r_0_28 - R.r_0_7
    R["resolved"] = R.q < ALPHA
    return R

def compute():
    assert sha(CSV) == CSV_SHA and sha(REG) == REG_SHA
    d = pd.read_csv(CSV); d = d[d.month == "eval"]
    led = NL.load(LEDGER)
    out = dict(violins={}, maps={}); keys = {}
    sets = {c: np.sort(d[d.crop == c].FIPS.unique()) for c in CROPS}
    U, cnt = BS.state_draws([set(sets[c] // 1000) for c in CROPS])
    for crop in CROPS:
        M = BS.mult(U, cnt, sets[crop] // 1000)
        for w in WINS:
            wide, boot = {}, {}
            for s, k in LAYERS:
                x = d[(d.crop == crop) & (d.series == f"{INDEX}_{s}_{w}")].set_index("FIPS").r
                base = f"coupling.{INDEX}.{crop}.{k}.{w}.eval"
                assert abs(x.mean() - led[base + ".mean_r"]["value"]) < 1e-12, base
                assert abs(100 * (x < 0).mean() - led[base + ".share_neg"]["value"]) < 1e-9, base
                assert len(x) == led[base + ".mean_r"]["n"]
                b = BS.boot_mean(x.reindex(sets[crop]).values, M); boot[k] = b
                assert np.allclose(BS.ci(b), led[base + ".mean_r_ci"]["value"], atol=1e-12, rtol=0), base + " interval"
                wide[k] = x
            W = pd.DataFrame(wide).dropna(); assert len(W) == len(wide["l0_7"])
            v = dict(n=int(len(W)), r={k: W[k].round(6).tolist() for _, k in LAYERS},
                     mean_r={k: float(W[k].mean()) for _, k in LAYERS},
                     mean_ci={k: led[f"coupling.{INDEX}.{crop}.{k}.{w}.eval.mean_r_ci"]["value"] for _, k in LAYERS},
                     share_neg={k: float(100 * (W[k] < 0).mean()) for _, k in LAYERS},
                     mean_key={k: f"coupling.{INDEX}.{crop}.{k}.{w}.eval.mean_r" for _, k in LAYERS},
                     ci_key={k: f"coupling.{INDEX}.{crop}.{k}.{w}.eval.mean_r_ci" for _, k in LAYERS},
                     neg_key={k: f"coupling.{INDEX}.{crop}.{k}.{w}.eval.share_neg" for _, k in LAYERS},
                     pairs={})
            raw = {}
            for _, k in LAYERS[1:]:
                dd = boot[k] - boot["l0_7"]
                diff = float(W[k].mean() - W["l0_7"].mean()); ci = BS.ci(dd); raw[k] = boot_p(dd)
                pl = L()
                if k == "l0_28":
                    ref = led[f"coupling.{INDEX}.{crop}.l0_28_minus_l0_7.{w}.eval.mean_r_diff"]["value"]
                    assert abs(ref["diff"] - diff) < 1e-12 and np.allclose(ref["ci"], ci, atol=1e-12, rtol=0), (crop, w)
                    dkey = ckey = f"coupling.{INDEX}.{crop}.l0_28_minus_l0_7.{w}.eval.mean_r_diff"
                else:
                    dkey = f"s4.pairs.{crop}.{w}.eval.{k}_minus_l0_7.diff"; ckey = f"s4.pairs.{crop}.{w}.eval.{k}_minus_l0_7.ci"
                    nm = k.replace("l", "").replace("_", " to ")
                    keys[dkey] = dict(value=diff, n=int(len(W)), source=SRC, line=pl, unit="r",
                                      definition=f"cross-county mean r at {nm} cm minus at 0 to 7 cm, ESMI {w}, eval month, {crop}")
                    keys[ckey] = dict(value=ci, n=int(len(W)), source=SRC, line=pl, unit="r",
                                      definition=f"95% interval of that difference, 2,000 joint state-bootstrap draws of county_statistics.py, same draws as the mean_r_ci keys")
                v["pairs"][k] = dict(diff=diff, ci=ci, p=raw[k], diff_key=dkey, ci_key=ckey)
            holm = multipletests([raw[k] for _, k in LAYERS[1:]], method="holm")[1]
            hl = L()
            for (_, k), hp in zip(LAYERS[1:], holm):
                base = f"s4.pairs.{crop}.{w}.eval.{k}_minus_l0_7"
                nm = k.replace("l", "").replace("_", " to ")
                keys[base + ".p"] = dict(value=raw[k], n=int(len(W)), source=SRC, line=hl, unit="p",
                                         definition=f"two-sided state-bootstrap p of mean r at {nm} cm minus at 0 to 7 cm, (1 + count) / (B + 1) on each side, B = 2,000, ESMI {w}, eval month, {crop}")
                keys[base + ".holm_p"] = dict(value=float(hp), n=int(len(W)), source=SRC, line=hl, unit="p",
                                              definition=f"that p Holm-adjusted over the three deeper layers of the panel ({crop}, {w})")
                v["pairs"][k].update(holm_p=float(hp), p_key=base + ".p", holm_key=base + ".holm_p")
            out["violins"][f"{crop}.{w}"] = v

    assert os.path.exists(EXTRACT), "run figS5_values.py --extract first (reads the work folder panel)"
    x = pd.read_parquet(EXTRACT)
    reg = pd.read_csv(REG)
    tests = []
    out["county"] = {}
    for crop in CROPS:
        R = county_test(x, crop)
        p = d[(d.crop == crop) & d.series.isin([f"{INDEX}_l0028_m03", f"{INDEX}_swvl1_m03"])].pivot_table(index="FIPS", columns="series", values="r")
        p = p.reindex(R.FIPS)
        assert np.abs(R.r_0_28.values - p[f"{INDEX}_l0028_m03"].values).max() < 1e-12 and np.abs(R.r_0_7.values - p[f"{INDEX}_swvl1_m03"].values).max() < 1e-12, crop
        assert len(R) == len(d[(d.crop == crop) & (d.series == f"{INDEX}_l0028_m03") & d.r.notna()])
        R = R.merge(reg[reg.crop == crop][["FIPS", "region"]], on="FIPS", how="left"); assert R.region.notna().all()
        R.insert(0, "crop", crop); tests.append(R)
        m = dict(dr={str(f).zfill(5): float(v_) for f, v_ in zip(R.FIPS, R.dr)},
                 resolved={str(f).zfill(5): bool(v_) for f, v_ in zip(R.FIPS, R.resolved)}, regions=[])
        ml = L()
        for ab, rg, g in [("all", "all counties", R)] + [(ab, rg, R[R.region == rg]) for rg, ab in REGIONS]:
            base = f"s4.dr_l0_28_minus_l0_7.{crop}.m03.eval.{ab}"
            n = int(len(g)); pos = int((g.resolved & (g.dr > 0)).sum()); neg = int((g.resolved & (g.dr < 0)).sum())
            vals = dict(n_res_pos=pos, n_res_neg=neg,
                        share_res_pos=float(100 * pos / n) if n else None, share_res_neg=float(100 * neg / n) if n else None)
            for f_, val in vals.items():
                if val is None:
                    continue
                keys[f"{base}.{f_}"] = dict(value=val, n=n, source=SRC_PANEL, line=ml, unit="counties" if f_.startswith("n_") else "percent",
                                            definition=f"{f_} of counties whose r(ESMI 0 to 28 cm) minus r(ESMI 0 to 7 cm), 3-month ESMI at the eval month, "
                                                       f"is resolved (Williams' t on the county's joint years, BH q < 0.05 within the crop), "
                                                       f"res_pos 0 to 28 cm higher, res_neg 0 to 7 cm higher; {crop}, {rg} (region_membership.csv)")
            if ab != "all" and n >= MIN_REGION_N:
                m["regions"].append(dict(region=ab, n=n, **vals, key_pos=f"{base}.share_res_pos", key_neg=f"{base}.share_res_neg"))
            if ab == "all":
                m.update(n=n, **vals)
                keys[f"{base}.n"] = dict(value=n, n=n, source=SRC_PANEL, line=ml, unit="counties",
                                         definition=f"counties with a county r(ESMI 0 to 28 cm) minus r(ESMI 0 to 7 cm), 3-month ESMI at the eval month; {crop}")

                q1, md, q3 = (float(v_) for v_ in np.percentile(R.dr, [25, 50, 75]))
                lo_ = float(R.dr[R.dr >= q1 - 1.5 * (q3 - q1)].min()); hi_ = float(R.dr[R.dr <= q3 + 1.5 * (q3 - q1)].max())
                bl = L()
                for f_, val in dict(q25=q1, median=md, q75=q3, whisk_lo=lo_, whisk_hi=hi_).items():
                    keys[f"{base}.{f_}"] = dict(value=val, n=n, source=SRC_PANEL, line=bl, unit="r",
                                                definition=f"{f_} of the county r(ESMI 0 to 28 cm) minus r(ESMI 0 to 7 cm), 3-month ESMI at the eval month "
                                                           f"(whiskers: furthest county within 1.5 interquartile ranges of the box); {crop}")
                out["county"][crop] = dict(n=n, n_res_pos=pos, n_res_neg=neg,
                                           dr={str(f).zfill(5): float(v_) for f, v_ in zip(R.FIPS, R.dr)},
                                           resolved=sorted(str(f).zfill(5) for f in R.FIPS[R.resolved]),
                                           box=dict(q25=q1, median=md, q75=q3, whisk_lo=lo_, whisk_hi=hi_), key=base)
        if crop in MAPCROPS:
            out["maps"][crop] = m
    tests = pd.concat(tests, ignore_index=True)
    return out, keys, tests

def key_into_ledger(keys, path=LEDGER):
    lock = path + ".lockdir"
    for _ in range(120):
        try:
            os.mkdir(lock); break
        except FileExistsError:
            time.sleep(1)
    else:
        raise TimeoutError(lock)
    try:
        led = NL.load(path)
        new = {}
        for k, e in keys.items():
            if k in led:
                a, b = np.asarray(led[k]["value"], float), np.asarray(e["value"], float)
                assert a.shape == b.shape and np.abs(a - b).max() < 1e-12, ("ledger holds a different value, refused", k)
            else:
                new[k] = e
        n0 = len(led)
        if new:
            NL.add(new, path)
        n1 = len(NL.load(path)); assert n1 == n0 + len(new), (n0, n1, len(new))
        return len(new), n1
    finally:
        os.rmdir(lock)

def selftest():
    import tempfile, shutil
    rng = np.random.default_rng(1)

    C0 = np.array([[1, .3, .3], [.3, 1, .98], [.3, .98, 1]]); C1 = np.array([[1, .45, .3], [.45, 1, .9], [.3, .9, 1]])
    def rej(C):
        X = rng.multivariate_normal(np.zeros(3), C, size=(4000, 60))
        rr = np.array([np.corrcoef(x.T) for x in X])
        return float((williams(rr[:, 0, 1], rr[:, 0, 2], rr[:, 1, 2], 60)[1] < 0.05).mean())
    size, power = rej(C0), rej(C1)
    out, keys, tests = compute()
    x = pd.read_parquet(EXTRACT)
    copy0 = int(county_test(x, "soybean", copy_plant=True).resolved.sum())
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "N.json")
        led = {k: v for k, v in NL.load(LEDGER).items() if k not in keys}
        json.dump(led, open(p, "w"))
        a, _ = key_into_ledger(keys, p); b, _ = key_into_ledger(keys, p)
        k0 = next(iter(keys)); planted = dict(keys); planted[k0] = dict(keys[k0], value=np.asarray(keys[k0]["value"], float) + 0.01)
        try:
            key_into_ledger(planted, p); refused = False
        except AssertionError:
            refused = True
    ok = 0.035 <= size <= 0.065 and power > 0.5 and copy0 <= 2 and a == len(keys) and b == 0 and refused
    print(json.dumps(dict(williams_size_null=size, williams_power_gap=power, copy_plant_resolved=copy0, first_run_added=a,
                          rerun_added=b, planted_changed_value_refused=refused, pass_=ok)))
    return ok

if __name__ == "__main__":
    if "--extract" in sys.argv:
        make_extract(); sys.exit(0)
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    out, keys, tests = compute()
    print(len(keys), "keys computed")
    if "--dry" in sys.argv:
        sys.exit(0)
    json.dump(out, open(os.path.join(F, "data", "s4_values.json"), "w"), indent=0)
    tests.to_csv(os.path.join(F, "data", "s4_county_williams.csv"), index=False, float_format="%.10g")
    added, total = key_into_ledger(keys)
    print("added", added, "ledger keys", total)
