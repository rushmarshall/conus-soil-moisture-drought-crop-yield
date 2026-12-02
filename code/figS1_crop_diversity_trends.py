
"""Values behind Figure S1 (i): trends of the annual national and regional series.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib, argparse
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy import stats
import values_ledger as NL

RES = os.path.join(HERE, "..", "results")
SRC, OUT = "crop_diversity/agri_s2.json", "crop_diversity/agri_s2_r3.json"
REL = "results/"
PIN = PIN("cc5b45c941888ce0e388faaba4210193a89634b5d111ba1770609aa44f727e9d")
FIVE = ["Corn", "Soybean", "Winter Wheat", "Cotton", "Sorghum"]
SLUG = {"Corn Belt": "corn_belt", "Gt Plains": "gt_plains", "Delta/SE": "delta_se", "Eastern": "eastern", "West": "west"}
CROP = {"Corn": "corn", "Soybean": "soybean", "Winter Wheat": "winter_wheat", "Cotton": "cotton", "Sorghum": "sorghum"}

def ar1_test(yrs, y, r1=None):
    lr = stats.linregress(yrs, y)
    res = y - (lr.intercept + lr.slope * yrs)
    n = len(y)
    if r1 is None:
        r1 = float(np.corrcoef(res[:-1], res[1:])[0, 1])
    n_eff = n * (1 - r1) / (1 + r1)
    se = lr.stderr * np.sqrt((n - 2) / (n_eff - 2))
    t = lr.slope / se
    p = float(2 * stats.t.sf(abs(t), n_eff - 2))
    return dict(slope_mha_per_yr=float(lr.slope), r1_resid=float(r1), n=n, n_eff=float(n_eff), se_adj=float(se),
                t_adj=float(t), df_adj=float(n_eff - 2), p_adj=p, p_ols=float(lr.pvalue), resolved=bool(p < 0.05),
                rule="AR(1)-adjusted t test on the OLS slope (Santer et al. 2000), resolved at P < 0.05")

def derive(r, plant=False):
    yrs = np.array(r["years"]); nat = {k: np.array(v) for k, v in r["national"].items()}
    regs = r["regions"]["order"]; ck = {n: {c: np.array(v) for c, v in r["regions"]["class_km2_annual"][n].items()}
                                        for n in regs}
    dec = [(p["start"], p["end"]) for p in r["periods"]]
    m = [(yrs >= a) & (yrs <= b) for a, b in dec]
    chk = {}
    trend = ar1_test(yrs, nat["area_mha"])
    chk["r1_zero_gives_ols_p"] = bool(np.isclose(ar1_test(yrs, nat["area_mha"], r1=0.0)["p_adj"], r["trend"]["p"],
                                                 rtol=1e-9))
    tot = {n: sum(ck[n][c] for c in ck[n]) for n in regs}
    area_dec = {n: [float(tot[n][k].mean() / 1e4) for k in m] for n in regs}
    all_dec = [float(sum(tot[n][k].mean() for n in regs) / 1e4) for k in m]
    nat_dec = [float(nat["area_mha"][k].mean()) for k in m]
    chk["national_decades_equal_periods"] = bool(np.allclose(nat_dec, [p["mean"] for p in r["periods"]], rtol=1e-12))
    cls_dec = [float(sum(nat[c] for c in ck[regs[0]])[k].mean()) for k in m]
    chk["regions_sum_to_national_decades"] = bool(np.all(np.abs(np.array(all_dec) / np.array(cls_dec) - 1)
                                                         <= r["regions"]["outside_share_max"] + 1e-9))
    idx_dec = {n: [v / area_dec[n][0] * 100 for v in area_dec[n]] for n in regs}
    idx_all = [v / all_dec[0] * 100 for v in all_dec]
    share = {n: {c: ck[n][c] / tot[n] * 100 for c in ck[n]} for n in regs}
    chk["shares_sum_100"] = bool(all(np.allclose(sum(share[n][c] for c in share[n]), 100) for n in regs))
    share_dec = {n: {c: [float(share[n][c][k].mean()) for k in m] for c in FIVE} for n in regs}
    change = {n: {c: share_dec[n][c][-1] - share_dec[n][c][0] for c in FIVE} for n in regs}
    if plant:
        change["Corn Belt"]["Corn"] += 1.0
    chk["change_recomputes"] = bool(all(np.isclose(change[n][c], share[n][c][m[-1]].mean() - share[n][c][m[0]].mean(),
                                                   rtol=1e-12) for n in regs for c in FIVE))
    H = {n: np.array(r["regions"]["shannon_annual"][n]) for n in regs}
    h_dec = {n: [float(H[n][k].mean()) for k in m] for n in regs}
    h_max = {n: int(dec[int(np.argmax(h_dec[n]))][0]) for n in regs}
    W = sum(tot[n] for n in regs)
    hw = sum(tot[n] * H[n] for n in regs) / W
    chk["weighted_h_below_national"] = bool(np.all(hw <= nat["shannon"]))
    res = dict(input=dict(path=REL + SRC, sha256=PIN), decades=[f"{a}-{b}" for a, b in dec],
               trend_ar1=trend,
               region_cropland_mha_decadal=area_dec, region_cropland_idx_decadal=idx_dec,
               all_regions_cropland_mha_decadal=all_dec, all_regions_cropland_idx_decadal=idx_all,
               region_share_pct_decadal=share_dec, region_share_change_pp_2010s_minus_1950s=change,
               region_shannon_decadal=h_dec, region_shannon_max_decade=h_max,
               shannon_weighted_regional_annual=[float(x) for x in hw],
               shannon_weighted_regional_mean=float(hw.mean()),
               shannon_between_region_annual=[float(x) for x in nat["shannon"] - hw],
               shannon_between_region_mean=float((nat["shannon"] - hw).mean()),
               checks=chk)
    return res, chk

def line(pattern):
    for i, l in enumerate(open(os.path.abspath(__file__)), 1):
        if pattern in l and "line(" not in l:
            return f"figS1_crop_diversity_trends.py:{i}"
    raise KeyError(pattern)

def keys(v):
    src = REL + OUT

    def e(value, definition, n, ln, unit=None):
        d = dict(value=value, definition=definition, n=n, source=src, line=ln)
        if unit:
            d["unit"] = unit
        return d
    t = v["trend_ar1"]; Lt = line("n_eff = n * (1 - r1)")
    out = {"agri_s2.r3.trend.r1_resid": e(t["r1_resid"], "lag-1 autocorrelation of the OLS residuals of annual CropAT-US cropland area, 1950 to 2021", 72, Lt),
           "agri_s2.r3.trend.n_eff": e(t["n_eff"], "effective sample size n (1 - r1) / (1 + r1) of the cropland trend test", 72, Lt),
           "agri_s2.r3.trend.p_ar1": e(t["p_adj"], "two-sided P of the OLS slope of annual cropland area, AR(1)-adjusted t test on n_eff - 2 df (Santer et al. 2000)", 72, line("p = float(2 * stats.t.sf")),
           "agri_s2.r3.trend.resolved": e(t["resolved"], "whether the AR(1)-adjusted trend test gives P < 0.05", 72, line("resolved=bool(p < 0.05)"))}
    Li = line("idx_dec = {n:"); Lc = line("change = {n: {c: share_dec"); Lh = line("h_max = {n:")
    for n, s in SLUG.items():
        out[f"agri_s2.r3.region.{s}.cropland_idx_2010s"] = e(v["region_cropland_idx_decadal"][n][-1], f"mean annual cropland of the {n} region in 2010 to 2021, as a percentage of its 1950 to 1959 mean", 22, Li, "1950s = 100")
        out[f"agri_s2.r3.region.{s}.shannon_max_decade"] = e(v["region_shannon_max_decade"][n], f"first year of the decade with the highest mean annual Shannon H in the {n} region", 72, Lh)
        for c, cs in CROP.items():
            out[f"agri_s2.r3.region.{s}.share_change_pp.{cs}"] = e(v["region_share_pct_decadal"][n][c][-1] - v["region_share_pct_decadal"][n][c][0], f"{c} share of the {n} region's cropland, 2010 to 2021 mean minus 1950 to 1959 mean", 22, Lc, "percentage points")
    out["agri_s2.r3.all_regions.cropland_idx_2010s"] = e(v["all_regions_cropland_idx_decadal"][-1], "mean annual cropland of the five regions together in 2010 to 2021, as a percentage of their 1950 to 1959 mean", 22, line("idx_all = [v"), "1950s = 100")
    out["agri_s2.r3.shannon.weighted_regional_mean"] = e(v["shannon_weighted_regional_mean"], "1950 to 2021 mean of the cropland-weighted mean of the five regions' annual Shannon H", 72, line("hw = sum(tot[n] * H[n]"), "H")
    out["agri_s2.r3.shannon.between_region_mean"] = e(v["shannon_between_region_mean"], "1950 to 2021 mean of national pooled Shannon H minus the cropland-weighted mean of regional H", 72, line("shannon_between_region_mean="), "H")
    return out

def rest_change(r, v, plant=False):
    yrs = np.array(r["years"]); regs = r["regions"]["order"]
    m = [(yrs >= p["start"]) & (yrs <= p["end"]) for p in r["periods"]]
    out = {}
    for n in regs:
        ck = {c: np.array(x) for c, x in r["regions"]["class_km2_annual"][n].items()}; tot = sum(ck.values())
        grp = {"Rice": ck["Rice"] / tot * 100, "Other classes": sum(ck[c] for c in ck if c not in FIVE + ["Rice"]) / tot * 100}
        out[n] = {g: float(x[m[-1]].mean() - x[m[0]].mean()) for g, x in grp.items()}
    if plant:
        out["Corn Belt"]["Other classes"] += 1.0
    five = v["region_share_change_pp_2010s_minus_1950s"]
    ok = all(abs(sum(five[n].values()) + sum(out[n].values())) < 1e-9 for n in regs)
    return out, ok

def rest_keys(v):
    src = REL + OUT; Lg = line('grp = {"Rice": ck["Rice"]'); out = {}
    for n, s in SLUG.items():
        for g, gs, what in (("Rice", "rice", "Rice share"),
                            ("Other classes", "other_classes", "Share of the other classes (spring and durum wheat, barley and other cropland)")):
            out[f"agri_s2.r3.region.{s}.share_change_pp.{gs}"] = dict(
                value=v["region_share_change_pp_rest_2010s_minus_1950s"][n][g], n=22, source=src, line=Lg,
                unit="percentage points",
                definition=f"{what} of the {n} region's cropland, 2010 to 2021 mean minus 1950 to 1959 mean")
    return out

def levels(r):
    yrs = np.array(r["years"]); nat = r["national"]
    s, h, i = (np.array(nat[k]) for k in ("simpson", "hhi", "intensity"))
    k = int(np.argmax(s))
    return dict(intensity_1950=float(i[0]), specialization_1950=float(h[0]), simpson_1950=float(s[0]),
                simpson_max=float(s[k]), simpson_max_year=int(yrs[k])), bool(np.allclose(s + h, 1))

def level_keys(v):
    src = REL + OUT; Ll = line("k = int(np.argmax(s))"); L = v["national_levels"]
    d = {"intensity_1950": ("mean cropland fraction of the 1 km cells with any cropland, CropAT-US, 1950", 1),
         "specialization_1950": ("specialization (sum of squared crop-class shares of national cropland), 1950", 1),
         "simpson_1950": ("Simpson index (1 minus the sum of squared crop-class shares of national cropland), 1950", 1),
         "simpson_max": ("highest annual Simpson index of national cropland, 1950 to 2021", 72),
         "simpson_max_year": ("year of the highest annual Simpson index of national cropland, 1950 to 2021", 72)}
    return {f"agri_s2.r3.national.{k}": dict(value=L[k], definition=t, n=n, source=src, line=Ll) for k, (t, n) in d.items()}

def main():
    a = argparse.ArgumentParser(); g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true"); g.add_argument("--dry", action="store_true")
    g.add_argument("--write", action="store_true"); a.add_argument("--ledger", default=NL.LEDGER)
    a = a.parse_args()
    p = os.path.join(RES, SRC)
    assert hashlib.sha256(open(p, "rb").read()).hexdigest() == PIN, "agri_s2.json is not the pinned build"
    r = json.load(open(p))
    assert all(r["checks"].values()) and r["plant"] is None
    if a.selftest:
        _, ck = derive(r, plant=True)
        v0, _ = derive(r); _, closes = rest_change(r, v0, plant=True)
        ok = (not ck["change_recomputes"]) and ck["r1_zero_gives_ols_p"] and not closes
        print(json.dumps(dict(planted_change_refused=not ck["change_recomputes"], r1_zero_control=ck["r1_zero_gives_ols_p"],
                              planted_rest_refused=not closes)))
        sys.exit(0 if ok else 1)
    v, ck = derive(r)
    v["region_share_change_pp_rest_2010s_minus_1950s"], ck["seven_changes_sum_zero"] = rest_change(r, v)
    v["national_levels"], ck["simpson_plus_specialization_1"] = levels(r)
    bad = [k for k, x in ck.items() if not x]
    assert not bad, bad
    out = keys(v); out.update(rest_keys(v)); out.update(level_keys(v))
    print(json.dumps(dict(trend=v["trend_ar1"], n_keys=len(out), checks=ck), indent=1))
    if a.write:
        op = os.path.join(RES, OUT)
        json.dump(v, open(op, "w"), indent=1)
        before = NL.load(a.ledger)
        held = [k for k in out if k in before]
        assert all(before[k] == out[k] for k in held), [k for k in held if before[k] != out[k]]
        NL.add({k: x for k, x in out.items() if k not in before}, a.ledger)
        after = NL.load(a.ledger)
        assert set(before) <= set(after) and all(after[k] == before[k] for k in before), "a prior key changed"
        assert all(after[k]["value"] == x["value"] for k, x in out.items()), "ledger read-back"
        print("wrote", op, hashlib.sha256(open(op, "rb").read()).hexdigest()[:16], "; keys", len(before), "->", len(after))

if __name__ == "__main__":
    main()
