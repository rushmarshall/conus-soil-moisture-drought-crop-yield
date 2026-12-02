
"""Values behind Figure S7: evaluation months, county sample and change in correlation from August.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib, time, inspect
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(RESULTS, "figure_S7")
C2 = ROOT
CODE = os.path.join(ROOT, "code"); sys.path.insert(0, CODE)
import values_ledger as NL
LEDGER = NL.LEDGER
CS = os.path.join(F, "data", "panel", "county_set.csv")
CM = os.path.join(F, "data", "panel", "crop_month_by_county.csv")
REG = os.path.join(F, "data", "diagnostics", "region_membership.csv")
CA = os.path.join(F, "data", "panel", "crop_month_by_county_all.csv")
CP = os.path.join(F, "data", "statistics", "coupling_per_county.csv.gz")
SHA = {CS: PIN("f6bae1831d3115ef64b9ed6a73d2e0377fb17ab6d0666243dbd25d8927cd231b"),
       REG: PIN("03c32da2eaaa166d3b30089edd8e3166490028115b9c551e9759ea269dfdcac8"),
       CA: PIN("efd4c5ac65ea569bd9e2a9f75010ab32167069e0cfd8019322052d43d3b18976"),
       CP: PIN("b03216a56bc7f46d366cec32f507cf96c301e18d16055181f32afc2a77d70a1c")}
SRC = "results/panel/county_set.csv"
INDEX = "esmi"
CROPS = ["corn", "soybean", "winter_wheat", "cotton", "sorghum"]
MAPCROPS = ["corn", "soybean", "winter_wheat", "sorghum"]
REGIONS = [("Corn Belt", "belt"), ("Gt Plains", "plains"), ("Delta/SE", "delta"), ("Eastern", "east"), ("West", "west")]
MIN_REGION_N = 5
AUG15 = 227

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def L():
    return f"figS7_values.py:{inspect.currentframe().f_back.f_lineno}"

def load():
    for p, h in SHA.items():
        assert sha(p) == h, ("input changed", p)
    cs, cm = pd.read_csv(CS), pd.read_csv(CM)
    m = cs.merge(cm, on=["crop", "FIPS"], suffixes=("", "_cm"), validate="one_to_one")
    assert len(m) == len(cs) == len(cm)
    assert (m.eval_month_noirr == m.eval_month).all() and (m.maturity_month_noirr == m.maturity_month).all()
    assert (m.anchor_day_noirr == m.anchor_day_noirr_cm).all()
    assert cs.eval_month_noirr.notna().all() and cs.anchor_day_noirr.notna().all()

    mon = pd.to_datetime("2021-01-01") + pd.to_timedelta(cs.anchor_day_noirr - 1, unit="D")
    assert (mon.dt.month == cs.eval_month_noirr).all()
    return cs, pd.read_csv(REG)

def compute():
    cs, reg = load()
    led = NL.load(LEDGER)
    out = dict(maps={}, months={}, sample={}, offset={}); keys = {}

    def key(k, value, n, unit, definition, line):
        keys[k] = dict(value=value, n=int(n), source=SRC, line=line, unit=unit, definition=definition)

    d = cs.merge(reg[["crop", "FIPS", "region"]], on=["crop", "FIPS"], how="left")
    assert d.region.notna().all()
    for crop in MAPCROPS:
        c = d[d.crop == crop]
        mm = dict(month={str(int(f)).zfill(5): int(v) for f, v in zip(c.FIPS, c.eval_month_noirr)}, regions=[])
        ml = L()
        for ab, rg, g in [("all", "all counties", c)] + [(ab, rg, c[c.region == rg]) for rg, ab in REGIONS]:
            if not len(g):
                continue
            base = f"s10.eval_month.{crop}.{ab}"
            v = dict(n=int(len(g)), mean_abs_months_from_aug=float((g.eval_month_noirr - 8).abs().mean()),
                     mode_month=int(g.eval_month_noirr.mode().min()))
            for f_, unit, txt in (("n", "counties", "counties"),
                                  ("mean_abs_months_from_aug", "months", "mean number of months between the evaluation month and August, |eval month - 8|,"),
                                  ("mode_month", "month", "modal evaluation month (smallest if tied),")):
                key(f"{base}.{f_}", v[f_], len(g), unit, f"{txt} {crop} counties of the fixed set, {rg} (GGCMI Phase 3 "
                    f"rainfed calendar, 30 days before maturity; region_membership.csv)", ml)
            if ab == "all":
                mm.update(v)
            elif len(g) >= MIN_REGION_N:
                od = float((g.anchor_day_noirr - AUG15).mean())
                key(f"s10.eval_offset.{crop}.{ab}.mean_days", od, len(g), "days",
                    f"signed mean of the evaluation anchor day minus 15 August (day 227), {crop} counties of the fixed "
                    f"set, {rg} (GGCMI Phase 3 rainfed calendar, 30 days before maturity; region_membership.csv)", L())
                mm["regions"].append(dict(region=ab, **v, key=f"{base}.mean_abs_months_from_aug", mode_key=f"{base}.mode_month",
                                          mean_days=od, off_key=f"s10.eval_offset.{crop}.{ab}.mean_days"))
        out["maps"][crop] = mm
    for crop in CROPS:
        c = cs[cs.crop == crop]
        out["months"][crop] = {}
        for kind in ("eval", "maturity"):
            s = (100 * c[f"{kind}_month_noirr"].value_counts(normalize=True)).sort_index()
            assert abs(s.sum() - 100) < 1e-9, (crop, kind)
            sl = L()
            out["months"][crop][kind] = {int(m): float(v) for m, v in s.items()}
            for m, v in s.items():
                key(f"s10.months.{crop}.{kind}.m{int(m)}.share", float(v), len(c), "percent",
                    f"share of {crop} counties of the fixed set whose {'evaluation' if kind == 'eval' else 'maturity'} "
                    f"month is month {int(m)} (GGCMI Phase 3 rainfed calendar)", sl)
        nc, ns = len(c), int(c.State_FIPS.nunique())
        assert nc == led[f"sample.{crop}.n_counties"]["value"] and ns == led[f"sample.{crop}.n_states"]["value"], crop
        out["sample"][crop] = dict(n_counties=nc, n_states=ns, keys=[f"sample.{crop}.n_counties", f"sample.{crop}.n_states"])
        off = (c.anchor_day_noirr - AUG15).to_numpy(float); w = c.crop_weight_km2.to_numpy(float)
        assert (w > 0).all()
        ol = L()
        v = dict(mean_days=float(off.mean()), wmean_days=float((off * w).sum() / w.sum()))
        key(f"s10.anchor_offset.{crop}.mean_days", v["mean_days"], nc, "days",
            f"county mean of the evaluation anchor day minus 15 August (day 227), {crop}, fixed county set", ol)
        key(f"s10.anchor_offset.{crop}.wmean_days", v["wmean_days"], nc, "days",
            f"crop-area-weighted (crop_weight_km2) mean of the evaluation anchor day minus 15 August (day 227), {crop}", ol)
        out["offset"][crop] = dict(days=[int(x) for x in off], month=[int(x) for x in c.eval_month_noirr], **v)

    al = pd.read_csv(CA)
    assert al.groupby("crop").size().eq(3109).all()
    chk = cs.merge(al[["crop", "FIPS", "crop_weight_km2"]], on=["crop", "FIPS"], suffixes=("", "_all"), validate="one_to_one")
    assert len(chk) == len(cs) and np.allclose(chk.crop_weight_km2, chk.crop_weight_km2_all, rtol=0, atol=1e-9)

    out["maturity_is_eval_plus_one"] = int((cs.maturity_month_noirr == cs.eval_month_noirr + 1).sum())
    cp = pd.read_csv(CP)
    cp = cp[cp.series == f"{INDEX}_swvl1_m03"].pivot_table(index=["crop", "FIPS"], columns="month", values="r").reset_index()
    out["area"], out["source"], out["dr"] = {}, {}, {}
    for crop in CROPS:
        c = cs[cs.crop == crop]
        s = (100 * c.groupby("eval_month_noirr").crop_weight_km2.sum() / c.crop_weight_km2.sum()).sort_index()
        assert abs(s.sum() - 100) < 1e-9
        out["months"][crop]["eval_area"] = {int(m): float(v) for m, v in s.items()}
        ln = L()
        for m, v in s.items():
            key(f"s10.months.{crop}.eval_area.m{int(m)}.share", float(v), len(c), "percent",
                f"share of the {crop} area of the fixed county set (crop_weight_km2, 1950-2021 mean CropAT-US crop area) "
                f"in counties whose evaluation month is month {int(m)} (GGCMI Phase 3 rainfed calendar)", ln)
        a = al[al.crop == crop]
        pct = float(100 * c.crop_weight_km2.sum() / a.crop_weight_km2.sum())
        key(f"s10.area_share.{crop}.sample_pct", pct, len(c), "percent",
            f"share of the {crop} area of all 3,109 counties (crop_weight_km2, 1950-2021 mean CropAT-US crop area) held by "
            f"the fixed county set", L())
        out["area"][crop] = dict(sample_pct=pct, key=f"s10.area_share.{crop}.sample_pct")
        mir = (c.data_source_used_noirr == 1).to_numpy()
        ln = L()
        key(f"s10.source.{crop}.mirca.n", int(mir.sum()), len(c), "counties",
            f"{crop} counties of the fixed set whose GGCMI Phase 3 rainfed dates come from MIRCA2000 (data_source_used 1)", ln)
        key(f"s10.source.{crop}.mirca.share", float(100 * mir.mean()), len(c), "percent",
            f"share of {crop} counties of the fixed set whose GGCMI Phase 3 rainfed dates come from MIRCA2000", ln)
        out["source"][crop] = dict(mirca=[int(x) for x in mir], n=int(mir.sum()))
        p = c[["FIPS", "anchor_day_noirr", "eval_month_noirr"]].merge(cp[cp.crop == crop], on="FIPS", validate="one_to_one")
        assert len(p) == len(c) and p[["eval", "aug"]].notna().all().all()
        for mo in ("eval", "aug"):
            assert abs(p[mo].mean() - led[f"coupling.{INDEX}.{crop}.l0_7.m03.{mo}.mean_r"]["value"]) < 1e-12, (crop, mo)
        dr = (p["eval"] - p["aug"]).to_numpy(); aug = (p.eval_month_noirr == 8).to_numpy()
        assert (np.abs(dr[aug]) < 1e-12).all()
        ln = L()
        v = dict(n=int(len(p)), n_aug=int(aug.sum()), corr_eval_aug=float(np.corrcoef(p["eval"], p["aug"])[0, 1]),
                 mean_abs_dr_off=float(np.abs(dr[~aug]).mean()), n_fell=int((dr[~aug] < 0).sum()), n_rose=int((dr[~aug] > 0).sum()))
        assert v["n_fell"] + v["n_rose"] == v["n"] - v["n_aug"]
        for f_, unit, txt in (("n", "counties", "counties with r at both months"),
                              ("n_fell", "counties", "counties not evaluated in August whose r at the evaluation month is below r in August"),
                              ("n_rose", "counties", "counties not evaluated in August whose r at the evaluation month is above r in August"),
                              ("n_aug", "counties", "counties evaluated in August (r at the evaluation month equals r in August)"),
                              ("corr_eval_aug", "r", "Pearson correlation across counties between r at the evaluation month and r in August"),
                              ("mean_abs_dr_off", "r", "mean absolute difference, r at the evaluation month minus r in August, counties not evaluated in August")):
            key(f"s10.dr.{crop}.{f_}", v[f_], len(p), unit, f"{txt}; {crop}, 3-month ESMI 0-7 cm, fixed county set "
                f"(results/statistics/coupling_per_county.csv.gz, series {INDEX}_swvl1_m03)", ln)
        out["dr"][crop] = dict(days=[int(x) for x in (p.anchor_day_noirr - AUG15)], dr=[float(x) for x in dr],
                               r_eval=[float(x) for x in p["eval"]], r_aug=[float(x) for x in p["aug"]],
                               month=[int(x) for x in p.eval_month_noirr], **v)

    out["firr"] = {}
    for crop in CROPS:
        c = cs[cs.crop == crop]
        assert c.eval_month_firr.notna().all() and c.anchor_day_firr.notna().all()
        mon_f = pd.to_datetime("2021-01-01") + pd.to_timedelta(c.anchor_day_firr - 1, unit="D")
        assert (mon_f.dt.month == c.eval_month_firr).all()
        dm = (c.eval_month_firr - c.eval_month_noirr).to_numpy(int); dd = (c.anchor_day_firr - c.anchor_day_noirr).to_numpy(int)
        assert np.abs(dm).max() <= 2 and np.abs(dd).max() < 90
        w = c.crop_weight_km2.to_numpy(float)
        ln = L()
        v = {"month_earlier.county_pct": float(100 * (dm < 0).mean()), "month_later.county_pct": float(100 * (dm > 0).mean()),
             "month_earlier.area_pct": float(100 * w[dm < 0].sum() / w.sum()), "month_later.area_pct": float(100 * w[dm > 0].sum() / w.sum()),
             "month_moved.n": int((dm != 0).sum()), "day_moved.n": int((dd != 0).sum())}
        for f_, txt in (("month_earlier.county_pct", "share of counties whose evaluation month is earlier"),
                        ("month_later.county_pct", "share of counties whose evaluation month is later"),
                        ("month_earlier.area_pct", "share of the crop area (crop_weight_km2) in counties whose evaluation month is earlier"),
                        ("month_later.area_pct", "share of the crop area (crop_weight_km2) in counties whose evaluation month is later"),
                        ("month_moved.n", "counties whose evaluation month differs"),
                        ("day_moved.n", "counties whose evaluation anchor day differs")):
            key(f"s10.firr.{crop}.{f_}", v[f_], len(c), "counties" if f_.endswith(".n") else "percent",
                f"{txt} under the GGCMI Phase 3 irrigated calendar than under the rainfed calendar (both 30 days before "
                f"maturity); {crop}, fixed county set", ln)
        out["firr"][crop] = dict(dm=[int(x) for x in dm], dd=[int(x) for x in dd], **v)
    return out, keys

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
                assert abs(led[k]["value"] - e["value"]) < 1e-12, ("ledger holds a different value, refused", k)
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
    _, keys = compute()
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "N.json"); shutil.copy(LEDGER, p)
        a, _ = key_into_ledger(keys, p); b, _ = key_into_ledger(keys, p)
        k0 = next(iter(keys)); planted = dict(keys); planted[k0] = dict(keys[k0], value=keys[k0]["value"] + 0.01)
        try:
            key_into_ledger(planted, p); refused = False
        except AssertionError:
            refused = True
    ok = b == 0 and refused and a <= len(keys)
    print(json.dumps(dict(first_run_added=a, rerun_added=b, planted_changed_value_refused=refused, pass_=ok)))
    return ok

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    out, keys = compute()
    json.dump(out, open(os.path.join(F, "data", "s10_values.json"), "w"), indent=0)
    print(len(keys), "keys computed")
    if "--dry" not in sys.argv:
        added, total = key_into_ledger(keys)
        print("added", added, "ledger keys", total)
