
"""Values that the figures draw or print and that no other step writes, computed from the county and national result tables and the values table: the winter wheat aridity split, crop-area-weighted distributions, record-length classes, calendar centres, evaluation month against August by irrigated class, the largest national yield losses, the August ENSO phase, the best time scale, county sign shares, the cross-validated R2 differences between windows and the printed readings of ledger values.
Writes results/figure_derived/figure_derived_values.json; --selftest runs its planted controls.
Usage: figure_derived_values.py [--selftest] [--out PATH]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
import sys
import json
import hashlib
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from county_statistics import INDEX
RES = os.path.join(HERE, "..", "results")
R2 = ROOT
PAPERS = ROOT
INPUTS = {
    "coupling_per_county": os.path.join(RES, "statistics", "coupling_per_county.csv.gz"),
    "cv_per_county": os.path.join(RES, "statistics", "cv_per_county.csv.gz"),
    "crop_month_by_county": os.path.join(RES, "panel", "crop_month_by_county.csv"),
    "region_membership": os.path.join(RES, "diagnostics", "region_membership.csv"),
    "national_series": os.path.join(RES, "figure_values", "fig7_national_series.csv"),
    "ledger": os.path.join(RES, "values.json"),
    "aridity": os.path.join(ROOT, "data", "inputs", "county_aridity_class.csv"),
    "climate_indices": os.path.join(ROOT, "data", "inputs",
                                    "merged_climate_indices_ONI_PDO_AMO.csv"),
    "sensitivity_county": os.environ.get("CH1_SENSITIVITY_COUNTY", os.path.join(R2, "results/figure_S8/data/s11_county.csv.gz")),
}
OUT = os.path.join(RES, "figure_derived", "figure_derived_values.json")
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
TS = ("m01", "m03", "m06")
SLUG = {"Corn Belt": "corn_belt", "Gt Plains": "gt_plains", "Delta/SE": "delta_se", "Eastern": "eastern", "West": "west"}
ARID_EDGES = ((None, 0.50, "below_0p50"), (0.50, 0.65, "0p50_to_0p65"), (0.65, None, "at_or_above_0p65"))
YCLS = ((0, 44, "lt45"), (45, 59, "45_to_59"), (60, 999, "ge60"))
BINS = np.linspace(-1.0, 1.0, 41)
SIGN_ROWS = {f"{INDEX}_l0_7_m01": f"{INDEX}_swvl1_m01", f"{INDEX}_l0_7_m06": f"{INDEX}_swvl1_m06",
             f"{INDEX}_l0_7_m03": f"{INDEX}_swvl1_m03", f"{INDEX}_l0_28_m03": f"{INDEX}_l0028_m03",
             f"{INDEX}_l28_100_m03": f"{INDEX}_swvl3_m03"}
CMP = (("m03_m01", "m03", "m01"), ("m06_m01", "m06", "m01"), ("m06_m03", "m06", "m03"))

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

class Out:
    def __init__(self):
        self.v = {}

    def put(self, key, value, n, unit, definition, *inputs):
        assert key not in self.v, key
        self.v[key] = dict(value=value, n=n, unit=unit, definition=definition, inputs=list(inputs))

def load():
    d = {}
    pc = pd.read_csv(INPUTS["coupling_per_county"])
    d["pc"] = pc
    d["cv"] = pd.read_csv(INPUTS["cv_per_county"])
    d["cm"] = pd.read_csv(INPUTS["crop_month_by_county"])
    d["reg"] = pd.read_csv(INPUTS["region_membership"])
    d["ser"] = pd.read_csv(INPUTS["national_series"])
    d["L"] = json.load(open(INPUTS["ledger"]))
    d["arid"] = pd.read_csv(INPUTS["aridity"], usecols=["FIPS", "aridity_index"])
    d["ci"] = pd.read_csv(INPUTS["climate_indices"], parse_dates=["Date"])
    d["s11"] = pd.read_csv(INPUTS["sensitivity_county"])
    return d

def m03_eval(pc):
    return pc[(pc.series == f"{INDEX}_swvl1_m03") & (pc.month == "eval") & pc.r.notna()]

def aridity_ww(o, d):
    ww = m03_eval(d["pc"])
    ww = ww[ww.crop == "winter_wheat"].merge(d["arid"], on="FIPS")
    for lo, hi, lab in ARID_EDGES:
        s = ww[(True if lo is None else ww.aridity_index >= lo) & (True if hi is None else ww.aridity_index < hi)]
        rng = f"aridity index {'below ' + str(hi) if lo is None else (str(lo) + ' or above' if hi is None else f'{lo} to {hi}')}"
        k = f"aridity_ww.{lab}."
        o.put(k + "mean_r", float(s.r.mean()), len(s), "r", f"winter wheat, {rng}: mean county r, ESMI 0-7 cm, "
              "3-month window, evaluation month, 1950-2021", "coupling_per_county", "aridity")
        o.put(k + "n", int(len(s)), len(s), "counties", f"winter wheat, {rng}: counties", "coupling_per_county", "aridity")
        o.put(k + "share_neg", float(100 * (s.r < 0).mean()), len(s), "percent",
              f"winter wheat, {rng}: share of counties with r below zero", "coupling_per_county", "aridity")

def weighted_hist(o, d, scale=None):
    pc, L = d["pc"], d["L"]
    wt = d["cm"][["FIPS", "crop", "crop_weight_km2"]].drop_duplicates(["FIPS", "crop"])
    for c in CROPS:
        for t in TS:
            s = pc[(pc.crop == c) & (pc.series == f"{INDEX}_swvl1_{t}") & (pc.month == "eval") & pc.r.notna()]
            sw = s.merge(wt, on=["FIPS", "crop"], how="left")
            assert sw.crop_weight_km2.notna().all(), (c, t, "crop area missing")
            w = sw.crop_weight_km2.to_numpy()
            if scale is not None and (c, t) == ("corn", "m03"):
                w = np.where(sw.r.to_numpy() > 0.3, w * scale, w)
            kw = f"further.further6.{c}.l0_7.{t}.eval.mean_r_weighted"
            assert abs(np.average(sw.r, weights=w) - L[kw]["value"]) < 1e-9, ("weighted mean differs from", kw)
            h, _ = np.histogram(np.clip(sw.r, BINS[0], BINS[-1] - 1e-9), BINS, weights=w)
            o.put(f"weighted_hist.{c}.{t}", (h * len(sw) / w.sum()).tolist(), len(sw), "counties (area-weighted)",
                  f"{c}, {t[1:].lstrip('0')}-month window: crop-area-weighted counts of county r in 40 bins of 0.05 on "
                  "[-1, 1], scaled to total the county count", "coupling_per_county", "crop_month_by_county")

def record_length(o, d):
    pc, cv = d["pc"], d["cv"]
    s3 = m03_eval(pc)
    for c in CROPS:
        sc = s3[s3.crop == c]
        assert sum(((sc.n >= lo) & (sc.n <= hi)).sum() for lo, hi, _ in YCLS) == len(sc), (c, "class gap")
        ny = sc[["FIPS", "n"]]
        for lo, hi, lab in YCLS:
            g = sc[(sc.n >= lo) & (sc.n <= hi)]
            k = f"record_length.{c}.{lab}."
            o.put(k + "r.mean", float(g.r.mean()), len(g), "r", f"{c}, {lab} years in the correlation: mean county r, "
                  "3-month window", "coupling_per_county")
            o.put(k + "r.fdr_share", float(100 * g.bh_sig.mean()), len(g), "percent",
                  f"{c}, {lab} years: share passing the county false discovery rate", "coupling_per_county")
            for t in TS:
                v = cv[(cv.crop == c) & (cv.series == f"{INDEX}_swvl1_{t}")].merge(ny, on="FIPS", how="left")
                assert v.n.notna().all(), (c, t, "county without a record length")
                g2 = v[(v.n >= lo) & (v.n <= hi)].cvr2_block
                o.put(k + f"cvr2_block.{t}.mean", float(g2.mean()), len(g2), "R2",
                      f"{c}, {lab} years: mean blocked cross-validated R2, {t} window", "cv_per_county",
                      "coupling_per_county")
                o.put(k + f"cvr2_block.{t}.share_positive", float(100 * (g2 > 0).mean()), len(g2), "percent",
                      f"{c}, {lab} years: share of counties with blocked cross-validated R2 above zero, {t} window",
                      "cv_per_county", "coupling_per_county")

def calendar_centre(o, d):
    L = d["L"]
    for c in CROPS:
        ci = L[f"coupling.{INDEX}.{c}.l0_7.m03.eval.mean_r_ci"]["value"]
        if not (ci[0] > 0 or ci[1] < 0):
            continue
        sh = {int(k.split(".m")[-1].split(".")[0]): L[k]["value"] for k in L
              if k.startswith(f"s10.months.{c}.eval.m") and k.endswith(".share")}
        assert abs(sum(sh.values()) - 100) < 1e-6, (c, "month shares do not total 100")
        lag = L[f"lag.{c}.l0_7.weighted_mean_lag"]["value"]
        o.put(f"calendar_centre.{c}", sum(m * s for m, s in sh.items()) / 100 - lag, None, "month",
              f"{c}: share-weighted mean evaluation month minus the weighted mean lag of the 0-7 cm distributed-lag "
              "fit", "ledger")

def eval_vs_aug(o, d):
    pc = d["pc"]
    cm = d["cm"][["FIPS", "crop", "eval_month"]].drop_duplicates(["FIPS", "crop"])
    s = pc[(pc.series == f"{INDEX}_swvl1_m03") & pc.month.isin(["eval", "aug"])]
    w = s.pivot_table(index=["crop", "FIPS", "irrigated_class"], columns="month", values="r").reset_index()
    w = w.merge(cm, on=["FIPS", "crop"], how="left")
    for c in CROPS:
        wc = w[(w.crop == c) & (w.eval_month != 8)]
        for cls in ("rainfed", "irrigated"):
            g = wc[wc.irrigated_class == cls]
            k = f"eval_vs_aug.{c}.{cls}."
            o.put(k + "mean_r_eval", float(g["eval"].mean()), len(g), "r", f"{c}, {cls}, counties not evaluated in "
                  "August: mean county r of the 3-month ESMI at the evaluation month", "coupling_per_county",
                  "crop_month_by_county")
            o.put(k + "mean_r_aug", float(g["aug"].mean()), len(g), "r", f"{c}, {cls}, counties not evaluated in "
                  "August: mean county r of the 3-month ESMI in August", "coupling_per_county", "crop_month_by_county")

def largest_losses(o, d):
    ser = d["ser"]
    for c in CROPS:
        s = ser[(ser.crop == c) & np.isfinite(ser.yield_anomaly_pct)].nsmallest(4, "yield_anomaly_pct")
        o.put(f"largest_losses.{c}.years", [int(y) for y in s.year], int((ser.crop == c).sum()), "year",
              f"{c}: the four years of lowest national yield anomaly, 1950-2021, largest loss first", "national_series")
        o.put(f"largest_losses.{c}.yield_anomaly_pct", [float(v) for v in s.yield_anomaly_pct],
              int((ser.crop == c).sum()), "percent of trend", f"{c}: national yield anomaly of those four years",
              "national_series")
    v = ser[(ser.crop == "corn") & (ser.year == 1993)][f"{INDEX}_m03"]
    assert len(v) == 1
    o.put(f"largest_losses.corn.{INDEX}_m03_1993", float(v.iloc[0]), 1, "ESMI", "corn: national 3-month ESMI 0-7 cm at the "
          "evaluation month in 1993", "national_series")

def enso_august(o, d):
    ci = d["ci"]
    a = ci[(ci.Date.dt.month == 8) & (ci.Date.dt.year >= 1950) & (ci.Date.dt.year <= 2021)]
    assert len(a) == 72
    o.put("enso_august", {str(y.year): str(p) for y, p in zip(a.Date, a.ENSO_Phase)}, 72, "phase",
          "ENSO phase of each year, 1950-2021: the ENSO_Phase field of the August row", "climate_indices")

def best_time_scale(o, d):
    cv, reg, L = d["cv"], d["reg"], d["L"]
    w = cv[cv.series.isin([f"{INDEX}_swvl1_{t}" for t in TS])].pivot_table(index=["crop", "FIPS"], columns="series",
                                                                            values="cvr2_block").reset_index()
    w = w.rename(columns={f"{INDEX}_swvl1_{t}": t for t in TS}).merge(reg[["crop", "FIPS", "region"]], on=["crop", "FIPS"])
    a = w[list(TS)].to_numpy()
    w["best"] = np.where(a.max(1) > 0, np.array(TS)[np.argmax(a, 1)], "none")
    for c in CROPS:
        wc = w[w.crop == c]
        cnt = wc.best.value_counts()
        assert int(cnt.sum()) == len(wc)
        for t in TS + ("none",):
            o.put(f"best_time_scale.{c}.all.{t}.n", int(cnt.get(t, 0)), len(wc), "counties",
                  f"{c}: counties whose largest blocked cross-validated R2 is at {t}" if t != "none" else
                  f"{c}: counties with no window above zero", "cv_per_county")
            o.put(f"best_time_scale.{c}.all.{t}.share", float(100 * cnt.get(t, 0) / len(wc)), len(wc), "percent",
                  f"{c}: share of counties best read at {t}" if t != "none" else
                  f"{c}: share of counties with no window above zero", "cv_per_county")
        for rname, slug in SLUG.items():
            dw = wc[wc.region == rname]
            if len(dw) == 0:
                continue
            kc = f"region.{c}.{slug}.cvr2_block"
            if kc in L:
                assert abs(dw.m03.mean() - L[kc]["value"]) < 1e-9, kc
            vc = dw.best.value_counts()
            o.put(f"best_time_scale.{c}.{slug}.modal", str(vc.idxmax()), len(dw), "window",
                  f"{c}, {rname}: the most frequent best window", "cv_per_county", "region_membership")
            o.put(f"best_time_scale.{c}.{slug}.modal_share", float(100 * vc.max() / len(dw)), len(dw), "percent",
                  f"{c}, {rname}: share of the region's counties at the most frequent best window", "cv_per_county",
                  "region_membership")

def r2_vs_r(o, d):
    pc = m03_eval(d["pc"])[["crop", "FIPS", "r"]]
    cv = d["cv"]
    j = pc.merge(cv[cv.series == f"{INDEX}_swvl1_m03"][["crop", "FIPS", "cvr2_block"]], on=["crop", "FIPS"])
    o.put("r2_vs_r.share_above_r2", float(100 * (j.cvr2_block > j.r ** 2).mean()), len(j), "percent",
          "counties of the five crops, 3-month window: share whose blocked cross-validated R2 exceeds r squared",
          "coupling_per_county", "cv_per_county")
    o.put("r2_vs_r.share_positive_r_among_positive_r2",
          float(100 * ((j.cvr2_block > 0) & (j.r > 0)).sum() / (j.cvr2_block > 0).sum()), int((j.cvr2_block > 0).sum()),
          "percent", "counties with cross-validated R2 above zero: share whose r is also above zero",
          "coupling_per_county", "cv_per_county")

def aridity_share(o, d):
    L = d["L"]
    for c in CROPS:
        n_all = L[f"multi_dataset.r.e5{INDEX}_l0_7.{c}.all.n"]["value"]
        for cls in ("arid_semiarid", "dry_subhumid", "humid"):
            n = L[f"multi_dataset.r.e5{INDEX}_l0_7.{c}.{cls}.n"]["value"]
            o.put(f"aridity_share.{c}.{cls}", float(100 * n / n_all), n_all, "percent",
                  f"{c}: the {cls} class's share of the counties of the 1980-2014 comparison", "ledger")

def sign_shares(o, d):
    pc = d["pc"]
    for c in CROPS:
        for row, series in SIGN_ROWS.items():
            s = pc[(pc.crop == c) & (pc.series == series) & (pc.month == "eval")]
            N = len(s)
            assert N, (c, series, "series absent from coupling_per_county")
            pos, neg, sig = s.r > 0, s.r < 0, s.bh_sig.astype(bool)
            for lab, mask in (("uncorrected_pos", pos & (s.p < 0.05)), ("uncorrected_neg", neg & (s.p < 0.05)),
                              ("fdr_pos", pos & sig), ("fdr_neg", neg & sig)):
                o.put(f"sign_shares.{c}.{row}.{lab}", float(100 * mask.sum() / N), N, "percent",
                      f"{c}, {series}, evaluation month: share of counties with r {'above' if 'pos' in lab else 'below'}"
                      f" zero and {'P < 0.05' if 'uncorrected' in lab else 'passing the county false discovery rate'}",
                      "coupling_per_county")

def irrigated_share(o, d):
    L = d["L"]
    for c in CROPS:
        ni, nr = L[f"coupling_irr.{c}.n_irrigated"]["value"], L[f"fig3.irr.{c}.m03.n_rainfed"]["value"]
        o.put(f"irrigated_share.{c}", float(100 * ni / (ni + nr)), int(ni + nr), "percent",
              f"{c}: irrigated counties (MIRCA-OS irrigated share 0.25 or more) over irrigated and rainfed counties",
              "ledger")

def dr2(o, d):
    cv, reg = d["cv"], d["reg"]
    w = cv[cv.series.isin([f"{INDEX}_swvl1_{t}" for t in TS])].assign(ts=lambda x: x.series.str[-3:]).pivot_table(
        index=["crop", "FIPS"], columns="ts", values="cvr2_block").reset_index()
    w = w.merge(reg[["crop", "FIPS", "region"]], on=["crop", "FIPS"], how="left")
    assert w.region.notna().all()
    for c in CROPS:
        wc = w[w.crop == c]
        for cmp_, a, b in CMP:
            for g, sub in [("all", wc)] + [(slug, wc[wc.region == rn]) for rn, slug in SLUG.items()]:
                if len(sub) == 0:
                    continue
                v = sub[a] - sub[b]
                k = f"dr2.{c}.{cmp_}.{g}."
                o.put(k + "mean", float(v.mean()), len(sub), "R2", f"{c}, {g}: mean county difference in blocked "
                      f"cross-validated R2, {a} minus {b} window", "cv_per_county", "region_membership")
                o.put(k + "share_longer", float(100 * (v > 0).mean()), len(sub), "percent", f"{c}, {g}: share of "
                      f"counties where the {a} window has the higher cross-validated R2", "cv_per_county",
                      "region_membership")

def sensitivity_fit(o, d):
    s = d["s11"]
    p = m03_eval(d["pc"])[["crop", "FIPS", "rho", "r"]].rename(columns={"r": "r_coupling"})
    s = s.merge(p, on=["crop", "FIPS"], how="left", validate="one_to_one")
    for lab, x, y, defn in (("weighted_on_area_only", "r_area_only", "r_weighted",
                             "county r weighted by cropland fraction on county r weighted by area only"),
                            ("spearman_on_pearson", "r", "rho", "county Spearman rho on county Pearson r")):
        sub = s[np.isfinite(s[x]) & np.isfinite(s[y])]
        o.put(f"sensitivity_fit.{lab}.slope", float(np.polyfit(sub[x], sub[y], 1)[0]), len(sub), "slope",
              f"ordinary least-squares slope of {defn}, five crops pooled, 3-month window", "sensitivity_county",
              "coupling_per_county")

def temperature_held(o, d):
    s = d["s11"].merge(d["reg"][["crop", "FIPS", "region"]], on=["crop", "FIPS"], how="left")
    for c in CROPS:
        for rn, slug in SLUG.items():
            g = s[(s.crop == c) & (s.region == rn)]
            rr, rt = g.r.to_numpy(), g.r_partial_t2m.to_numpy()
            rt = rt[np.isfinite(rt)]
            if len(rr) < 5:
                continue
            k = f"temperature_held.{c}.{slug}."
            o.put(k + "mean_r", float(rr.mean()), len(rr), "r", f"{c}, {rn}: mean county r, 3-month window",
                  "sensitivity_county", "region_membership")
            o.put(k + "mean_r_t2m", float(rt.mean()), len(rt), "r", f"{c}, {rn}: mean county partial r given air "
                  "temperature", "sensitivity_county", "region_membership")
            o.put(k + "drop", float(rr.mean() - rt.mean()), len(rr), "r", f"{c}, {rn}: mean r minus mean r with air "
                  "temperature held", "sensitivity_county", "region_membership")

def temperature_ratio(o, d):
    L = d["L"]
    for c in CROPS:
        o.put(f"temperature_ratio.{c}", float(L[f"s11.partial_t2m.{c}.mean_r"]["value"]
                                             / L[f"coupling.{INDEX}.{c}.l0_7.m03.eval.mean_r"]["value"]), None, "ratio",
              f"{c}: mean county partial r given air temperature over mean county r (3-month ESMI 0-7 cm)", "ledger")

def dry_years(o, d):
    ser = d["ser"]
    for c in CROPS:
        s = ser[ser.crop == c]
        o.put(f"dry_years.{c}", sorted(int(y) for y in s.loc[s[f"{INDEX}_m06"] < -1.0, "year"]), len(s), "year",
              f"{c}: years whose national 6-month ESMI 0-7 cm at the evaluation month is below -1.0", "national_series")

def readings(o, d):
    L = d["L"]
    V = lambda k: L[k]["value"]
    soy = [V(f"coupling.{INDEX}.soybean.l0_7.{t}.eval.mean_r") for t in TS]
    o.put("readings.soybean_county_r.min", min(soy), 3, "r", "soybean: smallest mean county r of the 1-, 3- and "
          "6-month ESMI", "ledger")
    o.put("readings.soybean_county_r.max", max(soy), 3, "r", "soybean: largest mean county r of the 1-, 3- and "
          "6-month ESMI", "ledger")
    nf, nr = V("s10.dr.cotton.n_fell"), V("s10.dr.cotton.n_rose")
    o.put("readings.cotton_fell_share", 100 * nf / (nf + nr), nf + nr, "percent", "cotton: share of counties whose "
          "r fell from August to the evaluation month", "ledger")
    sp = lambda c: [V(f"signsplit.{c}.{w}.{m}.gain_share_from_neg_r") for w in ("m03", "m06") for m in ("eval", "aug")]
    hi = sp("winter_wheat") + sp("cotton")
    o.put("readings.gain_share_from_neg_r.ww_cotton_min", min(hi), 8, "percent", "winter wheat and cotton: smallest "
          "share of the R2 gain from counties with negative r (3 and 6 months, evaluation month and August)", "ledger")
    o.put("readings.gain_share_from_neg_r.ww_cotton_max", max(hi), 8, "percent", "winter wheat and cotton: largest "
          "share of the R2 gain from counties with negative r", "ledger")
    o.put("readings.gain_share_from_neg_r.others_max", max(max(sp(c)) for c in ("corn", "soybean", "sorghum")), 12,
          "percent", "corn, soybean and sorghum: largest share of the R2 gain from counties with negative r", "ledger")
    mv = {(c, t): V(f"cv.{INDEX}.{c}.l0_7.{t}.eval.cvr2_loyo") - V(f"cv.{INDEX}.{c}.l0_7.{t}.eval.cvr2_block")
          for c in CROPS for t in TS}
    o.put("readings.loyo_minus_block.min", min(mv.values()), 15, "R2", "smallest single-year-fold minus "
          "five-year-block cross-validated R2 over five crops and three windows", "ledger")
    o.put("readings.loyo_minus_block.max", max(mv.values()), 15, "R2", "largest single-year-fold minus "
          "five-year-block cross-validated R2", "ledger")

def aug_minus_eval(o, d):
    import county_statistics as B
    pc, reg = d["pc"], d["reg"][["crop", "FIPS", "State_FIPS", "region"]]
    s = pc[(pc.series == f"{INDEX}_swvl1_m03") & pc.month.isin(["eval", "aug"])]
    w = s.pivot_table(index=["crop", "FIPS"], columns="month", values="r").reset_index()
    for col, suf in (("p", "_p"),):
        w = w.merge(s.pivot_table(index=["crop", "FIPS"], columns="month", values=col).reset_index(),
                    on=["crop", "FIPS"], suffixes=("", suf))
    w = w.merge(s[s.month == "eval"][["crop", "FIPS", "irrigated_class"]], on=["crop", "FIPS"], how="left")
    w = w.merge(reg, on=["crop", "FIPS"], how="left")
    w = w.merge(d["cm"][["FIPS", "crop", "eval_month"]].drop_duplicates(["FIPS", "crop"]), on=["crop", "FIPS"], how="left")
    assert w.region.notna().all() and w.State_FIPS.notna().all(), "a county without a region"
    both = np.isfinite(w["eval"]) & np.isfinite(w["aug"])
    assert w.loc[both, "eval_month"].notna().all(), "a county without an evaluation month"
    ident = both & (w["eval"] == w["aug"]) & (w["eval_p"] == w["aug_p"])
    assert (ident == (both & (w.eval_month == 8))).all(), "August-evaluated set differs from the identity set"
    w = w[both & (w.eval_month != 8)]
    for c in CROPS:
        b = w[w.crop == c]
        groups = [("all", b)] + [(f"{SLUG[rn]}.{cl}", b[(b.region == rn) & (b.irrigated_class == cl)])
                                 for rn in SLUG for cl in ("irrigated", "rainfed")]
        for g, sub in groups:
            if not len(sub):
                continue
            v = (sub["aug"] - sub["eval"]).to_numpy()
            st = sub.State_FIPS.to_numpy()
            ns = int(len(set(st)))
            ok = bool(len(sub) >= 10 and ns >= 3)
            where = "all counties" if g == "all" else f"{g.replace('.', ', ')} counties"
            k = f"aug_minus_eval.{c}.{g}."
            defn = (f"{c}, {where} not evaluated in August: cross-county mean of August r minus evaluation-month r, "
                    "3-month ESMI 0-7 cm")
            o.put(k + "mean", float(v.mean()), len(sub), "r", defn, "coupling_per_county", "region_membership",
                  "crop_month_by_county")
            o.put(k + "n_states", ns, len(sub), "states", f"{c}, {where}: states holding the counties",
                  "region_membership")
            o.put(k + "resolved", ok, len(sub), "flag", f"{c}, {where}: 10 or more counties in 3 or more states, so "
                  "the state-bootstrap interval is estimable", "coupling_per_county", "region_membership")
            if ok:
                U, cnt = B.state_draws([set(st)])
                o.put(k + "ci", B.ci(B.boot_mean(v.astype(float), B.mult(U, cnt, st))), len(sub), "r",
                      f"{defn}: 95% interval, the cell's states resampled 2,000 times (seed 20261116), 2.5 and 97.5 "
                      "percentiles", "coupling_per_county", "region_membership", "crop_month_by_county")

def region_tests(o, d):
    from statsmodels.stats.multitest import multipletests
    L = d["L"]
    classes = sorted({k.split(".")[3] for k in L if k.startswith("s8.region.") and k.endswith(".mannwhitney_p")})
    for cls in classes:
        p = [L[f"s8.region.{rn.replace(' ', '_').replace('/', '_')}.{cls}.mannwhitney_p"]["value"] for rn in SLUG]
        q = multipletests(p, method="fdr_bh")[1]
        for (rn, slug), qq in zip(SLUG.items(), q):
            o.put(f"region_tests.{cls}.{slug}.q", float(qq), 5, "q", f"{rn}, {cls} drought class: Benjamini-Hochberg q "
                  "of the Mann-Whitney P across the five regions", "ledger")

GROUPS = (aridity_ww, weighted_hist, record_length, calendar_centre, eval_vs_aug, largest_losses, enso_august,
          best_time_scale, r2_vs_r, aridity_share, sign_shares, irrigated_share, dr2, sensitivity_fit,
          temperature_held, temperature_ratio, dry_years, readings, aug_minus_eval, region_tests)

def compute(d):
    o = Out()
    for g in GROUPS:
        g(o, d)
    return o.v

def selftest(d):
    base = compute(d)
    d2 = dict(d)
    a = d["arid"].copy()
    ww = set(m03_eval(d["pc"]).query("crop == 'winter_wheat'").FIPS)
    f = a[a.FIPS.isin(ww) & (a.aridity_index >= 0.65)].FIPS.iloc[0]
    a.loc[a.FIPS == f, "aridity_index"] = 0.3
    d2["arid"] = a
    o = Out()
    aridity_ww(o, d2)
    moved = o.v["aridity_ww.below_0p50.n"]["value"] == base["aridity_ww.below_0p50.n"]["value"] + 1
    try:
        weighted_hist(Out(), d, scale=1.5)
        refused = False
    except AssertionError:
        refused = True
    print(dict(aridity_plant_moves_count=moved, weight_plant_refused=refused))
    return moved and refused

def main():
    d = load()
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest(d) else 1)
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else OUT
    vals = compute(d)
    meta = dict(script="figure_derived_values.py", inputs={k: dict(path=os.path.basename(p), sha256=sha256(p))
                                                          for k, p in INPUTS.items()})
    for e in vals.values():
        e["source_sha256"] = {n: meta["inputs"][n]["sha256"] for n in e["inputs"]}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(dict(meta=meta, values=vals), f, indent=1, sort_keys=True)
    print("wrote", out, len(vals), "entries")

if __name__ == "__main__":
    main()
