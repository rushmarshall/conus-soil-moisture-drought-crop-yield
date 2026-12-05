#!/usr/bin/env python3
"""County irrigated share that changes over time, from the Census of Agriculture, for the irrigation-period test.

Reads no yield value. Input: $CH1_WORK/evidence/nass_census_county_acres_harvested.csv.gz (nass_tables.py; CENSUS, COUNTY,
AREA HARVESTED, domain TOTAL; census years 1997, 2002, 2007, 2012, 2017, 2022). Share = irrigated acres harvested / acres
harvested of the crop: corn CORN, GRAIN; soybean SOYBEANS; winter wheat WHEAT, WINTER; cotton COTTON; sorghum SORGHUM, GRAIN.
A withheld value (D) is missing, never zero, and is counted; (Z) (under half a unit) is zero. Shares are interpolated linearly
by year between census years (held at the nearest census outside them) to give a county-year share for 1997-2021. Earlier
county censuses are not in Quick Stats, which starts at 1997.
Also read: the MIRCA-OS share of the analysis (results/panel/irrigated_share_by_county.csv; MIRCA-OS takes US crop-specific
irrigated area from this census, Kebede et al. 2025, so the census adds timing, not an independent geography) and the regions
(results/diagnostics/region_membership.csv).
Writes results/evidence_irrigation/{census_share_county_year.csv.gz, census_share_county_census_year.csv.gz, census_share_summary.json}.
Usage: python code/evidence/census_irrigated_share.py [selftest]
"""
import os, sys, json
import numpy as np
import pandas as pd
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from paths import WORK, RESULTS  # noqa: E402

R = RESULTS
OUT = os.path.join(R, "evidence_irrigation")
CENS = os.path.join(WORK, "evidence", "nass_census_county_acres_harvested.csv.gz")
ITEM = dict(corn="CORN, GRAIN", soybean="SOYBEANS", winter_wheat="WHEAT, WINTER", cotton="COTTON", sorghum="SORGHUM, GRAIN")
YRS = np.arange(1997, 2022)
CB = (17, 18, 19, 26, 27, 29, 39, 55)
BINS = [0.0, 0.10, 0.25, 0.50, np.inf]


def parse(v):
    v = str(v).strip().replace(",", "")
    if v == "(D)":
        return np.nan, "D"
    if v == "(Z)":
        return 0.0, "Z"
    try:
        return float(v), ""
    except ValueError:
        return np.nan, "other"


def shares():
    C = pd.read_csv(CENS, dtype=str)
    C = C[C.COUNTY_ANSI.notna() & (C.COUNTY_ANSI.str.strip() != "")].copy()
    C["FIPS"] = C.STATE_FIPS_CODE.astype(int) * 1000 + C.COUNTY_ANSI.astype(int)
    C["year"] = C.YEAR.astype(int)
    pv = C.VALUE.map(parse); C["v"] = [p[0] for p in pv]; C["flag"] = [p[1] for p in pv]
    out, cnt = [], {}
    for crop, it in ITEM.items():
        tot = C[C.SHORT_DESC == f"{it} - ACRES HARVESTED"].set_index(["FIPS", "year"])
        irr = C[C.SHORT_DESC == f"{it}, IRRIGATED - ACRES HARVESTED"].set_index(["FIPS", "year"])
        assert not tot.index.duplicated().any() and not irr.index.duplicated().any(), crop
        j = tot[["v", "flag"]].join(irr[["v", "flag"]], rsuffix="_irr", how="left")
        # an absent irrigated row with a reported total means no irrigated acres reported: zero
        j["v_irr"] = np.where(j.flag_irr.isna() & j.v.notna(), 0.0, j.v_irr)
        j["share"] = (j.v_irr / j.v).clip(0, 1)
        j.loc[~(j.v > 0), "share"] = np.nan
        cnt[crop] = dict(county_census_rows=int(len(j)), total_withheld_D=int((j.flag == "D").sum()),
                         irrigated_withheld_D=int((j.flag_irr == "D").sum()), share_finite=int(np.isfinite(j.share).sum()),
                         irrigated_absent_set_zero=int((j.flag_irr.isna() & j.v.notna()).sum()))
        j = j.reset_index(); j["crop"] = crop
        out.append(j[["crop", "FIPS", "year", "v", "v_irr", "share", "flag", "flag_irr"]])
    return pd.concat(out), cnt


def interp(S):
    """county-year share 1997-2021 by linear interpolation between census years with a finite share."""
    rows = []
    for (crop, f), g in S[np.isfinite(S.share)].groupby(["crop", "FIPS"]):
        g = g.sort_values("year")
        rows.append(pd.DataFrame(dict(crop=crop, FIPS=f, year=YRS, share=np.interp(YRS, g.year.values, g.share.values),
                                      n_census=len(g))))
    return pd.concat(rows)


def selftest():
    a = parse("(D)"); b = parse("(Z)"); c = parse("1,234")
    s = pd.DataFrame(dict(crop="corn", FIPS=1, year=[1997, 2007], share=[0.1, 0.3]))
    i = interp(s)
    ok = (np.isnan(a[0]) and a[1] == "D" and b == (0.0, "Z") and c == (1234.0, "")
          and abs(i[i.year == 2002].share.iloc[0] - 0.2) < 1e-12 and i[i.year == 2021].share.iloc[0] == 0.3)
    print(json.dumps(dict(pass_=bool(ok)))); return bool(ok)


def main():
    assert selftest()
    os.makedirs(OUT, exist_ok=True)
    S, cnt = shares()
    I = interp(S)
    I.to_csv(os.path.join(OUT, "census_share_county_year.csv.gz"), index=False)
    S.to_csv(os.path.join(OUT, "census_share_county_census_year.csv.gz"), index=False)
    cs = pd.read_csv(os.path.join(R, "panel", "county_set.csv"))
    mir = pd.read_csv(os.path.join(R, "panel", "irrigated_share_by_county.csv"))
    reg = pd.read_csv(os.path.join(R, "diagnostics", "region_membership.csv"))
    summ = {}
    for crop in ITEM:
        x = cs[cs.crop == crop][["FIPS", "State_FIPS"]]
        x = x.merge(mir[mir.crop == crop][["FIPS", "irrigated_share"]], on="FIPS", how="left")
        cm = I[I.crop == crop].groupby("FIPS").share.mean().rename("census_mean_1997_2021")
        c0 = S[(S.crop == crop) & S.year.isin([2002, 2007, 2012, 2017])].groupby("FIPS").share.mean().rename("census_2002_2017")
        x = x.merge(cm, left_on="FIPS", right_index=True, how="left").merge(c0, left_on="FIPS", right_index=True, how="left")
        x = x.merge(reg[reg.crop == crop][["FIPS", "region"]], on="FIPS", how="left")
        f = np.isfinite(x.irrigated_share) & np.isfinite(x.census_2002_2017)
        k = lambda s: np.searchsorted(BINS, s, side="right") - 1
        cb = x.State_FIPS.isin(CB)
        cls = {}
        for nm, col in (("mirca", "irrigated_share"), ("census", "census_mean_1997_2021")):
            v = x[col].values; ok = np.isfinite(v); kk = np.where(ok, k(np.nan_to_num(v, nan=-1)), -1)
            cls[nm] = {f"c{j}": dict(n=int(((kk == j) & cb).sum()), n_states=int(x[(kk == j) & cb].State_FIPS.nunique())) for j in range(4)}
            cls[nm]["missing"] = int((~ok & cb).sum())
        tv = I[I.crop == crop].groupby("FIPS").share.agg(lambda s: s.max() - s.min())
        summ[crop] = dict(counts=cnt[crop], n_sample=int(len(x)), census_share_available=int(np.isfinite(x.census_mean_1997_2021).sum()),
                          spearman_census2002_2017_vs_mirca=float(x[f].census_2002_2017.rank().corr(x[f].irrigated_share.rank())),
                          max_abs_diff_census2002_2017_vs_mirca_median=float(np.median(np.abs(x[f].census_2002_2017 - x[f].irrigated_share))),
                          class_agreement_025=float(((x[f].census_2002_2017 >= 0.25) == (x[f].irrigated_share >= 0.25)).mean()),
                          within_county_range_1997_2021=dict(median=float(tv.median()), p90=float(tv.quantile(0.9)), share_over_0p10=float((tv > 0.10).mean())),
                          corn_belt_classes=cls)
    json.dump(summ, open(os.path.join(OUT, "census_share_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(0 if selftest() else 1)
    main()
