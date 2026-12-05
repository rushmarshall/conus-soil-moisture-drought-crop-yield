#!/usr/bin/env python3
"""State-year crop calendars from NASS Crop Progress and the county-year evaluation months of the year-specific calendar test.

Reads no yield value. Input: $CH1_WORK/evidence/nass_crop_progress_state_weekly.csv.gz (nass_tables.py; SURVEY, STATE, weekly
PROGRESS). For each crop the maturity proxy below reaches 50% on a day found by linear interpolation between the two weekly
reports that bracket 50 (a state-year whose first report is already above 50, or that never reaches 50, has no date). Proxies,
fixed before any yield was read:
  corn PCT MATURE; soybean PCT DROPPING LEAVES (PCT MATURE starts in 2014); sorghum PCT MATURE;
  cotton PCT BOLLS OPENING (no maturity series); winter wheat PCT HARVESTED (PCT MATURE starts in 2014).
Stage dates (descriptive): corn SILKING, soybean BLOOMING and SETTING PODS, sorghum HEADED, cotton SETTING BOLLS, winter
wheat HEADED.
Evaluation day per county-year under four calendars (all read on the county-years whose state has a proxy date that year):
  R   static: the GGCMI Phase 3 rainfed anchor (maturity - 30 d) of the county, fixed across years
  Ya  year-specific (primary): the static anchor + the state-year anomaly of the proxy date (date minus its 1981-2021 state mean)
  S   NASS level, static: the state mean proxy date - 30 d
  Y   NASS state-year: the state-year proxy date - 30 d
Writes results/evidence_phenology/{state_year_dates.csv, calendar_summary.json}.
Usage: python code/evidence/phenology_dates.py [selftest]
"""
import os, sys, json
import numpy as np
import pandas as pd
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from paths import WORK, RESULTS  # noqa: E402

OUT = os.path.join(RESULTS, "evidence_phenology")
PROG = os.path.join(WORK, "evidence", "nass_crop_progress_state_weekly.csv.gz")
CS = os.path.join(RESULTS, "panel", "county_set.csv")
PROXY = dict(corn="CORN - PROGRESS, MEASURED IN PCT MATURE",
             soybean="SOYBEANS - PROGRESS, MEASURED IN PCT DROPPING LEAVES",
             sorghum="SORGHUM - PROGRESS, MEASURED IN PCT MATURE",
             cotton="COTTON, UPLAND - PROGRESS, MEASURED IN PCT BOLLS OPENING",
             winter_wheat="WHEAT, WINTER - PROGRESS, MEASURED IN PCT HARVESTED")
STAGE = dict(corn=["CORN - PROGRESS, MEASURED IN PCT SILKING"],
             soybean=["SOYBEANS - PROGRESS, MEASURED IN PCT BLOOMING", "SOYBEANS - PROGRESS, MEASURED IN PCT SETTING PODS"],
             sorghum=["SORGHUM - PROGRESS, MEASURED IN PCT HEADED"],
             cotton=["COTTON, UPLAND - PROGRESS, MEASURED IN PCT SETTING BOLLS"],
             winter_wheat=["WHEAT, WINTER - PROGRESS, MEASURED IN PCT HEADED"])
Y0, Y1 = 1950, 2021
MONTH_START = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def month_of_day(d):     # further_analyses.month_of_day, copied (it imports nothing else)
    d = ((np.asarray(d, float) - 1) % 365) + 1
    return np.searchsorted(MONTH_START, d, side="left").clip(1, 12)


def day50(g):
    """Day of year (1-365, Feb 29 folded) on which a weekly percent series reaches 50, by linear interpolation."""
    g = g.sort_values("date")
    v, t = g.v.values, g.doy.values
    k = np.nonzero(v >= 50)[0]
    if not len(k):
        return np.nan
    i = k[0]
    if i == 0:
        return float(t[0]) if v[0] == 50 else np.nan
    return float(t[i - 1] + (50 - v[i - 1]) * (t[i] - t[i - 1]) / (v[i] - v[i - 1]))


def dates():
    P = pd.read_csv(PROG, dtype=str)
    P = P[P.SHORT_DESC.isin(set(PROXY.values()) | {s for v in STAGE.values() for s in v})].copy()
    P["v"] = pd.to_numeric(P.VALUE.str.replace(",", ""), errors="coerce")
    P["date"] = pd.to_datetime(P.WEEK_ENDING)
    leap = P.date.dt.is_leap_year & (P.date.dt.dayofyear > 59)
    P["doy"] = P.date.dt.dayofyear - leap.astype(int)
    P["year"] = P.YEAR.astype(int); P["state"] = P.STATE_FIPS_CODE.astype(int)
    P = P[np.isfinite(P.v) & (P.year <= Y1)]
    rows = []
    for (s, st, y), g in P.groupby(["SHORT_DESC", "state", "year"]):
        rows.append(dict(short_desc=s, state=st, year=y, day50=day50(g), n_reports=len(g)))
    D = pd.DataFrame(rows)
    inv = {v: k for k, v in PROXY.items()}
    D["crop"] = D.short_desc.map(inv); D["role"] = np.where(D.crop.notna(), "proxy", "stage")
    for c, ss in STAGE.items():
        D.loc[D.short_desc.isin(ss), "crop"] = c
    return D


def county_months(D, crop, fips, anchor, state):
    """(C, T) evaluation months under R, Ya, S, Y on the county-years whose state has a proxy date (else NaN)."""
    T = Y1 - Y0 + 1
    q = D[(D.crop == crop) & (D.role == "proxy") & np.isfinite(D.day50)]
    mean_s = q.groupby("state").day50.mean()
    day = np.full((len(fips), T), np.nan)
    for (st, y), v in q.set_index(["state", "year"]).day50.items():
        day[state == st, y - Y0] = v
    ms = mean_s.reindex(state).values[:, None]
    have = np.isfinite(day)
    R = np.where(have, month_of_day(anchor)[:, None], np.nan)
    Ya = np.where(have, month_of_day(anchor[:, None] + (day - ms)), np.nan)
    S = np.where(have, month_of_day(ms - 30.0), np.nan)
    Y = np.where(have, month_of_day(day - 30.0), np.nan)
    return dict(R=R, Ya=Ya, S=S, Y=Y, day=day, anomaly=day - ms)


def selftest():
    g = pd.DataFrame(dict(date=pd.to_datetime(["2000-09-03", "2000-09-10", "2000-09-17"]), v=[20.0, 40.0, 70.0], doy=[247, 254, 261]))
    a = day50(g) == 254 + 10 * 7 / 30
    b = np.isnan(day50(g.assign(v=[60.0, 70, 80]))) and np.isnan(day50(g.assign(v=[1.0, 2, 3])))
    c = month_of_day(np.array([31, 32, 365, 366])).tolist() == [1, 2, 12, 1]
    ok = bool(a and b and c); print(json.dumps(dict(interp=bool(a), invalid=bool(b), month=bool(c), pass_=ok))); return ok


def main():
    assert selftest()
    os.makedirs(OUT, exist_ok=True)
    D = dates(); D.to_csv(os.path.join(OUT, "state_year_dates.csv"), index=False)
    cs = pd.read_csv(CS)
    summ = {}
    for c in PROXY:
        x = cs[cs.crop == c].sort_values("FIPS")
        fips, st, anc = x.FIPS.values, x.State_FIPS.values, x.anchor_day_noirr.values.astype(float)
        m = county_months(D, c, fips, anc, st)
        have = np.isfinite(m["R"])
        q = D[(D.crop == c) & (D.role == "proxy")]
        sd = q[np.isfinite(q.day50)].groupby("state").day50.std()
        summ[c] = dict(proxy=PROXY[c], state_years_with_date=int(np.isfinite(q.day50).sum()), state_years_reported=int(len(q)),
                       states_with_dates=int(q[np.isfinite(q.day50)].state.nunique()),
                       sample_states_with_dates=int(len(set(st) & set(q[np.isfinite(q.day50)].state))), counties_with_any_date=int(np.isfinite(m["day"]).any(1).sum()), n_counties=int(len(fips)),
                       county_years_with_date=int(have.sum()),
                       share_month_moved_Ya_vs_R=float((m["Ya"] != m["R"])[have].mean()),
                       share_month_moved_Y_vs_S=float((m["Y"] != m["S"])[have].mean()),
                       share_month_differs_S_vs_R=float((m["S"] != m["R"])[have].mean()),
                       median_state_sd_days=float(sd.median()), max_state_sd_days=float(sd.max()),
                       mean_level_minus_record_days=float(np.nanmean((m["day"] - 30.0) - anc[:, None])))
    json.dump(summ, open(os.path.join(OUT, "calendar_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(0 if selftest() else 1)
    main()
