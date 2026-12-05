#!/usr/bin/env python3
"""The two NASS tables of the calendar and irrigation-period steps, selected from the Quick Stats bulk crops file that acquire.py nass places
under $CH1_SOURCE/nass/qs.crops.txt.gz (the published run read the release of 30 July 2026; the bulk file is the key-free route
to the rows the Quick Stats API serves):
  $CH1_WORK/evidence/nass_crop_progress_state_weekly.csv.gz       SURVEY, STATE, PROGRESS rows, five commodities
  $CH1_WORK/evidence/nass_census_county_acres_harvested.csv.gz    CENSUS, COUNTY, AREA HARVESTED rows, domain TOTAL, five commodities
Usage: python code/evidence/nass_tables.py
"""
import os, sys, json, hashlib, time
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from paths import SOURCE, WORK  # noqa: E402

BULK = os.path.join(SOURCE, "nass", "qs.crops.txt.gz")
EV = os.path.join(WORK, "evidence")
PROG = os.path.join(EV, "nass_crop_progress_state_weekly.csv.gz")
CENS = os.path.join(EV, "nass_census_county_acres_harvested.csv.gz")
COMM = {"CORN", "SOYBEANS", "SORGHUM", "COTTON", "WHEAT"}
COLS = ["SOURCE_DESC", "COMMODITY_DESC", "CLASS_DESC", "PRODN_PRACTICE_DESC", "UTIL_PRACTICE_DESC", "STATISTICCAT_DESC",
        "UNIT_DESC", "SHORT_DESC", "DOMAIN_DESC", "AGG_LEVEL_DESC", "STATE_FIPS_CODE", "STATE_ALPHA", "COUNTY_ANSI",
        "YEAR", "FREQ_DESC", "REFERENCE_PERIOD_DESC", "WEEK_ENDING", "VALUE"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    import pandas as pd
    t0 = time.time(); P, C = [], []
    for i, ch in enumerate(pd.read_csv(BULK, sep="\t", dtype=str, usecols=COLS, chunksize=2_000_000)):
        ch = ch[ch.COMMODITY_DESC.isin(COMM)]
        P.append(ch[(ch.SOURCE_DESC == "SURVEY") & (ch.AGG_LEVEL_DESC == "STATE") & (ch.STATISTICCAT_DESC == "PROGRESS")])
        C.append(ch[(ch.SOURCE_DESC == "CENSUS") & (ch.AGG_LEVEL_DESC == "COUNTY") & (ch.STATISTICCAT_DESC == "AREA HARVESTED")
                    & (ch.DOMAIN_DESC == "TOTAL")])
        print(f"chunk {i}: {time.time() - t0:.0f}s", flush=True)
    P, C = pd.concat(P), pd.concat(C)
    os.makedirs(EV, exist_ok=True)
    P.to_csv(PROG, index=False); C.to_csv(CENS, index=False)
    meta = dict(source=os.path.basename(BULK), source_sha256=sha(BULK), progress=dict(file=os.path.basename(PROG), rows=len(P), sha256=sha(PROG)),
                census=dict(file=os.path.basename(CENS), rows=len(C), sha256=sha(CENS)), census_years=sorted(C.YEAR.unique()))
    json.dump(meta, open(os.path.join(EV, "nass_tables.provenance.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
