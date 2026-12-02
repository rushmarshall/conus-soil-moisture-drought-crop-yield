
"""The rainfed maturity day of corn against that of soybean in the GGCMI Phase 3 calendar, over the Corn Belt counties that grow both crops in the county sample (median difference and the share of counties where corn matures later), and the share of each crop's Corn Belt counties evaluated in August or September; reads results/panel/crop_month_by_county.csv and writes the values into results/values.json.
Usage: calendar_maturity_gap.py [--dry]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, shutil
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import values_ledger as NL
import further_analyses as B

SRC = "results/panel/crop_month_by_county.csv"
LINE = "calendar_maturity_gap.py:keys"

def keys():
    cm = pd.read_csv(os.path.join(RESULTS, "panel", "crop_month_by_county.csv"))
    belt = cm[(cm.FIPS // 1000).isin(B.REGIONS["Corn Belt"])]
    p = belt.pivot_table(index="FIPS", columns="crop", values="maturity_day_noirr")
    d = (p["corn"] - p["soybean"]).dropna()
    k = {}
    def put(key, value, definition, n, unit):
        k[key] = dict(value=value, definition=definition, n=n, source=SRC, line=LINE, unit=unit)
    put("cal.cornbelt.corn_minus_soybean.maturity_day.median", float(d.median()),
        "Corn Belt counties (REGIONS, states 17 18 19 26 27 29 39 55) with both crops in the fixed set: median over counties of the "
        "GGCMI Phase 3 rainfed maturity day of corn minus that of soybean (maturity_day_noirr)", int(len(d)), "days")
    put("cal.cornbelt.corn_minus_soybean.maturity_day.share_corn_later", float(100 * (d > 0).mean()),
        "share of those counties whose rainfed maturity day of corn is later than that of soybean", int(len(d)), "percent")
    for c, m in (("soybean", 8), ("corn", 9)):
        s = belt[belt.crop == c]
        put(f"cal.cornbelt.{c}.eval_month_{m:02d}.share", float(100 * (s.eval_month == m).mean()),
            f"share of Corn Belt {c} counties of the fixed set whose evaluation month is month {m}", int(len(s)), "percent")
    return k

def main():
    k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0))
    if "--dry" in sys.argv:
        return
    NL.add(k); print("added", len(k))

if __name__ == "__main__":
    main()
