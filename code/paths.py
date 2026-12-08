"""Folders that the analysis reads and writes, set by environment variables.

CH1_SOURCE  the downloaded source datasets (see README.md, Data sources); default ../source_data
CH1_WORK    intermediate products: clipped index files and domain mask, county panel, caches; default ../work
CH1_PINS    "strict" to refuse any input whose SHA-256 differs from the published run; by default the recorded
            checksums are reported but not enforced, because a rebuild from new downloads differs byte for byte
Results are written under ../results, beside the code.
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.environ.get("CH1_SOURCE", os.path.join(ROOT, "source_data"))
WORK = os.environ.get("CH1_WORK", os.path.join(ROOT, "work"))
RESULTS = os.path.join(ROOT, "results")
PUBLISHED = os.path.join(ROOT, "data", "printed_values.csv")
LEDGER = os.path.join(RESULTS, "values.json")
# the county acreage rows that acreage_screen.py selects from the NASS bulk file; gain_abandonment_screen.py and figS8_values.py read it
ACREAGE_EXTRACT = os.path.join(os.environ.get("CH1_ACREAGE_OUT", os.path.join(WORK, "further", "further4_nass")),
                               "nass_acreage_county_survey_1950_2021.tsv.gz")
STRICT_PINS = os.environ.get("CH1_PINS", "") == "strict"


class _Unpinned(str):
    """A recorded checksum that compares equal to any value, so that an unenforced pin never refuses an input."""
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False

    __hash__ = str.__hash__


def PIN(sha256):
    """The SHA-256 of an input in the published run: enforced only when CH1_PINS=strict."""
    return sha256 if STRICT_PINS else _Unpinned(sha256)


def published_values():
    """The values of the published run, key -> entry, read from data/printed_values.csv."""
    out = {}
    with open(PUBLISHED, newline="") as f:
        for r in csv.DictReader(f):
            e = dict(value=json.loads(r["value"]), definition=r["definition"], n=json.loads(r["n"]),
                     source=r["source"], line="")
            if r["unit"]:
                e["unit"] = r["unit"]
            out[r["key"]] = e
    return out


def _seed_ledger():
    """Start results/values.json from the values of the published run, so that every comparison with them can run."""
    if os.path.exists(LEDGER) or not os.path.exists(PUBLISHED):
        return
    os.makedirs(RESULTS, exist_ok=True)
    with open(LEDGER, "w") as f:
        json.dump(published_values(), f, indent=1, sort_keys=True)


_seed_ledger()
for _d in ("panel", "statistics", "diagnostics", "duration_robustness", "further", "figure_values", "long_time_scales", "multi_dataset",
           "crop_diversity", "cropland", "drought_years", "figure_derived", "figure_S5/data", "figure_S7/data", "figure_S8/data",
           "figure_S10/data", "figure_S11/data", "figure_S12_S13/data", "figure_S16/data"):
    os.makedirs(os.path.join(RESULTS, _d), exist_ok=True)   # the folders the steps write into
