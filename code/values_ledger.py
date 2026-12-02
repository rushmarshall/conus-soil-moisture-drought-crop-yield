"""The values ledger: the full table of values that the analysis computes and checks, among them those of the text, tables and figures, each with its definition, sample size and source.

results/values.json starts as the values of the published run (data/printed_values.csv). add() writes each value an analysis
computes; where the published run holds the same key, the two are compared and the comparison is appended to
results/values_comparison.csv, so that a rerun shows which values it reproduced.
"""
import csv
import json
import math
import os
import re

from paths import LEDGER, RESULTS

FIELDS = ("value", "definition", "n", "source", "line")
HERE = os.path.dirname(os.path.abspath(__file__))
REL = "results/"
COMPARISON = os.path.join(RESULTS, "values_comparison.csv")


def load(path=LEDGER):
    return json.load(open(path)) if os.path.exists(path) else {}


def _same(a, b, rtol=1e-9, atol=1e-12):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if a is None or b is None:
            return a is b
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
    return a == b


def add(entries, path=LEDGER):
    """Write new values; compare each with the published value of the same key and record the comparison."""
    led = load(path)
    rows = []
    for k, e in entries.items():
        miss = [f for f in FIELDS if f not in e]
        if miss:
            raise ValueError(f"{k}: missing {miss}")
        if k in led:
            rows.append(dict(key=k, published=json.dumps(led[k]["value"]), reproduced=json.dumps(e["value"]),
                             equal=_same(led[k]["value"], e["value"])))
    led.update(entries)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(led, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    if rows:
        new = not os.path.exists(COMPARISON)
        with open(COMPARISON, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["key", "published", "reproduced", "equal"])
            if new:
                w.writeheader()
            w.writerows(rows)
    return led


def line(fn, pattern):
    """File and line of the code that computed a value, for the source field of an entry."""
    try:
        for i, l in enumerate(open(os.path.join(HERE, fn)), 1):
            if re.search(pattern, l):
                return f"{fn}:{i}"
    except OSError:
        pass
    return fn


def e(value, definition, n, source, ln, unit=None):
    d = dict(value=value, definition=definition, n=n, source=REL + source, line=ln)
    if unit:
        d["unit"] = unit
    return d
