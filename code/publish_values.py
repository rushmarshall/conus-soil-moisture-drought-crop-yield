"""Append values computed in this repository to data/printed_values.csv, in the row form of that table.

append(entries) writes one row per key the table does not hold (key, value as JSON with sorted keys, as the exported rows are,
unit, n as JSON, definition, source) and
refuses a key it already holds, so that a published value is never replaced; the rows already in the table are left as they are.
Usage: python code/publish_values.py --selftest
"""
import csv
import io
import json
import os
import sys

from paths import PUBLISHED

FIELDS = ["key", "value", "unit", "n", "definition", "source"]


def rows(entries):
    return [[k, json.dumps(e["value"], sort_keys=True), e.get("unit", ""), json.dumps(e.get("n")), str(e["definition"]), str(e.get("source", ""))]
            for k, e in entries.items()]


def append(entries, path=PUBLISHED):
    with open(path, newline="") as f:
        r = csv.reader(f)
        assert next(r) == FIELDS, "unexpected header"
        held = {row[0] for row in r}
    clash = sorted(set(entries) & held)
    if clash:
        raise ValueError(f"{len(clash)} keys already published, nothing written: {clash[:5]}")
    raw = open(path, "rb").read()
    assert raw.endswith(b"\n"), "table does not end in a newline"
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows(entries))
    with open(path, "a", newline="") as f:
        f.write(buf.getvalue())
    return len(entries)


def selftest():
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "t.csv")
    open(p, "w").write(",".join(FIELDS) + "\n" + 'a,1.0,R2,3,"x, y",results/a.json\n')
    e = dict(value=[0.1, -0.2], unit="R2", n=5, definition="mean, with comma", source="results/b.json")
    append({"b": e}, p)
    back = list(csv.DictReader(open(p, newline="")))
    ok = [r["key"] for r in back] == ["a", "b"] and json.loads(back[1]["value"]) == [0.1, -0.2] and back[0]["definition"] == "x, y"
    try:
        append({"a": e}, p); refused = False
    except ValueError:
        refused = True
    assert ok and refused and len(open(p).read().splitlines()) == 3, (ok, refused)
    print("publish_values selftest pass (round trip, existing key refused, nothing rewritten)")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
