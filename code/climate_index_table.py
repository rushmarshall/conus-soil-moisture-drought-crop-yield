#!/usr/bin/env python3
"""The monthly ONI, PDO and AMO table, with the AMO taken by date from the NOAA PSL series.

The table merged_climate_indices_ONI_PDO_AMO.csv holds one row per month from 1950-01 to 2024-12. Its AMO column is the
NOAA Physical Sciences Laboratory AMO index, unsmoothed, from the Kaplan SST V2 (amon.us.long.data, distributed at
https://psl.noaa.gov/data/correlation/amon.us.long.data). This step writes the table again with the same name and
columns: the Date, ONI, PDO and ENSO_Phase fields of each dated row are kept as they stand, character for character;
each row's AMO is the PSL value of the same year and month, left empty where PSL has no value (from 2023-02); the two
phase columns are recomputed from the AMO and PDO with the rule of the earlier columns; and no row without a date is
written.

Phase rule (checked against every row of the input table before anything is written):
  AMO_Phase       AMO+ where AMO > 0, AMO- where AMO <= 0, empty where the AMO is missing
  Combined_Phase  AMO+ PDO+ (N Plains Drought Risk), AMO+ PDO- (SW Drought Risk), AMO- PDO+ (Low Risk) or
                  AMO- PDO- (Moderate) by the two signs where |PDO| > 0.5; Mixed/Neutral where |PDO| <= 0.5;
                  Missing where the PDO or the AMO is missing
Checks (any failure exits 1 and writes nothing):
  C1 the phase rule reproduces AMO_Phase and Combined_Phase of every row of the input table
  C2 the header and the Date, ONI, PDO and ENSO_Phase fields of every output row equal those of the dated input rows
  C3 every output row has a date; the dates run month by month from 1950-01 to 2024-12 with none repeated
  C4 against the PSL series read by a second parser, on the same year and month: r = 1 and max |difference| = 0 over
     every month with an AMO, the months with an AMO are exactly the PSL months from 1950-01, and the AMO of 1950-01 to
     1950-04 is 0.105, -0.040, -0.112, -0.137
Self-test (--selftest): the real table passes, and the column moved down by one row and the column written by row
position (the error this step corrects) each fail C4; an input that still has undated rows (the table written by row
position) must fail C4 as well, while an input already rebuilt by this step is rebuilt unchanged.
Usage: climate_index_table.py <table_in> <psl_amon.us.long.data> <table_out>
       climate_index_table.py --selftest <table_in> <psl_amon.us.long.data>
"""
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import csv
import io
import sys
import numpy as np

HEADER = "Date,ONI,PDO,ENSO_Phase,AMO,AMO_Phase,Combined_Phase"
LABEL = {("+", "+"): "AMO+ PDO+ (N Plains Drought Risk)", ("+", "-"): "AMO+ PDO- (SW Drought Risk)",
         ("-", "+"): "AMO- PDO+ (Low Risk)", ("-", "-"): "AMO- PDO- (Moderate)"}
ANCHOR = {"1950-01-01": 0.105, "1950-02-01": -0.040, "1950-03-01": -0.112, "1950-04-01": -0.137}


def psl_by_month(path):
    """{'YYYY-MM-01': value} from a PSL monthly file: first line holds the first and last year, then one line per year."""
    with open(path) as f:
        y0, y1 = (int(t) for t in f.readline().split()[:2])
        out = {}
        for line in f:
            t = line.split()
            if len(t) == 13 and t[0].isdigit() and y0 <= int(t[0]) <= y1:
                for m, v in enumerate(t[1:], 1):
                    if float(v) > -99:
                        out[f"{int(t[0]):04d}-{m:02d}-01"] = v
    return out


def psl_second_parser(path):
    """The same file read with numpy, as a check independent of psl_by_month: dates and float values."""
    y0, y1 = np.loadtxt(path, max_rows=1, dtype=int)[:2]
    a = np.loadtxt(path, skiprows=1, max_rows=y1 - y0 + 1)
    assert (a[:, 0] == np.arange(y0, y1 + 1)).all()
    v = a[:, 1:].ravel()
    d = [f"{y:04d}-{m:02d}-01" for y in range(y0, y1 + 1) for m in range(1, 13)]
    return {k: x for k, x in zip(d, v) if x > -99}


def phases(amo, pdo):
    """(AMO_Phase, Combined_Phase) from the AMO and PDO fields as text ('' where missing)."""
    ap = "" if amo == "" else ("AMO+" if float(amo) > 0 else "AMO-")
    if amo == "" or pdo == "":
        return ap, "Missing"
    if abs(float(pdo)) <= 0.5:
        return ap, "Mixed/Neutral"
    return ap, LABEL[(ap[-1], "+" if float(pdo) > 0 else "-")]


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        text = f.read()
    lines = text.split("\n")
    assert lines[0] == HEADER and lines[-1] == "", "unexpected header or file ending"
    return lines[1:-1]


def build(rows, psl):
    out = [HEADER]
    for line in rows:
        f = next(csv.reader([line]))
        if f[0] == "":
            continue
        amo = repr(float(psl[f[0]])) if f[0] in psl else ""
        out.append(",".join(line.split(",")[:4] + [amo, *phases(amo, f[2])]))
    return "\n".join(out) + "\n"


def check(rows, text, psl_file):
    c = {}
    bad = [l for l in rows if (lambda f: phases(f[4], f[2]) != (f[5], f[6]))(next(csv.reader([l])))]
    c["C1_phase_rule"] = dict(rows=len(rows), mismatched=len(bad), pass_=not bad)
    out = text.split("\n")[1:-1]
    dated_in = [l for l in rows if not l.startswith(",")]
    same4 = len(out) == len(dated_in) and all(a.split(",")[:4] == b.split(",")[:4] for a, b in zip(out, dated_in))
    c["C2_fields_kept"] = dict(rows_out=len(out), rows_dated_in=len(dated_in), header=text.split("\n")[0] == HEADER,
                               pass_=bool(same4 and text.split("\n")[0] == HEADER))
    dates = [l.split(",")[0] for l in out]
    want = [f"{y:04d}-{m:02d}-01" for y in range(1950, 2025) for m in range(1, 13)]
    c["C3_dated"] = dict(undated=sum(d == "" for d in dates), n=len(dates), pass_=dates == want)
    ref = psl_second_parser(psl_file)
    tab = {l.split(",")[0]: float(l.split(",")[4]) for l in out if l.split(",")[4] != ""}
    k = sorted(tab)
    a, b = np.array([tab[d] for d in k]), np.array([ref.get(d, np.nan) for d in k])
    ok = np.isfinite(b)
    r = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else float("nan")
    dmax = float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else float("nan")
    expect = sorted(d for d in ref if "1950-01-01" <= d <= "2024-12-01")
    anchor = all(abs(tab.get(d, np.nan) - v) == 0 for d, v in ANCHOR.items())
    c["C4_psl_by_date"] = dict(n=len(k), n_psl=int(ok.sum()), r=r, max_abs_diff=dmax, months_equal=k == expect,
                               anchor=anchor, pass_=bool(ok.all() and k == expect and r > 1 - 1e-12 and dmax == 0 and anchor))
    return c


def selftest(table_in, psl_file):
    rows = read_rows(table_in)
    psl = psl_by_month(psl_file)
    real = check(rows, build(rows, psl), psl_file)
    res = dict(real=all(v["pass_"] for v in real.values()))
    good = build(rows, psl).split("\n")
    body = good[1:-1]
    amo = [l.split(",")[4] for l in body]
    shift = [",".join(l.split(",")[:4] + [a] + l.split(",")[5:]) for l, a in zip(body, [""] + amo[:-1])]
    pos_vals = [psl[d] for d in sorted(psl)]
    positional = [",".join(l.split(",")[:4] + [repr(float(v))] + l.split(",")[5:]) for l, v in zip(body, pos_vals)]
    dated_in = "\n".join([HEADER] + [l for l in rows if not l.startswith(",")]) + "\n"
    plants = [("shift_one_row", "\n".join([good[0]] + shift) + "\n"), ("row_position", "\n".join([good[0]] + positional) + "\n")]
    if any(l.startswith(",") for l in rows):   # an input with undated rows is the positional table: it must fail too
        plants.append(("input_table", dated_in))
    else:                                      # an input this step already wrote is written again byte for byte
        res["rebuild_unchanged"] = build(rows, psl) == "\n".join([HEADER] + rows) + "\n"
    for name, t in plants:
        c4 = check(rows, t, psl_file)["C4_psl_by_date"]
        res[f"plant_{name}_fails_C4"] = not c4["pass_"]
        res[f"plant_{name}_r"] = round(c4["r"], 4)
    res["pass_"] = all(v for k, v in res.items() if k in ("real", "rebuild_unchanged") or k.endswith("_fails_C4"))
    return real, res


def main(table_in, psl_file, table_out):
    rows = read_rows(table_in)
    text = build(rows, psl_by_month(psl_file))
    c = check(rows, text, psl_file)
    for k, v in c.items():
        print(k, v)
    if not all(v["pass_"] for v in c.values()):
        sys.exit("FAILED: nothing written")
    with open(table_out, "w", newline="", encoding="utf-8") as f:
        f.write(text)
    print("wrote", table_out)


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        real, res = selftest(sys.argv[2], sys.argv[3])
        for k, v in real.items():
            print(k, v)
        print(res)
        sys.exit(0 if res["pass_"] else 1)
    main(*sys.argv[1:4])
