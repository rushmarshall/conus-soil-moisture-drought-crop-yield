
"""The ranking of the three surface soil-water products of the product comparison restricted to 1991-2014.

multi_dataset.py compares, over 1980-2014, the cross-county mean Pearson r of the yield anomaly with the 3-month ESMI at the
evaluation month of ERA5-Land 0-7 cm (the reference), ESA CCI Combined v09.2 and GLEAM v4.3a surface soil moisture (and two
root-zone columns), on common county-years (yield anomaly and all five series finite) of counties with 20 or more such years.
Here the ranking is read within 1991-2014, the window of active retrievals in ESA CCI Combined. Nothing of the comparison is
recomputed differently: its county arrays (sha256 checked against county_index_summary.json), multi_dataset.samples
(MIN_JOINT 20), multi_dataset.crop_stats and the 2,000 joint state draws (county_statistics.state_draws over the five crops'
county sets, seed 20261116) are reused as they are.
Arms, every crop:
  y1991_2014                yield anomaly before 1991 set missing in a copy of the arrays, then multi_dataset.samples: common
                            county-years of 1991-2014, counties with 20 or more of them.
  y1980_2014_same_counties  the published 1980-2014 sample restricted to the counties of y1991_2014 (window by window), so the
                            period change is read on one county set.
  change                    per county, (r of a product minus r of ERA5-Land) in y1991_2014 minus the same in
                            y1980_2014_same_counties; its cross-county mean, interval on the same draws.
Gates (selftest): the arrays' sha256; for every crop, multi_dataset.crop_stats on the published sample reproduces stats.json
cells.all (n, n_states, every series' mean, ci, diff, diff_ci) within 1e-9 and the published multi_dataset.r.<series>.<crop>.all.mean
values; a published value moved by 1e-6 is refused; the restricted sample holds no county-year before 1991, and a sample
planted with one pre-1991 county-year (and the sample of a 1990 cut) is refused by the same check.
Usage: multi_dataset_period_1991.py selftest | run | numbers [--publish]
Writes results/multi_dataset/period_1991_2014_selftest.json and results/multi_dataset/period_1991_2014.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multi_dataset as H
import county_statistics as BS

REPRO = ROOT
PUBLISHED = os.path.join(REPRO, "data", "printed_values.csv")
LEDGER = os.path.join(HERE, "..", "results", "values.json")
OUTF = os.path.join(H.OUT, "period_1991_2014.json")
STF = os.path.join(H.OUT, "period_1991_2014_selftest.json")
SRC = "results/multi_dataset/period_1991_2014.json"
Y_ACTIVE = 1991
TOL, PLANT_MOVE = 1e-9, 1e-6
NAME = {"e5esmi_l0_7": "ERA5-Land ESMI 0-7 cm", "cci": "ESA CCI Combined v09.2 ESMI", "gleam_sms": "GLEAM v4.3a surface ESMI",
        "e5esmi_l0_28": "ERA5-Land ESMI 0-28 cm", "gleam_smrz": "GLEAM v4.3a root-zone ESMI"}
ARMS = ("y1991_2014", "y1980_2014_same_counties")

def log(m):
    H.log(m)

def close(a, b, tol=TOL):
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    return bool(a.shape == b.shape and np.all(np.abs(a - b) <= tol))

def inputs():
    summ = H.load("county_index_summary.json")
    sha = H.sha256(H.wd("county_arrays.npz"))
    assert sha == summ["sha256"], "cache differs from county_index_summary.json"
    arr = H.load_arrays()
    U, cnt = BS.state_draws([set(arr[("fips", c)] // 1000) for c in H.CROPS])
    return arr, H.strata_table(), U, cnt, sha

def restrict(arr, y0=Y_ACTIVE):
    a = dict(arr)
    for c in H.CROPS:
        Y = arr[(c, "yield_anomaly")].copy(); Y[:, :y0 - H.W0] = np.nan; a[(c, "yield_anomaly")] = Y
    return a

def period_ok(S, y0=Y_ACTIVE):
    return not any(m[:, :y0 - H.W0].any() for m in S.values())

def summary(out, arr, S, c):
    a = out["cells"]["all"]
    f = arr[("fips", c)]
    m = S[(c, 3)]; keep = m.any(1)
    nst = int(np.unique(f[keep] // 1000).size)
    s = {k: {f_: v.get(f_) for f_ in ("mean", "ci", "nan_draws", "diff", "diff_ci", "diff_nan_draws", "diff_tri")} for k, v in a["series"].items()}
    ref = s[H.REF]
    return dict(n=a["n"], n_states=a["n_states"], n_county_years=int(m[keep].sum()), sample_counties=int(keep.sum()),
                county_set_counties=int(len(f)),
                descriptive=bool(nst < H.CROP_MIN_STATES or keep.sum() < H.ATTRITION_SHARE * len(f)),
                first_year=int(H.W0 + np.argmax(m.any(0))), series=s,
                reading={k: H.reading(s[k]["ci"], ref["ci"], s[k]["diff"], s[k]["diff_ci"]) for k in H.COMPARISON},
                rank_surface=sorted(H.SURFACE, key=lambda k: -s[k]["mean"]),
                rank_all=sorted(H.SERIES, key=lambda k: -s[k]["mean"]))

def selftest():
    arr, t, U, cnt, sha = inputs()
    S = H.samples(arr)
    pub, led = H.load("stats.json"), json.load(open(LEDGER))
    rep, moved = {}, {}
    for c in H.CROPS:
        out, _ = H.crop_stats(arr, S, t, c, U, cnt)
        a, p = out["cells"]["all"], pub[c]["cells"]["all"]
        dev, ok = 0.0, a["n"] == p["n"] and a["n_states"] == p["n_states"]
        for s in H.SERIES:
            for f_ in ("mean", "ci") + (("diff", "diff_ci") if s != H.REF else ()):
                x, y = np.atleast_1d(np.asarray(a["series"][s][f_], float)), np.atleast_1d(np.asarray(p["series"][s][f_], float))
                dev = max(dev, float(np.max(np.abs(x - y)))); ok &= close(x, y)
            ok &= close(a["series"][s]["mean"], led[f"multi_dataset.r.{s}.{c}.all.mean"]["value"])
        rep[c] = dict(pass_=bool(ok), max_dev=dev, n=a["n"], n_states=a["n_states"])
        moved[c] = not close(a["series"]["cci"]["mean"], p["series"]["cci"]["mean"] + PLANT_MOVE)
        log(f"reproduce {c}: {rep[c]} moved refused {moved[c]}")
    S91 = H.samples(restrict(arr))
    planted = {k: v.copy() for k, v in S91.items()}
    i = int(np.argmax(planted[("winter_wheat", 3)].any(1))); planted[("winter_wheat", 3)][i, Y_ACTIVE - 1 - H.W0] = True
    S90 = H.samples(restrict(arr, Y_ACTIVE - 1))
    period = dict(restricted_ok=period_ok(S91), plant_refused=not period_ok(planted), cut_1990_refused=not period_ok(S90),
                  first_year={f"{c}|m{w:02d}": int(H.W0 + np.argmax(S91[(c, w)].any(0))) for c in H.CROPS for w in H.WINDOWS})
    passed = all(v["pass_"] for v in rep.values()) and all(moved.values()) and period["restricted_ok"] and period["plant_refused"] \
        and period["cut_1990_refused"]
    H.save(dict(pass_=passed, cache_sha256=sha, tol=TOL, reproduce=rep, moved_value_refused=moved, period=period),
           os.path.basename(STF))
    log(f"selftest {'PASS' if passed else 'FAIL'} {period}")
    return passed

def gate_passed():
    d = json.load(open(STF))
    assert d["pass_"], "selftest has not passed"
    return d

def run():
    arr, t, U, cnt, sha = inputs()
    S = H.samples(arr)
    arr91 = restrict(arr)
    S91 = H.samples(arr91)
    assert period_ok(S91)
    S80 = {k: S[k] & S91[k].any(1)[:, None] for k in S}
    res = dict(cache_sha256=sha, window=[Y_ACTIVE, H.W1], min_joint=BS.MIN_JOINT, crops={})
    for c in H.CROPS:
        o91, pc91 = H.crop_stats(arr91, S91, t, c, U, cnt)
        o80, pc80 = H.crop_stats(arr, S80, t, c, U, cnt)
        a91, a80 = summary(o91, arr91, S91, c), summary(o80, arr, S80, c)
        assert a91["n"] == a80["n"] and a91["n_states"] == a80["n_states"], (c, a91["n"], a80["n"])
        fips = arr[("fips", c)]
        B = H.Boot(U, cnt, fips // 1000)
        ch = {}
        for s in H.SERIES:
            if s == H.REF:
                continue
            d = (pc91[f"r|{s}|m03"] - pc91[f"r|{H.REF}|m03"]) - (pc80[f"r|{s}|m03"] - pc80[f"r|{H.REF}|m03"])
            m = np.isfinite(d)
            ci_, nn = H.interval(B.mean(d, m))
            ch[s] = dict(mean=float(np.nanmean(d[m])), ci=ci_, nan_draws=nn, n=int(m.sum()))
        res["crops"][c] = dict(y1991_2014=a91, y1980_2014_same_counties=a80, change=ch)
        log(f"{c}: n {a91['n']} ({a91['n_states']} states); 1991-2014 " +
            ", ".join(f"{s} {a91['series'][s]['mean']:.4f}" for s in H.SURFACE) + "; 1980-2014 same counties " +
            ", ".join(f"{s} {a80['series'][s]['mean']:.4f}" for s in H.SURFACE) + f"; rank {a91['rank_surface']} vs {a80['rank_surface']}")
    gate_passed()
    H.save(res, os.path.basename(OUTF))
    log(f"wrote {OUTF}")

def keys():
    gate_passed()
    d = json.load(open(OUTF))
    k = {}
    boot = ("95% joint state bootstrap (2,000 draws, seed 20261116; states resampled from the union of the five crops' county "
            "sets, county_statistics.state_draws), as multi_dataset.r.<series>.<crop>.all.ci")
    period = {"y1991_2014": "1991-2014 (yield anomaly before 1991 set missing), common county-years (yield anomaly of record and all "
                            "five series finite), counties with 20 or more such years in 1991-2014",
              "y1980_2014_same_counties": "1980-2014, common county-years (yield anomaly of record and all five series finite), "
                                          "on the counties of the 1991-2014 sample"}

    def put(key, v, df, n, unit, fn):
        k[key] = dict(value=v, definition=df, n=n, source=SRC, line=f"multi_dataset_period_1991.py:{fn}", unit=unit)

    for c, o in d["crops"].items():
        cc = c.replace("_", " ")
        for A in ARMS:
            a = o[A]; n = a["n"]
            where = f"{cc}, all: {period[A]}; {n} counties in {a['n_states']} states" + (" (descriptive by the rule)" if a["descriptive"] else "")
            for s in H.SURFACE:
                e = a["series"][s]
                put(f"h332.{A}.r.{s}.{c}.all.mean", e["mean"], f"{where}: cross-county mean Pearson r of {NAME[s]} (evaluation month, "
                    "3-month) with the yield anomaly", n, "r", "run")
                put(f"h332.{A}.r.{s}.{c}.all.ci", e["ci"], boot, n, "r", "run")
                if s != H.REF:
                    put(f"h332.{A}.diff.{s}_minus_{H.REF}.{c}.all.mean", e["diff"], f"{where}: mean over the counties of r({NAME[s]}) "
                        f"minus r({NAME[H.REF]}), same counties and years", n, "r", "run")
                    put(f"h332.{A}.diff.{s}_minus_{H.REF}.{c}.all.ci", e["diff_ci"], boot, n, "r", "run")
            put(f"h332.{A}.rank.{c}.all", a["rank_surface"], f"{where}: the three surface products ({', '.join(NAME[s] for s in H.SURFACE)}) "
                "ordered by cross-county mean r, highest first (point means; whether a gap is resolved is in the diff keys)", n, "order", "summary")
        a = o["y1991_2014"]
        put(f"h332.y1991_2014.{c}.all.n", a["n"], f"{cc}, all: counties of the 1991-2014 common sample (20 or more common county-years "
            "in 1991-2014)", a["n"], "counties", "run")
        put(f"h332.y1991_2014.{c}.all.n_states", a["n_states"], f"{cc}, all: states holding the counties of multi_dataset.y1991_2014.{c}.all.n",
            a["n"], "states", "run")
        for s in H.COMPARISON:
            e = o["change"][s]
            put(f"h332.y1991_2014_minus_y1980_2014.diff.{s}_minus_{H.REF}.{c}.all.mean", e["mean"],
                f"{cc}, all: mean over the {e['n']} counties of the 1991-2014 sample of [r({NAME[s]}) minus r({NAME[H.REF]})] in 1991-2014 "
                "minus the same difference in 1980-2014 (both on common county-years of the five series)", e["n"], "r", "run")
            put(f"h332.y1991_2014_minus_y1980_2014.diff.{s}_minus_{H.REF}.{c}.all.ci", e["ci"], boot + "; the per-county change "
                "averaged in each draw", e["n"], "r", "run")
    return k

def numbers(publish):
    k = keys()
    print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
    VL.add({kk: {f: v[f] for f in ("value", "definition", "n", "source", "line", "unit") if f in v} for kk, v in k.items()})
    if publish:
        import publish_values
        publish_values.append({kk: {f: v[f] for f in ("value", "unit", "n", "definition", "source")} for kk, v in k.items()}, PUBLISHED)


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "selftest":
        sys.exit(0 if selftest() else 1)
    elif st == "run":
        run()
    elif st == "numbers":
        numbers("--publish" in sys.argv)
    else:
        raise SystemExit(f"unknown stage {st}")
