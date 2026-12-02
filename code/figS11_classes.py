
"""Values behind Figure S11: shares of cells by drought class.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time
import numpy as np, pandas as pd, netCDF4

HERE = os.path.dirname(os.path.abspath(__file__))
PLATE = os.path.join(RESULTS, "figure_S11")
R2 = ROOT
sys.path.insert(0, os.path.join(ROOT, "code"))
import values_ledger as NL
sys.path.insert(0, HERE)
from figS11_inputs import FILES, INDEX, domain

NPZ = os.path.join(PLATE, "data", "s3_fields_2012.npz")
SRC = "results/figure_S11/data/s3_fields_2012.npz"
REL = "results/figure_S11/code/figS11_classes.py"
CUT = [-np.inf, -1.5, -1.0, 0.5, np.inf]
G = ("sev", "mod", "nrm", "wet")
RNG = dict(sev="below -1.5", mod="-1.5 to below -1.0", nrm="-1.0 to below 0.5", wet="0.5 or above")
IDX = {INDEX: "ESMI 0-7 cm"}

def ds31(v):
    v = v[np.isfinite(v)]
    return {g: float(((v >= a) & (v < b)).mean() * 100) for g, a, b in zip(G, CUT[:-1], CUT[1:])}, int(v.size)

def route1():
    z = np.load(NPZ)
    return {(k, w): ds31(np.where(z["domain"], z[f"{k}_m{w:02d}"], np.nan)) for k in (INDEX,) for w in (1, 3, 6)}

def route2(plant):
    t = ((2011 if plant else 2012) - 1950) * 12 + 7
    dom = domain()
    out = {}
    for (k, w), (p, var) in FILES.items():
        with netCDF4.Dataset(p) as d:
            a = np.ma.filled(d[var][t].astype(np.float64), np.nan)
        a = a[dom & np.isfinite(a)]
        c = pd.cut(pd.Series(a), bins=CUT, right=False, labels=list(G)).value_counts(normalize=True)
        out[k, w] = {g: 100 * float(c[g]) for g in G}
    return out

def check(r1, r2):
    led = NL.load(); bad = []
    for (k, w), (s, n) in r1.items():
        cs = lambda c: led[f"aug2012.{k}.m{w:02d}.class_share.{c}"]["value"]
        if any(abs(s[g] - r2[k, w][g]) > 1e-9 for g in G): bad.append(("route2", k, w))
        if abs(s["sev"] - cs("severe")) > 1e-9 or abs(s["wet"] - cs("wet")) > 1e-9 or \
                abs(s["mod"] + s["nrm"] - cs("moderate") - cs("normal")) > 1e-9 or abs(sum(s.values()) - 100) > 1e-9:
            bad.append(("control", k, w))
    return bad

def entries(r1):
    ln = next(f"{REL}:{i}" for i, l in enumerate(open(__file__), 1) if l.startswith("def ds31"))
    return {f"aug2012.{k}.m{w:02d}.ds31.{g}": dict(
        value=s[g], definition=f"share of the cells of the baseline domain with a finite August 2012 value whose "
                               f"{w}-month {IDX[k]} is {RNG[g]} (CH1_DESIGN_SYSTEM DS 3.1 inset group; unweighted cell share)",
        n=n, source=SRC, line=ln, unit="percent") for (k, w), (s, n) in r1.items() for g in G}

def main(dry, plant):
    r1 = route1(); bad = check(r1, route2(plant))
    print(json.dumps(dict(plant=plant, mismatches=bad, pass_=not bad)))
    if bad or plant:
        return 0 if (plant and bad) else 1
    ent = entries(r1)
    print(len(ent), "keys")
    if dry:
        return 0
    lock = NL.LEDGER + ".lock"
    for _ in range(120):
        try:
            os.mkdir(lock); break
        except FileExistsError:
            time.sleep(1)
    else:
        raise SystemExit("ledger lock held for 120 s; nothing written")
    try:
        before = len(NL.load()); NL.add(ent); led = NL.load()
        assert all(led[k]["value"] == v["value"] for k, v in ent.items())
        print("written", len(led), "keys in the ledger, read back")
    finally:
        os.rmdir(lock)
    return 0

if __name__ == "__main__":
    sys.exit(main("--dry" in sys.argv, "--plant" in sys.argv))
