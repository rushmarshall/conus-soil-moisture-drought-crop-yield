
"""Values behind Figure 6 and the text: the mean county correlation of yields with the 3-month ESMI, ONI, PDO and AMO and its 95% state-bootstrap interval when the county yields are detrended by a quadratic in year, beside the linear detrend; the linear cells must reproduce the values table and the quadratic means those of fig6_county_shares.py. Writes results/figure_values/fig8_r4_quadci.json.
Usage: fig6_quadratic_detrend.py DATA_DIR [--plant seed|ci]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig6_climate_indices as T8
import fig6_county_shares as R3
INDEX = T8.INDEX

RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "figure_values", "fig8_r4_quadci.json")
N_BOOT, SEED, CI = 2000, 20261116, (2.5, 97.5)
EDGES = [0.0, 0.05, 0.10, 0.20]

def state_draws(state_sets, seed):
    U = np.array(sorted(set().union(*state_sets)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(U), size=(N_BOOT, len(U)))
    cnt = np.zeros((N_BOOT, len(U)))
    np.add.at(cnt, (np.repeat(np.arange(N_BOOT), len(U)), idx.ravel()), 1)
    return U, cnt

def boot_ci(r, M, pct):
    f = np.isfinite(r)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = M[:, f] @ r[f] / M[:, f].sum(1)
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, pct[0])), float(np.percentile(b, pct[1]))]

def states(m, ci):
    inc = ci[0] <= 0 <= ci[1]
    return dict(p_mark="tick" if inc else "disc", q_cell="hatched" if inc else f"class {int(np.searchsorted(EDGES, m, side='right'))}")

def main(data, plant=None):
    SHA = T8.input_sha()
    for f, h in SHA.items():
        got = T8.sha(os.path.join(data, f))
        if got != h:
            sys.exit(f"REFUSED: {f} sha256 {got[:16]} != {h[:16]}")
    num = json.load(open(os.path.join(RES, "values.json")))
    V = lambda k: num[k]["value"]
    r3 = json.load(open(os.path.join(RES, "figure_values", "fig8_r3.json")))
    cols = ["FIPS", "crop", "year", "Yield", "yield_anomaly", "eval_month", f"{INDEX}_swvl1_m03__eval"]
    panel = pd.read_parquet(os.path.join(data, "county_panel_r2.parquet"), columns=cols)
    ci_ = pd.read_csv(os.path.join(data, "merged_climate_indices_ONI_PDO_AMO.csv"), parse_dates=["Date"])
    ci_ = ci_[(ci_.Date.dt.year >= T8.Y0) & (ci_.Date.dt.year <= T8.Y1)].sort_values("Date")
    arrays = {}
    for c in T8.CROPS:
        p = panel[panel.crop == c]
        fips = np.sort(p.FIPS.unique()); ri = np.searchsorted(fips, p.FIPS.values); ti = p.year.values - T8.Y0
        A = {}
        for col in ("Yield", "yield_anomaly", f"{INDEX}_swvl1_m03__eval"):
            a = np.full((len(fips), T8.T), np.nan); a[ri, ti] = p[col].values; A[col] = a
        A["evm"] = p.groupby("FIPS").eval_month.first().reindex(fips).values.astype(float)
        arrays[c] = (fips, A)
    U, cnt = state_draws([set(f // 1000) for f, _ in arrays.values()], SEED + 1 if plant == "seed" else SEED)
    pct = (5, 95) if plant == "ci" else CI
    gates, cells = {}, {}
    for c in T8.CROPS:
        fips, A = arrays[c]
        M = cnt[:, np.searchsorted(U, fips // 1000)]
        qa = R3.detrend_rows(A["Yield"], 2)
        for col in (INDEX.upper(),) + T8.TELE:
            if col == INDEX.upper():
                x = A[f"{INDEX}_swvl1_m03__eval"]; key = f"coupling.{INDEX}.{c}.l0_7.m03.eval"; rk = f"{c}.{INDEX}_m03"
            else:
                Mk = np.repeat(ci_[col].values[None, :].astype(float), len(fips), 0)
                x = T8.window_mean(Mk, A["evm"], 3); key = f"telecon.{c}.{col.lower()}"; rk = f"{c}.{col.lower()}"
            out = {}
            for form, Y in (("linear", A["yield_anomaly"]), ("quadratic", qa)):
                r, n = T8.corr_rows(x, Y); r = np.where(n >= T8.MIN_JOINT, r, np.nan)
                m = float(np.nanmean(r)); ci = boot_ci(r, M, pct)
                out[form] = dict(mean_r=m, ci=ci, n_counties=int(np.isfinite(r).sum()), **states(m, ci))
            d1 = max(abs(out["linear"]["mean_r"] - V(key + ".mean_r")),
                     *(abs(a - b) for a, b in zip(out["linear"]["ci"], V(key + ".mean_r_ci"))))
            gates[f"G1.{c}.{col}"] = dict(d=float(d1), pass_=bool(d1 <= 1e-9))
            d2 = abs(out["quadratic"]["mean_r"] - r3["county_quadratic"][rk]["mean_r"])
            gates[f"G2.{c}.{col}"] = dict(d=float(d2), pass_=bool(d2 <= 1e-9))
            out["state_changes"] = [k for k in ("p_mark", "q_cell") if out["linear"][k] != out["quadratic"][k]]
            cells[f"{c}.{col}"] = out
    ok = all(g["pass_"] for g in gates.values())
    print(json.dumps({k: v for k, v in gates.items() if not v["pass_"]}, indent=1)[:2000] if not ok else "all gates pass")
    if not ok:
        sys.exit(1)
    if plant:
        sys.exit(f"PLANT {plant} passed every gate: the plant did not fire")
    json.dump(dict(rules="county r as fig6_county_shares.py: the 3-month index window mean (or the 3-month ESMI 0-7 cm at the crop month) against\n the county yield, linearly detrended (the panel's yield_anomaly) or detrended by a quadratic in year (level\n residual, at least 10 values), at least 20 joint years.\n interval county_statistics.py : 2,000 joint state draws (seed 20261116) over the union of the five crops' states,\n the mean of county r weighted by each county's state multiplicity, the 2.5 and 97.5 percentiles.\n states p: disc where the interval excludes zero, tick where it includes zero; q: the mean-r class on edges 0,\n 0.05, 0.10, 0.20 where the interval excludes zero, the neutral fill under the hatch where it includes zero.", gates=gates, cells=cells,
                   inputs={**SHA, "values.json": T8.sha(os.path.join(RES, "values.json")),
                           "fig8_r3.json": T8.sha(os.path.join(RES, "figure_values", "fig8_r3.json"))}),
              open(OUT, "w"), indent=1)
    for k, v in cells.items():
        print(f"{k:22s} lin {v['linear']['mean_r']:+.3f} {v['linear']['ci'][0]:+.3f}..{v['linear']['ci'][1]:+.3f} "
              f"{v['linear']['p_mark']:4s} {v['linear']['q_cell']:8s} | quad {v['quadratic']['mean_r']:+.3f} "
              f"{v['quadratic']['ci'][0]:+.3f}..{v['quadratic']['ci'][1]:+.3f} {v['quadratic']['p_mark']:4s} "
              f"{v['quadratic']['q_cell']:8s} {','.join(v['state_changes'])}")
    print("wrote", OUT)

if __name__ == "__main__":
    pl = sys.argv[sys.argv.index("--plant") + 1] if "--plant" in sys.argv else None
    main(sys.argv[1], pl)
