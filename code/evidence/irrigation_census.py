#!/usr/bin/env python3
"""The Figure 5 irrigation contrasts with irrigated classes that follow the census, 1997-2021.

Repeats the published class contrasts of Figure 5 (fig5_regions.py: irrigated-share classes below 0.10, 0.10-0.25, 0.25-0.50,
0.50 and above; class j minus class 0 within region; irrigated (0.25 or more) minus rainfed; joint state bootstrap over the
states of the county set, 2,000 draws, seed 20261116; floor 30 counties and 5 states) on the county r of the 3-month ESMI 0-7 cm
at the evaluation month with the yield anomaly over 1997-2021 (counties with 20 or more years), with classes from MIRCA-OS and
from the census mean share 1997-2021 (census_irrigated_share.py), and the census-class minus MIRCA-class contrast on the same
draws. Checks first: the county r of the full record equals results/statistics/coupling_per_county.csv.gz, and the 1950-2021
MIRCA contrasts equal the published values (1e-12).
Writes results/evidence_irrigation/irrigation_values.json. keys() builds the irrcensus.* values of data/printed_values.csv.
Usage: python code/evidence/irrigation_census.py run [DATA_DIR]   (DATA_DIR default $CH1_WORK/scratch/inputs)
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
import numpy as np
from paths import RESULTS  # noqa: E402

R = RESULTS
OUT = os.path.join(R, "evidence_irrigation")
REGIONS = ("Corn Belt", "Gt Plains", "Delta/SE", "West", "Eastern")
SLUG = {"Corn Belt": "corn_belt", "Gt Plains": "gt_plains", "Delta/SE": "delta_se", "West": "west", "Eastern": "eastern"}
BINS = [0.0, 0.10, 0.25, 0.50, np.inf]
CLS = ("c0_lt0p10", "c1_0p10_0p25", "c2_0p25_0p50", "c3_ge0p50")
N_MIN, S_MIN, MIN_YEARS = 30, 5, 20
P97 = (1997, 2021)


def ci(b):
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [None, None]


def bm(v, w, M):        # fig5_regions.bmean
    f = np.isfinite(v) & w
    with np.errstate(invalid="ignore", divide="ignore"):
        return M[:, f] @ v[f] / M[:, f].sum(1)


def klass(s):
    return np.where(np.isfinite(s), np.searchsorted(BINS, np.nan_to_num(s, nan=-1), side="right") - 1, -1)


def contrasts(r, s, reg, st, M):
    """fig5_regions.compute on one r vector and one share vector: cells, class contrasts, irrigated minus rainfed."""
    k = klass(s); out = dict(cells={}, contrasts={})
    for rg in REGIONS:
        out["cells"][rg] = [dict(n=int(((reg == rg) & (k == j) & np.isfinite(r)).sum()),
                                 mean=float(np.nanmean(np.where((reg == rg) & (k == j), r, np.nan))) if ((reg == rg) & (k == j) & np.isfinite(r)).any() else None,
                                 n_states=int(len(set(st[(reg == rg) & (k == j) & np.isfinite(r)])))) for j in range(4)]
        w0 = (reg == rg) & (k == 0) & np.isfinite(r); out["contrasts"][rg] = {}
        for j in (1, 2, 3):
            wj = (reg == rg) & (k == j) & np.isfinite(r)
            if w0.sum() >= 2 and wj.sum() >= 2:
                ns = [int(len(set(st[w0]))), int(len(set(st[wj])))]
                b = bm(r, wj, M) - bm(r, w0, M)
                out["contrasts"][rg][CLS[j]] = dict(diff=float(np.mean(r[wj]) - np.mean(r[w0])), ci=ci(b), n=[int(w0.sum()), int(wj.sum())],
                                                    n_states=ns, resolved_s5=bool(w0.sum() >= N_MIN and wj.sum() >= N_MIN and min(ns) >= S_MIN), _b=b)
        wi, wr = (reg == rg) & (k >= 2) & np.isfinite(r), (reg == rg) & (k <= 1) & (k >= 0) & np.isfinite(r)
        if wi.sum() >= 2 and wr.sum() >= 2:
            ns = [int(len(set(st[wr]))), int(len(set(st[wi])))]
            b = bm(r, wi, M) - bm(r, wr, M)
            out["contrasts"][rg]["irr_ge0p25_minus_rainfed"] = dict(diff=float(np.mean(r[wi]) - np.mean(r[wr])), ci=ci(b), n=[int(wr.sum()), int(wi.sum())],
                                                                    n_states=ns, resolved_s5=bool(wr.sum() >= N_MIN and wi.sum() >= N_MIN and min(ns) >= S_MIN), _b=b)
    wi, wr = (k >= 2) & np.isfinite(r), (k <= 1) & (k >= 0) & np.isfinite(r)
    b = bm(r, wi, M) - bm(r, wr, M)
    out["national"] = dict(irrigated_mean_r=float(np.mean(r[wi])), rainfed_mean_r=float(np.mean(r[wr])), n=[int(wr.sum()), int(wi.sum())],
                           diff=float(np.mean(r[wi]) - np.mean(r[wr])), ci=ci(b), _b=b)
    return out


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def paired(a, b):
    """census-class minus MIRCA-class contrast with the same draws."""
    out = {}
    for rg in REGIONS:
        for nm in set(a["contrasts"][rg]) & set(b["contrasts"][rg]):
            x, y = a["contrasts"][rg][nm], b["contrasts"][rg][nm]
            out[f"{SLUG[rg]}.{nm}"] = dict(diff=x["diff"] - y["diff"], ci=ci(x["_b"] - y["_b"]), both_resolved_s5=x["resolved_s5"] and y["resolved_s5"])
    x, y = a["national"], b["national"]
    out["national.irr_minus_rainfed"] = dict(diff=x["diff"] - y["diff"], ci=ci(x["_b"] - y["_b"]))
    return out


def stage_run():
    import pandas as pd
    import further_analyses as B
    t0 = time.time()
    sha = B.check_inputs(("county_panel_r2.parquet",))
    L = B.ledger(); cs = B.county_set()
    mir = pd.read_csv(os.path.join(R, "panel", "irrigated_share_by_county.csv"))
    reg = pd.read_csv(os.path.join(R, "diagnostics", "region_membership.csv"))
    cpl = pd.read_csv(os.path.join(R, "statistics", "coupling_per_county.csv.gz"))
    cpl = cpl[(cpl.series == f"{B.INDEX}_swvl1_m03") & (cpl.month == "eval")]
    cen = pd.read_csv(os.path.join(OUT, "census_share_county_year.csv.gz"))
    U, cnt = B.draws(set(cs.State_FIPS.unique()))     # fig5_regions.draws over the states of the county set
    yrs = B.YEARS; in97 = (yrs >= P97[0]) & (yrs <= P97[1])
    res = dict(item="Figure 5 irrigation contrasts with census irrigated classes, 1997-2021", inputs_sha256=sha,
               draws=dict(n=B.N_BOOT, seed=B.SEED, states=len(U)), floor=dict(counties=N_MIN, states=S_MIN), gate={}, crops={})
    for c in B.CROPS:
        fips, A = B.panel(c, ["yield_anomaly", f"{B.INDEX}_swvl1_m03__eval"])
        x = cs[cs.crop == c].set_index("FIPS").reindex(fips); st = x.State_FIPS.values.astype(int)
        rg = reg[reg.crop == c].set_index("FIPS").region.reindex(fips).values
        s_m = mir[mir.crop == c].set_index("FIPS").irrigated_share.reindex(fips).values
        C = cen[cen.crop == c].pivot(index="FIPS", columns="year", values="share").reindex(fips)
        s_tv = np.full((len(fips), B.T), np.nan); s_tv[:, in97] = C.reindex(columns=yrs[in97]).values
        s_cm = np.nanmean(s_tv, 1)
        X, Ya = A[f"{B.INDEX}_swvl1_m03__eval"], A["yield_anomaly"]
        M = B.mult(U, cnt, st)
        # gates: r recomputed equals the coupling file; MIRCA 1950-2021 contrasts equal the published sn4 and coupling_irr values
        r_full, _ = B.r_rows(X, Ya)
        fr = cpl[cpl.crop == c].set_index("FIPS").r.reindex(fips).values
        res["gate"][f"{c}.r_full"] = B.close(np.nan_to_num(r_full, nan=9), np.nan_to_num(fr, nan=9), 1e-12)
        full = contrasts(r_full, s_m, rg, st, M)
        gk = f"coupling_irr.{B.INDEX}.{c}.l0_7.m3.eval"
        g = [abs(full["national"]["irrigated_mean_r"] - L[gk + ".irrigated.mean_r"]["value"]), abs(full["national"]["rainfed_mean_r"] - L[gk + ".rainfed.mean_r"]["value"])]
        for rgn in REGIONS:
            for nm, q in full["contrasts"][rgn].items():
                k = f"sn4.irr_region.{B.INDEX}.{c}.l0_7.m03.eval.{SLUG[rgn]}.{nm}_minus_c0"
                if k + ".diff" in L:
                    g += [abs(q["diff"] - L[k + ".diff"]["value"])] + list(np.abs(np.subtract(q["ci"], L[k + ".diff_ci"]["value"])))
        res["gate"][f"{c}.mirca_1950_2021_contrasts"] = (bool(max(g) <= 1e-12), float(max(g)), len(g))
        # B1: period-matched r with MIRCA and census classes
        r97, n97 = B.r_rows(np.where(in97[None], X, np.nan), Ya, MIN_YEARS)
        a_m, a_c = contrasts(r97, s_m, rg, st, M), contrasts(r97, s_cm, rg, st, M)
        e = dict(B1=dict(full_mirca=strip(full), p1997_2021_mirca=strip(a_m), p1997_2021_census=strip(a_c), census_minus_mirca=paired(a_c, a_m),
                         n_counties_r97=int(np.isfinite(r97).sum())))
        res["crops"][c] = e
        B.log(f"{c}: gates {res['gate'][c + '.r_full'][0]} {res['gate'][c + '.mirca_1950_2021_contrasts'][:2]}")
    res["pass_"] = all(v[0] for v in res["gate"].values())
    res["seconds"] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    json.dump(B.jsonable(res), open(os.path.join(OUT, "irrigation_values.json"), "w"), indent=1)
    B.log(f"done pass {res['pass_']} {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ values table keys
CNAME = dict(corn="Corn", soybean="Soybean", sorghum="Sorghum", cotton="Cotton", winter_wheat="Winter wheat")
RNAME = dict(national="all counties", corn_belt="Corn Belt", delta_se="Delta and Southeast")
RDEF = "county r of the 3-month ESMI 0-7 cm at the evaluation month with the yield anomaly (counties with 20 or more years)"
STATE = "95% joint state-bootstrap interval (2,000 draws)"
SRC = dict(values="results/evidence_irrigation/irrigation_values.json", share="results/evidence_irrigation/census_share_summary.json")
CMM = (("corn", "national"), ("corn", "corn_belt"), ("corn", "delta_se"), ("soybean", "delta_se"), ("sorghum", "national"),
       ("winter_wheat", "national"))
ARMS = (("full_mirca", "mirca_1950_2021", "1950-2021, irrigated class from MIRCA-OS"),
        ("p1997_2021_mirca", "mirca_1997_2021", "1997-2021, irrigated class from MIRCA-OS"),
        ("p1997_2021_census", "census_1997_2021", "1997-2021, irrigated class from the county Census of Agriculture irrigated "
                                                  "share of harvested acres, mean over 1997-2021"))


def keys(V=None, CS=None):
    """key -> dict(value, unit, n, definition, source) for every irrcensus.* value, from the two result files of OUT."""
    V = V or json.load(open(os.path.join(OUT, "irrigation_values.json")))
    CS = CS or json.load(open(os.path.join(OUT, "census_share_summary.json")))
    K = {}

    def put(k, v, n, d, unit, src="values"):
        K[k] = dict(value=v, unit=unit, n=n, definition=d, source=SRC[src])
    for c, rg in CMM:
        B1 = V["crops"][c]["B1"]
        e = B1["census_minus_mirca"]["national.irr_minus_rainfed" if rg == "national" else f"{rg}.irr_ge0p25_minus_rainfed"]
        b = f"irrcensus.census_minus_mirca.{c}.{rg}"
        put(b + ".diff", e["diff"], B1["n_counties_r97"], f"{CNAME[c]}, 1997-2021, {RNAME[rg]}: {RDEF}; irrigated (share 0.25 or more) "
            "minus rainfed mean r with classes from the county census irrigated share (mean 1997-2021) minus the same contrast with "
            "classes from MIRCA-OS, on the same county r; n is the counties with r", "r")
        put(b + ".ci", e["ci"], B1["n_counties_r97"], f"{STATE} of {b}.diff, on the same draws for both classifications", "r")
    for c in ("corn", "soybean"):
        B1 = V["crops"][c]["B1"]
        for arm, lab, txt in ARMS:
            e = B1[arm]["national"]; b = f"irrcensus.irr_minus_rainfed.{c}.national.{lab}"
            put(b + ".diff", e["diff"], e["n"], f"{CNAME[c]}, all counties, {txt}: {RDEF}; mean r of counties with irrigated share "
                "0.25 or more minus that of the other counties; n is [other, irrigated] counties", "r")
            put(b + ".ci", e["ci"], e["n"], f"{STATE} of {b}.diff", "r")
    cb = CS["corn"]["corn_belt_classes"]
    for src, lab in (("mirca", "MIRCA-OS"), ("census", "the county census irrigated share (mean 1997-2021)")):
        put(f"irrcensus.corn_belt.corn.irrigated_counties.{src}", cb[src]["c2"]["n"] + cb[src]["c3"]["n"], CS["corn"]["n_sample"],
            f"Corn, Corn Belt counties of the crop sample: counties with irrigated share 0.25 or more under {lab}; n is the crop "
            "sample", "counties", "share")
    put("irrcensus.floor.counties", V["floor"]["counties"], None, "fewest counties in each class of a contrast for the contrast "
        f"to be read (with {V['floor']['states']} or more states), the floor of the Figure 5 irrigation contrasts", "counties")
    return K


if __name__ == "__main__":
    if len(sys.argv) > 2:
        import further_analyses
        further_analyses.SCR = sys.argv[2]
    {"run": stage_run}[sys.argv[1] if len(sys.argv) > 1 else ""]()
