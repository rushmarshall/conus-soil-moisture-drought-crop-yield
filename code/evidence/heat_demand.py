#!/usr/bin/env python3
"""The duration test with vapor pressure deficit and extreme-heat degree days removed inside the folds, beside ERA5-Land
temperature, 1979-2021.

Imported unchanged: gain_temp_infold.gain_fast (in-fold residualization, Frisch-Waugh inside each training fold),
gain_temp_infold.inputs and run_pool (the published temperature arm, used for the check), gain_covariates.setup / SEEDS /
climate / esmi_L / summ, further_analyses.detrend / shift / crop_month / partials / r_rows, gain_strata.strata / resolved,
gain_few_clusters.few / clusters. New code: one permutation applied to the yield and to every covariate together
(permute_multi, checked to equal gain_temp_infold.permute_pairs), and the gridMET county-month covariates of
gridmet_county_month.py ($CH1_WORK/evidence/gridmet_county_month_vpd_hdd_1979_2021.parquet).
Arms, each with the covariate removed from yield and ESMI inside each training fold: none, ERA5-Land mean 2 m temperature,
gridMET mean VPD, gridMET degree days above 29 C (corn, soybean) or 30 C (sorghum, cotton, winter wheat); the covariate is the
detrended 6-month mean ending at the evaluation month (primary) or the 3-month mean.
County set: at least 24 joint years in 1979-2021 (the period_split floor) with every covariate finite; counties whose degree days
have no variance in a training fold give no in-fold gain and are dropped from every arm (counted). Also, for the 6-month set:
mean county r of the 3-month ESMI with the yield anomaly and the partial r given each 3-month covariate.
Checks first: permute_multi equals permute_pairs, and the published temperature arm (full record, 6 months) reproduces to 1e-12.
Writes results/evidence_heat/heat_values.json. keys() builds the heatdem.* values of data/printed_values.csv.
Usage: python code/evidence/heat_demand.py run   ($CH1_WORK layout: scratch/inputs/{county_panel_r2,county_index_monthly_r2}.parquet,
       county_climate/, evidence/)
"""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
import multiprocessing as mp
import numpy as np
from paths import WORK, RESULTS, published_values  # noqa: E402

OUT = os.path.join(RESULTS, "evidence_heat")
GM = os.path.join(WORK, "evidence", "gridmet_county_month_vpd_hdd_1979_2021.parquet")
B = F = G = TI = GS = GF = R = None     # county_statistics, further_analyses, gain_covariates, gain_temp_infold, gain_strata,
                                        # gain_few_clusters, skill_benchmark: imported by main(), so that keys() reads no data


def _imports():
    global B, F, G, TI, GS, GF, R
    import county_statistics as B
    import further_analyses as F
    import gain_covariates as G
    import gain_temp_infold as TI
    import gain_strata as GS
    import gain_few_clusters as GF
    import skill_benchmark as R

HDD = dict(corn="hdd29", soybean="hdd29", sorghum="hdd30", cotton="hdd30", winter_wheat="hdd30")
ARMS = ("same_years", "t2m", "vpd", "hdd")
WINDOWS = (6, 3)
MIN_YEARS = 24
CLS = ("aridity.arid_semiarid", "aridity.dry_subhumid", "aridity.humid")
_J = {}


def permute_multi(Yld, trend, zs, rng):
    """gain_temp_infold.permute_pairs with one permutation applied to every covariate of zs."""
    Yp = np.full_like(Yld, np.nan); zp = {k: np.full_like(z, np.nan) for k, z in zs.items()}
    a = Yld - trend
    for i in range(len(Yld)):
        f = np.nonzero(np.isfinite(Yld[i]))[0]
        p = rng.permutation(len(f))
        Yp[i, f] = trend[i, f] + a[i, f][p]
        for k in zs:
            zp[k][i, f] = zs[k][i, f][p]
    return Yp, zp


def gm_monthly(col, fips):
    import pandas as pd
    t = pd.read_parquet(GM, columns=["FIPS", "Year", "Month", col]); t["FIPS"] = t.FIPS.astype(int)
    t = t[t.FIPS.isin(fips)]
    M = np.full((len(fips), B.T * 12), np.nan)
    M[np.searchsorted(fips, t.FIPS.values), (t.Year.values - B.Y0) * 12 + t.Month.values - 1] = t[col].values
    return M


def window(M, evm, w):
    return F.detrend(np.mean(np.stack([F.shift(M, evm, k) for k in range(w)]), 0))


def build(c, w, panel, arrays, mons):
    fips, st, A = arrays[c]
    evm = F.crop_month(c, fips)
    zs = {"t2m": window(mons[c]["t2m"], evm, w), "vpd": window(mons[c]["vpd"], evm, w), "hdd": window(mons[c]["hdd"], evm, w)}
    X6, L = A[f"{B.INDEX}_swvl1_m06__eval"], G.esmi_L(panel, c, fips)
    ok = np.isfinite(A["Yield"] - A["yield_trend"]) & np.isfinite(X6) & np.isfinite(L).all(0)
    for z in zs.values():
        ok &= np.isfinite(z)
    keep = ok.sum(1) >= MIN_YEARS
    return np.where(ok, A["Yield"], np.nan), A["yield_trend"], zs, X6, L, keep


def arms(Y, trend, zs, X6, L):
    out = {"same_years": TI.gain_fast(Y, X6, L)}
    for k in ("t2m", "vpd", "hdd"):
        with np.errstate(all="ignore"):
            out[k] = TI.gain_fast(Y, X6, L, zs[k])
    return out


def job(key):
    c, w = key
    Y, trend, zs, X6, L, keep = _J[key]
    S = G.SEEDS[c]; ss = np.random.SeedSequence(S.entropy, spawn_key=S.spawn_key)
    g = arms(Y, trend, zs, X6, L); Gp = {k: [] for k in ARMS}
    for s in ss.spawn(R.BENCH_N_PERM):
        Yp, zp = permute_multi(Y, trend, zs, np.random.default_rng(s))
        for k, v in arms(Yp, trend, zp, X6, L).items():
            Gp[k].append(v)
    with np.errstate(invalid="ignore"):
        return key, {k: g[k] - np.nanmean(np.stack(Gp[k]), 0) for k in ARMS}, {k: g[k] for k in ARMS}


def diff(a, b, M):
    dd = a - b
    return dict(mean=float(np.nanmean(dd)), ci=B.ci(B.boot_mean(dd, M)), n=int(np.isfinite(dd).sum()))


def partial_block(c, arrays, mons, M, keep):
    """Secondary: mean county r of the 3-month ESMI with yield, and the partial r given each covariate (3-month window), 1979-2021."""
    fips, st, A = arrays[c]; evm = F.crop_month(c, fips)
    x, y = A[f"{B.INDEX}_swvl1_m03__eval"], A["yield_anomaly"]
    zs = {k: window(mons[c][k], evm, 3) for k in ("t2m", "vpd", "hdd")}
    ok = np.isfinite(x) & np.isfinite(y) & keep[:, None]
    for z in zs.values():
        ok &= np.isfinite(z)
    xr, yr = np.where(ok, x, np.nan), np.where(ok, y, np.nan)
    r, _ = F.r_rows(xr, yr)
    out = dict(r=G.summ(r, M))
    for k, z in zs.items():
        with np.errstate(all="ignore"):
            p, _ = F.partials(xr, yr, np.where(ok, z, np.nan))
        f = np.isfinite(r) & np.isfinite(p)
        out[f"partial_{k}"] = G.summ(np.where(f, p, np.nan), M)
        out[f"partial_{k}_minus_r"] = diff(np.where(f, p, np.nan), np.where(f, r, np.nan), M)
        out[f"share_partial_over_r_{k}"] = float(np.nanmean(p[f]) / np.nanmean(r[f]))
    return out


def main():
    _imports()
    t0 = time.time(); pub = published_values()
    panel, arrays, U, cnt = G.setup()
    res = dict(item="VPD and extreme-heat degree days removed inside the folds, 1979-2021",
               gridmet=json.load(open(GM.replace(".parquet", ".provenance.json"))), hdd_threshold=HDD, min_years=MIN_YEARS,
               permutations=R.BENCH_N_PERM, draws=dict(n=2000, seed=20261116), gate={}, crops={})
    # gate 0: permute_multi equals permute_pairs
    fips, st, A = arrays["corn"]; zt = G.climate("t2m_mean_C", fips)
    rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)
    p1 = TI.permute_pairs(A["Yield"], A["yield_trend"], zt[:, :B.T], rng_a)
    p2 = permute_multi(A["Yield"], A["yield_trend"], {"z": zt[:, :B.T]}, rng_b)
    res["gate"]["permute_multi_equals_permute_pairs"] = bool(np.array_equal(p1[0], p2[0], equal_nan=True) and np.array_equal(p1[1], p2[1]["z"], equal_nan=True))
    # gate 1: the published t2m in-fold arm (full record) reproduces to 1e-12, every crop, w = 6
    jobs = {(c, 6): TI.inputs(c, 6, panel, arrays) for c in B.CROPS}
    for (c, w), D in TI.run_pool(jobs):
        M = B.mult(U, cnt, arrays[c][1]); s = G.summ(D["infold"], M); P = f"accum.{c}.l0_7.gain_m6_vs_benchmark.t2m6_resid_infold"
        dev = float(np.max(np.abs(np.subtract([s["mean"]] + s["ci"], [pub[P + ".mean"]["value"]] + pub[P + ".ci"]["value"]))))
        res["gate"][f"published_t2m6_infold.{c}"] = (bool(dev <= 1e-12), dev)
    B_log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    B_log("gates " + json.dumps(res["gate"]))
    assert all((v[0] if isinstance(v, tuple) else v) for v in res["gate"].values()), res["gate"]
    mons = {}
    for c in B.CROPS:
        fips = arrays[c][0]
        mons[c] = dict(t2m=G.climate("t2m_mean_C", fips), vpd=gm_monthly("vpd_kpa", fips), hdd=gm_monthly(HDD[c], fips))
    _J.clear()
    for c in B.CROPS:
        for w in WINDOWS:
            _J[(c, w)] = build(c, w, panel, arrays, mons)
    R_ = {}
    with mp.get_context("fork").Pool(min(len(_J), mp.cpu_count())) as pool:
        for key, D, raw in pool.imap_unordered(job, list(_J)):
            R_[key] = (D, raw); B_log(f"{key} done ({time.time() - t0:.0f}s)")
    for c in B.CROPS:
        fips, st, A = arrays[c]; M = B.mult(U, cnt, st); S = GS.strata(c, fips); e = {}
        for w in WINDOWS:
            D, raw = R_[(c, w)]; keep = _J[(c, w)][5]
            allfin = keep & np.logical_and.reduce([np.isfinite(D[k]) for k in ARMS])
            Dk = {k: np.where(allfin, D[k], np.nan) for k in ARMS}
            q = dict(n_counties_floor=int(keep.sum()), n_counties_all_arms=int(allfin.sum()),
                     n_dropped_no_infold_gain={k: int((keep & ~np.isfinite(D[k])).sum()) for k in ARMS},
                     same_years_on_floor_set_without_drop=G.summ(np.where(keep, D["same_years"], np.nan), M),
                     national={k: G.summ(Dk[k], M) for k in ARMS},
                     raw_gain_mean={k: float(np.nanmean(np.where(allfin, raw[k], np.nan))) for k in ARMS})
            q["paired"] = {f"{a}_minus_{b}": diff(Dk[a], Dk[b], M) for a, b in
                           (("t2m", "same_years"), ("vpd", "same_years"), ("hdd", "same_years"), ("vpd", "t2m"), ("hdd", "t2m"))}
            if w == 6:
                P = f"accum.{c}.l0_7.gain_m6_vs_benchmark.p1979_2021"
                s0 = q["same_years_on_floor_set_without_drop"]
                q["compare_published_p1979_2021"] = dict(mean_dev=s0["mean"] - pub[P + ".mean"]["value"], n=s0["n"], published_n=pub[P + ".mean"]["n"],
                                                          published=[pub[P + ".mean"]["value"]] + pub[P + ".ci"]["value"])
            q["strata"] = {}
            for nm in CLS:
                m_ = S[nm] & allfin; gs, Wg, _ = GF.clusters(np.where(m_, Dk["same_years"], np.nan), np.ones(len(fips)), st)
                rr = dict(n_counties=int(m_.sum()), n_states=int(len(gs)), resolved=GS.resolved(int(m_.sum()), int(len(gs))))
                if rr["resolved"]:
                    for k in ARMS:
                        rr[k] = G.summ(np.where(m_, Dk[k], np.nan), M)
                    for a in ("t2m", "vpd", "hdd"):
                        dd = np.where(m_, Dk[a] - Dk["same_years"], np.nan)
                        rr[f"{a}_minus_same_years"] = diff(np.where(m_, Dk[a], np.nan), np.where(m_, Dk["same_years"], np.nan), M)
                        if (c, nm) in (("winter_wheat", "aridity.arid_semiarid"), ("corn", "aridity.humid"), ("soybean", "aridity.humid")):
                            seed = [GF.WEBB_SEED, list(B.CROPS).index(c), 70 + CLS.index(nm)]
                            rr[f"{a}_minus_same_years"]["few_cluster"] = GF.few(dd, np.ones(len(fips)), st, np.random.default_rng(seed))
                            rr[f"{a}_few_cluster"] = GF.few(np.where(m_, Dk[a], np.nan), np.ones(len(fips)), st, np.random.default_rng(seed))
                    if (c, nm) in (("winter_wheat", "aridity.arid_semiarid"), ("corn", "aridity.humid"), ("soybean", "aridity.humid")):
                        seed = [GF.WEBB_SEED, list(B.CROPS).index(c), 70 + CLS.index(nm)]
                        rr["same_years_few_cluster"] = GF.few(np.where(m_, Dk["same_years"], np.nan), np.ones(len(fips)), st, np.random.default_rng(seed))
                q["strata"][nm] = rr
            if w == 6:
                q["partial_r_m03"] = partial_block(c, arrays, mons, M, allfin)
            e[f"w{w}"] = q
            B_log(f"{c} w{w}: " + json.dumps({k: round(v["mean"], 4) for k, v in q["national"].items()}) + " paired "
                  + json.dumps({k: [round(v["mean"], 4)] + [round(x, 4) for x in v["ci"]] for k, v in q["paired"].items()}))
        res["crops"][c] = e
    res["seconds"] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    json.dump(F.jsonable(res), open(os.path.join(OUT, "heat_values.json"), "w"), indent=1)
    B_log("done")


# ------------------------------------------------------------------ values table keys
CNAME = dict(corn="Corn", soybean="Soybean", sorghum="Sorghum", cotton="Cotton", winter_wheat="Winter wheat")
GAIN = ("permutation-calibrated gain in blocked cross-validated R2 of the 6-month ESMI 0-7 cm over the best single 1-month "
        "value of the same six months chosen inside each training fold, cross-county mean (200 permutations, five-year blocked folds)")
ARM = dict(none="no covariate removed",
           temperature="ERA5-Land mean 2 m temperature removed from yield and ESMI inside each training fold",
           vpd="gridMET mean vapor pressure deficit removed from yield and ESMI inside each training fold",
           degree_days="gridMET extreme-heat degree days (single sine, above the crop threshold) removed from yield and ESMI "
                       "inside each training fold")
JSON_ARM = dict(none="same_years", temperature="t2m", vpd="vpd", degree_days="hdd")
SAMPLE = dict(national=("national", "counties with 24 or more years in 1979-2021 and every covariate finite"),
              humid=("aridity.humid", "humid counties (aridity index 0.65 or more) of that set"),
              arid=("aridity.arid_semiarid", "arid and semi-arid counties (aridity index below 0.5) of that set"))
CELLS = (("corn", "national"), ("soybean", "national"), ("cotton", "national"), ("sorghum", "national"), ("corn", "humid"),
         ("winter_wheat", "arid"))
PAIRS = (("corn", "national", "degree_days"), ("corn", "national", "vpd"), ("winter_wheat", "arid", "vpd"),
         ("winter_wheat", "arid", "degree_days"))
STATE = "95% joint state-bootstrap interval (2,000 draws)"
WEBB = "95% wild cluster bootstrap interval over states (Webb six-point weights, 9,999 draws)"
SRC = "results/evidence_heat/heat_values.json"


def keys(V=None):
    """key -> dict(value, unit, n, definition, source) for every heatdem.* value, from results/evidence_heat/heat_values.json."""
    V = V or json.load(open(os.path.join(OUT, "heat_values.json")))
    K = {}

    def put(k, v, n, d, unit):
        K[k] = dict(value=v, unit=unit, n=n, definition=d, source=SRC)

    def cell(c, s, w="w6"):
        q = V["crops"][c][w]
        return q["national"] if s == "national" else q["strata"][SAMPLE[s][0]]
    for c, s in CELLS:
        q = cell(c, s)
        for arm in ARM:
            e = q[JSON_ARM[arm]]; b = f"heatdem.gain.{c}.{s}.{arm}"
            put(b + ".mean", e["mean"], e["n"], f"{CNAME[c]}, 1979-2021, {SAMPLE[s][1]}: {GAIN}, 6-month covariate ending at the "
                f"evaluation month, {ARM[arm]}", "R2")
            put(b + ".ci", e["ci"], e["n"], f"{STATE} of {b}.mean", "R2")
            if JSON_ARM[arm] + "_few_cluster" in q:
                f = q[JSON_ARM[arm] + "_few_cluster"]
                put(b + ".ci_webb", f["wild_webb"]["ci"], e["n"], f"{WEBB} of {b}.mean ({f['n_states']} states)", "R2")
        if s != "national":
            put(f"heatdem.gain.{c}.{s}.n_counties", q["n_counties"], q["n_counties"], f"{CNAME[c]}: {SAMPLE[s][1]}", "counties")
            put(f"heatdem.gain.{c}.{s}.n_states", q["n_states"], q["n_counties"], f"{CNAME[c]}: states holding the {SAMPLE[s][1]}", "states")
    for c, s, arm in PAIRS:
        k = f"{JSON_ARM[arm]}_minus_same_years"
        e = V["crops"][c]["w6"]["paired"][k] if s == "national" else cell(c, s)[k]
        b = f"heatdem.paired.{c}.{s}.{arm}_minus_none"
        put(b + ".mean", e["mean"], e["n"], f"{CNAME[c]}, 1979-2021, {SAMPLE[s][1]}: per-county calibrated gain with the 6-month "
            f"covariate removed ({ARM[arm]}) minus that with none removed, on the same county-years and permutations, cross-county mean", "R2")
        put(b + ".ci", e["ci"], e["n"], f"{STATE} of {b}.mean", "R2")
        if "few_cluster" in e:
            put(b + ".ci_webb", e["few_cluster"]["wild_webb"]["ci"], e["n"], f"{WEBB} of {b}.mean ({e['few_cluster']['n_states']} states)", "R2")
    q = V["crops"]["corn"]["w3"]
    for arm in ("temperature", "vpd", "degree_days"):
        e = q["national"][JSON_ARM[arm]]; b = f"heatdem.gain_m3.corn.national.{arm}"
        put(b + ".mean", e["mean"], e["n"], f"Corn, 1979-2021, {SAMPLE['national'][1]}: {GAIN}, 3-month covariate ending at the "
            f"evaluation month, {ARM[arm]}", "R2")
        put(b + ".ci", e["ci"], e["n"], f"{STATE} of {b}.mean", "R2")
    e = q["paired"]["vpd_minus_t2m"]; b = "heatdem.paired_m3.corn.national.vpd_minus_temperature"
    put(b + ".mean", e["mean"], e["n"], f"Corn, 1979-2021, {SAMPLE['national'][1]}: per-county calibrated gain with the 3-month "
        "vapor pressure deficit removed minus that with the 3-month ERA5-Land temperature removed, on the same county-years and "
        "permutations, cross-county mean", "R2")
    put(b + ".ci", e["ci"], e["n"], f"{STATE} of {b}.mean", "R2")
    for c in ("corn", "soybean", "sorghum"):
        p = V["crops"][c]["w6"]["partial_r_m03"]
        pre = f"{CNAME[c]}, 1979-2021, {SAMPLE['national'][1]}: cross-county mean"
        put(f"heatdem.r.{c}.mean", p["r"]["mean"], p["r"]["n"], f"{pre} of the county r of the 3-month ESMI 0-7 cm at the "
            "evaluation month with the yield anomaly", "r")
        put(f"heatdem.r.{c}.ci", p["r"]["ci"], p["r"]["n"], f"{STATE} of heatdem.r.{c}.mean", "r")
        for arm in ("temperature", "vpd", "degree_days"):
            e = p[f"partial_{JSON_ARM[arm]}"]; b = f"heatdem.partial_r.{c}.{arm}"
            put(b + ".mean", e["mean"], e["n"], f"{pre} of the county partial r of the 3-month ESMI 0-7 cm and the yield anomaly "
                f"given the detrended 3-month covariate of the same months ({ARM[arm].split(' removed')[0]})", "r")
            put(b + ".ci", e["ci"], e["n"], f"{STATE} of {b}.mean", "r")
    for c, t in V["hdd_threshold"].items():
        put(f"heatdem.dd_threshold.{c}", int(t.replace("hdd", "")), None, f"{CNAME[c]}: temperature above which extreme-heat "
            "degree days accumulate (single-sine method on gridMET daily minimum and maximum temperature)", "degC")
    return K


if __name__ == "__main__":
    {"run": main}[sys.argv[1] if len(sys.argv) > 1 else ""]()
