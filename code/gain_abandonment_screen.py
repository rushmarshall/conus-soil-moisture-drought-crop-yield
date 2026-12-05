"""The calibrated six-month gain of winter wheat and sorghum under the crop-failure (abandonment) screen of the correlations,
beside the unscreened gain.

The screen is that of acreage_screen.py (functions nass, ab_array, screen; imported, not edited):
a county-year is removed when its abandoned share of planted area, (planted - harvested) / planted with silage harvest added
for sorghum, is 0.25 or more; a county-year with no acreage record is kept. The abandoned shares are read from the NASS
extract of Fig. S8 (09_Figures/supplementary/Fig_S8_sensitivities/data/ext/abandonment_nass_extract.tsv.gz), and the
published s11.screen.<crop>.screened_share and .mean_r must reproduce within 1e-12 before any gain is read. The gain is the
reference test (skill_benchmark.repair_permutation: blocked five-year folds, 200 permutations, the seed stream of
layer_lag.py rebuilt fresh for every run) on the yields with the screened county-years set missing and the yield trend of
the full record kept (the same-years precedent of gain_covariates.py). The unscreened gain must reproduce the published
accum.<crop>.l0_7.gain_m6_vs_benchmark mean and interval within 1e-12, a 1e-9 shift of every county must be refused, and a
screen that removes nothing (threshold 1.01) must hand the test exactly the yields of the record (same inputs, same seeds).
Because removing years leaves fewer per fold, the paired difference is also given by the share of a county's yield years
screened (at most 10%, more than 25%), with medians. The paired difference screened minus unscreened per county is read in the same 2,000 joint state
draws (county_statistics.state_draws, seed 20261116); the aridity strata of gain_strata.py are repeated under the screen.
Usage: gain_abandonment_screen.py selftest | run | numbers [--publish]      (CH1_WORK must point at the work folder)
Writes results/statistics/gain_abandonment_screen.json.
"""
import os as _os, sys as _sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, WORK, PUBLISHED, published_values
import hashlib, json, os, sys
import multiprocessing as mp
import numpy as np
import county_statistics as B
import skill_benchmark as R
import gain_strata as GS
import acreage_screen as AS

CROPS = ("winter_wheat", "sorghum")
WORKERS = 3
TOL = 1e-12
FN = "gain_abandonment_screen.json"
NASS = os.path.join(os.path.dirname(ROOT), "09_Figures", "supplementary", "Fig_S8_sensitivities", "data", "ext", "abandonment_nass_extract.tsv.gz")
SEEDS = dict(zip(B.CROPS, np.random.SeedSequence(R.BENCH_SEED + 1000).spawn(len(B.CROPS))))
_JOBS = {}

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def _job(key):
    Y, tr, X6, L, c = _JOBS[key]
    ss = np.random.SeedSequence(SEEDS[c].entropy, spawn_key=SEEDS[c].spawn_key)
    return key, R.repair_permutation(Y, tr, X6, L, ss)[0]

def setup():
    panel = B.load_panel(); arrays, sets = {}, []
    for c in B.CROPS:
        fips, st, A = B.crop_arrays(panel, c, ["Yield", "yield_trend", "yield_anomaly", f"{B.INDEX}_swvl1_m06__eval", f"{B.INDEX}_swvl1_m03__eval"])
        arrays[c] = (fips, st, A); sets.append(set(st))
    U, cnt = B.state_draws(sets)
    return panel, arrays, U, cnt

def screens(arrays, pub, thr=AS.SCREEN):
    ab = AS.nass(NASS); out, gate = {}, {}
    for c in CROPS:
        fips, st, A = arrays[c]
        x, y = A[f"{B.INDEX}_swvl1_m03__eval"], A["yield_anomaly"]
        Ab = AS.ab_array(ab[c], fips)
        if thr != AS.SCREEN:
            have = np.isfinite(y); covered = have & np.isfinite(Ab); S = dict(scr=covered & (Ab >= thr), have=have, covered=covered)
        else:
            S = AS.screen(x, y, Ab)
            rec, _ = AS.corr(x, y); rs = S["rs"]; f = np.isfinite(rec) & np.isfinite(rs)
            got = [100 * S["scr"].sum() / S["have"].sum(), float(np.mean(rs[f]))]
            want = [pub[f"s11.screen.{c}.screened_share"]["value"], pub[f"s11.screen.{c}.mean_r"]["value"]]
            gate[c] = dict(max_abs_dev=float(np.max(np.abs(np.subtract(got, want)))), pass_=bool(np.max(np.abs(np.subtract(got, want))) <= TOL))
        out[c] = S
    return out, gate

def summ(d, M):
    s = R.summ(d, M); return s

def run(write):
    pub = published_values(); panel, arrays, U, cnt = setup()
    S, sgate = screens(arrays, pub)
    S0, _ = screens(arrays, pub, thr=1.01)
    print(json.dumps(dict(screen_gate=sgate)))
    assert all(g["pass_"] for g in sgate.values()), sgate
    jobs = {}
    for c in CROPS:
        fips, st, A = arrays[c]
        m1 = f"{B.INDEX}_swvl1_m01"
        L = B.lag_stack(B.monthly_arrays(c, fips, [m1])[m1], B.panel_eval(panel, c, fips)); X6 = A[f"{B.INDEX}_swvl1_m06__eval"]
        jobs[(c, "record")] = (A["Yield"], A["yield_trend"], X6, L, c)
        jobs[(c, "screened")] = (np.where(S[c]["scr"], np.nan, A["Yield"]), A["yield_trend"], X6, L, c)
    _JOBS.clear(); _JOBS.update(jobs)
    with mp.get_context("fork").Pool(WORKERS) as pool:
        D = dict(pool.imap_unordered(_job, list(jobs)))
    os.makedirs(os.path.join(WORK, "scratch", "gain_rows"), exist_ok=True)
    np.savez(os.path.join(WORK, "scratch", "gain_rows", "abandonment_raw.npz"), **{f"{c}__{v}": d for (c, v), d in D.items()})
    out = dict(item="six-month gain under the abandonment screen", nass_extract=NASS, nass_extract_sha256=sha(NASS),
               gain_strata_sha256=sha(GS.__file__), screen=dict(threshold=AS.SCREEN, admissible=[AS.AB_LO, AS.AB_HI]),
               draws=dict(n=B.N_BOOT, seed=B.SEED), selftest=dict(screen_gate=sgate), crops={})
    gates = {}
    for c in CROPS:
        fips, st, A = arrays[c]; M = B.mult(U, cnt, st)
        dr, ds = D[(c, "record")], D[(c, "screened")]
        r = summ(dr, M); k = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
        dev = float(np.max(np.abs(np.subtract([r["mean"]] + r["ci"], [pub[k + ".mean"]["value"]] + pub[k + ".ci"]["value"]))))

        none_equal = bool(int(S0[c]["scr"].sum()) == 0 and np.array_equal(np.where(S0[c]["scr"], np.nan, A["Yield"]), A["Yield"], equal_nan=True))
        bad = dr + 1e-9; sb = summ(bad, M)
        refused = float(np.max(np.abs(np.subtract([sb["mean"]] + sb["ci"], [pub[k + ".mean"]["value"]] + pub[k + ".ci"]["value"])))) > TOL
        gates[c] = dict(record_max_abs_dev=dev, record_pass=bool(dev <= TOL), screen_none_inputs_equal_record=none_equal,
                        screen_none_removed=int(S0[c]["scr"].sum()), perturbed_1e9_every_county_refused=bool(refused))
        both = np.isfinite(dr) & np.isfinite(ds)
        diff = np.where(both, ds - dr, np.nan)
        lost = np.isfinite(dr) & ~np.isfinite(ds)
        cy = int(np.isfinite(A["Yield"]).sum()); scr = int((S[c]["scr"] & np.isfinite(A["Yield"])).sum())
        hav = np.isfinite(A["Yield"]).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            sh = (S[c]["scr"] & np.isfinite(A["Yield"])).sum(1) / hav
        sub = {}
        for nm, m in (("share_le_0p10", both & (sh <= 0.10)), ("share_gt_0p25", both & (sh > 0.25))):
            dm = np.where(m, diff, np.nan); f = np.isfinite(dm); ns = int(len(set(st[f])))
            sub[nm] = dict(mean=float(np.mean(dm[f])) if f.any() else None, ci=B.ci(B.boot_mean(dm, M)) if GS.resolved(int(f.sum()), ns) else None,
                           n=int(f.sum()), n_states=ns)
        e = dict(record=r, screened=summ(ds, M), screened_minus_record=dict(mean=float(np.mean(diff[both])), ci=B.ci(B.boot_mean(diff, M)), n=int(both.sum())),
                 record_on_screened_counties=summ(np.where(both, dr, np.nan), M), counties_lost=int(lost.sum()),
                 county_years=cy, county_years_screened=scr, screened_share_of_yield_years=100 * scr / cy,
                 screened_minus_record_median=float(np.median(diff[both])), screened_median=float(np.nanmedian(ds)),
                 record_median=float(np.nanmedian(dr)), county_share_screened_quartiles=np.nanpercentile(sh[np.isfinite(dr)], [25, 50, 75]).tolist(),
                 by_screened_share=sub)
        strata = GS.strata(c, fips); e["aridity"] = {}
        bs = {}
        for nm in ("aridity.arid_semiarid", "aridity.dry_subhumid", "aridity.humid"):
            for lab, dd in (("record", dr), ("screened", ds)):
                dm = np.where(strata[nm], dd, np.nan); f = np.isfinite(dm); ns = int(len(set(st[f]))); ok = GS.resolved(int(f.sum()), ns)
                b = B.boot_mean(dm, M); bs[(nm, lab)] = b
                e["aridity"].setdefault(nm.split(".")[1], {})[lab] = dict(mean=float(np.mean(dm[f])) if (f.any() and ok) else None,
                                                                        ci=B.ci(b) if ok else None, n=int(f.sum()), n_states=ns, resolved=ok)
        a_ok = all(e["aridity"][x]["screened"]["resolved"] for x in ("arid_semiarid", "humid"))
        e["aridity"]["arid_semiarid_minus_humid_screened"] = dict(
            diff=e["aridity"]["arid_semiarid"]["screened"]["mean"] - e["aridity"]["humid"]["screened"]["mean"] if a_ok else None,
            ci=B.ci(bs[("aridity.arid_semiarid", "screened")] - bs[("aridity.humid", "screened")]) if a_ok else None)
        out["crops"][c] = e
        R.log(f"{c}: {json.dumps(e)[:900]}")
    ok = all(g["pass_"] for g in sgate.values()) and all(g["record_pass"] and g["screen_none_inputs_equal_record"] and g["perturbed_1e9_every_county_refused"] for g in gates.values())
    out["selftest"].update(record_gates=gates, pass_=bool(ok))
    print(json.dumps(out["selftest"]))
    assert ok, out["selftest"]
    if write:
        R.save(out, "statistics", FN)

def keys():
    d = json.load(open(os.path.join(B.RES, "statistics", FN))); assert d["selftest"]["pass_"]
    src, ln = f"results/statistics/{FN}", "gain_abandonment_screen.py:run"
    ci_def = f"95% joint state-bootstrap interval (2,000 draws, seed {B.SEED}, the draws of the reference test)"
    g = ("permutation-calibrated gain in blocked cross-validated R2 of the 6-month ESMI 0-7 cm over the best single 1-month value of the same six "
         "months chosen inside each training fold (200 permutations, the reference test), cross-county mean, with the county-years that abandoned "
         "a quarter or more of their planted area removed (acreage screen of the correlations; yield trend of the full record kept)")
    k = {}
    for c, e in d["crops"].items():
        cc = c.replace("_", " "); P = f"accum.{c}.l0_7.gain_m6_vs_benchmark.abandonment_screened"
        k[P + ".mean"] = dict(value=e["screened"]["mean"], definition=f"{cc}: {g}", n=e["screened"]["n"], source=src, line=ln, unit="R2")
        k[P + ".ci"] = dict(value=e["screened"]["ci"], definition=ci_def + " of that mean", n=e["screened"]["n"], source=src, line=ln, unit="R2")
        k[P + ".minus_record"] = dict(value=dict(mean=e["screened_minus_record"]["mean"], ci=e["screened_minus_record"]["ci"]),
                                      definition=f"{cc}: screened minus unscreened gain per county (same permutation stream), cross-county mean over counties with both, with its {ci_def}",
                                      n=e["screened_minus_record"]["n"], source=src, line=ln, unit="R2")
        k[P + ".county_years_screened_share"] = dict(value=e["screened_share_of_yield_years"], definition=f"{cc}: percentage of the county-years with a yield that the screen removes from the gain", n=e["county_years"], source=src, line=ln, unit="%")
        k[P + ".counties_lost"] = dict(value=e["counties_lost"], definition=f"{cc}: counties with an unscreened gain that lose it under the screen (fewer than ten training years in a fold)", n=None, source=src, line=ln, unit="counties")
        k[P + ".median"] = dict(value=dict(screened=e["screened_median"], record=e["record_median"], screened_minus_record=e["screened_minus_record_median"]),
                                definition=f"{cc}: median over counties of the screened gain, of the unscreened gain, and of the per-county screened minus unscreened difference",
                                n=e["screened_minus_record"]["n"], source=src, line=ln, unit="R2")
        k[P + ".county_share_screened_quartiles"] = dict(value=e["county_share_screened_quartiles"], definition=f"{cc}: quartiles over counties of the share of a county's yield years that the screen removes", n=e["record"]["n"], source=src, line=ln, unit="fraction")
        for nm, lab in (("share_le_0p10", "at most 10%"), ("share_gt_0p25", "more than 25%")):
            v = e["by_screened_share"][nm]
            k[f"{P}.minus_record.{nm}"] = dict(value=dict(mean=v["mean"], ci=v["ci"], n_states=v["n_states"]),
                                               definition=f"{cc}: screened minus unscreened gain per county, cross-county mean over the counties with {lab} of their yield years screened, with its {ci_def} (null below 30 counties in 5 states)",
                                               n=v["n"], source=src, line=ln, unit="R2")
        for a in ("arid_semiarid", "dry_subhumid", "humid"):
            v = e["aridity"][a]["screened"]
            k[f"{P}.aridity.{a}.mean"] = dict(value=v["mean"], definition=f"{cc}: that screened gain, cross-county mean over the {a.replace('_', ' ')} counties of gain_strata.py; null below 30 counties in 5 states", n=v["n"], source=src, line=ln, unit="R2")
            k[f"{P}.aridity.{a}.ci"] = dict(value=v["ci"], definition=ci_def + " of that mean; null below the floor", n=v["n"], source=src, line=ln, unit="R2")
        a = e["aridity"]["arid_semiarid_minus_humid_screened"]
        k[f"{P}.arid_semiarid_minus_humid"] = dict(value=None if a["diff"] is None else dict(diff=a["diff"], ci=a["ci"]),
                                                   definition=f"{cc}: arid and semi-arid minus humid screened gain, with its {ci_def} on the same draws; null when a stratum is below the floor", n=None, source=src, line=ln, unit="R2")
    return k

if __name__ == "__main__":
    s = sys.argv[1]
    if s == "selftest":
        run(False)
    elif s == "run":
        run(True)
    elif s == "numbers":
        k = keys(); print(json.dumps({kk: v["value"] for kk, v in k.items()})); print(len(k), "keys")
        if "--publish" in sys.argv:
            import publish_values
            print("appended", publish_values.append(k), PUBLISHED)
    if s not in ('selftest', 'run', 'numbers'):
        print("unknown stage", s); sys.exit(1)
