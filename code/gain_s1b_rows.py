"""Per-county calibrated gains behind every Table S1 part (b) row, rebuilt and gated. Imported by gain_few_clusters.py and gain_mc_bounds.py.

Nothing published is rewritten and no existing entry point is called (each writes a published
results file): the rows are recomputed through the inner functions, under at most three worker processes.
  record, d00, d15, d45, d60, m3_best3   duration_robustness.inputs and .calibrated (seed further1_perm, 200 permutations)
  t3/t6 residualized and same years      the construction of gain_covariates.stage_temp, run through gain_covariates._job
  spi and esmi on the SPI county-years   the construction of gain_covariates.stage_spi, run through gain_covariates._job
  year-block replicates of the record    duration_robustness.calibrated(want_draws=True) with state_influence.N_DRAW = n
                                         (seed 20261116; the first 2,000 rows are the published draws), stage yearblock
The full test (200 permutations) is run for the rows whose per-county gains an analysis reads (FULL: every row of sorghum
and cotton; the reference test of corn and soybean; winter wheat's reference, at-maturity and temperature-removed 6-month
rows); every other row is reduced to the counties it holds (a finite observed gain, no permutations), which is all its
state counts need, and that count must equal the published n.
Weighted rows weight counties by crop_weight_km2 of results/panel/county_set.csv. Gate: every row's mean and 95%
state-bootstrap interval (2,000 draws) reproduces data/printed_values.csv within 1e-12 (stage build), and every year-block
interval and one-state-removed envelope does so on the first 2,000 block draws (stage yearblock); no gate file, no read.
A planted shift of every county of the corn record by 1e-9 must be refused by the same gate.
Cache (intermediate, not a result): $CH1_WORK/scratch/gain_rows/rows_<crop>.npz (per-county gains, weights, states)
and yb_<crop>_<n>.npz (year-block replicate means at n draws: all states, weighted, each state removed).
Usage: gain_s1b_rows.py selftest | build | regate | yearblock <n> <crop> [...]
"""
import os as _os, sys as _sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import WORK, published_values
import json, os, sys, time
import duration_robustness as H
from duration_robustness import B, Y, np, mp
import county_statistics as CS
import gain_covariates as GC

WORKERS = 3
TOL = 1e-12
N_YB = 10000
CACHE = os.path.join(WORK, "scratch", "gain_rows")
DUR = ("record", "d00", "d15", "d45", "d60", "m3_best3")
GCV = ("same_years_t3", "residualized_t3", "same_years_t6", "residualized_t6", "spi", "esmi_same_years")

FULL = {"sorghum": DUR + GCV, "cotton": DUR + GCV, "corn": ("record",), "soybean": ("record",),
        "winter_wheat": ("record", "d00", "residualized_t6")}

def rowspec(c):
    a = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
    r = {"reference": (a + ".mean", a + ".ci", None, "record"),
         "at_maturity": (f"dur.{c}.d00.mean", f"dur.{c}.d00.ci", None, "d00"),
         "d15": (f"dur.{c}.d15.mean", f"dur.{c}.d15.ci", None, "d15"),
         "d45": (f"dur.{c}.d45.mean", f"dur.{c}.d45.ci", None, "d45"),
         "d60": (f"dur.{c}.d60.mean", f"dur.{c}.d60.ci", None, "d60"),
         "weighted": (f"dur.{c}.weighted.mean", f"dur.{c}.weighted.ci", "w", "record"),
         "m3_best3": (f"dur.{c}.m3_best3.mean", f"dur.{c}.m3_best3.ci", None, "m3_best3"),
         "at_maturity_weighted": (f"dur.{c}.d00.weighted.mean", f"dur.{c}.d00.weighted.ci", "w", "d00"),
         "temp6_removed": (a + ".t2m6_resid.mean", a + ".t2m6_resid.ci", None, "residualized_t6"),
         "temp6_kept_same_years": (a + ".t2m6_resid.same_years.mean", a + ".t2m6_resid.same_years.ci", None, "same_years_t6"),
         "temp6_removed_minus_kept": (a + ".t2m6_resid.minus_same_years.mean", a + ".t2m6_resid.minus_same_years.ci", None, "t6_minus"),
         "temp3_removed": (a + ".t2m3_resid.mean", a + ".t2m3_resid.ci", None, "residualized_t3"),
         "temp3_kept_same_years": (a + ".t2m3_resid.same_years.mean", a + ".t2m3_resid.same_years.ci", None, "same_years_t3"),
         "temp3_removed_minus_kept": (a + ".t2m3_resid.minus_same_years.mean", a + ".t2m3_resid.minus_same_years.ci", None, "t3_minus"),
         "spi6": (f"accum.{c}.spi.gain_m6_vs_benchmark.mean", f"accum.{c}.spi.gain_m6_vs_benchmark.ci", None, "spi"),
         "spi_minus_esmi": (f"accum.{c}.spi.gain_m6_vs_benchmark.minus_esmi.mean", f"accum.{c}.spi.gain_m6_vs_benchmark.minus_esmi.ci", None, "spi_minus")}
    return r

def summ(d, M, w=None):
    ww = 1 if w is None else w
    mean = float(np.nansum(d * ww) / np.nansum(np.where(np.isfinite(d), ww, 0)))
    return dict(mean=mean, ci=B.ci95(B.bmean(d, M, w)), n=int(np.isfinite(d).sum()))

_TJ = {}

def _dur(arg):
    c, v, want = arg
    X, Lg, _ = H.inputs(c, v)
    ss = np.random.SeedSequence(H.PERM_SS).spawn(len(B.CROPS))[B.CROPS.index(c)]
    A = H.DATA[c]["A"]
    o = H.calibrated(A["Yield"], A["yield_trend"], X, Lg, ss, want_draws=want)
    out = dict(d=o["d"], raw_gain_mean=o["raw_gain_mean"], perm_gain_mean=o["perm_gain_mean"])
    if want:
        dgr = o["dgr"]; w = _TJ["w"][c]; st = H.DATA[c]["fips"] // 1000; f = np.isfinite(dgr)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["yb_all"] = np.nanmean(dgr, 1)
            out["yb_w"] = np.where(f, dgr * w[None], 0).sum(1) / np.where(f, w[None], 0).sum(1)
            out["yb_loso"] = np.stack([np.nanmean(np.where((st != s)[None], dgr, np.nan), 1) for s in _TJ["Uall"]], 0)
    return (c, v), out

def _gc(key):
    return GC._job(key)

def _mask_dur(arg):
    c, v = arg
    X, Lg, _ = H.inputs(c, v)
    B.LAGS = len(Lg)
    obs = Y.comparator_blocks(H.DATA[c]["A"]["Yield"], X, Lg); one = np.ones((1, Y.NB))
    with np.errstate(invalid="ignore"):
        g = (Y.r2_of(*obs["m6"], one) - Y.r2_of(*obs["comp"], one))[0]
    B.LAGS = 6
    return (c, v), np.isfinite(g)

def _mask_gc(key):
    import skill_benchmark as SB
    Yy, tr, X6, L, c = GC._JOBS[key]
    with np.errstate(invalid="ignore"):
        return key, np.isfinite(SB.gain_b(Yy, X6, L))

def temp_spi_jobs(panel, arrays):
    jobs = {}
    for c in B.CROPS:
        fips, st, A = arrays[c]
        evm = B.crop_month(c, fips)
        Tm = GC.climate("t2m_mean_C", fips)
        L = GC.esmi_L(panel, c, fips); X6 = A[f"{CS.INDEX}_swvl1_m06__eval"]
        for w in (3, 6):
            z = B.detrend(np.mean(np.stack([B.shift(Tm, evm, k) for k in range(w)]), 0))
            a = A["Yield"] - A["yield_trend"]; ok = np.isfinite(a) & np.isfinite(z); n = ok.sum(1)
            za, aa = np.where(ok, z, 0), np.where(ok, a, 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                zb, ab = za.sum(1) / n, aa.sum(1) / n
                b = ((za - zb[:, None]) * (aa - ab[:, None]) * ok).sum(1) / (((za - zb[:, None]) ** 2) * ok).sum(1)
            res = np.where(ok, a - b[:, None] * (z - zb[:, None]), np.nan)
            jobs[(c, f"same_years_t{w}")] = (np.where(ok, A["Yield"], np.nan), A["yield_trend"], X6, L, c)
            jobs[(c, f"residualized_t{w}")] = (np.where(ok, A["yield_trend"] + res, np.nan), A["yield_trend"], X6, L, c)
        P = GC.climate("precip_mm", fips)
        S1, S6 = GC.spi(P, 1), GC.spi(P, 6)
        evp = CS.panel_eval(panel, c, fips)
        Ls = CS.lag_stack(S1, evp); X6s = CS.at_lag(S6, evp, 0)
        jobs[(c, "spi")] = (A["Yield"], A["yield_trend"], X6s, Ls, c)
        ok = np.isfinite(A["Yield"]) & np.isfinite(X6s) & np.isfinite(Ls).all(0)
        jobs[(c, "esmi_same_years")] = (np.where(ok, A["Yield"], np.nan), A["yield_trend"], X6, L, c)
    return jobs

def _load_all():
    import pandas as pd
    cs = B.county_set(); cm = pd.read_csv(f"{B.R2}/panel/crop_month_by_county.csv")
    H.load(cs, cm)
    Uall = sorted(set(cs.FIPS // 1000))
    _TJ["Uall"] = Uall
    _TJ["w"] = {c: cs[cs.crop == c].set_index("FIPS").crop_weight_km2.reindex(H.DATA[c]["fips"]).values.astype(float) for c in B.CROPS}
    return Uall

def _arrays(R, c):
    arr = {}
    for v in DUR + GCV:
        o = R[(c, v)]
        if "d" in o:
            arr[v] = o["d"]
        else:
            arr["mask__" + v] = o["mask"]
    have = lambda v: np.isfinite(arr[v]) if v in arr else arr["mask__" + v]
    for nm, a, b in (("t6_minus", "residualized_t6", "same_years_t6"), ("t3_minus", "residualized_t3", "same_years_t3"),
                     ("spi_minus", "spi", "esmi_same_years")):
        if a in arr and b in arr:
            arr[nm] = arr[a] - arr[b]
        else:
            arr["mask__" + nm] = have(a) & have(b)
    return arr

def gate_rows(arr, c, U, cnt, pub, fips=None, w=None):
    fips = H.DATA[c]["fips"] if fips is None else fips; w = _TJ["w"][c] if w is None else w
    st = fips // 1000; M = B.mult(U, cnt, st); g = {}
    parts = dict(t6_minus=("residualized_t6", "same_years_t6"), t3_minus=("residualized_t3", "same_years_t3"), spi_minus=("spi", "esmi_same_years"))
    byname = {v[3]: r for r, v in rowspec(c).items()}
    for row, (km, kc, wt, nm) in rowspec(c).items():
        if km not in pub:
            g[row] = dict(published=False); continue
        if nm not in arr:
            n = int(arr["mask__" + nm].sum())
            if pub[km]["n"] is None:
                comp = [byname.get(x) for x in parts[nm]]
                ok = all(g[x].get("pass_") for x in comp if x is not None)
                g[row] = dict(published=True, kind="mask, intersection of two rows", n=n, published_n=None, components=comp,
                              ungated_components=[parts[nm][i] for i, x in enumerate(comp) if x is None], pass_=bool(ok))
            else:
                g[row] = dict(published=True, kind="mask", n=n, published_n=pub[km]["n"], pass_=bool(n == pub[km]["n"]))
            continue
        s = summ(arr[nm], M, w if wt else None)
        dev = float(np.max(np.abs(np.subtract([s["mean"]] + s["ci"], [pub[km]["value"]] + pub[kc]["value"]))))
        g[row] = dict(published=True, max_abs_dev=dev, pass_=bool(dev <= TOL))
    return g

def regate():
    pub = published_values(); U, cnt = B.draws(set(sorted(set(B.county_set().FIPS // 1000))))
    gate = {}
    for c in B.CROPS:
        z = dict(np.load(os.path.join(CACHE, f"rows_{c}.npz"))); fips, w = z.pop("fips"), z.pop("w")
        gate[c] = gate_rows(z, c, U, cnt, pub, fips, w)
    ok = all(v["pass_"] for g in gate.values() for v in g.values() if v["published"])
    z = dict(np.load(os.path.join(CACHE, "rows_corn.npz")))
    M = B.mult(U, cnt, z["fips"] // 1000); s = summ(z["record"] + 1e-9, M); km, kc = rowspec("corn")["reference"][:2]
    refused = float(np.max(np.abs(np.subtract([s["mean"]] + s["ci"], [pub[km]["value"]] + pub[kc]["value"])))) > TOL
    meta = dict(gate=gate, all_published_rows_reproduced=ok, perturbed_1e9_refused=bool(refused), pass_=bool(ok and refused), stage="regate of the cached build")
    json.dump(meta, open(os.path.join(CACHE, "build_gate.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "gate"}))
    assert meta["pass_"], meta
    return meta

def build(write=True):
    t0 = time.time()
    pub = published_values()
    Uall = _load_all()
    panel, arrays, U2, cnt2 = GC.setup()
    U, cnt = B.draws(set(Uall))
    assert np.array_equal(U, U2) and np.array_equal(cnt, cnt2), "the two state-draw constructions differ"
    for c in B.CROPS:
        assert np.array_equal(arrays[c][0], H.DATA[c]["fips"]), ("county order differs between the two panels", c)
    tj = temp_spi_jobs(panel, arrays)
    GC._JOBS.clear(); GC._JOBS.update(tj)
    order = ("corn", "winter_wheat", "soybean", "sorghum", "cotton")
    jobs = [("dur", (c, v, False)) for c in order for v in DUR if v in FULL[c]] + \
           [("gc", k) for c in order for k in tj if k[0] == c and k[1] in FULL[c]]
    mjobs = [("mdur", (c, v)) for c in order for v in DUR if v not in FULL[c]] + \
            [("mgc", k) for c in order for k in tj if k[0] == c and k[1] not in FULL[c]]
    B.log(f"{len(jobs)} full jobs, {len(mjobs)} county-mask jobs")
    R = {}
    os.makedirs(CACHE, exist_ok=True)
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for k, o in pool.imap_unordered(_any, jobs + mjobs):
            R[k] = o if isinstance(o, dict) else (dict(mask=o) if o.dtype == bool else dict(d=o)); B.log(f"row {k} ({time.time() - t0:.0f}s)")
    gate = {}
    for c in B.CROPS:
        arr = _arrays(R, c)
        np.savez(os.path.join(CACHE, f"rows_{c}.npz"), fips=H.DATA[c]["fips"], w=_TJ["w"][c], **arr)
        gate[c] = gate_rows(arr, c, U, cnt, pub)
    ok = all(v["pass_"] for g in gate.values() for v in g.values() if v["published"])
    c = "corn"; d = R[(c, "record")]["d"] + 1e-9
    M = B.mult(U, cnt, H.DATA[c]["fips"] // 1000); s = summ(d, M); km, kc = rowspec(c)["reference"][:2]
    refused = float(np.max(np.abs(np.subtract([s["mean"]] + s["ci"], [pub[km]["value"]] + pub[kc]["value"])))) > TOL
    meta = dict(gate=gate, all_published_rows_reproduced=ok, perturbed_1e9_refused=bool(refused), pass_=bool(ok and refused),
                seconds=time.time() - t0)
    print(json.dumps(meta))
    if write:
        json.dump(meta, open(os.path.join(CACHE, "build_gate.json"), "w"), indent=1)
    assert meta["pass_"], meta
    return meta

def _any(job):
    kind, a = job
    return dict(dur=_dur, gc=_gc, mdur=_mask_dur, mgc=_mask_gc)[kind](a)

def yearblock(crops, n):
    t0 = time.time(); pub = published_values(); Uall = _load_all()
    Y.N_DRAW = n
    with mp.get_context("fork").Pool(min(WORKERS, len(crops))) as pool:
        R = dict(pool.imap_unordered(_dur, [(c, "record", True) for c in crops]))
    Y.N_DRAW = 2000
    out = {}
    for c in crops:
        rr = R[(c, "record")]; yb = dict(all=rr["yb_all"], w=rr["yb_w"], loso=rr["yb_loso"])
        ci2 = lambda v: B.ci95(v[:2000])
        env = [float(min(ci2(yb["loso"][j])[0] for j in range(len(Uall)))), float(max(ci2(yb["loso"][j])[1] for j in range(len(Uall))))]
        g = {}
        for nm, got, key in (("yearblock", ci2(yb["all"]), f"dur.{c}.yearblock.ci"), ("weighted_yearblock", ci2(yb["w"]), f"dur.{c}.weighted.yearblock.ci"),
                             ("loso_envelope", env, f"dur.{c}.loso.ci_envelope")):
            dev = float(np.max(np.abs(np.subtract(got, pub[key]["value"]))))
            g[nm] = dict(max_abs_dev=dev, pass_=bool(dev <= TOL))
        rec = np.load(os.path.join(CACHE, f"rows_{c}.npz"))["record"]
        g["record_same_as_rows"] = dict(pass_=bool(np.array_equal(rr["d"], rec, equal_nan=True)))
        out[c] = g
        np.savez(os.path.join(CACHE, f"yb_{c}_{n}.npz"), states=np.array(Uall), **yb)
        B.log(f"yearblock {c} n={n}: {json.dumps(g)} {time.time() - t0:.0f}s")
    ok = all(v["pass_"] for g in out.values() for v in g.values())
    json.dump(dict(gate=out, n=n, pass_=ok, seconds=time.time() - t0), open(os.path.join(CACHE, f"yb_gate_{n}_{'_'.join(crops)}.json"), "w"), indent=1)
    assert ok, out
    return out

def load(c):
    g = json.load(open(os.path.join(CACHE, "build_gate.json"))); assert g["pass_"], "cache not gated"
    r = dict(np.load(os.path.join(CACHE, f"rows_{c}.npz")))
    return r, None, g

def state_draws(n=B.N_BOOT):
    cs = B.county_set(); U = np.array(sorted(set(cs.FIPS // 1000)))
    idx = np.random.default_rng(B.SEED).integers(0, len(U), size=(n, len(U)))
    cnt = np.zeros((n, len(U))); np.add.at(cnt, (np.repeat(np.arange(n), len(U)), idx.ravel()), 1)
    return U, cnt

def selftest():
    U, c2 = B.draws(set(sorted(set(B.county_set().FIPS // 1000))))
    U10, c10 = state_draws(10000)
    st_ok = bool(np.array_equal(U, U10) and np.array_equal(c2, c10[:2000]))
    Y.N_DRAW = 2000; b2 = Y.block_draws(); Y.N_DRAW = 10000; b10 = Y.block_draws(); Y.N_DRAW = 2000
    bl_ok = bool(np.array_equal(b2, b10[:2000]))
    res = dict(state_draws_extend=st_ok, block_draws_extend=bl_ok, pass_=bool(st_ok and bl_ok))
    print(json.dumps(res)); return res["pass_"]

if __name__ == "__main__":
    s = sys.argv[1]
    if s == "selftest":
        sys.exit(0 if selftest() else 1)
    if s == "build":
        assert selftest()
        build(True)
    if s == "regate":
        regate()
    if s == "yearblock":
        yearblock(sys.argv[3:], int(sys.argv[2]))
    if s not in ('selftest', 'build', 'regate', 'yearblock'):
        print("unknown stage", s); sys.exit(1)
