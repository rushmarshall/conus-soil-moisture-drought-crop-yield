
"""The duration test and its sensitivity tests (Table S1 part (b)). Per county, the permutation-calibrated gain in blocked cross-validated R2 of the 6-month ESMI of the 0-7 cm layer over the best single 1-month value of the same six months, chosen inside each training fold; the cross-county mean and its 95% interval for the reference test at the evaluation month and for the sensitivity tests: the evaluation date moved to maturity or to 15, 45 or 60 days before it, counties weighted by crop area, and the 3-month ESMI against the best of its three single months. Reads the county panel and monthly county index files and the results of further_analyses.py; writes results/duration_robustness/.
Usage: duration_robustness.py DATA_DIR (DATA_DIR holds county_panel_r2.parquet and county_index_monthly_r2.parquet)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = HERE
sys.path.insert(0, CODE)
import multiprocessing as mp
import numpy as np
import further_analyses as B
import state_influence as Y

FULL_CORES = mp.cpu_count()
OUT = os.path.join(RESULTS, "duration_robustness")
N_PERM = 200
PERM_SS = B.SEEDS["further1_perm"]
OFFS = (0, 15, 45, 60)
INDEX = "esmi"
VARIANTS = ("record", "d30_monthly") + tuple(f"d{d:02d}" for d in OFFS) + ("m3_best3",)
RECORD_SIDE = dict(corn="below", soybean="below", cotton="below", sorghum="spans", winter_wheat="above")
GATE_TOL = 1e-9

def side(ci):
    return "above" if ci[0] > 0 else ("below" if ci[1] < 0 else "spans")

def changes_finding(crop, s):
    if crop == "winter_wheat":
        return s != "above"
    return s == "above"

def descriptor_moves(crop, s):
    return crop != "winter_wheat" and RECORD_SIDE[crop] == "below" and s == "spans"

DATA = {}

def load(cs, cm):
    for c in B.CROPS:
        t0 = time.time()
        fips, A = B.panel(c, ["Yield", "yield_trend", "yield_anomaly", f"{INDEX}_swvl1_m06__eval", f"{INDEX}_swvl1_m03__eval", f"{INDEX}_swvl1_m01__eval"])
        assert np.array_equal(fips, np.sort(cs[cs.crop == c].FIPS.values)), c
        mon = {"m01": B.monthly(c, fips, f"{INDEX}_swvl1_m01"), "m06": B.monthly(c, fips, f"{INDEX}_swvl1_m06")}
        anchor = cm[cm.crop == c].set_index("FIPS").anchor_day_noirr.reindex(fips).values.astype(float)
        DATA[c] = dict(fips=fips, A=A, mon=mon, evm=B.crop_month(c, fips), anchor=anchor)
        B.log(f"loaded {c} ({len(fips)} counties, {time.time() - t0:.0f}s)")

def inputs(c, v):
    D = DATA[c]; A, M = D["A"], D["mon"]
    lagstack = lambda M1, mon, n: np.stack([B.shift(M1, mon, k) for k in range(n)])
    if v == "record":
        return A[f"{INDEX}_swvl1_m06__eval"], lagstack(M["m01"], D["evm"], 6), {}
    if v == "m3_best3":
        return A[f"{INDEX}_swvl1_m03__eval"], lagstack(M["m01"], D["evm"], 3), {}
    d = 30 if v == "d30_monthly" else int(v[1:])
    day = D["anchor"] + B.ANCHOR - d
    mon = B.month_of_day(day).astype(float)
    extra = dict(n_day_outside_year=int(((day < 1) | (day > 365)).sum()),
                 month_counts={int(k): int(n) for k, n in zip(*np.unique(mon, return_counts=True))})
    return B.shift(M["m06"], mon, 0), lagstack(M["m01"], mon, 6), extra

def calibrated(Yld, trend, X, Lg, ss, want_draws=False):
    B.LAGS = len(Lg)
    obs = Y.comparator_blocks(Yld, X, Lg)
    a = Yld - trend; P6s, P6t, Pcs, Pct = [], [], [], []
    for s in ss.spawn(N_PERM):
        rng = np.random.default_rng(s); P = np.full_like(Yld, np.nan)
        for i in range(len(P)):
            f = np.nonzero(np.isfinite(Yld[i]))[0]
            P[i, f] = trend[i, f] + a[i, f][rng.permutation(len(f))]
        q = Y.comparator_blocks(P, X, Lg)
        P6s.append(q["m6"][0]); P6t.append(q["m6"][1]); Pcs.append(q["comp"][0]); Pct.append(q["comp"][1])
    perm = tuple(np.stack(x) for x in (P6s, P6t, Pcs, Pct))
    one = np.ones((1, Y.NB))
    d = Y.gain_rep(obs, perm, one)[0]
    g = (Y.r2_of(*obs["m6"], one) - Y.r2_of(*obs["comp"], one))[0]
    G = (Y.r2_of(perm[0], perm[1], one) - Y.r2_of(perm[2], perm[3], one))[0]
    out = dict(d=d, raw_gain_mean=float(np.nanmean(g)), perm_gain_mean=float(np.nanmean(G)), n_lags=len(Lg))
    if want_draws:
        out["dgr"] = Y.gain_rep(obs, perm, Y.block_draws())
    return out

def job(arg):
    c, v = arg[:2]; want = arg[2] if len(arg) > 2 else v == "record"
    t0 = time.time()
    X, Lg, extra = inputs(c, v)
    ss = np.random.SeedSequence(PERM_SS).spawn(len(B.CROPS))[B.CROPS.index(c)]
    out = dict(crop=c, variant=v, X=X if v == "d30_monthly" else None, **extra,
               **calibrated(DATA[c]["A"]["Yield"], DATA[c]["A"]["yield_trend"], X, Lg, ss, want))
    out["seconds"] = time.time() - t0
    return out

def main():
    import pandas as pd
    B.SCR = sys.argv[1]
    t_start = time.time()
    sha = B.check_inputs(("county_panel_r2.parquet", "county_index_monthly_r2.parquet"))
    L = B.ledger()
    cs = B.county_set(); cm = pd.read_csv(f"{B.R2}/panel/crop_month_by_county.csv")
    load(cs, cm)
    t_load = time.time() - t_start
    jobs = [(c, "record") for c in B.CROPS] + [(c, v) for c in B.CROPS for v in VARIANTS if v != "record"]
    R = {}
    t1 = time.time()
    with mp.get_context("fork").Pool(min(FULL_CORES, len(jobs))) as pool:
        for o in pool.imap_unordered(job, jobs):
            R[(o["crop"], o["variant"])] = o
            B.log(f"{o['crop']} {o['variant']}: {o['seconds']:.0f}s")
    t_jobs = time.time() - t1

    Uall = sorted(set(cs.FIPS // 1000)); U, cnt = B.draws(set(Uall)); rows = ["all"] + [int(s) for s in Uall]
    res, gate = {}, {}
    for c in B.CROPS:
        D = DATA[c]; fips = D["fips"]; st = fips // 1000; Mw = B.mult(U, cnt, st)
        w = cs[cs.crop == c].set_index("FIPS").crop_weight_km2.reindex(fips).values.astype(float)
        summ = lambda d, ww=None: dict(mean=float(np.nansum(d * (1 if ww is None else ww)) / np.nansum(np.where(np.isfinite(d), 1 if ww is None else ww, 0))),
                                       ci=B.ci95(B.bmean(d, Mw, ww)), n=int(np.isfinite(d).sum()))
        rec = R[(c, "record")]; drec = rec["d"]
        k = f"accum.{c}.l0_7.gain_m6_vs_benchmark"
        s0 = summ(drec)
        g = dict(record=B.close([s0["mean"]] + s0["ci"], [L[k + ".mean"]["value"]] + L[k + ".ci"]["value"], GATE_TOL),
                 raw_gain=B.close(rec["raw_gain_mean"], L[f"fig5.accum.{c}.raw_gain_mean"]["value"], GATE_TOL),
                 perm_gain=B.close(rec["perm_gain_mean"], L[f"fig5.accum.{c}.perm_gain_mean"]["value"], GATE_TOL))

        dm = R[(c, "d30_monthly")]
        ok = np.isfinite(D["A"]["Yield"])
        xa, xb = dm["X"][ok], D["A"][f"{INDEX}_swvl1_m06__eval"][ok]
        g["d30_X_equals_panel"] = (bool(np.array_equal(np.isfinite(xa), np.isfinite(xb)) and np.nanmax(np.abs(xa - xb)) <= 1e-12),
                                   float(np.nanmax(np.abs(xa - xb))))
        s30 = summ(dm["d"])
        g["d30_gain_equals_record"] = B.close([s30["mean"]] + s30["ci"], [s0["mean"]] + s0["ci"], GATE_TOL)

        e1 = B.shift(D["mon"]["m01"], D["evm"], 0)[ok]; e1p = D["A"][f"{INDEX}_swvl1_m01__eval"][ok]
        g["idx_m01_monthly_equals_panel"] = (bool(np.array_equal(np.isfinite(e1), np.isfinite(e1p)) and np.nanmax(np.abs(e1 - e1p)) <= 1e-12),
                                             float(np.nanmax(np.abs(e1 - e1p))))
        sse, sst = Y.cv_blocks(D["A"]["Yield"], D["A"][f"{INDEX}_swvl1_m03__eval"])
        vs = Y.r2_of(sse, sst, np.ones((1, Y.NB)))[0]
        g["idx_cv_m03"] = B.close([np.nanmean(vs)] + B.ci95(B.bmean(vs, Mw)),
                                  [L[f"cv.{INDEX}.{c}.l0_7.m03.eval.cvr2_block"]["value"]] + L[f"cv.{INDEX}.{c}.l0_7.m03.eval.cvr2_block.ci"]["value"], GATE_TOL)

        su = summ(drec, np.ones_like(w))
        f = np.isfinite(drec); i0 = int(np.nonzero(f)[0][np.argmax(w[f])]); wp = w.copy(); wp[i0] *= 1e6
        g["weight_uniform"] = B.close([su["mean"]] + su["ci"], [s0["mean"]] + s0["ci"], 1e-12)
        g["weight_plant"] = (bool(abs(summ(drec, wp)["mean"] - drec[i0]) <= 1e-3), float(abs(summ(drec, wp)["mean"] - drec[i0])))
        gate[c] = {kk: dict(pass_=bool(v[0]), max_abs_diff=v[1]) for kk, v in g.items()}
        gp = {kk: v[0] for kk, v in g.items()}

        cells = {}
        def cell(name, s, interval, held):
            s = dict(s, interval=interval, held=held)
            if not held:
                s["side"] = side(s["ci"]); s["changes_finding_1"] = changes_finding(c, s["side"])
                s["descriptor_moves"] = descriptor_moves(c, s["side"])
            cells[name] = s
        base_ok = gp["record"] and gp["raw_gain"] and gp["perm_gain"]
        cell("record", dict(s0, raw_gain_mean=rec["raw_gain_mean"], perm_gain_mean=rec["perm_gain_mean"]), "state bootstrap 95%", not base_ok)

        dgr = rec["dgr"]; keeps = [np.ones(len(fips), bool)] + [st != s for s in Uall]
        point = np.array([np.nanmean(np.where(kk, drec, np.nan)) for kk in keeps])
        reps = np.stack([np.nanmean(np.where(kk[None], dgr, np.nan), 1) for kk in keeps], 1)
        cis = [B.ci95(reps[:, r]) for r in range(len(rows))]
        rd = Y.read_claim(s0["mean"], cis, rows)
        shifts = {rows[r]: float(point[r] - s0["mean"]) for r in range(1, len(rows))}
        big = max(shifts, key=lambda s: abs(shifts[s]))
        nleft = [int(len(set(fips[kk] // 1000))) for kk in keeps]
        cell("yearblock", dict(mean=float(point[0]), ci=cis[0], n=s0["n"]), "year-block 95%, 15 five-year blocks, 2,000 draws", not base_ok)
        cell("loso", dict(mean=float(point[0]), ci=[float(min(x[0] for x in cis[1:])), float(max(x[1] for x in cis[1:]))], n=s0["n"],
                          largest_shift=shifts[big], largest_shift_state=big, point_range=[float(point[1:].min()), float(point[1:].max())],
                          unresolved_allstates=rd["unresolved_allstates"], states_bringing_zero=rd["states_bringing_zero"], drops=rd["drops"],
                          min_states_left=min(nleft[1:]), states_below_10=[rows[r] for r in range(1, len(rows)) if nleft[r] < 10],
                          per_state={str(rows[r]): dict(point=float(point[r]), ci=cis[r]) for r in range(1, len(rows))}),
             "envelope of the 40 one-state-removed year-block 95% intervals", not base_ok)

        for dd in OFFS:
            o = R[(c, f"d{dd:02d}")]
            cell(f"d{dd:02d}", dict(summ(o["d"]), raw_gain_mean=o["raw_gain_mean"], perm_gain_mean=o["perm_gain_mean"],
                                    n_day_outside_year=o["n_day_outside_year"], month_counts=o["month_counts"]),
                 "state bootstrap 95%", not (base_ok and gp["d30_X_equals_panel"] and gp["d30_gain_equals_record"]))

        cell("weighted", summ(drec, w), "state bootstrap 95%, weighted by crop_weight_km2",
             not (base_ok and gp["weight_uniform"] and gp["weight_plant"]))

        o = R[(c, "m3_best3")]
        cell("m3_best3", dict(summ(o["d"]), raw_gain_mean=o["raw_gain_mean"], perm_gain_mean=o["perm_gain_mean"]),
             "state bootstrap 95%", not (base_ok and gp["idx_cv_m03"] and gp["idx_m01_monthly_equals_panel"]))
        res[c] = cells
        B.log(f"{c}: gates {json.dumps(gp)}")

    f61 = os.path.join(B.OUT, "state_influence.json")
    yw, lw = res["winter_wheat"]["yearblock"], res["winter_wheat"]["loso"]
    if os.path.exists(f61):
        wwc = json.load(open(f61))["claims"]["accum_winter_wheat"]
        g2 = B.close(yw["ci"] + [lw["largest_shift"], lw["largest_shift_state"], lw["min_states_left"]],
                     wwc["allstates_yearblock_ci"] + [wwc["largest_shift"], wwc["largest_shift_state"], wwc["min_states_left"]], 1e-12)
        g2 = dict(pass_=bool(g2[0] and lw["states_bringing_zero"] == wwc["states_bringing_zero"] and lw["drops"] == wwc["drops"]), max_abs_diff=g2[1])
    else:
        g2 = dict(pass_=False, max_abs_diff=None, reason="results/further/state_influence.json absent: held (its plant failed as fixed)")
    if not g2["pass_"]:
        for c in B.CROPS:
            for nm in ("yearblock", "loso"):
                res[c][nm]["held"] = True
    out = dict(item="duration test sensitivity cells", inputs_sha256=sha, ledger_keys=len(L),
               frozen=dict(n_perm=N_PERM, perm_seed=PERM_SS, offsets_days_before_maturity=[*OFFS, 30], state_draws=dict(n=B.N_BOOT, seed=B.SEED),
                           year_blocks=dict(n=Y.N_DRAW, seed=Y.DRAW_SEED, blocks=Y.NB), record_side=RECORD_SIDE),
               gates=gate, gate_further1_winter_wheat=g2, cells=res,
               seconds=dict(load=t_load, jobs=t_jobs, total=time.time() - t_start, per_job={f"{c}.{v}": R[(c, v)]["seconds"] for c, v in R},
                            cores=FULL_CORES))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "duration_robustness.json"), "w") as f:
        json.dump(B.jsonable(out), f, indent=1)
    rows_csv = ["crop,variant,interval,held,mean,ci_lo,ci_hi,n,side,changes_finding_1,descriptor_moves"]
    for c in B.CROPS:
        for nm, s in res[c].items():
            rows_csv.append(",".join(str(x) for x in (c, nm, f'"{s["interval"]}"', s["held"], s["mean"], s["ci"][0], s["ci"][1], s["n"],
                                                      s.get("side", ""), s.get("changes_finding_1", ""), s.get("descriptor_moves", ""))))
    open(os.path.join(OUT, "duration_robustness_table.csv"), "w").write("\n".join(rows_csv) + "\n")
    B.log(f"done ({time.time() - t_start:.0f}s)")

if __name__ == "__main__":
    main()
