
"""The ESMI at 9 and 12 months: the 0-7 cm county index and evaluation months rebuilt and shown to reproduce the 1-, 3- and 6-month panel, planting months and the statistics extended to the longer time scales; then the 7-28, 28-100 and 0-28 cm layers at 9 and 12 months, the 0-28 cm layer built by equation 1 from the ERA5-Land soil water (deep_build) and every layer compared with its 1-, 3- and 6-month values of record (deep).
Stages, in order: pins, stage, clip, regress, regress_planted, calendar, extend, deep_build, deep, manifest.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import sys, json, time, hashlib, shutil, signal
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import county_panel as BP
import county_statistics as BS

NEW = (9, 12)
ALLW = (1, 3, 6, 9, 12)
INDEX = "esmi"
IDX = (INDEX,)
assert INDEX == BS.INDEX == BP.INDEX
PEAK_TIE = 1e-12
PEAK_SET = 0.95
EXPECT_LOST = {9: 8, 12: 11}
PLANT_MAD, PLANT_ROLL_T, PLANT_AUG = 0.02, 1, 0.5
FROZEN = {"county_panel.py": PIN("1b94a396f190a2f2774b92c451627f8eeddf5839da267cb8e62871adf05567b2"),
          "county_statistics.py": PIN("bf216a4b6cf2e5a5218294fc57c4cd0cac45ca77ad6f297e607a49bb25e24b8e")}
RES = os.path.join(HERE, "..", "results")
PINNED = {"panel/crop_month_by_county.csv": PIN("96d110b3dd947f0853d75795865ed194a3ee87969ce5d5eb20f44c6aea348a82"),
          "panel/county_set.csv": PIN("f6bae1831d3115ef64b9ed6a73d2e0377fb17ab6d0666243dbd25d8927cd231b"),
          "panel/county_cell_weights.npz": PIN("a407af2db9a2068e2c7090e0adc628d2c93bd3fe60e898be15a723f9b716dcf3"),
          "statistics/coupling_per_county.csv.gz": PIN("b03216a56bc7f46d366cec32f507cf96c301e18d16055181f32afc2a77d70a1c")}
OUT = os.path.join(RES, "long_time_scales")
NAS_LONG_SCALES = os.environ.get("CH1_LONG_SCALES_DIR", WORK + "/long_time_scales")

LANE = os.environ.get("CH1_LONG_SCALES_LANE", WORK + "/scratch/long_time_scales")
SCR = os.path.join(LANE, "work")
DATA = os.path.join(LANE, "data")
BS.DATA = DATA
LEDGER = os.path.join(RES, "values.json")
NAS_ALARM = 120
NW = os.cpu_count() or 1
NCELL, NT = BP.NCELL, BP.NT

def log(m):
    os.write(2, (time.strftime("%H:%M:%S ") + str(m) + "\n").encode())

def sha(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()

class NasTimeout(Exception):
    pass

def _alarm(signum, frame):
    raise NasTimeout("work folder step exceeded 120 s")

def nas_step(fn, *a):
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(NAS_ALARM)
    try:
        return fn(*a)
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)

def save(obj, name):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o)))
    return p

def jload(name):
    return json.load(open(os.path.join(OUT, name)))

def stage_pins(name="pins.json"):
    got = {k: sha(os.path.join(HERE, k)) for k in FROZEN}
    pin = {k: sha(os.path.join(RES, k)) for k in PINNED}
    out = dict(frozen_code={k: dict(sha256=v, equal=v == FROZEN[k]) for k, v in got.items()},
               inputs={k: dict(sha256=v, equal=v == PINNED[k]) for k, v in pin.items()},
               ledger_sha256=sha(LEDGER), ledger_keys=len(json.load(open(LEDGER))))
    out["pass"] = all(v["equal"] for v in out["frozen_code"].values()) and all(v["equal"] for v in out["inputs"].values())
    save(out, name); log(json.dumps(dict(pins_pass=out["pass"], ledger=out["ledger_sha256"][:12], keys=out["ledger_keys"])))
    if not out["pass"]:
        sys.exit("a pinned hash changed: the run stops")
    return out

def load_local(name):
    import netCDF4
    with netCDF4.Dataset(os.path.join(DATA, grid_name(name))) as d:
        assert np.abs(d["lat"][:] - BP.LAT).max() < 1e-6 and np.abs(d["lon"][:] - BP.LON).max() < 1e-6
        a = np.ma.filled(d["index"][:].astype(np.float32), np.nan)
    assert a.shape == (NT, BP.NROW, BP.NCOL), a.shape
    return a.reshape(NT, NCELL)

def lost_1950(Z):
    return int((~np.isfinite(Z[:12]).any(1)).sum())

def county_machinery():
    import pandas as pd
    A, z = BP.load_weights()
    F = np.load(os.path.join(DATA, "cropfrac_0p1_1950_2021.npz"))["frac"]
    panel = BS.load_panel()
    rowpos = {f: i for i, f in enumerate(z["fips"])}
    mach = {}
    cols = ["Yield", "yield_anomaly", "eval_month"] + [f"{m}_swvl1_m{w:02d}__eval" for m in IDX for w in (1, 3, 6)]
    for ci, c in enumerate(BS.CROPS):
        fips, st, Ar = BS.crop_arrays(panel, c, cols)
        Ac = A[[rowpos[f] for f in fips]]
        Ws = [Ac.multiply(F[ci, j][None, :]).tocsr() for j in range(len(BS.YEARS))]
        evm = BS.panel_eval(panel, c, fips)
        mach[c] = dict(fips=fips, st=st, A=Ar, W=Ws, evm=evm)
    return panel, mach

def county_series(X, W, evm):
    C = W[0].shape[0]
    V = np.full((C, len(BS.YEARS)), np.nan, np.float32)
    rows = np.arange(C); mi = evm.astype(int) - 1
    for j, yr in enumerate(BS.YEARS):
        t0 = (yr - 1950) * 12
        Xy = X[t0:t0 + 12].T
        fin = np.isfinite(Xy)
        num = W[j] @ np.where(fin, Xy, 0).astype(np.float64)
        den = W[j] @ fin.astype(np.float64)
        v = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan).astype(np.float32)
        V[:, j] = v[rows, mi]
    return V

def coupling_family(X, Y, M):
    r, n, p, rho = BS.family_stats(X, Y)
    sig = BS.bh(p)
    b = BS.boot_mean(r, M)
    f = np.isfinite(r)
    s = dict(n_counties=int(f.sum()), mean_r=float(np.mean(r[f])), mean_r_ci=BS.ci(b), median_r=float(np.median(r[f])),
             share_neg=float(100 * (r[f] < 0).mean()), mean_rho=float(np.nanmean(rho[f])),
             fdr_share=float(100 * sig[f].mean()), uncorrected_share=float(100 * (p[f] < 0.05).mean()),
             mean_r2=float(np.mean(r[f] ** 2)), n_joint_min=int(n[f].min()), n_below_40=int((n[f] < 40).sum()))
    return s, dict(r=r, n=n, p=p, rho=rho, sig=sig, boot=b)

def cv_family(Yld, X, M):
    r2b, rb = BS.cv_simple(Yld, X, "block"); r2l, rl = BS.cv_simple(Yld, X, "loyo")
    s = dict(cvr2_block=float(np.nanmean(r2b)), cvr2_block_ci=BS.ci(BS.boot_mean(r2b, M)), cvr2_loyo=float(np.nanmean(r2l)),
             cvr_block=float(np.nanmean(rb)), share_positive=float(100 * (r2b[np.isfinite(r2b)] > 0).mean()), n=int(np.isfinite(r2b).sum()))
    return s, dict(r2b=r2b, r2l=r2l, rb=rb)

CPL_FIELDS = ("mean_r", "mean_r_ci", "median_r", "share_neg", "mean_rho", "mean_r2", "fdr_share", "uncorrected_share")
CV_FIELDS = {"cvr2_block": "cvr2_block", "cvr2_block.ci": "cvr2_block_ci", "cvr2_loyo": "cvr2_loyo", "cvr_block": "cvr_block",
             "share_positive": "share_positive"}

def close(a, b, tol=BS.INDEP_TOL):
    if isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return abs(float(a) - float(b)) <= tol

def stage_regress(plant=False):
    import pandas as pd
    panel, mach = county_machinery()
    led = json.load(open(LEDGER))
    summ = pd.read_csv(os.path.join(RES, "statistics", "coupling_summary.csv")).set_index(["method", "crop", "layer", "ts", "month"])
    U, cnt = BS.state_draws([set(mach[c]["st"]) for c in BS.CROPS])
    ser, cpl, cvc = {}, {}, {}
    for m in IDX:
        for w in (1, 3, 6):
            X = load_local(f"{m}_swvl1_m{w:02d}")
            for c in BS.CROPS:
                mc = mach[c]
                V = county_series(X, mc["W"], mc["evm"])
                P = mc["A"][f"{m}_swvl1_m{w:02d}__eval"]
                row = np.isfinite(mc["A"]["Yield"])
                same = (np.isfinite(V) == np.isfinite(P)) & (np.where(np.isfinite(V), V, 0) == np.where(np.isfinite(P), P, 0))
                ser[f"{m}.{c}.m{w:02d}"] = dict(exact=bool(same[row].all()), n_diff=int((~same[row]).sum()), n_cells=int(row.sum()),
                                               n_outside_panel_rows=int((~row).sum()))
                Y = mc["A"]["yield_anomaly"].copy(); Yld = mc["A"]["Yield"].copy()
                if plant and c == "corn":
                    Y[0] = Y[0][::-1].copy(); Yld[0] = Yld[0][::-1].copy()
                M = BS.mult(U, cnt, mc["st"])
                s, _ = coupling_family(V.astype(np.float64), Y, M)
                q, _ = cv_family(Yld, V.astype(np.float64), M)
                b = f"{m}.{c}.l0_7.m{w:02d}.eval"
                cpl[b] = {}
                for f in CPL_FIELDS:
                    lk = led.get(f"coupling.{b}.{f}")
                    ref = lk["value"] if lk else float(summ.loc[(m, c, "swvl1", f"m{w:02d}", "eval"), f])
                    cpl[b][f] = dict(mine=s[f], ref=ref, ref_source="values.json" if lk else "statistics/coupling_summary.csv", equal=close(s[f], ref))
                cvc[b] = {f: dict(mine=q[g], ledger=led[f"cv.{b}.{f}"]["value"], equal=close(q[g], led[f"cv.{b}.{f}"]["value"])) for f, g in CV_FIELDS.items()}
            del X
            log(f"regress {m} m{w:02d}")
    n_cmp = sum(len(v) for v in cpl.values()) + sum(len(v) for v in cvc.values())
    n_eq = sum(x["equal"] for v in cpl.values() for x in v.values()) + sum(x["equal"] for v in cvc.values() for x in v.values())
    out = dict(planted=plant, series=ser, coupling=cpl, cv=cvc, n_compared=n_cmp, n_equal=n_eq,
               series_all_exact=all(v["exact"] for v in ser.values()))
    out["pass_"] = bool(out["series_all_exact"] and n_eq == n_cmp)
    save(out, "regression_planted.json" if plant else "regression.json")
    log(f"regress planted={plant}: {n_eq}/{n_cmp} equal, series exact {out['series_all_exact']}")
    return out

def ggcmi_day(gc, field):
    import xarray as xr
    d = nas_step(lambda: xr.open_dataset(BP.GGCMI.format(c=gc, irr="noirr"), decode_times=False).load())
    g = dict(lat=d.lat.values, lon=d.lon.values, v=d[field].values.astype(np.float64))
    d.close()
    return g

def county_day(cs_fips, c, ci, g, pieces, A, Fm, fips_all, cen_lat, cen_lon, offset=0):
    pc, pr, pj, pf = pieces
    Acsr = A.tocsr()
    rowpos = {f: i for i, f in enumerate(fips_all)}
    day = np.where(np.isfinite(g["v"]), ((g["v"] - offset - 1) % 365) + 1, np.nan) if offset else g["v"]
    out = {}
    for f in cs_fips:
        k = rowpos[f]
        lo, hi = Acsr.indptr[k], Acsr.indptr[k + 1]
        cellk, ak = Acsr.indices[lo:hi], Acsr.data[lo:hi]
        wcell = dict(zip(cellk, ak * Fm[ci, cellk]))
        mm = np.isin(pc, cellk)
        pw = np.array([wcell[q] for q in pc[mm]]) * pf[mm]
        ad = day[pr[mm], pj[mm]]
        ok = np.isfinite(ad) & (pw > 0)
        if pw.sum() <= 0:
            v = np.nan
        elif ok.any():
            v = BP.wmedian(ad[ok], pw[ok])
        else:
            v = np.nan
            vi, vj = np.nonzero(np.isfinite(day))
            dd = np.hypot(g["lat"][vi] - cen_lat[k], g["lon"][vj] - cen_lon[k])
            if len(dd) and dd.min() <= BP.NEAREST_MAX_DEG:
                q = int(np.argmin(dd)); v = day[vi[q], vj[q]]
        out[int(f)] = v
    return out

def stage_calendar():
    import pandas as pd
    A, z = BP.load_weights()
    F = np.load(os.path.join(DATA, "cropfrac_0p1_1950_2021.npz"))["frac"]
    Fm = F.mean(1)
    cmc = pd.read_csv(os.path.join(RES, "panel", "crop_month_by_county.csv"))
    rows, ctrl, pieces = [], {}, None
    for ci, (c, (_, gc, _)) in enumerate(BP.CROPS.items()):
        gm = ggcmi_day(gc, "maturity_day"); gp = ggcmi_day(gc, "planting_day")
        if pieces is None:
            pieces = BP.county_pieces(gm)
        q = cmc[cmc.crop == c].set_index("FIPS")
        fl = q.index.values
        anc = county_day(fl, c, ci, gm, pieces, A, Fm, z["fips"], z["cen_lat"], z["cen_lon"], offset=BP.ANCHOR_OFFSET_DAYS)
        pla = county_day(fl, c, ci, gp, pieces, A, Fm, z["fips"], z["cen_lat"], z["cen_lon"])
        a_mine = np.array([anc[f] for f in fl]); a_ref = q.anchor_day_noirr.values
        ctrl[c] = dict(n=len(fl), anchor_day_equal=int(np.sum(a_mine == a_ref)), anchor_day_max_abs=float(np.nanmax(np.abs(a_mine - a_ref))),
                       eval_month_equal=int(np.sum(BP.month_of_doy(np.nan_to_num(a_mine, nan=1)) == q.eval_month.values)))
        for f in fl:
            pd_ = pla[f]
            pm = int(BP.month_of_doy(pd_)) if np.isfinite(pd_) else np.nan
            em = int(q.loc[f, "eval_month"])
            L = ((em - pm) % 12) + 1 if np.isfinite(pm) else np.nan
            rows.append(dict(crop=c, FIPS=int(f), planting_day=pd_, planting_month=pm, eval_month=em, season_months=L))
        log(f"calendar {c}: {ctrl[c]}")
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "planting_month_by_county.csv"), index=False)
    out = dict(control_anchor_day=ctrl, control_pass=all(v["anchor_day_equal"] == v["n"] for v in ctrl.values()),
               n_missing_planting={c: int(df[df.crop == c].planting_month.isna().sum()) for c in BP.CROPS})
    save(out, "calendar.json")
    return out

def peak(mean_by_w):
    m = np.nanmax(mean_by_w, 0)
    return np.argmax(mean_by_w >= m - PEAK_TIE, 0)

def peak_set95(freq):
    order = sorted(range(len(ALLW)), key=lambda i: (-freq[i], ALLW[i]))
    s, out = 0.0, []
    for i in order:
        out.append(ALLW[i]); s += freq[i]
        if s >= PEAK_SET - 1e-12:
            break
    return sorted(out)

def wlab(w):
    return f"m{w:02d}"

def stage_extend():
    import pandas as pd

    use = {f"{INDEX}_swvl1_m{w:02d}": "use (method gate GATE_RESULT.json)" for w in NEW}
    disp = None
    keep_idx = [INDEX]
    assert jload("regression.json")["pass_"] and not jload("regression_planted.json")["pass_"], "regression control not passed"
    assert jload("calendar.json")["control_pass"], "calendar positive control not passed"
    if disp is not None:
        assert jload("depart_failing_cells.json")["pass_"], "failing-cell control not passed"
    panel, mach = county_machinery()
    led = json.load(open(LEDGER))
    U, cnt = BS.state_draws([set(mach[c]["st"]) for c in BS.CROPS])
    series = {}
    for m in IDX:
        for w in ALLW:
            if m not in keep_idx and w in NEW:
                continue
            X = load_local(f"{m}_swvl1_m{w:02d}")
            for c in BS.CROPS:
                V = county_series(X, mach[c]["W"], mach[c]["evm"]).astype(np.float64)
                if w in (1, 3, 6):
                    row = np.isfinite(mach[c]["A"]["Yield"])
                    assert np.array_equal(V[row], mach[c]["A"][f"{m}_swvl1_m{w:02d}__eval"][row], equal_nan=True)
                series[(m, w, c)] = V
            del X
            log(f"series {m} m{w:02d}")
    KM = {}

    def kept(m, w, c):
        return KM.get((m, w, c), np.ones(len(mach[c]["fips"]), bool))
    res = dict(kept_indices=keep_idx, use=use, disposition=disp, coupling={}, cv={}, cvdiff={}, region={}, state={}, curve={},
               preplant={}, months_lost={}, draws_reproduce_ledger={}, union_bh={})
    sens = dict(rule=": counties touching a failing cell of the index-window removed; curve on the union of m09 and m12",
                removed={}, coupling={}, cv={}, cvdiff={}, region={}, state={}, curve={})
    pcrows, cvrows, cache_r, cache_boot, cache_r2 = [], [], {}, {}, {}
    for c in BS.CROPS:
        mc = mach[c]; M = BS.mult(U, cnt, mc["st"]); Y = mc["A"]["yield_anomaly"]; Yld = mc["A"]["Yield"]
        for m in keep_idx:
            for w in ALLW:
                X = series[(m, w, c)]
                s, d = coupling_family(X, Y, M)
                q, e = cv_family(Yld, X, M)
                cache_r[(m, w, c)] = d["r"]; cache_boot[(m, w, c)] = d["boot"]; cache_r2[(m, w, c)] = e["r2b"]
                if w in NEW:
                    res["coupling"][f"{m}.{c}.l0_7.{wlab(w)}.eval"] = s
                    res["cv"][f"{m}.{c}.l0_7.{wlab(w)}.eval"] = q
                    pcrows.append(pd.DataFrame(dict(crop=c, FIPS=mc["fips"], series=f"{m}_swvl1_{wlab(w)}", month="eval", r=d["r"], n=d["n"],
                                                    p=d["p"], rho=d["rho"], bh_sig=d["sig"], depart_touch=~kept(m, w, c))))
                    cvrows.append(pd.DataFrame(dict(crop=c, FIPS=mc["fips"], series=f"{m}_swvl1_{wlab(w)}", cvr2_block=e["r2b"],
                                                    cvr2_loyo=e["r2l"], cvr_block=e["rb"], depart_touch=~kept(m, w, c))))
                    k = kept(m, w, c)
                    sens["coupling"][f"{m}.{c}.l0_7.{wlab(w)}.eval"] = coupling_family(X[k], Y[k], M[:, k])[0]
                    sens["cv"][f"{m}.{c}.l0_7.{wlab(w)}.eval"] = cv_family(Yld[k], X[k], M[:, k])[0]
                    sens["removed"][f"{m}.{c}.{wlab(w)}"] = int((~k).sum())
                else:
                    lk = led[f"coupling.{m}.{c}.l0_7.{wlab(w)}.eval.mean_r_ci"]["value"]
                    res["draws_reproduce_ledger"][f"{m}.{c}.{wlab(w)}"] = bool(s["mean_r_ci"] == lk)
            sens["removed"][f"{m}.{c}.curve"] = int((~(kept(m, 9, c) & kept(m, 12, c))).sum())

            ps = [pcrows[-2].p.to_numpy(), pcrows[-1].p.to_numpy()]
            u = BS.bh(np.concatenate(ps)); n0 = len(ps[0])
            pcrows[-2]["bh_sig_union_9_12"] = u[:n0]; pcrows[-1]["bh_sig_union_9_12"] = u[n0:]
            f9, f12 = np.isfinite(ps[0]), np.isfinite(ps[1])
            res["union_bh"][f"{m}.{c}"] = dict(m09_share=float(100 * u[:n0][f9].mean()), m12_share=float(100 * u[n0:][f12].mean()))

        for a, b in ((9, 6), (12, 9)):
            dd = cache_r2[(INDEX, a, c)] - cache_r2[(INDEX, b, c)]
            res["cvdiff"][f"{c}.l0_7.{wlab(a)}_minus_{wlab(b)}"] = dict(mean=float(np.nanmean(dd)), ci=BS.ci(BS.boot_mean(dd, M)))
            k = kept(INDEX, a, c) & kept(INDEX, b, c)
            sens["cvdiff"][f"{c}.l0_7.{wlab(a)}_minus_{wlab(b)}"] = dict(mean=float(np.nanmean(dd[k])), ci=BS.ci(BS.boot_mean(dd[k], M[:, k])))
        log(f"stats {c}")
    pc = pd.concat(pcrows, ignore_index=True)
    pc.to_csv(os.path.join(OUT, "coupling_per_county_tscale.csv.gz"), index=False, compression="gzip")
    pd.concat(cvrows, ignore_index=True).to_csv(os.path.join(OUT, "cv_per_county_tscale.csv.gz"), index=False, compression="gzip")

    slug = {"Corn Belt": "corn_belt", "Gt Plains": "gt_plains", "Delta/SE": "delta_se", "Eastern": "eastern", "West": "west"}
    region_of = {s: k for k, v in BS.REGIONS.items() for s in v}
    old = pd.read_csv(os.path.join(RES, "statistics", "coupling_per_county.csv.gz"))
    old = old[(old.month == "eval") & old.series.isin([f"{INDEX}_swvl1_m0{w}" for w in (1, 3, 6)])]
    cells = sorted(k for k in led if k.startswith("region.") and k.endswith(".cvr2_block"))
    reg_ctrl = {}
    for k in cells:
        _, c, s, _ = k.split(".")
        rg = [n for n, v in slug.items() if v == s][0]
        mc = mach[c]; reg = np.array([region_of.get(int(x)) for x in mc["st"]])
        for w in ALLW:
            r2 = cache_r2[(INDEX, w, c)]; rr = cache_r[(INDEX, w, c)]
            mm2 = (reg == rg) & np.isfinite(r2); mmr = (reg == rg) & np.isfinite(rr)
            if w in NEW:
                res["region"][f"{c}.{s}.{wlab(w)}.cvr2_block"] = (float(r2[mm2].mean()), int(mm2.sum()))
                res["region"][f"{c}.{s}.{wlab(w)}.mean_r"] = (float(rr[mmr].mean()), int(mmr.sum()))
                kk = kept(INDEX, w, c)
                sens["region"][f"{c}.{s}.{wlab(w)}.cvr2_block"] = (float(r2[mm2 & kk].mean()), int((mm2 & kk).sum()))
                sens["region"][f"{c}.{s}.{wlab(w)}.mean_r"] = (float(rr[mmr & kk].mean()), int((mmr & kk).sum()))
            else:
                o = old[(old.crop == c) & (old.series == f"{INDEX}_swvl1_{wlab(w)}")]
                o = o[o.FIPS.map(lambda f: region_of.get(int(f) // 1000)) == rg]
                v = float(o.r.dropna().mean())
                res["region"][f"{c}.{s}.{wlab(w)}.mean_r"] = (v, int(o.r.notna().sum()))
                reg_ctrl[f"{c}.{s}.{wlab(w)}.mean_r"] = abs(v - float(rr[mmr].mean())) <= BS.INDEP_TOL
                if w == 3:
                    reg_ctrl[f"{c}.{s}.m03.cvr2_block"] = abs(float(r2[mm2].mean()) - led[k]["value"]) <= BS.INDEP_TOL
    res["region_controls"] = dict(n=len(reg_ctrl), all_equal=all(reg_ctrl.values()), failed=[k for k, v in reg_ctrl.items() if not v])

    rows = []
    for c in BS.CROPS:
        for w in ALLW:
            rows.append(pd.DataFrame(dict(crop=c, FIPS=mach[c]["fips"], st=mach[c]["st"], ts=wlab(w), r=cache_r[(INDEX, w, c)])))
    sr = pd.concat(rows)
    w136 = sr[sr.ts.isin(["m01", "m03", "m06"]) & np.isfinite(sr.r)].pivot_table(index=["crop", "FIPS", "st"], columns="ts", values="r").reset_index()
    ncs = w136.groupby(["crop", "st"]).size(); keepcs = set(ncs[ncs >= 40].index)
    wide = sr.pivot_table(index=["crop", "FIPS", "st"], columns="ts", values="r").reset_index()
    wide = wide[wide.set_index(["crop", "FIPS", "st"]).index.isin(w136.set_index(["crop", "FIPS", "st"]).index)]
    wide0 = wide.copy()
    wide = wide[[(a, b) in keepcs for a, b in zip(wide.crop, wide.st)]]
    cm = wide.groupby(["crop", "st"])[[wlab(w) for w in ALLW]].mean()
    st_ctrl = {}
    for st, g in cm.groupby(level="st"):
        ncrop = len(g)
        for w in ALLW:
            v = float(g[wlab(w)].mean())
            if w in NEW:
                res["state"][f"{st:02d}.{wlab(w)}.mean_r"] = (v, ncrop)
            else:
                lk = led.get(f"fig3.state.{st:02d}.{wlab(w)}.mean_r")
                st_ctrl[f"{st:02d}.{wlab(w)}"] = bool(lk is not None and abs(v - lk["value"]) <= BS.INDEP_TOL)
    res["state_controls"] = dict(n=len(st_ctrl), all_equal=all(st_ctrl.values()), n_states=len(cm.index.get_level_values("st").unique()),
                                 ledger_states=len({k.split(".")[2] for k in led if k.startswith("fig3.state.") and k.endswith(".m01.mean_r")}))
    for w in NEW:
        kp = {(c, int(f)) for c in BS.CROPS for f in mach[c]["fips"][kept(INDEX, w, c)]}
        w136k = w136[[(a, int(b)) in kp for a, b in zip(w136.crop, w136.FIPS)]]
        nk = w136k.groupby(["crop", "st"]).size(); kcs = set(nk[nk >= 40].index)
        wk = wide0[[(a, int(b)) in kp and (a, s_) in kcs for a, b, s_ in zip(wide0.crop, wide0.FIPS, wide0.st)]]
        cmk = wk.groupby(["crop", "st"])[wlab(w)].mean()
        for st, g in cmk.groupby(level="st"):
            sens["state"][f"{st:02d}.{wlab(w)}.mean_r"] = (float(g.mean()), int(len(g)))

    def curve(m, c, k):
        mc = mach[c]; M = BS.mult(U, cnt, mc["st"])[:, k]
        means = np.array([float(np.mean(cache_r[(m, w, c)][k][np.isfinite(cache_r[(m, w, c)][k])])) for w in ALLW])
        B = np.stack([BS.boot_mean(cache_r[(m, w, c)][k], M) for w in ALLW])
        ok = np.isfinite(B).all(0)
        k0 = int(peak(means)); kb = peak(B[:, ok])
        freq = [float((kb == i).mean()) for i in range(len(ALLW))]
        pset = peak_set95(freq)
        adj = [i for i in (k0 - 1, k0 + 1) if 0 <= i < len(ALLW)]
        K = len(adj); lo, hi = 100 * 0.05 / K / 2, 100 * (1 - 0.05 / K / 2)
        diffs = {}
        for i in adj:
            d = B[k0, ok] - B[i, ok]
            diffs[wlab(ALLW[i])] = dict(mean=float(means[k0] - means[i]), ci=[float(np.percentile(d, lo)), float(np.percentile(d, hi))])

        Y = mc["A"]["yield_anomaly"][k]
        common = np.isfinite(Y) & np.all([np.isfinite(series[(m, w, c)][k]) for w in ALLW], 0)
        cy = []
        for w in ALLW:
            Xc = np.where(common, series[(m, w, c)][k], np.nan)
            r, n, p, rho = BS.family_stats(Xc, np.where(common, Y, np.nan))
            cy.append(float(np.mean(r[np.isfinite(r)])))
        kc = int(peak(np.array(cy)))
        ci_k = BS.ci(B[k0])
        neg = [wlab(ALLW[i]) for i in range(len(ALLW)) if BS.ci(B[i])[1] is not None and BS.ci(B[i])[1] < 0]
        if not (ci_k[0] > 0):
            reading = dict(branch=1, label="coupling not distinguished from zero", negative_windows=neg)
        elif all(v["ci"][0] > 0 for v in diffs.values()) and kc == k0:
            if ALLW[k0] in (3, 6, 9):
                reading = dict(branch=2, label="peak", window=wlab(ALLW[k0]))
            else:
                reading = dict(branch=3, label="highest at the shortest window tested" if ALLW[k0] == 1 else "highest at the longest window tested",
                               window=wlab(ALLW[k0]))
        else:
            reading = dict(branch=4, label="plateau", over_windows=[wlab(w) for w in pset],
                           why=dict(adjacent_interval_includes_zero=[k_ for k_, v in diffs.items() if not v["ci"][0] > 0],
                                    common_years_peak_differs=bool(kc != k0)))
        return dict(mean_r={wlab(w): float(v) for w, v in zip(ALLW, means)},
                    mean_r_ci={wlab(w): BS.ci(B[i]) for i, w in enumerate(ALLW)},
                    peak_window=wlab(ALLW[k0]), peak_freq={wlab(w): f for w, f in zip(ALLW, freq)},
                    peak_set95=[wlab(w) for w in pset], diff_vs=diffs, bonferroni_K=K, percentiles=[lo, hi],
                    common_years={wlab(w): v for w, v in zip(ALLW, cy)}, common_years_peak_window=wlab(ALLW[kc]),
                    common_years_county_years_lost=int((np.isfinite(Y) & np.isfinite(series[(m, 1, c)][k]) & ~common).sum()),
                    n_counties=int(k.sum()), n_draws_used=int(ok.sum()), reading=reading)
    for m in keep_idx:
        for c in BS.CROPS:
            allk = np.ones(len(mach[c]["fips"]), bool)
            res["curve"][f"{m}.{c}"] = cv_ = curve(m, c, allk)
            assert all(np.allclose(BS.boot_mean(cache_r[(m, w, c)], BS.mult(U, cnt, mach[c]["st"])), cache_boot[(m, w, c)], equal_nan=True)
                       for w in ALLW)
            sens["curve"][f"{m}.{c}"] = sv = curve(m, c, kept(m, 9, c) & kept(m, 12, c))
            log(f"curve {m} {c}: peak {cv_['peak_window']} reading {cv_['reading']['label']}; sensitivity {sv['peak_window']} {sv['reading']['label']}")

    cal = pd.read_csv(os.path.join(OUT, "planting_month_by_county.csv"))
    for c in BS.CROPS:
        q = cal[(cal.crop == c) & cal.season_months.notna()]
        L = q.season_months.to_numpy(float)
        for w in ALLW:
            reach = np.maximum(0, w - L)
            res["preplant"][f"{c}.{wlab(w)}"] = dict(share_counties=float(100 * (w > L).mean()), median_months=float(np.median(reach)),
                                                     reaches=bool(np.median(reach) > 0), n=int(len(L)))
        res["preplant"][f"{c}.season_months"] = dict(median=float(np.median(L)), p10=float(np.percentile(L, 10)), p90=float(np.percentile(L, 90)))

    for m in keep_idx:
        for w in NEW:
            Z = load_local(f"{m}_swvl1_m{w:02d}")
            lost = lost_1950(Z); del Z
            drop = sum(int((np.isfinite(mach[c]["A"]["Yield"][:, 0]) & np.isfinite(series[(m, 1, c)][:, 0])
                            & ~np.isfinite(series[(m, w, c)][:, 0])).sum()) for c in BS.CROPS)
            res["months_lost"][f"{m}.{wlab(w)}"] = dict(months=lost, county_crop_eval_1950_dropped=drop)
    res["state_controls"]["pass"] = res["state_controls"]["all_equal"] and res["state_controls"]["n_states"] == res["state_controls"]["ledger_states"]
    res["draws_all_reproduce"] = all(res["draws_reproduce_ledger"].values())

    def dif(a, b):
        if isinstance(a, (list, tuple)):
            return [None if x is None or y is None else float(x) - float(y) for x, y in zip(a, b)]
        return float(a) - float(b)

    def amax(vals):
        f = [abs(v) for x in vals for v in (x if isinstance(x, list) else [x]) if v is not None and np.isfinite(v)]
        return float(max(f)) if f else 0.0
    D = {}
    D["coupling"] = {k: {f: dif(sens["coupling"][k][f], res["coupling"][k][f]) for f in CPL_FIELDS} for k in res["coupling"]}
    D["cv"] = {k: {f: dif(sens["cv"][k][g], res["cv"][k][g]) for f, g in CV_FIELDS.items()} for k in res["cv"]}
    D["cvdiff"] = {k: dict(mean=dif(sens["cvdiff"][k]["mean"], v["mean"]), ci=dif(sens["cvdiff"][k]["ci"], v["ci"])) for k, v in res["cvdiff"].items()}
    D["region"] = {k: dif(sens["region"][k][0], v[0]) for k, v in res["region"].items() if k in sens["region"]}
    D["state"] = {k: dif(sens["state"][k][0], v[0]) for k, v in res["state"].items() if k in sens["state"]}
    D["state_missing_in_sensitivity"] = sorted(set(res["state"]) - set(sens["state"]))
    D["curve_mean_r"] = {k: {w: dif(sens["curve"][k]["mean_r"][w], v["mean_r"][w]) for w in v["mean_r"]} for k, v in res["curve"].items()}
    D["curve_reading_changed"] = {k: dict(full=[v["peak_window"], v["reading"]["branch"], v["peak_set95"]],
                                          sens=[sens["curve"][k]["peak_window"], sens["curve"][k]["reading"]["branch"], sens["curve"][k]["peak_set95"]])
                                  for k, v in res["curve"].items()
                                  if (v["peak_window"], v["reading"]["branch"], v["peak_set95"]) !=
                                  (sens["curve"][k]["peak_window"], sens["curve"][k]["reading"]["branch"], sens["curve"][k]["peak_set95"])}
    D["maxdiff"] = dict(coupling=amax([v for x in D["coupling"].values() for v in x.values()]),
                        cv=amax([v for x in D["cv"].values() for v in x.values()]),
                        cvdiff=amax([v for x in D["cvdiff"].values() for v in x.values()]),
                        region=amax(list(D["region"].values())), state=amax(list(D["state"].values())),
                        curve_mean_r=amax([v for x in D["curve_mean_r"].values() for v in x.values()]))
    sens["difference"] = D
    res["depart_sensitivity"] = sens
    save(res, "extend.json")
    log(json.dumps(dict(region_ctrl=res["region_controls"]["all_equal"], state_ctrl=res["state_controls"]["pass"], draws=res["draws_all_reproduce"],
                        maxdiff=D["maxdiff"], readings_changed=list(D["curve_reading_changed"]))))
    return res

def stage_manifest():
    files = sorted(f for f in os.listdir(OUT) if f != "MANIFEST.json" and os.path.isfile(os.path.join(OUT, f)))
    man = {f: dict(sha256=sha(os.path.join(OUT, f)), bytes=os.path.getsize(os.path.join(OUT, f))) for f in files}
    man["_code"] = {f: sha(os.path.join(HERE, f)) for f in ("long_time_scales.py", "check_timescales.py", "numbers_tscale.py")
                    if os.path.exists(os.path.join(HERE, f))}
    man["_nas"] = NAS_LONG_SCALES
    with open(os.path.join(OUT, "MANIFEST.json"), "w") as f:
        json.dump(man, f, indent=1)
    return man

INHOUSE = BP.INDEX_SOURCE == "esmi"

def grid_name(name):
    m, rest = name.split("_", 1)
    if not INHOUSE:
        return BP.clip_name(name)
    assert m == INDEX, name
    L, w = rest.split("_m")
    return BP.BOX.format(L=L, w=int(w))

def stage_files(pairs, name):
    os.makedirs(DATA, exist_ok=True)
    sums, out = {}, {}
    for folder, fn in pairs:
        if folder not in sums:
            sums[folder] = nas_step(lambda: dict(l.split()[::-1] for l in open(os.path.join(folder, "SHA256SUMS.txt")) if l.strip()))
        dst = os.path.join(DATA, fn)
        if not (os.path.exists(dst) and sha(dst) == sums[folder][fn]):
            nas_step(shutil.copyfile, os.path.join(folder, fn), dst)
        h = sha(dst); assert h == sums[folder][fn], f"{fn}: local copy differs from {folder}/SHA256SUMS.txt"
        out[fn] = dict(sha256=h, folder=folder); log(f"staged {fn}")
    save(out, name)
    return out

if INHOUSE:
    for _w in NEW:
        for _m in IDX:
            BP.SERIES[f"{_m}_swvl1_m{_w:02d}"] = ("box", grid_name(f"{_m}_swvl1_m{_w:02d}"), "index")

    def stage_stage():
        return stage_files([(BP.PANEL_OUT, "county_panel_r2.parquet"), (BP.NAS_OUT, "cropfrac_0p1_1950_2021.npz")]
                           + [(BP.INDEX_DIR, grid_name(f"{m}_swvl1_m{w:02d}")) for m in IDX for w in (1, 3, 6)], "staged_inputs.json")

    def stage_clip():
        return stage_files([(BP.INDEX_DIR, grid_name(f"{m}_swvl1_m{w:02d}")) for m in IDX for w in NEW], "clip_inhouse.json")

DEEP = {"swvl1": "l0_7", "swvl2": "l7_28", "l0028": "l0_28", "swvl3": "l28_100"}
NAS_DEEP = os.path.join(NAS_LONG_SCALES, "deep_912")
OWN0028 = "ESSMI_l0028_m{w:02d}_1950_2024_eq1_box.nc"
C3_MAX_ABS, C3_MIN_R = 1e-4, 0.99999

def _ei():
    import esmi_index as EI
    return EI

def build_0028(windows):
    import glob
    from concurrent.futures import ProcessPoolExecutor
    EI = _ei()
    files = sorted(glob.glob(os.path.join(SOURCE, "era5_land_soil_water", "*.nc")))
    ym, lat, lon, raw = EI.read_source(files, ["swvl1", "swvl2"])
    assert ym[0] == (1950, 1) and len(ym) >= NT, (ym[0], len(ym))
    R = np.array([int(np.argmin(np.abs(lat - a))) for a in BP.LAT]); C = np.array([int(np.argmin(np.abs(lon - b))) for b in BP.LON])
    assert np.abs(lat[R] - BP.LAT).max() < 1e-3 and np.abs(lon[C] - BP.LON).max() < 1e-3
    raw = [x[:NT][:, R][:, :, C] for x in raw]
    X = EI.monthly(raw, EI.L0028_W).reshape(NT, NCELL); del raw
    os.makedirs(SCR, exist_ok=True)
    tmp = os.path.join(SCR, "theta0028.npy"); np.save(tmp, X); del X
    yr = 1950 + np.arange(NT) // 12; calm = np.arange(NT) % 12; base = (yr >= EI.BASE_Y0) & (yr <= EI.BASE_Y1)
    Z = {k: np.full((NT, NCELL), np.nan, np.float32) for k in windows}
    jobs = [(tmp, c0, min(c0 + EI.CHUNK, NCELL), windows, calm, base) for c0 in range(0, NCELL, EI.CHUNK)]
    with ProcessPoolExecutor(NW) as ex:
        for c0, c1, res in ex.map(EI._chunk, jobs):
            for k, z in res.items():
                Z[k][:, c0:c1] = z
    os.remove(tmp)
    return Z

def write_box(Z, path, note):
    import netCDF4
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("time", NT); d.createDimension("lat", BP.NROW); d.createDimension("lon", BP.NCOL)
        d.createVariable("time", "i4", ("time",))[:] = np.arange(NT)
        d["time"].units = "months since 1950-01-01"
        d.createVariable("lat", "f8", ("lat",))[:] = BP.LAT
        d.createVariable("lon", "f8", ("lon",))[:] = BP.LON
        v = d.createVariable("index", "f4", ("time", "lat", "lon"), zlib=True, fill_value=np.float32(np.nan))
        v[:] = Z.reshape(NT, BP.NROW, BP.NCOL)
        d.note = note; d.builder = "code/long_time_scales.py deep_build"
        d.author = "the authors"

def stage_deep_build():
    Z = build_0028((3, 6, 9, 12))
    panel, mach = county_machinery()
    c3 = {}
    for c in BS.CROPS:
        mc = mach[c]; yrow = np.isfinite(mc["A"]["Yield"])
        _, _, A = BS.crop_arrays(panel, c, [f"{INDEX}_l0028_m{w:02d}__eval" for w in (3, 6)])
        for w in (3, 6):
            V = county_series(Z[w], mc["W"], mc["evm"]).astype(np.float64); P = A[f"{INDEX}_l0028_m{w:02d}__eval"]
            f = yrow & np.isfinite(V) & np.isfinite(P)
            c3[f"{c}.m{w:02d}"] = dict(max_abs=float(np.abs(V[f] - P[f]).max()), r=float(np.corrcoef(V[f], P[f])[0, 1]),
                                       finite_mismatch=int((np.isfinite(V[yrow]) != np.isfinite(P[yrow])).sum()), n=int(f.sum()))
    ok = all(v["max_abs"] <= C3_MAX_ABS and v["r"] >= C3_MIN_R and v["finite_mismatch"] == 0 for v in c3.values())
    files = {}
    if ok:
        os.makedirs(SCR, exist_ok=True)
        for w in NEW:
            name = OWN0028.format(w=w); local = os.path.join(SCR, name)
            write_box(Z[w], local, f"ESMI of the 0-28 cm layer (equation 1, 7 x swvl1 + 21 x swvl2 over 28, then the {w}-month mean, "
                                   "then the Sheather-Jones kernel on the logit per calendar month, 1991-2020; esmi_index.py) on the box")
            _, h = nas_step(BP.to_nas, local, name, NAS_DEEP)
            files[name] = dict(sha256=h, n_finite=int(np.isfinite(Z[w]).sum()), months_lost_1950=lost_1950(Z[w]))
            os.remove(local); log(f"deep_build {name} {h[:12]}")
    out = dict(C3=c3, C3_pass=ok, rule=dict(max_abs=C3_MAX_ABS, min_r=C3_MIN_R), files=files, nas=NAS_DEEP)
    save(out, "deep_build.json")
    log(f"deep_build: C3 {'pass' if ok else 'FAIL'}; files {list(files)}")
    if not ok:
        sys.exit("C3 failed: the equation-1 build does not reproduce the 0-28 cm file of record; no file written")
    return out

def stage_deep():
    import pandas as pd
    assert jload("deep_build.json")["C3_pass"], "C3 not passed"
    stage_files([(NAS_DEEP, OWN0028.format(w=w)) for w in NEW], "deep_staged.json")
    panel, mach = county_machinery()
    led = json.load(open(LEDGER))
    U, cnt = BS.state_draws([set(mach[c]["st"]) for c in BS.CROPS])
    S = {}
    for L in DEEP:
        for w in NEW:
            if L == "swvl1":
                X = load_local(f"{INDEX}_swvl1_m{w:02d}")
            elif L == "l0028":
                X = load_local_file(OWN0028.format(w=w))
            else:
                X = nas_step(BP.load_esmi, os.path.join(BP.ESMI_DIR, BP.ESMI_FILES[L].format(w=w)), BP.ESMI_VAR.format(w=w))
            for c in BS.CROPS:
                S[(L, w, c)] = county_series(X, mach[c]["W"], mach[c]["evm"]).astype(np.float64)
            del X; log(f"deep series {L} m{w:02d}")
    C26 = {}
    for L in ("swvl2", "swvl3"):
        X = nas_step(BP.load_esmi, os.path.join(BP.ESMI_DIR, BP.ESMI_FILES[L].format(w=6)), BP.ESMI_VAR.format(w=6))
        for c in BS.CROPS:
            C26[(L, c)] = county_series(X, mach[c]["W"], mach[c]["evm"]).astype(np.float64)
        del X
    ctl, rows, pcrows, cvrows = {}, {}, [], []
    pcols = [f"{INDEX}_{L}_m{w:02d}__eval" for L in DEEP for w in (1, 3, 6)]
    for c in BS.CROPS:
        mc = mach[c]; M = BS.mult(U, cnt, mc["st"]); Y = mc["A"]["yield_anomaly"]; Yld = mc["A"]["Yield"]
        fips, _, A = BS.crop_arrays(panel, c, pcols); assert (fips == mc["fips"]).all()
        yrow = np.isfinite(Yld)
        for L in ("swvl2", "swvl3"):
            ctl[f"C2a.{L}.m06.{c}"] = bool(np.array_equal(C26[(L, c)][yrow], A[f"{INDEX}_{L}_m06__eval"][yrow], equal_nan=True))
        r2 = {}
        for L, tag in DEEP.items():
            for w in ALLW:
                X = A[f"{INDEX}_{L}_m{w:02d}__eval"] if w <= 6 else S[(L, w, c)]
                s, d = coupling_family(X, Y, M); q, e = cv_family(Yld, X, M)
                r2[(L, w)] = e["r2b"]
                b = f"{INDEX}.{c}.{tag}.{wlab(w)}.eval"
                if w <= 6:
                    for f_, g in (("cvr2_block", "cvr2_block"), ("cvr2_block.ci", "cvr2_block_ci")):
                        ctl[f"C2b.cv.{b}.{f_}"] = bool(close(q[g], led[f"cv.{b}.{f_}"]["value"]))
                    if f"coupling.{b}.mean_r" in led:
                        ctl[f"C2b.coupling.{b}.mean_r"] = bool(close(s["mean_r"], led[f"coupling.{b}.mean_r"]["value"]))
                    continue
                if L == "swvl1":
                    for f_, g in (("cvr2_block", "cvr2_block"), ("cvr2_block.ci", "cvr2_block_ci")):
                        ctl[f"C1.tscale.cv.{b}.{f_}"] = bool(close(q[g], led[f"tscale.cv.{b}.{f_}"]["value"]))
                    ctl[f"C1.tscale.coupling.{b}.mean_r"] = bool(close(s["mean_r"], led[f"tscale.coupling.{b}.mean_r"]["value"]))
                    continue
                rows[f"coupling.{b}"] = s; rows[f"cv.{b}"] = q
                pcrows.append(pd.DataFrame(dict(crop=c, FIPS=mc["fips"], series=f"{INDEX}_{L}_{wlab(w)}", r=d["r"], n=d["n"], p=d["p"], bh_sig=d["sig"])))
                cvrows.append(pd.DataFrame(dict(crop=c, FIPS=mc["fips"], series=f"{INDEX}_{L}_{wlab(w)}", cvr2_block=e["r2b"])))
        for L, tag in DEEP.items():
            for a, b_ in ((6, 3), (9, 6), (12, 9)):
                dd = r2[(L, a)] - r2[(L, b_)]; f = np.isfinite(dd)
                v = dict(mean=float(np.nanmean(dd)), ci=BS.ci(BS.boot_mean(dd, M)), share_decline=float(100 * (dd[f] < 0).mean()), n=int(f.sum()))
                k = f"{c}.{tag}.{wlab(a)}_minus_{wlab(b_)}"
                if (a, b_) == (6, 3):
                    lk = f"cvdiff.{c}.{tag}.m6_minus_m3.eval.cvr2_block"
                    ctl[f"C2b.{lk}"] = bool(close(v["mean"], led[lk + ".mean"]["value"]) and close(v["ci"], led[lk + ".ci"]["value"]))
                    rows[f"cvdiff.{k}"] = v
                elif L == "swvl1":
                    lk = f"tscale.cvdiff.{c}.l0_7.{wlab(a)}_minus_{wlab(b_)}.eval.cvr2_block"
                    ctl[f"C1.{lk}"] = bool(close(v["mean"], led[lk + ".mean"]["value"]) and close(v["ci"], led[lk + ".ci"]["value"]))
                    rows[f"cvdiff.{k}"] = v
                else:
                    rows[f"cvdiff.{k}"] = v
        if c == "corn":
            X = A[f"{INDEX}_swvl3_m06__eval"].copy(); i = int(np.argmax(np.isfinite(X).sum(1))); X[i] = np.roll(X[i], 1)
            q, _ = cv_family(Yld, X, M)
            ctl["C4.plant_breaks"] = not close(q["cvr2_block"], led["cv.esmi.corn.l28_100.m06.eval.cvr2_block"]["value"])
        log(f"deep stats {c}")
    failed = [k for k, v in ctl.items() if not v]
    out = dict(controls=ctl, n_controls=len(ctl), failed=failed, pass_=not failed, rows=rows if not failed else {})
    if not failed:
        pd.concat(pcrows, ignore_index=True).to_csv(os.path.join(OUT, "deep_coupling_per_county.csv.gz"), index=False, compression="gzip")
        pd.concat(cvrows, ignore_index=True).to_csv(os.path.join(OUT, "deep_cv_per_county.csv.gz"), index=False, compression="gzip")
    save(out, "deep_912.json")
    log(json.dumps(dict(controls=len(ctl), failed=failed)))
    if failed:
        sys.exit(f"deep: {len(failed)} controls failed; no value kept")
    return out

def load_local_file(fn):
    import netCDF4
    with netCDF4.Dataset(os.path.join(DATA, fn)) as d:
        assert np.abs(d["lat"][:] - BP.LAT).max() < 1e-6 and np.abs(d["lon"][:] - BP.LON).max() < 1e-6
        return np.ma.filled(d["index"][:].astype(np.float32), np.nan).reshape(NT, NCELL)

if __name__ == "__main__":
    st = sys.argv[1]
    t0 = time.time()
    fn = dict(pins=stage_pins, stage=stage_stage, clip=stage_clip, regress=stage_regress,
              regress_planted=lambda: stage_regress(plant=True), calendar=stage_calendar, extend=stage_extend, manifest=stage_manifest,
              deep_build=stage_deep_build, deep=stage_deep)
    fn[st]()
    log(f"{st} done in {time.time() - t0:.0f} s")
