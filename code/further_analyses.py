
"""Further analyses of the county panel: participation ratio of the time scales, crop-area weighting, partial correlation given air temperature, drought-class recount, ridge regression and the state influence test.
Usage: further_analyses.py <stage>, stages as listed at the end of the file.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time, hashlib
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import numpy as np

PAPERS = ROOT
R2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
LEDGER = f"{R2}/values.json"
OUT = f"{R2}/"
SCR = os.environ.get("CH1_FURTHER_SCRATCH", WORK + "/scratch/inputs")
T2M = WORK + "/county_climate/era5l_county_month_climate_1950_2024.parquet"
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
Y0, Y1 = 1950, 2021
YEARS = np.arange(Y0, Y1 + 1); T = len(YEARS)
SEED, N_BOOT = 20261116, 2000
MIN_JOINT, BLOCK, MIN_TRAIN, LAGS = 20, 5, 10, 6
RIDGE = 10.0 ** np.linspace(-3, 3, 13)
K_PAIRS = 10
BONF = (100 * 0.05 / K_PAIRS / 2, 100 * (1 - 0.05 / K_PAIRS / 2))
PAIRS = (("corn", "soybean"), ("soybean", "sorghum"))
REGIONS = {"Corn Belt": (17, 18, 19, 26, 27, 29, 39, 55), "Gt Plains": (20, 31, 38, 40, 46, 48),
           "Delta/SE": (1, 5, 12, 13, 21, 22, 28, 37, 45, 47, 51, 54),
           "Eastern": (9, 10, 11, 23, 24, 25, 33, 34, 36, 42, 44, 50), "West": (4, 6, 8, 16, 30, 32, 35, 41, 49, 53, 56)}
OFFSETS, ANCHOR = (0, 15, 30, 45, 60), 30
INDEX = "esmi"
SEEDS = dict(further1_plant=20261717, further1_perm=20261179 + 1000, further2=20261718, further5=20261721, further9=20261725, k4=20261730)
INPUT_SHA = {
    "county_panel_r2.parquet": PIN("91cbca01bb875257e16cf1390ff981e5aa7c8929d2def990f4f0395a37d2becd"),
    "county_index_monthly_r2.parquet": PIN("ccacb7c4d3023654b9794b3164860fd8ab63dfa0b17efda51bdda9a432e3c8b4"),
    "cropfrac_0p1_1950_2021.npz": PIN("a5fc01f385759ae8462ce44a988ab6c92a4f60bcdfc51379a02673834f43f38c"),
}

def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o

def dump(obj, name):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(jsonable(obj), f, indent=1)
    log(f"wrote {name}")

def ledger():
    from paths import published_values
    return published_values()

def close(a, b, tol):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(a.shape == b.shape and np.all(np.abs(a - b) <= tol)), float(np.max(np.abs(a - b))) if a.shape == b.shape else None

def check_inputs(names):
    out = {}
    for n in names:
        got = sha(os.path.join(SCR, n)); assert got == (INPUT_SHA[n] if n in INPUT_SHA else _index_pin(n)), ("input differs from its work folder manifest", n)
        out[n] = got
    return out

def panel(crop, cols):
    import pandas as pd
    p = pd.read_parquet(os.path.join(SCR, "county_panel_r2.parquet"), columns=["FIPS", "crop", "year"] + cols,
                        filters=[("crop", "=", crop)])
    p = p[(p.year >= Y0) & (p.year <= Y1)]
    fips = np.sort(p.FIPS.unique())
    out = {}
    for c in cols:
        a = np.full((len(fips), T), np.nan); a[np.searchsorted(fips, p.FIPS.values), p.year.values - Y0] = p[c].values
        out[c] = a
    return fips, out

def county_set():
    import pandas as pd
    return pd.read_csv(f"{R2}/panel/county_set.csv")

def crop_month(crop, fips, col="eval_month"):
    import pandas as pd
    d = pd.read_csv(f"{R2}/panel/crop_month_by_county.csv")
    return d[d.crop == crop].set_index("FIPS")[col].reindex(fips).values.astype(float)

def monthly(crop, fips, col):
    import pyarrow.parquet as pq
    d = pq.read_table(os.path.join(SCR, "county_index_monthly_r2.parquet"), columns=["FIPS", "crop", "year", "month", col],
                      filters=[("crop", "=", crop), ("year", ">=", Y0), ("year", "<=", Y1)]).to_pandas()
    d = d[d.FIPS.isin(fips)]
    a = np.full((len(fips), T * 12), np.nan)
    a[np.searchsorted(fips, d.FIPS.values), (d.year.values - Y0) * 12 + d.month.values.astype(int) - 1] = d[col].values
    return a

def shift(M, mon, k):
    t = np.arange(T)[None, :] * 12 + (mon[:, None].astype(int) - 1) - k
    out = np.take_along_axis(M, np.clip(t, 0, None), 1)
    return np.where(t >= 0, out, np.nan)

MONTH_START = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

def month_of_day(d):
    d = ((np.asarray(d, float) - 1) % 365) + 1
    return np.searchsorted(MONTH_START, d, side="left").clip(1, 12)

def r_rows(X, Y, nmin=MIN_JOINT):
    ok = np.isfinite(X) & np.isfinite(Y); n = ok.sum(1)
    mx = np.where(ok, X, 0).sum(1) / np.maximum(n, 1); my = np.where(ok, Y, 0).sum(1) / np.maximum(n, 1)
    dx = np.where(ok, X - mx[:, None], 0); dy = np.where(ok, Y - my[:, None], 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (dx * dy).sum(1) / np.sqrt((dx * dx).sum(1) * (dy * dy).sum(1))
    return np.where(n >= nmin, r, np.nan), n

def draws(states_union):
    U = np.array(sorted(states_union))
    idx = np.random.default_rng(SEED).integers(0, len(U), size=(N_BOOT, len(U)))
    cnt = np.zeros((N_BOOT, len(U))); np.add.at(cnt, (np.repeat(np.arange(N_BOOT), len(U)), idx.ravel()), 1)
    return U, cnt

def mult(U, cnt, states):
    pos = np.searchsorted(U, states); pos = np.clip(pos, 0, len(U) - 1)
    m = cnt[:, pos]; m[:, U[pos] != states] = 0.0
    return m

def bmean(v, M, w=None):
    f = np.isfinite(v)
    Mf = M[:, f] if w is None else M[:, f] * w[f][None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return Mf @ v[f] / Mf.sum(1)

def ci95(b):
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

def cib(b):
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, BONF[0])), float(np.percentile(b, BONF[1]))]

def excl0(ci):
    return bool(ci[0] > 0 or ci[1] < 0)

def gram_blocks(Yd, Lg):
    ok = np.isfinite(Yd) & np.isfinite(Lg).all(0)
    V = np.concatenate([np.ones((1,) + Yd.shape), (YEARS - 1985.0)[None, None, :].repeat(len(Yd), 1), Lg, Yd[None]], 0)
    V = np.where(ok[None], V, 0.0)
    blk = (YEARS - Y0) // BLOCK
    return np.stack([np.einsum("act,bct->cab", V[:, :, blk == b], V[:, :, blk == b]) for b in range(15)], 1)

def resid_gram(Q):
    Qzz, Qzw, Qww = Q[:, :2, :2], Q[:, :2, 2:], Q[:, 2:, 2:]
    det = Qzz[:, 0, 0] * Qzz[:, 1, 1] - Qzz[:, 0, 1] ** 2
    good = (Q[:, 0, 0] >= MIN_TRAIN) & (det > 1e-9)
    Gm = np.zeros((len(Q), 2, 7))
    Gm[good] = np.linalg.solve(Qzz[good], Qzw[good])
    R = Qww - np.einsum("cia,cib->cab", Qzw, Gm)
    R[~good] = 0.0
    return R, Gm, good

def ridge_features(G):
    feats, layout = [], []
    allb = np.arange(15)
    for o in range(15):
        R, _, good = resid_gram(G[:, allb != o].sum(1))
        feats += [R.reshape(len(R), -1), (G[:, allb != o, 0, 0].sum(1) * good)[:, None]]
        layout.append(("outer", o))
        for i in range(15):
            if i == o:
                continue
            sel = (allb != o) & (allb != i)
            Ri, Gm, gi = resid_gram(G[:, sel].sum(1))
            P = np.concatenate([-Gm, np.broadcast_to(np.eye(7), (len(Gm), 7, 7))], 1)
            Tg = np.einsum("cai,cab,cbj->cij", P, G[:, i], P); Tg[~gi] = 0.0
            feats += [Ri.reshape(len(Ri), -1), (G[:, sel, 0, 0].sum(1) * gi)[:, None], Tg.reshape(len(Tg), -1)]
            layout.append(("inner", o, i))
    return np.concatenate(feats, 1), layout

def ridge_from_pooled(F, layout):
    pos = 0
    def take(k):
        nonlocal pos
        v = F[:, pos:pos + k]; pos += k; return v
    def coef(R, n, lam):
        Rxx, Rxy, Ryy = R[:, :6, :6], R[:, :6, 6], R[:, 6, 6]
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.sqrt(np.einsum("bkk->bk", Rxx) / n[:, None]); sy = np.sqrt(Ryy / n)
            C = Rxx / (n[:, None, None] * s[:, :, None] * s[:, None, :]); cr = Rxy / (n[:, None] * s * sy[:, None])
        A = C[:, None] + lam[None, :, None, None] * np.eye(6)
        bad = ~np.isfinite(A).all((1, 2, 3)) | ~np.isfinite(cr).all(1)
        A[bad] = np.eye(6); crr = np.where(bad[:, None], 0.0, cr)
        b = np.linalg.solve(A, np.repeat(crr[:, None, :, None], len(lam), 1))[..., 0]
        b[bad] = np.nan
        return b, s, sy
    outer, cur = [], None
    for item in layout:
        if item[0] == "outer":
            if cur is not None:
                outer.append(cur)
            R = take(49).reshape(-1, 7, 7); n = take(1)[:, 0]
            cur = dict(R=R, n=n, sse=np.zeros((len(R), len(RIDGE))))
        else:
            R = take(49).reshape(-1, 7, 7); n = take(1)[:, 0]; Tg = take(49).reshape(-1, 7, 7)
            b, s, sy = coef(R, n, RIDGE)
            braw = b * (sy[:, None, None] / s[:, None, :])
            e = np.concatenate([-braw, np.ones(braw.shape[:2] + (1,))], 2)
            cur["sse"] += np.einsum("bli,bij,blj->bl", e, Tg, e)
    outer.append(cur)
    coefs = []
    for c in outer:
        li = np.argmin(np.where(np.isfinite(c["sse"]), c["sse"], np.inf), 1)
        b, _, _ = coef(c["R"], c["n"], RIDGE)
        coefs.append(b[np.arange(len(b)), li])
    return np.mean(np.stack(coefs), 0)

def lag_abs(coef):
    a = np.abs(coef); return (a / a.sum(-1, keepdims=True) * np.arange(LAGS)).sum(-1)

def lag_pos(coef):
    a = np.clip(coef, 0, None)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a / a.sum(-1, keepdims=True) * np.arange(LAGS)).sum(-1)

def ridge_fit(Fc, layout, W, chunk=500):
    return np.concatenate([ridge_from_pooled(W[i:i + chunk] @ Fc, layout) for i in range(0, len(W), chunk)])

def stage_k7():
    import pandas as pd
    cs = county_set()
    cp = pd.read_csv(f"{R2}/statistics/coupling_per_county.csv.gz")
    cp = cp[(cp.series == f"{INDEX}_swvl1_m03") & (cp.month == "eval")]
    def e(n): return float(np.mean(1.0 / (np.asarray(n, float) - 1)))
    plant = dict(value=e(np.full(100, 41)), expected=0.025); plant["pass"] = bool(plant["value"] == 0.025)
    plant["exact_float"] = plant["value"]; plant["pass_within_1e-15"] = abs(plant["value"] - 0.025) < 1e-15
    plant["pass"] = bool(plant["pass_within_1e-15"])
    assert plant["pass"], plant
    res = {}
    for c in CROPS:
        n = cs[cs.crop == c].n_yield_years.values
        j = cp[cp.crop == c].set_index("FIPS").reindex(cs[cs.crop == c].FIPS).n
        jn = j[np.isfinite(j) & (j >= 2)].values
        res[c] = dict(expected_r2_null=e(n), n_counties=int(len(n)), expected_r2_null_joint=e(jn), n_joint=int(len(jn)),
                      diff_joint_minus_record=e(jn) - e(n), n_min=int(n.min()), n_max=int(n.max()))
    big = max(CROPS, key=lambda c: abs(res[c]["diff_joint_minus_record"]))
    dump(dict(item="K-7", plant=plant, crops=res, largest_abs_diff=dict(crop=big, diff=res[big]["diff_joint_minus_record"]),
              inputs={"county_set.csv": sha(f"{R2}/panel/county_set.csv"), "coupling_per_county.csv.gz": sha(f"{R2}/statistics/coupling_per_county.csv.gz")}), "k7.json")

def mode_month(m):
    m = np.asarray(m, int); v, c = np.unique(m, return_counts=True)
    return int(v[c == c.max()].min())

def stage_k3():
    import pandas as pd
    cm = pd.read_csv(f"{R2}/panel/crop_month_by_county.csv"); cs = county_set()
    plant = dict(all_one=mode_month(np.full(50, 7)) == 7, tie=mode_month([5, 5, 8, 8, 9]) == 5)
    plant["pass"] = bool(plant["all_one"] and plant["tie"]); assert plant["pass"]
    L = ledger(); res = {}
    mg = cs.merge(cm, on=["crop", "FIPS"], how="left")
    col_equal = bool((mg.eval_month.values == mg.eval_month_noirr.values).all() and len(mg) == 6317)
    for c in CROPS:
        m = mg[mg.crop == c].eval_month.values
        res[c] = dict(mode_month=mode_month(m), n=int(len(m)), counts={int(k): int(v) for k, v in zip(*np.unique(m.astype(int), return_counts=True))})
        k = f"s10.eval_month.{c}.all.mode_month"
        if k in L:
            res[c]["held_key"] = L[k]["value"]; res[c]["agrees_with_held"] = bool(L[k]["value"] == res[c]["mode_month"])
    gate = all(v.get("agrees_with_held", True) for v in res.values()) and col_equal
    dump(dict(item="K-3", plant=plant, column_equals_county_set_eval_month_noirr=col_equal, gate_pass=bool(gate), crops=res), "k3.json")

def stage_k5():
    import pandas as pd, tempfile, shutil
    L = ledger(); key = L[f"refyears.corn_{INDEX}_m03_eval.1988.value"]["value"]
    src = f"{R2}/diagnostics/national_corn_{INDEX}_m03_eval_by_year.csv"
    def recompute(path):
        d = pd.read_csv(path, dtype={f"national_corn_{INDEX}_m03_eval": str})
        v = np.float32(d.set_index("year").loc[1988, f"national_corn_{INDEX}_m03_eval"])
        return bool(v == np.float32(key)), float(v)
    real_ok, real_v = recompute(src)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "planted.csv"); shutil.copy(src, p)
        d = pd.read_csv(p, dtype={f"national_corn_{INDEX}_m03_eval": str})
        i = d.index[d.year == 1988][0]
        v = np.float32(d.loc[i, f"national_corn_{INDEX}_m03_eval"]); moved = np.nextafter(v, np.float32(np.inf))
        d.loc[i, f"national_corn_{INDEX}_m03_eval"] = repr(float(moved))
        d.to_csv(p, index=False)
        pl_ok, pl_v = recompute(p)

    import pandas as pd
    p = pd.read_parquet(os.path.join(SCR, "county_panel_r2.parquet"), columns=["FIPS", "crop", "year", "crop_area_km2", f"{INDEX}_swvl1_m03__eval"],
                        filters=[("crop", "=", "corn"), ("year", "=", 1988)])
    d = p[p[f"{INDEX}_swvl1_m03__eval"].notna() & (p.crop_area_km2 > 0)]
    own = float(np.average(d[f"{INDEX}_swvl1_m03__eval"].values.astype(float), weights=d.crop_area_km2.values.astype(float)))
    out = dict(item="K-5", key=key, file_value=real_v, real_passes=real_ok, planted_value=pl_v, planted_spacing=float(moved - v),
               plant_fails=not pl_ok, plant_pass=bool(real_ok and not pl_ok), own_recompute_from_panel=own,
               own_minus_file_float32=own - real_v, own_within_one_float32_spacing=bool(abs(own - real_v) <= float(np.spacing(np.float32(key)))),
               n_counties_1988=int(len(d)))
    dump(out, "k5_plant.json")

def nc(name, var):
    import netCDF4
    with netCDF4.Dataset(os.path.join(SCR, name)) as d:
        v = d[var]; a = np.ma.filled(v[:].astype(np.float32), np.nan); dims = v.dimensions
    if dims[0] not in ("time", "t"):
        a = np.moveaxis(a, -1, 0)
    return a.reshape(a.shape[0], -1)[: T * 12].astype(np.float64)

def domain():
    dom = BP.read_domain(os.path.join(SCR, BP.MASK))
    return dom

def cell_weights():
    F = np.load(os.path.join(SCR, "cropfrac_0p1_1950_2021.npz"))
    assert [str(c) for c in F["crops"]] == list(CROPS)
    per_crop = F["frac"].mean(1)
    return per_crop, per_crop.sum(0)

def crop_month_grid(crop):
    import netCDF4
    code = dict(corn="mai", soybean="soy", winter_wheat="wwh", cotton="cot", sorghum="sor")[crop]
    with netCDF4.Dataset(os.path.join(SCR, f"ggcmi-crop-calendar-phase3_2015soc_{code}_noirr.nc")) as d:
        glat = np.asarray(d["lat"][:], float); glon = np.asarray(d["lon"][:], float)
        mat = np.ma.filled(d["maturity_day"][:].astype(float), np.nan)
    lat = np.round(49.9 - 0.1 * np.arange(261), 1); lon = np.round(-125.3 + 0.1 * np.arange(590), 1)
    ii = [int(np.argmin(np.abs(glat - x))) for x in lat]; jj = [int(np.argmin(np.abs(glon - x))) for x in lon]
    day = mat[np.ix_(ii, jj)] - 30
    day = np.where(np.isfinite(day), np.mod(day - 1, 365) + 1, np.nan)
    ends = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    mon = np.zeros(day.shape, int); f = np.isfinite(day)
    mon[f] = np.array([int(np.argmax(ends >= x)) + 1 for x in day[f]])
    return mon.ravel()

def masks(s1, s6):
    ok = np.isfinite(s1) & np.isfinite(s6)
    fl = ok & (s1 < s6 - 0.5) & (s1 < -1.0)
    pe = ok & (s6 < s1 - 0.5) & (s6 < -1.0) & ~fl
    return dict(flash=fl, persistent=pe), ok

def class_share(s1, s6, w, mon, cls, swap=False):
    cells = np.nonzero(mon > 0)[0]; sh = []
    for y in range(T):
        t = y * 12 + mon[cells] - 1
        m, ok = masks(s1[t, cells], s6[t, cells])
        if swap:
            m = dict(flash=m["persistent"], persistent=m["flash"])
        den = (ok * w[cells]).sum()
        sh.append(100 * (m[cls] * w[cells]).sum() / den if den > 0 else np.nan)
    return float(np.nanmean(sh))

def k1_plant_size(s1, s6, w, mon, big, tol):
    cells = np.nonzero(mon > 0)[0]; k = int(np.searchsorted(cells, big)); terms = []
    for y in range(T):
        t = y * 12 + mon[cells] - 1
        m, ok = masks(s1[t, cells], s6[t, cells]); W = (ok * w[cells]).sum()
        if W <= 0:
            continue
        F = (m["flash"] * w[cells]).sum()
        terms.append(float(ok[k]) * (float(m["flash"][k]) - F / W) * w[big] / W)
    a = 100 * float(np.mean(terms))
    need = max(0.01, 10 * tol / abs(a)) if a != 0 else float("inf")
    e = 10 ** (np.floor(np.log10(need)) - 1)
    fm1 = float(np.ceil(need / e) * e)
    return 1 + fm1, a, abs(a) * fm1

def stage_k1k2():
    ins = check_inputs([G1, G6, "cropfrac_0p1_1950_2021.npz", BP.MASK])
    fj = json.load(open(f"{R2}/diagnostics/flash.json")); py = json.load(open(f"{R2}/diagnostics/flash_per_year_{INDEX}.json"))
    TOLB = 2.5e-6
    dom = domain(); per_crop, _ = cell_weights()
    s1 = nc(G1, "index"); s6 = nc(G6, "index")
    log("grids read")
    k1, wts, pers = {}, {}, {}
    for ci, c in enumerate(CROPS):
        mon = np.where(dom, crop_month_grid(c), 0)
        w = per_crop[ci].astype(np.float64)
        a_val = float(np.nanmean(np.asarray(py[f"eval.{c}"], float)[:, 1]))
        rec = class_share(s1, s6, w, mon, "flash")
        cells = np.nonzero(mon > 0)[0]; big = cells[np.argmax(w[cells])]
        fac, sens, expect = k1_plant_size(s1, s6, w, mon, big, TOLB)
        assert expect >= 10 * TOLB, (c, fac, sens, expect)
        wp = w.copy(); wp[big] *= fac
        planted = class_share(s1, s6, wp, mon, "flash")
        k1[c] = dict(flash_json=fj[f"{INDEX}.eval.{c}"]["flash"], per_year_mean=a_val,
                     a_diff=abs(a_val - fj[f"{INDEX}.eval.{c}"]["flash"]), a_pass=abs(a_val - fj[f"{INDEX}.eval.{c}"]["flash"]) <= 1e-12,
                     recount=rec, b_diff=abs(rec - fj[f"{INDEX}.eval.{c}"]["flash"]), b_pass=abs(rec - fj[f"{INDEX}.eval.{c}"]["flash"]) <= TOLB,
                     plant_cell=int(big), plant_factor=fac, plant_sensitivity=sens, plant_expected_change=expect, plant_recount=planted, plant_diff=abs(planted - fj[f"{INDEX}.eval.{c}"]["flash"]),
                     plant_fails=abs(planted - fj[f"{INDEX}.eval.{c}"]["flash"]) > TOLB)
        wts[c] = per_crop[ci][mon > 0].sum()
        pers[c] = dict(recount=class_share(s1, s6, w, mon, "persistent"), swapped=class_share(s1, s6, w, mon, "persistent", swap=True),
                       per_year_mean=float(np.nanmean(np.asarray(py[f"eval.{c}"], float)[:, 2])))
        log(f"K-1 {c}: {json.dumps(jsonable(k1[c]))}")
    tgt = fj[f"{INDEX}.eval"]["persistent"]
    def comb(key):
        tot = np.zeros(1); wsum = 0.0
        for c in CROPS:
            tot += np.float64(pers[c][key]) * wts[c]; wsum += wts[c]
        return float((tot / wsum)[0])
    a2, b2, sw = comb("per_year_mean"), comb("recount"), comb("swapped")
    k2 = dict(flash_json=tgt, per_year_combination=a2, a_diff=abs(a2 - tgt), a_pass=abs(a2 - tgt) <= 1e-12, recount=b2,
              b_diff=abs(b2 - tgt), b_pass=abs(b2 - tgt) <= TOLB, swapped_recount=sw, plant_fails=abs(sw - tgt) > TOLB,
              per_crop=pers, crop_weight_sums=wts)
    k1_ok = all(v["a_pass"] and v["b_pass"] and v["plant_fails"] for v in k1.values())
    k2_ok = bool(k2["a_pass"] and k2["b_pass"] and k2["plant_fails"])
    dump(dict(item="K-1", crops=k1, pass_=k1_ok, inputs=ins), "k1.json")
    dump(dict(item="K-2", **k2, pass_=k2_ok, inputs=ins), "k2.json")

def pr(Cm):
    ev = np.linalg.eigvalsh(Cm); return float(ev.sum() ** 2 / (ev ** 2).sum())

def pr_rows(S, nmin=20):
    out = np.full(S.shape[1], np.nan); nn = np.zeros(S.shape[1], int)
    for i in range(S.shape[1]):
        f = np.isfinite(S[:, i]).all(0); nn[i] = f.sum()
        if f.sum() >= nmin:
            out[i] = pr(np.corrcoef(S[:, i, f]))
    return out, nn

def stage_further2():
    rng = np.random.default_rng(SEEDS["further2"])
    x = rng.standard_normal(72)
    p_ident = pr(np.corrcoef(np.stack([x, x, x])))
    Z = rng.standard_normal((3, 2000, 72))
    p_ind, _ = pr_rows(Z)
    plant = dict(identical=p_ident, identical_pass=abs(p_ident - 1) < 1e-9, independent_median=float(np.median(p_ind)),
                 independent_pass=bool(2.80 <= np.median(p_ind) <= 3.00))
    plant["pass"] = bool(plant["identical_pass"] and plant["independent_pass"]); log(json.dumps(jsonable(plant)))
    if not plant["pass"]:
        dump(dict(item="", plant=plant, held=True), "further2.json"); return
    res = {}
    for c in CROPS:
        fips, A = panel(c, ["yield_anomaly", f"{INDEX}_swvl1_m01__eval", f"{INDEX}_swvl1_m03__eval", f"{INDEX}_swvl1_m06__eval"])
        y = np.isfinite(A["yield_anomaly"])
        Sw = np.stack([np.where(y, A[f"{INDEX}_swvl1_m0{w}__eval"], np.nan) for w in (1, 3, 6)])
        evm = crop_month(c, fips)
        M1 = monthly(c, fips, f"{INDEX}_swvl1_m01")
        Sl = np.stack([np.where(y, shift(M1, evm, k), np.nan) for k in range(LAGS)])
        assert np.allclose(np.where(y, A[f"{INDEX}_swvl1_m01__eval"], np.nan)[y & np.isfinite(Sl[0])], Sl[0][y & np.isfinite(Sl[0])], atol=1e-12)
        pw, nw = pr_rows(Sw); pl, nl = pr_rows(Sl)
        res[c] = {}
        for nm, v in (("windows_k3", pw), ("lags_k6", pl)):
            f = np.isfinite(v)
            res[c][nm] = dict(median=float(np.median(v[f])), q25=float(np.percentile(v[f], 25)), q75=float(np.percentile(v[f], 75)),
                              n=int(f.sum()), n_counties=int(len(v)))
        log(f"{c}: {json.dumps(res[c])}")
    dump(dict(item="", plant=plant, crops=res), "further2.json")

def stage_further6():
    import pandas as pd
    L = ledger(); cs = county_set()
    cp = pd.read_csv(f"{R2}/statistics/coupling_per_county.csv.gz"); cp = cp[cp.month == "eval"]
    cv = pd.read_csv(f"{R2}/statistics/cv_per_county.csv.gz")
    U, cnt = draws(set(cs.FIPS // 1000))
    gate, plant, res = {}, {}, {}
    for c in CROPS:
        sc = cs[cs.crop == c].set_index("FIPS").sort_index()
        fips = sc.index.values; st = fips // 1000; w = sc.crop_weight_km2.values.astype(float); M = mult(U, cnt, st)
        for wd in (1, 3, 6):
            r = cp[(cp.crop == c) & (cp.series == f"{INDEX}_swvl1_m0{wd}")].set_index("FIPS").r.reindex(fips).values
            q = cv[(cv.crop == c) & (cv.series == f"{INDEX}_swvl1_m0{wd}")].set_index("FIPS").cvr2_block.reindex(fips).values
            kk = f"{c}.m0{wd}"
            u = np.ones_like(w)
            def wm(v, ww): f = np.isfinite(v); return float((ww[f] * v[f]).sum() / ww[f].sum())
            g = dict(mean_r=close(wm(r, u), L[f"coupling.{INDEX}.{c}.l0_7.m0{wd}.eval.mean_r"]["value"], 1e-12),
                     mean_r_ci=close(ci95(bmean(r, M, u)), L[f"coupling.{INDEX}.{c}.l0_7.m0{wd}.eval.mean_r_ci"]["value"], 1e-12),
                     cvr2_block=close(wm(q, u), L[f"cv.{INDEX}.{c}.l0_7.m0{wd}.eval.cvr2_block"]["value"], 1e-12),
                     cvr2_block_ci=close(ci95(bmean(q, M, u)), L[f"cv.{INDEX}.{c}.l0_7.m0{wd}.eval.cvr2_block.ci"]["value"], 1e-12))
            gate[kk] = g
            ok_ = np.isfinite(r) & np.isfinite(q); i0 = int(np.nonzero(ok_)[0][np.argmax(w[ok_])]); wp = w.copy(); wp[i0] *= 1e6
            plant[kk] = dict(fips=int(fips[i0]), r_county=float(r[i0]), weighted=wm(r, wp), pass_=abs(wm(r, wp) - r[i0]) <= 1e-3,
                             cv_county=float(q[i0]), cv_weighted=wm(q, wp), cv_pass=abs(wm(q, wp) - q[i0]) <= 1e-3)
            res[kk] = dict(mean_r_weighted=wm(r, w), mean_r_weighted_ci=ci95(bmean(r, M, w)), n_r=int(np.isfinite(r).sum()),
                           cvr2_block_weighted=wm(q, w), cvr2_block_weighted_ci=ci95(bmean(q, M, w)), n_cv=int(np.isfinite(q).sum()),
                           mean_r_unweighted=L[f"coupling.{INDEX}.{c}.l0_7.m0{wd}.eval.mean_r"]["value"],
                           cvr2_block_unweighted=L[f"cv.{INDEX}.{c}.l0_7.m0{wd}.eval.cvr2_block"]["value"])
    gate_ok = all(all(v[0] for v in g.values()) for g in gate.values())
    plant_ok = all(p["pass_"] and p["cv_pass"] for p in plant.values())
    out = dict(item="", gate=gate, gate_pass=gate_ok, plant=plant, plant_pass=plant_ok)
    if gate_ok and plant_ok:
        out["results"] = res
    dump(out, "further6.json")

def stage_further9():
    import pandas as pd
    cs = county_set(); U, cnt = draws(set(cs.FIPS // 1000))
    cp = pd.read_csv(f"{R2}/statistics/coupling_per_county.csv.gz")
    cp = cp[(cp.crop == "winter_wheat") & (cp.series == f"{INDEX}_swvl1_m03") & (cp.month == "eval")].set_index("FIPS")
    fips = np.sort(cs[cs.crop == "winter_wheat"].FIPS.values); st = fips // 1000
    r = cp.r.reindex(fips).values
    reg = pd.read_csv(f"{R2}/diagnostics/region_membership.csv"); reg = reg[reg.crop == "winter_wheat"].set_index("FIPS").region.reindex(fips).values
    irr = pd.read_csv(f"{R2}/panel/irrigated_share_by_county.csv"); irr = irr[irr.crop == "winter_wheat"].set_index("FIPS").reindex(fips)
    share = irr.irrigated_share.values
    cls = np.where(np.isfinite(share), np.where(share >= 0.25, "irrigated", "rainfed"), "none")
    cls_agree = bool((cls[np.isfinite(share)] == irr.irrigated_class.values[np.isfinite(share)]).all())
    M = mult(U, cnt, st)
    def cells(rv):
        out = {}
        for g in REGIONS:
            for k in ("irrigated", "rainfed"):
                m = (reg == g) & (cls == k) & np.isfinite(rv)
                ns = int(len(set(st[m])))
                rep = bool(m.sum() >= 10 and ns >= 3)
                v = np.where(m, rv, np.nan)
                out[f"{g}|{k}"] = dict(n=int(m.sum()), n_states=ns, reported=rep,
                                      mean_r=float(rv[m].mean()) if m.any() else None,
                                      share_neg=float(100 * (rv[m] < 0).mean()) if m.any() else None,
                                      mean_r_ci=ci95(bmean(v, M)) if rep else None)
        return out
    top = max(REGIONS, key=lambda g: int(((reg == g) & np.isfinite(r)).sum()))
    base = cells(r); rp = np.where(reg == top, r + 0.2, r); pc = cells(rp)
    rise = {k: (pc[k]["mean_r"] - base[k]["mean_r"]) for k in base if base[k]["reported"]}
    rise_top = [v for k, v in rise.items() if k.startswith(top + "|")]; rise_other = [v for k, v in rise.items() if not k.startswith(top + "|")]
    pa = bool(rise_top and min(rise_top) - (max(rise_other) if rise_other else 0.0) >= 0.15)
    rng = np.random.default_rng(SEEDS["further9"]); f = np.isfinite(rp); ranges = []
    for _ in range(200):
        sh = reg.copy(); sh[f] = rng.permutation(reg[f])
        mm = [rp[f & (sh == g)].mean() for g in REGIONS]; ranges.append(max(mm) - min(mm))
    pb = bool(np.median(ranges) < 0.05)
    plant = dict(region=top, rise=rise, a_pass=pa, shuffle_median_range=float(np.median(ranges)), b_pass=pb, pass_=bool(pa and pb))
    log(json.dumps(jsonable(plant)))
    out = dict(item="", plant=plant, class_rule_agrees_with_B2=cls_agree, n_counties=int(len(fips)),
               n_without_share=int((cls == "none").sum()))
    if plant["pass_"]:
        out["cells"] = base
        out["record_check"] = {k: float(np.nanmean(r[(cls == k)])) for k in ("irrigated", "rainfed")}
    dump(out, "further9.json")

def stage_k4():
    from scipy.stats import norm, binom
    import pyarrow.parquet as pq
    cs = county_set(); U, cnt = draws(set(cs.FIPS // 1000))
    design = float(100 * norm.cdf(-1.0))
    res, Ntot = {}, None
    for wd in (1, 3, 6):
        below, fin, sts = [], [], []
        for c in CROPS:
            fips = np.sort(cs[cs.crop == c].FIPS.values)
            d = pq.read_table(os.path.join(SCR, "county_index_monthly_r2.parquet"), columns=["FIPS", "crop", "year", f"{INDEX}_swvl1_m0{wd}"],
                              filters=[("crop", "=", c), ("year", ">=", 1991), ("year", "<=", 2020)]).to_pandas()
            d = d[d.FIPS.isin(fips)]
            v = d[f"{INDEX}_swvl1_m0{wd}"].values.astype(float)
            g = d.assign(fin=np.isfinite(v), below=np.isfinite(v) & (v < -1.0)).groupby("FIPS")[["fin", "below"]].sum().reindex(fips).fillna(0)
            below.append(g.below.values); fin.append(g.fin.values); sts.append(fips // 1000)
        b, n, s = np.concatenate(below), np.concatenate(fin), np.concatenate(sts)
        M = mult(U, cnt, s)
        res[f"m0{wd}"] = dict(share_below=float(100 * b.sum() / n.sum()), ci=ci95(100 * (M @ b) / (M @ n)), n_county_months=int(n.sum()),
                              n_series=int(len(n)))
        Ntot = int(n.sum()) if wd == 1 else Ntot
    rng = np.random.default_rng(SEEDS["k4"]); z = rng.standard_normal(Ntot)
    lo, hi = binom.ppf(0.005, Ntot, norm.cdf(-1.0)) / Ntot * 100, binom.ppf(0.995, Ntot, norm.cdf(-1.0)) / Ntot * 100
    p0 = float(100 * (z < -1.0).mean()); p1 = float(100 * ((z + 0.5) < -1.0).mean())
    plant = dict(n=Ntot, interval99=[float(lo), float(hi)], normal=p0, normal_pass=bool(lo <= p0 <= hi), shifted=p1,
                 shifted_fails=bool(not (lo <= p1 <= hi)))
    plant["pass"] = bool(plant["normal_pass"] and plant["shifted_fails"])
    out = dict(item="K-4", design_percentile=design, plant=plant)
    if plant["pass"]:
        out["observed"] = res
    dump(out, "k4.json")

def detrend(Z):
    tt = (YEARS - 1985.0)[None, :]; ok = np.isfinite(Z); n = ok.sum(1)
    st, stt = (tt * ok).sum(1), (tt * tt * ok).sum(1)
    sy, sty = np.where(ok, Z, 0).sum(1), np.where(ok, Z * tt, 0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
    return Z - (b0[:, None] + b1[:, None] * tt)

def partials(x, y, z):
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    X, Y, Z = (np.where(ok, a, np.nan) for a in (x, y, z))
    rxy, n = r_rows(X, Y, 0); rxz, _ = r_rows(X, Z, 0); ryz, _ = r_rows(Y, Z, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ps = (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
        pt = (ryz - rxy * rxz) / np.sqrt((1 - rxy ** 2) * (1 - rxz ** 2))
    bad = n < MIN_JOINT
    return np.where(bad, np.nan, ps), np.where(bad, np.nan, pt)

def stage_further7():
    import pandas as pd
    L = ledger(); cs = county_set(); U, cnt = draws(set(cs.FIPS // 1000))
    t = pd.read_parquet(T2M, columns=["Year", "Month", "FIPS", "t2m_mean_C"]); t = t[(t.Year >= Y0) & (t.Year <= Y1)]
    plant, gate, res = {}, {}, {}
    for c in CROPS:
        fips, A = panel(c, ["yield_anomaly", f"{INDEX}_swvl1_m03__eval"])
        x, y = A[f"{INDEX}_swvl1_m03__eval"], A["yield_anomaly"]
        s = t[t.FIPS.isin(fips)]
        Tm = np.full((len(fips), T * 12), np.nan)
        Tm[np.searchsorted(fips, s.FIPS.values), (s.Year.values - Y0) * 12 + s.Month.values - 1] = s.t2m_mean_C.values
        evm = crop_month(c, fips)
        z = detrend(np.mean(np.stack([shift(Tm, evm, k) for k in range(3)]), 0))

        sdz = np.nanstd(z, 1, keepdims=True)
        yp = z + 0.1 * sdz * np.random.default_rng(20261723 + CROPS.index(c) * 0).standard_normal(z.shape)
        psp, ptp = partials(x, yp, z)
        plant[c] = dict(mean_partial_index=float(np.nanmean(psp)), mean_partial_t2m=float(np.nanmean(ptp)),
                        pass_=bool(abs(np.nanmean(psp)) < 0.02 and np.nanmean(ptp) > 0.9))
        rec, _ = r_rows(x, y); ps, pt = partials(x, y, z)
        f = np.isfinite(rec) & np.isfinite(ps)
        gate[c] = close(float(ps[f].mean()), L[f"s11.partial_t2m.{c}.mean_r"]["value"], 1e-9)
        M = mult(U, cnt, fips // 1000)
        res[c] = dict(mean_partial_t2m_yield=float(pt[f].mean()), ci=ci95(bmean(np.where(f, pt, np.nan), M)), n=int(f.sum()),
                      mean_partial_index=float(ps[f].mean()), n_counties=int(len(fips)),
                      share_counties_with_temperature=float(100 * np.isfinite(z).any(1).mean()))
        log(f"{c}: plant {plant[c]['pass_']} gate {gate[c]} n {res[c]['n']}")
    ok = all(p["pass_"] for p in plant.values()) and all(g[0] for g in gate.values())
    out = dict(item="", plant=plant, gate=gate, pass_=ok)
    if ok:
        out["results"] = res
    dump(out, "further7.json")

RIDGE_CROPS = ("corn", "soybean", "sorghum")

def ridge_inputs(c, offset=None):
    import pandas as pd
    fips, A = panel(c, ["Yield", "yield_trend", "yield_anomaly"])
    M1 = monthly(c, fips, f"{INDEX}_swvl1_m01")
    if offset is None:
        mon = crop_month(c, fips)
    else:
        cm = pd.read_csv(f"{R2}/panel/crop_month_by_county.csv")
        anchor = cm[cm.crop == c].set_index("FIPS").anchor_day_noirr.reindex(fips).values.astype(float)
        mon = month_of_day(anchor + ANCHOR - offset).astype(float)
    Lg = np.stack([shift(M1, mon, k) for k in range(LAGS)])
    return fips, A, Lg, mon

def stage_ridge():
    L = ledger(); cs = county_set(); U, cnt = draws(set(cs.FIPS // 1000))
    t0 = time.time()

    fips, A, L45, _ = ridge_inputs("corn", 45)
    sig = L45[0]
    z = (sig - np.nanmean(sig, 1, keepdims=True)) / np.nanstd(sig, 1, keepdims=True)
    sd = np.nanstd(A["yield_anomaly"], 1, keepdims=True)
    Yp = np.where(np.isfinite(A["Yield"]), A["yield_trend"] + sd * z, np.nan)
    l0 = {}
    for d in OFFSETS:
        _, _, Ld, _ = ridge_inputs("corn", d)
        Fc, lay = ridge_features(gram_blocks(Yp, Ld))
        l0[d] = float(ridge_from_pooled(np.ones((1, len(fips))) @ Fc, lay)[0, 0])
    p3 = dict(lag0_loading=l0, argmax=int(max(l0, key=l0.get)), pass_=int(max(l0, key=l0.get)) == 45)
    log(f"plant {json.dumps(jsonable(p3))} ({time.time() - t0:.0f}s)")

    b = np.zeros(LAGS); b[2] = 0.7
    p10 = dict(abs_lag=float(lag_abs(b[None])[0]), pos_lag=float(lag_pos(b[None])[0]))
    p10["pass_"] = bool(abs(p10["abs_lag"] - 2) < 1e-12 and abs(p10["pos_lag"] - 2) < 1e-12)

    fits = {}
    for d in OFFSETS:
        fits[d] = {}
        for c in RIDGE_CROPS:
            fips, A, Ld, mon = ridge_inputs(c, d)
            Fc, lay = ridge_features(gram_blocks(A["Yield"], Ld))
            M = mult(U, cnt, fips // 1000)
            coef = ridge_fit(Fc, lay, np.vstack([np.ones((1, len(fips))), M]))
            fits[d][c] = dict(coef=coef, lag=lag_abs(coef), lagp=lag_pos(coef), month_counts={int(k): int(v) for k, v in zip(*np.unique(mon, return_counts=True))})
            log(f"ridge d={d} {c}: lag {fits[d][c]['lag'][0]:.6f} ({time.time() - t0:.0f}s)")
        if d == ANCHOR:
            np.savez_compressed(os.path.join(SCR, "..", "coefs_d30.npz"), **{c: fits[d][c]["coef"] for c in RIDGE_CROPS})

    f30 = fits[ANCHOR]; gate = {}
    for c in RIDGE_CROPS:
        gate[f"lag.{c}.l0_7.weighted_mean_lag"] = close(f30[c]["lag"][0], L[f"lag.{c}.l0_7.weighted_mean_lag"]["value"], 1e-9)
        gate[f"lag.{c}.l0_7.weighted_mean_lag.ci"] = close(ci95(f30[c]["lag"][1:]), L[f"lag.{c}.l0_7.weighted_mean_lag.ci"]["value"], 1e-9)
        gate[f"s11.lag.{c}.l0_7.weighted_mean_lag_positive"] = close(f30[c]["lagp"][0], L[f"s11.lag.{c}.l0_7.weighted_mean_lag_positive"]["value"], 1e-9)
    for a, bb in PAIRS:
        dd = f30[a]["lag"] - f30[bb]["lag"]; v = L[f"lag.{a}_vs_{bb}.l0_7.diff"]["value"]
        gate[f"lag.{a}_vs_{bb}.l0_7.diff"] = close([dd[0]] + cib(dd[1:]), [v["diff"]] + v["ci"], 1e-9)
    gate_ok = all(g[0] for g in gate.values())
    log(f"gate {gate_ok}: {json.dumps(gate)}")

    out3 = dict(item="", plant=p3, gate=gate, gate_pass=gate_ok)
    if p3["pass_"] and gate_ok:
        out3["offsets"] = {}
        for d in OFFSETS:
            o = dict(crops={c: dict(lag=float(fits[d][c]["lag"][0]), lag_ci=ci95(fits[d][c]["lag"][1:]),
                                    loadings=fits[d][c]["coef"][0], month_counts=fits[d][c]["month_counts"]) for c in RIDGE_CROPS})
            for a, bb in PAIRS:
                dd = fits[d][a]["lag"] - fits[d][bb]["lag"]; iv = cib(dd[1:])
                o[f"{a}_vs_{bb}"] = dict(diff=float(dd[0]), ci_bonferroni=iv, excludes_zero=excl0(iv))
            out3["offsets"][str(d)] = o
    dump(out3, "further3.json")

    out10 = dict(item="", plant=p10, gate=gate, gate_pass=gate_ok)
    if p10["pass_"] and gate_ok:
        out10["crops"] = {c: dict(lag_positive=float(f30[c]["lagp"][0]), lag_positive_ci=ci95(f30[c]["lagp"][1:]),
                                  lag_abs=float(f30[c]["lag"][0]), n_replicates_nan=int((~np.isfinite(f30[c]["lagp"][1:])).sum()))
                          for c in RIDGE_CROPS}
        for a, bb in PAIRS:
            dd = f30[a]["lagp"] - f30[bb]["lagp"]; iv = cib(dd[1:])
            out10[f"{a}_vs_{bb}"] = dict(diff_positive=float(dd[0]), ci_bonferroni=iv, excludes_zero=excl0(iv),
                                         diff_abs=float((f30[a]["lag"] - f30[bb]["lag"])[0]))
    dump(out10, "further10.json")

def draws_on(Uset):
    U = np.array(sorted(Uset))
    idx = np.random.default_rng(SEED).integers(0, len(U), size=(N_BOOT, len(U)))
    cnt = np.zeros((N_BOOT, len(U))); np.add.at(cnt, (np.repeat(np.arange(N_BOOT), len(U)), idx.ravel()), 1)
    return U, cnt

def comparator_gain(Yld, X6, Lg):
    tt = (YEARS - 1985.0)[None, :]
    ok = np.isfinite(Yld) & np.isfinite(X6) & np.isfinite(Lg).all(0)
    C = len(Yld); acc = {k: [np.zeros(C), np.zeros(C)] for k in ("m6", "comp")}
    for b in range(15):
        test = ((YEARS - Y0) // BLOCK) == b
        tr = ok & ~test[None, :]; te = ok & test[None, :]
        n = tr.sum(1); good = n >= MIN_TRAIN
        st, stt = (tt * tr).sum(1), (tt * tt * tr).sum(1)
        sy, sty = np.where(tr, Yld, 0).sum(1), np.where(tr, Yld * tt, 0).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            b1 = (n * sty - st * sy) / (n * stt - st * st); b0 = (sy - b1 * st) / n
        a = Yld - (b0[:, None] + b1[:, None] * tt)
        def fit(X):
            ax = np.where(tr, a, 0); xx = np.where(tr, X, 0)
            sx, sa, sxx, sxa = xx.sum(1), ax.sum(1), (xx * xx).sum(1), (xx * ax).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                c1 = (n * sxa - sx * sa) / (n * sxx - sx * sx); c0 = (sa - c1 * sx) / n
            pa = c0[:, None] + c1[:, None] * X
            return pa, np.where(tr, (a - pa) ** 2, 0).sum(1)
        p6, _ = fit(X6)
        fs = [fit(Lg[k]) for k in range(LAGS)]
        tsse = np.stack([f[1] for f in fs])
        best = np.argmin(np.where(np.isfinite(tsse), tsse, np.inf), 0)
        pc = np.take_along_axis(np.stack([f[0] for f in fs]), best[None, :, None], 0)[0]
        m = te & good[:, None]
        for k, pa in (("m6", p6), ("comp", pc)):
            mm = m & np.isfinite(pa)
            acc[k][0] += np.where(mm, (a - pa) ** 2, 0).sum(1); acc[k][1] += np.where(mm, a ** 2, 0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = {k: np.where(v[1] > 0, 1 - v[0] / v[1], np.nan) for k, v in acc.items()}
    return r2["m6"] - r2["comp"]

def calibrated_gain():
    fips, A = panel("winter_wheat", ["Yield", "yield_trend", f"{INDEX}_swvl1_m06__eval"])
    evm = crop_month("winter_wheat", fips)
    Lg = np.stack([shift(monthly("winter_wheat", fips, f"{INDEX}_swvl1_m01"), evm, k) for k in range(LAGS)])
    X6 = A[f"{INDEX}_swvl1_m06__eval"]
    g = comparator_gain(A["Yield"], X6, Lg)
    ss = np.random.SeedSequence(SEEDS["further1_perm"]).spawn(len(CROPS))[CROPS.index("winter_wheat")]
    a = A["Yield"] - A["yield_trend"]; G = []
    for s in ss.spawn(200):
        rng = np.random.default_rng(s); P = np.full_like(A["Yield"], np.nan)
        for i in range(len(P)):
            f = np.nonzero(np.isfinite(A["Yield"][i]))[0]
            P[i, f] = A["yield_trend"][i, f] + a[i, f][rng.permutation(len(f))]
        G.append(comparator_gain(P, X6, Lg))
    with np.errstate(invalid="ignore"):
        return fips, g - np.nanmean(np.stack(G), 0)

def further1_plant(cs, U, cnt):
    corn = cs[cs.crop == "corn"]
    top = corn.groupby("State_FIPS").FIPS.count(); s0 = int(top[top == top.max()].index.min())
    rng = np.random.default_rng(SEEDS["further1_plant"])
    out = {}
    lags = {}
    for c in ("corn", "soybean"):
        fips, A, Lg, _ = ridge_inputs(c)
        an = A["yield_anomaly"].copy(); sd = np.nanstd(A["yield_anomaly"], 1, keepdims=True)
        st = fips // 1000
        for i in range(len(fips)):
            f = np.nonzero(np.isfinite(an[i]))[0]
            if c == "corn" and st[i] == s0:
                continue
            an[i, f] = an[i, f][rng.permutation(len(f))]
        if c == "corn":
            x = Lg[5]; z = (x - np.nanmean(x, 1, keepdims=True)) / np.nanstd(x, 1, keepdims=True)
            an = np.where(st[:, None] == s0, sd * z, an)
        Yp = np.where(np.isfinite(A["Yield"]), A["yield_trend"] + an, np.nan)
        Fc, lay = ridge_features(gram_blocks(Yp, Lg))
        lags[c] = (fips, Fc, lay)
    def contrast(Uset, drop):
        Ux, cx = draws_on(Uset); res = {}
        for c in ("corn", "soybean"):
            fips, Fc, lay = lags[c]; st = fips // 1000
            w0 = (st != drop).astype(float) if drop is not None else np.ones(len(fips))
            W = np.vstack([w0[None], mult(Ux, cx, st)])
            res[c] = lag_abs(ridge_fit(Fc, lay, W))
        dd = res["corn"] - res["soybean"]
        return dict(diff=float(dd[0]), ci=cib(dd[1:]), corn_lag=float(res["corn"][0]), soybean_lag=float(res["soybean"][0]))
    Uall = set(cs.FIPS // 1000)
    a = contrast(Uall, None); b = contrast(Uall - {s0}, s0)
    out = dict(state=s0, n_corn_counties=int(top.max()), all_states=a, state_removed=b,
               all_excludes=excl0(a["ci"]), removed_includes=not excl0(b["ci"]))
    out["pass_"] = bool(out["all_excludes"] and out["removed_includes"])
    return out

def stage_further1():
    import pandas as pd
    L = ledger(); cs = county_set(); Uall = set(cs.FIPS // 1000); U, cnt = draws(Uall)
    t0 = time.time()
    plant = further1_plant(cs, U, cnt)
    log(f"plant {json.dumps(jsonable(plant))} ({time.time() - t0:.0f}s)")
    if not plant["pass_"]:
        dump(dict(item="", plant=plant, held=True, note="plant failed as fixed; no real value read"), "further1.json")
        return

    gate = {}
    cv = pd.read_csv(f"{R2}/statistics/cv_per_county.csv.gz"); cv = cv[cv.series == f"{INDEX}_swvl1_m03"]
    q = {}
    for c in CROPS:
        fips = np.sort(cs[cs.crop == c].FIPS.values)
        v = cv[cv.crop == c].set_index("FIPS").cvr2_block.reindex(fips).values; q[c] = (fips, v)
        gate[f"cv.{c}"] = close([np.nanmean(v)] + ci95(bmean(v, mult(U, cnt, fips // 1000))),
                                [L[f"cv.{INDEX}.{c}.l0_7.m03.eval.cvr2_block"]["value"]] + L[f"cv.{INDEX}.{c}.l0_7.m03.eval.cvr2_block.ci"]["value"], 1e-9)
    wf, dg = calibrated_gain()
    gate["accum.winter_wheat"] = close([np.nanmean(dg)] + ci95(bmean(dg, mult(U, cnt, wf // 1000))),
                                       [L["accum.winter_wheat.l0_7.gain_m6_vs_benchmark.mean"]["value"]] + L["accum.winter_wheat.l0_7.gain_m6_vs_benchmark.ci"]["value"], 1e-9)
    log(f"gates cv/accum {json.dumps(gate)} ({time.time() - t0:.0f}s)")
    lagin = {}
    for c in RIDGE_CROPS:
        fips, A, Lg, _ = ridge_inputs(c); Fc, lay = ridge_features(gram_blocks(A["Yield"], Lg)); lagin[c] = (fips, Fc, lay)
    full = {c: lag_abs(ridge_fit(lagin[c][1], lagin[c][2], np.vstack([np.ones((1, len(lagin[c][0]))), mult(U, cnt, lagin[c][0] // 1000)])))
            for c in RIDGE_CROPS}
    for a, b in PAIRS:
        dd = full[a] - full[b]; v = L[f"lag.{a}_vs_{b}.l0_7.diff"]["value"]
        gate[f"lag.{a}_vs_{b}"] = close([dd[0]] + cib(dd[1:]), [v["diff"]] + v["ci"], 1e-9)
    gate_ok = all(g[0] for g in gate.values())
    log(f"gate {gate_ok} ({time.time() - t0:.0f}s)")
    if not gate_ok:
        dump(dict(item="", plant=plant, gate=gate, held=True), "further1.json"); return
    rec = dict(contrasts={f"{a}_vs_{b}": L[f"lag.{a}_vs_{b}.l0_7.diff"]["value"] for a, b in PAIRS},
               accum=dict(mean=L["accum.winter_wheat.l0_7.gain_m6_vs_benchmark.mean"]["value"], ci=L["accum.winter_wheat.l0_7.gain_m6_vs_benchmark.ci"]["value"]),
               cv={c: dict(mean=L[f"cv.{INDEX}.{c}.l0_7.m03.eval.cvr2_block"]["value"], ci=L[f"cv.{INDEX}.{c}.l0_7.m03.eval.cvr2_block.ci"]["value"]) for c in CROPS})
    per_state = {}
    for s in sorted(Uall):
        Ux, cx = draws_on(Uall - {s}); row = {}
        lg = {}
        for c in RIDGE_CROPS:
            fips, Fc, lay = lagin[c]; st = fips // 1000
            W = np.vstack([(st != s).astype(float)[None], mult(Ux, cx, st)])
            lg[c] = lag_abs(ridge_fit(Fc, lay, W))
        for a, b in PAIRS:
            dd = lg[a] - lg[b]; row[f"{a}_vs_{b}"] = dict(diff=float(dd[0]), ci=cib(dd[1:]))
        keep = wf // 1000 != s
        row["accum.winter_wheat"] = dict(mean=float(np.nanmean(dg[keep])), ci=ci95(bmean(np.where(keep, dg, np.nan), mult(Ux, cx, wf // 1000))))
        for c in CROPS:
            fips, v = q[c]; kp = fips // 1000 != s
            row[f"cv.{c}"] = dict(mean=float(np.nanmean(v[kp])), ci=ci95(bmean(np.where(kp, v, np.nan), mult(Ux, cx, fips // 1000))),
                                  n_states_left=int(len(set(fips[kp] // 1000))))
        per_state[int(s)] = row
        log(f"state {s} ({time.time() - t0:.0f}s)")
    claims = {}
    def summarize(name, recv, getter):
        shifts = {s: getter(r)[0] - recv for s, r in per_state.items()}
        s_big = max(shifts, key=lambda s: abs(shifts[s]))
        crossing = [s for s, r in per_state.items() if not excl0(getter(r)[1])]
        claims[name] = dict(record=recv, largest_shift=shifts[s_big], largest_shift_state=s_big, states_bringing_zero=crossing,
                            drops=bool(crossing))
    for a, b in PAIRS:
        summarize(f"{a}_vs_{b}", rec["contrasts"][f"{a}_vs_{b}"]["diff"], lambda r, k=f"{a}_vs_{b}": (r[k]["diff"], r[k]["ci"]))
    summarize("accum.winter_wheat", rec["accum"]["mean"], lambda r: (r["accum.winter_wheat"]["mean"], r["accum.winter_wheat"]["ci"]))
    for c in CROPS:
        if excl0(rec["cv"][c]["ci"]):
            summarize(f"cv.{c}", rec["cv"][c]["mean"], lambda r, k=f"cv.{c}": (r[k]["mean"], r[k]["ci"]))
            claims[f"cv.{c}"]["min_states_left"] = min(r[f"cv.{c}"]["n_states_left"] for r in per_state.values())
    dump(dict(item="", plant=plant, gate=gate, gate_pass=True, record=rec, claims=claims, per_state=per_state), "further1.json")

def mbb_diff(x, t0, rng, nboot=2000, seg=36, blk=12):
    a, b = x[t0 - seg:t0], x[t0:t0 + seg]
    starts = seg - blk + 1
    def res(v):
        s = rng.integers(0, starts, size=(nboot, seg // blk))
        return np.stack([v[s[:, j, None] + np.arange(blk)[None]] for j in range(seg // blk)], 1).reshape(nboot, -1).mean(1)
    rb, ra = res(b), res(a)
    d = rb - ra
    return dict(diff=float(b.mean() - a.mean()), ci=ci95(d))

def stage_further5():
    ins = check_inputs([G1, G28, "cropfrac_0p1_1950_2021.npz", BP.MASK])
    dom = domain(); _, w5 = cell_weights(); w = np.where(dom, w5, 0.0)
    def nat(X):
        ok = np.isfinite(X) & (w > 0)[None]
        return (np.where(ok, X, 0.0) @ w) / (ok.astype(float) @ w)
    s07 = nat(nc(G1, "index")); s28 = nat(nc(G28, V28))
    assert len(s28) == T * 12 and np.isfinite(s28).all() and np.isfinite(s07).all()
    dates = {"1981-01": (1981 - Y0) * 12, "2001-01": (2001 - Y0) * 12}

    phi = float(np.corrcoef(s28[:-1], s28[1:])[0, 1]); sd = float(np.std(s28))
    sp = np.random.SeedSequence(SEEDS["further5"]).spawn(2)
    e = np.random.default_rng(sp[0]).standard_normal(T * 12) * sd * np.sqrt(1 - phi ** 2)
    ar = np.zeros(T * 12); ar[0] = e[0] / np.sqrt(1 - phi ** 2)
    for i in range(1, T * 12):
        ar[i] = phi * ar[i - 1] + e[i]
    prng = np.random.default_rng(sp[1])
    arm1 = mbb_diff(ar + 0.3 * (np.arange(T * 12) >= dates["1981-01"]), dates["1981-01"], prng)
    x2 = ar + 0.3 * (np.arange(T * 12) >= (1990 - Y0) * 12)
    arm2 = {k: mbb_diff(x2, t, prng) for k, t in dates.items()}
    plant = dict(phi=phi, sd=sd, arm1_1981=arm1, arm1_pass=excl0(arm1["ci"]), arm2=arm2,
                 arm2_pass=all(not excl0(v["ci"]) for v in arm2.values()))
    plant["pass_"] = bool(plant["arm1_pass"] and plant["arm2_pass"]); log(json.dumps(jsonable(plant)))
    out = dict(item="", plant=plant, inputs=ins, source_quotes=[
        "The production started with data from the year 2001 (stream-1)", "the back extension from 1950 to 1980 (stream-3)",
        "For the stream starting in 1981 (stream-2)"])
    if plant["pass_"]:
        rng = np.random.default_rng(SEEDS["further5"])
        out["tests"] = {}
        for nm, x in (("l0_28", s28), ("l0_28_minus_l0_7", s28 - s07)):
            out["tests"][nm] = {}
            for k, t in dates.items():
                r = mbb_diff(x, t, rng); r["step"] = excl0(r["ci"]); out["tests"][nm][k] = r
        log(json.dumps(jsonable(out["tests"])))
    dump(out, "further5.json")

def stage_manifest():
    files = sorted(f for f in os.listdir(OUT) if f.endswith(".json") and f != "MANIFEST.json")
    man = dict(script=dict(path="code/further_analyses.py", sha256=sha(os.path.abspath(__file__))),
               files={f: sha(os.path.join(OUT, f)) for f in files}, inputs_nas_sha256=INPUT_SHA,
               inputs_local={p: sha(p) for p in (f"{R2}/panel/county_set.csv", f"{R2}/panel/crop_month_by_county.csv",
                                                 f"{R2}/statistics/coupling_per_county.csv.gz", f"{R2}/statistics/cv_per_county.csv.gz",
                                                 f"{R2}/diagnostics/flash.json", f"{R2}/diagnostics/flash_per_year_{INDEX}.json",
                                                 f"{R2}/diagnostics/region_membership.csv", f"{R2}/panel/irrigated_share_by_county.csv",
                                                 f"{R2}/diagnostics/national_corn_{INDEX}_m03_eval_by_year.csv", T2M)},
               ledger_sha256_at_manifest=sha(LEDGER))
    dump(man, "MANIFEST.json")

import county_panel as BP
assert BP.INDEX == INDEX
G1, G6, G28, V28 = BP.BOX.format(L="swvl1", w=1), BP.BOX.format(L="swvl1", w=6), BP.BOX.format(L="l0028", w=1), "index"

def _index_pin(n):
    with open(os.path.join(BP.INDEX_DIR, "SHA256SUMS.txt")) as fh:
        return dict(l.split()[::-1] for l in fh if l.strip())[n]

if __name__ == "__main__":
    dict(k7=stage_k7, k3=stage_k3, k5=stage_k5, k1k2=stage_k1k2, further2=stage_further2, further6=stage_further6, further9=stage_further9, k4=stage_k4,
         further7=stage_further7, ridge=stage_ridge, further1=stage_further1, further5=stage_further5, manifest=stage_manifest)[sys.argv[1]]()
