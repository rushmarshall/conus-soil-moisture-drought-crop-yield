
"""Drought diagnostics: areal extent, drought classes of the 1- and 6-month index, the national mean, the reference drought years and the regions.
Stages: plants, extent, flash, national, refyears, regions.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import county_panel as BP

DATA = (WORK + "/scratch/inputs")
GG = SOURCE + "/ggcmi_calendar/ggcmi-crop-calendar-phase3_2015soc_{c}_noirr.nc"
Y0, Y1 = 1950, 2021
LAYERS = ("swvl1", "swvl2", "swvl3", "l0028")
WINDOWS = (1, 3, 6)
INDEX = BP.INDEX
PERMONTH = {L: (BP.BOX, "index") for L in BP.INDEX_LAYERS}
DROUGHT = -1.0

NATMEAN_TOL, POOLED_SWING = 0.05, 0.5
PLANT_SWING = 1.0

N_REFYEARS = 4
REGIONS = {
    "Corn Belt": (17, 18, 19, 26, 27, 29, 39, 55), "Gt Plains": (20, 31, 38, 40, 46, 48),
    "Delta/SE": (1, 5, 12, 13, 21, 22, 28, 37, 45, 47, 51, 54),
    "Eastern": (9, 10, 11, 23, 24, 25, 33, 34, 36, 42, 44, 50), "West": (4, 6, 8, 16, 30, 32, 35, 41, 49, 53, 56)}
def pass_natmean(mx): return mx <= NATMEAN_TOL
def pass_planted_swing(mx): return mx >= POOLED_SWING
def pass_class_control(d): return all(abs(v) <= 1e-9 for v in d.values())
def pass_regions(n_unassigned, n_planted): return n_unassigned == 0 and n_planted > 0
def pass_recount(diff): return diff <= 1e-9

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "diagnostics")
PANEL_DIR = os.path.join(HERE, "..", "results", "panel")
NR, NC = 261, 590
LAT = np.round(49.9 - 0.1 * np.arange(NR), 1)
LON = np.round(-125.3 + 0.1 * np.arange(NC), 1)
NT = (Y1 - Y0 + 1) * 12
YR = Y0 + np.arange(NT) // 12
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
GCODE = dict(corn="mai", soybean="soy", winter_wheat="wwh", cotton="cot", sorghum="sor")
CLASSES = ("normal", "flash", "persistent", "balanced")

def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)

def save(obj, name):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

def grid(rel, var):
    import netCDF4
    with netCDF4.Dataset(os.path.join(DATA, rel)) as d:
        v = d[var]; a = np.ma.filled(v[:].astype(np.float32), np.nan); dims = v.dimensions
        la = d["lat"][:]
    assert np.abs(np.asarray(la) - LAT).max() < 1e-4
    a = a.reshape(a.shape[0], -1) if dims[0] in ("time", "t") else np.moveaxis(a, -1, 0).reshape(a.shape[-1], -1)
    return a[:NT].astype(np.float64)

def domain():
    return BP.read_domain(os.path.join(DATA, BP.MASK))

def crop_weights():
    F = np.load(os.path.join(DATA, "cropfrac_0p1_1950_2021.npz"))
    assert [str(c) for c in F["crops"]] == list(CROPS)
    fr = F["frac"].mean(1)
    return fr, fr.sum(0)

def wshare(mask, ok, w):
    num = (mask & ok) @ w; den = ok @ w
    return 100 * np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

def classify(s1, s6):
    flash = (s1 < s6 - 0.5) & (s1 < DROUGHT)
    pers = (s6 < s1 - 0.5) & (s6 < DROUGHT) & ~flash
    bal = (np.abs(s1 - s6) < 0.5) & ((s1 < DROUGHT) | (s6 < DROUGHT)) & ~flash & ~pers
    ok = np.isfinite(s1) & np.isfinite(s6)
    return dict(flash=flash & ok, persistent=pers & ok, balanced=bal & ok, normal=ok & ~(flash | pers | bal)), ok

def path(method, L, w):
    assert method == INDEX, method
    tmpl, var = PERMONTH[L]
    return tmpl.format(L=L, w=w), var.format(w=w)

def stage_extent():
    dom = domain(); _, w5 = crop_weights()
    w = np.where(dom, w5, 0.0)
    rows, keys = [], {}
    for method in (INDEX,):
        for L in [L for L in LAYERS if L in PERMONTH]:
            for wd in WINDOWS:
                X = grid(*path(method, L, wd))
                ok = np.isfinite(X) & dom[None]
                m = wshare(X < DROUGHT, ok, w)
                mu = wshare(X < DROUGHT, ok, dom.astype(float))
                ann = np.nanmean(m.reshape(-1, 12), 1); annu = np.nanmean(mu.reshape(-1, 12), 1)
                aug = m.reshape(-1, 12)[:, 7]
                i = int(np.nanargmax(ann))
                rec = dict(method=method, layer=L, ts=f"m{wd:02d}", mean=float(np.nanmean(ann)), max=float(ann[i]), max_year=int(Y0 + i),
                           august_mean=float(np.nanmean(aug)), unweighted_mean=float(np.nanmean(annu)),
                           unweighted_august_mean=float(np.nanmean(mu.reshape(-1, 12)[:, 7])))
                rows.append(rec)
                log(json.dumps(rec))
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "areal_extent.csv"), index=False)
    save(rows, "areal_extent.json")

def eval_month_grid(crop):
    import xarray as xr
    with xr.open_dataset(GG.format(c=GCODE[crop]), decode_times=False) as d:
        glat, glon, mat = d.lat.values, d.lon.values, d.maturity_day.values
    ii = np.abs(glat[None, :] - LAT[:, None]).argmin(1); jj = np.abs(glon[None, :] - LON[:, None]).argmin(1)
    m = mat[ii][:, jj] - 30
    m = np.where(np.isfinite(m), (m - 1) % 365 + 1, np.nan)
    starts = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    mon = np.where(np.isfinite(m), np.searchsorted(starts, np.nan_to_num(m, nan=1), side="left").clip(1, 12), 0)
    return mon.ravel().astype(int)

def class_shares(s1, s6, wcells, months):
    cls, ok = classify(s1, s6)
    out = np.full((Y1 - Y0 + 1, 4), np.nan)
    have = months > 0
    for y in range(Y1 - Y0 + 1):
        t = y * 12 + months[have] - 1
        cols = np.nonzero(have)[0]
        okc = ok[t, cols]; wc = wcells[cols]
        den = (okc * wc).sum()
        for k, c in enumerate(CLASSES):
            out[y, k] = 100 * (cls[c][t, cols] * wc).sum() / den if den > 0 else np.nan
    return out

def stage_flash():
    dom = domain(); fr, w5 = crop_weights()
    res = {}
    for method in (INDEX,):
        s1 = grid(*path(method, "swvl1", 1)); s6 = grid(*path(method, "swvl1", 6))
        aug = class_shares(s1, s6, np.where(dom, w5, 0.0), np.where(dom, 8, 0))
        res[f"{method}.aug"] = dict(zip(CLASSES, np.nanmean(aug, 0).tolist()))
        per_year = {"aug": aug.tolist()}
        tot = np.zeros(4); wsum = 0.0
        for ci, c in enumerate(CROPS):
            em = np.where(dom, eval_month_grid(c), 0)
            sh = class_shares(s1, s6, fr[ci], em)
            res[f"{method}.eval.{c}"] = dict(zip(CLASSES, np.nanmean(sh, 0).tolist()))
            wt = fr[ci][em > 0].sum()
            tot += np.nanmean(sh, 0) * wt; wsum += wt
            per_year[f"eval.{c}"] = sh.tolist()
        res[f"{method}.eval"] = dict(zip(CLASSES, (tot / wsum).tolist()))
        save(per_year, f"flash_per_year_{method}.json")
        log(f"flash {method}: aug {res[f'{method}.aug']}, eval {res[f'{method}.eval']}")
    save(res, "flash.json")

def stage_national():
    dom = domain(); _, w5 = crop_weights(); w = np.where(dom, w5, 0.0)
    out = {}
    X0 = grid(*path(INDEX, "swvl1", 1))
    cyc = PLANT_SWING * np.cos(2 * np.pi * ((np.arange(NT) % 12) + 1 - 7) / 12)
    for method, X in ((INDEX, X0), ("planted_swing", X0 + cyc[:, None])):
        ok = np.isfinite(X) & (w > 0)[None]
        nm = (np.where(ok, X, 0) @ w) / (ok @ w)
        base = (YR >= 1991) & (YR <= 2020)
        cal = [float(np.mean(nm[base & (np.arange(NT) % 12 == m)])) for m in range(12)]
        full = [float(np.mean(nm[np.arange(NT) % 12 == m])) for m in range(12)]
        out[method] = dict(by_month_1991_2020=cal, max_abs_1991_2020=float(np.max(np.abs(cal))), by_month_1950_2021=full,
                           max_abs_1950_2021=float(np.max(np.abs(full))))
    out["pass_permonth"] = pass_natmean(out[INDEX]["max_abs_1991_2020"])
    out["plant_swing_fires"] = bool(pass_planted_swing(out["planted_swing"]["max_abs_1991_2020"])
                                    and not pass_natmean(out["planted_swing"]["max_abs_1991_2020"]))
    out["pass"] = bool(out["pass_permonth"] and out["plant_swing_fires"])
    save(out, "national_mean.json"); log(json.dumps(out)[:600])

def stage_plants():
    s1 = np.tile([-2.0, -0.5, -1.2, 0.5], (NT, 1)); s6 = np.tile([-0.5, -2.0, -1.3, 0.3], (NT, 1))
    wc, mon = np.array([1.0, 2.0, 3.0, 4.0]), np.full(4, 8)
    want = dict(normal=40.0, flash=10.0, persistent=20.0, balanced=30.0)
    def diff(a, b):
        sh = np.nanmean(class_shares(a, b, wc, mon), 0)
        return {c: float(sh[k] - want[c]) for k, c in enumerate(CLASSES)}
    ctl, pl = diff(s1, s6), diff(s6, s1)
    out = dict(expected=want, control=ctl, planted_swapped=pl, pass_control=pass_class_control(ctl), planted_fails=not pass_class_control(pl))
    out["pass"] = bool(out["pass_control"] and out["planted_fails"])
    save(out, "class_control.json"); log(json.dumps(out)[:800])

def stage_refyears():
    import pandas as pd
    col = f"{INDEX}_swvl1_m03__eval"
    p = pd.read_parquet(os.path.join(DATA, "county_panel_r2.parquet"), columns=["FIPS", "crop", "year", "crop_area_km2", col])
    p = p[(p.crop == "corn") & p[col].notna() & (p.crop_area_km2 > 0)]
    g = p.groupby("year").apply(lambda d: np.average(d[col], weights=d.crop_area_km2), include_groups=False)
    g = g.loc[Y0:Y1]
    low = g.nsmallest(N_REFYEARS)
    out = dict(years=[int(y) for y in low.index], values=[float(v) for v in low.values], n_years=int(len(g)),
               fifth_lowest=dict(year=int(g.nsmallest(N_REFYEARS + 1).index[-1]), value=float(g.nsmallest(N_REFYEARS + 1).values[-1])))
    g.rename(f"national_corn_{INDEX}_m03_eval").to_csv(os.path.join(OUT, f"national_corn_{INDEX}_m03_eval_by_year.csv"))
    save(out, "refyears.json"); log(json.dumps(out))

def stage_regions():
    import pandas as pd
    cs = pd.read_csv(os.path.join(PANEL_DIR, "county_set.csv"))
    def count(reg):
        m = {s: k for k, v in reg.items() for s in v}
        a = cs.State_FIPS.map(m)
        return int(a.isna().sum()), a
    n0, a = count(REGIONS)
    planted = {k: v for k, v in REGIONS.items() if k != "West"}
    n1, _ = count(planted)
    states = [s for v in REGIONS.values() for s in v]
    cs["region"] = a
    cs[["crop", "FIPS", "State_FIPS", "region"]].to_csv(os.path.join(OUT, "region_membership.csv"), index=False)
    out = dict(n_series=len(cs), n_unassigned=n0, planted_west_removed_unassigned=n1, n_states=len(set(states)),
               states_once=len(states) == len(set(states)), per_crop_region=cs.groupby(["crop", "region"]).size().to_dict())
    out["pass"] = bool(pass_regions(n0, n1) and out["states_once"])
    out["per_crop_region"] = {f"{k[0]}|{k[1]}": int(v) for k, v in out["per_crop_region"].items()}
    save(out, "regions.json"); log(json.dumps({k: v for k, v in out.items() if k != "per_crop_region"}))

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    dict(plants=stage_plants, extent=stage_extent, flash=stage_flash, national=stage_national, refyears=stage_refyears,
         regions=stage_regions)[sys.argv[1]]()
