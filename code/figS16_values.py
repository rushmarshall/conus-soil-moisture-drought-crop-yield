
"""Values behind Figure S16: drought classes of the 1- and 6-month index.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
R2 = ROOT
DIAG_DIR = os.path.join(RESULTS, "diagnostics")
PAPERS = ROOT
COUNTY_SHP = os.path.join(SOURCE, "census_counties", "cb_2022_us_county_500k.shp")
PLANT = os.environ.get("CH1_DROUGHT_CLASSES_PLANT", "")
sys.path.insert(0, os.path.join(ROOT, "code"))
import county_panel as BP

INDEX = "esmi"
assert INDEX == BP.INDEX, (INDEX, BP.INDEX)
G1, G6 = BP.BOX.format(L="swvl1", w=1), BP.BOX.format(L="swvl1", w=6)
INPUTS = {
    "cropfrac_0p1_1950_2021.npz": PIN("a5fc01f385759ae8462ce44a988ab6c92a4f60bcdfc51379a02673834f43f38c"),
}
Y0, Y1 = 1950, 2021
YEARS = np.arange(Y0, Y1 + 1)
MAP_YEARS = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020]
EPOCHS = ((1950, 1985), (1986, 2021))
CLASSES = ("normal", "flash", "persistent", "balanced")
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
NR, NC = 261, 590
LAT = np.round(49.9 - 0.1 * np.arange(NR), 1)
LON = np.round(-125.3 + 0.1 * np.arange(NC), 1)
AREA_W = np.repeat(np.cos(np.deg2rad(LAT)), NC)
REC_INSET_EDGES = (6.0, 12.0)
REGIONS = {
    "Corn Belt": (17, 18, 19, 26, 27, 29, 39, 55), "Gt Plains": (20, 31, 38, 40, 46, 48),
    "Delta/SE": (1, 5, 12, 13, 21, 22, 28, 37, 45, 47, 51, 54),
    "Eastern": (9, 10, 11, 23, 24, 25, 33, 34, 36, 42, 44, 50), "West": (4, 6, 8, 16, 30, 32, 35, 41, 49, 53, 56)}
TOL_B4 = 1e-4

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()

def augusts(work, name, years=YEARS):
    import netCDF4
    with netCDF4.Dataset(os.path.join(work, name)) as d:
        var = [v for v in d.variables if v not in ("time", "lat", "lon", "number")][0]
        v = d[var]
        assert np.abs(np.asarray(d["lat"][:]) - LAT).max() < 1e-4 and np.abs(np.asarray(d["lon"][:]) - LON).max() < 1e-4
        t = [(y - Y0) * 12 + 7 for y in years]
        if v.dimensions[0] == "time":
            a = np.stack([np.ma.filled(v[i, :, :].astype(np.float32), np.nan) for i in t])
        else:
            a = np.stack([np.ma.filled(v[:, :, i].astype(np.float32), np.nan) for i in t])
    return a.reshape(len(years), -1).astype(np.float64)

def classify(s1, s6):
    flash = (s1 < s6 - 0.5) & (s1 < -1.0)
    pers = (s6 < s1 - 0.5) & (s6 < -1.0) & ~flash
    bal = (np.abs(s1 - s6) < 0.5) & ((s1 < -1.0) | (s6 < -1.0)) & ~flash & ~pers
    ok = np.isfinite(s1) & np.isfinite(s6)
    return dict(flash=flash & ok, persistent=pers & ok, balanced=bal & ok, normal=ok & ~(flash | pers | bal)), ok

def class_code(s1, s6, dom):
    a1 = np.where((s1 > -10) & (s1 < 10), s1, np.nan); a6 = np.where((s6 > -10) & (s6 < 10), s6, np.nan)
    cls, _ = classify(a1, a6)
    c = np.full(s1.shape, -1, np.int8)
    c[np.isfinite(a1)] = 0
    for k, n in enumerate(CLASSES[1:], 1):
        c[cls[n]] = k
    c[..., ~dom] = -1
    return c

def wshares(s1, s6, w):
    cls, ok = classify(s1, s6)
    den = ok @ w
    return np.stack([100 * (cls[n] @ w) / den for n in CLASSES], 1)

def area_shares(s1, s6, dom, wt=None):
    a1 = np.where((s1 > -10) & (s1 < 10), s1, np.nan); a6 = np.where((s6 > -10) & (s6 < 10), s6, np.nan)
    cls, _ = classify(a1, a6)
    wt = np.ones(dom.size) if wt is None else wt
    base = (np.isfinite(a1) & dom) @ wt
    out = {n: 100 * ((cls[n] & dom) @ wt) / base for n in ("flash", "persistent", "balanced")}
    out["normal"] = 100 - out["flash"] - out["persistent"] - out["balanced"]
    return np.stack([out[n] for n in CLASSES], -1)

def recurrence(s1, s6, dom):
    cls, ok = classify(s1, s6)
    n = ok.sum(0)
    r = np.where(n > 0, 100.0 * cls["flash"].sum(0) / np.maximum(n, 1), np.nan)
    return np.where(dom, r, np.nan)

def cell_regions():
    import geopandas as gpd
    from shapely.geometry import Point
    g = gpd.read_file(COUNTY_SHP)[["STATEFP", "geometry"]]
    g = g[~g.STATEFP.isin(["02", "15", "60", "66", "69", "72", "78"])].to_crs(4326)
    LO, LA = np.meshgrid(LON, LAT)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(LO.ravel(), LA.ravel()), crs=4326)
    j = gpd.sjoin(pts, g, how="left", predicate="within")
    j = j[~j.index.duplicated()]
    st = j["STATEFP"].reindex(range(len(pts))).astype(float).fillna(0).astype(int).values

    miss = np.nonzero(st == 0)[0]
    if miss.size:
        aea = "+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +datum=WGS84 +units=m"
        jn = gpd.sjoin_nearest(pts.iloc[miss].to_crs(aea), g.to_crs(aea), how="left")
        jn = jn[~jn.index.duplicated()]
        st[miss] = jn["STATEFP"].reindex(miss).astype(int).values
    m = {s: k for k, v in REGIONS.items() for s in v}
    return np.array([m.get(s, "") for s in st], dtype=object), st

def key(defn, value, unit, src="results/figure_S16/data/s8_values.json", n=None):
    e = dict(definition=defn, line="figS16_values.py", source=src, unit=unit, value=value)
    if n is not None:
        e["n"] = n
    return e

def sums_of(d):
    return dict(l.split()[::-1] for l in open(os.path.join(d, "SHA256SUMS.txt")) if l.strip())

def class_control():
    ctrl = json.load(open(os.path.join(DIAG_DIR, "class_control.json")))
    assert ctrl["pass"] is True, "REFUSED: class_control.json does not pass"
    s1, s6 = np.array([[-2.0, -0.5, -1.2, 0.5]]), np.array([[-0.5, -2.0, -1.3, 0.3]])
    wc = np.array([1.0, 2.0, 3.0, 4.0]); want = np.array([ctrl["expected"][n] for n in CLASSES])
    got = dict(wshares=wshares(s1, s6, wc)[0], area=area_shares(s1, s6, np.ones(4, bool), wc)[0])
    for k, v in got.items():
        assert np.abs(v - want).max() <= 1e-9, ("REFUSED: class control", k, v.tolist())
    sw = wshares(s6, s1, wc)[0]
    assert np.abs(sw - want).max() > 1e-9, "REFUSED: swapped class control was not caught"
    return dict(b4_pass=ctrl["pass"], expected=dict(zip(CLASSES, want.tolist())), swapped=dict(zip(CLASSES, sw.tolist())))

def main(work):

    sums = sums_of(BP.INDEX_DIR)
    INPUTS.update({n: sums[n] for n in (G1, G6, BP.MASK)})
    for n, h in INPUTS.items():
        got = sha(os.path.join(work, n))
        if PLANT == "hash" and n == G1:
            got = "0" * 64
        assert got == h, f"REFUSED: {n} sha256 {got[:12]} != manifest {h[:12]}"
    dom = BP.read_domain(os.path.join(work, BP.MASK))
    F = np.load(os.path.join(work, "cropfrac_0p1_1950_2021.npz"))
    assert [str(c) for c in F["crops"]] == list(CROPS)
    w = np.where(dom, F["frac"].mean(1).sum(0), 0.0)

    S = {INDEX: (augusts(work, G1), augusts(work, G6))}
    if PLANT == "swap":
        S[INDEX] = S[INDEX][::-1]

    sh = {INDEX: wshares(*S[INDEX], w)}
    gate = {}
    ref = np.array(json.load(open(os.path.join(DIAG_DIR, f"flash_per_year_{INDEX}.json")))["aug"])
    gate[f"b4_{INDEX}_maxdiff"] = float(np.abs(sh[INDEX] - ref).max())
    assert gate[f"b4_{INDEX}_maxdiff"] <= TOL_B4, f"REFUSED: August shares differ from by {gate[f'b4_{INDEX}_maxdiff']}"
    flash_json = json.load(open(os.path.join(DIAG_DIR, "flash.json")))
    assert abs(sh[INDEX].mean(0)[1] - flash_json[f"{INDEX}.aug"]["flash"]) <= TOL_B4

    gate["class_control"] = class_control()
    pm = {k: v[[y - Y0 for y in MAP_YEARS]] for k, v in (("s1", S[INDEX][0]), ("s6", S[INDEX][1]))}
    pm_cells = area_shares(pm["s1"], pm["s6"], dom)
    pm_area = area_shares(pm["s1"], pm["s6"], dom, AREA_W)
    if PLANT == "unweighted":
        pm_area = pm_cells

    iy = [y - Y0 for y in MAP_YEARS]
    cls8 = class_code(S[INDEX][0][iy], S[INDEX][1][iy], dom)
    sev8 = np.where(dom, np.minimum(S[INDEX][0][iy], S[INDEX][1][iy]), np.nan).astype(np.float32)
    rec = {INDEX: recurrence(*S[INDEX], dom)}

    for j in range(8):
        cnt = np.array([(cls8[j] == k).sum() for k in range(4)])
        assert cnt.sum() == (np.isfinite(pm["s1"][j]) & (np.abs(pm["s1"][j]) < 10) & dom).sum(), "class code base differs from the inset base"
        assert np.allclose(100 * cnt[1:] / cnt.sum(), pm_cells[j, 1:], atol=1e-6)
        wc = np.array([AREA_W[(cls8[j] == k)].sum() for k in range(4)])
        assert np.allclose(100 * wc / wc.sum(), pm_area[j], atol=1e-9), "REFUSED: area shares differ from the class codes"

    assert (np.rint(pm_area) != np.rint(pm_cells)).any(), "REFUSED: area weight leaves every inset integer unchanged"

    m = np.nansum(rec[INDEX] * w) / w[np.isfinite(rec[INDEX])].sum()
    gate[f"rec_{INDEX}_cropmean_minus_share"] = float(m - sh[INDEX].mean(0)[1])

    reg, stfp = cell_regions()
    names = list(REGIONS)
    from scipy.stats import mannwhitneyu
    cls_s, ok_s = classify(*S[INDEX])
    reg_out = {}
    for r in names:
        wr = np.where((reg == r) & dom, w, 0.0)
        den = ok_s @ wr
        ann = {n: 100 * (cls_s[n] @ wr) / den for n in ("flash", "persistent", "balanced")}
        e = {}
        for n, a in ann.items():
            lo = a[(YEARS >= EPOCHS[0][0]) & (YEARS <= EPOCHS[0][1])]; hi = a[(YEARS >= EPOCHS[1][0]) & (YEARS <= EPOCHS[1][1])]
            p = float(mannwhitneyu(hi, lo, alternative="two-sided").pvalue)
            e[n] = dict(full=float(a.mean()), early=float(lo.mean()), late=float(hi.mean()), change=float(hi.mean() - lo.mean()),
                        p=p, n_early=int(lo.size), n_late=int(hi.size))
        reg_out[r] = dict(n_cells=int(((reg == r) & dom).sum()), classes=e)
    unassigned = int((dom & (reg == "")).sum())
    okw = np.isfinite(S[INDEX][0]) & dom[None]
    nat1 = np.nansum(np.where(okw, S[INDEX][0], 0) * w, 1) / (okw @ w)
    ok6 = np.isfinite(S[INDEX][1]) & dom[None]
    nat6 = np.nansum(np.where(ok6, S[INDEX][1], 0) * w, 1) / (ok6 @ w)
    dr1 = 100 * ((S[INDEX][0] < -1.0) & okw) @ w / (okw @ w)
    dr6 = 100 * ((S[INDEX][1] < -1.0) & ok6) @ w / (ok6 @ w)

    def summ(a):
        v = a[np.isfinite(a)]
        return dict(mean=float(v.mean()), p05=float(np.percentile(v, 5)), p50=float(np.median(v)),
                    p95=float(np.percentile(v, 95)), min=float(v.min()), max=float(v.max()), n=int(v.size))
    rec_bands = (10.0, 20.0)
    def bands(a, b, wt=None):
        f = np.isfinite(a); v = a[f]; ww = np.ones(v.size) if wt is None else wt[f]
        return [float(100 * ww[x].sum() / ww.sum()) for x in (v < b[0], (v >= b[0]) & (v < b[1]), v >= b[1])]

    vals = dict(
        note="Figure S16 values; see figS16_values.py docstring for every definition.",
        index=INDEX, years=YEARS.tolist(), map_years=MAP_YEARS, epochs=EPOCHS, regions=names,
        aug_cropland_share={INDEX: sh[INDEX].tolist()},
        aug_cropland_mean={INDEX: dict(zip(CLASSES, sh[INDEX].mean(0).tolist()))},
        map_area_share={INDEX: pm_area.tolist()},
        map_cell_share={INDEX: pm_cells.tolist()},
        recurrence={INDEX: summ(rec[INDEX])},
        recurrence_bands_pct=rec_bands, recurrence_band_area={INDEX: bands(rec[INDEX], rec_bands, AREA_W)},
        region=reg_out, region_unassigned_cells=unassigned,
        national_aug_index=dict(m01=nat1.tolist(), m06=nat6.tolist()),
        national_aug_drought_area=dict(m01=dr1.tolist(), m06=dr6.tolist()),
        eval_month=dict((k, v) for k, v in flash_json.items()),
        gates=gate,

        recurrence_inset_edges_pct=list(REC_INSET_EDGES),
        recurrence_inset_band_area={INDEX: bands(rec[INDEX], REC_INSET_EDGES, AREA_W)},
        recurrence_inset_band_cells={INDEX: bands(rec[INDEX], REC_INSET_EDGES)},
    )
    if PLANT in ("hash", "swap", "unweighted"):
        raise SystemExit("PLANT NOT REFUSED")
    os.makedirs(DATA, exist_ok=True)
    np.savez_compressed(os.path.join(DATA, "s8_fields.npz"), lon=LON, lat=LAT, dom=dom, map_years=np.array(MAP_YEARS),
                        cls8=cls8, sev8=sev8.astype(np.float16), **{f"rec_{INDEX}": rec[INDEX].astype(np.float32)},
                        state_fips=stfp.astype(np.int16))
    with open(os.path.join(DATA, "s8_values.json"), "w") as f:
        json.dump(vals, f, indent=1)

    K = {}
    s = summ(rec[INDEX])
    K[f"s8.recurrence.{INDEX}.mean"] = key("mean over the domain cells of flash-drought recurrence, the percent of the 72 Augusts 1950-2021 in which a 0.1 degree cell is in the flash class, ESMI 0-7 cm", s["mean"], "% of Augusts", n=s["n"])
    K[f"s8.recurrence.{INDEX}.p95"] = key("95th percentile over the domain cells of that recurrence, ESMI 0-7 cm", s["p95"], "% of Augusts", n=s["n"])
    for r in names:
        for n, e in reg_out[r]["classes"].items():
            K[f"s8.region.{r.replace(' ', '_').replace('/', '_')}.{n}.change"] = key(f"{r}: late (1986-2021) minus early (1950-1985) mean cropland-weighted August {n}-class share, ESMI 0-7 cm; two-sided Mann-Whitney P {e['p']:.4g}", e["change"], "percentage points", n=72)

    import geopandas as gpd
    g = gpd.read_file(COUNTY_SHP)[["STATEFP", "geometry"]]
    g = g[~g.STATEFP.isin(["02", "15", "60", "66", "69", "72", "78"])].to_crs(4326)
    stt = g.dissolve(by="STATEFP").reset_index()
    stt["geometry"] = stt.geometry.simplify(0.01, preserve_topology=True)
    stt.to_parquet(os.path.join(DATA, "states_cb2022.parquet"))
    nat = g.dissolve()[["geometry"]]
    nat["geometry"] = nat.geometry.buffer(0).simplify(0.01, preserve_topology=True)
    nat.to_parquet(os.path.join(DATA, "nation_cb2022.parquet"))
    with open(os.path.join(DATA, "NUMBERS_keys.json"), "w") as f:
        json.dump(K, f, indent=1, sort_keys=True)
    print(json.dumps(dict(gates=gate, recurrence=vals["recurrence"], bands=vals["recurrence_inset_band_area"],
                          unassigned=unassigned, mean=vals["aug_cropland_mean"][INDEX]), indent=1))

if __name__ == "__main__":
    main(sys.argv[1])
