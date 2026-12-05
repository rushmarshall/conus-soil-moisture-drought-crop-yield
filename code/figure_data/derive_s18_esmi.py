#!/usr/bin/env python3
"""Values behind Figure S18: the ERA5-Land 0-7 cm ESMI against the SPI, ESA CCI, GLEAM and the 0-28 cm ESMI.

What Figure S10 does not show, computed from the inputs of the analysis with the package's own code:
  full      1950-2021, the moisture-yield sample of each crop (county-years with a yield, the ESMI and the SPI at the
            evaluation month; counties with 20 or more such years): county r of the ESMI at 1, 3 and 6 months against
            the standardized precipitation index (SPI) at 1 to 12 months, the SPI of Text S1 (gain_covariates.spi:
            ERA5-Land county-month precipitation, gamma with the probability of zero per county and calendar month,
            1991-2020), and drought agreement at -1.0 or below (pooled county-years) at matched periods.
  products  1980-2014, the common county-year sample of Figure S10 (multi_dataset.samples): county r of the ESMI against
            ESA CCI, GLEAM surface, GLEAM root zone, the ERA5-Land 0-28 cm ESMI and the SPI at 1, 3 and 6 months, and
            drought agreement at -1.0 or below, with each index's share of county-years at or below -1.0.
  merge     results/figure_S18/s18_values.json from the two parts.
Gates (each stage refuses before writing): full: the SPI reproduces results/statistics/gain_spi.json spi_check (1e-12);
products: county_arrays.npz equals its SHA256SUMS line under $CH1_WORK/multi_dataset/<version>, and the 3-month medians
reproduce multi_dataset.idxcorr.<index>.<crop>.median of data/printed_values.csv (1e-12).
Negative control in each stage: the comparison index with years permuted within each county gives a median county r
within 0.05 of zero and a Jaccard within 0.02 of the overlap expected from the two marginal shares; the real pair must
not pass that permuted control. keys() builds the s18e.* values of data/printed_values.csv from results/figure_S18/s18_values.json.
Usage: python code/figure_data/derive_s18_esmi.py full|products|merge
"""
import os, sys, json, hashlib, time
sys.dont_write_bytecode = True
import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from paths import RESULTS, published_values  # noqa: E402

OUT = os.path.join(RESULTS, "figure_S18")
THR = -1.0                       # the drought threshold of the Methods: an ESMI of -1.0 or below
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
SPI_K = tuple(range(1, 13))
WIN = (1, 3, 6)
TOL = 1e-12


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def corr_rows(X, Y):
    ok = np.isfinite(X) & np.isfinite(Y); n = ok.sum(1)
    Xz, Yz = np.where(ok, X, 0.0), np.where(ok, Y, 0.0)
    mx, my = Xz.sum(1) / np.maximum(n, 1), Yz.sum(1) / np.maximum(n, 1)
    dx, dy = np.where(ok, X - mx[:, None], 0.0), np.where(ok, Y - my[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (dx * dy).sum(1) / np.sqrt((dx * dx).sum(1) * (dy * dy).sum(1)), n


def agree(E, O, m):
    """Drought agreement on the county-years in m: shares at or below THR, Jaccard, hit rate, chance overlap."""
    e, o = (E <= THR) & m, (O <= THR) & m
    N, ne, no, nb = int(m.sum()), int(e.sum()), int(o.sum()), int((e & o).sum())
    pe, po = ne / N, no / N
    return dict(county_years=N, share_esmi=pe, share_other=po, both=nb, either=int((e | o).sum()),
                jaccard=nb / max(int((e | o).sum()), 1), hit=nb / max(ne, 1),
                jaccard_chance=pe * po / (pe + po - pe * po), hit_chance=po)


def permute_within(X, m, seed):
    rng = np.random.default_rng(seed); X = X.copy()
    for i in range(len(X)):
        j = np.nonzero(m[i])[0]
        X[i, j] = X[i, rng.permutation(j)]
    return X


def control(E, O, m, seed):
    """Negative control: years permuted within each county; returns (median r, Jaccard minus chance)."""
    P = permute_within(O, m, seed)
    r, n = corr_rows(np.where(m, E, np.nan), np.where(m, P, np.nan))
    a = agree(E, P, m)
    return float(np.nanmedian(np.where(n >= 20, r, np.nan))), a["jaccard"] - a["jaccard_chance"]


def control_pass(med, dj):
    return abs(med) < 0.05 and abs(dj) < 0.02


def save(obj, name):
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, name + ".part")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o)))
    os.replace(tmp, os.path.join(OUT, name))


# ------------------------------------------------------------------ 1950-2021: the ESMI against the SPI
def stage_full():
    import county_statistics as B
    import gain_covariates as G
    assert B.Y0 == 1950 and B.Y1 == 2021 and B.INDEX == "esmi" and G.BASE == (1991, 2020)
    G.spi_selftest()
    gspi = json.load(open(os.path.join(RESULTS, "statistics", "gain_spi.json")))
    panel = B.load_panel()
    out = dict(item="ESMI 0-7 cm against the SPI at the evaluation month, 1950-2021", crops={}, gate={}, control={})
    for c in CROPS:
        cols = ["Yield"] + [f"esmi_swvl1_m{w:02d}__eval" for w in WIN]
        fips, st, A = B.crop_arrays(panel, c, cols)
        evm = B.panel_eval(panel, c, fips)
        P = G.climate("precip_mm", fips)
        S = {k: G.spi(P, k) for k in SPI_K}
        yr = B.Y0 + np.arange(P.shape[1]) // 12; b = (yr >= 1991) & (yr <= 2020)
        mcm = [np.nanmean(S[1][:, b][:, m::12], 1) for m in range(12)]; scm = [np.nanstd(S[1][:, b][:, m::12], 1) for m in range(12)]
        med_m, med_s = float(np.nanmedian(np.concatenate(mcm))), float(np.nanmedian(np.concatenate(scm)))
        ref = gspi["spi_check"][c]
        dev = max(abs(med_m - ref["median_baseline_mean_spi1"]), abs(med_s - ref["median_baseline_sd_spi1"]))
        out["gate"][f"spi_check.{c}"] = (bool(dev <= TOL), dev)
        X = {k: B.at_lag(S[k], evm, 0) for k in SPI_K}
        y_ok = np.isfinite(A["Yield"])
        cc = dict(n_counties_panel=int(len(fips)), r_median={}, r_quartiles={}, agreement={}, counties={}, county_years={})
        for w in WIN:
            E = A[f"esmi_swvl1_m{w:02d}__eval"]
            for k in SPI_K:
                m = y_ok & np.isfinite(E) & np.isfinite(X[k])
                r, n = corr_rows(np.where(m, E, np.nan), np.where(m, X[k], np.nan))
                r = np.where(n >= 20, r, np.nan)
                cc["r_median"][f"m{w:02d}.spi{k:02d}"] = float(np.nanmedian(r))
                if k == w:
                    keep = np.isfinite(r)
                    mk = m & keep[:, None]
                    cc["r_quartiles"][f"m{w:02d}"] = np.nanpercentile(r, [25, 50, 75]).tolist()
                    cc["agreement"][f"m{w:02d}"] = agree(E, X[k], mk)
                    cc["counties"][f"m{w:02d}"] = int(keep.sum()); cc["county_years"][f"m{w:02d}"] = int(mk.sum())
                    if w == 6:
                        cc["map"] = dict(fips=fips[keep].astype(int).tolist(), r=r[keep].tolist())
                        de, ds = (E <= THR) & mk, (X[k] <= THR) & mk     # county Jaccard of drought years (map row 3)
                        both, eith = (de & ds).sum(1), (de | ds).sum(1)
                        kj = keep & (eith > 0)
                        cc["jmap"] = dict(fips=fips[kj].astype(int).tolist(), jaccard=(both[kj] / eith[kj]).tolist(),
                                          n_no_drought_either=int((keep & (eith == 0)).sum()))
                        cc["share_r_ge_0.5"] = float(np.mean(r[keep] >= 0.5))
                    if w == 6 and c == "corn":
                        med0, dj = control(E, X[k], mk, 20261205)
                        out["control"]["permuted_spi06.corn"] = dict(median_r=med0, jaccard_minus_chance=dj, passes=control_pass(med0, dj))
                        out["gate"]["negative_control.corn"] = (bool(control_pass(med0, dj)), [med0, dj])
                        real = cc["agreement"]["m06"]
                        out["gate"]["real_fails_control.corn"] = (not control_pass(cc["r_median"]["m06.spi06"], real["jaccard"] - real["jaccard_chance"]), None)
        cc["best_spi_period"] = {f"m{w:02d}": int(max(SPI_K, key=lambda k: cc["r_median"][f"m{w:02d}.spi{k:02d}"])) for w in WIN}
        out["crops"][c] = cc
        print(time.strftime("%H:%M:%S"), c, json.dumps({k: v for k, v in cc.items() if k not in ("map", "r_median")})[:400], flush=True)
    out["pass_"] = all(g[0] for g in out["gate"].values())
    assert out["pass_"], out["gate"]
    out["provenance"] = dict(code="code/figure_data/derive_s18_esmi.py full",
                             spi="code/gain_covariates.py spi() (imported), ERA5-Land precip_mm",
                             climate=dict(file=os.path.basename(G.CLIM), sha256=sha(G.CLIM)),
                             panel=dict(file="county_panel_r2.parquet", sha256=sha(os.path.join(B.DATA, "county_panel_r2.parquet"))),
                             sample="crop panel county-years with Yield, ESMI and SPI finite at the evaluation month; counties with >= 20 such years",
                             threshold=THR, date=time.strftime("%Y-%m-%d %H:%M"))
    save(out, "s18_full.json")


# ------------------------------------------------------------------ 1980-2014: the ESMI against the products and the SPI
def stage_products():
    import multi_dataset as H
    import county_statistics as BS
    import gain_covariates as G
    N = published_values()
    out = dict(item="ESMI 0-7 cm against the comparison indices at the evaluation month, 1980-2014, Fig. S10's common sample",
               crops={}, gate={}, control={})
    npz = os.path.join(H.WD, "county_arrays.npz")
    sums = open(os.path.join(H.NAS_OUT, "SHA256SUMS.txt")).read()
    h = sha(npz)
    out["gate"]["county_arrays_sha256"] = (f"{h}  county_arrays.npz" in sums, h)
    arr = H.load_arrays(); S = H.samples(arr); evm = H.county_set()
    B = BS
    REF, COMP = H.REF, ("cci", "gleam_sms", "gleam_smrz", "e5esmi_l0_28")
    for c in CROPS:
        fips = arr[("fips", c)]
        assert np.array_equal(fips, evm[c].index.values)
        P = G.climate("precip_mm", fips)                      # 1950-2021, so the SPI keeps its 1991-2020 fit
        e = evm[c].values.astype(float)
        cc = dict(r_median={}, r_quartiles={}, agreement={}, counties={}, county_years={})
        for w in WIN:
            spi_w = B.at_lag(G.spi(P, w), e, 0)[:, H.W0 - B.Y0:H.W1 - B.Y0 + 1]
            m0 = S[(c, w)]
            Y = arr[(c, "yield_anomaly")]
            ry, _, _, _ = BS.family_stats(np.where(m0, arr[(c, REF, w)], np.nan), np.where(m0, Y, np.nan))
            inS = np.isfinite(ry)
            E = arr[(c, REF, w)]
            for s in COMP + ("spi",):
                O = spi_w if s == "spi" else arr[(c, s, w)]
                m = m0 & np.isfinite(O)
                r, n = corr_rows(np.where(m, O, np.nan), np.where(m, E, np.nan))
                r = np.where(inS & (n >= 20), r, np.nan)
                keep = np.isfinite(r); mk = m & keep[:, None]
                cc["r_median"][f"{s}.m{w:02d}"] = float(np.nanmedian(r))
                cc["r_quartiles"][f"{s}.m{w:02d}"] = np.nanpercentile(r, [25, 50, 75]).tolist()
                cc["agreement"][f"{s}.m{w:02d}"] = agree(E, O, mk)
                cc["counties"][f"{s}.m{w:02d}"] = int(keep.sum()); cc["county_years"][f"{s}.m{w:02d}"] = int(mk.sum())
                if w == 3 and s != "spi":                       # positive control: Fig. S10's published 3-month medians
                    rr, _ = BS.corr_rows(np.where(m0, arr[(c, s, 3)], np.nan), np.where(m0, arr[(c, REF, 3)], np.nan))
                    v = float(np.nanmedian(np.where(inS, rr, np.nan)))
                    k_ = f"multi_dataset.idxcorr.{s}.{c}.median"
                    out["gate"][f"idxcorr.{s}.{c}"] = (bool(abs(v - N[k_]["value"]) <= TOL and abs(v - cc["r_median"][f"{s}.m03"]) <= TOL),
                                                       [v, N[k_]["value"], cc["r_median"][f"{s}.m03"]])
                if w == 3 and s == "cci":
                    cc["map"] = dict(fips=fips[keep].astype(int).tolist(), r=r[keep].tolist())
                if w == 3 and s == "cci" and c == "corn":
                    med0, dj = control(E, O, mk, 20261206)
                    out["control"]["permuted_cci03.corn"] = dict(median_r=med0, jaccard_minus_chance=dj, passes=control_pass(med0, dj))
                    out["gate"]["negative_control.corn"] = (bool(control_pass(med0, dj)), [med0, dj])
                    a = cc["agreement"]["cci.m03"]
                    out["gate"]["real_fails_control.corn"] = (not control_pass(cc["r_median"]["cci.m03"], a["jaccard"] - a["jaccard_chance"]), None)
            cc["share_esmi_le_thr"] = cc.get("share_esmi_le_thr", {})
            mm = m0 & inS[:, None]
            cc["share_esmi_le_thr"][f"m{w:02d}"] = float(((E <= THR) & mm).sum() / mm.sum())
        out["crops"][c] = cc
        print(time.strftime("%H:%M:%S"), c, json.dumps(cc["r_median"])[:500], flush=True)
    out["pass_"] = all(g[0] for g in out["gate"].values())
    assert out["pass_"], out["gate"]
    out["provenance"] = dict(code="code/figure_data/derive_s18_esmi.py products",
                             county_arrays=dict(file="county_arrays.npz", sha256=h),
                             sample="multi_dataset.samples (common county-years of the five series, >= 20 years), counties with a finite reference r (inS), 1980-2014",
                             spi="gain_covariates.spi() on ERA5-Land precip_mm 1950-2021 (1991-2020 fit), read at eval_month_noirr of results/panel/county_set.csv",
                             climate=dict(file=os.path.basename(G.CLIM), sha256=sha(G.CLIM)),
                             threshold=THR, date=time.strftime("%Y-%m-%d %H:%M"))
    save(out, "s18_products.json")


def stage_merge():
    a, b = (json.load(open(os.path.join(OUT, n))) for n in ("s18_full.json", "s18_products.json"))
    assert a["pass_"] and b["pass_"]
    save(dict(full_1950_2021=a, products_1980_2014=b,
              provenance=dict(parts={n: sha(os.path.join(OUT, n)) for n in ("s18_full.json", "s18_products.json")},
                              code="code/figure_data/derive_s18_esmi.py merge", date=time.strftime("%Y-%m-%d %H:%M"))),
         "s18_values.json")


# ------------------------------------------------------------------ the s18e.* keys of data/printed_values.csv
NAMES = {"spi": "SPI", "cci": "ESA CCI", "gleam_sms": "GLEAM surface", "gleam_smrz": "GLEAM root zone",
         "e5esmi_l0_28": "ERA5-Land 0-28 cm ESMI"}
CNAME = {"corn": "Corn", "soybean": "Soybean", "winter_wheat": "Winter wheat", "cotton": "Cotton", "sorghum": "Sorghum"}
SRC = "data/results/s18_values.json"


def keys(V=None):
    """key -> dict(value, unit, n, definition, source) for every s18e.* value, from results/figure_S18/s18_values.json."""
    V = V or json.load(open(os.path.join(OUT, "s18_values.json")))
    A, B = V["full_1950_2021"], V["products_1980_2014"]
    K = {}

    def put(k, v, n, d, unit=""):
        K[k] = dict(value=v, unit=unit, n=n, definition=d, source=SRC)
    for c in CROPS:
        cc = A["crops"][c]
        for w in WIN:
            m, a = f"m{w:02d}", cc["agreement"][f"m{w:02d}"]
            n = cc["counties"][m]; base = f"s18e.full.{c}.{m}"
            pre = f"{CNAME[c]}, 1950-2021, {w}-month ESMI 0-7 cm and {w}-month SPI at the evaluation month"
            put(base + ".r_median", cc["r_median"][f"{m}.spi{w:02d}"], n, pre + ": median over counties of the county r between the two indices")
            put(base + ".r_quartiles", cc["r_quartiles"][m], n, pre + ": 25th, 50th and 75th percentiles of county r")
            for q, d in (("jaccard", "Jaccard of county-years at or below -1.0 (both over either), pooled"),
                         ("jaccard_chance", "Jaccard expected from the two shares alone, pA pB / (pA + pB - pA pB)"),
                         ("hit", "share of ESMI county-years at or below -1.0 with the SPI also at or below -1.0"),
                         ("share_esmi", "share of county-years with the ESMI at or below -1.0"),
                         ("share_other", "share of county-years with the SPI at or below -1.0")):
                put(f"{base}.{q}", a[q], a["county_years"], pre + ": " + d)
            put(base + ".best_spi_months", cc["best_spi_period"][m], n, f"{CNAME[c]}, 1950-2021: SPI accumulation period (1 to 12 months) of highest median county r with the {w}-month ESMI")
        put(f"s18e.full.{c}.m06.jaccard_county_median", float(np.median(cc["jmap"]["jaccard"])), len(cc["jmap"]["jaccard"]),
            f"{CNAME[c]}, 1950-2021: median over counties of the county Jaccard of 6-month ESMI and SPI drought years (at or below -1.0)")
        put(f"s18e.full.{c}.m06.share_r_ge_0p5", cc["share_r_ge_0.5"], cc["counties"]["m06"], f"{CNAME[c]}, 1950-2021: share of counties with r of 0.5 or more between the 6-month ESMI and SPI")
    for w in WIN:
        m = f"m{w:02d}"
        M = np.array([[A["crops"][c]["r_median"][f"{m}.spi{k:02d}"] for k in SPI_K] for c in CROPS]).mean(0)
        put(f"s18e.full.cropmean.{m}.peak_spi_months", int(SPI_K[int(np.argmax(M))]), len(CROPS), f"1950-2021: SPI period of the highest mean over the five crops of the median county r with the {w}-month ESMI (panel o dot)")
        put(f"s18e.full.cropmean.{m}.peak_r", float(M.max()), len(CROPS), f"1950-2021: that highest crop-mean median county r with the {w}-month ESMI")
    for c in CROPS:
        cc = B["crops"][c]
        for w in WIN:
            m = f"m{w:02d}"
            put(f"s18e.h332.{c}.{m}.share_esmi", cc["share_esmi_le_thr"][m], cc["county_years"][f"cci.{m}"], f"{CNAME[c]}, 1980-2014, Fig. S10 sample: share of county-years with the {w}-month ESMI 0-7 cm at or below -1.0")
            for s in NAMES:
                k = f"{s}.{m}"; a = cc["agreement"][k]; base = f"s18e.h332.{c}.{s}.{m}"
                pre = f"{CNAME[c]}, 1980-2014, Fig. S10 common sample, {w}-month ESMI 0-7 cm and the {w}-month {NAMES[s]} at the evaluation month"
                put(base + ".r_median", cc["r_median"][k], cc["counties"][k], pre + ": median over counties of the county r between the two indices")
                for q, d in (("jaccard", "Jaccard of county-years at or below -1.0, pooled"), ("jaccard_chance", "Jaccard expected from the two shares alone"),
                             ("hit", "share of ESMI county-years at or below -1.0 with the other index also at or below -1.0"),
                             ("share_other", "share of county-years with the other index at or below -1.0 (the chance hit rate)")):
                    put(f"{base}.{q}", a[q], a["county_years"], pre + ": " + d)
    return K


if __name__ == "__main__":
    dict(full=stage_full, products=stage_products, merge=stage_merge)[sys.argv[1]]()
