
"""County planted and harvested acreage from the NASS Quick Stats bulk crops file, and the acreage screen of the county sample.
Usage: acreage_screen.py DATA_DIR
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, gzip, hashlib, shutil, subprocess, time
import numpy as np
import pandas as pd
INDEX = "esmi"

PAPERS = ROOT
LEDGER_REL = "results/values.json"
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "further")
NAS_OUT = os.environ.get("CH1_ACREAGE_OUT", WORK + "/further/further4_nass")
QS_NAS = SOURCE + "/nass/qs.crops.txt.gz"
DATA = sys.argv[1]
SHA_QS = PIN("774d95eb6bb1197f7b708c75b1dac64ae6e04266f1d459b70d2dd401bfc34ac8")
SHA_PANEL = PIN("91cbca01bb875257e16cf1390ff981e5aa7c8929d2def990f4f0395a37d2becd")
EXTRACT_NAME = "nass_acreage_county_survey_1950_2021.tsv.gz"

CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
Y0, Y1 = 1950, 2021; T = Y1 - Y0 + 1
SEED, N_BOOT, MIN_JOINT = 20261116, 2000, 20
COL = f"{INDEX}_swvl1_m03"
SCREEN, AB_LO, AB_HI = 0.25, -0.05, 1.0
TOL, TOL_FULL = 1e-12, 1e-8
NASS_SERIES = {
    "corn": ("CORN - ACRES PLANTED", "CORN, GRAIN - ACRES HARVESTED", "CORN, SILAGE - ACRES HARVESTED"),
    "soybean": ("SOYBEANS - ACRES PLANTED", "SOYBEANS - ACRES HARVESTED", None),
    "winter_wheat": ("WHEAT, WINTER - ACRES PLANTED", "WHEAT, WINTER - ACRES HARVESTED", None),
    "cotton": ("COTTON, UPLAND - ACRES PLANTED", "COTTON, UPLAND - ACRES HARVESTED", None),
    "sorghum": ("SORGHUM - ACRES PLANTED", "SORGHUM, GRAIN - ACRES HARVESTED", "SORGHUM, SILAGE - ACRES HARVESTED"),
}
WANTED = {x for v in NASS_SERIES.values() for x in v if x}
OUT_COLS = ("SHORT_DESC", "STATE_FIPS_CODE", "COUNTY_ANSI", "YEAR", "VALUE")
KEEP = {"SOURCE_DESC": "SURVEY", "AGG_LEVEL_DESC": "COUNTY", "DOMAIN_DESC": "TOTAL", "REFERENCE_PERIOD_DESC": "YEAR"}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)

def extract(src, dst, drop_source=False):
    keep = {k: v for k, v in KEEP.items() if not (drop_source and k == "SOURCE_DESC")}
    p = subprocess.Popen(["gzip", "-cd", src], stdout=subprocess.PIPE)
    lines = iter(p.stdout)
    head = next(lines).decode().rstrip("\n").split("\t")
    assert len(head) == 39, ("header field count", len(head))
    ix = {n: head.index(n) for n in set(KEEP) | set(OUT_COLS)}
    seen, n_rows, n_bad, n_kept, n_dup, n_dup_conf = {}, 0, 0, 0, 0, 0
    with gzip.GzipFile(dst, "wb", mtime=0) as g:
        for raw in lines:
            n_rows += 1
            if b"ACRES" not in raw or b"COUNTY" not in raw:
                continue
            f = raw.decode("latin-1").rstrip("\n").split("\t")
            if len(f) != 39:
                n_bad += 1; continue
            if any(f[ix[k]].strip() != v for k, v in keep.items()) or f[ix["SHORT_DESC"]].strip() not in WANTED:
                continue
            y = f[ix["YEAR"]].strip()
            if not (y.isdigit() and Y0 <= int(y) <= Y1):
                continue
            out = [f[ix[c]] for c in OUT_COLS]
            key = (out[1].strip(), out[2].strip(), y, out[0].strip())
            if key in seen:
                n_dup += 1; n_dup_conf += seen[key] != out[4].strip()
            else:
                seen[key] = out[4].strip()
            g.write(("\t".join(out) + "\n").encode("latin-1")); n_kept += 1
    assert p.wait() == 0, "gzip -cd failed"
    return dict(header=head, rows_read=n_rows, rows_bad_field_count=n_bad, rows_kept=n_kept,
                duplicates=n_dup, duplicates_differing_value=n_dup_conf)

def corr(X, Y):
    ok = np.isfinite(X) & np.isfinite(Y); n = ok.sum(1)
    r = np.full(len(X), np.nan)
    for i in np.where(n >= 2)[0]:
        x, y = X[i, ok[i]], Y[i, ok[i]]
        dx, dy = x - x.mean(), y - y.mean()
        den = np.sqrt((dx * dx).sum() * (dy * dy).sum())
        r[i] = (dx * dy).sum() / den if den > 0 else np.nan
    return np.where(n >= MIN_JOINT, r, np.nan), n

def draw_counts(U):
    idx = np.random.default_rng(SEED).integers(0, len(U), size=(N_BOOT, len(U)))
    return np.stack([np.bincount(row, minlength=len(U)) for row in idx]).astype(float)

def boot_ci(v, U, cnt, st):
    f = np.isfinite(v)
    W = cnt[:, np.searchsorted(U, st[f])]
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (W @ v[f]) / W.sum(1)
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

def screen(x, y, Ab):
    have = np.isfinite(y); covered = have & np.isfinite(Ab); scr = covered & (Ab >= SCREEN)
    rs, _ = corr(x, np.where(scr, np.nan, y)); rab, nab = corr(x, Ab)
    return dict(rs=rs, rab=rab, have=have, covered=covered, scr=scr)

def g10(v):
    return np.array([float("%.10g" % a) if np.isfinite(a) else np.nan for a in v])

def crop_panel(P, c):
    p = P[P.crop == c]
    fips = np.sort(p.FIPS.unique()); ri = np.searchsorted(fips, p.FIPS.values); ti = p.year.values - Y0
    A = {}
    for k in ("yield_anomaly", f"{COL}__eval"):
        a = np.full((len(fips), T), np.nan); a[ri, ti] = p[k].values; A[k] = a
    return fips, fips // 1000, A

def nass(path):
    d = pd.read_csv(path, sep="\t", header=None, dtype=str, names=list(OUT_COLS))
    s, k = d.STATE_FIPS_CODE.str.strip(), d.COUNTY_ANSI.str.strip()
    ok = s.str.fullmatch(r"\d{1,2}") & k.str.fullmatch(r"\d{1,3}")
    d = d[ok].copy()
    d["FIPS"] = s[ok].astype(int) * 1000 + k[ok].astype(int)
    d["YEAR"] = pd.to_numeric(d.YEAR, errors="coerce")
    d["v"] = pd.to_numeric(d.VALUE.str.strip().str.replace(",", "", regex=False), errors="coerce")
    d = d[(d.YEAR >= Y0) & (d.YEAR <= Y1)]
    out = {}
    for c, (pl, hv, sil) in NASS_SERIES.items():
        names = [x for x in (pl, hv, sil) if x]
        sub = d[d.SHORT_DESC.isin(names)].drop_duplicates(["FIPS", "YEAR", "SHORT_DESC"])
        val = sub.pivot(index=["FIPS", "YEAR"], columns="SHORT_DESC", values="v")
        present = sub.assign(p=1).pivot(index=["FIPS", "YEAR"], columns="SHORT_DESC", values="p").notna()
        for x in names:
            if x not in val:
                val[x] = np.nan; present[x] = False
        harv = val[hv].to_numpy(float)
        if sil:
            pr, sv = present[sil].to_numpy(), val[sil].to_numpy(float)
            add = np.where(pr, sv, 0.0); harv = harv + np.where(pr & ~np.isfinite(sv), np.nan, add)
        p = val[pl].to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ab = np.where(p > 0, (p - harv) / p, np.nan)
        ab = np.where(np.isfinite(ab) & (ab >= AB_LO) & (ab <= AB_HI), ab, np.nan)
        t = val.index.to_frame(index=False); t["ab"] = ab
        out[c] = t
    return out

def ab_array(t, fips):
    A = np.full((len(fips), T), np.nan)
    m = t.FIPS.isin(fips).to_numpy()
    A[np.searchsorted(fips, t.FIPS.to_numpy()[m]), t.YEAR.to_numpy()[m].astype(int) - Y0] = t.ab.to_numpy()[m]
    return A

def compare(R, led):
    rows, flagged = {}, []
    for k, (v, n, rule) in R.items():
        a, b = np.atleast_1d(np.asarray(v, float)), np.atleast_1d(np.asarray(led[k]["value"], float))
        d = float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")
        n_eq = int(n) == int(led[k]["n"])
        ok = d <= TOL and n_eq
        rows[k] = dict(diff=d, n_equal=n_eq, rule=rule, reproduced=ok)
        if not ok:
            flagged.append(k)
    return rows, flagged

def parser_plant(head, tmp):
    def row(short, value, year, county="001", **kw):
        f = [""] * 39
        vals = dict(SOURCE_DESC="SURVEY", AGG_LEVEL_DESC="COUNTY", DOMAIN_DESC="TOTAL", REFERENCE_PERIOD_DESC="YEAR",
                    STATE_FIPS_CODE="99", COUNTY_ANSI=county, YEAR=str(year), SHORT_DESC=short, VALUE=value)
        vals.update(kw)
        for k, v in vals.items():
            f[head.index(k)] = v
        return "\t".join(f)
    lines, expect = ["\t".join(head)], {}
    for c, (pl, hv, sil) in NASS_SERIES.items():

        for kw in (dict(SOURCE_DESC="CENSUS"), dict(AGG_LEVEL_DESC="STATE"), dict(DOMAIN_DESC="AREA OPERATED"),
                   dict(REFERENCE_PERIOD_DESC="YEAR - AUG FORECAST")):
            lines.append(row(hv, "0", 1952, "003", **kw))
            if sil:
                lines.append(row(sil, "0", 1952, "003", **kw))
        lines.append(row(pl.split(" - ")[0] + ", GRAIN - YIELD, MEASURED IN BU / ACRE", "150", 1950))
        for yr in (1949, 2022):
            lines += [row(pl, "1000", yr), row(hv, "500", yr)]
        lines += [row(pl, "1000", 1951, "", COUNTY_CODE="998"), row(hv, "100", 1951, "", COUNTY_CODE="998")]
        for k in (1, 2, 3):
            for yr in (1950, 1951, 1952):
                P = 1000 + 100 * k + 10 * (yr - 1950); a = 0.05 * k + 0.1 * (yr - 1950); H = P * (1 - a)
                lines.append(row(pl, str(P), yr, "%03d" % k))
                if sil:
                    lines += [row(hv, repr(0.7 * H), yr, "%03d" % k), row(sil, repr(0.3 * H), yr, "%03d" % k)]
                elif c == "soybean" and k == 1 and yr == 1950:
                    lines.append(row(hv, "{:,.0f}".format(H), yr, "%03d" % k)); assert H == 1045.0
                elif c == "soybean" and k == 2 and yr == 1951:
                    lines.append(row(hv, "(D)", yr, "%03d" % k)); a = np.nan
                else:
                    lines.append(row(hv, repr(H), yr, "%03d" % k))
                expect[(c, 99000 + k, yr)] = a
    src = os.path.join(tmp, "plant_qs.txt.gz")
    with gzip.open(src, "wt") as g:
        g.write("\n".join(lines) + "\n")
    res = {}
    for arm, drop in (("correct", False), ("broken_no_source_filter", True)):
        dst = os.path.join(tmp, f"plant_extract_{arm}.tsv.gz")
        extract(src, dst, drop_source=drop)
        t = nass(dst)
        got = {(c, int(f), int(y)): a for c in CROPS for f, y, a in t[c][["FIPS", "YEAR", "ab"]].itertuples(index=False)}
        same_cells = set(got) == set(expect)
        diffs = [abs(got[k] - v) if k in got and np.isfinite(got[k]) else np.inf for k, v in expect.items() if np.isfinite(v)]
        worst = max(diffs)
        d_missing = all(not np.isfinite(got.get(k, 0.0)) for k, v in expect.items() if not np.isfinite(v))
        res[arm] = dict(cells=len(got), cells_expected=len(expect), same_cells=same_cells, largest_diff=float(worst),
                        d_cell_missing=d_missing, passes=bool(same_cells and worst <= TOL and d_missing))
        os.remove(dst)
    os.remove(src)
    res["pass"] = bool(res["correct"]["passes"] and not res["broken_no_source_filter"]["passes"])
    return res

def main():
    t0 = time.time()
    qs, panel = os.path.join(DATA, "qs.crops.txt.gz"), os.path.join(DATA, "county_panel_r2.parquet")
    hashes = {"qs.crops.txt.gz": sha(qs), "county_panel_r2.parquet": sha(panel)}
    assert hashes["qs.crops.txt.gz"] == SHA_QS and hashes["county_panel_r2.parquet"] == SHA_PANEL, hashes
    log("inputs hashed equal to their records")
    ext = os.path.join(DATA, EXTRACT_NAME)
    ex = extract(qs, ext); head = ex.pop("header")
    hashes["extract"] = sha(ext)
    log(f"extract written: {ex}")
    plant = parser_plant(head, DATA); log(f"parser plant: {plant['pass']}")
    led = VL.load()
    led_work = VL.load()
    want = sorted(k for k in led if k.startswith("s11.screen."))
    work_equal = all(led_work.get(k) == led[k] for k in want)
    P = pd.read_parquet(panel, columns=["FIPS", "crop", "year", "yield_anomaly", f"{COL}__eval"])
    P = P[(P.year >= Y0) & (P.year <= Y1)]
    ab = nass(ext)
    C = {c: crop_panel(P, c) for c in CROPS}
    U = np.array(sorted(set().union(*[set(C[c][1]) for c in CROPS])))
    cnt = draw_counts(U)
    R, full = {}, {}
    for c in CROPS:
        fips, st, A = C[c]; x, y = A[f"{COL}__eval"], A["yield_anomaly"]
        rec, _ = corr(x, y); rec10 = g10(rec)
        S = screen(x, y, ab_array(ab[c], fips))
        rs = S["rs"]; f = np.isfinite(rec) & np.isfinite(rs); nps = int(f.sum())
        R[f"s11.screen.{c}.mean_r"] = (float(np.mean(rs[f])), nps, "1e-12")
        R[f"s11.screen.{c}.diff_ci"] = (boot_ci(np.where(f, rs - rec, np.nan), U, cnt, st), nps, "1e-12")
        R[f"s11.screen.{c}.screened_share"] = (float(100 * S["scr"].sum() / S["have"].sum()), int(S["have"].sum()), "1e-12")
        R[f"s11.screen.{c}.covered_share"] = (float(100 * S["covered"].sum() / S["have"].sum()), int(S["have"].sum()), "1e-12")
        R[f"s11.screen.{c}.mean_r_{INDEX}_abandonment"] = (float(np.nanmean(S["rab"])), int(np.isfinite(S["rab"]).sum()), "1e-12")
        rs10 = g10(rs); f10 = np.isfinite(rec10) & np.isfinite(rs10)
        R[f"s11.screen.{c}.mean_r_ci"] = (boot_ci(np.where(f10, rs10, np.nan), U, cnt, st), nps, "%.10g, 1e-12")
        full[f"s11.screen.{c}.mean_r_ci"] = boot_ci(np.where(f, rs, np.nan), U, cnt, st)
    assert sorted(R) == want, (set(R) ^ set(want))
    rows, flagged = compare(R, led)
    for k, v in full.items():
        rows[k]["diff_full_precision"] = float(np.max(np.abs(np.asarray(v) - np.asarray(led[k]["value"]))))
        rows[k]["full_within_1e-8"] = rows[k]["diff_full_precision"] <= TOL_FULL
    full_ok = all(rows[k]["full_within_1e-8"] for k in full)

    led2 = json.loads(json.dumps({k: led[k] for k in want}))
    led2["s11.screen.corn.mean_r"]["value"] += 1e-11
    led2["s11.screen.corn.mean_r_ci"]["value"][0] += 1e-11
    _, fl2 = compare(R, led2)
    nc1 = dict(flagged=fl2, fires=sorted(fl2) == ["s11.screen.corn.mean_r", "s11.screen.corn.mean_r_ci"])

    fips, st, A = C["corn"]; x, y = A[f"{COL}__eval"], A["yield_anomaly"]
    abp = np.where(np.isfinite(x), np.where(x < -1, 0.4, 0.0), np.nan)
    S = screen(x, y, abp)
    c2 = dict(mean_r=float(np.nanmean(S["rab"])), screened=int(S["scr"].sum()),
              screened_set_equal=bool(np.array_equal(S["scr"], (x < -1) & np.isfinite(y))),
              planted_share_count=int((np.isfinite(abp) & (abp >= SCREEN)).sum()), index_below=int((x < -1).sum()))
    c2["pass"] = bool(c2["mean_r"] < -0.3 and c2["screened_set_equal"] and c2["planted_share_count"] == c2["index_below"])
    fin = np.flatnonzero(np.isfinite(x).ravel())
    pick = np.random.default_rng(20261816).choice(fin, size=int((x < -1).sum()), replace=False)
    abr = np.where(np.isfinite(x), 0.0, np.nan).ravel(); abr[pick] = 0.4; abr = abr.reshape(x.shape)
    Sr = screen(x, y, abr)
    r3 = dict(mean_r=float(np.nanmean(Sr["rab"])), screened_set_equal=bool(np.array_equal(Sr["scr"], (x < -1) & np.isfinite(y))))
    r3["rule_holds"] = bool(r3["mean_r"] < -0.3 and r3["screened_set_equal"]); r3["fires"] = not r3["rule_holds"]
    controls_ok = plant["pass"] and c2["pass"] and r3["fires"] and nc1["fires"]
    n_rep = sum(v["reproduced"] for v in rows.values())

    os.makedirs(NAS_OUT, exist_ok=True)
    nas_ext = os.path.join(NAS_OUT, EXTRACT_NAME)
    subprocess.check_call(["perl", "-e", "alarm 120; exec @ARGV", "cp", ext, nas_ext])
    nas_ok = sha(nas_ext) == hashes["extract"]
    assert nas_ok, "work folder copy of the extract differs"
    os.remove(ext)
    res = dict(extraction=ex, parser_plant=plant, C2=c2, control_iii_unrelated_share=r3, control_comparator=nc1,
               controls_pass=controls_ok, keys=rows, n_keys=len(rows), n_reproduced=n_rep, not_reproduced=flagged,
               full_precision_within_1e8=full_ok, ledger_head_working_equal_on_these_keys=work_equal,
               all_reproduced=bool(n_rep == len(rows) and full_ok), passed=bool(controls_ok and n_rep == len(rows) and full_ok),
               inputs_sha256=hashes, raw_file_nas=QS_NAS, extract_nas=nas_ext, extract_nas_read_back_equal=nas_ok,
               seconds=round(time.time() - t0, 1))
    p = os.path.join(RES, "acreage_screen.json")
    json.dump(res, open(p, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    json.dump(dict(script=sha(os.path.abspath(__file__)), results=sha(p), raw_file=dict(path=QS_NAS, sha256=SHA_QS),
                   panel=dict(path="work/panel/county_panel_r2.parquet", sha256=SHA_PANEL),
                   extract=dict(path=nas_ext, sha256=hashes["extract"])),
              open(os.path.join(RES, "further4_MANIFEST.json"), "w"), indent=1)
    log(f"controls {controls_ok}; keys {n_rep}/{len(rows)} reproduced; full-precision {full_ok}; passed {res['passed']}")
    return 0 if res["passed"] else 1

if __name__ == "__main__":
    sys.exit(main())
