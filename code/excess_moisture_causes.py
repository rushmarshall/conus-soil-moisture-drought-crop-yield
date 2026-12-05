"""Causes and loss stages of insured crop losses beside the excess-moisture correspondence.

CH1_WORK names the staged inputs (the county panel, read by excess_moisture_aridity.py for the 1989-2021
county r); the 33 RMA cause-of-loss archives colsom_1989.zip ... colsom_2021.zip are read from the folder of excess_moisture.py
($CH1_SOURCE/rma_cause_of_loss, or CH1_RMA_ARCH) and checked against the SHA-256 that excess_moisture.py records in
results/further8_MANIFEST.json; the RMA summary-of-business files sobcov_1989.zip ... sobcov_2021.zip, which the
crops mode reads for liability, from $CH1_SOURCE/rma_summary_of_business (or CH1_SOB_ARCH).
No estimator is written here. The share (a cause's indemnity over the all-cause indemnity, summed 1989-2021, signed, nominal
dollars), the county set (fixed-set counties with a finite record r, at least 5 indemnified years and a positive all-cause sum),
Spearman's rho, its 95% joint state-bootstrap interval (2,000 draws, seed 20261116, over the union of the five crops' states) and
the rank partial given the UNEP aridity index are those of excess_moisture.py and excess_moisture_aridity.py, imported.
What is new is the record kept by the parse: every row's cause-of-loss code (field 12), stage code (field 11) and liability
(field 21) beside its indemnity, with the drop rules of excess_moisture.parse. Code sets, fixed from RMA's own listings before any
correlation was computed:
  stage codes: RMA "History of Stage Codes 1989 Forward" (pubfs-rma.fpac.usda.gov/pub/Web_Data_Files/Summary_of_Business/
  cause_of_loss/Stage_Code_Listing.pdf, last updated 24-Feb-2026); a stage code records the disposition of the acreage
  (harvested, unharvested, prevented from planting), not the date of the loss.
  cause codes: the description each row carries in field 13, census in table.json.
Modes:
  table      parse the archives once; write the county x crop x year x cause x stage table (scratch, then $CH1_WORK) and the code census
  selftest   gates: the parse reproduces excess_moisture.parse's county-crop-year sums; the published further8 rho and interval of
             the five crops and the winter wheat partial and within-class rho reproduce from the table (1e-12); a planted archive
             through the parser recovers a known cause and stage split; planted defects refuse (prefix stage rule, a changed row)
  loss_stages     the stage mix (prevented planting, unharvested, harvested, replant) of the winter wheat cause-31 indemnity
  placebo_causes  other causes beside the excess-moisture share under the aridity partial, and the cause-31 share without the
                  prevented-planting records
  within_class    the rho within each aridity class with its counties and states, the class contrasts on the same draws, and
                  the 1950-2021 rho on the counties of the 1989-2021 r
  crops           the excess-moisture correspondence of every crop, winter wheat minus each crop on the same draws, and the
                  excess-moisture loss cost (indemnity over liability)
  disease         the plant-disease, disease and grain-quality, and wet-complex shares against county r
  Each mode writes results/statistics/excess_moisture_causes_<mode>.json.
  numbers <mode> [--publish]   keys of that JSON; --publish appends them to data/printed_values.csv
Usage: CH1_WORK=... excess_moisture_causes.py table | selftest | loss_stages | placebo_causes | within_class | crops | disease
       excess_moisture_causes.py numbers MODE [--publish]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, published_values
import os, sys, json, time, zipfile, shutil, subprocess, collections
import numpy as np
import excess_moisture as E
import excess_moisture_aridity as EA
import county_statistics as B

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = os.environ.get("CH1_RMA_ARCH", E.ARCH)
MANIFEST = os.path.join(E.OUT, "further8_MANIFEST.json")
NAS = os.path.join(WORK, "scratch", "excess_moisture_causes")
SCR = os.environ.get("CH1_EMC_SCRATCH", os.path.join(os.environ.get("TMPDIR", "/tmp"), "excess_moisture_causes"))
TABLE = "rma_col_county_crop_year_cause_stage_1989_2021.csv.gz"
OUT = EA.OUT
F_STAGE, F_DESC, F_LIAB = 10, 12, 20
STAGE_LISTING = ("RMA, History of Stage Codes 1989 Forward, last updated 24-Feb-2026 "
                 "(pubfs-rma.fpac.usda.gov/pub/Web_Data_Files/Summary_of_Business/cause_of_loss/Stage_Code_Listing.pdf)")

def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)

def archives():
    man = json.load(open(MANIFEST))["archives_sha256"]
    zips = {y: os.path.join(ARCH, f"colsom_{y}.zip") for y in E.YEARS}
    bad = [p for y, p in zips.items() if E.sha(p) != man[os.path.basename(p)]]
    assert not bad, f"archive hash differs from further8_MANIFEST.json: {bad}"
    return zips

def parse_detail(paths):
    det, census = collections.defaultdict(lambda: [0.0, 0.0, 0]), collections.defaultdict(int)
    desc, liab_none = collections.defaultdict(set), 0
    drops = dict(field_count=0, year_mismatch=0, bad_county=0, nonnumeric_indemnity=0)
    for ay in sorted(paths):
        if ay not in E.YEARS:
            continue
        z = zipfile.ZipFile(paths[ay]); assert len(z.namelist()) == 1, paths[ay]
        for line in z.open(z.namelist()[0]):
            f = line.rstrip(b"\r\n").split(b"|")
            if len(f) != E.NF:
                drops["field_count"] += 1; continue
            crop = E.COMMODITY.get(f[E.F_COM].strip())
            if crop is None:
                continue
            if E.num(f[E.F_YEAR]) != ay:
                drops["year_mismatch"] += 1; continue
            try:
                fips = int(f[E.F_ST]) * 1000 + int(f[E.F_CO])
            except ValueError:
                drops["bad_county"] += 1; continue
            ind = E.num(f[E.F_IND])
            if ind is None:
                drops["nonnumeric_indemnity"] += 1; continue
            cause, stage = f[E.F_CAUSE].strip().decode(), f[F_STAGE].strip().decode()
            lb = E.num(f[F_LIAB])
            liab_none += lb is None
            e = det[(fips, crop, ay, cause, stage)]
            e[0] += ind; e[1] += 0.0 if lb is None else lb; e[2] += 1
            census[(crop, ay, cause, stage)] += 1
            desc[cause].add(f[F_DESC].strip().decode(errors="replace"))
    return det, census, desc, drops, liab_none

TABLE_META = os.path.join(OUT, "excess_moisture_causes_table.json")

def stage_table():
    import pandas as pd
    os.makedirs(SCR, exist_ok=True)
    det, census, desc, drops, liab_none = parse_detail(archives())
    df = pd.DataFrame([(*k, *v) for k, v in sorted(det.items())],
                      columns=["FIPS", "crop", "year", "cause", "stage", "indem", "liability", "n_rows"])
    loc = os.path.join(SCR, TABLE); df.to_csv(loc, index=False, compression="gzip")
    tsha = E.sha(loc)
    subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", "mkdir", "-p", NAS], check=True)
    subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", "cp", loc, os.path.join(NAS, TABLE)], check=True)
    assert E.sha(os.path.join(NAS, TABLE)) == tsha, "NAS copy differs"
    stages = collections.defaultdict(lambda: collections.defaultdict(int))
    for (c, y, ca, st), n in census.items():
        stages[c][st] += n
    causes = collections.defaultdict(lambda: collections.defaultdict(int))
    for (c, y, ca, st), n in census.items():
        causes[c][ca] += n
    first_last = collections.defaultdict(lambda: [9999, 0])
    for (c, y, ca, st), n in census.items():
        fl = first_last[st]; fl[0] = min(fl[0], y); fl[1] = max(fl[1], y)
    out = dict(table=dict(local=loc, nas=os.path.join(NAS, TABLE), sha256=tsha, rows=len(df)), drops=drops,
               liability_nonnumeric_rows=liab_none, cause_descriptions={k: sorted(v) for k, v in sorted(desc.items())},
               rows_by_crop_stage={c: dict(sorted(v.items())) for c, v in stages.items()},
               rows_by_crop_cause={c: dict(sorted(v.items())) for c, v in causes.items()},
               stage_years={k: v for k, v in sorted(first_last.items())},
               archives=ARCH, stage_listing=STAGE_LISTING)
    for path in (os.path.join(SCR, "table.json"), TABLE_META):
        with open(path, "w") as fh:
            json.dump(E.jsonable(out), fh, indent=1)
    log(f"table: {len(df)} rows, sha {tsha[:12]}; drops {drops}; liability non-numeric {liab_none}")

STAGE_CLASS = {c: "prevented_planting" for c in ("P1", "P2", "P3", "P4", "PF", "PP", "PT", "PU", "NP", "H3", "U3")}

STAGE_CLASS.update({c: "harvested" for c in ("H", "h", "HG")})
STAGE_CLASS.update({c: "unharvested" for c in ("UH", "uh")})
STAGE_CLASS.update({c: "replant" for c in ("R", "NR", "RN")})
STAGE_CLASS.update({c: "other_listed" for c in ("P", "FL", "DC", "TA", "TH", "TZ", "00", "01", "04", "07", "08")})

STAGE_CLASSES = ("prevented_planting", "unharvested", "harvested", "replant", "other_listed", "undecoded")
PP = tuple(c for c, v in STAGE_CLASS.items() if v == "prevented_planting")
CAUSES = dict(em31=("31",), hail21=("21",), freeze42=("42",), disease81=("81",), disease_quality=("81", "82", "87"),
              wet_complex=("31", "44", "51", "81", "82", "87"))
CAUSE_TEXT = dict(em31="cause 31 Excess Moisture/Precipitation/Rain", hail21="cause 21 Hail", freeze42="cause 42 Freeze",
                  disease81="cause 81 Plant Disease",
                  disease_quality="causes 81 Plant Disease, 82 Mycotoxin and 87 Falling Numbers",
                  wet_complex="causes 31 Excess Moisture/Precipitation/Rain, 44 Cold Wet Weather, 51 Flood, 81 Plant Disease, "
                              "82 Mycotoxin and 87 Falling Numbers")
SOB_ARCH = os.environ.get("CH1_SOB_ARCH", os.path.join(SOURCE, "rma_summary_of_business"))
SOB_NF, SOB_LIAB, SOB_IND = 28, 20, 26
SOB_TOL_ABS, SOB_TOL_REL, SOB_MIN_AGREE = 1.0, 0.01, 0.99

def stage_class(code):
    return STAGE_CLASS.get(code, "undecoded")

def load_table():
    import pandas as pd
    sp = os.path.join(SCR, "table.json")
    meta = json.load(open(sp if os.path.exists(sp) else TABLE_META))
    loc = meta["table"]["local"]
    if not os.path.exists(loc) or E.sha(loc) != meta["table"]["sha256"]:
        loc = meta["table"]["nas"]
        assert E.sha(loc) == meta["table"]["sha256"], "table differs from its record"
    t = pd.read_csv(loc, dtype={"cause": str, "stage": str}, keep_default_na=False)
    return t, meta

def county(crop, T):
    import pandas as pd
    cs = pd.read_csv(os.path.join(B.RES, "panel", "county_set.csv"))
    U, cnt = E.draws(set(cs.FIPS.values // 1000))
    fips = np.sort(cs[cs.crop == crop].FIPS.values)
    cc = pd.read_csv(os.path.join(ROOT, "data", "results", "county_correlations.csv"))
    r = cc[(cc.crop == crop) & (cc.series == f"{B.INDEX}_swvl1_m03") & (cc.month == "eval")].set_index("FIPS").r.reindex(fips).values
    t = T[T.crop == crop]
    yr = t.groupby(["FIPS", "year"]).indem.sum()
    a, ny = yr.groupby(level=0).sum(), (yr > 0).groupby(level=0).sum()
    ok = np.isfinite(r); f = fips[ok]
    keep = np.array([fp in a.index and ny[fp] >= E.MIN_IND_YEARS and a[fp] > 0 for fp in f])
    fk = f[keep]
    ai = pd.read_csv(os.path.join(ROOT, "data", "inputs", "county_aridity_class.csv")).set_index("FIPS").aridity_index.reindex(fk).values
    return dict(crop=crop, fips=fk, states=fk // 1000, r=r[ok][keep], M=E.mult(U, cnt, fk // 1000), ai=ai,
                t=t[t.FIPS.isin(fk)], all=a.reindex(fk).values, U=U, cnt=cnt, county_set=fips)

def amount(cx, causes=None, stages=None, drop_stages=None):
    t = cx["t"]; m = np.ones(len(t), bool)
    if causes is not None:
        m &= t.cause.isin(causes).values
    if stages is not None:
        m &= t.stage.isin(stages).values
    if drop_stages is not None:
        m &= ~t.stage.isin(drop_stages).values
    return t[m].groupby("FIPS").indem.sum().reindex(cx["fips"], fill_value=0.0).values

def cell(cx, x, y, mask):
    m = mask & np.isfinite(x) & np.isfinite(y)
    nst = int(len(set(cx["states"][m])))
    if m.sum() <= 3:
        return dict(n=int(m.sum()), n_states=nst, rho=None, rho_ci=None, nan_draws=None, descriptive=True), None
    b = np.array([E.wspearman(x[m], y[m], cx["M"][i, m]) for i in range(E.N_BOOT)])
    return dict(n=int(m.sum()), n_states=nst, rho=E.spearman(x[m], y[m]), rho_ci=E.ci95(b), nan_draws=int((~np.isfinite(b)).sum()),
                descriptive=bool(nst < E.MIN_STATES)), b

def classes(cx, g):
    out = {}
    for cl, lo, hi in EA.CLASSES:
        out[cl] = g & (True if lo is None else cx["ai"] >= lo) & (True if hi is None else cx["ai"] < hi)
    return out

def full(cx, y, x=None):
    x = cx["r"] if x is None else x
    g = np.isfinite(x) & np.isfinite(cx["ai"]) & np.isfinite(y)
    a, b = cell(cx, x, y, g)
    pb = np.array([EA.wpartial(x[g], y[g], cx["ai"][g], cx["M"][i, g]) for i in range(E.N_BOOT)])
    a.update(partial_rho_given_aridity=float(EA.wpartial(x[g], y[g], cx["ai"][g], np.ones(g.sum()))), partial_ci=E.ci95(pb),
             partial_nan_draws=int((~np.isfinite(pb)).sum()), within={}, rho_share_aridity=E.spearman(y[g], cx["ai"][g]))
    draws = dict(all=b, partial=pb)
    for cl, w in classes(cx, g).items():
        a["within"][cl], draws[cl] = cell(cx, x, y, w)
    return a, draws

def pdiff(p1, b1, p2, b2):
    ok = np.isfinite(b1) & np.isfinite(b2)
    return dict(diff=float(p1 - p2), ci=E.ci95((b1 - b2)[ok]), draws_used=int(ok.sum()))

def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"excess_moisture_causes_{name}.json")
    with open(p, "w") as fh:
        json.dump(E.jsonable(obj), fh, indent=1)
    log(f"wrote {p}")

def collapse(T):
    g = T.assign(em=np.where(T.cause == E.EM_CODE.decode(), T.indem, 0.0), nem=np.where(T.cause == E.EM_CODE.decode(), T.n_rows, 0))
    return g.groupby(["FIPS", "crop", "year"]).agg(a=("indem", "sum"), em=("em", "sum"), n=("n_rows", "sum"), nem=("nem", "sum"))

def match_parse(col, tab, tol=1e-6):
    import pandas as pd
    ref = pd.DataFrame([(*k, *v) for k, v in tab.items()], columns=["FIPS", "crop", "year", "a", "em", "n", "nem"])
    ref = ref.set_index(["FIPS", "crop", "year"]).sort_index(); c = col.sort_index()
    if not c.index.equals(ref.index) or not ((c.n.values == ref.n.values).all() and (c.nem.values == ref.nem.values).all()):
        return False, None
    dev = max(float(np.max(np.abs(c[v].values - ref[v].values) / np.maximum(1.0, np.abs(ref[v].values)))) for v in ("a", "em"))
    return dev <= tol, dev

def plant_row(y, fips, com, cause, stage, ind, liab, field1=None):
    f = E.row(y, fips, com, cause, ind, field1).rstrip(b"\r\n").split(b"|")
    f[F_STAGE] = stage; f[F_LIAB] = b"%.10f" % liab
    return b"|".join(f) + b"\r\n"

def plant():
    d = os.path.join(SCR, "plant"); os.makedirs(d, exist_ok=True)
    W = b"0011"
    rows = [plant_row(1990, 20001, W, b"31", b"P2", 300.0, 1000.0), plant_row(1990, 20001, W, b"31", b"PF", 70.0, 100.0),
            plant_row(1990, 20001, W, b"31", b"H ", 200.0, 500.0), plant_row(1990, 20001, W, b"31", b"P ", 50.0, 50.0),
            plant_row(1990, 20001, W, b"21", b"UH", 100.0, 400.0), plant_row(1990, 20001, W, b"81", b"H ", 40.0, 0.0),
            plant_row(1990, 20001, W, b"31", b"P2", 999.0, 1.0, field1=1991),
            plant_row(1990, 20001, b"0022", b"31", b"P2", 999.0, 1.0),
            plant_row(1990, 20001, W, b"31", b"P2", 999.0, 1.0).replace(b"|001|", b"|0X1|", 1),
            plant_row(1990, 20001, W, b"31", b"P2", 999.0, 1.0).replace(b"\r\n", b"|extra\r\n")]
    p = os.path.join(d, "colsom_1990.zip")
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("colsom_1990.txt", b"".join(rows))
    det, census, desc, drops, _ = parse_detail({1990: p})
    shutil.rmtree(d, ignore_errors=True)
    em = {k: v for k, v in det.items() if k[3] == "31"}
    def pp_amount(cls):
        return sum(v[0] for k, v in em.items() if cls(k[4]))
    got = dict(pp=pp_amount(lambda s: stage_class(s) == "prevented_planting"),
               harvested=sum(v[0] for k, v in em.items() if stage_class(k[4]) == "harvested"),
               other=sum(v[0] for k, v in em.items() if stage_class(k[4]) == "other_listed"),
               hail=sum(v[0] for k, v in det.items() if k[3] == "21"), disease=sum(v[0] for k, v in det.items() if k[3] == "81"),
               liability=sum(v[1] for v in det.values()), drops=drops)
    want = dict(pp=370.0, harvested=200.0, other=50.0, hail=100.0, disease=40.0, liability=2050.0,
                drops=dict(field_count=1, year_mismatch=1, bad_county=1, nonnumeric_indemnity=0))
    ok = got == want
    prefix_pp = pp_amount(lambda s: s.startswith("P"))
    return dict(pass_=bool(ok), got=got, want=want, prefix_rule_pp=prefix_pp, prefix_rule_refused=bool(prefix_pp != want["pp"]))

def selftest():
    import pandas as pd
    pub = published_values(); out = {}
    out["plant"] = plant()
    log(f"plant {out['plant']['pass_']}, prefix rule refused {out['plant']['prefix_rule_refused']}")
    T, meta = load_table()
    tab, lgate, drops = E.parse(archives())
    col = collapse(T)
    ok, dev = match_parse(col, tab)
    out["parse"] = dict(pass_=bool(ok), max_rel_dev=dev, n_county_crop_years=len(tab), layout_gate_pass=all(v["pass_"] for v in lgate.values()),
                        drops_parse=drops, drops_table=meta["drops"], table_sha256=meta["table"]["sha256"])
    k0 = next(iter(tab)); bad = col.copy(); bad.loc[k0, "a"] += 1.0
    out["parse"]["changed_row_refused"] = not match_parse(bad, tab)[0]
    log(f"parse {out['parse']}")
    rep, dmax = {}, 0.0
    for c in E.CROPS:
        cx = county(c, T)
        sh = amount(cx, causes=CAUSES["em31"]) / cx["all"]
        a, _ = cell(cx, cx["r"], sh, np.ones(len(sh), bool))
        P = f"further.further8.{c}"
        got = [a["rho"]] + a["rho_ci"]; want = [pub[P + ".rho"]["value"]] + pub[P + ".rho_ci"]["value"]
        rep[c] = dict(n=a["n"], n_published=pub[P + ".rho"]["n"], dev=E.close(got, want, 1e-12)[1])
        rep[c]["pass_"] = bool(rep[c]["dev"] <= 1e-12 and a["n"] == rep[c]["n_published"])
        if c == "winter_wheat":
            f, _ = full(cx, sh)
            Q = "further.further8.winter_wheat.aridity.r_1950_2021"
            got = [f["partial_rho_given_aridity"]] + f["partial_ci"]; want = [pub[Q + ".partial_rho"]["value"]] + pub[Q + ".partial_rho_ci"]["value"]
            for cl in f["within"]:
                got += [f["within"][cl]["rho"]] + f["within"][cl]["rho_ci"]
                want += [pub[f"{Q}.within.{cl}.rho"]["value"]] + pub[f"{Q}.within.{cl}.rho_ci"]["value"]
            rep["winter_wheat_aridity"] = dict(dev=E.close(got, want, 1e-12)[1], pass_=E.close(got, want, 1e-12)[0])
        log(f"reproduce {c}: {rep[c]}")
    out["reproduce"] = rep
    out["pass_"] = bool(out["plant"]["pass_"] and out["plant"]["prefix_rule_refused"] and ok and out["parse"]["changed_row_refused"]
                        and out["parse"]["layout_gate_pass"] and all(v["pass_"] for v in rep.values()))
    save("selftest", out)
    log(f"selftest {'PASS' if out['pass_'] else 'FAIL'}")
    return out["pass_"]

def gate_passed():
    p = os.path.join(OUT, "excess_moisture_causes_selftest.json")
    assert os.path.exists(p) and json.load(open(p))["pass_"], "run selftest first; it has not passed"

def share(cx, causes, drop_stages=None):
    den = cx["all"] if drop_stages is None else amount(cx, drop_stages=drop_stages)
    num = amount(cx, causes=causes, drop_stages=drop_stages)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)

def run_loss_stages(T):
    cx = county("winter_wheat", T)
    t = cx["t"]; em = t[t.cause == "31"].assign(cls=lambda d: d.stage.map(stage_class))
    def mix(e):
        tot, rows = e.indem.sum(), e.n_rows.sum()
        return {c: dict(indemnity=float(e[e.cls == c].indem.sum()), indemnity_share=float(e[e.cls == c].indem.sum() / tot),
                        row_share=float(e[e.cls == c].n_rows.sum() / rows)) for c in STAGE_CLASSES} | dict(indemnity_total=float(tot), rows_total=int(rows))
    g = np.isfinite(cx["ai"])
    out = dict(n_counties=len(cx["fips"]), n_states=int(len(set(cx["states"]))), pooled=mix(em), by_aridity={},
               by_stage_code={k: dict(stage_class=stage_class(k), indemnity_share=float(v.indem.sum() / em.indem.sum()), rows=int(v.n_rows.sum()),
                                      years=[int(v.year.min()), int(v.year.max())]) for k, v in em.groupby("stage")},
               n_counties_with_pp_em31=int((em[em.cls == "prevented_planting"].groupby("FIPS").indem.sum() != 0).sum()),
               pp_share_all_causes=float(t[t.stage.isin(PP)].indem.sum() / t.indem.sum()), stage_listing=STAGE_LISTING,
               note="commodity 0011 is all wheat (winter and spring); a stage code records the acreage disposition, not the date of the loss")
    for cl, w in classes(cx, g).items():
        out["by_aridity"][cl] = dict(n=int(w.sum()), n_states=int(len(set(cx["states"][w]))), **mix(em[em.FIPS.isin(cx["fips"][w])]))
    save("loss_stages", out)

def run_placebo_causes(T):
    cx = county("winter_wheat", T)
    arms = dict(em31=share(cx, CAUSES["em31"]), hail21=share(cx, CAUSES["hail21"]), freeze42=share(cx, CAUSES["freeze42"]),
                em31_no_pp=share(cx, CAUSES["em31"], drop_stages=PP))
    with np.errstate(invalid="ignore", divide="ignore"):
        arms["em31_no_pp_numerator"] = amount(cx, causes=CAUSES["em31"], drop_stages=PP) / cx["all"]
    out = dict(n_counties=len(cx["fips"]), pp_codes=list(PP), arms={})
    for k, sh in arms.items():
        out["arms"][k], _ = full(cx, sh)
        out["arms"][k]["n_share_undefined"] = int((~np.isfinite(sh)).sum())
        log(f"{k}: rho {out['arms'][k]['rho']:.4f} partial {out['arms'][k]['partial_rho_given_aridity']:.4f}")
    save("placebo_causes", out)

def run_within_class(T):
    import pandas as pd
    import further_analyses as F
    pub = published_values()
    cx = county("winter_wheat", T); sh = share(cx, CAUSES["em31"])
    f, dr = full(cx, sh)
    out = dict(overall=dict(n=f["n"], n_states=f["n_states"], rho=f["rho"], rho_ci=f["rho_ci"]), within=f["within"], contrasts={})
    for a, b in (("arid_semiarid", "humid"), ("dry_subhumid", "humid"), ("arid_semiarid", "dry_subhumid")):
        out["contrasts"][f"{a}_minus_{b}"] = pdiff(f["within"][a]["rho"], dr[a], f["within"][b]["rho"], dr[b])
    panel = B.load_panel(); pf, _, A = B.crop_arrays(panel, "winter_wheat", ["yield_anomaly", f"{B.INDEX}_swvl1_m03__eval"])
    x, y = A[f"{B.INDEX}_swvl1_m03__eval"], A["yield_anomaly"]
    yrs = B.Y0 + np.arange(B.T); per = (yrs >= EA.P0) & (yrs <= EA.P1)
    r_full = pd.Series(F.r_rows(x, y)[0], index=pf).reindex(cx["fips"]).values
    r8 = pd.Series(F.r_rows(np.where(per[None], x, np.nan), np.where(per[None], y, np.nan))[0], index=pf).reindex(cx["fips"]).values
    g8 = np.isfinite(r8) & np.isfinite(cx["ai"])
    a8, b8 = cell(cx, r8, sh, g8)
    Q = "further.further8.winter_wheat.aridity.r_1989_2021"
    gate = dict(r_full_equals_record=E.close(r_full, cx["r"], 1e-12),
                arm_1989_2021=E.close([a8["rho"]] + a8["rho_ci"], [pub[Q + ".rho"]["value"]] + pub[Q + ".rho_ci"]["value"], 1e-12),
                n_1989_2021=(a8["n"] == pub[Q + ".rho"]["n"], a8["n"]))
    assert all(v[0] for v in gate.values()), gate
    a5, b5 = cell(cx, cx["r"], sh, g8)
    out.update(gate={k: dict(pass_=bool(v[0]), dev=v[1]) for k, v in gate.items()}, r_1989_2021=a8, r_1950_2021_same_counties=a5,
               r_1989_2021_minus_r_1950_2021=pdiff(a8["rho"], b8, a5["rho"], b5))
    save("within_class", out)

def sob_parse():
    tab, shas = collections.defaultdict(lambda: [0.0, 0.0, 0]), {}
    drops = dict(field_count=0, year_mismatch=0, bad_county=0, nonnumeric=0)
    for y in E.YEARS:
        p = os.path.join(SOB_ARCH, f"sobcov_{y}.zip"); shas[os.path.basename(p)] = E.sha(p)
        z = zipfile.ZipFile(p); assert len(z.namelist()) == 1, p
        for line in z.open(z.namelist()[0]):
            f = line.rstrip(b"\r\n").split(b"|")
            if len(f) != SOB_NF:
                drops["field_count"] += 1; continue
            crop = E.COMMODITY.get(f[E.F_COM].strip())
            if crop is None:
                continue
            if E.num(f[0]) != y:
                drops["year_mismatch"] += 1; continue
            try:
                fips = int(f[1]) * 1000 + int(f[3])
            except ValueError:
                drops["bad_county"] += 1; continue
            lb, ind = E.num(f[SOB_LIAB]), E.num(f[SOB_IND])
            if lb is None or ind is None:
                drops["nonnumeric"] += 1; continue
            e = tab[(fips, crop, y)]; e[0] += lb; e[1] += ind; e[2] += 1
    return tab, drops, shas

def run_crops(T):
    import pandas as pd
    pub = published_values()
    cxs = {c: county(c, T) for c in E.CROPS}
    assert all(np.array_equal(cxs[c]["U"], cxs["winter_wheat"]["U"]) and np.array_equal(cxs[c]["cnt"], cxs["winter_wheat"]["cnt"]) for c in E.CROPS)
    sob, sdrops, sshas = sob_parse()
    col = collapse(T)
    sobd = pd.DataFrame([(*k, *v) for k, v in sob.items()], columns=["FIPS", "crop", "year", "liab", "ind", "rows"]).set_index(["FIPS", "crop", "year"])
    j = col.join(sobd, how="left")
    agree = (np.abs(j.ind - j.a) <= np.maximum(SOB_TOL_ABS, SOB_TOL_REL * np.abs(j.a))) & j.ind.notna()
    recon = {c: dict(n_col_county_years=int((j.index.get_level_values(1) == c).sum()),
                     share_agree=float(agree[j.index.get_level_values(1) == c].mean()),
                     n_missing_in_sob=int(j.ind.isna()[j.index.get_level_values(1) == c].sum())) for c in E.CROPS}
    recon_ok = all(v["share_agree"] >= SOB_MIN_AGREE for v in recon.values())
    out = dict(sob=dict(archives=SOB_ARCH, sha256=sshas, drops=sdrops, reconciliation=recon, pass_=recon_ok,
                        rule=f"county-crop-years of the cause-of-loss table whose Summary of Business indemnity is within max(${SOB_TOL_ABS:.0f}, {SOB_TOL_REL:.0%}) of the all-cause cause-of-loss indemnity; at least {SOB_MIN_AGREE:.0%} for every crop"),
               crops={}, diffs={})
    liab = sobd.liab.groupby(level=[0, 1]).sum()
    D = {}
    for c, cx in cxs.items():
        sh = share(cx, CAUSES["em31"])
        f, dr = full(cx, sh)
        P = f"further.further8.{c}"
        rep = E.close([f["rho"]] + f["rho_ci"], [pub[P + ".rho"]["value"]] + pub[P + ".rho_ci"]["value"], 1e-12)
        assert rep[0] and f["n"] == pub[P + ".rho"]["n"], (c, rep, f["n"])
        le, ble = cell(cx, cx["r"], sh, cx["r"] <= 0)
        o = dict(share=f, reproduces_published=dict(pass_=True, dev=rep[1]), r_le_0=le)
        D[c] = dict(share=(f["rho"], dr["all"]))
        if recon_ok:
            L = liab.reindex(pd.MultiIndex.from_arrays([cx["fips"], [c] * len(cx["fips"])])).values
            with np.errstate(invalid="ignore", divide="ignore"):
                lc = np.where(L > 0, amount(cx, causes=CAUSES["em31"]) / L, np.nan)
            o["em_loss_cost"], blc = cell(cx, cx["r"], lc, np.ones(len(lc), bool))
            o["em_loss_cost"].update(n_no_liability=int((~np.isfinite(lc)).sum()), median=float(np.nanmedian(lc)))
            D[c]["loss_cost"] = (o["em_loss_cost"]["rho"], blc)
        out["crops"][c] = o
        log(f"{c}: rho {f['rho']:.4f} partial {f['partial_rho_given_aridity']:.4f} r<=0 {le['rho']} n {le['n']}")
    for c in E.CROPS:
        if c != "winter_wheat":
            out["diffs"][f"winter_wheat_minus_{c}"] = {m: pdiff(*D["winter_wheat"][m], *D[c][m]) for m in D[c]}
    save("crops", out)

def run_disease(T):
    cx = county("winter_wheat", T)
    out = dict(n_counties=len(cx["fips"]), arms={}, causes={k: CAUSE_TEXT[k] for k in ("em31", "disease81", "disease_quality", "wet_complex")})
    g = np.isfinite(cx["ai"])
    for k in ("em31", "disease81", "disease_quality", "wet_complex"):
        sh = share(cx, CAUSES[k])
        out["arms"][k], _ = full(cx, sh)
        out["arms"][k]["mean_share"] = {cl: float(np.mean(sh[w])) for cl, w in classes(cx, g).items()}
        log(f"{k}: humid rho {out['arms'][k]['within']['humid']['rho']:.4f} {out['arms'][k]['within']['humid']['rho_ci']}")
    save("disease", out)

RUNS = {"loss_stages": run_loss_stages, "placebo_causes": run_placebo_causes, "within_class": run_within_class, "crops": run_crops, "disease": run_disease}

SET = ("the counties of further.further8 (fixed-set counties with a finite record r, at least 5 indemnified years and a positive "
       "all-cause indemnity sum, 1989-2021)")
R = "the county r of the 3-month ESMI 0-7 cm at the evaluation month (1950-2021)"
CI = ("95% joint state-bootstrap interval (2,000 draws, seed 20261116, the draws of further.further8: states resampled with "
      "replacement over the union of the five crops' states; rho of the sample expanded by state multiplicity)")
COL = "RMA cause-of-loss archives 1989-2021 (commodity year), signed, nominal dollars"
STAGE_TEXT = dict(prevented_planting="prevented planting (stage codes " + ", ".join(PP) + ")",
                  unharvested="unharvested (UH, uh)", harvested="harvested (H, h, HG)", replant="replant (R, NR, RN)",
                  other_listed="other listed codes (P Uninsured Loss, FL Final Loss Payment, DC, TA, TH, TZ, 00, 01, 04, 07, 08)",
                  undecoded="codes the RMA listing gives without a description (blank, 0H, 0P, 0R of 1989-1993, 95, HP)")

def keys(ID):
    d = json.load(open(os.path.join(OUT, f"excess_moisture_causes_{ID}.json")))
    src = f"results/statistics/excess_moisture_causes_{ID}.json"
    k = {}

    def put(key, v, df, n, unit, fn):
        k[key] = dict(value=v, definition=df, n=n, source=src, line=f"excess_moisture_causes.py:{fn}", unit=unit)

    def arm(P, a, what, fn, crop="winter wheat", within=EA.CLASSES, partial=True):
        b = f"{crop}: Spearman's rho across {SET} between {R} and {what} ({COL})"
        put(P + ".rho", a["rho"], b + f"; {a['n']} counties in {a['n_states']} states", a["n"], "rho", fn)
        put(P + ".rho_ci", a["rho_ci"], CI, a["n"], "rho", fn)
        if partial:
            put(P + ".partial_rho", a["partial_rho_given_aridity"], "rank partial correlation of that pair given the UNEP aridity index "
                "(Pearson correlation of the ranks with the aridity ranks partialled out; the estimator of excess_moisture_aridity.wpartial at unit weights)", a["n"], "rho", fn)
            put(P + ".partial_rho_ci", a["partial_ci"], CI + "; ranks recomputed with the state multiplicities in each draw", a["n"], "rho", fn)
        for cl, *_ in within:
            w = a["within"][cl]
            put(f"{P}.within.{cl}.rho", w["rho"], b + f"; {cl.replace('_', ' ')} counties only (UNEP aridity index: arid and semi-arid "
                "below 0.50, dry sub-humid 0.50 to 0.65, humid 0.65 or above), " + f"{w['n']} counties in {w['n_states']} states"
                + (" (fewer than 10 states: descriptive)" if w["descriptive"] else ""), w["n"], "rho", fn)
            put(f"{P}.within.{cl}.rho_ci", w["rho_ci"], CI + "; interval not adjusted for the three classes", w["n"], "rho", fn)

    if ID == "loss_stages":
        n = d["n_counties"]
        for c in STAGE_CLASSES:
            put(f"further.further8.winter_wheat.em31_stage.{c}.indemnity_share", d["pooled"][c]["indemnity_share"],
                f"winter wheat (RMA commodity 0011, all wheat): share of the cause-31 (Excess Moisture/Precipitation/Rain) indemnity summed "
                f"over the {n} counties of further.further8 in {d['n_states']} states ({COL}) paid on rows whose stage code is "
                f"{STAGE_TEXT[c]}; stage codes decoded from {STAGE_LISTING}; a stage code records the disposition of the acreage, not the date of the loss",
                n, "share", "run_loss_stages")
        for cl, *_ in EA.CLASSES:
            a = d["by_aridity"][cl]
            put(f"further.further8.winter_wheat.em31_stage.prevented_planting.within.{cl}.indemnity_share", a["prevented_planting"]["indemnity_share"],
                f"winter wheat (RMA commodity 0011): share of the cause-31 indemnity paid on prevented-planting stage codes ({', '.join(PP)}), "
                f"summed over the {a['n']} {cl.replace('_', ' ')} counties of further.further8 in {a['n_states']} states ({COL})", a["n"], "share", "run_loss_stages")
    elif ID == "placebo_causes":
        what = dict(hail21="the county's share of all-cause indemnity paid for cause 21 Hail (placebo cause)",
                    freeze42="the county's share of all-cause indemnity paid for cause 42 Freeze (placebo cause)",
                    em31_no_pp=f"the county's cause-31 share with the prevented-planting stage records ({', '.join(PP)}) removed from numerator and denominator",
                    em31_no_pp_numerator=f"the county's cause-31 indemnity without the prevented-planting stage records ({', '.join(PP)}) over its all-cause indemnity with them")
        for a, w in what.items():
            arm(f"further.further8.winter_wheat.{a}", d["arms"][a], w, "run_placebo_causes")
    elif ID == "within_class":
        P = "further.further8.winter_wheat.aridity.r_1950_2021"
        o = d["overall"]
        put(P + ".n_states", o["n_states"], f"winter wheat: number of states holding the {o['n']} counties of further8 whose correlation of {R} "
            f"with the excess-moisture share is further.further8.winter_wheat.rho (interval {o['rho_ci']})", o["n"], "states", "run_within_class")
        for cl, *_ in EA.CLASSES:
            w = d["within"][cl]
            put(f"{P}.within.{cl}.n_states", w["n_states"], f"winter wheat: number of states holding the {w['n']} {cl.replace('_', ' ')} counties "
                f"of further.further8.winter_wheat.aridity.r_1950_2021.within.{cl}.rho", w["n"], "states", "run_within_class")
        for name, v in d["contrasts"].items():
            a, b = name.split("_minus_")
            nn = d["within"][a]["n"] + d["within"][b]["n"]
            put(f"{P}.contrast.{name}.rho_diff", v["diff"], f"winter wheat: within-class Spearman rho of {R} with the excess-moisture share, "
                f"{a.replace('_', ' ')} counties ({d['within'][a]['n']}) minus {b.replace('_', ' ')} counties ({d['within'][b]['n']})", nn, "rho", "run_within_class")
            put(f"{P}.contrast.{name}.rho_diff_ci", v["ci"], CI + f"; the two classes' rho in the same draw differenced ({v['draws_used']} draws with both defined)", nn, "rho", "run_within_class")
        a = d["r_1950_2021_same_counties"]
        put("further.further8.winter_wheat.aridity.r_1950_2021.on_r_1989_2021_counties.rho", a["rho"],
            f"winter wheat: Spearman's rho of {R} with the excess-moisture share ({COL}), on the {a['n']} counties in {a['n_states']} states of "
            "further.further8.winter_wheat.aridity.r_1989_2021 (finite county r over 1989-2021 and an aridity index)", a["n"], "rho", "run_within_class")
        put("further.further8.winter_wheat.aridity.r_1950_2021.on_r_1989_2021_counties.rho_ci", a["rho_ci"], CI, a["n"], "rho", "run_within_class")
        v = d["r_1989_2021_minus_r_1950_2021"]
        put("further.further8.winter_wheat.aridity.r_1989_2021_minus_r_1950_2021.rho_diff", v["diff"],
            f"winter wheat: Spearman rho with the excess-moisture share of the county r computed over 1989-2021 minus that of the county r over "
            f"1950-2021, on the same {a['n']} counties", a["n"], "rho", "run_within_class")
        put("further.further8.winter_wheat.aridity.r_1989_2021_minus_r_1950_2021.rho_diff_ci", v["ci"],
            CI + f"; the two rho in the same draw differenced ({v['draws_used']} draws)", a["n"], "rho", "run_within_class")
    elif ID == "crops":
        emw = "the county's share of all-cause indemnity paid for cause 31 Excess Moisture/Precipitation/Rain"
        lc = ("the county's excess-moisture loss cost: cause-31 indemnity over the liability of every insured unit "
              "(RMA Summary of Business by county and coverage level, sobcov 1989-2021, summed over plans and coverage levels), both summed 1989-2021")
        for c, o in d["crops"].items():
            cc = c.replace("_", " ")
            if c != "winter_wheat":
                f = o["share"]
                put(f"further.further8.{c}.partial_rho_given_aridity", f["partial_rho_given_aridity"],
                    f"{cc}: rank partial correlation, given the UNEP aridity index, of {R} with {emw} ({COL}), across the {f['n']} counties of further.further8.{c}.rho; "
                    "the construction of further.further8.winter_wheat.aridity.r_1950_2021.partial_rho", f["n"], "rho", "run_crops")
                put(f"further.further8.{c}.partial_rho_given_aridity_ci", f["partial_ci"], CI, f["n"], "rho", "run_crops")
                v = d["diffs"][f"winter_wheat_minus_{c}"]["share"]
                put(f"further.further8.winter_wheat_minus_{c}.rho_diff", v["diff"], f"further.further8.winter_wheat.rho minus further.further8.{c}.rho "
                    f"(Spearman rho of {R} with {emw}, each across its crop's counties)", f["n"], "rho", "run_crops")
                put(f"further.further8.winter_wheat_minus_{c}.rho_diff_ci", v["ci"], CI + f"; the two crops' rho in the same draw differenced ({v['draws_used']} draws)", f["n"], "rho", "run_crops")
            le = o["r_le_0"]
            put(f"further.further8.{c}.r_le_0.rho", le["rho"], f"{cc}: Spearman's rho of {R} with {emw} ({COL}), across the counties of further.further8.{c}.rho "
                f"whose county r is at or below zero; {le['n']} counties in {le['n_states']} states" + (" (fewer than 10 states: descriptive)" if le["descriptive"] else ""),
                le["n"], "rho", "run_crops")
            put(f"further.further8.{c}.r_le_0.rho_ci", le["rho_ci"], CI + (f"; {le['nan_draws']} of the 2,000 draws gave no defined rank correlation "
                "(fewer than three county draws, or no rank spread, from the cell's states) and are dropped" if le["nan_draws"] else ""), le["n"], "rho", "run_crops")
            if d["sob"]["pass_"]:
                e = o["em_loss_cost"]
                put(f"further.further8.{c}.em_loss_cost.rho", e["rho"], f"{cc}: Spearman's rho of {R} with {lc}, across the {e['n']} counties of further.further8.{c}.rho "
                    f"with positive liability, {e['n_states']} states", e["n"], "rho", "run_crops")
                put(f"further.further8.{c}.em_loss_cost.rho_ci", e["rho_ci"], CI, e["n"], "rho", "run_crops")
                if c != "winter_wheat":
                    v = d["diffs"][f"winter_wheat_minus_{c}"]["loss_cost"]
                    put(f"further.further8.winter_wheat_minus_{c}.em_loss_cost.rho_diff", v["diff"],
                        f"further.further8.winter_wheat.em_loss_cost.rho minus further.further8.{c}.em_loss_cost.rho", e["n"], "rho", "run_crops")
                    put(f"further.further8.winter_wheat_minus_{c}.em_loss_cost.rho_diff_ci", v["ci"], CI + f"; differenced in the same draw ({v['draws_used']} draws)", e["n"], "rho", "run_crops")
    elif ID == "disease":
        for a in ("disease81", "disease_quality", "wet_complex"):
            arm(f"further.further8.winter_wheat.{a}", d["arms"][a], f"the county's share of all-cause indemnity paid for {CAUSE_TEXT[a]}", "run_disease",
                within=[c for c in EA.CLASSES if c[0] == "humid"])
    return k

def numbers(ID, publish):
    k = keys(ID)
    print(json.dumps({kk: v["value"] for kk, v in k.items()}, indent=0)); print(len(k), "keys")
    if publish:
        import publish_values
        publish_values.append(k)
        print("appended", len(k), publish_values.PUBLISHED)

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "table":
        stage_table()
    elif st == "selftest":
        sys.exit(0 if selftest() else 1)
    elif st in RUNS:
        gate_passed()
        RUNS[st](load_table()[0])
    elif st == "numbers":
        numbers(sys.argv[2], "--publish" in sys.argv)
    else:
        raise SystemExit(f"unknown mode {st}")
