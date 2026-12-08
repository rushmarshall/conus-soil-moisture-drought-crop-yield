
"""Values behind Figure 5: mean county correlation by irrigated fraction within each region.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib, argparse, time
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import values_ledger as NL
from county_statistics import INDEX

RES = os.path.join(HERE, "..", "results")
REL = "results/"
PINS = {"panel/county_set.csv": PIN("f6bae1831d3115ef64b9ed6a73d2e0377fb17ab6d0666243dbd25d8927cd231b"),
        "panel/irrigated_share_by_county.csv": PIN("427043a38f7dd8ea7883db0c88dc2d34857d13ad07466a91ec89af9e48b1f3b0"),
        "diagnostics/region_membership.csv": PIN("03c32da2eaaa166d3b30089edd8e3166490028115b9c551e9759ea269dfdcac8"),
        "statistics/coupling_per_county.csv.gz": PIN("b03216a56bc7f46d366cec32f507cf96c301e18d16055181f32afc2a77d70a1c"),
        "statistics/cv_per_county.csv.gz": PIN("18064b18b7da457f1d0590f733ed466381be69ad5049b49506ab1f643c6ab5e1")}
OUT = os.path.join(RES, "statistics", "sn4_region.json")
LOCK = os.path.join(RES, "NUMBERS.json.lockdir")
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
REGIONS = ("Corn Belt", "Gt Plains", "Delta/SE", "West", "Eastern")
SLUG = {"Corn Belt": "corn_belt", "Gt Plains": "gt_plains", "Delta/SE": "delta_se", "West": "west", "Eastern": "eastern"}
BINS = [0.0, 0.10, 0.25, 0.50, np.inf]
CLS = ("c0_lt0p10", "c1_0p10_0p25", "c2_0p25_0p50", "c3_ge0p50")
CLS_DEF = ("below 0.10", "0.10 to 0.25", "0.25 to 0.50", "0.50 and above")
SERIES = {"m01": f"{INDEX}_swvl1_m01", "m03": f"{INDEX}_swvl1_m03", "m06": f"{INDEX}_swvl1_m06"}
N_BOOT, SEED, N_MIN, S_MIN = 2000, 20261116, 30, 5
BASE = INDEX + ".{c}.l0_7.m03.eval"

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def load():
    for rel, h in PINS.items():
        assert sha(os.path.join(RES, rel)) == h, f"input changed since pinned: {rel}"
    cs = pd.read_csv(os.path.join(RES, "panel/county_set.csv"))[["crop", "FIPS", "State_FIPS"]]
    irr = pd.read_csv(os.path.join(RES, "panel/irrigated_share_by_county.csv"))[["crop", "FIPS", "irrigated_share"]]
    rg = pd.read_csv(os.path.join(RES, "diagnostics/region_membership.csv"))[["crop", "FIPS", "region"]]
    cp = pd.read_csv(os.path.join(RES, "statistics/coupling_per_county.csv.gz"))
    cp = cp[(cp.series == SERIES["m03"]) & (cp.month == "eval")][["crop", "FIPS", "r"]]
    cv = pd.read_csv(os.path.join(RES, "statistics/cv_per_county.csv.gz"))
    cv = cv[cv.series.isin(SERIES.values())][["crop", "FIPS", "series", "cvr2_block"]]
    d = cs.merge(irr, on=["crop", "FIPS"], how="left").merge(rg, on=["crop", "FIPS"], how="left")
    d = d.merge(cp, on=["crop", "FIPS"], how="left")
    led = NL.load()
    return d, cv, led

def draws(states):
    U = np.array(sorted(set(states)))
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(U), size=(N_BOOT, len(U)))
    cnt = np.zeros((N_BOOT, len(U)))
    np.add.at(cnt, (np.repeat(np.arange(N_BOOT), len(U)), idx.ravel()), 1)
    return U, cnt

def bmean(v, w, M):
    f = np.isfinite(v) & w
    with np.errstate(invalid="ignore", divide="ignore"):
        return M[:, f] @ v[f] / M[:, f].sum(1)

def ci(b):
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

def compute(d, cv, led, plant=None):
    d = d.copy()
    if plant == "county":
        i = d.index[(d.crop == "corn") & (d.irrigated_share >= 0.25)][0]
        d.loc[i, "r"] += 0.2
    U, cnt = draws(d.State_FIPS.unique())
    out = dict(cells={}, contrasts={}, cv={})
    checks = {}
    for c in CROPS:
        x = d[d.crop == c].reset_index(drop=True)
        s, r, reg = x.irrigated_share.values, x.r.values.astype(float), x.region.values
        stf = x.State_FIPS.values
        has = np.isfinite(s)
        k = np.where(has, np.searchsorted(BINS, np.nan_to_num(s, nan=-1), side="right") - 1, -1)
        M = cnt[:, np.searchsorted(U, x.State_FIPS.values)]
        out["cells"][c], out["contrasts"][c] = {}, {}
        for rg in REGIONS:
            out["cells"][c][rg] = []
            for j in range(4):
                w = (reg == rg) & (k == j)
                out["cells"][c][rg].append(dict(n=int(w.sum()), mean=float(np.mean(r[w])) if w.any() else None,
                                                n_states=int(len(set(stf[w])))))
            w0 = (reg == rg) & (k == 0)
            out["contrasts"][c][rg] = {}
            for j in (1, 2, 3):
                wj = (reg == rg) & (k == j)
                if w0.sum() >= 2 and wj.sum() >= 2:
                    ns = [int(len(set(stf[w0]))), int(len(set(stf[wj])))]
                    res = bool(w0.sum() >= N_MIN and wj.sum() >= N_MIN)
                    out["contrasts"][c][rg][CLS[j]] = dict(
                        diff=float(np.mean(r[wj]) - np.mean(r[w0])), ci=ci(bmean(r, wj, M) - bmean(r, w0, M)),
                        n=[int(w0.sum()), int(wj.sum())], resolved=res, n_states=ns,
                        resolved_s5=bool(res and min(ns) >= S_MIN))

        for cls, js in (("irrigated", (2, 3)), ("rainfed", (0, 1))):
            cells = [out["cells"][c][rg][j] for rg in REGIONS for j in js if out["cells"][c][rg][j]["n"]]
            n = sum(q["n"] for q in cells)
            m = sum(q["n"] * q["mean"] for q in cells) / n
            L = led[f"coupling_irr.{INDEX}.{c}.l0_7.m3.eval.{cls}.mean_r"]
            checks[f"recombine.{c}.{cls}"] = bool(abs(m - L["value"]) < 1e-12 and n == L["n"])
        checks[f"count.{c}"] = sum(q["n"] for rg in REGIONS for q in out["cells"][c][rg]) == int(has.sum())

        out["cv"][c] = {}
        for m_, ser in SERIES.items():
            y = x[["FIPS"]].merge(cv[(cv.crop == c) & (cv.series == ser)][["FIPS", "cvr2_block"]], on="FIPS", how="left")
            assert (y.FIPS.values == x.FIPS.values).all()
            v = y.cvr2_block.values.astype(float)
            ok = np.isfinite(v)
            hi, lo = has & (s >= 0.25) & ok, has & (s < 0.25) & ok
            num, den, lev_r, lev_i = 0.0, 0.0, 0.0, 0.0
            bnum, bden = np.zeros(N_BOOT), np.zeros(N_BOOT)
            used = []
            for rg in REGIONS:
                a, b = hi & (reg == rg), lo & (reg == rg)
                if a.sum() == 0 or b.sum() == 0:
                    continue
                wt = a.sum() * b.sum() / (a.sum() + b.sum())
                num += wt * (v[a].mean() - v[b].mean()); den += wt
                lev_i += wt * v[a].mean(); lev_r += wt * v[b].mean()
                na, nb = M[:, a].sum(1), M[:, b].sum(1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    wb = np.where((na > 0) & (nb > 0), na * nb / (na + nb), 0.0)
                    db = np.where(wb > 0, bmean(v, a, M) - bmean(v, b, M), 0.0)
                bnum += wb * db; bden += wb
                used.append(dict(region=rg, n_irrigated=int(a.sum()), n_rainfed=int(b.sum())))
            with np.errstate(invalid="ignore", divide="ignore"):
                bd = np.where(bden > 0, bnum / bden, np.nan)
            out["cv"][c][m_] = dict(diff=float(num / den), ci=ci(bd), regions=used,
                                    n=int(sum(q["n_irrigated"] + q["n_rainfed"] for q in used)),
                                    rainfed_adj=float(lev_r / den), irrigated_adj=float(lev_i / den))
            checks[f"levels.{c}.{m_}"] = bool(abs((lev_i - lev_r) / den - num / den) < 1e-12)
    return out, checks

def entries(out):
    L = "fig5_regions.py:" + str(next(i for i, l in enumerate(open(__file__), 1) if "def compute(" in l))
    src = REL + "statistics/coupling_per_county.csv.gz"
    E = {}
    for c in CROPS:
        b = BASE.format(c=c)
        for rg in REGIONS:
            for j, q in enumerate(out["cells"][c][rg]):
                if not q["n"]:
                    continue
                E[f"sn4.irr_region.{b}.{SLUG[rg]}.{CLS[j]}.mean_r"] = dict(
                    value=q["mean"], n=q["n"], unit="r", source=src, line=L,
                    definition=(f"cross-county mean Pearson r, ESMI 0-7 cm 3 months at the evaluation month against detrended "
                                f"yield, {c}, region {rg} (region_membership.csv), MIRCA-OS irrigated fraction {CLS_DEF[j]}"))
                E[f"sn4.irr_region.{b}.{SLUG[rg]}.{CLS[j]}.n_states"] = dict(
                    value=q["n_states"], n=q["n"], unit="states", source=REL + "panel/county_set.csv", line=L,
                    definition=(f"number of states (State_FIPS) holding the sample counties of {c}, region {rg}, MIRCA-OS "
                                f"irrigated fraction {CLS_DEF[j]}; the state floor of Figure 5 is {S_MIN}"))
            for cl, q in out["contrasts"][c][rg].items():
                j = CLS.index(cl)
                base = (f"{c}, region {rg}: mean r of irrigated fraction {CLS_DEF[j]} minus mean r below 0.10 "
                        f"(ESMI 0-7 cm 3 months, evaluation month)")
                kk = f"sn4.irr_region.{b}.{SLUG[rg]}.{cl}_minus_c0"
                E[kk + ".diff"] = dict(value=q["diff"], n=q["n"], unit="r", source=src, line=L, resolved=q["resolved"],
                                       definition=base)
                E[kk + ".diff_ci"] = dict(value=q["ci"], n=q["n"], unit="r", source=src, line=L, resolved=q["resolved"],
                                          definition="95% interval of that difference, joint state bootstrap "
                                                     "(2,000 draws, seed 20261116); " + base)
                E[kk + ".resolved_s5"] = dict(value=q["resolved_s5"], n=q["n"], n_states=q["n_states"], unit="flag",
                                              source=src, line=L,
                                              definition=(f"true where both classes hold {N_MIN} or more counties and {S_MIN} or "
                                                          f"more states (the interval resamples states); the "
                                                          f"'resolved' field of the .diff key applies the county floor alone; " + base))
        for m_, q in out["cv"][c].items():
            kk = f"sn4.cv_region.{INDEX}.{c}.l0_7.{m_}.eval.cvr2_block.irr_minus_rainfed"
            base = (f"{c}, ESMI 0-7 cm {m_}: within-region difference of mean blocked cross-validated R2, irrigated "
                    f"(MIRCA-OS fraction >= 0.25) minus rainfed, pooled over regions holding both classes with "
                    f"weights n_I n_R / (n_I + n_R)")
            E[kk + ".diff"] = dict(value=q["diff"], n=q["n"], unit="R2", source=REL + "statistics/cv_per_county.csv.gz",
                                   line=L, definition=base)
            E[kk + ".diff_ci"] = dict(value=q["ci"], n=q["n"], unit="R2", source=REL + "statistics/cv_per_county.csv.gz",
                                      line=L, definition="95% interval, joint state bootstrap with weights and "
                                                         "means recomputed in every draw; " + base)
            for lv, nm in (("rainfed_adj", "rainfed (fraction below 0.25)"), ("irrigated_adj", "irrigated (fraction 0.25 or more)")):
                kv = f"sn4.cv_region.{INDEX}.{c}.l0_7.{m_}.eval.cvr2_block.{lv}"
                E[kv] = dict(value=q[lv], n=q["n"], unit="R2", source=REL + "statistics/cv_per_county.csv.gz", line=L,
                             definition=(f"{c}, ESMI 0-7 cm {m_}: region-adjusted mean blocked cross-validated R2 of {nm} "
                                         f"counties, the regional class means weighted by n_I n_R / (n_I + n_R) over the "
                                         f"regions holding both classes; irrigated_adj minus rainfed_adj equals the "
                                         f"irr_minus_rainfed.diff key"))
    return E

def selftest():
    d, cv, led = load()
    _, ok = compute(d, cv, led)
    _, bad = compute(d, cv, led, plant="county")
    res = dict(real_all_checks=all(ok.values()), n_checks=len(ok),
               planted_county_refused=not bad["recombine.corn.irrigated"],
               others_unmoved=all(v for k, v in bad.items() if k != "recombine.corn.irrigated"))
    res["pass_"] = res["real_all_checks"] and res["planted_county_refused"] and res["others_unmoved"]
    print(json.dumps(res))
    return res["pass_"]

def locked_add(E, path):
    lock = path + ".lockdir"
    for _ in range(120):
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            time.sleep(1)
    else:
        raise SystemExit("ledger lock held for 120 s; nothing written")
    try:
        before = set(NL.load(path))
        NL.add(E, path)
        after = NL.load(path)
        assert before <= set(after), "a key present before the write is gone"
        assert all(after[k]["value"] == E[k]["value"] for k in E), "read-back differs"
    finally:
        os.rmdir(lock)
    return len(before), len(after)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--write", action="store_true"); ap.add_argument("--ledger", default=NL.LEDGER)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    d, cv, led = load()
    out, checks = compute(d, cv, led)
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}
    E = entries(out)
    led = NL.load(a.ledger)
    clash = [k for k in E if k in led]
    same = lambda u, v: bool(np.allclose(u, v, rtol=0, atol=1e-12)) if not isinstance(u, bool) else u == v
    differ = [k for k in clash if not same(led[k]["value"], E[k]["value"]) or led[k]["n"] != E[k]["n"]]
    new = {k: v for k, v in E.items() if k not in led}
    print(json.dumps(dict(n_keys=len(E), n_checks=len(checks), already_in_ledger=len(clash),
                          already_but_differ=differ[:5], n_new=len(new))))
    if a.write:
        assert not differ, differ[:5]
        nb, na = locked_add(new, a.ledger)
        if os.path.abspath(a.ledger) == os.path.abspath(NL.LEDGER):
            json.dump(out, open(OUT + ".tmp", "w"), indent=1, sort_keys=True)
            os.replace(OUT + ".tmp", OUT)
        print("written", len(new), "new keys to", a.ledger, f"({nb} to {na}); {len(clash)} present and equal")
