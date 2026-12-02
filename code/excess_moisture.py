
"""Spearman correlation across counties between the county r of the 3-month ESMI and the excess-moisture share of crop-insurance indemnity, 1989 to 2021, from the RMA cause-of-loss files.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time, hashlib, zipfile, shutil, subprocess
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import numpy as np
INDEX = "esmi"

PAPERS = ROOT
R2 = RESULTS
LEDGER = f"{R2}/values.json"
OUT = f"{R2}/"
ARCH = SOURCE + "/rma_cause_of_loss"
NAS = WORK + "/further/further8"
SCR = (WORK + "/scratch/excess_moisture")
TABLE = "rma_col_county_crop_year_1989_2021.csv.gz"
YEARS = range(1989, 2022)
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
COMMODITY = {b"0041": "corn", b"0081": "soybean", b"0011": "winter_wheat", b"0021": "cotton", b"0051": "sorghum"}
EM_CODE = b"31"
F_YEAR, F_ST, F_CO, F_COM, F_CAUSE, F_PREM, F_IND, F_LR, NF = 0, 1, 3, 5, 11, 21, 28, 29, 30
LR_TOL, LR_SHARE_MIN = 0.0051, 0.99
MIN_IND_YEARS = 5
SEED, N_BOOT = 20261116, 2000
SEED_SHUFFLE = 20261116 + 600 + 8
MIN_STATES = 10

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

def num(b):
    try:
        return float(b.strip().strip(b"\x00"))
    except ValueError:
        return None

def parse(paths):
    tab, gate, drops = {}, {}, dict(field_count=0, year_mismatch=0, bad_county=0, nonnumeric_indemnity=0)
    for ay in sorted(paths):
        if ay not in YEARS:
            continue
        z = zipfile.ZipFile(paths[ay]); assert len(z.namelist()) == 1, paths[ay]
        n_lr = n_ok = 0
        for line in z.open(z.namelist()[0]):
            f = line.rstrip(b"\r\n").split(b"|")
            if len(f) != NF:
                drops["field_count"] += 1; continue
            ind = num(f[F_IND]); prem = num(f[F_PREM]); lr = num(f[F_LR])
            if prem is not None and prem > 0 and ind is not None and lr is not None:
                n_lr += 1; n_ok += abs(ind / prem - lr) <= LR_TOL
            crop = COMMODITY.get(f[F_COM].strip())
            if crop is None:
                continue
            if num(f[F_YEAR]) != ay:
                drops["year_mismatch"] += 1; continue
            try:
                fips = int(f[F_ST]) * 1000 + int(f[F_CO])
            except ValueError:
                drops["bad_county"] += 1; continue
            if ind is None:
                drops["nonnumeric_indemnity"] += 1; continue
            e = tab.setdefault((fips, crop, ay), [0.0, 0.0, 0, 0])
            e[0] += ind; e[2] += 1
            if f[F_CAUSE].strip() == EM_CODE:
                e[1] += ind; e[3] += 1
        gate[ay] = dict(n_rows_tested=n_lr, share_ok=n_ok / n_lr if n_lr else None,
                        pass_=bool(n_lr and n_ok / n_lr >= LR_SHARE_MIN))
    return tab, gate, drops

def shares(tab, crop, fips_set):
    acc = {}
    for (fp, c, y), (a, em, _, _) in tab.items():
        if c != crop:
            continue
        s = acc.setdefault(fp, [0.0, 0.0, 0]); s[0] += a; s[1] += em; s[2] += a > 0
    in_set = {fp: v for fp, v in acc.items() if fp in fips_set}
    return in_set, len(acc) - len(in_set)

def draws(states_union):
    U = np.array(sorted(states_union))
    idx = np.random.default_rng(SEED).integers(0, len(U), size=(N_BOOT, len(U)))
    cnt = np.zeros((N_BOOT, len(U))); np.add.at(cnt, (np.repeat(np.arange(N_BOOT), len(U)), idx.ravel()), 1)
    return U, cnt

def mult(U, cnt, states):
    pos = np.searchsorted(U, states); pos = np.clip(pos, 0, len(U) - 1)
    m = cnt[:, pos]; m[:, U[pos] != states] = 0.0
    return m

def wranks(v, m):
    u, inv = np.unique(v, return_inverse=True)
    W = np.bincount(inv, weights=m, minlength=len(u)); below = np.cumsum(W) - W
    return below[inv] + (W[inv] + 1) / 2

def wspearman(x, y, m):
    m = np.asarray(m, float)
    if m.sum() < 3:
        return np.nan
    rx, ry = wranks(x, m), wranks(y, m); s = m.sum()
    dx = rx - (m * rx).sum() / s; dy = ry - (m * ry).sum() / s
    with np.errstate(invalid="ignore", divide="ignore"):
        return (m * dx * dy).sum() / np.sqrt((m * dx * dx).sum() * (m * dy * dy).sum())

def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic)

def ci95(b):
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

def close(a, b, tol):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(a.shape == b.shape and np.all(np.abs(a - b) <= tol)), float(np.max(np.abs(a - b)))

def record_r():
    import pandas as pd
    cs = pd.read_csv(f"{R2}/panel/county_set.csv")
    cp = pd.read_csv(f"{R2}/statistics/coupling_per_county.csv.gz")
    cp = cp[(cp.month == "eval") & (cp.series == f"{INDEX}_swvl1_m03")]
    out = {}
    for c in CROPS:
        fips = np.sort(cs[cs.crop == c].FIPS.values)
        r = cp[cp.crop == c].set_index("FIPS").r.reindex(fips).values.astype(float)
        out[c] = (fips, fips // 1000, r)
    return out, set(cs.FIPS.values // 1000)

def row(y, fips, com, cause, ind, field1=None):
    prem = 100.0
    f = [b""] * NF
    f[F_YEAR] = str(y if field1 is None else field1).encode(); f[F_ST] = b"%02d" % (fips // 1000)
    f[2] = b"XX"; f[F_CO] = b"%03d" % (fips % 1000); f[4] = b"Synthetic"; f[F_COM] = com; f[6] = b"SYN"
    f[7] = b"90"; f[9] = b"A"; f[10] = b"H "; f[F_CAUSE] = cause; f[13] = b"07"; f[14] = b"JUL"; f[15] = b"\x00"
    f[16] = b"1"; f[17] = b"1"; f[F_PREM] = b"%.10f" % prem; f[F_IND] = b"%.10f" % ind
    f[F_LR] = b"%.2f" % (ind / prem)
    return b"|".join(f) + b"\r\n"

def plant_archives(tag, svals, rec):
    d = os.path.join(SCR, f"plant_{tag}"); os.makedirs(d, exist_ok=True)
    lines = {y: [] for y in list(range(1989, 1997)) + [2022]}
    com_of = {v: k for k, v in COMMODITY.items()}
    for c in CROPS:
        fips, _, r = rec[c]; f = fips[np.isfinite(r)]
        for fp, s in zip(f, svals[c]):
            for y in range(1989, 1996):
                lines[y] += [row(y, fp, com_of[c], b"31", 1000 * s), row(y, fp, com_of[c], b"11", 1000 * (1 - s))]
            lines[1996].append(row(1996, fp, com_of[c], b"00", -10.0))
            lines[2022].append(row(2022, fp, com_of[c], b"31", 5000.0))
            lines[1991].append(row(1991, fp, com_of[c], b"31", 5000.0, field1=1992))
        lines[1990].append(row(1990, 1999, com_of[c], b"31", 5000.0))
    for fp in sorted(set(np.concatenate([rec[c][0] for c in CROPS]))):
        for com in (b"0022", b"0043"):
            lines[1990].append(row(1990, fp, com, b"31", 5000.0))
    paths = {}
    for y, ls in lines.items():
        p = os.path.join(d, f"colsom_{y}.zip")
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(f"colsom_{y}.txt", b"".join(ls))
        paths[y] = p
    return paths

def plant_s(rec):
    out = {}
    for c in CROPS:
        fips, _, r = rec[c]; ok = np.isfinite(r); f, rr = fips[ok], r[ok]
        rank = np.empty(len(rr)); rank[np.lexsort((f, rr))] = np.arange(len(rr))
        out[c] = (rank + 0.5) / len(rr)
    return out

def run_plant(tag, svals, rec):
    tab, gate, drops = parse(plant_archives(tag, svals, rec))
    res = {}
    for c in CROPS:
        fips, _, r = rec[c]; ok = np.isfinite(r); f, rr = fips[ok], r[ok]
        acc, outside = shares(tab, c, set(f.tolist()))
        sh = np.array([acc[fp][1] / acc[fp][0] for fp in f])
        exp = 7000 * svals[c] / 6990
        res[c] = dict(n=len(f), max_abs_share_err=float(np.max(np.abs(sh - exp))), rho=spearman(rr, sh),
                      n_ind_years_min=int(min(acc[fp][2] for fp in f)), outside_set=outside)
    return res, gate, drops

def main():
    os.makedirs(SCR, exist_ok=True)
    zips = {y: f"{ARCH}/colsom_{y}.zip" for y in YEARS}
    assert all(os.path.exists(p) for p in zips.values()), "archive missing"
    zsha = {f"colsom_{y}.zip": sha(p) for y, p in zips.items()}
    log("archives hashed")
    L = json.load(open(LEDGER))
    rec, union = record_r(); U, cnt = draws(union)

    rgate = {}
    for c in CROPS:
        fips, st, r = rec[c]; M = mult(U, cnt, st); f = np.isfinite(r)
        mean = float(r[f].mean())
        with np.errstate(invalid="ignore", divide="ignore"):
            b = (M[:, f] @ r[f]) / M[:, f].sum(1)
        rgate[c] = dict(mean_r=close(mean, L[f"coupling.{INDEX}.{c}.l0_7.m03.eval.mean_r"]["value"], 1e-12),
                        mean_r_ci=close(ci95(b), L[f"coupling.{INDEX}.{c}.l0_7.m03.eval.mean_r_ci"]["value"], 1e-12))
    rgate_ok = all(v["mean_r"][0] and v["mean_r_ci"][0] for v in rgate.values())
    log(f"r gate {rgate_ok}")

    s = plant_s(rec)
    p_res, p_gate, p_drops = run_plant("monotone", s, rec)
    rng = np.random.default_rng(SEED_SHUFFLE)
    s_sh = {c: s[c][rng.permutation(len(s[c]))] for c in CROPS}
    q_res, q_gate, q_drops = run_plant("shuffled", s_sh, rec)
    for c in CROPS:
        q_res[c]["bound"] = 3 / np.sqrt(q_res[c]["n"] - 1)
    plant_ok = all(p_res[c]["max_abs_share_err"] <= 1e-12 and p_res[c]["rho"] > 0.99 for c in CROPS)
    shuffle_ok = all(abs(q_res[c]["rho"]) < q_res[c]["bound"] for c in CROPS)
    decoys_ok = (p_drops["year_mismatch"] == len(np.concatenate([rec[c][0][np.isfinite(rec[c][2])] for c in CROPS]))
                 and all(v["pass_"] for v in p_gate.values()) and 2022 not in p_gate
                 and all(p_res[c]["outside_set"] == 1 for c in CROPS))
    log(f"plant {plant_ok} shuffle {shuffle_ok} decoys {decoys_ok}")

    x = rec["corn"][2][np.isfinite(rec["corn"][2])]; y = s_sh["corn"]
    m0 = mult(U, cnt, rec["corn"][1][np.isfinite(rec["corn"][2])])[0]
    fgate = dict(unit=close(wspearman(x, y, np.ones(len(x))), spearman(x, y), 1e-12),
                 draw0=close(wspearman(x, y, m0), spearman(np.repeat(x, m0.astype(int)), np.repeat(y, m0.astype(int))), 1e-12))
    fgate_ok = fgate["unit"][0] and fgate["draw0"][0]
    log(f"rho gate {fgate_ok}")

    out = dict(item="", r_gate=rgate, r_gate_pass=rgate_ok, rho_gate=fgate,
               rho_gate_pass=fgate_ok,
               plant=dict(monotone=p_res, shuffled=q_res, decoy_drops=p_drops, plant_layout_gate=p_gate,
                          pass_=plant_ok, shuffle_pass=shuffle_ok, decoys_pass=decoys_ok))
    pre_ok = rgate_ok and fgate_ok and plant_ok and shuffle_ok and decoys_ok
    if pre_ok:
        tab, gate, drops = parse(zips)
        layout_ok = all(v["pass_"] for v in gate.values()) and len(gate) == len(YEARS)
        out.update(layout_gate=gate, layout_gate_pass=layout_ok, drops=drops)
        log(f"layout gate {layout_ok}")
        if layout_ok:
            res = {}
            for c in CROPS:
                fips, st, r = rec[c]; ok = np.isfinite(r); f, rr, ss = fips[ok], r[ok], st[ok]
                acc, outside = shares(tab, c, set(f.tolist()))
                keep = np.array([fp in acc and acc[fp][2] >= MIN_IND_YEARS and acc[fp][0] > 0 for fp in f])
                sh = np.array([acc[fp][1] / acc[fp][0] for fp in f[keep]])
                x, st_k = rr[keep], ss[keep]; M = mult(U, cnt, st_k)
                b = np.array([wspearman(x, sh, M[i]) for i in range(N_BOOT)])
                ci = ci95(b)
                res[c] = dict(n_counties=int(keep.sum()), n_states=int(len(np.unique(st_k))),
                              descriptive=bool(len(np.unique(st_k)) < MIN_STATES),
                              rho=spearman(x, sh), rho_ci=ci, ci_excludes_zero=bool(ci[0] > 0 or ci[1] < 0),
                              em_share_median=float(np.median(sh)),
                              em_share_iqr=[float(np.percentile(sh, 25)), float(np.percentile(sh, 75))],
                              n_share_outside_0_1=int(((sh < 0) | (sh > 1)).sum()),
                              n_set_finite_r=int(ok.sum()), n_set_no_rma_row=int(sum(fp not in acc for fp in f)),
                              n_dropped_lt5_years_or_nonpositive=int(sum(fp in acc for fp in f) - keep.sum()),
                              n_rma_counties_outside_set=int(outside))
            out["results"] = res

            import pandas as pd
            inv = {v: k.decode() for k, v in COMMODITY.items()}
            df = pd.DataFrame([(fp, inv[c], c, y, a, em, n, ne) for (fp, c, y), (a, em, n, ne) in sorted(tab.items())],
                              columns=["FIPS", "rma_commodity", "crop", "year", "indem_all", "indem_em31", "n_rows", "n_rows_em31"])
            loc = os.path.join(SCR, TABLE); df.to_csv(loc, index=False, compression="gzip", float_format="%.4f")
            tsha = sha(loc)
            subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", "mkdir", "-p", NAS], check=True)
            subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", "cp", loc, os.path.join(NAS, TABLE)], check=True)
            nsha = sha(os.path.join(NAS, TABLE)); assert nsha == tsha, "work folder copy differs"
            os.remove(loc)
            out["table"] = dict(nas_path=os.path.join(NAS, TABLE), sha256=tsha, rows=len(df), read_back_equal=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "further8.json"), "w") as f:
        json.dump(jsonable(out), f, indent=1)
    man = dict(script=dict(path="code/excess_moisture.py", sha256=sha(os.path.abspath(__file__))),
               result=dict(path="results/further/further8.json", sha256=sha(os.path.join(OUT, "further8.json"))),
               archives_sha256=zsha, archive_dir=ARCH, table=out.get("table"),
               inputs_local={p: sha(p) for p in (f"{R2}/panel/county_set.csv", f"{R2}/statistics/coupling_per_county.csv.gz")})
    with open(os.path.join(OUT, "further8_MANIFEST.json"), "w") as f:
        json.dump(man, f, indent=1)
    shutil.rmtree(os.path.join(SCR, "plant_monotone"), ignore_errors=True)
    shutil.rmtree(os.path.join(SCR, "plant_shuffled"), ignore_errors=True)
    os.rmdir(SCR) if os.path.isdir(SCR) and not os.listdir(SCR) else None
    log(f"wrote further8.json, results={'results' in out}")

if __name__ == "__main__":
    main()
