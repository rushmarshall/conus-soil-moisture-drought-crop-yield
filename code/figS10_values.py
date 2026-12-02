
"""Values behind Figure S10: the multi-dataset comparison by stratum.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, time, argparse, hashlib
sys.dont_write_bytecode = True
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(RESULTS, "figure_S10")
SUB = ROOT
CODE = os.path.join(ROOT, "code"); RES = RESULTS
sys.path.insert(0, CODE)
import multi_dataset as H
import values_ledger as NL

PLANT = os.environ.get("P_PLANT", "")
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
MAPCROPS = ("corn", "soybean", "winter_wheat", "sorghum")
INDEX = H.INDEX
REF = H.REF
SERIES = H.SERIES
assert SERIES[0] == REF
COMP = SERIES[1:]
ARID = ("arid_semiarid", "dry_subhumid", "humid")
REGION_SLUG = H.REGION_SLUG
SNAME = {"cci": "ESA CCI Combined v09.2 ESMI", "gleam_sms": "GLEAM v4.3a surface ESMI",
         "e5esmi_l0_28": "ERA5-Land ESMI 0-28 cm", "gleam_smrz": "GLEAM v4.3a root-zone ESMI"}
SRC = "results/figure_S10/data/multi_dataset_plate_values.json"
TOL = 1e-12

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--write", action="store_true"); ap.add_argument("--ledger", default=NL.LEDGER)
    a = ap.parse_args()
    N = json.load(open(NL.LEDGER))
    key = lambda k: N[k]["value"]
    pc = pd.read_csv(os.path.join(RES, "multi_dataset", "per_county.csv.gz"))
    st = H.strata_table()[["crop", "FIPS", "region", "arid"]]
    pc = pc.merge(st, left_on=["crop", "fips"], right_on=["crop", "FIPS"], how="left")
    if PLANT == "mapclass":
        i = pc.index[(pc.crop == "soybean") & (pc.mapclass == 3)][0]; pc.loc[i, "mapclass"] = 2
    fail, V = [], dict(crops={}, idx_allcrops={}, mapreg={}, full_record={})
    pooled = {s: [] for s in COMP}
    for c in CROPS:
        q = pc[(pc.crop == c) & (pc.mapclass >= 0)].sort_values("fips")
        if PLANT == "dropidx" and c == "cotton":
            q = q.iloc[1:]
        n = len(q)
        if n != key(f"multi_dataset.sample.{c}.n_counties"):
            fail.append(f"{c}: {n} counties against multi_dataset.sample.{c}.n_counties {key(f'multi_dataset.sample.{c}.n_counties')}")
        r = {}
        for s in SERIES:
            v = q[f"r|{s}|m03"].to_numpy(float)
            if PLANT == "rmean" and c == "corn" and s == "cci":
                v = v.copy(); v[0] += 0.01
            if not np.isfinite(v).all() or abs(v.mean() - key(f"multi_dataset.r.{s}.{c}.all.mean")) > TOL:
                fail.append(f"{c} {s}: mean {np.nanmean(v):.12f} against the key")
            r[s] = v.tolist()
        idx = {}
        for s in COMP:
            v = q[f"idx|{s}"].to_numpy(float)
            if abs(np.nanmedian(v) - key(f"multi_dataset.idxcorr.{s}.{c}.median")) > TOL:
                fail.append(f"{c} {s}: median")
            for k in ARID:
                m = (q.arid == k).to_numpy()
                kv = key(f"multi_dataset.idxcorr.{s}.{c}.{k}.mean")
                got = float(np.nanmean(v[m])) if m.any() else float("nan")
                if not ((np.isnan(got) and kv is None) or (kv is not None and abs(got - kv) <= TOL)):
                    fail.append(f"{c} {s} {k}: {got} against {kv}")
            idx[s] = v.tolist()
            pooled[s].append(q[[f"idx|{s}", "arid"]])
        sh = {k: float(100 * (q.mapclass == k).mean()) for k in range(4)}
        for k in range(4):
            if abs(sh[k] - key(f"multi_dataset.map.{c}.share_class{k}")) > TOL:
                fail.append(f"{c} class {k}: {sh[k]:.12f} against the key")
        V["crops"][c] = dict(n=n, fips=q.fips.astype(int).tolist(), mapclass=q.mapclass.astype(int).tolist(), r=r, idx=idx,
                             region=q.region.tolist())
        V["full_record"][c] = key(f"coupling.{INDEX}.{c}.l0_7.m03.eval.mean_r")
        if c in MAPCROPS:
            V["mapreg"][c] = {}
            for reg, slug in REGION_SLUG.items():
                m = (q.region == reg).to_numpy()
                V["mapreg"][c][slug] = dict(region=reg, n=int(m.sum()),
                                            share_class3=float(100 * (q.mapclass.to_numpy()[m] == 3).mean()) if m.any() else None)
    for s in COMP:
        d = pd.concat(pooled[s])
        V["idx_allcrops"][s] = dict(median=float(np.nanmedian(d[f"idx|{s}"])), n=int(d[f"idx|{s}"].notna().sum()),
                                  by_arid={k: dict(mean=float(np.nanmean(d.loc[d.arid == k, f"idx|{s}"])),
                                                   n=int(d.loc[d.arid == k, f"idx|{s}"].notna().sum())) for k in ARID})
    if fail:
        print("REFUSED, nothing written:"); [print(" ", f) for f in fail]; sys.exit(2)
    if PLANT:
        print(f"PLANT {PLANT} NOT REFUSED"); sys.exit(3)
    out = os.path.join(F, "data", "multi_dataset_plate_values.json")
    V["inputs"] = {p: hashlib.sha256(open(os.path.join(RES, p), "rb").read()).hexdigest()[:16]
                   for p in ("multi_dataset/per_county.csv.gz", "multi_dataset/stats.json")}
    json.dump(V, open(out, "w"), indent=0, sort_keys=True)
    print("gates to PASS; values", hashlib.sha256(open(out, "rb").read()).hexdigest()[:16])
    E = {}
    for s in COMP:
        p = V["idx_allcrops"][s]
        E[f"multi_dataset.idxcorr_allcrops.{s}.median"] = dict(value=p["median"], n=p["n"], source=SRC, line="figS10_values.py main",
            definition=f"median over the county-crop pairs of the five crops' common samples of the Pearson r between {SNAME[s]} and ERA5-Land ESMI 0-7 cm (3-month, evaluation month, common years, 1980-2014)")
        for k in ARID:
            E[f"multi_dataset.idxcorr_allcrops.{s}.{k}.mean"] = dict(value=p["by_arid"][k]["mean"], n=p["by_arid"][k]["n"], source=SRC, line="figS10_values.py main",
                definition=f"mean over the county-crop pairs of the five crops' common samples in the {k.replace('_', ' ')} class (UNEP index, merged classes) of the Pearson r between {SNAME[s]} and ERA5-Land ESMI 0-7 cm (3-month, evaluation month)")
    for c, regs in V["mapreg"].items():
        for slug, d in regs.items():
            E[f"multi_dataset.mapreg.{c}.{slug}.n"] = dict(value=d["n"], n=d["n"], source=SRC, line="figS10_values.py main",
                definition=f"{c}, {d['region']}: counties of the 3-month common sample in the region")
            E[f"multi_dataset.mapreg.{c}.{slug}.share_class3"] = dict(value=d["share_class3"], n=d["n"], source=SRC, line="figS10_values.py main",
                definition=f"{c}, {d['region']}: percent of the region's common-sample counties where ERA5-Land ESMI 0-7 cm, ESA CCI and GLEAM surface all give r above zero with BH q below 0.05 (3-month, evaluation month, 1980-2014)")
    print(json.dumps(dict(n_keys=len(E))))
    if a.write:
        lock = a.ledger + ".lockdir"
        for _ in range(120):
            try:
                os.mkdir(lock); break
            except FileExistsError:
                time.sleep(1)
        else:
            raise SystemExit("ledger lock held for 120 s; nothing written")
        try:
            before = NL.load(a.ledger); NL.add(E, a.ledger); after = NL.load(a.ledger)
            assert all(after[k] == before[k] for k in before) and len(after) == len(before) + len(E)
            assert all(after[k]["value"] == E[k]["value"] for k in E)
        finally:
            os.rmdir(lock)
        print("written", len(E), "keys to", a.ledger, f"({len(before)} to {len(after)})")

if __name__ == "__main__":
    main()
