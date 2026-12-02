
"""Independent check of the 9- and 12-month cells of the multi-dataset comparison.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json
import numpy as np

LANE = os.environ.get("CH1_MULTI_DATASET_LONG_SCALES_DIR", WORK + "/multi_dataset_long_scales_cache")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "multi_dataset", "ts912")
CROPS = ("corn", "soybean", "winter_wheat", "cotton", "sorghum")
INDEX = "esmi"
REF = "e5esmi_l0_7"
FIVE = (REF, "cci", "gleam_sms", "e5esmi_l0_28", "gleam_smrz")
THREE = (REF, "cci", "gleam_sms")
TOL = 1e-9

def pearson(X, Y):
    r = np.full(len(X), np.nan)
    for i in range(len(X)):
        ok = np.isfinite(X[i]) & np.isfinite(Y[i])
        if ok.sum() >= 20:
            r[i] = np.corrcoef(X[i, ok], Y[i, ok])[0, 1]
    return r

def main(plant):
    a = np.load(os.path.join(LANE, "county_arrays.npz")); z = np.load(os.path.join(LANE, "ts912_county.npz"))
    held = json.load(open(os.path.join(OUT, "stats.json")))["cells"]
    fails, n_cmp = [], 0
    for c in CROPS:
        fips = a[f"fips|{c}"]; assert (z[f"fips|{c}"] == fips).all()
        Y = a[f"{c}|yield_anomaly"]
        m3 = np.isfinite(Y)
        for s in FIVE:
            m3 &= np.isfinite(a[f"{c}|{s}|3"])
        k3 = m3.sum(1) >= 20; m3 &= k3[:, None]
        r3 = pearson(np.where(m3, a[f"{c}|{REF}|3"], np.nan), np.where(m3, Y, np.nan))
        for w in (9, 12):
            ser = {REF: z[f"e5full|{c}|{w}|V1"][:, 30:65].astype(float),
                   "cci": z[f"cci|{c}|{w}"].astype(float), "gleam_sms": z[f"gleam_sms|{c}|{w}"].astype(float)}
            m = np.isfinite(Y)
            for s in THREE:
                m &= np.isfinite(ser[s])
            keep = (m.sum(1) >= 20) & k3; m &= keep[:, None]
            if plant and c == "corn" and w == 9:
                i, j = np.argwhere(m)[0]; ser["cci"] = ser["cci"].copy(); ser["cci"][i, j] += 1.0
            r = {s: pearson(np.where(m, ser[s], np.nan), np.where(m, Y, np.nan)) for s in THREE}
            cm = np.isfinite(r[REF]) & np.isfinite(r3)
            h = held[c][f"ts_m{w:02d}"]
            got = {"n": int(cm.sum()), "n_states": int(np.unique(fips[cm] // 1000).size)}
            for k, v in got.items():
                n_cmp += 1
                if v != h[k]:
                    fails.append(f"{c} m{w:02d} {k}: {v} against {h[k]}")
            for s in THREE:
                n_cmp += 1
                v = float(np.mean(r[s][cm])); hv = h["series"][s]["mean"]
                if abs(v - hv) > TOL:
                    fails.append(f"{c} m{w:02d} {s} mean: {v} against {hv}")
                if s != REF:
                    n_cmp += 1
                    v = float(np.mean((r[s] - r[REF])[cm])); hv = h["series"][s]["diff"]
                    if abs(v - hv) > TOL:
                        fails.append(f"{c} m{w:02d} {s} diff: {v} against {hv}")
            n_cmp += 1
            v = float(np.mean((r[REF] - r3)[cm])); hv = h["strat"]["diff"]
            if abs(v - hv) > TOL:
                fails.append(f"{c} m{w:02d} strat diff: {v} against {hv}")
    return dict(n_compared=n_cmp, n_fail=len(fails), fails=fails[:20], pass_=not fails)

if __name__ == "__main__":
    plant = "--plant" in sys.argv
    res = main(plant)
    print(json.dumps(res))
    if not plant:
        pl = main(True)
        res["plant_fires"] = not pl["pass_"]
        json.dump(res, open(os.path.join(OUT, "check.json"), "w"), indent=1)
        print("plant fires", res["plant_fires"])
    sys.exit(0 if res["pass_"] else 1)
