
"""Values behind Figure S1: change in cropland fraction, 1950 to 2020.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
BASE = os.path.join(RES, "cropland", "cropland_s1.json")
OUT = os.path.join(RES, "cropland", "cropland_s1_r3.json")
NUMBERS = os.path.join(RES, "values.json")
CROPAT = (SOURCE + "/cropat_us")
FIVE = ["Corn", "Soybean", "Winter Wheat", "Cotton", "Sorghum"]
PLANT = os.environ.get("S1_PLANT", "")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def density(year):
    import xarray as xr
    return xr.open_dataset(f"{CROPAT}/CropDensity_NetCDF4/CropDensity_{year}.nc4")["crop_density"].values[0]

def classes(d0, d1, p50, p85):
    c0, c1 = d0 >= 0.1, d1 >= 0.1
    u = c0 | c1
    D = d1 - d0
    k = np.zeros(d0.shape, np.uint8)
    k[u & (D <= -p85)] = 1
    k[u & (D > -p85) & (D <= -p50)] = 2
    k[u & (D > -p50) & (D < 0)] = 3
    k[u & (D >= 0) & (D < p50)] = 4
    k[u & (D >= p50) & (D < p85)] = 5
    k[u & (D >= p85)] = 6
    return k, c0, c1, u

def main():
    B = json.load(open(BASE))
    assert B["checks_pass"] and B["plant"] is None
    N = json.load(open(NUMBERS))
    p50, p85 = N["cropland.stable.abs_change_p50"]["value"], N["cropland.stable.abs_change_p85"]["value"]
    assert abs(p50 - B["stability"]["abs_change_p50"]) < 1e-12 and abs(p85 - B["stability"]["abs_change_p85"]) < 1e-12
    d0, d1 = density(1950), density(2020)
    d0 = np.nan_to_num(d0); d1 = np.nan_to_num(d1)
    k, c0, c1, u = classes(d0, d1 + (0.2 if PLANT == "change" else 0.0), p50, p85)
    k_re, _, _, _ = classes(d0, d1, p50, p85)
    n_cls = [int((k == i).sum()) for i in range(1, 7)]
    n_re = [int((k_re == i).sum()) for i in range(1, 7)]
    A = {c: np.array(v) for c, v in B["area_mha"].items()}
    tot = np.sum([A[c] for c in A], 0)
    five = np.sum([A[c] for c in FIVE], 0)
    share = (five / tot * 100).tolist()
    Y = B["years"]
    chk = dict(
        cultivated_equals_base=int(c0.sum()) == B["maps"]["1950"]["n_cultivated"]
        and int(c1.sum()) == B["maps"]["2020"]["n_cultivated"],
        classes_sum_to_either=sum(n_cls) == int(u.sum()),
        classes_equal_recount=n_cls == n_re,
        share_in_open_interval=all(0 < s < 100 for s in share),
        total_equals_stack=bool(np.max(np.abs(tot - np.sum([np.array(v) for v in B["area_mha"].values()], 0))) < 1e-12),
    )
    ok = all(chk.values())
    res = dict(definition="Further values of Figure S1, computed before any drawing.\n\n1. Change in cropland fraction, 1950 to 2020 (map d): for every CropAT-US 1 km cell cultivated (crop_density >= 0.1) in\n 1950 or in 2020, the 2020 density minus the 1950 density (a cell below 0.1 counts its own density). The cells fall\n in six classes cut at the two values the stipple of map h already uses (cropland.stable.abs_change_p50 and .p85,\n 0.11 and 0.27): loss over 0.27, 0.11 to 0.27, under 0.11, and gain under 0.11, 0.11 to 0.27, over 0.27. Kept: the cell\n count of each class and the cultivated cell counts of the two years.\n2. Share of the five crops studied (corn, soybean, winter wheat, cotton, sorghum) in the plate's total crop area by year,\n 1950 to 2021, from results/cropland/cropland_s1.json area_mha (the same ten classes chart k stacks), in per cent.",
               sources=dict(cropat=CROPAT, base_results_sha256=sha256(BASE)),
               change=dict(bounds=[p50, p85], keys=["cropland.stable.abs_change_p50", "cropland.stable.abs_change_p85"],
                           classes=["loss over p85", "loss p50 to p85", "loss under p50", "gain under p50",
                                    "gain p50 to p85", "gain over p85"],
                           n_class=n_cls, n_either=int(u.sum()), n_cultivated_1950=int(c0.sum()),
                           n_cultivated_2020=int(c1.sum()),
                           n_loss=int(sum(n_cls[:3])), n_gain=int(sum(n_cls[3:]))),
               five_share=dict(years=Y, crops=FIVE, share_pct=share, five_mha=five.tolist(), total_mha=tot.tolist()),
               checks=chk, checks_pass=ok, plant=PLANT or None)
    if PLANT:
        print(json.dumps(dict(plant=PLANT, checks_pass=ok, checks=chk), indent=1))
        sys.exit(0 if not ok else 1)
    with open(OUT + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(json.dumps(chk, indent=1), json.dumps(res["change"]), f"five share 1950 {share[0]:.2f} 2021 {share[-1]:.2f}")
    print("checks_pass", ok, OUT)
    sys.exit(0 if ok else 1)

def numbers():
    sys.path.insert(0, HERE)
    import values_ledger as NL
    r = json.load(open(OUT))
    assert r["checks_pass"] and r["plant"] is None
    src = "results/cropland/cropland_s1_r3.json"
    Y = r["five_share"]["years"]
    out = {}
    for y in (1950, 2021):
        out[f"cropland.r3.five_share_pct.{y}"] = dict(
            value=r["five_share"]["share_pct"][Y.index(y)],
            definition=f"share of corn, soybean, winter wheat, cotton and sorghum in the total CropAT-US crop area of "
            f"{y} (ten classes, sum of crop_density over pixels with density >= 0.1)", n=10, source=src,
            line="figS1_cropland_change.py:main", unit="percent")
    c = r["change"]
    out["cropland.r3.cultivated_ratio_2020_1950"] = dict(
        value=c["n_cultivated_2020"] / c["n_cultivated_1950"],
        definition="cells with crop_density >= 0.1 in 2020 over those in 1950", n=c["n_cultivated_1950"], source=src,
        line="figS1_cropland_change.py:main", unit="ratio")
    out["cropland.r3.change_loss_share"] = dict(
        value=c["n_loss"] / c["n_either"], definition="share of cells cultivated in 1950 or 2020 whose density fell "
        "from 1950 to 2020", n=c["n_either"], source=src, line="figS1_cropland_change.py:main", unit="ratio")
    path = sys.argv[sys.argv.index("--ledger") + 1] if "--ledger" in sys.argv else NL.LEDGER
    print(f"{len(out)} keys from {src} sha256 {sha256(OUT)[:16]}")
    if "--dry" not in sys.argv:
        NL.add(out, path)
        led = NL.load(path)
        assert all(led[k]["value"] == v["value"] for k, v in out.items())
        print("written and read back", path)

if __name__ == "__main__":
    numbers() if sys.argv[1:2] == ["numbers"] else main()
