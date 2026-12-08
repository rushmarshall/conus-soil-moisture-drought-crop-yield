
"""Values behind Figure S1: area-weighted centre of each crop class by year.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
BASE = os.path.join(RES, "cropland", "cropland_s1.json")
OUT = os.path.join(RES, "cropland", "cropland_s1_r2.json")
CROPAT = (SOURCE + "/cropat_us")
CLASSES = {1: "Corn", 2: "Soybean", 3: "Winter Wheat", 4: "Spring Wheat", 5: "Durum Wheat", 6: "Cotton",
           7: "Sorghum", 8: "Barley", 9: "Rice", 10: "Others"}
YEARS = list(range(1950, 2022))
DECADES = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020]
PLANT = os.environ.get("S1_PLANT", "")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def year_centres(year):
    import xarray as xr
    dd = xr.open_dataset(f"{CROPAT}/CropDensity_NetCDF4/CropDensity_{year}.nc4")
    d = dd["crop_density"].values[0].astype(np.float64)
    t = xr.open_dataset(f"{CROPAT}/CropType_NetCDF4/CropType_{year}.nc4")["crop_type"].values[0]
    x, y = dd.x.values, dd.y.values
    cult = d >= 0.1
    out = {}
    X, Yy = np.meshgrid(x, y)
    for code, name in list(CLASSES.items()) + [(0, "All cropland")]:
        w = np.where(cult & (t == code), d, 0.0) if code else np.where(cult, d, 0.0)
        tot = w.sum()
        direct = ((w * X).sum() / tot, (w * Yy).sum() / tot)
        marg = ((w.sum(0) * x).sum() / tot, (w.sum(1) * y).sum() / tot)
        out[name] = dict(area_mha=float(tot / 1e4), x_m=float(direct[0]), y_m=float(direct[1]),
                         x_marg_m=float(marg[0]), y_marg_m=float(marg[1]))
    return year, out, [float(x.min()), float(x.max()), float(y.min()), float(y.max())]

def main():
    base = json.load(open(BASE))
    assert base["checks_pass"] and base["plant"] is None
    with ProcessPoolExecutor(12) as ex:
        rows = dict((y, (o, g)) for y, o, g in ex.map(year_centres, YEARS))
    names = list(CLASSES.values()) + ["All cropland"]
    C = {n: {k: [rows[y][0][n][k] for y in YEARS] for k in ("area_mha", "x_m", "y_m", "x_marg_m", "y_marg_m")}
         for n in names}
    if PLANT == "centroid":
        C["Corn"]["x_m"][YEARS.index(2020)] += 50e3
    grid = rows[1950][1]
    shift, three = {}, {}
    for n in names:
        x0, y0 = C[n]["x_m"][0], C[n]["y_m"][0]
        e = [(C[n]["x_m"][YEARS.index(y)] - x0) / 1e3 for y in DECADES]
        nn = [(C[n]["y_m"][YEARS.index(y)] - y0) / 1e3 for y in DECADES]
        dist = float(np.hypot(e[-1], nn[-1]))
        bearing = float(np.degrees(np.arctan2(e[-1], nn[-1])) % 360)
        shift[n] = dict(east_km=e, north_km=nn, dist_2020_km=dist, bearing_2020_deg=bearing,
                        annual_east_km=[(v - x0) / 1e3 for v in C[n]["x_m"]],
                        annual_north_km=[(v - y0) / 1e3 for v in C[n]["y_m"]])
        i_a, i_b = [YEARS.index(y) for y in (1950, 1951, 1952)], [YEARS.index(y) for y in (2018, 2019, 2020)]
        de = (np.mean([C[n]["x_m"][i] for i in i_b]) - np.mean([C[n]["x_m"][i] for i in i_a])) / 1e3
        dn = (np.mean([C[n]["y_m"][i] for i in i_b]) - np.mean([C[n]["y_m"][i] for i in i_a])) / 1e3
        three[n] = dict(east_km=float(de), north_km=float(dn), dist_km=float(np.hypot(de, dn)))
        win = [(1950, 1951, 1952)] + [(d - 1, d, d + 1) for d in DECADES[1:-1]] + [(2018, 2019, 2020)]
        mx = [np.mean([C[n]["x_m"][YEARS.index(y)] for y in w]) for w in win]
        my = [np.mean([C[n]["y_m"][YEARS.index(y)] for y in w]) for w in win]
        shift[n]["path3"] = dict(windows=[list(w) for w in win], east_km=[(v - mx[0]) / 1e3 for v in mx],
                                 north_km=[(v - my[0]) / 1e3 for v in my])
    chk = dict(
        area_equals_base={n: max(abs(a / b - 1) for a, b in zip(C[n]["area_mha"], base["area_mha"][n]) if b > 0) < 1e-9
                          for n in CLASSES.values()},
        marginal_equals_direct={n: bool(max(max(abs(a - b) for a, b in zip(C[n]["x_m"], C[n]["x_marg_m"])),
                                       max(abs(a - b) for a, b in zip(C[n]["y_m"], C[n]["y_marg_m"]))) / 1e3 < 1e-6)
                                for n in names},
        path3_end_equals_three_year={n: bool(abs(np.hypot(shift[n]["path3"]["east_km"][-1], shift[n]["path3"]["north_km"][-1])
                                                 - three[n]["dist_km"]) < 1e-9) for n in names},
        inside_grid=all(grid[0] <= v <= grid[1] for n in names for v in C[n]["x_m"])
        and all(grid[2] <= v <= grid[3] for n in names for v in C[n]["y_m"]),
    )
    ok = all(all(v.values()) if isinstance(v, dict) else v for v in chk.values())
    res = dict(definition="Further values of Figure S1, computed before any drawing.\n\nWhere each crop's area moved, 1950 to 2021: the area-weighted centre of each crop class in every year, on the CropAT-US\n1 km Albers equal-area grid (central meridian -96, latitude of origin 23, parallels 29.5 and 45.5), in the terms of the\nplate's crop areas: cultivated pixels (crop_density >= 0.1) of that dominant crop, each weighted by its density. The\nshift is the centre's east and north offset from its 1950 position, in km in the Albers plane; the distance and the\nbearing are those of the 2020 offset. Also kept: the same for all cultivated cropland, and the 1950 to 1952 against 2018\nto 2020 three-year means. The drawn path (path3) is of three-year means, because single years move a centre: cotton's\n1950 centre lies 93 km from its 1950 to 1952 mean (1950 was cotton's low year), so a 1950 origin moved every cotton\npoint. Path points are the means over 1950 to 1952, each decadal year with its neighbours (1959 to 1961 ... 2009 to\n2011) and 2018 to 2020, as east and north offsets from the 1950 to 1952 mean.",
               sources=dict(cropat=CROPAT, base_results_sha256=sha256(BASE)),
               years=YEARS, decades=DECADES, centre=C, shift=shift, three_year=three, checks=chk, checks_pass=ok,
               plant=PLANT or None)
    if PLANT:
        print(json.dumps(dict(plant=PLANT, checks_pass=ok, checks=chk), indent=1))
        sys.exit(0 if not ok else 1)
    with open(OUT + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(json.dumps(chk, indent=1)); print("checks_pass", ok, OUT)
    sys.exit(0 if ok else 1)

def numbers():
    sys.path.insert(0, HERE)
    import values_ledger as NL
    r = json.load(open(OUT))
    assert r["checks_pass"] and r["plant"] is None
    src = "results/cropland/cropland_s1_r2.json"
    out = {}
    for n, s in r["shift"].items():
        k = n.lower().replace(" ", "_")
        base = (f"area-weighted centre of CropAT-US {n} (pixels with crop_density >= 0.1, of that dominant crop, "
                "weighted by density; all classes for all cropland) on the 1 km Albers equal-area grid")
        for f, v, u in (("east_km_2020", s["east_km"][-1], "km"), ("north_km_2020", s["north_km"][-1], "km"),
                        ("dist_km_2020", s["dist_2020_km"], "km"), ("bearing_deg_2020", s["bearing_2020_deg"], "degree")):
            out[f"cropland.r2.centroid.{k}.{f}"] = dict(
                value=v, definition=f"{f.replace('_2020', '').replace('_', ' ')} of the 2020 {base} from its 1950 "
                "position (bearing clockwise from grid north)", n=2, source=src,
                line="figS1_cropland_centres.py:main", unit=u)
        out[f"cropland.r2.centroid.{k}.dist_km_3yr"] = dict(
            value=r["three_year"][n]["dist_km"], definition=f"distance between the 1950 to 1952 and 2018 to 2020 "
            f"three-year mean positions of the {base}", n=6, source=src, line="figS1_cropland_centres.py:main", unit="km")
    path = sys.argv[sys.argv.index("--ledger") + 1] if "--ledger" in sys.argv else NL.LEDGER
    print(f"{len(out)} keys from {src} sha256 {sha256(OUT)[:16]}")
    if "--dry" not in sys.argv:
        NL.add(out, path)
        led = NL.load(path)
        assert all(led[k]["value"] == v["value"] for k, v in out.items())
        print("written and read back", path)

if __name__ == "__main__":
    numbers() if sys.argv[1:2] == ["numbers"] else main()
