
"""Values behind Figures S13 and S14: decadal August drought shares and means.
Usage: figS12_S13_values.py --tag TAG [--reference | --ds31] [--dry], after figS12_S13_data.py (and figS12_S13_reference.py for --reference)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ROOT, SOURCE, WORK, RESULTS, PIN  # noqa: E402,F401
import values_ledger as VL  # noqa: E402,F401
import os, sys, json, hashlib, argparse, re

HERE = os.path.dirname(os.path.abspath(__file__))
PLATE = os.path.join(RESULTS, "figure_S12_S13")
R2 = ROOT
sys.path.insert(0, os.path.join(ROOT, "code"))
import values_ledger as NL
import county_panel as BP

INDEX = BP.INDEX

REL_PLATE = os.path.relpath(PLATE, os.path.dirname(R2))

def line(pattern):
    for i, l in enumerate(open(os.path.join(HERE, "figS12_S13_data.py")), 1):
        if re.search(pattern, l):
            return f"{REL_PLATE}/code/figS12_S13_data.py:{i}"
    raise KeyError(pattern)

def entries(tag):
    f = os.path.join(PLATE, "data", f"s5_values_{tag}.json")
    res = os.path.join(RESULTS, "diagnostics", f"decadal_august_{tag}.json")
    assert open(f, "rb").read() == open(res, "rb").read(), "results copy differs from the plate's data copy"
    V = json.load(open(f))
    src = f"results/diagnostics/decadal_august_{tag}.json"
    L9, L4, LD = line(r"def share9"), line(r"def inset4"), line(r"drought_share=float")
    rng = {"sev": "below -1.5", "mod": "-1.5 to below -0.5", "nrm": "-0.5 to below 0.5", "wet": "0.5 or above"}
    rng9 = dict(extreme_dry="below -2.0", severe_dry="-2.0 to below -1.5", moderate_dry="-1.5 to below -1.0",
                mild_dry="-1.0 to below -0.5", normal="-0.5 to 0.5", mild_wet="above 0.5 to 1.0",
                moderate_wet="above 1.0 to 1.5", severe_wet="above 1.5 to 2.0", extreme_wet="above 2.0")
    base = ("unweighted share of finite grid cells of the {nd:,}-cell CONUS domain, per cent, August {y}, ESMI 0 to 7 cm "
            "{w} (kernel CDF per calendar month, 1991-2020 baseline)")
    out = {}
    for y in V["years"]:
        for s in V["scales"]:
            v = V["permonth"][f"{s}.{y}"]; n = v["n_cells"]; w = f"{int(s[1:])}-month"
            b = base.format(y=y, w=w, nd=V["n_domain"])
            for k, x in v["inset4"].items():
                out[f"decadal.{INDEX}.l0_7.{s}.{y}.aug.inset.{k}"] = dict(
                    value=x, definition=f"{b}, ESMI {rng[k]} (inset class '{k}')", n=n, source=src, line=L4, unit="%")
            for k, x in v["share9"].items():
                out[f"decadal.{INDEX}.l0_7.{s}.{y}.aug.share9.{k}"] = dict(
                    value=x, definition=f"{b}, ESMI {rng9[k]} ({k.replace('_', ' ')})", n=n, source=src, line=L9, unit="%")
            out[f"decadal.{INDEX}.l0_7.{s}.{y}.aug.drought_share"] = dict(
                value=v["drought_share"], definition=f"{b}, ESMI below -0.5 (the four drought classes)", n=n, source=src,
                line=LD, unit="%")
            out[f"decadal.{INDEX}.l0_7.{s}.{y}.aug.n_cells"] = dict(
                value=n, definition=f"finite cells of the CONUS domain, August {y}, ESMI 0 to 7 cm {w}", n=n, source=src,
                line=line(r"n_cells=int"), unit="cells")
    return out, hashlib.sha256(open(f, "rb").read()).hexdigest()

def ref_entries(tag):
    f = os.path.join(PLATE, "data", f"s5_reference_{tag}.json")
    res = os.path.join(RESULTS, "diagnostics", f"decadal_august_reference_{tag}.json")
    assert open(f, "rb").read() == open(res, "rb").read(), "results copy differs from the plate's data copy"
    R = json.load(open(f))
    src = f"results/diagnostics/decadal_august_reference_{tag}.json"
    V = json.load(open(os.path.join(PLATE, "data", f"s5_values_{tag}.json")))

    def ln(pat):
        return _line_in("figS12_S13_reference.py", pat)
    rng = {"sev": "below -1.5", "mod": "-1.5 to below -0.5", "nrm": "-0.5 to below 0.5", "wet": "0.5 or above"}
    out = {}
    for s, r in R["reference"].items():
        w = f"{int(s[1:])}-month"
        b = (f"mean over the 30 Augusts 1991-2020 of the unweighted share of finite grid cells of the {R['n_domain']:,}-cell CONUS "
             f"domain, per cent, ESMI 0 to 7 cm {w} (kernel CDF per calendar month, 1991-2020 baseline)")
        for k, x in r["inset4"].items():
            out[f"decadal.{INDEX}.l0_7.{s}.ref_1991_2020.aug.inset.{k}"] = dict(
                value=x, definition=f"{b}, ESMI {rng[k]} (inset class '{k}')", n=r["n_years"], source=src,
                line=ln(r"inset4=\{k"), unit="%")
        out[f"decadal.{INDEX}.l0_7.{s}.ref_1991_2020.aug.below_m1p0"] = dict(
            value=r["below_m1"], definition=f"{b}, ESMI below -1.0 (drought as the Methods define it)", n=r["n_years"],
            source=src, line=ln(r"below_m1=float\(np.mean"), unit="%")
    for sy, x in R["below_m1"].items():
        s, y = sy.split(".")
        out[f"decadal.{INDEX}.l0_7.{s}.{y}.aug.below_m1p0"] = dict(
            value=x, definition=(f"unweighted share of finite grid cells of the {V['n_domain']:,}-cell CONUS domain, per cent, "
                                 f"August {y}, ESMI 0 to 7 cm {int(s[1:])}-month (kernel CDF per calendar month, 1991-2020 baseline), "
                                 "ESMI below -1.0 (drought as the Methods define it)"),
            n=V["permonth"][sy]["n_cells"],
            source=src, line=ln(r'out\["below_m1"\]\[f'), unit="%")
    return out, hashlib.sha256(open(f, "rb").read()).hexdigest()

DS31 = {"sev": ("extreme_dry", "severe_dry"), "mod": ("moderate_dry",), "nrm": ("mild_dry", "normal"),
        "wet": ("mild_wet", "moderate_wet", "severe_wet", "extreme_wet")}
DS31_RNG = {"sev": "below -1.5", "mod": "-1.5 to below -1.0", "nrm": "-1.0 to 0.5", "wet": "above 0.5"}

def ds31_entries(tag):
    V = json.load(open(os.path.join(PLATE, "data", f"s5_values_{tag}.json")))
    R = json.load(open(os.path.join(PLATE, "data", f"s5_reference_{tag}.json")))
    ln = _line_in("figS12_S13_values.py", r"def ds31_entries")
    out = {}
    for y in V["years"]:
        for s in V["scales"]:
            v = V["permonth"][f"{s}.{y}"]
            for k, cs in DS31.items():
                out[f"decadal.{INDEX}.l0_7.{s}.{y}.aug.ds31.{k}"] = dict(
                    value=float(sum(v["share9"][c] for c in cs)),
                    definition=(f"unweighted share of finite grid cells of the {V['n_domain']:,}-cell CONUS domain, per cent, "
                                f"August {y}, ESMI 0 to 7 cm {int(s[1:])}-month (kernel CDF per calendar month, 1991-2020 baseline), "
                                f"ESMI {DS31_RNG[k]} (inset group '{k}', sum of share9 {', '.join(cs)})"),
                    n=v["n_cells"], source=f"results/diagnostics/decadal_august_{tag}.json",
                    line=ln, unit="%")
    for s, r in R["reference"].items():
        for k, cs in DS31.items():
            out[f"decadal.{INDEX}.l0_7.{s}.ref_1991_2020.aug.ds31.{k}"] = dict(
                value=float(sum(r["share9"][c] for c in cs)),
                definition=("mean over the 30 Augusts 1991-2020 of the unweighted share of finite grid cells of the "
                            f"{R['n_domain']:,}-cell CONUS domain, per cent, ESMI 0 to 7 cm {int(s[1:])}-month (kernel CDF per calendar month, "
                            f"1991-2020 baseline), ESMI {DS31_RNG[k]} (inset group '{k}', sum of share9 "
                            f"{', '.join(cs)})"),
                n=r["n_years"], source=f"results/diagnostics/decadal_august_reference_{tag}.json",
                line=ln, unit="%")

    for y in V["years"]:
        for s in V["scales"]:
            v, g = V["permonth"][f"{s}.{y}"], lambda k: out[f"decadal.{INDEX}.l0_7.{s}.{y}.aug.ds31.{k}"]["value"]
            assert abs(g("sev") - v["inset4"]["sev"]) < 1e-9 and abs(g("wet") - v["inset4"]["wet"]) < 1e-9
            assert abs(g("sev") + g("mod") - R["below_m1"][f"{s}.{y}"]) < 1e-9
            assert abs(sum(g(k) for k in DS31) - 100.0) < 1e-6
    return out, hashlib.sha256(open(os.path.join(PLATE, "data", f"s5_values_{tag}.json"), "rb").read()).hexdigest()

def _line_in(fname, pattern):
    for i, l in enumerate(open(os.path.join(HERE, fname)), 1):
        if re.search(pattern, l):
            return f"{REL_PLATE}/code/{fname}:{i}"
    raise KeyError(pattern)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--checked-sha256", help="SHA-256 that the values file must have")
    ap.add_argument("--ledger", default=NL.LEDGER)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--reference", action="store_true", help="write the reference and below -1.0 keys instead")
    ap.add_argument("--ds31", action="store_true", help="write the keys of the grouped inset classes instead")
    a = ap.parse_args()
    ent, h = ds31_entries(a.tag) if a.ds31 else ref_entries(a.tag) if a.reference else entries(a.tag)
    assert a.checked_sha256 in (None, h), "values file differs from --checked-sha256"
    print(len(ent), "keys")
    if a.dry:
        return
    lock = a.ledger + ".lock"
    import time
    for _ in range(60):
        try:
            os.mkdir(lock); break
        except FileExistsError:
            time.sleep(1)
    else:
        raise SystemExit("ledger lock busy")
    try:
        have = NL.load(a.ledger)
        same = [k for k in ent if k in have and have[k]["value"] == ent[k]["value"]]
        print(len(same), "keys already in the ledger with equal value, not rewritten")
        ent = {k: e for k, e in ent.items() if k not in same}
        before = len(have)
        NL.add(ent, a.ledger)
        led = NL.load(a.ledger)
        assert all(k in led and led[k]["value"] == e["value"] for k, e in ent.items())
        assert len(led) == before + len(ent), (before, len(led))
        print("written", a.ledger, before, "->", len(led))
    finally:
        os.rmdir(lock)

if __name__ == "__main__":
    main()
