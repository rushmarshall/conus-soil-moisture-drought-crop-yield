"""Check of the values table against the result files: each step listed in STEPS builds its keys from the result files it
wrote under results/ (its key builder, the function its stage numbers calls; nothing is recomputed from data), and every
key built is compared with the value of the same key in data/printed_values.csv (values_ledger._same: relative 1e-9,
absolute 1e-12; intervals and dictionaries element by element).

A step whose result files are absent is reported as not built, so that a rerun can be checked step by step as its files
appear; a step that is listed but fails to build, or a built key whose value differs, makes the check fail. A built key
the table does not hold is listed (a value a rerun computes beyond the published table).
--plant KEY moves the published value of KEY in memory (a number by 1e-6 relative, the first number of an interval or a
dictionary likewise) before the comparison; the check must then report that key as differing and exit 1.
Usage: python code/check_values.py [--steps a,b,...] [--plant KEY] [--require-all]
  --require-all  also fail when a step is not built (every result file of the published run present).
"""
import copy
import importlib
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import WORK, published_values  # noqa: E402
from values_ledger import _same  # noqa: E402

CROPS = ("corn", "soybean", "winter_wheat", "sorghum", "cotton")


def _period(m):
    k = {}
    for c in CROPS:
        k.update(m.keys(f"{c}:halves")); k.update(m.keys(f"{c}:p1979_2021"))
    k.update(m.keys("pairs"))
    return k


def _gain_strata(m):
    k = {}
    for c in CROPS:
        k.update(m.keys(c))
    return k


def _buildup_lag(m):
    k = {}
    for lag in (1, 2):
        k.update(m.keys_from(m.STEM[lag], "duration_buildup_lag.py", "", {("6", a) for a in m.NEW[lag]}))
    return k


def _causes(m):
    k = {}
    for i in ("loss_stages", "placebo_causes", "within_class", "crops", "disease"):
        k.update(m.keys(i))
    return k


def _duration_values(m):
    m = importlib.reload(m)   # duration_buildup_lag.keys_from points the module's build-up file at its own arms; start clean
    return {**m.keys(True), **m.keys2(True), **m.keys3(), **m.keys3("_s0p10"), **m.keys3("_s0p20")}


def _strata(m):
    """The winter wheat stratum cells of the product comparison as the values table also carries them (h332.r.* keys,
    equal to the multi_dataset.r.* rows), read from results/multi_dataset/stats.json, which multi_dataset.py writes."""
    import json
    cells = json.load(open(os.path.join(m.OUT, "stats.json")))["winter_wheat"]["cells"]
    k = {}
    for c in ("arid_semiarid", "dry_subhumid", "humid", "corn_belt", "delta_se", "eastern", "gt_plains", "west"):
        e, p = cells[c], f"h332.r.e5esmi_l0_7.winter_wheat.{c}"
        k.update({p + ".mean": dict(value=e["series"]["e5esmi_l0_7"]["mean"]), p + ".ci": dict(value=e["series"]["e5esmi_l0_7"]["ci"]),
                  p + ".n": dict(value=e["n"]), p + ".n_states": dict(value=e["n_states"])})
    return k


def _telecon(m):
    first, new = m.entries()
    return {**first, **new}


STEPS = {   # step -> (module, key builder)
    "duration_yearblock_refit": ("duration_yearblock_refit", lambda m: m.keys()),
    "duration_buildup_lag": ("duration_buildup_lag", _buildup_lag),
    "duration_calibration_margin": ("duration_calibration_margin", lambda m: m.keys()),
    "duration_dependence_reference": ("duration_dependence_reference", lambda m: m.keys()),
    "duration_m3_single_month": ("duration_m3_single_month", lambda m: m.keys()),
    "duration_mixture": ("duration_mixture", lambda m: m.keys()),
    "selection_free_gain": ("selection_free_gain", lambda m: m.keys()),
    "month_by_month_skill": ("month_by_month_skill", lambda m: m.keys()),
    "duration_single_lag1": ("duration_single_lag1", lambda m: m.keys()),
    "gain_strata": ("gain_strata", _gain_strata),
    "gain_covariates_temp": ("gain_covariates", lambda m: m.keys("temp")),
    "gain_covariates_spi": ("gain_covariates", lambda m: m.keys("spi")),
    "gain_temp_infold": ("gain_temp_infold", lambda m: m.keys()),
    "gain_temp_infold_strata": ("gain_temp_infold_strata", lambda m: m.keys()),
    "gain_temp_infold_strata_crops": ("gain_temp_infold_strata_crops", lambda m: m.keys()),
    "gain_raw_null_strata": ("gain_raw_null_strata", lambda m: m.keys()),
    "gain_joint_strata": ("gain_joint_strata", lambda m: m.keys()),
    "gain_abandonment_screen": ("gain_abandonment_screen", lambda m: m.keys()),
    "gain_few_clusters": ("gain_few_clusters", lambda m: m.keys()),
    "gain_few_clusters_ww": ("gain_few_clusters_ww", lambda m: m.keys()),
    "gain_mc_bounds": ("gain_mc_bounds", lambda m: m.keys()),
    "best_scale_reference": ("best_scale_reference", lambda m: m.keys()),
    "period_split": ("period_split", _period),
    "preplant_reach": ("preplant_reach", lambda m: m.keys()),
    "region_contrast": ("region_contrast", lambda m: m.keys()),
    "excess_moisture_aridity": ("excess_moisture_aridity", lambda m: m.keys("winter_wheat")),
    "excess_moisture_causes": ("excess_moisture_causes", _causes),
    "lag_center_stats": ("lag_center_stats", lambda m: m.entries()),
    "lag_strata_wheat": ("lag_strata_wheat", lambda m: m.entries()),
    "lag_contrast_resample": ("lag_contrast_resample", lambda m: m.keys()),
    "lag_power": ("lag_power", lambda m: m.keys()),
    "cornbelt_calendar": ("cornbelt_calendar", lambda m: m.entries()),
    "cotton_anchor": ("cotton_anchor", lambda m: m.entries()),
    "lead_persistence": ("lead_persistence", lambda m: m.entries()),
    "figS5_layer_strength": ("figS5_layer_strength", lambda m: m.entries()),
    "telecon_neff": ("telecon_neff", _telecon),
    "duration_values": ("duration_values", _duration_values),
    "layer_lag_l0028": ("layer_lag", lambda m: m.entries("l0028")),
    "state_influence_paired": ("state_influence", lambda m: m.paired_keys()),
    "multi_dataset_strata": ("multi_dataset", _strata),
    "multi_dataset_aridity_region": ("multi_dataset_aridity_region", lambda m: m.keys()),
    "multi_dataset_period_1991": ("multi_dataset_period_1991", lambda m: m.keys()),
    "figure_S11": ("figure_data.derive_s11e_pooled_esmi", lambda m: m.keys()),
    "figure_S18": ("figure_data.derive_s18_esmi", lambda m: m.keys()),
    "evidence_phenology": ("evidence.phenology_calendar", lambda m: m.keys()),
    "evidence_irrigation": ("evidence.irrigation_census", lambda m: m.keys()),
    "evidence_heat": ("evidence.heat_demand", lambda m: m.keys()),
}


def _shift(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return v * (1 + 1e-6) + (1e-6 if v == 0 else 0)
    if isinstance(v, list) and v:
        return [_shift(v[0])] + v[1:]
    if isinstance(v, dict) and v:
        k = sorted(v)[0]
        return {**v, k: _shift(v[k])}
    raise ValueError(f"no number to move in {v!r}")


def main(argv):
    only = argv[argv.index("--steps") + 1].split(",") if "--steps" in argv else list(STEPS)
    plant = argv[argv.index("--plant") + 1] if "--plant" in argv else None
    pub = published_values()
    if plant:
        assert plant in pub, f"planted key {plant} not in data/printed_values.csv"
        pub = copy.deepcopy(pub); pub[plant]["value"] = _shift(pub[plant]["value"])
    tot = dict(steps=0, built=0, not_built=0, failed=0, compared=0, equal=0, differ=0, not_in_table=0)
    differ, failed = [], []
    for name in only:
        mod, fn = STEPS[name]; tot["steps"] += 1
        argv, sys.argv = sys.argv, [mod + ".py", os.path.join(WORK, "scratch", "inputs")]   # acreage_screen reads its data folder at import
        try:
            k = fn(importlib.import_module(mod))
        except FileNotFoundError as e:
            tot["not_built"] += 1; print(f"{name:32s} not built ({os.path.basename(str(e.filename))} absent)"); continue
        except Exception as e:   # noqa: BLE001  a listed step that fails to build is a failure of the check
            tot["failed"] += 1; failed.append(name); print(f"{name:32s} FAILED to build: {type(e).__name__}: {e}")
            traceback.print_exc(limit=1); continue
        finally:
            sys.argv = argv
        tot["built"] += 1
        held = [kk for kk in k if kk in pub]; new = [kk for kk in k if kk not in pub]
        bad = [kk for kk in held if not _same(pub[kk]["value"], k[kk]["value"])]
        tot["compared"] += len(held); tot["equal"] += len(held) - len(bad); tot["differ"] += len(bad); tot["not_in_table"] += len(new)
        differ += [(name, kk, pub[kk]["value"], k[kk]["value"]) for kk in bad]
        print(f"{name:32s} built {len(k):5d}  compared {len(held):5d}  equal {len(held) - len(bad):5d}  differ {len(bad):3d}  not in table {len(new):3d}")
    for name, kk, a, b in differ[:20]:
        print(f"DIFFER {name} {kk}: table {a!r} rebuilt {b!r}")
    ok = tot["differ"] == 0 and tot["failed"] == 0 and (tot["not_built"] == 0 or "--require-all" not in argv)
    print("CHECK " + " ".join(f"{k}={v}" for k, v in tot.items()) + (f" planted={plant}" if plant else "") + (" PASS" if ok else " FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
