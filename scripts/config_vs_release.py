#!/usr/bin/env python3
"""Lists every key in which the configs of this repository differ from the configs released with GEAR
(GEAR/ex/config/ELAM/GO.json and GEAR/ex/config/LeCaRD_version2/GO.json), and every key in which DISCERN differs from
GEAR (retrained) on the same seed. Run from this folder with the GEAR checkout at GEAR/: python3 scripts/config_vs_release.py"""
import json


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "."))
        else:
            out[pre + k] = v
    return out


def diff(a_name, a, b_name, b):
    fa, fb = flat(a), flat(b)
    d = [(k, fa.get(k, "<absent>"), fb.get(k, "<absent>")) for k in sorted(set(fa) | set(fb)) if fa.get(k, "<absent>") != fb.get(k, "<absent>")]
    print(f"== {a_name} vs {b_name}: {len(d)} keys differ")
    for k, x, y in d:
        print(f"   {k:<40} {str(x)[:34]:<36} {str(y)[:60]}")


load = lambda p: json.load(open(p))
rel = {"ELAM": load("GEAR/ex/config/ELAM/GO.json"), "LeCaRDv2": load("GEAR/ex/config/LeCaRD_version2/GO.json")}
for s in (42, 44, 45):
    diff("GEAR release (ELAM)", rel["ELAM"], f"V2_base_s{s}", load(f"configs/ELAM/V2_base_s{s}.json"))
    diff(f"V2_base_s{s}", load(f"configs/ELAM/V2_base_s{s}.json"), f"V2_jcmc_s{s} (DISCERN)", load(f"configs/ELAM/V2_jcmc_s{s}.json"))
for base, disc in (("LC_base_g", "LC_jcmc_g"), ("P1F_LC_base_s44", "P1F_LC_jcmc_s44"), ("P1F_LC_base_s45", "P1F_LC_jcmc_s45")):
    diff("GEAR release (LeCaRDv2)", rel["LeCaRDv2"], base, load(f"configs/LeCaRDv2/{base}.json"))
    diff(base, load(f"configs/LeCaRDv2/{base}.json"), f"{disc} (DISCERN)", load(f"configs/LeCaRDv2/{disc}.json"))
