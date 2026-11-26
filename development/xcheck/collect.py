#!/usr/bin/env python3
"""Gather the cross-check outputs into DIR/xcheck.json, which the report
reads (so the report builds without JSBSim, ambiance or pymap3d).

    python3 xcheck/collect.py DIR      DIR holds threedof*.json and jsbsim_*.json
"""
import glob
import json
import os
import sys




def series(d):
    return {"t": d["t"], "dr": d["dr"], "dv": d["dv"]}


def main(src):
    def rd(name):
        with open(os.path.join(src, name)) as fh:
            return json.load(fh)

    base = rd("threedof.json")
    out = {"mission": "saocom1a",
           "threedof": {k: v for k, v in base.items() if k not in ("t", "dr", "dv", "dm")},
           "threedof_series": series(base),
           "tail": {}, "jsbsim": {}}
    for path in sorted(glob.glob(os.path.join(src, "threedof_tail*.json"))):
        sc = os.path.basename(path)[len("threedof_tail"):-len(".json")]
        d = rd(os.path.basename(path))
        out["tail"][sc] = {"dr_end": d["dr_end"], "dv_end": d["dv_end"], "dr_apogee": d["dr_apogee"]}
    out["rtol"] = {}
    for path in glob.glob(os.path.join(src, "threedof_rtol*.json")):
        d = rd(os.path.basename(path))
        out["rtol"]["%g" % d["rtol"]] = {k: d[k] for k in ("dr_sep", "dr_apogee", "dr_end", "dv_end", "dr_max")}
    for path in glob.glob(os.path.join(src, "jsbsim_*.json")):
        d = rd(os.path.basename(path))
        key = "%g" % (d["dt"] * 1e3)                 # step in ms
        out["jsbsim"][key] = {k: v for k, v in d.items() if k not in ("t", "dr", "dv")}
        out["jsbsim"][key]["series"] = series(d)
    jt = os.path.join(src, "jsbtail.json")
    if os.path.exists(jt):
        # the independent integrator with JSBSim's atmosphere above 86 km
        d = rd("jsbtail.json")
        out["jsbtail"] = {k: d[k] for k in ("dr_end", "dr_max", "dv_end")}
    with open(os.path.join(src, "xcheck.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(os.path.join(src, "xcheck.json"))


if __name__ == "__main__":
    main(sys.argv[1])
