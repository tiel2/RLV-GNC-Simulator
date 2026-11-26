"""Monte Carlo dispersions.

Each run draws one value of every uncertain quantity of the truth model and
flies the mission with navigation in the loop; the flight software keeps its
nominal models (see Simulation). The 1-sigma levels are the ledger's
"dispersions" group, so the uncertainty statement of the report is the one
the code ran with. Navigation sensor errors (IMU, GNSS, radar) are drawn by
the sensor models themselves from the run's seed.
"""
import math

import numpy as np

from .params import P


def sample(rng, mission, scale=1.0):
    """Dispersion dict for Config(dispersions=...), plus wind and deck heave."""
    s = lambda k: scale * P("dispersions." + k)
    d = {"ledger": {}}
    d["ledger"]["mass.dry_stage1"] = P("mass.dry_stage1") * (1.0 + rng.normal(0.0, s("dry_mass")))
    d["ledger"]["mass.prop_stage1"] = P("mass.prop_stage1") * (1.0 + rng.normal(0.0, s("propellant_load")))
    d["ledger"]["propulsion.isp_vac"] = P("propulsion.isp_vac") * (1.0 + rng.normal(0.0, s("isp")))
    d["ledger"]["structures.youngs_modulus"] = P("structures.youngs_modulus") \
        * max(0.5, 1.0 + rng.normal(0.0, s("bending_stiffness")))
    d["ledger"]["structures.slosh_damping"] = P("structures.slosh_damping") \
        * math.exp(rng.normal(0.0, s("slosh_damping")))
    retro = mission.retro_drag_factor or P("aerodynamics.retro_drag_factor")
    d["ledger"]["aerodynamics.retro_drag_factor"] = retro + rng.normal(0.0, s("retro_drag"))
    d["aero"] = {"ca": 1.0 + rng.normal(0.0, s("axial_force")),
                 "cn": 1.0 + rng.normal(0.0, s("normal_force")),
                 "xcp": rng.normal(0.0, s("centre_of_pressure")),
                 "fin": 1.0 + rng.normal(0.0, s("gridfin_force"))}
    d["engine_thrust"] = (1.0 + rng.normal(0.0, s("engine_thrust"), 9)).tolist()
    d["engine_misalign"] = rng.normal(0.0, math.radians(s("engine_misalignment")), (9, 2)).tolist()
    d["mass_knowledge"] = float(rng.normal(0.0, s("mass_knowledge")))
    d["density"] = float(1.0 + rng.normal(0.0, s("density")))
    wind = (float(rng.uniform(0.0, P("dispersions.wind_peak_max"))), float(rng.uniform(0.0, 360.0)),
            float(rng.uniform(0.0, P("dispersions.gust_sigma_max"))))
    heave = (float(rng.uniform(0.0, P("dispersions.deck_heave_max"))), 8.0) \
        if mission.profile == "asds" else (0.0, 8.0)
    return d, wind, heave


def statistics(results, key):
    vals = np.array([r[key] for r in results
                     if r.get("outcome") in ("landed", "tipped", "unsettled") and key in r], float)
    if len(vals) == 0:
        return {}
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
            "p99": float(np.percentile(vals, 99)), "max": float(np.max(vals)), "n": len(vals)}
