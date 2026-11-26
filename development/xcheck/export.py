#!/usr/bin/env python3
"""Fly one mission rigid with perfect navigation and no wind, and record what an
independent integrator needs to fly the same trajectory again:

  inputs   per integration step, at its start, midpoint and end: the engine
           levels and gimbals, the grid-fin and RCS body forces, the centre of
           mass station; at its start the attitude and body rate
  data     the body aerodynamic tables of both configurations, the thrust,
           mass-flow and friction constants, the masses, the separation
  truth    the state at every step start (and f9sim's own force breakdown,
           for diagnosis only)

    python3 xcheck/export.py saocom1a OUT.npz

The flight is f9sim's; nothing here feeds back into it.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simulator"))
from f9sim import aerodynamics as A          # noqa: E402
from f9sim.params import P                    # noqa: E402
from f9sim.sim import Config, Simulation      # noqa: E402


def main(mission, out):
    cfg = Config(slosh=False, flex=False, perfect_nav=True, radar=False)
    sim = Simulation(mission, cfg, seed=0)
    body, cl, aero, rcs = sim.body, sim.cluster, sim.aero, sim.rcs

    cap = {}
    f_body, f_fins, f_cl = aero.body, aero.gridfins, cl.forces

    def body_w(*a, **k):
        r = f_body(*a, **k)
        cap["Fa"] = r[0]
        return r

    def fins_w(*a, **k):
        r = f_fins(*a, **k)
        cap["Ff"] = r[0]
        return r

    def cl_w(*a, **k):
        r = f_cl(*a, **k)
        cap["Fe"] = r[0]
        return r

    aero.body, aero.gridfins, cl.forces = body_w, fins_w, cl_w
    ev = body.evaluate

    def stage(t, x):
        cap.clear()
        dx, aux = ev(t, x, True)
        rc = rcs.forces(aux["xcg"])[0] if rcs.cmd != (0.0, 0.0, 0.0) else (0.0, 0.0, 0.0)
        row = ([e.level for e in cl.engines] + [g for e in cl.engines for g in e.gimbal]
               + list(cap.get("Ff", (0.0,) * 3)) + list(rc) + [aux["xcg"]]
               + list(cap.get("Fa", (0.0,) * 3)) + list(cap.get("Fe", (0.0,) * 3))
               + list(body.eff.contact_force) + [aux["h"], aux["rho"], aux["p"], aux["mach"]])
        return dx, aux, row

    steps = []
    step0 = body.step

    def step_w(t, x, dt):
        xn, auxes = step0(t, x, dt)
        # the stage inputs are re-evaluated at the stage states: evaluate()
        # is a pure function of (t, x) once the step has started
        k1, _, r1 = stage(t, x)
        h2 = 0.5 * dt
        x2 = [xi + h2 * ki for xi, ki in zip(x, k1)]
        k2, _, r2 = stage(t + h2, x2)
        x3 = [xi + h2 * ki for xi, ki in zip(x, k2)]
        k3, _, _ = stage(t + h2, x3)
        x4 = [xi + dt * ki for xi, ki in zip(x, k3)]
        _, _, r4 = stage(t + dt, x4)
        steps.append((t, dt, list(x[:14]), list(xn[:14]), body.eff.stacked,
                      body.eff.fins_deployed, r1, r2, r4))
        return xn, auxes

    body.step = step_w
    res = sim.run()

    t = np.array([s[0] for s in steps])
    dt = np.array([s[1] for s in steps])
    x0 = np.array([s[2] for s in steps])
    x1 = np.array([s[3] for s in steps])
    stacked = np.array([s[4] for s in steps])
    fins = np.array([s[5] for s in steps])
    inp = np.array([[s[6], s[7], s[8]] for s in steps])       # (n, 3 stages, cols)

    def tab(c):
        tb = aero.tables[c]
        b = aero.bodies[c]
        return {"ca_p": tb["ca_p"], "ca_b": tb["ca_b"], "cn": tb["cn"],
                **{k: tb[k] for k in ("i0", "i1", "i2", "j0", "j1", "j2")},
                "length": b.length, "swet": b.swet}

    sep = [e for e in res.events if e[1] == "separate"]
    mm = sim.mm
    data = {
        "mission": mission, "outcome": res.outcome, "contact_t": res.contact_t,
        "mach_grid": A.MACH_GRID, "alpha_step": A.ALPHA_STEP,
        "S": aero.S, "l_ref": aero.l, "plume_base_on": aero.plume_base_on,
        "retro_factor": aero.retro_factor, "srp_floor": aero.srp_floor,
        "srp_mach": aero.corr._srp_m, "srp_scale": aero.corr._srp_c,
        "tables": {c: tab(c) for c in aero.CONFIGS},
        "T_vac": cl.T_vac, "T_sl": cl.T_sl, "isp_vac": cl.isp_vac, "g0": cl.g0,
        "mu": sim.earth.mu, "j2": sim.earth.j2, "omega": sim.earth.omega,
        "m_dry": mm.m_dry, "m_upper": mm.m_upper,
        "sep_t": sep[0][0] if sep else None,
        "sep_xcg": ([mm.lookup(x0[np.searchsorted(t, sep[0][0])][13], True)[2],
                     mm.lookup(x0[np.searchsorted(t, sep[0][0])][13], False)[2]] if sep else None),
        "pad_ecef": sim.mission.pad_ecef().tolist(),
        "events": [(float(a), b) for a, b in res.events],
        "columns": "levels(9) gimbals(18) F_fin(3) F_rcs(3) xcg | F_aero(3) F_eng(3) F_contact(3) h rho p mach",
    }
    np.savez_compressed(out, t=t, dt=dt, x0=x0, x1=x1, stacked=stacked, fins=fins, inp=inp,
                        meta=json.dumps(data))
    print("%s: %s, %d steps, contact at %s" % (mission, res.outcome, len(t), res.contact_t))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
