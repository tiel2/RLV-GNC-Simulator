#!/usr/bin/env python3
"""Fly one mission and print its event timeline and touchdown summary.

    python3 run.py saocom1a                  full fidelity, navigation in the loop
    python3 run.py asds_ref --rigid --perfect-nav
    python3 run.py saocom1a --guidance zemzev
    python3 run.py --list
"""
import argparse
import sys
import time

from f9sim.missions import Mission, all_missions
from f9sim.propulsion import RCS
from f9sim.sim import Config, Simulation


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mission", nargs="?")
    ap.add_argument("--list", action="store_true", help="list the missions")
    ap.add_argument("--rigid", action="store_true", help="no slosh, no bending")
    ap.add_argument("--perfect-nav", action="store_true", help="guidance and control see the truth")
    ap.add_argument("--no-radar", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--t-max", type=float, default=900.0)
    ap.add_argument("--rcs-gas", type=float, default=None, help="finite RCS nitrogen supply [kg]; default: unlimited")
    ap.add_argument("--rcs-layout", choices=RCS.LAYOUTS, default=RCS.DEFAULT_LAYOUT,
                    help=f"first-stage RCS layout (default: {RCS.DEFAULT_LAYOUT})")
    ap.add_argument("--guidance", choices=("reference", "zemzev", "pdg"), default="reference")
    ap.add_argument("--pdg-solver", choices=("slsqp", "lcvx"), default="slsqp")
    ap.add_argument("--vertical-contact-mode", choices=("legacy", "observe", "predict"), default="legacy")
    ap.add_argument("--pdg-budget-ms", type=float, default=None)
    ap.add_argument("--replay", action="store_true", help="serve this flight in the RLV-Sim 3D viewer")
    a = ap.parse_args()
    if a.list or not a.mission:
        for k in all_missions():
            m = Mission(k)
            print("%-10s %-5s %-4s %s" % (k, m.profile, m.block, m.title))
        return
    cfg = Config(slosh=not a.rigid, flex=not a.rigid, perfect_nav=a.perfect_nav,
                 radar=not a.no_radar, t_max=a.t_max, rcs_gas_initial="unlimited" if a.rcs_gas is None else a.rcs_gas,
                 rcs_layout=a.rcs_layout,
                 vertical_contact_mode=a.vertical_contact_mode, guidance=a.guidance, pdg_solver=a.pdg_solver, pdg_time_budget_s=None if a.pdg_budget_ms is None else a.pdg_budget_ms / 1000)
    sim = Simulation(a.mission, cfg, seed=a.seed)
    t0 = time.time()
    res = sim.run()
    print("%s: %s after %.1f s of flight (%.0f s wall)" % (a.mission, res.outcome, res.t[-1], time.time() - t0))
    for t, frm, to in res.fm_events:
        print("  %7.1f s  %s -> %s" % (t, frm, to))
    for k, v in res.summary().items():
        print("  %-18s %s" % (k, "%.4g" % v if isinstance(v, float) else v))

    if a.replay:
        from analysis.replay_viewer import view_result

        sys.stdout.flush()
        try:
            return view_result(res, a.seed)
        except OSError as error:
            ap.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
