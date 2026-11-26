"""Matched PDG backend tests. Run from simulator with one BLAS thread.

python -m analysis.pdg_solver_comparison {bench,asds_ref,deadline_short} --output DIR
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import clarabel
import numpy as np
import scipy

from .pdg_verify import verification_cases
from .project3 import evaluate_terminal
from f9sim.pdg import PDGPlanner, solve_pdg
from f9sim.sim import Config, Simulation


SOLVERS = ('slsqp', 'lcvx')


def bench(output):
    rows = []
    cases = {name: request for name, request, _, _ in verification_cases()}
    for case in ('nominal_n80', 'upper_active', 'lower_active', 'lateral_lower_active', 'unreachable'):
        request = cases[case]
        # Alternate order across repeats. Include the flight planner's second
        # independent check, and apply the limit to the complete command call.
        for trial in range(11):
            for solver in SOLVERS if trial % 2 == 0 else reversed(SOLVERS):
                if trial == 0:
                    result = solve_pdg(request, solver=solver, time_budget_s=5)
                    elapsed = result.compute_time_s
                    status = result.status
                    diagnostics = result.diagnostics
                    accepted = result.plan is not None
                else:
                    planner = PDGPlanner(.020, solver=solver)
                    start = perf_counter()
                    planner.command(request, True)
                    elapsed = perf_counter() - start
                    event = planner.events[0]
                    status = event['status']
                    diagnostics = event['diagnostics']
                    accepted = event['accepted']
                check = diagnostics.get('postcheck', {})
                rows.append(dict(case=case, solver=solver, trial=trial,
                                 scope='offline_solve_5s' if trial == 0 else 'planner_command_20ms',
                                 elapsed_ms=1000 * elapsed, status=status, accepted=accepted,
                                 accepted_within_20ms=accepted and elapsed <= .020,
                                 effort_candidate=check.get('control_effort_m2_s3'),
                                 floor_violation_n=check.get('thrust_min_violation_n'),
                                 position_error_m=check.get('terminal_position_error_m'),
                                 velocity_error_m_s=check.get('terminal_velocity_error_m_s'),
                                 upper_violation_n=check.get('thrust_max_violation_n'),
                                 tilt_violation_rad=check.get('tilt_violation_rad'),
                                 optimality=diagnostics.get('optimality')))
    with (output/'bench.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def flight(case, folder, output):
    job = json.loads((folder/'job.json').read_text())['job']
    old = json.loads((folder/'input_audit.json').read_text())['snapshots']['landing_start']
    initial = json.loads((folder/'guidance_log.json').read_text())[0]['truth_state_eci']
    records = []
    for solver in SOLVERS:
        config = Config.from_recorded_flight(job['resolved_config'] | {'pdg_solver': solver})
        sim = Simulation(job['mission'], config, seed=job['seed'])
        result = sim.run()
        logged = result.guidance_log
        np.testing.assert_allclose(logged[0]['truth_state_eci'], initial, rtol=0, atol=1e-8)
        snapshot = result.guidance_rows['landing_start']['guidance_input']
        for key, value in old.items():
            np.testing.assert_allclose(getattr(snapshot, key), value, rtol=0, atol=1e-8)
        summary = result.summary()
        events = sim.fm.pdg.events
        full_ms = np.array([r['guidance_time_s'] * 1000 for r in logged])
        score = evaluate_terminal(summary['pad_center_enu_m'], summary['cg_velocity_deck_enu_m_s'],
                                  full_ms.max()/1000, summary)
        records.append(dict(case=case, seed=job['seed'], solver=solver, entry_s=old['time_s'],
                            statuses=Counter(e['status'] for e in events),
                            reasons=Counter(e['reason'] or 'accepted' for e in events),
                            shared_analytic_optima=sum(e['diagnostics'].get('optimality') ==
                                                       'global_equality_minimum' for e in events),
                            accepted=sum(e['accepted'] for e in events), attempts=len(events),
                            max_full_ms=full_ms.max(), calls=len(full_ms),
                            over_20ms=int(sum(full_ms > 20)), miss_m=summary['miss'],
                            horizontal_m_s=summary['v_lat'], sink_m_s=summary['v_sink'],
                            contact_pass=score['terminal_pass'], overall_pass=score['pass'],
                            settling=summary['landing']))
        print(json.dumps(records[-1]), flush=True)
    (output/(case+'.json')).write_text(json.dumps(records, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('bench', 'asds_ref', 'deadline_short'))
    parser.add_argument('--campaign', type=Path, default=Path('build/unlimited_full'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.study == 'bench':
        bench(args.output)
        print('Clarabel', clarabel.__version__, 'NumPy', np.__version__, 'SciPy', scipy.__version__)
    else:
        flight(args.study, args.campaign/'runs/sensitivity'/args.study/'pdg', args.output)
