"""Reproduce PDG plan verification and bounded-time failure checks.

    python -m analysis.pdg_verify

Offline constrained solves have a 5 s verification budget. The second pass
uses the configured flight budget and records deadline overruns as failures.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import scipy

from f9sim.guidance import GuidanceInput
from f9sim.params import P
from f9sim.pdg import SPECIFICATION, solve_pdg


def verification_cases():
    model = SPECIFICATION['point_mass']
    mass = model['mass_kg']
    nominal = GuidanceInput(
        time_s=0.0, terminal_time_s=model['terminal_time_s'], mass_kg=mass,
        position=model['initial_position_enu_m'], velocity=model['initial_velocity_enu_m_s'],
        target_position=model['target_position_enu_m'],
        target_velocity=[0.0, 0.0, -float(P.record('mission.touchdown_target')['value'])],
        known_acceleration=model['gravity_enu_m_s2'],
        thrust_min_n=mass * model['thrust_accel_min_m_s2'],
        thrust_max_n=mass * model['thrust_accel_max_m_s2'],
        tilt_max_rad=np.radians(model['tilt_max_deg']), command_interval_s=0.02)
    upper = replace(nominal, terminal_time_s=10.0, position=[0, 0, 300],
                    velocity=[0, 0, -20], thrust_max_n=mass * 20)
    lower = replace(upper, thrust_min_n=mass * 5, thrust_max_n=mass * 30)
    lateral_lower = replace(nominal, terminal_time_s=10, position=[0, 0, 10], velocity=[0, 0, 0],
                            target_position=[0, 0, 10], target_velocity=[0, 0, 0],
                            known_acceleration=[0, 0, -9.5], thrust_min_n=mass * 10,
                            thrust_max_n=mass * 20)
    cases = [(f'nominal_n{count}', nominal, {'num_intervals': count}, 'valid') for count in (20, 40, 80, 160)]
    cases += [('upper_active', upper, {}, 'valid'), ('lower_active', lower, {}, 'valid'),
              ('lateral_lower_active', lateral_lower, {}, 'valid'),
              ('upright', replace(upper, tilt_max_rad=0.0), {}, 'valid'),
              ('unreachable', replace(nominal, terminal_time_s=1.0), {}, 'infeasible'),
              ('lower_unreachable', replace(nominal, thrust_min_n=mass * 20), {}, 'infeasible'),
              ('expired', replace(nominal, terminal_time_s=-1.0), {}, 'timeout'),
              ('zero_budget', nominal, {'time_budget_s': 0.0}, 'timeout'),
              ('iteration_limit', upper, {'max_iterations': 1}, 'iteration_limit')]
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('build/pdg_verification'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = verification_cases()
    records = []
    for name, request, options, expected in cases:
        result = solve_pdg(request, **dict({'time_budget_s': 5.0}, **options))
        record = {'name': name, 'status': result.status, 'expected_status': expected,
                  'solver_status': result.solver_status, 'compute_ms': result.compute_time_s * 1000,
                  'diagnostics': result.diagnostics}
        record['input'] = {key: value.tolist() if isinstance(value, np.ndarray) else value
                           for key, value in asdict(request).items()}
        if result.plan is not None:
            np.savez(args.output / (name + '.npz'), **result.plan)
            record['plan_file'] = name + '.npz'
        records.append(record)
    runtime = []
    requests = {name: request for name, request, _, _ in cases}
    for key in ('nominal_n80', 'upper_active', 'lower_active', 'lateral_lower_active'):
        name = 'nominal' if key == 'nominal_n80' else key
        request = requests[key]
        result = solve_pdg(request)
        runtime.append({'name': name, 'status': result.status, 'compute_ms': result.compute_time_s * 1000,
                        'budget_ms': SPECIFICATION['guidance_call_budget_ms'], 'diagnostics': result.diagnostics})
    report = {'scipy_version': scipy.__version__, 'numpy_version': np.__version__,
              'optimization_settings': SPECIFICATION['optimization'],
              'offline_verification': records, 'flight_budget_checks': runtime,
              'offline_verification_passed': all(record['status'] == record['expected_status'] for record in records),
              'flight_budget_all_valid': all(record['status'] == 'valid' for record in runtime)}
    (args.output / 'verification.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    for record in records:
        print(f"{record['name']}: {record['status']} ({record['compute_ms']:.3f} ms)")
    for record in runtime:
        print(f"flight budget {record['name']}: {record['status']} ({record['compute_ms']:.3f} ms)")
    if not report['offline_verification_passed']:
        raise RuntimeError('PDG verification failed, see verification.json')


if __name__ == '__main__':
    main()
