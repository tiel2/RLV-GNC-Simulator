"""Check fixed-time ZOH equations against the analytical minimum-effort solution.

Run with python -m analysis.pdg_formulation. This checks the unbounded equality
solution and its nominal constraint margins before implementing a constrained solver.
"""
import json
from pathlib import Path

import numpy as np

from f9sim.params import DATA, P


def check_formulation():
    specification = json.loads((Path(DATA) / 'project3_problem.json').read_text())
    model = specification['point_mass']
    position = np.array(model['initial_position_enu_m'])
    velocity = np.array(model['initial_velocity_enu_m_s'])
    target_position = np.array(model['target_position_enu_m'])
    target_velocity = np.array([0.0, 0.0, -float(P.record('mission.touchdown_target')['value'])])
    gravity = np.array(model['gravity_enu_m_s2'])
    duration = model['terminal_time_s']
    boundary = np.array([target_position - position - duration * velocity - 0.5 * gravity * duration**2,
                         target_velocity - velocity - gravity * duration])
    continuous_matrix = np.array([[duration**2 / 2, duration**3 / 6], [duration, duration**2 / 2]])
    offset, slope = np.linalg.solve(continuous_matrix, boundary)
    continuous_cost = (duration * (offset @ offset) + duration**2 * (offset @ slope)
                       + duration**3 * (slope @ slope) / 3)
    records = []
    intervals = specification['optimization']['num_intervals']
    for count in (intervals // 4, intervals // 2, intervals, intervals * 2):
        step = duration / count
        matrix = np.array([step * (duration - (np.arange(count) + 0.5) * step), np.full(count, step)])
        acceleration = matrix.T @ np.linalg.solve(matrix @ matrix.T, boundary)
        propagated_position, propagated_velocity = position.copy(), velocity.copy()
        for command in acceleration:
            total = gravity + command
            propagated_position += step * propagated_velocity + 0.5 * step**2 * total
            propagated_velocity += step * total
        magnitude = np.linalg.norm(acceleration, axis=1)
        tilt = np.degrees(np.arctan2(np.linalg.norm(acceleration[:, :2], axis=1), acceleration[:, 2]))
        cost = float(step * np.sum(acceleration**2))
        record = {'num_intervals': count, 'step_s': step,
                  'position_error_m': float(np.linalg.norm(propagated_position - target_position)),
                  'velocity_error_m_s': float(np.linalg.norm(propagated_velocity - target_velocity)),
                  'acceleration_min_m_s2': float(magnitude.min()),
                  'acceleration_max_m_s2': float(magnitude.max()), 'tilt_max_deg': float(tilt.max()),
                  'control_effort_m2_s3': cost, 'relative_cost_gap': cost / continuous_cost - 1}
        if (record['position_error_m'] > 1e-7 or record['velocity_error_m_s'] > 1e-8
                or magnitude.min() < model['thrust_accel_min_m_s2']
                or magnitude.max() > model['thrust_accel_max_m_s2']
                or tilt.max() > model['tilt_max_deg']):
            raise RuntimeError('nominal formulation check failed')
        records.append(record)
    return {'continuous_minimum_effort_m2_s3': float(continuous_cost), 'grid_checks': records}


if __name__ == '__main__':
    result = check_formulation()
    output = Path('build/pdg_formulation')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'formulation_check.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))
