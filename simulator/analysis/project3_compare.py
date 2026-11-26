"""Common point-mass comparison, reached through analysis.project3 --compare."""
import csv
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp

from f9sim.guidance import GuidanceInput
from f9sim.pdg import OPTIONS, solve_pdg
from .common import plt
from .project3 import PROBLEM, TARGET_SINK_M_S, evaluate_terminal, point_mass_case, translational_derivative


def propagate_plan(inputs, plan):
    """Propagate the commanded ZOH trajectory with the common plant and solve_ivp."""
    state = np.r_[inputs.position, inputs.velocity]
    states = [state.copy()]
    times = plan['time_s']
    for start, end, command in zip(times[:-1], times[1:], plan['acceleration_m_s2']):
        solution = solve_ivp(lambda t, x: translational_derivative(x, command, inputs.known_acceleration),
                             (start, end), state, rtol=1e-9, atol=1e-10, max_step=0.05, t_eval=[end])
        if not solution.success:
            raise RuntimeError(solution.message)
        state = solution.y[:, -1]
        states.append(state.copy())
    return np.asarray(states)


def history_metrics(times, acceleration, inputs, held):
    """Exact interval sums for ZOH, trapezoidal sample estimates for continuous feedback."""
    force = inputs.mass_kg * np.linalg.norm(acceleration, axis=1)
    tilt = np.arctan2(np.linalg.norm(acceleration[:, :2], axis=1), acceleration[:, 2])
    force_tolerance = OPTIONS['postcheck_tolerances']['thrust_n']
    tilt = np.where(force <= force_tolerance, 0.0, tilt)

    def integral(values):
        if held:
            return float(np.diff(times) @ values)
        return float(np.trapezoid(values, times))

    lower_violation = max(0.0, float(inputs.thrust_min_n - force.min()))
    upper_violation = max(0.0, float(force.max() - inputs.thrust_max_n))
    tilt_violation = max(0.0, float(tilt.max() - inputs.tilt_max_rad))
    return {'control_effort_m2_s3': integral(np.sum(acceleration**2, axis=1)),
            'thrust_min_violation_n': lower_violation, 'thrust_max_violation_n': upper_violation,
            'tilt_violation_rad': tilt_violation,
            'lower_bound_time_s': integral((np.abs(force - inputs.thrust_min_n) <= force_tolerance).astype(float)),
            'upper_bound_time_s': integral((np.abs(force - inputs.thrust_max_n) <= force_tolerance).astype(float)),
            'constraint_pass': lower_violation <= force_tolerance and upper_violation <= force_tolerance
                               and tilt_violation <= OPTIONS['postcheck_tolerances']['tilt_rad']}


def run_case(name, algorithm, inputs, output, solver="slsqp"):
    row = {'case': name, 'algorithm': algorithm, 'deadline_s': inputs.terminal_time_s,
           'guidance_status': None, 'solver_status': None, 'position_error_m': None,
           'velocity_error_m_s': None, 'control_effort_m2_s3': None,
           'thrust_min_violation_n': None, 'thrust_max_violation_n': None, 'tilt_violation_rad': None,
           'lower_bound_time_s': None, 'upper_bound_time_s': None, 'constraint_pass': False,
           'compute_calls': 0, 'compute_median_ms': None, 'compute_p95_ms': None,
           'compute_max_ms': None, 'compute_total_ms': None, 'terminal_pass': False, 'pass': False}
    if algorithm == 'zemzev':
        history, metrics = point_mass_case(
            name, np.r_[inputs.position, inputs.velocity], terminal_time_s=inputs.terminal_time_s,
            thrust_accel_min_m_s2=inputs.thrust_min_n / inputs.mass_kg,
            thrust_accel_max_m_s2=inputs.thrust_max_n / inputs.mass_kg)
        times = np.r_[history['t'], inputs.terminal_time_s]
        states = np.vstack((history['x'], np.r_[metrics['terminal_position_m'], metrics['terminal_velocity_m_s']]))
        acceleration = np.vstack((history['acceleration'], history['acceleration'][-1]))
        runtimes = history['runtime_s']
        row.update(guidance_status='valid', timing_scope='sampled_command_replay',
                   command_model='continuous_feedback_with_final_1ms_hold')
        held = False
    else:
        result = solve_pdg(inputs, solver=solver)
        runtimes = np.array([result.compute_time_s])
        row.update(guidance_status=result.status, solver_status=result.solver_status,
                   diagnostics=result.diagnostics, timing_scope='single_plan_including_postcheck',
                   command_model=f"{OPTIONS['num_intervals']}_interval_zoh")
        held = True
        if result.plan is not None:
            times = result.plan['time_s']
            acceleration = result.plan['acceleration_m_s2']
            states = propagate_plan(inputs, result.plan)
    row.update(compute_calls=len(runtimes), compute_median_ms=float(np.median(runtimes) * 1000),
               compute_p95_ms=float(np.percentile(runtimes, 95) * 1000),
               compute_max_ms=float(np.max(runtimes) * 1000), compute_total_ms=float(np.sum(runtimes) * 1000))
    if row['guidance_status'] != 'valid':
        (output / (name + '_' + algorithm + '.npz')).unlink(missing_ok=True)
        return row, None
    assessment = evaluate_terminal(states[-1, :3] - inputs.target_position, states[-1, 3:], float(runtimes.max()))
    row.update(history_metrics(times, acceleration, inputs, held))
    row.update(position_error_m=float(np.linalg.norm(states[-1, :3] - inputs.target_position)),
               velocity_error_m_s=float(np.linalg.norm(states[-1, 3:] - inputs.target_velocity)),
               terminal_pass=assessment['terminal_pass'], assessment=assessment)
    row['pass'] = assessment['pass'] and row['constraint_pass']
    raw_path = name + '_' + algorithm + '.npz'
    np.savez(output / raw_path, t=times, x=states, acceleration=acceleration, runtime_s=runtimes)
    row['history_file'] = raw_path
    return row, {'t': times, 'x': states, 'acceleration': acceleration, 'held': held}


def plot_comparison(histories, path):
    fig, axes = plt.subplots(len(histories), 3, figsize=(12, 3 * len(histories)), squeeze=False, layout='constrained')
    for row, (name, cases) in zip(axes, histories.items()):
        for algorithm, history in cases.items():
            if history is None:
                row[0].plot([], [], label=algorithm + ' (no plan)')
                continue
            t, x, a = history['t'], history['x'], history['acceleration']
            row[0].plot(t, x[:, 2], label=algorithm)
            row[1].plot(t, np.linalg.norm(x[:, 3:], axis=1), label=algorithm)
            if history['held']:
                row[2].step(t, np.r_[np.linalg.norm(a, axis=1), np.linalg.norm(a[-1])], where='post', label=algorithm)
            else:
                row[2].plot(t, np.linalg.norm(a, axis=1), label=algorithm)
        for axis, label in zip(row, ('Height (m)', 'Speed (m/s)', 'Thrust acceleration (m/s²)')):
            axis.set(xlabel='Time (s)', ylabel=label)
            axis.grid(alpha=0.2)
        row[0].set_title(name)
        row[0].legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_comparison(output, cases=None, solver="slsqp"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = PROBLEM['point_mass']
    records, histories, conditions = [], {}, []
    case_specs = PROBLEM['comparison_cases'] if cases is None else cases
    for specification in case_specs:
        name = specification['name']
        initial = specification.get('initial_state', model['initial_position_enu_m'] + model['initial_velocity_enu_m_s'])
        inputs = GuidanceInput(
            time_s=0.0, terminal_time_s=specification.get('terminal_time_s', model['terminal_time_s']),
            mass_kg=model['mass_kg'], position=initial[:3], velocity=initial[3:],
            target_position=model['target_position_enu_m'], target_velocity=[0.0, 0.0, -TARGET_SINK_M_S],
            known_acceleration=model['gravity_enu_m_s2'],
            thrust_min_n=model['mass_kg'] * specification.get('thrust_accel_min_m_s2', model['thrust_accel_min_m_s2']),
            thrust_max_n=model['mass_kg'] * specification.get('thrust_accel_max_m_s2', model['thrust_accel_max_m_s2']),
            tilt_max_rad=np.radians(model['tilt_max_deg']), command_interval_s=0.05)
        conditions.append(dict(specification, initial_state=initial, deadline_s=inputs.terminal_time_s,
                               thrust_min_n=inputs.thrust_min_n, thrust_max_n=inputs.thrust_max_n))
        histories[name] = {}
        for algorithm in ('zemzev', 'pdg'):
            row, history = run_case(name, algorithm, inputs, output, solver=solver)
            records.append(row)
            histories[name][algorithm] = history
            print(f"{name} {algorithm}: {row['guidance_status']}, terminal_pass={row['terminal_pass']}")
    report = {'problem': PROBLEM, 'pdg_solver': solver, 'resolved_cases': conditions, 'numpy_version': np.__version__,
              'scipy_version': scipy.__version__, 'records': records}
    (output / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    fields = [key for key in records[0] if key not in ('diagnostics', 'assessment')]
    with (output / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    plot_comparison(histories, output / 'comparison.png')
    return report
