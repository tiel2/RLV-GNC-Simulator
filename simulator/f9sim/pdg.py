"""Fixed-time minimum-effort PDG with original thrust bounds and ZOH commands."""
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from .guidance import GuidanceOutput
from .params import DATA
from .pdg_conic import solve_relaxation


SPECIFICATION = json.loads((Path(DATA) / 'project3_problem.json').read_text())
OPTIONS = SPECIFICATION['optimization']


class _TimeLimit(Exception):
    pass


def verify_plan(inputs, plan):
    """Independently propagate every held command using two RK4 steps per interval."""
    try:
        times = np.asarray(plan['time_s'], dtype=float)
        commands = np.asarray(plan['acceleration_m_s2'], dtype=float)
        positions = np.asarray(plan['position_m'], dtype=float)
        velocities = np.asarray(plan['velocity_m_s'], dtype=float)
    except (KeyError, TypeError, ValueError):
        return {'passed': False, 'reason': 'invalid_plan'}
    if commands.ndim != 2:
        return {'passed': False, 'reason': 'invalid_plan'}
    count = len(commands)
    if (times.shape != (count + 1,) or commands.shape != (count, 3) or count == 0
            or positions.shape != (count + 1, 3) or velocities.shape != (count + 1, 3)
            or not all(np.all(np.isfinite(a)) for a in (times, commands, positions, velocities))
            or np.any(np.diff(times) <= 0)
            or abs(times[0] - inputs.time_s) > 1e-9
            or abs(times[-1] - inputs.terminal_time_s) > 1e-9):
        return {'passed': False, 'reason': 'invalid_plan'}
    state = np.r_[inputs.position, inputs.velocity]
    nodes = [state.copy()]
    for interval, command in zip(np.diff(times), commands):
        acceleration = inputs.known_acceleration + command

        def rhs(value):
            return np.r_[value[3:], acceleration]

        step = interval / 2
        for _ in range(2):
            k1 = rhs(state)
            k2 = rhs(state + step * k1 / 2)
            k3 = rhs(state + step * k2 / 2)
            k4 = rhs(state + step * k3)
            state = state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        nodes.append(state.copy())
    nodes = np.asarray(nodes)
    magnitude = np.linalg.norm(commands, axis=1)
    thrust = inputs.mass_kg * magnitude
    tilt = np.arctan2(np.linalg.norm(commands[:, :2], axis=1), commands[:, 2])
    tolerances = OPTIONS['postcheck_tolerances']
    # Direction is undefined at zero thrust. Ignore angles only within the
    # same absolute force tolerance used by the physical thrust checks.
    tilt = np.where(thrust <= tolerances['thrust_n'], 0.0, tilt)
    residuals = {
        'terminal_position_error_m': float(np.linalg.norm(state[:3] - inputs.target_position)),
        'terminal_velocity_error_m_s': float(np.linalg.norm(state[3:] - inputs.target_velocity)),
        'node_position_error_m': float(np.max(np.linalg.norm(nodes[:, :3] - positions, axis=1))),
        'node_velocity_error_m_s': float(np.max(np.linalg.norm(nodes[:, 3:] - velocities, axis=1))),
        'thrust_min_violation_n': max(0.0, float(inputs.thrust_min_n - thrust.min())),
        'thrust_max_violation_n': max(0.0, float(thrust.max() - inputs.thrust_max_n)),
        'tilt_violation_rad': max(0.0, float(tilt.max() - inputs.tilt_max_rad)),
    }
    limits = (tolerances['position_m'], tolerances['velocity_m_s'],
              tolerances['position_m'], tolerances['velocity_m_s'],
              tolerances['thrust_n'], tolerances['thrust_n'], tolerances['tilt_rad'])
    checks = {name: value <= limit for (name, value), limit in zip(residuals.items(), limits)}
    return dict(residuals, passed=all(checks.values()), checks=checks,
                thrust_min_n=float(thrust.min()), thrust_max_n=float(thrust.max()),
                tilt_max_rad=float(tilt.max()), intersample_check='constant_command_on_each_interval',
                direction_thrust_threshold_n=tolerances['thrust_n'],
                control_effort_m2_s3=float(np.diff(times) @ np.sum(commands**2, axis=1)))


def solve_pdg(inputs, *, num_intervals=None, max_iterations=None, time_budget_s=None, solver="slsqp"):
    """Return a postchecked plan or a failure with acceleration=None and plan=None.

    SLSQP solves the scaled original constraints with analytic derivatives. A
    feasible equality-only minimum is returned directly as a global optimum.
    Positive magnitude lower bounds otherwise give a local nonlinear solution.
    """
    started = perf_counter()
    count = OPTIONS['num_intervals'] if num_intervals is None else num_intervals
    iterations = OPTIONS['max_iterations'] if max_iterations is None else max_iterations
    budget = SPECIFICATION['guidance_call_budget_ms'] / 1000 if time_budget_s is None else time_budget_s
    if (isinstance(count, bool) or not isinstance(count, int) or count < 2
            or isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1
            or not math.isfinite(budget) or budget < 0):
        raise ValueError('invalid PDG interval count, iteration limit or time budget')
    if solver not in ('slsqp', 'lcvx'):
        raise ValueError('unknown PDG solver: ' + str(solver))
    diagnostics = {'solver': 'clarabel' if solver == 'lcvx' else 'scipy.optimize.SLSQP', 'num_intervals': count,
                   'time_budget_s': budget, 'relaxation_used': False, 'optimality': 'not_established'}

    def failure(status, reason):
        return GuidanceOutput(None, inputs.time_s, inputs.time_s, status,
                              perf_counter() - started, dict(diagnostics, reason=reason), solver_status=reason)

    def check_time(*args):
        if perf_counter() - started >= budget:
            raise _TimeLimit()

    duration = inputs.terminal_time_s - inputs.time_s
    if duration <= 0:
        return failure('timeout', 'deadline_expired')
    lower, upper = inputs.thrust_min_n / inputs.mass_kg, inputs.thrust_max_n / inputs.mass_kg
    cosine = 0.0 if inputs.tilt_max_rad == math.pi / 2 else math.cos(inputs.tilt_max_rad)
    position_change = (inputs.target_position - inputs.position - duration * inputs.velocity
                       - 0.5 * duration**2 * inputs.known_acceleration)
    velocity_change = inputs.target_velocity - inputs.velocity - duration * inputs.known_acceleration
    # Positive integration weights make these moments members of the convex hull
    # of the admissible thrust set. Violations certify original infeasibility.
    for name, average in (('velocity_moment', velocity_change / duration),
                          ('position_moment', 2 * position_change / duration**2)):
        tolerance = 1e-9 * max(upper, 1.0)
        if (np.linalg.norm(average) > upper + tolerance
                or average[2] < cosine * np.linalg.norm(average) - tolerance
                or average[2] < cosine * lower - tolerance):
            return failure('infeasible', name + '_outside_admissible_convex_hull')
    scale = max(upper, float(np.linalg.norm(inputs.known_acceleration)), 1.0)
    diagnostics['scales'] = {'acceleration_m_s2': scale, 'time_s': duration,
                              'position_m': scale * duration**2, 'velocity_m_s': scale * duration,
                              'mass_kg': inputs.mass_kg, 'force_n': inputs.mass_kg * scale}
    matrix = np.array([(1 - (np.arange(count) + 0.5) / count) / count, np.full(count, 1 / count)])
    boundary = np.array([position_change / (scale * duration**2), velocity_change / (scale * duration)])
    components = [2] if inputs.tilt_max_rad == 0 else [0, 1, 2]
    if components == [2] and np.max(np.abs(boundary[:, :2])) > 1e-12:
        return failure('infeasible', 'upright_thrust_cannot_meet_lateral_boundary')
    boundary = boundary[:, components]
    dimension = len(components)
    initial = (matrix.T @ np.linalg.solve(matrix @ matrix.T, boundary)).ravel()
    equality_jacobian = np.kron(matrix, np.eye(dimension))
    lo, hi = lower / scale, upper / scale
    rows = np.arange(count)[:, None]
    columns = np.arange(count * dimension).reshape(count, dimension)

    def objective(value):
        check_time()
        return float(value @ value / count)

    def inequalities(value):
        commands = value.reshape(count, dimension)
        squared = np.sum(commands**2, axis=1)
        constraints = [hi**2 - squared, commands[:, 2] - cosine * np.sqrt(squared)]
        if lower > 0:
            constraints.append(squared - lo**2)
        return np.concatenate(constraints)

    def inequality_jacobian(value):
        commands = value.reshape(count, dimension)
        magnitude = np.linalg.norm(commands, axis=1)
        unit = np.divide(commands, magnitude[:, None], out=np.zeros_like(commands), where=magnitude[:, None] > 0)
        cone = -cosine * unit
        cone[:, 2] += 1
        derivatives = [-2 * commands, cone]
        if lower > 0:
            derivatives.append(2 * commands)
        blocks = []
        for derivative in derivatives:
            block = np.zeros((count, count * dimension))
            block[rows, columns] = derivative
            blocks.append(block)
        return np.vstack(blocks)

    try:
        check_time()
        if dimension == 1:
            unconstrained_feasible = np.all(initial >= lo) and np.all(initial <= hi)
        else:
            unconstrained_feasible = np.min(inequalities(initial)) >= -1e-12
        candidate = initial
        diagnostics['optimality'] = 'global_equality_minimum' if unconstrained_feasible else 'not_established'
        diagnostics['iterations'] = 0
        solver_status = 'equality_minimum_feasible'
        if not unconstrained_feasible and solver == 'lcvx':
            diagnostics['relaxation_used'] = dimension == 3 and lower > 0
            result = solve_relaxation(matrix, boundary, lo, hi, cosine, iterations,
                                      max(0.0, budget - (perf_counter() - started)))
            solver_status = str(result.status)
            diagnostics.update(iterations=result.iterations, optimizer_message=solver_status)
            check_time()
            if solver_status != 'Solved':
                status = {'PrimalInfeasible': 'infeasible', 'MaxTime': 'timeout',
                          'MaxIterations': 'iteration_limit'}.get(solver_status, 'numerical_error')
                return failure(status, 'clarabel_' + solver_status)
            candidate = np.asarray(result.x)
        elif not unconstrained_feasible:
            # Break the vertical symmetry when all equality-only controls are
            # below a positive throttle floor. The perturbation has zero
            # position and velocity moments, so it preserves the endpoints.
            initial_commands = initial.reshape(count, dimension)
            if (dimension == 3 and lower > 0 and np.max(np.linalg.norm(initial_commands, axis=1)) < lo
                    and np.max(np.abs(initial_commands[:, :2])) < 1e-10):
                wave = np.cos(2 * np.pi * (np.arange(count) + 0.5) / count)
                wave -= matrix.T @ np.linalg.solve(matrix @ matrix.T, matrix @ wave)
                initial_commands[:, 0] += lo * wave
            constraints = [{'type': 'eq', 'fun': lambda value: (matrix @ value.reshape(count, dimension) - boundary).ravel(),
                            'jac': lambda value: equality_jacobian}]
            if dimension == 3:
                constraints.append({'type': 'ineq', 'fun': inequalities, 'jac': inequality_jacobian})
            bounds = [(lo, hi)] * count if dimension == 1 else [(-hi, hi), (-hi, hi), (0, hi)] * count
            result = minimize(objective, initial, jac=lambda value: 2 * value / count,
                              method='SLSQP', bounds=bounds, constraints=constraints, callback=check_time,
                              options={'ftol': OPTIONS['ftol'], 'maxiter': iterations})
            diagnostics['iterations'] = int(result.nit)
            diagnostics['optimizer_message'] = str(result.message)
            solver_status = str(result.status)
            if not result.success:
                return failure('iteration_limit' if result.status == 9 else 'numerical_error',
                               'SLSQP_' + solver_status + ':' + str(result.message))
            candidate = result.x
            diagnostics['optimality'] = 'local_numerical' if lower > 0 else 'convex_numerical'
        acceleration = np.zeros((count, 3))
        acceleration[:, components] = candidate.reshape(count, dimension) * scale
        times = np.linspace(inputs.time_s, inputs.terminal_time_s, count + 1)
        positions, velocities = [inputs.position.copy()], [inputs.velocity.copy()]
        for step, command in zip(np.diff(times), acceleration):
            total = inputs.known_acceleration + command
            positions.append(positions[-1] + step * velocities[-1] + 0.5 * step**2 * total)
            velocities.append(velocities[-1] + step * total)
        plan = {'time_s': times, 'position_m': np.asarray(positions), 'velocity_m_s': np.asarray(velocities),
                'acceleration_m_s2': acceleration}
        diagnostics['postcheck'] = verify_plan(inputs, plan)
        check = diagnostics['postcheck']
        check_time()
        if not check['passed']:
            if solver == 'lcvx' and diagnostics['relaxation_used']:
                failed = {key for key, passed in check['checks'].items() if not passed}
                if failed == {'thrust_min_violation_n'}:
                    return failure('relaxation_gap', 'relaxed_plan_below_original_thrust_floor')
            return failure('numerical_error', 'independent_postcheck_failed')
        if solver == 'lcvx' and not unconstrained_feasible:
            diagnostics['optimality'] = 'convex_optimum_original_constraints_verified'
        return GuidanceOutput(acceleration[0].copy(), inputs.time_s,
                              min(inputs.time_s + inputs.command_interval_s, times[1]), 'valid',
                              perf_counter() - started, diagnostics, plan=plan, solver_status=solver_status)
    except _TimeLimit:
        return failure('timeout', 'compute_budget_exceeded')
    except Exception as error:
        return failure('numerical_error', type(error).__name__ + ':' + str(error))


class PDGPlanner:
    """Replan at guidance ticks, keep checked plans briefly, and report fallback reasons."""

    def __init__(self, time_budget_s=None, faults=(), solver='slsqp'):
        if solver not in ('slsqp', 'lcvx'):
            raise ValueError('unknown PDG solver: ' + str(solver))
        self.solver = solver
        self.budget_s = SPECIFICATION['guidance_call_budget_ms'] / 1000 if time_budget_s is None else time_budget_s
        self.max_age_s = SPECIFICATION['flight_pdg']['max_plan_age_s']
        if (not math.isfinite(self.budget_s) or self.budget_s < 0
                or not math.isfinite(self.max_age_s) or self.max_age_s <= 0):
            raise ValueError('invalid PDG time budget or maximum plan age')
        for fault in faults:
            if (fault['kind'] not in ('failure', 'delay', 'invalid_plan')
                    or not 0 <= fault['start_s'] < fault['end_s']
                    or not math.isfinite(fault['end_s'])
                    or not math.isfinite(fault.get('delay_s', 0.0)) or fault.get('delay_s', 0.0) < 0):
                raise ValueError('invalid PDG fault injection')
        self.faults = faults
        self.plan = None
        self.created_s = None
        self.start_s = None
        self.last_status = 'timeout'
        self.last_reason = 'no_plan'
        self.events = []
        self.plans = []

    def _attempt(self, inputs):
        from time import sleep

        started = perf_counter()
        relative_time = inputs.time_s - self.start_s
        fault = next((f for f in self.faults if f['start_s'] <= relative_time < f['end_s']), None)
        accepted = False
        diagnostic = {}
        reported_time = None
        try:
            if fault and fault['kind'] == 'failure':
                raise RuntimeError('injected_solver_failure')
            result = solve_pdg(inputs, time_budget_s=self.budget_s, solver=self.solver)
            if fault and fault['kind'] == 'delay':
                sleep(fault['delay_s'])
            if fault and fault['kind'] == 'invalid_plan':
                result = GuidanceOutput(np.full(3, np.nan), inputs.time_s, inputs.time_s, 'valid',
                                        result.compute_time_s, {}, plan=None, solver_status='injected_invalid_plan')
            self.last_status = result.status
            self.last_reason = result.diagnostics.get('reason', result.solver_status)
            diagnostic = result.diagnostics
            reported_time = result.compute_time_s
            if not math.isfinite(reported_time) or reported_time < 0:
                reported_time = None
                raise ValueError('invalid_reported_compute_time')
            if result.status == 'valid':
                if (result.acceleration is None or np.shape(result.acceleration) != (3,)
                        or not np.all(np.isfinite(result.acceleration)) or result.plan is None):
                    self.last_status, self.last_reason = 'numerical_error', 'invalid_solver_output'
                else:
                    checked = verify_plan(inputs, result.plan)
                    if not checked['passed']:
                        self.last_status, self.last_reason = 'numerical_error', 'flight_postcheck_failed'
                    else:
                        accepted = True
            if max(perf_counter() - started, reported_time) > self.budget_s:
                accepted = False
                self.last_status, self.last_reason = 'timeout', 'flight_compute_budget_exceeded'
            if accepted:
                self.plan = {key: np.array(value, copy=True) for key, value in result.plan.items()}
                self.created_s = inputs.time_s
                self.last_reason = None
                self.plans.append({'time_s': inputs.time_s, 'plan': self.plan})
        except Exception as error:
            accepted = False
            self.last_status, self.last_reason = 'numerical_error', type(error).__name__ + ':' + str(error)
        self.events.append({'time_s': inputs.time_s, 'status': self.last_status, 'reason': self.last_reason,
                            'accepted': accepted, 'compute_time_s': perf_counter() - started,
                            'reported_compute_time_s': reported_time,
                            'injected_fault': None if fault is None else fault['kind'],
                            'position_enu_m': inputs.position.tolist(), 'velocity_enu_m_s': inputs.velocity.tolist(),
                            'mass_kg': inputs.mass_kg, 'terminal_time_s': inputs.terminal_time_s,
                            'diagnostics': diagnostic})

    def command(self, inputs, replan):
        started = perf_counter()
        if self.start_s is None:
            self.start_s = inputs.time_s
        if inputs.time_s < inputs.terminal_time_s and (not self.events or replan):
            self._attempt(inputs)
        reason = self.last_reason
        acceleration = None
        source = 'zemzev_fallback'
        age = None if self.created_s is None else inputs.time_s - self.created_s
        if inputs.time_s >= inputs.terminal_time_s:
            reason = 'deadline_expired'
        elif self.plan is None:
            reason = reason or 'no_plan'
        elif age < 0 or age > self.max_age_s:
            reason = 'plan_age_exceeded'
        else:
            times = self.plan['time_s']
            index = np.searchsorted(times, inputs.time_s, side='right') - 1
            if abs(times[-1] - inputs.terminal_time_s) > 1e-9:
                reason = 'deadline_changed'
            elif not 0 <= index < len(times) - 1:
                reason = 'plan_expired'
            elif inputs.time_s + inputs.command_interval_s > times[-1] + 1e-9:
                reason = 'plan_expires_before_next_control'
            else:
                candidate = self.plan['acceleration_m_s2'][index]
                if candidate.shape != (3,) or not np.all(np.isfinite(candidate)):
                    reason = 'invalid_plan_vector'
                else:
                    acceleration = candidate.copy()
                    source = 'pdg_plan' if self.last_status == 'valid' else 'pdg_previous_plan'
        status = 'valid' if acceleration is not None else self.last_status
        if acceleration is None and status == 'valid':
            status = 'timeout' if reason in ('deadline_expired', 'plan_expired', 'plan_age_exceeded',
                                             'plan_expires_before_next_control') else 'numerical_error'
        valid_until = inputs.time_s
        if acceleration is not None:
            valid_until = inputs.time_s + inputs.command_interval_s
        return GuidanceOutput(acceleration, inputs.time_s, valid_until,
                              status, perf_counter() - started,
                              {'source': source, 'reason': reason, 'plan_age_s': age,
                               'latest_solver_status': self.last_status})
