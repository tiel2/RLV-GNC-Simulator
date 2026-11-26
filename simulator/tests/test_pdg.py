"""PDG boundary conditions, active physical bounds and failure isolation."""
import math
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from f9sim.guidance import GuidanceInput
from f9sim.pdg import solve_pdg, verify_plan


def nominal():
    return GuidanceInput(450.0, 450.0 + 2000 / 51.5, 35000.0,
                         [100, -60, 1000], [-1, 2, -50], [0, 0, 0], [0, 0, -1.5],
                         [0, 0, -9.80665], 0, 1050000, math.radians(25), 0.02)


def upper_active():
    return replace(nominal(), time_s=0.0, terminal_time_s=10.0,
                   position=[0, 0, 300], velocity=[0, 0, -20], thrust_max_n=700000)


class TestPdg(unittest.TestCase):
    def test_nominal_grid_converges_to_continuous_minimum_effort(self):
        q = nominal()
        duration = q.terminal_time_s - q.time_s
        boundary = np.array([q.target_position-q.position-duration*q.velocity-0.5*duration**2*q.known_acceleration,
                             q.target_velocity-q.velocity-duration*q.known_acceleration])
        a, b = np.linalg.solve([[duration**2/2, duration**3/6], [duration, duration**2/2]], boundary)
        exact_cost = duration*(a@a) + duration**2*(a@b) + duration**3*(b@b)/3
        previous_gap = math.inf
        for count in (20, 40, 80, 160):
            with self.subTest(count=count):
                result = solve_pdg(q, num_intervals=count, time_budget_s=2)
                self.assertEqual(result.status, 'valid')
                check = result.diagnostics['postcheck']
                self.assertTrue(check['passed'])
                gap = check['control_effort_m2_s3'] - exact_cost
                self.assertGreaterEqual(gap, -1e-8)
                self.assertLess(gap, previous_gap)
                previous_gap = gap
                self.assertEqual(result.diagnostics['optimality'], 'global_equality_minimum')
                self.assertEqual(result.valid_until_s, q.time_s + q.command_interval_s)

    def test_active_upper_bound_and_zero_thrust_direction(self):
        q = upper_active()
        result = solve_pdg(q, num_intervals=20, time_budget_s=2)
        self.assertEqual(result.status, 'valid')
        self.assertAlmostEqual(result.diagnostics['postcheck']['thrust_max_n'], q.thrust_max_n, places=3)
        self.assertLess(result.diagnostics['postcheck']['thrust_min_n'], 1e-6)
        self.assertTrue(verify_plan(q, result.plan)['passed'])

    def test_positive_lower_bound_with_lateral_thrust(self):
        q = replace(nominal(), time_s=0, terminal_time_s=10, position=[0, 0, 10], velocity=[0, 0, 0],
                    target_position=[0, 0, 10], target_velocity=[0, 0, 0], known_acceleration=[0, 0, -9.5],
                    thrust_min_n=350000, thrust_max_n=700000)
        result = solve_pdg(q, num_intervals=20, time_budget_s=2)
        self.assertEqual(result.status, 'valid')
        self.assertEqual(result.diagnostics['optimality'], 'local_numerical')
        thrust = q.mass_kg * np.linalg.norm(result.plan['acceleration_m_s2'], axis=1)
        np.testing.assert_allclose(thrust, q.thrust_min_n, atol=1.0)
        self.assertGreater(np.max(np.abs(result.plan['acceleration_m_s2'][:, 0])), 1.0)
        self.assertAlmostEqual(result.diagnostics['postcheck']['control_effort_m2_s3'], 1000, places=5)

    def test_conic_solver_respects_the_original_upper_bound(self):
        request = upper_active()
        original = solve_pdg(request, num_intervals=20, time_budget_s=2)
        conic = solve_pdg(request, num_intervals=20, time_budget_s=2, solver='lcvx')
        self.assertEqual(conic.solver_status, 'Solved')
        self.assertTrue(verify_plan(request, conic.plan)['passed'])
        self.assertAlmostEqual(original.diagnostics['postcheck']['control_effort_m2_s3'],
                               conic.diagnostics['postcheck']['control_effort_m2_s3'], places=4)

    def test_relaxed_floor_cannot_be_issued_as_a_verified_command(self):
        request = replace(nominal(), time_s=0, terminal_time_s=10, position=[0, 0, 10],
                          velocity=[0, 0, 0], target_position=[0, 0, 10], target_velocity=[0, 0, 0],
                          known_acceleration=[0, 0, -9.5], thrust_min_n=350000, thrust_max_n=700000)
        result = solve_pdg(request, solver='lcvx', num_intervals=20, time_budget_s=2)
        self.assertEqual(result.status, 'relaxation_gap')
        self.assertIsNone(result.plan)
        self.assertIsNone(result.acceleration)
        self.assertAlmostEqual(result.diagnostics['postcheck']['thrust_min_violation_n'], 17500, places=2)

    def test_upright_case_and_infeasibility_certificates(self):
        q = replace(upper_active(), tilt_max_rad=0.0)
        self.assertEqual(solve_pdg(q, num_intervals=20, time_budget_s=2).status, 'valid')
        impossible = (replace(nominal(), terminal_time_s=451),
                      replace(nominal(), thrust_min_n=700000),
                      replace(q, target_position=[10, 0, 0]))
        for request in impossible:
            result = solve_pdg(request, time_budget_s=2)
            self.assertEqual(result.status, 'infeasible')
            self.assertIsNone(result.acceleration)
            self.assertIsNone(result.plan)

    def test_time_iteration_and_numeric_failures(self):
        requests = ((replace(nominal(), terminal_time_s=449), {}, 'timeout'),
                    (nominal(), {'time_budget_s': 0}, 'timeout'),
                    (upper_active(), {'max_iterations': 1, 'time_budget_s': 2}, 'iteration_limit'))
        for request, options, status in requests:
            result = solve_pdg(request, num_intervals=20, **options)
            self.assertEqual(result.status, status)
            self.assertIsNone(result.acceleration)
            self.assertIsNone(result.plan)
            if status == 'iteration_limit':
                self.assertEqual(result.diagnostics['optimality'], 'not_established')
        with patch('f9sim.pdg.minimize', side_effect=RuntimeError('injected solver failure')):
            result = solve_pdg(upper_active(), num_intervals=20, time_budget_s=2)
        self.assertEqual(result.status, 'numerical_error')

    def test_success_status_cannot_bypass_independent_propagation(self):
        fake = SimpleNamespace(success=True, x=np.zeros(60), nit=1, status=0, message='injected success')
        with patch('f9sim.pdg.minimize', return_value=fake):
            result = solve_pdg(upper_active(), num_intervals=20, time_budget_s=2)
        self.assertEqual(result.status, 'numerical_error')
        self.assertEqual(result.diagnostics['reason'], 'independent_postcheck_failed')
        self.assertIsNone(result.plan)
        plan = solve_pdg(nominal(), num_intervals=20, time_budget_s=2).plan
        plan['position_m'][-1, 0] += 10.0
        self.assertFalse(verify_plan(nominal(), plan)['passed'])
        plan['time_s'][-1] -= 0.1
        self.assertFalse(verify_plan(nominal(), plan)['passed'])
        self.assertFalse(verify_plan(nominal(), {})['passed'])
