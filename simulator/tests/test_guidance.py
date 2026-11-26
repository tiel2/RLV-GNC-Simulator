"""Analytical boundary conditions, saturation and navigation-only integration."""
import math
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from f9sim.guidance import estimate_time_to_go, zem_zev
from f9sim.sim import Config, Simulation


class TestZemZev(unittest.TestCase):
    def test_matches_independent_affine_control_boundary_solution(self):
        r, v = np.array([100.0, -60.0, 1000.0]), np.array([-1.0, 2.0, -50.0])
        rf, vf = np.zeros(3), np.array([0.0, 0.0, -1.5])
        g, tf = np.array([0.0, 0.0, -9.80665]), 25.0
        matrix = np.array([[tf ** 2 / 2, tf ** 3 / 6], [tf, tf ** 2 / 2]])
        a, b = np.linalg.solve(matrix, np.array([rf - r - tf * v - g * tf ** 2 / 2,
                                                vf - v - g * tf]))
        for t in (0.0, 10.0, 24.0):
            position = r + v * t + (g + a) * t ** 2 / 2 + b * t ** 3 / 6
            velocity = v + (g + a) * t + b * t ** 2 / 2
            command = zem_zev(position, velocity, rf, vf, g, tf - t)
            np.testing.assert_allclose(command.acceleration, a + b * t, atol=1e-9)
            self.assertFalse(command.saturated)
        np.testing.assert_allclose(r + v * tf + (g + a) * tf ** 2 / 2 + b * tf ** 3 / 6,
                                   rf, atol=1e-10)

    def test_fixed_deadline_closed_loop_meets_terminal_conditions(self):
        g, target_v, tf = np.array([0.0, 0.0, -9.80665]), np.array([0.0, 0.0, -1.5]), 25.0

        def rhs(t, x):
            cmd = zem_zev(x[:3], x[3:], np.zeros(3), target_v, g, tf - t)
            return np.r_[x[3:], g + cmd.acceleration]

        final_step = 0.001
        result = solve_ivp(rhs, (0.0, tf - final_step), [100, -60, 1000, -1, 2, -50],
                           rtol=1e-9, atol=1e-10, max_step=0.05)
        self.assertTrue(result.success)
        x = result.y[:, -1]
        final_accel = rhs(tf - final_step, x)[3:]
        position = x[:3] + final_step * x[3:] + 0.5 * final_step ** 2 * final_accel
        velocity = x[3:] + final_step * final_accel
        np.testing.assert_allclose(position, 0.0, atol=1e-5)
        np.testing.assert_allclose(velocity, target_v, atol=1e-4)

    def test_gravity_compensation_gives_hover_acceleration(self):
        command = zem_zev(np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3),
                          [0, 0, -9.81], 10.0)
        np.testing.assert_allclose(command.acceleration, [0, 0, 9.81], atol=1e-12)

    def test_magnitude_and_tilt_limits(self):
        for target in ([10000, -20000, 5000], [0, 0, -5000], [0, 0, 0]):
            command = zem_zev(np.zeros(3), np.zeros(3), target, np.zeros(3),
                              np.zeros(3), 1.0, 5.0, 20.0, math.radians(25.0))
            magnitude = np.linalg.norm(command.acceleration)
            self.assertGreaterEqual(magnitude, 5.0 - 1e-10)
            self.assertLessEqual(magnitude, 20.0 + 1e-10)
            self.assertGreaterEqual(command.acceleration[2] / magnitude, math.cos(math.radians(25)) - 1e-10)
            self.assertTrue(command.saturated)

    def test_invalid_inputs_fail_explicitly(self):
        for tgo in (0.0, -1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                zem_zev([0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], tgo)
        with self.assertRaises(ValueError):
            zem_zev([math.nan, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], 1.0)
        with self.assertRaises(ValueError):
            zem_zev([0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], 1.0, 20.0, 10.0)

    def test_time_to_go_estimate_and_bounds(self):
        self.assertAlmostEqual(estimate_time_to_go(1000.0, 50.0, 1.5), 2000 / 51.5)
        self.assertEqual(estimate_time_to_go(0.0, 0.0, 0.0), 0.05)
        self.assertEqual(estimate_time_to_go(1e6, 0.0, 0.0), 120.0)

    def test_landing_guidance_responds_to_navigation_state(self):
        sim = Simulation("saocom1a", Config(align=False, flex=False, slosh=False, guidance="zemzev"))
        fm = sim.fm
        fm.mode = "landing_burn"
        time, mass = 450.0, 35000.0
        position_e = fm.target_ecef + fm.target_enu.T @ [20.0, -10.0, 1000.0]
        velocity_e = fm.target_enu.T @ [0.0, 0.0, -50.0]
        r = np.array(sim.earth.ecef_to_eci_vec(time, position_e))
        v = np.array(sim.earth.ecef_to_eci_vec(time, velocity_e + np.cross([0, 0, sim.earth.omega], position_e)))
        # Only explicit estimated-state arguments enter the FlightManager.
        y_body = np.array([0.0, 1.0, 0.0])
        fm._landing(time, r, v, mass, y_body, True)
        before = np.array(fm.diag["guidance_zem"])
        shift = np.array(sim.earth.ecef_to_eci_vec(time, fm.target_enu.T @ [10.0, 0.0, 0.0]))
        fm._landing(time, r + shift, v, mass, y_body, True)
        self.assertLess(fm.diag["guidance_zem"][0], before[0] - 9.9)
        self.assertGreater(fm.diag["guidance_time_s"], 0.0)
        remaining = fm.diag["t_go"]
        fm._landing(time + 1.0, r, v, mass, y_body, True)
        self.assertAlmostEqual(fm.diag["t_go"], remaining - 1.0)

    def test_terminal_capture_blend_and_single_engine_force_limit(self):
        sim = Simulation("saocom1a", Config(align=False, flex=False, slosh=False, guidance="zemzev"))
        fm = sim.fm
        fm.mode = "landing_burn"
        time, mass = 450.0, 35000.0
        height = fm.mm.lookup(mass - fm.mm.m_dry, False)[2] - fm.x_pad + 1.0
        position_e = fm.target_ecef + fm.target_enu.T @ [0.0, 0.0, height]
        velocity_e = fm.target_enu.T @ [0.0, 0.0, -1.5]
        r = np.array(sim.earth.ecef_to_eci_vec(time, position_e))
        v = np.array(sim.earth.ecef_to_eci_vec(time, velocity_e + np.cross([0, 0, sim.earth.omega], position_e)))
        _, throttle = fm._landing(time, r, v, mass, np.array([0.0, 1.0, 0.0]), True)
        self.assertEqual(fm.diag["guidance_zemzev_weight"], 0.0)
        np.testing.assert_array_equal(fm.diag["guidance_accel"][:2], 0.0)
        self.assertGreaterEqual(throttle, fm.cl.throttle_min - 1e-10)
        self.assertLessEqual(throttle, fm.cl.throttle_max + 1e-10)


if __name__ == "__main__":
    unittest.main()
