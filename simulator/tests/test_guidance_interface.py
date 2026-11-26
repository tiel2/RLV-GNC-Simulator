"""Target-frame signs, force units and estimated-state isolation."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from f9sim.earth import Earth, enu_axes, site_ecef
from f9sim.frames import quat_to_dcm
from f9sim.guidance import GuidanceInput, landing_state, solve_zem_zev, zem_zev
from f9sim.sim import Config, Simulation


class TestGuidanceInterface(unittest.TestCase):
    def test_rotating_target_with_height_and_deck_motion(self):
        earth, time = Earth(), 450.0
        target = site_ecef(34.6329, -120.6155, 50.0)
        axes = enu_axes(math.radians(34.6329), math.radians(-120.6155))
        position_e = target + axes.T @ [100.0, -60.0, 1000.0]
        velocity_e = axes.T @ [-1.0, 2.0, -50.0]
        position_i = earth.ecef_to_eci_vec(time, position_e)
        velocity_i = earth.ecef_to_eci_vec(time, velocity_e + np.cross([0, 0, earth.omega], position_e))
        p, v = landing_state(earth, time, position_i, velocity_i, target, axes, 2.0, 0.3)
        np.testing.assert_allclose(p, [100, -60, 998], atol=2e-9)
        np.testing.assert_allclose(v, [-1, 2, -50.3], atol=1e-10)
        stationary = earth.ecef_to_eci_vec(time, np.cross([0, 0, earth.omega], target))
        p, v = landing_state(earth, time, earth.ecef_to_eci_vec(time, target), stationary, target, axes)
        np.testing.assert_allclose(p, 0, atol=2e-9)
        np.testing.assert_allclose(v, 0, atol=1e-10)

    def test_common_request_matches_analytic_command_and_force_limits(self):
        inputs = GuidanceInput(450, 475, 35000, [100, -60, 1000], [-1, 2, -50],
                               [0, 0, 0], [0, 0, -1.5], [0, 0, -9.80665],
                               0, 700000, math.radians(25), 0.02)
        result = solve_zem_zev(inputs)
        reference = zem_zev(inputs.position, inputs.velocity, inputs.target_position,
                            inputs.target_velocity, inputs.known_acceleration, 25, 0, 20, math.radians(25))
        np.testing.assert_allclose(result.acceleration, reference.acceleration)
        self.assertEqual(result.status, 'valid')
        self.assertEqual(result.valid_until_s, 450.02)
        self.assertLessEqual(np.linalg.norm(result.acceleration) * inputs.mass_kg, inputs.thrust_max_n)
        inputs.time_s = 476
        expired = solve_zem_zev(inputs)
        self.assertTrue(expired.diagnostics['deadline_expired'])
        self.assertEqual(expired.diagnostics['time_to_go_s'], 0.05)
        with self.assertRaises(ValueError):
            GuidanceInput(0, 25, 0, [0]*3, [0]*3, [0]*3, [0]*3, [0]*3, 0, 1, 0, 0.02)

    def test_navigation_filter_and_onboard_lever_arm_supply_guidance(self):
        sim = Simulation('saocom1a', Config(align=False, flex=False, slosh=False))
        sim.align()
        sim.geom.x_imu += 10.0
        estimated_position = np.array([1.0, 2.0, 3.0])
        estimated_velocity = np.array([4.0, 5.0, 6.0])
        with patch.object(sim.nav, 'point', return_value=(estimated_position, estimated_velocity)) as point:
            nav, propellant = sim._nav_state(sim.x)
        np.testing.assert_array_equal(nav['r'], estimated_position)
        np.testing.assert_array_equal(nav['v'], estimated_velocity)
        xcg = sim.mm_fsw.lookup(propellant, sim.body.eff.stacked, sim.body.eff.slosh,
                               sim.body.gas_mass(sim.x))[2]
        np.testing.assert_allclose(point.call_args.args[0], [xcg - sim.mm_fsw.geom.x_imu, 0, 0])

    def test_command_attitude_maps_body_axis_to_inertial_thrust(self):
        sim = Simulation('saocom1a', Config(align=False, flex=False, slosh=False))
        time = 450.0
        direction = np.array([0.1, -0.2, 1.0])
        direction /= np.linalg.norm(direction)
        inertial = sim.earth.eci_to_ecef(time).T @ sim.fm.target_enu.T @ direction
        q = sim.fm._q_axis(inertial, np.array([0.0, 1.0, 0.0]))
        np.testing.assert_allclose(quat_to_dcm(q)[:, 0], inertial, atol=1e-12)
