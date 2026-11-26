"""Independent nozzle-wrench, allocation and exhaust-flux checks."""
import unittest

import numpy as np

from test_physics import NoGravity, R0, build, state
from f9sim.control import Allocator
from f9sim.params import P
from f9sim.propulsion import RCS
from f9sim.sim import Config
from f9sim.vehicle import Geometry


class TestRcsNozzles(unittest.TestCase):
    def setUp(self):
        P.reset_overrides()
        self.rcs = RCS(Geometry(), "legacy20")

    def test_layout_is_tangential_and_records_assumptions(self):
        layout = self.rcs.layout()
        positions = np.array(layout["positions"])
        directions = np.array(layout["directions"])
        self.assertEqual(positions.shape, (20, 3))
        self.assertEqual(len(set(layout["names"])), 20)
        np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0)
        np.testing.assert_allclose(np.sum(positions[:, 1:] * directions[:, 1:], axis=1), 0.0)
        self.assertIn("assumed", layout["assumption"])

    def test_shared_pairs_have_eight_distinct_nozzles(self):
        layout = RCS(Geometry(), "paired8").layout()
        geometry = list(zip(layout["positions"], layout["directions"]))
        self.assertEqual(len(geometry), 8)
        self.assertEqual(len(set(geometry)), 8)
        positions = np.array(layout["positions"]).reshape(4, 2, 3)
        directions = np.array(layout["directions"]).reshape(4, 2, 3)
        np.testing.assert_array_equal(positions[:, 0], positions[:, 1])
        np.testing.assert_array_equal(directions[:, 0], -directions[:, 1])

    def test_default_and_recorded_layouts(self):
        self.assertEqual(Config().rcs_layout, "legacy20")
        self.assertEqual(RCS(Geometry()).layout_name, "legacy20")
        self.assertEqual(Config.from_recorded_flight({}).rcs_layout, "legacy20")
        self.assertEqual(Config.from_recorded_flight({"rcs_layout": "paired8"}).rcs_layout, "paired8")

    def test_shared_pairs_produce_feasible_mixed_moments_without_extra_roll_flow(self):
        rcs = RCS(Geometry(), "paired8")
        for arm in (20.0, -3.0):
            for sign in (1, -1):
                with self.subTest(arm=arm, sign=sign):
                    cg = rcs.x - arm
                    demand = np.array(rcs.limits(cg)) * sign * [0.25, -0.4, 0.3]
                    rcs.cmd = tuple(demand)
                    thrusts = np.array(rcs.thrusts(cg))
                    self.assertTrue(np.all((thrusts >= 0) & (thrusts <= rcs.F)))
                    self.assertTrue(np.all(np.count_nonzero(thrusts.reshape(4, 2), axis=1) <= 1))
                    force, moment = rcs.forces(cg, thrusts)
                    np.testing.assert_allclose(moment, demand, atol=1e-9)
                    np.testing.assert_allclose(force, [0, demand[2] / arm, -demand[1] / arm])
                    lateral_thrust = (abs(demand[1]) + abs(demand[2])) / abs(arm)
                    self.assertAlmostEqual(rcs.gas_flow(cg, thrusts), lateral_thrust / (rcs.isp * rcs.g0))

    def test_shared_pairs_reserve_only_remaining_authority_for_roll(self):
        rcs = RCS(Geometry(), "paired8")
        cg = rcs.x - 10.0
        roll, pitch, yaw = rcs.limits(cg)
        rcs.cmd = (roll, -0.6 * pitch, 0.8 * yaw)
        _, moment = rcs.forces(cg)
        np.testing.assert_allclose(moment, [0.3 * roll, -0.6 * pitch, 0.8 * yaw])
        rcs.cmd = (0.0, -pitch, yaw)
        np.testing.assert_array_equal(rcs.thrusts(rcs.x), 0.0)

    def test_signed_moments_and_translation_follow_geometry(self):
        for cg in (self.rcs.x - 20.0, self.rcs.x + 3.0):
            for sign in (1, -1):
                with self.subTest(cg=cg, sign=sign):
                    self.rcs.cmd = (sign * 1000.0, -sign * 2000.0, sign * 3000.0)
                    thrusts = np.array(self.rcs.thrusts(cg))
                    vectors = thrusts[:, None] * self.rcs.directions
                    levers = np.array(self.rcs.positions) - [cg, 0, 0]
                    force, moment = self.rcs.forces(cg, thrusts)
                    np.testing.assert_allclose(force, vectors.sum(axis=0))
                    np.testing.assert_allclose(moment, np.cross(levers, vectors).sum(axis=0))
                    np.testing.assert_allclose(moment, self.rcs.cmd, atol=1e-9)
                    arm = self.rcs.x - cg
                    np.testing.assert_allclose(force, [0, self.rcs.cmd[2] / arm, -self.rcs.cmd[1] / arm])
                    expected_flow = (abs(self.rcs.cmd[0]) / self.rcs.r
                                     + (abs(self.rcs.cmd[1]) + abs(self.rcs.cmd[2])) / abs(arm))
                    self.assertAlmostEqual(self.rcs.gas_flow(cg), expected_flow / (self.rcs.isp * self.rcs.g0))

    def test_saturation_and_zero_arm_have_finite_authority(self):
        cg = self.rcs.x - 10.0
        limits = np.array(self.rcs.limits(cg))
        self.rcs.cmd = 10 * limits * [1, -1, 1]
        thrusts = np.array(self.rcs.thrusts(cg))
        self.assertTrue(np.all((thrusts >= 0.0) & (thrusts <= self.rcs.F)))
        np.testing.assert_allclose(self.rcs.forces(cg)[1], limits * [1, -1, 1])
        self.rcs.cmd = (0.0, 1000.0, -1000.0)
        np.testing.assert_array_equal(self.rcs.thrusts(self.rcs.x), 0.0)
        self.assertEqual(self.rcs.gas_flow(self.rcs.x), 0.0)

    def test_allocator_reaches_requested_moment_with_nozzle_forces(self):
        body = build(earth=NoGravity())
        allocator = Allocator(body.cluster, body.rcs, body.aero, body.mm.geom)
        allocator.rcs_enabled = True
        cg = body.mm.lookup(20000.0, False)[2]
        demand = (1000.0, -2000.0, 3000.0)
        allocator.allocate(demand, 0.0, cg, 0.0, 0.0, False, 1.0)
        np.testing.assert_allclose(body.rcs.forces(cg)[1], demand, atol=1e-9)

    def test_exhaust_flux_uses_each_firing_nozzle_position(self):
        cg, rates = self.rcs.x - 12.0, np.array([0.1, -0.2, 0.3])
        self.rcs.cmd = (1000.0, 2000.0, -3000.0)
        thrusts = np.array(self.rcs.thrusts(cg))
        levers = np.array(self.rcs.positions) - [cg, 0, 0]
        flow = thrusts / (self.rcs.isp * self.rcs.g0)
        expected = np.sum(flow[:, None] * np.cross(levers, np.cross(rates, levers)), axis=0)
        np.testing.assert_allclose(self.rcs.angular_flux(cg, rates, thrusts), expected, atol=1e-12)

    def test_partial_gas_burn_logs_the_delivered_nozzle_wrench(self):
        body = build(earth=NoGravity())
        body.eff.stacked = False
        body.rcs.cmd = (1000.0, -2000.0, 3000.0)
        x = state(R0, (0.0, 0.0, 0.0))
        x[26] = 0.001
        end, stages = body.step(0.0, x, 0.02)
        self.assertEqual(end[26], 0.0)
        for sample in stages:
            thrusts = np.array(sample["rcs_thrust_n"])
            force = thrusts[:, None] * body.rcs.directions
            levers = np.array(body.rcs.positions) - [sample["xcg"], 0, 0]
            np.testing.assert_allclose(sample["rcs"], np.cross(levers, force).sum(axis=0))
            np.testing.assert_allclose(sample["F_b"], force.sum(axis=0))
            self.assertAlmostEqual(sample["rcs_mdot"], thrusts.sum() / (body.rcs.isp * body.rcs.g0))
        _, empty = body.evaluate(0.02, end, True)
        np.testing.assert_array_equal(empty["rcs_thrust_n"], 0.0)


if __name__ == "__main__":
    unittest.main()
