"""MPC constraints, deadline rejection, and the simulator's LQR fallback."""

import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from f9sim.flight import LANDING
from f9sim.landing_mpc import CONSTRAINT_TOL, LandingMPC
from f9sim.sim import Config, Simulation


REFERENCE = Path(__file__).resolve().parents[1] / "data/project4/saocom1a_pdg_seed0.json"


class TestLandingMPC(unittest.TestCase):
    def setUp(self):
        self.profile = dict(LandingMPC.load().profile, budget_s=0.015)
        self.mpc = LandingMPC(self.profile)
        self.angle_limit = math.radians(5.0)
        self.rate_limit = math.radians(7.5)

    def command(self, state):
        return self.mpc.command(state, [0.0, 0.0], [0.006, -0.005], self.angle_limit, self.rate_limit)

    def test_nominal_aerodynamic_disturbance_drives_counter_command(self):
        command, diag = self.command(np.zeros((2, 3)))
        self.assertEqual(diag["status"], "Solved")
        self.assertFalse(diag["fallback"])
        self.assertLess(command[0], 0.0)
        self.assertGreater(command[1], 0.0)

    def test_solver_respects_predicted_angle_and_continuous_start_rate(self):
        command, diag = self.command([[0.25, 0.0, 0.0], [-0.25, 0.0, self.angle_limit - 0.003]])
        self.assertFalse(diag["fallback"])
        self.assertTrue(diag["predicted_angle_limit_active"])
        self.assertTrue(diag["predicted_rate_limit_active"])
        tau = self.mpc.model.gimbal_tau_s
        np.testing.assert_allclose(command, [-tau * self.rate_limit, self.angle_limit], atol=1e-7)
        self.assertLessEqual(diag["predicted_peak_angle_rad"], self.angle_limit + CONSTRAINT_TOL)
        self.assertLessEqual(diag["predicted_peak_rate_rad_s"], self.rate_limit + CONSTRAINT_TOL / tau)

    def test_infeasible_and_late_solutions_are_rejected(self):
        command, diag = self.command([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        self.assertIsNone(command)
        self.assertEqual(diag["status"], "PrimalInfeasible")
        with patch("f9sim.landing_mpc.perf_counter", side_effect=[0.0, 0.001, 0.002, 0.018]):
            command, diag = self.command(np.zeros((2, 3)))
        self.assertIsNone(command)
        self.assertEqual(diag["status"], "Solved")
        self.assertTrue(diag["over_budget"])
        self.assertEqual(diag["rejection_reason"], "time_budget")

    def test_simulation_applies_physical_mpc_and_falls_back_to_lqr_on_rejection(self):
        for accepted in (True, False):
            with self.subTest(accepted=accepted):
                cfg = Config(guidance="frozen", landing_reference=REFERENCE, landing_controller="mpc",
                             record_landing_control=True, align=False, perfect_nav=True,
                             flex=False, slosh=False, t_max=0.005)
                sim = Simulation("saocom1a", cfg)
                sim.body.eff.stacked = False
                sim.body.eff.config = "booster"
                sim.fm._switch(0.0, LANDING)
                sim.cluster.engines[0].level = 0.8
                nav, mass = sim._nav_state(sim.x)
                aux = sim.body.evaluate(0.0, sim.x, True)[1]
                thrust = sim._air_data_estimate(0.0, nav, aux["levels"])["thrust"]
                cg = sim.mm_fsw.lookup(mass, False, False, sim.body.gas_mass(sim.x))[2]
                aero = np.array([0.0, 80.0, -70.0])
                moment = np.array([42.0, 0.0, 0.0])
                error = np.array([0.0, 0.02, -0.01])
                command = np.array([0.001, -0.002]) if accepted else None
                diag = {"status": "Solved" if accepted else "PrimalInfeasible", "fallback": not accepted,
                        "wall_s": 0.0}
                if accepted:
                    diag["gimbal_command_pitch_yaw_rad"] = command.tolist()
                with patch.object(sim.landing_mpc, "command", return_value=(command, diag)) as solve, \
                        patch.object(sim.ctl, "moment", return_value=(moment.copy(), error)), \
                        patch.object(sim, "_aero_moment_estimate", return_value=aero):
                    row, = sim.run().landing_control_log

                gain = thrust * (cg - sim.cluster.x_g)
                np.testing.assert_allclose(solve.call_args.args[2], aero[1:] / gain)
                self.assertEqual(row["active_controller"], "mpc" if accepted else "lqr")
                self.assertEqual(row["mpc"]["fallback"], not accepted)
                self.assertGreater(row["control_cycle_wall_s"], 0.0)
                self.assertEqual(row["moment_command_body_nm"][0], 42.0)
                if accepted:
                    np.testing.assert_allclose(row["moment_command_body_nm"][1:], gain * command)
                    np.testing.assert_allclose(row["mpc"]["allocated_gimbal_pitch_yaw_rad"], command)
                else:
                    lqr = sim.landing_lqr.gimbal_command(error[1:], nav["w"][1:], [0.0, 0.0])
                    np.testing.assert_allclose(row["moment_command_body_nm"][1:], gain * lqr - aero[1:])
