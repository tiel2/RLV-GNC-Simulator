"""Feedback sign and integration at ignition and cutoff."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from f9sim.flight import LANDING
from f9sim.landing_lqr import LandingLQR, design_lqr
from f9sim.sim import Config, Simulation


REFERENCE = Path(__file__).resolve().parents[1] / "data/project4/saocom1a_pdg_seed0.json"


class TestLandingLQR(unittest.TestCase):
    def test_selected_gains_are_stable_and_restore_both_signs(self):
        controller = LandingLQR.load()
        gain, poles = design_lqr(controller.model, controller.profile["q_diagonal"], controller.profile["r"])
        np.testing.assert_allclose(controller.gain, gain)
        self.assertTrue(np.all(np.abs(poles) < 1.0))
        for sign in (-1.0, 1.0):
            angles = sign * np.array([0.02, -0.01])
            u = controller.gimbal_command(angles, [0.0, 0.0], [0.0, 0.0])
            self.assertTrue(np.all(u * angles < 0.0))

    def test_only_central_engine_powered_pitch_and_yaw_use_lqr(self):
        baseline = np.array([80.0, 20.0, -40.0])
        angles = np.array([0.0, 0.02, -0.01])
        aero = np.array([0.0, 70.0, -90.0])
        for status in ("powered", "ignition", "cutoff"):
            with self.subTest(status=status):
                cfg = Config(guidance="frozen", landing_reference=REFERENCE, landing_controller="lqr",
                             record_landing_control=True, align=False, perfect_nav=True,
                             flex=False, slosh=False, t_max=0.005)
                sim = Simulation("saocom1a", cfg)
                sim.body.eff.stacked = False
                sim.body.eff.config = "booster"
                t_mode = -sim.fm.landing_reference.cutoff_s if status == "cutoff" else 0.0
                sim.fm._switch(t_mode, LANDING)
                sim.cluster.engines[0].level = 0.0 if status == "ignition" else 0.8
                nav, mass = sim._nav_state(sim.x)
                aux = sim.body.evaluate(0.0, sim.x, True)[1]
                thrust = sim._air_data_estimate(0.0, nav, aux["levels"])["thrust"]
                xcg = sim.mm_fsw.lookup(mass, False, False, sim.body.gas_mass(sim.x))[2]
                with patch.object(sim.ctl, "moment", return_value=(baseline.copy(), angles)), \
                        patch.object(sim, "_aero_moment_estimate", return_value=aero):
                    row, = sim.run().landing_control_log

                expected = baseline.copy()
                if status == "powered":
                    command = sim.landing_lqr.gimbal_command(angles[1:], nav["w"][1:], [0.0, 0.0])
                    expected[1:] = thrust * (xcg - sim.cluster.x_g) * command - aero[1:]
                self.assertEqual(row["active_controller"], "lqr" if status == "powered" else "baseline")
                np.testing.assert_allclose(row["moment_command_body_nm"], expected, atol=1e-12)
