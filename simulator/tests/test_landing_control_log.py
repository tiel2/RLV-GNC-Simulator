"""Control-tick telemetry and partial TVC rate limiting through first contact."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from f9sim.flight import LANDING
from f9sim.sim import Config, Simulation


REFERENCE = Path(__file__).resolve().parents[1] / "data/project4/saocom1a_pdg_seed0.json"


class TestLandingControlLog(unittest.TestCase):
    def set_up_landing(self, t_max):
        sim = Simulation("saocom1a", Config(guidance="frozen", landing_reference=REFERENCE,
                                          record_landing_control=True, align=False, perfect_nav=True,
                                          slosh=False, flex=False, t_max=t_max))
        sim.fm._switch(0.0, LANDING)
        sim.body.eff.stacked = False
        sim.body.eff.config = "booster"
        return sim

    def test_gimbal_telemetry_same_tick_and_partial_rate_limiting(self):
        sim = self.set_up_landing(t_max=0.012)
        sim.legs.deployed = True
        cluster = sim.cluster
        rate, tau = cluster.gimbal_rate, cluster.tau_gimbal
        start_gimbal = [cluster.gimbal_max - rate * (tau + 0.012), -rate * (tau + 0.006)]
        center = cluster.engines[0]
        center.gimbal[:] = start_gimbal
        center.level = 0.8
        center.on = True
        start_state = sim.x.copy()
        _, aux = sim.body.evaluate(0.0, start_state, True)
        force_body, _, _ = cluster.forces(aux["p"], aux["xcg"])
        expected_force = np.asarray(aux["C"]) @ force_body

        moment = np.array([0.0, 0.0, -1e9])

        def contact(t, x, dt):
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), t >= 0.01, 0.0

        with patch.object(sim, "_contact", side_effect=contact), \
                patch.object(sim.ctl, "moment", return_value=(moment, np.zeros(3))):
            result = sim.run()

        row, = result.landing_control_log
        self.assertEqual(row["time_s"], 0.0)
        self.assertEqual(row["interval_end_s"], result.contact_t)
        self.assertAlmostEqual(row["interval_end_s"], 0.01)
        self.assertEqual(row["attitude_truth_quat"], start_state[6:10])
        self.assertEqual(row["attitude_estimate_quat"], start_state[6:10])
        self.assertEqual(row["body_rate_truth_rad_s"], start_state[10:13])
        self.assertEqual(row["moment_command_body_nm"], moment.tolist())
        self.assertEqual(row["engines_commanded"], "one")
        self.assertEqual(row["center_engine_level"], 0.8)
        np.testing.assert_allclose(row["reference_axis_eci"], sim.fm.landing_reference.axis_eci[0])
        np.testing.assert_allclose(row["engine_force_eci_n"], expected_force, rtol=1e-12)
        self.assertIsNotNone(row["thrust_direction_error_rad"])
        self.assertEqual(row["gimbal_actual_rad"], start_gimbal)
        self.assertGreater(row["gimbal_request_rad"][0], cluster.gimbal_max)
        self.assertEqual(row["gimbal_command_rad"], [cluster.gimbal_max, 0.0])
        self.assertEqual(row["gimbal_angle_limited"], [True, False])
        self.assertEqual(row["gimbal_rate_limited"], [True, True])
        np.testing.assert_allclose(row["gimbal_rate_limited_s"], [0.01, 0.006], atol=1e-12)
        self.assertEqual(json.loads(json.dumps(row, allow_nan=False)), row)

    def test_zero_engine_force_has_no_thrust_direction_error(self):
        sim = self.set_up_landing(t_max=0.005)
        row, = sim.run().landing_control_log
        self.assertEqual(row["engine_force_eci_n"], [0.0, 0.0, 0.0])
        self.assertIsNone(row["thrust_direction_error_rad"])
        self.assertIsNotNone(row["body_axis_error_rad"])
        self.assertAlmostEqual(row["interval_end_s"], 0.005)
