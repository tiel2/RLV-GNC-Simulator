"""Landing verdict regression checks with prescribed post-contact motion."""
import math
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from f9sim.flight import Command, LANDING
from f9sim.montecarlo import statistics
from f9sim.sim import Config, Simulation


class TestLandingVerdict(unittest.TestCase):
    def run_contact(self, speed, t_max=6.1, tilt=0.0):
        sim = Simulation("saocom1a", Config(align=False, slosh=False, flex=False,
                                           navigation=False, perfect_nav=True,
                                           log_rate=10.0, t_max=t_max))
        sim.body.eff.stacked = False
        sim.body.eff.config = "booster"
        sim.legs.deployed = True
        sim.fm.mode = LANDING
        command = Command()
        command.q_cmd = np.array(sim.x[6:10])
        _, aux = sim.body.evaluate(0.0, sim.x, True)
        # The launch-mount gate is irrelevant for this prescribed contact case.
        aux["thrust"] = 2.0 * aux["m"] * 9.80665

        def prescribed_step(t, x, dt):
            end = list(x)
            velocity = np.cross([0, 0, sim.earth.omega], end[:3])
            velocity[0] += speed(t + dt)
            end[3:6] = velocity.tolist()
            return end, (aux, aux, aux, aux)

        contact = ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), True, -0.001)
        with patch.object(sim.body, "step", side_effect=prescribed_step), \
                patch.object(sim, "_contact", return_value=contact), \
                patch.object(sim, "_tilt", return_value=tilt), \
                patch.object(sim.fm, "update", return_value=command):
            return sim.run()

    def test_moving_stage_times_out_as_unsettled(self):
        result = self.run_contact(lambda t: 0.1)
        self.assertEqual(result.outcome, "unsettled")
        self.assertEqual(result.summary()["landing"], "unsettled")
        self.assertGreater(result.t[-1] - result.contact_t, 6.0)

    def test_resting_stage_lands_after_continuous_dwell(self):
        result = self.run_contact(lambda t: 0.0)
        self.assertEqual(result.outcome, "landed")
        self.assertGreater(result.t[-1] - result.contact_t, 0.5)
        self.assertLess(result.t[-1] - result.contact_t, 0.52)

    def test_interrupted_rest_resets_dwell(self):
        result = self.run_contact(lambda t: 0.1 if 0.3 <= t < 0.4 else 0.0)
        self.assertEqual(result.outcome, "landed")
        self.assertGreaterEqual(result.t[-1], 0.89)
        self.assertLess(result.t[-1], 0.92)

    def test_tipping_still_takes_precedence(self):
        result = self.run_contact(lambda t: 0.0, tilt=math.radians(31.0))
        self.assertEqual(result.outcome, "tipped")
        self.assertEqual(result.summary()["landing"], "tipped")

    def test_run_horizon_before_settling_is_timeout(self):
        result = self.run_contact(lambda t: 0.0, t_max=0.2)
        self.assertEqual(result.outcome, "timeout")
        self.assertEqual(result.summary()["landing"], "timeout")

    def test_contact_statistics_include_unsettled_cases(self):
        result = statistics([{"outcome": "landed", "miss": 1.0},
                             {"outcome": "unsettled", "miss": 9.0},
                             {"outcome": "timeout", "miss": 100.0}], "miss")
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["mean"], 5.0)


if __name__ == "__main__":
    unittest.main()
