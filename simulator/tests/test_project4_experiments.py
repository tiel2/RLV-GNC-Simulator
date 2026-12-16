"""Landing-only perturbations and comparison on a common powered interval."""

import math
import unittest
from unittest.mock import patch

import numpy as np

from analysis.project4 import DEFAULT_CASES, experiment_settings
from analysis.project4_metrics import compare_runs, tracking_metrics
from f9sim.flight import AERO, LANDING, TOUCHDOWN, Command
from f9sim.sim import Simulation


def tick(start, end, body, thrust=None, angle=(False, False), rate=(0.0, 0.0), engines="one"):
    return {
        "time_s": start, "landing_elapsed_s": start, "interval_end_s": end,
        "engines_commanded": engines, "body_axis_error_rad": math.radians(body),
        "thrust_direction_error_rad": None if thrust is None else math.radians(thrust),
        "gimbal_actual_rad": [0.01, -0.02], "gimbal_command_rad": [0.01, -0.02],
        "gimbal_servo_tau_s": 0.05, "gimbal_rate_limit_rad_s": 0.25,
        "gimbal_angle_limited": angle, "gimbal_rate_limited_s": rate,
    }


def comparison_input(case, ticks, contact_s=None):
    return ({"case": case, "controller": "baseline", "comparison_sha256": "shared",
             "reference_sha256": "reference", "reference_schedule": {"ignition_s": 0.0, "cutoff_s": 0.04}},
            {"ticks": ticks, "outcome": "landed", "contact_s": contact_s, "landing_entry_state": {"state": [0]}})


class TestProject4Metrics(unittest.TestCase):
    def test_time_weights_and_overlapping_limiter_intervals(self):
        ticks = [tick(0.0, 0.02, 1.0, angle=(True, True), rate=(0.008, 0.014)),
                 tick(0.02, 0.04, 3.0, thrust=4.0, rate=(0.01, 0.005))]
        metrics = tracking_metrics(ticks, 0.01, 0.035)
        self.assertAlmostEqual(metrics["scored_duration_s"], 0.025)
        self.assertAlmostEqual(metrics["body_axis"]["rms_deg"], math.sqrt(5.8))
        self.assertAlmostEqual(metrics["body_axis"]["max_deg"], 3.0)
        self.assertAlmostEqual(metrics["thrust_direction"]["rms_deg"], 4.0)
        self.assertAlmostEqual(metrics["thrust_direction"]["observed_s"], 0.015)
        self.assertAlmostEqual(metrics["max_actual_gimbal_deg"], math.degrees(0.02))
        self.assertAlmostEqual(metrics["saturation"]["angle"]["seconds"], 0.010)
        self.assertAlmostEqual(metrics["saturation"]["rate"]["seconds"], 0.014)
        self.assertAlmostEqual(metrics["saturation"]["any"]["fraction"], 0.8)

    def test_partial_gimbal_interval_uses_the_realized_endpoint(self):
        row = tick(0.0, 0.02, 1.0, rate=(0.02, 0.0))
        row["gimbal_actual_rad"] = [0.0, 0.0]
        row["gimbal_command_rad"] = [0.05, 0.0]
        metrics = tracking_metrics([row], 0.0, 0.01)
        self.assertAlmostEqual(metrics["max_actual_gimbal_deg"], math.degrees(0.0025))

    def test_contact_and_early_cutoff_bound_common_window(self):
        nominal = comparison_input("nominal", [tick(0.0, 0.02, 1.0), tick(0.02, 0.04, 5.0),
                                               tick(0.04, 0.05, 10.0, engines="none")])
        contact = comparison_input("tvc_rate_limit", [tick(0.0, 0.02, 2.0), tick(0.02, 0.035, 4.0)], 0.035)
        cutoff = comparison_input("inertia_mismatch", [tick(0.0, 0.02, 3.0),
                                                        tick(0.02, 0.04, 9.0, engines="none")])
        scored = compare_runs([nominal, contact, cutoff])
        self.assertEqual(scored["common_window_s"], [0.0, 0.02])
        self.assertEqual([row["actual_end"]["reason"] for row in scored["runs"]],
                         ["engine_cutoff", "first_contact", "engine_cutoff"])
        self.assertEqual([row["actual_end"]["early"] for row in scored["runs"]], [False, True, True])
        np.testing.assert_allclose([row["metrics"]["body_axis"]["rms_deg"] for row in scored["runs"]], [1, 2, 3])

    def test_missing_landing_leaves_no_common_score(self):
        nominal = comparison_input("nominal", [tick(0.0, 0.02, 1.0)])
        missing = comparison_input("tvc_rate_limit", [])
        missing[1]["landing_entry_state"] = None
        scored = compare_runs([nominal, missing])
        self.assertEqual(scored["common_window_s"], [0.0, 0.0])
        self.assertIsNone(scored["runs"][0]["metrics"]["body_axis"]["rms_deg"])
        self.assertEqual(scored["runs"][1]["actual_end"]["reason"], "no_landing_samples")


class TestProject4LandingCases(unittest.TestCase):
    def test_perturbations_only_change_the_intended_landing_models(self):
        entry = None
        identity = None
        for case, rate, scale in (("nominal", 15.0, 1.0), ("tvc_rate_limit", 7.5, 1.0),
                                  ("inertia_mismatch", 15.0, 1.2)):
            with self.subTest(case=case):
                settings, cfg = experiment_settings(DEFAULT_CASES, case)
                cfg.t_max = 0.035
                cfg.align, cfg.perfect_nav = False, True
                sim = Simulation(settings["mission"], cfg, seed=settings["seed"])
                sim.body.eff.stacked = False
                sim.body.eff.config = "booster"
                sim.legs.deployed = True
                sim.fm.legs_deployed = True
                sim.fm._switch(0.0, AERO)
                original_update, original_step = sim.fm.update, sim.body.step
                observed = {}

                def force_landing_entry(t, nav, m_est, guidance_due):
                    if t == 0.0:
                        command = Command()
                        command.q_cmd = nav["q"]
                        return command
                    if sim.fm.mode == AERO:
                        sim.fm._switch(t, LANDING)
                    return original_update(t, nav, m_est, guidance_due)

                def verify_plant(t, state, dt):
                    aux = sim.body.evaluate(t, state, True)[1]
                    observed[sim.fm.mode] = (math.degrees(sim.cluster.gimbal_rate),
                                             aux["I"][1] / aux["nominal_transverse_inertia"])
                    return original_step(t, state, dt)

                def contact(t, x, dt):
                    return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), t >= 0.03, 0.0

                with patch.object(sim.fm, "update", side_effect=force_landing_entry), \
                        patch.object(sim.body, "step", side_effect=verify_plant), \
                        patch.object(sim, "_contact", side_effect=contact):
                    result = sim.run()

                np.testing.assert_allclose(observed[AERO], (15.0, 1.0))
                np.testing.assert_allclose(observed[LANDING], (rate, scale))
                np.testing.assert_allclose(observed[TOUCHDOWN], (15.0, 1.0))
                row, = result.landing_control_log
                self.assertAlmostEqual(math.degrees(row["onboard_gimbal_rate_limit_rad_s"]), rate)
                self.assertAlmostEqual(row["truth_transverse_inertia_kg_m2"] / row["estimated_transverse_inertia_kg_m2"], scale)
                if entry is None:
                    entry, identity = result.landing_entry_state, settings["comparison_sha256"]
                self.assertEqual(result.landing_entry_state, entry)
                self.assertEqual(settings["comparison_sha256"], identity)
