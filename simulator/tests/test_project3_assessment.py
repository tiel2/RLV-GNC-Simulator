"""Common terminal and landing verdicts for the Project 3 comparison."""
import unittest

from analysis.project3 import PROBLEM, TARGET_SINK_M_S, evaluate_terminal


class TestTerminalAssessment(unittest.TestCase):
    def test_inclusive_bounds_and_separate_timing_verdict(self):
        limits = PROBLEM["terminal_limits"]
        r = [limits["horizontal_position_m"], 0.0, -limits["vertical_position_m"]]
        v = [limits["horizontal_velocity_m_s"], 0.0, -TARGET_SINK_M_S - limits["vertical_velocity_m_s"]]
        budget = PROBLEM["guidance_call_budget_ms"] / 1000
        self.assertTrue(evaluate_terminal(r, v, budget)["pass"])
        late = evaluate_terminal(r, v, budget + 0.001)
        self.assertTrue(late["terminal_pass"])
        self.assertFalse(late["pass"])
        r[1] = 1.0
        self.assertFalse(evaluate_terminal(r, v, budget)["checks"]["horizontal_position_m"])

    def test_contact_and_settling_are_independent(self):
        contact = {"tilt_deg": 1.0, "rate_deg": 1.0, "mp_td": 2000.0,
                   "outcome": "landed", "landing": "hard"}
        v = [0.0, 0.0, -TARGET_SINK_M_S]
        score = evaluate_terminal([0.0] * 3, v, 0.001, contact)
        self.assertTrue(score["terminal_pass"])
        self.assertFalse(score["pass"])
        contact["landing"] = "nominal"
        self.assertTrue(evaluate_terminal([0.0] * 3, v, 0.001, contact)["pass"])
        contact["mp_td"] = 0.0
        self.assertFalse(evaluate_terminal([0.0] * 3, v, 0.001, contact)["checks"]["fuel_reserve"])

    def test_missing_contact_fails_without_fabricating_measurements(self):
        score = evaluate_terminal(None, None, None, {"outcome": "timeout", "landing": "timeout"})
        self.assertEqual(score["errors"], {})
        self.assertFalse(score["terminal_pass"])
        self.assertFalse(score["pass"])
