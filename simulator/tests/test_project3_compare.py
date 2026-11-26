"""Comparison preserves held-input integrals and unsuccessful solver rows."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from f9sim.guidance import GuidanceInput, GuidanceOutput
from f9sim.pdg import solve_pdg
from analysis.project3_compare import history_metrics, run_case, run_comparison


class TestProject3Comparison(unittest.TestCase):
    def request(self):
        return GuidanceInput(0, 3, 10, [0, 0, 10], [0, 0, -1], [0, 0, 0],
                             [0, 0, -1.5], [0, 0, -9.8], 0, 30, 0.5, 0.05)

    def test_held_cost_and_active_duration_use_interval_lengths(self):
        metrics = history_metrics(np.array([0., 1., 3.]), np.array([[0., 0., 2.], [0., 0., 3.]]),
                                  self.request(), held=True)
        self.assertEqual(metrics['control_effort_m2_s3'], 22.0)
        self.assertEqual(metrics['upper_bound_time_s'], 2.0)
        self.assertEqual(metrics['thrust_max_violation_n'], 0.0)

    def test_no_plan_keeps_null_performance_and_status(self):
        failed = GuidanceOutput(None, 0, 0, 'infeasible', 0.001, {}, solver_status='certificate')
        with TemporaryDirectory() as output, patch('analysis.project3_compare.solve_pdg', return_value=failed):
            (Path(output) / 'unreachable_pdg.npz').write_bytes(b'previous run')
            row, history = run_case('unreachable', 'pdg', self.request(), Path(output))
            self.assertIsNone(history)
            self.assertIsNone(row['control_effort_m2_s3'])
            self.assertIsNone(row['position_error_m'])
            self.assertEqual(row['guidance_status'], 'infeasible')
            self.assertEqual(row['solver_status'], 'certificate')
            self.assertFalse(row['pass'])
            self.assertEqual(list(Path(output).iterdir()), [])

    def test_common_cases_export_success_miss_and_infeasible(self):
        def offline_solver(inputs, *, solver):
            return solve_pdg(inputs, time_budget_s=2.0, solver=solver)

        with TemporaryDirectory() as output, redirect_stdout(io.StringIO()), \
                patch('analysis.project3_compare.solve_pdg', side_effect=offline_solver):
            report = run_comparison(output)
            records = {(r['case'], r['algorithm']): r for r in report['records']}
            self.assertEqual(len(records), 6)
            self.assertTrue(records['nominal', 'zemzev']['terminal_pass'])
            self.assertTrue(records['nominal', 'pdg']['terminal_pass'])
            self.assertFalse(records['upper_active', 'zemzev']['terminal_pass'])
            self.assertTrue(records['upper_active', 'pdg']['terminal_pass'])
            self.assertEqual(records['unreachable', 'pdg']['guidance_status'], 'infeasible')
            with (Path(output) / 'comparison.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 6)
            stored = json.loads((Path(output) / 'comparison.json').read_text())
            for row in stored['records']:
                if 'history_file' in row:
                    with np.load(Path(output) / row['history_file']) as history:
                        self.assertEqual(history['t'][-1], row['deadline_s'])
                        self.assertAlmostEqual(np.linalg.norm(history['x'][-1, :3]), row['position_error_m'])
