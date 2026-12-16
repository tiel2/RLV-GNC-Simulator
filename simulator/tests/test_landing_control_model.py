"""Shared landing state, gimbal mapping, and exact held-command update."""

import json
import math
from pathlib import Path
import unittest

import numpy as np

from f9sim.frames import quat_exp, quat_mul, quat_to_dcm
from f9sim.landing_control_model import (LandingAxisModel, moment_positive_gimbal, transverse_moment,
                                        transverse_tracking_error)


MODEL_PATH = Path(__file__).resolve().parents[1] / "data/project4/landing_axis_model.json"


class TestLandingControlModel(unittest.TestCase):
    def test_exact_hold_matches_integrated_servo_response(self):
        model = LandingAxisModel(0.02, 766000.0, 6.3e6, 14.2, 0.05)
        A_d, B_d = model.discrete_matrices()
        initial = np.array([0.003, 0.01, -0.007])
        command = 0.008
        dt, tau = model.sample_period_s, model.gimbal_tau_s
        gain = model.thrust_n * model.tvc_arm_m / model.transverse_inertia_kg_m2
        decay = math.exp(-dt / tau)
        error = initial[2] - command
        expected = [initial[0] + initial[1] * dt + gain * (0.5 * command * dt**2
                    + error * tau * (dt - tau * (1.0 - decay))),
                    initial[1] + gain * (command * dt + error * tau * (1.0 - decay)),
                    command + error * decay]
        np.testing.assert_allclose(A_d @ initial + B_d[:, 0] * command, expected, rtol=1e-13)

    def test_signed_gimbal_axes_map_to_body_pitch_and_yaw_moments(self):
        physical_gimbal = [0.02, -0.01]
        pitch_yaw = moment_positive_gimbal(physical_gimbal)
        np.testing.assert_array_equal(pitch_yaw, [-0.01, -0.02])
        np.testing.assert_allclose(transverse_moment(pitch_yaw, 766000.0, 14.2), [-108772, -217544])

    def test_reference_rate_comes_from_previous_tick_in_the_same_body_frame(self):
        dt = 0.02
        q_previous = quat_exp(np.array([0.1, 0.3, -0.2]))
        reference_rate = np.array([0.0, 0.1, -0.2])
        q_ref = quat_mul(q_previous, quat_exp(reference_rate * dt))
        tilt_error = np.array([0.0, 0.03, 0.02])
        q_actual = quat_mul(q_ref, quat_exp(tilt_error))
        actual = quat_to_dcm(q_actual).T @ quat_to_dcm(q_ref) @ reference_rate
        requested_rate_error = np.array([0.0, 0.012, -0.007])
        angle, rate = transverse_tracking_error(q_actual, actual + requested_rate_error, q_ref, -q_previous, dt)
        np.testing.assert_allclose(angle, tilt_error[1:], atol=1e-14)
        np.testing.assert_allclose(rate, requested_rate_error[1:], atol=1e-14)
        _, first_rate = transverse_tracking_error(q_actual, actual, q_ref, None, dt)
        np.testing.assert_allclose(first_rate, actual[1:], atol=1e-14)

    def test_saved_model_matches_runtime_matrices_and_has_full_control_rank(self):
        record = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        model = LandingAxisModel(**record["operating_point"])
        A_d, B_d = model.discrete_matrices()
        np.testing.assert_allclose(A_d, record["discrete"]["A"], atol=1e-14)
        np.testing.assert_allclose(B_d, record["discrete"]["B"], atol=1e-14)
        self.assertEqual(np.linalg.matrix_rank(np.column_stack((B_d, A_d @ B_d, A_d @ A_d @ B_d))), 3)
        validation = record["initial_response"]
        for axis in ("pitch", "yaw"):
            response = validation["axes"][axis]
            np.testing.assert_allclose(response["linear"], B_d[:, 0] * validation["gimbal_step_rad"])
            self.assertTrue(np.all(np.asarray(response["six_dof"]) > 0.0))
