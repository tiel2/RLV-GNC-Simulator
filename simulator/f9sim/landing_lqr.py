"""Fixed discrete LQR for the center-engine landing axes."""

import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

from .landing_control_model import LandingAxisModel, moment_positive_gimbal
from .params import DATA


DEFAULT_LQR_PROFILE = Path(DATA) / "project4/landing_lqr.json"


def design_lqr(model, q_diagonal, r):
    q = np.asarray(q_diagonal, dtype=float)
    if q.shape != (3,) or not np.all(np.isfinite(q)) or np.any(q <= 0.0) or not (math.isfinite(r) and r > 0.0):
        raise ValueError("LQR weights must be three positive state weights and a positive input weight")
    a, b = model.discrete_matrices()
    cost = solve_discrete_are(a, b, np.diag(q), np.array([[r]]))
    gain = np.linalg.solve(r + b.T @ cost @ b, b.T @ cost @ a)
    poles = np.linalg.eigvals(a - b @ gain)
    if np.any(np.abs(poles) >= 1.0):
        raise ValueError("LQR gain does not stabilize the discrete model")
    return gain[0], poles


class LandingLQR:
    def __init__(self, profile):
        if profile["schema_version"] != 1:
            raise ValueError("unsupported landing LQR profile schema")
        self.model = LandingAxisModel(**profile["operating_point"])
        self.gain = np.asarray(profile["gain"], dtype=float)
        expected, _ = design_lqr(self.model, profile["q_diagonal"], profile["r"])
        if self.gain.shape != expected.shape or not np.allclose(self.gain, expected, rtol=1e-9, atol=1e-12):
            raise ValueError("saved LQR gain does not match the model and weights")
        self.profile = profile

    @classmethod
    def load(cls, path=None):
        return cls(json.loads(Path(path or DEFAULT_LQR_PROFILE).read_text(encoding="utf-8")))

    def gimbal_command(self, angle_error, rate_error, actual_gimbal_yz):
        """Return moment-positive pitch and yaw commands in radians."""
        state = np.vstack((angle_error, rate_error, moment_positive_gimbal(actual_gimbal_yz)))
        return -self.gain @ state
