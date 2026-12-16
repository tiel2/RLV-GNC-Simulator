"""Linear MPC for the two center-engine landing axes."""

import json
import math
from pathlib import Path
from time import perf_counter

import clarabel
import numpy as np
from scipy import sparse
from scipy.linalg import solve_discrete_are

from .landing_control_model import LandingAxisModel
from .params import DATA


DEFAULT_MPC_PROFILE = Path(DATA) / "project4/landing_mpc.json"
CONSTRAINT_TOL = 1e-7  # rad


class LandingMPC:
    """Predict held physical gimbal commands with a condensed two-axis QP."""

    def __init__(self, profile):
        if profile["schema_version"] != 1:
            raise ValueError("unsupported landing MPC profile schema")
        self.model = LandingAxisModel(**profile["operating_point"])
        self.profile = profile
        n = profile["horizon_steps"]
        q = np.asarray(profile["q_diagonal"], dtype=float)
        r, s = profile["r"], profile["delta_r"]
        self.budget_s = profile["budget_s"]
        if (type(n) is not int or n < 1 or q.shape != (3,) or np.any(q <= 0)
                or not np.all(np.isfinite(q)) or not math.isfinite(r) or r <= 0
                or not math.isfinite(s) or s < 0 or not math.isfinite(self.budget_s)
                or not 0 < self.budget_s < self.model.sample_period_s):
            raise ValueError("invalid MPC horizon, weights, or time budget")
        self.n = n
        a, b = self.model.discrete_matrices()
        # Advance a constant equivalent aerodynamic gimbal offset as a bias in the plant.
        aerodynamic_bias = (a - np.eye(3))[:, 2] + b[:, 0]
        self.state_prediction = np.empty((n, 3, 3))
        self.bias_prediction = np.empty((n, 3))
        self.command_prediction = np.zeros((n, 3, n))
        phi, bias = np.eye(3), np.zeros(3)
        for step in range(n):
            phi = a @ phi
            bias = a @ bias + aerodynamic_bias
            self.state_prediction[step] = phi
            self.bias_prediction[step] = bias
            if step:
                self.command_prediction[step] = a @ self.command_prediction[step - 1]
            self.command_prediction[step, :, step] = b[:, 0]

        identity = np.eye(n)
        difference = identity - np.eye(n, k=-1)
        costs = np.repeat(np.diag(q)[None], n, axis=0)
        costs[-1] = solve_discrete_are(a, b, np.diag(q), np.array([[r]]))
        weighted = (costs @ self.command_prediction).reshape(3 * n, n)
        self.state_cost_map = weighted.T
        self.previous_input_cost = s * difference[0]
        hessian = self.command_prediction.reshape(3 * n, n).T @ weighted + r * identity + s * difference.T @ difference
        gimbal = self.command_prediction[:, 2, :]
        previous_gimbal = np.vstack((np.zeros(n), gimbal[:-1]))
        rate = identity - previous_gimbal
        inequalities = np.vstack((identity, -identity, gimbal, -gimbal, rate, -rate))
        p = sparse.block_diag((sparse.csc_matrix(np.triu(2.0 * hessian)),) * 2, format="csc")
        g = sparse.block_diag((sparse.csc_matrix(inequalities),) * 2, format="csc")
        options = clarabel.DefaultSettings()
        options.verbose = False
        options.max_threads = 1
        options.time_limit = self.budget_s
        options.presolve_enable = False
        self.solver = clarabel.DefaultSolver(p, np.zeros(2 * n), g, np.ones(12 * n),
                                             [clarabel.NonnegativeConeT(12 * n)], options)

    @classmethod
    def load(cls, path=None):
        return cls(json.loads(Path(path or DEFAULT_MPC_PROFILE).read_text(encoding="utf-8")))

    def command(self, state, previous, aero_gimbal, angle_limit, rate_limit):
        """Return physical [pitch, yaw] gimbal or None, with decision diagnostics."""
        started = perf_counter()
        diag = {"status": "Unsolved", "budget_s": self.budget_s, "solver_wall_s": 0.0,
                "prediction_available": False}
        command = None
        state, previous, aero_gimbal = (np.asarray(value, dtype=float) for value in (state, previous, aero_gimbal))
        reason = None
        if not (state.shape == (2, 3) and previous.shape == aero_gimbal.shape == (2,)
                and np.all(np.isfinite(state)) and np.all(np.isfinite(previous)) and np.all(np.isfinite(aero_gimbal))
                and math.isfinite(angle_limit) and angle_limit > 0 and math.isfinite(rate_limit) and rate_limit > 0):
            reason = "invalid_input"
        else:
            affine = state @ self.state_prediction.transpose(0, 2, 1)
            affine = affine.transpose(1, 0, 2) + aero_gimbal[:, None, None] * self.bias_prediction
            gradient = 2.0 * (affine.reshape(2, -1) @ self.state_cost_map.T
                              - previous[:, None] * self.previous_input_cost)
            start_gimbal = np.column_stack((state[:, 2], affine[:, :-1, 2]))
            gap = self.model.gimbal_tau_s * rate_limit
            bounds = np.full((2, self.n), angle_limit)
            rhs = np.concatenate((bounds, bounds, bounds - affine[:, :, 2], bounds + affine[:, :, 2],
                                  gap + start_gimbal, gap - start_gimbal), axis=1)
            try:
                self.solver.update(q=gradient.ravel(), b=rhs.ravel())
                solver_started = perf_counter()
                solution = self.solver.solve()
                diag["solver_wall_s"] = perf_counter() - solver_started
                diag["status"] = str(solution.status)
                if solution.status == clarabel.SolverStatus.Solved:
                    inputs = np.asarray(solution.x).reshape(2, self.n)
                    prediction = affine + np.einsum("kij,aj->aki", self.command_prediction, inputs)
                    starts = np.column_stack((state[:, 2], prediction[:, :-1, 2]))
                    max_angle = float(max(np.abs(inputs).max(), np.abs(prediction[:, :, 2]).max()))
                    max_gap = float(np.abs(inputs - starts).max())
                    if np.all(np.isfinite(prediction)) and math.isfinite(max_angle) and math.isfinite(max_gap):
                        diag.update(prediction_available=True, predicted_peak_angle_rad=max_angle,
                                    predicted_peak_rate_rad_s=max_gap / self.model.gimbal_tau_s,
                                    predicted_angle_limit_active=bool(max_angle >= angle_limit - CONSTRAINT_TOL),
                                    predicted_rate_limit_active=bool(max_gap >= gap - CONSTRAINT_TOL))
                        if max_angle <= angle_limit + CONSTRAINT_TOL and max_gap <= gap + CONSTRAINT_TOL:
                            command = np.clip(inputs[:, 0], np.maximum(-angle_limit, state[:, 2] - gap),
                                              np.minimum(angle_limit, state[:, 2] + gap))
                    if command is None:
                        reason = "invalid_prediction"
                else:
                    reason = "solver_status"
            except (RuntimeError, ValueError, ArithmeticError):
                diag["status"] = "SolverError"
                reason = "solver_error"
        elapsed = perf_counter() - started
        diag["wall_s"] = elapsed
        diag["over_budget"] = diag["status"] == "MaxTime" or elapsed > self.budget_s
        if diag["over_budget"]:
            command, reason = None, "time_budget"
        diag.update(fallback=command is None, rejection_reason=reason)
        if command is not None:
            diag["gimbal_command_pitch_yaw_rad"] = command.tolist()
        return command, diag
