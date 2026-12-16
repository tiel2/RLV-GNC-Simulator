"""Small-angle pitch/yaw model for center-engine landing control."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import expm

from .control import attitude_error
from .frames import quat_to_dcm


@dataclass(frozen=True)
class LandingAxisModel:
    """One transverse axis with state [angle error, rate error, actual gimbal].

    The input is the held moment-positive gimbal command in radians. Thrust,
    inertia, and lever arm are held at the selected operating point.
    """

    sample_period_s: float
    thrust_n: float
    transverse_inertia_kg_m2: float
    tvc_arm_m: float
    gimbal_tau_s: float

    def __post_init__(self):
        values = (self.sample_period_s, self.thrust_n, self.transverse_inertia_kg_m2,
                  self.tvc_arm_m, self.gimbal_tau_s)
        if not all(math.isfinite(value) and value > 0.0 for value in values):
            raise ValueError("landing model parameters must be positive and finite")

    def continuous_matrices(self):
        acceleration_gain = self.thrust_n * self.tvc_arm_m / self.transverse_inertia_kg_m2
        servo_pole = 1.0 / self.gimbal_tau_s
        return (np.array([[0.0, 1.0, 0.0], [0.0, 0.0, acceleration_gain], [0.0, 0.0, -servo_pole]]),
                np.array([[0.0], [0.0], [servo_pole]]))

    def discrete_matrices(self):
        """Exact zero-order hold discretization of the linear model."""
        A, B = self.continuous_matrices()
        block = np.zeros((4, 4))
        block[:3, :3], block[:3, 3:] = A, B
        step = expm(block * self.sample_period_s)
        return step[:3, :3], step[:3, 3:]


def moment_positive_gimbal(gimbal_yz_rad):
    """Map the center-engine [g_y, g_z] telemetry to [pitch, yaw]."""
    g_y, g_z = gimbal_yz_rad
    return np.array([g_z, -g_y])


def transverse_moment(gimbal_pitch_yaw_rad, thrust_n, tvc_arm_m):
    """Map moment-positive commands to the allocator's body [M_y, M_z] in N m."""
    return thrust_n * tvc_arm_m * np.asarray(gimbal_pitch_yaw_rad)


def transverse_tracking_error(q, body_rate, q_ref, q_ref_previous, dt):
    """Pitch/yaw attitude and rate errors from the current and previous reference ticks."""
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("control interval must be positive and finite")
    angle_error = attitude_error(q, q_ref)
    reference_rate_body = np.zeros(3)
    if q_ref_previous is not None:
        # The shortest increment's axis is the same in both reference body frames.
        reference_rate = attitude_error(q_ref, q_ref_previous) / dt
        reference_rate_body = quat_to_dcm(q).T @ (quat_to_dcm(q_ref) @ reference_rate)
    rate_error = np.asarray(body_rate) - reference_rate_body
    return angle_error[1:], rate_error[1:]
