"""Project 3 analytical translational guidance in a local ENU frame.

Classical ZEM/ZEV with locally constant known acceleration and gains 6, 2.
Reference, section 3.1 of https://arxiv.org/abs/2003.02182 .
The caller supplies navigation estimates and an onboard environment model.
"""
from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np


@dataclass
class GuidanceInput:
    """Onboard snapshot in target ENU, with CG position and deck-relative velocity."""
    time_s: float
    terminal_time_s: float
    mass_kg: float
    position: np.ndarray
    velocity: np.ndarray
    target_position: np.ndarray
    target_velocity: np.ndarray
    known_acceleration: np.ndarray
    thrust_min_n: float
    thrust_max_n: float
    tilt_max_rad: float
    command_interval_s: float
    time_to_go_floor_s: float = 0.05

    def __post_init__(self):
        for name in ("position", "velocity", "target_position", "target_velocity", "known_acceleration"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                raise ValueError(name + " must be a finite ENU three-vector")
            setattr(self, name, value)
        scalars = (self.time_s, self.terminal_time_s, self.mass_kg, self.thrust_min_n,
                   self.thrust_max_n, self.tilt_max_rad, self.command_interval_s, self.time_to_go_floor_s)
        if not all(math.isfinite(value) for value in scalars):
            raise ValueError("guidance scalars must be finite")
        if (self.mass_kg <= 0 or self.command_interval_s <= 0 or self.time_to_go_floor_s <= 0
                or not 0 <= self.thrust_min_n <= self.thrust_max_n
                or not 0 <= self.tilt_max_rad <= math.pi / 2):
            raise ValueError("invalid mass, command interval or guidance limits")


@dataclass
class GuidanceOutput:
    """ENU thrust acceleration, valid on [time_s, valid_until_s)."""
    acceleration: np.ndarray | None
    time_s: float
    valid_until_s: float
    status: str
    compute_time_s: float
    diagnostics: dict
    plan: dict | None = None
    solver_status: str | None = None


def landing_state(earth, time_s, position_i, velocity_i, target_ecef, target_enu,
                  deck_height=0.0, deck_speed=0.0):
    """Convert an estimated inertial CG state to a fixed target frame."""
    rotation = earth.eci_to_ecef(time_s)
    position_e = rotation @ position_i
    velocity_e = rotation @ velocity_i - np.cross([0.0, 0.0, earth.omega], position_e)
    position = target_enu @ (position_e - target_ecef)
    velocity = target_enu @ velocity_e
    position[2] -= deck_height
    velocity[2] -= deck_speed
    return position, velocity


def solve_zem_zev(inputs):
    """Common guidance entry point. Saturation is recorded in diagnostics."""
    started = perf_counter()
    remaining = max(inputs.terminal_time_s - inputs.time_s, inputs.time_to_go_floor_s)
    command = zem_zev(inputs.position, inputs.velocity, inputs.target_position,
                      inputs.target_velocity, inputs.known_acceleration, remaining,
                      inputs.thrust_min_n / inputs.mass_kg, inputs.thrust_max_n / inputs.mass_kg,
                      inputs.tilt_max_rad)
    return GuidanceOutput(
        acceleration=command.acceleration, time_s=inputs.time_s,
        valid_until_s=inputs.time_s + inputs.command_interval_s,
        status="valid", compute_time_s=perf_counter() - started,
        diagnostics={"zem": command.zem, "zev": command.zev,
                     "acceleration_raw": command.acceleration_raw, "saturated": command.saturated,
                     "time_to_go_s": remaining,
                     "deadline_expired": inputs.time_s >= inputs.terminal_time_s})


@dataclass
class ZemZevCommand:
    zem: np.ndarray
    zev: np.ndarray
    acceleration_raw: np.ndarray
    acceleration: np.ndarray
    saturated: bool


def estimate_time_to_go(height, sink_speed, target_sink_speed, minimum=0.05, maximum=120.0):
    """Constant-deceleration transit time, bounded near contact and at low speed."""
    values = (height, sink_speed, target_sink_speed, minimum, maximum)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("time-to-go inputs must be finite")
    if target_sink_speed < 0.0 or minimum <= 0.0 or maximum < minimum:
        raise ValueError("invalid time-to-go bounds or target sink speed")
    return min(maximum, max(minimum, 2.0 * max(height, 0.0)
                            / max(sink_speed + target_sink_speed, 1.0)))


def zem_zev(position, velocity, target_position, target_velocity, known_acceleration,
            time_to_go, acceleration_min=0.0, acceleration_max=math.inf,
            tilt_max=0.5 * math.pi):
    """Thrust acceleration targeting position and velocity, with local-up limits.

    ZEM = rf - (r + v*tgo + g*tgo^2/2), ZEV = vf - (v + g*tgo).
    Known acceleration may include modeled drag and rotating-frame terms.
    Saturation bounds the command and does not guarantee target reachability.
    """
    vectors = [np.asarray(v, dtype=float) for v in
               (position, velocity, target_position, target_velocity, known_acceleration)]
    if any(v.shape != (3,) or not np.all(np.isfinite(v)) for v in vectors):
        raise ValueError("guidance inputs must be finite three-vectors")
    if not math.isfinite(time_to_go) or time_to_go <= 0.0:
        raise ValueError("time-to-go must be finite and positive")
    if (not math.isfinite(acceleration_min) or acceleration_min < 0.0
            or math.isnan(acceleration_max) or acceleration_max < acceleration_min
            or not math.isfinite(tilt_max) or not 0.0 <= tilt_max <= 0.5 * math.pi):
        raise ValueError("invalid acceleration or tilt limits")
    r, v, rf, vf, known = vectors
    zem = rf - (r + v * time_to_go + 0.5 * known * time_to_go ** 2)
    zev = vf - (v + known * time_to_go)
    raw = 6.0 * zem / time_to_go ** 2 - 2.0 * zev / time_to_go
    acceleration, saturated = limit_acceleration(raw, acceleration_min, acceleration_max, tilt_max)
    return ZemZevCommand(zem, zev, raw, acceleration, saturated)


def limit_acceleration(raw, acceleration_min, acceleration_max, tilt_max):
    """Project an ENU thrust acceleration onto the magnitude and pointing bounds."""
    magnitude = float(np.linalg.norm(raw))
    lateral = float(np.linalg.norm(raw[:2]))
    tilt = math.atan2(lateral, raw[2])
    direction = np.array([0.0, 0.0, 1.0])
    if magnitude > 0.0:
        direction = raw / magnitude
    if tilt > tilt_max:
        direction = np.array([0.0, 0.0, 1.0])
        if lateral > 0.0:
            direction[2] = math.cos(tilt_max)
            direction[:2] = raw[:2] / lateral * math.sin(tilt_max)
    bounded_magnitude = min(acceleration_max, max(acceleration_min, magnitude))
    acceleration = bounded_magnitude * direction
    saturated = tilt > tilt_max or bounded_magnitude != magnitude
    return acceleration, saturated
