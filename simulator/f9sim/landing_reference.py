"""Frozen center-engine landing commands sampled on the landing phase clock."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def reference_digest(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


class LandingReference:
    def __init__(self, elapsed_s, axis_eci, throttle, engines):
        self.elapsed_s = np.asarray(elapsed_s, dtype=float)
        self.axis_eci = np.asarray(axis_eci, dtype=float)
        self.throttle = np.asarray(throttle, dtype=float)
        self.engines = np.asarray(engines, dtype=str)
        n = self.elapsed_s.size
        if (n < 2 or self.elapsed_s.shape != (n,) or self.axis_eci.shape != (n, 3)
                or self.throttle.shape != (n,) or self.engines.shape != (n,)):
            raise ValueError("invalid reference array dimensions")
        if (not np.all(np.isfinite(self.elapsed_s)) or self.elapsed_s[0] != 0.0
                or np.any(np.diff(self.elapsed_s) <= 0.0)):
            raise ValueError("reference times must start at zero and increase strictly")
        intervals = np.diff(self.elapsed_s)
        self.sample_period_s = float(round(float(np.median(intervals)), 9))
        if self.sample_period_s <= 0 or not np.allclose(intervals, self.sample_period_s, rtol=0, atol=1e-9):
            raise ValueError("reference times must follow a uniform sampling interval")
        if not np.allclose(np.linalg.norm(self.axis_eci, axis=1), 1.0, rtol=0, atol=1e-10):
            raise ValueError("reference must contain finite inertial unit vectors")
        powered = self.engines == "one"
        ignition = np.flatnonzero(powered)
        if (not np.all(np.isin(self.engines, ("one", "none"))) or not ignition.size
                or powered[-1] or not np.all(powered[ignition[0]:ignition[-1] + 1])):
            raise ValueError("reference must contain one center-engine burn followed by cutoff")
        if (not np.all(np.isfinite(self.throttle)) or np.any(self.throttle[~powered] != 0.0)
                or np.any(self.throttle[powered] <= 0.0) or np.any(self.throttle > 1.0)):
            raise ValueError("invalid throttle for the reference engine schedule")
        self.ignition_s = float(self.elapsed_s[ignition[0]])
        self.cutoff_s = float(self.elapsed_s[ignition[-1] + 1])

    @classmethod
    def load(cls, path):
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        payload = record.pop("payload_sha256", None)
        if payload != reference_digest(record):
            raise ValueError("landing reference payload hash does not match")
        if record.get("schema_version") != 1 or record.get("axis_frame") != "ECI":
            raise ValueError("unsupported landing reference schema or axis frame")
        ref = cls(**record["commands"])
        if record["sampling"] != ref.sampling():
            raise ValueError("landing reference sampling metadata does not match commands")
        return ref

    def sampling(self):
        return {"count": len(self.elapsed_s), "period_s": self.sample_period_s,
                "ignition_s": self.ignition_s, "cutoff_s": self.cutoff_s,
                "last_sample_s": float(self.elapsed_s[-1])}

    def sample(self, elapsed_s):
        """Hold each command until the next tick and retain the final engine-off command."""
        if not np.isfinite(elapsed_s) or elapsed_s < 0.0:
            raise ValueError("landing reference time must be finite and nonnegative")
        # Repeated dynamics steps can accumulate roundoff on the mission clock.
        index = np.searchsorted(self.elapsed_s, elapsed_s + 1e-9, side="right") - 1
        return self.axis_eci[index], float(self.throttle[index]), str(self.engines[index])
