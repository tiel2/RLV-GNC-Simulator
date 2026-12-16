"""Metrics on the intervals covered by held landing commands."""

import math
from collections import Counter

import numpy as np

from f9sim.propulsion import Cluster


def tick_intervals(ticks):
    if not ticks:
        return np.empty(0), np.empty(0)
    starts = np.asarray([row["landing_elapsed_s"] for row in ticks], dtype=float)
    ends = starts + np.asarray([row["interval_end_s"] - row["time_s"] for row in ticks], dtype=float)
    if (not np.all(np.isfinite(starts)) or not np.all(np.isfinite(ends)) or starts[0] != 0.0
            or np.any(np.diff(starts) <= 0.0) or np.any(ends < starts)
            or not np.allclose(ends[:-1], starts[1:], rtol=0.0, atol=1e-9)):
        raise ValueError("landing ticks must cover contiguous intervals from landing entry")
    return starts, ends


def evaluation_end(log, ignition_s, reference_cutoff_s):
    """Actual end of the powered evaluation and its reason on the landing clock."""
    ticks = log["ticks"]
    if not ticks:
        return {"elapsed_s": None, "mission_time_s": log["contact_s"],
                "reason": "no_landing_samples", "early": True}
    starts, ends = tick_intervals(ticks)
    origin = ticks[0]["time_s"]
    candidates = [(ends[-1], "flight_end")]
    if log["contact_s"] is not None:
        candidates.insert(0, (log["contact_s"] - origin, "first_contact"))
    for tick, start in zip(ticks, starts):
        if start + 1e-9 < ignition_s:
            continue
        if tick["engines_commanded"] == "none":
            candidates.insert(0, (start, "engine_cutoff"))
            break
        if tick.get("main_propellant_kg", 1.0) <= 0.0:
            candidates.insert(0, (start, "propellant_depleted"))
            break
    elapsed, reason = min(candidates, key=lambda event: event[0])
    return {"elapsed_s": float(elapsed), "mission_time_s": float(origin + elapsed), "reason": reason,
            "early": bool(elapsed < reference_cutoff_s - 1e-9)}


def angle_metrics(errors, weights):
    observed = (weights > 0.0) & np.isfinite(errors)
    total = float(weights[observed].sum())
    if total == 0.0:
        return {"rms_deg": None, "max_deg": None, "observed_s": 0.0}
    return {"rms_deg": math.degrees(math.sqrt(np.dot(weights[observed], errors[observed] ** 2) / total)),
            "max_deg": math.degrees(float(errors[observed].max())), "observed_s": total}


def gimbal_peak(row, left_s, right_s):
    # Each gimbal moves monotonically during a held command, including its rate-limited segment.
    return max(abs(Cluster.lag(actual, command, offset, row["gimbal_servo_tau_s"],
                               row["gimbal_rate_limit_rad_s"]))
               for actual, command in zip(row["gimbal_actual_rad"], row["gimbal_command_rad"])
               for offset in (left_s, right_s))


def tracking_metrics(ticks, start_s, end_s):
    starts, ends = tick_intervals(ticks)
    left = np.maximum(starts, start_s)
    right = np.minimum(ends, end_s)
    weights = np.maximum(0.0, right - left)
    body = np.asarray([row["body_axis_error_rad"] for row in ticks], dtype=float)
    thrust = np.asarray([row["thrust_direction_error_rad"] for row in ticks], dtype=float)
    if not np.all(np.isfinite(body[weights > 0.0])):
        raise ValueError("nonfinite body-axis error in the evaluation window")

    total = float(weights.sum())
    angle_time, rate_time, union_time, peak = 0.0, 0.0, 0.0, None
    for index in np.flatnonzero(weights):
        row = ticks[index]
        # Each rate-limited axis starts its ramp at the left edge of the tick.
        ramp_end = starts[index] + max(row["gimbal_rate_limited_s"])
        rate_overlap = max(0.0, min(right[index], ramp_end) - left[index])
        angle_overlap = weights[index] if any(row["gimbal_angle_limited"]) else 0.0
        angle_time += angle_overlap
        rate_time += rate_overlap
        union_time += max(angle_overlap, rate_overlap)
        peak_rad = gimbal_peak(row, left[index] - starts[index], right[index] - starts[index])
        peak = max(peak or 0.0, math.degrees(peak_rad))

    return {
        "scored_duration_s": total,
        "body_axis": angle_metrics(body, weights), "thrust_direction": angle_metrics(thrust, weights),
        "max_actual_gimbal_deg": peak,
        "saturation": {name: {"seconds": float(seconds), "fraction": float(seconds / total) if total else None}
                       for name, seconds in (("angle", angle_time), ("rate", rate_time), ("any", union_time))},
    }


def wall_statistics(seconds):
    if not seconds:
        return {"median_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    values = 1000.0 * np.asarray(seconds)
    median, p95, p99 = np.percentile(values, [50, 95, 99])
    return {"median_ms": float(median), "p95_ms": float(p95), "p99_ms": float(p99), "max_ms": float(values.max())}


def mpc_metrics(ticks, control_period_s):
    attempted = [row for row in ticks if "mpc" in row]
    diagnostics = [row["mpc"] for row in attempted]
    accepted = [row for row in attempted if not row["mpc"]["fallback"]]
    return {
        "attempts": len(attempted), "accepted": len(accepted),
        "fallback_count": sum(diag["fallback"] for diag in diagnostics),
        "over_budget_count": sum(diag["over_budget"] for diag in diagnostics),
        "statuses": dict(Counter(diag["status"] for diag in diagnostics)),
        "qp_wall_time": wall_statistics([diag["wall_s"] for diag in diagnostics]),
        "solver_wall_time": wall_statistics([diag["solver_wall_s"] for diag in diagnostics]),
        "non_mpc_cycle_wall_time": wall_statistics([row["non_mpc_cycle_wall_s"] for row in attempted]),
        "control_cycle_wall_time": wall_statistics([row["control_cycle_wall_s"] for row in attempted]),
        "cycles_over_period": sum(row["control_cycle_wall_s"] > control_period_s for row in attempted),
        "accepted_with_predicted_angle_limit_active": sum(row["mpc"]["predicted_angle_limit_active"]
                                                           for row in accepted),
        "accepted_with_predicted_rate_limit_active": sum(row["mpc"]["predicted_rate_limit_active"]
                                                          for row in accepted),
        "accepted_with_realized_angle_limit_active": sum(any(row["gimbal_angle_limited"]) for row in accepted),
        "accepted_with_realized_rate_limit_active": sum(max(row["gimbal_rate_limited_s"]) > 1e-9 for row in accepted),
        "max_accepted_allocation_error_rad": max((row["mpc"]["allocation_error_rad"] for row in accepted),
                                                 default=None),
    }


def score_run(settings, log, actual_end, start, end):
    record = {"case": settings["case"], "controller": settings["controller"], "outcome": log["outcome"],
              "actual_end": actual_end, "metrics": tracking_metrics(log["ticks"], start, end)}
    if settings["controller"] == "mpc":
        record["mpc"] = mpc_metrics(log["ticks"], log["control_period_s"])
    return record


def compare_runs(runs):
    """Use a common landing-clock window for all runs in this comparison."""
    if not runs:
        raise ValueError("at least one run is required")
    first = runs[0][0]
    if any(settings["comparison_sha256"] != first["comparison_sha256"] for settings, _ in runs):
        raise ValueError("runs must share the reference, mission, seed, and common simulator settings")
    entries = [log["landing_entry_state"] for _, log in runs if log["landing_entry_state"] is not None]
    if entries and any(entry != entries[0] for entry in entries[1:]):
        raise ValueError("runs have different landing-entry states")

    start = first["reference_schedule"]["ignition_s"]
    planned_end = first["reference_schedule"]["cutoff_s"]
    actual = [evaluation_end(log, start, planned_end) for _, log in runs]
    end = min([planned_end] + [event["elapsed_s"] if event["elapsed_s"] is not None else start for event in actual])
    end = max(start, end)
    return {
        "schema_version": 1, "reference_sha256": first["reference_sha256"],
        "planned_window_s": [start, planned_end], "common_window_s": [start, end],
        "runs": [score_run(settings, log, event, start, end) for (settings, log), event in zip(runs, actual)],
    }
