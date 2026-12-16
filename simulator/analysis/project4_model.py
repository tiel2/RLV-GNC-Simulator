"""Build and validate the shared Project 4 pitch/yaw model from nominal flights."""

import argparse
from dataclasses import asdict
import math
from pathlib import Path

import numpy as np

from f9sim.control import attitude_error
from f9sim.landing_control_model import LandingAxisModel, moment_positive_gimbal, transverse_moment
from f9sim.sim import Config, Simulation

from .project3_provenance import sha256, write_json
from .project4 import read_experiment, read_json


def new_plant(settings):
    config = Config(**{**settings["simulator_config"], "guidance": "reference", "landing_reference": None})
    sim = Simulation(settings["mission"], config, seed=settings["seed"])
    sim.body.eff.stacked = False
    sim.body.eff.config = "booster"
    sim.body.eff.fins_deployed = True
    return sim


def model_at_midburn(settings, log):
    if settings["case"] != "nominal" or log["outcome"] != "landed":
        raise ValueError("model design requires the completed nominal landing run")
    schedule = settings["reference_schedule"]
    midpoint = (schedule["ignition_s"] + schedule["cutoff_s"]) / 2.0
    candidates = [(index, row) for index, row in enumerate(log["ticks"])
                  if row["engines_commanded"] == "one" and row["center_engine_level"] > 0.0]
    if not candidates:
        raise ValueError("nominal log contains no center-engine operating samples")
    index, row = min(candidates, key=lambda item: abs(item[1]["landing_elapsed_s"] - midpoint))
    sim = new_plant(settings)
    if not sim.body.unlimited_rcs:
        raise ValueError("the baseline midpoint reconstruction uses the nominal unlimited RCS model")
    mass = sim.mm_fsw.lookup(row["main_propellant_kg"], False, sim.cfg.slosh, sim.mm_fsw.m_gas_initial)
    xcg, inertia = mass[2], mass[4]
    np.testing.assert_allclose(inertia, row["estimated_transverse_inertia_kg_m2"], rtol=1e-12)
    model = LandingAxisModel(log["control_period_s"], float(np.linalg.norm(row["engine_force_eci_n"])),
                             inertia, xcg - sim.cluster_fsw.x_g, row["gimbal_servo_tau_s"])
    return model, index, row, xcg


def propagate_plant(settings, model, row, state, xcg, gimbal_command):
    sim = new_plant(settings)
    cluster = sim.cluster
    t = row["time_s"]
    level = row["center_engine_level"]
    cluster.command("one", level, t - cluster.t_start - model.sample_period_s)
    cluster.engines[0].level = level
    cluster.engines[0].gimbal[:] = row["gimbal_actual_rad"]
    moment = transverse_moment(gimbal_command, model.thrust_n, model.tvc_arm_m)
    sim.alloc.allocate([0.0, *moment], model.thrust_n, xcg, 0.0, 0.0, False, 1.0)
    np.testing.assert_allclose(moment_positive_gimbal(cluster.gimbal_cmd[0]), gimbal_command, atol=1e-12)
    initial = sim.body.evaluate(t, state, True)[1]
    np.testing.assert_allclose(initial["thrust"], model.thrust_n, rtol=1e-10)
    steps = round(model.sample_period_s / sim.dt)
    np.testing.assert_allclose(steps * sim.dt, model.sample_period_s, rtol=0.0, atol=1e-12)
    for _ in range(steps):
        cluster.step(sim.dt, t)
        state = sim.body.step(t, state, sim.dt)[0]
        t += sim.dt
    return state, moment_positive_gimbal(cluster.engines[0].gimbal)


def compare_initial_response(settings, model, row, state, xcg):
    """Isolate incremental TVC response with paired input perturbations."""
    amplitude = math.radians(0.1)
    trim = moment_positive_gimbal(row["gimbal_actual_rad"])
    _, B_d = model.discrete_matrices()
    prediction = B_d[:, 0] * amplitude
    response = {}
    for index, axis in enumerate(("pitch", "yaw")):
        step = np.zeros(2)
        step[index] = amplitude
        plus, g_plus = propagate_plant(settings, model, row, state, xcg, trim + step)
        minus, g_minus = propagate_plant(settings, model, row, state, xcg, trim - step)
        observed = 0.5 * np.array([attitude_error(plus[6:10], minus[6:10])[index + 1],
                                  plus[11 + index] - minus[11 + index], g_plus[index] - g_minus[index]])
        response[axis] = {"linear": prediction.tolist(), "six_dof": observed.tolist(),
                          "relative_difference": ((observed - prediction) / prediction).tolist()}
    return {"gimbal_step_rad": amplitude, "duration_s": model.sample_period_s, "axes": response}


def generate_model(nominal_run, online_run):
    settings, log = read_experiment(nominal_run)
    model, index, row, xcg = model_at_midburn(settings, log)
    replay_path = online_run / "replay.json"
    manifest = read_json(online_run / "run_manifest.json")
    replay_hash = sha256(replay_path)
    if replay_hash != manifest["artifacts"]["replay.json"]["sha256"]:
        raise ValueError("online replay does not match its run manifest")
    frames = read_json(replay_path)["frames"]
    snapshot = min(frames, key=lambda frame: abs(frame["time_s"] - row["time_s"]))
    state = snapshot["truth_state_eci"]
    np.testing.assert_allclose(snapshot["time_s"], row["time_s"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(state[6:14], [*row["attitude_truth_quat"], *row["body_rate_truth_rad_s"],
                                             row["main_propellant_kg"]], rtol=1e-10, atol=1e-10)
    A, B = model.continuous_matrices()
    A_d, B_d = model.discrete_matrices()
    return {
        "schema_version": 1,
        "source": {"mission": settings["mission"], "seed": settings["seed"], "tick_index": index,
                   "time_s": row["time_s"], "landing_elapsed_s": row["landing_elapsed_s"],
                   "reference_sha256": settings["reference_sha256"], "online_replay_sha256": replay_hash,
                   "nominal_log_sha256": sha256(nominal_run / "landing_control.json")},
        "operating_point": asdict(model),
        "position": {"estimated_cg_m": xcg, "tvc_pivot_m": xcg - model.tvc_arm_m},
        "actuator": {"angle_limit_rad": row["gimbal_angle_limit_rad"],
                     "rate_limit_rad_s": row["gimbal_rate_limit_rad_s"]},
        "state_order": ["angle_error_rad", "rate_error_rad_s", "moment_positive_gimbal_rad"],
        "input": "moment-positive gimbal command [rad]",
        "continuous": {"A": A.tolist(), "B": B.tolist()},
        "discrete": {"A": A_d.tolist(), "B": B_d.tolist()},
        "initial_response": compare_initial_response(settings, model, row, state, xcg),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nominal-run", type=Path, required=True)
    parser.add_argument("--online-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = generate_model(args.nominal_run, args.online_run)
    write_json(args.output, record)
    print(f"Saved shared landing axis model to {args.output}")


if __name__ == "__main__":
    main()
