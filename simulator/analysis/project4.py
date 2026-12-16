"""Prepare, run, and score Project 4 landing-control experiments."""

import argparse
import json
from pathlib import Path

import numpy as np

from f9sim.frames import quat_to_dcm
from f9sim.landing_control_model import LandingAxisModel
from f9sim.landing_lqr import DEFAULT_LQR_PROFILE, design_lqr
from f9sim.landing_mpc import DEFAULT_MPC_PROFILE, LandingMPC
from f9sim.landing_reference import LandingReference, reference_digest

from .project3_provenance import ROOT, object_hash, sha256, write_json
from .project4_metrics import compare_runs


DEFAULT_CASES = ROOT / "data/project4_cases.json"
DEFAULT_MODEL = ROOT / "data/project4/landing_axis_model.json"
LANDING_OVERRIDES = {"landing_gimbal_rate_deg_s", "landing_transverse_inertia_scale"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extract_reference(run_dir):
    manifest_path = run_dir / "run_manifest.json"
    manifest = read_json(manifest_path)
    if manifest["execution_status"] != "completed":
        raise ValueError("source must be a completed Project 3 flight")
    hashes = {}
    for name in ("job.json", "settings.json", "replay.json"):
        hashes[name] = sha256(run_dir / name)
        if hashes[name] != manifest["artifacts"][name]["sha256"]:
            raise ValueError(f"source artifact does not match its manifest: {name}")

    job = read_json(run_dir / "job.json")["job"]
    settings = read_json(run_dir / "settings.json")
    if (job["model"] != "6dof" or job["algorithm"] != "pdg" or settings["algorithm"] != "pdg"
            or job["mission"] != settings["case"]["mission"] or job["seed"] != settings["case"]["seed"]
            or object_hash(job) != manifest["settings_sha256"]):
        raise ValueError("source settings must describe the recorded 6-DOF PDG flight")

    frames = read_json(run_dir / "replay.json")["frames"]
    if not frames:
        raise ValueError("source replay contains no landing frames")
    times = np.array([row["time_s"] for row in frames], dtype=float)
    quat = np.array([row["attitude_command_quat"] for row in frames], dtype=float)
    if quat.shape != (len(frames), 4) or not np.allclose(np.linalg.norm(quat, axis=1), 1.0, rtol=0, atol=1e-10):
        raise ValueError("source replay must contain unit attitude command quaternions")
    ref = LandingReference(times - times[0], np.array([quat_to_dcm(q)[:, 0] for q in quat]),
                           [row["throttle"] for row in frames], [row["engines"] for row in frames])
    record = {
        "schema_version": 1,
        "axis_frame": "ECI",
        "axis_definition": "body +X unit vector from the commanded body-to-ECI attitude",
        "time_origin": "first landing control tick",
        "sampling": ref.sampling(),
        "source": {"mission": job["mission"], "case": job["case"], "suite": job["suite"],
                   "seed": job["seed"], "algorithm": job["algorithm"],
                   "first_mission_time_s": float(times[0]), "flight_config": settings["config"],
                   "resolved_config": job["resolved_config"], "source_sha256": manifest["source_sha256"],
                   "artifact_sha256": hashes, "manifest_sha256": sha256(manifest_path)},
        "commands": {"elapsed_s": ref.elapsed_s.tolist(), "axis_eci": ref.axis_eci.tolist(),
                     "throttle": ref.throttle.tolist(), "engines": ref.engines.tolist()},
    }
    record["payload_sha256"] = reference_digest(record)
    return record


def control_record(result, seed):
    sim = result.sim
    return {
        "schema_version": 1, "mission": sim.mission.key, "seed": seed, "guidance": sim.cfg.guidance,
        "landing_controller": sim.cfg.landing_controller,
        "landing_reference": sim.cfg.landing_reference, "outcome": result.outcome,
        "control_period_s": sim.dt * sim.n_ctl, "contact_s": result.contact_t,
        "landing_entry_state": result.landing_entry_state, "gimbal_axes": ["y", "z"],
        "ticks": result.landing_control_log,
    }


def experiment_settings(cases_file, case, controller=None, lqr_profile=None, mpc_profile=None):
    from f9sim.sim import Config

    design = read_json(cases_file)
    if design["schema_version"] != 1:
        raise ValueError("unsupported experiment settings schema")
    controller = controller or design["controller"]
    if controller not in ("baseline", "lqr", "mpc"):
        raise ValueError("landing controller must be baseline, lqr or mpc")
    if lqr_profile is not None and controller == "baseline":
        raise ValueError("an LQR profile requires lqr or mpc")
    if mpc_profile is not None and controller != "mpc":
        raise ValueError("an MPC profile requires the mpc controller")
    if case not in design["cases"]:
        raise ValueError(f"unknown case {case!r}; available cases are {', '.join(design['cases'])}")
    overrides = design["cases"][case]
    common = design["simulator_config"]
    if overrides.keys() - LANDING_OVERRIDES or common.keys() & LANDING_OVERRIDES:
        raise ValueError("case overrides must contain only landing perturbations")
    path = (cases_file.parent / design["reference"]).resolve()
    reference = LandingReference.load(path)
    lqr = str((lqr_profile or DEFAULT_LQR_PROFILE).resolve()) if controller in ("lqr", "mpc") else None
    mpc = str((mpc_profile or DEFAULT_MPC_PROFILE).resolve()) if controller == "mpc" else None
    config = Config(**{**common, **overrides, "guidance": "frozen", "landing_reference": str(path),
                       "record_landing_control": True, "landing_controller": controller,
                       "landing_lqr_profile": lqr, "landing_mpc_profile": mpc})
    reference_hash = sha256(path)
    controller_keys = {"landing_reference", "landing_controller", "landing_lqr_profile", "landing_mpc_profile"}
    common_config = {key: value for key, value in vars(config).items() if key not in LANDING_OVERRIDES | controller_keys}
    match = {"mission": design["mission"], "seed": design["seed"], "reference_sha256": reference_hash,
             "common_config": common_config}
    settings = {
        "schema_version": 1, "case": case, "controller": controller, "mission": design["mission"],
        "seed": design["seed"], "reference_sha256": reference_hash, "reference_schedule": reference.sampling(),
        "landing_overrides": overrides, "simulator_config": vars(config), "comparison_sha256": object_hash(match),
    }
    return settings, config


def run_experiment(cases_file, case, output, controller=None, lqr_profile=None, mpc_profile=None):
    from f9sim.sim import Simulation

    from .project3_pipeline import new_output

    settings, config = experiment_settings(cases_file, case, controller, lqr_profile, mpc_profile)
    sim = Simulation(settings["mission"], config, seed=settings["seed"])
    if sim.landing_lqr is not None:
        settings["lqr_design"] = sim.landing_lqr.profile
    if sim.landing_mpc is not None:
        settings["mpc_design"] = sim.landing_mpc.profile
    output = new_output(output)
    write_json(output / "settings.json", settings)
    result = sim.run()
    log = control_record(result, settings["seed"])
    log["settings_sha256"] = object_hash(settings)
    write_json(output / "landing_control.json", log)
    write_json(output / "flight_summary.json", result.summary())
    metrics = compare_runs([(settings, log)])
    write_json(output / "metrics.json", metrics)
    return metrics


def read_experiment(run_dir):
    settings = read_json(run_dir / "settings.json")
    log = read_json(run_dir / "landing_control.json")
    if log["settings_sha256"] != object_hash(settings):
        raise ValueError(f"landing control log does not match run settings in {run_dir}")
    return settings, log


def lqr_profile(model_path, q_diagonal, r):
    operating_point = read_json(model_path)["operating_point"]
    gain, poles = design_lqr(LandingAxisModel(**operating_point), q_diagonal, r)
    return {"schema_version": 1, "model_sha256": sha256(model_path), "operating_point": operating_point,
            "q_diagonal": list(q_diagonal), "r": r, "gain": gain.tolist(),
            "closed_loop_poles": [[float(p.real), float(p.imag)] for p in poles]}


def mpc_profile(model_path, horizon, q_diagonal, r, delta_r, budget_ms):
    profile = {"schema_version": 1, "model_sha256": sha256(model_path),
               "operating_point": read_json(model_path)["operating_point"], "horizon_steps": horizon,
               "q_diagonal": list(q_diagonal), "r": r, "delta_r": delta_r, "budget_s": budget_ms / 1000.0}
    LandingMPC(profile)
    return profile


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract-reference", help="export commands from a Project 3 run")
    extract.add_argument("source_run", type=Path)
    extract.add_argument("--output", type=Path, required=True)
    inspect = sub.add_parser("inspect-reference", help="verify the saved reference and print its schedule")
    inspect.add_argument("reference", type=Path)
    inspect.add_argument("--source-run", type=Path, help="also verify every command against its original replay")
    run = sub.add_parser("run", help="execute and score one landing-control experiment")
    run.add_argument("--cases-file", type=Path, default=DEFAULT_CASES)
    run.add_argument("--case", default="nominal")
    run.add_argument("--controller", choices=("baseline", "lqr", "mpc"))
    run.add_argument("--lqr-profile", type=Path, help="override the selected LQR gain profile")
    run.add_argument("--mpc-profile", type=Path, help="override the selected MPC profile")
    run.add_argument("--output", type=Path, required=True)
    aggregate = sub.add_parser("aggregate", help="rescore saved runs on their common evaluation window")
    aggregate.add_argument("run_dirs", type=Path, nargs="+")
    aggregate.add_argument("--output", type=Path, required=True)
    design = sub.add_parser("design-lqr", help="save weights, gain, and poles for the discrete landing LQR")
    design.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    design.add_argument("--q", type=float, nargs=3, required=True, metavar=("ANGLE", "RATE", "GIMBAL"))
    design.add_argument("--r", type=float, required=True)
    design.add_argument("--output", type=Path, required=True)
    design_mpc = sub.add_parser("design-mpc", help="save a linear landing MPC profile")
    design_mpc.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    design_mpc.add_argument("--horizon", type=int, required=True)
    design_mpc.add_argument("--q", type=float, nargs=3, required=True, metavar=("ANGLE", "RATE", "GIMBAL"))
    design_mpc.add_argument("--r", type=float, required=True)
    design_mpc.add_argument("--delta-r", type=float, required=True)
    design_mpc.add_argument("--budget-ms", type=float, required=True)
    design_mpc.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            print(json.dumps(run_experiment(args.cases_file, args.case, args.output,
                                            args.controller, args.lqr_profile, args.mpc_profile), indent=2))
            return
        if args.command == "design-lqr":
            write_json(args.output, lqr_profile(args.model, args.q, args.r))
            return
        if args.command == "design-mpc":
            write_json(args.output, mpc_profile(args.model, args.horizon, args.q, args.r,
                                                args.delta_r, args.budget_ms))
            return
        if args.command == "aggregate":
            metrics = compare_runs([read_experiment(path) for path in args.run_dirs])
            write_json(args.output, metrics)
            print(json.dumps(metrics, indent=2))
            return
        if args.command == "extract-reference":
            record = extract_reference(args.source_run)
            path = args.output
            write_json(path, record)
        else:
            path = args.reference
            record = read_json(path)
            if args.source_run is not None and record != extract_reference(args.source_run):
                raise ValueError("saved reference does not match the verified source flight")
        ref = LandingReference.load(path)
        print(json.dumps({"reference": str(path), "sha256": sha256(path),
                          "source_replay_sha256": record["source"]["artifact_sha256"]["replay.json"],
                          **ref.sampling()}, indent=2))
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
