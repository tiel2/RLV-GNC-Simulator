"""Reproduce ZEM/ZEV point-mass verification and an optional full flight.

    python -m analysis.project3 --flight saocom1a

Point-mass cases evaluate terminal state at configured fixed deadlines.
The common model and cases come from data/project3_problem.json.
The optional flight applies the vehicle's engine minimum throttle, aerodynamics,
actuators, navigation and landing contact model.
"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import pickle
import sys
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

from .common import plt
from .runs import extract, job
from f9sim.guidance import GuidanceInput, landing_state, solve_zem_zev
from f9sim.frames import quat_to_dcm
from f9sim.sim import Config, Simulation
from f9sim.missions import Mission
from f9sim.params import DATA, P


PROBLEM = json.loads((Path(DATA) / "project3_problem.json").read_text())
TARGET_SINK_M_S = float(P.record("mission.touchdown_target")["value"])


def evaluate_terminal(position, velocity, max_call_s, flight_summary=None):
    """Score a propagated ENU endpoint relative to its target using the common specification."""
    target_velocity = [0.0, 0.0, -TARGET_SINK_M_S]
    errors = {}
    if position is not None:
        east, north, up = position
        errors["horizontal_position_m"] = math.hypot(east, north)
        errors["vertical_position_m"] = abs(float(up))
    if velocity is not None:
        east, north, up = np.subtract(velocity, target_velocity)
        errors["horizontal_velocity_m_s"] = math.hypot(east, north)
        errors["vertical_velocity_m_s"] = abs(float(up))
    checks = {key: key in errors and errors[key] <= limit
              for key, limit in PROBLEM["terminal_limits"].items()}
    terminal_pass = all(checks.values())
    checks["compute_time"] = (max_call_s is not None and
                              0 <= max_call_s * 1000 <= PROBLEM["guidance_call_budget_ms"])
    if flight_summary is not None:
        limits = PROBLEM["contact_limits"]
        checks.update(
            tilt=0 <= flight_summary.get("tilt_deg", math.inf) <= limits["tilt_deg"],
            body_rate=0 <= flight_summary.get("rate_deg", math.inf) <= limits["body_rate_deg_s"],
            fuel_reserve=flight_summary.get("mp_td", -math.inf) >= limits["min_main_propellant_kg"],
            settled_nominal=(flight_summary.get("outcome") == "landed" and
                             flight_summary.get("landing") == "nominal"),
        )
    return {"errors": errors, "target_velocity_enu_m_s": target_velocity,
            "max_guidance_call_ms": None if max_call_s is None else max_call_s * 1000,
            "checks": checks, "terminal_pass": terminal_pass, "pass": all(checks.values())}


def translational_derivative(state, acceleration, gravity):
    """Shared point-mass plant for continuous feedback and held-plan propagation."""
    return np.r_[state[3:], gravity + acceleration]


def point_mass_case(name, initial, position_bias=None, velocity_bias=None, gravity_scale=1.0,
                    terminal_time_s=None, thrust_accel_min_m_s2=None, thrust_accel_max_m_s2=None):
    position_bias = np.zeros(3) if position_bias is None else np.array(position_bias)
    velocity_bias = np.zeros(3) if velocity_bias is None else np.array(velocity_bias)
    limits = PROBLEM["point_mass"]
    if limits["drag"]:
        raise ValueError("the reference point-mass model requires drag=false")
    known = np.array(limits["gravity_enu_m_s2"])
    gravity = known * gravity_scale
    target_position = np.array(limits["target_position_enu_m"])
    target_velocity = np.array([0.0, 0.0, -TARGET_SINK_M_S])
    deadline = limits["terminal_time_s"] if terminal_time_s is None else terminal_time_s
    if not math.isfinite(deadline) or deadline <= 0.001:
        raise ValueError("terminal time must exceed the final integration interval")
    mass = limits["mass_kg"]
    lower = limits["thrust_accel_min_m_s2"] if thrust_accel_min_m_s2 is None else thrust_accel_min_m_s2
    upper = limits["thrust_accel_max_m_s2"] if thrust_accel_max_m_s2 is None else thrust_accel_max_m_s2
    final_step = 0.001

    def command(t, x):
        return solve_zem_zev(GuidanceInput(
            time_s=t, terminal_time_s=deadline, mass_kg=mass,
            position=x[:3] + position_bias, velocity=x[3:] + velocity_bias,
            target_position=target_position, target_velocity=target_velocity, known_acceleration=known,
            thrust_min_n=mass * lower, thrust_max_n=mass * upper,
            tilt_max_rad=math.radians(limits["tilt_max_deg"]), command_interval_s=0.05,
            time_to_go_floor_s=final_step))

    def rhs(t, x):
        return translational_derivative(x, command(t, x).acceleration, gravity)

    solution = solve_ivp(rhs, (0.0, deadline - final_step), initial,
                         dense_output=True, rtol=1e-9, atol=1e-10, max_step=0.05)
    if not solution.success:
        raise RuntimeError(solution.message)
    t = np.r_[np.arange(0.0, deadline - final_step, 0.05), deadline - final_step]
    x = solution.sol(t).T
    # Hold the last finite command through the final dynamics interval.
    acceleration = gravity + command(t[-1], x[-1]).acceleration
    terminal = np.r_[x[-1, :3] + final_step * x[-1, 3:] + 0.5 * final_step ** 2 * acceleration,
                     x[-1, 3:] + final_step * acceleration]
    commands, runtimes = [], []
    for ti, xi in zip(t, x):
        started = perf_counter()
        commands.append(command(ti, xi))
        runtimes.append(perf_counter() - started)
    result = {"name": name, "t": t, "x": x, "zem": np.array([c.diagnostics["zem"] for c in commands]),
              "zev": np.array([c.diagnostics["zev"] for c in commands]),
              "acceleration": np.array([c.acceleration for c in commands]),
              "runtime_s": np.array(runtimes)}
    metrics = {"name": name, "deadline_s": deadline, "mass_kg": mass,
               "target_position_m": target_position.tolist(), "target_velocity_m_s": target_velocity.tolist(),
               "initial_state": list(initial), "navigation_position_bias_m": position_bias.tolist(),
               "navigation_velocity_bias_m_s": velocity_bias.tolist(), "gravity_scale": gravity_scale,
               "terminal_position_m": terminal[:3].tolist(),
               "terminal_velocity_m_s": terminal[3:].tolist(),
               "position_error_m": float(np.linalg.norm(terminal[:3] - target_position)),
               "velocity_error_m_s": float(np.linalg.norm(terminal[3:] - target_velocity)),
               "saturated_fraction": float(np.mean([c.diagnostics["saturated"] for c in commands])),
               "control_effort_m2_s3": float(
                   np.trapezoid(np.sum(result["acceleration"] ** 2, axis=1), t)
                   + final_step * np.sum(result["acceleration"][-1] ** 2)),
               "median_compute_us": float(np.median(runtimes) * 1e6)}
    metrics["assessment"] = evaluate_terminal(terminal[:3] - target_position, terminal[3:], max(runtimes))
    return result, metrics


def plot_cases(cases, path):
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.5), layout="constrained")
    for case in cases:
        t, x, name = case["t"], case["x"], case["name"]
        axes[0, 0].plot(x[:, 0], x[:, 1], label=name)
        axes[0, 1].plot(t, x[:, 2])
        axes[0, 2].plot(t, x[:, 5])
        axes[1, 0].plot(t, np.linalg.norm(case["acceleration"], axis=1))
        tilt = np.degrees(np.arctan2(np.linalg.norm(case["acceleration"][:, :2], axis=1),
                                     case["acceleration"][:, 2]))
        axes[1, 1].plot(t, tilt)
        axes[1, 2].plot(t, np.linalg.norm(case["zem"], axis=1))
        axes[2, 0].plot(t, np.linalg.norm(case["zev"], axis=1))
        axes[2, 1].plot(t, t[-1] + 0.001 - t)
        axes[2, 2].plot(t, case["runtime_s"] * 1e6)
    axes[0, 0].set(xlabel="East (m)", ylabel="North (m)")
    axes[0, 0].legend(fontsize=7)
    labels = ("Height (m)", "Vertical velocity (m/s)", "Thrust acceleration (m/s²)",
              "Tilt (deg)", "ZEM norm (m)", "ZEV norm (m/s)", "Time to go (s)", "Compute time (µs)")
    for ax, label in zip(axes.flat[1:], labels):
        ax.set(xlabel="Time (s)", ylabel=label)
    axes[1, 0].axhline(PROBLEM["point_mass"]["thrust_accel_max_m_s2"], color="0.5", linestyle="--", linewidth=0.8)
    axes[1, 1].axhline(PROBLEM["point_mass"]["tilt_max_deg"], color="0.5", linestyle="--", linewidth=0.8)
    axes[2, 2].set_yscale("log")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_flight(run, path):
    s = run["series"]
    active = np.asarray(s["guidance_active"], bool)
    t = s["t"][active]
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.5), layout="constrained")
    p, v = s["land_p"][active], s["land_v"][active]
    axes[0, 0].plot(p[:, 0], p[:, 1])
    axes[0, 0].plot(0, 0, "+", color="black")
    axes[0, 0].set(xlabel="Estimated east (m)", ylabel="Estimated north (m)")
    axes[0, 1].plot(t, p[:, 2])
    axes[0, 1].set_ylabel("Estimated CG height above deck (m)")
    for j, name in enumerate(("east", "north", "up")):
        axes[0, 2].plot(t, v[:, j], label=name)
        axes[1, 0].plot(t, s["guidance_accel"][active, j], label=name)
        axes[1, 2].plot(t, s["guidance_zem"][active, j], label=name)
        axes[2, 0].plot(t, s["guidance_zev"][active, j], label=name)
    axes[0, 2].set_ylabel("Estimated velocity (m/s)")
    axes[0, 2].legend(fontsize=7)
    axes[1, 0].set_ylabel("Thrust acceleration command (m/s²)")
    axes[1, 1].plot(t, s["guidance_thrust_n"][active] / 1000, label="command")
    axes[1, 1].plot(t, s["thrust"][active] / 1000, label="delivered")
    axes[1, 1].set_ylabel("Thrust (kN)")
    axes[1, 1].legend(fontsize=7)
    axes[1, 2].set_ylabel("ZEM (m)")
    axes[2, 0].set_ylabel("ZEV (m/s)")
    axes[2, 1].plot(t, s["guidance_t_go"][active])
    axes[2, 1].fill_between(t, 0, np.max(s["guidance_t_go"][active]),
                            where=s["guidance_zemzev_weight"][active] < 1.0,
                            alpha=0.12, label="terminal capture blend")
    axes[2, 1].scatter(t[s["guidance_saturated"][active] > 0],
                       s["guidance_t_go"][active][s["guidance_saturated"][active] > 0],
                       s=3, label="saturated")
    axes[2, 1].set_ylabel("Time to go (s)")
    axes[2, 1].legend(fontsize=7)
    axes[2, 2].plot(t, s["guidance_time_s"][active] * 1e6)
    axes[2, 2].set_ylabel("Landing guidance time (µs)")
    axes[2, 2].set_yscale("log")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    for ax in axes.flat[1:]:
        ax.set_xlabel("Mission time (s)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def flight_milestones(result):
    """Truth and estimated errors at control-rate transitions and exact first contact."""
    sim = result.sim
    rows = {name: result.guidance_rows.get(name)
            for name in ("landing_start", "blend_start", "capture_complete")}
    rows["contact"] = result.contact_row
    milestones = {}
    for name, row in rows.items():
        if row is None:
            milestones[name] = None
            continue
        time, x = row["t"], np.array(row["x"])
        p, v = landing_state(sim.earth, time, x[:3], x[3:6], sim.fm.target_ecef,
                             sim.fm.target_enu, *sim._deck(time))
        height = row["xcg"] - P("legs.pad_station")
        base = p - height * (sim.fm.target_enu @ sim.earth.eci_to_ecef(time) @ quat_to_dcm(x[6:10])[:, 0])
        milestones[name] = {
            "time_s": time, "truth_state_eci": x.tolist(),
            "cg_position_enu_m": p.tolist(), "cg_velocity_enu_m_s": v.tolist(),
            "cg_position_error_m": (p - [0.0, 0.0, height]).tolist(),
            "velocity_error_m_s": (v - [0.0, 0.0, -sim.fm.v_td]).tolist(),
            "pad_center_position_enu_m": base.tolist(),
            "estimated_cg_position_enu_m": row["land_p"],
            "estimated_cg_velocity_enu_m_s": row["land_v"],
            "estimated_state_time_s": row["guidance_state_time_s"],
            "zemzev_weight": row["guidance_zemzev_weight"],
        }
    return milestones


def run_flight(mission, flight_config, seed, output):
    """Run and persist one complete flight using the common scoring and artifact format."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sim = Simulation(mission, Config(**flight_config), seed=seed)
    result = sim.run()
    run = extract(result, "full")
    recorded_config = dict(flight_config, rcs_layout=sim.cfg.rcs_layout, rcs_gas_initial=sim.cfg.rcs_gas_initial)
    run["job"] = job("project3_" + flight_config["guidance"], mission, seed=seed, **recorded_config)
    summary = result.summary()
    snapshots = {}
    for name, row in result.guidance_rows.items():
        inputs = row.get("guidance_input")
        if inputs is not None:
            snapshots[name] = {key: value.tolist() if isinstance(value, np.ndarray) else value
                               for key, value in asdict(inputs).items()}
    audit = {
        "position_velocity_source": "perfect_nav" if sim.cfg.perfect_nav else "Project2_filter",
        "mass_source": "nominal_dry_plus_gauged_propellant_with_knowledge_error_and_gauged_RCS",
        "mass_knowledge_error": sim.mass_err,
        "gravity_mu_truth": sim.earth.mu, "gravity_mu_onboard": sim.earth_fsw.mu,
        "dry_mass_truth_kg": sim.mm.m_dry, "dry_mass_onboard_kg": sim.mm_fsw.m_dry,
        "engine_factors_truth": sim.cluster.perturb, "engine_factors_onboard": sim.cluster_fsw.perturb,
        "density_factor_truth": sim.atm.rho_scale, "density_factor_onboard": sim.atm_fsw.rho_scale,
        "aero_factors_truth": sim.aero.mult, "aero_factors_onboard": sim.aero_fsw.mult,
        "throttle_min": sim.cluster_fsw.throttle_min, "throttle_max": sim.cluster_fsw.throttle_max,
        "tilt_limit_rad": sim.fm.tilt_land, "main_propellant_final_kg": float(sim.x[13]),
        "snapshots": snapshots,
    }
    (output / "input_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    summary["target_sink_m_s"] = sim.fm.v_td
    if "v_sink" in summary:
        summary["sink_speed_error_m_s"] = summary["v_sink"] - sim.fm.v_td
        summary["terminal_velocity_error_m_s"] = math.hypot(summary["v_lat"], summary["sink_speed_error_m_s"])
    active = result.guidance_active > 0
    summary["guidance_median_us"] = None
    summary["guidance_saturated_fraction"] = None
    if np.any(active):
        plot_flight(run, output / "flight_guidance.png")
        summary["guidance_median_us"] = float(np.median(result.guidance_time_s[active]) * 1e6)
        summary["guidance_saturated_fraction"] = float(np.mean(result.guidance_saturated[active]))
        summary["guidance_control_effort_m2_s3"] = float(np.trapezoid(
            np.sum(result.guidance_accel[active] ** 2, axis=1), result.t[active]))
        if "mp_td" in summary:
            summary["landing_propellant_used_kg"] = float(result.x[np.flatnonzero(active)[0], 13] - summary["mp_td"])
    summary["guidance_deadline_s"] = sim.fm.diag.get("guidance_deadline")
    summary["contact_s"] = result.contact_t
    summary["guidance_source_counts"] = {
        source: sum(row["source"] == source for row in result.guidance_log)
        for source in sorted({row["source"] for row in result.guidance_log})}
    (output / "guidance_log.json").write_text(json.dumps(result.guidance_log, indent=2, allow_nan=False))
    run["guidance_log"] = result.guidance_log
    if sim.cfg.record_landing_control:
        from .project3_provenance import write_json
        from .project4 import control_record

        write_json(output / "landing_control.json", control_record(result, seed))
    if sim.fm.pdg is not None:
        planner = sim.fm.pdg
        summary["pdg_attempts"] = len(planner.events)
        summary["pdg_accepted_plans"] = len(planner.plans)
        summary["pdg_plan_files"] = []
        (output / "pdg_events.json").write_text(json.dumps(planner.events, indent=2, allow_nan=False))
        for index, record in enumerate(planner.plans):
            filename = "pdg_plan_%03d.npz" % index
            np.savez(output / filename, **record["plan"])
            summary["pdg_plan_files"].append(filename)
        run["pdg_events"] = planner.events
    summary["milestones"] = flight_milestones(result)
    summary["assessment"] = evaluate_terminal(
        summary.get("pad_center_enu_m"), summary.get("cg_velocity_deck_enu_m_s"),
        sim.fm.diag.get("landing_guidance_max_s"), summary)
    run["summary"] = summary
    with (output / "flight.pkl").open("wb") as f:
        pickle.dump(run, f)
    (output / "flight_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))
    return sim, result, summary


def main():
    if len(sys.argv)>1 and sys.argv[1] in ('run','postprocess','check','inspect','replay'):
        from .project3_pipeline import main as pipeline_main
        raise SystemExit(pipeline_main(sys.argv[1:]))
    parser = argparse.ArgumentParser(description=__doc__,epilog=
        'Common commands: run, postprocess, check, inspect, replay. '
        'Example: python -m analysis.project3 run --help')
    parser.add_argument("--output", type=Path, default=Path("build/project3_zemzev"))
    parser.add_argument("--flight", nargs="?", const=PROBLEM["flight"]["nominal_mission"],
                        help="also fly a recovery mission (default mission from the problem specification)")
    parser.add_argument("--compare", action="store_true", help="run the common ZEM/ZEV and PDG point-mass comparison")
    parser.add_argument("--guidance", choices=("zemzev", "pdg"), default="zemzev", help="guidance for --flight")
    parser.add_argument("--pdg-solver", choices=("slsqp", "lcvx"), default="slsqp")
    parser.add_argument("--vertical-contact-mode", choices=("legacy", "observe", "predict"), default="legacy")
    parser.add_argument("--pdg-budget-ms", type=float, default=None)
    parser.add_argument("--pdg-faults", action="store_true", help="inject solver failure, delay and invalid output in a PDG flight")
    args = parser.parse_args()
    if args.compare:
        if args.flight:
            parser.error("--compare runs point-mass cases")
        from .project3_compare import run_comparison
        run_comparison(args.output, solver=args.pdg_solver)
        return
    if args.flight and Mission(args.flight).ascent_only:
        parser.error("flight guidance verification requires a recovery mission")
    if args.pdg_faults and (not args.flight or args.guidance != "pdg"):
        parser.error("--pdg-faults requires --flight --guidance pdg")
    args.output.mkdir(parents=True, exist_ok=True)
    initial = PROBLEM["point_mass"]["initial_position_enu_m"] + PROBLEM["point_mass"]["initial_velocity_enu_m_s"]
    cases, metrics = [], []
    for spec in PROBLEM["cases"]:
        options = dict(spec)
        name = options.pop("name")
        state = options.pop("initial_state", initial)
        case, result = point_mass_case(name, state, **options)
        cases.append(case)
        metrics.append(result)
        columns = np.column_stack((case["t"], case["x"], case["acceleration"],
                                    case["zem"], case["zev"], case["runtime_s"]))
        np.savetxt(args.output / (name.replace(" ", "_") + ".csv"), columns, delimiter=",",
                   header="t,e,n,u,ve,vn,vu,ae,an,au,zem_e,zem_n,zem_u,zev_e,zev_n,zev_u,compute_s", comments="")
    plot_cases(cases, args.output / "point_mass.png")
    (args.output / "point_mass_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(json.dumps(metrics, indent=2))
    if args.flight:
        seed = PROBLEM["flight"]["seed"]
        flight_config = dict(PROBLEM["flight"]["config"], guidance=args.guidance,
                             vertical_contact_mode=args.vertical_contact_mode,
                             pdg_solver=args.pdg_solver, pdg_time_budget_s=None if args.pdg_budget_ms is None else args.pdg_budget_ms / 1000)
        if args.pdg_faults:
            flight_config["pdg_faults"] = [
                {"kind": "failure", "start_s": 0.4, "end_s": 1.2},
                {"kind": "delay", "start_s": 1.4, "end_s": 1.8, "delay_s": 0.03},
                {"kind": "invalid_plan", "start_s": 2.0, "end_s": 2.2}]
        run_flight(args.flight, flight_config, seed, args.output)
    conditions = {"problem": PROBLEM, "flight_mission": args.flight, "flight_guidance": args.guidance,
                  "flight_config": flight_config if args.flight else None,
                  "target_sink_m_s": TARGET_SINK_M_S,
                  "rates_hz": {key: P("simulation.rate_" + key) for key in ("dynamics", "control", "guidance")},
                  "landing_command_rate_hz": P("simulation.rate_control")}
    (args.output / "comparison_conditions.json").write_text(json.dumps(conditions, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
