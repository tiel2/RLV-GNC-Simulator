"""Reproduce the matched ASDS and short-deadline comparisons from simulator/.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python \
    ../reports/project3/results/recovery_comparison/compare.py build/recovery_repeat
"""

import argparse
import csv
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analysis.project3 import evaluate_terminal
from f9sim.guidance import GuidanceInput, landing_state
from f9sim.pdg import solve_pdg
from f9sim.sim import Config, LANDING, Simulation


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assert_match(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)


def reference_trace(record):
    sim = Simulation(record["mission"], Config.from_recorded_flight(record["config"]), seed=record["seed"])
    nav_state, update = sim._nav_state, sim.fm.update
    truth = entry = None
    samples = []

    def observe_state(state):
        nonlocal truth
        truth = state
        return nav_state(state)

    def observe_command(t, nav, mass, due):
        nonlocal entry
        command = update(t, nav, mass, due)
        if sim.fm.mode == LANDING:
            _, velocity = landing_state(sim.earth, t, truth[:3], truth[3:6],
                                        sim.fm.target_ecef, sim.fm.target_enu, *sim._deck(t))
            if entry is None:
                entry = list(truth)
            samples.append([t, *velocity, sim.fm.diag["t_go"]])
        return command

    with patch.object(sim, "_nav_state", observe_state), patch.object(sim.fm, "update", observe_command):
        result = sim.run()
    summary = result.summary()
    for key in ("miss", "v_lat", "v_sink", "rcs_gas"):
        assert_match(summary[key], record["summary"][key])
    rows = np.array(samples)
    rows = rows[rows[:, 0] < result.contact_t]
    time = np.r_[rows[:, 0], result.contact_t]
    velocity = np.vstack([rows[:, 1:4], summary["cg_velocity_deck_enu_m_s"]])
    marks = {"entry": time[0]}
    for key, mask in (("fade_start", rows[:, 4] < sim.cfg.landing_capture_start_s),
                      ("fade_complete", rows[:, 4] <= sim.cfg.landing_capture_end_s)):
        marks[key] = rows[np.flatnonzero(mask)[0], 0]
    return (time, velocity, marks), entry


def deck_comparison(campaign, reference, output):
    traces = {}
    traces["Reference"], entry = reference_trace(read(reference))
    runs = campaign / "runs/sensitivity/asds_ref"
    for law, label in (("zemzev", "ZEM/ZEV"), ("pdg", "PDG")):
        log = read(runs / law / "guidance_log.json")
        assert_match(log[0]["truth_state_eci"], entry)
        assert_match(log[0]["time_s"], traces["Reference"][0][0])
        path, = campaign.glob(f"analysis/*/metrics/sensitivity/asds_ref/{law}_history.npz")
        with np.load(path) as history:
            time = history["t_nodes_s"]
            velocity = history["velocity_enu_m_s"]
        marks = {"entry": time[0], "fade_start": next(r["time_s"] for r in log if r["capture_weight"] < 1),
                 "fade_complete": next(r["time_s"] for r in log if r["capture_weight"] <= 0),
                 "scheduled_endpoint": read(runs / law / "flight_summary.json")["guidance_deadline_s"]}
        traces[label] = time, velocity, marks
    rows = []
    fig, axes = plt.subplots(2, 1, figsize=(7.3, 4.6), sharex=True, layout="constrained")
    for (law, (time, velocity, marks)), color in zip(traces.items(), ["#006657", "#be5c21", "#345fa1"]):
        end = time[-1]
        window = time >= end - 8.1
        axes[0].plot(time[window]-end, np.linalg.norm(velocity[window, :2], axis=1), color=color, label=law)
        axes[1].plot(time[window]-end, -velocity[window, 2], color=color)
        marks.update({f"contact_minus_{n}s": end-n for n in (10, 8, 5, 2, 1)})
        marks["first_contact"] = end
        for event, stamp in marks.items():
            if not time[0] <= stamp <= end:
                raise ValueError(f"Unobserved event {event} for {law}")
            v = [np.interp(stamp, time, component) for component in velocity.T]
            lateral, sink = np.hypot(v[0], v[1]), -v[2]
            rows.append(dict(law=law, event=event, mission_s=stamp, relative_s=stamp-end,
                             horizontal_m_s=lateral, down_m_s=sink))
            if event in ("fade_start", "fade_complete"):
                for axis, value in zip(axes, (lateral, sink)):
                    axis.plot(stamp-end, value, marker="o" if event == "fade_start" else "s",
                              color=color, ms=4)
    axes[0].axhline(1, color="0.48", ls=":", lw=1)
    axes[1].axhspan(1, 2, color="#e3e7ea", zorder=-2)
    axes[0].set(ylabel="Horizontal speed (m/s)", ylim=(0, None))
    axes[1].set(ylabel="Downward speed (m/s)", xlabel="Time relative to first contact (s)", xlim=(-8, .12))
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[1].legend(handles=[Line2D([], [], color="0.25", ls="", marker=m, label=l)
                            for m, l in (("o", "Fade begins"), ("s", "Fade complete"))], fontsize=8)
    for axis in axes:
        axis.grid(alpha=.2)
    fig.savefig(output / "asds_contact_comparison.pdf")
    plt.close(fig)
    write_csv(output / "asds_contact_comparison.csv", rows)


def horizon_comparison(runs, output):
    snapshots = {c: read(runs/c/"pdg/input_audit.json")["snapshots"]
                 for c in ("deadline_short", "nominal", "deadline_long")}
    original = snapshots["deadline_short"]
    for anchors in snapshots.values():
        for key, value in original["landing_start"].items():
            if key != "terminal_time_s":
                assert_match(anchors["landing_start"][key], value)
    rows = []
    for milestone, state in original.items():
        for case, anchors in snapshots.items():
            inputs = replace(GuidanceInput(**state), terminal_time_s=anchors["landing_start"]["terminal_time_s"])
            for repeat in range(1, 4):
                plan = solve_pdg(inputs, time_budget_s=.2)
                rows.append(dict(milestone=milestone, case=case, repeat=repeat, time_s=inputs.time_s,
                                 remaining_s=inputs.terminal_time_s-inputs.time_s, status=plan.status,
                                 reason=plan.diagnostics.get("reason", plan.solver_status),
                                 elapsed_ms=1000*plan.compute_time_s))
    write_csv(output / "horizon.csv", rows)


def paired_flight(folder, **changes):
    job = read(folder / "job.json")["job"]
    sim = Simulation(job["mission"], Config.from_recorded_flight(job["resolved_config"] | changes), seed=job["seed"])
    result = sim.run()
    summary = result.summary()
    rows = result.guidance_log
    first = read(folder / "guidance_log.json")[0]
    for key in ("truth_state_eci", "time_s", "estimated_cg_position_enu_m", "estimated_cg_velocity_enu_m_s"):
        assert_match(rows[0][key], first[key])
    full_ms = np.array([r["guidance_time_s"] * 1000 for r in rows])
    score = evaluate_terminal(summary["pad_center_enu_m"], summary["cg_velocity_deck_enu_m_s"],
                              full_ms.max()/1000, summary)
    return dict(law=job["algorithm"], seed=job["seed"], settings=changes, contact_s=result.contact_t,
                miss_m=summary["miss"], vertical_position_error_m=abs(summary["pad_center_enu_m"][2]),
                lateral_m_s=summary["v_lat"], sink_m_s=summary["v_sink"], outcome=summary["outcome"],
                landing=summary["landing"], terminal_pass=score["terminal_pass"], overall_pass=score["pass"],
                rcs_kg=summary["rcs_gas"], full_calls=len(rows), max_ms=full_ms.max(),
                over_20ms=int(sum(full_ms>20)), source_counts=Counter(r["source"] for r in rows),
                statuses=Counter(e["status"] for e in sim.fm.pdg.events) if sim.cfg.guidance=="pdg" else {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--campaign", type=Path, default=Path("build/unlimited_full"))
    parser.add_argument("--reference", type=Path, default=Path("build/unlimited_reference/asds_ref.json"))
    parser.add_argument("--study", choices=("deck", "horizon", "capture", "budget", "all"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = args.campaign / "runs/sensitivity"
    if args.study in ("deck", "all"):
        deck_comparison(args.campaign, args.reference, args.output)
    if args.study in ("horizon", "all"):
        horizon_comparison(runs, args.output)
    if args.study in ("capture", "all"):
        results = []
        for law in ("zemzev", "pdg"):
            settings = read(runs/"capture_late"/law/"job.json")["job"]["resolved_config"]
            results.append(paired_flight(runs/"asds_ref"/law, **{k: settings[k] for k in
                                        ("landing_capture_start_s", "landing_capture_end_s")}))
        (args.output/"capture.json").write_text(json.dumps(results, indent=2) + "\n")
    if args.study in ("budget", "all"):
        results = [paired_flight(runs/"deadline_short/pdg", pdg_time_budget_s=b) for b in (.020, .200)]
        (args.output/"budget.json").write_text(json.dumps(results, indent=2) + "\n")
