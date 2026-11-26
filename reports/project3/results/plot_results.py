"""Render the report figures from the curated flight data."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
STYLES = {
    "zemzev": dict(label="ZEM/ZEV", color="#1f5c80"),
    "pdg": dict(label="PDG", color="#ca6117", linestyle="--"),
}


def finish(fig, output, name):
    fig.savefig(output / (name + ".png"), dpi=160)
    plt.close(fig)


def nominal(output):
    trajectory = plt.figure(figsize=(6.3, 4.2), layout="constrained")
    path = trajectory.add_subplot(projection="3d")
    path.set(xlabel="East (m)", ylabel="North (m)", zlabel="Up (m)")
    figures = {}
    for name, titles in {
        "state": ("CG position (m)", "CG velocity (m/s)"),
        "guidance": ("Applied thrust acceleration (m/s²)", "Command direction (unit vector)"),
        "zem_zev": ("Zero-effort miss (m)", "Zero-effort velocity (m/s)"),
    }.items():
        fig, axes = plt.subplots(3, 2, sharex=True, figsize=(9, 6), layout="constrained")
        for col, title in enumerate(titles):
            axes[0, col].set_title(title)
            axes[-1, col].set_xlabel("Time since first landing command (s)")
            for ax, component in zip(axes[:, col], ("East", "North", "Up")):
                ax.set_ylabel(component)
        figures[name] = fig, axes

    costs, axes = plt.subplots(2, 2, sharex=True, figsize=(9, 5.6), layout="constrained")
    for algorithm, style in STYLES.items():
        with np.load(ROOT / "plot_data" / f"nominal_{algorithm}.npz") as h:
            t0 = h["t_control_s"][0]
            control, nodes, diag = (h[key] - t0 for key in ("t_control_s", "t_nodes_s", "diagnostic_time_s"))
            path.plot(*h["position_enu_m"].T, **style)
            for name, clock, fields in (
                ("state", nodes, ("position_enu_m", "velocity_enu_m_s")),
                ("guidance", control, ("acceleration_enu_m_s2", "command_direction_enu")),
                ("zem_zev", diag, ("zem_m", "zev_m_s")),
            ):
                for col, field in enumerate(fields):
                    for row, values in enumerate(h[field].T):
                        figures[name][1][row, col].plot(clock, values, **style)
            axes[0, 0].plot(control, h["command_thrust_n"] / 1000, **style)
            axes[0, 1].plot(control, np.degrees(h["command_tilt_rad"]), **style)
            axes[1, 0].plot(nodes, h["main_propellant_kg"][0] - h["main_propellant_kg"], **style)
            axes[1, 1].plot(control, h["guidance_compute_ms"], **style)
            if algorithm == "zemzev":
                axes[0, 0].fill_between(control, h["thrust_lower_n"] / 1000, h["thrust_upper_n"] / 1000,
                                        color="grey", alpha=.15, label="Engine-on range (ZEM/ZEV)")
                axes[0, 1].plot(control, np.degrees(h["tilt_upper_rad"]), color="grey", ls=":", label="Limit")
    path.legend()
    finish(trajectory, output, "trajectory")
    for name, (fig, panels) in figures.items():
        panels[0, 0].legend()
        finish(fig, output, name)
    for ax, label in zip(axes.flat, ("Command thrust (kN)", "Command tilt (deg)",
                                     "Main propellant used (kg)", "Guidance call (ms)")):
        ax.set_ylabel(label)
    axes[1, 1].axhline(20, color="grey", ls=":", label="20 ms budget")
    axes[1, 1].set_yscale("log")
    for ax in axes[1]:
        ax.set_xlabel("Time since first landing command (s)")
    for ax in axes.flat:
        ax.legend()
    finish(costs, output, "constraints_fuel_timing")


def terminal_errors(output):
    with (ROOT / "flights.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    groups = sorted({(r["suite"], r["case"]) for r in rows})
    index = {key: i for i, key in enumerate(groups)}
    fig, axes = plt.subplots(1, 4, sharey=True, figsize=(12, 7.5), layout="constrained")
    for ax, (key, title, limit) in zip(axes, (
        ("horizontal_position_error_m", "Horizontal position (m)", 5),
        ("vertical_position_error_m", "Vertical position (m)", .5),
        ("horizontal_velocity_error_m_s", "Horizontal velocity (m/s)", 1),
        ("vertical_velocity_error_m_s", "Vertical velocity (m/s)", .5),
    )):
        for i, (algorithm, style) in enumerate(STYLES.items()):
            selected = [r for r in rows if r["algorithm"] == algorithm]
            values = [abs(float(r["terminal_" + key])) for r in selected]
            y = [index[r["suite"], r["case"]] + (i - .5) * .3 for r in selected]
            ax.scatter(values, y, c=style["color"], s=19, marker=("o", "^")[i], label=style["label"])
        ax.axvline(limit, color="grey", ls=":", label="Limit")
        ax.set(xscale="log", title=title, xlabel="Absolute error")
    axes[0].set_yticks(range(len(groups)), [f"{suite} / {case}" for suite, case in groups])
    axes[0].invert_yaxis()
    axes[-1].legend(loc="lower right")
    finish(fig, output, "terminal_errors")


def failures(output):
    with (ROOT / "flights.csv").open() as stream:
        flights = {(r["suite"], r["case"], r["algorithm"]): r for r in csv.DictReader(stream)}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for i, (algorithm, style) in enumerate(STYLES.items()):
        with np.load(ROOT / "plot_data" / f"short_{algorithm}.npz") as h:
            axes[0].plot(h["control_from_contact_s"], h["command_fraction"], **style)
            axes[1].plot(h["sample_from_contact_s"], h["body_tilt_deg"], **style)
        speeds = [float(flights["uncertainty", case, algorithm]["contact_sink_m_s"])
                  for case in ("nominal_s0", "gravity_high")]
        axes[2].bar(np.arange(2) + (i - .5) * .36, speeds, .36, color=style["color"], label=style["label"])
    for ax, label in zip(axes[:2], ("Command / upper thrust", "Body tilt (deg)")):
        ax.set(xlabel="Time from first contact (s)", ylabel=label, title="Short deadline")
        ax.axvline(0, color="grey", ls=":")
    axes[2].set(title="Gravity mismatch", ylabel="Contact descent speed (m/s)", xticks=[0, 1],
                xticklabels=["Nominal", "High gravity"])
    axes[2].axhline(1.5, ls=":", color="grey", label="Target")
    axes[0].legend()
    axes[2].legend()
    finish(fig, output, "failure_cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": .2, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9, "legend.fontsize": 8})
    nominal(output)
    failures(output)
    terminal_errors(output)
