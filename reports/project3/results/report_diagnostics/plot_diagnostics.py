"""Plot archived active-bound and GNSS-step diagnostics without rerunning flights.

With no arguments, read the portable CSVs beside this script. To export them
again, pass --campaign PATH --data-dir PATH; see the results README.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
LAWS = ("zemzev", "pdg")
LABELS = {"zemzev": "ZEM/ZEV", "pdg": "PDG"}
STYLES = {"zemzev": {"color": "0.1", "linestyle": "-"},
          "pdg": {"color": "0.45", "linestyle": "--"}}
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "legend.fontsize": 8, "axes.linewidth": 0.6,
    "lines.linewidth": 1.0, "xtick.direction": "in", "ytick.direction": "in",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_campaign(campaign, output):
    manifest = read_json(campaign / "campaign.json")
    analysis = campaign / manifest["latest_analysis"] / "metrics"
    provenance = {"campaign_id": manifest["campaign_id"],
                  "analysis_id": manifest["latest_analysis"],
                  "source_sha256": manifest["source"]["sha256"],
                  "inputs_sha256": {}, "upper_bound": {}, "navigation": {},
                  "notes": ["Archived data only; no solver or flight was rerun.",
                            "Navigation truth is used only in post-flight diagnostics.",
                            "CG errors use estimated minus actual in the same deck-relative ENU frame."]}

    def source(path):
        provenance["inputs_sha256"][str(path.relative_to(campaign))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    upper_rows, navigation_rows = [], []
    for law in LAWS:
        folder = campaign / "runs/baseline/upper_active" / law
        inputs = read_json(source(folder / "job.json"))["job"]["guidance_input"]
        metrics = read_json(source(folder / "point_mass_metrics.json"))
        with np.load(source(folder / metrics["history_file"])) as history:
            time, state, acceleration = (history[k] for k in ("t", "x", "acceleration"))
        if len(acceleration) == len(time) - 1:
            acceleration = np.vstack((acceleration, acceleration[-1]))
        if state.shape != (len(time), 6) or acceleration.shape != (len(time), 3) or np.any(np.diff(time) <= 0):
            raise ValueError(f"Inconsistent point-mass history for {law}")
        np.testing.assert_allclose(np.linalg.norm(state[-1, :3] - inputs["target_position"]), metrics["position_error_m"], atol=1e-9, rtol=0)
        np.testing.assert_allclose(np.linalg.norm(state[-1, 3:] - inputs["target_velocity"]), metrics["velocity_error_m_s"], atol=1e-9, rtol=0)
        provenance["upper_bound"][law] = {
            "command_model": metrics["command_model"],
            "position_error_m": metrics["position_error_m"],
            "velocity_error_m_s": metrics["velocity_error_m_s"],
            "upper_bound_time_s": metrics["upper_bound_time_s"],
            "target_position_u_m": inputs["target_position"][2],
            "target_velocity_u_m_s": inputs["target_velocity"][2],
            "terminal_pass": metrics["terminal_pass"],
        }
        for t, x, force in zip(time, state, inputs["mass_kg"] * np.linalg.norm(acceleration, axis=1)):
            upper_rows.append(dict(law=law, time_s=t, thrust_n=force,
                                   thrust_max_n=inputs["thrust_max_n"],
                                   position_u_m=x[2], velocity_u_m_s=x[5]))

        folder = campaign / "runs/sensitivity/navigation_step" / law
        job = read_json(source(folder / "job.json"))["job"]
        summary = read_json(source(folder / "flight_summary.json"))
        with np.load(source(analysis / f"sensitivity/navigation_step/{law}_history.npz")) as history:
            time = history["t_control_s"]
            np.testing.assert_array_equal(history["t_nodes_s"][:-1], time)
            np.testing.assert_allclose(history["t_nodes_s"][-1], summary["contact_s"], atol=1e-10, rtol=0)
            actual_p, actual_v = history["position_enu_m"][:-1], history["velocity_enu_m_s"][:-1]
            estimated_p, estimated_v = history["estimated_position_enu_m"], history["estimated_velocity_enu_m_s"]
        if any(a.shape != (len(time), 3) for a in (actual_p, actual_v, estimated_p, estimated_v)) or np.any(np.diff(time) <= 0):
            raise ValueError(f"Inconsistent navigation history for {law}")
        config = job["resolved_config"]
        provenance["navigation"][law] = {
            "seed": job["seed"], "rcs_supply": config["rcs_gas_initial"],
            "gnss_sigma_scale": config["gnss_sigma_scale"],
            "gnss_step": config["faults"]["gnss_step"],
            "blend_start_s": summary["milestones"]["blend_start"]["time_s"],
            "capture_complete_s": summary["milestones"]["capture_complete"]["time_s"],
            "contact_s": summary["contact_s"], "last_control_s": float(time[-1]),
            "last_position_error_u_m": float(estimated_p[-1, 2] - actual_p[-1, 2]),
            "last_velocity_error_u_m_s": float(estimated_v[-1, 2] - actual_v[-1, 2]),
            "contact_down_m_s": -summary["cg_velocity_deck_enu_m_s"][2],
        }
        for t, p, v, ep, ev in zip(time, actual_p, actual_v, estimated_p, estimated_v):
            navigation_rows.append(dict(law=law, time_s=t, actual_cg_u_m=p[2],
                                        estimated_cg_u_m=ep[2], actual_cg_vu_m_s=v[2],
                                        estimated_cg_vu_m_s=ev[2],
                                        position_error_u_m=ep[2] - p[2],
                                        velocity_error_u_m_s=ev[2] - v[2]))
    write_csv(output / "upper_bound_history.csv", upper_rows)
    write_csv(output / "navigation_error_history.csv", navigation_rows)
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def read_series(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if {r["law"] for r in rows} != set(LAWS):
        raise ValueError(f"Expected both guidance laws in {path}")
    result = {}
    for law in LAWS:
        selected = [r for r in rows if r["law"] == law]
        result[law] = {k: np.array([float(r[k]) for r in selected]) for k in rows[0] if k != "law"}
        if np.any(np.diff(result[law]["time_s"]) <= 0) or not all(np.all(np.isfinite(a)) for a in result[law].values()):
            raise ValueError(f"Invalid samples for {law} in {path}")
    return result


def save(fig, output, name):
    fig.savefig(output / (name + ".pdf"))
    fig.savefig(output / (name + ".png"), dpi=600)
    plt.close(fig)


def plot_upper_bound(data, provenance, output):
    fig = plt.figure(figsize=(7.16, 4.15), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    thrust, position, velocity = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    for law in LAWS:
        s, style = data[law], STYLES[law]
        if law == "pdg":
            thrust.step(s["time_s"], s["thrust_n"] / 1000, where="post", label=LABELS[law], **style)
        else:
            thrust.plot(s["time_s"], s["thrust_n"] / 1000, label=LABELS[law], **style)
        position.plot(s["time_s"], s["position_u_m"], **style)
        velocity.plot(s["time_s"], s["velocity_u_m_s"], **style)
        target = provenance["upper_bound"][law]
        np.testing.assert_allclose(abs(s["position_u_m"][-1] - target["target_position_u_m"]), target["position_error_m"], atol=1e-9, rtol=0)
        np.testing.assert_allclose(abs(s["velocity_u_m_s"][-1] - target["target_velocity_u_m_s"]), target["velocity_error_m_s"], atol=1e-9, rtol=0)
    limit = data["zemzev"]["thrust_max_n"][0] / 1000
    thrust.axhline(limit, color="0.25", linestyle=":", linewidth=1, label=f"Upper bound ({limit:g} kN)")
    thrust.set(xlim=(0, 10), ylim=(-30, 760), ylabel="Thrust (kN)", xlabel="Time (s)", title="(a) Thrust command over the full horizon")
    thrust.legend(loc="lower right", frameon=False)
    target = provenance["upper_bound"]["zemzev"]
    for ax, key, column, label, title in [(position, "target_position_u_m", "position_u_m", "Vertical position (m)", "(b) Terminal position"),
                                          (velocity, "target_velocity_u_m_s", "velocity_u_m_s", "Vertical velocity (m/s)", "(c) Terminal velocity")]:
        ax.axhline(target[key], color="0.25", linestyle=":", linewidth=1, label="Target")
        ax.set(xlim=(8, 10.05), xlabel="Time (s)", ylabel=label, title=title)
        values = np.r_[target[key], np.concatenate([s[column][s["time_s"] >= 8] for s in data.values()])]
        margin = max(float(np.ptp(values)) * .08, .1)
        ax.set_ylim(float(values.min()) - margin, float(values.max()) + margin)
    for ax in (thrust, position, velocity):
        ax.grid(color="0.85", linestyle=":", linewidth=0.5)
    save(fig, output, "active_thrust_bound")


def plot_navigation(data, provenance, output):
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.5), layout="constrained", sharex="col")
    marks = provenance["navigation"]
    first, last = min(s["time_s"][0] for s in data.values()), max(m["contact_s"] for m in marks.values())
    zoom_start = min(m["blend_start_s"] for m in marks.values()) - 1
    step_start, step_end, _ = marks["zemzev"]["gnss_step"]
    for row, key in enumerate(("position_error_u_m", "velocity_error_u_m_s")):
        for col in (0, 1):
            ax = axes[row, col]
            ax.axvspan(step_start, min(step_end, last), color="0.94", zorder=-2)
            ax.axhline(0, color="0.5", linestyle=":", linewidth=0.6)
            for law in LAWS:
                s = data[law]
                ax.plot(s["time_s"], s[key], label=LABELS[law], **STYLES[law])
                # Each marker uses that flight's recorded transition epoch.
                for event, marker in (("blend_start_s", "o"), ("capture_complete_s", "s")):
                    stamp = marks[law][event]
                    ax.plot(stamp, np.interp(stamp, s["time_s"], s[key]), marker,
                            color=STYLES[law]["color"], ms=3.5)
                    ax.axvline(stamp, color=STYLES[law]["color"], linestyle=":" if event == "blend_start_s" else "-.", linewidth=0.6)
            ax.axvline(last, color="0.1", linestyle="--", linewidth=0.7)
            ax.set_xlim(first if col == 0 else zoom_start, last + .35)
            ax.grid(color="0.83", linestyle=":", linewidth=0.5)
            if col == 1:
                values = np.concatenate([s[key][s["time_s"] >= zoom_start] for s in data.values()])
                margin = max(float(np.ptp(values)) * .18, .002)
                ax.set_ylim(float(values.min()) - margin, float(values.max()) + margin)
    axes[0, 0].set_title("(a) Full landing interval")
    axes[0, 1].set_title("(b) Terminal capture")
    axes[0, 0].set_ylabel("CG height error (m)")
    axes[1, 0].set_ylabel("CG upward velocity error (m/s)")
    for ax in axes[-1]:
        ax.set_xlabel("Mission time (s)")
    axes[0, 0].legend(loc="lower right", frameon=False)
    axes[0, 0].annotate("GNSS step on", (step_start, 0), xytext=(step_start + 1, -.6),
                        arrowprops={"arrowstyle": "-", "linewidth": .6}, fontsize=8)
    axes[1, 1].legend(handles=[
        Line2D([], [], color="0.2", marker="o", linestyle=":", ms=3.5, label="Capture entry"),
        Line2D([], [], color="0.2", marker="s", linestyle="-.", ms=3.5, label="Full capture"),
        Line2D([], [], color="0.2", linestyle="--", label="First contact"),
    ], loc="lower left", fontsize=7, facecolor="white", edgecolor="none", framealpha=.9)
    save(fig, output, "navigation_capture_errors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, help="Export the original campaign histories before plotting")
    parser.add_argument("--data-dir", type=Path, default=HERE)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output = args.output_dir or args.data_dir
    args.data_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    if args.campaign:
        export_campaign(args.campaign, args.data_dir)
    provenance = read_json(args.data_dir / "provenance.json")
    plot_upper_bound(read_series(args.data_dir / "upper_bound_history.csv"), provenance, output)
    plot_navigation(read_series(args.data_dir / "navigation_error_history.csv"), provenance, output)
    print(f"Wrote active-bound and navigation-error figures to {output}")


if __name__ == "__main__":
    main()
