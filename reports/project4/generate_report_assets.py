"""Capture Project 4 evidence from flight logs and render the report assets."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SIMULATOR = HERE.parents[1] / "simulator"
sys.path.insert(0, str(SIMULATOR))

from analysis.project4 import read_experiment
from analysis.project4_metrics import compare_runs, tracking_metrics, wall_statistics
from f9sim.earth import Earth, ecef_to_geodetic, enu_axes
from f9sim.missions import Mission

CONTROLLERS = ("baseline", "lqr", "mpc")
CASES = ("nominal", "tvc_rate_limit", "inertia_mismatch")
LABELS = ("Baseline", "LQR", "MPC")
COLORS = ("#546679", "#1767a3", "#b44829")
STYLES = ("-", "--", "-.")
ONLINE_SUFFIX = Path("runs/sensitivity/nominal/pdg")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def online_evidence(online_root):
    names = ("baseline", "baseline_repeat", "lqr", "mpc")
    entries = {}
    for name in names:
        run = online_root / name / ONLINE_SUFFIX
        log = read_json(run / "landing_control.json")
        entries[name] = (log, read_json(run / "flight_summary.json"),
                         read_json(run / "pdg_events.json"))
    first = entries["baseline"][0]
    if any(log["landing_entry_state"] != first["landing_entry_state"]
           for log, _, _ in entries.values()):
        raise ValueError("Online runs have different landing-entry states")
    end = min(log["contact_s"] - log["ticks"][0]["time_s"]
              for log, _, _ in entries.values())
    result = {"common_window_s": [0.0, end], "runs": {}}
    for name, (log, summary, events) in entries.items():
        result["runs"][name] = {
            "outcome": summary["outcome"],
            "miss_m": summary["miss"],
            "horizontal_speed_m_s": summary["v_lat"],
            "sink_speed_m_s": summary["v_sink"],
            "assessment": summary["assessment"],
            "pdg_attempts": len(events),
            "pdg_accepted": sum(event["accepted"] for event in events),
            "common_tracking": tracking_metrics(log["ticks"], 0.0, end),
            "source_sha256": {filename: digest(online_root / name / ONLINE_SUFFIX / filename)
                              for filename in ("landing_control.json", "flight_summary.json", "pdg_events.json")},
        }
    log, _, events = entries["mpc"]
    event_times = {event["time_s"] for event in events}
    result["mpc_timing"] = {}
    for label, replanning in (("pdg_tick", True), ("other_tick", False)):
        ticks = [tick for tick in log["ticks"] if "mpc" in tick
                 and (tick["time_s"] in event_times) == replanning]
        result["mpc_timing"][label] = {
            "attempts": len(ticks),
            "over_budget": sum(tick["mpc"]["over_budget"] for tick in ticks),
            "fallbacks": sum(tick["mpc"]["fallback"] for tick in ticks),
            "cycles_over_20_ms": sum(tick["control_cycle_wall_s"] > .02 for tick in ticks),
            "qp": wall_statistics([tick["mpc"]["wall_s"] for tick in ticks]),
            "cycle": wall_statistics([tick["control_cycle_wall_s"] for tick in ticks]),
        }
    return result


def projected_lean(ticks, field, basis):
    earth = Earth()
    axis_enu = np.array([basis @ earth.eci_to_ecef_vec(row["time_s"], row[field])
                         for row in ticks])
    return np.rad2deg(np.arctan2(axis_enu[:, :2], axis_enu[:, 2:]))


def capture(output, baseline_root, designs_root, online_root):
    runs, paths = [], []
    for case in CASES:
        for controller in CONTROLLERS:
            path = (baseline_root if controller == "baseline" else designs_root / controller) / case
            settings, log = read_experiment(path)
            if (settings["case"], settings["controller"]) != (case, controller):
                raise ValueError(f"Unexpected case or controller in {path}")
            runs.append((settings, log))
            paths.append(path)

    evidence = compare_runs(runs)
    start, end = evidence["common_window_s"]
    mission = Mission(runs[0][0]["mission"])
    lat, lon, _ = ecef_to_geodetic(*mission.landing_ecef())
    frame = enu_axes(lat, lon)
    samples = {}
    for (settings, log), path, record in zip(runs, paths, evidence["runs"]):
        ticks = [row for row in log["ticks"] if start <= row["landing_elapsed_s"] < end]
        prefix = settings["case"] + "_" + settings["controller"]
        samples[prefix + "_time"] = [row["landing_elapsed_s"] for row in ticks]
        fields = ("body_axis_error_rad",)
        if settings["case"] == "nominal":
            fields += ("thrust_direction_error_rad", "gimbal_request_rad",
                       "gimbal_command_rad", "gimbal_actual_rad")
        for field in fields:
            samples[prefix + "_" + field.removesuffix("_rad")] = np.rad2deg(
                np.array([row[field] for row in ticks], dtype=float))
        if settings["case"] == "nominal":
            samples[prefix + "_reference_lean"] = projected_lean(ticks, "reference_axis_eci", frame)
            samples[prefix + "_body_lean"] = projected_lean(ticks, "body_axis_eci", frame)
        f = read_json(path / "flight_summary.json")
        record["max_commanded_gimbal_deg"] = float(np.rad2deg(
            np.max(np.abs([row["gimbal_command_rad"] for row in ticks]))))
        record["touchdown"] = {"miss_m": f["miss"], "horizontal_speed_m_s": f["v_lat"],
                               "sink_speed_m_s": f["v_sink"]}
        record["source_sha256"] = {name: digest(path / name) for name in
                                   ("landing_control.json", "settings.json", "flight_summary.json")}
    evidence["mission"] = runs[0][0]["mission"]
    evidence["seed"] = runs[0][0]["seed"]
    evidence["online"] = online_evidence(online_root)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "plot_data.npz", **samples)
    evidence["plot_data_sha256"] = digest(output / "plot_data.npz")
    (output / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


def save(fig, folder, name):
    fig.savefig(folder / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot_assets(samples, evidence, folder):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "axes.grid": True, "grid.alpha": .19,
                         "grid.linewidth": .65, "legend.frameon": False,
                         "figure.constrained_layout.use": True})
    start, end = evidence["common_window_s"]
    records = {(row["case"], row["controller"]): row for row in evidence["runs"]}

    def signals(case, field):
        for controller, label, color, style in zip(CONTROLLERS, LABELS, COLORS, STYLES):
            key = case + "_" + controller
            yield samples[key + "_time"], samples[key + "_" + field], label, color, style

    def lines(ax, case, field, component=None):
        for time, values, label, color, style in signals(case, field):
            ax.plot(time, values if component is None else values[:, component],
                    label=label, color=color, ls=style, lw=1.25)

    def clock(ax, left=start):
        ax.set(xlim=(left, end), xlabel="Time from landing entry (s)")

    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.16))
    for component, (ax, direction) in enumerate(zip(axs, ("East", "North"))):
        ax.plot(samples["nominal_baseline_time"], samples["nominal_baseline_reference_lean"][:, component],
                color="#171e23", lw=1.05, ls=":", label="Reference")
        lines(ax, "nominal", "body_lean", component)
        ax.set(ylabel=f"{direction} lean (°)")
        clock(ax, 21)
    axs[0].legend(ncol=2, loc="lower left", fontsize=8, borderaxespad=.25)
    save(fig, folder, "01_reference_tracking")

    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.11))
    for ax, field, title in zip(axs, ("body_axis_error", "thrust_direction_error"),
                                ("Body-axis error (°)", "Thrust-direction error (°)")):
        lines(ax, "nominal", field)
        clock(ax)
        ax.set(ylabel=title, ylim=(0, None))
    axs[0].legend(ncol=3, loc="upper left", fontsize=8, borderaxespad=.25)
    save(fig, folder, "02_nominal_errors")

    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.55), sharey=True)
    for ax, controller, label in zip(axs, CONTROLLERS, LABELS):
        key = "nominal_" + controller
        time = samples[key + "_time"]
        for field, text, color, style, lw in (
            ("gimbal_request", "Request", "#915c11", ":", 1.5),
            ("gimbal_command", "Command", "#21699b", "--", 1.3),
            ("gimbal_actual", "Actual", "#161d23", "-", 1.1),
        ):
            ax.plot(time, samples[key + "_" + field][:, 1], label=text, color=color, ls=style, lw=lw)
        request = samples[key + "_gimbal_request"][:, 1]
        for sign, marker in ((1, "^"), (-1, "v")):
            outside = (time >= 22) & (sign * request > 10)
            ax.scatter(time[outside], np.full(outside.sum(), sign * 9.45), marker=marker,
                       color="#915c11", s=9, zorder=4)
        for bound in (-5, 5):
            ax.axhline(bound, color="#717b85", lw=.7, alpha=.75)
        clock(ax, 22)
        ax.set_title(label, fontsize=10, pad=4)
        ax.set_ylim(-10, 10)
        ax.set_yticks([-10, -5, 0, 5, 10])
    axs[0].set_ylabel("Pitch gimbal $g_z$ (°)")
    axs[0].legend(loc="upper left", fontsize=7.8, borderaxespad=.25)
    save(fig, folder, "03_gimbal_response")

    for case, filename, rate in (
        ("tvc_rate_limit", "04_rate_limited", True),
        ("inertia_mismatch", "05_inertia_mismatch", False),
    ):
        fig, (ax, bars) = plt.subplots(1, 2, figsize=(7.1, 2.48), gridspec_kw={"width_ratios": (1.5, 1)})
        lines(ax, case, "body_axis_error")
        clock(ax, 21)
        ax.set(ylabel="Body-axis error (°)", ylim=(0, None))
        ax.legend(ncol=3, loc="upper left", fontsize=8, borderaxespad=.25)
        for offset, condition, label, hatch, color in (
            (-.18, "nominal", "Nominal", "///", "#dce7ef"),
            (.18, case, "7.5°/s" if rate else "Inertia +20%", "", "#597b96"),
        ):
            metrics = [records[condition, ctrl]["metrics"] for ctrl in CONTROLLERS]
            values = ([100 * m["saturation"]["rate"]["fraction"] for m in metrics] if rate
                      else [m["body_axis"]["rms_deg"] for m in metrics])
            group = bars.bar(np.arange(3) + offset, values, .34, label=label, color=color,
                             edgecolor="#49647b", linewidth=.65, hatch=hatch)
            bars.bar_label(group, fmt="%.1f" if rate else "%.3f", fontsize=7, padding=1)
        bars.set(xticks=np.arange(3), xticklabels=LABELS, ylim=(0, 37 if rate else .54),
                 ylabel="Rate-limited time (%)" if rate else "Body-axis RMS (°)")
        bars.grid(axis="x", visible=False)
        bars.legend(ncol=2, loc="upper center", fontsize=8)
        save(fig, folder, filename)


def write_tables(evidence, output):
    labels = dict(zip(CONTROLLERS, LABELS))
    csv_rows, tex_rows = [], []
    for row in evidence["runs"]:
        metrics = row["metrics"]
        mpc = row.get("mpc")
        csv_rows.append({
            "case": row["case"], "controller": row["controller"], "outcome": row["outcome"],
            "body_axis_rms_deg": metrics["body_axis"]["rms_deg"],
            "body_axis_max_deg": metrics["body_axis"]["max_deg"],
            "thrust_rms_deg": metrics["thrust_direction"]["rms_deg"],
            "thrust_max_deg": metrics["thrust_direction"]["max_deg"],
            "gimbal_command_peak_deg": row["max_commanded_gimbal_deg"],
            "gimbal_peak_deg": metrics["max_actual_gimbal_deg"],
            **{name + "_limited_pct": 100 * metrics["saturation"][name]["fraction"]
               for name in ("angle", "rate", "any")},
            "qp_attempts": mpc["attempts"] if mpc else None,
            "qp_p95_ms": mpc["qp_wall_time"]["p95_ms"] if mpc else None,
            "qp_max_ms": mpc["qp_wall_time"]["max_ms"] if mpc else None,
            "qp_over_budget": mpc["over_budget_count"] if mpc else None,
            "qp_fallbacks": mpc["fallback_count"] if mpc else None,
            "cycles_over_period": mpc["cycles_over_period"] if mpc else None,
            **row["touchdown"],
        })
        if row["controller"] == "baseline":
            if tex_rows:
                tex_rows.append(r"\addlinespace[3pt]")
            condition = {"nominal": "Nominal", "tvc_rate_limit": "7.5$^\\circ$/s",
                         "inertia_mismatch": "$I_{\\mathrm{true}}$ +20\\%"}[row["case"]]
        else:
            condition = ""
        c = csv_rows[-1]
        timing = f'{c["qp_p95_ms"]:.3f} / {c["qp_fallbacks"]}' if mpc else "--"
        tex_rows.append(" & ".join((
            condition, labels[row["controller"]],
            f'{c["body_axis_rms_deg"]:.3f} / {c["body_axis_max_deg"]:.3f}',
            f'{c["thrust_rms_deg"]:.3f}', f'{c["gimbal_command_peak_deg"]:.3f} / {c["gimbal_peak_deg"]:.3f}',
            f'{c["angle_limited_pct"]:.2f} / {c["rate_limited_pct"]:.2f}',
            f'{c["any_limited_pct"]:.2f}', timing,
        )) + r" \\")
    table_body = "\n".join(tex_rows)
    (output / "metrics_table.tex").write_text(
        "\\newcommand{\\metricsrows}{%\n" + table_body + "\n}\n", encoding="utf-8")
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--designs", type=Path)
    parser.add_argument("--online", type=Path)
    args = parser.parse_args()
    inputs = (args.baseline, args.designs, args.online)
    if any(inputs):
        if not all(inputs):
            parser.error("--baseline, --designs and --online must be supplied together")
        capture(args.output, *inputs)
    evidence = read_json(args.output / "evidence.json")
    plot_path = args.output / "plot_data.npz"
    if digest(plot_path) != evidence["plot_data_sha256"]:
        raise ValueError("Plot samples do not match the captured evidence")
    figures = args.output / "figures"
    figures.mkdir(exist_ok=True)
    with np.load(plot_path, allow_pickle=False) as samples:
        plot_assets(samples, evidence, figures)
    write_tables(evidence, args.output)


if __name__ == "__main__":
    main()
