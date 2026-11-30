"""Generate the SLSQP/LCvx report figures from the archived flight data.

Run from the simulator directory in the project's Linux environment:
    .venv/bin/python ../reports/project3/results/lcvx_comparison/plot_planner_comparison.py

The script defaults to deadline_short.json and accepts paired flight records
with --input. PDF figures are used by the LaTeX report and
PNG files are included as convenient previews.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "deadline_short.json"
# Two-column IEEE figure width, with an embedded Times-compatible serif font.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.6,
    "lines.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "hatch.linewidth": 0.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
COLORS = {"slsqp": "white", "lcvx": "0.8"}
HATCHES = {"slsqp": "///", "lcvx": ".."}
LABELS = {"slsqp": "SLSQP", "lcvx": "LCvx"}


def load_records(path: Path) -> dict[str, dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Expected a list of planner records in {path}")

    indexed = {record["solver"].lower(): record for record in records}
    if len(indexed) != len(records):
        raise ValueError("Expected one record per solver")
    missing = {"slsqp", "lcvx"} - indexed.keys()
    if missing:
        raise ValueError(f"Missing planner records: {', '.join(sorted(missing))}")

    reference = indexed["slsqp"]
    for solver, record in indexed.items():
        if record["case"] != reference["case"] or record["seed"] != reference["seed"]:
            raise ValueError("The planner records do not describe the same case and seed")
        counts = record["statuses"]
        if int(counts.get("valid", 0)) != int(record["accepted"]):
            raise ValueError(f"{solver}: valid count does not match accepted plans")
        total = sum(int(counts.get(key, 0)) for key in ("valid", "timeout", "infeasible"))
        if total != int(record["attempts"]):
            raise ValueError(
                f"{solver}: status counts ({total}) do not match attempts ({record['attempts']})"
            )
    return indexed


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.pdf")
    fig.savefig(output_dir / f"{stem}.png", dpi=600)
    plt.close(fig)


def plot_planner_outcomes(records: dict[str, dict], output_dir: Path) -> None:
    order = ("slsqp", "lcvx")
    status_specs = (
        ("valid", "Accepted", "white", "///"),
        ("timeout", "Timeout", "0.9", "..."),
        ("infeasible", "Infeasible", "0.7", "xxx"),
    )
    y_positions = (1, 0)
    max_attempts = max(records[solver]["attempts"] for solver in order)
    count_scale = max(max_attempts, 1)

    fig, (ax_outcomes, ax_timing) = plt.subplots(
        1, 2, figsize=(7.16, 2.6),
        gridspec_kw={"width_ratios": [1.55, 1]},
        layout="constrained",
    )

    for y, solver in zip(y_positions, order):
        record = records[solver]
        left = 0
        for key, label, color, hatch in status_specs:
            value = int(record["statuses"].get(key, 0))
            ax_outcomes.barh(
                y, value, left=left, height=0.48, color=color,
                edgecolor="black", linewidth=0.6, hatch=hatch,
                label=label if solver == order[0] else None,
            )
            if value >= 8:
                ax_outcomes.text(
                    left + value / 2, y, str(value), ha="center", va="center",
                    fontsize=9, color="black",
                    bbox={"facecolor": color, "edgecolor": "none", "pad": 0.5},
                )
            left += value
        ax_outcomes.text(
            record["attempts"] + count_scale * 0.02, y,
            f"{record['attempts']} attempts", va="center", fontsize=9,
        )

    ax_outcomes.set_yticks(y_positions, [LABELS[s] for s in order])
    ax_outcomes.set_xlim(0, count_scale * 1.30)
    ax_outcomes.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax_outcomes.set_xlabel("Replanning attempts\n(a) Replanning outcomes")
    ax_outcomes.grid(axis="x", color="0.85", linestyle=":", linewidth=0.5)
    ax_outcomes.set_axisbelow(True)
    ax_outcomes.legend(
        ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0),
        frameon=False, fontsize=9,
    )

    times = [float(records[solver]["max_full_ms"]) for solver in order]
    bars = ax_timing.barh(
        y_positions, times, height=0.48,
        color=[COLORS[solver] for solver in order], edgecolor="black",
        linewidth=0.6, hatch=[HATCHES[solver] for solver in order],
    )
    ax_timing.axvline(
        20, color="black", linestyle="--", linewidth=0.8,
        label="20 ms criterion",
    )
    ax_timing.set_yticks(y_positions, [LABELS[s] for s in order])
    time_scale = max(20, *times)
    ax_timing.set_xlim(0, time_scale * 1.25)
    ax_timing.set_xlabel("Maximum full guidance-call time (ms)\n(b) Measured call time")
    ax_timing.grid(axis="x", color="0.85", linestyle=":", linewidth=0.5)
    ax_timing.set_axisbelow(True)
    ax_timing.legend(loc="lower right", frameon=False, fontsize=9)
    for bar, value in zip(bars, times):
        ax_timing.text(
            value + time_scale * 0.02, bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}", va="center", fontsize=9,
        )

    reference = records[order[0]]
    fig.suptitle(
        f"{reference['case']}, seed {reference['seed']}",
        fontsize=9,
    )
    save_figure(fig, output_dir, "planner_timing_outcomes")


def plot_touchdown_performance(records: dict[str, dict], output_dir: Path) -> None:
    order = ("slsqp", "lcvx")
    y_positions = (1, 0)
    metrics = (
        ("horizontal_m_s", "(a) Horizontal speed", "m/s", 1.0),
        ("sink_m_s", "(b) Downward speed", "m/s", (1.0, 2.0)),
        ("miss_m", "(c) Horizontal miss", "m", 5.0),
    )

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.6), layout="constrained")
    for ax, (key, title, unit, limit) in zip(axes, metrics):
        values = [float(records[solver][key]) for solver in order]
        bars = ax.barh(
            y_positions, values, height=0.48,
            color=[COLORS[solver] for solver in order], edgecolor="black",
            linewidth=0.6, hatch=[HATCHES[solver] for solver in order],
        )

        if isinstance(limit, tuple):
            lower, upper = limit
            ax.axvspan(lower, upper, color="0.9", zorder=0)
            ax.axvline(lower, color="black", linestyle="--", linewidth=0.8)
            ax.axvline(upper, color="black", linestyle="--", linewidth=0.8)
            axis_max = max(upper, *values)
        else:
            ax.axvline(limit, color="black", linestyle="--", linewidth=0.8)
            axis_max = max(limit, *values)

        ax.set_xlim(min(0, *values), axis_max * 1.33)
        ax.set_yticks(y_positions, [LABELS[solver] for solver in order])
        ax.set_xlabel(f"{title} ({unit})")
        ax.grid(axis="x", color="0.85", linestyle=":", linewidth=0.5)
        ax.set_axisbelow(True)
        for bar, value in zip(bars, values):
            ax.text(
                value + axis_max * 0.025,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}", va="center", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
            )

    reference = records[order[0]]
    fig.suptitle(
        f"{reference['case']}, seed {reference['seed']} (dashed lines mark acceptance limits)",
        fontsize=9,
    )
    save_figure(fig, output_dir, "planner_touchdown_performance")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Archived planner comparison JSON")
    parser.add_argument("--output-dir", type=Path, default=HERE, help="Directory for PDF and PNG figures")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(args.input)
    plot_planner_outcomes(records, args.output_dir)
    plot_touchdown_performance(records, args.output_dir)
    print(f"Generated planner comparison figures in {args.output_dir}")


if __name__ == "__main__":
    main()
