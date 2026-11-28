"""Generate the SLSQP/LCvx report figures from the archived flight data.

Run from the simulator directory in the project's Linux environment:
    .venv/bin/python ../reports/project3/results/lcvx_comparison/plot_planner_comparison.py

The script reads deadline_short.json only; it does not run the simulator or
modify the guidance algorithms. PDF figures are used by the LaTeX report and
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
COLORS = {"slsqp": "#1f5c80", "lcvx": "#ca6117"}
LABELS = {"slsqp": "SLSQP", "lcvx": "LCvx"}


def load_records(path: Path) -> dict[str, dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Expected a list of planner records in {path}")

    indexed = {record["solver"].lower(): record for record in records}
    missing = {"slsqp", "lcvx"} - indexed.keys()
    if missing:
        raise ValueError(f"Missing planner records: {', '.join(sorted(missing))}")

    reference = indexed["slsqp"]
    for solver, record in indexed.items():
        if record["case"] != reference["case"] or record["seed"] != reference["seed"]:
            raise ValueError("The planner records do not describe the same case and seed")
        counts = record["statuses"]
        total = sum(int(counts.get(key, 0)) for key in ("valid", "timeout", "infeasible"))
        if total != int(record["attempts"]):
            raise ValueError(
                f"{solver}: status counts ({total}) do not match attempts ({record['attempts']})"
            )
    return indexed


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_planner_outcomes(records: dict[str, dict], output_dir: Path) -> None:
    order = ("slsqp", "lcvx")
    status_specs = (
        ("valid", "Accepted", "#3b8f75"),
        ("timeout", "Timeout", "#d6a343"),
        ("infeasible", "Infeasible", "#8b9299"),
    )
    y_positions = (1, 0)

    fig, (ax_outcomes, ax_timing) = plt.subplots(
        1, 2, figsize=(7.0, 2.85),
        gridspec_kw={"width_ratios": [1.55, 1]},
        layout="constrained",
    )

    for y, solver in zip(y_positions, order):
        record = records[solver]
        left = 0
        for key, label, color in status_specs:
            value = int(record["statuses"].get(key, 0))
            ax_outcomes.barh(
                y, value, left=left, height=0.48, color=color,
                edgecolor="white", linewidth=0.8,
                label=label if solver == order[0] else None,
            )
            if value >= 8:
                ax_outcomes.text(
                    left + value / 2, y, str(value), ha="center", va="center",
                    fontsize=9, fontweight="bold",
                    color="#242424" if key == "timeout" else "white",
                )
            left += value
        ax_outcomes.text(123, y, f"{record['attempts']} attempts", va="center", fontsize=8)

    ax_outcomes.set_yticks(y_positions, [LABELS[s] for s in order])
    ax_outcomes.set_xlim(0, 150)
    ax_outcomes.set_xticks((0, 20, 40, 60, 80, 100, 120))
    ax_outcomes.set_xlabel("Replanning attempts")
    ax_outcomes.set_title("Outcome of 121 attempts", loc="left", fontweight="bold")
    ax_outcomes.grid(axis="x", alpha=0.22)
    ax_outcomes.set_axisbelow(True)
    ax_outcomes.legend(
        ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.34),
        frameon=False, fontsize=8,
    )
    ax_outcomes.spines[["top", "right", "left"]].set_visible(False)

    times = [float(records[solver]["max_full_ms"]) for solver in order]
    bars = ax_timing.barh(
        y_positions, times, height=0.48,
        color=[COLORS[solver] for solver in order], edgecolor="white",
    )
    ax_timing.axvline(
        20, color="#9a4545", linestyle="--", linewidth=1.4,
        label="20 ms criterion",
    )
    ax_timing.set_yticks(y_positions, [LABELS[s] for s in order])
    ax_timing.set_xlim(0, 46)
    ax_timing.set_xlabel("Maximum full guidance-call time (ms)")
    ax_timing.set_title("Maximum measured call time", loc="left", fontweight="bold")
    ax_timing.grid(axis="x", alpha=0.22)
    ax_timing.set_axisbelow(True)
    ax_timing.legend(loc="lower right", frameon=False, fontsize=8)
    ax_timing.spines[["top", "right", "left"]].set_visible(False)
    for bar, value in zip(bars, times):
        ax_timing.text(
            value + 0.7, bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}", va="center", fontsize=9, fontweight="bold",
        )

    fig.suptitle("Short-deadline planner performance - seed 0", fontsize=12, fontweight="bold")
    save_figure(fig, output_dir, "planner_timing_outcomes")


def plot_touchdown_performance(records: dict[str, dict], output_dir: Path) -> None:
    order = ("slsqp", "lcvx")
    y_positions = (1, 0)
    metrics = (
        ("horizontal_m_s", "Horizontal contact speed", "m/s", 1.0, "Maximum: 1 m/s"),
        ("sink_m_s", "Downward contact speed", "m/s", (1.0, 2.0), "Accepted range: 1-2 m/s"),
        ("miss_m", "Horizontal position miss", "m", 5.0, "Maximum: 5 m"),
    )

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.85), layout="constrained")
    for ax, (key, title, unit, limit, limit_label) in zip(axes, metrics):
        values = [float(records[solver][key]) for solver in order]
        bars = ax.barh(
            y_positions, values, height=0.48,
            color=[COLORS[solver] for solver in order], edgecolor="white",
        )

        if isinstance(limit, tuple):
            lower, upper = limit
            ax.axvspan(lower, upper, color="#3b8f75", alpha=0.16)
            ax.axvline(lower, color="#3b8f75", linestyle="--", linewidth=1.1)
            ax.axvline(upper, color="#3b8f75", linestyle="--", linewidth=1.1)
            ax.set_xlim(0, max(values) * 1.33)
        else:
            ax.axvline(limit, color="#9a4545", linestyle="--", linewidth=1.4)
            ax.set_xlim(0, max(values) * 1.33)

        ax.set_yticks(y_positions, [LABELS[solver] for solver in order])
        ax.set_xlabel(unit)
        ax.set_title(f"{title}\n{limit_label}", fontsize=8.8, fontweight="bold", loc="left")
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        for bar, value in zip(bars, values):
            ax.text(
                value + max(values) * 0.025,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}", va="center", fontsize=9, fontweight="bold",
            )

    fig.suptitle("First-contact performance against acceptance limits", fontsize=12, fontweight="bold")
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
