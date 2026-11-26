"""Render the report's comparison figures from the accompanying CSV files."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
directory = parser.parse_args().data_dir
with (directory / "descent_profiles.csv").open(newline="") as stream:
    samples = list(csv.DictReader(stream))

profiles = [("nominal", "SAOCOM-1A"), ("crs11", "CRS-11"), ("asds_ref", "ASDS reference")]
styles = [("zemzev", "ZEM/ZEV", "#005a75", "-"), ("pdg", "PDG", "#ae5117", "--")]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), sharex=True, sharey=True)
for ax, (case, name) in zip(axes, profiles):
    for law, label, color, linestyle in styles:
        rows = [s for s in samples if s["case"] == case and s["algorithm"] == law]
        t = [float(s["time_from_contact_s"]) for s in rows]
        v = [float(s["sink_speed_m_s"]) for s in rows]
        ax.plot(t, v, color=color, ls=linestyle, lw=1.9, label=label)
    ax.axhline(1.5, ls=":", lw=1.2, color="#38434a", label="Contact target")
    ax.set_title(name, fontsize=10)
    ax.set_xlim(-8.1, 0.25)
    ax.set_xticks([-8, -6, -4, -2, 0])
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(labelsize=8)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", lw=.4, alpha=.4)
axes[0].set_ylabel("CG descent speed (m/s)", fontsize=9)
fig.supxlabel("Time relative to first contact (s)", fontsize=9, y=.17)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
           frameon=False, fontsize=8, bbox_to_anchor=(.5, -.008))
fig.subplots_adjust(left=.095, right=.985, top=.885, bottom=.32, wspace=.17)
fig.savefig(directory / "recovery_profiles.pdf", metadata={"CreationDate": None})

with (directory / "short_deadline_replans.csv").open(newline="") as stream:
    replans = list(csv.DictReader(stream))
fig, ax = plt.subplots(figsize=(6.5, 2.35))
for status, label, marker, color in [
    ("valid", "Accepted", "o", "#005a75"),
    ("timeout", "Timeout", "x", "#ac4915"),
    ("infeasible", "Infeasible", "^", "#5a546f"),
]:
    attempts = [r for r in replans if r["status"] == status]
    ax.scatter([float(r["mission_time_s"]) for r in attempts],
               [float(r["planner_elapsed_ms"]) for r in attempts],
               s=16, marker=marker, color=color, label=label)
ax.axhline(20, color="#38434a", lw=1, ls=":", label="20 ms budget")
ax.set(xlabel="Mission time (s)", ylabel="Planner time (ms)")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", lw=.4, alpha=.4)
fig.legend(*ax.get_legend_handles_labels(), ncol=4, fontsize=8, loc="lower center",
           frameon=False)
fig.subplots_adjust(left=.11, right=.98, top=.94, bottom=.36)
fig.savefig(directory / "short_deadline_replans.pdf", metadata={"CreationDate": None})
