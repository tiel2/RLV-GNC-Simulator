"""Extract matched-entry observations and render landing traces for the report.

With no arguments, redraw the figure from the two published tables. To
regenerate the tables pass the reference campaign and the directory containing
the six outputs from analysis.project3_landing_input_check.
"""
import argparse
import csv
import json
from pathlib import Path
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
CASES = {"nominal": "SAOCOM-1A", "crs11": "CRS-11", "asds_ref": "Downrange deck"}


def read_json(path):
    return json.loads(path.read_text())


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract_case(campaign, analysis, case, law, plan, exact):
    run = campaign / "runs" / "sensitivity" / case / law
    rows = read_json(run / "guidance_log.json")
    summary = read_json(run / "flight_summary.json")
    with (run / "flight.pkl").open("rb") as stream:
        native = pickle.load(stream)["series"]
    with np.load(analysis / "metrics" / "sensitivity" / case / f"{law}_history.npz") as history:
        time = history["t_control_s"]
        vz = history["velocity_enu_m_s"][:-1, 2]
        accel = history["acceleration_enu_m_s2"]
        active = history["engine_active"]
        thrust = history["command_thrust_n"]
        delivered = history["delivered_thrust_n"]
    np.testing.assert_allclose(time, [r["time_s"] for r in rows], rtol=0, atol=1e-9)
    assert exact["case"] == case and exact["algorithm"] == law
    np.testing.assert_allclose(time[0], exact["matched_entry_time_s"], rtol=0, atol=1e-8)
    # The native logger runs after integration. Match each frame to the last
    # strictly earlier control command and verify all three acceleration axes.
    frame = np.flatnonzero((native["guidance_active"] > 0) & np.isfinite(native["guidance_accel_raw"][:, 2]))
    stamp = np.round(native["t"][frame].astype(float), 4)
    control = np.searchsorted(np.round(time, 4), stamp, side="left") - 1
    if np.any(control < 0) or np.any(stamp - time[control] > 0.0201):
        raise ValueError("unmatched native command frame")
    actual = native["guidance_accel"][frame]
    np.testing.assert_allclose(actual, accel[control], rtol=0, atol=2e-6)
    raw, limited = (native[key][frame] for key in ("guidance_accel_raw", "guidance_accel_limited"))
    primary = active[control] & np.array([rows[k]["capture_weight"] > 0 for k in control])
    inverted = np.flatnonzero(primary & (raw[:, 2] < 0) & (limited[:, 2] > 0) & (actual[:, 2] > 0))
    clipped = np.flatnonzero(primary & (np.linalg.norm(limited - raw, axis=1) > 1e-3))
    elapsed = time - time[0]
    # The first PDG plan is a common reference for the two laws. Velocity is
    # linear between nodes under the plan's zero-order-held acceleration.
    vp = np.interp(time, plan["time_s"], plan["velocity_m_s"][:, 2], right=np.nan)
    gap = (vz - vz[0]) - (vp - vp[0])
    slow = np.flatnonzero(gap > 0.5)
    up = np.flatnonzero(vz >= 0)
    off = np.flatnonzero(~active)[0]
    cutoff = elapsed[off]
    summary_row = {
        "case": case, "algorithm": law, "entry_mission_s": time[0],
        "slower_than_entry_plan_0p5_s": elapsed[slow[0]] if slow.size else None,
        "first_primary_clip_s": elapsed[control[clipped[0]]] if clipped.size else None,
        "first_primary_vertical_reversal_s": elapsed[control[inverted[0]]] if inverted.size else None,
        "vertical_speed_gap_at_command_reversal_m_s": gap[control[inverted[0]]] if inverted.size else None,
        "first_nonnegative_vertical_speed_s": elapsed[up[0]] if up.size else None,
        "engine_off_command_s": cutoff, "baseline_outcome": summary["outcome"],
        "baseline_sink_m_s": summary["v_sink"], "baseline_horizontal_miss_m": summary["miss"],
        "exact_landing_input_outcome": exact["outcome"], "exact_landing_input_sink_m_s": exact["sink_speed_m_s"],
        "exact_landing_input_horizontal_miss_m": exact["horizontal_miss_m"],
        "exact_landing_input_terminal_pass": exact["terminal_pass"],
    }
    trace = []
    if law == "pdg":
        for j, k in enumerate(control):
            trace.append({
                "case": case, "elapsed_s": round(elapsed[k], 5),
                "vertical_speed_gap_m_s": round(gap[k], 4) if np.isfinite(gap[k]) else None,
                "raw_vertical_m_s2": round(float(raw[j, 2]), 4) if primary[j] else None,
                "limited_vertical_m_s2": round(float(limited[j, 2]), 4) if primary[j] else None,
                "final_vertical_m_s2": round(accel[k, 2], 4),
                "command_kN": round(thrust[k] / 1000, 3),
                "delivered_kN": round(delivered[k] / 1000, 3),
            })
    return summary_row, trace


def plot():
    with (HERE / "landing_trace.csv").open() as stream:
        traces = list(csv.DictReader(stream))
    with (HERE / "landing_diagnosis.csv").open() as stream:
        events = {r["case"]: r for r in csv.DictReader(stream) if r["algorithm"] == "pdg"}
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 6.0), sharex="col", sharey="row", layout="constrained")
    for column, (case, title) in enumerate(CASES.items()):
        samples = [r for r in traces if r["case"] == case]
        def values(key):
            return [float(r[key]) if r[key] else np.nan for r in samples]
        t = values("elapsed_s")
        top, middle, bottom = axes[:, column]
        top.set_title(title)
        top.plot(t, values("vertical_speed_gap_m_s"), color="#004d72")
        top.axhline(0, lw=.7, color="0.45")
        middle.set_yscale("symlog", linthresh=25)
        middle.plot(t, values("raw_vertical_m_s2"), color="#a63f14", label="Requested")
        middle.plot(t, values("limited_vertical_m_s2"), color="#458b77", lw=2.4, label="Limited")
        middle.plot(t, values("final_vertical_m_s2"), "--", color="#004d72", label="Final")
        bottom.plot(t, values("command_kN"), color="#a63f14", lw=2, label="Command")
        bottom.plot(t, values("delivered_kN"), "--", color="#004d72", label="Delivered")
        for ax in (top, middle, bottom):
            ax.axvline(float(events[case]["engine_off_command_s"]), color="0.3", ls=":", lw=1)
            ax.grid(axis="y", alpha=.23)
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(labelsize=8)
        if column == 0:
            middle.legend(fontsize=7, loc="lower left")
            bottom.legend(fontsize=7, loc="lower left")
    axes[0, 0].set_ylabel("Vertical speed change\nminus plan (m/s)")
    axes[1, 0].set_ylabel("Vertical thrust\nacceleration (m/s²)")
    axes[2, 0].set_ylabel("Total thrust (kN)")
    axes[1, 0].set_yticks([-500, -100, -25, 0, 25], labels=["−500", "−100", "−25", "0", "25"])
    fig.supxlabel("Time since first landing command (s)", fontsize=10)
    fig.savefig(HERE / "landing_trace.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--input-checks", type=Path)
    args = parser.parse_args()
    if bool(args.campaign) != bool(args.input_checks):
        parser.error("supply both --campaign and --input-checks to regenerate the tables")
    if args.campaign:
        analysis = args.campaign / read_json(args.campaign / "campaign.json")["latest_analysis"]
        summaries, traces = [], []
        for case in CASES:
            directory = args.campaign / "runs" / "sensitivity" / case
            with np.load(directory / "pdg" / "pdg_plan_000.npz") as plan:
                for law in ("zemzev", "pdg"):
                    exact = read_json(args.input_checks / f"{case}_{law}.json")
                    row, trace = extract_case(args.campaign, analysis, case, law, plan, exact)
                    summaries.append(row)
                    traces.extend(trace)
        write_table(HERE / "landing_diagnosis.csv", summaries)
        write_table(HERE / "landing_trace.csv", traces)
    plot()
