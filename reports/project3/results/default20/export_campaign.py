"""Export the report tables and figures for the archived or full campaign."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(campaign, output, reference_dir=None):
    manifest = read_json(campaign / "campaign.json")
    analysis = campaign / manifest["latest_analysis"]
    with (analysis / "performance" / "flight_comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    profiles = {"nominal", "crs11", "asds_ref"}
    cases = profiles | {"deadline_short", "gravity_high", "navigation_bias"}
    supplies = {job["resolved_config"].get("rcs_gas_initial")
                for job in manifest["jobs"] if job["model"] == "6dof"}
    unlimited = supplies == {"unlimited"}
    problem = read_json(campaign / "source_snapshot/data/project3_problem.json")
    if unlimited:
        expected = {(suite, case["name"], law)
                    for suite, key in (("sensitivity", "flight_verification_cases"),
                                       ("uncertainty", "uncertainty_flight_cases"))
                    for case in problem[key] for law in ("zemzev", "pdg")}
    else:
        expected = {("uncertainty" if case in {"gravity_high", "navigation_bias"}
                     else "sensitivity", case, law)
                    for case in cases for law in ("zemzev", "pdg")}
    if (manifest["status"] != "completed" or len(rows) != len(expected)
            or {(r["suite"], r["case"], r["algorithm"]) for r in rows} != expected):
        raise ValueError("Incomplete report campaign")
    if unlimited and output.resolve() == Path(__file__).resolve().parent:
        raise ValueError("Use a separate output directory for the unlimited-supply results")
    descent = []
    replans = []
    for row in rows:
        suite, case, law = row["suite"], row["case"], row["algorithm"]
        run = campaign / "runs" / suite / case / law
        record = read_json(run / "run_manifest.json")
        settings = record["resolved_settings"]
        summary = read_json(run / "flight_summary.json")
        if (settings["resolved_config"]["rcs_layout"] != "legacy20"
                or summary["rcs_layout"] != "legacy20"):
            raise ValueError(f"Unexpected model or seed in {run}")
        if unlimited:
            if (settings["resolved_config"]["rcs_gas_initial"] != "unlimited"
                    or summary["rcs_supply"] != "unlimited"
                    or summary["rcs_gas_initial"] is not None or summary["rcs_gas_remaining"] is not None):
                raise ValueError(f"Expected unlimited supply in {run}")
        elif summary["rcs_gas_initial"] != 100 or settings["seed"] != 0:
            raise ValueError(f"Expected archived 100 kg configuration in {run}")
        control = read_json(run / "guidance_log.json")
        engine_off = next((tick for tick in control if tick["engines"] == "none"), None)
        row.update(mission=settings["mission"], seed=settings["seed"], rcs_layout=summary["rcs_layout"],
                   landing=summary["landing"], sink_speed_m_s=summary["v_sink"],
                   first_engine_off_reason=engine_off["engine_cutoff_reason"] if engine_off else None,
                   engine_off_seconds_before_contact=(summary["contact_s"] - engine_off["time_s"]
                                                      if engine_off else None),
                   campaign_id=manifest["campaign_id"], analysis_id=analysis.name,
                   source_sha256=record["source_sha256"])
        if unlimited:
            row["rcs_supply"] = summary["rcs_supply"]
            row["rcs_used_kg"] = summary["rcs_gas"]
        if case in profiles:
            with np.load(analysis / "metrics" / suite / case / f"{law}_history.npz") as h:
                t = h["t_nodes_s"] - float(row["terminal_time_s"])
                indices = np.flatnonzero(t >= -8.01)[::10]
                for i in np.union1d(indices, len(t) - 1):
                    descent.append(dict(case=case, algorithm=law, time_from_contact_s=t[i],
                                        sink_speed_m_s=-h["velocity_enu_m_s"][i, 2]))
        if case == "deadline_short" and law == "pdg":
            replans = [dict(mission_time_s=e["time_s"], status=e["status"],
                            planner_elapsed_ms=1000 * e["compute_time_s"])
                       for e in read_json(run / "pdg_events.json")]
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "flight_metrics.csv", rows)
    write_table(output / "descent_profiles.csv", descent)
    write_table(output / "short_deadline_replans.csv", replans)
    for plot in (analysis / "metrics/sensitivity/nominal").glob("*.png"):
        shutil.copyfile(plot, output / plot.name)

    if unlimited:
        if any(job["model"] == "3dof" for job in manifest["jobs"]):
            shutil.copyfile(analysis / "performance/point_mass_comparison.csv", output / "point_mass.csv")
        if reference_dir:
            references = []
            for mission in ("saocom1a", "crs11", "asds_ref"):
                record = read_json(reference_dir / (mission + ".json"))
                result = record["summary"]
                if (result["guidance"] != "reference" or result["rcs_supply"] != "unlimited"
                        or result["rcs_layout"] != "legacy20" or record["seed"] != 0
                        or record["mission"] != mission):
                    raise ValueError(f"Unexpected reference configuration for {mission}")
                errors = dict(horizontal_position_m=result["miss"],
                              vertical_position_m=abs(result["pad_center_enu_m"][2]),
                              horizontal_velocity_m_s=result["v_lat"],
                              vertical_velocity_m_s=abs(result["v_sink"] - 1.5))
                terminal_pass = all(errors[k] <= limit for k, limit in problem["terminal_limits"].items())
                references.append(dict(mission=mission, guidance=result["guidance"], seed=record["seed"],
                                       rcs_layout=result["rcs_layout"], rcs_supply=result["rcs_supply"],
                                       rcs_used_kg=result["rcs_gas"], horizontal_position_m=result["miss"],
                                       vertical_position_error_m=abs(result["pad_center_enu_m"][2]),
                                       horizontal_speed_m_s=result["v_lat"], sink_speed_m_s=result["v_sink"],
                                       vertical_speed_error_m_s=errors["vertical_velocity_m_s"], terminal_pass=terminal_pass,
                                       landing=result["landing"]))
            write_table(output / "reference.csv", references)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--reference-dir", type=Path)
    args = parser.parse_args()
    export(args.campaign, args.output, args.reference_dir)
