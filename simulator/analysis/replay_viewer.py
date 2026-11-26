"""Pass a GNC flight record to the existing RLV-Sim viewer."""

from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory

from .runs import extract, job

SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
VIEWER_ROOT = SIMULATOR_ROOT.parent.parent / "RLV-Sim"


def view_saved_flight(flight):
    flight = flight.resolve()
    if not flight.is_file():
        raise FileNotFoundError(f"no saved 6-DOF flight at {flight}")
    exporter = VIEWER_ROOT / "scripts" / "gnc_replay.py"
    viewer = VIEWER_ROOT / "scripts" / "view_replay.py"
    if not exporter.is_file() or not viewer.is_file():
        raise FileNotFoundError(f"expected the GNC exporter and 3D viewer under {VIEWER_ROOT}")

    # The existing HTTP launcher serves replay files from within its repository.
    results = VIEWER_ROOT / "results"
    results.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="gnc-replay-", dir=results) as directory:
        replay = Path(directory) / "replay.json"
        export = subprocess.run(
            [sys.executable, str(exporter), "--simulator-root", str(SIMULATOR_ROOT),
             "--flight", str(flight), "--output", str(replay)],
            cwd=VIEWER_ROOT,
        )
        if export.returncode:
            return export.returncode
        try:
            return subprocess.run(
                [sys.executable, "-u", str(viewer), str(replay),
                 "--bind", "127.0.0.1", "--no-open"],
                cwd=VIEWER_ROOT,
            ).returncode
        except KeyboardInterrupt:
            return 0


def view_result(result, seed):
    sim = result.sim
    run = extract(result, "full")
    run["job"] = job("single_flight_replay", sim.mission.key, seed=seed,
                     guidance=sim.cfg.guidance, rcs_layout=sim.cfg.rcs_layout,
                     rcs_gas_initial=sim.cfg.rcs_gas_initial)
    with TemporaryDirectory(prefix="gnc-flight-") as directory:
        flight = Path(directory) / "flight.pkl"
        with flight.open("wb") as stream:
            pickle.dump(run, stream)
        return view_saved_flight(flight)
