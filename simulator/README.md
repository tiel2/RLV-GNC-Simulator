# RLV navigation and guidance simulator

The simulator models Falcon 9 first-stage recovery. In a full flight, simulated sensors feed a navigation filter whose state estimates drive guidance, attitude control and engine commands. The same mission can run ZEM/ZEV or fixed-final-time PDG during landing. Point-mass tests isolate terminal targeting and constraint handling from navigation, actuator and contact dynamics.

## Running the simulator

Run the commands below from this directory. Use `.venv/bin/python` in an existing environment. For a new one, run `python3 -m venv .venv` followed by `.venv/bin/python -m pip install -r requirements.txt`. The reported measurements used Python 3.12.3. [Recorded package versions](../reports/project3/results/requirements.lock.txt)

PDG uses SLSQP by default. Select `--guidance pdg --pdg-solver lcvx` to use Clarabel for a convex relaxation of the same fixed-time, minimum-effort problem. For example, run `.venv/bin/python run.py asds_ref --guidance pdg --pdg-solver lcvx` for offshore recovery. If a candidate fails the original minimum-thrust check, the planner records `relaxation_gap` and invokes the existing fallback logic. [Measurements and reproduction commands](../reports/project3/results/README.md)

For either Project 3 guidance method, `--vertical-contact-mode predict` enables the experimental vertical controller that predicts first pad contact. The `observe` mode records the same predictions while retaining the baseline commands. The default is `legacy`. [Contact comparison](../reports/project3/results/vertical_contact/flights.csv)


```bash
.venv/bin/python run.py --list
.venv/bin/python run.py saocom1a --guidance zemzev
```

A single flight prints an event and contact summary to the terminal. Use the campaign runner below to save tables, histories and settings. Choose a new or empty output directory. Each saved run and manifest records the paths, sources and hashes used. Local runs are stored under `build/`, which is covered by the [Git ignore rules](.gitignore).

The default RCS layout, `legacy20`, models independent roll, pitch and yaw nozzle banks. Single flights and 6-DOF campaigns default to the unlimited nitrogen supply assumed by Team 1 in Project 2. After separation, each nozzle retains its thrust limit and the simulator integrates nitrogen consumption in kilograms. Consumption leaves vehicle mass, center of gravity and inertia unchanged in unlimited mode. To model a finite tank, use `--rcs-gas 100` for a single flight or `{"rcs_gas_initial": 100}` in the campaign configuration JSON. In that mode, consumption changes the mass properties and the thrusters cut off at 0 kg. Single flights default to `reference` landing guidance. Select a different nozzle layout with `--rcs-layout` for a single flight or the `rcs_layout` field in a campaign’s `--config-json` file.

```bash
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -m analysis.project3 check --output build/checks
.venv/bin/python -m analysis.project3 run --suite baseline --model 3dof --output build/baseline
.venv/bin/python -m analysis.project3 run --suite sensitivity --model 6dof --case nominal --seed 0 --output build/nominal_run
.venv/bin/python -m analysis.project3 run --suite all --model both --workers 2 --output build/full
```

The complete suite runs 28 point-mass jobs and 44 full flights. The runner uses both guidance methods by default. Select one with `--algorithm` or override 6-DOF settings with `--config-json`. The full suite uses the seed specified for each case. [Missions, test conditions and acceptance criteria](data/project3_problem.json)

The [results and run records](../reports/project3/results/README.md) include three reference-guidance flights and all 44 flights across the 22 conditions rerun with unlimited nitrogen.

## Inspecting the results

```bash
.venv/bin/python -m analysis.project3 inspect --campaign build/nominal_run
.venv/bin/python -m analysis.project3 postprocess --campaign build/nominal_run
.venv/bin/python ../reports/project3/results/guidance_comparison/plot_comparison.py --data-dir ../reports/project3/results/unlimited
```

`inspect` checks run integrity. `postprocess` recomputes the analysis from saved flights. The campaign README points to the latest results. Each flight’s `replay.json` contains inputs and samples from flight segments for reviewing states and commands. The final command redraws the descent-speed and short-deadline replanning plots from the published current CSVs. Chapter 8 of the engineering report explains how to export the nine nominal figures and campaign tables. Use `plot_results.py` for figures from the earlier 44-flight campaign.

## Viewing the report scenarios

Use the original RLV-Sim viewer through the existing replay command. Run one command at a time from this directory; stop its server with Ctrl+C before switching runs.

```bash
.venv/bin/python -m analysis.project3 replay build/unlimited_full/runs/sensitivity/nominal/pdg
.venv/bin/python -m analysis.project3 replay build/unlimited_full/runs/sensitivity/asds_ref/pdg
.venv/bin/python -m analysis.project3 replay build/unlimited_full/runs/sensitivity/deadline_short/pdg
```

Open the URL printed by the command. Use the viewer's existing timeline, play/pause and camera controls. [Recommended screenshot times](../reports/project3/results/README.md#viewer-screenshot-scenes).

| Location | Contents |
| --- | --- |
| [f9sim](f9sim) | Mission, sensor, navigation, guidance, control, dynamics and contact models |
| [data](data) | Vehicle and environment parameters, missions and calibration telemetry |
| [analysis](analysis) · [tests](tests) | Case execution, metrics and regression checks |
| [Report results](../reports/project3/results/README.md) · [Team tasks](PROJECT3_TODO.md) | Figures and values to cite, open work and submission tasks |
