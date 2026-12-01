# Project 3 comparison results

On 26 November 2026, both guidance methods flew the same 22 six-degree-of-freedom conditions using the default `legacy20` nozzle layout and unlimited nitrogen. The campaign completed ten sensitivity pairs, twelve uncertainty pairs and 28 point-mass verification runs. The point-mass model omits the RCS. Three separate reference-guidance flights used the same nitrogen assumption. [44 full flights](unlimited/flight_metrics.csv) · [Three reference flights](unlimited/reference.csv) · [28 point-mass runs](unlimited/point_mass.csv)

| Overall passes | Sensitivity (10 cases) | Uncertainty (12 cases) | Total (22 cases) |
| --- | ---: | ---: | ---: |
| ZEM/ZEV | 3 | 8 | 11 |
| PDG | 4 | 8 | 12 |

Both methods passed SAOCOM-1A. Both also settled after touchdown on CRS-11 and offshore, but their contact speeds fell outside the limits. On CRS-11 they exceeded the horizontal speed limit. Offshore they missed both the horizontal and vertical speed criteria. Nitrogen values in the tables are cumulative consumption in kilograms. [Descent speed over the final 8 seconds](unlimited/recovery_profiles.pdf) · [Nominal propellant and nitrogen consumption](unlimited/fuel_effort.png) · [Short-deadline replanning log](unlimited/short_deadline_replans.csv)

Campaign ID `7620cc3906744186bc1d0ff12173a843` identifies this run. The local [campaign manifest](../../../simulator/build/unlimited_full/campaign.json) records the original settings and integrity checks. The default seed was 0. The cases `nominal_s1` and `combined_s1` used seed 1 as configured. Host load affects measured call times and which plans meet the time budget. [Table and nominal figure export script](default20/export_campaign.py)

## Active thrust bound and navigation error

Two report figures use exported samples from that campaign: [active upper thrust bound](report_diagnostics/active_thrust_bound.pdf) and [GNSS-step navigation errors through capture](report_diagnostics/navigation_capture_errors.pdf). They introduce no new flight runs or controller changes. The portable [thrust and state history](report_diagnostics/upper_bound_history.csv), [navigation history](report_diagnostics/navigation_error_history.csv), and [source hashes and event times](report_diagnostics/provenance.json) accompany the figures.

The active-bound case uses a 35,000 kg point mass, a 10 s terminal time and a 700 kN upper thrust bound. PDG commands are held over 80 intervals; the ZEM/ZEV samples describe continuous feedback with a final 1 ms hold. The navigation case uses seed 0, unlimited nitrogen, triple GNSS measurement noise and an ENU measurement offset of (10, −6, 2) m from 440 to 470 s. Both flights contact at 465.615 s, so removal of the offset occurs after the plotted interval. Errors are estimated minus actual deck-relative CG height and upward velocity at each control tick. Truth states enter only this post-flight diagnostic. The two plots share the original campaign's assessment results.

From `simulator/`, regenerate the figures using only the distributed CSVs:

```bash
.venv/bin/python ../reports/project3/results/report_diagnostics/plot_diagnostics.py \
  --output-dir build/report_diagnostic_figures
```

To export the CSVs again from a local campaign and plot them in a separate directory:

```bash
.venv/bin/python ../reports/project3/results/report_diagnostics/plot_diagnostics.py \
  --campaign build/unlimited_full --data-dir build/report_diagnostics
```

## Viewer screenshot scenes

Open each original seed-0 PDG run with the existing viewer command, from `simulator/`:

```bash
.venv/bin/python -m analysis.project3 replay build/unlimited_full/runs/sensitivity/nominal/pdg
.venv/bin/python -m analysis.project3 replay build/unlimited_full/runs/sensitivity/asds_ref/pdg
.venv/bin/python -m analysis.project3 replay build/unlimited_full/runs/sensitivity/deadline_short/pdg
```

Run one at a time and open its printed URL. Use the original viewer's pause, timeline and PAD camera controls. The times below are absolute mission times from the archived campaign. Precontact choices correspond to saved samples; contact times come from the recorded events. For paired images, keep the viewport, camera angle and zoom consistent.

| Run / PDG | Scene | Pause time (s) | Relative to contact (s) | Intended report location |
| --- | --- | ---: | ---: | --- |
| `nominal` | Final approach | 463.900 | −2.040 | §7.2, after the recovery-profile results |
| `nominal` | Final settled frame | 467.750 | +1.810 | Paired with the nominal approach |
| `asds_ref` | Approach with deck visible | 514.700 | −2.005 | §9.2, beside the contact-speed analysis |
| `asds_ref` | First contact | 516.705 | 0.000 | Paired with the offshore approach |
| `deadline_short` | Fast descent before contact | 461.300 | −0.535 | §7.3, after the perturbed-flight results |
| `deadline_short` | First contact | 461.835 | 0.000 | Middle panel of the failure sequence |
| `deadline_short` | End of tipped run | 463.125 | +1.290 | Final panel of the failure sequence |

The report includes the seven supplied screenshots below. Their times are read from the viewer's displayed mission clock (0.1 s precision), rather than treated as exact first-contact epochs. The original PNGs are included directly without image edits.

| Report section | Screenshot | Displayed time (s) | Scene |
| --- | --- | ---: | --- |
| §7.2 | [명목착륙1.png](figures/명목착륙1.png) | 463.5 | Nominal final approach |
| §7.2 | [명목착륙2.png](figures/명목착륙2.png) | 467.6 | Nominal settled state |
| §7.3 | [짧은착륙기한1.png](figures/짧은착륙기한1.png) | 459.9 | Short-deadline powered descent |
| §7.3 | [짧은착륙기한2.png](figures/짧은착륙기한2.png) | 463.1 | Post-contact tipping |
| §9.2 | [해상회수1.png](figures/해상회수1.png) | 503.9 | Offshore approach with deck in view |
| §9.2 | [해상회수2.png](figures/해상회수2.png) | 512.0 | Offshore terminal descent |
| §9.2 | [해상회수3.png](figures/해상회수3.png) | 520.5 | Settled on the deck, after first contact |

The shortened-deadline record stops at approximately 30.1° tilt. It supports a caption describing the tipping verdict; it does not contain a fully horizontal vehicle. The offshore run reaches first contact at 2.250 m/s horizontal and 0.322 m/s downward, outside both speed criteria. Its upright appearance must not be described as a successful terminal assessment.

Viewer poses interpolate saved native samples. Contact-score values in captions must come from `flight_summary.json`, not from the viewer's rounded/interpolated HUD. In particular, `SPEED` is total speed and `ALTITUDE` is not footpad clearance.

## Using a fresh checkout

The CSV, JSON and PDF files in `unlimited/` and the follow-up study directories can be opened directly. By default, the paired-flight scripts below read original settings and landing-entry states from `simulator/build/unlimited_full/`, a local directory excluded from Git. To regenerate the input flights, run the following command from `simulator/` with a fresh output directory at that path. Host timing measurements depend on the execution environment.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m analysis.project3 run \
  --suite all --model both --output build/unlimited_full
```

The offshore reference-guidance replay also reads the separately saved `build/unlimited_reference/asds_ref.json`. The published [speeds at each contact-relative time](recovery_comparison/asds_contact_comparison.csv) let you compare all three methods even if you do not have that file. To reproduce just one nominal flight, follow the [repository quick start](../../../README.md).

## Offshore recovery and shortened deadlines

Sections 9.2–9.3 of the report compare flights with matched landing-guidance entry states, seed 0 and unlimited nitrogen. The offshore study aligns speeds for all three guidance methods to each flight’s first contact. It also tests the existing delayed handover setting for ZEM/ZEV and PDG separately. The deadline study varies the final time from one fixed state in offline tests, then holds the final time fixed and varies only the planner budget in 6-DOF flights. [Offshore speed histories](recovery_comparison/asds_contact_comparison.pdf) · [Event measurements](recovery_comparison/asds_contact_comparison.csv) · [Handover timing](recovery_comparison/capture.json) · [Fixed-input tests](recovery_comparison/horizon.csv) · [First budget comparison](recovery_comparison/budget_first_pair.json) · [Repeat comparison](recovery_comparison/budget.json)

Run the following command from `simulator/`. Computation times vary with host load. The 20 ms and 200 ms values are planner budgets. Both cases use the project’s 20 ms acceptance threshold for the full guidance call.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python \
  ../reports/project3/results/recovery_comparison/compare.py build/recovery_repeat
```

## SLSQP and LCvx planner comparison

Both planners use a fixed final time, 80 intervals and a sum-of-squared-acceleration objective. Both check the original thrust constraints after solving. In the 3-DOF CSV, trial 0 is an offline solution with a 5 s budget. Trials 1–10 measure planner command calls with a 20 ms budget, alternating the order of the planners. Both 6-DOF cases used seed 0 and unlimited nitrogen. The comparison checked the recorded landing-entry state and navigation inputs. Timings depend on host load. The measurements used Clarabel 0.11.1, SciPy 1.18.1 and NumPy 2.5.5. [Point-mass benchmark](lcvx_comparison/bench.csv) · [Offshore recovery](lcvx_comparison/asds_ref.json) · [Shortened deadline](lcvx_comparison/deadline_short.json)

The backend-comparison timings are from a separate replay of the original
campaign inputs. The SLSQP maximum full-call time and over-budget count in
`lcvx_comparison/deadline_short.json` are 40.98 ms and 46/1,269, while
`unlimited/flight_metrics.csv` records 42.90 ms and 45/1,269 for the original
campaign. Each report table retains its own run's measurements. The 83.6%
reduction in maximum call time describes the archived backend-comparison
pair. Repeated runs can change timings and which plans are accepted.

The report's planner comparison figures are generated from the archived
`lcvx_comparison/deadline_short.json` record; no flight rerun is required.
From the `simulator/` directory, run:

```bash
.venv/bin/python ../reports/project3/results/lcvx_comparison/plot_planner_comparison.py
```

The command follows the Linux environment used by the project's existing run
and reproduction instructions. The plotting script itself uses portable
Python and Matplotlib. It writes PDF figures for the report and PNG previews
beside the archived JSON. Use `--input ../reports/project3/results/lcvx_comparison/asds_ref.json`
with a path relative to the current directory, and `--output-dir PATH`,
to plot another paired flight record in a separate directory. Titles, attempt
counts and axis ranges follow the selected records and include the acceptance
limits. The figures use a 7.16-inch two-column layout, 9-point serif type,
grayscale hatching and dashed acceptance limits. PDF output embeds TrueType
fonts, and PNG previews use 600 dpi. Times New Roman is preferred, with
Liberation Serif and DejaVu Serif as fallbacks. These choices follow the
[IEEE graphics guidance](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/improve-your-graphics/).
Matplotlib is included in the project requirements.

Run these commands from `simulator/` to reproduce the comparison in a fresh results directory.

```bash
for study in bench asds_ref deadline_short; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m analysis.pdg_solver_comparison "$study" --output build/lcvx_repeat
done
```

## Vertical terminal control and first pad contact

The `observe` mode predicts contact while flying the baseline commands. The `predict` mode also uses those predictions to set terminal vertical thrust and decide when to shut down the engine. Both groups share the horizontal controller, terminal handover timing, PDG final time and landing criteria. Each flight used seed 0 and unlimited nitrogen. The comparison checked its landing-entry time, vehicle state and guidance inputs against the baseline. [Contact metrics for 16 flights](vertical_contact/flights.csv) · [Precontact predictions and measured values](vertical_contact/predictions.csv)

The prediction CSV uses the control sample at or immediately before each requested time (1.0, 0.5, 0.2 and 0.05 s before first contact). The `sink_m_s` column gives predicted descent speed at contact if the engine command is held. The `actual_sink_at_sample_m_s` column gives measured speed at that sample, and `actual_contact_sink_m_s` gives measured speed at first contact. The status `estimated_pad_already_at_surface` means the estimated pad has already reached the surface. The status `no_crossing_under_held_command` means the pad never crosses the surface within the prediction horizon. Only predictions with a future crossing give a predicted impact speed.

Run the following commands from `simulator/` to reproduce the paired tests and results tables. Each run’s `*_trace.csv` includes every precontact control sample at which the predictor ran.

```bash
for c in nominal asds_ref navigation_bias gravity_high; do
  for law in zemzev pdg; do
    for mode in observe predict; do
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m analysis.vertical_contact_review \
        "$c" "$law" "$mode" --output build/vertical_contact_repeat
    done
  done
done
.venv/bin/python ../reports/project3/results/vertical_contact/publish.py build/vertical_contact_repeat \
  --output build/vertical_contact_repeat/tables
```

## Scope of earlier studies

- The archived flight tables and trajectory figures in `paired8_nominal/` and `guidance_comparison/` reflect the settings used in those studies. The file `guidance_comparison/reference_rcs_sensitivity.csv` records separate diagnostic tests of nozzle layout and nitrogen inventory handling. The current report also uses `guidance_comparison/plot_comparison.py`, which selects the dataset via `--data-dir`.
- Page 31 of the Project 2 report describes cumulative RCS nitrogen consumption. Team 1’s code accumulates consumption without an upper limit after separation. The current model uses this assumption by default. The [12 default20 flights](default20/flight_metrics.csv) and their [reference flights](default20/reference.csv) used a finite 100 kg tank. [Project 2 report](../../project2/Project2_Simulator_and_Navigation_Report.pdf) · [Current parameters](../../../simulator/data/parameters.json)

## Earlier 44-flight campaign

The tables and figures below record an earlier campaign with the same layout. Its source code hash was not recorded.

Each method passed three of ten sensitivity cases and eight of twelve uncertainty cases overall. Both landed in the nominal case. PDG had the smaller horizontal position error at contact, and ZEM/ZEV had the smaller horizontal speed error. Which method used less fuel varied by case.

| SAOCOM-1A nominal, seed 0 | ZEM/ZEV | PDG |
| --- | ---: | ---: |
| Horizontal position error (m) | 1.679 | 1.425 |
| Horizontal speed error (m/s) | 0.483 | 0.911 |
| Absolute vertical speed error (m/s) | 0.295 | 0.179 |
| Main propellant used during landing (kg) | 7,788.869 | 7,788.347 |

### Archived data and assessment criteria

- The [44-flight table](flights.csv) records mission, seed, contact errors, settling outcome, failed criteria, fuel, control effort and measured call times. The nominal values above come from `uncertainty / nominal_s0`. Some conditions appear in both suites and most use seed 0, so pass counts describe these particular runs.
- Across the [28 point-mass runs](point_mass.csv), nominal control effort was about 4,748.139 m²/s³ for both methods. Only PDG passed the active upper-thrust-bound case. With the 1 s horizon in `unreachable`, PDG reported infeasibility and ZEM/ZEV finished with about 965 m of position error. Blank cells mark unavailable measurements when no plan was produced.
- The [PDG planning outcomes for 22 flights](pdg_plans.csv) include 3,029 attempts, 2,919 accepted plans, 49 timeouts and 61 infeasible attempts. Of the 20 flights in which every plan was accepted, nine failed the terminal criteria at contact. A blank status-count cell means that outcome was never observed.
- At first contact, position is measured at the center of the landing-pad plane and velocity at the center of gravity (CG), both relative to the deck. The target east–north–up (ENU) velocity is (0, 0, −1.5) m/s. The `terminal_pass` field assesses terminal errors. The overall `pass` field also includes computation time, attitude and settling. Fuel and control effort are accumulated from the first landing-guidance call to first contact. [Case definitions and thresholds](../../../simulator/data/project3_problem.json)
- Computation times are wall-clock measurements on the host. PDG rejects plans that exceed the 20 ms budget. The simulation clock advances without adding computation latency. Separate columns record full guidance calls, replanning and solver-internal time. Host load can change the results of a rerun.

### Figures from the earlier 44 flights

| Figure | Data and interpretation |
| --- | --- |
| [Nominal trajectory](figures/trajectory.png) · [Position and velocity](figures/state.png) | Simulated CG position and velocity in deck-relative ENU coordinates from landing-guidance entry to first contact. |
| [Acceleration and thrust direction](figures/guidance.png) · [ZEM/ZEV](figures/zem_zev.png) | Applied thrust acceleration, its unit direction and the analytical guidance diagnostics recorded for each flight. Direction is undefined at zero command. |
| [Thrust and tilt constraints, propellant and call time](figures/constraints_fuel_timing.png) | Nominal commands and engine operating limits, cumulative main propellant consumption and individual guidance call times. |
| [Contact errors by condition](figures/terminal_errors.png) | Absolute errors for all 44 flights and the tolerance for each component. The horizontal axis uses a logarithmic scale. |
| [Shortened time to arrival and gravity mismatch](figures/failure_cases.png) | With the time to arrival scaled by 0.9, thrust stayed at the upper bound for about 3.46 s. Both flights contacted the surface at about 20.9 m/s and tipped over. With higher gravity, contact descent speeds were 4.33 m/s for ZEM/ZEV and 3.98 m/s for PDG. |

The [plotting script](plot_results.py) reads the [saved histories](plot_data) and flight CSV in this directory. Run it from `simulator/` as shown below. Use `--output` to select a different destination.

```bash
.venv/bin/python ../reports/project3/results/plot_results.py
```

The missions, seeds and effective settings for all 44 flights were checked against the current case definitions. The tables preserve the original measurements. The verification record identifies the source revision and environment used for a later reproduction check. The original flights have no recorded code hash. [Verification record](provenance.json) · [Package versions](requirements.lock.txt) · [Run guide](../../../simulator/README.md)
