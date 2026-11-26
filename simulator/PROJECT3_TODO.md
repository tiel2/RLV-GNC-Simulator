# Project 3 team tasks and submission checklist

**The baseline implementation and the verification runs required by the brief are complete.** The team’s remaining work is to reproduce a baseline result, explain the failed cases and prepare the presentation and final report. New contributors can start with the single nominal flight in the repository README. [First run and expected values](../README.md) · [Engineering report](../reports/project3/Project3_Guidance_Engineering_Report.pdf) · [Course brief](../reports/project3/RSLV_GNC_Project3.pdf)

## Before submission

- [ ] Confirm the team byline, replace `Author 1`–`Author 4` with the four names and check the first page of the compiled PDF.
- [ ] Prepare the required **12–15 minute presentation and Q&A**. Rehearse one nominal success, one failure under a disturbance, the comparison between guidance methods, and a proposed redesign. Explain which claims the tests support. The project directory currently contains no presentation slides.
- [ ] **Suggested handoff exercise.** Have another team member reproduce the nominal flight and record the command, seed, measurements and interpretation in their first pull request (PR).

## First contributions for a team of four

The team can assign the roles below. Start with the offshore recovery and higher-gravity cases. Use the planner comparison to prepare the explanation for the presentation. Each row describes a deliverable small enough for a first PR.

| Suggested role | Starting material | First deliverable and completion criteria |
| --- | --- | --- |
| Integration and reproduction | [First run](../README.md) · [Acceptance criteria](data/project3_problem.json) | Run one nominal flight in a fresh environment. Record the horizontal error (expected about 1.07 m), descent speed (about 1.35 m/s) and pass status. Review the team’s first PRs for consistent test conditions and units. |
| Offshore recovery and ZEM/ZEV | [Precontact speeds for three guidance methods](../reports/project3/results/recovery_comparison/asds_contact_comparison.csv) · [Vertical control comparison](../reports/project3/results/vertical_contact/flights.csv) | For `asds_ref`, tabulate or plot horizontal speed 5 s and 2 s before contact and at first contact for reference guidance, ZEM/ZEV and PDG. In any follow-up test of the horizontal handover, hold the vertical settings fixed. Check the 1 m/s horizontal speed limit, 5 m position-error limit and vertical speed criterion together. |
| PDG and computation time | [Short-deadline results](../reports/project3/results/lcvx_comparison/deadline_short.json) · [Minimum-thrust test](../reports/project3/results/lcvx_comparison/bench.csv) | For both planners, put accepted plans, timeouts, infeasible attempts and measured contact speeds in one table. Identify the landing criterion that still failed when computation time fell. Section 9.4 of the report gives the numerical background. |
| Navigation and verification | [Predicted and actual values](../reports/project3/results/vertical_contact/predictions.csv) · [Column definitions and original traces](../reports/project3/results/README.md) | Plot `clearance_m - actual_clearance_m` at all four precontact samples for `gravity_high` and `nominal`. Mark the first **observed** discrepancy and the value 0.2 s before contact. If the earliest sample already shows a discrepancy, use the original trace to check earlier times. |

The published CSV and JSON files are sufficient for these first analyses. Reruns generate `build/` locally. The paired comparison scripts in Chapter 9 read the original flight settings and landing-entry states, so generate the input campaign before running those scripts. [Reproduction guide by study](../reports/project3/results/README.md)

## Completed work and evidence

| Evidence | Coverage |
| --- | --- |
| Model and navigation | Chapters 3–5 document geometry, mass properties, propulsion, the 27-state plant, RK4, contact, and the estimated-state interface. Team 1’s Project 2 code accumulates RCS consumption with no inventory cutoff. Project 3 adopts that assumption by default. [Project 2 report, p. 31](../reports/project2/Project2_Simulator_and_Navigation_Report.pdf) · [Current plant](f9sim/dynamics.py) |
| Guidance and acceptance | Chapters 1–2 state the terminal conditions, derive ZEM/ZEV and the fixed-time PDG formulation, and describe execution, fallback and capture. Chapter 7 relates contact errors to physical and overall outcomes. [Cases and limits](data/project3_problem.json) |
| Translational verification | Chapter 6 reports the three baseline cases and 11 initial-state pairs from the 28 fresh point-mass jobs. The regression suite includes 29 physics checks. [Benchmark results](../reports/project3/results/unlimited/point_mass.csv) · [Physics tests](tests/test_physics.py) |
| Current flights | Both laws flew all ten sensitivity and twelve uncertainty cases. ZEM/ZEV passed 11 of 22 overall assessments and PDG passed 12. Three separate reference flights settled. [Full flight results](../reports/project3/results/unlimited/flight_metrics.csv) · [Reference flights](../reports/project3/results/unlimited/reference.csv) |
| Plots and timing | The report publishes ENU trajectories, commands, constraints, terminal errors, fuel and effort histories, full-call times and replan outcomes. Chapter 7 defines the timing populations. [Nominal call history](../reports/project3/results/unlimited/timing_objective.png) · [Short-deadline attempts](../reports/project3/results/unlimited/short_deadline_replans.csv) |
| Follow-up experiments | Chapter 9 separates the matched ASDS and deadline studies (§§9.2–9.3), the SLSQP/LCvx comparison (§9.4), and first-foot contact prediction (§9.5). The last study increased terminal passes from 2/8 to 4/8 on four seed-0 conditions. ASDS horizontal speed and higher-gravity clearance error remain open. [Contact trial](../reports/project3/results/vertical_contact/flights.csv) |
| Traceability | The campaign completed all 72 jobs with zero input integrity issues. The campaign source passed 107 regression tests. The subsequent vertical-contact revision passed 113. The flight rows record the case seed, source and analysis IDs. [Results and provenance](../reports/project3/results/README.md) |

## Coverage of the course requirements

Appendix A (printed p. 31) maps all seven grading categories to report pages, tables and figures. The counts below refer to the items on pp. 5–6 of the brief. The course assigns no pass mark or sub-item scoring rule from which to calculate a grade. [Course brief](../reports/project3/RSLV_GNC_Project3.pdf) · [Engineering report](../reports/project3/Project3_Guidance_Engineering_Report.pdf)

| Requirement | Assessment |
| --- | --- |
| Six required baseline features (p. 5) | All six are implemented. Chapters 2 and 6 cover 3-DOF translation, ZEM/ZEV with time-to-go, position and velocity targeting, saturation, fixed-time PDG, and thrust-magnitude and terminal constraints. PDG minimizes squared acceleration, one of the two objectives allowed on p. 4. Table 6.2 tests an active upper bound and an infeasible horizon. |
| Four verification categories (p. 6) | All four are exercised. Both laws pass the nominal point-mass and SAOCOM-1A flight cases and all ten perturbed initial-state pairs in 3-DOF. The initial-state suite also repeats the nominal pair. The 6-DOF campaign includes navigation disturbances and mass, thrust, drag, density and gravity mismatch. Full-flight overall passes are 11/22 for ZEM/ZEV and 12/22 for PDG. Some conditions repeat, and the fractions describe only this campaign. |
| Six groups of required plots and metrics (p. 6) | All six appear. Trajectory and position/velocity are in Figs. 4.1–4.2, guidance acceleration and thrust in Figs. 2.2 and 3.1, ZEM/ZEV in Fig. 2.1, terminal errors in Fig. 1.2 and Table 7.5, propellant/effort and constraints in Figs. 7.2 and 3.2, and computation time in Fig. 7.4 and Tables 7.6–7.7. |
| Estimated-state input and hidden truth (p. 4) | All 44 full-flight input audits identify the Project 2 filter as the position/velocity source. The onboard main-propellant gauge reads simulated propellant with a configured knowledge error. RCS mass and prescribed deck motion are supplied directly. Chapter 5 documents these assumptions. A strict interpretation covering every onboard input leaves an independence gap. [Simulator interface](f9sim/sim.py) |
| Deliverables, stretch goals and final question (pp. 5, 7–8) | The manual, derivations, code, test scripts, comparison and limitations are present. Chapter 9 uses the short-deadline and GNSS cases to discuss failure and a candidate redesign. Flight results include the shared terminal capture controller. The course lists Monte Carlo, free-final-time optimization and successive convexification as stretch goals. A 12–15 minute presentation and Q&A are required. No presentation artifact was identified in this project tree. |

## Review of the original TODOs

| Original TODO | Disposition and reason |
| --- | --- |
| Cross-reference assignment and campaign evidence | Complete. Appendix A maps grading categories and required plots. Chapter 7 and the flight CSV identify the measured cases and seeds. |
| Confirm byline and prepare presentation | Replace the four Team A placeholders before submission. Prepare the required 12–15 minute presentation and Q&A. The final question calls for a reasoned redesign proposal. A new redesign campaign is optional. |
| Draw vehicle and sensor/actuator stations to scale | Optional illustration. Chapters 3–5 already document the geometry and interfaces. The brief requires the guidance architecture, which Fig. 1.1 shows. |
| Trace a density or drag perturbation to loads at contact | Optional for deeper causal analysis. The required model-mismatch comparison already includes both perturbations in Table 7.4. |
| Halve the contact integration step | Optional numerical verification if interpreting small touchdown differences. The brief requires terminal errors, which the report measures at first contact. |
| Plot GNSS estimate minus truth through capture | Optional and useful for diagnosing the vertical-speed miss. Section 9.5 now publishes estimated and actual clearance and speed at four precontact epochs. A continuous trace through capture is still optional. Propellant-gauge independence is a separate question. |
| Plot the active thrust bound and annotate the infeasible case | Table 6.2 now reports the active-bound endpoint errors for both laws and identifies unavailable trajectory metrics for infeasible PDG. The extra case-specific thrust-history figure is optional. |
| Replay the first rejected replan with fixed latency | Optional for submission. A matched replay is needed to attribute a change in landing performance specifically to reusing an older plan. Table 7.6 reports rejections and timing only. |
| Evaluate the braking-margin redesign | Optional experiment. Chapter 9 answers the final question with measured failure evidence and a proposed change. Sections 9.2–9.3 measure the existing capture settings, prescribed horizons and planner budgets in matched comparisons. A new adaptive braking rule would need its own test. |

## Rerunning the full flight campaign

From `simulator/`, use a new output directory for each campaign. This command runs the complete 44-job flight matrix and preserves the configured case seeds. Chapter 8 gives the complete campaign command and the figure export procedure.

```bash
.venv/bin/python -m analysis.project3 run --model 6dof --suite sensitivity --suite uncertainty --output build/report_full
.venv/bin/python -m analysis.project3 inspect --campaign build/report_full
```
