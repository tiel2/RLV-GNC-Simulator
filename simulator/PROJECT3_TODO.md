# Project 3 team tasks and submission checklist

**The baseline implementation and the verification runs required by the brief are complete.** The team’s remaining work is to reproduce a baseline result, explain the failed cases and prepare the presentation and final report. New contributors can start with the single nominal flight in the repository README. [First run and expected values](../README.md) · [Engineering report](../reports/project3/Project3_Guidance_Engineering_Report.pdf) · [Course brief](../reports/project3/RSLV_GNC_Project3.pdf)

## Before submission

- [x] Set the Team A byline to Junghong, Otto, Seongjae and Vasco, with cover date `2026.12.07.`.
- [ ] Prepare the required **12–15 minute presentation and Q&A**. Rehearse one nominal success, one failure under a disturbance, the comparison between guidance methods, and a proposed redesign. Explain which claims the tests support. The project directory currently contains no presentation slides.
- [ ] **Suggested handoff exercise.** Have another team member reproduce the nominal flight and record the command, seed, measurements and interpretation in their first pull request (PR).

## First contributions for a team of four

The team can assign the roles below. Start with the offshore recovery and higher-gravity cases. Use the planner comparison to prepare the explanation for the presentation. Each row describes a deliverable small enough for a first PR.

| Suggested role | Starting material | First deliverable and completion criteria |
| --- | --- | --- |
| Integration and reproduction | [First run](../README.md) · [Acceptance criteria](data/project3_problem.json) | Run one nominal flight in a fresh environment. Record the horizontal error (expected about 1.07 m), descent speed (about 1.35 m/s) and pass status. Review the team’s first PRs for consistent test conditions and units. |
| Offshore recovery and ZEM/ZEV | [Precontact speeds for three guidance methods](../reports/project3/results/recovery_comparison/asds_contact_comparison.csv) · [Vertical control comparison](../reports/project3/results/vertical_contact/flights.csv) | Review the three-epoch horizontal-speed table now included in report §9.2. In any follow-up test of the horizontal handover, hold the vertical settings fixed. Check the 1 m/s horizontal speed limit, 5 m position-error limit and vertical speed criterion together. |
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
| Plots and timing | The report publishes ENU trajectories, commands, constraints, terminal errors, fuel and effort histories, full-call times and replan outcomes. Archived active-bound and GNSS-step histories now have dedicated diagnostic figures. Chapter 7 defines the timing populations. [Active thrust bound](../reports/project3/results/report_diagnostics/active_thrust_bound.pdf) · [Navigation error through capture](../reports/project3/results/report_diagnostics/navigation_capture_errors.pdf) · [Nominal call history](../reports/project3/results/unlimited/timing_objective.png) |
| Follow-up experiments | Chapter 9 separates the matched ASDS and deadline studies (§§9.2–9.3), the SLSQP/LCvx comparison (§9.4), and first-foot contact prediction (§9.5). The last study increased terminal passes from 2/8 to 4/8 on four seed-0 conditions. ASDS horizontal speed and higher-gravity clearance error remain open. [Contact trial](../reports/project3/results/vertical_contact/flights.csv) |
| Comparative conclusions and redesign | Section 7.9 consolidates nominal results, constrained targeting, campaign passes, propellant use and host latency. Section 9.6 maps failure risks to measured evidence, proposed changes and unresolved validation; it distinguishes implemented options from unverified guidance changes. |
| Traceability | The campaign completed all 72 jobs with zero input integrity issues. The campaign source passed 107 regression tests. The subsequent vertical-contact revision passed 113. The flight rows record the case seed, source and analysis IDs. [Results and provenance](../reports/project3/results/README.md) |

## Coverage of the course requirements

Appendix A maps all seven grading categories to report pages, tables and figures. The counts below refer to the items on pp. 5–6 of the brief. The course assigns no pass mark or sub-item scoring rule from which to calculate a grade. [Course brief](../reports/project3/RSLV_GNC_Project3.pdf) · [Engineering report](../reports/project3/Project3_Guidance_Engineering_Report.pdf)

| Requirement | Assessment |
| --- | --- |
| Six required baseline features (p. 5) | All six are implemented. Chapters 2 and 6 cover 3-DOF translation, ZEM/ZEV with time-to-go, position and velocity targeting, saturation, fixed-time PDG, and thrust-magnitude and terminal constraints. PDG minimizes squared acceleration, one of the two objectives allowed on p. 4. Table 6.2 tests an active upper bound and an infeasible horizon. |
| Four verification categories (p. 6) | All four are exercised. Both laws pass the nominal point-mass and SAOCOM-1A flight cases and all ten perturbed initial-state pairs in 3-DOF. The initial-state suite also repeats the nominal pair. The 6-DOF campaign includes navigation disturbances and mass, thrust, drag, density and gravity mismatch. Full-flight overall passes are 11/22 for ZEM/ZEV and 12/22 for PDG. Some conditions repeat, and the fractions describe only this campaign. |
| Six groups of required plots and metrics (p. 6) | All six appear. Chapter 4 gives trajectory and state histories; Chapters 2–3 give guidance acceleration, ZEM/ZEV, thrust and constraints; Chapter 7 gives contact errors, propellant, effort and computation time. Appendix A provides the current figure and table cross-references. The navigation and active-bound diagnostics add detail in Chapters 5–6. |
| Estimated-state input and hidden truth (p. 4) | All 44 full-flight input audits identify the Project 2 filter as the position/velocity source. The onboard main-propellant gauge reads simulated propellant with a configured knowledge error. RCS mass and prescribed deck motion are supplied directly. Chapter 5 documents these assumptions. A strict interpretation covering every onboard input leaves an independence gap. [Simulator interface](f9sim/sim.py) |
| Deliverables, stretch goals and final question (pp. 5, 7–8) | The manual, derivations, code, test scripts, comparison and limitations are present. Chapter 9 uses the short-deadline and GNSS cases to discuss failure and a candidate redesign. Flight results include the shared terminal capture controller. The course lists Monte Carlo, free-final-time optimization and successive convexification as stretch goals. A 12–15 minute presentation and Q&A are required. No presentation artifact was identified in this project tree. |

## Review of the original TODOs

| Original TODO | Disposition and reason |
| --- | --- |
| Cross-reference assignment and campaign evidence | Complete. Appendix A maps grading categories and required plots. Chapter 7 and the flight CSV identify the measured cases and seeds. |
| Confirm byline and prepare presentation | Byline and requested cover date are complete. Prepare the required 12–15 minute presentation and Q&A. Section 9.6 summarizes the redesign proposals and unverified claims. A new redesign campaign is optional. |
| Draw vehicle and sensor/actuator stations to scale | Optional illustration. Chapters 3–5 already document the geometry and interfaces. The brief requires the guidance architecture, which Fig. 1.1 shows. |
| Trace a density or drag perturbation to loads at contact | Optional for deeper causal analysis. The required model-mismatch comparison already includes both perturbations in Table 7.4. |
| Halve the contact integration step | Unperformed optional convergence study. The report now states the 5 ms precontact detection grid and 0.5 ms post-contact substeps. Refining only the post-contact substep cannot assess convergence of the first-contact state; the precontact step must also be refined. |
| Plot GNSS estimate minus truth through capture | Complete. The report's navigation chapter now plots estimated-minus-actual CG height and upward velocity on the mission clock, with capture events and contact. The GNSS offset remains active at contact, so its 470 s removal is outside the observed interval. [Portable histories and reproduction](../reports/project3/results/README.md#active-thrust-bound-and-navigation-error). Propellant-gauge independence is a separate question. |
| Plot the active thrust bound and annotate the infeasible case | Complete. The report now shows the original thrust histories and terminal position/velocity for both laws. Table 6.2 retains endpoint errors and identifies unavailable trajectory metrics for infeasible PDG. The figure distinguishes sampled continuous feedback from 80 held PDG intervals. |
| Replay the first rejected replan with fixed latency | Unperformed optional experiment, retained as future work in §9.1. The short command-selection section was merged into §2.3. A controlled replay is needed to attribute contact changes to previous-plan reuse; existing counts alone do not establish that effect. |
| Evaluate the braking-margin redesign | Unimplemented optional redesign, described in §9.1. A future matched-state comparison must measure contact errors, thrust margin, propellant and full-call computation time. The report does not claim a validated adaptive terminal-time rule. |

The report no longer includes blue task boxes or a submission checklist. Submission tasks remain above; optional investigations in this table remain open unless marked complete. Additional vehicle artwork and an aerodynamic load-to-contact trace were removed from the report's task notes, while the existing geometry and model-mismatch results remain.

## Rerunning the full flight campaign

From `simulator/`, use a new output directory for each campaign. This command runs the complete 44-job flight matrix and preserves the configured case seeds. Chapter 8 gives the complete campaign command and the figure export procedure.

```bash
.venv/bin/python -m analysis.project3 run --model 6dof --suite sensitivity --suite uncertainty --output build/report_full
.venv/bin/python -m analysis.project3 inspect --campaign build/report_full
```
