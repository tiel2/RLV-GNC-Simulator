# Project 3 · Reusable launch vehicle landing guidance simulator

**Both guidance methods pass the nominal SAOCOM-1A landing.** Both use position and velocity estimates from the Project 2 navigation filter. ZEM/ZEV (zero-effort miss / zero-effort velocity) computes the acceleration needed to correct the predicted terminal errors. Powered descent guidance (PDG) plans a sequence of commands subject to engine constraints. The baseline implementation and verification campaign are complete. The main open question is why speeds at first landing-pad contact fall outside the limits when flight conditions change. [Engineering report (PDF)](reports/project3/Project3_Guidance_Engineering_Report.pdf) · [Course brief](reports/project3/RSLV_GNC_Project3.pdf)

## Project status

| Study | Result |
| --- | --- |
| Baseline verification | The guidance algorithms were tested in 28 three-degree-of-freedom (3-DOF) point-mass runs. Both then flew the same 22 conditions in the six-degree-of-freedom (6-DOF) simulator. ZEM/ZEV passed **11/22** overall assessments and PDG passed **12/22**. Of the 21 failed flights, **19 settled after touchdown but missed a contact-speed limit**. Both flights with a shortened deadline tipped over. [Full flight results](reports/project3/results/unlimited/flight_metrics.csv) |
| First-contact experiment | A vertical controller used predicted speed at first pad contact. Across four seed-0 conditions (nominal, offshore recovery, GNSS bias and higher gravity) and two guidance methods, the number meeting the descent-speed limit rose from **2/8 to 6/8**. The number passing all terminal criteria rose from **2/8 to 4/8**. [All 16 comparison flights](reports/project3/results/vertical_contact/flights.csv) |
| Open issues | Both methods still exceeded the **1 m/s** horizontal speed limit offshore. Under higher gravity, the estimated pad clearance was about **1.14 m** too high roughly 0.2 s before contact. Faster planning under the shortened deadline still produced landings outside the soft-landing limits. [Contact predictions](reports/project3/results/vertical_contact/predictions.csv) · [Planner comparison](reports/project3/results/lcvx_comparison/deadline_short.json) |

Baseline flights assume **unlimited nitrogen for the reaction control system (RCS)** and track cumulative consumption. The default vertical controller uses `legacy` mode, and PDG uses the SLSQP planner. The `predict` vertical controller and `lcvx` convex-relaxation planner are experimental options. At first contact, horizontal speed must be **at most 1 m/s** and descent speed must be **1–2 m/s**. The terminal assessment checks four position and velocity criteria. The overall assessment also checks attitude, computation time, fuel and post-touchdown settling. [Acceptance criteria](simulator/data/project3_problem.json)

## Getting started

1. **Read the results.** Start with the executive summary, then compare the nominal and offshore flights in the recovery-profile results in Chapter 7. [Engineering report](reports/project3/Project3_Guidance_Engineering_Report.pdf)
2. **Reproduce one nominal flight.** Run the commands below from the project root with Python 3.12. A fresh checkout contains the inputs for this run. If you already have the simulator environment, skip its creation and dependency installation.
3. **Choose a first contribution.** The team checklist gives each of the four suggested roles a starting file and a concrete deliverable. The published CSVs are enough to begin the analysis. [Team tasks and submission checklist](simulator/PROJECT3_TODO.md)

```bash
cd simulator
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m analysis.project3 run --model 6dof --suite sensitivity \
  --case nominal --algorithm zemzev --seed 0 --output build/first_nominal
.venv/bin/python -m analysis.project3 inspect --campaign build/first_nominal
```

Open `build/first_nominal/runs/sensitivity/nominal/zemzev/flight_summary.json`. Expect `miss` (horizontal position error) of about **1.07 m**, `v_sink` (descent speed) of about **1.35 m/s**, and `assessment.terminal_pass` set to **true**. Use a fresh output directory for each rerun. Local runs go under `simulator/build/`. The tables and figures distributed with the project are under `reports/project3/results/`. [Run and reproduction guide](simulator/README.md)

## Project resources

- **Submission** · [Team checklist](simulator/PROJECT3_TODO.md) · [Report source (LaTeX)](reports/project3/Project3_Guidance_Engineering_Report.tex) · [Course brief](reports/project3/RSLV_GNC_Project3.pdf)
- **Results and reproduction** · [Results and commands by study](reports/project3/results/README.md) · [Technical reference and operator’s manual](reports/project3/RLV_Simulator_Technical_Reference_and_Operators_Manual.pdf)
- **Model background** · [Project 2 report](reports/project2/Project2_Simulator_and_Navigation_Report.pdf) · [Reference papers](reports/project3/references/) · [Independent cross-checks](development/README.md)
