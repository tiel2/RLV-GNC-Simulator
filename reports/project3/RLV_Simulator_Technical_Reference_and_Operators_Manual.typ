// Build with Typst 0.15.1 or later from this directory.
// typst compile --pdf-standard a-2b --no-pdf-tags RLV_Simulator_Technical_Reference_and_Operators_Manual.typ
#set document(
  title: "Reusable Launch Vehicle Simulator",
  description: "Technical reference and operator’s manual for the RLV simulator.",
)
#let ink = rgb("#172735")
#let accent = rgb("#145668")
#let muted = rgb("#475b68")
#let rule = rgb("#cbdae1")
#let pale = rgb("#edf4f6")
#set page(
  paper: "a4",
  margin: (x: 21mm, top: 19mm, bottom: 19mm),
  header: context if here().page() > 1 [
    #set text(size: 8pt, fill: muted)
    RLV SIMULATOR #h(1fr) TECHNICAL REFERENCE AND OPERATOR’S MANUAL
    #v(2pt)
    #line(length: 100%, stroke: 0.5pt + rule)
  ],
  footer: context if here().page() > 1 [
    #line(length: 100%, stroke: 0.5pt + rule)
    #set text(size: 8pt, fill: muted)
    PROJECT 3 #h(1fr) #counter(page).display("1")
  ],
)
#set text(font: "DejaVu Sans", size: 9.3pt, fill: ink, lang: "en")
#set par(leading: 0.58em, spacing: 0.76em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 19pt, fill: accent)
#show heading.where(level: 2): set text(size: 12pt, fill: accent)
#show heading.where(level: 3): set text(size: 10pt, fill: accent)
#show raw: set text(font: "DejaVu Sans Mono", size: 0.88em)
#show raw.where(block: true): it => block(
  width: 100%, inset: 9pt, radius: 2pt, fill: pale, breakable: false, it,
)
#show figure.caption: set text(size: 8.5pt, fill: muted)
#let matrix(columns, headers, ..body) = {
  set text(size: 8.45pt)
  set par(leading: 0.48em)
  table(
    columns: columns, align: left + top, inset: 4.7pt,
    stroke: (x: none, y: 0.45pt + rule),
    fill: (col, row) => if row == 0 { pale },
    table.header(..headers.map(value => strong(value))),
    ..body,
  )
}
#let node(body) = block(
  width: 100%, height: 32pt, inset: 4pt, radius: 2pt,
  fill: pale, stroke: 0.6pt + rule, align(center + horizon, body),
)
#let arrow = align(center + horizon, text(fill: accent, "→"))
#let diagram(columns, ..items) = {
  set text(size: 8.2pt)
  grid(columns: columns, column-gutter: 3pt, row-gutter: 5pt, align: horizon, ..items)
}
#let plot(file, caption, width: 94%) = figure(
  image("results/unlimited/" + file, width: width), caption: caption,
)

#v(23mm)
#text(size: 10pt, weight: "bold", fill: accent)[M2795.007800  /  PROJECT 3]
#v(11mm)
#text(size: 32pt, weight: "bold")[Reusable Launch Vehicle Simulator]
#v(5mm)
#text(size: 18pt, fill: accent)[Technical Reference and Operator’s Manual]
#v(13mm)
#line(length: 100%, stroke: 0.8pt + rule)
#v(4mm)
#matrix((35mm, 1fr), ([Document record], [Edition]),
  [Revision], [25 Nov 2026 edition],
  [Issue date], [26 November 2026],
  [Scope], [Vehicle dynamics, navigation, flight control, landing guidance, operation, and verification],
  [Software baseline], [Implementation in `simulator/`. See @app-repro for the source identifier and runtime.],
)
#v(8mm)
This manual specifies how to run the reusable launch vehicle simulator and how to interpret its results. It covers Falcon 9 first-stage recovery with navigation in the loop, from launch-site alignment through first contact and post-contact settling. It also defines the translational benchmark used to compare landing guidance algorithms.

#pagebreak()
#outline(title: [Contents], depth: 1)
#v(6mm)
*Reading paths.* For a first run, start at @installation. For repeatable comparisons and output files, use @operation. For equations and interface definitions, use @frames–@guidance.

#pagebreak()
= Scope and System Overview <scope>

The simulator models a launch stack through main engine cutoff and separation, then continues with first-stage recovery to a land pad or a modeled droneship deck. The return-to-launch-site (RTLS) and autonomous spaceport drone ship (ASDS) profiles use mission-specific event times and parameters. The first stage flies under a reference sequencer. The landing phase can use reference guidance, analytical zero-effort miss and zero-effort velocity (ZEM/ZEV) guidance, or optimization-based powered descent guidance (PDG).

#matrix((25mm, 1fr, 1fr), ([Mode], [Scope], [Use]),
  [3 DOF], [Target-frame point mass with commanded thrust acceleration, fixed mass, constant gravity, and specified terminal time.], [Isolate endpoint targeting, saturation, feasibility, and control effort.],
  [6 DOF], [Rigid-body translation and rotation with optional slosh and bending, sensor models, navigation, actuators, and landing-leg contact.], [Evaluate closed-loop trajectories, tracking, first-contact errors, and settling.],
)

The 3-DOF comparison applies the guidance models directly to translational motion. The 6-DOF result includes navigation errors, command tracking, engine start and shutdown, and the shared terminal approach. These stages determine what a successful guidance plan can achieve in flight. See @results and @limitations.

= Installation and First Run <installation>

== Runtime and dependencies

Use a Linux shell from the directory containing the repository for the commands below. The reference runtime is CPython 3.12.3 on x86-64 Linux. The simulator uses NumPy and SciPy. Plot generation uses Matplotlib. The compatibility ranges are in `simulator/requirements.txt`, and `reports/project3/results/requirements.lock.txt` records the reference environment. An existing `.venv` can be used when it contains these dependencies.

```bash
cd RLV-GNC-Simulator/simulator
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

To install the recorded package versions in a new environment, use `-r ../reports/project3/results/requirements.lock.txt` in the install command.

== Run a mission

Run the following commands from `simulator/`. The mission list prints each ID, recovery profile, block identifier, and title. Select the landing guidance law explicitly because the single-flight default is `reference`.

```bash
.venv/bin/python run.py --list
.venv/bin/python run.py saocom1a --guidance zemzev --seed 0
```

Expect an outcome line, a time-ordered mode transition list, and a scalar summary. The reference setup reports the following excerpt.

```text
    436.5 s  aero_descent -> landing_burn
    465.9 s  landing_burn -> touchdown
  outcome            landed
  rcs_layout         legacy20
  rcs_supply         unlimited
  miss               1.068
  v_sink             1.347
  landing            nominal
```

Read `miss` in metres and `v_lat` and `v_sink` in metres per second. `v_sink` is positive downward. Use the campaign procedure in @operation to retain the inputs, artifacts, and formal assessment.

= System Architecture and Configuration <architecture>

#figure(
  diagram((1fr, 12pt, 1fr, 12pt, 1fr, 12pt, 1fr),
    node([Vehicle and environment]), arrow, node([IMU, GNSS, radar]), arrow,
    node([Navigation estimates]), arrow, node([Flight manager and guidance]),
    grid.cell(align: center)[#text(fill: accent)[↑]],
    grid.cell(colspan: 5)[], grid.cell(align: center)[#text(fill: accent)[↓]],
    node([Forces and moments]), [←], node([Engines, fins, RCS, legs]), [←],
    node([Control and allocation]), [←], node([Attitude and throttle commands]),
  ),
  caption: [Closed-loop simulation. The plant also supplies contact and modeled vehicle measurements.],
) <fig-closed-loop>

The simulator advances the plant in inertial coordinates. Sensors sample the plant and add measurement errors. Navigation estimates the state at the IMU and maps it to the center of mass (CG). The flight manager selects a mode and commands attitude, engine set, throttle, and deployment. The controller converts attitude error to moment demand. Actuators and contact forces close the loop. Separate nominal flight-software models allow plant parameters to be dispersed for mismatch tests.

#matrix((37mm, 1fr, 1fr), ([Subsystem], [Principal interface], [Rate or trigger]),
  [Dynamics and IMU], [State to sensor increments. Commands to forces and moments.], [200 Hz RK4 integration and inertial mechanization in free flight.],
  [GNSS and radar], [Position and velocity fixes, radar altitude observations.], [10 Hz GNSS and 20 Hz radar.],
  [Navigation covariance], [IMU-driven uncertainty propagation and measurement updates.], [50 Hz propagation with measurement updates at their own rates.],
  [Control and sequencing], [Navigation estimate to mode events, attitude demand and actuator allocation.], [50 Hz. Landing command is evaluated on these ticks.],
  [Guidance updates], [Impact prediction and PDG replanning.], [5 Hz guidance ticks. PDG can attempt an initial plan on entry to its active interval.],
  [Contact and logging], [Footpad penetration to deck reaction. Sampled state to operator outputs.], [0.5 ms contact integration step by default. Flight history logging defaults to 10 Hz.],
)

== Configuration inputs

#matrix((48mm, 1fr), ([Location], [Function]),
  [`data/parameters.json`], [Physical, environmental, sensor, and tuning constants. Parameter records include units, source, and confidence classification.],
  [`data/missions.json`], [Mission profiles, launch and recovery geometry, vehicle block, event times, and settings. Use `run.py --list` for keys.],
  [`data/aero_computed.json` `data/aero_correlations.json`], [Aerodynamic coefficient tables and correlation inputs.],
  [`data/telemetry/`], [Archived telemetry and events used for calibration and comparison.],
  [`data/project3_problem.json`], [Benchmark and flight case definitions, terminal limits, PDG settings, and experiment designs.],
  [`f9sim/sim.py`], [`Config` defaults and the run loop. Campaign jobs record their resolved settings.],
)

For 6-DOF campaigns the runner applies the Project 3 flight defaults, case overrides, and optional `--config-json` overrides in that order. The selected algorithm sets `guidance`. The mission and seed are separate job fields. Inspect `run_manifest.json` to see the resolved inputs. The full state and its estimated counterpart may both be logged for analysis.

#pagebreak(weak: true)
= Reference Frames, States, and Conventions <frames>

Use SI units in equations. Angles in the integrator and guidance interfaces are in radians. Selected contact and plot outputs report degrees. Time in flight histories is simulation time in seconds. Host computation time is a separate measurement.

#matrix((28mm, 1fr), ([Frame], [Definition]),
  [ECI], [Earth-centered inertial axes coincident with ECEF at launch epoch. The rotation axis is the positive third axis. The simulator integrates translational state in ECI.],
  [ECEF], [Earth-centered Earth-fixed axes rotating about the spin axis at the modeled Earth rate. The ellipsoid and target site use this frame.],
  [Target ENU], [East, north, and up axes at the landing target. The guidance origin accounts for the modeled vertical deck motion when supplied.],
  [Body], [Axes fixed to the vehicle, with positive first axis along the vehicle toward the nose. Body angular rate is expressed in these axes. The scalar-first quaternion maps body vectors into ECI.],
)

For ECI position $r_i$ and velocity $v_i$, let $R_(e i)$ map ECI vectors to ECEF and let $R_(L e)$ map ECEF vectors to target ENU. Denote Earth spin by $Omega$, the ECEF target by $r_(e,0)$, and vertical deck displacement and rate by $h_d$ and $dot(h)_d$.
$ r_e = R_(e i) r_i, quad v_e = R_(e i) v_i - Omega times r_e $
$ r_L = R_(L e)(r_e - r_(e,0)) - h_d e_U, quad
  v_L = R_(L e) v_e - dot(h)_d e_U $
The unit vector $e_U$ points upward. Guidance uses CG position and velocity. The target CG height accounts for the CG-to-footpad-plane distance. The assessment uses the footpad-plane center for position and CG for velocity at first contact. The target deck-relative CG velocity is $(0, 0, -1.5)$ m/s.

#matrix((18mm, 43mm, 1fr), ([Index], [State], [Units and interpretation]),
  [0–2], [Position $r_i$], [m, ECI],
  [3–5], [Velocity $v_i$], [m/s, ECI],
  [6–9], [Attitude $q$], [Unit quaternion, scalar first, body to ECI],
  [10–12], [Angular rate $omega$], [rad/s, body axes relative to ECI],
  [13], [First-stage main propellant $m_p$], [kg],
  [14–17], [Liquid oxygen slosh], [Two lateral displacements in m and their rates in m/s],
  [18–21], [RP-1 slosh], [Two lateral displacements in m and their rates in m/s],
  [22–25], [First bending mode], [Two lateral modal coordinates and rates with unit modal mass],
  [26], [RCS nitrogen (cumulative use, or finite stock remaining)], [kg],
)

#pagebreak(weak: true)
= Vehicle Dynamics and Environmental Models <dynamics>

== Rigid-body equations

Let $C(q)$ rotate body vectors to ECI, $F_b$ be the total external nongravitational force in body axes, $m$ be total mass, and $g_(J_2)$ be the modeled gravity. Translation is that of the whole system. Internal slosh forces affect the rigid-body moments and leave the total system force balance unchanged.
$ dot(r)_i = v_i, quad dot(v)_i = C(q) F_b / m + g_(J_2)(r_i) $
For a body-frame angular rate $omega$, quaternion kinematics are $dot(q)=1/2 q ⊗ (0, omega)$, where the product denotes quaternion multiplication. The integrator normalizes the attitude quaternion. With inertia $I$, external moment $M_b$, slosh moment $M_s$, nozzle-to-CG distance $l_e$, positive main propellant flow $dot(m)_"out"$, and transverse rate $omega_⊥$, the rigid-body moment equation has the form
$ I dot(omega) = M_b + M_s - omega times (I omega) - dot(I) omega
  - dot(m)_"out" l_e^2 omega_⊥. $
The mass model updates the CG and inertia with propellant consumption, stack configuration, and, with a finite tank, RCS gas depletion. With slosh active, the rotational inertia represents the rigid portion. Integration uses fourth-order Runge–Kutta. Stage and actuator updates enter the integration through the simulator event loop.

== Earth, atmosphere, and aerodynamics

The Earth model uses the WGS-84 ellipsoid, uniform rotation, and central gravity with the second zonal harmonic $J_2$. The atmosphere uses the U.S. Standard Atmosphere 1976 lower-atmosphere layer formulas sampled on a 50 m grid, with an exponential tail above 86 km. The optional wind model uses an altitude-dependent mean and a first-order Gauss–Markov gust. Dynamic pressure is $q_"dyn" = rho norm(v_"air")^2 / 2$, where the air-relative velocity accounts for the rotating atmosphere and modeled wind.

Body loads use coefficient tables indexed by Mach number and incidence for the applicable vehicle configuration. The model converts coefficients to force with dynamic pressure and reference area and applies moments with the corresponding force arms. Grid-fin forces depend on flow and deflection. Engine-first descent includes a model for the reduction in drag by the retropropulsive plume. See `f9sim/aerodynamics.py` and the aerodynamic data files in @architecture.

== Propulsion, flexibility, and contact

For each active main engine, the pressure-corrected thrust is $T = ell T_"vac" - A_e p_"amb"$, with thrust level $ell$, nominal vacuum thrust $T_"vac"$, exit area $A_e$, and ambient pressure $p_"amb"$. The nominal mass flow is $ell T_"vac" / (g_0 I_"sp,vac")$. The cluster models individual engine position and gimbal, ignition, throttle lag, and shutdown. It uses nine engines for ascent, three for modeled recovery burns, and the center engine for landing. Project 3 follows Team 1’s Project 2 supply assumption. RCS nitrogen is unlimited by default. State 26 integrates cumulative gas use from zero and the RCS contribution to mass, CG and inertia stays fixed. Nozzle thrust limits still apply. A finite tank tracks remaining stock in state 26 and cuts thrust at depletion. The archived default20 campaign used a finite 100 kg tank.

Each propellant tank has a lateral slosh mass with stiffness scheduled by axial specific force. The schematic slosh equation is $dot.double(s) + 2 zeta_s omega_s dot(s) + omega_s^2 s = -a_"wall"$, with damping ratio $zeta_s$, natural frequency $omega_s$, and wall reaction acceleration $a_"wall"$. The mode is held at rest below the modeled coast threshold.

The first bending mode in each lateral plane comes from a free-free Euler–Bernoulli beam. Tables of mode properties vary with propellant load. The modal equation is $dot.double(eta) + 2 zeta_b omega_b dot(eta) + omega_b^2 eta = Q_b$, where $Q_b$ is the generalized forcing from lateral loads, including engine and fin loads. Mode slopes affect the thrust direction and flex alters the IMU motion when enabled.

The contact model applies stiff penalty forces and friction at four footpads. A strut at its crush-force plateau shortens until its stroke limit is reached. The solver reduces the time step at contact, cuts the main engine, and propagates until the vehicle settles, tips, or reaches a termination condition. The reported flight outcome can differ from the first-contact guidance assessment.

#pagebreak(weak: true)
= Sensors, Navigation, and Flight Control <navigation>

== Sensors and state estimate

The IMU supplies angular increments and specific-force increments at its mounting point. Lever arm, bending, bias, scale factor, misalignment, and noise affect these measurements. GNSS provides position and velocity updates. The radar altimeter provides a deck or terrain range observation when enabled and valid. Configured outages and injected measurement errors exercise sensor availability and integrity.

Inertial mechanization corrects the measured increments for estimated bias and diagonal scale factors. For corrected angular increment $Delta theta$, corrected specific-force increment $Delta v_b$, and step $Delta t$, the main updates are
$ q^+ = q ⊗ exp_q(Delta theta), quad
  v_i^+ = v_i + C(q_"mid") Delta v_b + g(r_"mid") Delta t, $
$ r_i^+ = r_i + (v_i + v_i^+) Delta t / 2. $
The error-state Kalman filter propagates covariance through a linearized inertial error model and applies residuals from available sensors. For measurement residual $y$, observation Jacobian $H$, prior covariance $P^-$, and measurement covariance $R$, the ordinary update gain is $K=P^- H^T (H P^- H^T + R)^(-1)$ before applying the consider-state structure. State corrections feed back into the strapdown solution. The filter estimates 26 error components and carries 12 IMU misalignment components in covariance as Schmidt consider states. The latter components have zero correction gain. Alignment uses the surveyed pad position and zero-velocity observations before ascent.

The normal guidance path takes position and velocity from the filter and uses the onboard mass model to convert the IMU reference point to CG. The estimated propellant quantity is the simulated actual quantity with a configured multiplicative gauge error. The modeled RCS mass contribution is read from the plant and deck motion is supplied directly as known. These interfaces represent idealized onboard information channels. `--perfect-nav` gives the controller and guidance the simulated actual translational and attitude states for diagnostic comparisons.

== Controller and actuator allocation

The attitude controller converts the quaternion error to a short rotation vector $e_q$ in body axes. In the attitude loop, the nominal rate demand is $-e_q / tau_"att"$. The controller limits it by the slew rate and braking authority. The rate loop uses the resulting rate demand $omega_c$, estimated rate $omega$, and aerodynamic feedforward moment $hat(M)_"aero"$ to form the vehicle moment demand.
$ M_c = I (omega_c - omega) / tau_"rate" - hat(M)_"aero". $ Here $I$ denotes the principal inertias and the equation applies componentwise. The allocator distributes the demand in order through thrust vector control (TVC), grid fins, and RCS. The configuration can apply a bending notch filter to control feedback and can disable slosh and bending for rigid-body comparisons. This controller is shared across the three landing guidance options.

= Mission Sequence and Landing Guidance <guidance>

== Flight sequencing

#figure(
  diagram((1fr, 12pt, 1fr, 12pt, 1fr, 12pt, 1fr),
    node([Ascent]), arrow, node([Main engine cutoff]), arrow,
    node([Separation and flip]), arrow, node([Boostback for RTLS]),
    grid.cell(colspan: 6)[], grid.cell(align: center)[#text(fill: accent)[↓]],
    node([Touchdown and settling]), [←], node([Landing burn]), [←],
    node([Aerodynamic descent]), [←], node([Coast and entry burn]),
  ),
  caption: [Typical first-stage flight sequence. The mission profile determines the applicable recovery burns.],
)

The flight manager combines mission-specified events, such as main engine cutoff and the entry burn window, with computed events, such as boostback cutoff and landing ignition. The impact predictor estimates the landing-site miss during recovery. The reference landing law uses vertical stopping acceleration and a lateral velocity command limited by stopping distance. It reduces lateral steering as the stage approaches an upright attitude at touchdown.

Both Project 3 methods use the same target, translation model, onboard acceleration estimate, and engine limits. In target ENU their prediction model is $dot(r)=v$ and $dot(v)=a+u$, where $a$ is known non-thrust acceleration and $u$ is thrust acceleration. Flight guidance forms $a$ from its own gravity, Coriolis, centrifugal, and drag models. The comparison point mass uses constant gravity as $a$.

== Analytical ZEM/ZEV guidance

When the landing deadline is first set, the simulator estimates the transit time assuming constant vertical deceleration.
$ tau_0 = "clip"(2 max(h,0) / max(s+s_f,1 thin "m/s"), 0.05 thin "s", 120 thin "s"). $
Here $h$ is the estimated vertical distance from the target CG height, and $s$ and $s_f$ are the current and desired downward speeds. The configured time scale multiplies $tau_0$ before setting the deadline $t_f$. On each command evaluation, the law uses $tau=max(t_f-t,tau_"floor")$.

Propagating the estimated state over $tau$ with $u=0$ gives the zero-effort endpoint. Subtract that endpoint from the target $(r_f,v_f)$.
$ "ZEM" = r_f - (r+v tau + a tau^2/2), quad
  "ZEV" = v_f - (v+a tau). $
To reach the target with minimum squared thrust acceleration in the unconstrained model, the two control moments must equal these residuals.
$ integral_0^tau (tau-s) u(s) dif s = "ZEM", quad
  integral_0^tau u(s) dif s = "ZEV". $
The minimum-norm function lies in the span of the two moment kernels, so $u(s)=b+c s$. Substitution gives
$ mat(tau^2/2, tau^3/6; tau, tau^2/2) mat(b; c)
  = mat("ZEM"; "ZEV"), quad u(0)= 6 "ZEM"/tau^2 - 2 "ZEV"/tau. $
The closed-loop command evaluates this first acceleration from each new estimate and applies magnitude and tilt limits. Saturation can prevent endpoint convergence. The guidance trace records the two residuals, the raw acceleration, and saturation.

== Fixed-time powered descent guidance

PDG divides the remaining horizon into $N=80$ intervals with zero-order hold. The interval duration is $h_s=(t_f-t)/N$. The following equations give the state at the next node.
$ r_(k+1) = r_k + h_s v_k + (h_s^2/2)(a+u_k), quad
  v_(k+1) = v_k + h_s (a+u_k). $
Summing the velocity and position increments gives the same two endpoint moments as ZEM/ZEV in discrete form. The velocity weights are $h_s$. The position weights are $h_s[t_f-t-(k+1/2)h_s]$. The solver minimizes control effort subject to these two vector equalities and the engine and pointing bounds
$ J = h_s sum_(k=0)^(N-1) norm(u_k)^2, quad
 r_N = r_f, quad v_N = v_f, $
$ T_min <= m norm(u_k) <= T_max, quad
  u_(k,U) >= norm(u_k) cos(theta_max). $
Mass $m$ and known acceleration $a$ are fixed within each plan and refreshed at replanning. The terminal equalities have no slack. An equality-only minimum-effort solution is accepted if it also satisfies the inequalities. Otherwise SLSQP solves the constrained problem. A positive lower thrust bound can make the 3D admissible set nonconvex. A numerical solution in this case carries a feasibility check and local numerical optimality status. An independent forward propagation checks endpoint errors and original thrust and tilt limits before acceptance. The numerical tolerances are 1 mm in position, 0.1 mm/s in velocity, 1 N in thrust, and $10^(-6)$ rad in tilt.

== Replanning, command selection, and capture

#figure(
  diagram((1fr, 12pt, 1fr, 12pt, 1fr, 12pt, 1fr),
    node([Estimated state and target]), arrow, node([PDG plan and acceptance check]), arrow,
    node([Valid plan or ZEM/ZEV fallback]), arrow, node([Blend with terminal capture]),
  ),
  caption: [Landing command path for PDG. ZEM/ZEV mode uses its analytical command directly at the blending stage.],
)

A planning attempt must complete within the configured host timing budget, 20 ms by default. On rejection, the planner can use a previous verified plan while it remains eligible, with a default age limit of 0.6 s. Otherwise the flight manager retains the ZEM/ZEV command. The capture weight decreases as a separate descent-time estimate passes the configured 6 s to 2 s window. In terminal capture the common controller reduces lateral steering, commands upright attitude, and applies the engine cutoff logic. The discrete planning deadline and actual first-contact time are recorded separately.

= Operating Procedures <operation>

Run these procedures from `simulator/`. Use a new or empty output directory for each `run` or `check` call. The campaign runner starts isolated worker processes and sets BLAS, OpenMP, and MKL thread limits to one in each worker. Set the same environment for single-flight comparisons when comparing host timing.

== Compare the two landing laws for one mission

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m analysis.project3 run \
  --suite sensitivity --model 6dof --case nominal --seed 0 \
  --output build/manual_repeat_nominal
```

Expect two completed jobs. Find the campaign status in `build/manual_repeat_nominal/campaign.json`. The per-algorithm directories are `build/manual_repeat_nominal/runs/sensitivity/nominal/zemzev/` and `build/manual_repeat_nominal/runs/sensitivity/nominal/pdg/`. Open `flight_summary.json` in each directory and examine `outcome`, `assessment.terminal_pass`, and `assessment.pass`. For a failure, inspect the entries of `assessment.checks` and the corresponding guidance log. In the verified nominal pair, both jobs completed, both boosters settled, and both assessments passed.

== Run the translational benchmark and the full campaign

```bash
.venv/bin/python -m analysis.project3 run \
  --suite baseline --model 3dof --output build/baseline

.venv/bin/python -m analysis.project3 run \
  --suite all --model both --workers 2 --output build/full
```

The first command runs six jobs across nominal, upper-bound-active, and unreachable conditions. A completed job can have a failed assessment or an infeasible plan. Check `point_mass_metrics.json` for each case. The full campaign runs 28 point-mass jobs and 44 flight jobs. It includes the baseline, initial dispersion, flight sensitivity, and flight uncertainty suites. A seed override applies to the selected jobs. Leave it unset for the original case design.

== Apply a flight configuration override

Create `build/flight_override.json` containing `{"radar": false}`. Run the nominal case with a fresh output directory and inspect the resolved `radar` value in each job manifest.

```bash
.venv/bin/python -m analysis.project3 run \
  --suite sensitivity --model 6dof --case nominal \
  --config-json build/flight_override.json --output build/nominal_no_radar
```

An override replaces the corresponding top-level configuration entry. Use a documented `Config` attribute. For a nested object such as `dispersions`, supply the full override value required for the run.

== Inspect, reprocess, and regenerate figures

```bash
.venv/bin/python -m analysis.project3 inspect --campaign build/manual_repeat_nominal
.venv/bin/python -m analysis.project3 postprocess --campaign build/manual_repeat_nominal
.venv/bin/python ../reports/project3/results/plot_results.py \
  --output build/manual_figures
.venv/bin/python -m analysis.project3 check --output build/checks
```

The inspection should show `input_integrity_issues: []`. Postprocessing creates a new analysis subdirectory and updates the campaign README to point to it. The plotting command regenerates seven figures from the archived results and associated plotting data. For the current engineering report, export the complete campaign into `results/unlimited/` and pass that directory to the comparison plotter with `--data-dir`. The regression command writes `check_manifest.json` and `checks.log`. Use the recorded status and return code to interpret the log.

#block(breakable: false)[
== Interpret common operating conditions

#matrix((46mm, 1fr), ([Condition], [Operator action]),
  [Output directory already contains files.], [Choose another output directory. Use `postprocess --campaign` to derive new analysis from existing run artifacts.],
  [Campaign is partial or an artifact fails inspection.], [Read the affected job's `execution.log` and `run_manifest.json`. Preserve the old outputs and rerun the affected selection into a new directory.],
  [Job completed, assessment failed.], [Review the failed checks. Separate missing contact, terminal errors, timing, attitude, rate, reserve, and settling.],
  [PDG rejects a plan.], [Read `pdg_events.json` for the reason and `guidance_log.json` for the command source. An infeasible plan and a time-budget rejection have different meanings.],
  [Contact or settling is absent.], [Check the terminal mode, `t_max`, propellant, and the recorded physical outcome before comparing contact metrics.],
)
]

= Verification and Simulation Results <results>

== Criteria and data sources

First-contact position is evaluated at the footpad-plane center. First-contact velocity is evaluated at the CG relative to the deck. A terminal pass requires horizontal and vertical position errors at or below 5 m and 0.5 m and horizontal and vertical velocity errors at or below 1 m/s and 0.5 m/s. The vertical velocity error is relative to the target of −1.5 m/s. The overall assessment also checks guidance call time, contact attitude and body rate, usable main-propellant reserve, and nominal settling. The configured limits are 20 ms, 5°, 5°/s, and 1,000 kg respectively, plus nominal settling.

The campaign covers 22 paired flight conditions under unlimited RCS nitrogen, including ten sensitivity conditions and twelve uncertainty conditions. ZEM/ZEV met all four contact tolerances on 11 of 22 flights and all assessment checks on 11. PDG met the contact tolerances on 12 and all checks on 12. The three reference-guidance flights use the same supply assumption and are reported separately. Timing measures synchronous elapsed host time.

== Point-mass benchmark

The nominal benchmark begins at $(100,-60,1000)$ m and $(-1,2,-50)$ m/s in target ENU. It uses 35,000 kg, gravity $(0,0,-9.80665)$ m/s², a 30 m/s² maximum thrust acceleration, and a 25° tilt limit. The nominal horizon is 38.835 s. The horizontal and vertical dispersion cases vary position and velocity separately and in combination.

#matrix((32mm, 1fr, 1fr), ([Case], [ZEM/ZEV], [PDG]),
  [Nominal], [Passed. Control effort 4,748.139 m²/s³.], [Passed. Control effort 4,748.139 m²/s³.],
  [Upper bound active], [Failed terminal check. Position error 1.030 m and speed error 2.226 m/s.], [Passed with the thrust limit active. Endpoint errors were below $10^(-9)$ in SI units.],
  [Unreachable], [Failed terminal check. Position error 964.800 m.], [Returned infeasible at the 1 s horizon.],
  [Initial dispersion], [11 of 11 cases passed, including the repeated nominal case.], [11 of 11 cases passed, including the repeated nominal case.],
)

The nominal agreement follows from the shared minimum-effort model in the absence of active constraints. At the thrust limit, PDG redistributes acceleration across the horizon. Clipping the analytical command changes the position and velocity moments. In the unreachable case the PDG endpoint moment test rejects the request before optimization.

#block(breakable: false)[
== Reference guidance on three recovery profiles

SAOCOM-1A reached first contact 0.26 m from its target at 0.62 m/s downward (nominal). CRS-11 reached first contact 0.88 m from its target at 0.14 m/s downward (nominal). ASDS reached first contact 1.73 m from its target at 1.40 m/s downward (nominal). All three settled. ASDS met all four contact tolerances. Both land-site reference flights descended more slowly than the 1–2 m/s acceptance band. See `results/unlimited/reference.csv`.

== Nominal flight

Both nominal SAOCOM-1A flights used seed 0. Contact horizontal miss was 1.068 m for ZEM/ZEV and 1.169 m for PDG. The corresponding contact sink speeds were 1.347 and 1.416 m/s.

#matrix((1fr, 25mm, 25mm), ([Metric], [ZEM/ZEV], [PDG]),
  [Horizontal position error (m)], [1.068], [1.169],
  [Vertical position error (m)], [0.002], [0.005],
  [Horizontal velocity error (m/s)], [0.464], [0.447],
  [Vertical velocity error (m/s)], [0.153], [0.084],
  [Main propellant used in landing (kg)], [7756.673], [7757.225],
  [Nitrogen used over mission (kg)], [482.195], [482.702],
  [Full-call median (ms)], [0.178], [0.189],
  [Full-call 95th percentile (ms)], [0.184], [4.892],
)

#plot("trajectory.png", [Nominal CG trajectories.]) <fig-trajectory>
#plot("position_velocity.png", [ENU position and velocity.]) <fig-state>
#plot("acceleration.png", [Applied acceleration.]) <fig-guidance>
#plot("zem_zev.png", [Zero-effort miss and velocity.]) <fig-zem>
#plot("fuel_effort.png", [Main propellant, nitrogen use and integrated applied effort.]) <fig-constraints>

== Sensitivity and failure cases

ZEM/ZEV passed 3 of 10 sensitivity cases and 8 of 12 uncertainty cases overall. PDG passed 4 of 10 sensitivity cases and 8 of 12 uncertainty cases overall. The short-deadline contact sink speeds were 20.23 m/s (ZEM/ZEV) and 20.17 m/s (PDG).

#plot("terminal_errors.png", [Nominal first-contact errors and acceptance limits.]) <fig-errors>
#plot("timing_objective.png", [Nominal guidance time, planner time and objective.]) <fig-failures>

#pagebreak(weak: true)
= Model Limitations and Applicability <limitations>

#matrix((39mm, 1fr), ([Assumption], [Consequence]),
  [Vehicle parameters], [Published values, telemetry-based estimates, correlations, and engineering assumptions share the parameter ledger. The confidence field and source identify the basis of each input. Calibration inputs can influence agreement on the flights used to derive them.],
  [Navigation and gauges], [The vehicle position and velocity use the filter in normal operation. The propellant gauge uses the simulated actual quantity with multiplicative error, and RCS gas quantity and deck motion are idealized direct inputs. Combined navigation and vehicle-information integrity requires further assessment.],
  [Prediction and actuation], [PDG freezes mass and known acceleration within each plan. The prediction propagates thrust acceleration directly. The plant includes throttle and attitude response, cutoff, changing mass, and shared terminal capture.],
  [Contact and structures], [The contact model uses lumped penalty forces, friction, and limited strut stroke. Slosh and bending use reduced-order representations. Settling and leg loads are sensitive to these assumptions.],
  [Timing and statistics], [The host budget rejects late plans, while the simulator clock excludes computation latency. The sensitivity study covers selected cases and a small seed set. Its pass fractions describe those runs.],
)

The strongest failure in the comparative flights came from insufficient braking margin under a shortened deadline. A practical redesign would screen candidate deadlines against a conservative stopping envelope before committing to descent. The envelope would account for available thrust, actuator response, and uncertainty in vertical state and acceleration. The simulator can evaluate this proposal with a paired sweep of arrival-time scale, thrust loss, actuator lag, vertical navigation error, and combined dispersions. Use first-contact sink speed, terminal pass, remaining propellant, settling, and planning time to measure the trade-offs. Test the proposal against the unmodified methods with identical cases and seed assignments.

#pagebreak()
#set heading(numbering: "A.1")
#counter(heading).update(0)
= Command-Line Reference <app-cli>

Use `run.py --help` or `python -m analysis.project3 <command> --help` for the full parser syntax. The command tables give the operator-facing defaults and meanings.

#matrix((57mm, 1fr), ([Single-flight argument], [Behavior]),
  [`MISSION`, `--list`], [Select a mission key. With no mission, or with `--list`, print available keys.],
  [`--guidance {reference,zemzev,pdg}`], [Landing mode. Default `reference`.],
  [`--seed N`, `--t-max SECONDS`], [Random seed and flight time limit. Defaults 0 and 900 s.],
  [`--rigid`, `--perfect-nav`, `--no-radar`], [Disable slosh and bending, use actual simulated navigation state, or disable radar, respectively. Each flag is off by default.],
  [`--rcs-layout`], [Default `legacy20` uses independent roll, pitch and yaw banks. Select `paired8` for shared pairs.],
  [`--rcs-gas KG`], [Select a finite nitrogen supply in kg. Default supply is unlimited.],
  [`--pdg-budget-ms MS`], [Override the PDG attempt budget. The case definition supplies the default.],
)

#matrix((57mm, 1fr), ([Campaign argument], [Behavior]),
  [`run --suite NAME --model MODEL`], [Select `baseline`, `initial`, `sensitivity`, `uncertainty`, or `all`. Model is `3dof`, `6dof`, or `both`. Model defaults to `both`. With no suite, the runner selects `sensitivity` for `6dof`, otherwise `baseline`.],
  [`--case NAME`, `--algorithm NAME`], [Filter case and algorithm. Repeat options to select several values. The algorithm choices are `zemzev` and `pdg`. The default runs both.],
  [`--seed N`, `--config-json PATH`], [Set the seed for selected jobs or load 6-DOF overrides. Without a seed override, use case-specific seeds. Point-mass runs are deterministic.],
  [`--workers N`, `--output DIR`], [Set the number of worker lanes, default one. Provide a new or empty campaign directory.],
  [`--no-plots`], [Skip plot generation in campaign postprocessing. Per-flight review files may still be produced by the flight worker.],
  [`inspect --campaign DIR`], [Show completion status, last analysis path, and integrity issues.],
  [`postprocess --campaign DIR`], [Recompute analysis from saved data. For import options, open `postprocess --help`.],
  [`check --output DIR`], [Run the regression suite and record the source and environment.],
)

= Configuration and Output Reference <app-output>

#matrix((51mm, 1fr), ([6-DOF configuration input], [Default or meaning]),
  [`align`, `slosh`, `flex`, `notch`], [Enabled. Control pad alignment, tank slosh, structural bending, and bending filtering.],
  [`radar`, `perfect_nav`], [Radar enabled. Perfect navigation disabled.],
  [`gnss_outages`, `gnss_sigma_scale`, `imu_grade`], [Empty outage intervals, GNSS noise factor 1, and IMU noise grade factor 1.],
  [`wind`, `deck_heave`, `dispersions`], [Optional wind tuple, deck-heave amplitude and period, and plant dispersion overrides. Reference deck heave is 0 m with 8 s period.],
  [`landing_time_scale`, `landing_tgo_floor_s`], [Deadline multiplier 1 and analytical remaining-time floor 0.05 s.],
  [`landing_capture_start_s`, `landing_capture_end_s`], [Blending window 6 to 2 s in the capture-time estimate.],
  [`log_rate`, `rcs_gas_initial`], [Default logged state rate 10 Hz and unlimited nitrogen. A numeric initial mass selects a finite tank.],
)

#matrix((51mm, 1fr), ([Artifact or field], [Contents and use]),
  [`campaign.json`, `source_identity.json`], [Job inventory, selections, result status, environment, and source identity.],
  [`runs/.../job.json`, `run_manifest.json`], [Resolved job definition, invocation status, assessment summary, and artifact inventory.],
  [`flight_summary.json`], [Flight outcome, first-contact state, and assessment. Read `assessment.errors` and `assessment.checks` together.],
  [`point_mass_metrics.json`], [Guidance and solver status, endpoint errors, constraint checks, control effort, and call timing for the translational case.],
  [`guidance_log.json`, `pdg_events.json`], [Command history and command sources, planning attempts and rejection reasons. The event file is specific to PDG.],
  [`replay.json`, `pdg_plan_*.npz`], [Selected replay inputs and samples, and accepted PDG plan arrays.],
  [`analysis/.../analysis_manifest.json`], [References for the metrics and performance reports associated with one analysis pass.],
  [`terminal_pass`, `pass`], [First-contact position and velocity assessment, and overall assessment including timing and settling.],
  [`outcome`, `landing`], [Physical outcome and landing classification. Settle, contact performance, and run execution each have separate status fields.],
)

= Symbols and Acronyms <app-symbols>

#matrix((35mm, 1fr, 35mm, 1fr), ([Term], [Definition], [Term], [Definition]),
  [ASDS], [Autonomous spaceport drone ship], [CG], [Center of mass],
  [DOF], [Degree of freedom], [ECEF], [Earth-centered Earth-fixed],
  [ECI], [Earth-centered inertial], [ENU], [East, north, up],
  [GNSS], [Global navigation satellite system], [IMU], [Inertial measurement unit],
  [MECO], [Main engine cutoff], [PDG], [Powered descent guidance],
  [RCS], [Reaction control system], [RK4], [Fourth-order Runge–Kutta],
  [RTLS], [Return to launch site], [SLSQP], [Sequential least squares programming],
  [TVC], [Thrust vector control], [ZEM/ZEV], [Zero-effort miss / zero-effort velocity],
  [$a$], [Known non-thrust acceleration], [$u$], [Thrust acceleration],
  [$t_f$], [Scheduled terminal time], [$tau$], [Remaining time],
  [$r_f, v_f$], [Target position and velocity], [$J$], [Squared-acceleration integral],
)

#pagebreak(weak: true)
= Reproducibility, Traceability, and References <app-repro>

== Reproduction record

The default flight campaign used CPython 3.12.3, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. Input inspection covered all 72 jobs. The simulator passed 107 regression tests. The campaign ID is `7620cc3906744186bc1d0ff12173a843` and the source hash is `d0682224d9de8fbe71c5dae2fb5f6299b351bc3b4935e2e370bfdce63d7b04f8`. The older archive contains 44 flights and 28 point-mass jobs with no original execution hash. Earlier reproduction records are in `results/provenance.json`.

== Project 3 requirements traceability

#matrix((54mm, 1fr), ([Requirement from [1]], [Manual and implementation evidence]),
  [Estimated-state closed-loop guidance], [@architecture, @navigation, and @guidance. Translational and attitude estimates come from Project 2 navigation. Idealized vehicle and deck inputs are listed in @limitations.],
  [3-DOF translation, terminal targeting, time-to-go, gravity compensation, and saturation], [@frames and @guidance define the state, endpoint, model, analytical law, and limits. @results gives the three baseline cases.],
  [Fixed-time constrained optimization with a fuel or effort objective], [@guidance states the discrete dynamics, control effort, equalities, thrust and tilt bounds, solver, and independent check.],
  [Nominal, initial dispersion, navigation error, model mismatch], [@operation gives execution paths. @results compares the current outcome measures and failure cases.],
  [Histories and metrics], [@fig-trajectory, @fig-state, @fig-guidance, @fig-zem, @fig-constraints, @fig-errors, and @fig-failures. Definitions and dimensions appear in @frames and @results.],
  [Reproducible use, comparison, assumptions, and technical reasoning], [@installation, @operation, @results, @limitations, and @app-output.],
)

== References

+ M2795.007800. *Project 3. Development of Guidance Algorithms*. Course brief, pp. 4–8. `reports/project3/RSLV_GNC_Project3.pdf`.
+ *A Falcon 9 First-Stage Simulator with Navigation in the Loop*. Project 2 report, 10 November 2026. Sections 2–6 and supplementary sections S2–S8 describe the baseline models. `reports/project2/Project2_Simulator_and_Navigation_Report.pdf`.
+ *Project 3 Comparison Results*. Condition definitions, archived CSVs, plot data, figures, and provenance. `reports/project3/results/README.md`, `point_mass.csv`, `flights.csv`, `pdg_plans.csv`, and `provenance.json`.
+ B. Açıkmeşe, J. M. Carson III, and L. Blackmore. *Lossless Convexification of Nonconvex Control Bound and Pointing Constraints of the Soft Landing Optimal Control Problem*. IEEE Transactions on Control Systems Technology, 21(6), 2013. DOI 10.1109/TCST.2012.2237346. Local copy in `reports/project3/references/`.
+ Simulator software and parameter sources. `simulator/f9sim/`, `simulator/analysis/`, `simulator/data/parameters.json`, and `simulator/data/project3_problem.json`. The parameter ledger identifies the original source and confidence class per parameter.
