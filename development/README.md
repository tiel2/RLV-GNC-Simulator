# Development references

The Project 2 [cross-check tools](xcheck) export flights for replay with an independent translational integrator or JSBSim. Each script’s opening description lists its inputs and outputs. Install the [optional dependencies](xcheck/requirements.txt) as needed. `collect.py` writes `xcheck.json` to the specified results directory.

The [incidence-angle dataset](aero_incidence.json) was used in an earlier aerodynamic analysis. Current flights use the aerodynamic coefficients and calibration telemetry in the [simulator data directory](../simulator/data).

Run the scripts’ `xcheck/...` examples from `development/`. The exported `x0` and `x1` vectors contain the first 14 simulator state components and omit the separate nitrogen inventory state. The [dynamics implementation](../simulator/f9sim/dynamics.py) defines the current 27-state model, the default unlimited supply and the optional finite tank. The [flight results](../reports/project3/results/unlimited/flight_metrics.csv) give contact metrics for the current campaign.
