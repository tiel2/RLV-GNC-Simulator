"""Near-deck first-foot contact forecasts for the Project 3 vertical-channel trial."""
import numpy as np


def held_contact_forecasts(heights, offset_rates, vz, known_up, up_projection, mass,
                           pressure, engine, level, commands, dt, horizon):
    """Predict deck-relative CG sink at the first foot crossing for each held command.

    Pad offset rates, deck rate, attitude, mass and external acceleration are
    frozen locally. Chamber level follows the onboard throttle/shutdown lag.
    A non-crossing trajectory has no contact prediction.
    """
    times = np.arange(int(np.ceil(horizon / dt)) + 1) * dt
    midpoint = times[:-1] + .5 * dt
    tau = np.where(commands == 0, engine.tau_off, engine.tau_throttle)
    levels = commands[:, None] + (level - commands)[:, None] * np.exp(-midpoint / tau[:, None])
    thrust = np.maximum(0., engine.T_vac * levels - engine.A_e * pressure)
    dv = dt * (known_up + (up_projection / mass) * thrust)
    velocity = np.column_stack((np.full(len(commands), vz), vz + np.cumsum(dv, axis=1)))
    displacement = np.column_stack((np.zeros(len(commands)),
                                    np.cumsum(.5 * dt * (velocity[:, :-1] + velocity[:, 1:]), axis=1)))
    lowest_pad = np.min(heights[:, None] + offset_rates[:, None] * times, axis=0)
    clearance = displacement + lowest_pad
    reached = clearance <= 0
    index = np.argmax(reached, axis=1)
    row = np.arange(len(commands))
    left = np.maximum(index - 1, 0)
    drop = clearance[row, left] - clearance[row, index]
    fraction = np.divide(clearance[row, left], drop, out=np.zeros(len(row)), where=drop>0)
    at = times[left] + fraction * dt
    sink = -(velocity[row, left] + fraction * (velocity[row, index] - velocity[row, left]))
    absent = ~np.any(reached, axis=1)
    at[absent] = np.nan
    sink[absent] = np.nan
    return at, sink


def select_contact_command(commands, sinks, target):
    """Index zero is shutdown. If cutoff is premature, keep a powered command."""
    if np.isfinite(sinks[0]) and sinks[0] <= target:
        return 0
    powered = np.flatnonzero((commands > 0) & np.isfinite(sinks))
    if powered.size:
        return int(powered[np.argmin(np.abs(sinks[powered] - target))])
    # Minimum thrust would arrest the descent above the estimated deck.
    # Re-evaluate next tick while retaining the option to shut down.
    return int(np.flatnonzero(commands == min(commands[commands > 0]))[0])
