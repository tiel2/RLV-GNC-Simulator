"""Mission calibration against webcast telemetry.

What a flight takes from its telemetry: the throttle history, the attitude
programme, and the boostback and entry burn settings. The rest is predicted.

Throttle profile
    The webcast speed and flight-path angle give the along-track specific
    force, f = dV/dt + g sin(gamma) + D/m. With the published thrust, the
    throttle that produces it is tau = f m / T(h), and the mass follows by
    integrating the flow of that throttle forward from liftoff. The median
    over each phase (before, inside and after the max-Q bucket) is the
    flight's throttle profile.

Attitude programme
    A gravity turn -- the body on the relative wind, offset by a decaying
    pitch kick -- whose kick is fitted to the webcast MECO altitude; the body
    attitude of that flight is recorded as the mission's open-loop programme,
    and the MECO speed is a prediction. The recovery (boostback throttle and elevation, entry throttle
    and velocity change) is identified from the same telemetry; everything
    that closes the loop on the landing site, and the whole descent, is then
    a prediction.
"""
import json
import math
import os

import numpy as np

from .aerodynamics import Aerodynamics
from .atmosphere import Atmosphere
from .missions import Mission
from .params import DATA, P
from .vehicle import Geometry, MassModel


def identify_throttle(key, smooth=5):
    """Inferred throttle history and the per-phase medians."""
    mi = Mission(key)
    mi.apply()
    g = Geometry()
    mm = MassModel(g, payload=mi.payload, upper=mi.upper)
    tel = mi.telemetry()
    th = identify_throttle_series(tel["t"], tel["speed"], tel["h"], tel["gamma"],
                                  mm.m_dry + mm.m_prop_full + mm.m_upper, mi.t_meco, smooth)
    b = mi.bucket or [mi.t_meco, mi.t_meco]

    def med(a, c):
        s = th[(th[:, 0] >= a) & (th[:, 0] < c), 1]
        return float(np.median(s)) if len(s) else float("nan")

    phases = (med(10, b[0] - 2), med(b[0] + 3, b[1] - 2), med(b[1] + 3, mi.t_meco - 3))
    return th, phases


def identify_throttle_series(t, V, h, gamma_deg, m0, t_meco, smooth=5):
    """The throttle estimator on any ascent history (telemetry or a
    simulated flight): f = dV/dt + g sin(gamma) + D/m along the path, the
    drag from the stack's pressure and base drag plus a friction allowance
    of 0.1 in C_A, and the mass integrated forward from m0 at the flow of
    the identified throttle. Returns rows (t, throttle, mass)."""
    g = Geometry()
    atm = Atmosphere()
    aero = Aerodynamics(g)
    gam = np.radians(gamma_deg)
    kern = np.ones(smooth) / smooth
    Vs = np.convolve(V, kern, mode="same")
    dV = np.gradient(Vs, t)
    T_vac = P("propulsion.thrust_vac_total") * 1e3
    T_sl = P("propulsion.thrust_sl_total") * 1e3
    Ae = (T_vac - T_sl) / 101325.0
    mdot_full = T_vac / (9.80665 * P("propulsion.isp_vac"))
    m = m0
    rows = []
    for i in range(len(t) - 1):
        if t[i] > t_meco - 2:
            break
        rho, p, _, a = atm.state(h[i])
        M = V[i] / a
        q = 0.5 * rho * V[i] ** 2
        c = aero._bilinear({"ca_p": aero.tables["stack"]["ca_p"],
                            "ca_b": aero.tables["stack"]["ca_b"]}, M, 0.0)
        D = q * aero.S * (c["ca_p"] + aero.plume_base_on * c["ca_b"] + 0.1)
        f = dV[i] + 9.80665 * math.sin(gam[i]) + D / m
        tau = f * m / (T_vac - Ae * p)
        rows.append((t[i], tau, m))
        m -= min(max(tau, 0.4), 1.1) * mdot_full * (t[i + 1] - t[i])
    return np.array(rows)


def identify_burns(key):
    """Throttle of the boostback, entry and landing burns from the webcast.

    During a burn the thrust is not along the velocity, so the in-plane
    acceleration vector is differentiated from the horizontal and vertical
    speeds, gravity added back, and the drag neglected (the plume shields
    the face). The booster mass starts from the ascent identification at
    MECO and is integrated through each burn with the throttle it implies."""
    mi = Mission(key)
    mi.apply()
    g = Geometry()
    mm = MassModel(g, payload=mi.payload, upper=mi.upper)
    atm = Atmosphere()
    tel = mi.telemetry()
    th, _ = identify_throttle(key)
    # the identification stops 2 s short of MECO (the telemetry's cut-off
    # transient); the last seconds burn at the last identified throttle
    tau_end = min(max(float(np.median(th[-5:, 1])), 0.4), 1.1)
    mdot_all = P("propulsion.thrust_vac_total") * 1e3 / (9.80665 * P("propulsion.isp_vac"))
    m_meco = th[-1, 2] - tau_end * mdot_all * max(mi.t_meco - th[-1, 0], 0.0)
    mp = m_meco - mm.m_upper - mm.m_dry
    t = tel["t"]
    k = np.ones(5) / 5
    ax = np.gradient(np.convolve(tel["v_h"], k, mode="same"), t)
    ay = np.gradient(np.convolve(tel["v_up"], k, mode="same"), t) + 9.81
    T_vac = P("propulsion.thrust_vac_total") * 1e3 / 9.0
    Ae = (T_vac - P("propulsion.thrust_sl_total") * 1e3 / 9.0) / 101325.0
    mdot1 = T_vac / (9.80665 * P("propulsion.isp_vac"))
    windows = (("boostback", 3, mi.boostback), ("entry", 3, mi.entry), ("landing", 1, mi.landing_t))
    out = {"mp_meco": float(mp)}
    for name, n, w in windows:
        if not w:
            continue
        a, b = w[0], (w[1] if w[1] is not None else w[0] + 30)
        taus = []
        dv = 0.0
        for i in range(len(t) - 1):
            # the burn's velocity change: the specific force integrated over the
            # announced window widened by the smoothing (the plume shields the
            # face, so it is the thrust's)
            if a - 2 <= t[i] < b + 2:
                dv += math.hypot(ax[i], ay[i]) * (t[i + 1] - t[i])
            if a <= t[i] < b:
                p = atm.state(tel["h"][i])[1]
                tau = math.hypot(ax[i], ay[i]) * (mm.m_dry + mp) / (n * max(T_vac - Ae * p, 1.0))
                if a + 3 <= t[i] <= b - 3:
                    taus.append(tau)
                mp -= n * min(max(tau, 0.3), 1.2) * mdot1 * (t[i + 1] - t[i])
        out[name] = float(np.median(taus)) if taus else float("nan")
        out[name + "_dv"] = float(dv)
        out["mp_after_" + name] = float(mp)
    out["mp_left"] = float(mp)
    return out


def measure_retro_drag(key, q_min=3000.0):
    """Engine-first drag factor from the unpowered aerodynamic descent.

    Between the entry and landing burns the only forces are drag and
    gravity, so along the flight path D = -m (dV/dt + g sin gamma). With the
    mass from the burn identification, each telemetry sample gives the
    factor k that the body's pressure and base drag must be multiplied by
    to match, after the friction and grid-fin drag of the model are taken
    off. Returns per-sample (t, Mach, q, k)."""
    mi = Mission(key)
    mi.apply()
    g = Geometry()
    mm = MassModel(g, payload=mi.payload, upper=mi.upper)
    tel = mi.telemetry()
    b = identify_burns(key)
    m = np.full(len(tel["t"]), mm.m_dry + b["mp_after_entry"])
    return measure_retro_drag_series(tel["t"], tel["speed"], tel["h"], tel["gamma"], m,
                                     mi.entry[1] + 4.0, mi.landing_t[0] - 2.0, q_min)


def measure_retro_drag_series(t, V, h, gamma_deg, m, t_a, t_c, q_min=3000.0):
    """The drag-factor estimator on any descent history (telemetry or a
    simulated flight): speed, altitude and flight-path angle against time,
    the mass, and the window of the unpowered descent."""
    from .atmosphere import viscosity
    from .aerodynamics import skin_friction
    g = Geometry()
    atm = Atmosphere()
    aero = Aerodynamics(g)
    gam = np.radians(gamma_deg)
    Vs = np.convolve(V, np.ones(5) / 5, mode="same")
    dV = np.gradient(Vs, t)
    body = aero.bodies["booster"]
    rows = []
    for i in range(len(t)):
        if not (t_a <= t[i] <= t_c):
            continue
        rho, p, temp, snd = atm.state(h[i])
        q = 0.5 * rho * V[i] ** 2
        if q < q_min:
            continue
        mach = V[i] / snd
        D = -m[i] * (dV[i] + 9.80665 * math.sin(gam[i]))
        cab = aero._bilinear({"ca_p": aero.tables["booster"]["ca_p"],
                              "ca_b": aero.tables["booster"]["ca_b"]}, mach, 180.0)
        ca_body = -(cab["ca_p"] + cab["ca_b"])
        cf = skin_friction(mach, rho * V[i] * body.length / viscosity(temp)) * body.swet / aero.S
        cd_fin = 4.0 * aero.fin_area / aero.S * aero.fins.coeffs(mach, 0.0)[1]
        k = (D / (q * aero.S) - cf - cd_fin) / ca_body
        rows.append((t[i], mach, q, k))
    return np.array(rows)


def meco_state(key, kick):
    """MECO altitude and Earth-relative speed of the rigid gravity turn with
    this pitch kick [deg]."""
    from .sim import Config, Simulation
    mi = Mission(key)
    mi.raw["pitch_kick"] = kick
    mi.pitch_program = "gravity_turn"
    s = Simulation(mi, Config(slosh=False, flex=False, perfect_nav=True, align=False, navigation=False))
    s.cfg.t_max = mi.t_meco - 0.5
    r = s.run()
    x = r.x[-1]
    v = np.array(x[3:6]) - np.cross([0.0, 0.0, s.earth.omega], x[0:3])
    return float(r.h[-1]), float(np.linalg.norm(v))


DRONESHIP_ARCHIVE = ("iridium4", "thaicom8", "jcsat16", "ses10")


def meco_altitude_target(key):
    """The webcast MECO altitude; for the droneship reference, which has no
    telemetry, the mean of the archive's droneship flights."""
    if key == "asds_ref":
        return float(np.mean([meco_altitude_target(k) for k in DRONESHIP_ARCHIVE]))
    mi = Mission(key)
    tel = mi.telemetry()
    return float(np.interp(mi.t_meco - 0.5, tel["t"], tel["h"]))


def fit_kick(key, lo=0.02, hi=0.6, tol=150.0, iters=12):
    """Bisection on the pitch kick for the webcast MECO altitude (a larger
    kick gives a flatter, lower trajectory). The speed is then a prediction."""
    target = meco_altitude_target(key)
    h, _ = meco_state(key, lo)
    if h < target:
        return lo
    mid = lo
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        h, _ = meco_state(key, mid)
        if abs(h - target) < tol:
            break
        if h > target:
            lo = mid
        else:
            hi = mid
    return mid


def throttle_history(key, window=5):
    """Smoothed identified throttle, relative to the booster's full thrust,
    as [[t, tau], ...] up to two seconds before MECO."""
    th, phases = identify_throttle(key)
    tau = np.convolve(th[:, 1], np.ones(window) / window, mode="same")
    tau[th[:, 0] < 10.0] = phases[0]      # the derivative is unreliable off the pad
    # relative to the block rating; a few percent above it is allowed, as
    # individual boosters differ
    rel = np.clip(tau, P("propulsion.throttle_min"), 1.06)
    return [[float(a), round(float(b), 3)] for a, b in zip(th[:, 0], rel)]


def apogee(key, elev_deg):
    """Apogee altitude after the boostback flown at this thrust elevation."""
    from .sim import Config, Simulation
    from .missions import Mission
    mi = Mission(key)
    mi.raw["boostback_elevation"] = elev_deg
    s = Simulation(mi, Config(slosh=False, flex=False, perfect_nav=True, align=False, navigation=False))
    s.cfg.t_max = mi.boostback[1] + 90.0
    r = s.run()
    return float(r.h.max())


def fit_boostback_elevation(key, lo=-40.0, hi=20.0, tol=500.0, iters=12):
    """Bisection on the boostback thrust elevation for the telemetry apogee
    (a lower thrust direction removes more vertical velocity)."""
    import json as _json
    mi = Mission(key)
    tel = mi.telemetry()
    ev = _json.load(open(os.path.join(DATA, "telemetry", key + "_events.json")))
    target = float(np.interp(ev["apogee"], tel["t"], tel["h"]))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        h = apogee(key, mid)
        if abs(h - target) < tol:
            break
        if h > target:
            hi = mid
        else:
            lo = mid
    return mid, h, target


def attitude_program(key):
    """Record the body-axis elevation of the calibrated gravity turn (rigid
    body, perfect navigation) as the mission's attitude programme."""
    from .sim import Config, Simulation
    from .frames import quat_to_dcm
    from . import earth as E_
    s = Simulation(key, Config(slosh=False, flex=False, perfect_nav=True, align=False, navigation=False,
                               log_rate=10.0))
    s.mission.pitch_program = "gravity_turn"
    s.cfg.t_max = s.mission.t_meco + 3.0
    r = s.run()
    rows = []
    for t, x in zip(r.t, r.x):
        if t > s.mission.t_meco + 2.0:
            break
        r_e = s.earth.eci_to_ecef_vec(t, x[0:3])
        lat, lon, _ = E_.ecef_to_geodetic(*r_e)
        up = np.array(s.earth.ecef_to_eci_vec(t, E_.enu_axes(lat, lon)[2]))
        xb = quat_to_dcm(x[6:10])[:, 0]
        rows.append([round(float(t), 2), round(math.degrees(math.asin(max(-1.0, min(1.0, xb @ up)))), 4)])
    return rows


def calibrate(keys=None, workers=16):
    """The whole calibration, in dependency order, written to missions.json:

    1. throttle history          (ascent, from the webcast specific force)
    2. ascent steering            (gravity-turn pitch kick, to the MECO
                                   altitude), recorded as the attitude programme
    3. recovery burns             (boostback and entry throttle, entry velocity change)
    4. engine-first drag factor   (per block, from the unpowered descents)
    5. boostback thrust elevation (to the apogee altitude; RTLS flights)

    The droneship reference mission has no telemetry: its kick is fitted to
    the mean MECO altitude of the archive's droneship flights, and its
    gravity turn is recorded the same way."""
    from multiprocessing import Pool
    path = os.path.join(DATA, "missions.json")
    raw = json.load(open(path, encoding="utf-8"))
    keys = keys or [k for k, m in raw["missions"].items()
                    if os.path.exists(os.path.join(DATA, "telemetry", k + "_analysed.json"))]
    rtls = [k for k in keys if raw["missions"][k]["profile"] == "rtls"]
    steer = keys + (["asds_ref"] if "asds_ref" in raw["missions"] and "asds_ref" not in keys else [])

    def store(field, values, ks):
        raw = json.load(open(path, encoding="utf-8"))
        for k, v in zip(ks, values):
            raw["missions"][k][field] = v
        json.dump(raw, open(path, "w", encoding="utf-8"), indent=1)

    with Pool(min(len(keys), workers)) as pool:
        store("throttle_history", pool.map(throttle_history, keys), keys)
        store("pitch_program", ["gravity_turn"] * len(steer), steer)
        store("pitch_kick", [round(k, 4) for k in pool.map(fit_kick, steer)], steer)
        store("attitude_program", pool.map(attitude_program, steer), steer)
        store("pitch_program", ["attitude"] * len(steer), steer)
        burns = pool.map(identify_burns, rtls)
        store("boostback_throttle", [round(min(b["boostback"], 1.0), 2) for b in burns], rtls)
        store("entry_throttle", [round(min(b["entry"], 1.0), 2) for b in burns], rtls)
        store("entry_dv", [round(b["entry_dv"], 0) for b in burns], rtls)
        # the engine-first drag factor of each block, measured on its
        # return-to-launch-site descents with the identified mass (median
        # over the samples of the block's flights)
        drag = pool.map(measure_retro_drag, rtls)
        raw = json.load(open(path, encoding="utf-8"))
        for blk in sorted({raw["missions"][k]["block"] for k in rtls}):
            ks = [d[:, 3] for k, d in zip(rtls, drag) if raw["missions"][k]["block"] == blk]
            raw["blocks"][blk]["retro_drag_factor"] = round(float(np.median(np.concatenate(ks))), 2)
        json.dump(raw, open(path, "w", encoding="utf-8"), indent=1)
        store("boostback_elevation", [round(e[0], 2) for e in pool.map(fit_boostback_elevation, rtls)], rtls)
    return json.load(open(path, encoding="utf-8"))["missions"]
