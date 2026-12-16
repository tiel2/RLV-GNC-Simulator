"""Flight sequencing and reference guidance (a baseline for Project 3).

Modes
    ASCENT -> MECO -> SEPARATED -> FLIP -> BOOSTBACK (RTLS) -> COAST
    -> ENTRY_BURN -> AERO_DESCENT -> LANDING_BURN -> TOUCHDOWN

Event logic runs at the control rate so ignition decisions are not quantised
by the guidance period; the expensive impact prediction runs at the guidance
rate. Events the webcasts time precisely (MECO, boostback ignition, entry burn
window) are taken from the mission; everything that closes the loop on the
landing site is computed: boostback cutoff, aerodynamic steering, landing
ignition and the landing-burn steering.

Guidance laws
    ascent        the mission's attitude programme: the recorded body attitude
                  of a gravity turn (body on the relative wind, offset toward
                  downrange by a decaying pitch kick) fitted to the MECO
                  altitude
    boostback     thrust toward the landing site, tilted by the identified
                  elevation, until the predicted impact point -- with drag and
                  the planned entry burn -- reaches the site
    aero descent  engine-first; the body is tilted off the relative wind to
                  generate the lateral acceleration that nulls the predicted
                  miss in the time to go (the engine-first booster's lift
                  follows the tilt of the top of the stage)
    landing burn  ignition when the single-engine throttle needed to stop at
                  the pad reaches a threshold and no lower point of the
                  predicted coast would need less; retrograde while the
                  dynamic pressure is high, then in the rotating pad frame a
                  constant-deceleration vertical channel (the stage cannot
                  hover) and a stopping-distance velocity command laterally,
                  upright for the last two seconds

Config.guidance="zemzev" selects Project 3's estimated-state ZEM/ZEV landing
law. A transit-time estimate sets the deadline. During the last six seconds
of estimated descent, commands blend into the terminal capture procedure.
The adapter retains the high-q retrograde blend and aerodynamic lean correction.
Thrust is bounded by the single center engine, with near-contact shutdown.
"""
import math
from time import perf_counter

import numpy as np

from . import earth as E
from .atmosphere import viscosity
from .aerodynamics import skin_friction
from .frames import quat_from_axes, quat_to_dcm
from .params import P
from .structures import Legs
from .vertical_contact import held_contact_forecasts, select_contact_command
from .guidance import GuidanceInput, estimate_time_to_go, landing_state, limit_acceleration, solve_zem_zev

ASCENT, MECO, SEPARATED, FLIP, BOOSTBACK, COAST = "ascent", "meco", "separated", "flip", "boostback", "coast"
ENTRY, AERO, LANDING, TOUCHDOWN = "entry_burn", "aero_descent", "landing_burn", "touchdown"


class Command:
    __slots__ = ("engines", "throttle", "q_cmd", "events")

    def __init__(self):
        self.engines = "none"
        self.throttle = 0.0
        self.q_cmd = None
        self.events = []


class ImpactPredictor:
    """Point-mass propagation of the engine-first booster with drag and a
    list of planned retrograde burns; RK2, 1 s steps above 20 km, 0.25 s
    below and 0.1 s in a low burn.

    A burn is a dict: {"t": start time | "h": start altitude (descending),
    "dur": duration, "n": engines x throttle, "stop": speed at which the
    prediction ends (landing burn)}."""

    def __init__(self, earth, atm, aero, cluster, mass_model):
        self.earth, self.atm, self.aero, self.cl, self.mm = earth, atm, aero, cluster, mass_model
        self.S = aero.S
        self.L = aero.bodies["booster"].length
        self.swet = aero.bodies["booster"].swet
        self.fin_cd = 4.0 * aero.fin_area * 0.3
        self.k_drag = 1.0               # in-flight drag estimate (1: the model as is)

    def _accel(self, t, r, v, m, n_thr, land=None):
        om = self.earth.omega
        ct, st = math.cos(om * t), math.sin(om * t)
        ex, ey, ez = ct * r[0] + st * r[1], -st * r[0] + ct * r[1], r[2]
        _, _, h = E.ecef_to_geodetic(ex, ey, ez)
        g = self.earth.gravity(r[0], r[1], r[2])
        vr = (v[0] + om * r[1], v[1] - om * r[0], v[2])
        V = math.sqrt(vr[0] ** 2 + vr[1] ** 2 + vr[2] ** 2)
        a = [g[0], g[1], g[2]]
        mdot = 0.0
        if V > 1.0:
            rho, p, temp, snd = self.atm.state(h)
            mach = V / snd if rho > 1e-9 else 0.0

            def drag(thrust):
                if rho <= 1e-9:
                    return 0.0
                c = self.aero._bilinear({"ca_p": self.aero.tables["booster"]["ca_p"],
                                         "ca_b": self.aero.tables["booster"]["ca_b"]}, mach, 180.0)
                ca = -(c["ca_p"] + c["ca_b"]) * self.aero.retro_factor
                if thrust > 0.0:
                    ca *= self.aero.srp_factor(thrust / (0.5 * rho * V * V * self.S), mach)
                ca += skin_friction(mach, rho * V * self.L / viscosity(temp)) * self.swet / self.S
                fin_cd = 4.0 * self.aero.fin_area * self.aero.fins.coeffs(mach, 0.0)[1] \
                    if thrust > 0.0 else self.fin_cd
                return 0.5 * rho * V * V * (ca * self.S + fin_cd) * self.k_drag

            thrust = 0.0
            if land is not None:
                # landing burn as the guidance flies it: constant deceleration
                # in the vertical channel, thrust along the relative wind, the
                # drag credited (as the guidance credits its estimate)
                h_off, v_td = land
                rn = math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2)
                vz = (vr[0] * r[0] + vr[1] * r[1] + vr[2] * r[2]) / rn
                dz = max(h - h_off, 0.5)
                a_z = max(0.0, (vz * vz - v_td * v_td) / (2.0 * dz)) + 9.81
                sin_g = max(-vz / V, 0.3)
                T1 = max(0.0, self.cl.T_vac - self.cl.A_e * p)
                need = m * a_z / sin_g
                thr = need
                for _ in range(2):                  # the drag depends on the thrust (plume)
                    thr = max(need - drag(max(thr, 1.0)), 0.0)
                need = thr
                # one engine, or three while one is not enough
                cap = T1 if need <= self.cl.throttle_max * T1 else 3.0 * T1
                thrust = min(max(need, self.cl.throttle_min * T1), cap)
                mdot = thrust / T1 * self.cl.mdot_full if T1 > 0 else 0.0
            elif n_thr > 0.0:
                thrust = n_thr * max(0.0, self.cl.T_vac - self.cl.A_e * p)
                mdot = n_thr * self.cl.mdot_full
            D = drag(thrust)
            k = -(D + thrust) / (m * V)
            a[0] += k * vr[0]
            a[1] += k * vr[1]
            a[2] += k * vr[2]
        return a, h, mdot, V

    def drag_decel(self, t, r, v, m):
        """Deceleration the unscaled model predicts for the coasting booster [m/s^2]."""
        k, self.k_drag = self.k_drag, 1.0
        a, _, _, _ = self._accel(t, r, v, m, 0.0)
        self.k_drag = k
        g = self.earth.gravity(r[0], r[1], r[2])
        return math.sqrt(sum((a[i] - g[i]) ** 2 for i in range(3)))

    def predict(self, t, r, v, m, h_stop=0.0, burns=(), t_max=900.0, trace=None):
        """Returns (impact point ECEF, time of impact, speed at impact)."""
        r = list(r)
        v = list(v)
        t0 = t
        burns = [dict(b) for b in burns]
        _, h, _, V = self._accel(t, r, v, m, 0.0)
        while t - t0 < t_max:
            n_thr, stop, land = 0.0, 0.0, None
            for b in burns:
                if "t" not in b and h <= b["h"]:
                    b["t"] = t
                if "t" in b and b["t"] <= t < b["t"] + b["dur"]:
                    n_thr, stop, land = b["n"], b.get("stop", 0.0), b.get("land")
            dt = 1.0 if h > 20000.0 else (0.1 if n_thr > 0.0 and h < 8000.0 else 0.25)
            a1, _, _, _ = self._accel(t, r, v, m, n_thr, land)
            rm = [r[i] + 0.5 * dt * v[i] for i in range(3)]
            vm = [v[i] + 0.5 * dt * a1[i] for i in range(3)]
            a2, _, md, _ = self._accel(t + 0.5 * dt, rm, vm, m, n_thr, land)
            r_new = [r[i] + dt * vm[i] for i in range(3)]
            v_new = [v[i] + dt * a2[i] for i in range(3)]
            m -= dt * md
            _, h_new, _, V_new = self._accel(t + dt, r_new, v_new, m, 0.0)
            if stop > 0.0 and V_new < stop:
                r, v, t = r_new, v_new, t + dt
                break
            if h_new <= h_stop:
                f = (h - h_stop) / max(h - h_new, 1e-9)
                r = [r[i] + f * (r_new[i] - r[i]) for i in range(3)]
                v = [v[i] + f * (v_new[i] - v[i]) for i in range(3)]
                t += f * dt
                break
            r, v, t, h = r_new, v_new, t + dt, h_new
            if trace is not None:
                trace.append((t, h, V_new, m))
        r_e = np.array(self.earth.eci_to_ecef_vec(t, r))
        return r_e, t, math.sqrt(sum(x * x for x in v))


class FlightManager:
    def __init__(self, mission, earth, atm, aero, cluster, mass_model, geom):
        self.mission = mission
        self.earth = earth
        self.atm = atm
        self.aero = aero
        self.cl = cluster
        self.mm = mass_model
        self.m_gas = mass_model.m_gas_initial
        self.guidance = "reference"
        self.pdg = None
        self.geom = geom
        self.mode = ASCENT
        self.t_mode = 0.0
        self.pred = ImpactPredictor(earth, atm, aero, cluster, mass_model)
        tgt = mission.landing_ecef()
        self.auto_target = tgt is None
        self.set_target(tgt if tgt is not None else mission.pad_ecef())
        # pitch plane normal fixed in inertial space at launch
        pad = mission.pad_ecef()
        lat0, lon0, _ = E.ecef_to_geodetic(*pad)
        e0, n0, u0 = E.enu_axes(lat0, lon0)
        az = math.radians(mission.azimuth)
        d0 = math.sin(az) * e0 + math.cos(az) * n0
        self.plane_n = np.cross(d0, u0)
        self.kick = math.radians(P("mission.pitch_kick"))
        self.kick_decay = P("mission.pitch_kick_decay")
        self.pitch_hold = P("mission.pitch_hold")
        self.throttle_bucket = P("mission.throttle_maxq")
        self.sep_delay = P("mission.sep_delay")
        self.fin_delay = P("mission.fin_deploy_delay")
        self.bb_elev = math.radians(mission.raw.get("boostback_elevation",
                                                    P("mission.boostback_elevation")))
        self.entry_throttle = mission.raw.get("entry_throttle", P("mission.entry_burn_throttle"))
        self.bb_throttle = mission.raw.get("boostback_throttle", 1.0)
        self.land_trigger = P("mission.landing_throttle")
        self.v_td = P("mission.touchdown_target")
        self.capture_start_s = 6.0
        self.capture_end_s = 2.0
        self.landing_time_scale = 1.0
        self.landing_tgo_floor_s = 0.05
        self.tilt_aero = math.radians(P("mission.aero_tilt_max"))
        self.aero_gain = P("mission.aero_steer_gain")
        self.tilt_land = math.radians(P("mission.landing_tilt_max"))
        self.leg_deploy_h = P("legs.deploy_height")
        self.land_switch = P("mission.landing_switch_height")
        self.land_blend = P("mission.landing_blend_height")
        self.land_lat_accel = P("mission.landing_lateral_accel")
        self.land_lat_speed = P("mission.landing_lateral_speed")
        self.x_pad = P("legs.pad_station")
        self.deployed_pads = np.asarray(Legs(geom).pads_body())
        self.vertical_contact_mode = "legacy"
        self.vertical_contact_active = False
        self.landing_reference = None
        self.fins_deployed = False
        self.legs_deployed = False
        self.stacked = True
        self.config = "stack"
        self.events = []
        self.impact = None
        self.t_impact = None
        self.entry_dur = 0.0
        self.q_hold = None
        self.last_guidance = -1.0
        self.diag = {}
        self.drag_adapt = False         # estimate the drag in flight (Config.drag_adapt)
        self.k_drag = 1.0
        self.deck = None                # droneship deck height and rate above the target point (known, as to the navigation)

    def set_target(self, ecef):
        self.target_ecef = np.asarray(ecef, float)
        lat, lon, _ = E.ecef_to_geodetic(*self.target_ecef)
        self.target_enu = E.enu_axes(lat, lon)
        self.up_t = self.target_enu[2]

    # -- helpers ----------------------------------------------------------------
    def _switch(self, t, mode):
        self.events.append((t, self.mode, mode))
        self.mode, self.t_mode = mode, t
        self.q_hold = None              # an attitude hold captures the attitude of its own phase

    def _air_velocity(self, r, v):
        om = self.earth.omega
        return np.array([v[0] + om * r[1], v[1] - om * r[0], v[2]])

    def _q_axis(self, x_dir, y_ref):
        x = x_dir / np.linalg.norm(x_dir)
        y = y_ref - (y_ref @ x) * x
        if np.linalg.norm(y) < 1e-6:
            y = np.cross(x, [0.0, 0.0, 1.0])
        return quat_from_axes(x, y)

    def _local(self, t, r):
        """Geodetic altitude and the local up (ECI) at r."""
        r_e = self.earth.eci_to_ecef_vec(t, r)
        lat, lon, h = E.ecef_to_geodetic(*r_e)
        up_e = E.enu_axes(lat, lon)[2]
        return h, np.array(self.earth.ecef_to_eci_vec(t, up_e))

    def _target_eci(self, t):
        return np.array(self.earth.ecef_to_eci_vec(t, self.target_ecef))

    def _miss(self, impact_ecef):
        """Predicted miss in the target's east/north plane [m]."""
        d = impact_ecef - self.target_ecef
        return np.array([d @ self.target_enu[0], d @ self.target_enu[1]])

    def _entry_duration(self, m):
        """Burn time that removes the entry velocity change (identified from
        the telemetry, or the mission's planned value) by the rocket equation;
        the webcast window only when neither is known."""
        mi = self.mission
        if mi.entry_dv:
            ve = self.cl.T_vac / self.cl.mdot_full
            mdot = 3.0 * self.entry_throttle * self.cl.mdot_full
            return m * (1.0 - math.exp(-mi.entry_dv / ve)) / mdot
        return mi.entry[1] - mi.entry[0]

    def _remaining_burns(self, t, m, h_ign=None):
        """Burns still to come, for the touchdown prediction."""
        mi = self.mission
        burns = []
        n_e = 3.0 * self.entry_throttle
        if self.mode in (ASCENT, MECO, SEPARATED, FLIP, BOOSTBACK, COAST) and mi.entry_alt:
            burns.append({"h": mi.entry_alt, "dur": self._entry_duration(m), "n": n_e})
        elif self.mode == ENTRY:
            burns.append({"t": t, "dur": max(self.t_mode + self.entry_dur - t, 0.0), "n": n_e})
        h_ign = h_ign if h_ign is not None else self.diag.get("h_ign", 5000.0)
        burns.append(self._landing_burn({"h": h_ign + self._h_offset()}))
        return burns

    def _landing_burn(self, start):
        """The landing burn as the touchdown prediction flies it."""
        b = {"dur": 120.0, "n": self.land_trigger, "stop": self.v_td + 3.0,
             "land": (self._h_offset(), self.v_td)}
        b.update(start)
        return b

    def _predict_touchdown(self, t, r, v, m):
        """Predicted touchdown point (ECEF) and time, with every remaining
        burn flown retrograde. The landing-burn altitude comes from the
        required-throttle history along a first, burn-free coast prediction."""
        trace = []
        burns = self._remaining_burns(t, m)
        self.pred.predict(t, r, v, m, burns=burns[:-1], trace=trace)
        # the landing burn is a low-altitude event: search the dense part of
        # the descent only (near apogee the speed, and so the required
        # throttle, is small and would fake an early minimum)
        fut = [(hh, self._req_at(hh, VV, mm)) for _, hh, VV, mm in trace
               if 50.0 < hh - self._h_offset() < 15000.0]
        if fut:
            k_min = min(range(len(fut)), key=lambda k: fut[k][1])
            h_ign = next((hh for hh, f in fut[k_min:] if f >= self.land_trigger), fut[-1][0])
            self.diag["h_ign"] = max(h_ign - self._h_offset(), 500.0)
            if self.mode == AERO:
                self.diag["req_future_min"] = fut[k_min][1] if k_min > 0 else fut[0][1]
        imp, ti, _ = self.pred.predict(t, r, v, m, h_stop=self._h_offset(),
                                       burns=self._remaining_burns(t, m))
        return imp, ti

    # -- main entry ------------------------------------------------------------------
    def update(self, t, nav, m_est, guidance_due):
        """nav: dict with r, v (centre of mass, ECI), q, w, h_agl (from nav).
        Returns a Command."""
        mi = self.mission
        cmd = Command()
        self.m_gas = nav.get("rcs_gas_remaining", self.mm.m_gas_initial)
        r, v, q = nav["r"], nav["v"], nav["q"]
        h, up = self._local(t, r)
        self.diag["h"], self.diag["m"] = h, m_est
        v_air = self._air_velocity(r, v)
        V = float(np.linalg.norm(v_air))
        C = quat_to_dcm(q)
        y_body = C[:, 1]

        # -- in-flight drag estimate: unpowered in the atmosphere the measured
        # specific force is the drag; its ratio to the on-board model, low-pass
        # filtered, scales the model the touchdown prediction uses
        if self.drag_adapt and self.mode == AERO and "f_b" in nav:
            a_model = self.pred.drag_decel(t, r, v, m_est)
            if a_model > 2.0:
                f_i = C @ np.asarray(nav["f_b"])
                a_meas = -float(f_i @ v_air) / max(V, 1.0)
                k = min(2.0, max(0.5, a_meas / a_model))
                self.k_drag += (k - self.k_drag) * 0.01        # 2-s time constant at 50 Hz
                self.pred.k_drag = self.k_drag
                self.diag["k_drag"] = self.k_drag

        # -- transitions ---------------------------------------------------------------
        if self.mode == ASCENT and t >= mi.t_meco:
            self._switch(t, MECO)
        if self.mode == MECO and t >= self.t_mode + self.sep_delay:
            self._switch(t, SEPARATED)
            cmd.events.append("separate")
            self.stacked, self.config = False, "booster"
            if mi.ascent_only:
                cmd.events.append("end")
        if self.mode == SEPARATED and t >= self.t_mode + 0.5:
            self._switch(t, FLIP)
            if self.auto_target:
                # the droneship waits at the nominal impact point
                imp, _ = self._predict_touchdown(t, r, v, m_est)
                self.set_target(imp)
                self.auto_target = False
                cmd.events.append("droneship")
        if not self.fins_deployed and self.mode not in (ASCENT, MECO) \
                and t >= self._t_sep() + self.fin_delay:
            self.fins_deployed = True
            cmd.events.append("fins")
        if self.mode == FLIP:
            if mi.profile == "rtls" and t >= mi.boostback[0]:
                self._switch(t, BOOSTBACK)
            elif mi.profile == "asds" and t >= self.t_mode + 25.0:
                self._switch(t, COAST)
        if self.mode == COAST and mi.entry_alt and h <= mi.entry_alt and v_air @ up < 0:
            self._switch(t, ENTRY)
            self.entry_dur = self._entry_duration(m_est)
        if self.mode == ENTRY and t >= self.t_mode + self.entry_dur:
            self._switch(t, AERO)
        if self.mode == AERO and h < 15000.0 and v_air @ up < 0.0:
            # light at the last moment: ignite only when no point further down
            # the predicted (drag-braked) coast would need less throttle
            req = self._required_throttle(t, r, v_air, h, m_est)
            if req >= self.land_trigger and req <= self.diag.get("req_future_min", 0.0) + 0.005:
                self._switch(t, LANDING)
        if self.mode in (AERO, LANDING) and not self.legs_deployed and \
                self._h_agl(t, r) < self.leg_deploy_h:
            self.legs_deployed = True
            cmd.events.append("legs")

        # -- commands --------------------------------------------------------------------
        mode = self.mode
        if mode == ASCENT:
            cmd.engines = "nine"
            b, tp = mi.bucket, mi.throttle
            if mi.throttle_history is not None:
                cmd.throttle = float(np.interp(t, *mi.throttle_history))
            elif b and b[0] <= t < b[1]:
                cmd.throttle = tp[1]
            else:
                cmd.throttle = tp[0] if (not b or t < b[0]) else tp[2]
            cmd.q_cmd = self._ascent_attitude(t, up, v_air)
        elif mode in (MECO, SEPARATED):
            cmd.q_cmd = self._ascent_attitude(t, up, v_air) if mode == MECO else self._hold(q)
        elif mode == FLIP:
            if mi.profile == "rtls":
                cmd.q_cmd = self._boostback_attitude(t, r, v, m_est, up, y_body, guidance_due)
            else:
                cmd.q_cmd = self._q_axis(-v_air, y_body)
        elif mode == BOOSTBACK:
            cmd.engines, cmd.throttle = "three", self.bb_throttle
            cmd.q_cmd = self._boostback_attitude(t, r, v, m_est, up, y_body, guidance_due)
            if self.diag.get("bb_done"):
                self._switch(t, COAST)
                cmd.engines, cmd.throttle = "none", 0.0
        elif mode == COAST:
            cmd.q_cmd = self._q_axis(-v_air, y_body)
        elif mode == ENTRY:
            cmd.engines, cmd.throttle = "three", self.entry_throttle
            cmd.q_cmd = self._entry_attitude(t, r, v, v_air, m_est, y_body, guidance_due)
        elif mode == AERO:
            cmd.q_cmd = self._aero_attitude(t, r, v, v_air, m_est, h, up, y_body, guidance_due)
        elif mode == LANDING and self.landing_reference is not None:
            axis, cmd.throttle, cmd.engines = self.landing_reference.sample(t - self.t_mode)
            cmd.q_cmd = self._q_axis(axis, y_body)
        elif mode == LANDING:
            cmd.engines = "one"
            cmd.q_cmd, cmd.throttle = self._landing(t, r, v, m_est, y_body, guidance_due)
            if self.vertical_contact_mode != "legacy" and self.guidance in ("pdg", "zemzev"):
                start = perf_counter()
                self._vertical_contact(t, nav, C, m_est, cmd)
                self.diag["guidance_time_s"] += perf_counter() - start
            self.diag["landing_guidance_max_s"] = max(self.diag.get("landing_guidance_max_s", 0.0),
                                                      self.diag["guidance_time_s"])
            # a booster too heavy for one engine burns on three, as some
            # Falcon 9 landings have, and drops to the centre engine once one
            # is enough with a margin. The choice is made on the demand of the
            # burn, not latched at its first step; three engines are relit at
            # most once (a stage that falls faster than its model expected)
            if self.guidance == "reference":
                dg = self.diag
                if dg.get("land_three"):
                    if cmd.throttle < 0.9:
                        dg["land_three"] = False
                        dg["land_three_done"] = True
                elif cmd.throttle > (0.95 if self.t_mode >= t - 0.05 else self.cl.throttle_max) \
                        and not dg.get("land_three_done"):
                    dg["land_three"] = True
                if dg.get("land_three"):
                    cmd.engines, cmd.throttle = "three", cmd.throttle / 3.0
            if self.diag.get("land_cutoff"):
                cmd.engines, cmd.throttle = "none", 0.0
                self.diag.update(guidance_accel=np.zeros(3), guidance_thrust_n=0.0,
                                 guidance_source="engine_cutoff")
        elif mode == TOUCHDOWN:
            cmd.q_cmd = self._hold(q)
        return cmd

    def _vertical_contact(self, t, nav, attitude, mass, cmd):
        dg = self.diag
        capture = dg["guidance_capture_time_s"]
        dg["contact_prediction"] = None
        if not self.legs_deployed or (capture > self.capture_start_s and not self.vertical_contact_active
                                     and not dg.get("land_cutoff")):
            return
        inputs = dg["guidance_input"]
        # Project all four deployed, uncompressed feet from estimated CG and
        # attitude. Subtract Earth's rotation before computing pad offset rates.
        up_body = attitude.T @ self.earth.eci_to_ecef(t).T @ self.up_t
        offset = self.deployed_pads.copy()
        offset[:, 0] -= inputs.target_position[2] + self.x_pad
        heights = inputs.position[2] + offset @ up_body
        rate = nav["w"] - attitude.T @ np.array([0., 0., self.earth.omega])
        offset_rates = np.cross(rate, offset) @ up_body
        pressure = self.atm.state(max(inputs.position[2], 0.))[1]
        legacy = np.clip(cmd.throttle, self.cl.throttle_min, self.cl.throttle_max)
        if dg.get("land_cutoff"):
            commands = np.array([0.])
        elif self.vertical_contact_active:
            commands = np.unique(np.r_[0., legacy, np.linspace(self.cl.throttle_min, self.cl.throttle_max, 17)])
        else:
            commands = np.array([legacy])
        at, sink = held_contact_forecasts(
            heights, offset_rates, inputs.velocity[2], inputs.known_acceleration[2], up_body[0],
            mass, pressure, self.cl, nav["center_engine_level"], commands,
            inputs.command_interval_s, max(self.capture_start_s, inputs.command_interval_s))
        index = 0
        if self.vertical_contact_active and not dg.get("land_cutoff"):
            if min(heights) <= 0 and -inputs.velocity[2] > self.v_td:
                # The observer already places a pad at the surface. All held
                # commands then have the same time-zero prediction.
                index = int(np.flatnonzero(commands == legacy)[0])
            else:
                index = select_contact_command(commands, sink, self.v_td)
            cmd.throttle = float(commands[index])
            if cmd.throttle == 0:
                dg.update(land_cutoff=True, land_cutoff_reason="predicted_first_contact")
            else:
                thrust = self.cl.thrust_each(pressure, cmd.throttle)
                direction = dg["guidance_accel"] / np.linalg.norm(dg["guidance_accel"])
                dg.update(guidance_accel=direction * thrust / mass, guidance_thrust_n=thrust,
                          land_throttle=cmd.throttle)
        dg["contact_prediction"] = dict(
            clearance_m=float(min(heights)), forecast_dt_s=float(at[index]) if np.isfinite(at[index]) else None,
            sink_m_s=float(sink[index]) if np.isfinite(sink[index]) else None,
            estimated_sink_m_s=float(-inputs.velocity[2]), held_throttle=float(commands[index]),
            active=self.vertical_contact_active)

    def _t_sep(self):
        for t, a, b in self.events:
            if b == SEPARATED:
                return t
        return float("inf")

    def _hold(self, q):
        if self.q_hold is None:
            self.q_hold = np.array(q)
        return self.q_hold

    def _h_agl(self, t, r):
        r_e = np.array(self.earth.eci_to_ecef_vec(t, r))
        return float((r_e - self.target_ecef) @ self.up_t)

    # -- ascent ---------------------------------------------------------------------
    def _ascent_attitude(self, t, up, v_air):
        prog = self.mission.pitch_program
        if isinstance(prog, tuple):
            # attitude programme: body-axis elevation in the launch plane
            th = math.radians(float(np.interp(t, *prog)))
            down = np.cross(up, self.plane_n)
            return self._q_axis(math.sin(th) * up + math.cos(th) * down, self.plane_n)
        if t < self.pitch_hold:
            return self._q_axis(up, self.plane_n)
        down = np.cross(up, self.plane_n)
        V = np.linalg.norm(v_air)
        vh = v_air / V if V > 1.0 else up
        side = down - (down @ vh) * vh
        side /= np.linalg.norm(side)
        d = self.kick * math.exp(-(t - self.pitch_hold) / self.kick_decay)
        return self._q_axis(math.cos(d) * vh + math.sin(d) * side, self.plane_n)

    # -- boostback ------------------------------------------------------------------
    def _boostback_attitude(self, t, r, v, m, up, y_body, due):
        """Thrust from the predicted impact point toward the site (updated at
        the guidance rate, frozen in the last 20 km so it cannot swing); cut
        off when the impact point crosses the site along that direction.

        The impact point runs at several km/s during the burn, far faster than
        the 5 Hz prediction resolves, so the remaining distance is
        extrapolated from the last two predictions and tested at the control
        rate."""
        dg = self.diag
        if due or self.impact is None:
            imp, ti = self._predict_touchdown(t, r, v, m)
            self.impact, self.t_impact = imp, ti
            dg["miss"] = self._miss(imp)
            to_site = self.target_ecef - imp
            to_site -= (to_site @ self.up_t) * self.up_t
            dist = float(np.linalg.norm(to_site))
            if "bb_line" not in dg or (dist > 20000.0 and float(to_site @ dg["bb_line"]) > 0.0):
                dg["bb_line"] = to_site / max(dist, 1e-6)
            along = float(to_site @ dg["bb_line"])
            if self.mode == BOOSTBACK and "bb_t" in dg and t > dg["bb_t"]:
                dg["bb_rate"] = (along - dg["bb_along"]) / (t - dg["bb_t"])
            dg["bb_t"], dg["bb_along"] = t, along
        if self.mode == BOOSTBACK and "bb_rate" in dg:
            if dg["bb_along"] + dg["bb_rate"] * (t - dg["bb_t"]) <= 0.0:
                dg["bb_done"] = True
        d_i = np.array(self.earth.ecef_to_eci_vec(t, dg["bb_line"]))
        d_i -= (d_i @ up) * up
        d_i /= np.linalg.norm(d_i)
        u = math.cos(self.bb_elev) * d_i + math.sin(self.bb_elev) * up
        return self._q_axis(u, y_body)

    # -- entry burn ------------------------------------------------------------------
    def _entry_attitude(self, t, r, v, v_air, m, y_body, due):
        """Retrograde, leaning the thrust sideways to move the predicted
        touchdown onto the site: a lateral velocity change dv shifts the
        touchdown by about dv times the remaining flight time."""
        vh = v_air / np.linalg.norm(v_air)
        if due or self.impact is None:
            imp, ti = self._predict_touchdown(t, r, v, m)
            self.impact, self.t_impact = imp, ti
            miss = self._miss(imp)
            self.diag["miss"] = miss
            t_rem = max(self.t_mode + self.entry_dur - t, 1.0)
            t_go = max(ti - t, 10.0)
            a_en = -1.5 * miss / (t_rem * t_go)
            a_e = a_en[0] * self.target_enu[0] + a_en[1] * self.target_enu[1]
            a_i = np.array(self.earth.ecef_to_eci_vec(t, a_e))
            self.diag["a_lat"] = a_i - (a_i @ vh) * vh
        a_i = self.diag.get("a_lat", np.zeros(3))
        f_t = 3.0 * self.entry_throttle * self.cl.T_vac / max(m, 1.0)
        s_th = min(float(np.linalg.norm(a_i)) / f_t, math.sin(math.radians(10.0)))
        lat = a_i / np.linalg.norm(a_i) if np.linalg.norm(a_i) > 1e-9 else np.zeros(3)
        return self._q_axis(-vh * math.sqrt(1.0 - s_th * s_th) + lat * s_th, y_body)

    # -- aerodynamic descent -----------------------------------------------------
    def _lift_slope(self, mach):
        """Lateral force per radian of tilt, per unit q S, engine-first.

        Positive means the lift points toward the side the top of the stage
        is tilted. A base-first booster is capsule-like: its axial force
        (C_A ~ 1-1.7 on the core area, plus the fins' drag) tilts with the
        body and outweighs the normal-force slope, so the lift follows the
        tilt; the fins, trimming the body, give back about a quarter of the
        normal force."""
        tab = self.aero.tables["booster"]
        c = self.aero._bilinear({"cn": tab["cn"], "ca_p": tab["ca_p"], "ca_b": tab["ca_b"]},
                                mach, 175.0)
        cna = c["cn"] / math.radians(5.0)
        ca = -(c["ca_p"] + c["ca_b"]) * self.aero.retro_factor \
            + 4.0 * self.aero.fin_area * 0.3 / self.aero.S
        return ca - 0.75 * cna

    def _aero_attitude(self, t, r, v, v_air, m, h, up, y_body, due):
        V = np.linalg.norm(v_air)
        vh = v_air / V
        if due or self.impact is None:
            imp, ti = self._predict_touchdown(t, r, v, m)
            self.impact, self.t_impact = imp, ti
            miss = self._miss(imp)
            self.diag["miss"] = miss
            t_go = max(ti - t, 5.0)
            # lateral acceleration held until ignition shifts the touchdown by
            # a (t_a^2/2 + t_a t_burn): solve for a, with a margin (the lift
            # model is approximate and the retrograde part of the landing
            # burn does not carry the correction on)
            t_burn = 40.0
            t_a = max(t_go - t_burn, 5.0)
            a_en = -self.aero_gain * miss / (t_a * (0.5 * t_a + t_burn))
            a_e = a_en[0] * self.target_enu[0] + a_en[1] * self.target_enu[1]
            a_i = np.array(self.earth.ecef_to_eci_vec(t, a_e))
            a_i -= (a_i @ vh) * vh
            self.diag["a_lat"] = a_i
        a_i = self.diag.get("a_lat", np.zeros(3))
        rho, _, _, snd = self.atm.state(h)
        qS = 0.5 * rho * V * V * self.aero.S
        an = np.linalg.norm(a_i)
        eps = 0.0
        d = np.zeros(3)
        if an > 1e-6 and qS > 10.0:
            cl = self._lift_slope(V / snd)
            eps = min(self.tilt_aero, m * an / (qS * max(abs(cl), 0.05)))
            d = a_i / an if cl > 0.0 else -a_i / an
        self.diag["tilt"] = eps
        x_dir = -vh * math.cos(eps) + d * math.sin(eps)
        return self._q_axis(x_dir, y_body)

    # -- landing burn ----------------------------------------------------------------
    def _req_at(self, h_geo, V, m):
        """Single-engine throttle that stops from (h, V) with no drag credit."""
        rho, p, _, _ = self.atm.state(h_geo)
        h = max(h_geo - self._h_offset() - V * 0.5 * self.cl.t_start, 1.0)
        a = max(0.0, (V * V - self.v_td ** 2) / (2.0 * h)) + 9.80665
        # the drag the burn leaves (plume-shielded face, fins) helps, as the
        # landing law credits it
        a -= float(np.linalg.norm(self._drag_accel(np.array([0.0, 0.0, -V]), h_geo, m)))
        return m * a / max(1.0, self.cl.T_vac - self.cl.A_e * p)

    def _lateral_aero_slope(self, v_pad, h):
        """Normal force per radian of lean during the landing burn [N/rad]:
        body crossflow slope plus two fins at incidence."""
        V = float(np.linalg.norm(v_pad))
        if V < 5.0:
            return 0.0
        rho, _, _, snd = self.atm.state(max(h, 0.0))
        q = 0.5 * rho * V * V
        mach = V / snd
        cn_b = self.aero._bilinear({"cn": self.aero.tables["booster"]["cn"]}, mach, 175.0)["cn"] / math.radians(5.0)
        cn_f = self.aero.fins.coeffs(mach, 5.0)[0] / math.radians(5.0)
        return q * (self.aero.S * cn_b + 2.0 * self.aero.fin_area * cn_f)

    def _drag_accel(self, v_pad, h, m):
        """On-board estimate of the drag deceleration during the landing burn
        (pad frame): face drag left by the plume plus the grid fins."""
        V = float(np.linalg.norm(v_pad))
        if V < 1.0:
            return np.zeros(3)
        rho, p, _, snd = self.atm.state(max(h, 0.0))
        q = 0.5 * rho * V * V
        mach = V / snd
        tab = self.aero.tables["booster"]
        c = self.aero._bilinear({"ca_p": tab["ca_p"], "ca_b": tab["ca_b"]}, mach, 180.0)
        T = self.diag.get("land_throttle", 0.8) * max(1.0, self.cl.T_vac - self.cl.A_e * p)
        ct = T / max(q * self.aero.S, 1.0)
        ca = -(c["ca_p"] + c["ca_b"]) * self.aero.retro_factor * self.aero.srp_factor(ct, mach)
        cd_fins = 4.0 * self.aero.fin_area / self.aero.S * self.aero.fins.coeffs(mach, 0.0)[1]
        D = q * self.aero.S * (ca + cd_fins) * self.k_drag
        return -D / m * v_pad / V

    def _h_offset(self):
        """Height of the centre of mass above the pads when standing, plus the
        landing site's height above the ellipsoid."""
        lat, lon, hs = E.ecef_to_geodetic(*self.target_ecef)
        return hs + self.mm.lookup(0.0, False, False, self.m_gas)[2] - self.x_pad

    def _required_throttle(self, t, r, v_air, h_geo, m):
        h = max(self._h_agl(t, r) - (self.mm.lookup(0.0, False, False, self.m_gas)[2] - self.x_pad), 1.0)
        return self._req_at(h + self._h_offset(), float(np.linalg.norm(v_air)), m)

    def _landing(self, t, r, v, m, y_body, due):
        started = perf_counter()
        # pad frame (rotating): position of the centre of mass relative to the
        # pad point, east-north-up
        R_ie = self.earth.eci_to_ecef(t)
        r_e = R_ie @ r
        om = np.array([0.0, 0.0, self.earth.omega])
        v_e = R_ie @ v - np.cross(om, r_e)
        Rl = self.target_enu
        d_h, d_v = self.deck(t) if self.deck is not None else (0.0, 0.0)
        p, vl = landing_state(self.earth, t, r, v, self.target_ecef, Rl, d_h, d_v)
        main_propellant = max(m - self.mm.m_dry - self.m_gas + self.mm.m_gas_initial, 0.0)
        xcg = self.mm.lookup(main_propellant, False, False, self.m_gas)[2]
        h_td = xcg - self.x_pad                  # pads at the deck
        # known accelerations in the pad frame: gravity, Coriolis, centrifugal
        # and the drag the burn does not shield (residual face drag, fins)
        g_e = np.array(self.earth.gravity(*r_e))
        a_known = Rl @ (g_e - 2.0 * np.cross(om, v_e) - np.cross(om, np.cross(om, r_e)))
        a_known = a_known + self._drag_accel(vl, p[2], m)
        dz = p[2] - h_td
        t_go = max(2.0 * dz / max(-vl[2] + self.v_td, 1.0), 0.4)
        capture_time = t_go
        # vertical channel: the constant deceleration that arrives at the
        # touchdown speed exactly at the pad (a hover-incapable stage cannot
        # follow a profile that asks for less than its minimum thrust)
        vz = vl[2]
        # braking only while descending faster than the touchdown speed (a
        # rising stage must not read vz^2 as a need to brake)
        a_dec = (vz * vz - self.v_td ** 2) / (2.0 * max(dz, 0.1)) if vz < -self.v_td else 0.0
        a_z = a_dec - a_known[2]
        # the stage cannot hover: if the navigation puts the pads at the deck,
        # or the descent has stopped short of it, any thrust left would lift
        # it away again -- cut the engine and drop the remaining height
        if self.vertical_contact_mode == "predict" and self.guidance in ("zemzev", "pdg"):
            self.vertical_contact_active |= self.legs_deployed and capture_time <= self.capture_end_s
        if not self.vertical_contact_active and not self.diag.get("land_cutoff"):
            if dz < -0.3:
                self.diag["land_cutoff_reason"] = "below_deck_estimate"
            elif dz < 3.0 and vz > -0.3:
                self.diag["land_cutoff_reason"] = "near_deck_slow_descent"
            elif vz > 1.0:
                self.diag["land_cutoff_reason"] = "ascending"
            if "land_cutoff_reason" in self.diag:
                self.diag["land_cutoff"] = True
        # lateral channel: a velocity command toward the pad, capped by the
        # speed the vehicle can still stop from (no overshoot when the lean
        # saturates); the last seconds are flown upright, velocity nulled
        a_lat_max = self.land_lat_accel
        d = float(np.linalg.norm(p[:2]))
        fade = min(1.0, max(0.0, (t_go - self.capture_end_s)
                            / (self.capture_start_s - self.capture_end_s)))
        if d > 0.5:
            v_mag = min(self.land_lat_speed, math.sqrt(2.0 * 0.6 * a_lat_max * d), 0.3 * d)
            v_cmd = -p[:2] / d * v_mag * fade
        else:
            v_cmd = np.zeros(2)
        # the gain softens while the time to go is long, so the hand-over from
        # the retrograde phase does not ask for the full lean at once
        tau_lat = min(max(1.5, 0.15 * t_go), 4.0)
        a_lat = (v_cmd - vl[:2]) / tau_lat - a_known[:2]
        if self.guidance in ("zemzev", "pdg"):
            if "guidance_deadline" not in self.diag:
                self.diag["guidance_deadline"] = t + self.landing_time_scale * estimate_time_to_go(dz, -vl[2], self.v_td)
            t_go = max(self.diag["guidance_deadline"] - t, self.landing_tgo_floor_s)
            pressure = self.atm.state(max(p[2], 0.0))[1]
            minimum = self.cl.thrust_each(pressure, self.cl.throttle_min) / m
            maximum = self.cl.thrust_each(pressure, self.cl.throttle_max) / m
            inputs = GuidanceInput(
                time_s=t, terminal_time_s=self.diag["guidance_deadline"], mass_kg=m,
                position=p, velocity=vl, target_position=[0.0, 0.0, h_td],
                target_velocity=[0.0, 0.0, -self.v_td], known_acceleration=a_known,
                thrust_min_n=minimum * m, thrust_max_n=maximum * m, tilt_max_rad=self.tilt_land,
                command_interval_s=1.0 / P("simulation.rate_control"), time_to_go_floor_s=self.landing_tgo_floor_s)
            self.diag["guidance_input"] = inputs
            command = solve_zem_zev(inputs)
            diagnostic = command.diagnostics
            self.diag.update(guidance_source="zemzev", guidance_failure_reason=None,
                             guidance_latest_solver_status=None, guidance_plan_age_s=None,
                             guidance_planned_accel=None)
            if self.guidance == "pdg":
                if fade == 0.0 or self.diag.get("land_cutoff"):
                    self.diag["guidance_source"] = "terminal_capture" if fade == 0.0 else "engine_cutoff"
                else:
                    planned = self.pdg.command(inputs, due)
                    self.diag.update(guidance_source=planned.diagnostics["source"],
                                     guidance_failure_reason=planned.diagnostics["reason"],
                                     guidance_latest_solver_status=planned.diagnostics["latest_solver_status"],
                                     guidance_plan_age_s=planned.diagnostics["plan_age_s"])
                    if planned.acceleration is not None:
                        self.diag["guidance_planned_accel"] = planned.acceleration.copy()
                        limited, saturated = limit_acceleration(planned.acceleration, minimum, maximum, self.tilt_land)
                        command.acceleration = limited
                        diagnostic = dict(diagnostic, acceleration_raw=planned.acceleration, saturated=saturated)
            # The finite-rate attitude loop needs the capture procedure
            # as the remaining descent time approaches the upright phase.
            a_lat = fade * command.acceleration[:2] + (1.0 - fade) * a_lat
            a_z = fade * command.acceleration[2] + (1.0 - fade) * a_z
            self.diag.update(guidance_zem=diagnostic["zem"], guidance_zev=diagnostic["zev"],
                             guidance_zemzev_weight=fade,
                             guidance_accel_raw=diagnostic["acceleration_raw"],
                             guidance_accel_limited=command.acceleration,
                             guidance_saturated=diagnostic["saturated"] and fade > 0.0,
                             guidance_status=command.status, guidance_valid_until_s=command.valid_until_s,
                             guidance_solver_time_s=command.compute_time_s,
                             guidance_time_s=perf_counter() - started)
        if capture_time < self.capture_end_s:
            a_lat = np.zeros(2)                  # touch down upright
        a_z = max(a_z, 0.5)
        T1 = max(1.0, self.cl.T_vac - self.cl.A_e * self.atm.state(max(p[2], 0.0))[1])
        # high-q part of the burn: retrograde, as the touchdown prediction
        # assumed (the lean authority is nil there, see _lateral_aero_slope);
        # below the switch height the terminal law, blended in over a height
        # band so the thrust direction turns continuously
        S, B = self.land_switch, self.land_blend
        w = min(1.0, max(0.0, (dz - (S - B)) / B))
        a_t = np.zeros(3)
        if w > 0.0:
            vhat = vl / max(float(np.linalg.norm(vl)), 1.0)
            a_t += w * (-vhat * a_z / max(-vhat[2], 0.3))
        if w < 1.0:
            # the tilt that produces a_lat: thrust leans by theta, but the fins
            # and body (their face drag shielded by the plume) push back with
            # a normal force against the lean
            y_th = self._lateral_aero_slope(vl, p[2])
            f_t = a_z                               # vertical thrust acceleration ~ T/m
            k_eff = f_t - y_th / m
            # regularised inverse: the lean fades where thrust and normal force
            # cancel (where a plain 1/k_eff would ask for the full lean limit
            # and saturate the gimbal for nothing)
            k_inv = k_eff / (k_eff * k_eff + (0.35 * f_t) ** 2)
            tan_lim = math.tan(self.tilt_land * min(1.0, max(0.4, dz / 100.0)))
            th = np.clip(a_lat * k_inv, -tan_lim, tan_lim)
            nrm = math.hypot(th[0], th[1])
            if nrm > tan_lim:
                th *= tan_lim / nrm
            a_t += (1.0 - w) * np.array([a_z * th[0], a_z * th[1], a_z])
        throttle = m * float(np.linalg.norm(a_t)) / T1
        if self.guidance in ("zemzev", "pdg"):
            magnitude = float(np.linalg.norm(a_t))
            bounded = min(maximum, max(minimum, magnitude))
            self.diag["guidance_saturated"] |= bounded != magnitude
            a_t *= bounded / magnitude
            # Invert the per-engine back-pressure model for the desired force.
            throttle = (m * float(np.linalg.norm(a_t)) + self.cl.A_e * pressure) / self.cl.T_vac
        self.diag.update(guidance_accel=a_t.copy(), guidance_thrust_n=m * float(np.linalg.norm(a_t)))
        self.diag.update(t_go=t_go, land_p=p, land_v=vl, land_blend=w, guidance_state_time_s=t,
                         guidance_capture_time_s=capture_time,
                         land_throttle=min(max(throttle, self.cl.throttle_min), 1.0))
        u_i = R_ie.T @ (Rl.T @ (a_t / np.linalg.norm(a_t)))
        q_cmd = self._q_axis(u_i, y_body)
        self.diag["guidance_time_s"] = perf_counter() - started
        return q_cmd, throttle
