"""Simulation manager: pad alignment, the multi-rate flight loop, touchdown.

Rates (ledger "simulation" group)
    200 Hz  dynamics (RK4), IMU increments, strapdown mechanisation
     50 Hz  attitude control, allocation, flight-mode events, filter covariance
     20 Hz  radar altimeter
     10 Hz  GNSS
      5 Hz  guidance (impact prediction, steering)

Guidance and control see the navigation estimate, never the truth, unless the
run is configured with perfect navigation: the allocator's dynamic pressure,
Mach number and flow direction come from the estimated state and the flight
software's own atmosphere (no wind), its thrust from the engines' measured
levels through the nominal engine model, and the propellant mass from a gauge
with the dispersed knowledge error. The truth exists only to drive the
sensors and to score the result.

Before liftoff the vehicle sits on the pad for the alignment period while the
filter levels the IMU and settles its covariance on one surveyed-position fix
and continuous zero-velocity updates.

At first leg contact the engine is cut and the dynamics drop to 0.5 ms steps
for the contact model until the vehicle settles or tips.
"""
import math
from collections import deque
from time import perf_counter

import numpy as np

from . import earth as E
from .aerodynamics import Aerodynamics
from .atmosphere import Atmosphere, Wind, viscosity
from .control import Allocator, AttitudeController, BendingFilter
from .dynamics import N_STATE, RigidBody
from .flight import AERO, ASCENT, LANDING, MECO, TOUCHDOWN, FlightManager
from .frames import quat_exp, quat_from_axes, quat_mul, quat_normalize, quat_to_dcm
from .frames import quat_to_dcm as F_quat_to_dcm
from .landing_control_model import moment_positive_gimbal, transverse_moment, transverse_tracking_error
from .landing_lqr import LandingLQR
from .landing_mpc import LandingMPC
from .landing_reference import LandingReference
from .missions import Mission
from .navigation import Navigator
from .params import P
from .pdg import PDGPlanner
from .propulsion import RCS, Cluster
from .sensors import GNSS, IMU, RadarAltimeter
from .structures import FlexTable, Legs
from .vehicle import Geometry, MassModel


class Config:
    """Fidelity and scenario switches."""

    def __init__(self, **kw):
        self.slosh = True
        self.flex = True
        self.perfect_nav = False
        self.radar = True
        self.imu_grade = 1.0
        self.gnss_outages = ()
        self.gnss_sigma_scale = 1.0
        self.wind = None                  # (peak, azimuth, gust sigma) or None
        self.dispersions = None           # dict from montecarlo.sample()
        self.align = True
        self.navigation = True            # False: no sensors or filter at all (calibration flights)
        self.t_max = 900.0
        self.log_rate = 10.0
        self.record_landing_control = False
        self.deck_heave = (0.0, 8.0)      # amplitude [m], period [s]
        self.notch = True                 # bending filter on the control rates
        self.drag_adapt = False           # guidance estimates the drag in flight
        self.droneship_ecef = None
        self.sensor_errors = {}           # truth-only sensor error changes, see below
        self.prop_offset_sep = 0.0        # propellant taken off the booster at separation [kg] (mass-closure check)
        self.rcs_gas_initial = "unlimited"  # numeric kg selects a finite tank; legacy None uses the ledger
        self.rcs_layout = RCS.DEFAULT_LAYOUT
        self.guidance = "reference"      # terminal landing law: reference, zemzev, pdg or frozen
        self.landing_reference = None     # saved Project 4 reference file for frozen guidance
        self.landing_controller = "baseline"
        self.landing_lqr_profile = None
        self.landing_mpc_profile = None
        self.landing_gimbal_rate_deg_s = None
        self.landing_transverse_inertia_scale = 1.0
        self.pdg_solver = "slsqp"
        self.pdg_time_budget_s = None
        self.pdg_faults = ()
        self.vertical_contact_mode = "legacy"
        self.landing_capture_start_s = 6.0
        self.landing_capture_end_s = 2.0
        self.landing_time_scale = 1.0
        self.landing_tgo_floor_s = 0.05
        # injected sensor faults the filter is not told about:
        #   "gnss_step": (t0, t1, (east, north, up) [m])  position jump
        #   "gnss_outliers": (t0, t1, probability, sigma [m])  random wild fixes
        #   "radar_step": (t0, bias [m])  radar bias jump (false lock)
        self.faults = {}
        for k, v in kw.items():
            if not hasattr(self, k):
                raise AttributeError(k)
            setattr(self, k, v)

    @classmethod
    def from_recorded_flight(cls, settings):
        """Older Project 3 records used independent banks and the finite ledger reserve."""
        return cls(**{"rcs_layout": "legacy20", "rcs_gas_initial": None, **settings})


class Simulation:
    def __init__(self, mission, config=None, seed=0):
        self.mission = mission if isinstance(mission, Mission) else Mission(mission)
        self.cfg = config or Config()
        self.mission.apply()
        unlimited_rcs = self.cfg.rcs_gas_initial == "unlimited"
        if not unlimited_rcs and self.cfg.rcs_gas_initial is not None:
            gas = float(self.cfg.rcs_gas_initial)
            if not np.isfinite(gas) or gas < 0.0:
                raise ValueError("initial RCS gas must be finite and nonnegative")
        # independent random streams per source, so that a change to one
        # (a sensor switched off, a different trajectory) leaves the others'
        # draws as they were: paired comparisons keep common random numbers
        ss = np.random.SeedSequence(seed)
        r_align, r_wind, r_imu, r_gnss, r_radar, self._fault_rng = (np.random.default_rng(c) for c in ss.spawn(6))
        self.rng = r_align
        # the flight software's own models are built from the nominal ledger
        # before the truth is dispersed: guidance, control and navigation
        # never know the dispersed vehicle they are flying
        geom_fsw = Geometry()
        self.earth_fsw = E.Earth()
        self.mm_fsw = MassModel(geom_fsw, payload=self.mission.payload, upper=self.mission.upper)
        self.aero_fsw = Aerodynamics(geom_fsw)
        self.cluster_fsw = Cluster(geom_fsw)
        self.onboard_flex = {True: FlexTable(self.mm_fsw, True), False: FlexTable(self.mm_fsw, False)}
        disp = self.cfg.dispersions or {}
        for name, val in disp.get("ledger", {}).items():
            P.override(name, val)

        self.geom = Geometry()
        self.mm = MassModel(self.geom, payload=self.mission.payload, upper=self.mission.upper)
        self.rcs_gas_initial = (self.mm.m_gas_initial if unlimited_rcs or self.cfg.rcs_gas_initial is None
                                else float(self.cfg.rcs_gas_initial))
        self.earth = E.Earth()
        self.atm = Atmosphere()
        self.atm.rho_scale = disp.get("density", 1.0)
        self.atm_fsw = Atmosphere()
        w = self.cfg.wind
        self.wind = Wind(rng=r_wind, peak=w[0], direction=w[1], gust_sigma=w[2]) if w else Wind()
        self.aero = Aerodynamics(self.geom)
        self.aero.mult.update(disp.get("aero", {}))
        self.cluster = Cluster(self.geom)
        self._nominal_tvc_rates = self.cluster.gimbal_rate, self.cluster_fsw.gimbal_rate
        rate = self.cfg.landing_gimbal_rate_deg_s
        scale = self.cfg.landing_transverse_inertia_scale
        if rate is not None and not (math.isfinite(rate) and rate > 0):
            raise ValueError("landing TVC rate limit must be positive and finite")
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError("landing transverse inertia scale must be positive and finite")
        for i, f in enumerate(disp.get("engine_thrust", [])):
            self.cluster.perturb[i] = f
        for i, m in enumerate(disp.get("engine_misalign", [])):
            self.cluster.misalign[i] = tuple(m)
        self.rcs = RCS(self.geom, self.cfg.rcs_layout)
        flex = {True: FlexTable(self.mm, True), False: FlexTable(self.mm, False)} \
            if self.cfg.flex else None
        self.body = RigidBody(self.earth, self.atm, self.wind, self.mm, self.aero,
                              self.cluster, self.rcs, flex, unlimited_rcs=unlimited_rcs)
        self.body.eff.slosh = self.cfg.slosh
        self.body.fin_source = None         # set below: the allocator's servos
        self.body.eff.flex = self.cfg.flex
        self.ctl = AttitudeController()
        if self.cfg.landing_controller not in ("baseline", "lqr", "mpc"):
            raise ValueError("landing controller must be baseline, lqr or mpc")
        if self.cfg.landing_lqr_profile is not None and self.cfg.landing_controller == "baseline":
            raise ValueError("a landing LQR profile requires lqr or mpc")
        if self.cfg.landing_mpc_profile is not None and self.cfg.landing_controller != "mpc":
            raise ValueError("a landing MPC profile requires the mpc controller")
        self.landing_lqr = (LandingLQR.load(self.cfg.landing_lqr_profile)
                            if self.cfg.landing_controller in ("lqr", "mpc") else None)
        self.landing_mpc = (LandingMPC.load(self.cfg.landing_mpc_profile)
                            if self.cfg.landing_controller == "mpc" else None)
        self._previous_landing_reference = None
        self.notch = BendingFilter(1.0 / P("simulation.rate_control"), 2.0)       # rates
        self.notch_att = BendingFilter(1.0 / P("simulation.rate_control"), 2.0)   # attitude error
        self.alloc = Allocator(self.cluster, self.rcs, self.aero_fsw, self.geom)
        self.legs = Legs(self.geom)
        self.body.fin_source = self.alloc
        self.fm = FlightManager(self.mission, self.earth_fsw, self.atm_fsw, self.aero_fsw,
                                self.cluster_fsw, self.mm_fsw, geom_fsw)
        if self.cfg.guidance not in ("reference", "zemzev", "pdg", "frozen"):
            raise ValueError("guidance must be reference, zemzev, pdg or frozen")
        if (self.cfg.guidance == "frozen") != (self.cfg.landing_reference is not None):
            raise ValueError("frozen guidance and a landing reference file must be selected together")
        self.fm.guidance = self.cfg.guidance
        if self.cfg.guidance == "frozen":
            self.fm.landing_reference = LandingReference.load(self.cfg.landing_reference)
        if self.cfg.vertical_contact_mode not in ("legacy", "observe", "predict"):
            raise ValueError("unknown vertical contact mode")
        self.fm.vertical_contact_mode = self.cfg.vertical_contact_mode
        if self.cfg.guidance == "pdg":
            self.fm.pdg = PDGPlanner(self.cfg.pdg_time_budget_s, self.cfg.pdg_faults, self.cfg.pdg_solver)
        capture_start, capture_end = self.cfg.landing_capture_start_s, self.cfg.landing_capture_end_s
        if not (np.isfinite(capture_start) and np.isfinite(capture_end) and 0 <= capture_end < capture_start):
            raise ValueError("landing capture times must satisfy 0 <= end < start")
        self.fm.capture_start_s, self.fm.capture_end_s = capture_start, capture_end
        if (not np.isfinite(self.cfg.landing_time_scale) or self.cfg.landing_time_scale <= 0
                or not np.isfinite(self.cfg.landing_tgo_floor_s) or self.cfg.landing_tgo_floor_s <= 0):
            raise ValueError("landing deadline scale and time-to-go floor must be positive")
        self.fm.landing_time_scale = self.cfg.landing_time_scale
        self.fm.landing_tgo_floor_s = self.cfg.landing_tgo_floor_s
        if self.cfg.droneship_ecef is not None:
            self.fm.set_target(np.asarray(self.cfg.droneship_ecef))
        self.fm.drag_adapt = self.cfg.drag_adapt
        if self.mission.profile == "asds":
            self.fm.deck = self._deck           # the deck motion is known on board

        # sensor_errors: imu_bias, imu_scale_factor, imu_misalignment,
        # imu_noise (multipliers), gnss_corr (multiplier), gnss_latency [s],
        # radar_bias [m], radar_scale [-] -- the filter is not told
        se = self.cfg.sensor_errors
        self.imu = IMU(r_imu, grade=self.cfg.imu_grade,
                       scale={k[4:]: v for k, v in se.items() if k.startswith("imu_")})
        self.gnss = GNSS(r_gnss, self.earth, self.cfg.gnss_outages, self.cfg.gnss_sigma_scale,
                         latency=se.get("gnss_latency"), corr_scale=se.get("gnss_corr", 1.0))
        self.radar = RadarAltimeter(r_radar, enabled=self.cfg.radar, bias=se.get("radar_bias"),
                                    scale_error=se.get("radar_scale"))
        self.mass_err = disp.get("mass_knowledge", 0.0)

        self.rate = P("simulation.rate_dynamics")
        self.dt = 1.0 / self.rate
        div = lambda r: int(round(self.rate / r))
        self.n_ctl = div(P("simulation.rate_control"))
        for controller in (self.landing_lqr, self.landing_mpc):
            if controller is not None and not math.isclose(
                    self.n_ctl * self.dt, controller.model.sample_period_s, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("landing controller sample period does not match the simulator control period")
        self.n_gui = div(P("simulation.rate_guidance"))
        self.n_gnss = div(self.gnss.rate)
        self.n_radar = div(self.radar.rate)
        self.n_log = div(self.cfg.log_rate)

        self.x = self._initial_state()
        self._pad0 = (np.array(self.x[0:3]), np.array(self.x[6:10]))
        self.l_imu = np.array([self.geom.x_imu, 0.0, 0.0])
        self.l_ant = np.array([P("geometry.gnss_antenna"), 0.0,
                               P("geometry.gnss_antenna_radius")]) - self.l_imu
        self.l_rad = np.array([P("geometry.x_radar"), 0.0, 0.0]) - self.l_imu
        self.nav = None
        self._sep_jump = None
        self.align_log = []
        self.contact_row = None
        self.guidance_rows = {}
        self.guidance_log = []
        self.landing_control_log = []
        self.landing_entry_state = None

    # -- set-up -------------------------------------------------------------------
    def _initial_state(self):
        pad = self.mission.pad_ecef()
        lat, lon, _ = E.ecef_to_geodetic(*pad)
        up = E.enu_axes(lat, lon)[2]
        xcg = self.mm.lookup(self.mm.m_prop_full, True, False, self.rcs_gas_initial)[2]
        x = [0.0] * N_STATE
        r0 = pad + up * (xcg - P("geometry.x_nozzle_exit"))
        x[0:3] = r0.tolist()
        x[3:6] = np.cross([0.0, 0.0, self.earth.omega], r0).tolist()
        x[6:10] = quat_from_axes(up, self.fm.plane_n).tolist()
        # at rest on the pad the body turns with the Earth
        x[10:13] = (quat_to_dcm(np.array(x[6:10])).T @ np.array([0.0, 0.0, self.earth.omega])).tolist()
        x[13] = self.mm.m_prop_full
        x[26] = 0.0 if self.body.unlimited_rcs else self.rcs_gas_initial
        return x

    def _pad_state(self, t, x):
        """The stack held on the launch mount at time t: fixed to the Earth,
        the propellant as integrated, the slosh masses and the structure at
        rest on the clamps."""
        om = self.earth.omega
        c, s = math.cos(om * t), math.sin(om * t)
        r0, q0 = self._pad0
        r = np.array([c * r0[0] - s * r0[1], s * r0[0] + c * r0[1], r0[2]])
        q = quat_normalize(quat_mul(np.array([math.cos(0.5 * om * t), 0.0, 0.0,
                                              math.sin(0.5 * om * t)]), q0))
        x = list(x)
        x[0:3] = r.tolist()
        x[3:6] = np.cross([0.0, 0.0, om], r).tolist()
        x[6:10] = q.tolist()
        x[10:13] = (quat_to_dcm(q).T @ np.array([0.0, 0.0, om])).tolist()
        for i in range(14, 26):                 # the clamped stack: no slosh, no bending
            x[i] = 0.0
        return x

    def _gnss_fault(self, t, meas):
        """Add the configured GNSS faults to a fix (ECEF position)."""
        f = self.cfg.faults
        if not f:
            return
        lat, lon, _ = E.ecef_to_geodetic(*meas["r"])
        enu = E.enu_axes(lat, lon)
        st = f.get("gnss_step")
        if st and st[0] <= t < st[1]:
            meas["r"] = meas["r"] + enu.T @ np.asarray(st[2], float)
        ou = f.get("gnss_outliers")
        if ou and ou[0] <= t < ou[1] and self._fault_rng.random() < ou[2]:
            meas["r"] = meas["r"] + enu.T @ self._fault_rng.normal(0.0, ou[3], 3)

    def legs_capacity(self, m=None):
        """Sink speed the four crush cores absorb with a stage of mass m (the
        empty stage by default) on them, including the work of gravity over
        the stroke [m/s]."""
        m = self.mm.m_dry if m is None else m
        e = self.legs.n * self.legs.F_crush * self.legs.stroke_max
        return math.sqrt(max(2.0 * e / m - 2.0 * P("environment.g0") * self.legs.stroke_max, 0.0))

    def _modal(self, x, k):
        """Modal displacement and slope of the first bending mode at the IMU
        (k = 3) or the radar (k = 6), or None when the structure is rigid."""
        if not self.body.eff.flex:
            return None
        row = self.body.flex_tables[self.body.eff.stacked].lookup(max(x[13], 0.0))
        return row[k], row[k + 1]

    def _slosh_offset(self, x, mdot=0.0, gas_flow=0.0):
        """Lateral displacement (and its rate) of the structure relative to
        the system centre of mass when the slosh masses are displaced:
        -sum m1 s / m, the coefficient changing as the propellant drains."""
        d, dd = np.zeros(2), np.zeros(2)
        if not self.body.eff.slosh:
            return d, dd
        m_p = max(x[13], 0.0)
        st = self.body.eff.stacked
        gas = self.body.gas_mass(x)
        row = self.mm.lookup(m_p, st, True, gas)
        row2 = self.mm.lookup(max(m_p - 1.0, 0.0), st, True, gas)
        m, m2 = self.body.mass(m_p, gas), self.body.mass(max(m_p - 1.0, 0.0), gas)
        for k in range(2):
            c, i = row[5 + 3 * k] / m, 14 + 4 * k
            cd = -mdot * (c - row2[5 + 3 * k] / m2) if mdot > 0.0 else 0.0
            cd += row[5 + 3 * k] * gas_flow / (m * m)
            d -= c * np.array(x[i:i + 2])
            dd -= c * np.array(x[i + 2:i + 4]) + cd * np.array(x[i:i + 2])
        return d, dd

    def _imu_point(self, x, xcg, xcg_dot=0.0, mdot=0.0, gas_flow=0.0):
        """Position and velocity of the IMU: the centre of mass plus the
        lever arm, which rotates with the body, lengthens as the centre of
        mass migrates through the structure, moves against the slosh masses
        and bends with the first mode."""
        C = quat_to_dcm(x[6:10])
        lever = np.array([self.geom.x_imu - xcg, 0.0, 0.0])
        rel = np.array([-xcg_dot, 0.0, 0.0])
        d, dd = self._slosh_offset(x, mdot, gas_flow)
        lever[1:] += d
        rel[1:] += dd
        md = self._modal(x, 3)
        if md is not None:
            lever[1:] += md[0] * np.array(x[22:24])
            rel[1:] += md[0] * np.array(x[24:26])
            if mdot > 0.0:          # the mode shape changes as the propellant drains
                ph2 = self._modal(list(x[:13]) + [max(x[13], 0.0) - 1.0] + list(x[14:]), 3)[0]
                rel[1:] += -mdot * (md[0] - ph2) * np.array(x[22:24])
        r = np.array(x[0:3]) + C @ lever
        v = np.array(x[3:6]) + C @ (np.cross(x[10:13], lever) + rel)
        return r, v, C

    def align(self):
        """Pad alignment for align_time seconds ending at t = 0."""
        T = P("navigation.align_time") if self.cfg.align else 0.0
        x = self.x
        xcg = self.mm.lookup(x[13], True, False, self.body.gas_mass(x))[2]
        r_imu0, v_imu0, C0 = self._imu_point(x, xcg)
        om = self.earth.omega
        omv = np.array([0.0, 0.0, om])
        # body fixed to the Earth: rate and specific force are constant in body axes
        f_i = np.cross(omv, np.cross(omv, r_imu0)) - np.array(self.earth.gravity(*r_imu0))
        f_b = C0.T @ f_i
        w_b = C0.T @ omv
        q_true0 = np.array(x[6:10])

        def truth_at(t):
            c, s = math.cos(om * t), math.sin(om * t)
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            qz = np.array([math.cos(0.5 * om * t), 0.0, 0.0, math.sin(0.5 * om * t)])
            return Rz @ r_imu0, Rz @ v_imu0, quat_normalize(quat_mul(qz, q_true0))

        t0 = -T
        r, v, qt = truth_at(t0)
        s_tilt = math.radians(P("navigation.init_tilt_sigma"))
        s_az = math.radians(P("navigation.init_azimuth_sigma"))
        e_up = r / np.linalg.norm(r)
        e_e = np.cross([0.0, 0.0, 1.0], e_up)
        e_e /= np.linalg.norm(e_e)
        e_n = np.cross(e_up, e_e)
        phi = (self.rng.normal(0, s_tilt) * e_e + self.rng.normal(0, s_tilt) * e_n
               + self.rng.normal(0, s_az) * e_up)
        q_est = quat_normalize(quat_mul(quat_exp(-phi), qt))
        nav = Navigator(self.earth_fsw, r + self.rng.normal(0, P("navigation.init_pos_sigma"), 3),
                        v + self.rng.normal(0, P("navigation.init_vel_sigma"), 3), q_est,
                        grade=self.cfg.imu_grade)
        nav.t = t0
        dt = self.dt
        n = int(round(-t0 / dt))
        # the surveyed IMU position carries one fixed error; the pad is still,
        # so the zero-velocity updates are exact up to the allowance for sway
        s_survey = P("navigation.pad_survey_sigma")
        survey_err = self.rng.normal(0.0, s_survey, 3)
        s_zupt = P("navigation.zupt_sigma")
        surveyed = False
        for k in range(n):
            t = t0 + (k + 1) * dt
            dth, dv = self.imu.measure(w_b * dt, f_b * dt)
            nav.propagate(dth, dv, dt)
            if (k + 1) % self.n_gnss == 0:
                if not surveyed:
                    rt, _, _ = truth_at(t)
                    nav.update_survey(self.earth.eci_to_ecef(t) @ rt + survey_err, t, s_survey)
                    surveyed = True
                nav.update_zupt(t, s_zupt)
            if (k + 1) % 200 == 0:
                rt, vt, qtt = truth_at(t)
                dq = quat_mul(qtt, np.array([nav.q[0], -nav.q[1], -nav.q[2], -nav.q[3]]))
                self.align_log.append({"t": t, "phi": (2.0 * dq[1:] * np.sign(dq[0])).tolist(),
                                       "sig": nav.sigma().tolist(),
                                       "P_att": nav.Pm[6:9, 6:9].tolist(),
                                       "ba_err": (nav.ba - self.imu.bias_a).tolist(),
                                       "bg_err": (nav.bg - self.imu.bias_g).tolist(),
                                       "up": e_up.tolist()})
        nav.t = 0.0
        nav.history.clear()
        self.nav = nav

    # -- helpers ----------------------------------------------------------------
    def _nav_state(self, x):
        """What guidance and control see: centre-of-mass state from the filter
        (or the truth with perfect navigation)."""
        m_est = x[13] * (1.0 + self.mass_err)
        mf = self.mm_fsw
        gas = self.body.gas_mass(x)
        m_tot = (mf.m_dry + m_est + (mf.m_upper if self.body.eff.stacked else 0.0)
                 + (gas - mf.m_gas_initial))
        if self.cfg.perfect_nav:
            return {"r": np.array(x[0:3]), "v": np.array(x[3:6]), "q": np.array(x[6:10]),
                    "w": np.array(x[10:13]), "m": m_tot}, m_est
        xcg = mf.lookup(max(m_est, 0.0), self.body.eff.stacked, self.body.eff.slosh, gas)[2]
        r, v = self.nav.point(np.array([xcg - mf.geom.x_imu, 0.0, 0.0]))
        return {"r": r, "v": v, "q": self.nav.q.copy(), "w": self.nav.body_rate(),
                "m": m_tot}, m_est

    def _deck(self, t):
        if self.mission.profile != "asds":
            return 0.0, 0.0
        a, T = self.cfg.deck_heave
        w = 2.0 * math.pi / T
        return a * math.sin(w * t), a * w * math.cos(w * t)

    def _contact(self, t, x, dt):
        """Leg reaction (body force and moment) at the current state."""
        legs = self.legs
        xcg = self.mm.lookup(x[13], False, self.body.eff.slosh, self.body.gas_mass(x))[2]
        C = quat_to_dcm(x[6:10])
        R = self.earth.eci_to_ecef(t)
        om = np.array([0.0, 0.0, self.earth.omega])
        r = np.array(x[0:3])
        v = np.array(x[3:6])
        w_i = C @ np.array(x[10:13])
        up = self.fm.up_t
        en = self.fm.target_enu
        deck, deck_v = self._deck(t)
        hs, vs, vt, levers = [], [], [], []
        for pb in legs.pads_body():
            lb = np.array([pb[0] - xcg, pb[1], pb[2]])
            li = C @ lb
            p_e = R @ (r + li)
            v_e = R @ (v + np.cross(w_i, li)) - np.cross(om, p_e)
            hs.append(float((p_e - self.fm.target_ecef) @ up) - deck)
            vs.append(float(v_e @ up) - deck_v)
            vt.append((float(v_e @ en[0]), float(v_e @ en[1])))
            levers.append(lb)
        reac = legs.contact(hs, vs, vt, dt)
        F = np.zeros(3)
        M = np.zeros(3)
        touching = False
        for (Nf, ft), lb in zip(reac, levers):
            if Nf <= 0.0:
                continue
            touching = True
            f_b = C.T @ (R.T @ (Nf * up + ft[0] * en[0] + ft[1] * en[1]))
            F += f_b
            M += np.cross(lb, f_b)
        return tuple(F), tuple(M), touching, min(hs)

    def _air_data_estimate(self, t, navs, levels):
        """What the flight software can compute for the allocator: the air
        velocity in body axes, dynamic pressure and Mach number from the
        navigation state and its own atmosphere (no wind knowledge), and the
        thrust from the engines' measured levels (chamber pressure) through
        its nominal engine model at the estimated ambient pressure."""
        r, v, q = navs["r"], navs["v"], navs["q"]
        om = self.earth.omega
        v_air = np.array([v[0] + om * r[1], v[1] - om * r[0], v[2]])
        u = quat_to_dcm(q).T @ v_air
        _, _, h = E.ecef_to_geodetic(*self.earth.eci_to_ecef_vec(t, r))
        rho, p, temp, snd = self.atm_fsw.state(h)
        V = float(np.linalg.norm(u))
        thrust = sum(self.cluster_fsw.thrust_each(p, level) for level in levels)
        return {"u_b": u, "rho": rho, "temp": temp, "a": snd, "qbar": 0.5 * rho * V * V,
                "mach": V / snd, "thrust": thrust}

    def _aero_moment_estimate(self, est, xcg):
        """On-board estimate of the body aerodynamic moment (no wind knowledge)."""
        if est["rho"] < 1e-6:
            return (0.0, 0.0, 0.0)
        _, M, _, _, _ = self.aero_fsw.body(self.body.eff.config, tuple(est["u_b"]), (0.0, 0.0, 0.0),
                                           xcg, est["rho"], est["a"], viscosity(est["temp"]), False, 0.0)
        return M

    def _radar_geometry(self, t, x, xcg):
        """Height of the radar antenna above the landing plane and the cosine
        of its beam's angle from the local down; the antenna moves and its
        beam turns with the bending of the base."""
        C = quat_to_dcm(x[6:10])
        lb = np.array([P("geometry.x_radar") - xcg, 0.0, 0.0])
        lb[1:] += self._slosh_offset(x)[0]
        beam_b = np.array([-1.0, 0.0, 0.0])
        md = self._modal(x, 6)
        if md is not None:
            lb[1:] += md[0] * np.array(x[22:24])
            beam_b[1:] -= md[1] * np.array(x[22:24])
        R = self.earth.eci_to_ecef(t)
        p_e = R @ (np.array(x[0:3]) + C @ lb)
        h = float((p_e - self.fm.target_ecef) @ self.fm.up_t) - self._deck(t)[0]
        beam = R @ (C @ beam_b)
        return h, -float(beam @ self.fm.up_t) / float(np.linalg.norm(beam_b))

    def _tilt(self, t, x):
        C = quat_to_dcm(x[6:10])
        xb_e = self.earth.eci_to_ecef(t) @ C[:, 0]
        return math.acos(max(-1.0, min(1.0, float(xb_e @ self.fm.up_t))))

    def _set_landing_dynamics(self, active):
        if self.cfg.landing_gimbal_rate_deg_s is not None:
            rate = math.radians(self.cfg.landing_gimbal_rate_deg_s)
            rates = (rate, rate) if active else self._nominal_tvc_rates
            self.cluster.gimbal_rate, self.cluster_fsw.gimbal_rate = rates
        self.body.eff.transverse_inertia_scale = self.cfg.landing_transverse_inertia_scale if active else 1.0

    # -- main loop -----------------------------------------------------------------
    def run(self):
        if self.nav is None:
            self.align()
        cfg = self.cfg
        dt = self.dt
        x = self.x
        t = 0.0
        k = 0
        log, events = [], []
        cmd = None
        truth_hist = deque(maxlen=40)
        n_sub = 1
        contact_t = None
        settle = 0.0
        outcome = "timeout"
        held = True                 # on the launch mount until the thrust exceeds the weight
        self.rcs_gas = 0.0
        self.att_err = np.zeros(3)
        self._xd_prev = 0.0
        aux = None
        time_mpc_cycles = cfg.record_landing_control and self.landing_mpc is not None
        timed_row = None
        cycle_start = 0.0
        while t < cfg.t_max:
            if k % self.n_ctl == 0:
                if time_mpc_cycles:
                    now = perf_counter()
                    if timed_row is not None:
                        self._record_control_cycle_wall(timed_row, now - cycle_start)
                        timed_row = None
                    cycle_start = now
                if self.landing_control_log:
                    self._close_landing_control_interval(t)
                _, aux_now = self.body.evaluate(t, x, True)
                navs, m_est = self._nav_state(x)
                navs["rcs_gas_remaining"] = self.body.gas_mass(x)
                # the specific force the IMU measures (the truth's, with perfect navigation)
                navs["f_b"] = aux_now["f_b"] if (self.cfg.perfect_nav or not self.cfg.navigation) else self.nav._f_b
                if self.cfg.vertical_contact_mode != "legacy":
                    navs["center_engine_level"] = aux_now["levels"][0]  # chamber telemetry
                cmd = self.fm.update(t, navs, navs["m"], k % self.n_gui == 0)
                if self.fm.mode == LANDING:
                    # Read the plant at the completed step before changing its limits.
                    self._set_landing_dynamics(True)
                if self.fm.mode == LANDING and self.cfg.guidance in ("zemzev", "pdg"):
                    dg = self.fm.diag
                    planned = dg.get("guidance_planned_accel")
                    self.guidance_log.append({
                        "time_s": t, "source": dg.get("guidance_source"),
                        "engine_cutoff_reason": dg.get("land_cutoff_reason"),
                        "reason": dg.get("guidance_failure_reason"),
                        "solver_status": dg.get("guidance_latest_solver_status"),
                        "plan_age_s": dg.get("guidance_plan_age_s"),
                        "planned_acceleration_m_s2": None if planned is None else planned.tolist(),
                        "applied_acceleration_m_s2": dg["guidance_accel"].tolist(),
                        "commanded_thrust_n": dg["guidance_thrust_n"],
                        "delivered_thrust_n": aux_now["thrust"],
                        "engines": cmd.engines, "throttle": cmd.throttle,
                        "capture_weight": dg["guidance_zemzev_weight"],
                        "time_to_go_s": dg["t_go"],
                        "capture_time_s": dg["guidance_capture_time_s"],
                        "saturated": bool(dg["guidance_saturated"]),
                        "guidance_time_s": dg["guidance_time_s"],
                        "guidance_mass_kg": navs["m"],
                        "truth_mass_kg": aux_now["m"],
                        "input_source": "perfect_nav" if self.cfg.perfect_nav else "Project2_filter",
                        "attitude_command_quat": cmd.q_cmd.tolist(),
                        "truth_state_eci": list(x),
                        "estimated_cg_position_enu_m": dg["land_p"].tolist(),
                        "estimated_cg_velocity_enu_m_s": dg["land_v"].tolist(),
                    })
                    if dg.get("contact_prediction") is not None:
                        self.guidance_log[-1]["contact_prediction"] = dg["contact_prediction"]
                    weight = self.fm.diag["guidance_zemzev_weight"]
                    for name, reached in (("landing_start", True), ("blend_start", weight < 1.0),
                                          ("capture_complete", weight <= 0.0)):
                        if reached and name not in self.guidance_rows:
                            self.guidance_rows[name] = self._log_row(t, x, aux_now, cmd)
                for ev in cmd.events:
                    events.append((t, ev))
                    if ev == "separate":
                        # the booster's own centre of mass sits below the
                        # stack's: move the state there (position and the
                        # rotational velocity of that point)
                        xs = self.mm.lookup(x[13], True, self.body.eff.slosh, self.body.gas_mass(x))[2]
                        xb = self.mm.lookup(x[13], False, self.body.eff.slosh, self.body.gas_mass(x))[2]
                        C = quat_to_dcm(x[6:10])
                        d_b = np.array([xb - xs, 0.0, 0.0])
                        _, v_i0, _ = self._imu_point(x, xs)
                        md0 = self._modal(x, 3)
                        th0 = np.zeros(3) if md0 is None else md0[1] * np.array([0.0, -x[23], x[22]])
                        x = list(x)
                        x[0:3] = (np.array(x[0:3]) + C @ d_b).tolist()
                        x[3:6] = (np.array(x[3:6]) + C @ np.cross(x[10:13], d_b)).tolist()
                        self.body.eff.stacked = False
                        self.body.eff.config = "booster"
                        # the stack's bending mode is replaced by the booster's
                        # with the modal coordinates carried across: the IMU
                        # station's velocity and slope change in that instant,
                        # and the IMU feels the change (as it feels the step of
                        # the centre of mass rate at an engine event)
                        _, v_i1, _ = self._imu_point(x, xb)
                        md1 = self._modal(x, 3)
                        th1 = np.zeros(3) if md1 is None else md1[1] * np.array([0.0, -x[23], x[22]])
                        self._sep_jump = (C.T @ (v_i1 - v_i0), th1 - th0)
                        if self.cfg.prop_offset_sep:
                            x[13] = max(x[13] - self.cfg.prop_offset_sep, 0.0)
                    elif ev == "fins":
                        self.body.eff.fins_deployed = True
                    elif ev == "legs":
                        self.legs.deployed = True
                if "end" in cmd.events:
                    outcome = "ascent_complete"
                    break
                if contact_t is not None:
                    cmd.engines, cmd.throttle = "none", 0.0
                self.cluster.command(cmd.engines, cmd.throttle, t)
                self.alloc.rcs_enabled = not self.body.eff.stacked and (self.body.unlimited_rcs or self.body.gas_mass(x) > 0.0)
                row = self.mm_fsw.lookup(max(m_est, 0.0), self.body.eff.stacked, self.body.eff.slosh,
                                         self.body.gas_mass(x))
                xcg_e, I_est = row[2], (row[3], row[4], row[4])
                est = self._air_data_estimate(t, navs, aux_now["levels"])
                m_av = self.alloc.available(est["thrust"], xcg_e, est["qbar"],
                                            est["mach"], self.body.eff.fins_deployed)
                m_aero = self._aero_moment_estimate(est, xcg_e)
                filt = not self.cfg.perfect_nav and self.cfg.notch and self.cfg.flex
                w_ctl, e_filter = navs["w"], None
                if filt:
                    # bending filter: low-pass and notch on the measured
                    # rates (the dominant path at the mode), notch alone on
                    # the attitude error (which carries the mode divided by
                    # w_b tau_att, and whose phase the rigid loop needs)
                    om_b = self.onboard_flex[self.body.eff.stacked].lookup(max(m_est, 0.0))[0]
                    self.notch.wc = self.ctl.schedule(om_b, self.body.eff.stacked)
                    w_ctl = self.notch(navs["w"], om_b)
                    e_filter = lambda e: self.notch_att(e, om_b, lowpass=False)
                M_cmd, self.att_err = self.ctl.moment(navs["q"], w_ctl, cmd.q_cmd, I_est,
                                                      m_av, m_aero, est["thrust"] > 1.0,
                                                      e_filter)
                controller = "baseline"
                mpc = None
                if self.landing_lqr is not None:
                    if self.fm.mode == LANDING:
                        if cmd.engines == "one" and est["thrust"] > 1.0:
                            _, rate_error = transverse_tracking_error(
                                navs["q"], w_ctl, cmd.q_cmd, self._previous_landing_reference, self.n_ctl * dt)
                            controller, mpc = self._landing_transverse_control(
                                M_cmd, rate_error, est["thrust"], xcg_e - self.cluster.x_g, m_aero)
                        self._previous_landing_reference = cmd.q_cmd.copy()
                    else:
                        self._previous_landing_reference = None
                flow = 1.0 if est["u_b"][0] < 0.0 else -1.0
                self.alloc.allocate(M_cmd, est["thrust"], xcg_e, est["qbar"],
                                    est["mach"], self.body.eff.fins_deployed, flow)
                if cfg.record_landing_control and self.fm.mode == LANDING:
                    self._record_landing_control(t, x, aux_now, navs, cmd, w_ctl, M_cmd, I_est[1], controller)
                    if time_mpc_cycles:
                        timed_row = self.landing_control_log[-1]
                        if mpc is not None:
                            allocated = moment_positive_gimbal(self.cluster.gimbal_cmd[0])
                            mpc["allocated_gimbal_pitch_yaw_rad"] = allocated.tolist()
                            if controller == "mpc":
                                mpc["allocation_error_rad"] = float(np.max(np.abs(
                                    allocated - mpc["gimbal_command_pitch_yaw_rad"])))
                            timed_row["mpc"] = mpc
                if aux_now["rho"] > 1e-9:
                    self.wind.step(self.n_ctl * dt, aux_now["h"],
                                   math.sqrt(sum(c * c for c in aux_now["u_b"])))

            # -- first leg contact
            if self.legs.deployed and contact_t is None:
                F, M, touching, _ = self._contact(t, x, 0.0)
                if touching:
                    contact_t = t
                    if self.landing_control_log:
                        self._close_landing_control_interval(t)
                    events.append((t, "contact"))
                    # the touchdown state is scored at the instant of contact
                    if aux is not None:
                        self.contact_row = self._log_row(t, x, aux, cmd)
                    # on the legs the propellant and the structure ride with
                    # the stage: the contact model is rigid-body
                    self.body.eff.slosh = False
                    self.body.eff.flex = False
                    x = list(x)
                    for i in range(14, 26):
                        x[i] = 0.0
                    self.fm._switch(t, TOUCHDOWN)
                    self._set_landing_dynamics(False)
                    self.cluster.command("none", 0.0, t)
                    n_sub = 10

            # -- dynamics over one IMU interval (sub-stepped in contact)
            h_sub = dt / n_sub
            dth = np.zeros(3)
            dv = np.zeros(3)
            for _ in range(n_sub):
                if contact_t is not None:
                    F, M, _, _ = self._contact(t, x, h_sub)
                    self.body.eff.contact_force, self.body.eff.contact_moment = F, M
                self.cluster.step(h_sub, t)
                self.alloc.step_fins(h_sub, t)
                x, (a1, a2, a3, a4) = self.body.step(t, x, h_sub)
                if held and a4["thrust"] > a4["m"] * P("environment.g0"):
                    held = False
                if held:
                    # the mount carries the stack: Earth-fixed, and the IMU
                    # reads the rest specific force and the Earth's rate
                    x = self._pad_state(t + h_sub, x)
                    r_i, _, C_h = self._imu_point(x, a4["xcg"])
                    om_v = np.array([0.0, 0.0, self.earth.omega])
                    f_i = np.cross(om_v, np.cross(om_v, r_i)) - np.array(self.earth.gravity(*r_i))
                    dth += h_sub * (C_h.T @ om_v)
                    dv += h_sub * (C_h.T @ f_i)
                else:
                    g1, g4 = np.array(a1["gyro"]), np.array(a4["gyro"])
                    f1, f4 = np.array(a1["f_imu"]), np.array(a4["f_imu"])
                    gm = 0.5 * (np.array(a2["gyro"]) + np.array(a3["gyro"]))
                    fm = 0.5 * (np.array(a2["f_imu"]) + np.array(a3["f_imu"]))
                    dth += h_sub / 6.0 * (g1 + 4.0 * gm + g4)
                    dv += h_sub / 6.0 * (f1 + 4.0 * fm + f4)
                t += h_sub
            self.rcs_gas = x[26] if self.body.unlimited_rcs else self.rcs_gas_initial - self.body.gas_mass(x)
            # Stage auxiliaries describe the last interval's mean burn for
            # the IMU. Logs and CG-rate correction need the endpoint cutoff.
            aux = self.body.evaluate(t, x, True)[1] if x[13] == 0.0 or self.body.gas_mass(x) == 0.0 else a4
            if self._sep_jump is not None:
                dv += self._sep_jump[0]
                dth += self._sep_jump[1]
                self._sep_jump = None
            # the structure's velocity relative to the centre of mass changes
            # as the drain rate changes (an engine start or cutoff): the IMU
            # feels that as an axial velocity increment
            xd_now = self.mm.xcg_rates(x[13], self.body.eff.stacked, aux["mdot"], self.body.eff.slosh,
                                        self.body.gas_mass(x), aux["rcs_inventory_mdot"])[0]
            dv[0] -= xd_now - self._xd_prev
            self._xd_prev = xd_now
            k += 1
            # -- navigation
            if cfg.navigation:
                self.nav.propagate(*self.imu.measure(dth, dv), dt)
                r_imu, v_imu, C = self._imu_point(x, aux["xcg"], xd_now, aux["mdot"], aux["rcs_inventory_mdot"])
                truth_hist.append((t, r_imu, v_imu, C, np.array(x[10:13])))
            if cfg.navigation and k % self.n_gnss == 0 and self.gnss.available(t):
                t_m = t - self.gnss.latency
                past = min(truth_hist, key=lambda e: abs(e[0] - t_m))
                l_i = past[3] @ self.l_ant
                v_a = past[2] + np.cross(past[3] @ past[4], l_i)
                meas = self.gnss.measure(past[0], past[1] + l_i, v_a, self.n_gnss * dt)
                # the receiver time-tags the fix with the latency the flight
                # software assumes; a true latency that differs is an error
                # the filter does not know
                meas["t"] = t - P("navigation.gnss_latency")
                self._gnss_fault(t, meas)
                self.nav.update_gnss(meas, self.l_ant)
            if cfg.navigation and k % self.n_radar == 0 and self.radar.enabled and \
                    self.fm.mode in (AERO, LANDING, TOUCHDOWN):
                hr, cos_t = self._radar_geometry(t, x, aux["xcg"])
                meas = self.radar.measure(hr, cos_t)
                rf = cfg.faults.get("radar_step")
                if meas is not None and rf and t >= rf[0]:
                    meas["range"] += rf[1]
                if meas is not None:
                    self.nav.update_radar(meas, t, self.fm.target_ecef, self.fm.up_t,
                                          self._deck(t)[0], self.l_rad)

            if k % self.n_log == 0 or (contact_t is not None and k % 2 == 0):
                log.append(self._log_row(t, x, aux, cmd))

            # -- termination
            if contact_t is not None:
                v_rel = np.array(x[3:6]) - np.cross([0, 0, self.earth.omega], x[0:3])
                if self._tilt(t, x) > math.radians(30.0):
                    outcome = "tipped"
                    break
                if np.linalg.norm(v_rel) < 0.05:
                    settle += dt
                    if settle > 0.5:
                        outcome = "landed"
                        break
                else:
                    settle = 0.0
                if t - contact_t > 6.0:
                    # Contact alone does not establish that the stage settled.
                    outcome = "unsettled"
                    break
            elif self.fm.mode not in (ASCENT, MECO) and aux["h"] < -10.0:
                outcome = "crashed"
                break
        if timed_row is not None:
            self._record_control_cycle_wall(timed_row, perf_counter() - cycle_start)
        if aux is not None:
            log.append(self._log_row(t, x, aux, cmd))
        if self.landing_control_log:
            self._close_landing_control_interval(t)
        self.x = x
        return Result(self, log, events, outcome, contact_t)

    def _landing_transverse_control(self, moment, rate_error, thrust, arm, aero):
        actual = self.cluster.engines[0].gimbal
        aero_transverse = np.asarray(aero)[1:]
        diagnostics = None
        if self.landing_mpc is not None:
            state = np.column_stack((self.att_err[1:], rate_error, moment_positive_gimbal(actual)))
            previous = moment_positive_gimbal(self.cluster.gimbal_cmd[0])
            command, diagnostics = self.landing_mpc.command(
                state, previous, aero_transverse / (thrust * arm),
                self.cluster_fsw.gimbal_max, self.cluster_fsw.gimbal_rate)
            if command is not None:
                # The MPC's physical gimbal command already accounts for the predicted aero moment.
                moment[1:] = transverse_moment(command, thrust, arm)
                return "mpc", diagnostics
        command = self.landing_lqr.gimbal_command(self.att_err[1:], rate_error, actual)
        moment[1:] = transverse_moment(command, thrust, arm) - aero_transverse
        return "lqr", diagnostics

    @staticmethod
    def _record_control_cycle_wall(row, elapsed):
        row["control_cycle_wall_s"] = elapsed
        row["non_mpc_cycle_wall_s"] = max(0.0, elapsed - row.get("mpc", {}).get("wall_s", 0.0))

    def _record_landing_control(self, t, x, aux, nav, cmd, w_feedback, moment, inertia_est, controller):
        cluster = self.cluster
        center = cluster.engines[0]
        if self.landing_entry_state is None:
            self.landing_entry_state = {
                "mission_time_s": t, "truth_state": list(x), "estimated_position_eci_m": list(nav["r"]),
                "estimated_velocity_eci_m_s": list(nav["v"]), "estimated_attitude_quat": list(nav["q"]),
                "estimated_body_rate_rad_s": list(nav["w"]), "gimbal_actual_rad": list(center.gimbal),
                "center_engine_level": aux["levels"][0],
            }
        target_axis = quat_to_dcm(cmd.q_cmd)[:, 0]
        truth_rotation = np.asarray(aux["C"])
        truth_axis = truth_rotation[:, 0]
        engine_force = truth_rotation @ aux["engine_force_b"]
        engine_force_norm = np.linalg.norm(engine_force)

        def direction_error(axis):
            return math.atan2(np.linalg.norm(np.cross(target_axis, axis)), target_axis @ axis)

        request = self.alloc.last["center_gimbal_request_rad"]
        command = list(cluster.gimbal_cmd[0])
        self.landing_control_log.append({
            "time_s": t, "landing_elapsed_s": t - self.fm.t_mode, "interval_end_s": None,
            "active_controller": controller,
            "attitude_command_quat": list(cmd.q_cmd), "attitude_estimate_quat": list(nav["q"]),
            "attitude_truth_quat": list(x[6:10]), "body_rate_estimate_rad_s": list(nav["w"]),
            "body_rate_feedback_rad_s": list(w_feedback), "body_rate_truth_rad_s": list(x[10:13]),
            "moment_command_body_nm": list(moment),
            "engines_commanded": cmd.engines, "throttle_commanded": cmd.throttle,
            "center_engine_level": aux["levels"][0], "center_engine_throttle_command": center.cmd,
            "main_propellant_kg": x[13],
            "truth_transverse_inertia_kg_m2": aux["nominal_transverse_inertia"] * self.body.eff.transverse_inertia_scale,
            "estimated_transverse_inertia_kg_m2": inertia_est,
            "reference_axis_eci": target_axis.tolist(), "body_axis_eci": truth_axis.tolist(),
            "engine_force_eci_n": engine_force.tolist(),
            "body_axis_error_rad": direction_error(truth_axis),
            "thrust_direction_error_rad": direction_error(engine_force / engine_force_norm)
            if engine_force_norm > 0.0 else None,
            "gimbal_request_rad": list(request), "gimbal_command_rad": command,
            "gimbal_actual_rad": list(center.gimbal),
            "gimbal_angle_limit_rad": cluster.gimbal_max, "gimbal_rate_limit_rad_s": cluster.gimbal_rate,
            "onboard_gimbal_rate_limit_rad_s": self.cluster_fsw.gimbal_rate,
            "gimbal_servo_tau_s": cluster.tau_gimbal,
            "gimbal_angle_limited": [bool(raw != limited) for raw, limited in zip(request, command)],
        })

    def _close_landing_control_interval(self, end_s):
        row = self.landing_control_log[-1]
        if row["interval_end_s"] is not None:
            return
        duration = end_s - row["time_s"]
        # A held command can start on the rate limit and then enter the exponential lag.
        ramp_times = [Cluster.rate_limit_exit_time(command - actual, row["gimbal_servo_tau_s"],
                                                   row["gimbal_rate_limit_rad_s"])
                      for command, actual in zip(row["gimbal_command_rad"], row["gimbal_actual_rad"])]
        row["interval_end_s"] = end_s
        row["gimbal_rate_limited_s"] = [float(max(0.0, min(duration, ramp))) for ramp in ramp_times]
        row["gimbal_rate_limited"] = [seconds > 0.0 for seconds in row["gimbal_rate_limited_s"]]

    def _nav_errors(self, t, x, aux, r_imu, v_imu):
        """Estimate minus truth of the IMU position, velocity and sensor-frame
        attitude in local east-north-up, the filter's 1-sigma in the same
        axes, and the normalised estimation error squared of those nine."""
        nav = self.nav
        A = E.enu_axes(aux["lat"], aux["lon"]) @ self.earth.eci_to_ecef(t)
        q_true = np.array(x[6:10])
        md = self._modal(x, 3)
        if md is not None:          # the sensor axes turn with the local slope
            q_true = quat_mul(q_true, quat_exp(np.array([0.0, -md[1] * x[23], md[1] * x[22]])))
        dq = quat_mul(q_true, np.array([nav.q[0], -nav.q[1], -nav.q[2], -nav.q[3]]))
        phi = 2.0 * dq[1:] * (1.0 if dq[0] >= 0.0 else -1.0)      # C_true = (I + [phi x]) C_est
        e = np.concatenate([r_imu - nav.r, v_imu - nav.v, phi])  # truth minus estimate (ECI)
        P9 = nav.Pm[0:9, 0:9]
        try:
            nees = float(e @ np.linalg.solve(P9, e))
        except np.linalg.LinAlgError:
            nees = float("nan")
        Ab = np.zeros((9, 9))
        for k in range(3):
            Ab[3 * k:3 * k + 3, 3 * k:3 * k + 3] = A
        sig = np.sqrt(np.maximum(np.diag(Ab @ P9 @ Ab.T), 0.0))
        return (-(Ab @ e)).tolist(), sig.tolist(), nees

    def _log_row(self, t, x, aux, cmd):
        nav = self.nav
        xd = self.mm.xcg_rates(x[13], self.body.eff.stacked, aux["mdot"], self.body.eff.slosh,
                               self.body.gas_mass(x), aux["rcs_inventory_mdot"])[0]
        r_imu, v_imu, _ = self._imu_point(x, aux["xcg"], xd, aux["mdot"], aux["rcs_inventory_mdot"])
        err, sig, nees = self._nav_errors(t, x, aux, r_imu, v_imu)
        cl = self.cluster
        return {
            "t": t, "mode": self.fm.mode, "x": list(x), "h": aux["h"], "lat": aux["lat"],
            "lon": aux["lon"], "mach": aux["mach"], "qbar": aux["qbar"], "alpha": aux["alpha"],
            "thrust": aux["thrust"], "throttle": cmd.throttle if cmd else 0.0, "m": aux["m"],
            "xcg": aux["xcg"], "f_b": list(aux["f_b"]),
            "gimbal": [list(e.gimbal) for e in cl.engines],
            "levels": list(aux["levels"]), "fins": list(self.alloc.fin_pos),
            "rcs": list(aux["rcs"]), "rcs_gas_remaining": aux["rcs_gas_remaining"],
            "rcs_thrust_n": list(aux["rcs_thrust_n"]),
            "rcs_mdot": aux["rcs_mdot"], "r_imu": r_imu.tolist(), "v_imu": v_imu.tolist(),
            "nav_r": nav.r.tolist(), "nav_v": nav.v.tolist(), "nav_q": nav.q.tolist(),
            "nav_sig": nav.sigma().tolist(), "nav_ba": nav.ba.tolist(), "nav_bg": nav.bg.tolist(),
            "nav_sa": nav.sa.tolist(), "nav_sg": nav.sg.tolist(), "nav_rb": nav.rb,
            "ba": self.imu.bias_a.tolist(), "bg": self.imu.bias_g.tolist(),
            "sa": np.diag(self.imu.Sa).tolist(), "sg": np.diag(self.imu.Sg).tolist(),
            "miss": list(self.fm.diag.get("miss", (np.nan, np.nan))),
            "tilt_cmd": self.fm.diag.get("tilt", 0.0), "legs": list(self.legs.stroke),
            "leg_peak": list(self.legs.peak), "wdot": list(aux["wdot"]), "M_b": list(aux["M_b"]),
            "att_err": list(self.att_err), "gyro": list(aux["gyro"]),
            "land_p": list(self.fm.diag.get("land_p", (np.nan,) * 3)),
            "land_v": list(self.fm.diag.get("land_v", (np.nan,) * 3)),
            "guidance_state_time_s": self.fm.diag.get("guidance_state_time_s", np.nan),
            "guidance_input": self.fm.diag.get("guidance_input"),
            "nav_err": err, "nav_sig9": sig, "nees": nees,
            "tilt": math.degrees(self._tilt(t, x)) if self.fm.target_ecef is not None else 0.0,
            "slosh": list(x[14:22]), "eta": list(x[22:26]), "u_b": list(aux["u_b"]),
            "nav_w": nav.body_rate().tolist(), "w_imu": list(aux["gyro"]),
            "guidance_active": float(self.fm.mode == LANDING),
            "guidance_t_go": self.fm.diag.get("t_go", np.nan),
            "guidance_zemzev_weight": self.fm.diag.get("guidance_zemzev_weight", np.nan),
            "guidance_saturated": float(self.fm.diag.get("guidance_saturated", False)),
            "guidance_time_s": self.fm.diag.get("guidance_time_s", np.nan),
            "guidance_thrust_n": self.fm.diag.get("guidance_thrust_n", np.nan),
            "guidance_zem": list(self.fm.diag.get("guidance_zem", [np.nan] * 3)),
            "guidance_zev": list(self.fm.diag.get("guidance_zev", [np.nan] * 3)),
            "guidance_accel_raw": list(self.fm.diag.get("guidance_accel_raw", [np.nan] * 3)),
            "guidance_accel_limited": list(self.fm.diag.get("guidance_accel_limited", [np.nan] * 3)),
            "guidance_accel": list(self.fm.diag.get("guidance_accel", [np.nan] * 3)),
        }


class Result:
    """Logged run, with arrays for the common channels."""

    SCALARS = ("t", "h", "mach", "qbar", "alpha", "thrust", "throttle", "m", "xcg",
               "tilt_cmd", "nav_rb", "lat", "lon", "nees", "tilt", "rcs_gas_remaining", "rcs_mdot",
               "guidance_active", "guidance_t_go", "guidance_zemzev_weight", "guidance_saturated", "guidance_time_s",
               "guidance_thrust_n")
    VECTORS = ("x", "f_b", "fins", "rcs", "r_imu", "v_imu", "nav_r", "nav_v", "nav_q",
               "nav_sig", "nav_ba", "nav_bg", "ba", "bg", "nav_sa", "nav_sg", "sa", "sg",
               "miss", "levels", "legs", "leg_peak", "wdot", "M_b", "att_err", "gyro", "gimbal",
               "land_p", "land_v", "nav_err", "nav_sig9", "slosh", "eta", "u_b", "nav_w", "w_imu",
               "rcs_thrust_n", "guidance_zem", "guidance_zev", "guidance_accel_raw",
               "guidance_accel_limited", "guidance_accel")

    def __init__(self, sim, log, events, outcome, contact_t):
        self.sim = sim
        self.mission = sim.mission
        self.events = events
        self.outcome = outcome
        self.contact_t = contact_t
        self.fm_events = list(sim.fm.events)
        self.nis = list(sim.nav.log_nis)
        self.rejected = sim.nav.rejected
        self.rescues = list(sim.nav.rescues)
        self.contact_row = sim.contact_row
        self.guidance_rows = sim.guidance_rows
        self.guidance_log = sim.guidance_log
        self.landing_control_log = sim.landing_control_log
        self.landing_entry_state = sim.landing_entry_state
        self.align_log = sim.align_log
        self.rcs_gas = sim.rcs_gas
        for k in self.SCALARS:
            setattr(self, k, np.array([r[k] for r in log], float))
        for k in self.VECTORS:
            setattr(self, k, np.array([r[k] for r in log], float))
        self.mode = [r["mode"] for r in log]

    def _enu(self, t, vec_i, origin=None):
        """ECI vector (or point, with origin) in the landing target's ENU."""
        sim = self.sim
        R = sim.earth.eci_to_ecef(t)
        v = R @ np.asarray(vec_i)
        if origin is not None:
            v = v - origin
        return sim.fm.target_enu @ v

    def summary(self):
        """Scalar results of the run (touchdown state, loads, navigation)."""
        sim = self.sim
        om = np.array([0.0, 0.0, sim.earth.omega])
        out = {"outcome": self.outcome, "t_end": float(self.t[-1]),
               "guidance": sim.cfg.guidance,
               "max_q": float(self.qbar.max()),
               "rcs_layout": sim.rcs.layout_name,
               "rcs_gas": float(self.rcs_gas),
               "rcs_supply": "unlimited" if sim.body.unlimited_rcs else "finite",
               "rcs_gas_initial": None if sim.body.unlimited_rcs else sim.rcs_gas_initial,
               "rcs_gas_remaining": None if sim.body.unlimited_rcs else sim.body.gas_mass(sim.x)}
        asc = np.array([m in ("ascent", "meco") for m in self.mode])
        a = np.where(self.alpha > 90.0, 180.0 - self.alpha, self.alpha)
        out["max_qalpha_ascent"] = float(np.max(self.qbar[asc] * a[asc])) if asc.any() else 0.0
        out["max_axial_g"] = float(np.max(np.abs(self.f_b[:, 0])) / 9.80665)
        i_meco = next((i for i, m in enumerate(self.mode) if m != "ascent"), None)
        if i_meco is not None:
            x = self.x[i_meco]
            out["meco_h"] = float(self.h[i_meco])
            out["meco_v"] = float(np.linalg.norm(np.array(x[3:6]) - np.cross(om, x[0:3])))
            out["meco_mp"] = float(x[13])
        if self.contact_t is None:
            out["landing"] = self.outcome
            return out
        row = self.contact_row
        if row is None:          # (no step had been taken yet)
            i = max(int(np.searchsorted(self.t, self.contact_t)) - 1, 0)
            row = {k: getattr(self, k)[i] for k in ("t", "x", "xcg", "nav_r", "r_imu", "nav_v", "v_imu")}
        t, x = row["t"], np.asarray(row["x"])
        C = F_quat_to_dcm(x[6:10])
        base = np.array(x[0:3]) - C[:, 0] * (row["xcg"] - P("legs.pad_station"))
        p = self._enu(t, base, sim.fm.target_ecef)
        v_e = sim.earth.eci_to_ecef(t) @ (np.array(x[3:6]) - np.cross(om, x[0:3]))
        v = sim.fm.target_enu @ v_e
        xb = sim.fm.target_enu @ (sim.earth.eci_to_ecef(t) @ C[:, 0])
        deck_height, deck_speed = sim._deck(t)
        out.update({
            "pad_center_enu_m": [float(p[0]), float(p[1]), float(p[2] - deck_height)],
            "cg_velocity_deck_enu_m_s": [float(v[0]), float(v[1]), float(v[2] - deck_speed)],
            "miss": float(math.hypot(p[0], p[1])), "miss_e": float(p[0]), "miss_n": float(p[1]),
            "v_sink": float(-v[2]), "v_lat": float(math.hypot(v[0], v[1])),
            "tilt_deg": float(math.degrees(math.acos(max(-1.0, min(1.0, xb[2]))))),
            "rate_deg": float(math.degrees(np.linalg.norm(x[10:13]))),
            "mp_td": float(x[13]),
            "stroke_max": float(np.max(self.legs[-1])), "leg_load_max": float(np.max(self.leg_peak[-1])),
        })
        # the touchdown verdict: legs bottomed (the crush cores used up, the
        # rest goes into the tank structure) or beyond twice their energy is a
        # failed landing even if the stage ends upright
        bottomed = out["stroke_max"] >= P("legs.crush_stroke") - 1e-3
        out["leg_capacity"] = sim.legs_capacity(sim.body.mass(float(x[13]), sim.body.gas_mass(x)))
        off_deck = self.mission.profile == "asds" and \
            out["miss"] + P("legs.pad_radius") > P("mission.deck_halfwidth")
        if self.outcome == "landed":
            out["landing"] = "off deck" if off_deck else \
                ("crash" if out["v_sink"] > 2.0 * out["leg_capacity"] else ("hard" if bottomed else "nominal"))
        else:
            out["landing"] = self.outcome
        dr = self._enu(t, np.asarray(row["nav_r"]) - np.asarray(row["r_imu"]))
        dv = self._enu(t, np.asarray(row["nav_v"]) - np.asarray(row["v_imu"]))
        out.update({"nav_pos_h": float(math.hypot(dr[0], dr[1])), "nav_pos_v": float(dr[2]),
                    "nav_vel_h": float(math.hypot(dv[0], dv[1])), "nav_vel_v": float(dv[2])})
        return out

    def event_time(self, name):
        for t, a, b in self.fm_events:
            if b == name:
                return t
        for t, e in self.events:
            if e == name:
                return t
        return None
