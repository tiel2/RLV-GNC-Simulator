"""Navigation: strapdown inertial mechanisation and an error-state Kalman filter.

Mechanisation (ECI, at the IMU point, every IMU interval)
    q   <- q (x) exp(dtheta_c),          dtheta_c = (dtheta_m - b_g dt) / (1 + s_g)
    v   <- v + C(q_mid) dv_c + g(r_mid) dt,   dv_c = (dv_m - b_a dt) / (1 + s_a)
    r   <- r + (v_old + v_new) dt / 2

Error state (truth minus estimate), 26 estimated elements and 12 considered
    e_r(3) e_v(3) phi(3) e_ba(3) e_bg(3) e_sa(3) e_sg(3) e_rb(1) e_gc(3) e_rs(1)
    | e_Ma(6) e_Mg(6)
    phi is the small rotation from the estimated to the true body attitude in
    inertial axes, C_true = (I + [phi x]) C_est; e_sa, e_sg are the diagonal
    scale-factor errors; e_rb is the radar-altimeter bias; e_gc is the
    slowly varying GNSS position error (Gauss-Markov, ECEF), carried as a
    state because treating it as white noise makes the filter average it
    away and grow overconfident; e_rs is the radar altimeter's scale-factor
    error, which at kilometres of range dwarfs its bias. e_Ma, e_Mg are the
    six off-diagonal misalignment and non-orthogonality elements of the
    accelerometer and gyro triads: Schmidt "consider" states, whose
    uncertainty is carried in P and propagated through the specific force and
    the rate, but whose gain is zero (they are never estimated or fed back).

    e_r'  = e_v
    e_v'  = G e_r - [f_i x] phi - C (e_ba + D(f_b) e_sa + dM_a f_b) - C n_a
    phi'  = -C (e_bg + D(w_b) e_sg + dM_g w_b) - C n_g
    e_b'  = w_b,   e_s' = 0,   e_rb' = 0,   e_gc' = -e_gc / tau_g + w_g,  e_M' = 0

    The bias is the IMU's turn-on bias (a random constant, its prior the
    turn-on sigma) plus the in-run instability, a Gauss-Markov process that
    starts at zero; over a flight much shorter than its correlation time tau
    that grows as a random walk of density 2 sigma_in^2 / tau, which is what
    w_b carries. The GNSS slow error has the receiver's anisotropy: its
    covariance is that of the local east, north and up components rotated
    into ECEF at the current position.

    The covariance is propagated at 50 Hz with Phi = I + F dt + (F dt)^2 / 2
    and Q_d = (Phi Q Phi^T + Q) dt / 2. The process noise carries the random
    walks and the bias drifts only: the misalignment, once covered as noise
    over a correlation time, made the velocity pessimistic under thrust and
    the attitude optimistic under sustained drag, and is now a consider state.
    After each update the estimated error is fed back into the mechanisation
    and reset to zero (closed-loop, "feedback" form).

Measurements
    GNSS antenna position and velocity (ECEF), latency compensated against a
    stored history of the mechanisation; radar-altimeter height of the
    antenna above the landing plane; on the pad, one surveyed-position fix
    and zero-velocity updates. Every update is gated on its normalised
    innovation (chi-square, 99.99 percent). A sensor whose fixes have all
    been rejected for longer than the rescue time means the filter, not the
    sensor, has lost consistency: the covariance of position, velocity and
    attitude is then scaled up until the latest innovation would sit at a
    quarter of the gate, and the next fix is taken.
"""
import math
from collections import deque

import numpy as np
from scipy.stats import chi2

from . import earth as E
from .frames import quat_exp, quat_mul, quat_normalize, quat_to_dcm
from .params import P

N = 38
IR, IV, IA, IBA, IBG, ISA, ISG, IRB, IGC, IRS = 0, 3, 6, 9, 12, 15, 18, 21, 22, 25
IMA, IMG = 26, 32                       # misalignment consider states (accelerometer, gyro)
N_EST = 26                              # states the filter estimates
# the off-diagonal elements (i, j) of the misalignment matrices M_a, M_g
PAIRS = ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))


def skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


class Navigator:
    def __init__(self, earth, r0, v0, q0, grade=1.0, lever_imu=None):
        self.earth = earth
        self.r = np.array(r0, float)
        self.v = np.array(v0, float)
        self.q = np.array(q0, float)
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        self.sa = np.zeros(3)
        self.sg = np.zeros(3)
        self.rb = 0.0
        self.gc = np.zeros(3)                 # GNSS correlated error estimate (ECEF)
        self.rs = 0.0                         # radar altimeter scale-factor estimate
        g0 = P("environment.g0")
        k = grade
        self.vrw = k * P("navigation.accel_vrw") / 60.0
        self.arw = k * math.radians(P("navigation.gyro_arw")) / 60.0
        self.tau_b = P("navigation.bias_correlation_time")
        self.q_ba = 2.0 * (k * P("navigation.accel_bias_instability") * g0) ** 2 / self.tau_b
        self.q_bg = 2.0 * (k * math.radians(P("navigation.gyro_bias_instability") / 3600.0)) ** 2 / self.tau_b
        # the misalignment and non-orthogonality of the axes (the six
        # off-diagonal elements of M_a and M_g) are consider states: their
        # uncertainty is propagated into P through the specific force and the
        # rate, but they are never estimated (a Schmidt-Kalman filter)
        self.mis = k * P("navigation.imu_misalignment")
        sig = np.zeros(N)
        sig[IR:IR + 3] = P("navigation.init_pos_sigma")
        sig[IV:IV + 3] = P("navigation.init_vel_sigma")
        sig[IA:IA + 2] = math.radians(P("navigation.init_tilt_sigma"))
        sig[IA + 2] = math.radians(P("navigation.init_azimuth_sigma"))
        sig[IBA:IBA + 3] = k * P("navigation.accel_bias") * g0
        sig[IBG:IBG + 3] = k * math.radians(P("navigation.gyro_bias") / 3600.0)
        sig[ISA:ISA + 3] = k * P("navigation.accel_scale_factor")
        sig[ISG:ISG + 3] = k * P("navigation.gyro_scale_factor")
        sig[IRB] = P("navigation.radar_alt_bias")
        s_c = P("navigation.gnss_corr_sigma")
        self.var_gc_enu = np.array([s_c, s_c, s_c * P("navigation.gnss_vert_factor")]) ** 2
        self.tau_gc = P("navigation.gnss_corr_time")
        sig[IRS] = P("navigation.radar_alt_scale")
        sig[IMA:IMA + 12] = self.mis
        self.Pm = np.diag(sig ** 2)
        self.t = 0.0
        self._gc_t = None
        self.Pm[IGC:IGC + 3, IGC:IGC + 3] = self._gc_cov()
        # the azimuth prior is about the local vertical, not the ECI z axis
        self._rotate_attitude_prior()
        p = P("navigation.gate_probability")
        self.gate = {n: float(chi2.ppf(p, n)) for n in (1, 3, 6)}
        self.t_rescue = P("navigation.rescue_time")
        self._streak = {}
        self.rescues = []
        self.cov_dt = 1.0 / P("navigation.cov_rate")
        self._acc_dt = 0.0
        self._f_b = np.zeros(3)
        self._w_b = np.zeros(3)
        self.history = deque(maxlen=64)
        self.log_nis = []
        self.rejected = 0

    def _gc_cov(self):
        """Stationary covariance of the GNSS slow error in ECEF: the
        receiver's east, north and up variances at the current position,
        refreshed every 10 s."""
        if self._gc_t is None or abs(self.t - self._gc_t) > 10.0:
            r_e = self.earth.eci_to_ecef(self.t) @ self.r
            lat, lon, _ = E.ecef_to_geodetic(*r_e)
            A = E.enu_axes(lat, lon)
            self._gc = A.T @ np.diag(self.var_gc_enu) @ A
            self._gc_t = self.t
        return self._gc

    def _rotate_attitude_prior(self):
        u = self.r / np.linalg.norm(self.r)
        e = np.cross([0.0, 0.0, 1.0], u)
        e /= np.linalg.norm(e)
        n = np.cross(u, e)
        Rl = np.column_stack([e, n, u])          # local ENU -> ECI at t = 0
        blk = self.Pm[IA:IA + 3, IA:IA + 3].copy()
        self.Pm[IA:IA + 3, IA:IA + 3] = Rl @ blk @ Rl.T

    # -- mechanisation --------------------------------------------------------------
    def propagate(self, dtheta_m, dv_m, dt):
        dth = (np.asarray(dtheta_m) - self.bg * dt) / (1.0 + self.sg)
        dvc = (np.asarray(dv_m) - self.ba * dt) / (1.0 + self.sa)
        q_new = quat_normalize(quat_mul(self.q, quat_exp(dth)))
        # midpoint attitude by half the increment (averaging q and q_new
        # fails when the normalisation flips the sign of q_new)
        q_mid = quat_normalize(quat_mul(self.q, quat_exp(0.5 * dth)))
        C = quat_to_dcm(q_mid)
        r_mid = self.r + 0.5 * self.v * dt
        g = np.array(self.earth.gravity(*r_mid))
        v_new = self.v + C @ dvc + g * dt
        self.r = self.r + 0.5 * (self.v + v_new) * dt
        self.v = v_new
        self.q = q_new
        self.t += dt
        self._f_b = dvc / dt
        self._w_b = dth / dt
        self.history.append((self.t, self.r.copy(), self.v.copy(), self.q.copy(), self._w_b.copy()))
        self._acc_dt += dt
        if self._acc_dt >= self.cov_dt - 1e-9:
            self._propagate_cov(self._acc_dt)
            self._acc_dt = 0.0

    def F_matrix(self):
        """Continuous-time error dynamics at the current estimate."""
        C = quat_to_dcm(self.q)
        f_i = C @ self._f_b
        F = np.zeros((N, N))
        F[IR:IR + 3, IV:IV + 3] = np.eye(3)
        F[IV:IV + 3, IR:IR + 3] = self.earth.gravity_gradient(self.r)
        F[IV:IV + 3, IA:IA + 3] = -skew(f_i)
        F[IV:IV + 3, IBA:IBA + 3] = -C
        F[IV:IV + 3, ISA:ISA + 3] = -C @ np.diag(self._f_b)
        F[IA:IA + 3, IBG:IBG + 3] = -C
        F[IA:IA + 3, ISG:ISG + 3] = -C @ np.diag(self._w_b)
        F[IGC:IGC + 3, IGC:IGC + 3] = -np.eye(3) / self.tau_gc
        # misalignment: e_v' = -C dM_a f_b, phi' = -C dM_g w_b
        for k, (i, j) in enumerate(PAIRS):
            F[IV:IV + 3, IMA + k] = -C[:, i] * self._f_b[j]
            F[IA:IA + 3, IMG + k] = -C[:, i] * self._w_b[j]
        return F

    def Q_matrix(self):
        """Process-noise spectral density at the current specific force and rate."""
        Q = np.zeros((N, N))
        Q[IV:IV + 3, IV:IV + 3] = np.eye(3) * self.vrw ** 2
        Q[IA:IA + 3, IA:IA + 3] = np.eye(3) * self.arw ** 2
        Q[IBA:IBA + 3, IBA:IBA + 3] = np.eye(3) * self.q_ba
        Q[IBG:IBG + 3, IBG:IBG + 3] = np.eye(3) * self.q_bg
        Q[IGC:IGC + 3, IGC:IGC + 3] = 2.0 * self._gc_cov() / self.tau_gc
        return Q

    def _propagate_cov(self, dt):
        Fd = self.F_matrix() * dt
        Phi = np.eye(N) + Fd + 0.5 * Fd @ Fd
        Q = self.Q_matrix()
        self.Pm = Phi @ self.Pm @ Phi.T + 0.5 * (Phi @ Q @ Phi.T + Q) * dt
        self.Pm = 0.5 * (self.Pm + self.Pm.T)

    # -- updates -----------------------------------------------------------------
    def _update(self, y, H, R, kind):
        S = H @ self.Pm @ H.T + R
        Si = np.linalg.inv(S)
        nis = float(y @ Si @ y)
        self.log_nis.append((self.t, kind, nis, len(y)))
        gate = self.gate[len(y)]
        if nis > gate:
            self.rejected += 1
            t0 = self._streak.setdefault(kind, self.t)
            if self.t - t0 >= self.t_rescue:
                self._rescue(nis / (0.25 * gate))
                self.rescues.append((self.t, kind, nis))
                del self._streak[kind]
            return False
        self._streak.pop(kind, None)
        K = self.Pm @ H.T @ Si
        K[N_EST:] = 0.0                 # consider states: never updated (Joseph keeps P right)
        e = K @ y
        IKH = np.eye(N) - K @ H
        self.Pm = IKH @ self.Pm @ IKH.T + K @ R @ K.T
        self._feedback(e)
        return True

    def _rescue(self, lam):
        """Scale the position, velocity and attitude covariance (and their
        correlations) by lam, keeping it positive definite: P <- D P D."""
        d = np.ones(N)
        d[IR:IA + 3] = math.sqrt(max(lam, 1.0))
        self.Pm = self.Pm * np.outer(d, d)

    def _feedback(self, e):
        self.r += e[IR:IR + 3]
        self.v += e[IV:IV + 3]
        phi = e[IA:IA + 3]
        self.q = quat_normalize(quat_mul(quat_exp(phi), self.q))
        self.ba += e[IBA:IBA + 3]
        self.bg += e[IBG:IBG + 3]
        self.sa += e[ISA:ISA + 3]
        self.sg += e[ISG:ISG + 3]
        self.rb += e[IRB]
        self.gc += e[IGC:IGC + 3]
        self.rs += e[IRS]
        # the history the latency compensation uses moves with the estimate
        dq = quat_exp(phi)
        self.history = deque(((t, r + e[IR:IR + 3], v + e[IV:IV + 3], quat_mul(dq, q), w)
                              for t, r, v, q, w in self.history), maxlen=self.history.maxlen)

    def _past(self, t_meas):
        best = None
        for item in reversed(self.history):
            if item[0] <= t_meas + 1e-9:
                best = item
                break
        return best if best is not None else (self.t, self.r, self.v, self.q, self._w_b)

    def update_gnss(self, meas, lever_ant):
        """GNSS antenna position and velocity, ECEF, time-tagged in the past."""
        return self._update(*self.gnss_model(meas, lever_ant), "gnss")

    def gnss_model(self, meas, lever_ant):
        """Innovation, Jacobian and noise of a GNSS fix."""
        t_m, r_m, v_m, q_m, w_m = self._past(meas["t"])
        R = self.earth.eci_to_ecef(t_m)
        C = quat_to_dcm(q_m)
        l_i = C @ lever_ant
        w_i = C @ w_m                   # the rate at the fix's epoch
        om = np.array([0.0, 0.0, self.earth.omega])
        r_ant = r_m + l_i
        v_ant = v_m + np.cross(w_i, l_i)
        z_r = R @ r_ant
        z_v = R @ (v_ant - np.cross(om, r_ant))
        y = np.concatenate([meas["r"] - z_r - self.gc, meas["v"] - z_v])
        H = np.zeros((6, N))
        H[0:3, IR:IR + 3] = R
        H[0:3, IGC:IGC + 3] = np.eye(3)
        H[0:3, IA:IA + 3] = -R @ skew(l_i)
        H[3:6, IR:IR + 3] = -R @ skew(om)
        H[3:6, IV:IV + 3] = R
        H[3:6, IA:IA + 3] = -R @ skew(np.cross(w_i, l_i)) + R @ skew(om) @ skew(l_i)
        H[3:6, IBG:IBG + 3] = R @ skew(l_i) @ C
        H[3:6, ISG:ISG + 3] = R @ skew(l_i) @ C @ np.diag(w_m)
        for k, (i, j) in enumerate(PAIRS):
            H[3:6, IMG + k] = R @ skew(l_i) @ C[:, i] * w_m[j]
        Rm = np.zeros((6, 6))
        Rm[0:3, 0:3] = meas["R_pos"]
        Rm[3:6, 3:6] = meas["R_vel"]
        return y, H, Rm

    def update_radar(self, meas, t, site_ecef, up_ecef, deck_height, lever_radar):
        """Height of the radar antenna above the landing plane (leading-edge
        range); the attitude enters only through the lever arm."""
        return self._update(*self.radar_model(meas, t, site_ecef, up_ecef, deck_height, lever_radar), "radar")

    def radar_model(self, meas, t, site_ecef, up_ecef, deck_height, lever_radar):
        """Innovation, Jacobian and noise of a radar-altimeter range."""
        def h_of(r, q, rb):
            C = quat_to_dcm(q)
            p_e = self.earth.eci_to_ecef(t) @ (r + C @ lever_radar)
            hgt = float((p_e - site_ecef) @ up_ecef) - deck_height
            return hgt * (1.0 + self.rs) + rb
        z0 = h_of(self.r, self.q, self.rb)
        H = np.zeros((1, N))
        eps = 1e-3
        for k in range(3):
            d = np.zeros(3)
            d[k] = 1.0
            H[0, IR + k] = (h_of(self.r + d, self.q, self.rb) - z0)
            H[0, IA + k] = (h_of(self.r, quat_normalize(quat_mul(quat_exp(d * eps), self.q)), self.rb) - z0) / eps
        H[0, IRB] = 1.0
        H[0, IRS] = (z0 - self.rb) / (1.0 + self.rs)
        y = np.array([meas["range"] - z0])
        return y, H, np.array([[meas["sigma"] ** 2]])

    def update_survey(self, r_ecef, t, sigma):
        """Pad alignment: the surveyed IMU position (ECEF), taken once."""
        R = self.earth.eci_to_ecef(t)
        y = r_ecef - R @ self.r
        H = np.zeros((3, N))
        H[0:3, IR:IR + 3] = R
        return self._update(y, H, np.eye(3) * sigma ** 2, "survey")

    def update_zupt(self, t, sigma):
        """Pad alignment: zero velocity relative to the Earth."""
        R = self.earth.eci_to_ecef(t)
        om = np.array([0.0, 0.0, self.earth.omega])
        y = -R @ (self.v - np.cross(om, self.r))
        H = np.zeros((3, N))
        H[0:3, IR:IR + 3] = -R @ skew(om)
        H[0:3, IV:IV + 3] = R
        return self._update(y, H, np.eye(3) * sigma ** 2, "zupt")

    # -- outputs -------------------------------------------------------------------
    def sigma(self):
        return np.sqrt(np.diag(self.Pm))

    def body_rate(self):
        return self._w_b.copy()

    def point(self, lever_b):
        """Position and velocity of a body point at lever_b from the IMU."""
        C = quat_to_dcm(self.q)
        l = C @ lever_b
        w = C @ self._w_b
        return self.r + l, self.v + np.cross(w, l)
