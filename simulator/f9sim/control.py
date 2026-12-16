"""Baseline attitude control and control allocation (a reference for Project 4).

Attitude loop (cascade, per body axis)
    rate command  w_c = -e / tau_att, limited by the slew rate and by the rate
                  the vehicle can still stop from, sqrt(2 a_max |e|)
    moment        M = I (w_c - w) / tau_rate - M_aero_est
    The aerodynamic moment the on-board model predicts is fed forward, so the
    loop does not have to fight the ascent stack's static instability alone.

Allocation, in priority order
    TVC     common pitch/yaw gimbal of the burning engines; roll from
            differential tangential gimbal of the burning outer engines
    fins    four grid fins, minimum-norm solution of the 3x4 effectiveness map
            (each fin's normal force on its own tangential direction)
    RCS     whatever is left, within its per-axis limit
"""
import math

import numpy as np

from .frames import quat_conj, quat_mul
from .params import P


def attitude_error(q, q_cmd):
    """Rotation vector (body axes) taking the commanded attitude to the actual."""
    qe = quat_mul(quat_conj(q_cmd), q)
    s = 1.0 if qe[0] >= 0.0 else -1.0
    v = s * np.asarray(qe[1:])
    sn = np.linalg.norm(v)
    if sn < 1e-12:
        return np.zeros(3)
    ang = 2.0 * math.atan2(sn, s * qe[0])
    return v / sn * ang


class BendingFilter:
    """Gain stabilisation of the first bending mode on the pitch and yaw
    feedback moment: a second-order low-pass followed by a notch scheduled on
    the first bending frequency from the on-board structural model.

    Why it is needed: the IMU sits near the top of the stage where the first
    mode's slope is large and of the sign that, through the rate feedback and
    the gimbal at the base, turns the control into negative modal damping
    (about -4 1/s against the structure's 2 zeta w ~ 0.1 1/s at liftoff).
    The loop must therefore be attenuated by more than 30 dB at the mode,
    which neither filter achieves alone:

        notch     (s^2 + 2 z_z w_b s + w_b^2) / (s^2 + 2 z_p w_b s + w_b^2)
        low-pass  w_c^2 / (s^2 + 2 zeta_c w_c s + w_c^2)

    both discretised by the bilinear transform (prewarped) at the control
    rate."""

    def __init__(self, dt, w_c, depth=0.05, width=0.5, zeta_c=0.7):
        self.dt = dt
        self.zz, self.zp = depth, width
        self.wc, self.zc = w_c, zeta_c
        self.n = [np.zeros(2) for _ in range(4)]       # notch x1 x2 y1 y2
        self.l = [np.zeros(2) for _ in range(4)]       # low-pass x1 x2 y1 y2

    def _biquad(self, st, u, num, den):
        x1, x2, y1, y2 = st
        y = num[0] * u + num[1] * x1 + num[2] * x2 - den[1] * y1 - den[2] * y2
        st[1], st[0] = x1, u
        st[3], st[2] = y1, y
        return y

    def _tustin(self, b, a, w0):
        """Discretise (b0 s^2 + b1 s + b2)/(s^2 + a1 s + a2), prewarped at w0."""
        k = w0 / math.tan(w0 * self.dt / 2.0)
        a0 = k * k + a[0] * k + a[1]
        num = ((b[0] * k * k + b[1] * k + b[2]) / a0, (2.0 * b[2] - 2.0 * b[0] * k * k) / a0,
               (b[0] * k * k - b[1] * k + b[2]) / a0)
        den = (1.0, (2.0 * a[1] - 2.0 * k * k) / a0, (k * k - a[0] * k + a[1]) / a0)
        return num, den

    def __call__(self, signal, omega_b, lowpass=True):
        w = np.asarray(signal, float)
        u = w[1:]
        y = u
        if lowpass:
            wc = self.wc
            num, den = self._tustin((0.0, 0.0, wc * wc), (2.0 * self.zc * wc, wc * wc), wc)
            y = self._biquad(self.l, u, num, den)
        wb = omega_b
        num, den = self._tustin((1.0, 2.0 * self.zz * wb, wb * wb), (2.0 * self.zp * wb, wb * wb), wb)
        y = self._biquad(self.n, y, num, den)
        return np.array([w[0], y[0], y[1]])


class AttitudeController:
    def __init__(self):
        self.tau_att = self.tau_att0 = P("control.tau_att")
        self.tau_rate = self.tau_rate0 = P("control.tau_rate")
        self.tau_att_rcs = P("control.tau_att_rcs")
        self.slew_max = math.radians(P("control.slew_rate_max"))
        self.deadband = math.radians(P("control.rcs_deadband"))
        self.k_corner = P("control.bending_corner_ratio")
        self.k_rate = P("control.bending_rate_ratio")
        self.k_att = 2.5
        self.rate_deadband = math.radians(P("control.rcs_rate_deadband"))

    def schedule(self, omega_b, stacked=True):
        """Loop bandwidths tied to the first bending frequency: the filter
        corner at control.bending_corner_ratio x w_b on the stack (0.8 w_b on
        the booster), the rate loop below it, the attitude loop below that. Slow on the flexible full stack, crisp on the
        stiff, light booster."""
        # the stack needs deep attenuation; the booster, whose mode couples
        # twenty times more weakly, gets a higher corner and keeps its phase
        k = self.k_corner if stacked else 0.8
        w_c = min(max(k * omega_b, 2.0), 15.0 if stacked else 25.0)
        self.tau_rate = max(self.tau_rate0, self.k_rate / w_c)
        self.tau_att = max(self.tau_att0, self.k_att * self.tau_rate)
        return w_c

    def moment(self, q, w, q_cmd, I, m_avail, m_aero_est=(0.0, 0.0, 0.0), powered=True,
               err_filter=None):
        e = attitude_error(q, q_cmd)
        if err_filter is not None:
            e = err_filter(e)
        if not powered and np.all(np.abs(e) < self.deadband) and np.all(np.abs(w) < self.rate_deadband) \
                and not np.any(m_aero_est):
            return np.zeros(3), e                     # cold-gas deadband: coast
        tau = self.tau_att if powered else self.tau_att_rcs
        I = np.asarray(I)
        a_max = 0.7 * np.asarray(m_avail) / I
        w_lim = np.minimum(self.slew_max, np.sqrt(2.0 * a_max * np.abs(e)) + 1e-4)
        w_c = np.clip(-e / tau, -w_lim, w_lim)
        return I * (w_c - np.asarray(w)) / self.tau_rate - np.asarray(m_aero_est), e


class Allocator:
    def __init__(self, cluster, rcs, aero, geom):
        self.cl = cluster
        self.rcs = rcs
        self.aero = aero
        self.geom = geom
        self.fin_limit = math.radians(P("aerodynamics.gridfin_deflect_max"))
        self.fin_rate = math.radians(P("control.gridfin_rate_max"))
        self.fin_tau = P("control.gridfin_tau")
        self.fin_cmd = [0.0] * 4
        self.fin_pos = [0.0] * 4
        self.q_fin_min = 200.0
        self.rcs_enabled = False          # cold gas is a recovery system (UG)
        self.last = {}

    # -- availability -----------------------------------------------------------
    def available(self, thrust, x_cg, qbar, mach, fins_deployed):
        """Largest moment per axis the usable effectors can produce."""
        lim = np.array(self.rcs.limits(x_cg)) if self.rcs_enabled else np.full(3, 1.0)
        if thrust > 1.0:
            arm = abs(self.cl.x_g - x_cg)
            lim[1:] += thrust * arm * math.sin(self.cl.gimbal_max)
            outer = [i for i in self.cl.active if i > 0]
            if outer:
                lim[0] += thrust * len(outer) / max(len(self.cl.active), 1) \
                    * self.geom.r_engines * math.sin(self.cl.gimbal_max)
        if fins_deployed and qbar > self.q_fin_min:
            G = self._fin_map(x_cg)
            per = self._fin_force_per_rad(qbar, mach)
            lim += np.abs(G).sum(axis=1) * per * self.fin_limit * 0.5
        return lim

    def _fin_map(self, x_cg):
        """Moment of a unit tangential force at each fin: 3 x 4."""
        G = np.zeros((3, 4))
        L = self.geom.x_fin - x_cg
        for k, (px, py, pz) in enumerate(self.aero.fin_pos):
            ph = self.aero.fin_phi[k]
            Rf = math.hypot(py, pz)
            G[:, k] = (Rf, -L * math.cos(ph), -L * math.sin(ph))
        return G

    def _fin_force_per_rad(self, qbar, mach):
        cn, _ = self.aero.fins.coeffs(mach, 5.0)
        return qbar * self.aero.fin_area * cn / math.radians(5.0)

    # -- allocation ----------------------------------------------------------------
    def allocate(self, M_cmd, thrust, x_cg, qbar, mach, fins_deployed, flow_sign):
        """flow_sign = +1 when the air meets the vehicle from the base
        (engine-first flight), -1 nose-first: it sets the sign of fin incidence."""
        res = np.array(M_cmd, float)
        cl = self.cl
        lx = cl.x_g - x_cg
        active = cl.active
        center_request = (0.0, 0.0)
        if thrust > 1.0 and active:
            # pitch/yaw: lateral force F with M_y = -lx F_z, M_z = lx F_y
            Fy = res[2] / lx
            Fz = -res[1] / lx
            center_request = (Fy / thrust, Fz / thrust)
            gy = max(-cl.gimbal_max, min(cl.gimbal_max, center_request[0]))
            gz = max(-cl.gimbal_max, min(cl.gimbal_max, center_request[1]))
            res[1] += lx * gz * thrust
            res[2] -= lx * gy * thrust
            outer = [i for i in active if i > 0]
            gr = 0.0
            if outer:
                t_each = thrust / len(active)
                gr = res[0] / (len(outer) * t_each * self.geom.r_engines)
                gr = max(-0.5 * cl.gimbal_max, min(0.5 * cl.gimbal_max, gr))
                res[0] -= gr * len(outer) * t_each * self.geom.r_engines
            for i in range(9):
                e = cl.engines[i]
                cy, cz = gy, gz
                if i > 0 and i in active:
                    cy += -math.sin(e.phi) * gr
                    cz += math.cos(e.phi) * gr
                cl.gimbal_cmd[i][0] = cy
                cl.gimbal_cmd[i][1] = cz
        else:
            for c in cl.gimbal_cmd:
                c[0] = c[1] = 0.0

        if fins_deployed and qbar > self.q_fin_min:
            G = self._fin_map(x_cg)
            per = self._fin_force_per_rad(qbar, mach) * flow_sign
            Gp = np.linalg.pinv(G * per)
            d = Gp @ res
            d = np.clip(d, -self.fin_limit, self.fin_limit)
            res -= (G * per) @ d
            self.fin_cmd = d.tolist()
        else:
            self.fin_cmd = [0.0] * 4

        lim = self.rcs.limits(x_cg) if self.rcs_enabled else (0.0, 0.0, 0.0)
        rcs = tuple(max(-l, min(l, r)) for r, l in zip(res, lim))
        self.rcs.cmd = rcs if any(abs(v) > 1.0 for v in rcs) else (0.0, 0.0, 0.0)
        self.last = {"rcs": rcs, "fins": list(self.fin_cmd), "center_gimbal_request_rad": center_request}
        return rcs

    def step_fins(self, dt, t=0.0):
        """Start a step of dt from t (as Cluster.step): the fin positions are
        given at any time inside it by fins_at(), and left at its end."""
        self._t0, self._h = t, dt
        self._P0 = list(self.fin_pos)
        self.fin_pos = self.fins_at(t + dt)
        return self.fin_pos

    def fins_at(self, t):
        """Fin positions at time t of the current step: rate-limited
        first-order servos, solved exactly for the held command."""
        if getattr(self, "_t0", None) is None:
            return list(self.fin_pos)
        from .propulsion import Cluster
        s = min(max(t - self._t0, 0.0), self._h)
        return [Cluster.lag(self._P0[k], max(-self.fin_limit, min(self.fin_limit, self.fin_cmd[k])),
                            s, self.fin_tau, self.fin_rate) for k in range(4)]
