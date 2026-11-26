#!/usr/bin/env python3
"""Independent translational re-integration of an exported f9sim flight.

Nothing here imports f9sim. The attitude, the engine levels and gimbals, the
grid-fin and RCS forces are taken as inputs (the rotational dynamics and the
control system are not re-implemented); everything that moves the centre of
mass is evaluated anew from the integrator's own state:

  Earth      own J2 gravity, own Earth rotation (ECI = ECEF at t = 0)
  position   geodetic altitude from pymap3d (WGS-84)
  air        U.S. Standard Atmosphere 1976 from ambiance, the air-relative
             velocity from the integrator's own velocity
  thrust     per engine, T = L T_vac - A_e p(h), along its gimbal direction
  aero       the exported body tables (CA, CN, damping) looked up with
             scipy's interpolator, with the friction, plume, retro and
             supersonic-retro-propulsion corrections
  mass       the propellant integrated from the engine levels, the upper
             stage dropped at separation
  integrator scipy's DOP853 (8th order, adaptive)

    PYTHONPATH=<ambiance, pymap3d> python3 xcheck/threedof.py IN.npz OUT.json
"""
import json
import math
import sys

import numpy as np
import pymap3d
from ambiance import Atmosphere
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator

A_WGS = 6378137.0
GAMMA, R_AIR, G0 = 1.4, 287.05287, 9.80665


class Air:
    """ambiance on a 1-m grid (log-linear between nodes). ambiance stops at
    81 km; above it the 1976 standard's own definition is continued here
    (hydrostatic, the 71-84.852 km geopotential layer at -2 K/km, then
    isothermal) to 86 km, and above 86 km an isothermal tail at the 86-km
    scale height is assumed, as f9sim assumes. tail_scale multiplies the
    density and pressure above 81 km (sensitivity to that assumption)."""

    R0 = 6356766.0

    def __init__(self, tail_scale=1.0):
        self.top = 81000.0
        z = np.arange(-1000.0, self.top + 1.0, 1.0)
        a = Atmosphere(z)
        self.z0 = z[0]
        self.lr, self.lp = np.log(a.density), np.log(a.pressure)
        self.T, self.mu = a.temperature, a.dynamic_viscosity
        self.tail_scale = tail_scale
        self.p86, self.T86 = self._layer(86000.0)
        self.hs = R_AIR * self.T86 / G0

    def _layer(self, z):
        """Pressure and temperature above ambiance's top by the standard's
        layer equations, from ambiance's values at the top."""
        H0, H = self.R0 * self.top / (self.R0 + self.top), self.R0 * z / (self.R0 + z)
        T0, p0 = self.T[-1], math.exp(self.lp[-1])
        hb, lapse = 84852.0, -0.002
        if H <= hb:
            T = T0 + lapse * (H - H0)
            return p0 * (T / T0) ** (-G0 / (lapse * R_AIR)), T
        Tb = T0 + lapse * (hb - H0)
        pb = p0 * (Tb / T0) ** (-G0 / (lapse * R_AIR))
        return pb * math.exp(-G0 * (H - hb) / (R_AIR * Tb)), Tb

    def __call__(self, h):
        if h >= self.top:
            if h <= 86000.0:
                p, T = self._layer(h)
            else:
                T = self.T86
                p = self.p86 * math.exp(-(h - 86000.0) / self.hs)
            p *= self.tail_scale(h) if callable(self.tail_scale) else self.tail_scale
            return p / (R_AIR * T), p, T, math.sqrt(GAMMA * R_AIR * T), self.mu[-1]
        s = max(h - self.z0, 0.0)
        i = min(int(s), len(self.lr) - 2)
        f = s - i
        T = self.T[i] + f * (self.T[i + 1] - self.T[i])
        return (math.exp(self.lr[i] + f * (self.lr[i + 1] - self.lr[i])),
                math.exp(self.lp[i] + f * (self.lp[i + 1] - self.lp[i])), T,
                math.sqrt(GAMMA * R_AIR * T), self.mu[i] + f * (self.mu[i + 1] - self.mu[i]))


def dcm(q):
    """Body -> ECI rotation of a scalar-first unit quaternion."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def slerp(q0, q1, f):
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9999999:
        q = q0 + f * (q1 - q0)
    else:
        th = math.acos(d)
        q = (math.sin((1 - f) * th) * q0 + math.sin(f * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)


class Model:
    def __init__(self, d, tail_scale=1.0):
        self.meta = m = json.loads(str(d["meta"]))
        self.t, self.dt = d["t"], d["dt"]
        self.x0, self.inp = d["x0"], d["inp"]
        self.stacked = d["stacked"]
        self.mu, self.j2, self.om = m["mu"], m["j2"], m["omega"]
        self.T_vac = m["T_vac"]
        self.A_e = (m["T_vac"] - m["T_sl"]) / 101325.0
        self.mdot_full = m["T_vac"] / (m["g0"] * m["isp_vac"])
        self.S, self.l = m["S"], m["l_ref"]
        ag = np.arange(0.0, 180.0 + 1e-9, m["alpha_step"])
        mg = np.array(m["mach_grid"])
        self.mach_max = mg[-1]
        self.tab = {}
        for c, tb in m["tables"].items():
            keys = ("ca_p", "ca_b", "cn", "i0", "i1", "i2", "j0", "j1", "j2")
            arr = np.stack([np.array(tb[k]) for k in keys], axis=-1)
            self.tab[c] = (RegularGridInterpolator((mg, ag), arr), tb["length"], tb["swet"])
        self.air = Air(tail_scale)

    # -- inputs ---------------------------------------------------------------
    def step_of(self, t, side):
        k = int(np.searchsorted(self.t, t, side=side)) - 1
        return min(max(k, 0), len(self.t) - 1)

    def inputs(self, t, k):
        """Inputs at t inside step k: quadratic through the start, midpoint
        and end samples; attitude by slerp between step starts, the body
        rate held over the step."""
        h = self.dt[k]
        s = min(max((t - self.t[k]) / h, 0.0), 1.0)
        a, b, c = self.inp[k, 0, :34], self.inp[k, 1, :34], self.inp[k, 2, :34]
        u = a + s * (-3 * a + 4 * b - c) + s * s * (2 * a - 4 * b + 2 * c)
        q0 = self.x0[k, 6:10]
        q1 = self.x0[k + 1, 6:10] if k + 1 < len(self.t) else q0
        return u, slerp(q0, q1, s), self.x0[k, 10:13]

    # -- environment ------------------------------------------------------------
    def gravity(self, r):
        """Gradient of U = mu/r [1 - J2 (a/r)^2 P2(z/r)]."""
        x, y, z = r
        rr = math.sqrt(x * x + y * y + z * z)
        s = z / rr
        k = self.mu / rr ** 2
        c = 1.5 * self.j2 * (A_WGS / rr) ** 2
        g_r = -k * (1.0 + c * (1.0 - 5.0 * s * s))       # along r-hat
        g_z = -k * c * 2.0 * s                            # along z-hat
        return g_r * r / rr + g_z * np.array([0.0, 0.0, 1.0])

    def ecef(self, t, r):
        c, s = math.cos(self.om * t), math.sin(self.om * t)
        return c * r[0] + s * r[1], -s * r[0] + c * r[1], r[2]

    # -- forces ---------------------------------------------------------------------
    def aero(self, config, u, w, xcg, rho, a, mu_v, power_on, retro_ct):
        V = float(np.linalg.norm(u))
        if V < 1.0 or rho < 1e-10:
            return np.zeros(3)
        m = self.meta
        mach = V / a
        q = 0.5 * rho * V * V
        up = math.hypot(u[1], u[2])
        alpha = math.degrees(math.atan2(up, u[0]))
        interp, L, swet = self.tab[config]
        ca_p, ca_b, cn, i0, i1, i2, j0, j1, j2 = interp([[min(mach, self.mach_max), alpha]])[0]
        if power_on:
            ca_b *= m["plume_base_on"]
        if config == "booster" and alpha > 90.0:
            ca_p *= m["retro_factor"]
            ca_b *= m["retro_factor"]
        if retro_ct > 0.0 and alpha > 90.0:
            f = max(m["srp_floor"], math.exp(-retro_ct / float(np.interp(mach, m["srp_mach"], m["srp_scale"]))))
            ca_p *= f
            ca_b *= f
        re = max(rho * V * L / mu_v, 1e5)
        cf = 0.455 / math.log10(re) ** 2.58 * (1.0 + 0.144 * mach * mach) ** -0.65
        ca = ca_p + ca_b + cf * swet / self.S * u[0] / V
        qS = q * self.S
        e = np.array([0.0, u[1], u[2]]) / up if up > 1e-9 else np.zeros(3)
        F = np.array([-ca * qS, 0.0, 0.0]) - cn * qS * e
        # rate damping of the body about the centre of mass
        xl = xcg / self.l
        kk = qS / V * self.l
        jf_par, jf_perp = kk * (i1 - xl * i0), kk * (j1 - xl * j0)
        lat = np.array([0.0, w[2], -w[1]])
        p = lat @ e
        F -= jf_par * p * e + jf_perp * (lat - p * e)
        return F

    def _rhs(self, t, y, k):
        u, q, w = self.inputs(t, k)
        r, v, mp = y[0:3], y[3:6], y[6]
        stacked = bool(self.stacked[k])
        m = self.meta["m_dry"] + max(mp, 0.0) + (self.meta["m_upper"] if stacked else 0.0)
        lat, lon, h = pymap3d.ecef2geodetic(*self.ecef(t, r))
        rho, p, T, a, mu_v = self.air(h)
        C = dcm(q)
        levels, gim = u[0:9], u[9:27].reshape(9, 2)
        Fb = np.zeros(3)
        thrust = 0.0
        for L, (gy, gz) in zip(levels, gim):
            if L <= 0.0:
                continue
            Ti = max(0.0, L * self.T_vac - self.A_e * p)
            Fb += Ti * np.array([math.sqrt(max(0.0, 1.0 - gy * gy - gz * gz)), gy, gz])
            thrust += Ti
        Fb += u[27:30] + u[30:33]                     # grid fins, RCS
        if rho > 1e-9:
            va = v - np.cross([0.0, 0.0, self.om], r)
            ub = C.T @ va
            V = float(np.linalg.norm(ub))
            retro = thrust / (0.5 * rho * V * V * self.S) if thrust > 0.0 and ub[0] < 0.0 and V > 1.0 else 0.0
            Fb += self.aero("stack" if stacked else "booster", ub, w, u[33],
                            rho, a, mu_v, thrust > 0.0 and ub[0] > 0.0, retro)
        acc = C @ Fb / m + self.gravity(r)
        mdot = float(np.sum(np.clip(levels, 0.0, None))) * self.mdot_full if mp > 0.0 else 0.0
        return np.concatenate([v, acc, [-mdot]])

    def rhs_seg(self, klo, khi):
        def f(t, y):
            k = min(max(self.step_of(t, "right"), klo), khi)
            return self._rhs(t, y, k)
        return f


def segments(M, d):
    """Release, separation and contact steps. f9sim holds the stack on the
    mount (resetting the state each step) until the thrust exceeds the
    weight; the free flight starts at the first step it integrates without
    a reset, and is split at the separation."""
    t, x0, x1 = M.t, M.x0, d["x1"]
    jump = np.linalg.norm(x0[1:, :3] - x1[:-1, :3], axis=1)
    k0 = int(np.argmax(jump < 1e-9))
    meta = M.meta
    k_sep = int(np.searchsorted(t, meta["sep_t"])) if meta["sep_t"] is not None else None
    t_end = meta["contact_t"] if meta["contact_t"] is not None else t[-1]
    k_end = int(np.searchsorted(t, t_end))
    segs = [(k0, k_sep), (k_sep, k_end)] if k_sep else [(k0, k_end)]
    return k0, k_sep, k_end, segs


def run(path_in, path_out, tail_scale=1.0, rtol=1e-10):
    d = np.load(path_in)
    M = Model(d, tail_scale)
    t, x0, x1 = M.t, M.x0, d["x1"]
    n = len(t)
    meta = M.meta
    k0, k_sep, k_end, segs = segments(M, d)
    y = np.concatenate([x0[k0, 0:6], [x0[k0, 13]]])
    T, Y = [], []
    for a, b in segs:
        if a == k_sep:
            # separation: the state moves to the booster's centre of mass,
            # d_b = x_cg,booster - x_cg,stack along the body axis, with the
            # rotational velocity of that point
            _, q, w = M.inputs(t[a], a)
            db = np.array([meta["sep_xcg"][1] - meta["sep_xcg"][0], 0.0, 0.0])
            C = dcm(q)
            y = y.copy()
            y[0:3] += C @ db
            y[3:6] += C @ np.cross(w, db)
        te = t[b] if b < n else t[-1]
        sol = solve_ivp(M.rhs_seg(a, b - 1), (t[a], te), y, method="DOP853",
                        rtol=rtol, atol=[1e-4 * rtol / 1e-10] * 3 + [1e-7 * rtol / 1e-10] * 3 + [1e-4],
                        dense_output=True)
        if not sol.success:
            raise RuntimeError(sol.message)
        # compared at the step starts inside the segment; the state at its
        # end is compared against f9sim's state before the separation jump
        ks = np.arange(a, b if b < n else n)
        T.append(t[ks])
        Y.append(sol.sol(t[ks]).T)
        y = sol.y[:, -1]
        if b == k_sep:
            pre_sep = (np.linalg.norm(y[0:3] - x1[b - 1, 0:3]), np.linalg.norm(y[3:6] - x1[b - 1, 3:6]))
    T = np.concatenate(T)
    Y = np.concatenate(Y)
    idx = np.searchsorted(t, T)
    ref = x0[idx]
    dr = np.linalg.norm(Y[:, 0:3] - ref[:, 0:3], axis=1)
    dv = np.linalg.norm(Y[:, 3:6] - ref[:, 3:6], axis=1)
    dm = Y[:, 6] - ref[:, 13]
    out = {"rtol": rtol, "t": T[::200].tolist(), "dr": dr[::200].tolist(), "dv": dv[::200].tolist(),
           "dm": dm[::200].tolist(), "t_release": float(t[k0]), "t_sep": meta["sep_t"],
           "t_end": float(T[-1]), "dr_max": float(dr.max()), "dv_max": float(dv.max()),
           "dr_end": float(dr[-1]), "dv_end": float(dv[-1]), "dm_max": float(np.abs(dm).max())}
    if k_sep:
        out.update(dr_sep=float(pre_sep[0]), dv_sep=float(pre_sep[1]))
    h = np.linalg.norm(ref[:, 0:3], axis=1)
    i = int(np.argmax(h))
    out.update(t_apogee=float(T[i]), dr_apogee=float(dr[i]), dv_apogee=float(dv[i]))
    out["forces"] = force_check(M, d)
    with open(path_out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, indent=1))


def force_check(M, d):
    """The force models evaluated at f9sim's own states against f9sim's own
    forces, and the environment at the same points."""
    t, x0, inp = M.t, M.x0, M.inp
    ea, et, eh, er, ep, fa, ft = [], [], [], [], [], [], []
    for k in range(0, len(t), 20):
        s = inp[k, 0]
        if np.any(s[40:43] != 0.0):
            continue                          # leg contact
        r, v = x0[k, 0:3], x0[k, 3:6]
        lat, lon, h = pymap3d.ecef2geodetic(*M.ecef(t[k], r))
        eh.append(h - s[43])
        rho, p, T, a, mu_v = M.air(s[43])
        if s[44] > 1e-9:
            er.append(rho / s[44] - 1.0)
            ep.append(p / s[45] - 1.0)
        C = dcm(x0[k, 6:10])
        thrust, Fe = 0.0, np.zeros(3)
        for L, (gy, gz) in zip(s[0:9], s[9:27].reshape(9, 2)):
            if L > 0.0:
                Ti = max(0.0, L * M.T_vac - M.A_e * s[45])
                Fe += Ti * np.array([math.sqrt(max(0.0, 1 - gy * gy - gz * gz)), gy, gz])
                thrust += Ti
        if thrust > 0.0:
            et.append(np.linalg.norm(Fe - s[37:40]) / np.linalg.norm(s[37:40]))
            ft.append(thrust)
        if s[44] > 1e-9 and np.linalg.norm(s[34:37]) > 1e3:
            ub = C.T @ (v - np.cross([0.0, 0.0, M.om], r))
            V = float(np.linalg.norm(ub))
            retro = thrust / (0.5 * s[44] * V * V * M.S) if thrust > 0 and ub[0] < 0 and V > 1 else 0.0
            # f9sim's density and sound speed at its own altitude, so the
            # comparison isolates the force model
            a9 = s[46] and V / s[46]
            Fa = M.aero("stack" if d["stacked"][k] else "booster", ub, x0[k, 10:13], s[33],
                        s[44], a9, M.air(s[43])[4], thrust > 0 and ub[0] > 0, retro)
            ea.append(np.linalg.norm(Fa - s[34:37]) / np.linalg.norm(s[34:37]))
            fa.append(np.linalg.norm(s[34:37]))
    q = lambda a: {"max": float(np.max(np.abs(a))), "rms": float(np.sqrt(np.mean(np.square(a)))), "n": len(a)}
    return {"aero_rel": q(ea), "thrust_rel": q(et), "geodetic_h_m": q(eh),
            "rho_rel": q(er), "p_rel": q(ep)}


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
